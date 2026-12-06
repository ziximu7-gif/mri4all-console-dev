"""ABI 2 acquisition coordinator for the integrated Alpha design.

The board adapter owns MMIO and a scatter/gather DMA lease throughout a call.
dma.begin(max_bytes) reserves the bounded receiver, dma.poll() returns completed
TLAST-delimited packets, dma.end(abort=...) releases the receiver. Operations
must be individually bounded, and packet buffers must remain valid until poll
returns. No device is accessed by importing this module.
"""

import math
import logging
import struct
import threading
import time
from typing import NamedTuple

import numpy as np

from host.acquisition_session import ALL_BUFFERS_EMPTY, BUFFER_EMPTY, HALT
from host.bringup_api import BringupControl
from host.marga_access import (BUFFER_ERRORS, CTRL, EXEC, GRADIENT_STATUS, MAX_SEQUENCE_BYTES,
                               PROGRAM_BYTES, PROGRAM_WORDS, RX_COUNT, MargaAccess, upload_digest)


INTERLOCK_AND_RFDC_READY = 0x18
SAFE_DISARM = 0x80
INDEPENDENT_RX1 = 0x200
DIGITAL_IO = 0x400
GPA_FHDO = 0x800
PROGRAM_STREAM = 0x1000
REFILL_WORDS = 1024
LOG = logging.getLogger(__name__)


def report_cleanup_failure(primary, operation, cleanup):
    detail = f"{operation} failed: {cleanup!r}"
    if hasattr(primary, "add_note"):
        primary.add_note(detail)
    else:
        LOG.error("%s", detail)


class _ReceiveChannels(NamedTuple):
    rx8: np.ndarray
    rx1: np.ndarray


class AlphaCapture(_ReceiveChannels):
    """The historical (rx8, rx1) pair with optional DMA frame lengths."""

    def __new__(cls, rx8, rx1, window_samples=None):
        result = super().__new__(cls, rx8, rx1)
        result.window_samples = window_samples
        return result


class ProgramStarvation(RuntimeError):
    """The FPGA reached an instruction before Linux could refill its slot."""


class AlphaDmaControl(BringupControl):
    supported_abis = (0x20000,)

    def read_fault_detail(self):
        bits = self.probe()["faults"]
        return {
            "raw": bits,
            "guard": bits & 0xff,
            "rx_path": (bits >> 8) & 0xff,
            "adc_stream": (bits >> 16) & 3,
            "dac_stream": (bits >> 18) & 3,
            "dma_packet": (bits >> 20) & 1,
            "rx1_path": (bits >> 21) & 0xff,
            "program_starved": bool(bits & (1 << 29)),
        }


class AlphaDmaSession:
    def __init__(self, marga_bus, control_bus, dma, *, monotonic=time.monotonic, sleep=time.sleep,
                 startup_clocks=None):
        self.control = AlphaDmaControl(control_bus)
        self.marga = MargaAccess(marga_bus, self.control.upload_receipt)
        self.dma = dma
        self.monotonic = monotonic
        self.sleep = sleep
        self._lock = threading.Lock()
        self.startup_clocks = startup_clocks

    def diagnostics(self):
        """Read only the board ABI, guard state and dedicated hardware status."""
        with self._lock:
            identity = self.control.probe()
            capabilities = self.control.bus.read32(0x14)
            identity["capabilities"] = capabilities
            identity["digital_io"] = (
                self.control.bus.read32(0x38) if capabilities & DIGITAL_IO else None
            )
            identity["gradient_status"] = self.marga._read(GRADIENT_STATUS)
            if capabilities & PROGRAM_STREAM:
                identity["program_words_loaded"] = self.control.bus.read32(0x2c)
            if self.startup_clocks is not None:
                identity["startup_clocks"] = self.startup_clocks
            return identity

    def read_status_register(self, index):
        """Expose legacy status registers whose reads have no side effects."""
        if type(index) is not int:
            raise ValueError("MaRGA status register must be an integer index")
        address = 4 * index
        if address not in (EXEC, GRADIENT_STATUS, BUFFER_EMPTY, RX_COUNT):
            raise ValueError("Unsupported MaRGA status register")
        # These registers have no read side effects and can be queried over
        # the same AXI bus while the sole acquisition worker is active.
        return self.marga._read(address)

    def register_status(self):
        with self._lock:
            return [self.marga._read(4 * index) for index in range(4, 11)]

    def reset_idle(self):
        """Restore idle controls without clearing hardware interlock faults."""
        with self._lock:
            state = self.control.probe()
            if state["armed_request"] or state["faults"] or not state["status"] & SAFE_DISARM:
                return False
            if self.marga._read(EXEC) >> 24:
                return False
            self.control.disarm()
            self.marga._write(CTRL, 0)
            self.marga._read(BUFFER_ERRORS)
            return True

    def run(self, program, *, max_bytes, timeout_s=5.0, authorized=False,
            cancelled=lambda: False, include_rx1=False):
        """Return signed [sample, channel, I/Q] after a clean finish and DISARM."""
        if authorized is not True:
            raise RuntimeError("A board owner must enable acquisition explicitly")
        if not isinstance(program, bytes) or not 0 < len(program) <= MAX_SEQUENCE_BYTES or len(program) % 4:
            raise ValueError("Invalid MaRGA program")
        if type(max_bytes) is not int or not 64 <= max_bytes <= 0x7fffffc0 or max_bytes % 64:
            raise ValueError("DMA budget must be a positive 64-byte multiple within the low DDR aperture")
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid acquisition timeout")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("DMA session already in use")
        try:
            capture = self._run(program, max_bytes, timeout_s, cancelled)
            return capture if include_rx1 else capture.rx8
        finally:
            self._lock.release()

    def _run(self, program, max_bytes, timeout_s, cancelled):
        if cancelled():
            raise RuntimeError("Acquisition cancelled")
        initial = self.control.probe()
        # safe_disarm, RFDC readiness and interlock must already hold. DMA
        # readiness, which is also required to ARM, follows descriptor setup.
        idle_required = INTERLOCK_AND_RFDC_READY | SAFE_DISARM
        if (initial["armed_request"] or initial["faults"]
                or initial["status"] & idle_required != idle_required):
            raise RuntimeError("Integrated Alpha is not idle and ready")
        if self.marga._read(EXEC) >> 24 or self.marga._read(BUFFER_ERRORS):
            raise RuntimeError("MaRGA must have drained without timed-buffer errors")
        capabilities = self.control.bus.read32(0x14)
        independent_rx1 = bool(capabilities & INDEPENDENT_RX1)
        streaming = len(program) > PROGRAM_BYTES
        if streaming and not capabilities & PROGRAM_STREAM:
            raise RuntimeError("Long MaRGA programs require firmware with guarded program refill")
        if independent_rx1 and self.marga._read(RX_COUNT) >> 16:
            raise RuntimeError("Legacy RX1 FIFO must be empty before starting a scan")
        start_count = self.control.read_capture_snapshot()["captured_pairs"]
        total_words = len(program) // 4
        expected_digest = upload_digest(word for word, in struct.iter_unpack("<I", program)) if streaming else None
        uploaded = self.marga.load_program(program[:PROGRAM_BYTES])
        receipt = self.control.upload_receipt()
        if capabilities & PROGRAM_STREAM:
            self.control.bus.write32(0x40, total_words if streaming else 0)
        self.control.commit_expected_receipt(receipt["count"], receipt["digest"])

        attempted_arm = False
        packets = []
        rx1 = bytearray()
        size = 0
        try:
            # Claim ownership before calling begin so that a partial setup can
            # be released on failure. The provider only handles this lease.
            self.dma.begin(max_bytes)
            if cancelled():
                raise RuntimeError("Acquisition cancelled")
            attempted_arm = True
            self.control.request_arm(bench_authorized=True)
            self.marga.start()
            deadline = self.monotonic() + timeout_s
            stopped = False
            while self.monotonic() < deadline:
                if cancelled():
                    raise RuntimeError("Acquisition cancelled")
                state = self.control.probe()
                if state["faults"] & (1 << 29):
                    raise ProgramStarvation("MaRGA stopped before decoding an unavailable instruction")
                if (state["faults"] or not state["armed_request"]
                        or state["status"] & INTERLOCK_AND_RFDC_READY != INTERLOCK_AND_RFDC_READY
                        or self.marga._read(BUFFER_ERRORS)):
                    raise RuntimeError("A board fault aborted the sequence")
                for packet in self.dma.poll():
                    try:
                        view = memoryview(packet).cast("B")
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError("DMA provider did not return a contiguous packet") from exc
                    if not len(view) or len(view) % 64 or size + len(view) > max_bytes:
                        raise RuntimeError("Malformed or oversized RX8 DMA frame")
                    size += len(view)
                    packets.append(bytes(view))
                if independent_rx1:
                    samples = self.marga.read_rx1(256)
                    if len(rx1) + 8 * len(samples) > max_bytes:
                        raise RuntimeError("Legacy RX1 exceeds the scan budget")
                    rx1.extend(np.asarray(samples, dtype="<i4").tobytes())
                if not stopped:
                    if self.marga._read(EXEC) >> 24 == HALT:
                        if uploaded != total_words:
                            raise RuntimeError("MaRGA halted before all instructions were loaded")
                        if self.marga._read(BUFFER_EMPTY) == ALL_BUFFERS_EMPTY:
                            self.marga._write(CTRL, 0)
                            stopped = True
                    elif uploaded < total_words:
                        retired = self.control.bus.read32(0x3c)
                        if not 0 <= uploaded - retired <= PROGRAM_WORDS:
                            raise RuntimeError("Invalid MaRGA refill cursor")
                        count = min(REFILL_WORDS, total_words - uploaded, PROGRAM_WORDS - uploaded + retired)
                        self.marga.refill(uploaded, memoryview(program)[4*uploaded:4*(uploaded+count)])
                        uploaded += count
                if stopped and self.control.probe()["status"] & SAFE_DISARM:
                    count = (self.control.read_capture_snapshot()["captured_pairs"] - start_count) & 0xffffffff
                    if size // 64 > count:
                        raise RuntimeError("DMA samples exceed verified FPGA capture count")
                    if size // 64 == count and (not independent_rx1 or self.marga._read(RX_COUNT) >> 16 == 0):
                        break
                if uploaded == total_words:
                    self.sleep(0.0005)
            else:
                count = (self.control.read_capture_snapshot()["captured_pairs"] - start_count) & 0xffffffff
                execution = self.marga._read(EXEC) >> 24
                raise TimeoutError(
                    f"Timed out draining RX8: MaRGA state {execution}, "
                    f"FPGA samples {count}, DMA bytes {size}"
                )

            if streaming:
                receipt = self.control.upload_receipt()
                if receipt != dict(count=total_words, digest=expected_digest, order_ok=True):
                    raise RuntimeError("Long MaRGA program upload receipt mismatch")
            self.control.disarm()
            final = self.control.probe()
            if final["armed_request"] or final["faults"]:
                raise RuntimeError("Orderly DISARM failed")
        except BaseException as primary:
            cleanup = (("DISARM", self.control.disarm), ("STOP", lambda: self.marga._write(CTRL, 2)))
            for operation, action in cleanup if attempted_arm else ():
                try:
                    action()
                except Exception as exc:
                    report_cleanup_failure(primary, operation, exc)
            try:
                self.dma.end(abort=True)
            except Exception as exc:
                report_cleanup_failure(primary, "DMA abort", exc)
            raise
        self.dma.end(abort=False)
        return AlphaCapture(np.frombuffer(b"".join(packets), dtype="<i4").reshape(-1, 8, 2),
                            np.frombuffer(rx1, dtype="<i4").reshape(-1, 2),
                            tuple(len(packet) // 64 for packet in packets))
