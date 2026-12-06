"""Bounded, one-shot orchestration over injected register transports.

No device, address, socket, driver, or board setup is supplied here. Callers must
provide exclusive ownership and individually bounded bus operations. The lock
only prevents concurrent use of THIS object, not other objects/processes.
Cleanup acknowledgements are digital requests, never proof of RF/gradient safety.
"""
import math
import struct
import threading
import time

from host.bringup_api import BringupControl
from host.marga_access import (MargaAccess, PROGRAM_BYTES, FIFO_CAPACITY,
                               EXEC, CTRL, BUFFER_ERRORS, RX_COUNT, upload_digest)

BUFFER_EMPTY = 0x24
ALL_BUFFERS_EMPTY = 0xffffff
HALT = 8  # FINISH waits in HALT until software clears RUN; it does NOT auto-IDLE.


class SessionError(RuntimeError):
    def __init__(self, primary, cleanup_errors, partial_iq):
        self.primary = primary
        self.cleanup_errors = tuple(cleanup_errors)
        self.partial_iq = tuple(partial_iq)
        super().__init__(f"Acquisition rejected/failed: {primary or 'cleanup failed'}; "
                         f"cleanup_errors={self.cleanup_errors}")


class AcquisitionSession:
    """One ARM attempt per instance; no retry, auto-rearm, or sticky-fault clear."""
    def __init__(self, marga_bus, control_bus, *, monotonic=time.monotonic, sleep=time.sleep):
        self.control = BringupControl(control_bus)
        self.marga = MargaAccess(marga_bus, self.control.upload_receipt)
        self.monotonic, self.sleep = monotonic, sleep
        self._lock = threading.Lock()
        self.used = False
        self.last_cleanup = None

    @staticmethod
    def _parameters(program, expected_samples, max_polls, timeout_s, poll_interval_s):
        try:
            data = bytes(memoryview(program).cast('B'))
        except (ValueError, TypeError) as exc:
            raise ValueError('Program must be a contiguous binary buffer') from exc
        if not data or len(data) % 4 or len(data) > PROGRAM_BYTES:
            raise ValueError('Invalid program size')
        if type(expected_samples) is not int or not 0 <= expected_samples <= FIFO_CAPACITY:
            raise ValueError('Expected samples must be an integer in 0..16384')
        if type(max_polls) is not int or not 1 <= max_polls <= 1000000:
            raise ValueError('max_polls must be an integer in 1..1000000')
        for value in (timeout_s, poll_interval_s):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Polling times must be finite numbers')
        if timeout_s <= 0 or poll_interval_s < 0 or poll_interval_s > timeout_s:
            raise ValueError('Invalid polling times')
        return data

    def _cleanup(self):
        errors = []
        disarm_ack = False
        stopped = False
        # Attempt BOTH actions independently even if either transport fails.
        try:
            self.control.disarm()
            disarm_ack = not self.control.probe()['armed_request']
            if not disarm_ack:
                raise RuntimeError('DISARM request still set')
        except Exception as exc:
            errors.append('disarm: ' + repr(exc))
        try:
            # bit 1 requests STOP; clearing RUN alone does not interrupt RUN.
            # Even STOP is not an immediate emergency stop in upstream MaRGA.
            self.marga._write(CTRL, 2)
            # MaRGA checks STOP at an instruction boundary; WAIT can delay IDLE.
            # Bound both elapsed time and polls. Underlying bus calls must still
            # provide their own timeout; this cannot interrupt a blocked driver.
            cleanup_deadline = self.monotonic() + 0.005
            for _ in range(256):
                if self.marga._read(EXEC) >> 24 == 0:
                    stopped = True
                    break
                if self.monotonic() >= cleanup_deadline:
                    break
                self.sleep(0.00001)
            if not stopped:
                raise RuntimeError('IDLE not observed after STOP')
        except Exception as exc:
            errors.append('stop: ' + repr(exc))
        self.marga.loaded = False
        self.last_cleanup = dict(disarm_request_acknowledged=disarm_ack,
                                 sequencer_idle_observed=stopped,
                                 physical_output_safety_verified=False,
                                 errors=errors)
        return errors

    def run(self, program, *, expected_samples, bench_authorized=False,
            max_polls=10000, timeout_s=5.0, poll_interval_s=0.001):
        if bench_authorized is not True:
            raise RuntimeError('Explicit isolated-bench authorization is required; no bus access performed')
        data = self._parameters(program, expected_samples, max_polls, timeout_s, poll_interval_s)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Session already in use')
        try:
            if self.used:
                raise RuntimeError('One-shot session already consumed; automatic retry is forbidden')
            self.used = True
            return self._run(data, expected_samples, max_polls, timeout_s, poll_interval_s)
        finally:
            self._lock.release()

    def _run(self, data, expected_samples, max_polls, timeout_s, poll_interval_s):
        # Read-only preflight. Never stop/disarm an already running OTHER owner.
        state = self.control.probe()
        if state['armed_request'] or state['faults'] or not state['status'] & 2:
            raise RuntimeError('Preflight requires unarmed, fault-free, ready digital state')
        if self.marga._read(EXEC) >> 24 or self.marga._read(BUFFER_ERRORS):
            raise RuntimeError('Preflight requires IDLE with no buffer errors')
        if self.marga._read(RX_COUNT):
            raise RuntimeError('Preflight rejects stale RX data or RX1; no implicit FIFO flush')
        words = [v[0] for v in struct.iter_unpack('<I', data)]
        samples, primary, result = [], None, None
        try:
            self.marga.load_program(data)
            self.control.commit_expected_receipt(len(words), upload_digest(words))
            self.control.request_arm(bench_authorized=True)
            self.marga.start()
            deadline = self.monotonic() + timeout_s
            seen_busy = False
            finished_polls = 0
            for poll in range(1, max_polls + 1):
                if self.monotonic() >= deadline:
                    raise TimeoutError('Acquisition deadline exceeded')
                state = self.control.probe()
                if state['faults'] or not state['armed_request'] or not state['status'] & 2:
                    raise RuntimeError('Digital fault, lost ARM request, or readiness loss')
                if self.marga._read(BUFFER_ERRORS):
                    raise RuntimeError('Timed-buffer errors during execution')
                execution = self.marga._read(EXEC) >> 24
                if execution not in (0, 1, 2, 3, 4, 5, HALT):
                    raise RuntimeError('Unknown sequencer state')
                if execution == 0 and seen_busy:
                    raise RuntimeError('Unexpected IDLE without acknowledged FINISH/HALT')
                seen_busy |= execution != 0
                samples.extend(self.marga.read_rx0(256))
                if len(samples) > expected_samples:
                    raise RuntimeError('Received more IQ pairs than requested')
                buffers_empty = self.marga._read(BUFFER_EMPTY) == ALL_BUFFERS_EMPTY
                finished_polls = finished_polls + 1 if execution == HALT and buffers_empty else 0
                # Conservative: a very short run whose BUSY is never sampled
                # fails, rather than falsely accepting a START which did nothing.
                if finished_polls >= 2 and len(samples) == expected_samples:
                    final_state = self.control.probe()
                    if (final_state['faults'] or not final_state['armed_request'] or
                            not final_state['status'] & 2 or self.marga._read(BUFFER_ERRORS)):
                        raise RuntimeError('State changed during final readout')
                    if self.monotonic() >= deadline:
                        raise TimeoutError('Deadline exceeded during final readout')
                    result = dict(iq=samples, polls=poll, busy_observed=True,
                                  capture=self.control.read_capture_snapshot(),
                                  physical_output_safety_verified=False)
                    break
                self.sleep(poll_interval_s)
            else:
                raise TimeoutError('Polling limit reached before verified completion')
        except BaseException as exc:
            primary = exc
        finally:
            errors = self._cleanup()
        if isinstance(primary, (KeyboardInterrupt, SystemExit)):
            raise primary
        if primary is not None or errors:
            raise SessionError(primary, errors, samples) from primary
        result['cleanup'] = self.last_cleanup
        return result
