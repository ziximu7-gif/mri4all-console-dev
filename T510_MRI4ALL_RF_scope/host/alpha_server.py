"""MaRCoS 1.0.5 TCP transport for the Alpha ABI 2 Linux backend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import ipaddress
from itertools import count
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import select
import socket
import sys
import threading
import time

import msgpack

from host.alpha_uio import CENTER_FILE, linux_alpha
from host.alpha_dma_session import GPA_FHDO
from host.alpha_fhdo import adc_program as fhdo_adc_program, initialization_program as fhdo_init_program
from host.alpha_legacy_gradient import LegacyGradient
from host.alpha_ocra import initialization_program as ocra_init_program
from host.alpha_startup import initialize_board
from host.marga_access import MAX_SEQUENCE_BYTES
from host.mri4all_compat import RX8_COMMAND, SequenceRejected, reply_header, sequence_reply


LOG = logging.getLogger("t510.marcos")
SCAN_IDS = count(1)


def configure_logging(path):
    handlers = [logging.StreamHandler(sys.stdout)]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(path, maxBytes=2 * 1024**2, backupCount=3, encoding="utf-8"))
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    for old in list(LOG.handlers):
        LOG.removeHandler(old)
        old.close()
    LOG.propagate = False
    LOG.setLevel(logging.INFO)
    for handler in handlers:
        handler.setFormatter(formatter)
        LOG.addHandler(handler)


def serve_connection(sock, acquire, *, identity="hardware", center_hz=None,
                     diagnostics=None, status_register=None, register_status=None, reset_idle=None, idle_s=30.0,
                     peer="local", scope_prepare=None):
    """Process one TCP connection. acquire(program, cancelled) owns the scan."""
    unpacker = msgpack.Unpacker(raw=False, max_buffer_size=MAX_SEQUENCE_BYTES + 8192,
                                max_bin_len=MAX_SEQUENCE_BYTES, max_array_len=5,
                                max_map_len=1, max_str_len=64)
    cancel = threading.Event()
    future = None
    control_reply = None
    closing = False
    legacy_gradient = LegacyGradient()
    staged_program = None
    legacy_run = False
    legacy_result = None
    last_activity = time.monotonic()
    sock.settimeout(idle_s)

    def send(reply):
        nonlocal last_activity
        if reply[5].get("errors"):
            LOG.warning("REPLY_ERROR peer=%s packet=%d errors=%r", peer, reply[1] - 1, reply[5]["errors"])
        sock.sendall(msgpack.packb(reply, use_bin_type=True))
        last_activity = time.monotonic()

    def run_request(request):
        packet = request[1]
        scan_id = next(SCAN_IDS)
        command, payload = next(iter(request[4].items()))
        LOG.info("SCAN_REQUEST scan=%d peer=%s packet=%d command=%s bytes=%s sha256=%s", scan_id, peer, packet, command,
                 len(payload) if isinstance(payload, bytes) else "invalid",
                 sha256(payload).hexdigest() if isinstance(payload, bytes) else "-")
        started = False
        prepared = None
        detail = None
        counts = {}
        begin = time.monotonic()

        def execute(program):
            nonlocal started, prepared, detail
            if scope_prepare is not None:
                try:
                    prepared = scope_prepare(program)
                except ValueError as error:
                    raise SequenceRejected(str(error)) from error
                program = prepared.program
                if prepared.gradient_words_masked:
                    LOG.info("GRADIENT_WORDS_MASKED scan=%d words=%d gradient_timing=%s physical_gradients=off",
                             scan_id, prepared.gradient_words_masked, prepared.has_gradient_transactions)
            if cancel.is_set():
                raise SequenceRejected("Scan cancelled before execution")
            started = True
            LOG.info("SCAN_START scan=%d peer=%s packet=%d words=%d", scan_id, peer, packet, len(program) // 4)
            try:
                capture = acquire(program, cancelled=cancel.is_set)
            except ValueError as error:
                detail = str(error)
                raise RuntimeError(detail) from error
            except (RuntimeError, OSError) as error:
                detail = str(error)
                raise
            if hasattr(capture, "rx8"):
                counts["dma_samples_per_channel"] = len(capture.rx8)
                if capture.window_samples is not None:
                    counts["dma_windows"] = len(capture.window_samples)
            return capture

        try:
            reply = sequence_reply(request, execute)
        except Exception:
            LOG.exception("SCAN_FAILED scan=%d peer=%s packet=%d", scan_id, peer, packet)
            raise
        if reply[5].get("errors"):
            LOG.warning("%s scan=%d peer=%s packet=%d reason=%r", "SCAN_FAILED" if started else "SCAN_REJECTED",
                        scan_id, peer, packet, detail or reply[5]["errors"])
            if scope_prepare is not None and detail and reply[5]["errors"] == ["T510 acquisition failed"]:
                reply[5]["errors"] = [f"T510 acquisition failed: {detail}"]
            return reply
        if prepared and prepared.has_gradient_transactions:
            reply[5]["warnings"] = ["Bench timing only: physical gradients are off; no spatial encoding."]
        result = reply[4][command] or {}
        if command == RX8_COMMAND:
            counts.update(returned_channels=8, returned_samples_per_channel=result["samples"])
        else:
            counts.update(rx0_samples=len(result.get("rx0_i", ())), rx1_samples=len(result.get("rx1_i", ())))
        LOG.info("SCAN_DONE scan=%d peer=%s packet=%d command=%s %s elapsed_ms=%.1f", scan_id, peer, packet, command,
                 " ".join(f"{key}={value}" for key, value in counts.items()), (time.monotonic() - begin) * 1000)
        return reply

    def gradient_command(response, command, value):
        adc_read = command == "gpa_fhdo_adc"
        failed_value = None if adc_read else False
        try:
            if command == "init_ocra1":
                if diagnostics and diagnostics()["capabilities"] & GPA_FHDO:
                    raise RuntimeError("OCRA1 requires the OCRA1 image")
                program = ocra_init_program(value)
            else:
                if diagnostics is None or not diagnostics()["capabilities"] & GPA_FHDO:
                    raise RuntimeError("GPA-FHDO requires the GPA-FHDO image")
                program = fhdo_adc_program(value, 31) if adc_read else fhdo_init_program(value)
            acquire(program, cancelled=cancel.is_set)
            response[4][command] = diagnostics()["gradient_status"] & 0xffff if adc_read else True
        except (ValueError, RuntimeError, OSError):
            response[4][command] = failed_value
            response[5]["errors"] = [
                "OCRA1 initialization failed" if command == "init_ocra1" else "GPA-FHDO operation failed"
            ]
        return response

    def direct_gradient(response, value):
        try:
            program = legacy_gradient.stage(value, fhdo=bool(diagnostics()["capabilities"] & GPA_FHDO))
            if program is not None:
                acquire(program, cancelled=cancel.is_set)
            response[4]["direct"] = 0
        except (ValueError, RuntimeError, OSError):
            response[4]["direct"] = -1
            response[5]["errors"] = ["Unsupported or failed T510 immediate gradient write"]
        return response

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            while True:
                if future is not None and future.done():
                    result = future.result()
                    if legacy_run:
                        legacy_result = result
                        legacy_run = False
                    else:
                        send(result)
                    future = None
                    if control_reply is not None:
                        send(control_reply)
                        control_reply = None
                    if closing:
                        return
                if future is None and time.monotonic() - last_activity >= idle_s:
                    return
                ready, _, _ = select.select([sock], [], [], min(0.01, idle_s))
                if not ready:
                    continue
                data = sock.recv(8192)
                if not data:
                    return
                last_activity = time.monotonic()
                unpacker.feed(data)
                for request in unpacker:
                    response = reply_header(request)
                    kind = request[0]
                    if kind in (1, 2):
                        LOG.info("CONTROL peer=%s packet=%d kind=%d pending=%s", peer, request[1], kind, future is not None)
                        if future is None:
                            send(response)
                            if kind == 2:
                                return
                        else:
                            if control_reply is not None:
                                raise ValueError("Pending MaRCoS stop request")
                            cancel.set()
                            control_reply = response
                            closing = kind == 2
                        continue
                    command, value = next(iter(request[4].items()))
                    if command not in ("run_seq", RX8_COMMAND, "regrd", "read_rx"):
                        LOG.info("COMMAND peer=%s packet=%d command=%r", peer, request[1], command)
                    if future is not None and legacy_run:
                        if command == "ctrl" and type(value) is int and value in (0, 2):
                            cancel.set()
                            response[4][command] = 0
                            send(response)
                            continue
                        if command == "read_rx" and type(value) is int and value == 0:
                            response[4][command] = None
                            send(response)
                            continue
                        if command == "halt_and_reset" and type(value) is int and value == 0:
                            cancel.set()
                            response[4][command] = False
                            send(response)
                            continue
                    if future is not None and (not legacy_run or command != "regrd"):
                        response[5]["errors"] = ["A MaRCoS acquisition is already pending"]
                        send(response)
                        continue
                    if command == "are_you_real" and type(value) is int and value == 0:
                        response[4][command] = identity
                        send(response)
                    elif command == "read_rx" and type(value) is int and value == 0:
                        response[4][command] = None
                        if legacy_result is not None:
                            response[4][command] = legacy_result[4]["run_seq"]
                            response[5] = legacy_result[5]
                            legacy_result = None
                        send(response)
                    elif command == "mar_mem":
                        if not isinstance(value, bytes) or not 0 < len(value) <= MAX_SEQUENCE_BYTES or len(value) % 4:
                            staged_program = None
                            response[4][command] = -1
                            response[5]["errors"] = ["Invalid staged MaRGA program"]
                        else:
                            staged_program = value
                            response[4][command] = 0
                        send(response)
                    elif command == "ctrl" and type(value) is int and value in (0, 1, 2):
                        response[4][command] = -1
                        if value == 1 and staged_program is not None:
                            cancel.clear()
                            legacy_run = True
                            legacy_result = None
                            scan = [*request[:4], {"run_seq": staged_program}]
                            future = worker.submit(run_request, scan)
                            response[4][command] = 0
                        elif value != 1 and reset_idle and reset_idle():
                            response[4][command] = 0
                        else:
                            response[5]["errors"] = ["No staged program or T510 is not ready"]
                        send(response)
                    elif command == "rf_center_hz" and type(value) is int and value == 0 and center_hz is not None:
                        response[4][command] = center_hz
                        send(response)
                    elif command == "t510_status" and type(value) is int and value == 0 and diagnostics:
                        response[4][command] = diagnostics()
                        send(response)
                    elif command == "regrd" and type(value) is int and status_register:
                        try:
                            response[4][command] = status_register(value)
                        except (ValueError, RuntimeError, OSError):
                            response[5]["errors"] = ["Unsupported or unavailable MaRGA status register"]
                        send(response)
                    elif command == "regstatus" and register_status:
                        response[4][command] = register_status()
                        send(response)
                    elif command == "halt_and_reset" and type(value) is int and value == 0 and reset_idle:
                        legacy_gradient = LegacyGradient()
                        legacy_result = None
                        response[4][command] = reset_idle()
                        send(response)
                    elif scope_prepare is not None and command in ("direct", "init_ocra1", "init_gpa_fhdo", "gpa_fhdo_adc"):
                        response[4][command] = {"direct": -1, "gpa_fhdo_adc": None}.get(command, False)
                        response[5]["errors"] = ["Physical gradient hardware is offline in rf-scope; use init_gpa=False"]
                        send(response)
                    elif command == "direct" and diagnostics:
                        cancel.clear()
                        future = worker.submit(direct_gradient, response, value)
                    elif command in ("init_ocra1", "init_gpa_fhdo", "gpa_fhdo_adc"):
                        cancel.clear()
                        future = worker.submit(gradient_command, response, command, value)
                    else:
                        cancel.clear()
                        if command in ("run_seq", RX8_COMMAND):
                            future = worker.submit(run_request, request)
                        else:
                            send(sequence_reply(request, acquire))
        finally:
            cancel.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", type=ipaddress.IPv4Address, default=ipaddress.IPv4Address("127.0.0.1"))
    parser.add_argument("--client", type=ipaddress.IPv4Address, default=ipaddress.IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--max-bytes", type=int, default=8 * 1024**2)
    parser.add_argument("--max-windows", type=int, default=256)
    parser.add_argument("--scan-timeout", type=float, default=30.0)
    parser.add_argument("--log-file", type=Path, help="also save the UTC console log to this rotating file")
    parser.add_argument("--scope-gradient-timing", action="store_true",
                        help="run RF/ADC timing of gradient programs on rf-scope with physical gradients off")
    parser.add_argument("--bit", type=Path, help="Load and initialize this matched Alpha bitstream")
    parser.add_argument("--vendor-clock-source", type=Path)
    parser.add_argument("--center-hz", type=float)
    parser.add_argument("--gpio-chip", type=Path)
    parser.add_argument("--spi", type=Path)
    bench = parser.add_mutually_exclusive_group()
    bench.add_argument("--bench-rx-only", action="store_true",
                       help="Accept only the fixed short eight-channel receive test")
    bench.add_argument("--bench-tx-only", action="store_true",
                       help="Accept only the fixed isolated DAC0 carrier burst")
    bench.add_argument("--bench-tx-pair", nargs="?", const=1, type=int, choices=range(1, 8),
                       help="Fixed scope burst on DAC0 and the chosen partner (default DAC1)")
    bench.add_argument("--bench-tx01-low", action="store_true",
                       help="Fixed in-phase DAC0 + DAC1 burst, I=2048 on both channels")
    bench.add_argument("--bench-tx-iq07", action="store_true",
                       help="Allow the three fixed amplitude/phase comparison bursts on DAC0 + DAC7")
    bench.add_argument("--bench-pair-programmable", type=int, choices=range(1, 8), metavar="N",
                       help="Bounded single pulses on DAC0 + DAC N, using the matching scope image")
    bench.add_argument("--fid-scope", action="store_true",
                       help="Run the full released FID on the isolated DAC scope image")
    bench.add_argument("--rf-scope", action="store_true",
                       help="Internally timed RF/ADC sequences on the isolated DAC0/DAC1 image; J24 disconnected")
    args = parser.parse_args()
    if args.scope_gradient_timing and not args.rf_scope:
        parser.error("--scope-gradient-timing requires --rf-scope")
    if not math.isfinite(args.scan_timeout) or args.scan_timeout <= 0:
        parser.error("--scan-timeout must be finite and positive")
    configure_logging(args.log_file)
    from host.alpha_bench_tx import (PAIR_IQ_SETTINGS, TX0_BENCH_BITSTREAM, TX0_BENCH_CENTER_HZ,
                                     TX0_BENCH_IDENTITY, TX01_I, TX01_LOW_I, TX07_IQ_IDENTITY,
                                     pair_profile, transmit_once_program)

    tx_bench_bit = args.bit is not None and args.bit.name == TX0_BENCH_BITSTREAM
    if tx_bench_bit and not args.bench_tx_only:
        parser.error("The DAC0 bench bitstream requires --bench-tx-only")
    pair_images = {pair_profile(n)[0]: n for n in range(1, 8)}
    image_partner = pair_images.get(args.bit.name) if args.bit is not None else None
    partner = 7 if args.bench_tx_iq07 else args.bench_tx_pair
    if args.bench_pair_programmable is not None:
        partner = args.bench_pair_programmable
    if args.bench_tx01_low or args.fid_scope or args.rf_scope:
        partner = 1
    if partner != image_partner:
        parser.error("The requested DAC partner must match the loaded scope image")
    bench_programs = None
    program_validator = None
    scope_prepare = None
    identity = "hardware"
    if args.bench_rx_only:
        if args.bit is None or args.bit.name != "t510_alpha_rx8_bench_only.bit":
            parser.error("--bench-rx-only requires the dedicated bare-board bitstream")
        from host.alpha_bench_rx import receive_only_program

        bench_programs = (receive_only_program(),)
    elif args.bench_tx_only:
        if not tx_bench_bit or args.center_hz != TX0_BENCH_CENTER_HZ:
            parser.error("--bench-tx-only requires the dedicated DAC0 bitstream at 400.228300 MHz")
        bench_programs = (transmit_once_program(),)
        identity = TX0_BENCH_IDENTITY
    elif partner is not None:
        if args.center_hz != TX0_BENCH_CENTER_HZ:
            parser.error("The paired DAC test requires 400.228300 MHz")
        if args.fid_scope or args.rf_scope:
            from host import alpha_fid_scope
            try:
                alpha_fid_scope.check_image(args.bit)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            if args.rf_scope:
                from host.alpha_rf_scope import prepare_program
                scope_prepare = partial(prepare_program, timeout_s=args.scan_timeout,
                                        gradient_timing=args.scope_gradient_timing)
            else:
                program_validator = alpha_fid_scope.permits_program
                program_error = "FID scope accepts only the complete released fid.seq program"
                identity = alpha_fid_scope.IDENTITY
        elif args.bench_pair_programmable is not None:
            from host.alpha_pair_pulse import identity as pulse_identity, permits_program
            program_validator = permits_program
            program_error = "This server accepts only bounded, single-shot paired pulses"
            identity = pulse_identity(partner)
        else:
            settings = PAIR_IQ_SETTINGS if args.bench_tx_iq07 else ("reference",)
            amplitude = TX01_LOW_I if args.bench_tx01_low else TX01_I
            bench_programs = tuple(transmit_once_program(paired=True, setting=name, pair_amplitude=amplitude)
                                   for name in settings)
            identity = TX07_IQ_IDENTITY if args.bench_tx_iq07 else pair_profile(partner, amplitude)[1]
    setup = (args.bit, args.vendor_clock_source, args.center_hz, args.gpio_chip, args.spi)
    initialize = None
    if any(value is not None for value in setup):
        if any(value is None for value in setup):
            parser.error("Board initialization requires --bit --vendor-clock-source --center-hz --gpio-chip --spi")
        initialize = lambda stack: initialize_board(stack, *setup)
    profile = "rf-scope" if args.rf_scope else identity
    LOG.info("SERVER_START profile=%s listen=%s:%d allowed_client=%s", profile, args.listen, args.port, args.client)
    with socket.create_server((str(args.listen), args.port), backlog=1) as server:
        with linux_alpha(max_windows=args.max_windows, initialize=initialize) as session:
            center_hz = float(CENTER_FILE.read_text(encoding="ascii"))
            if not 1e6 <= center_hz < 2457.6e6:
                raise RuntimeError("Missing or invalid RFDC startup frequency")
            def diagnostics():
                result = {**session.diagnostics(), "sequence_limits": {
                    "max_bytes": args.max_bytes, "max_windows": args.max_windows,
                    "timeout_s": args.scan_timeout, "max_program_bytes": MAX_SEQUENCE_BYTES,
                }}
                if args.rf_scope:
                    result.update(profile=profile, physical_gradients=False, external_interlock_required=False,
                                  physical_tx_gate=False, gradient_timing=args.scope_gradient_timing)
                return result

            def acquire(program, *, cancelled):
                if bench_programs is not None and program not in bench_programs:
                    raise RuntimeError("This bare-board server accepts only its fixed test sequence")
                if program_validator is not None and not program_validator(program):
                    raise RuntimeError(program_error)
                return session.run(program, cancelled=cancelled, authorized=True, max_bytes=args.max_bytes,
                                   timeout_s=args.scan_timeout, include_rx1=True)

            if args.rf_scope:
                initial = diagnostics()
                if (initial.get("design_id") != 0x54353130 or initial.get("abi") != 0x20000
                        or initial.get("faults") != 0 or initial.get("armed_request") != False
                        or initial.get("status", 0) & 0x98 != 0x98):
                    raise RuntimeError(f"rf-scope did not reach idle/ready: {initial}")
            LOG.info("SERVER_READY profile=%s listen=%s:%d allowed_client=%s image=%s center_hz=%.0f gradient_timing=%s",
                     profile, args.listen, server.getsockname()[1], args.client, args.bit, center_hz, args.scope_gradient_timing)
            while True:
                connection, peer = server.accept()
                with connection:
                    source = f"{peer[0]}:{peer[1]}"
                    if peer[0] != str(args.client):
                        LOG.warning("PEER_REJECTED peer=%s allowed_client=%s", source, args.client)
                        continue
                    LOG.info("CONNECTED peer=%s profile=%s", source, profile)
                    try:
                        serve_connection(connection, acquire, identity=identity, center_hz=center_hz,
                                         diagnostics=diagnostics, peer=source, scope_prepare=scope_prepare,
                                         status_register=session.read_status_register,
                                         register_status=session.register_status, reset_idle=session.reset_idle)
                    except (OSError, ValueError, msgpack.UnpackException) as error:
                        LOG.warning("CONNECTION_ERROR peer=%s reason=%r", source, str(error))
                    finally:
                        LOG.info("DISCONNECTED peer=%s", source)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOG.info("SERVER_STOP operator interrupt")
    except Exception:
        LOG.exception("SERVER_FAILED")
        raise
