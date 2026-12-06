"""Compile a Pulseq 1.3 acquisition for T510, or run one explicitly selected shot.

The default compiles locally. --simulate exercises the group client and real
server parser with deterministic synthetic I/Q. --board HOST --fire acquires
from the OCRA1 stream image. All acquisition files use the same NPZ layout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import warnings
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.experiment_tx_rx import CLOCK_MHZ, load_client
from host.alpha_bench_rx import command
from host.alpha_dma_session import AlphaCapture
from host.alpha_rf_scope import verify_gate_timing
from host.alpha_server import serve_connection
from host.marga_access import MAX_SEQUENCE_BYTES
from host.mri4all_compat import run_shared_rx8
import msgpack


RECORD_WIDTHS = {"BLOCKS": (7, 8), "RF": (7,), "ADC": (6,), "TRAP": (5, 6),
                 "GRADIENTS": (3, 4), "DELAYS": (2,)}


def inspect_source(source):
    """Reject records the pinned interpreter would otherwise skip silently."""
    versions = {}
    seen = {}
    section = None
    for line_no, line in enumerate(source.splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            if section not in {*RECORD_WIDTHS, "VERSION", "SHAPES", "DEFINITIONS", "EXTENSIONS"}:
                raise ValueError(f"Unsupported Pulseq section {line} at line {line_no}")
            if section in seen:
                raise ValueError(f"Duplicate section {line}")
            seen[section] = set()
            continue
        fields = line.split()
        if section == "VERSION":
            if len(fields) != 2 or fields[0] in versions:
                raise ValueError(f"Invalid version at line {line_no}")
            versions[fields[0]] = int(fields[1])
        elif section in RECORD_WIDTHS:
            if len(fields) not in RECORD_WIDTHS[section] or not all(math.isfinite(float(x)) for x in fields):
                raise ValueError(f"Invalid {section} record at line {line_no}")
            key = int(fields[0])
            if key <= 0 or key in seen[section]:
                raise ValueError(f"Invalid or duplicate {section} ID {key}")
            seen[section].add(key)
            if section == "BLOCKS" and len(fields) == 8 and int(fields[-1]):
                raise ValueError(f"Unsupported Pulseq block extension at line {line_no}")
            if section == "ADC" and (int(fields[1]) < 1 or float(fields[2]) <= 0 or int(fields[3]) < 0):
                raise ValueError(f"Invalid ADC at line {line_no}")
            timing = {"BLOCKS": fields[1:], "RF": fields[4:5], "GRADIENTS": fields[3:],
                      "TRAP": fields[2:], "DELAYS": fields[1:]}.get(section, ())
            if any(float(value) < 0 for value in timing):
                raise ValueError(f"Negative time or event ID at line {line_no}")
        elif section == "DEFINITIONS":
            if fields[0] in {"rx_t", "readout_number"}:
                raise ValueError(f"Reserved definition {fields[0]}")
            if fields[0] in {"tx_t", "grad_t", "tx_warmup"}:
                if len(fields) != 2 or not math.isfinite(float(fields[1])) or float(fields[1]) < 0 or (
                        fields[0] != "tx_warmup" and float(fields[1]) == 0):
                    raise ValueError(f"Invalid raster or gate setting at line {line_no}")
        elif section != "SHAPES":
            raise ValueError(f"Unsupported content at line {line_no}: {line[:80]}")
    if (versions.get("major"), versions.get("minor")) != (1, 3):
        raise ValueError("The group interpreter supports Pulseq 1.3.x block and event layouts")
    if seen.get("GRADIENTS", set()) & seen.get("TRAP", set()):
        raise ValueError("Trapezoid and arbitrary gradient IDs must be distinct")
    if not seen.get("ADC") or not seen.get("BLOCKS"):
        raise ValueError("Expected at least one acquisition block and ADC event")


def interpreter_source(source):
    """Translate explicit Pulseq raster definitions in seconds to the group's us."""
    aliases = {"RadiofrequencyRasterTime": "tx_t", "GradientRasterTime": "grad_t"}
    rasters = {}
    lines = []
    section = ""
    for line in source.splitlines():
        text = line.partition("#")[0].strip()
        if text.startswith("["):
            section = text
        fields = text.split()
        if section == "[DEFINITIONS]" and fields and fields[0] in {*aliases, "tx_t", "grad_t"}:
            if len(fields) != 2:
                raise ValueError(f"Expected a single raster value in {text}")
            key = aliases.get(fields[0], fields[0])
            value = float(fields[1]) * (1e6 if fields[0] in aliases else 1.0)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid raster definition {text}")
            if key in rasters and not math.isclose(value, rasters[key], rel_tol=1e-12):
                raise ValueError(f"Conflicting definitions of {key}")
            rasters[key] = value
            line = f"{key} {value:.17g}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def interpreter_class():
    from external.flocra_pulseq.interpreter import PSInterpreter

    class Interpreter(PSInterpreter):
        def _warning_if(self, condition, message):
            # The legacy reader applies float equality to microseconds and
            # even treats BLOCKS.delay (an event ID) as a time. Experiment
            # rounds the actual schedule, which is checked again as bytecode.
            if "clk_t" in message and message.startswith(("tx_t ", "grad_t ", "Event delay ", "Delay event ", "Dwell time ")):
                return
            super()._warning_if(condition, message)

        def _error_if(self, condition, message):
            if condition:
                raise ValueError(message)

        def _read_shapes(self, stream):
            # Group decoder clips negative gradient lobes. Pulseq 1.3 stores
            # derivatives with repeated pairs followed by an extra run length.
            def read_line():
                while True:
                    raw = stream.readline()
                    if not raw or self._simplify(raw):
                        return raw
            line = read_line()
            while line and not line.lstrip().startswith("["):
                pair = self._simplify(line).split()
                length = self._simplify(read_line()).split()
                if len(pair) != 2 or pair[0].lower() != "shape_id" or len(length) != 2 or length[0].lower() != "num_samples":
                    raise ValueError("Expected shape_id followed by num_samples")
                key, count = int(pair[1]), int(length[1])
                if key <= 0 or key in self._shapes or count <= 0:
                    raise ValueError(f"Invalid Pulseq shape {key}, length {count}")
                delta = np.empty(count)
                i, previous = 0, None
                while i < count:
                    value = float(self._simplify(read_line()))
                    repeat = 1
                    if value == previous:
                        extra = float(self._simplify(read_line()))
                        if not extra.is_integer() or extra < 0:
                            raise ValueError(f"Invalid repeat count in shape {key}")
                        repeat += int(extra)
                        previous = None
                    else:
                        previous = value
                    if not math.isfinite(value) or i + repeat > count:
                        raise ValueError(f"Invalid samples in shape {key}")
                    delta[i:i + repeat] = value
                    i += repeat
                self._shapes[key] = np.cumsum(delta)
                line = read_line()
            return self._simplify(line)
    return Interpreter


def compile_sequence(args):
    if not __debug__:
        raise ValueError("The pinned MaRCoS compiler requires Python without -O")
    path = args.sequence.resolve()
    content = path.read_bytes()
    source = content.decode("utf-8-sig")
    inspect_source(source)
    client = load_client(args.group)
    with tempfile.TemporaryDirectory() as scratch:
        # Interpret the same bytes we inspected and hashed, even if another
        # process edits the input while compilation is in progress.
        seq = Path(scratch) / "input.seq"
        seq.write_text(interpreter_source(source), encoding="utf-8")
        # The pinned interpreter configures the application's root file logger.
        # Preserve the caller's logging configuration, including on Windows.
        with patch.object(logging, "basicConfig"):
            ps = interpreter_class()(rf_center=0, rf_amp_max=args.rf_max_hz, grad_max=args.grad_max_hz_m,
                                     gx_max=args.gx_max_hz_m, gy_max=args.gy_max_hz_m, gz_max=args.gz_max_hz_m,
                                     tx_t=1, grad_t=10, tx_warmup=args.tx_warmup_us)
        schedule, params = ps.interpret(str(seq))
    dwell = params["rx_t"]
    # The interpreter enforces a common dwell for every ADC event.
    requested_dwell_us = next(iter(ps._adc_events.values()))["dwell"] / 1000
    lo_hz = ps._rf_center
    if not math.isfinite(lo_hz) or abs(lo_hz) >= CLOCK_MHZ * 5e5:
        raise ValueError("Requested digital LO offset is outside the sequencer Nyquist interval")
    counts, phases = [], []
    for block in ps._blocks.values():
        if block["adc"]:
            event = ps._adc_events[block["adc"]]
            counts.append(int(event["num"]))
            phases.append(float(event["phase"]))
    if not counts or sum(counts) != params["readout_number"]:
        raise ValueError("No usable acquisition or inconsistent Pulseq readout count")
    for name, (times, values) in schedule.items():
        if not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(times < 0) or np.any(np.diff(times) < 0):
            raise ValueError(f"Invalid schedule in {name}")
    times, gates = schedule["rx0_en"]
    edges = np.diff(gates, prepend=0)
    starts, stops = times[edges == 1], times[edges == -1]
    if len(starts) != len(counts) or len(stops) != len(counts) or not np.allclose(
            (stops - starts) / dwell, counts, rtol=0, atol=1e-5):
        raise ValueError("Adjacent or overlapping ADC windows cannot be packetized independently")
    schedule["rx_gate"] = schedule["rx0_en"]
    # Supply a non-network sentinel for the compile-only client. All socket
    # operations are reserved for the execution stage, after board preflight.
    exp = client(prev_socket=object(), lo_freq=lo_hz / 1e6, rx_t=dwell, set_cic_shift=True,
                 auto_leds=False, init_gpa=False, grad_max_update_rate=0.125)
    grad_active = any(np.any(v) for k, (_, v) in schedule.items() if k.startswith("grad_"))
    if not grad_active:
        # PSInterpreter returns two explicit zero updates for every unused
        # gradient output. OCRA interprets those as real DAC transactions.
        schedule = {k: v for k, v in schedule.items() if not k.startswith("grad_")}
        exp.gradb.bin_config["initial_bufs"][0] = 0
    exp.add_flodict({name: (t + 10, v) for name, (t, v) in schedule.items()})
    from external.marcos_client.marmachine import MarGradWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", MarGradWarning)
        try:
            exp.compile()
        except MarGradWarning as err:
            raise ValueError(f"Gradient raster exceeds OCRA1 update bandwidth: {err}") from err
    if not grad_active:
        silence_gradient_preamble(exp._machine_code)
    program = exp._machine_code.astype("<u4", copy=False).tobytes()
    if len(program) > MAX_SEQUENCE_BYTES:
        raise ValueError("Compiled program exceeds the T510 instruction limit")
    max_gate, ticks = verify_gate_timing(program)
    metadata = dict(sequence=path.name, sequence_sha256=hashlib.sha256(content).hexdigest(),
                    sequencer_clock_mhz=CLOCK_MHZ,
                    longest_tx_gate_ticks=max_gate, compiled_duration_us=ticks / CLOCK_MHZ,
                    program_sha256=hashlib.sha256(program).hexdigest(), program_words=len(program) // 4,
                    center_hz=args.center_hz, digital_offset_hz=lo_hz, rf_hz=args.center_hz + lo_hz,
                    rf_max_hz=args.rf_max_hz, grad_max_hz_m=args.grad_max_hz_m,
                    gradient_full_scale_hz_m=ps._grad_max,
                    grad_active=grad_active,
                    duration_us=float(max(t[-1] for t, _ in schedule.values())),
                    client_lead_us=10 + exp._initial_wait, dwell_us=float(dwell),
                    requested_dwell_us=requested_dwell_us,
                    tx_raster_us=ps._tx_t, grad_raster_us=ps._grad_t, tx_warmup_us=ps._tx_warmup,
                    window_samples=counts, window_start_us=starts.tolist(), adc_phase_rad=phases,
                    rx_phase_convention="complex I+jQ multiplied by exp(-j*adc_phase_rad) per window")
    return exp, program, metadata


def silence_gradient_preamble(words):
    # The pinned compiler always initializes each MaRGA buffer once. Even a
    # data word of zero strobes the OCRA serializer. Preserve instruction timing
    # with one-cycle NOPs for those two writes; retain explicit GRAD_CTRL off.
    for op in (0x80, 0x81, 0x82):
        indices = np.flatnonzero(words >> 24 == op)
        if len(indices) != 1 or indices[0] >= 17 or int(words[indices[0]]) & 0xffff:
            raise ValueError("Unexpected gradient instruction in an RF-only sequence")
        if op != 0x80:
            words[indices[0]] = 0


def run_capture(exp, wire, meta, rx0):
    exp._s = wire
    counts = meta["window_samples"]
    if rx0:
        response, status = exp.run()
        if status.get("errors") or "rx0" not in response:
            raise RuntimeError(f"Standard MaRCoS run_seq failed: {status}")
        rx = np.asarray(response["rx0"])[None, :]
    else:
        rx, _ = run_shared_rx8(exp, expected_windows=counts)
    if rx.shape != (1 if rx0 else 8, sum(counts)):
        raise RuntimeError(f"Unexpected readout shape {rx.shape}")
    offsets = np.cumsum([0, *counts], dtype=np.int64)
    for start, stop, phase in zip(offsets[:-1], offsets[1:], meta["adc_phase_rad"]):
        if phase:
            rx[:, start:stop] *= np.exp(-1j * phase)
    meta["dma_windows_verified"] = not rx0
    return rx, offsets


def simulate(exp, program, meta, rx0):
    from bench.gre_phantom import matches_sequence, phantom_rx8

    model_phantom = matches_sequence(meta["sequence_sha256"])
    meta["simulation_model"] = "cartesian_point_phantom" if model_phantom else "synthetic_channel_pattern"

    def acquire(sent, *, cancelled):
        if cancelled() or sent != program:
            raise RuntimeError("Offline wire received an unexpected sequence")
        counts = meta["window_samples"]
        if model_phantom:
            raw = phantom_rx8(meta["sequence_sha256"])
        else:
            raw = np.empty((sum(counts), 8, 2), dtype=np.int32)
            sample = np.arange(sum(counts), dtype=np.int32)[:, None]
            raw[:, :, 0] = sample % 16384 + np.arange(8) + 1
            raw[:, :, 1] = -raw[:, :, 0]
        return AlphaCapture(raw, np.empty((0, 2), dtype=np.int32), tuple(counts))

    def serve(sock):
        with sock:
            serve_connection(sock, acquire, identity="simulation")

    read, write = socket.socketpair()
    read.settimeout(10)
    with ThreadPoolExecutor(max_workers=1) as pool, read, write:
        task = pool.submit(serve, write)
        try:
            return run_capture(exp, read, meta, rx0)
        finally:
            read.close()
            task.result(timeout=10)


def check_idle(status, image="t510_alpha_ocra1_stream.bit"):
    if (status.get("abi") != 0x20000 or status.get("faults") != 0
            or status.get("armed_request") != False or status.get("status", 0) & 0x98 != 0x98
            or status.get("startup_clocks", {}).get("image") != image):
        raise RuntimeError(f"Expected idle {image} with RFDC ready and run permission active: {status}")


def check_limits(meta, limits):
    required = {"max_bytes": sum(meta["window_samples"]) * 64,
                "max_windows": len(meta["window_samples"]), "max_program_bytes": meta["program_words"] * 4,
                "timeout_s": max(meta["duration_us"] + meta["client_lead_us"], meta["compiled_duration_us"]) / 1e6}
    for key, demand in required.items():
        if key not in limits or not math.isfinite(limits[key]) or limits[key] < demand:
            raise ValueError(f"Sequence needs {key} >= {demand}, server reports {limits.get(key)}")


def acquire_board(exp, args, meta, *, before_capture=None):
    identity, image = "hardware", "t510_alpha_ocra1_stream.bit"
    rf_scope = getattr(args, "rf_scope", False)
    if rf_scope:
        from host.alpha_fid_scope import IMAGE
        image = IMAGE
    if getattr(args, "fid_scope", False):
        from host import alpha_fid_scope
        if meta["program_sha256"] != alpha_fid_scope.PROGRAM_SHA256:
            raise ValueError("FID scope accepts only the complete released fid.seq program")
        identity, image = alpha_fid_scope.IDENTITY, alpha_fid_scope.IMAGE
    with socket.create_connection((args.board, args.port), timeout=10) as wire:
        unpack = msgpack.Unpacker(raw=False)
        actual = command(wire, unpack, 0, "are_you_real", 0)
        if actual != identity:
            raise RuntimeError(f"Expected T510 service {identity!r}; board reports {actual!r}")
        before = command(wire, unpack, 1, "t510_status", 0)
        if rf_scope and (before.get("profile") != "rf-scope" or before.get("physical_gradients") is not False
                         or before.get("design_id") != 0x54353130):
            raise RuntimeError("Expected the isolated rf-scope server; verify the service on the board")
        check_idle(before, image)
        center = command(wire, unpack, 2, "rf_center_hz", 0)
        if not isinstance(center, (int, float)) or not math.isfinite(center) or abs(center - meta["center_hz"]) > 0.5:
            raise ValueError(f"Requested RFDC center {meta['center_hz']} Hz; board reports {center} Hz")
        limits = before.get("sequence_limits", {})
        check_limits(meta, limits)
        wire.settimeout(limits["timeout_s"] + 15)
        if meta["grad_active"]:
            if rf_scope:
                if before.get("gradient_timing") is not True:
                    raise ValueError("This sequence needs gradients. Select bench gradient timing on the board for RF/ADC only.")
            elif command(wire, unpack, 3, "init_ocra1", exp.gradb.spi_div) is not True:
                raise RuntimeError("OCRA1 gradient DAC initialization did not complete")
        if before_capture is not None:
            before_capture()
        rx, offsets = run_capture(exp, wire, meta, args.rx0)
        after = command(wire, unpack, 4, "t510_status", 0)
        check_idle(after, image)
        meta.update(board=args.board, board_identity=identity, status_before=before, status_after=after)
        if rf_scope:
            meta.update(board_profile="rf-scope", physical_gradients=False, spatial_encoding=False,
                        bench_gradient_timing=bool(meta["grad_active"]))
        return rx, offsets


@contextmanager
def new_output(path):
    """Publish a complete new file without ever overwriting another acquisition."""
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".t510-", delete=False) as stream:
        name = Path(stream.name)
    try:
        with name.open("wb") as out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        # Same-directory hard link publishes atomically and fails if the user or
        # another process created the target in the meantime (Linux and NTFS).
        os.link(name, path)
    finally:
        name.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--group", type=Path, default=ROOT / "group", help="bundled MRI4ALL checkout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true", help="use synthetic samples on a local socket pair")
    mode.add_argument("--board", metavar="HOST", help="address of the T510 general server")
    parser.add_argument("--fire", action="store_true", help="execute this sequence once on --board")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--fid-scope", action="store_true", help="use the bare-board FID oscilloscope service")
    profile.add_argument("--rf-scope", action="store_true", help="use the board's RF/ADC bench service with J24 disconnected")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--rx0", action="store_true", help="use the standard MaRCoS single-channel response")
    parser.add_argument("--output", type=Path, help="new .npz containing acquisition, offsets and JSON metadata")
    parser.add_argument("--program-out", type=Path, help="save exact little-endian MaRGA instruction bytes")
    parser.add_argument("--rf-max-hz", type=float, default=5000, help="RF amplitude at digital full scale (Hz)")
    parser.add_argument("--grad-max-hz-m", type=float, default=1e7, help="gradient at digital full scale (Hz/m)")
    for axis in ("gx", "gy", "gz"):
        parser.add_argument(f"--{axis}-max-hz-m", type=float, help=f"override {axis} digital full scale (Hz/m)")
    parser.add_argument("--center-hz", type=float, default=400228300, help="expected board RFDC center (Hz)")
    parser.add_argument("--tx-warmup-us", type=float, default=0,
                        help="TX gate lead (us) for files without a tx_warmup definition")
    args = parser.parse_args(argv)
    if (args.fid_scope or args.rf_scope) and not args.board:
        parser.error("A scope profile selects a real board service and requires --board and --fire")
    if bool(args.board) != args.fire or bool(args.output) != bool(args.board or args.simulate):
        parser.error("use --simulate --output FILE.npz, or --board HOST --fire --output FILE.npz")
    if args.output and (args.output.suffix.lower() != ".npz" or args.output.exists()):
        parser.error("--output must be a new .npz file")
    if args.output and args.program_out and args.output.resolve() == args.program_out.resolve():
        parser.error("program and acquisition outputs require separate paths")
    scales = (args.center_hz, args.grad_max_hz_m, args.rf_max_hz,
              args.gx_max_hz_m, args.gy_max_hz_m, args.gz_max_hz_m)
    if (any(not math.isfinite(x) or x <= 0 for x in scales if x is not None)
            or not math.isfinite(args.tx_warmup_us) or args.tx_warmup_us < 0):
        parser.error("RF center and calibration scales must be finite and positive, TX warmup finite and >= 0")
    # Upstream marcompile prints its gradient type on import. Keep stdout
    # valid JSON so scripts can use the same plan as the operator.
    with redirect_stdout(sys.stderr):
        exp, program, meta = compile_sequence(args)
    meta.update(mode="board" if args.board else "simulate" if args.simulate else "compile",
                created_utc=datetime.now(timezone.utc).isoformat())
    if args.program_out:
        with new_output(args.program_out) as out:
            out.write(program)
    if args.output:
        with new_output(args.output) as out:
            if args.board:
                rx, offsets = acquire_board(exp, args, meta)
            else:
                check_limits(meta, {"max_program_bytes": MAX_SEQUENCE_BYTES, "max_bytes": 8 * 1024**2,
                                    "timeout_s": float(sys.maxsize), "max_windows": sys.maxsize})
                rx, offsets = simulate(exp, program, meta, args.rx0)
            meta["rx_shape"] = list(rx.shape)
            np.savez(out, rx=rx, window_offsets=offsets, metadata=json.dumps(meta, allow_nan=False))
    print(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"T510 sequence error: {exc}")
