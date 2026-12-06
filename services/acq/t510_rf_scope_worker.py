"""Fresh-process adapter using the reviewed T510 package's compiler and wire helpers."""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import socket
import sys

# -I omits the script directory; this local import is intentional. The T510
# package is inserted only in this child, never the main console interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t510_rf_scope as bridge


def verify_rf_only_program(program, meta):
    from host.alpha_rf_scope import prepare_program
    bridge.validate_compilation(meta, program)
    # The reviewed server uses this same preflight. The gradient-disabled
    # check is mandatory even if the server advertises masked gradient timing.
    # No gradient events and no rewritten words may pass either policy.
    for timing in (False, True):
        checked = prepare_program(program, timeout_s=30, gradient_timing=timing)
        bridge.require(checked.program == program and not checked.has_gradient_transactions
                       and checked.gradient_words_masked == 0,
                       'RF-only server preflight would change program or permit gradient transactions')


def run_board(exp, args, meta, runner, stop):
    # Check the precise byte payload run_shared_rx8 will send, not just metadata.
    bridge.require(exp._seq_compiled is True, 'FID must already be compiled')
    verify_rf_only_program(exp._machine_code.astype('<u4', copy=False).tobytes(), meta)
    # Same command/check/capture primitives as runner.acquire_board, plus the
    # stronger RF-only status contract on the SAME connected socket before send.
    with socket.create_connection((bridge.HOST, bridge.PORT), timeout=10) as wire:
        unpack = runner.msgpack.Unpacker(raw=False)
        identity = runner.command(wire, unpack, 0, 'are_you_real', 0)
        bridge.require(identity == 'hardware', 'Expected hardware service')
        before = runner.command(wire, unpack, 1, 't510_status', 0)
        bridge.validate_status(before)
        print(f"T510_RF_SCOPE status before: profile={before['profile']}; "
              f"gradient_timing={before['gradient_timing']}; physical_gradients=False; faults=0",
              flush=True)
        runner.check_idle(before, bridge.IMAGE)
        center = runner.command(wire, unpack, 2, 'rf_center_hz', 0)
        bridge.require(type(center) in (int,float) and abs(center-bridge.CENTER_HZ) <= .5,
                       'RF center differs from released bench profile')
        limits = before.get('sequence_limits', {})
        runner.check_limits(meta, limits)
        bridge.require(0 < limits['timeout_s'] <= 30, 'Unexpected board timeout limit')
        wire.settimeout(limits['timeout_s'] + 15)
        bridge.require(not stop.exists() and not stop.is_symlink(), 'Cancelled before shot')
        # Exactly one run_seq_rx8 via the bundled client; no init/reset or gradient command.
        print(f"T510_RF_SCOPE submitting one run_seq_rx8; source={meta.get('sequence_origin', 'released_t510_fid')}; "
              f"program_sha256={meta['program_sha256']}; words={meta['program_words']}", flush=True)
        rx, offsets = runner.run_capture(exp, wire, meta, False)
        after = runner.command(wire, unpack, 4, 't510_status', 0)
        bridge.validate_status(after)
        print(f"T510_RF_SCOPE status after: profile={after['profile']}; "
              f"gradient_timing={after['gradient_timing']}; physical_gradients=False; faults=0",
              flush=True)
        runner.check_idle(after, bridge.IMAGE)
        bridge.require(after.get('program_words_loaded') == 47, 'Unexpected loaded program size')
        meta.update(board=bridge.HOST, board_identity=identity, status_before=before, status_after=after,
                    board_profile='rf-scope', physical_gradients=False, spatial_encoding=False,
                    bench_gradient_timing=False)
        return rx, offsets


def execute(package, source, stage, stop, mode, generated=False, source_sha=None):
    import numpy as np
    bridge.require(mode in ('board','simulate'), 'Invalid worker mode')
    bridge.check_package(package)
    content = source.read_bytes()
    execution_sha = hashlib.sha256(content).hexdigest()
    if generated:
        bridge.require(execution_sha == source_sha and execution_sha != bridge.FID_SHA,
                       'Generated source hash mismatch')
        # The console root is needed only for the modern recipe and parser.
        # Restore the search path BEFORE loading the bundled T510 client:
        # its namespace package sequences/ would otherwise lose to the
        # console's regular sequences package, even at a higher path priority.
        saved_path = sys.path[:]
        try:
            sys.path.insert(0, str(bridge.CONSOLE))
            from sequence_backend.t510_fid import lower_bytes, ORIGIN, RF_US, RF_HZ
            compat = lower_bytes(content)
        finally:
            sys.path[:] = saved_path
        bridge.require(hashlib.sha256(compat).hexdigest() == bridge.GENERATED_LEGACY_SHA,
                       'Unexpected lowered FID')
        input_source = stage/'t510_execution.seq'
        with input_source.open('xb') as f: f.write(compat)
    else:
        bridge.require(execution_sha == bridge.FID_SHA, 'Unexpected released FID source')
        input_source = source
    bridge.require(not stop.exists() and not stop.is_symlink(), 'Cancelled before compile')
    sys.path.insert(0, str(package))
    from bench import run_mri_sequence as runner
    args = SimpleNamespace(sequence=input_source, group=package/'group', rf_max_hz=5000,
                           grad_max_hz_m=1e7, gx_max_hz_m=None, gy_max_hz_m=None,
                           gz_max_hz_m=None, tx_warmup_us=0, center_hz=bridge.CENTER_HZ)
    exp, program, meta = runner.compile_sequence(args)
    if generated:
        meta.update(sequence_origin=ORIGIN, execution_sha256=execution_sha,
                    pulseq_format='1.5.0', transport_pulseq_format='1.3.0',
                    rf_pulse_us=RF_US, rf_amplitude_hz=RF_HZ)
    else:
        meta.update(sequence_origin='released_t510_fid', execution_sha256=execution_sha,
                    pulseq_format='1.3.0', transport_pulseq_format='1.3.0',
                    rf_pulse_us=20, rf_amplitude_hz=312.5)
    verify_rf_only_program(program, meta)
    meta.update(mode=mode, created_utc=datetime.now(timezone.utc).isoformat())
    with (stage/'machine_code.bin').open('xb') as f: f.write(program)
    bridge.require(not stop.exists() and not stop.is_symlink(), 'Cancelled before execution')
    if mode == 'board':
        rx, offsets = run_board(exp, args, meta, runner, stop)
    else:
        rx, offsets = runner.simulate(exp, program, meta, False)
    meta['rx_shape'] = list(rx.shape)
    with (stage/'capture.npz').open('xb') as f:
        np.savez(f, rx=rx, window_offsets=offsets, metadata=json.dumps(meta, allow_nan=False))
    bridge.read_capture(stage/'capture.npz', stage/'machine_code.bin', mode)
    print(json.dumps(meta, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    if len(sys.argv) not in (6,8) or (len(sys.argv)==8 and sys.argv[6]!='generated'):
        raise SystemExit('Internal worker: package source stage stop mode [generated source_sha]')
    execute(*(Path(x).resolve() for x in sys.argv[1:5]), sys.argv[5],
            generated=len(sys.argv)==8, source_sha=sys.argv[7] if len(sys.argv)==8 else None)
