"""MRI4ALL bridge for the released, isolated T510 FID bench shot.

No imports from the bundled OCRA1 client in the console process. No general
imaging admission. The worker compiles the exact tested source and uses the
bundled acquisition path in a fresh interpreter.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import numpy as np

CONSOLE = Path(__file__).resolve().parents[2]
PACKAGE = CONSOLE / 'T510_MRI4ALL_RF_scope'
WORKER = Path(__file__).with_name('t510_rf_scope_worker.py')
MANIFEST = Path(__file__).with_name('t510_rf_scope_manifest.json')
HOST = '192.168.2.99'
PORT = 11111
FID_SHA = '2da067846bb2df290e72ce164e3864e43c9a206ceacf5b7692884fe9b7582596'
PROGRAM_SHA = '3bdbf5405937d401b4eab99775644488cf3e0ac8574cbb5d7e2ddc0f49850f1c'
# The second fingerprint was independently generated from MRI4ALL's 10 us
# recipe and compiled with the reviewed T510 package. Not an arbitrary input.
GENERATED_LEGACY_SHA = '8bfdf5d776b51d27de1566a96cdc122fbfbac20df83036b6e9e3282134c23231'
GENERATED_PROGRAM_SHA = '0e3af68afe1012f6f2b99ffbf5990706d79464b8881af7d251084818f2f6a903'
GENERATED_ORIGIN = 'mri4all_generated_pypulseq_1_5'
IMAGE = 't510_alpha_tx01_bench_only.bit'
CENTER_HZ = 400228300


class BenchError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise BenchError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_package(root=None):
    root = Path(PACKAGE if root is None else root)
    expected = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for name, sha in expected.items():
        p = root / name
        require(p.is_file() and not p.is_symlink() and digest(p) == sha,
                'T510 package differs from reviewed source: ' + name)
    # Detect added Python modules that could change the standalone imports.
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*.py')
              if not any(part.startswith('.') or part in ('__pycache__', 'venv')
                         for part in p.relative_to(root).parts)}
    require(actual == {p for p in expected if p.endswith('.py')},
            'T510 package Python source inventory changed; review before execution')
    require(digest(root/'sequences/fid.seq') == FID_SHA, 'Unexpected FID source')
    return root


def check_parameters(parameters):
    require(type(parameters) is dict and set(parameters) == {'run_on_board', 'confirm_bench'}
            and all(type(v) is bool for v in parameters.values()), 'Invalid bench parameters')
    require(not parameters['run_on_board'] or parameters['confirm_bench'],
            'Confirm disconnected external equipment and authorized bench operation')
    require(parameters['run_on_board'] or not parameters['confirm_bench'],
            'Confirmation is only for a real bench shot')
    return 'board' if parameters['run_on_board'] else 'simulate'


def check_config(cfg):
    require(cfg.hardware_simulation == 'False', 'Hardware Simulation must be False for a real shot')
    require(cfg.scanner_ip == HOST, 'Scanner IP must match the reviewed T510: '+HOST)


def stopped(root):
    p = Path(root)/'STOP'
    return p.exists() or p.is_symlink()


def validate_compilation(meta, program):
    source_sha = meta.get('sequence_sha256')
    if source_sha == FID_SHA:
        expected_program, gate_ticks = PROGRAM_SHA, 2703
        require(meta.get('sequence_origin', 'released_t510_fid') == 'released_t510_fid',
                'Released FID origin mismatch')
    elif source_sha == GENERATED_LEGACY_SHA:
        expected_program, gate_ticks = GENERATED_PROGRAM_SHA, 1475
        require(meta.get('sequence_origin') == GENERATED_ORIGIN and meta.get('pulseq_format') == '1.5.0'
                and isinstance(meta.get('execution_sha256'), str)
                and len(meta['execution_sha256']) == 64
                and all(c in '0123456789abcdef' for c in meta['execution_sha256'])
                and meta.get('rf_pulse_us') == 10 and meta.get('rf_amplitude_hz') == 312.5,
                'Generated FID provenance mismatch')
    else:
        raise BenchError('FID source fingerprint differs from either approved recipe')
    require(len(program) == 47*4 and hashlib.sha256(program).hexdigest() == expected_program
            and meta.get('program_sha256') == expected_program and meta.get('program_words') == 47,
            'Compiled machine code differs from its approved 47-word FID')
    require(meta.get('grad_active') is False and meta.get('window_samples') == [512]
            and meta.get('adc_phase_rad') == [0.0] and meta.get('digital_offset_hz') == 0
            and meta.get('center_hz') == CENTER_HZ and meta.get('sequencer_clock_mhz') == 122.88
            and meta.get('longest_tx_gate_ticks') == gate_ticks
            and meta.get('window_start_us') == [270.0]
            and np.isclose(meta.get('dwell_us', np.nan), 15.625, rtol=0, atol=1e-10),
            'Unexpected compiled FID parameters')


def validate_status(status):
    # gradient_timing describes an optional RF-scope server capability,
    # not physical gradient output. Only explicitly reported booleans are
    # accepted. The worker independently pins and checks the actual program
    # under BOTH timing policies; it cannot submit a gradient transaction.
    require(isinstance(status, dict), 'T510 status must be a mapping')
    def expect(name, actual, expected):
        require(type(actual) is type(expected) and actual == expected,
                f'T510 status {name}: expected {expected!r}, got {actual!r}')
    expect('profile', status.get('profile'), 'rf-scope')
    expect('design_id', status.get('design_id'), 0x54353130)
    expect('abi', status.get('abi'), 0x20000)
    expect('faults', status.get('faults'), 0)
    expect('armed_request', status.get('armed_request'), False)
    bits = status.get('status')
    require(type(bits) is int and bits & 0x98 == 0x98,
            f'T510 status ready/permission bits missing: {bits!r}')
    clocks = status.get('startup_clocks')
    require(isinstance(clocks, dict), 'T510 status startup_clocks missing or invalid')
    expect('startup_clocks.image', clocks.get('image'), IMAGE)
    for key in ('physical_gradients', 'physical_tx_gate', 'external_interlock_required'):
        expect(key, status.get(key), False)
    require(type(status.get('gradient_timing')) is bool,
            f"T510 status gradient_timing must be explicit boolean; got {status.get('gradient_timing')!r}")


def read_capture(path, program_path, mode):
    # NPZ is generated locally by the reviewed worker; never allow pickle.
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {'rx', 'window_offsets', 'metadata'}, 'Unexpected capture fields')
        rx = data['rx']; offsets = data['window_offsets']
        meta = json.loads(str(data['metadata'].item()))
    require(rx.shape == (8,512) and rx.dtype.kind == 'c' and np.isfinite(rx).all(), 'Invalid RX8 data')
    require(offsets.dtype.kind in 'iu' and np.array_equal(offsets, [0,512]), 'Invalid DMA window offsets')
    require(meta.get('mode') == mode and meta.get('rx_shape') == [8,512]
            and meta.get('dma_windows_verified') is True, 'Capture provenance or window verification failed')
    validate_compilation(meta, Path(program_path).read_bytes())
    if mode == 'board':
        require(meta.get('board') == HOST and meta.get('board_identity') == 'hardware'
                and meta.get('board_profile') == 'rf-scope' and meta.get('physical_gradients') is False
                and meta.get('spatial_encoding') is False and meta.get('bench_gradient_timing') is False,
                'Unexpected board capture provenance')
        validate_status(meta.get('status_before')); validate_status(meta.get('status_after'))
        require(meta['status_after'].get('program_words_loaded') == 47, 'Unexpected loaded program size')
    else:
        require(mode == 'simulate' and meta.get('simulation_model') == 'synthetic_channel_pattern'
                and 'board' not in meta, 'Unexpected simulation provenance')
    return rx, meta


def run_worker(task_root, stage, mode, *, package=None, notify=lambda msg: None,
               generated=False, expected_source_sha=None):
    root = Path(task_root); stage = Path(stage)
    package = check_package(package)
    require(mode in ('board','simulate') and not stopped(root), 'Invalid or cancelled bench task')
    source = root/'seq/execution.seq'
    require(source.is_file() and not source.is_symlink(), 'Invalid task FID source')
    source_sha = digest(source)
    if generated:
        require(expected_source_sha is not None and source_sha == expected_source_sha
                and source_sha != FID_SHA, 'Generated task FID has changed')
        from sequence_backend.t510_fid import lower_bytes
        require(hashlib.sha256(lower_bytes(source.read_bytes())).hexdigest() == GENERATED_LEGACY_SHA,
                'Generated FID lowering mismatch')
    else:
        require(source_sha == FID_SHA, 'Task FID has changed')
    argv = [sys.executable, '-I', '-B', '-u', str(WORKER), str(package),
            str(source), str(stage), str(root/'STOP'), mode]
    if generated:
        argv.extend(['generated', source_sha])
    # One worker only. No shell, no retry, no fallback to another mode.
    logfile = root/'other/t510_rf_scope_worker.log'
    with logfile.open('xb') as log:
        proc = subprocess.Popen(argv, cwd=package, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 100
        try:
            while proc.poll() is None:
                if stopped(root) or time.monotonic() >= deadline:
                    raise BenchError('Bench worker cancelled or timed out; inspect board status before any new shot')
                time.sleep(.05)
            require(proc.returncode == 0, f'Bench worker exited {proc.returncode}; see {logfile.name}; no automatic retry')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
    require(not stopped(root), 'Bench task cancelled; do not treat capture as success')
    rx, meta = read_capture(stage/'capture.npz', stage/'machine_code.bin', mode)
    require(digest(source) == source_sha, 'Task sequence changed during execution')
    if generated:
        require(meta.get('sequence_origin') == GENERATED_ORIGIN and meta.get('execution_sha256') == source_sha
                and meta.get('sequence_sha256') == GENERATED_LEGACY_SHA
                and digest(stage/'t510_execution.seq') == GENERATED_LEGACY_SHA,
                'Generated capture provenance mismatch')
    else:
        require(meta.get('sequence_sha256') == FID_SHA, 'Released capture provenance mismatch')
    notify(f'T510_RF_SCOPE {mode} returned {rx.shape}; DMA windows verified')
    return rx, meta
