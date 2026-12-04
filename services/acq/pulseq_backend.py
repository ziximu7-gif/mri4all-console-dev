"""Execute a verified imported Pulseq snapshot with KomaMRI, not scanner hardware.

Physical ADC coordinates and times come from Koma. Official PyPulseq is the
independent interpreter; disagreement fails closed. The ISMRMRD writer is a
separate acquisition-data adapter, suitable for reuse by a future backend.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from sequence_backend.library import validate_execution
from sequence_backend.registry import ImportRejected, RASTERS, official_pypulseq, preflight, read_bytes
from sequence_backend.snapshot import read_snapshot
from sequence_backend.trajectory import PROFILE

ROOT = Path(__file__).resolve().parents[2]
MAX_MATRIX = 256
MAX_DURATION_S = 60.0
TIME_ATOL_S = 1e-9
K_ATOL_CYCLES_M = 1e-4
KOMA_PHANTOM_MODEL = 'brain_phantom3D central slab ss=4,4,1 z_subspins=2'
PHANTOM_SPACING_M = (2e-3, 2e-3, .25e-3)
STRATIFIED_SEED = 20261204
KOMA_STRATIFIED_PHANTOM_MODEL = KOMA_PHANTOM_MODEL + f' stratified seed={STRATIFIED_SEED}'


def phantom_model_name(sampling):
    require(sampling in ('lattice', 'stratified'), 'Unknown phantom sampling mode')
    return KOMA_PHANTOM_MODEL if sampling == 'lattice' else KOMA_STRATIFIED_PHANTOM_MODEL
# Provisional pointwise phase-error bound for the single-slice 2D projection
# model (not a bound on relative image or signal error near cancellation).
MAX_THROUGH_PLANE_PHASE_SPAN_RAD = .01


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def check_profile(snapshot):
    """Admission for this CPU preview implementation, not hardware safety."""
    v = snapshot['validation']
    m, grid = v['metadata'], v['grid']
    # Oriented grid validation is not slice-selection or phantom admission.
    require(grid.get('profile', PROFILE) == PROFILE,
            'Oriented sequences are editable offline only; Koma preview still requires the aligned central slab')
    nx, ny, nz = m['encoded_matrix']
    require(nz == 1 and m['recon_matrix'][2] == 1 and nx >= 2 and ny >= 2,
            'Koma CPU preview currently supports one 2D slice/slab with at least two readouts')
    require(nx <= MAX_MATRIX and ny <= MAX_MATRIX and 0 < v['duration_s'] <= MAX_DURATION_S,
            'Koma CPU preview limit: encoded matrix <= 256 x 256, duration <= 60 s')
    require(grid['positive_x_readouts'] == ny and grid['negative_x_readouts'] == 0
            and grid['rev_disagreements_if_logical_read_is_positive_x'] == 0
            and grid['lin_to_scanner_y_sign'] in (-1, 1),
            'Koma preview requires aligned +X readouts and a consistent signed Y grid')
    # Synthetic right-handed scanner axes; no inferred patient position.
    sign = grid['lin_to_scanner_y_sign']
    return np.diag([1., float(sign), float(sign)])


def load_execution(path, snapshot):
    data = read_bytes(path)
    require(hashlib.sha256(data).hexdigest() == snapshot['execution_sha256'], 'Execution hash mismatch')
    version, rasters = preflight(data)
    require(version == (1, 5, 0), 'Koma preview requires a fixed Pulseq 1.5.0 execution')
    pp = official_pypulseq()
    seq = pp.Sequence(pp.Opts(**{RASTERS[k]: v for k, v in rasters.items()},
                               rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0),
                      use_block_cache=False)
    seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
    k, _, exc, ref, t = seq.calculate_kspace()
    rows = []
    rf_ids = []
    for i in seq.block_events:
        b = seq.get_block(i)
        if b.rf is not None:
            rf_ids.append(int(i))
        if b.adc is not None:
            a = b.adc
            require(a.freq_offset == 0, "Nonzero ADC frequency offsets are not enabled for Koma preview")
            rows.append([int(i), a.num_samples, a.dwell, a.freq_offset, a.phase_offset])
    labels = seq.evaluate_labels(evolution='adc')
    rows = np.column_stack((rows, labels['LIN']))
    require(len(ref) == 0 and len(rf_ids) == len(exc) == len(rows), 'Unexpected RF/ADC layout')
    return dict(k=np.asarray(k, dtype=float).T, t=np.asarray(t, dtype=float),
                adc=np.asarray(rows, dtype=float), rf=np.column_stack((rf_ids, exc)),
                lin=np.asarray(labels['LIN'], dtype=int),
                duration_s=float(sum(seq.block_durations.values())))


def compare_interpreters(reference, samples, adc, rf, duration_s):
    """Check every sample plus RF centers and ADC events; no phase correction."""
    samples, adc, rf = (np.asarray(a, dtype=float) for a in (samples, adc, rf))
    require(samples.shape == (len(reference['t']), 6) and np.all(np.isfinite(samples)),
            'Invalid Koma ADC output shape or nonfinite values')
    require(adc.shape == reference['adc'].shape and rf.shape == reference['rf'].shape
            and np.all(np.isfinite(adc)) and np.all(np.isfinite(rf)), 'Invalid Koma event table')
    np.testing.assert_array_equal(adc[:, :2], reference['adc'][:, :2], err_msg='ADC block/sample mismatch')
    np.testing.assert_array_equal(rf[:, 0], reference['rf'][:, 0], err_msg='RF block mismatch')
    np.testing.assert_array_equal(adc[:, 5], reference['adc'][:, 5], err_msg='LIN label mismatch')
    np.testing.assert_allclose(adc[:, 2:5], reference['adc'][:, 2:5], rtol=0, atol=1e-9,
                               err_msg='ADC dwell/frequency/phase mismatch')
    np.testing.assert_allclose(rf[:, 1], reference['rf'][:, 1], rtol=0, atol=TIME_ATOL_S,
                               err_msg='RF center mismatch')
    np.testing.assert_allclose(samples[:, 0], reference['t'], rtol=0, atol=TIME_ATOL_S,
                               err_msg='ADC sampling time mismatch')
    np.testing.assert_allclose(samples[:, 1:4], reference['k'], rtol=0, atol=K_ATOL_CYCLES_M,
                               err_msg='Physical trajectory mismatch')
    require(abs(duration_s - reference['duration_s']) <= TIME_ATOL_S, 'Sequence duration mismatch')
    signal = samples[:, 4] + 1j * samples[:, 5]
    require(np.max(np.abs(signal)) > 0, 'Koma returned an all-zero signal')
    return dict(adc_time_max_error_s=float(np.max(np.abs(samples[:, 0] - reference['t']))),
                kspace_max_error_cycles_m=float(np.max(np.abs(samples[:, 1:4] - reference['k']))),
                rf_center_max_error_s=float(np.max(np.abs(rf[:, 1] - reference['rf'][:, 1]))))


def summarize_phantom(spins, expected_count, *, sampling='lattice'):
    """Verify actual tissue weights and spatial sampling; no assumed grid for jittered spins."""
    phantom_model_name(sampling)
    spins = np.asarray(spins, dtype=float)
    require(expected_count > 0 and expected_count % 2 == 0
            and spins.shape == (expected_count, 8) and np.all(np.isfinite(spins)),
            'Invalid Koma phantom table or spin count')
    require(np.all(spins[:, 3:6] > 0), 'Nonpositive phantom density or relaxation time')
    lo, hi = np.split(spins, 2)
    np.testing.assert_array_equal(lo[:, 3:], hi[:, 3:])
    if sampling == 'lattice':
        np.testing.assert_array_equal(lo[:, :2], hi[:, :2])
        np.testing.assert_allclose(hi[:, 2] - lo[:, 2], PHANTOM_SPACING_M[2], atol=1e-12, rtol=0)
        nominal = spins[:, :3]
    else:
        centers = (lo[:, :3] + hi[:, :3]) / 2
        # Nominal centers of the two subcells. Test bounds and the original
        # center lattice independently; actual positions need not be regular.
        offset = np.array([0., 0., PHANTOM_SPACING_M[2]/2])
        nominal = np.concatenate((centers - offset, centers + offset))
        delta = spins[:, :3] - nominal
        require(np.all(np.abs(delta) <= np.asarray(PHANTOM_SPACING_M)/2 + 1e-12),
                'Stratified spin lies outside its nominal subcell')
        require(np.any(np.abs(delta[:, :2]) > 1e-12)
                and np.any(np.abs(delta[:, 2]) > 1e-12),
                'Stratified model must actually vary in-plane and through-plane positions')
    for axis, step in enumerate(PHANTOM_SPACING_M[:2]):
        cells = (nominal[:, axis] - np.min(nominal[:, axis])) / step
        np.testing.assert_allclose(cells, np.rint(cells), atol=1e-8, rtol=0,
                                   err_msg='Unexpected nominal in-plane phantom sampling lattice')
    z_cells = nominal[:, 2] / PHANTOM_SPACING_M[2] + 12.5
    z_idx = np.rint(z_cells).astype(int)
    np.testing.assert_allclose(z_cells, z_idx, atol=1e-8, rtol=0,
                               err_msg='Unexpected nominal through-plane phantom sampling lattice')
    require(np.array_equal(np.unique(z_idx), np.arange(26)),
            'Expected all 26 centered through-plane strata')
    report = dict(spin_count=int(expected_count), source_z_indices=[174, 186],
                  source_spacing_m=[.002, .002, .0005],
                  z_subspins_per_voxel=2, relative_density_weight_per_subspin=.5,
                  source_voxel_volume_m3=2e-9,
                  scanner_bounds_m=np.column_stack((spins[:, :3].min(axis=0),
                                                   spins[:, :3].max(axis=0))).tolist(),
                  density_weight_sum=float(spins[:, 3].sum()))
    if sampling == 'lattice':
        report.update(spin_spacing_m=list(PHANTOM_SPACING_M), z_layers=26)
    else:
        report.update(sampling='antithetic_stratified', rng='Julia Random.Xoshiro',
                      seed=STRATIFIED_SEED, nominal_subcell_size_m=list(PHANTOM_SPACING_M),
                      nominal_z_strata=26)
    return report


def through_plane_phase_span(kz, bounds):
    """Bound the phase change due to the actual sampled variation of kz."""
    kz = np.asarray(kz, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    require(kz.size > 0 and bounds.shape == (3, 2)
            and np.all(np.isfinite(kz)) and np.all(np.isfinite(bounds)),
            'Invalid phantom bounds or through-plane trajectory')
    phase_span = float(2 * np.pi * np.max(np.abs(bounds[2])) * np.ptp(kz))
    require(phase_span <= MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
            'Through-plane k-space variation exceeds the 2D preview model')
    return phase_span


def validate_worker_options(timeout_s, threads):
    require(isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool)
            and np.isfinite(timeout_s) and timeout_s > 0,
            'Koma timeout must be a positive finite number of seconds')
    require(type(threads) is int and threads > 0,
            'Koma threads must be a positive integer')


def preserve_worker_log(output, task_directory):
    """Retain diagnostics outside rawdata, without publishing partial data."""
    log = Path(output) / 'koma.log'
    if not log.is_file():
        return None
    destination = Path(tempfile.mkdtemp(prefix='koma-failed-', dir=task_directory))
    return Path(shutil.copy2(log, destination / 'koma.log'))


def run_koma(source, output, expected_hash, *, stop_path=None, timeout_s=900, threads=2, sampling='lattice'):
    """Invoke the pinned Julia project. Cancellation never falls back to hardware."""
    validate_worker_options(timeout_s, threads)
    model_name = phantom_model_name(sampling)
    launcher = (os.environ.get('MRI4ALL_JULIA') or shutil.which('julia')
                or str(Path.home() / '.juliaup/bin/julia'))
    project = ROOT / 'simulation' / 'koma'
    command = [launcher, '+1.13.4', '--startup-file=no', f'--threads={threads}',
               f'--project={project}', str(project / 'acquire.jl'),
               str(source), str(output), expected_hash, sampling]
    env = dict(os.environ, JULIA_PKG_OFFLINE='true')
    require(stop_path is None or not Path(stop_path).exists(), 'Koma acquisition cancelled')
    with (output / 'koma.log').open('w', encoding='utf-8') as log:
        started = time.monotonic()
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if stop_path is not None and Path(stop_path).exists():
                    raise RuntimeError('Koma acquisition cancelled')
                if time.monotonic() - started > timeout_s:
                    raise TimeoutError(f'Koma CPU preview exceeded {timeout_s:g} s (threads={threads})')
                time.sleep(.2)
            if proc.returncode != 0:
                log.flush()
                tail = (output / 'koma.log').read_text(encoding='utf-8', errors='replace')[-6000:]
                raise RuntimeError(f'Koma worker exited with {proc.returncode}:\n{tail}')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    info = (output / 'koma_info.txt').read_text().splitlines()
    require(len(info) == 5 and info[0] == expected_hash and info[4] == model_name
            and int(info[2]) == threads,
            'Koma execution or phantom provenance mismatch')
    return dict(execution_sha256=info[0], spins=int(info[1]), threads=int(info[2]),
                duration_s=float(info[3]), phantom=info[4])


def acquire(snapshot_directory, raw_directory, *, stop_path=None, timeout_s=900, threads=2,
            sampling='lattice'):
    """Publish a self-contained MRD acquisition from the task's exact execution.

    raw_directory must be the existing empty task rawdata directory. Failures
    leave it empty; never regenerate or alter seq/execution.seq. Worker logs
    survive a worker failure outside rawdata. Runtime options do not change
    the sequence. The low-level defaults retain the lattice diagnostic for
    reproducibility; queued preview tasks pass explicit stratified options.
    """
    validate_worker_options(timeout_s, threads)
    phantom_model_name(sampling)
    from .mrd import write_mrd
    snapshot_directory, raw_directory = Path(snapshot_directory).resolve(), Path(raw_directory).resolve()
    snapshot = read_snapshot(snapshot_directory)
    directions = check_profile(snapshot)
    require(raw_directory.is_dir() and not any(raw_directory.iterdir()), 'Raw data directory must be empty')
    source = snapshot_directory / 'execution.seq'
    materialization = json.loads((snapshot_directory / 'materialization.json').read_text())
    # Revalidate the actual execution, not just stored reports.
    validated = validate_execution(source, materialization, snapshot['template_id'])
    require(validated['metadata'] == snapshot['validation']['metadata']
            and validated['grid'] == snapshot['validation']['grid'], 'Stored validation differs from current execution')
    reference = load_execution(source, snapshot)
    with tempfile.TemporaryDirectory(prefix='.koma-acq-', dir=raw_directory.parent) as tmp:
        out = Path(tmp) / 'rawdata'
        out.mkdir()
        try:
            info = run_koma(source, out, snapshot['execution_sha256'], stop_path=stop_path,
                            timeout_s=timeout_s, threads=threads, sampling=sampling)
        except Exception as exc:
            try:
                saved_log = preserve_worker_log(out, raw_directory.parent)
                if saved_log is not None:
                    exc.add_note(f'Koma worker log: {saved_log}')
            except OSError as log_exc:
                exc.add_note(f'Could not retain Koma worker log: {log_exc}')
            raise
        samples = np.loadtxt(out / 'adc_samples.tsv', ndmin=2)
        adc = np.loadtxt(out / 'adc_events.tsv', ndmin=2)
        rf = np.loadtxt(out / 'rf_centers.tsv', ndmin=2)
        errors = compare_interpreters(reference, samples, adc, rf, info['duration_s'])
        phantom_path = out / 'phantom_spins.tsv'
        phantom = summarize_phantom(np.loadtxt(phantom_path, ndmin=2), info['spins'], sampling=sampling)
        phantom['file_sha256'] = hashlib.sha256(phantom_path.read_bytes()).hexdigest()
        phase_span = through_plane_phase_span(samples[:, 3], phantom['scanner_bounds_m'])
        mrd_report = write_mrd(out / 'acquisition.mrd', snapshot, directions, samples, reference['lin'], adc)
        require(read_snapshot(snapshot_directory) == snapshot, 'Task snapshot changed during acquisition')
        require(stop_path is None or not Path(stop_path).exists(), 'Koma acquisition cancelled')
        report = dict(schema_version=1, backend='koma', execution_sha256=snapshot['execution_sha256'],
                      status='acquired_raw_only', julia_version='1.13.4', koma_version='0.15.0',
                      model={'phantom': info['phantom'], 'B0_T': 1.5, 'coils': 1,
                             'precision': 'f64', 'gradient_step_s': 250e-6, 'rf_step_s': 1e-6,
                             'phantom_sampling': phantom, 'through_plane_phase_span_bound_rad': phase_span},
                      runtime_request={'sampling': sampling, 'threads': threads, 'timeout_s': timeout_s},
                      worker=info, interpreter_comparison=errors, mrd=mrd_report,
                      reconstruction='not_run', hardware='not_checked')
        (out / 'acquisition.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        # POSIX rename atomically replaces an empty destination directory.
        require(not any(raw_directory.iterdir()), 'Raw data directory changed during acquisition')
        out.replace(raw_directory)
    return report
