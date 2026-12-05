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
from common.acquisition_data import (AcquisitionData, AcquisitionSystem, PHASE_CONVENTION,
                                     validate_event_alignment)
from common.koma_preview import (check_koma_preview_profile as check_profile,
                                 MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
                                 SHARED_PHANTOM_NAME, SHARED_SAMPLING, SHARED_GEOMETRY_SCOPE,
                                 check_shared_preview_profile, check_shared_slice,
                                 summarize_shared_phantom, shared_normal_phase_bounds)
from sequence_backend.slice_geometry import audit_slice_file
from sequence_backend.adc_events import load_adc_events
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import read_snapshot

ROOT = Path(__file__).resolve().parents[2]
TIME_ATOL_S = 1e-9
K_ATOL_CYCLES_M = 1e-4
KOMA_PHANTOM_MODEL = 'brain_phantom3D central slab ss=4,4,1 z_subspins=2'
PHANTOM_SPACING_M = (2e-3, 2e-3, .25e-3)
STRATIFIED_SEED = 20261204
KOMA_STRATIFIED_PHANTOM_MODEL = KOMA_PHANTOM_MODEL + f' stratified seed={STRATIFIED_SEED}'


def phantom_model_name(sampling):
    if sampling == SHARED_SAMPLING:
        return SHARED_PHANTOM_NAME
    require(sampling in ('lattice', 'stratified'), 'Unknown phantom sampling mode')
    return KOMA_PHANTOM_MODEL if sampling == 'lattice' else KOMA_STRATIFIED_PHANTOM_MODEL


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def load_execution(path, snapshot):
    """Interpret the nominal ADC events; this does not authorize MRD publication."""
    events = load_adc_events(path, snapshot)
    require(len(events.refocusing_times_s) == 0
            and len(events.rf_block_ids) == len(events.excitation_times_s) == len(events.block_ids),
            'Unexpected RF/ADC layout')
    rows = np.column_stack((events.block_ids, events.counts, events.dwell_s,
                            events.frequency_hz, events.phase_rad, events.labels['LIN']))
    return dict(k=events.trajectory_cycles_m, t=events.sample_times_s, adc=rows,
                rf=np.column_stack((events.rf_block_ids, events.excitation_times_s)),
                lin=events.labels['LIN'], duration_s=events.duration_s, events=events)


def require_verified_mrd_reference(events, positioned=None, *, allow_oblique=False):
    if positioned is None:
        require(not allow_oblique, 'Explicit oblique preview needs a compiled oblique execution')
        require(np.all(events.frequency_hz == 0),
                'Nonzero ADC frequency offsets require verified in-plane centre before MRD publication')
    else:
        require(positioned.get('execution_sha256') == events.execution_sha256
                and positioned.get('status') == ('passed_oblique_rf_adc_fov_offline' if allow_oblique
                                                  else 'passed_orthogonal_rf_adc_fov'),
                'FOV receiver reference execution mismatch')


def koma_acquisition_data(snapshot, directions, samples, adc, events, *, position_m=None,
                          geometry_scope='synthetic scanner frame only; not patient geometry',
                          allow_oblique=False):
    """Convert verified Julia TSV data without changing complex phase."""
    positioned = snapshot['validation'].get('fov_position')
    require_verified_mrd_reference(events,positioned,allow_oblique=allow_oblique)
    if positioned is not None:
        from sequence_backend.fov_position import fov_geometry_scope
        require(geometry_scope == fov_geometry_scope(positioned) and position_m is not None
                and np.array_equal(directions,positioned['logical_to_scanner'])
                and np.array_equal(position_m,positioned['center_scanner_m']),
                'MRD position disagrees with verified FOV centre')
    n = len(events.block_ids)
    nx = int(events.counts[0])
    require(np.all(events.counts == nx), 'Unequal ADC readout lengths')
    np.testing.assert_array_equal(adc[:, 0], events.block_ids)
    np.testing.assert_array_equal(adc[:, 5], events.labels['LIN'])
    data = AcquisitionData(
        execution_sha256=snapshot['execution_sha256'], backend='koma',
        signal=(samples[:, 4] + 1j*samples[:, 5]).reshape(n, 1, nx),
        trajectory=samples[:, 1:4].reshape(n, nx, 3),
        sample_times_s=samples[:, 0].reshape(n, nx),
        adc_event_ids=adc[:, 0].astype(np.int64), labels=events.labels,
        dwell_s=adc[:, 2], logical_to_scanner=directions,
        position_m=np.zeros(3) if position_m is None else np.asarray(position_m,dtype=float),
        phase_convention=PHASE_CONVENTION, trajectory_source='koma_simulated',
        system=AcquisitionSystem('KomaMRI', 'CPU Bloch preview 0.15.0', 1.5,
            int(round(42.5774688e6 * 1.5)), geometry_scope,
            'no measured clock; sequence elapsed seconds in adc_samples.tsv',
            ('KomaMRI Bloch, native ADC phase and worker ADC frequency compensation'
             if positioned is not None else 'KomaMRI Bloch, native ADC phase compensation; no additional correction')))
    # compare_interpreters has already checked the actual Koma LIN and block
    # IDs; all other label states come from the verified final execution.
    validate_event_alignment(data, events)
    return data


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
            sampling='lattice', slice_prescription=None, oblique_preview=False):
    """Publish a self-contained MRD acquisition from the task's exact execution.

    raw_directory must be the existing empty task rawdata directory. Failures
    leave it empty; never regenerate or alter seq/execution.seq. Worker logs
    survive a worker failure outside rawdata. Runtime options do not change
    the sequence. The low-level defaults retain the lattice diagnostic for
    reproducibility; queued preview tasks pass explicit stratified options.
    """
    validate_worker_options(timeout_s, threads)
    require(sampling in ('lattice','stratified'), 'Use an explicit slice prescription for shared water')
    require(type(oblique_preview) is bool and not (oblique_preview and slice_prescription is not None),
            'Compiled oblique preview cannot accept a second slice prescription')
    shared = slice_prescription is not None or oblique_preview
    require(not shared or sampling == 'lattice', 'Shared water has a fixed lattice; do not request stratification')
    worker_sampling = SHARED_SAMPLING if shared else sampling
    from .mrd import write_mrd
    snapshot_directory, raw_directory = Path(snapshot_directory).resolve(), Path(raw_directory).resolve()
    snapshot = read_snapshot(snapshot_directory)
    # For oblique mode the frame is resolved only after exact file revalidation.
    directions = None if oblique_preview else (check_shared_preview_profile(snapshot) if shared else check_profile(snapshot))
    require(raw_directory.is_dir() and not any(raw_directory.iterdir()), 'Raw data directory must be empty')
    source = snapshot_directory / 'execution.seq'
    materialization = json.loads((snapshot_directory / 'materialization.json').read_text())
    # Revalidate the actual execution, not just stored reports.
    validated = validate_execution(source, materialization, snapshot['template_id'])
    require(validated['metadata'] == snapshot['validation']['metadata']
            and validated['grid'] == snapshot['validation']['grid']
            and validated.get('fov_position') == snapshot['validation'].get('fov_position'),
            'Stored validation differs from current execution')
    reference = load_execution(source, snapshot)
    positioned = validated.get('fov_position')
    require(positioned is None or shared, 'Positioned FOV requires explicit shared-water preview')
    require(not oblique_preview or positioned is not None,
            'Explicit oblique preview needs a compiled oblique execution')
    require_verified_mrd_reference(reference['events'],positioned,allow_oblique=oblique_preview)
    prescribed_frame = None
    if oblique_preview:
        from sequence_backend.fov_position import compiled_oblique_prescription
        prescribed_frame, normal, offset_m = compiled_oblique_prescription(snapshot)
        slice_prescription = (normal,offset_m)
    geometry, position = None, np.zeros(3)
    geometry_scope = SHARED_GEOMETRY_SCOPE if shared else 'synthetic scanner frame only; not patient geometry'
    if shared:
        normal, offset_m = slice_prescription
        geometry = audit_slice_file(source, normal, offset_m)
        directions, position = check_shared_slice(snapshot, geometry,prescribed_frame=prescribed_frame)
        if positioned is not None:
            from sequence_backend.fov_position import fov_geometry_scope, checked_fov_center
            position = checked_fov_center(positioned,snapshot,directions,position,allow_oblique=oblique_preview)
            geometry_scope = fov_geometry_scope(positioned)
        np.testing.assert_array_equal([r['adc_block_id'] for r in geometry['excitations']],
                                      reference['events'].block_ids)
    with tempfile.TemporaryDirectory(prefix='.koma-acq-', dir=raw_directory.parent) as tmp:
        out = Path(tmp) / 'rawdata'
        out.mkdir()
        try:
            info = run_koma(source, out, snapshot['execution_sha256'], stop_path=stop_path,
                            timeout_s=timeout_s, threads=threads, sampling=worker_sampling)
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
        spins = np.loadtxt(phantom_path, ndmin=2)
        if shared:
            phantom = summarize_shared_phantom(spins, info['spins'])
            phase_span, absolute_phase = shared_normal_phase_bounds(samples[:,1:4], directions)
        else:
            phantom = summarize_phantom(spins, info['spins'], sampling=sampling)
            phase_span = through_plane_phase_span(samples[:, 3], phantom['scanner_bounds_m'])
        phantom['file_sha256'] = hashlib.sha256(phantom_path.read_bytes()).hexdigest()
        acquisition = koma_acquisition_data(snapshot, directions, samples, adc, reference['events'],
            position_m=position, geometry_scope=geometry_scope, allow_oblique=oblique_preview)
        mrd_report = write_mrd(out / 'acquisition.mrd', snapshot, acquisition)
        require(read_snapshot(snapshot_directory) == snapshot, 'Task snapshot changed during acquisition')
        require(stop_path is None or not Path(stop_path).exists(), 'Koma acquisition cancelled')
        report = dict(schema_version=1, backend='koma', execution_sha256=snapshot['execution_sha256'],
                      status='acquired_raw_only', julia_version='1.13.4', koma_version='0.15.0',
                      model={'phantom': info['phantom'], 'B0_T': 1.5, 'coils': 1,
                             'precision': 'f64', 'gradient_step_s': 250e-6, 'rf_step_s': 1e-6,
                             'phantom_sampling': phantom, 'through_plane_phase_span_bound_rad': phase_span},
                      runtime_request={'sampling': worker_sampling, 'threads': threads, 'timeout_s': timeout_s},
                      worker=info, interpreter_comparison=errors, mrd=mrd_report,
                      reconstruction='not_run', hardware='not_checked')
        if shared:
            report['model'].update(slice_geometry=geometry,
                through_plane_absolute_phase_bound_rad=absolute_phase)
        if positioned is not None:
            report['model']['fov_position'] = positioned
        (out / 'acquisition.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        # POSIX rename atomically replaces an empty destination directory.
        require(not any(raw_directory.iterdir()), 'Raw data directory changed during acquisition')
        out.replace(raw_directory)
    return report
