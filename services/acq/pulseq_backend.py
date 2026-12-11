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
from common.acquisition_data import (AcquisitionSystem, PHASE_CONVENTION,
                                     build_acquisition_data, save_acquisition_data_npz)
from common.koma_preview import (check_koma_preview_profile as check_profile,
                                 MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
                                 SHARED_PHANTOM_NAME, SHARED_SAMPLING, SHARED_GEOMETRY_SCOPE,
                                 check_shared_preview_profile, check_shared_slice,
                                 summarize_shared_phantom, shared_normal_phase_bounds)
from sequence_backend.slice_geometry import audit_slice_file
from sequence_backend.adc_events import load_adc_events
from sequence_backend.registry import ImportRejected, preflight
from sequence_backend.snapshot import read_snapshot

ROOT = Path(__file__).resolve().parents[2]
TIME_ATOL_S = 1e-9
K_ATOL_CYCLES_M = 1e-4
KOMA_PHANTOM_MODEL = 'brain_phantom3D central slab ss=4,4,1 z_subspins=2'
PHANTOM_SPACING_M = (2e-3, 2e-3, .25e-3)
STRATIFIED_SEED = 20261204
KOMA_STRATIFIED_PHANTOM_MODEL = KOMA_PHANTOM_MODEL + f' stratified seed={STRATIFIED_SEED}'
PROTON_GAMMA_HZ_PER_T = 42.5774688e6
DEFAULT_LEGACY_B0_T = 1.5


def phantom_model_name(sampling):
    if sampling in (SHARED_SAMPLING, 'volume_water'):
        return SHARED_PHANTOM_NAME
    if sampling == 'legacy':
        return KOMA_PHANTOM_MODEL
    require(sampling in ('lattice', 'stratified'), 'Unknown phantom sampling mode')
    return KOMA_PHANTOM_MODEL if sampling == 'lattice' else KOMA_STRATIFIED_PHANTOM_MODEL


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def load_execution(path, snapshot):
    """Interpret the nominal ADC events; this does not authorize MRD publication."""
    return _execution_reference(load_adc_events(path, snapshot))




LEGACY_LABEL_NAMES = (
    'LIN', 'PAR', 'SLC', 'SEG', 'REP', 'AVG', 'SET', 'ECO', 'PHS', 'NAV',
    'REV', 'SMS', 'REF', 'IMA', 'NOISE', 'PMC', 'NOR', 'ACS', 'LAST', 'FIRST', 'HP',
)


def load_legacy_execution(path):
    """Parse a supported Legacy Pulseq file without assuming imaging Labels.

    This is an offline simulation input gate only. It accepts Pulseq 1.4.1 and
    1.5.0, retains the exact file hash, and does not authorize hardware or MRD.
    """
    path = Path(path).absolute()
    require(path.is_file() and not path.is_symlink() and path.suffix.lower() == '.seq',
            'Expected a regular Legacy Pulseq .seq file')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    from sequence_backend.registry import inspect_file
    inspection = inspect_file(path)
    timing_errors = inspection.get('timing_errors_first_50', [])
    timing_details = '; '.join(
        json.dumps(item, sort_keys=True, ensure_ascii=False)
        if isinstance(item, dict) else str(item)
        for item in timing_errors[:5]
    )
    require(inspection['format_timing_ok'],
            'Legacy Pulseq format/timing validation failed: '
            + (timing_details or 'no timing details returned'))
    events = load_adc_events(path, {'execution_sha256': digest}, allow_unlabelled=True)
    require(events.rf_center_times_s is not None
            and len(events.rf_center_times_s) == len(events.rf_block_ids),
            'Legacy execution has no independently measured RF centre table')
    unknown = set(events.labels) - set(LEGACY_LABEL_NAMES)
    require(not unknown, 'Unsupported Pulseq Label names: ' + ', '.join(sorted(unknown)))
    require(np.all(events.counts >= 2),
            'Legacy Koma currently requires at least two samples per ADC event')
    require(np.all(events.counts == events.counts[0]),
            'Legacy MRI4ALL raw.npy requires equal ADC samples per readout')
    require(np.allclose(events.dwell_s, events.dwell_s[0], rtol=0, atol=1e-12),
            'Legacy MRI4ALL RX0 profile requires one ADC dwell across readouts')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            'Legacy execution changed during parsing')
    return events


def legacy_larmor_profile(path):
    """Resolve the absolute scanner center frequency recorded in a Pulseq file.

    MRI4ALL-generated FID files carry LARMOR_FREQUENCY_MHZ. Imported Legacy
    files without that optional definition retain the historical 1.5 T Koma
    preview default; this fallback is reported explicitly.
    """
    from sequence_backend.registry import inspect_file
    definitions = inspect_file(Path(path)).get('definitions_as_parsed', {})
    value = definitions.get('LARMOR_FREQUENCY_MHZ')
    if value is None:
        b0_tesla = DEFAULT_LEGACY_B0_T
        frequency_mhz = PROTON_GAMMA_HZ_PER_T * b0_tesla / 1e6
        source = 'legacy_default_1p5T'
    else:
        require(not isinstance(value, bool),
                'LARMOR_FREQUENCY_MHZ must be numeric, not boolean')
        try:
            frequency_mhz = float(value)
        except (TypeError, ValueError) as exc:
            raise ImportRejected('LARMOR_FREQUENCY_MHZ must be numeric') from exc
        require(np.isfinite(frequency_mhz) and 0 < frequency_mhz <= 1000.0,
                'LARMOR_FREQUENCY_MHZ must be finite and positive and within 0-1000 MHz')
        b0_tesla = frequency_mhz * 1e6 / PROTON_GAMMA_HZ_PER_T
        require(np.isfinite(b0_tesla) and b0_tesla > 0,
                'Larmor frequency produces an invalid Koma B0 field')
        source = 'pulseq_definition'
    return dict(larmor_frequency_mhz=frequency_mhz, b0_tesla=b0_tesla,
                frequency_source=source)


def compare_legacy_interpreters(events, samples, adc, rf, labels, duration_s):
    """Cross-check Koma output against the exact Legacy Pulseq event table."""
    samples, adc, rf, labels = (np.asarray(x, dtype=float) for x in (samples, adc, rf, labels))
    n_samples = int(np.sum(events.counts))
    n_adc = len(events.block_ids)
    require(samples.shape == (n_samples, 6) and np.all(np.isfinite(samples)),
            'Invalid Legacy Koma ADC sample table')
    require(adc.shape == (n_adc, 6) and np.all(np.isfinite(adc)),
            'Invalid Legacy Koma ADC event table')
    require(rf.shape == (len(events.rf_block_ids), 2) and np.all(np.isfinite(rf)),
            'Invalid Legacy Koma RF centre table')
    require(labels.shape == (n_adc, len(LEGACY_LABEL_NAMES) + 1) and np.all(np.isfinite(labels)),
            'Invalid Legacy Koma Label table')
    expected_adc = np.column_stack((events.block_ids, events.counts, events.dwell_s,
                                    events.frequency_hz, events.phase_rad,
                                    events.labels.get('LIN', np.zeros(n_adc, dtype=np.int64))))
    np.testing.assert_array_equal(adc[:, :2], expected_adc[:, :2],
                                  err_msg='Legacy ADC block/sample mismatch')
    np.testing.assert_allclose(adc[:, 2:5], expected_adc[:, 2:5], rtol=0, atol=1e-9,
                               err_msg='Legacy ADC dwell/frequency/phase mismatch')
    if 'LIN' in events.labels:
        np.testing.assert_array_equal(adc[:, 5], events.labels['LIN'], err_msg='Legacy LIN mismatch')
    else:
        np.testing.assert_array_equal(adc[:, 5], np.zeros(n_adc), err_msg='Unexpected Koma LIN values')
    np.testing.assert_array_equal(rf[:, 0], events.rf_block_ids, err_msg='Legacy RF block mismatch')
    np.testing.assert_allclose(rf[:, 1], events.rf_center_times_s, rtol=0, atol=TIME_ATOL_S,
                               err_msg='Legacy RF centre mismatch')
    np.testing.assert_array_equal(labels[:, 0], events.block_ids, err_msg='Legacy Label block mismatch')
    for key, values in events.labels.items():
        col = LEGACY_LABEL_NAMES.index(key) + 1
        np.testing.assert_array_equal(labels[:, col], values, err_msg=f'Legacy {key} Label mismatch')
    np.testing.assert_allclose(samples[:, 0], events.sample_times_s, rtol=0, atol=TIME_ATOL_S,
                               err_msg='Legacy ADC sampling time mismatch')
    np.testing.assert_allclose(samples[:, 1:4], events.trajectory_cycles_m,
                               rtol=0, atol=K_ATOL_CYCLES_M,
                               err_msg='Legacy physical trajectory mismatch')
    require(abs(float(duration_s) - events.duration_s) <= TIME_ATOL_S,
            'Legacy sequence duration mismatch')
    signal = samples[:, 4] + 1j * samples[:, 5]
    require(np.all(np.isfinite(signal)), 'Koma returned non-finite Legacy signal')
    # An all-zero result is valid for a noise-only or no-excitation sequence;
    # Koma does not synthesize receiver thermal noise. Report it rather than
    # rejecting an otherwise valid acquisition.
    signal_peak_abs = float(np.max(np.abs(signal)))
    return dict(signal_nonzero=bool(signal_peak_abs > 0), signal_peak_abs=signal_peak_abs,
                adc_time_max_error_s=float(np.max(np.abs(samples[:, 0] - events.sample_times_s))),
                kspace_max_error_cycles_m=float(np.max(np.abs(samples[:, 1:4] - events.trajectory_cycles_m))),
                rf_center_max_error_s=float(np.max(np.abs(rf[:, 1] - events.rf_center_times_s)))
                if len(rf) else 0.0,
                labels_checked=sorted(events.labels))


def classify_legacy_encoding_kind(events, trajectory):
    """Classify only clearly non-spatial acquisitions as non-imaging.

    Labels such as AVG, REP and ECO describe acquisition organization, not a
    spatial encoding grid. A FID carrying those labels is still non-imaging.
    Any non-zero spatial counter or non-zero physical k-space remains
    unclassified until a dedicated encoding profile validates it.
    """
    k = np.asarray(trajectory, dtype=float)
    require(k.ndim == 2 and k.shape[1] == 3 and np.all(np.isfinite(k)),
            'Invalid Legacy trajectory for encoding classification')
    spatial_labels = ('LIN', 'PAR', 'SLC', 'SEG')
    has_spatial_counter = any(
        name in events.labels and np.any(np.asarray(events.labels[name]) != 0)
        for name in spatial_labels
    )
    if not has_spatial_counter and float(np.max(np.abs(k))) <= K_ATOL_CYCLES_M:
        return 'non_imaging'
    return 'unclassified'


def legacy_koma_acquisition_data(events, samples, *, b0_tesla=DEFAULT_LEGACY_B0_T):
    """Build the same logical RX0 data shape returned by the MaRCoS Client."""
    samples = np.asarray(samples, dtype=float)
    nread = len(events.block_ids)
    counts = np.asarray(events.counts, dtype=np.int64)
    require(nread > 0 and np.all(counts >= 2) and np.all(counts == counts[0]),
            'Legacy RX0 requires equal readout lengths of at least two samples')
    nx = int(counts[0])
    signal = (samples[:, 4] + 1j * samples[:, 5]).reshape(nread, 1, nx)
    trajectory = samples[:, 1:4].reshape(nread, nx, 3)
    times = samples[:, 0].reshape(nread, nx)
    encoding_kind = classify_legacy_encoding_kind(events, trajectory.reshape(-1, 3))
    acquisition = build_acquisition_data(
        events, backend='koma', signal=signal, trajectory=trajectory, sample_times_s=times,
        logical_to_scanner=np.eye(3), position_m=np.zeros(3),
        phase_convention=PHASE_CONVENTION, trajectory_source='koma_simulated',
        system=AcquisitionSystem(
            'KomaMRI', 'CPU Bloch simulation 0.15.0', float(b0_tesla),
            int(round(PROTON_GAMMA_HZ_PER_T * float(b0_tesla))),
            'synthetic scanner frame only; not patient geometry',
            'no measured clock; sequence elapsed seconds',
            f'KomaMRI Bloch at B0={float(b0_tesla):.9g} T, native ADC phase and verified ADC frequency compensation'),
        encoding_kind=encoding_kind, channel_names=('rx0',),
    )
    return acquisition


def acquire_legacy_execution(execution, raw_directory, other_directory, *,
                             stop_path=None, timeout_s=900, threads=2):
    """Simulate a Legacy .seq and publish MRI4ALL-compatible rawdata/raw.npy.

    The RX0 logical shape is [readout, channel, sample], while raw.npy is the
    same flat complex array written by the original MaRCoS Client path. Reports
    and diagnostic event tables live under other/koma; no MRD or reconstruction
    is inferred for an arbitrary imported sequence.
    """
    from common.rawdata import save_legacy_complex_raw
    from common.koma_preview import available_cpu_count, MAX_PREVIEW_TIMEOUT_S
    validate_worker_options(timeout_s, threads)
    require(threads <= available_cpu_count() and timeout_s <= MAX_PREVIEW_TIMEOUT_S,
            'Legacy Koma request exceeds CPU preview limits')
    source = Path(execution).absolute()
    raw = Path(raw_directory).absolute()
    other = Path(other_directory).absolute()
    require(raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()),
            'Legacy rawdata directory must be existing, empty and regular')
    require(other.is_dir() and not other.is_symlink(),
            'Legacy other directory must be existing and regular')
    require(raw.parent == other.parent,
            'Legacy rawdata and other directories must belong to the same MRI4ALL task')
    report_target = other / 'koma'
    require(not report_target.exists() and not report_target.is_symlink(),
            'Legacy Koma report directory already exists')
    events = load_legacy_execution(source)
    larmor_profile = legacy_larmor_profile(source)
    require(stop_path is None or not Path(stop_path).exists(), 'Legacy Koma acquisition cancelled')
    raw_published = False
    try:
        with tempfile.TemporaryDirectory(prefix='.legacy-koma-', dir=other) as tmp:
            tmp = Path(tmp)
            worker = tmp / 'worker'
            worker.mkdir()
            report_dir = tmp / 'koma'
            report_dir.mkdir()
            try:
                info = run_koma(source, worker, events.execution_sha256,
                                stop_path=stop_path, timeout_s=timeout_s,
                                threads=threads, sampling='legacy',
                                b0_tesla=larmor_profile['b0_tesla'])
            except Exception as exc:
                try:
                    saved = preserve_worker_log(worker, other)
                    if saved is not None:
                        exc.add_note(f'Koma worker log: {saved}')
                except OSError as log_exc:
                    exc.add_note(f'Could not retain Koma worker log: {log_exc}')
                raise
            samples = np.loadtxt(worker / 'adc_samples.tsv', ndmin=2)
            adc = np.loadtxt(worker / 'adc_events.tsv', ndmin=2)
            rf = np.loadtxt(worker / 'rf_centers.tsv', ndmin=2)
            if rf.size == 0:
                # Julia writes a valid empty 0x2 table for sequences without RF
                # events; NumPy represents an empty text file as shape (0, 1).
                rf = np.empty((0, 2), dtype=float)
            labels = np.loadtxt(worker / 'adc_labels.tsv', ndmin=2)
            errors = compare_legacy_interpreters(events, samples, adc, rf, labels, info['duration_s'])
            acquisition = legacy_koma_acquisition_data(
                events, samples, b0_tesla=larmor_profile['b0_tesla'])
            phantom = summarize_phantom(
                np.loadtxt(worker / 'phantom_spins.tsv', ndmin=2), info['spins'], sampling='lattice')
            acquisition_artifact = save_acquisition_data_npz(
                raw / 'acquisition_data.npz', acquisition)
            acquisition_artifact['path'] = 'rawdata/acquisition_data.npz'
            keep = ('koma.log', 'koma_info.txt', 'adc_samples.tsv', 'adc_events.tsv',
                    'adc_labels.tsv', 'adc_slices.tsv', 'rf_centers.tsv', 'phantom_spins.tsv')
            for name in keep:
                path = worker / name
                if path.is_file():
                    shutil.copy2(path, report_dir / name)
            raw_metadata = save_legacy_complex_raw(
                raw / 'raw.npy', acquisition.signal, tuple(map(int, events.counts)))
            raw_published = True
            raw_metadata.update(backend='koma', phase_convention=PHASE_CONVENTION,
                                demodulation_verified=True)
            version = preflight(source.read_bytes())[0]
            report = dict(
                schema_version=1,
                status='simulated_raw_only',
                backend='koma',
                execution_sha256=events.execution_sha256,
                pulseq_version='.'.join(map(str, version)),
                julia_version='1.13.4', koma_version='0.15.0',
                encoding_kind=acquisition.encoding_kind,
                scanner=larmor_profile,
                raw=raw_metadata,
                acquisition_data=dict(
                    logical_shape=list(acquisition.signal.shape),
                    logical_axes=['readout', 'channel', 'sample'],
                    channel_names=['rx0'],
                    adc_event_ids=acquisition.adc_event_ids.tolist(),
                    dwell_s=acquisition.dwell_s.tolist(),
                    sample_times_units='seconds', trajectory_units='cycles/m, scanner XYZ',
                    labels={key: value.tolist() for key, value in acquisition.labels.items()},
                    phase_convention=acquisition.phase_convention,
                    trajectory_source=acquisition.trajectory_source,
                    artifact=acquisition_artifact),
                worker=info,
                phantom=phantom,
                runtime_request=dict(threads=threads, timeout_s=timeout_s, phantom_sampling='lattice'),
                interpreter_comparison=errors,
                reconstruction=('not_applicable_non_imaging' if acquisition.encoding_kind == 'non_imaging'
                                else 'not_enabled_without_verified_encoding_profile'),
                hardware='not_checked')
            files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(report_dir.iterdir()) if path.is_file()}
            report['diagnostic_files_sha256'] = files
            (report_dir / 'acquisition.json').write_text(
                json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            require(hashlib.sha256(source.read_bytes()).hexdigest() == events.execution_sha256,
                    'Legacy execution changed during Koma simulation')
            require(stop_path is None or not Path(stop_path).exists(), 'Legacy Koma acquisition cancelled')
            report_dir.replace(report_target)
    except Exception:
        if raw_published:
            (raw / 'raw.npy').unlink(missing_ok=True)
        (raw / 'acquisition_data.npz').unlink(missing_ok=True)
        raise
    return report


def _execution_reference(events):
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
    data = build_acquisition_data(
        events, backend='koma',
        signal=(samples[:, 4] + 1j*samples[:, 5]).reshape(n, 1, nx),
        trajectory=samples[:, 1:4].reshape(n, nx, 3),
        sample_times_s=samples[:, 0].reshape(n, nx),
        adc_event_ids=adc[:, 0].astype(np.int64), labels=events.labels, dwell_s=adc[:, 2],
        adc_frequency_hz=adc[:, 3], adc_phase_rad=adc[:, 4],
        logical_to_scanner=directions,
        position_m=np.zeros(3) if position_m is None else np.asarray(position_m,dtype=float),
        phase_convention=PHASE_CONVENTION, trajectory_source='koma_simulated',
        system=AcquisitionSystem('KomaMRI', 'CPU Bloch preview 0.15.0', 1.5,
            int(round(42.5774688e6 * 1.5)), geometry_scope,
            'no measured clock; sequence elapsed seconds in adc_samples.tsv',
            ('KomaMRI Bloch, native ADC phase and worker ADC frequency compensation'
             if positioned is not None else 'KomaMRI Bloch, native ADC phase compensation; no additional correction')),
        encoding_kind='cartesian', channel_names=('rx0',))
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


def run_koma(source, output, expected_hash, *, stop_path=None, timeout_s=900, threads=2,
              sampling='lattice', b0_tesla=None):
    """Invoke the pinned Julia project. Cancellation never falls back to hardware."""
    validate_worker_options(timeout_s, threads)
    model_name = phantom_model_name(sampling)
    launcher = (os.environ.get('MRI4ALL_JULIA') or shutil.which('julia')
                or str(Path.home() / '.juliaup/bin/julia'))
    project = ROOT / 'simulation' / 'koma'
    command = [launcher, '+1.13.4', '--startup-file=no', f'--threads={threads}',
               f'--project={project}', str(project / 'acquire.jl'),
               str(source), str(output), expected_hash, sampling]
    if b0_tesla is not None:
        require(sampling == 'legacy', 'Explicit B0 is only supported by the Legacy Koma adapter')
        require(np.isfinite(b0_tesla) and float(b0_tesla) > 0,
                'Koma B0 must be finite and positive')
        command.append(f'{float(b0_tesla):.12g}')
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
                duration_s=float(info[3]), phantom=info[4],
                b0_tesla=(float(b0_tesla) if b0_tesla is not None else DEFAULT_LEGACY_B0_T))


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
        acquisition_artifact = save_acquisition_data_npz(out / 'acquisition_data.npz', acquisition)
        acquisition_artifact['path'] = 'rawdata/acquisition_data.npz'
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
                      acquisition_data=acquisition_artifact,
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


# Explicit, offline CPU-only native-volume execution. No ScanTask or PREPARED.
VOLUME_SAMPLING = 'volume_water'
VOLUME_GEOMETRY_SCOPE = 'synthetic native centred slab; not patient geometry'
VOLUME_RAW_FILES = ('adc_samples.tsv', 'adc_events.tsv', 'adc_slices.tsv',
                    'adc_partitions.tsv', 'rf_centers.tsv', 'phantom_spins.tsv',
                    'koma_info.txt', 'koma.log', 'acquisition.mrd', 'acquisition_data.npz')


def audit_volume_preview(execution):
    """Check a real fixed native 3D GRE, not a Library or task admission."""
    from sequence_backend.adc_events import load_volume_context
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.slice_geometry import _audit_rf_pairs
    from common.acquisition_data import volume_grid_context
    from common.koma_preview import SHARED_HALF_EXTENT_M, MAX_DURATION_S
    path = Path(execution)
    require(path.is_file() and not path.is_symlink(), 'Expected a regular native execution.seq')
    ctx, events = load_volume_context(path)
    grid = volume_grid_context(ctx)
    nx, ny, nz = grid['encoded_matrix']
    # Deliberately small CPU research profile, not hardware safety limits.
    require(max(nx, ny, nz) <= 64 and nx*ny*nz <= 65536
            and 0 < events.duration_s <= MAX_DURATION_S,
            'Volume CPU preview limit: axes <= 64, samples <= 65536, duration <= 60 s')
    frame = np.asarray(grid['logical_to_scanner'], dtype=float)
    seq = _read_sequence(path, template=False, allow_native_volume=True)
    from sequence_backend.slice_geometry import validate_volume_gradient_event
    for i in seq.block_events:
        b = seq.get_block(i)
        for gradient in (b.gx, b.gy, b.gz):
            if gradient is not None:
                validate_volume_gradient_event(gradient)
    slab = _audit_rf_pairs(seq, grid, frame[:, 2], 0., frame, ny*nz)
    np.testing.assert_array_equal([r['rf_block_id'] for r in slab['excitations']], events.rf_block_ids)
    np.testing.assert_array_equal([r['adc_block_id'] for r in slab['excitations']], events.block_ids)
    require(all(r['rf_frequency_hz'] == 0. and 0 < r['nominal_on_resonance_flip_rad'] <= .12
                for r in slab['excitations']), 'Volume requires centred small-tip slab excitation')
    width = slab['small_tip_half_power_width_m']
    require(np.isfinite(width) and 0 < width <= grid['encoded_fov_m'][2],
            'RF spectral width exceeds encoded partition extent')
    # This is an extent check, not an assurance of zero aliasing or ideal RF.
    require(np.all(2*(np.abs(frame.T) @ SHARED_HALF_EXTENT_M) <= np.asarray(grid['encoded_fov_m'])+1e-12),
            'Volume FOV does not cover the fixed water phantom extent')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ctx['execution_sha256'],
            'Volume execution changed during RF audit')
    slab.update(execution_sha256=ctx['execution_sha256'],
                geometry_scope='centred RF slab; spectral estimate only, not measured Bloch width')
    return ctx, events, slab


def compare_volume_labels(events, partitions, slices):
    """Independent Koma PAR/SLC rows, in the same chronological ADC order."""
    n = len(events.block_ids)
    for table, key in ((partitions, 'PAR'), (slices, 'SLC')):
        a = np.asarray(table)
        require(a.shape == (n, 2) and a.dtype.kind in 'iuf' and np.all(np.isfinite(a)),
                'Invalid Koma '+key+' table')
        expected = events.labels.get(key, np.zeros(n, dtype=int))
        np.testing.assert_array_equal(a[:, 0], events.block_ids)
        np.testing.assert_array_equal(a[:, 1], expected, err_msg='Koma '+key+' label mismatch')


def _volume_worker_data(ctx, events, directory, info):
    """Re-read and compare actual worker bytes, no synthetic k or phase."""
    from common.acquisition_data import validate_acquisition, volume_grid_context
    directory = Path(directory)
    samples = np.loadtxt(directory/'adc_samples.tsv', ndmin=2)
    adc = np.loadtxt(directory/'adc_events.tsv', ndmin=2)
    rf = np.loadtxt(directory/'rf_centers.tsv', ndmin=2)
    errors = compare_interpreters(_execution_reference(events), samples, adc, rf, info['duration_s'])
    compare_volume_labels(events, np.loadtxt(directory/'adc_partitions.tsv', ndmin=2),
                          np.loadtxt(directory/'adc_slices.tsv', ndmin=2))
    require(info['execution_sha256'] == ctx['execution_sha256'] and info['phantom'] == SHARED_PHANTOM_NAME,
            'Volume worker provenance mismatch')
    phantom = summarize_shared_phantom(np.loadtxt(directory/'phantom_spins.tsv', ndmin=2), info['spins'])
    frame = np.asarray(volume_grid_context(ctx)['logical_to_scanner'], dtype=float)
    a = koma_acquisition_data(ctx, frame, samples, adc, events, geometry_scope=VOLUME_GEOMETRY_SCOPE)
    validate_acquisition(a, ctx)
    return a, errors, phantom


def _volume_files(directory):
    directory = Path(directory)
    result = {}
    for name in VOLUME_RAW_FILES:
        p = directory/name
        require(p.is_file() and not p.is_symlink(), 'Missing or unsafe volume artifact: '+name)
        with p.open('rb') as f:
            result[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def _volume_worker_info(directory):
    rows = (Path(directory)/'koma_info.txt').read_text(encoding='utf-8').splitlines()
    require(len(rows) == 5, 'Invalid volume worker info')
    return dict(execution_sha256=rows[0], spins=int(rows[1]), threads=int(rows[2]),
                duration_s=float(rows[3]), phantom=rows[4])


def acquire_volume(execution, raw_directory, *, stop_path=None, timeout_s=900, threads=2):
    """Run one signed native 3D execution and atomically publish offline raw data.

    This is not a task scheduler, does not create a Snapshot, and never invokes
    scanner hardware. Uses the fixed water phantom and actual 3D ADC trajectory.
    """
    from .mrd import write_mrd
    from common.koma_preview import available_cpu_count, MAX_PREVIEW_TIMEOUT_S
    validate_worker_options(timeout_s, threads)
    require(threads <= available_cpu_count() and timeout_s <= MAX_PREVIEW_TIMEOUT_S,
            'Volume runtime request exceeds CPU preview limits')
    source, raw = Path(execution).absolute(), Path(raw_directory).absolute()
    require(raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()),
            'Volume raw directory must be existing, empty and regular')
    ctx, events, slab = audit_volume_preview(source)
    require(ctx['validation']['volume_grid'].get('native_profile') is None,
            'Native GRE 3D acquisition remains disabled until its ISMRMRD label mapping is verified')
    require(stop_path is None or not Path(stop_path).exists(), 'Koma acquisition cancelled')
    with tempfile.TemporaryDirectory(prefix='.koma-volume-', dir=raw.parent) as tmp:
        out = Path(tmp)/'rawdata'; out.mkdir()
        try:
            info = run_koma(source, out, ctx['execution_sha256'], stop_path=stop_path,
                            timeout_s=timeout_s, threads=threads, sampling=VOLUME_SAMPLING)
        except Exception as exc:
            try:
                saved = preserve_worker_log(out, raw.parent)
                if saved is not None:
                    exc.add_note(f'Koma worker log: {saved}')
            except OSError as log_exc:
                exc.add_note(f'Could not retain Koma worker log: {log_exc}')
            raise
        require(info == _volume_worker_info(out) and info['threads'] == threads, 'Volume worker info mismatch')
        a, errors, phantom = _volume_worker_data(ctx, events, out, info)
        acquisition_artifact = save_acquisition_data_npz(out/'acquisition_data.npz', a)
        acquisition_artifact['path'] = 'rawdata/acquisition_data.npz'
        mrd = write_mrd(out/'acquisition.mrd', ctx, a, events=events)
        files = _volume_files(out)
        require(mrd['sha256'] == files['acquisition.mrd'], 'Volume MRD bytes changed')
        report = dict(schema_version=1, status='acquired_offline_volume', backend='koma',
            execution_sha256=ctx['execution_sha256'], acquisition='not_authorized', hardware='not_checked',
            julia_version='1.13.4', koma_version='0.15.0',
            runtime_request=dict(sampling=VOLUME_SAMPLING, threads=threads, timeout_s=timeout_s),
            worker=info, slab_geometry=slab, phantom=phantom, interpreter_comparison=errors,
            acquisition_data=acquisition_artifact, files_sha256=files, mrd=mrd)
        (out/'acquisition.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        require(hashlib.sha256(source.read_bytes()).hexdigest() == ctx['execution_sha256'], 'Volume execution changed')
        require(stop_path is None or not Path(stop_path).exists(), 'Koma acquisition cancelled')
        require(raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()), 'Volume raw directory changed')
        out.replace(raw)
    return report


def verify_volume_bundle(execution, raw_directory, ctx, events, report):
    """Re-audit the Koma bundle before reconstruction, not just its JSON claims."""
    raw = Path(raw_directory)
    require(raw.is_dir() and not raw.is_symlink(), 'Unsafe volume raw directory')
    p = raw/'acquisition.json'
    require(p.is_file() and not p.is_symlink() and json.loads(p.read_text(encoding='utf-8')) == report,
            'Volume acquisition report changed')
    require(report.get('schema_version') == 1 and report.get('status') == 'acquired_offline_volume'
            and report.get('backend') == 'koma' and report.get('acquisition') == 'not_authorized'
            and report.get('hardware') == 'not_checked' and report.get('julia_version') == '1.13.4'
            and report.get('koma_version') == '0.15.0' and report.get('execution_sha256') == ctx['execution_sha256'],
            'Invalid Koma volume report')
    require(_volume_files(raw) == report['files_sha256'] and report['mrd']['sha256'] == report['files_sha256']['acquisition.mrd'],
            'Volume raw artifact hash mismatch')
    actual_ctx, _, slab = audit_volume_preview(execution)
    require(actual_ctx == ctx and slab == report['slab_geometry'], 'Volume slab audit mismatch')
    info = _volume_worker_info(raw)
    runtime = report['runtime_request']
    validate_worker_options(runtime['timeout_s'], runtime['threads'])
    require(runtime['sampling'] == VOLUME_SAMPLING and info['threads'] == runtime['threads']
            and info == report['worker'], 'Volume worker request mismatch')
    a, errors, phantom = _volume_worker_data(ctx, events, raw, info)
    require(errors == report['interpreter_comparison'] and phantom == report['phantom'],
            'Volume acquisition audit mismatch')
    from common.acquisition_data import load_acquisition_data_npz
    stored = load_acquisition_data_npz(raw/'acquisition_data.npz')
    np.testing.assert_array_equal(stored.signal, a.signal)
    np.testing.assert_array_equal(stored.trajectory, a.trajectory)
    np.testing.assert_array_equal(stored.sample_times_s, a.sample_times_s)
    require(_volume_files(raw) == report['files_sha256'], 'Volume raw data changed during audit')
    return a
