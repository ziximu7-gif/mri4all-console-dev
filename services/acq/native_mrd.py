"""C3.2: convert a verified cached Native GRE 2D raw acquisition to MRD.

No Julia invocation, sequence regeneration, hardware I/O or reconstruction.
The original C1 bundle and C3.1 raw directory are read-only inputs.  The
metadata context belongs to this adapter, not to an External Pulseq snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from common.acquisition_data import (AcquisitionData, AcquisitionSystem,
    NATIVE_GRE2D_MRD_PROFILE, PHASE_CONVENTION, validate_acquisition)
from sequence_backend.native_bundle import read_native_bundle, require
from sequence_backend.native_koma import PROFILE as RAW_PROFILE, load_reference
from sequence_backend.trajectory import audit_grid
from .mrd import write_mrd
from .pulseq_backend import compare_interpreters, phantom_model_name


RAW_FILES = frozenset({
    'adc_events.tsv', 'adc_samples.tsv', 'adc_slices.tsv', 'koma.log',
    'koma_info.txt', 'phantom_spins.tsv', 'raw.npy', 'reference_labels.json',
    'rf_centers.tsv', 'sample_times.npy', 'trajectory.npy',
})


def _regular(path):
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe file: ' + str(path))
    return path


def _sha(path):
    digest = hashlib.sha256()
    with _regular(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_report(raw):
    require(raw.is_dir() and not raw.is_symlink(), 'Missing or unsafe Native raw directory')
    path = _regular(raw / 'acquisition.json')
    report_bytes = path.read_bytes()
    report = json.loads(report_bytes)
    json.dumps(report, allow_nan=False)
    require(isinstance(report, dict) and report.get('schema_version') == 1
            and report.get('profile') == RAW_PROFILE and report.get('status') == 'acquired_raw_only'
            and report.get('backend') == 'KomaMRI 0.15.0 / Julia 1.13.4 CPU'
            and report.get('hardware') == report.get('reconstruction') == 'not_checked',
            'Expected the C3.1 verified Native raw acquisition report')
    files = report.get('files')
    require(isinstance(files, dict) and set(files) == RAW_FILES
            and {p.name for p in raw.iterdir()} == RAW_FILES | {'acquisition.json'},
            'Unexpected or missing C3.1 raw acquisition files')
    for name in sorted(RAW_FILES):
        require(_sha(raw / name) == files[name], 'Cached acquisition hash mismatch: ' + name)
    return report, hashlib.sha256(report_bytes).hexdigest()


def _numeric_definitions(source, expected_sha):
    """Use the archived definitions themselves, not an invented .seq header."""
    data = _regular(source).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected_sha, 'Native execution changed')
    needed = {'FOV', 'Matrix', 'SlicePositions', 'SliceThickness', 'TE', 'TR',
              'kSpaceCenterLine', 'kSpaceCenterSample'}
    result = {}
    section = None
    for raw in data.decode('utf-8').splitlines():
        line = raw.split('#', 1)[0].strip()
        if line.startswith('[') and line.endswith(']'):
            section = line[1:-1]
        elif section == 'DEFINITIONS' and line:
            key, *values = line.split()
            if key in needed:
                require(key not in result, 'Duplicate Native definition: ' + key)
                result[key] = [float(v) for v in values]
                require(np.all(np.isfinite(result[key])), 'Nonfinite Native definition: ' + key)
    require(set(result) == needed, 'Missing Native GRE 2D definitions')
    return result


def encoding_context(bundle, reference, trajectory, labels):
    """Derive only the narrow, complete single-slice GRE 2D encoding.

    PyPulseqPP v0.0.58 LineReadout uses delta_kx = 1/(OS*FOVx).
    Keep the sampled readout dimension and its larger FOV in encodedSpace;
    preserve the original requested voxel spacing in reconSpace. Do not crop,
    snap, phase-correct or reorient the actual ADC data to make a grid pass.
    """
    p = bundle['parameter_values']
    require((p['n_x'], p['n_y'], p['n_slices']) == (128, 128, 1)
            and p['readout_oversampling'] == 2. and p['ry'] == 1
            and p['partial_fourier_x'] == p['partial_fourier_y'] == 1.,
            'Only the verified fully sampled Native GRE 2D profile is admitted')
    definitions = _numeric_definitions(reference['source'], reference['execution_sha256'])
    fov = [float(p['fov_x']), float(p['fov_y']), float(p['slice_thickness'])]
    np.testing.assert_array_equal(definitions['Matrix'], [128, 128, 1])
    np.testing.assert_allclose(definitions['FOV'], fov, rtol=0, atol=1e-10)
    np.testing.assert_allclose(definitions['SliceThickness'], [fov[2]], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(definitions['SlicePositions'], [0.])
    np.testing.assert_array_equal(definitions['kSpaceCenterSample'], [128.])
    np.testing.assert_array_equal(definitions['kSpaceCenterLine'], [64.])
    require(len(definitions['TE']) == len(definitions['TR']) == 1, 'Expected scalar TE/TR')
    np.testing.assert_allclose([definitions['TE'][0], definitions['TR'][0]],
                               [p['te'], p['tr']], rtol=0, atol=2e-8)
    metadata = dict(encoded_matrix=[256, 128, 1], recon_matrix=[128, 128, 1],
                    encoded_fov_m=[2*fov[0], fov[1], fov[2]], recon_fov_m=fov,
                    readout_oversampling_factor=2., trajectory_type='cartesian',
                    center_sample=128, center_line=64, center_partition=0,
                    te_s=float(reference['timing']['TE']), tr_s=float(reference['timing']['TR']))
    grid = audit_grid(trajectory.reshape(-1, 3).T, [256]*128, labels,
                      metadata['encoded_matrix'], metadata['encoded_fov_m'])
    require(grid['status'] == 'passed_grid_only',
            'Native GRE 2D physical Cartesian grid rejected: ' + '; '.join(grid['errors']))
    require(grid['positive_x_readouts'] == 128 and grid['negative_x_readouts'] == 0
            and grid['lin_to_scanner_y_sign'] in (-1, 1)
            and grid['rev_disagreements_if_logical_read_is_positive_x'] == 0,
            'Unsupported Native GRE 2D readout/phase orientation')
    sign = float(grid['lin_to_scanner_y_sign'])
    frame = np.diag([1., sign, sign])
    return dict(execution_sha256=reference['execution_sha256'],
                validation=dict(native_mrd_profile=NATIVE_GRE2D_MRD_PROFILE,
                                metadata=metadata, grid=grid)), frame


def load_cached_acquisition(bundle_directory, raw_directory):
    """Re-read and cross-check cached data; no call to the Koma worker."""
    source, raw = Path(bundle_directory), Path(raw_directory)
    bundle = read_native_bundle(source)
    reference = load_reference(source, bundle)
    report, report_sha = _read_report(raw)
    require(report['bundle_id'] == bundle['bundle_id']
            and report['execution_sha256'] == reference['execution_sha256'],
            'Cached acquisition does not belong to this exact Native bundle')
    require(report['rf_excitations'] == 153 and report['dummy_excitations'] == 25
            and report['adc_readouts'] == 128 and report['samples_per_readout'] == 256
            and report['total_adc_samples'] == 32768 and report['raw_shape'] == [128, 256]
            and report['raw_dtype'] == 'complex128'
            and report['trajectory_units'] == 'cycles/m, scanner XYZ'
            and report['sample_time_units'] == 'seconds'
            and report['verified_labels'] == ['LIN', 'SLC'], 'Unexpected cached Native ADC layout')
    options = report['options']
    require(isinstance(options, dict) and set(options) == {'sampling', 'threads', 'timeout_s'}
            and options['sampling'] in ('lattice', 'stratified')
            and type(options['threads']) is int and options['threads'] > 0
            and type(options['timeout_s']) is int and options['timeout_s'] > 0,
            'Invalid cached CPU request')
    info = _regular(raw / 'koma_info.txt').read_text(encoding='utf-8').splitlines()
    require(len(info) == 5 and info[0] == reference['execution_sha256']
            and int(info[2]) == options['threads'] and int(info[1]) > 0
            and int(info[1]) == report['phantom']['spin_count']
            and info[4] == report['phantom_model'] == phantom_model_name(options['sampling']),
            'Cached Koma worker identity mismatch')
    np.testing.assert_allclose([float(info[3]), report['duration_s']],
                               reference['duration_s'], rtol=0, atol=1e-9)
    np.testing.assert_allclose([report['measured_timing_s'][k] for k in ('TE', 'TR')],
                               [reference['timing'][k] for k in ('TE', 'TR')], rtol=0, atol=1e-9)
    samples = np.loadtxt(raw / 'adc_samples.tsv', ndmin=2)
    adc = np.loadtxt(raw / 'adc_events.tsv', ndmin=2)
    rf = np.loadtxt(raw / 'rf_centers.tsv', ndmin=2)
    errors = compare_interpreters(reference, samples, adc, rf, float(info[3]))
    labels = {key: np.asarray(value, dtype=np.int64) for key, value in reference['labels'].items()}
    np.testing.assert_array_equal(np.loadtxt(raw / 'adc_slices.tsv', ndmin=2),
                                  np.column_stack((reference['adc'][:, 0], labels['SLC'])))
    label_record = json.loads(_regular(raw / 'reference_labels.json').read_bytes())
    require(label_record == dict(source='pypulseqpp_execution_adc_evolution',
                                koma_cross_checked=['LIN', 'SLC'],
                                labels={key: v.tolist() for key, v in labels.items()}),
            'Cached ADC labels differ from the exact Native execution')
    signal = np.load(raw / 'raw.npy', allow_pickle=False)
    trajectory = np.load(raw / 'trajectory.npy', allow_pickle=False)
    times = np.load(raw / 'sample_times.npy', allow_pickle=False)
    require(signal.shape == (128, 256) and signal.dtype == np.dtype('complex128')
            and trajectory.shape == (128, 256, 3) and trajectory.dtype == np.dtype('float64')
            and times.shape == (128, 256) and times.dtype == np.dtype('float64'),
            'Unexpected cached NPY shape/dtype')
    np.testing.assert_array_equal(signal, (samples[:, 4] + 1j*samples[:, 5]).reshape(128, 256))
    np.testing.assert_array_equal(trajectory, samples[:, 1:4].reshape(128, 256, 3))
    np.testing.assert_array_equal(times, samples[:, 0].reshape(128, 256))
    np.testing.assert_allclose(np.max(np.abs(signal)), report['signal_max_abs'], rtol=1e-12, atol=0)
    context, frame = encoding_context(bundle, reference, trajectory, labels)
    acquisition = AcquisitionData(execution_sha256=reference['execution_sha256'], backend='koma',
        signal=signal[:, None, :], trajectory=trajectory, sample_times_s=times,
        adc_event_ids=reference['adc'][:, 0].astype(np.int64), labels=labels,
        dwell_s=adc[:, 2], logical_to_scanner=frame, position_m=np.zeros(3),
        phase_convention=PHASE_CONVENTION, trajectory_source='koma_simulated',
        system=AcquisitionSystem('KomaMRI', 'CPU Bloch preview 0.15.0', 1.5,
            int(round(42.5774688e6 * 1.5)),
            'synthetic scanner frame only; not patient geometry',
            'no measured clock; sequence elapsed seconds in original sample_times.npy',
            'KomaMRI Bloch, native ADC phase compensation; no additional correction'))
    validate_acquisition(acquisition, context)
    return bundle, report, report_sha, context, acquisition, label_record, errors


def prepare_native_mrd(bundle_directory, raw_directory, output_directory, *, progress=None):
    """Atomically publish a new MRD directory, without modifying either input."""
    output = Path(output_directory).expanduser().absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new MRD output directory under an existing directory')
    # Do not publish a subfolder into one of the immutable input trees.
    for source in (Path(bundle_directory).resolve(), Path(raw_directory).resolve()):
        require(not output.resolve().is_relative_to(source), 'MRD output must be outside its inputs')
    emit = progress if progress is not None else lambda message: None
    emit('[1/3] Verifying cached Native ADC and physical encoding')
    bundle, raw_report, report_sha, context, acquisition, labels, errors = load_cached_acquisition(
        bundle_directory, raw_directory)
    with tempfile.TemporaryDirectory(prefix='.native-mrd-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'mrd'; stage.mkdir()
        emit('[2/3] Writing and reading back ISMRMRD')
        mrd = write_mrd(stage / 'acquisition.mrd', context, acquisition)
        require(mrd['roundtrip'] == mrd['native_labels_roundtrip'] == 'passed',
                'Native MRD round-trip verification failed')
        (stage / 'reference_labels.json').write_bytes(_regular(Path(raw_directory) / 'reference_labels.json').read_bytes())
        require(json.loads((stage / 'reference_labels.json').read_bytes()) == labels
                and _sha(stage / 'reference_labels.json') == raw_report['files']['reference_labels.json'],
                'Native label sidecar changed')
        report = dict(schema_version=1, profile=NATIVE_GRE2D_MRD_PROFILE,
                      status='offline_native_mrd', bundle_id=bundle['bundle_id'],
                      execution_sha256=context['execution_sha256'],
                      source_acquisition_sha256=report_sha, source_files=raw_report['files'],
                      source_profile=RAW_PROFILE, metadata=context['validation']['metadata'],
                      grid=context['validation']['grid'], cross_interpreter_errors=errors,
                      mrd=mrd, labels_sha256=_sha(stage / 'reference_labels.json'),
                      label_mapping={'LIN': 'idx.kspace_encode_step_1', 'SLC': 'idx.slice',
                                     'SEG': 'idx.segment', 'IMA': 'user_int[0]',
                                     'all': 'reference_labels.json'},
                      input_signal_dtype='complex128', output_signal_dtype='complex64',
                      signal_complex64_max_abs_error=float(np.max(np.abs(
                          acquisition.signal - acquisition.signal.astype(np.complex64)))),
                      simulation='reused_verified_cache', reconstruction='not_checked', hardware='not_checked')
        (stage / 'mrd_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        require(read_native_bundle(bundle_directory) == bundle, 'Native bundle changed during MRD conversion')
        current, current_sha = _read_report(Path(raw_directory))
        require(current == raw_report and current_sha == report_sha, 'Cached acquisition changed during MRD conversion')
        require(not output.exists() and not output.is_symlink(), 'MRD output appeared during conversion')
        emit('[3/3] Publishing verified MRD and conversion report')
        stage.rename(output)
    return report


def main(argv=None):
    import traceback
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = prepare_native_mrd(args.bundle, args.raw_dir, args.output_dir,
                                    progress=lambda message: print(message, flush=True))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
