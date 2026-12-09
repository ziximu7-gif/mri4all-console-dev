"""C3.3 offline MRpro reconstruction of a verified Native GRE 2D MRD."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np

from common.acquisition_data import (
    NATIVE_GRE2D_MRD_PROFILE,
    PHASE_CONVENTION,
    TRAJECTORY_CONVENTION,
    audit_acquisition_grid,
)
from sequence_backend.native_bundle import require
from sequence_backend.native_koma import PROFILE as RAW_PROFILE, check_profile
from services.acq.native_mrd import load_cached_acquisition, prepare_native_mrd
from .pulseq_reconstruction import (
    _reconstruct_aligned_2d,
    check_header,
    checked_file,
    digest,
)


OUTPUT_FILES = frozenset({
    'image_complex.npy',
    'image_magnitude.npy',
    'preview.png',
    'reconstruction.json',
})
LABEL_MAPPING = {
    'LIN': 'idx.kspace_encode_step_1',
    'SLC': 'idx.slice',
    'SEG': 'idx.segment',
    'IMA': 'user_int[0]',
    'all': 'reference_labels.json',
}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path, label: str) -> tuple[dict, bytes]:
    checked_file(path)
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
        require(isinstance(value, dict), f'Invalid {label} record')
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f'Invalid {label} JSON: {exc}') from exc
    return value, raw


def _segment_counts(values: np.ndarray) -> dict[str, int]:
    return {str(int(value)): int(np.count_nonzero(values == value))
            for value in np.unique(values)}


def _verified_inputs(bundle_directory, raw_directory, mrd_directory):
    """Verify C1, C3.1 and C3.2 provenance before touching MRpro."""
    bundle_dir = Path(bundle_directory).expanduser().absolute()
    raw_dir = Path(raw_directory).expanduser().absolute()
    mrd_dir = Path(mrd_directory).expanduser().absolute()
    for path, label in ((bundle_dir, 'Native bundle'),
                        (raw_dir, 'Native raw acquisition'),
                        (mrd_dir, 'Native MRD directory')):
        require(path.is_dir() and not path.is_symlink(),
                f'Missing or unsafe {label} directory: {path}')

    bundle, raw_report, raw_report_sha, context, acquisition, label_record, errors = (
        load_cached_acquisition(bundle_dir, raw_dir)
    )

    expected_files = {'acquisition.mrd', 'reference_labels.json', 'mrd_report.json'}
    require({item.name for item in mrd_dir.iterdir()} == expected_files,
            'Unexpected or missing C3.2 MRD output members')
    mrd_path = checked_file(mrd_dir / 'acquisition.mrd')
    labels_path = checked_file(mrd_dir / 'reference_labels.json')
    report_path = checked_file(mrd_dir / 'mrd_report.json')
    mrd_report, mrd_report_bytes = _read_json(report_path, 'C3.2 MRD report')
    labels, labels_bytes = _read_json(labels_path, 'Native label sidecar')

    raw_labels_path = checked_file(raw_dir / 'reference_labels.json')
    raw_labels_bytes = raw_labels_path.read_bytes()
    require(labels_bytes == raw_labels_bytes and labels == label_record,
            'C3.2 label sidecar differs from the verified C3.1 reference')
    require(mrd_report.get('schema_version') == 1
            and mrd_report.get('profile') == NATIVE_GRE2D_MRD_PROFILE
            and mrd_report.get('status') == 'offline_native_mrd'
            and mrd_report.get('bundle_id') == bundle['bundle_id']
            and mrd_report.get('execution_sha256') == acquisition.execution_sha256
            and mrd_report.get('source_acquisition_sha256') == raw_report_sha
            and mrd_report.get('source_profile') == RAW_PROFILE
            and mrd_report.get('source_files') == raw_report['files']
            and mrd_report.get('metadata') == context['validation']['metadata']
            and mrd_report.get('grid') == context['validation']['grid']
            and mrd_report.get('cross_interpreter_errors') == errors
            and mrd_report.get('labels_sha256') == _sha_bytes(labels_bytes)
            and mrd_report.get('label_mapping') == LABEL_MAPPING
            and mrd_report.get('simulation') == 'reused_verified_cache'
            and mrd_report.get('reconstruction') == 'not_checked'
            and mrd_report.get('hardware') == 'not_checked',
            'C3.2 report provenance does not match the verified C1/C3.1 inputs')

    mrd_info = mrd_report.get('mrd')
    require(isinstance(mrd_info, dict)
            and mrd_info.get('sha256') == digest(mrd_path)
            and mrd_info.get('readouts') == 128
            and mrd_info.get('samples_per_readout') == 256
            and mrd_info.get('receiver_channels') == 1
            and mrd_info.get('trajectory_dimensions') == 3
            and mrd_info.get('phase_convention') == PHASE_CONVENTION
            and mrd_info.get('trajectory_source') == 'koma_simulated'
            and mrd_info.get('roundtrip') == 'passed'
            and mrd_info.get('native_labels_roundtrip') == 'passed',
            'C3.2 MRD identity, layout or round-trip evidence is invalid')

    return dict(
        bundle_dir=bundle_dir,
        raw_dir=raw_dir,
        mrd_dir=mrd_dir,
        bundle=bundle,
        raw_report=raw_report,
        raw_report_sha=raw_report_sha,
        context=context,
        acquisition=acquisition,
        label_record=label_record,
        errors=errors,
        mrd_path=mrd_path,
        labels_path=labels_path,
        report_path=report_path,
        mrd_report=mrd_report,
        mrd_report_bytes=mrd_report_bytes,
        labels_bytes=labels_bytes,
        mrd_sha256=mrd_info['sha256'],
    )


def _read_and_validate_mrd(inputs):
    """Read the original MRD and validate every acquisition without rewriting it."""
    import ismrmrd

    acquisition = inputs['acquisition']
    context = inputs['context']
    metadata = context['validation']['metadata']
    labels = acquisition.labels
    nx, ny, nz = map(int, metadata['encoded_matrix'])
    require((nx, ny, nz) == (256, 128, 1)
            and list(metadata['recon_matrix']) == [128, 128, 1]
            and metadata['readout_oversampling_factor'] == 2.0,
            'Only the verified Native GRE 2D full Cartesian profile is supported')
    require(version('mrpro') == '0.261015' and version('ismrmrd') == '1.14.2',
            'MRpro/ISMRMRD version differs from the verified C3.3 interface')

    required_labels = {'LIN', 'SLC', 'SEG', 'IMA'}
    require(required_labels <= set(labels), 'Missing Native GRE 2D reference labels')
    lin = np.asarray(labels['LIN'])
    slc = np.asarray(labels['SLC'])
    seg = np.asarray(labels['SEG'])
    ima = np.asarray(labels['IMA'])
    require(lin.shape == slc.shape == seg.shape == ima.shape == (128,)
            and all(value.dtype.kind in 'iu' for value in (lin, slc, seg, ima)),
            'Invalid Native GRE 2D label arrays')
    require(np.array_equal(np.sort(lin), np.arange(128))
            and np.all(slc == 0)
            and np.all(np.isin(seg, (0, 1)))
            and np.all(np.isin(ima, (0, 1)))
            and np.array_equal(seg, 1 - ima),
            'Native GRE 2D LIN/SLC/SEG/IMA labels are inconsistent')

    with ismrmrd.File(str(inputs['mrd_path']), 'r') as stream:
        dataset = stream['dataset']
        header = dataset.header
        require(len(dataset.acquisitions) == 128,
                'Native GRE 2D MRD must contain exactly 128 readouts')
        acquisitions = list(dataset.acquisitions)

    fields = check_header(
        header, metadata, acquisition.execution_sha256, ismrmrd, channels=1
    )
    system = header.acquisitionSystemInformation
    require(system.systemVendor == acquisition.system.vendor
            and system.systemModel == acquisition.system.model
            and system.receiverChannels == 1,
            'Native GRE 2D MRD system provenance mismatch')
    np.testing.assert_allclose(system.systemFieldStrength_T,
                               acquisition.system.field_strength_t, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(
        [header.experimentalConditions.H1resonanceFrequency_Hz],
        [acquisition.system.resonance_frequency_hz],
    )

    expected_fields = {
        'MRI4ALL.AcquisitionBackend': acquisition.backend,
        'MRI4ALL.PhaseConvention': acquisition.phase_convention,
        'MRI4ALL.TrajectorySource': acquisition.trajectory_source,
        'MRI4ALL.GeometryScope': acquisition.system.geometry_scope,
        'MRI4ALL.TimestampScope': acquisition.system.timestamp_scope,
        'MRI4ALL.SignalSource': acquisition.system.signal_source,
        'MRI4ALL.NativeLabelMapping':
            'SEG=idx.segment; IMA=user_int[0]; all labels in reference_labels.json',
    }
    for key, value in expected_fields.items():
        require(fields.get(key) == value, 'MRD provenance field mismatch: ' + key)

    mrd_info = inputs['mrd_report']['mrd']
    directions = np.asarray(acquisition.logical_to_scanner, dtype=float)
    position_mm = np.asarray(acquisition.position_m, dtype=float) * 1000.0
    fov = np.asarray(metadata['encoded_fov_m'], dtype=float)
    require(directions.shape == (3, 3) and np.array_equal(position_mm, np.zeros(3)),
            'Native GRE 2D must retain the verified synthetic scanner frame')
    np.testing.assert_array_equal(mrd_info['logical_to_scanner'], directions)
    np.testing.assert_array_equal(mrd_info['position_m'], acquisition.position_m)
    np.testing.assert_array_equal(mrd_info['adc_event_ids'], acquisition.adc_event_ids)
    require(mrd_info['segment_counts'] == _segment_counts(seg)
            and mrd_info['ima_counts'] == _segment_counts(ima),
            'C3.2 segment/IMA counts differ from the original ADC labels')

    data_rows = []
    trajectory_rows = []
    dwell = np.asarray(acquisition.dwell_s, dtype=float)
    require(dwell.shape == (128,) and np.all(np.isfinite(dwell))
            and np.all(dwell > 0), 'Invalid Native ADC dwell values')

    for index, item in enumerate(acquisitions):
        require(item.scan_counter == index
                and item.flags == 0
                and item.encoding_space_ref == 0
                and item.acquisition_time_stamp == 0
                and item.idx.slice == int(slc[index]) == 0
                and item.idx.kspace_encode_step_1 == int(lin[index])
                and item.idx.kspace_encode_step_2 == 0
                and item.idx.segment == int(seg[index])
                and item.user_int[0] == int(ima[index])
                and all(getattr(item.idx, name) == 0 for name in
                        ('average', 'contrast', 'phase', 'repetition', 'set'))
                and item.active_channels == item.available_channels == 1
                and item.number_of_samples == nx
                and item.trajectory_dimensions == 3
                and item.discard_pre == item.discard_post == 0
                and item.center_sample == metadata['center_sample'],
                'Native MRD acquisition header/label mismatch at readout ' + str(index))
        require(np.isfinite(item.sample_time_us) and item.sample_time_us > 0,
                'Invalid MRD dwell at readout ' + str(index))
        np.testing.assert_allclose(item.sample_time_us, dwell[index] * 1e6,
                                   rtol=0, atol=1e-6)
        require(item.data.shape == (1, nx) and item.traj.shape == (nx, 3)
                and np.all(np.isfinite(item.data)) and np.all(np.isfinite(item.traj)),
                'Invalid or nonfinite MRD samples at readout ' + str(index))
        require(int(item.channel_mask[0]) == 1 and not any(item.channel_mask[1:]),
                'Native MRD channel mask mismatch')
        np.testing.assert_array_equal(
            np.column_stack((item.read_dir, item.phase_dir, item.slice_dir)),
            directions.astype(np.float32),
        )
        np.testing.assert_array_equal(item.position, position_mm.astype(np.float32))
        np.testing.assert_array_equal(
            item.data, acquisition.signal[index].astype(np.complex64)
        )
        expected_trajectory = (
            (acquisition.trajectory[index] @ directions) * fov
        ).astype(np.float32)
        np.testing.assert_array_equal(item.traj, expected_trajectory)
        data_rows.append(np.asarray(item.data))
        trajectory_rows.append(np.asarray(item.traj))

    data = np.stack(data_rows, axis=0)
    trajectory = np.stack(trajectory_rows, axis=0)
    require(data.shape == (128, 1, 256)
            and trajectory.shape == (128, 256, 3)
            and np.max(np.abs(data)) > 0,
            'Native MRD data dimensions or signal are invalid')

    order = np.argsort(lin, kind='stable')
    require(np.array_equal(lin[order], np.arange(128)),
            'Native MRD LIN ordering is not a complete Cartesian plane')
    k_scanner = (trajectory.astype(float).reshape(-1, 3) / fov) @ directions.T
    grid_audit = audit_acquisition_grid(
        k_scanner, metadata, directions, labels,
        grid=context['validation']['grid'],
    )
    require(grid_audit['status'] == 'passed_grid_only',
            'Native MRD physical Cartesian grid rejected')

    return header, acquisitions, metadata, data, trajectory, order, grid_audit


def _reconstruct_as_one_validated_grid(header, acquisitions, metadata, data,
                                       trajectory, order):
    """Collapse SEG only in the in-memory MRpro view after source audit."""
    segment_limit = header.encoding[0].encodingLimits.segment
    require(segment_limit is not None, 'Native MRD is missing its SEG encoding limit')
    original_limit = (segment_limit.minimum, segment_limit.maximum, segment_limit.center)
    original_segments = [int(item.idx.segment) for item in acquisitions]
    try:
        # C3.2 has already verified that LIN is a unique complete 2D grid and
        # that SEG/IMA match the exact execution sidecar. These segments are
        # acquisition labels (e.g. calibration vs imaging), not separate images.
        # Collapse only the detached in-memory MRD objects passed to MRpro;
        # never rewrite the source MRD or its original SEG/IMA labels.
        for item in acquisitions:
            item.idx.segment = 0
        segment_limit.minimum = 0
        segment_limit.maximum = 0
        segment_limit.center = 0
        return _reconstruct_aligned_2d(
            header, acquisitions, metadata, data, trajectory, order
        )
    finally:
        for item, value in zip(acquisitions, original_segments):
            item.idx.segment = value
        segment_limit.minimum, segment_limit.maximum, segment_limit.center = original_limit


def reconstruct_native_gre2d(bundle_directory, raw_directory, mrd_directory,
                              output_directory, *, progress=None):
    """Atomically publish a Native GRE 2D MRpro image from verified C3.2 data.

    This is an offline CPU reconstruction only. It does not modify the source
    bundle, raw cache, MRD, task queue, scanner state or hardware.
    """
    output = Path(output_directory).expanduser().absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new reconstruction output directory under an existing parent')
    source_paths = [Path(bundle_directory).expanduser().resolve(),
                    Path(raw_directory).expanduser().resolve(),
                    Path(mrd_directory).expanduser().resolve()]
    require(all(not output.resolve().is_relative_to(source) for source in source_paths),
            'Reconstruction output must be outside all input directories')
    emit = progress if progress is not None else lambda message: None

    emit('[1/4] Verifying C1 bundle, C3.1 cache and C3.2 MRD provenance')
    inputs = _verified_inputs(bundle_directory, raw_directory, mrd_directory)
    mrd_sha = inputs['mrd_sha256']
    mrd_report_sha = _sha_bytes(inputs['mrd_report_bytes'])
    labels_sha = _sha_bytes(inputs['labels_bytes'])

    emit('[2/4] Auditing Native labels, readouts, physical grid and MRD headers')
    (header, acquisitions, metadata, data, trajectory, order,
     grid_audit) = _read_and_validate_mrd(inputs)

    emit('[3/4] Running exact-trajectory MRpro 2D reconstruction')
    image, residual, data_shape = _reconstruct_as_one_validated_grid(
        header, acquisitions, metadata, data, trajectory, order
    )
    expected_image_shape = (metadata['recon_matrix'][1], metadata['recon_matrix'][0])
    require(image.shape == expected_image_shape
            and np.all(np.isfinite(image))
            and np.max(np.abs(image)) > 0
            and np.isfinite(residual),
            'Native GRE 2D MRpro image is invalid')

    emit('[4/4] Rechecking immutable inputs and publishing reconstruction')
    current = _verified_inputs(bundle_directory, raw_directory, mrd_directory)
    require(current['bundle']['bundle_id'] == inputs['bundle']['bundle_id']
            and current['raw_report'] == inputs['raw_report']
            and current['raw_report_sha'] == inputs['raw_report_sha']
            and current['label_record'] == inputs['label_record']
            and current['mrd_sha256'] == mrd_sha
            and _sha_bytes(current['mrd_report_bytes']) == mrd_report_sha
            and _sha_bytes(current['labels_bytes']) == labels_sha,
            'Native GRE 2D input changed during reconstruction')
    require(not output.exists() and not output.is_symlink(),
            'Reconstruction output appeared during processing')

    with tempfile.TemporaryDirectory(prefix='.native-gre2d-mrpro-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        magnitude = np.abs(image)
        np.save(stage / 'image_complex.npy', image, allow_pickle=False)
        np.save(stage / 'image_magnitude.npy', magnitude, allow_pickle=False)

        from matplotlib.figure import Figure
        fig = Figure(figsize=(5.4, 5.4), dpi=140, layout='constrained')
        axes = fig.subplots()
        axes.imshow(magnitude, cmap='gray', origin='lower', interpolation='nearest')
        axes.set_title('KomaMRI / MRpro - Native GRE 2D simulated magnitude')
        axes.set_xlabel('Logical read index')
        axes.set_ylabel('Logical phase index')
        fig.savefig(stage / 'preview.png')

        acquisition = inputs['acquisition']
        mrd_info = inputs['mrd_report']['mrd']
        result = dict(
            schema_version=1,
            profile=NATIVE_GRE2D_MRD_PROFILE,
            status='reconstructed_offline_native_gre2d',
            engine='mrpro',
            mrpro_version=version('mrpro'),
            ismrmrd_version=version('ismrmrd'),
            torch_version=version('torch'),
            algorithm='2d_exact_trajectory_nufft_adjoint',
            bundle_id=inputs['bundle']['bundle_id'],
            execution_sha256=acquisition.execution_sha256,
            source_acquisition_sha256=inputs['raw_report_sha'],
            mrd_sha256=mrd_sha,
            labels_sha256=labels_sha,
            source_profile=RAW_PROFILE,
            source_files=inputs['raw_report']['files'],
            metadata=metadata,
            logical_to_scanner=acquisition.logical_to_scanner.tolist(),
            position_m=acquisition.position_m.tolist(),
            geometry_scope=acquisition.system.geometry_scope,
            timestamp_scope=acquisition.system.timestamp_scope,
            phase_convention=PHASE_CONVENTION,
            trajectory_convention=TRAJECTORY_CONVENTION,
            trajectory_source=acquisition.trajectory_source,
            receiver_channels=1,
            readouts=128,
            samples_per_readout=256,
            lin_complete=True,
            segment_counts=mrd_info['segment_counts'],
            ima_counts=mrd_info['ima_counts'],
            label_mapping=LABEL_MAPPING,
            mrpro_segment_handling=(
                'source SEG/IMA preserved and validated; SEG collapsed only in the '
                'detached in-memory MRpro view after complete unique LIN coverage'
            ),
            image_axis_order='phase_read',
            image_shape=list(image.shape),
            data_shape=list(data_shape),
            signal_peak=float(np.max(np.abs(data))),
            image_magnitude_peak=float(np.max(magnitude)),
            forward_residual_nrmse=float(residual),
            residual_scope='diagnostic_only',
            mrd_grid_audit=grid_audit,
            mrd_grid_max_error_cells_xyz=grid_audit['max_grid_error_cells_xyz'],
            additional_phase_correction=False,
            coil_combination='none_single_channel',
            simulation='reused_verified_cache',
            reconstruction='offline_native_gre2d_mrpro',
            acquisition='not_authorized',
            hardware='not_checked',
        )
        result['files_sha256'] = {
            name: digest(stage / name)
            for name in ('image_complex.npy', 'image_magnitude.npy', 'preview.png')
        }
        (stage / 'reconstruction.json').write_text(
            json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8'
        )
        require({item.name for item in stage.iterdir()} == OUTPUT_FILES,
                'Unexpected Native GRE 2D reconstruction output members')
        require(not output.exists() and not output.is_symlink(),
                'Reconstruction output already exists')
        stage.rename(output)
    return result


def process_native_reconstruction(folder, scan_task, *, progress=None):
    # Run C3.2 + C3.3 inside an explicitly queued Native ScanTask.
    import time

    from common import helper, queue, task
    from common.constants import mri4all_defs, mri4all_paths, mri4all_taskdata
    from common.logger import get_logger
    from common.types import ResultItem

    log = get_logger()
    folder = Path(folder).absolute()
    if (not folder.is_dir() or folder.is_symlink()
            or folder.parent.resolve() != Path(mri4all_paths.DATA_RECON).resolve()):
        log.error("Native reconstruction must be dispatched from DATA_RECON")
        return False

    started = time.monotonic()
    emit = progress if progress is not None else log.info
    try:
        current = task.read_task(folder)
        require(current is not None and current == scan_task,
                "Native ScanTask changed before reconstruction dispatch")
        info = scan_task.native_bundle
        require(info is not None and scan_task.pulseq is None
                and scan_task.sequence == mri4all_defs.IMPORTED_PULSEQ
                and info.status == "recon_queued"
                and info.koma_preview is not None
                and scan_task.journal.fail_stage == "none"
                and scan_task.journal.acquisition_end
                and not scan_task.journal.failed_at
                and not scan_task.journal.reconstruction_start
                and not scan_task.results,
                "Native reconstruction requires an explicitly queued raw-only task")

        bundle_dir = folder / mri4all_taskdata.SEQ
        raw_dir = folder / mri4all_taskdata.RAWDATA
        other_dir = folder / mri4all_taskdata.OTHER
        require(other_dir.is_dir() and not other_dir.is_symlink(),
                "Native task OTHER directory is missing or unsafe")
        mrd_dir = other_dir / "native_mrd"
        output_dir = other_dir / "native_gre2d_mrpro"
        require(not mrd_dir.exists() and not mrd_dir.is_symlink()
                and not output_dir.exists() and not output_dir.is_symlink(),
                "Native reconstruction outputs already exist; refusing to overwrite")

        bundle = task.read_native_draft(folder, scan_task)
        check_profile(bundle)
        require(bundle["bundle_id"] == info.bundle_id,
                "Native task bundle identity mismatch")

        info.status = "recon_running"
        scan_task.journal.reconstruction_start = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError("Unable to persist Native reconstruction start")

        emit("[C3.2] Preparing ISMRMRD from the verified cached Native raw acquisition")
        mrd_report = prepare_native_mrd(
            bundle_dir, raw_dir, mrd_dir, progress=emit
        )
        require(mrd_report.get("status") == "offline_native_mrd"
                and mrd_report.get("bundle_id") == info.bundle_id
                and mrd_report.get("simulation") == "reused_verified_cache",
                "C3.2 Native MRD conversion did not pass its admission checks")

        emit("[C3.3] Reconstructing the verified Native GRE 2D MRD with MRpro")
        result = reconstruct_native_gre2d(
            bundle_dir, raw_dir, mrd_dir, output_dir, progress=emit
        )
        require(result.get("status") == "reconstructed_offline_native_gre2d"
                and result.get("bundle_id") == info.bundle_id
                and result.get("execution_sha256") == mrd_report.get("execution_sha256")
                and result.get("mrd_sha256") == mrd_report.get("mrd", {}).get("sha256")
                and result.get("acquisition") == "not_authorized"
                and result.get("hardware") == "not_checked"
                and result.get("image_shape") == [128, 128]
                and result.get("lin_complete") is True,
                "C3.3 Native MRpro result failed task/provenance admission")

        report_path = checked_file(output_dir / "reconstruction.json")
        saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        require(saved_report == result, "C3.3 reconstruction report read-back mismatch")
        hashes = result.get("files_sha256")
        require(isinstance(hashes, dict), "C3.3 output hashes are missing")
        for name in ("image_complex.npy", "image_magnitude.npy", "preview.png"):
            output_file = checked_file(output_dir / name)
            require(digest(output_file) == hashes.get(name),
                    "C3.3 output hash mismatch: " + name)

        metadata = result["metadata"]
        description = (
            "Offline KomaMRI CPU simulation; synthetic scanner frame, not patient geometry. "
            f"TE={metadata['te_s'] * 1000:.6g} ms, "
            f"TR={metadata['tr_s'] * 1000:.6g} ms."
        )
        info.status = "reconstructed"
        scan_task.processing.recon_mode = "mrpro_native_gre2d"
        scan_task.results = [ResultItem(
            type="image",
            name="Native GRE 2D magnitude",
            description=description,
            file_path=(output_dir / "image_magnitude.npy").relative_to(folder).as_posix(),
            autoload_viewer=1,
            primary=True,
        )]
        scan_task.other["native_reconstruction"] = {
            "status": result["status"],
            "report_path": report_path.relative_to(folder).as_posix(),
            "mrd_report_path": (mrd_dir / "mrd_report.json").relative_to(folder).as_posix(),
            "bundle_id": result["bundle_id"],
            "execution_sha256": result["execution_sha256"],
            "mrd_sha256": result["mrd_sha256"],
        }
        scan_task.journal.reconstruction_end = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError("Unable to persist Native reconstruction result")
        emit("Native GRE 2D MRpro reconstruction complete; hardware was not accessed")
        if not queue.move_task(str(folder), mri4all_paths.DATA_COMPLETE):
            # queue.move_task may leave its own LOCK if the directory rename fails.
            # Remove it here because this worker owns the DATA_RECON task.
            lock_path = folder / "LOCK"
            if lock_path.exists():
                lock_path.unlink()
            raise RuntimeError("Unable to move reconstructed Native task to DATA_COMPLETE")
        return True
    except Exception as exc:
        log.exception("Native GRE 2D reconstruction failed")
        if scan_task is not None and getattr(scan_task, "native_bundle", None) is not None:
            scan_task.native_bundle.status = "recon_failed"
            scan_task.results = []
            scan_task.processing.recon_mode = ""
            scan_task.other["native_reconstruction_failure"] = {
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            scan_task.journal.failed_at = helper.get_datetime()
            scan_task.journal.fail_stage = "reconstruction"
            if not task.write_task(folder, scan_task):
                log.error("Unable to persist Native reconstruction failure state")
        if folder.exists() and folder.parent.resolve() == Path(mri4all_paths.DATA_RECON).resolve():
            if not queue.move_task(str(folder), mri4all_paths.DATA_FAILURE):
                log.error("Unable to move failed Native reconstruction task to DATA_FAILURE")
        return False


def main(argv=None):
    import traceback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--mrd-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = reconstruct_native_gre2d(
            args.bundle, args.raw_dir, args.mrd_dir, args.output_dir,
            progress=lambda message: print(message, flush=True),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
