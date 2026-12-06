"""MRpro reconstruction of aligned 2D simulations and offline native volumes.

The MRD is the data source. No legacy phase compensation, synthetic trajectory,
conjugation, sample rounding, fitted normalization, or hardware/patient claims.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np

from sequence_backend.snapshot import read_snapshot, require
from common.acquisition_data import (TRAJECTORY_CONVENTION as CONVENTION, PHASE_CONVENTION,
                                     audit_acquisition_grid, audit_volume_acquisition_grid,
                                     volume_grid_context)
from common.koma_preview import (check_koma_preview_profile, MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
                                 SHARED_PHANTOM_NAME, SHARED_SAMPLING, SHARED_GEOMETRY_SCOPE,
                                 check_shared_slice, shared_normal_phase_bounds)
from sequence_backend.slice_geometry import audit_slice_file


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked_file(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f'Missing or invalid input: {path.name}')
    return path


def check_report(snapshot, report):
    """Dispatch source-specific admission. Only Koma is enabled today."""
    require(report.get('backend') == 'koma', 'Unsupported acquisition backend')
    return check_koma_report(snapshot, report)


def check_koma_report(snapshot, report):
    shared = report['model']['phantom'] == SHARED_PHANTOM_NAME
    position = np.zeros(3)
    positioned = snapshot['validation'].get('fov_position')
    require(report['model'].get('fov_position') == positioned, 'FOV report and snapshot disagree')
    require(positioned is None or shared, 'Positioned FOV requires shared-water acquisition')
    if shared:
        from sequence_backend.fov_position import OBLIQUE_STATUS, compiled_oblique_prescription, checked_fov_center
        oblique = positioned is not None and positioned.get('status') == OBLIQUE_STATUS
        prescribed_frame = None
        geometry = report['model']['slice_geometry']
        if oblique:
            prescribed_frame, normal, offset_m = compiled_oblique_prescription(snapshot)
            require(np.shape(geometry.get('prescribed_normal')) == (3,)
                    and np.allclose(geometry['prescribed_normal'],normal,atol=1e-12,rtol=0)
                    and geometry.get('prescribed_plane_offset_m') == offset_m,
                    'Oblique RF prescription disagrees with compiled execution')
        directions, position = check_shared_slice(snapshot, geometry,prescribed_frame=prescribed_frame)
        if positioned is not None:
            position = checked_fov_center(positioned,snapshot,directions,position,allow_oblique=oblique)
        require(report['worker']['phantom'] == SHARED_PHANTOM_NAME
                and report['worker']['spins'] == 6783
                and report['runtime_request']['sampling'] == SHARED_SAMPLING
                and report['model']['phantom_sampling']['sampling'] == SHARED_SAMPLING,
                'Shared phantom provenance mismatch')
        absolute = report['model']['through_plane_absolute_phase_bound_rad']
        require(isinstance(absolute,(int,float)) and not isinstance(absolute,bool)
                and np.isfinite(absolute) and 0 <= absolute <= MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
                'Missing or excessive absolute normal phase bound')
    else:
        require('slice_geometry' not in report['model'], 'Unexpected slice geometry for central slab')
        directions = check_koma_preview_profile(snapshot)
    require(report['schema_version'] == 1 and report['backend'] == 'koma'
            and report['execution_sha256'] == snapshot['execution_sha256']
            and report['worker']['execution_sha256'] == snapshot['execution_sha256']
            and report['status'] == 'acquired_raw_only'
            and report['koma_version'] == '0.15.0'
            and isinstance(report['model']['phantom'], str) and report['model']['phantom'].strip()
            and report['model']['coils'] == 1
            and report['hardware'] == 'not_checked'
            and report['mrd']['roundtrip'] == 'passed',
            'Unsupported acquisition report or execution identity mismatch')
    # Historical z=0 data remain readable. For a finite-thickness phantom the
    # acquisition must provide a verified through-plane phase-variation bound.
    # The reconstruction does not depend on the name of the anatomical phantom.
    model = report['model']
    phase_span = model.get('through_plane_phase_span_bound_rad')
    if phase_span is None and model['phantom'] == 'brain_phantom2D axial ss=8':
        phase_span = 0.
    require(isinstance(phase_span, (int, float)) and not isinstance(phase_span, bool)
            and np.isfinite(phase_span) and 0 <= phase_span <= MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
            'Missing or excessive through-plane phase variation for a 2D reconstruction')
    m = snapshot['validation']['metadata']
    nx, ny, nz = m['encoded_matrix']
    r = report['mrd']
    require(r['readouts'] == ny and r['samples_per_readout'] == nx
            and r['receiver_channels'] == 1 and r['trajectory_dimensions'] == 3,
            'Acquisition report dimensions disagree with execution')
    np.testing.assert_array_equal(r['logical_to_scanner'], directions)
    if shared:
        require('position_m' in r and 'adc_event_ids' in r, 'Shared MRD lacks geometry/event provenance')
        np.testing.assert_array_equal(r['adc_event_ids'],
            [row['adc_block_id'] for row in model['slice_geometry']['excitations']])
    np.testing.assert_allclose(r.get('position_m',[0.,0.,0.]), position, atol=1e-12, rtol=0)
    # New provenance is optional for historical v1 acquisitions, but if
    # present it must agree with the source-specific signal contract.
    if 'phase_convention' in r or 'trajectory_source' in r or 'adc_event_ids' in r:
        require(r.get('phase_convention') == PHASE_CONVENTION
                and r.get('trajectory_source') == 'koma_simulated', 'Koma signal convention mismatch')
        ids = np.asarray(r.get('adc_event_ids'))
        require(ids.shape == (ny,) and ids.dtype.kind in 'iu' and np.all(ids > 0)
                and np.all(ids[1:] > ids[:-1]), 'Invalid Koma ADC event identities')
    return directions


def check_header(header, metadata, execution_sha, ismrmrd, *, channels=1):
    require(len(header.encoding) == 1, 'Expected one encoding space')
    enc = header.encoding[0]
    require(enc.trajectory == ismrmrd.xsd.trajectoryType('cartesian'), 'Expected Cartesian acquisition')
    for space, key in ((enc.encodedSpace, 'encoded'), (enc.reconSpace, 'recon')):
        np.testing.assert_array_equal([space.matrixSize.x, space.matrixSize.y, space.matrixSize.z],
                                      metadata[key+'_matrix'])
        np.testing.assert_allclose([space.fieldOfView_mm.x, space.fieldOfView_mm.y, space.fieldOfView_mm.z],
                                   np.asarray(metadata[key+'_fov_m'])*1000, atol=1e-6, rtol=1e-7)
    for i, key in enumerate(('center_sample','center_line','center_partition')):
        limit = getattr(enc.encodingLimits, f'kspace_encoding_step_{i}')
        require((limit.minimum, limit.maximum, limit.center) ==
                (0, metadata['encoded_matrix'][i]-1, metadata[key]), 'Encoding limits mismatch')
    np.testing.assert_allclose(header.sequenceParameters.TE, [metadata['te_s']*1000], atol=1e-6, rtol=1e-7)
    np.testing.assert_allclose(header.sequenceParameters.TR, [metadata['tr_s']*1000], atol=1e-6, rtol=1e-7)
    sys = header.acquisitionSystemInformation
    require(type(channels) is int and 1 <= channels <= 64 and sys.receiverChannels == channels,
            'Current reconstruction requires one receive channel' if channels == 1
            else 'MRD receiver channel count mismatch')
    if metadata['encoded_matrix'][2] > 1:
        for name in ('slice','average','contrast','phase','repetition','set','segment'):
            bound = getattr(enc.encodingLimits,name)
            require((bound.minimum,bound.maximum,bound.center) == (0,0,0),
                    'Volume MRD must have singleton '+name)
    pairs = [(p.name,p.value) for p in header.userParameters.userParameterString]
    fields = dict(pairs)
    require(len(fields) == len(pairs) and fields.get('MRI4ALL.ExecutionSHA256') == execution_sha
            and fields.get('MRI4ALL.TrajectoryConvention') == CONVENTION,
            'MRD provenance or trajectory convention mismatch')
    return fields


def check_koma_header(header, fields, report):
    require(header.acquisitionSystemInformation.systemVendor == 'KomaMRI',
            'Unexpected vendor; not a native Koma acquisition')
    if report['model']['phantom'] == SHARED_PHANTOM_NAME:
        scope = SHARED_GEOMETRY_SCOPE
        if report['model'].get('fov_position') is not None:
            from sequence_backend.fov_position import fov_geometry_scope
            scope = fov_geometry_scope(report['model']['fov_position'])
        require(fields.get('MRI4ALL.GeometryScope') == scope, 'Missing verified shared geometry scope')
    keys = ('MRI4ALL.AcquisitionBackend', 'MRI4ALL.PhaseConvention', 'MRI4ALL.TrajectorySource')
    r = report['mrd']
    if any(key in fields for key in keys) or any(key in r for key in ('phase_convention', 'trajectory_source', 'adc_event_ids')):
        require(tuple(fields.get(key) for key in keys) == ('koma', PHASE_CONVENTION, 'koma_simulated')
                and r.get('phase_convention') == PHASE_CONVENTION
                and r.get('trajectory_source') == 'koma_simulated'
                and 'adc_event_ids' in r, 'MRD/report signal convention mismatch')


def check_acquisitions(acqs, metadata, directions, *, grid=None, position_m=None, prescribed_frame=None,
                       first_readout=0, slice_index=0, channels=1, volume_events=None):
    nx, ny, nz = metadata['encoded_matrix']
    volume = nz > 1
    nread = ny*nz
    if volume:
        require(volume_events is not None and grid is not None and slice_index == first_readout == 0
                and prescribed_frame is None and type(channels) is int and 1 <= channels <= 64,
                'Missing native volume context or unsupported acquisition layout')
    else:
        require(nz == 1 and channels == 1 and volume_events is None, 'Expected one receive channel in a 2D plane')
    require(len(acqs) == nread, 'MRD readout count mismatch')
    position_mm = (np.zeros(3) if position_m is None else np.asarray(position_m)*1000).astype(np.float32)
    lin, par = [], []
    for i, a in enumerate(acqs):
        require(a.scan_counter == first_readout+i and a.idx.slice == slice_index
                and a.flags == 0 and a.encoding_space_ref == 0
                and a.active_channels == a.available_channels == channels
                and a.number_of_samples == nx and a.trajectory_dimensions == 3
                and a.discard_pre == a.discard_post == 0
                and a.center_sample == metadata['center_sample']
                and np.isfinite(a.sample_time_us) and a.sample_time_us > 0,
                'Unexpected acquisition header, flags, sample layout, or dwell')
        require(all(getattr(a.idx,k) == 0 for k in ('average',
                                                  'contrast', 'phase', 'repetition', 'set', 'segment'))
                and (volume or a.idx.kspace_encode_step_2 == 0), 'Unsupported encoding counter')
        if volume:
            require(int(a.channel_mask[0]) == (1 << channels)-1
                    and not any(a.channel_mask[1:]), 'MRD volume channel mask mismatch')
        require(a.data.shape == (channels,nx) and a.traj.shape == (nx,3)
                and (not volume or (a.data.dtype.kind == 'c' and a.traj.dtype.kind == 'f'))
                and np.all(np.isfinite(a.data)) and np.all(np.isfinite(a.traj)),
                'Nonfinite or invalid MRD samples')
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)),
                                      np.asarray(directions,dtype=np.float32))
        np.testing.assert_array_equal(a.position, position_mm)
        lin.append(int(a.idx.kspace_encode_step_1))
        par.append(int(a.idx.kspace_encode_step_2))
    if not volume:
        require(sorted(lin) == list(range(ny)), 'Incomplete or duplicate LIN coverage')
    dwell = np.asarray([a.sample_time_us for a in acqs], dtype=float)
    require(np.max(np.abs(dwell-dwell[0])) <= 1e-6, 'Nonuniform ADC dwell')
    data = np.stack([a.data for a in acqs])
    traj = np.stack([a.traj for a in acqs])
    require(np.max(np.abs(data)) > 0, 'Empty MRD signal')
    k_scanner = (traj.astype(float).reshape(-1,3)/metadata['encoded_fov_m']) @ directions.T
    if volume:
        # MRD contains dwell, not the original sequence-relative ADC times.
        # Use the exact nominal execution timeline only for the grid audit;
        # independently verify stored dwell and chronological LIN/PAR.
        np.testing.assert_array_equal(lin, volume_events.labels['LIN'])
        np.testing.assert_array_equal(par, volume_events.labels['PAR'])
        np.testing.assert_allclose(dwell, volume_events.dwell_s*1e6, atol=1e-6, rtol=1e-7)
        audit = audit_volume_acquisition_grid(k_scanner,metadata,directions,{'LIN':lin,'PAR':par},grid,
            sample_times_s=volume_events.sample_times_s,dwell_s=volume_events.dwell_s[0])
        order = np.asarray(audit['readout_order'],dtype=int)
    else:
        audit = audit_acquisition_grid(k_scanner,metadata,directions,{'LIN':lin},grid,
                                       prescribed_frame=prescribed_frame)
        order = np.argsort(lin)
    return data, traj, order, audit


def _exact_mrpro_trajectory(xyz):
    """Construct an uncompressed KTrajectory from a 6D logical XYZ array.

    In MRpro 0.261015, repeat_detection_tolerance=None disables the
    KTrajectory-specific compression, but Dataclass.__post_init__ separately
    compresses repeats (including near repeats) unless the class opts out.
    Disable both; the ordinary MRpro KData sorter is still checked below.
    """
    import torch
    from mrpro.data import KTrajectory

    class ExactKTrajectory(KTrajectory, auto_reduce_repeats=False):
        """Use the base class's documented subclass option, not a monkey patch."""

    xyz = np.asarray(xyz)
    require(xyz.ndim == 6 and xyz.shape[-1] == 3
            and xyz.dtype.kind == 'f' and np.all(np.isfinite(xyz)),
            'Expected a finite 6D logical XYZ trajectory')
    # Independent copy: the MRD array must not share writable tensor storage.
    tensor = torch.from_numpy(np.array(xyz, copy=True, order='C'))
    trajectory = ExactKTrajectory.from_tensor(tensor, stack_dim=-1, axes_order='xyz',
        repeat_detection_tolerance=None, grid_detection_tolerance=0.0)
    for axis, key in enumerate(('kx','ky','kz')):
        np.testing.assert_array_equal(getattr(trajectory,key).detach().cpu().numpy(),
                                      xyz[...,axis], err_msg='Exact MRD trajectory was reduced')
    return trajectory


def _mrpro_reduce_coordinate_once(value):
    """Independent numpy replay of the pinned MRpro real-coordinate reduction."""
    # MRpro selects all singleton axes from the SAME original tensor, then
    # slices them together. A second pass may reduce another axis that only
    # became a near-repeat after the first pass. Do not round or average.
    index = tuple(slice(0,1) if np.all(np.ptp(value, axis=dim) <= 1e-6)
                  else slice(None) for dim in range(value.ndim))
    return value[index]


def _check_mrpro_reduced_coordinate(actual, expected):
    """Check the sorted coordinate against exact MRD and MRpro's two reductions.

    KData.reshape_by_idx constructs an ordinary KTrajectory (implicit
    Dataclass reduction) and calls traj._reduce_repeats_() again. Its
    input has not been reduced before sorting, because we use the exact
    subclass. Accept only the exact full tensor or these exact reductions,
    never a tolerance-based substitution or a different LIN permutation.
    The validated reduced tensor is NOT used in the NUFFT.
    """
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.ndim == expected.ndim == 5
            and all(a == 1 or a == b for a,b in zip(actual.shape, expected.shape))
            and np.all(np.isfinite(actual)) and np.all(np.isfinite(expected)),
            'Invalid MRpro reduced trajectory shape or values')
    once = _mrpro_reduce_coordinate_once(expected)
    twice = _mrpro_reduce_coordinate_once(once)
    require(any(np.array_equal(actual, candidate) for candidate in (expected, once, twice)),
            'Unexpected MRpro trajectory sorting/reduction')


def _reconstruct_aligned_2d(header, acqs, m, data, traj, order):
    """Preserve the single-plane numerical interface and result layout."""
    require(m['encoded_matrix'][2] == m['recon_matrix'][2] == data.shape[1] == 1,
            'Expected a single-coil 2D reconstruction')
    image, residual, shape = _reconstruct_aligned_cartesian(header, acqs, m, data, traj, order)
    return image[0,0], residual, shape


def _reconstruct_aligned_cartesian(header, acqs, m, data, traj, order):
    """Shared MRpro core after admission; complex coil images in C,Z,Y,X."""
    import torch
    from mrpro.data import KData
    from mrpro.operators import NonUniformFastFourierOp

    nx, ny, nz = m['encoded_matrix']
    rx, ry, rz = m['recon_matrix']
    channels = data.shape[1]
    # Give MRpro the EXACT chronological samples. A normal KTrajectory
    # constructor would compress the original first readout before LIN sort.
    kt = _exact_mrpro_trajectory(traj[:,None,None,None,:,:])
    kd = KData.from_ismrmrd(header, acqs, trajectory=kt, acquisition_filter_criterion=None)
    expected_shape = (1,channels,nz,ny,nx)
    require(tuple(kd.data.shape) == expected_shape, 'Unexpected MRpro k-space layout')
    require(tuple(kd.header.encoding_matrix.zyx) == (nz,ny,nx)
            and tuple(kd.header.recon_matrix.zyx) == (rz,ry,rx), 'MRpro matrix mismatch')
    expected_data = data[order].reshape(nz,ny,channels,nx).transpose(2,0,1,3)[None]
    np.testing.assert_array_equal(kd.data.detach().cpu().numpy(), expected_data)
    # Validate MRpro's data sorting above and its trajectory reduction here.
    # Its reshape_by_idx compresses near repeats even when construction set
    # repeat_detection_tolerance=None. Work from independent (PAR, LIN) order.
    exact_xyz = np.ascontiguousarray(traj[order].reshape(1,1,nz,ny,nx,3))
    for axis, key in enumerate(('kx','ky','kz')):
        _check_mrpro_reduced_coordinate(getattr(kd.traj,key).detach().cpu().numpy(),
                                        exact_xyz[...,axis])
    # Do not let the operator input silently compress the original samples
    # again. Keep the physical normal coordinate as well; the admitted 2D
    # projection operator deliberately uses the read/phase coordinates.
    exact_traj = _exact_mrpro_trajectory(exact_xyz)
    # The admitted plane uses only read/phase; the native volume uses all
    # three coordinates. Use the encoded matrix for scaling, including 2D OS.
    directions = ('y','x') if nz == 1 else ('z','y','x')
    op = NonUniformFastFourierOp(direction=directions, recon_matrix=kd.header.recon_matrix,
                                 encoding_matrix=kd.header.encoding_matrix,traj=exact_traj)
    with torch.no_grad():
        image, = op.H(kd.data)
        require(tuple(image.shape) == (1,channels,rz,ry,rx), 'Unexpected MRpro image layout')
        predicted, = op(image)
        # Diagnostic only: a static Fourier model cannot exactly model arbitrary
        # Bloch contrast evolution, discretized phantom or off-grid spins.
        residual = float((torch.linalg.vector_norm(predicted-kd.data)/torch.linalg.vector_norm(kd.data)).item())
    image = image.detach().cpu().numpy()[0]
    require(np.all(np.isfinite(image)) and np.max(np.abs(image)) > 0 and np.isfinite(residual),
            'Nonfinite or empty reconstructed image')
    return image, residual, expected_shape


def reconstruct_volume_mrd(path, execution, report, *, koma_report=None):
    """Offline MRD -> complex C,Z,Y,X, re-auditing the exact native execution.

    Analytic fixtures retain the existing path. Real Koma volumes require the
    separately verified raw bundle. Production queue gates are unchanged.
    """
    import ismrmrd
    from sequence_backend.adc_events import load_volume_context

    require(version('mrpro') == '0.261015' and version('ismrmrd') == '1.14.2',
            'MRpro/ISMRMRD version differs from the verified interface')
    execution = checked_file(execution)
    snapshot, events = load_volume_context(execution)
    grid = volume_grid_context(snapshot)
    m = snapshot['validation']['metadata']
    nx, ny, nz = m['encoded_matrix']
    channels = report.get('receiver_channels')
    expected_backend, expected_trajectory = ('analytic_fixture', 'analytic_fixture') if koma_report is None else ('koma', 'koma_simulated')
    require(type(channels) is int and 1 <= channels <= 64
            and report.get('status') == 'offline_volume_mrd'
            and report.get('volume_grid_profile') == grid['profile']
            and report.get('acquisition') == 'not_authorized' and report.get('hardware') == 'not_checked'
            and report.get('execution_sha256') == snapshot['execution_sha256']
            and report.get('backend') == expected_backend and report.get('trajectory_source') == expected_trajectory
            and report.get('phase_convention') == PHASE_CONVENTION
            and report.get('roundtrip') == 'passed' and report.get('trajectory_dimensions') == 3
            and report.get('readouts') == ny*nz and report.get('samples_per_readout') == nx,
            'Unsupported offline volume acquisition report')
    frame = np.asarray(grid['logical_to_scanner'],dtype=float)
    np.testing.assert_array_equal(report['logical_to_scanner'],frame)
    np.testing.assert_array_equal(report['position_m'],np.zeros(3))
    np.testing.assert_array_equal(report['adc_event_ids'],events.block_ids)
    path = checked_file(path)
    sha = digest(path)
    require(sha == report['sha256'], 'MRD SHA256 mismatch')
    actual = None
    if koma_report is not None:
        from services.acq.pulseq_backend import verify_volume_bundle
        require(channels == 1 and path.name == 'acquisition.mrd' and report == koma_report.get('mrd'),
                'Koma volume needs its original one-channel MRD bundle')
        actual = verify_volume_bundle(execution, path.parent, snapshot, events, koma_report)
    with ismrmrd.File(str(path),'r') as f:
        ds = f['dataset']
        header = ds.header
        require(len(ds.acquisitions) == ny*nz, 'MRD volume readout count mismatch')
        acqs = list(ds.acquisitions)
    fields = check_header(header,m,snapshot['execution_sha256'],ismrmrd,channels=channels)
    require(fields.get('MRI4ALL.AcquisitionBackend') == expected_backend
            and fields.get('MRI4ALL.TrajectorySource') == expected_trajectory
            and fields.get('MRI4ALL.PhaseConvention') == PHASE_CONVENTION,
            'MRD volume provenance mismatch')
    data,traj,order,audit = check_acquisitions(acqs,m,frame,grid=grid,
        position_m=np.zeros(3),channels=channels,volume_events=events)
    if actual is not None:
        from services.acq.pulseq_backend import VOLUME_GEOMETRY_SCOPE
        require(header.acquisitionSystemInformation.systemVendor == 'KomaMRI'
                and fields.get('MRI4ALL.GeometryScope') == VOLUME_GEOMETRY_SCOPE,
                'Koma volume MRD geometry/system provenance mismatch')
        np.testing.assert_array_equal(data, actual.signal.astype(np.complex64))
        np.testing.assert_array_equal(traj, ((actual.trajectory@frame)*m['encoded_fov_m']).astype(np.float32))
    image,residual,shape = _reconstruct_aligned_cartesian(header,acqs,m,data,traj,order)
    require(digest(path) == sha and digest(execution) == snapshot['execution_sha256'],
            'Volume source changed during reconstruction')
    return image, dict(schema_version=1,engine='mrpro',algorithm='3d_exact_trajectory_nufft_adjoint',
        status=('reconstructed_offline_volume_fixture' if actual is None else 'reconstructed_offline_koma_volume'), execution_sha256=snapshot['execution_sha256'],
        mrd_sha256=sha, mrpro_version=version('mrpro'), ismrmrd_version=version('ismrmrd'),
        torch_version=version('torch'), profile=grid['profile'], acquisition='not_authorized',
        hardware='not_checked', trajectory_convention=CONVENTION, phase_convention=PHASE_CONVENTION,
        logical_to_scanner=frame.tolist(),position_m=[0.,0.,0.],
        encoded_matrix=m['encoded_matrix'],recon_matrix=m['recon_matrix'],
        encoded_fov_m=m['encoded_fov_m'],recon_fov_m=m['recon_fov_m'],receiver_channels=channels,
        image_axis_order='channel_partition_phase_read', image_shape=list(image.shape),
        data_shape=list(shape), coil_combination='none', additional_phase_correction=False,
        forward_residual_nrmse=residual,residual_scope='diagnostic_only',
        mrd_grid_max_error_cells_xyz=audit['max_error_normalized'],
        timestamp_scope=('nominal execution ADC times; MRD dwell independently checked; no measured clock' if actual is None
                         else 'verified Koma ADC times and MRD dwell; no measured clock'))


def reconstruct_mrd(path, snapshot, report):
    """Return the complex image in logical (phase, read) order and diagnostics."""
    import ismrmrd

    require(version('mrpro') == '0.261015' and version('ismrmrd') == '1.14.2',
            'MRpro/ISMRMRD version differs from the verified interface')
    directions = check_report(snapshot, report)
    path = checked_file(path)
    sha = digest(path)
    require(sha == report['mrd']['sha256'], 'MRD SHA256 mismatch')
    m = snapshot['validation']['metadata']
    nx, ny, _ = m['encoded_matrix']
    # Dataset API in ISMRMRD 1.14.2 opens read/write; use a read-only File
    # handle instead so reconstruction cannot modify the original raw data.
    with ismrmrd.File(str(path), 'r') as f:
        ds = f['dataset']
        header = ds.header
        require(len(ds.acquisitions) == ny, 'MRD readout count mismatch')
        acqs = list(ds.acquisitions)
    fields = check_header(header,m,snapshot['execution_sha256'],ismrmrd)
    check_koma_header(header, fields, report)
    shared = report['model']['phantom'] == SHARED_PHANTOM_NAME
    position = report['mrd'].get('position_m',[0.,0.,0.])
    geometry_scope = SHARED_GEOMETRY_SCOPE if shared else 'synthetic_single_slice_projection_not_patient_geometry'
    prescribed_frame = None
    if report['model'].get('fov_position') is not None:
        from sequence_backend.fov_position import OBLIQUE_STATUS, compiled_oblique_prescription, fov_geometry_scope
        positioned = report['model']['fov_position']
        geometry_scope = fov_geometry_scope(positioned)
        if positioned.get('status') == OBLIQUE_STATUS:
            prescribed_frame, _, _ = compiled_oblique_prescription(snapshot)
    data, traj, order, audit = check_acquisitions(acqs,m,directions,
        grid=snapshot['validation']['grid'], position_m=position, prescribed_frame=prescribed_frame)
    if shared:
        k = (traj.astype(float).reshape(-1,3)/m['encoded_fov_m']) @ directions.T
        shared_normal_phase_bounds(k,directions)
    image, residual, expected_shape = _reconstruct_aligned_2d(header, acqs, m, data, traj, order)
    require(digest(path) == sha, 'MRD changed during reconstruction')
    return image, dict(schema_version=1, engine='mrpro', mrpro_version=version('mrpro'),
                       ismrmrd_version=version('ismrmrd'), torch_version=version('torch'),
                       algorithm='2d_exact_trajectory_nufft_adjoint',
                       status='reconstructed_simulation_preview', execution_sha256=snapshot['execution_sha256'],
                       mrd_sha256=sha, trajectory_convention=CONVENTION,
                       logical_to_scanner=directions.tolist(), position_m=position,
                       physical_grid_audit_axes='logical_xyz' if prescribed_frame is not None or snapshot['validation']['grid'].get('profile') == 'oriented_single_plane_cartesian_grid_v1' else 'scanner_xyz',
                       recon_matrix=m['recon_matrix'], recon_fov_m=m['recon_fov_m'],
                       encoded_matrix=m['encoded_matrix'], encoded_fov_m=m['encoded_fov_m'],
                       image_axis_order='phase_read', data_shape=list(expected_shape),
                       image_shape=list(image.shape), signal_peak=float(np.max(np.abs(data))),
                       image_magnitude_peak=float(np.max(np.abs(image))),
                       forward_residual_nrmse=residual, residual_scope='diagnostic_only',
                       mrd_grid_max_error_cells_xyz=audit['max_grid_error_cells_xyz'],
                       geometry_scope=geometry_scope,
                       acquisition_model=report['model'],
                       additional_phase_correction=False, hardware='not_checked')


def reconstruct(folder, output):
    """Read an acquired task and atomically publish a new image result directory."""
    from matplotlib.figure import Figure
    folder, output = Path(folder).resolve(), Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Output must be a new directory under an existing parent')
    source = folder/'seq'
    snapshot = read_snapshot(source)
    raw = folder/'rawdata'
    report = json.loads(checked_file(raw/'acquisition.json').read_text(encoding='utf-8'))
    if report['model']['phantom'] == SHARED_PHANTOM_NAME:
        geometry = report['model']['slice_geometry']
        verified = audit_slice_file(source/'execution.seq',geometry['prescribed_normal'],geometry['prescribed_plane_offset_m'])
        require(verified == geometry, 'Stored RF audit differs from exact execution')
        from sequence_backend.fov_position import audit_fov_execution
        positioned = audit_fov_execution(source/'execution.seq',snapshot)
        require(positioned == snapshot['validation'].get('fov_position') == report['model'].get('fov_position'),
                'Stored FOV audit differs from exact execution')
        require(digest(checked_file(raw/'phantom_spins.tsv')) == report['model']['phantom_sampling']['file_sha256'],
                'Shared phantom file hash mismatch')
    image, result = reconstruct_mrd(raw/'acquisition.mrd',snapshot,report)
    with tempfile.TemporaryDirectory(prefix='.mrpro-stage-',dir=output.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        magnitude = np.abs(image)
        np.save(stage/'image_complex.npy',image,allow_pickle=False)
        np.save(stage/'image_magnitude.npy',magnitude,allow_pickle=False)
        fig = Figure(figsize=(5.4,5.4),dpi=140,layout='constrained')
        ax = fig.subplots()
        ax.imshow(magnitude,cmap='gray',origin='lower',interpolation='nearest')
        ax.set_title('KomaMRI / MRpro - simulated magnitude')
        ax.set_xlabel('Logical read index')
        ax.set_ylabel('Logical phase index')
        fig.savefig(stage/'preview.png')
        result['files_sha256'] = {name:digest(stage/name) for name in
                                  ('image_complex.npy','image_magnitude.npy','preview.png')}
        (stage/'reconstruction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(read_snapshot(source) == snapshot, 'Task snapshot changed during reconstruction')
        require(digest(raw/'acquisition.mrd') == result['mrd_sha256'], 'Acquisition changed during reconstruction')
        require(not output.exists() and not output.is_symlink(), 'Output already exists')
        stage.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Already acquired task folder (read only)')
    parser.add_argument('--output-dir',type=Path,required=True,help='New result directory')
    args = parser.parse_args(argv)
    report = reconstruct(args.source,args.output_dir)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
