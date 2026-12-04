"""MRpro reconstruction of an acquired, aligned 2D Pulseq simulation.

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
from sequence_backend.trajectory import audit_grid
from services.acq.pulseq_backend import check_profile, MAX_THROUGH_PLANE_PHASE_SPAN_RAD

CONVENTION = 'logical_xyz_cycles_per_m_times_encoded_fov_m'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked_file(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f'Missing or invalid input: {path.name}')
    return path


def check_report(snapshot, report):
    directions = check_profile(snapshot)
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
    return directions


def check_header(header, metadata, execution_sha, ismrmrd):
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
    require(sys.systemVendor == 'KomaMRI' and sys.receiverChannels == 1,
            'Unexpected vendor or coil count; not a native Koma acquisition')
    pairs = [(p.name,p.value) for p in header.userParameters.userParameterString]
    fields = dict(pairs)
    require(len(fields) == len(pairs) and fields.get('MRI4ALL.ExecutionSHA256') == execution_sha
            and fields.get('MRI4ALL.TrajectoryConvention') == CONVENTION,
            'MRD provenance or trajectory convention mismatch')


def check_acquisitions(acqs, metadata, directions):
    nx, ny, nz = metadata['encoded_matrix']
    require(len(acqs) == ny, 'MRD readout count mismatch')
    lin = []
    for i, a in enumerate(acqs):
        require(a.scan_counter == i and a.flags == 0 and a.encoding_space_ref == 0
                and a.active_channels == a.available_channels == 1
                and a.number_of_samples == nx and a.trajectory_dimensions == 3
                and a.discard_pre == a.discard_post == 0
                and a.center_sample == metadata['center_sample']
                and np.isfinite(a.sample_time_us) and a.sample_time_us > 0,
                'Unexpected acquisition header, flags, sample layout, or dwell')
        require(all(getattr(a.idx,k) == 0 for k in ('kspace_encode_step_2', 'average', 'slice',
                                                  'contrast', 'phase', 'repetition', 'set', 'segment')),
                'Unsupported encoding counter')
        require(a.data.shape == (1,nx) and a.traj.shape == (nx,3)
                and np.all(np.isfinite(a.data)) and np.all(np.isfinite(a.traj)),
                'Nonfinite or invalid MRD samples')
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)), directions)
        np.testing.assert_array_equal(a.position, [0.,0.,0.])
        lin.append(int(a.idx.kspace_encode_step_1))
    require(sorted(lin) == list(range(ny)), 'Incomplete or duplicate LIN coverage')
    dwell = np.asarray([a.sample_time_us for a in acqs], dtype=float)
    require(np.max(np.abs(dwell-dwell[0])) <= 1e-6, 'Nonuniform ADC dwell')
    data = np.stack([a.data for a in acqs])
    traj = np.stack([a.traj for a in acqs])
    require(np.max(np.abs(data)) > 0, 'Empty MRD signal')
    k_scanner = (traj.astype(float).reshape(-1,3)/metadata['encoded_fov_m']) @ directions.T
    audit = audit_grid(k_scanner.T, [nx]*ny, {'LIN': lin}, metadata['encoded_matrix'], metadata['encoded_fov_m'])
    require(audit['status'] == 'passed_grid_only'
            and audit['positive_x_readouts'] == ny
            and audit['lin_to_scanner_y_sign'] == directions[1,1],
            'Stored MRD trajectory disagrees with the declared Cartesian profile')
    return data, traj, np.argsort(lin), audit


def reconstruct_mrd(path, snapshot, report):
    """Return the complex image in logical (phase, read) order and diagnostics."""
    import ismrmrd
    import torch
    from mrpro.data import KData, KTrajectory
    from mrpro.operators import NonUniformFastFourierOp

    require(version('mrpro') == '0.261015' and version('ismrmrd') == '1.14.2',
            'MRpro/ISMRMRD version differs from the verified interface')
    directions = check_report(snapshot, report)
    path = checked_file(path)
    sha = digest(path)
    require(sha == report['mrd']['sha256'], 'MRD SHA256 mismatch')
    m = snapshot['validation']['metadata']
    nx, ny, _ = m['encoded_matrix']
    rx, ry, _ = m['recon_matrix']
    # Dataset API in ISMRMRD 1.14.2 opens read/write; use a read-only File
    # handle instead so reconstruction cannot modify the original raw data.
    with ismrmrd.File(str(path), 'r') as f:
        ds = f['dataset']
        header = ds.header
        require(len(ds.acquisitions) == ny, 'MRD readout count mismatch')
        acqs = list(ds.acquisitions)
    check_header(header,m,snapshot['execution_sha256'],ismrmrd)
    data, traj, order, audit = check_acquisitions(acqs,m,directions)
    # Give MRpro chronological samples; it sorts data and trajectory together
    # by encoding indices. Check the sort against the independent LIN order.
    kt = KTrajectory.from_tensor(torch.from_numpy(traj[:,None,None,None,:,:]),
                                 stack_dim=-1, axes_order='xyz',
                                 repeat_detection_tolerance=None, grid_detection_tolerance=0.0)
    kd = KData.from_ismrmrd(header, acqs, trajectory=kt, acquisition_filter_criterion=None)
    expected_shape = (1,1,1,ny,nx)
    require(tuple(kd.data.shape) == expected_shape, 'Unexpected MRpro k-space layout')
    require(tuple(kd.header.encoding_matrix.zyx) == (1,ny,nx)
            and tuple(kd.header.recon_matrix.zyx) == (1,ry,rx), 'MRpro matrix mismatch')
    np.testing.assert_array_equal(kd.data.detach().cpu().numpy().reshape(ny,nx), data[order,0,:])
    for axis, key in enumerate(('kx','ky','kz')):
        t = getattr(kd.traj,key).expand(expected_shape).cpu().numpy().reshape(ny,nx)
        np.testing.assert_array_equal(t,traj[order,:,axis])
    # Single-slice signal: Koma includes the through-plane spin distribution,
    # and acquisition has bounded the phase variation due to sampled kz.
    # Keep all three physical coordinates in MRD; the image is a 2D projection,
    # not a reconstructed volume. Use encoded matrix for scaling, including OS.
    op = NonUniformFastFourierOp(direction=('y','x'), recon_matrix=kd.header.recon_matrix,
                                 encoding_matrix=kd.header.encoding_matrix,traj=kd.traj)
    with torch.no_grad():
        image, = op.H(kd.data)
        require(tuple(image.shape) == (1,1,1,ry,rx), 'Unexpected MRpro image layout')
        predicted, = op(image)
        # Diagnostic only: a static Fourier model cannot exactly model arbitrary
        # Bloch contrast evolution, discretized phantom or off-grid spins.
        residual = float((torch.linalg.vector_norm(predicted-kd.data)/torch.linalg.vector_norm(kd.data)).item())
    image = image.detach().cpu().numpy().reshape(ry,rx)
    require(np.all(np.isfinite(image)) and np.max(np.abs(image)) > 0 and np.isfinite(residual),
            'Nonfinite or empty reconstructed image')
    require(digest(path) == sha, 'MRD changed during reconstruction')
    return image, dict(schema_version=1, engine='mrpro', mrpro_version=version('mrpro'),
                       ismrmrd_version=version('ismrmrd'), torch_version=version('torch'),
                       algorithm='2d_exact_trajectory_nufft_adjoint',
                       status='reconstructed_simulation_preview', execution_sha256=snapshot['execution_sha256'],
                       mrd_sha256=sha, trajectory_convention=CONVENTION,
                       logical_to_scanner=directions.tolist(),
                       recon_matrix=m['recon_matrix'], recon_fov_m=m['recon_fov_m'],
                       encoded_matrix=m['encoded_matrix'], encoded_fov_m=m['encoded_fov_m'],
                       image_axis_order='phase_read', data_shape=list(expected_shape),
                       image_shape=list(image.shape), signal_peak=float(np.max(np.abs(data))),
                       image_magnitude_peak=float(np.max(np.abs(image))),
                       forward_residual_nrmse=residual, residual_scope='diagnostic_only',
                       mrd_grid_max_error_cells_xyz=audit['max_grid_error_cells_xyz'],
                       geometry_scope='synthetic_single_slice_projection_not_patient_geometry',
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
