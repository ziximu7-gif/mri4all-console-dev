"""Standard ISMRMRD writer for the initial aligned, single-plane acquisition.

Data are in acquisition order, with logical XYZ trajectory grid coordinates.
Koma/T510 adapters must supply the actual sample locations in cycles/m, not
infer a grid from sample indices. No signal phase or trajectory correction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def write_mrd(path, snapshot, directions, samples, lin, adc):
    import ismrmrd
    from sequence_backend.snapshot import require

    m = snapshot['validation']['metadata']
    nx, ny, nz = map(int, m['encoded_matrix'])
    fov = np.asarray(m['encoded_fov_m'], dtype=float)
    directions = np.asarray(directions, dtype=float)
    samples, adc, lin = np.asarray(samples), np.asarray(adc), np.asarray(lin)
    require(nz == 1 and samples.shape == (nx * ny, 6) and adc.shape == (ny, 6)
            and np.all(np.isfinite(samples)) and np.all(np.isfinite(adc))
            and np.all(adc[:, 1] == nx) and np.all(adc[:, 2] > 0)
            and lin.shape == (ny,) and sorted(lin.tolist()) == list(range(ny))
            and np.array_equal(adc[:, 5], lin),
            'Unsupported or incomplete MRD sample layout')
    np.testing.assert_allclose(directions.T @ directions, np.eye(3), atol=1e-12, rtol=0)
    require(np.linalg.det(directions) > 0, 'Expected right-handed logical frame')
    # The explicit trajectory in the MRD uses MRpro grid units. Keep the
    # original physical samples and times in the adjacent acquisition TSV.
    k = samples[:, 1:4]
    data = (samples[:, 4] + 1j * samples[:, 5]).reshape(ny, 1, nx).astype(np.complex64)
    traj = ((k @ directions) * fov).reshape(ny, nx, 3).astype(np.float32)
    require(np.all(np.isfinite(data)) and np.all(np.isfinite(traj)), 'MRD float32 conversion overflow')
    x = ismrmrd.xsd

    def space(matrix, fov_m):
        return x.encodingSpaceType(matrixSize=x.matrixSizeType(x=int(matrix[0]), y=int(matrix[1]), z=int(matrix[2])),
            fieldOfView_mm=x.fieldOfViewMm(x=float(fov_m[0]*1000), y=float(fov_m[1]*1000), z=float(fov_m[2]*1000)))

    def limit(size, center):
        return x.limitType(minimum=0, maximum=size-1, center=int(center))

    limits = x.encodingLimitsType(kspace_encoding_step_0=limit(nx, m['center_sample']),
          kspace_encoding_step_1=limit(ny, m['center_line']), kspace_encoding_step_2=limit(nz, m['center_partition']))
    for key in ('average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'):
        setattr(limits, key, limit(1, 0))
    # Known simulation model only. No patient position or T510 field claimed.
    hdr = x.ismrmrdHeader(experimentalConditions=x.experimentalConditionsType(
        H1resonanceFrequency_Hz=int(round(42.5774688e6 * 1.5))))
    hdr.acquisitionSystemInformation = x.acquisitionSystemInformationType(
        systemVendor='KomaMRI', systemModel='CPU Bloch preview 0.15.0',
        systemFieldStrength_T=1.5, receiverChannels=1)
    hdr.encoding.append(x.encodingType(encodedSpace=space(m['encoded_matrix'], m['encoded_fov_m']),
        reconSpace=space(m['recon_matrix'], m['recon_fov_m']), encodingLimits=limits, trajectory=x.trajectoryType('cartesian')))
    hdr.sequenceParameters = x.sequenceParametersType(TE=[float(m['te_s']*1000)], TR=[float(m['tr_s']*1000)])
    hdr.userParameters = x.userParametersType()
    for key, value in {
        'MRI4ALL.ExecutionSHA256': snapshot['execution_sha256'],
        'MRI4ALL.TrajectoryConvention': 'logical_xyz_cycles_per_m_times_encoded_fov_m',
        'MRI4ALL.GeometryScope': 'synthetic scanner frame only; not patient geometry',
        'MRI4ALL.TimestampScope': 'no measured clock; sequence elapsed seconds in adc_samples.tsv',
        'MRI4ALL.SignalSource': 'KomaMRI Bloch, native ADC phase compensation; no additional correction',
    }.items():
        hdr.userParameters.userParameterString.append(x.userParameterStringType(name=key, value=value))
    path = Path(path)
    require(not path.exists(), 'Refusing to overwrite an MRD acquisition')
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=True) as ds:
        ds.write_xml_header(hdr.toXML())
        for i in range(ny):
            acq = ismrmrd.Acquisition.from_array(data[i], traj[i])
            acq.scan_counter = i
            acq.acquisition_time_stamp = 0
            acq.center_sample = int(m['center_sample'])
            acq.sample_time_us = float(adc[i, 2]*1e6)
            acq.idx.kspace_encode_step_1 = int(lin[i])
            acq.idx.kspace_encode_step_2 = 0
            acq.idx.slice = 0
            acq.read_dir = tuple(directions[:, 0])
            acq.phase_dir = tuple(directions[:, 1])
            acq.slice_dir = tuple(directions[:, 2])
            acq.position = (0., 0., 0.)
            acq.channel_mask[0] = 1
            ds.append_acquisition(acq)
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False) as ds:
        read_header = x.CreateFromDocument(ds.read_xml_header())
        require(ds.number_of_acquisitions() == ny, 'MRD readout count mismatch')
        # Compare header fields independently of the serialized Python object.
        encoding = read_header.encoding[0]
        for s, matrix, fov_m in ((encoding.encodedSpace, m['encoded_matrix'], m['encoded_fov_m']),
                                (encoding.reconSpace, m['recon_matrix'], m['recon_fov_m'])):
            np.testing.assert_array_equal([s.matrixSize.x, s.matrixSize.y, s.matrixSize.z], matrix)
            np.testing.assert_allclose([s.fieldOfView_mm.x, s.fieldOfView_mm.y, s.fieldOfView_mm.z],
                                       np.asarray(fov_m)*1000, atol=1e-6, rtol=1e-7)
        for i in range(ny):
            a = ds.read_acquisition(i)
            np.testing.assert_array_equal(a.data, data[i])
            np.testing.assert_array_equal(a.traj, traj[i])
            require(a.idx.kspace_encode_step_1 == int(lin[i]) and a.idx.kspace_encode_step_2 == 0
                    and a.active_channels == 1 and a.trajectory_dimensions == 3
                    and a.center_sample == int(m['center_sample']), 'MRD acquisition header mismatch')
            np.testing.assert_allclose(a.sample_time_us, adc[i, 2]*1e6, atol=1e-6, rtol=1e-7)
            np.testing.assert_array_equal(np.column_stack((a.read_dir, a.phase_dir, a.slice_dir)), directions)
    k_back = (traj.astype(float).reshape(-1, 3)/fov) @ directions.T
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), readouts=ny,
                samples_per_readout=nx, receiver_channels=1, trajectory_dimensions=3,
                logical_to_scanner=directions.tolist(),
                trajectory_float32_max_error_cycles_m=float(np.max(np.abs(k_back-k))),
                signal_peak=float(np.max(np.abs(data))),
                roundtrip='passed')
