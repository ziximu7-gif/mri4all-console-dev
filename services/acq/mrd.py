"""ISMRMRD serialization of validated, device-neutral AcquisitionData.

Current profile: aligned single-plane full Cartesian. No phase correction,
no synthetic trajectory, and no device-specific communication.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from common.acquisition_data import TRAJECTORY_CONVENTION, validate_acquisition
from sequence_backend.snapshot import require


def write_mrd(path, snapshot, acquisition):
    import ismrmrd

    validate_acquisition(acquisition, snapshot)
    m = snapshot['validation']['metadata']
    nx, ny, nz = map(int, m['encoded_matrix'])
    fov = np.asarray(m['encoded_fov_m'], dtype=float)
    directions = np.asarray(acquisition.logical_to_scanner, dtype=float)
    position_mm = np.asarray(acquisition.position_m, dtype=float) * 1000
    lin = np.asarray(acquisition.labels['LIN'])
    par = np.asarray(acquisition.labels.get('PAR', np.zeros(ny, dtype=int)))
    dwell = np.asarray(acquisition.dwell_s, dtype=float)
    system = acquisition.system
    k = np.asarray(acquisition.trajectory, dtype=float).reshape(-1, 3)
    data = np.asarray(acquisition.signal).astype(np.complex64)
    channels = data.shape[1]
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
    hdr = x.ismrmrdHeader(experimentalConditions=x.experimentalConditionsType(
        H1resonanceFrequency_Hz=system.resonance_frequency_hz))
    hdr.acquisitionSystemInformation = x.acquisitionSystemInformationType(
        systemVendor=system.vendor, systemModel=system.model,
        systemFieldStrength_T=system.field_strength_t, receiverChannels=channels)
    hdr.encoding.append(x.encodingType(encodedSpace=space(m['encoded_matrix'], m['encoded_fov_m']),
        reconSpace=space(m['recon_matrix'], m['recon_fov_m']), encodingLimits=limits, trajectory=x.trajectoryType('cartesian')))
    hdr.sequenceParameters = x.sequenceParametersType(TE=[float(m['te_s']*1000)], TR=[float(m['tr_s']*1000)])
    hdr.userParameters = x.userParametersType()
    for key, value in {
        'MRI4ALL.ExecutionSHA256': snapshot['execution_sha256'],
        'MRI4ALL.TrajectoryConvention': TRAJECTORY_CONVENTION,
        'MRI4ALL.GeometryScope': system.geometry_scope,
        'MRI4ALL.TimestampScope': system.timestamp_scope,
        'MRI4ALL.SignalSource': system.signal_source,
        'MRI4ALL.AcquisitionBackend': acquisition.backend,
        'MRI4ALL.PhaseConvention': acquisition.phase_convention,
        'MRI4ALL.TrajectorySource': acquisition.trajectory_source,
    }.items():
        hdr.userParameters.userParameterString.append(x.userParameterStringType(name=key, value=value))
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'Refusing to overwrite an MRD acquisition')
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=True) as ds:
        ds.write_xml_header(hdr.toXML())
        for i in range(ny):
            acq = ismrmrd.Acquisition.from_array(data[i], traj[i])
            acq.scan_counter = i
            acq.acquisition_time_stamp = 0
            acq.center_sample = int(m['center_sample'])
            acq.sample_time_us = float(dwell[i]*1e6)
            acq.idx.kspace_encode_step_1 = int(lin[i])
            acq.idx.kspace_encode_step_2 = int(par[i])
            acq.idx.slice = 0
            acq.read_dir = tuple(directions[:, 0])
            acq.phase_dir = tuple(directions[:, 1])
            acq.slice_dir = tuple(directions[:, 2])
            acq.position = tuple(position_mm)
            acq.channel_mask[0] = (1 << channels) - 1
            ds.append_acquisition(acq)
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False) as ds:
        read_header = x.CreateFromDocument(ds.read_xml_header())
        require(ds.number_of_acquisitions() == ny, 'MRD readout count mismatch')
        # Compare header fields independently of the serialized Python object.
        encoding = read_header.encoding[0]
        require(read_header.acquisitionSystemInformation.systemVendor == system.vendor
                and read_header.acquisitionSystemInformation.receiverChannels == channels,
                'MRD system information mismatch')
        for s, matrix, fov_m in ((encoding.encodedSpace, m['encoded_matrix'], m['encoded_fov_m']),
                                (encoding.reconSpace, m['recon_matrix'], m['recon_fov_m'])):
            np.testing.assert_array_equal([s.matrixSize.x, s.matrixSize.y, s.matrixSize.z], matrix)
            np.testing.assert_allclose([s.fieldOfView_mm.x, s.fieldOfView_mm.y, s.fieldOfView_mm.z],
                                       np.asarray(fov_m)*1000, atol=1e-6, rtol=1e-7)
        for i in range(ny):
            a = ds.read_acquisition(i)
            np.testing.assert_array_equal(a.data, data[i])
            np.testing.assert_array_equal(a.traj, traj[i])
            require(a.idx.kspace_encode_step_1 == int(lin[i]) and a.idx.kspace_encode_step_2 == int(par[i])
                    and a.active_channels == a.available_channels == channels
                    and int(a.channel_mask[0]) == (1 << channels) - 1 and a.trajectory_dimensions == 3
                    and a.center_sample == int(m['center_sample']), 'MRD acquisition header mismatch')
            np.testing.assert_allclose(a.sample_time_us, dwell[i]*1e6, atol=1e-6, rtol=1e-7)
            np.testing.assert_array_equal(np.column_stack((a.read_dir, a.phase_dir, a.slice_dir)),
                                          directions.astype(np.float32))
            np.testing.assert_array_equal(a.position, position_mm.astype(np.float32))
    k_back = (traj.astype(float).reshape(-1, 3)/fov) @ directions.T
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), readouts=ny,
                samples_per_readout=nx, receiver_channels=channels, trajectory_dimensions=3,
                adc_event_ids=np.asarray(acquisition.adc_event_ids).tolist(),
                phase_convention=acquisition.phase_convention, trajectory_source=acquisition.trajectory_source,
                logical_to_scanner=directions.tolist(), position_m=np.asarray(acquisition.position_m).tolist(),
                trajectory_float32_max_error_cycles_m=float(np.max(np.abs(k_back-k))),
                signal_peak=float(np.max(np.abs(data))),
                roundtrip='passed')
