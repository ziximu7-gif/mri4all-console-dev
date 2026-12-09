"""ISMRMRD serialization of validated, device-neutral AcquisitionData.

Profiles: aligned full Cartesian planes and native offline single volumes. No phase correction,
no synthetic trajectory, and no device-specific communication.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from common.acquisition_data import (TRAJECTORY_CONVENTION, validate_acquisition,
                                     validate_event_alignment, volume_grid_context,
                                     NATIVE_GRE2D_MRD_PROFILE)
from sequence_backend.snapshot import require


# Shared writer preamble for existing write_mrd and grouped acquisitions.
def prepare_mrd_groups(groups):
    """Prepare validated readout groups in original order, with actual SLC.

    Each context is a verified view of one execution, not a separately
    generated sequence. The group count and all geometry are fixed upstream.
    This helper never changes the complex signal or physical trajectory.
    """
    groups = tuple(groups)
    require(bool(groups) and len(groups) <= 65536, 'Missing or excessive MRD groups')
    first, first_acq = groups[0]
    m = first['validation']['metadata']
    nx, ny, nz = map(int, m['encoded_matrix'])
    nread = ny*nz
    native_gre2d = first['validation'].get('native_mrd_profile') == NATIVE_GRE2D_MRD_PROFILE
    require(not native_gre2d or len(groups) == 1, 'Native GRE 2D MRD requires one group')
    require(nz == 1 or len(groups) == 1, 'Grouped MRD is restricted to 2D planes, not volumes')
    fov = np.asarray(m['encoded_fov_m'], dtype=float)
    rows = []
    for slc, (context, a) in enumerate(groups):
        require(context['execution_sha256'] == first['execution_sha256']
                and context['validation']['metadata'] == m,
                'MRD groups must share one execution and encoding space')
        validate_acquisition(a, context, slice_index=slc)
        require(len(groups) == 1 or 'SLC' in a.labels, 'Grouped MRD requires explicit SLC')
        require(a.system == first_acq.system and a.backend == first_acq.backend
                and a.phase_convention == first_acq.phase_convention
                and a.trajectory_source == first_acq.trajectory_source
                and a.signal.shape[1] == first_acq.signal.shape[1],
                'MRD group signal/system convention mismatch')
        directions = np.asarray(a.logical_to_scanner, dtype=float)
        position_mm = np.asarray(a.position_m, dtype=float)*1000
        data = np.asarray(a.signal).astype(np.complex64)
        k = np.asarray(a.trajectory, dtype=float).reshape(-1,3)
        traj = ((k @ directions)*fov).reshape(nread,nx,3).astype(np.float32)
        require(np.all(np.isfinite(data)) and np.all(np.isfinite(traj))
                and np.all(np.isfinite(position_mm.astype(np.float32))),
                'MRD float32 conversion overflow')
        if rows:
            prev = groups[slc-1][1]
            require(a.adc_event_ids[0] > prev.adc_event_ids[-1]
                    and a.sample_times_s[0,0] > prev.sample_times_s[-1,-1],
                    'MRD groups overlap or are out of chronological order')
            np.testing.assert_allclose(a.dwell_s, first_acq.dwell_s[0],rtol=0,atol=1e-12)
        k_back = (traj.astype(float).reshape(-1,3)/fov) @ directions.T
        rows.append(dict(slc=slc, first_readout=slc*nread, readouts=nread,
            data=data, traj=traj, directions=directions, position_mm=position_mm,
            lin=np.asarray(a.labels['LIN']), par=np.asarray(a.labels.get('PAR',np.zeros(nread,dtype=int))),
            dwell=np.asarray(a.dwell_s,dtype=float), adc_event_ids=np.asarray(a.adc_event_ids),
            trajectory_float32_max_error_cycles_m=float(np.max(np.abs(k_back-k)))))
        if native_gre2d:
            rows[-1].update(seg=np.asarray(a.labels['SEG']), ima=np.asarray(a.labels['IMA']))
    return rows


def write_mrd(path, snapshot, acquisition, *, events=None):
    """One plane or one native offline volume. Volume requires exact ADC events."""
    if snapshot['validation']['metadata']['encoded_matrix'][2] > 1:
        from sequence_backend.adc_events import ADCEventTable
        grid = volume_grid_context(snapshot)
        require(isinstance(events, ADCEventTable), 'Volume MRD requires the exact ADC event table')
        np.testing.assert_array_equal(events.block_ids, grid['adc_block_ids'])
        require(events.execution_sha256 == snapshot['execution_sha256']
                and np.all(events.frequency_hz == 0), 'Unsupported volume ADC event provenance')
        validate_event_alignment(acquisition, events)
    elif events is not None:
        validate_event_alignment(acquisition, events)
    return _write_mrd(path, ((snapshot, acquisition),))


def write_grouped_mrd(path, groups):
    """One ISMRMRD dataset with SLC-indexed full Cartesian 2D groups."""
    groups = tuple(groups)
    require(len(groups) >= 2, 'Grouped writer needs multiple explicit slices')
    return _write_mrd(path, groups)


def _write_mrd(path, groups):
    import ismrmrd

    rows = prepare_mrd_groups(groups)
    snapshot, acquisition = groups[0]
    m = snapshot['validation']['metadata']
    nx, ny, nz = map(int,m['encoded_matrix'])
    nread = ny*nz
    total_readouts = len(rows)*nread
    native_gre2d = snapshot['validation'].get('native_mrd_profile') == NATIVE_GRE2D_MRD_PROFILE
    if native_gre2d:
        seg, ima = rows[0]['seg'], rows[0]['ima']
    system = acquisition.system
    channels = rows[0]['data'].shape[1]
    # Flatten only chronological groups. Geometry is selected per acquisition.
    data = np.concatenate([r['data'] for r in rows],axis=0)
    traj = np.concatenate([r['traj'] for r in rows],axis=0)
    lin = np.concatenate([r['lin'] for r in rows])
    par = np.concatenate([r['par'] for r in rows])
    dwell = np.concatenate([r['dwell'] for r in rows])
    adc_event_ids = np.concatenate([r['adc_event_ids'] for r in rows])
    x = ismrmrd.xsd

    def space(matrix, fov_m):
        return x.encodingSpaceType(matrixSize=x.matrixSizeType(x=int(matrix[0]), y=int(matrix[1]), z=int(matrix[2])),
            fieldOfView_mm=x.fieldOfViewMm(x=float(fov_m[0]*1000), y=float(fov_m[1]*1000), z=float(fov_m[2]*1000)))

    def limit(size, center):
        return x.limitType(minimum=0, maximum=size-1, center=int(center))

    limits = x.encodingLimitsType(kspace_encoding_step_0=limit(nx, m['center_sample']),
          kspace_encoding_step_1=limit(ny, m['center_line']), kspace_encoding_step_2=limit(nz, m['center_partition']))
    for key in ('average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'):
        size = len(rows) if key == 'slice' else 1
        if native_gre2d and key == 'segment':
            size = int(np.max(seg)) + 1
        setattr(limits, key, limit(size, 0))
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
    if native_gre2d:
        hdr.userParameters.userParameterString.append(x.userParameterStringType(
            name='MRI4ALL.NativeLabelMapping', value='SEG=idx.segment; IMA=user_int[0]; all labels in reference_labels.json'))
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'Refusing to overwrite an MRD acquisition')
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=True) as ds:
        ds.write_xml_header(hdr.toXML())
        for i in range(total_readouts):
            row = rows[i//nread]
            directions, position_mm = row['directions'], row['position_mm']
            acq = ismrmrd.Acquisition.from_array(data[i], traj[i])
            acq.scan_counter = i
            acq.acquisition_time_stamp = 0
            acq.center_sample = int(m['center_sample'])
            acq.sample_time_us = float(dwell[i]*1e6)
            acq.idx.kspace_encode_step_1 = int(lin[i])
            acq.idx.kspace_encode_step_2 = int(par[i])
            acq.idx.slice = row['slc']
            if native_gre2d:
                acq.idx.segment = int(seg[i])
                acq.user_int[0] = int(ima[i])
            acq.read_dir = tuple(directions[:, 0])
            acq.phase_dir = tuple(directions[:, 1])
            acq.slice_dir = tuple(directions[:, 2])
            acq.position = tuple(position_mm)
            acq.channel_mask[0] = (1 << channels) - 1
            ds.append_acquisition(acq)
    with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False) as ds:
        read_header = x.CreateFromDocument(ds.read_xml_header())
        require(ds.number_of_acquisitions() == total_readouts, 'MRD readout count mismatch')
        # Compare header fields independently of the serialized Python object.
        encoding = read_header.encoding[0]
        slice_limit = encoding.encodingLimits.slice
        require((slice_limit.minimum,slice_limit.maximum,slice_limit.center) == (0,len(rows)-1,0),
                'MRD SLC limits changed')
        if native_gre2d:
            bound = encoding.encodingLimits.segment
            require((bound.minimum, bound.maximum, bound.center) == (0, int(np.max(seg)), 0),
                    'MRD Native segment limits changed')
        if nz > 1 or native_gre2d:
            for i, key in enumerate(('center_sample','center_line','center_partition')):
                bound = getattr(encoding.encodingLimits,f'kspace_encoding_step_{i}')
                require((bound.minimum,bound.maximum,bound.center) == (0,m['encoded_matrix'][i]-1,m[key]),
                        'MRD Native encoding limits changed' if native_gre2d else 'MRD volume encoding limits changed')
        require(read_header.acquisitionSystemInformation.systemVendor == system.vendor
                and read_header.acquisitionSystemInformation.receiverChannels == channels,
                'MRD system information mismatch')
        for s, matrix, fov_m in ((encoding.encodedSpace, m['encoded_matrix'], m['encoded_fov_m']),
                                (encoding.reconSpace, m['recon_matrix'], m['recon_fov_m'])):
            np.testing.assert_array_equal([s.matrixSize.x, s.matrixSize.y, s.matrixSize.z], matrix)
            np.testing.assert_allclose([s.fieldOfView_mm.x, s.fieldOfView_mm.y, s.fieldOfView_mm.z],
                                       np.asarray(fov_m)*1000, atol=1e-6, rtol=1e-7)
        for i in range(total_readouts):
            row = rows[i//nread]
            directions, position_mm = row['directions'], row['position_mm']
            a = ds.read_acquisition(i)
            require(a.scan_counter == i and a.idx.slice == row['slc'], 'MRD SLC/order mismatch')
            np.testing.assert_array_equal(a.data, data[i])
            np.testing.assert_array_equal(a.traj, traj[i])
            if native_gre2d:
                require(a.idx.segment == int(seg[i]) and a.user_int[0] == int(ima[i]),
                        'MRD Native SEG/IMA labels changed')
            require(a.idx.kspace_encode_step_1 == int(lin[i]) and a.idx.kspace_encode_step_2 == int(par[i])
                    and a.active_channels == a.available_channels == channels
                    and int(a.channel_mask[0]) == (1 << channels) - 1 and a.trajectory_dimensions == 3
                    and a.center_sample == int(m['center_sample']), 'MRD acquisition header mismatch')
            np.testing.assert_allclose(a.sample_time_us, dwell[i]*1e6, atol=1e-6, rtol=1e-7)
            np.testing.assert_array_equal(np.column_stack((a.read_dir, a.phase_dir, a.slice_dir)),
                                          directions.astype(np.float32))
            np.testing.assert_array_equal(a.position, position_mm.astype(np.float32))
    report = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), readouts=total_readouts,
                samples_per_readout=nx, receiver_channels=channels, trajectory_dimensions=3,
                adc_event_ids=adc_event_ids.tolist(),
                phase_convention=acquisition.phase_convention, trajectory_source=acquisition.trajectory_source,
                trajectory_float32_max_error_cycles_m=max(r['trajectory_float32_max_error_cycles_m'] for r in rows),
                signal_peak=float(np.max(np.abs(data))), roundtrip='passed')
    if native_gre2d:
        report.update(native_mrd_profile=NATIVE_GRE2D_MRD_PROFILE,
                      segment_counts={str(int(v)): int(np.count_nonzero(seg == v)) for v in np.unique(seg)},
                      ima_counts={str(int(v)): int(np.count_nonzero(ima == v)) for v in np.unique(ima)},
                      native_labels_roundtrip='passed')
    if nz > 1:
        report.update(volume_grid_profile=volume_grid_context(snapshot)['profile'],
                      execution_sha256=snapshot['execution_sha256'], backend=acquisition.backend,
                      status='offline_volume_mrd', acquisition='not_authorized', hardware='not_checked')
    if len(rows) == 1:
        report.update(logical_to_scanner=rows[0]['directions'].tolist(),
                      position_m=np.asarray(acquisition.position_m).tolist())
    else:
        report['groups'] = [dict(slc=r['slc'], first_readout=r['first_readout'], readouts=r['readouts'],
              logical_to_scanner=r['directions'].tolist(), position_m=(r['position_mm']/1000).tolist(),
              adc_event_ids=r['adc_event_ids'].tolist(),
              trajectory_float32_max_error_cycles_m=r['trajectory_float32_max_error_cycles_m']) for r in rows]
    return report
