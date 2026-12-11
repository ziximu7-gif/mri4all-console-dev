"""Offline acquisition contract tests. No Julia, GUI or scanner required."""
from dataclasses import replace

import numpy as np
import pytest

from common.acquisition_data import (
    AcquisitionData, AcquisitionSystem, PHASE_CONVENTION, RAW_RECEIVER_PHASE_CONVENTION,
    build_acquisition_data, load_acquisition_data_npz, save_acquisition_data_npz,
    validate_acquisition, validate_event_alignment,
)
from sequence_backend.adc_events import ADCEventTable
from sequence_backend.registry import ImportRejected


def fixture_acquisition(snapshot, directions, samples, lin, adc, *, channels=1):
    ny, nx = len(lin), int(adc[0, 1])
    signal = (samples[:, 4] + 1j*samples[:, 5]).reshape(ny, 1, nx)
    signal = signal * (np.arange(channels)[None, :, None] + 1j*np.arange(channels)[None, :, None] + 1)
    # Use Koma-like provenance only for tests that exercise the existing
    # Koma report gate. The source signal is independently analytic.
    system = AcquisitionSystem('KomaMRI', 'CPU Bloch preview 0.15.0', 1.5,
        int(round(42.5774688e6*1.5)), 'synthetic scanner frame only; not patient geometry',
        'no measured clock; test sample times', 'analytic fixture; no additional correction')
    return AcquisitionData(snapshot['execution_sha256'], 'koma', signal,
        samples[:, 1:4].reshape(ny, nx, 3), samples[:, 0].reshape(ny, nx),
        adc[:, 0].astype(np.int64), {'LIN': np.asarray(lin, dtype=np.int64)},
        adc[:, 2], directions, np.zeros(3), PHASE_CONVENTION, 'koma_simulated', system)


def fixture():
    nx, ny = 8, 2
    m = dict(encoded_matrix=[nx,ny,1], recon_matrix=[4,ny,1], encoded_fov_m=[.4,.2,.01],
             recon_fov_m=[.2,.2,.01], center_sample=4, center_line=1, center_partition=0,
             te_s=.001,tr_s=.003)
    s = {'execution_sha256': 'a'*64, 'validation': {'metadata': m}}
    lin = np.array([1,0])
    directions = np.diag([1.,-1.,-1.])
    k = np.column_stack((np.tile((np.arange(nx)-3.5)/.4, ny), np.repeat([0.,5.], nx), np.zeros(nx*ny)))
    t = np.arange(nx*ny)*15.625e-6
    samples = np.column_stack((t,k,np.arange(nx*ny)+1.,-np.arange(nx*ny)))
    adc = np.array([[3,nx,15.625e-6,0.,0.,1], [7,nx,15.625e-6,0.,0.,0]])
    a = fixture_acquisition(s,directions,samples,lin,adc)
    events = ADCEventTable(s['execution_sha256'], a.adc_event_ids.copy(), np.full(ny,nx),
        a.dwell_s.copy(), np.zeros(ny), np.zeros(ny), {'LIN': lin.copy()}, t.copy(), k.copy(),
        np.array([1,2]), np.array([0.,.001]), np.array([]), .006)
    return s,a,events,samples,lin,adc


def test_contract_and_event_alignment():
    s,a,events,*_ = fixture()
    validate_acquisition(a,s)
    validate_event_alignment(a,events)


@pytest.mark.parametrize('bad', ['sha','duplicate','wrong_id','label','phase','time','dwell','nan','traj','par','source','frequency','phase_offset'])
def test_reject_bad_contract_or_event_alignment(bad):
    s,a,e,*_ = fixture()
    if bad == 'sha': a = replace(a, execution_sha256='b'*64)
    if bad == 'duplicate': a = replace(a, adc_event_ids=np.array([3,3]))
    if bad == 'wrong_id': a = replace(a, adc_event_ids=np.array([3,8]))
    if bad == 'label': a = replace(a, labels={'LIN': np.array([0,1])})
    if bad == 'phase': a = replace(a, phase_convention='unknown')
    if bad == 'time': a = replace(a, sample_times_s=a.sample_times_s+1e-3)
    if bad == 'dwell': a = replace(a, dwell_s=a.dwell_s*2)
    if bad == 'nan': a.signal[0,0,0] = np.nan
    if bad == 'traj': a.trajectory[0,0,0] += 1.
    if bad == 'par': a = replace(a, labels={**a.labels,'PAR':np.ones(2,dtype=int)})
    if bad == 'source': a = replace(a, trajectory_source='unknown')
    if bad == 'frequency': a = replace(a, adc_frequency_hz=a.adc_frequency_hz + 1.)
    if bad == 'phase_offset': a = replace(a, adc_phase_rad=a.adc_phase_rad + .1)
    with pytest.raises((AssertionError, ImportRejected)):
        validate_acquisition(a,s)
        validate_event_alignment(a,e)


def test_eight_channel_writer_without_koma(tmp_path):
    import ismrmrd
    from services.acq.mrd import write_mrd
    s,a,e,samples,lin,adc = fixture()
    a = fixture_acquisition(s,a.logical_to_scanner,samples,lin,adc,channels=8)
    a = replace(a, backend='analytic_fixture', trajectory_source='analytic_fixture',
        system=AcquisitionSystem('Offline fixture', '8-channel synthetic test', .1, 4257747,
                                 'synthetic scanner frame', 'no measured clock', 'analytic complex fixture'))
    path = tmp_path/'eight.mrd'
    r = write_mrd(path,s,a)
    assert r['receiver_channels'] == 8 and r['roundtrip'] == 'passed'
    with ismrmrd.Dataset(str(path),'dataset',create_if_needed=False) as ds:
        h = ismrmrd.xsd.CreateFromDocument(ds.read_xml_header())
        assert h.acquisitionSystemInformation.systemVendor == 'Offline fixture'
        assert h.acquisitionSystemInformation.receiverChannels == 8
        for i in range(len(lin)):
            raw = ds.read_acquisition(i)
            assert raw.active_channels == 8 and int(raw.channel_mask[0]) == 255
            np.testing.assert_array_equal(raw.data,a.signal[i].astype(np.complex64))
            assert raw.idx.kspace_encode_step_1 == lin[i]


def test_shared_builder_accepts_nominal_hardware_iq_without_claiming_phase_verification():
    snapshot, reference, events, *_ = fixture()
    hardware = build_acquisition_data(
        events, backend='t510', signal=reference.signal.copy(),
        logical_to_scanner=reference.logical_to_scanner, position_m=np.zeros(3),
        phase_convention=RAW_RECEIVER_PHASE_CONVENTION,
        trajectory_source='nominal_execution',
        system=AcquisitionSystem('MRI4ALL', 'T510 / MaRCoS Client', 9.39464, 400000000,
                                 'nominal scanner frame', 'nominal ADC sample centres',
                                 'raw receiver I/Q; not phase-calibrated'),
        encoding_kind='cartesian', channel_names=('rx0',))
    validate_event_alignment(hardware, events)
    assert hardware.signal.shape == reference.signal.shape
    assert hardware.trajectory_source == 'nominal_execution'
    assert hardware.phase_convention == RAW_RECEIVER_PHASE_CONVENTION
    with pytest.raises(ImportRejected, match='phase convention'):
        validate_acquisition(hardware, snapshot)


def test_acquisition_data_npz_round_trip(tmp_path):
    snapshot, acquisition, events, *_ = fixture()
    path = tmp_path / 'acquisition_data.npz'
    metadata = save_acquisition_data_npz(path, acquisition)
    loaded = load_acquisition_data_npz(path)
    assert metadata['schema_version'] == 1
    assert metadata['logical_shape'] == [2, 1, 8]
    assert loaded.channel_names == ('rx0',)
    assert loaded.system == acquisition.system
    np.testing.assert_array_equal(loaded.signal, acquisition.signal)
    np.testing.assert_array_equal(loaded.trajectory, acquisition.trajectory)
    np.testing.assert_array_equal(loaded.sample_times_s, acquisition.sample_times_s)
    np.testing.assert_array_equal(loaded.adc_event_ids, acquisition.adc_event_ids)
    np.testing.assert_array_equal(loaded.labels['LIN'], acquisition.labels['LIN'])
    validate_event_alignment(loaded, events)


def test_nominal_geometry_uses_grid_frame_without_inventing_position():
    from common.acquisition_data import nominal_acquisition_geometry
    snapshot = {
        'execution_sha256': 'a' * 64,
        'validation': {
            'metadata': {'encoded_matrix': [8, 2, 1]},
            'grid': {'profile': 'aligned_full_cartesian_grid_v1',
                     'status': 'passed_grid_only', 'lin_to_scanner_y_sign': -1},
        },
    }
    frame, position, scope = nominal_acquisition_geometry(snapshot)
    np.testing.assert_array_equal(frame, np.diag([1., -1., -1.]))
    np.testing.assert_array_equal(position, np.zeros(3))
    assert 'no measured patient position' in scope
