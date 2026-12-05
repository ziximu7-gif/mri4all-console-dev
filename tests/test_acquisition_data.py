"""Offline acquisition contract tests. No Julia, GUI or scanner required."""
from dataclasses import replace

import numpy as np
import pytest

from common.acquisition_data import (AcquisitionData, AcquisitionSystem, PHASE_CONVENTION,
                                     validate_acquisition, validate_event_alignment)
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


@pytest.mark.parametrize('bad', ['sha','duplicate','wrong_id','label','phase','time','dwell','nan','traj','par','source'])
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
