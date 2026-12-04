"""Pure MRD admission tests; the independent MRI libraries are tested separately."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.registry import ImportRejected
from services.recon.pulseq_reconstruction import check_report, check_acquisitions


def reference():
    m = dict(encoded_matrix=[8,4,1], recon_matrix=[4,4,1],
             encoded_fov_m=[.4,.2,.01], recon_fov_m=[.2,.2,.01],
             center_sample=4, center_line=2, center_partition=0, te_s=.006, tr_s=.03)
    grid = dict(positive_x_readouts=4, negative_x_readouts=0, lin_to_scanner_y_sign=-1,
                rev_disagreements_if_logical_read_is_positive_x=0)
    snap = dict(execution_sha256='a'*64, validation=dict(metadata=m,grid=grid,duration_s=.12))
    directions = np.diag([1.,-1.,-1.])
    report = dict(schema_version=1, backend='koma', execution_sha256='a'*64,
                  status='acquired_raw_only', koma_version='0.15.0',
                  worker={'execution_sha256':'a'*64}, model={'phantom':'brain_phantom2D axial ss=8','coils':1},
                  hardware='not_checked', mrd=dict(readouts=4,samples_per_readout=8,receiver_channels=1,
                    trajectory_dimensions=3,logical_to_scanner=directions.tolist(),roundtrip='passed'))
    return snap, report, directions


def acqs_fixture():
    snap, report, directions = reference()
    acqs=[]
    for i, lin in enumerate([2,0,3,1]):
        idx=SimpleNamespace(kspace_encode_step_1=lin,kspace_encode_step_2=0,average=0,slice=0,
                            contrast=0,phase=0,repetition=0,set=0,segment=0)
        traj=np.column_stack((np.arange(8)-3.5,np.full(8,lin-2),np.zeros(8))).astype(np.float32)
        acqs.append(SimpleNamespace(scan_counter=i,flags=0,encoding_space_ref=0,active_channels=1,
                    available_channels=1,number_of_samples=8,trajectory_dimensions=3,discard_pre=0,discard_post=0,
                    center_sample=4,sample_time_us=15.625,idx=idx,data=np.full((1,8),lin+1j,dtype=np.complex64),
                    traj=traj,read_dir=directions[:,0],phase_dir=directions[:,1],slice_dir=directions[:,2],
                    position=np.zeros(3)))
    return snap,report,directions,acqs


def test_exact_trajectory_and_label_order():
    s,r,d,a=acqs_fixture()
    np.testing.assert_array_equal(check_report(s,r),d)
    data,traj,order,audit=check_acquisitions(a,s['validation']['metadata'],d)
    np.testing.assert_array_equal(order,[1,3,0,2])
    np.testing.assert_array_equal(data[order,0,0],np.arange(4)+1j)
    np.testing.assert_array_equal(traj,np.stack([x.traj for x in a]))
    assert audit['readout_center_convention']=='symmetric_center'


@pytest.mark.parametrize('bad',['execution','worker','backend','coil','directions','profile'])
def test_report_rejected(bad):
    s,r,d=reference()
    if bad=='execution': r['execution_sha256']='b'*64
    if bad=='worker': r['worker']['execution_sha256']='b'*64
    if bad=='backend': r['backend']='hardware'
    if bad=='coil': r['mrd']['receiver_channels']=2
    if bad=='directions': r['mrd']['logical_to_scanner']=np.eye(3).tolist()
    if bad=='profile': s['validation']['metadata']['encoded_matrix'][2]=2
    with pytest.raises((AssertionError,ImportRejected)): check_report(s,r)


@pytest.mark.parametrize('bad',['nan','flag','discard','lin','dwell','trajectory','direction','zero'])
def test_acquisition_rejected(bad):
    s,r,d,a=acqs_fixture()
    if bad=='nan': a[0].data[0,0]=np.nan
    if bad=='flag': a[0].flags=1
    if bad=='discard': a[0].discard_pre=1
    if bad=='lin': a[0].idx.kspace_encode_step_1=0
    if bad=='dwell': a[0].sample_time_us+=1
    if bad=='trajectory': a[0].traj[0,0]+=.01
    if bad=='direction': a[0].phase_dir=np.array([0.,1.,0.])
    if bad=='zero':
        for acq in a: acq.data.fill(0)
    with pytest.raises((AssertionError,ImportRejected)): check_acquisitions(a,s['validation']['metadata'],d)


def test_finite_thickness_model_reconstruction_admission():
    s,r,d=reference()
    r['model']['phantom']='finite-thickness simulation'
    r['model']['through_plane_phase_span_bound_rad']=.001
    np.testing.assert_array_equal(check_report(s,r),d)


@pytest.mark.parametrize('value', [None, .011, float('nan'), True, -.01])
def test_invalid_through_plane_model_rejected(value):
    s,r,d=reference()
    r['model']['phantom']='finite-thickness simulation'
    r['model']['through_plane_phase_span_bound_rad']=value
    with pytest.raises(ImportRejected): check_report(s,r)
