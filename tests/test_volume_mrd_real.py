"""Pinned native Pulseq -> ISMRMRD -> actual MRpro 3D, analytic signals only."""
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from common.acquisition_data import volume_grid_context
from sequence_backend.adc_events import load_volume_context
from sequence_backend.trajectory import VOLUME_GRID_ATOL
from services.acq.mrd import write_mrd
from services.recon.pulseq_reconstruction import reconstruct_volume_mrd
from test_cartesian_volume_real import write_native_volume
from test_volume_mrd import analytic_acquisition


def independent_adjoint(data, trajectory, matrix):
    """Direct 3D Fourier adjoint from exact stored complex64 and float32 arrays."""
    nx,ny,nz=matrix
    z,y,x=np.meshgrid((np.arange(nz)-nz//2)/nz,(np.arange(ny)-ny//2)/ny,
                      (np.arange(nx)-nx//2)/nx,indexing='ij')
    voxel=np.stack((x,y,z),axis=-1).reshape(-1,3)
    exponent=np.exp(2j*np.pi*(trajectory.astype(np.float64).reshape(-1,3)@voxel.T))
    channels=data.shape[1]
    raw=data.transpose(1,0,2).reshape(channels,-1).astype(np.complex128)
    return (raw@exponent/np.sqrt(nx*ny*nz)).reshape(channels,nz,ny,nx)


def compare_complex(actual, expected):
    # Compare complex images up to one positive real normalization for the
    # entire coil stack, never a separate per-coil scale or fitted phase.
    a=np.asarray(actual,dtype=np.complex128); b=np.asarray(expected,dtype=np.complex128)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    scale=float(np.vdot(a,b).real/np.vdot(a,a).real)
    assert np.isfinite(scale) and scale>0
    err=float(np.linalg.norm(a*scale-b)/np.linalg.norm(b))
    assert err<2e-4, f'3D complex NUFFT/direct-adjoint NRMSE: {err}'
    return err,scale


@pytest.mark.parametrize('matrix,centric,channels', [((8,5,4),False,1),((8,5,4),True,8),
    ((7,4,3),False,8),((7,4,3),True,1)],ids=['even_linear_1rx','even_centric_8rx','odd_linear_8rx','odd_centric_1rx'])
def test_real_volume_mrd_mrpro(tmp_path,matrix,centric,channels):
    import ismrmrd
    nx,ny,nz=matrix
    execution=tmp_path/'volume.seq'
    pairs=write_native_volume(execution,matrix=matrix,centric=centric)
    saved_seq=execution.read_bytes()
    context,events=load_volume_context(execution)
    grid=volume_grid_context(context); metadata=context['validation']['metadata']
    assert grid['source_sha256']==sha256(saved_seq).hexdigest()
    assert metadata['encoded_matrix']==metadata['recon_matrix']==list(matrix)
    assert list(zip(events.labels['PAR'],events.labels['LIN']))==pairs
    assert 0<metadata['te_s']<metadata['tr_s']
    actual_k=events.trajectory_cycles_m.copy()
    if channels==8:
        # A controlled noninteger partition perturbation tests exact-trajectory
        # reconstruction; it is synthetic, not a Koma/hardware trajectory.
        margin=VOLUME_GRID_ATOL-max(grid['max_error_normalized'])
        epsilon=min(5e-5,margin/4)
        assert epsilon>0
        actual_k[0]+=np.asarray(grid['logical_to_scanner'])[:,2]*epsilon/metadata['encoded_fov_m'][2]
    a=analytic_acquisition(context,events,channels,k_scanner=actual_k)
    mrd=tmp_path/'volume.mrd'
    report=write_mrd(mrd,context,a,events=events)
    saved_mrd=mrd.read_bytes()
    assert report['sha256']==sha256(saved_mrd).hexdigest()
    assert report['status']=='offline_volume_mrd' and report['roundtrip']=='passed'
    assert report['receiver_channels']==channels and report['readouts']==ny*nz
    assert report['adc_event_ids']==events.block_ids.tolist()
    with ismrmrd.File(str(mrd),'r') as f:
        ds=f['dataset']; header=ds.header; acqs=list(ds.acquisitions)
    enc=header.encoding[0]; limits=enc.encodingLimits
    assert (limits.kspace_encoding_step_2.minimum,limits.kspace_encoding_step_2.maximum,
            limits.kspace_encoding_step_2.center)==(0,nz-1,nz//2)
    assert (limits.slice.minimum,limits.slice.maximum,limits.slice.center)==(0,0,0)
    assert header.acquisitionSystemInformation.receiverChannels==channels
    assert [(int(q.idx.kspace_encode_step_2),int(q.idx.kspace_encode_step_1)) for q in acqs]==pairs
    assert all(q.idx.slice==0 for q in acqs)
    data=np.stack([q.data for q in acqs]); traj=np.stack([q.traj for q in acqs])
    np.testing.assert_array_equal(data,a.signal.astype(np.complex64))
    np.testing.assert_array_equal(traj,((a.trajectory@a.logical_to_scanner)*metadata['encoded_fov_m']).astype(np.float32))
    actual,result=reconstruct_volume_mrd(mrd,execution,report)
    assert actual.shape==(channels,nz,ny,nx) and np.iscomplexobj(actual)
    assert result['image_axis_order']=='channel_partition_phase_read'
    assert result['data_shape']==[1,channels,nz,ny,nx]
    assert result['coil_combination']=='none' and not result['additional_phase_correction']
    assert result['mrd_sha256']==report['sha256'] and result['hardware']=='not_checked'
    expected=independent_adjoint(data,traj,matrix)
    err,scale=compare_complex(actual,expected)
    print('3D MRD/MRpro:',matrix,channels,'channels; complex NRMSE:',err,'positive normalization:',scale,flush=True)
    assert execution.read_bytes()==saved_seq and mrd.read_bytes()==saved_mrd


def test_real_volume_mrd_report_rejects_mismatches(tmp_path):
    execution=tmp_path/'volume.seq'; write_native_volume(execution,matrix=(7,4,3),centric=True)
    ctx,events=load_volume_context(execution)
    a=analytic_acquisition(ctx,events,8)
    mrd=tmp_path/'volume.mrd'; r=write_mrd(mrd,ctx,a,events=events)
    before=mrd.read_bytes()
    for key,value in [('sha256','0'*64),('execution_sha256','0'*64),('receiver_channels',1),
                      ('backend','koma'),('acquisition','authorized'),('adc_event_ids',r['adc_event_ids'][::-1]),
                      ('logical_to_scanner',np.diag([-1.,-1.,1.]).tolist()),('position_m',[0.,0.,.001])]:
        bad=deepcopy(r); bad[key]=value
        with pytest.raises((ValueError,AssertionError)):
            reconstruct_volume_mrd(mrd,execution,bad)
        assert mrd.read_bytes()==before
    # A legitimate report must still reconstruct after rejected reads.
    image,_=reconstruct_volume_mrd(mrd,execution,r)
    assert image.shape==(8,3,4,7) and mrd.read_bytes()==before
