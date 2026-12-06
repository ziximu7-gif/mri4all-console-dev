"""Independent contract tests; no installed MRI library or device required."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common.acquisition_data import (AcquisitionData, AcquisitionSystem, PHASE_CONVENTION,
    validate_acquisition, validate_event_alignment, volume_grid_context)
from sequence_backend.adc_events import ADCEventTable
from sequence_backend.trajectory import audit_cartesian_volume_grid, VOLUME_GRID_ATOL
from services.acq import mrd
from services.recon import pulseq_reconstruction as recon
from test_cartesian_volume import fixture_grid, signed_frames


def context_from_grid(x, *, sha='a'*64):
    g = audit_cartesian_volume_grid(**x)
    nx,ny,nz = g['encoded_matrix']; n=ny*nz
    ids=np.arange(4,4+7*n,7,dtype=np.int64)
    g.update(source_sha256=sha, recon_matrix=list(g['encoded_matrix']),
             recon_fov_m=list(g['encoded_fov_m']), adc_block_ids=ids.tolist())
    m=dict(encoded_matrix=list(g['encoded_matrix']),recon_matrix=list(g['encoded_matrix']),
           encoded_fov_m=list(g['encoded_fov_m']),recon_fov_m=list(g['encoded_fov_m']),
           center_sample=nx//2,center_line=ny//2,center_partition=nz//2,
           te_s=.003,tr_s=.020,trajectory_type='cartesian',readout_oversampling_factor=1.)
    ctx=dict(execution_sha256=sha,validation=dict(status='offline_volume_grid_only',metadata=m,volume_grid=g))
    t=x['sample_times_s']; exc=t.reshape(n,nx)[:,0]+nx//2*x['dwell_s']-.003
    events=ADCEventTable(sha,ids,np.full(n,nx,dtype=int),np.full(n,x['dwell_s']),np.zeros(n),np.zeros(n),
        {key:np.asarray(v,dtype=int).copy() for key,v in x['labels'].items()},t.copy(),x['k_scanner'].copy(),
        ids-3,exc,np.empty(0),float(t[-1]+.01))
    return ctx,events


def analytic_acquisition(ctx, events, channels=8, *, k_scanner=None):
    """Independent complex point-voxel signal; no coil phase alignment."""
    m=ctx['validation']['metadata']; nx,ny,nz=m['encoded_matrix']; n=ny*nz
    frame=np.asarray(volume_grid_context(ctx)['logical_to_scanner'],dtype=float)
    fov=np.asarray(m['encoded_fov_m']); k=events.trajectory_cycles_m if k_scanner is None else k_scanner
    norm=(k@frame)*fov
    points=np.array([[1.,-1.,1.],[-1.,1.,0.]])/np.array([nx,ny,nz])
    weights=np.stack(((1+.17*np.arange(channels))*np.exp(.41j*np.arange(channels)),
                      (.32+.17j)*np.exp(-.29j*np.arange(channels))))
    raw=np.exp(-2j*np.pi*(norm@points.T)) @ weights
    sys=AcquisitionSystem('Offline fixture','analytic 3D points',.1,4257747,
                           'synthetic native scanner frame','nominal ADC times, no measured clock',
                           'analytic complex fixture; no signal correction')
    a=AcquisitionData(ctx['execution_sha256'],'analytic_fixture',raw.reshape(n,nx,channels).transpose(0,2,1),
        np.asarray(k).reshape(n,nx,3).copy(),events.sample_times_s.reshape(n,nx).copy(),events.block_ids.copy(),
        {key:val.copy() for key,val in events.labels.items()},events.dwell_s.copy(),frame,np.zeros(3),
        PHASE_CONVENTION,'analytic_fixture',sys)
    return a


def fixture_volume(matrix=(8,5,4), channels=8, frame=None, ordering='shuffled'):
    x=fixture_grid(matrix,frame=frame,ordering=ordering)
    ctx,e=context_from_grid(x)
    return ctx,analytic_acquisition(ctx,e,channels),e


def header_readouts(ctx,a):
    """Test-only ISMRMRD-shaped readouts; real library tests are separate."""
    m=ctx['validation']['metadata']; nx,ny,nz=m['encoded_matrix']; n=ny*nz
    channels=a.signal.shape[1]; r=a.logical_to_scanner.astype(np.float32)
    data=a.signal.astype(np.complex64); traj=((a.trajectory@r)*m['encoded_fov_m']).astype(np.float32)
    rows=[]
    for i in range(n):
        idx=NS(slice=0,kspace_encode_step_1=int(a.labels['LIN'][i]),kspace_encode_step_2=int(a.labels['PAR'][i]),
               **{key:0 for key in ('average','contrast','phase','repetition','set','segment')})
        rows.append(NS(scan_counter=i,idx=idx,flags=0,encoding_space_ref=0,active_channels=channels,
            available_channels=channels,number_of_samples=nx,trajectory_dimensions=3,discard_pre=0,discard_post=0,
            center_sample=nx//2,sample_time_us=np.float32(a.dwell_s[i]*1e6),channel_mask=[(1<<channels)-1]+[0]*15,
            data=data[i].copy(),traj=traj[i].copy(),read_dir=r[:,0].copy(),phase_dir=r[:,1].copy(),
            slice_dir=r[:,2].copy(),position=np.zeros(3,dtype=np.float32)))
    return rows


def checked(ctx,a,e,rows=None):
    return recon.check_acquisitions(header_readouts(ctx,a) if rows is None else rows,
        ctx['validation']['metadata'],a.logical_to_scanner,grid=volume_grid_context(ctx),
        position_m=a.position_m,channels=a.signal.shape[1],volume_events=e)


@pytest.mark.parametrize('frame',list(signed_frames()))
@pytest.mark.parametrize('channels',[1,8])
def test_volume_contract_and_writer_preparation(frame,channels):
    ctx,a,e=fixture_volume(channels=channels,frame=frame)
    before=a.signal.copy(); k=a.trajectory.copy()
    r=validate_acquisition(a,ctx); validate_event_alignment(a,e)
    assert r['readout_count']==20
    row,=mrd.prepare_mrd_groups(((ctx,a),))
    assert row['readouts']==20 and row['first_readout']==row['slc']==0
    np.testing.assert_array_equal(row['data'],before.astype(np.complex64))
    np.testing.assert_array_equal(row['traj'],((k@frame)*ctx['validation']['metadata']['encoded_fov_m']).astype(np.float32))
    np.testing.assert_array_equal(row['lin'],a.labels['LIN']); np.testing.assert_array_equal(row['par'],a.labels['PAR'])
    data,traj,order,audit=checked(ctx,a,e)
    np.testing.assert_array_equal(data,row['data']); np.testing.assert_array_equal(traj,row['traj'])
    np.testing.assert_array_equal(order,r['readout_order']); assert audit['readout_count']==20
    np.testing.assert_array_equal(a.signal,before); np.testing.assert_array_equal(a.trajectory,k)


@pytest.mark.parametrize('matrix',[(7,4,3),(8,5,4)])
@pytest.mark.parametrize('ordering',['linear','centric','shuffled'])
def test_volume_preserves_noninteger_actual_trajectory(matrix,ordering):
    ctx,a,e=fixture_volume(matrix,ordering=ordering)
    # Deliberately use a small genuine deviation inside the existing 4.4a
    # bound. The writer and MRD reader must not snap it back to integer cells.
    fov=np.asarray(ctx['validation']['metadata']['encoded_fov_m'])
    a.trajectory[0,0,2]+=VOLUME_GRID_ATOL*.25/fov[2]
    r,=mrd.prepare_mrd_groups(((ctx,a),))
    assert 0 < abs(r['traj'][0,0,2]-round(float(r['traj'][0,0,2]))) < VOLUME_GRID_ATOL
    _,traj,_,_=checked(ctx,a,e)
    np.testing.assert_array_equal(traj,r['traj'])


@pytest.mark.parametrize('bad',['status','missing_grid','profile','sha','authorization','hardware','matrix','recon_matrix',
    'fov','recon_fov','center','oversampling','te','dwell','frame','order','ids','errors','localizer','planning','positioned'])
def test_bad_volume_context(bad):
    ctx,a,e=fixture_volume(); v=ctx['validation']; g=v['volume_grid']; m=v['metadata']
    if bad=='status': v['status']='validated_for_editing'
    elif bad=='missing_grid': v.pop('volume_grid')
    elif bad=='profile': g['profile']='aligned_full_cartesian_grid_v1'
    elif bad=='sha': g['source_sha256']='b'*64
    elif bad=='authorization': g['acquisition']='authorized'
    elif bad=='hardware': g['hardware']='passed'
    elif bad=='matrix': m['encoded_matrix'][0]=7.5
    elif bad=='recon_matrix': m['recon_matrix'][0]=4
    elif bad=='fov': m['encoded_fov_m'][0]=.2
    elif bad=='recon_fov': m['recon_fov_m'][2]=.04
    elif bad=='center': m['center_partition']=0
    elif bad=='oversampling': m['readout_oversampling_factor']=2.
    elif bad=='te': m['te_s']=m['tr_s']*2
    elif bad=='dwell': g['dwell_s']=0
    elif bad=='frame': g['logical_to_scanner'][0][0]=.5
    elif bad=='order': g['readout_order'][0]=g['readout_order'][1]
    elif bad=='ids': g['adc_block_ids'][0]=g['adc_block_ids'][1]
    elif bad=='errors': g['max_error_normalized'][0]=VOLUME_GRID_ATOL*2
    elif bad=='localizer': v['localizer_audit']={}
    elif bad=='planning': v['planning']={}
    elif bad=='positioned': v['fov_position']={}
    with pytest.raises((ValueError,AssertionError)): validate_acquisition(a,ctx)


@pytest.mark.parametrize('bad',['no_par','duplicate_pair','label_permutation','par_float','slc','ima','wrong_ids',
    'position','frame','time','dwell','kz','shape','nan','empty','real_signal','phase','source','slice_index'])
def test_bad_volume_acquisition(bad):
    ctx,a,e=fixture_volume(); kwargs={}
    if bad=='no_par': a.labels.pop('PAR')
    elif bad=='duplicate_pair':
        for k in ('PAR','LIN'): a.labels[k][1]=a.labels[k][0]
    elif bad=='label_permutation':
        for k in ('PAR','LIN'): a.labels[k][:]=a.labels[k][::-1]
        a.trajectory[:]=a.trajectory[::-1]
    elif bad=='par_float': a.labels['PAR']=a.labels['PAR'].astype(float)
    elif bad=='slc': a.labels['SLC'][0]=1
    elif bad=='ima': a.labels['IMA']=np.ones(len(a.signal),dtype=int)
    elif bad=='wrong_ids': a.adc_event_ids[:]+=1
    elif bad=='position': a.position_m[0]=.001
    elif bad=='frame': a.logical_to_scanner[:]=np.diag([-1.,-1.,1.])
    elif bad=='time': a.sample_times_s[0,1]=a.sample_times_s[0,0]
    elif bad=='dwell': a.dwell_s[:]*=2
    elif bad=='kz': a.trajectory[:,:,2]=0
    elif bad=='shape': a=replace(a,signal=a.signal[:-1])
    elif bad=='nan': a.signal[0,0,0]=np.nan
    elif bad=='empty': a.signal[:]=0
    elif bad=='real_signal': a=replace(a,signal=a.signal.real)
    elif bad=='phase': a=replace(a,phase_convention='conjugated')
    elif bad=='source': a=replace(a,trajectory_source='unknown')
    elif bad=='slice_index': kwargs['slice_index']=1
    with pytest.raises((ValueError,AssertionError)): validate_acquisition(a,ctx,**kwargs)


@pytest.mark.parametrize('bad',['count','scan_counter','slc','flags','channels','mask','mask_high','samples','traj_dim',
    'discard','center','dwell','par','lin','repetition','signal_nan','signal_real','traj_nan','trajectory','position','frame'])
def test_bad_mrd_readout(bad):
    ctx,a,e=fixture_volume(); rows=header_readouts(ctx,a); h=rows[0]
    if bad=='count': rows.pop()
    elif bad=='scan_counter': h.scan_counter=1
    elif bad=='slc': h.idx.slice=1
    elif bad=='flags': h.flags=1
    elif bad=='channels': h.available_channels=1
    elif bad=='mask': h.channel_mask[0]=127
    elif bad=='mask_high': h.channel_mask[1]=1
    elif bad=='samples': h.number_of_samples-=1
    elif bad=='traj_dim': h.trajectory_dimensions=2
    elif bad=='discard': h.discard_pre=1
    elif bad=='center': h.center_sample-=1
    elif bad=='dwell': h.sample_time_us+=1
    elif bad=='par': h.idx.kspace_encode_step_2=(h.idx.kspace_encode_step_2+1)%4
    elif bad=='lin': h.idx.kspace_encode_step_1=(h.idx.kspace_encode_step_1+1)%5
    elif bad=='repetition': h.idx.repetition=1
    elif bad=='signal_nan': h.data[0,0]=np.nan
    elif bad=='signal_real': h.data=h.data.real
    elif bad=='traj_nan': h.traj[0,0]=np.nan
    elif bad=='trajectory': h.traj[0,2]+=.01
    elif bad=='position': h.position[0]=1
    elif bad=='frame': h.read_dir*=-1
    with pytest.raises((ValueError,AssertionError)): checked(ctx,a,e,rows)


@pytest.mark.parametrize('bad',['missing','sha','block','time','label','frequency'])
def test_volume_writer_needs_exact_event_table(tmp_path,monkeypatch,bad):
    ctx,a,e=fixture_volume()
    monkeypatch.setattr(mrd,'_write_mrd',lambda *args,**kw:pytest.fail('invalid acquisition reached writer'))
    if bad=='missing': e=None
    elif bad=='sha': e=replace(e,execution_sha256='b'*64)
    elif bad=='block': e.block_ids[0]+=1
    elif bad=='time': e.sample_times_s[0]+=1e-5
    elif bad=='label': e.labels['PAR'][0]=(e.labels['PAR'][0]+1)%4
    elif bad=='frequency': e.frequency_hz[0]=100
    path=tmp_path/'bad.mrd'
    with pytest.raises((ValueError,AssertionError)): mrd.write_mrd(path,ctx,a,events=e)
    assert not path.exists()


def test_writer_dispatch_and_grouped_boundary(monkeypatch,tmp_path):
    ctx,a,e=fixture_volume()
    with pytest.raises(ValueError,match='restricted to 2D'):
        mrd.prepare_mrd_groups(((ctx,a),(ctx,a)))
    seen=[]
    def capture(path,groups):
        seen.extend(groups); return {'roundtrip':'double_only'}
    monkeypatch.setattr(mrd,'_write_mrd',capture)
    assert mrd.write_mrd(tmp_path/'sample.mrd',ctx,a,events=e)=={'roundtrip':'double_only'}
    assert len(seen)==1 and seen[0][0] is ctx and seen[0][1] is a


@pytest.mark.parametrize('bad',[None,'event_hash','events_k','events_time','events_label','rf_times','timing','file_change'])
def test_load_volume_context_reuses_existing_audit_events_and_timing(tmp_path,monkeypatch,bad):
    from hashlib import sha256
    from sequence_backend import adc_events,trajectory,slice_position,soft_delay
    path=tmp_path/'dummy.seq'; path.write_bytes(b'offline adapter input')
    sha=sha256(path.read_bytes()).hexdigest()
    ctx,e=context_from_grid(fixture_grid(),sha=sha)
    grid=deepcopy(volume_grid_context(ctx)); grid.pop('adc_block_ids')
    k=e.trajectory_cycles_m.T.copy(); t=e.sample_times_s.copy(); exc=e.excitation_times_s.copy()
    timing={'TE':ctx['validation']['metadata']['te_s'],'TR':ctx['validation']['metadata']['tr_s']}
    seq=object()
    if bad=='event_hash': grid['source_sha256']='b'*64
    elif bad=='events_k': e.trajectory_cycles_m[0,0]+=1
    elif bad=='events_time': e.sample_times_s[0]+=1e-5
    elif bad=='events_label': e.labels['PAR'][0]=(e.labels['PAR'][0]+1)%4
    elif bad=='rf_times': e.excitation_times_s[0]+=1e-5
    elif bad=='timing': timing['TE']=0.
    monkeypatch.setattr(trajectory,'audit_cartesian_volume_file',lambda p:deepcopy(grid))
    monkeypatch.setattr(adc_events,'load_adc_events',lambda p,s:e)
    monkeypatch.setattr(slice_position,'_read_sequence',lambda p,template:seq)
    def measure(s):
        assert s is seq
        if bad=='file_change': path.write_bytes(b'changed')
        return timing,(k,exc,np.empty(0),t)
    monkeypatch.setattr(soft_delay,'measure_gre',measure)
    if bad is None:
        actual,events=adc_events.load_volume_context(path)
        assert events is e and actual==ctx
    else:
        with pytest.raises((ValueError,AssertionError)): adc_events.load_volume_context(path)


def test_2d_reconstruction_wrapper_preserves_layout(monkeypatch):
    data=np.ones((4,1,8),dtype=np.complex64); m={'encoded_matrix':[8,4,1],'recon_matrix':[8,4,1]}
    target=np.arange(32,dtype=np.complex64).reshape(1,1,4,8)
    monkeypatch.setattr(recon,'_reconstruct_aligned_cartesian',lambda *args:(target,.01,(1,1,1,4,8)))
    image,residual,shape=recon._reconstruct_aligned_2d(None,[],m,data,None,None)
    np.testing.assert_array_equal(image,target[0,0]); assert residual==.01 and shape==(1,1,1,4,8)
    m['encoded_matrix'][2]=2
    with pytest.raises(ValueError): recon._reconstruct_aligned_2d(None,[],m,data,None,None)
