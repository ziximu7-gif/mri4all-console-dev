"""One execution / one MRD / three MRpro results. No hardware."""
from copy import deepcopy
from dataclasses import replace
import os
import hashlib

import numpy as np
import pytest

from common.acquisition_data import validate_acquisition
from common.koma_preview import available_cpu_count
from sequence_backend import localizer as loc
from sequence_backend.adc_events import ADCEventTable
from sequence_backend.registry import ImportRejected
from services.acq.localizer import group_acquisitions, verify_worker_slices
from services.acq.mrd import prepare_mrd_groups
from test_localizer_profile import compiled


def fourier_matrix(traj,n):
    yy,xx=np.meshgrid(np.arange(n)-n//2,np.arange(n)-n//2,indexing='ij')
    k=np.asarray(traj).reshape(-1,3)
    return np.exp(-2j*np.pi*(k[:,0,None]*xx.ravel()+k[:,1,None]*yy.ravel())/n)/n


def synthetic():
    # Independent image and encoding-grid oracle. Nonchronological LIN, global
    # block IDs and time, and different complex targets for each SLC.
    n=8; fov=np.array([.064,.064,.01]); matrix=[n,n,1]; dt=40e-6
    lin=np.roll(np.arange(n),3); labels={'LIN':np.tile(lin,3),'SLC':np.repeat(np.arange(3),n)}
    meta=dict(recon_matrix=matrix,encoded_matrix=matrix,recon_fov_m=fov.tolist(),
        encoded_fov_m=fov.tolist(),readout_oversampling_factor=1.,trajectory_type='cartesian',
        te_s=.006,tr_s=.040,center_sample=n//2,center_line=n//2,center_partition=0)
    ids=np.arange(5,5+3*n*7,7,dtype=np.int64); rf_ids=ids-3
    exc=np.arange(3*n)*.040+.001
    times=(exc[:,None]+.006+(np.arange(n)[None,:]-(n-1)/2)*dt).ravel()
    sha='a'*64
    partition=loc.partition_readouts(np.full(3*n,n),labels,matrix)
    k_all=[]; signal_all=[]; truth=[]; rows=[]
    logical=np.column_stack((np.tile((np.arange(n)-(n-1)/2),n),
                            np.repeat(lin-n//2,n),np.zeros(n*n)))
    for i,(frame,group) in enumerate(zip(loc.FRAMES,partition)):
        k=(logical/fov)@frame.T
        image=np.zeros((n,n),dtype=np.complex64)
        image[1+i,2]=1+(.5+i)*1j; image[5,3+i]=-.2+.3j
        signal=fourier_matrix(logical,n)@image.ravel()
        audit,observed=loc.audit_plane_grid(k,[n]*n,{'LIN':lin},matrix,fov,group)
        np.testing.assert_array_equal(observed,frame)
        rows.append(dict(slc=i,name=group.name,first_readout=group.first_readout,
            readout_count=group.readout_count,first_sample=group.first_sample,sample_count=group.sample_count,
            logical_to_scanner=frame.tolist(),center_scanner_m=[0.,0.,0.],grid=audit,
            adc_block_ids=ids[group.readouts].tolist(),rf_block_ids=rf_ids[group.readouts].tolist(),lin=lin.tolist()))
        k_all.append(k); signal_all.append(signal); truth.append(image)
    k=np.concatenate(k_all); signal=np.concatenate(signal_all)
    events=ADCEventTable(sha,ids,np.full(3*n,n),np.full(3*n,dt),np.zeros(3*n),np.zeros(3*n),
                        labels,times,k,rf_ids,exc,np.empty(0),3*n*.040)
    reference=dict(events=events,k=k,t=times,lin=labels['LIN'],duration_s=events.duration_s,
        adc=np.column_stack((ids,events.counts,events.dwell_s,events.frequency_hz,events.phase_rad,labels['LIN'])),
        rf=np.column_stack((rf_ids,exc)))
    samples=np.column_stack((times,k,signal.real,signal.imag))
    slc=np.column_stack((ids,labels['SLC']))
    audit=dict(profile=loc.PROFILE,status='passed_localizer_offline',execution_sha256=sha,metadata=meta,groups=rows)
    return audit,reference,samples,reference['adc'].copy(),slc,truth


def synthetic_groups():
    audit,ref,samples,adc,slc,truth=synthetic()
    groups,bounds=group_acquisitions(audit,ref,samples,adc,slc)
    return groups,truth


def test_group_views_preserve_full_signal():
    audit,ref,samples,adc,slc,truth=synthetic()
    saved=samples.copy(); groups,bounds=group_acquisitions(audit,ref,samples,adc,slc)
    assert len(groups)==len(bounds)==3
    np.testing.assert_array_equal(np.concatenate([a.signal.ravel() for _,a in groups]),samples[:,4]+1j*samples[:,5])
    np.testing.assert_array_equal(np.concatenate([a.trajectory.reshape(-1,3) for _,a in groups]),samples[:,1:4])
    np.testing.assert_array_equal(np.concatenate([a.sample_times_s.ravel() for _,a in groups]),samples[:,0])
    np.testing.assert_array_equal(np.concatenate([a.adc_event_ids for _,a in groups]),ref['events'].block_ids)
    np.testing.assert_array_equal(np.concatenate([a.labels['SLC'] for _,a in groups]),slc[:,1])
    np.testing.assert_array_equal(samples,saved)
    assert all(r['variation_rad']==r['absolute_rad']==0 for r in bounds)
    prepared=prepare_mrd_groups(groups)
    for i,row in enumerate(prepared):
        assert row['slc']==i and row['first_readout']==i*8 and row['readouts']==8
        np.testing.assert_array_equal(row['data'],groups[i][1].signal.astype(np.complex64))
        np.testing.assert_array_equal(row['traj'],((groups[i][1].trajectory@loc.FRAMES[i])*[.064,.064,.01]).astype(np.float32))


@pytest.mark.parametrize('bad',['slc','block','missing','nan','swapped'])
def test_worker_slices_rejected(bad):
    _,ref,_,_,slc,_=synthetic()
    if bad=='slc': slc[9,1]=0
    if bad=='block': slc[0,0]+=1
    if bad=='missing': slc=slc[:-1]
    if bad=='nan': slc=slc.astype(float); slc[0,1]=np.nan
    if bad=='swapped': slc=slc[::-1]
    with pytest.raises((ImportRejected,AssertionError)): verify_worker_slices(ref['events'],slc)


@pytest.mark.parametrize('bad',['sha','range','adc_id','rf_id','lin','centre','normal_moment','frequency'])
def test_group_audit_binding(bad):
    audit,ref,samples,adc,slc,_=synthetic()
    if bad=='sha': audit['execution_sha256']='b'*64
    if bad=='range': audit['groups'][1]['first_sample']+=1
    if bad=='adc_id': audit['groups'][1]['adc_block_ids'][0]+=1
    if bad=='rf_id': audit['groups'][1]['rf_block_ids'][0]+=1
    if bad=='lin': audit['groups'][1]['lin'][0]+=1
    if bad=='centre': audit['groups'][1]['center_scanner_m'][0]=.001
    if bad=='normal_moment': samples[64:128,1:4]+=loc.FRAMES[1][:,2]*1.
    if bad=='frequency': ref['events'].frequency_hz[1]=100.
    with pytest.raises((ImportRejected,AssertionError)): group_acquisitions(audit,ref,samples,adc,slc)


@pytest.mark.parametrize('bad',['order','slc','no_slc','hash','metadata','time','ids','system','frame','signal','dwell'])
def test_writer_group_rejects_mismatch(bad):
    groups,_=synthetic_groups(); groups=list(groups)
    c,a=groups[1]
    if bad=='order': groups=groups[::-1]
    else:
        if bad=='slc': a=replace(a,labels={**a.labels,'SLC':np.zeros(8,dtype=int)})
        if bad=='no_slc': a=replace(a,labels={'LIN':a.labels['LIN']})
        if bad=='hash': c=deepcopy(c); c['execution_sha256']='b'*64; a=replace(a,execution_sha256='b'*64)
        if bad=='metadata': c=deepcopy(c); c['validation']['metadata']['te_s']+=.001
        if bad=='time': a=replace(a,sample_times_s=groups[0][1].sample_times_s.copy())
        if bad=='ids': a=replace(a,adc_event_ids=groups[0][1].adc_event_ids.copy())
        if bad=='system': a=replace(a,system=replace(a.system,model='unexpected'))
        if bad=='frame': a=replace(a,logical_to_scanner=np.eye(3))
        if bad=='signal': a=replace(a,signal=np.zeros_like(a.signal))
        if bad=='dwell': a=replace(a,dwell_s=a.dwell_s*2)
        groups[1]=(c,a)
    with pytest.raises((ImportRejected,AssertionError)): prepare_mrd_groups(groups)


def test_single_plane_gate_keeps_default_slice_zero():
    groups,_=synthetic_groups(); c,a=groups[0]
    validate_acquisition(a,c)
    validate_acquisition(replace(a,labels={'LIN':a.labels['LIN']}),c)
    c1,a1=groups[1]
    with pytest.raises(ImportRejected): validate_acquisition(a1,c1)
    validate_acquisition(a1,c1,slice_index=1)
    assert len(prepare_mrd_groups(groups[:1]))==1


def test_mrd_single_plane_report_unchanged(tmp_path):
    import ismrmrd
    from services.acq.mrd import write_mrd
    groups,_=synthetic_groups(); c,a=groups[0]
    path=tmp_path/'single.mrd'; report=write_mrd(path,c,a)
    assert report['roundtrip']=='passed' and report['readouts']==8 and 'groups' not in report
    assert report['logical_to_scanner']==a.logical_to_scanner.tolist() and report['position_m']==[0.,0.,0.]
    with ismrmrd.File(str(path),'r') as f:
        ds=f['dataset']; rows=list(ds.acquisitions)
        assert ds.header.encoding[0].encodingLimits.slice.maximum==0
    assert [r.idx.slice for r in rows]==[0]*8
    np.testing.assert_array_equal(np.stack([r.data for r in rows]),a.signal.astype(np.complex64))


def test_mrd_grouped_analytic_complex_images(tmp_path):
    import ismrmrd
    from services.acq.mrd import write_grouped_mrd
    from services.recon.localizer import reconstruct_groups
    groups,truth=synthetic_groups()
    path=tmp_path/'all_planes.mrd'; report=write_grouped_mrd(path,groups)
    saved=path.read_bytes()
    with ismrmrd.File(str(path),'r') as f:
        ds=f['dataset']; rows=list(ds.acquisitions)
        assert ds.header.encoding[0].encodingLimits.slice.maximum==2
    assert len(rows)==24 and [r.scan_counter for r in rows]==list(range(24))
    np.testing.assert_array_equal([r.idx.slice for r in rows],np.repeat(np.arange(3),8))
    images,records=reconstruct_groups(path,groups,report)
    for image,target,record in zip(images,truth,records):
        error=np.linalg.norm(image-target)/np.linalg.norm(target)
        assert error<2e-4,error
        assert record['additional_phase_correction'] is False
        print(record['name'],'analytic complex NRMSE:',float(error))
    assert path.read_bytes()==saved


@pytest.mark.parametrize('bad',['slc','frame','position','lin','counter','signal','trajectory'])
def test_mrd_corruption_rejected_even_with_new_digest(tmp_path,bad):
    import ismrmrd
    from services.acq.mrd import write_grouped_mrd
    from services.recon.localizer import reconstruct_groups
    groups,_=synthetic_groups(); path=tmp_path/'all.mrd'
    report=write_grouped_mrd(path,groups)
    # Rebuild a deliberately corrupted MRD using its actual header. Change the
    # reported SHA too, proving the independent sample/geometry checks matter.
    with ismrmrd.File(str(path),'r') as f:
        ds=f['dataset']; header=ds.header; rows=list(ds.acquisitions)
    a=rows[9]
    if bad=='slc': a.idx.slice=2
    if bad=='frame': a.read_dir=(0.,1.,0.)
    if bad=='position': a.position=(1.,0.,0.)
    if bad=='lin': a.idx.kspace_encode_step_1=(int(a.idx.kspace_encode_step_1)+1)%8
    if bad=='counter': a.scan_counter=2
    if bad=='signal': a.data[0,0]+=1+2j
    if bad=='trajectory': a.traj[0,0]+=.001
    wrong=tmp_path/'wrong.mrd'
    with ismrmrd.Dataset(str(wrong),'dataset',create_if_needed=True) as ds:
        ds.write_xml_header(header.toXML())
        for r in rows: ds.append_acquisition(r)
    report['sha256']=hashlib.sha256(wrong.read_bytes()).hexdigest()
    with pytest.raises((ImportRejected,AssertionError)): reconstruct_groups(wrong,groups,report)


@pytest.mark.skipif(os.environ.get('MRI4ALL_TEST_KOMA')!='1',reason='Enable MRI4ALL_TEST_KOMA=1 for one continuous Localizer Bloch run')
def test_real_localizer_one_execution(compiled,tmp_path,monkeypatch):
    import ismrmrd
    from services.acq import pulseq_backend as backend
    from services.acq.localizer import acquire_localizer, verify_localizer_acquisition
    from services.recon.localizer import reconstruct_localizer
    _,_,out,audit=compiled
    execution=out/'execution.seq'; sha=hashlib.sha256(execution.read_bytes()).hexdigest()
    original=backend.run_koma; calls=[]
    def counted(source,output,expected_hash,**kwargs):
        calls.append(expected_hash)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==sha==expected_hash
        return original(source,output,expected_hash,**kwargs)
    monkeypatch.setattr(backend,'run_koma',counted)
    run=tmp_path/'run'; report=acquire_localizer(execution,run,threads=min(4,available_cpu_count()))
    assert calls==[sha]
    assert report['localizer_audit']['groups']==audit['groups']
    assert report['mrd']['readouts']==48 and report['model']['magnetization_history']=='one_continuous_execution'
    result=reconstruct_localizer(run,run/'mrpro')
    assert result['status']=='reconstructed_localizer_offline' and len(result['groups'])==3
    assert result['mrd_sha256']==report['mrd']['sha256']
    with ismrmrd.File(str(run/'rawdata/acquisition.mrd'),'r') as f:
        rows=list(f['dataset'].acquisitions)
    for i,record in enumerate(result['groups']):
        n=16; subset=rows[i*n:(i+1)*n]
        assert all(r.idx.slice==i for r in subset)
        k=np.stack([r.traj for r in subset]); data=np.stack([r.data[0] for r in subset]).ravel()
        expected=(fourier_matrix(k,n).conj().T@data).reshape(n,n)
        image=np.load(run/'mrpro'/record['image_path'],allow_pickle=False)
        error=np.linalg.norm(image-expected)/np.linalg.norm(expected)
        assert error<2e-4,error
        assert record['additional_phase_correction'] is False
        print(record['name'],'continuous Bloch / DFT NRMSE:',float(error))
        print('PREVIEW:',run/'mrpro'/record['preview_path'])
    assert hashlib.sha256(execution.read_bytes()).hexdigest()==sha
    # Sidecar corruption must block a second reconstruction without rerunning Koma.
    slc=run/'rawdata/adc_slices.tsv'; old=slc.read_bytes()
    try:
        slc.write_bytes(old+b'\n')
        with pytest.raises(ImportRejected,match='hash mismatch'): verify_localizer_acquisition(run)
        assert not (run/'failed_recon').exists()
    finally: slc.write_bytes(old)
    assert calls==[sha]
