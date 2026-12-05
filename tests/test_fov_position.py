"""Orthogonal RF/ADC FOV compilation and positioned native MRD lifecycle."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.geometry import ScanGeometry
from common.koma_preview import (SharedWaterPreviewOptions, KomaPreviewOptions,
                                 check_preview_request, available_cpu_count)
from sequence_backend.fov_position import (scalar_adc_shift, check_receiver_reference,
    checked_fov_center, derive_fov_template, audit_fov_execution, CENTER_DEFINITION,
    FOV_GEOMETRY_SCOPE, PHASE_ATOL_RAD)
from sequence_backend.registry import ImportRejected


FRAMES = [np.eye(3), np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),
          np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])]


@pytest.mark.parametrize('frame',FRAMES,ids=['axial','coronal','sagittal'])
@pytest.mark.parametrize('read_mm,phase_mm',[(8.,-4.),(-5.3,7.1),(0.,6.)])
def test_scalar_offset_physical_coordinates(frame,read_mm,phase_mm):
    n=16; dt=40e-6; fov=.064
    x=(np.arange(n)-(n-1)/2)/fov
    k=np.column_stack((x,np.full(n,-3/fov),np.zeros(n)))@frame.T
    center=frame@np.array([read_mm,phase_mm,0.])*1e-3
    f,p=scalar_adc_shift(k,dt,center)
    assert f==pytest.approx(-read_mm*1e-3/(fov*dt),abs=1e-8)
    t=(np.arange(n)+.5)*dt
    np.testing.assert_allclose(np.exp(-1j*(p+2*np.pi*f*t)),
                               np.exp(2j*np.pi*(k@center)),rtol=0,atol=1e-12)


@pytest.mark.parametrize('case',['nonaffine','nan','count','dwell'])
def test_reject_unrepresentable_receiver(case):
    k=np.column_stack((np.arange(4,dtype=float),np.zeros((4,2))))
    dt=40e-6
    if case=='nonaffine': k[1,0]+=.5
    if case=='nan': k[1,0]=np.nan
    if case=='count': k=k[:1]
    if case=='dwell': dt=0.
    with pytest.raises(ImportRejected): scalar_adc_shift(k,dt,[.008,-.004,0.])


def synthetic_events():
    # Nonchronological LIN and distinct RF phases. Use an independently
    # derived linear gradient moment, not scalar_adc_shift, for the oracle.
    lin=np.array([2,0,3,1]); n=8; fov=.064; dt=40e-6
    center=np.array([.008,-.004,0.]); rf=np.array([.13,-.29,1.1,-2.3])
    k=np.concatenate([np.column_stack(((np.arange(n)-(n-1)/2)/fov,
                  np.full(n,(l-2)/fov),np.zeros(n))) for l in lin])
    f=np.full(len(lin),-center[0]/(fov*dt))
    p=rf+.42+2*np.pi*(n/2*center[0]-(lin-2)*center[1])/fov
    return SimpleNamespace(counts=np.full(len(lin),n),dwell_s=np.full(len(lin),dt),
        trajectory_cycles_m=k,frequency_hz=f,phase_rad=p),rf,center


@pytest.mark.parametrize('case',['ok','wrong_frequency','aliased_frequency','wrong_line','wrong_center','rf_reference'])
def test_receiver_phase_reference(case):
    events,rf,c=synthetic_events()
    if case=='wrong_frequency': events.frequency_hz[1]+=10.
    if case=='aliased_frequency': events.frequency_hz[1]+=1/events.dwell_s[1]
    if case=='wrong_line': events.phase_rad[2]+=.01
    if case=='wrong_center': c[1]+=.001
    if case=='rf_reference': rf[0]+=.01
    if case=='ok': assert check_receiver_reference(events,rf,c)<1e-12
    else:
        with pytest.raises(ImportRejected): check_receiver_reference(events,rf,c)


def write_spoiled_template(path,plane):
    from test_koma_multiplane import write_template
    from sequence_backend.registry import official_pypulseq
    from sequence_backend.slice_position import _read_sequence,wrap_phase
    write_template(path,plane)
    pp=official_pypulseq(); seq=_read_sequence(path,template=True)
    counter=0; phase=0.
    for i in seq.block_events:
        b=seq.get_block(i)
        if b.rf is None and b.adc is None: continue
        if b.rf is not None:
            counter+=1; phase=wrap_phase(.117*counter*(counter+1)/2)
        event=deepcopy(b.rf if b.rf is not None else b.adc)
        event.phase_offset=phase
        if hasattr(event,'id'): delattr(event,'id')
        other=[getattr(b,k) for k in ('gx','gy','gz') if getattr(b,k) is not None]
        if b.label: other.extend(b.label.values())
        seq.set_block(i,event,*other,pp.make_delay(float(seq.block_durations[i])))
    assert seq.check_timing()[0]
    seq.write(str(path),create_signature=True,remove_duplicates=False)


@pytest.fixture(scope='module',params=['axial','coronal','sagittal'])
def compiled(request,tmp_path_factory):
    from sequence_backend.library import SequenceLibrary
    from test_koma_multiplane import PLANES
    from test_koma_adc_receiver import materialized
    plane=request.param; *_,frame,offset=PLANES[plane]
    root=tmp_path_factory.mktemp('fov_'+plane)
    source=root/'source.seq'; write_spoiled_template(source,plane)
    original=source.read_bytes(); lib=SequenceLibrary(root/'library')
    base=materialized(root,source,lib,'base')
    # Noninteger pixel shifts and both signs; keep the RF carrier plane the
    # same in paired Bloch tests, so an independent signal ratio is known.
    shift=frame@np.array([.0053,-.0071,0.])
    center=shift+frame[:,2]*offset
    geometry=ScanGeometry(center,np.array([.064,.064,.01]),frame)
    out=root/'derived'; report=derive_fov_template(source,out,geometry)
    assert original==source.read_bytes()
    assert report['source_template_sha256']==hashlib.sha256(original).hexdigest()
    assert report['derived_template_sha256']==hashlib.sha256((out/'template.seq').read_bytes()).hexdigest()
    item=materialized(root,out/'template.seq',lib,'positioned')
    record=item.snapshot['validation']['fov_position']
    np.testing.assert_allclose(record['center_scanner_m'],center,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(record['logical_to_scanner'],frame)
    axis='xyz'[int(np.argmax(np.abs(frame[:,2])))]
    opts=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis=axis,
                                  offset_mm=float(np.abs(frame[:,2])@center)*1000)
    return SimpleNamespace(root=root,base=base,item=item,center=center,shift=shift,
                           frame=frame,options=opts,source=source,plane=plane)


def test_compiled_offsets_survive_soft_delay(compiled):
    from test_koma_adc_receiver import receiver_ramp
    from sequence_backend.slice_position import _read_sequence
    c=compiled; old=c.base.plan['events']; new=c.item.plan['events']
    assert c.item.snapshot['parameters_s']==c.base.snapshot['parameters_s']
    assert c.item.snapshot['validation']['metadata']==c.base.snapshot['validation']['metadata']
    assert np.any(old.phase_rad!=0) and np.any(new.frequency_hz!=0)
    np.testing.assert_allclose(new.trajectory_cycles_m,old.trajectory_cycles_m,rtol=0,atol=1e-4)
    np.testing.assert_allclose(new.sample_times_s,old.sample_times_s,rtol=0,atol=1e-10)
    np.testing.assert_allclose(receiver_ramp(new)/receiver_ramp(old),
        np.exp(2j*np.pi*(old.trajectory_cycles_m@c.shift)),rtol=0,atol=PHASE_ATOL_RAD)
    assert audit_fov_execution(c.item.path,c.item.snapshot)==c.item.snapshot['validation']['fov_position']
    assert CENTER_DEFINITION in _read_sequence(c.item.path).definitions
    assert check_preview_request(c.item.snapshot,c.item.path,c.options)['status']=='passed_offline_rf_geometry'
    with pytest.raises(ImportRejected): check_preview_request(c.item.snapshot,c.item.path,KomaPreviewOptions(threads=1))
    bad=deepcopy(c.item.snapshot); bad['validation']['fov_position']['center_scanner_m'][0]+=.001
    with pytest.raises(ImportRejected,match='Stored FOV audit'):
        check_preview_request(bad,c.item.path,c.options)
    with pytest.raises(ImportRejected):
        check_preview_request(c.item.snapshot,c.item.path,c.options.model_copy(update={'offset_mm':c.options.offset_mm+1.}))


def test_normal_and_inplane_compiled_together(tmp_path):
    from sequence_backend.library import SequenceLibrary
    from test_koma_adc_receiver import materialized
    source=tmp_path/'source.seq'; write_spoiled_template(source,'axial')
    geometry=ScanGeometry(np.array([.008,-.004,-.008]),np.array([.064,.064,.01]),np.eye(3))
    out=tmp_path/'derived'; report=derive_fov_template(source,out,geometry)
    assert report['source_offset_m']==pytest.approx(.004,abs=1e-6)
    assert report['target_offset_m']==pytest.approx(-.008,abs=1e-12)
    item=materialized(tmp_path,out/'template.seq',SequenceLibrary(tmp_path/'library'),'positioned')
    np.testing.assert_allclose(item.snapshot['validation']['fov_position']['center_scanner_m'],geometry.center_scanner_m,rtol=0,atol=1e-9)
    opts=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis='z',offset_mm=-8.)
    check_preview_request(item.snapshot,item.path,opts)


@pytest.mark.parametrize('case',['resize','rotate','outside','already_positioned'])
def test_reject_unsupported_plan(compiled, tmp_path,case):
    c=compiled; source=c.source; center=c.center.copy(); frame=c.frame.copy(); fov=np.array([.064,.064,.01])
    if case=='resize': fov[0]+=.001
    if case=='rotate': frame=frame@np.diag([-1.,-1.,1.])
    if case=='outside': center[0]=.1
    if case=='already_positioned': source=c.root/'derived/template.seq'
    out=tmp_path/'rejected'; before=source.read_bytes()
    with pytest.raises(ImportRejected): derive_fov_template(source,out,ScanGeometry(center,fov,frame))
    assert not out.exists() and source.read_bytes()==before


def test_real_positioned_queue(compiled,tmp_path,monkeypatch):
    if os.environ.get('MRI4ALL_TEST_KOMA')!='1': pytest.skip('Enable MRI4ALL_TEST_KOMA=1 for paired Bloch and real queue')
    import ismrmrd
    from common import task,queue
    from common.constants import mri4all_defs,mri4all_paths,mri4all_files
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from services.acq import imported
    from services.recon.imported import process_imported_reconstruction
    from services.recon.pulseq_reconstruction import check_report
    from test_koma_adc_receiver import run_worker,nrmse
    from test_koma_multiplane import fourier_matrix,N
    c=compiled; base=run_worker(c,c.base,'fov_base')
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        path=tmp_path/key; path.mkdir(); monkeypatch.setattr(mri4all_paths,key,str(path))
    exam=ExamInformation(id='positioned-test',scan_counter=1)
    snap=c.item.snapshot
    name=task.create_task(exam.id,'positioned-test-id',1,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        snap['parameters_s'],snap['name'],SystemInformation(),exam,pulseq_snapshot=c.item.path.parent)
    assert name
    folder=Path(mri4all_paths.DATA_QUEUE_ACQ)/name
    opts=c.options.model_copy(update={'threads':min(4,available_cpu_count())})
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    task.schedule_koma(folder,options=opts)
    assert (folder/mri4all_files.PREPARED).exists() and queue.get_scan_ready_for_acq()==name
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    folder=Path(mri4all_paths.DATA_ACQ)/name
    assert imported.process_imported_task(folder,task.read_task(folder),lambda text:None)
    dest=Path(mri4all_paths.DATA_QUEUE_RECON)/name
    raw=dest/'rawdata'; report=json.loads((raw/'acquisition.json').read_text())
    assert report['model']['fov_position']==snap['validation']['fov_position']
    assert report['model']['phantom_sampling']['file_sha256']==base.phantom_hash
    np.testing.assert_allclose(report['mrd']['position_m'],c.center,rtol=0,atol=1e-9)
    samples=np.loadtxt(raw/'adc_samples.tsv',ndmin=2)
    np.testing.assert_allclose(samples[:,:4],base.samples[:,:4],rtol=0,atol=1e-9)
    expected=base.signal*np.exp(2j*np.pi*(base.samples[:,1:4]@c.shift))
    assert nrmse(samples[:,4]+1j*samples[:,5],expected)<PHASE_ATOL_RAD
    with ismrmrd.File(str(raw/'acquisition.mrd'),'r') as f:
        rows=list(f['dataset'].acquisitions)
        fields={p.name:p.value for p in f['dataset'].header.userParameters.userParameterString}
    assert fields['MRI4ALL.GeometryScope']==FOV_GEOMETRY_SCOPE
    for a in rows:
        np.testing.assert_allclose(a.position,c.center*1000,rtol=0,atol=1e-5)
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)),c.frame)
    stored=np.stack([a.data[0] for a in rows]).ravel()
    assert nrmse(stored,samples[:,4]+1j*samples[:,5])<1e-7
    bad=deepcopy(report); bad['mrd']['position_m'][0]+=.001
    with pytest.raises((ImportRejected,AssertionError)): check_report(snap,bad)
    bad=deepcopy(report); bad['model'].pop('fov_position')
    with pytest.raises(ImportRejected): check_report(snap,bad)
    assert queue.get_scan_ready_for_recon()==name and queue.move_task(str(dest),mri4all_paths.DATA_RECON)
    dest=Path(mri4all_paths.DATA_RECON)/name
    assert process_imported_reconstruction(dest,task.read_task(dest))
    dest=Path(mri4all_paths.DATA_COMPLETE)/name
    saved=task.read_task(dest); assert saved.pulseq.status=='reconstructed' and saved.pulseq.koma_preview==opts
    image=np.load(dest/'other/mrpro/image_complex.npy',allow_pickle=False)
    # Independent DFT of the expected geometrically shifted baseline signal,
    # not a second phase correction to the observed acquired data.
    traj=np.stack([a.traj for a in rows])
    truth=(fourier_matrix(traj).conj().T@expected).reshape(N,N)
    error=nrmse(image,truth); assert error<5e-4,error
    recon=json.loads((dest/'other/mrpro/reconstruction.json').read_text())
    assert recon['additional_phase_correction'] is False
    assert recon['geometry_scope']==FOV_GEOMETRY_SCOPE
    np.testing.assert_allclose(recon['position_m'],c.center,rtol=0,atol=1e-9)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'seq').iterdir()}
    print(c.plane,'positioned receiver/reconstruction NRMSE:',error)
    print('POSITIONED QUEUE RESULT:',dest)


def test_phase_only_centre_and_false_declaration(tmp_path):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.registry import official_pypulseq
    from test_koma_adc_receiver import materialized
    source=tmp_path/'source.seq'; write_spoiled_template(source,'axial')
    center=np.array([0.,.006,.004]); out=tmp_path/'derived'
    derive_fov_template(source,out,ScanGeometry(center,np.array([.064,.064,.01]),np.eye(3)))
    # Remove sub-nanohertz numerical slope, if any, to exercise the exact
    # zero-frequency but nonzero geometric phase publication path.
    seq=_read_sequence(out/'template.seq',template=True); pp=official_pypulseq()
    for i in seq.block_events:
        b=seq.get_block(i)
        if b.adc is None: continue
        adc=deepcopy(b.adc); assert abs(adc.freq_offset)<1e-7
        adc.freq_offset=0.
        if hasattr(adc,'id'): delattr(adc,'id')
        others=[getattr(b,key) for key in ('gx','gy','gz') if getattr(b,key) is not None]
        if b.label: others.extend(b.label.values())
        seq.set_block(i,adc,*others,pp.make_delay(float(seq.block_durations[i])))
    phase_only=tmp_path/'phase_only.seq'; seq.write(str(phase_only),create_signature=True,remove_duplicates=False)
    lib=SequenceLibrary(tmp_path/'library'); item=materialized(tmp_path,phase_only,lib,'phase_only')
    assert np.all(item.plan['events'].frequency_hz==0.)
    assert np.any(item.plan['events'].phase_rad!=0.)
    opts=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis='z',offset_mm=4.)
    check_preview_request(item.snapshot,item.path,opts)
    np.testing.assert_allclose(item.snapshot['validation']['fov_position']['center_scanner_m'],center,rtol=0,atol=1e-9)
    # Re-sign a false geometry claim without changing ADC or RF. Import must
    # reject it on physical phase consistency, not merely on a hash mismatch.
    seq.set_definition(CENTER_DEFINITION,[0.,.007,.004])
    bad=tmp_path/'false_position.seq'; seq.write(str(bad),create_signature=True,remove_duplicates=False)
    with pytest.raises(ImportRejected,match='ADC phase disagrees'):
        lib.import_template(bad)


@pytest.mark.parametrize('bad',[None,'execution_sha256','frame','slice','error','outside'])
def test_checked_centre_metadata(bad):
    frame=np.eye(3); center=[.008,-.004,.004]; sha='a'*64
    snapshot=dict(execution_sha256=sha,validation=dict(metadata=dict(encoded_fov_m=[.064,.064,.01])))
    record=dict(schema_version=1,status='passed_orthogonal_rf_adc_fov',execution_sha256=sha,
        center_scanner_m=center.copy(),logical_to_scanner=frame.tolist(),max_receiver_phase_error_rad=1e-5,
        hardware='not_checked')
    if bad=='execution_sha256': record['execution_sha256']='b'*64
    if bad=='frame': record['logical_to_scanner']=np.diag([-1.,-1.,1.]).tolist()
    if bad=='slice': record['center_scanner_m'][2]+=.001
    if bad=='error': record['max_receiver_phase_error_rad']=.01
    if bad=='outside': record['center_scanner_m'][0]=.1
    if bad is None:
        np.testing.assert_array_equal(checked_fov_center(record,snapshot,frame,[0.,0.,.004]),center)
    else:
        with pytest.raises(ImportRejected): checked_fov_center(record,snapshot,frame,[0.,0.,.004])
