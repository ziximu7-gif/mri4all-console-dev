"""Explicit compiled-oblique queue, native MRD geometry and Fourier regression."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from common import koma_preview as preview
from common.acquisition_data import audit_acquisition_grid
from sequence_backend.fov_position import (OBLIQUE_STATUS, OBLIQUE_GEOMETRY_SCOPE,
    PHASE_ATOL_RAD, compiled_oblique_prescription)
from sequence_backend.registry import ImportRejected
from test_oblique_rotation import compiled, LOCAL_TILT, LOCAL_CENTER, FOV
from test_koma_multiplane import PLANES, N, LIN, physical_grid, snapshot_stub, fourier_matrix
from test_koma_adc_receiver import nrmse


def synthetic_snapshot(plane):
    frame=PLANES[plane][-2]@LOCAL_TILT
    snap=snapshot_stub(frame)
    center=frame@LOCAL_CENTER
    snap['validation']['fov_position']=dict(schema_version=1,status=OBLIQUE_STATUS,
        execution_sha256=snap['execution_sha256'],logical_to_scanner=frame.tolist(),
        center_scanner_m=center.tolist(),max_receiver_phase_error_rad=1e-5,hardware='not_checked')
    return snap,frame,center


def test_options_roundtrip():
    options=preview.ObliqueWaterPreviewOptions(threads=1)
    assert preview.parse_preview_options(options.model_dump())==options
    assert preview.preview_acquire_kwargs(options)==dict(threads=1,timeout_s=900,sampling='lattice',oblique_preview=True)
    old=preview.KomaPreviewOptions(threads=1)
    assert preview.preview_acquire_kwargs(old)==old.model_dump()


@pytest.mark.parametrize('bad',[dict(normal_axis='z'),dict(offset_mm=4.),dict(center_scanner_m=[0.,0.,0.]),
                                 dict(threads=0),dict(threads=True),dict(timeout_s=0)])
def test_invalid_options(bad):
    fields=dict(sampling='oblique_water',threads=1); fields.update(bad)
    with pytest.raises(ValidationError): preview.parse_preview_options(fields)


@pytest.mark.parametrize('plane',list(PLANES))
def test_declared_frame_physical_grid(plane):
    snap,frame,center=synthetic_snapshot(plane)
    actual,normal,offset=compiled_oblique_prescription(snap)
    np.testing.assert_array_equal(actual,frame)
    np.testing.assert_array_equal(normal,frame[:,2])
    assert offset==pytest.approx(LOCAL_CENTER[2],abs=1e-12)
    grid=snap['validation']['grid']; m=snap['validation']['metadata']
    k=physical_grid(frame); saved=k.copy()
    audit=audit_acquisition_grid(k,m,frame,{'LIN':LIN},grid,prescribed_frame=frame)
    assert audit['status']=='passed_grid_only' and audit['lin_to_scanner_y_sign']==1
    np.testing.assert_array_equal(k,saved)
    with pytest.raises((ImportRejected,AssertionError)):
        audit_acquisition_grid(k,m,frame,{'LIN':LIN},grid)
    with pytest.raises((ImportRejected,AssertionError)):
        audit_acquisition_grid(k,m,frame,{'LIN':LIN},grid,prescribed_frame=frame@LOCAL_TILT)
    bad=k.copy(); bad[0]+=.2*frame[:,0]
    with pytest.raises((ImportRejected,AssertionError)):
        audit_acquisition_grid(bad,m,frame,{'LIN':LIN},grid,prescribed_frame=frame)


@pytest.mark.parametrize('bad',[None,'centre','frame','undeclared'])
def test_serialized_frame_acquisition(bad):
    # The .seq definition uses nine significant digits. Do not orthogonalize
    # that actual serialized declaration or use float32 header values as k.
    from common.acquisition_data import (AcquisitionData, AcquisitionSystem,
        PHASE_CONVENTION, validate_acquisition)
    angle=.321
    physical=np.array([[1.,0.,0.],[0.,np.cos(angle),-np.sin(angle)],
                       [0.,np.sin(angle),np.cos(angle)]])
    declared=np.array([float(format(x,'.9g')) for x in physical.ravel()]).reshape(3,3)
    assert np.max(np.abs(declared.T@declared-np.eye(3)))>1e-12
    snap=snapshot_stub(physical); center=declared@LOCAL_CENTER
    snap['validation']['fov_position']=dict(schema_version=1,status=OBLIQUE_STATUS,
        execution_sha256=snap['execution_sha256'],logical_to_scanner=declared.tolist(),
        center_scanner_m=center.tolist(),max_receiver_phase_error_rad=1e-5,hardware='not_checked')
    r,normal,offset=compiled_oblique_prescription(snap)
    np.testing.assert_array_equal(r,declared)
    k=physical_grid(physical).reshape(N,N,3); dwell=40e-6
    time=np.arange(N)[:,None]*.04+np.arange(N)[None,:]*dwell
    if bad=='centre': center=center+.001
    if bad=='frame': r=physical
    if bad=='undeclared': snap['validation'].pop('fov_position')
    a=AcquisitionData(snap['execution_sha256'],'koma',np.ones((N,1,N),dtype=complex),k,time,
        np.arange(1,N+1),{'LIN':LIN},np.full(N,dwell),r,center,PHASE_CONVENTION,'analytic_fixture',
        AcquisitionSystem('KomaMRI','test',1.5,63866203,OBLIQUE_GEOMETRY_SCOPE,'test elapsed','analytic'))
    if bad is None:
        audit=validate_acquisition(a,snap)
        assert audit['status']=='passed_grid_only'
    else:
        with pytest.raises((ImportRejected,AssertionError)): validate_acquisition(a,snap)


@pytest.mark.parametrize('bad',['sha','frame','centre','status','phase_error','missing'])
def test_reject_false_compiled_record(bad):
    snap,frame,center=synthetic_snapshot('axial'); record=snap['validation']['fov_position']
    if bad=='sha': record['execution_sha256']='b'*64
    if bad=='frame': record['logical_to_scanner']=(frame@LOCAL_TILT).tolist()
    if bad=='centre': record['center_scanner_m']=[.1,0.,0.]
    if bad=='status': record['status']='passed_orthogonal_rf_adc_fov'
    if bad=='phase_error': record['max_receiver_phase_error_rad']=.01
    if bad=='missing': snap['validation'].pop('fov_position')
    with pytest.raises((ImportRejected,AssertionError)): compiled_oblique_prescription(snap)


@pytest.mark.parametrize('plane',list(PLANES))
def test_request_report_binding(plane):
    snap,frame,center=synthetic_snapshot(plane)
    _,normal,offset=compiled_oblique_prescription(snap)
    sha=snap['execution_sha256']; options=preview.ObliqueWaterPreviewOptions(threads=1)
    record=snap['validation']['fov_position']
    report=dict(execution_sha256=sha,runtime_request=dict(sampling='shared_water',threads=1,timeout_s=900),
        model=dict(phantom=preview.SHARED_PHANTOM_NAME,fov_position=record,slice_geometry=dict(
            execution_sha256=sha,prescribed_normal=list(normal),prescribed_plane_offset_m=offset)))
    preview.check_queued_preview_report(options,report,sha)
    for wrong in (None,preview.KomaPreviewOptions(threads=1),
                  preview.SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis='z',offset_mm=6.),
                  options.model_copy(update={'threads':2})):
        with pytest.raises(ImportRejected): preview.check_queued_preview_report(wrong,report,sha)
    for field in ('prescribed_normal','prescribed_plane_offset_m','execution_sha256'):
        bad=deepcopy(report); bad['model']['slice_geometry'][field]={'prescribed_normal':[1.,0.,0.],
            'prescribed_plane_offset_m':offset+.001,'execution_sha256':'b'*64}[field]
        with pytest.raises(ImportRejected): preview.check_queued_preview_report(options,bad,sha)


@pytest.mark.parametrize('plane',list(PLANES))
def test_compiled_launch_dialog(plane,monkeypatch):
    from PyQt5.QtWidgets import QApplication,QDialog
    from services.ui import koma_preview_dialog
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(koma_preview_dialog,'available_cpu_count',lambda:4)
    snap,_,_=synthetic_snapshot(plane)
    dialog=koma_preview_dialog.KomaPreviewDialog('Compiled oblique execution',snapshot=snap)
    try:
        assert dialog.model.currentData()=='oblique_water'
        assert not dialog.plane.isEnabled() and not dialog.offset_mm.isEnabled()
        assert not dialog.model.model().item(0).isEnabled() and not dialog.model.model().item(1).isEnabled()
        dialog.threads.setValue(1); dialog.run_button.click()
        assert dialog.result()==QDialog.Accepted
        assert dialog.options()==preview.ObliqueWaterPreviewOptions(threads=1)
    finally: dialog.close()


def test_exact_execution_admission(compiled):
    item=compiled.item; snap=item.snapshot; opts=preview.ObliqueWaterPreviewOptions(threads=1)
    geom=preview.check_preview_request(snap,item.path,opts)
    _,normal,offset=compiled_oblique_prescription(snap)
    np.testing.assert_allclose(geom['prescribed_normal'],normal,atol=1e-12,rtol=0)
    assert geom['prescribed_plane_offset_m']==offset
    bad=deepcopy(snap); bad['validation']['fov_position']['center_scanner_m'][0]+=.001
    with pytest.raises((ImportRejected,AssertionError)): preview.check_preview_request(bad,item.path,opts)
    bad=deepcopy(snap); bad['validation'].pop('fov_position')
    with pytest.raises(ImportRejected): preview.check_preview_request(bad,item.path,opts)


def test_analytic_oblique_mrd(compiled,tmp_path):
    import ismrmrd
    from services.acq.pulseq_backend import koma_acquisition_data
    from services.acq.mrd import write_mrd
    from services.recon.pulseq_reconstruction import reconstruct_mrd,check_report,check_acquisitions
    c=compiled; item=c.item; snap=item.snapshot; plan=item.plan; events=plan['events']
    frame,_,_=compiled_oblique_prescription(snap)
    center=np.asarray(snap['validation']['fov_position']['center_scanner_m'])
    geometry=preview.check_preview_request(snap,item.path,preview.ObliqueWaterPreviewOptions(threads=1))
    k=events.trajectory_cycles_m
    traj=(k@frame)*np.asarray(snap['validation']['metadata']['encoded_fov_m'])
    truth=np.zeros((N,N),dtype=np.complex64); truth[3,5]=1+2j; truth[11,7]=-.25+.6j; truth[6,13]=.4-.2j
    signal=fourier_matrix(traj)@truth.ravel()
    samples=np.column_stack((events.sample_times_s,k,signal.real,signal.imag))
    acquisition=koma_acquisition_data(snap,frame,samples,plan['adc'],events,
        position_m=center,geometry_scope=OBLIQUE_GEOMETRY_SCOPE,allow_oblique=True)
    path=tmp_path/'analytic.mrd'; mrd=write_mrd(path,snap,acquisition)
    span,absolute=preview.shared_normal_phase_bounds(k,frame)
    report=dict(schema_version=1,backend='koma',status='acquired_raw_only',execution_sha256=snap['execution_sha256'],
        koma_version='0.15.0',hardware='not_checked',worker=dict(execution_sha256=snap['execution_sha256'],
        phantom=preview.SHARED_PHANTOM_NAME,spins=6783),runtime_request=dict(sampling=preview.SHARED_SAMPLING),
        model=dict(phantom=preview.SHARED_PHANTOM_NAME,coils=1,slice_geometry=geometry,
        fov_position=snap['validation']['fov_position'],phantom_sampling=dict(sampling=preview.SHARED_SAMPLING),
        through_plane_phase_span_bound_rad=span,through_plane_absolute_phase_bound_rad=absolute),mrd=mrd)
    image,result=reconstruct_mrd(path,snap,report)
    assert nrmse(image,truth)<2e-4 and result['forward_residual_nrmse']<2e-4
    assert result['geometry_scope']==OBLIQUE_GEOMETRY_SCOPE and result['additional_phase_correction'] is False
    np.testing.assert_array_equal(result['logical_to_scanner'],frame)
    np.testing.assert_array_equal(result['position_m'],center)
    with ismrmrd.File(str(path),'r') as f: rows=list(f['dataset'].acquisitions)
    for a in rows:
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)),frame.astype(np.float32))
        np.testing.assert_array_equal(a.position,(center*1000).astype(np.float32))
    np.testing.assert_array_equal(np.stack([a.traj for a in rows]),traj.reshape(N,N,3).astype(np.float32))
    np.testing.assert_array_equal(np.stack([a.data[0] for a in rows]).ravel(),signal.astype(np.complex64))
    for field in ('position_m','logical_to_scanner'):
        bad=deepcopy(report); bad['mrd'][field]=[0.,0.,0.] if field=='position_m' else np.eye(3).tolist()
        with pytest.raises((ImportRejected,AssertionError)): check_report(snap,bad)
    bad=deepcopy(report); bad['model']['slice_geometry']['prescribed_plane_offset_m']+=.001
    with pytest.raises((ImportRejected,AssertionError)): check_report(snap,bad)
    # Reject actual header corruption, independent of report metadata.
    a=rows[0]; a.read_dir=(0.,0.,0.)
    with pytest.raises((ImportRejected,AssertionError)):
        check_acquisitions(rows,snap['validation']['metadata'],frame,grid=snap['validation']['grid'],
                           position_m=center,prescribed_frame=frame)
    print('OBLIQUE ANALYTIC COMPLEX NRMSE:',nrmse(image,truth))


@pytest.fixture
def draft(compiled,tmp_path,monkeypatch):
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation,PatientInformation,SystemInformation
    c=compiled; snap=c.item.snapshot
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        path=tmp_path/key; path.mkdir(); monkeypatch.setattr(mri4all_paths,key,str(path))
    exam=ExamInformation(id='oblique-test',scan_counter=1)
    name=task.create_task(exam.id,'oblique-test-id',1,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        snap['parameters_s'],snap['name'],SystemInformation(),exam,pulseq_snapshot=c.item.path.parent)
    assert name
    return c,name,Path(mri4all_paths.DATA_QUEUE_ACQ)/name


@pytest.mark.parametrize('mode',['mock','failure','real'])
def test_oblique_queue_lifecycle(draft,mode,monkeypatch,tmp_path):
    if mode=='real' and os.environ.get('MRI4ALL_TEST_KOMA')!='1': pytest.skip('Enable MRI4ALL_TEST_KOMA=1 for actual oblique queue')
    from common import task,queue
    from common.constants import mri4all_paths,mri4all_files
    from services.acq import imported
    from services.recon.imported import process_imported_reconstruction
    c,name,folder=draft; item=c.item; snap=item.snapshot
    opts=preview.ObliqueWaterPreviewOptions(threads=min(4,preview.available_cpu_count()))
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    for legacy in (preview.KomaPreviewOptions(threads=1),preview.SharedWaterPreviewOptions(sampling='shared_water',
            threads=1,normal_axis='z',offset_mm=0.)):
        with pytest.raises(ImportRejected): task.schedule_koma(folder,options=legacy)
        assert not (folder/mri4all_files.PREPARED).exists()
    task.schedule_koma(folder,options=opts)
    assert isinstance(task.read_task(folder).pulseq.koma_preview,preview.ObliqueWaterPreviewOptions)
    assert task.read_task(folder).pulseq.koma_preview==opts
    assert (folder/mri4all_files.PREPARED).exists() and queue.get_scan_ready_for_acq()==name
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    folder=Path(mri4all_paths.DATA_ACQ)/name
    calls=[]
    def fake(source,raw,**kwargs):
        calls.append(kwargs)
        assert kwargs==dict(stop_path=folder/mri4all_files.STOP,**preview.preview_acquire_kwargs(opts))
        assert task.read_imported_snapshot(folder,task.read_task(folder))==snap
        if mode=='failure': raise RuntimeError('deliberate oblique acquisition failure')
        (raw/'acquisition.mrd').write_bytes(b'mock acquisition; never reconstructed')
        return {'status':'acquired_raw_only'}
    if mode!='real': monkeypatch.setattr(imported,'acquire',fake)
    assert imported.process_imported_task(folder,task.read_task(folder),lambda text:None)==(mode!='failure')
    if mode!='real': assert len(calls)==1
    dest=Path(mri4all_paths.DATA_FAILURE if mode=='failure' else mri4all_paths.DATA_QUEUE_RECON)/name
    saved=task.read_task(dest); assert saved.pulseq.koma_preview==opts
    if mode=='failure':
        assert saved.journal.fail_stage=='acquisition' and not list((dest/'rawdata').iterdir())
        return
    assert saved.pulseq.status=='acquired_pending_recon'
    if mode=='mock': return
    import ismrmrd
    raw=dest/'rawdata'; report=json.loads((raw/'acquisition.json').read_text())
    preview.check_queued_preview_report(opts,report,snap['execution_sha256'])
    assert report['mrd']['roundtrip']=='passed' and report['model']['fov_position']==snap['validation']['fov_position']
    # Independent baseline, same tilted plane and fixed phantom, no in-plane shift.
    from common.geometry import ScanGeometry
    from sequence_backend.oblique_rotation import derive_oblique_template
    from test_koma_adc_receiver import materialized,run_worker
    from types import SimpleNamespace
    frame,_,_=compiled_oblique_prescription(snap); center=np.asarray(snap['validation']['fov_position']['center_scanner_m'])
    baseline_root=tmp_path/'baseline'; baseline_root.mkdir()
    normal_position=frame[:,2]*float(frame[:,2]@center)
    derive_oblique_template(c.source,baseline_root/'derived',ScanGeometry(normal_position,FOV,frame))
    base_item=materialized(baseline_root,baseline_root/'derived/template.seq',c.library,'baseline_execution')
    base=run_worker(SimpleNamespace(root=baseline_root),base_item,'baseline')
    assert report['model']['phantom_sampling']['file_sha256']==base.phantom_hash
    samples=np.loadtxt(raw/'adc_samples.tsv',ndmin=2)
    np.testing.assert_allclose(samples[:,:4],base.samples[:,:4],atol=1e-9,rtol=0)
    expected=base.signal*np.exp(2j*np.pi*(base.samples[:,1:4]@(center-normal_position)))
    assert nrmse(samples[:,4]+1j*samples[:,5],expected)<PHASE_ATOL_RAD
    with ismrmrd.File(str(raw/'acquisition.mrd'),'r') as f:
        rows=list(f['dataset'].acquisitions)
        fields={p.name:p.value for p in f['dataset'].header.userParameters.userParameterString}
    assert fields['MRI4ALL.GeometryScope']==OBLIQUE_GEOMETRY_SCOPE
    for a in rows:
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)),frame.astype(np.float32))
        np.testing.assert_array_equal(a.position,(center*1000).astype(np.float32))
    np.testing.assert_array_equal(np.stack([a.data[0] for a in rows]).ravel(),(samples[:,4]+1j*samples[:,5]).astype(np.complex64))
    assert queue.get_scan_ready_for_recon()==name and queue.move_task(str(dest),mri4all_paths.DATA_RECON)
    dest=Path(mri4all_paths.DATA_RECON)/name
    assert process_imported_reconstruction(dest,task.read_task(dest))
    dest=Path(mri4all_paths.DATA_COMPLETE)/name
    saved=task.read_task(dest); assert saved.pulseq.status=='reconstructed' and saved.pulseq.koma_preview==opts
    assert saved.results[0].type=='image' and saved.results[0].autoload_viewer==1
    image=np.load(dest/'other/mrpro/image_complex.npy',allow_pickle=False)
    truth=(fourier_matrix(np.stack([a.traj for a in rows])).conj().T@expected).reshape(N,N)
    error=nrmse(image,truth); assert error<5e-4,error
    recon=json.loads((dest/'other/mrpro/reconstruction.json').read_text())
    assert recon['additional_phase_correction'] is False and recon['geometry_scope']==OBLIQUE_GEOMETRY_SCOPE
    np.testing.assert_array_equal(recon['logical_to_scanner'],frame)
    np.testing.assert_array_equal(recon['position_m'],center)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'seq').iterdir()}
    print('OBLIQUE QUEUE RESULT:',dest,'complex NRMSE:',error)
