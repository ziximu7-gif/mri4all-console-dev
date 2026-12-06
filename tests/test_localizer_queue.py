"""Explicit Localizer profile through the existing library and task lifecycle."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from common import koma_preview as preview
from sequence_backend import localizer as loc
from sequence_backend.registry import ImportRejected
from test_localizer_profile import compiled
from test_localizer_acquisition import synthetic, fourier_matrix


def synthetic_snapshot():
    audit,ref,*_=synthetic()
    m=audit['metadata']; nx,ny,_=m['encoded_matrix']
    audit.update(schema_version=1,duration_s=ref['duration_s'],
        physical_timing_s=dict(TE=m['te_s'],TR=m['tr_s']),
        total_readouts=3*ny,total_adc_samples=3*nx*ny,
        reference_fov_mm=[64.]*3,simulation='not_checked',reconstruction='not_checked',hardware='not_checked')
    validation=dict(execution_sha256=audit['execution_sha256'],metadata=deepcopy(m),
        duration_s=audit['duration_s'],physical_timing_s=deepcopy(audit['physical_timing_s']),
        grid=loc.localizer_grid_report(audit),localizer_audit=audit)
    return dict(execution_sha256=audit['execution_sha256'],validation=validation)


def report_for(snap, options):
    return dict(profile=loc.PROFILE,status='acquired_localizer_offline',backend='koma',
        execution_sha256=snap['execution_sha256'],localizer_audit=deepcopy(snap['validation']['localizer_audit']),
        runtime_request=dict(sampling=preview.SHARED_SAMPLING,threads=options.threads,timeout_s=options.timeout_s),
        model=dict(phantom=preview.SHARED_PHANTOM_NAME,magnetization_history='one_continuous_execution'))


def test_options_roundtrip():
    o=preview.LocalizerWaterPreviewOptions(threads=1)
    assert preview.parse_preview_options(o.model_dump())==o
    assert TypeAdapter(preview.PreviewOptions).validate_json(o.model_dump_json())==o
    with pytest.raises(ImportRejected): preview.preview_acquire_kwargs(o)
    old=preview.KomaPreviewOptions(threads=1)
    assert preview.preview_acquire_kwargs(old)==old.model_dump()


@pytest.mark.parametrize('bad',[dict(threads=0),dict(threads=True),dict(timeout_s=0),
    dict(normal_axis='z'),dict(offset_mm=4.),dict(center_scanner_m=[0.,0.,0.]),dict(gpu=True)])
def test_invalid_options(bad):
    values=dict(sampling='localizer_water',threads=1); values.update(bad)
    with pytest.raises(ValidationError): preview.parse_preview_options(values)


@pytest.mark.parametrize('bad',[None,'missing_audit','wrong_profile','hash','metadata','duration','te',
    'coverage','grid','positioned','status','hardware'])
def test_validation_linkage(bad):
    snap=synthetic_snapshot(); v=snap['validation']; a=v['localizer_audit']
    if bad=='missing_audit': v.pop('localizer_audit')
    if bad=='wrong_profile': v['grid']['profile']='not_a_localizer'
    if bad=='hash': a['execution_sha256']='b'*64
    if bad=='metadata': v['metadata']['encoded_fov_m'][0]=.065
    if bad=='duration': v['duration_s']+=.001
    if bad=='te': v['physical_timing_s']['TE']+=.001
    if bad=='coverage': a['groups'][1]['first_readout']+=1
    if bad=='grid': v['grid']['group_count']=2
    if bad=='positioned': v['fov_position']={}
    if bad=='status': a['status']='blocked'
    if bad=='hardware': a['hardware']='passed'
    if bad is None:
        assert loc.checked_localizer_validation(v)==a
        assert loc.checked_localizer_validation(dict(grid={'profile':'ordinary'})) is None
    else:
        with pytest.raises(ImportRejected): loc.checked_localizer_validation(v)


@pytest.mark.parametrize('mode',['localizer_water','lattice','shared_water','oblique_water','wrong_execution','ordinary'])
def test_preview_admission(mode,monkeypatch):
    snap=synthetic_snapshot(); a=snap['validation']['localizer_audit']; calls=[]
    def audit(path):
        calls.append(path)
        result=deepcopy(a)
        if mode=='wrong_execution': result['groups'][0]['center_scanner_m'][0]=.001
        return result
    monkeypatch.setattr(loc,'audit_localizer_execution',audit)
    options=preview.LocalizerWaterPreviewOptions(threads=1)
    if mode=='lattice': options=preview.KomaPreviewOptions(sampling='lattice',threads=1)
    if mode=='shared_water': options=preview.SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis='z',offset_mm=0.)
    if mode=='oblique_water': options=preview.ObliqueWaterPreviewOptions(threads=1)
    if mode=='ordinary': snap['validation']=dict(grid={'profile':'ordinary'})
    if mode=='localizer_water':
        assert preview.check_preview_request(snap,'execution.seq',options)==a
        assert calls==['execution.seq']
    else:
        with pytest.raises(ImportRejected): preview.check_preview_request(snap,'execution.seq',options)
        assert calls==(['execution.seq'] if mode=='wrong_execution' else [])


@pytest.mark.parametrize('bad',[None,'sha','audit','sampling','threads','timeout','phantom','history','status','legacy','missing_request'])
def test_report_binding(bad):
    snap=synthetic_snapshot(); options=preview.LocalizerWaterPreviewOptions(threads=1)
    r=report_for(snap,options)
    if bad=='sha': r['execution_sha256']='b'*64
    if bad=='audit': r['localizer_audit']['execution_sha256']='b'*64
    if bad=='sampling': r['runtime_request']['sampling']='lattice'
    if bad=='threads': r['runtime_request']['threads']=2
    if bad=='timeout': r['runtime_request']['timeout_s']+=1
    if bad=='phantom': r['model']['phantom']='other'
    if bad=='history': r['model']['magnetization_history']='reset_per_plane'
    if bad=='status': r['status']='acquired_raw_only'
    if bad=='legacy': options=preview.KomaPreviewOptions(threads=1)
    if bad=='missing_request': options=None
    if bad is None: preview.check_queued_preview_report(options,r,snap['execution_sha256'])
    else:
        with pytest.raises(ImportRejected): preview.check_queued_preview_report(options,r,snap['execution_sha256'])


@pytest.mark.parametrize('bad',[None,'cancel_before','cancel_after','wrong_report','changed_snapshot','nonempty','worker_failure'])
def test_atomic_raw_publish(bad,tmp_path,monkeypatch):
    from services.acq import localizer as backend
    from sequence_backend import snapshot as snapshots
    snap=synthetic_snapshot(); options=preview.LocalizerWaterPreviewOptions(threads=1)
    (tmp_path/'seq').mkdir(); (tmp_path/'seq/execution.seq').write_text('fixture')
    raw=tmp_path/'rawdata'; raw.mkdir(); stop=tmp_path/'STOP'
    calls=[]; reads=[]
    def read(path):
        reads.append(path)
        r=deepcopy(snap)
        if bad=='changed_snapshot' and len(reads)>1: r['execution_sha256']='b'*64
        return r
    def acquire(execution,output,**kwargs):
        calls.append((execution,kwargs))
        assert kwargs['expected_audit']==snap['validation']['localizer_audit']
        assert kwargs['diagnostics_directory']==tmp_path
        output.mkdir(); (output/'rawdata').mkdir(); (output/'rawdata/acquisition.mrd').write_bytes(b'fixture')
        if bad=='worker_failure': raise ImportRejected('fixture worker failure')
        if bad=='cancel_after': stop.touch()
        report=report_for(snap,options)
        if bad=='wrong_report': report['localizer_audit']['groups'][0]['center_scanner_m'][0]=.001
        return report
    monkeypatch.setattr(snapshots,'read_snapshot',read)
    monkeypatch.setattr(backend,'acquire_localizer',acquire)
    if bad=='cancel_before': stop.touch()
    if bad=='nonempty': (raw/'existing').write_bytes(b'keep')
    if bad is None:
        backend.acquire_queued_localizer(tmp_path,snap,options,stop_path=stop)
        assert (raw/'acquisition.mrd').read_bytes()==b'fixture'
        assert len(calls)==1
    else:
        with pytest.raises(ImportRejected): backend.acquire_queued_localizer(tmp_path,snap,options,stop_path=stop)
        assert not (raw/'acquisition.mrd').exists()
        if bad=='nonempty': assert (raw/'existing').read_bytes()==b'keep'
        assert len(calls)==(0 if bad in ('cancel_before','nonempty') else 1)
    assert not list(tmp_path.glob('.localizer-task-*'))
    assert not (tmp_path/'execution.seq').exists()


@pytest.mark.parametrize('metadata_container', ['list', 'tuple'])
@pytest.mark.parametrize('bad',[None,'missing_marker','unknown_marker','audit_hash','metadata','missing_metadata','duration','requested','measured','unverified'])
def test_library_profile_gate(bad,metadata_container,tmp_path,monkeypatch):
    # Exercise the actual library dispatch, with only the readers mocked.
    from sequence_backend import library
    snap=synthetic_snapshot(); a=snap['validation']['localizer_audit']
    path=tmp_path/'localizer.seq'; path.write_bytes(b'fixture')
    sha=hashlib.sha256(path.read_bytes()).hexdigest(); tid='b'*64
    a['execution_sha256']=sha
    material=dict(source_sha256=tid,execution_sha256=sha,verification={'serialization':'passed'},
        requested_s=deepcopy(a['physical_timing_s']),physical_timing_s=deepcopy(a['physical_timing_s']),duration_s=a['duration_s'])
    info=dict(sha256=sha,format_timing_ok=True,definitions_as_parsed={loc.PROFILE_KEY:loc.PROFILE,'Name':'Not named Localizer'},
        reconstruction_metadata=dict(status='blocked',normalized=deepcopy(a['metadata']),errors=['single-plane grid count']))
    if bad=='missing_marker': info['definitions_as_parsed'].pop(loc.PROFILE_KEY); info['definitions_as_parsed']['Name']='Localizer'
    if bad=='unknown_marker': info['definitions_as_parsed'][loc.PROFILE_KEY]='unknown'
    if bad=='audit_hash': a['execution_sha256']='c'*64
    if bad=='metadata': info['reconstruction_metadata']['normalized']['encoded_fov_m'][0]=.065
    if bad=='duration': material['duration_s']+=.001
    if bad=='requested': material['requested_s']['TE']+=.001
    if bad=='measured': material['physical_timing_s']['TE']+=.001
    if bad=='unverified': material['verification']['serialization']='not_checked'
    # Match the real validator's asdict(CartesianMetadata) result, not only
    # the serialized audit representation used by the original mock.
    if metadata_container=='tuple':
        for name in ('recon_matrix','encoded_matrix','recon_fov_m','encoded_fov_m'):
            normalized=info['reconstruction_metadata']['normalized']
            normalized[name]=tuple(normalized[name])
    if bad=='missing_metadata': info['reconstruction_metadata']['normalized']=None
    original_metadata=deepcopy(info['reconstruction_metadata']['normalized'])
    calls=[]
    def audited(p):
        calls.append(p)
        return a
    monkeypatch.setattr(library,'inspect_file',lambda p:info)
    monkeypatch.setattr(loc,'audit_localizer_execution',audited)
    def unexpected(*args,**kwargs): pytest.fail('A grouped execution must not use a single-plane grid')
    monkeypatch.setattr(library,'audit_file',unexpected)
    if bad is None:
        checked=library.validate_execution(path,material,tid)
        assert checked['localizer_audit']==a and checked['grid']==loc.localizer_grid_report(a)
        assert calls==[path]
    else:
        match={'audit_hash':'Localizer execution SHA256 mismatch',
               'metadata':'Localizer normalized metadata mismatch',
               'missing_metadata':'Localizer normalized metadata missing or invalid',
               'duration':'Localizer execution duration mismatch'}.get(bad)
        with pytest.raises(ImportRejected,match=match): library.validate_execution(path,material,tid)
        assert calls==([] if bad in ('missing_marker','unknown_marker','unverified') else [path])
    assert info['reconstruction_metadata']['normalized']==original_metadata


@pytest.fixture(scope='module')
def registered(compiled,tmp_path_factory):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    root=tmp_path_factory.mktemp('localizer_library')
    _,_,out,_=compiled
    library=SequenceLibrary(root/'library')
    template=out/'localizer.seq'; source=template.read_bytes()
    # The library role is independent of the filename or user protocol name.
    renamed=root/'unrelated_filename.seq'; renamed.write_bytes(source)
    record=library.import_template(renamed)
    values={row['hint']:row['default_s'] for row in record['parameters']}
    values['TE']=round(values['TE']+.0002,6); values['TR']=round(values['TR']+.001,6)
    preset=library.save_protocol(record['id'],'Three plane reference',values)
    destination=root/'snapshot'; snap=prepare_snapshot(library,record['id'],preset['id'],destination)
    assert template.read_bytes()==source==renamed.read_bytes()
    return library,record,preset,destination,snap,template


def test_library_preset_snapshot(registered,tmp_path):
    from sequence_backend.snapshot import read_snapshot, copy_snapshot, FILES
    library,record,preset,destination,snap,template=registered
    assert record['default_grid']['profile']==loc.PROFILE
    assert record['default_grid']['group_count']==3
    assert library.get_protocol(record['id'],preset['id'])==preset
    audit=loc.audit_localizer_execution(destination/'execution.seq')
    assert snap['validation']['localizer_audit']==audit
    assert snap['parameters_s']==preset['parameters_s']
    assert read_snapshot(destination)==snap
    copy=tmp_path/'copy'; copy.mkdir()
    assert copy_snapshot(destination,copy)==snap
    assert {p.name for p in copy.iterdir()}==set(FILES)
    for key in ('TE','TR'):
        assert abs(audit['physical_timing_s'][key]-snap['parameters_s'][key])<=1e-6
    print('TEST LOCALIZER TEMPLATE:',template)


@pytest.mark.parametrize('bad',['missing','wrong'])
def test_unmarked_or_wrong_profile_rejected(compiled,tmp_path,bad):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.slice_position import _read_sequence
    _,_,out,_=compiled
    seq=_read_sequence(out/'localizer.seq',template=True)
    if bad=='missing': seq.definitions.pop(loc.PROFILE_KEY)
    else: seq.set_definition(loc.PROFILE_KEY,'not_supported')
    source=tmp_path/'localizer.seq'
    seq.write(str(source),create_signature=True,remove_duplicates=False)
    lib=SequenceLibrary(tmp_path/'library')
    with pytest.raises((ImportRejected,AssertionError)): lib.import_template(source)
    assert lib.list()==[]


def test_snapshot_corruption(registered,tmp_path):
    from sequence_backend.snapshot import read_snapshot,copy_snapshot
    _,_,_,destination,snap,_=registered
    copy=tmp_path/'copy'; copy.mkdir(); copy_snapshot(destination,copy)
    path=copy/'validation.json'; v=json.loads(path.read_text()); v.pop('localizer_audit')
    path.write_text(json.dumps(v))
    with pytest.raises(ImportRejected): read_snapshot(copy)
    assert read_snapshot(destination)==snap


def make_task(registered,tmp_path,monkeypatch):
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation, PatientInformation, SystemInformation
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        path=tmp_path/key; path.mkdir(); monkeypatch.setattr(mri4all_paths,key,str(path))
    _,_,_,destination,snap,_=registered
    exam=ExamInformation(id='localizer-test',scan_counter=1)
    name=task.create_task(exam.id,'localizer-test-id',1,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        snap['parameters_s'],snap['name'],SystemInformation(),exam,pulseq_snapshot=destination)
    assert name
    return name,Path(mri4all_paths.DATA_QUEUE_ACQ)/name,snap


def test_schedule_localizer(registered,tmp_path,monkeypatch):
    from common import task,queue
    from common.constants import mri4all_files
    name,folder,snap=make_task(registered,tmp_path,monkeypatch)
    for options in (preview.KomaPreviewOptions(threads=1),preview.ObliqueWaterPreviewOptions(threads=1),
            preview.SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis='z',offset_mm=0.)):
        with pytest.raises(ImportRejected): task.schedule_koma(folder,options=options)
        assert not (folder/mri4all_files.PREPARED).exists()
    options=preview.LocalizerWaterPreviewOptions(threads=1)
    task.schedule_koma(folder,options=options)
    saved=task.read_task(folder)
    assert saved.pulseq.koma_preview==options and saved.pulseq.acquisition_mode=='koma_mrpro'
    assert task.read_imported_snapshot(folder,saved)==snap
    assert (folder/mri4all_files.PREPARED).exists() and queue.get_scan_ready_for_acq()==name
    with pytest.raises(ValueError): task.schedule_koma(folder,options=options)


def test_launch_dialog():
    from PyQt5.QtWidgets import QApplication,QDialog
    from services.ui.koma_preview_dialog import KomaPreviewDialog
    app=QApplication.instance() or QApplication([])
    dialog=KomaPreviewDialog('Localizer',snapshot=synthetic_snapshot())
    try:
        assert dialog.model.count()==1 and dialog.model.currentData()=='localizer_water'
        assert not dialog.plane.isEnabled() and not dialog.offset_mm.isEnabled()
        assert not dialog.model.isEnabled()
        dialog.threads.setValue(1); dialog.run_button.click()
        assert dialog.result()==QDialog.Accepted
        assert dialog.options()==preview.LocalizerWaterPreviewOptions(threads=1)
    finally: dialog.close()


def test_library_browser_role(registered):
    from PyQt5.QtWidgets import QApplication
    from services.ui.protocolbrowser import ProtocolBrowser
    app=QApplication.instance() or QApplication([])
    library,record,preset,_,_,_=registered
    browser=ProtocolBrowser(library=library)
    try:
        assert browser.refresh(record['id'],preset['id'])
        assert 'Role: Localizer (verified three-plane profile)' in browser.details.toPlainText()
    finally: browser.close()


@pytest.mark.skipif(os.environ.get('MRI4ALL_TEST_KOMA')!='1',reason='Enable MRI4ALL_TEST_KOMA=1 for the real Localizer queue')
def test_real_localizer_queue(registered, tmp_path, monkeypatch, *, _phase4_planned_probe=None):
    import ismrmrd
    from common import task,queue
    from common.constants import mri4all_paths
    from services.acq import imported,pulseq_backend
    from services.recon.imported import process_imported_reconstruction
    name,folder,snap=make_task(registered,tmp_path,monkeypatch)
    options=preview.LocalizerWaterPreviewOptions(threads=min(4,preview.available_cpu_count()))
    source_hash=snap['execution_sha256']; calls=[]; real_run=pulseq_backend.run_koma
    def counted(source,output,expected_hash,**kwargs):
        calls.append(expected_hash)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash==expected_hash
        return real_run(source,output,expected_hash,**kwargs)
    monkeypatch.setattr(pulseq_backend,'run_koma',counted)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    task.schedule_koma(folder,options=options)
    assert queue.get_scan_ready_for_acq()==name
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    folder=Path(mri4all_paths.DATA_ACQ)/name
    assert _phase4_planned_invoke(_phase4_planned_probe, 'acq', imported.process_imported_task, folder, task.read_task(folder), lambda text: None)
    folder=Path(mri4all_paths.DATA_QUEUE_RECON)/name
    acquired=task.read_task(folder); assert acquired.pulseq.status=='acquired_pending_recon'
    raw=folder/'rawdata'; acquisition=json.loads((raw/'acquisition.json').read_text())
    assert acquisition['localizer_audit']==snap['validation']['localizer_audit']
    assert acquisition['mrd']['readouts']==48 and calls==[source_hash]
    with ismrmrd.File(str(raw/'acquisition.mrd'),'r') as f: rows=list(f['dataset'].acquisitions)
    assert queue.get_scan_ready_for_recon()==name and queue.move_task(str(folder),mri4all_paths.DATA_RECON)
    folder=Path(mri4all_paths.DATA_RECON)/name
    assert _phase4_planned_invoke(_phase4_planned_probe, 'recon', process_imported_reconstruction, folder, task.read_task(folder))
    folder=Path(mri4all_paths.DATA_COMPLETE)/name
    result=task.read_task(folder); assert result.pulseq.status=='reconstructed' and result.pulseq.koma_preview==options
    assert result.processing.recon_mode=='mrpro_pulseq_localizer'
    assert len(result.results)==3 and [r.autoload_viewer for r in result.results]==[1,2,3]
    assert [r.name for r in result.results]==['Localizer '+p for p in loc.PLANES]
    output=folder/'other/mrpro'; recon=json.loads((output/'reconstruction.json').read_text())
    assert recon['mrd_sha256']==acquisition['mrd']['sha256'] and recon['additional_phase_correction'] is False
    for i,(r,group) in enumerate(zip(result.results,recon['groups'])):
        assert (folder/r.file_path).is_file()
        subset=rows[i*16:(i+1)*16]; assert all(a.idx.slice==i for a in subset)
        k=np.stack([a.traj for a in subset]); data=np.stack([a.data[0] for a in subset]).ravel()
        expected=(fourier_matrix(k,16).conj().T@data).reshape(16,16)
        image=np.load(output/group['image_path'],allow_pickle=False)
        error=np.linalg.norm(image-expected)/np.linalg.norm(expected)
        assert error<2e-4,error
        np.testing.assert_array_equal(np.load(folder/r.file_path,allow_pickle=False),np.abs(image))
        print(r.name,'queue / direct Fourier NRMSE:',float(error))
    assert not (folder/'execution.seq').exists() and calls==[source_hash]
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    # Phase 4.3e3b: exercise the native reference on actual completed task
    # outputs, without another Koma execution or a DICOM conversion.
    from common.localizer_reference import read_completed_localizer_reference
    reference=read_completed_localizer_reference(folder,result,
        completed_root=mri4all_paths.DATA_COMPLETE,exam_id=result.exam.id)
    assert reference.scan_id==result.id and reference.execution_sha256==source_hash
    assert reference.mrd_sha256==recon['mrd_sha256'] and len(reference.planes)==3
    for item,plane,row in zip(result.results,reference.planes,recon['groups']):
        np.testing.assert_array_equal(plane.image,np.load(folder/item.file_path,allow_pickle=False))
        np.testing.assert_array_equal(plane.geometry.basis_scanner,row['logical_to_scanner'])
        g=plane.geometry
        np.testing.assert_allclose(g.image_xy_to_scanner_m([g.columns//2+.5,g.rows//2+.5]),
                                   row['position_m'],rtol=0,atol=1e-14)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    # Phase 4.3e4a: use the real completed task as an independently resolved
    # planning reference. Compare the exact reference identities, not a GUI cache.
    from common.pulseq_planning import resolve_reference, reference_binding, resolve_bound_reference
    resolved=resolve_reference(mri4all_paths.DATA_COMPLETE,result.exam.id)
    binding=reference_binding(resolved)
    assert binding==reference_binding(reference)
    assert reference_binding(resolve_bound_reference(binding,mri4all_paths.DATA_COMPLETE,
        result.exam.id))==binding
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    print('COMPLETE LOCALIZER TASK:',folder)
    print('TEST LOCALIZER TEMPLATE:',registered[-1])


# Phase 4.3e4b3c: opt-in real Localizer + two committed imaging tasks.
# The old test still runs unchanged when the optional probe is absent.
import os as _phase4_planned_os
import pytest as _phase4_planned_pytest
from pulseq_planned_e2e_support import invoke as _phase4_planned_invoke


@_phase4_planned_pytest.mark.skipif(
    _phase4_planned_os.environ.get('MRI4ALL_REAL_PLANNED_QUEUE') != '1',
    reason='Set MRI4ALL_REAL_PLANNED_QUEUE=1 for the real three-worker integration')
def test_real_planned_queue(registered, tmp_path, monkeypatch):
    from pulseq_planned_e2e_support import LocalizerProbe, capture_queue_paths, run_planned_queue
    probe = LocalizerProbe(tmp_path)
    # Let the established real Localizer test own its original setup and checks.
    # Undo its spies/doubles before the two real imaging tasks. Only the test
    # DATA_* roots are explicitly rebound by the new test support module.
    with monkeypatch.context() as bootstrap:
        bootstrap.setenv('MRI4ALL_TEST_KOMA', '1')
        try:
            test_real_localizer_queue(registered=registered, tmp_path=tmp_path, monkeypatch=bootstrap, _phase4_planned_probe=probe)
        except _phase4_planned_pytest.skip.Exception as exc:
            _phase4_planned_pytest.fail('Required real Localizer bootstrap was skipped: '+str(exc))
        paths, reference = capture_queue_paths(probe)
    run_planned_queue(probe, paths, reference, monkeypatch)
