"""Planning provenance/geometry tests and real pinned Pulseq compilation.

The pure tests use synthetic reference fixtures or explicit compiler doubles;
the final two tests exercise the actual library/Task and both compilers.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common import pulseq_planning as planning
from sequence_backend import planned_execution as compiler
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import read_snapshot
from sequence_backend.fov_position import OBLIQUE_STATUS
from test_localizer_reference import completed, read


TILT = np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(folder):
    return {str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}


def fake_source_snapshot():
    return dict(template_id='a'*64,protocol_id='b'*32,execution_sha256='c'*64,
        parameters_s={'TE':.006,'TR':.04},validation=dict(metadata=dict(
            recon_matrix=[8,6,1],encoded_matrix=[16,6,1],recon_fov_m=[.06,.052,.01],
            encoded_fov_m=[.12,.052,.01])))


def fake_rf_audit(snapshot):
    return dict(execution_sha256=snapshot['execution_sha256'],status='passed_offline_rf_geometry',
        hardware='not_checked',thickness_scope='small_tip_spectral_prediction_not_bloch_or_nominal_thickness',
        small_tip_half_power_width_m=.0078)


def make_source(snapshot=None, **kw):
    snapshot=fake_source_snapshot() if snapshot is None else snapshot
    args=dict(scan_id='imaging-draft',exam_id='exam',frame=np.eye(3),center_m=[0.,0.,.004],
              rf_audit=fake_rf_audit(snapshot)); args.update(kw)
    return planning.source_description(snapshot,**args)


def install_reader(monkeypatch, tasks):
    """Use the real reference validator, with only the task reader doubled."""
    from common import task,constants
    # The production constants exist. These substitutions also permit the
    # pure tests to run against a minimal, non-Qt source copy.
    monkeypatch.setattr(constants,'mri4all_defs',NS(SEP='#',IMPORTED_PULSEQ='imported_pulseq'),raising=False)
    monkeypatch.setattr(constants,'mri4all_files',NS(LOCK='LOCK',STOP='STOP',EDITING='EDITING',PREPARED='PREPARED',TASK='scan.json'),raising=False)
    monkeypatch.setattr(task,'read_task',lambda p: tasks.get(Path(p)),raising=False)
    monkeypatch.setattr(task,'read_imported_snapshot',lambda folder,scan: read_snapshot(Path(folder)/'seq'),raising=False)


@pytest.fixture
def references(completed,monkeypatch):
    root,folder,scan,snapshot,*_=completed; scan.scan_number=1
    other=root/'exam#scan_2'; shutil.copytree(folder,other)
    new=deepcopy(scan); new.id='scan-2'; new.scan_number=2
    tasks={folder:scan,other:new}; install_reader(monkeypatch,tasks)
    return root,folder,scan,other,new,tasks


def test_select_latest_and_keep_bound_reference(references):
    root,folder,scan,other,new,_=references
    prior=planning.resolve_reference(root,'exam',scan_id=scan.id)
    current=planning.resolve_reference(root,'exam')
    assert prior.scan_id==scan.id and current.scan_id==new.id
    plan=planning.create_plan(make_source(),prior)
    assert planning.resolve_bound_reference(plan['reference'],root,'exam').scan_id==scan.id
    assert plan['target']['center_scanner_m']==[0.,0.,.004]
    assert plan['source']['recon_fov_m']==[.06,.052,.01]


def test_corrupt_latest_is_not_silently_replaced(references):
    root,folder,scan,other,new,_=references
    (other/'other/mrpro/coronal/image_magnitude.npy').write_bytes(b'changed')
    with pytest.raises(ImportRejected,match='hash mismatch'):
        planning.resolve_reference(root,'exam')
    assert planning.resolve_reference(root,'exam',scan_id=scan.id).scan_id==scan.id


@pytest.mark.parametrize('bad',['pending','raw_only','failed','other_exam','legacy','missing_end'])
def test_ineligible_latest_reference(references,bad):
    root,folder,scan,other,new,_=references
    if bad=='pending': new.pulseq.status='acquired_pending_recon'
    elif bad=='raw_only': new.pulseq.acquisition_mode='koma_raw_only'
    elif bad=='failed': new.journal.fail_stage='reconstruction'
    elif bad=='other_exam': new.exam.id='another'
    elif bad=='legacy': new.sequence='localizer'
    elif bad=='missing_end': new.journal.reconstruction_end=''
    assert planning.resolve_reference(root,'exam').scan_id==scan.id
    with pytest.raises(ImportRejected): planning.resolve_reference(root,'exam',scan_id=new.id)


@pytest.mark.parametrize('bad',['exam_id','scan_id','execution_sha256','mrd_sha256','image_sha256','geometry_sha256','reference_fov_m'])
def test_reference_binding_rejects_changes(references,bad):
    root,folder,scan,other,new,_=references
    binding=planning.reference_binding(planning.resolve_reference(root,'exam'))
    binding[bad]='changed' if bad!='reference_fov_m' else .1
    with pytest.raises(ImportRejected): planning.resolve_bound_reference(binding,root,'exam')


def test_reference_duplicate_task_id(references):
    root,folder,scan,other,new,_=references; new.id=scan.id
    with pytest.raises(ImportRejected,match='Duplicate'): planning.resolve_reference(root,'exam')


def test_geometry_separates_rf_width_and_fov(completed):
    source=make_source(); reference=read(completed)
    plan=planning.create_plan(source,reference)
    assert json.loads(json.dumps(plan,allow_nan=False))==plan
    assert source['recon_fov_m'][2]==.01 and source['rf_half_power_width_m']==.0078
    assert source['capabilities']==dict(translate=True,request_rotation=True,resize=False,change_thickness=False)
    original=deepcopy(plan); target=[.0053,-.004,.006]
    changed=planning.update_plan(plan,source,reference,center_m=target,frame=TILT)
    assert plan==original and changed['source']==original['source'] and changed['reference']==original['reference']
    np.testing.assert_array_equal(planning.compiler_geometry(changed).fov_local_m,[.06,.052,.01])
    np.testing.assert_array_equal(planning.display_geometry(changed).fov_local_m,[.06,.052,.0078])
    np.testing.assert_array_equal(planning.display_geometry(changed).center_scanner_m,target)
    np.testing.assert_array_equal(planning.display_geometry(changed).rotation_local_to_scanner,TILT)
    # A new task has its own source geometry, not the last target's FOV.
    new=make_source(scan_id='other-draft',center_m=[0.,0.,-.003])
    assert planning.create_plan(new,reference)['target']['center_scanner_m']==[0.,0.,-.003]


@pytest.mark.parametrize('bad',['grouped','positioned','3d','bad_frame','oblique_source','inplane','nonfinite','bad_width','negative_width','audit_hash','audit_status','scope','hardware'])
def test_source_rejects_unsupported_geometry(bad):
    snapshot=fake_source_snapshot(); a=fake_rf_audit(snapshot); kw=dict(rf_audit=a)
    if bad=='grouped': snapshot['validation']['localizer_audit']={'profile':'grouped'}
    elif bad=='positioned': snapshot['validation']['fov_position']={'status':'positioned'}
    elif bad=='3d': snapshot['validation']['metadata']['encoded_matrix'][2]=2
    elif bad=='bad_frame': kw['frame']=np.diag([1.,1.,-1.])
    elif bad=='oblique_source': kw['frame']=TILT
    elif bad=='inplane': kw['center_m']=[.001,0.,.004]
    elif bad=='nonfinite': snapshot['validation']['metadata']['recon_fov_m'][0]=float('nan')
    elif bad=='bad_width': a['small_tip_half_power_width_m']=float('nan')
    elif bad=='negative_width': a['small_tip_half_power_width_m']=-.001
    elif bad=='audit_hash': a['execution_sha256']='d'*64
    elif bad=='audit_status': a['status']='blocked'
    elif bad=='scope': a['thickness_scope']='nominal'
    elif bad=='hardware': a['hardware']='passed'
    with pytest.raises(ImportRejected): make_source(snapshot,**kw)


@pytest.mark.parametrize('bad',['nan','shape','reflection','shear','water','encoded','reference','inverse','self','other_exam'])
def test_target_bounds_and_rotation(completed,bad):
    source=make_source(); reference=read(completed)
    center=[.004,.003,.002]; frame=np.eye(3)
    if bad=='nan': center[0]=float('nan')
    elif bad=='shape': center=[.003,.002]
    elif bad=='reflection': frame=np.diag([1.,1.,-1.])
    elif bad=='shear': frame[0,1]=.1
    elif bad=='water': center[0]=.021
    elif bad=='encoded': source['encoded_fov_m'][0]=.006
    elif bad=='reference': reference=NS(**{**vars(reference),'reference_fov_m':.006}); center=[.004,0.,0.]
    elif bad=='inverse': frame=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]); center=[.019,0.,0.]
    elif bad=='self': source['scan_id']=reference.scan_id
    elif bad=='other_exam': source['exam_id']='different'
    with pytest.raises(ImportRejected):
        plan=planning.create_plan(source,reference)
        planning.update_plan(plan,source,reference,center_m=center,frame=frame)


@pytest.mark.parametrize('bad',['source','reference','size','version','profile','extra','missing','center','frame'])
def test_modified_plan_rejected(completed,bad):
    source=make_source(); reference=read(completed); plan=planning.create_plan(source,reference)
    if bad=='source': plan['source']['parameters_s']['TE']+=.001
    elif bad=='reference': plan['reference']['mrd_sha256']='x'*64
    elif bad=='size': plan['target']['recon_fov_m']=[.01,.01,.01]
    elif bad=='version': plan['schema_version']=2
    elif bad=='profile': plan['profile']='unrecognized'
    elif bad=='extra': plan['extra']=True
    elif bad=='missing': plan.pop('target')
    elif bad=='center': plan['target']['center_scanner_m']=[.2,0.,0.]
    elif bad=='frame': plan['target']['logical_to_scanner']=[[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.]]
    with pytest.raises(ImportRejected): planning.validate_plan(plan,source,reference)


@pytest.fixture
def fake_draft(tmp_path,monkeypatch):
    root=tmp_path/'queue'; root.mkdir(); folder=root/'exam#scan_3'; folder.mkdir()
    (folder/'seq').mkdir(); (folder/'rawdata').mkdir(); (folder/'scan.json').write_text('{}')
    scan=NS(sequence='imported_pulseq',id='imaging-draft',exam=NS(id='exam'),scan_number=3,results=[],
        pulseq=NS(status='validated_draft',acquisition_mode=None,koma_preview=None))
    install_reader(monkeypatch,{folder:scan})
    from common import task
    snapshot=fake_source_snapshot()
    monkeypatch.setattr(task,'read_imported_snapshot',lambda folder,scan:snapshot)
    return root,folder,scan,snapshot


@pytest.mark.parametrize('bad',[None,'scheduled','lock','editing','stop','rawdata','status','options','other_exam','legacy','results','number','root'])
def test_draft_admission(fake_draft,tmp_path,bad):
    root,folder,scan,snapshot=fake_draft; exam_id='exam'
    if bad in ('scheduled','lock','editing','stop'):
        (folder/{'scheduled':'PREPARED','lock':'LOCK','editing':'EDITING','stop':'STOP'}[bad]).touch()
    elif bad=='rawdata': (folder/'rawdata/data').touch()
    elif bad=='status': scan.pulseq.status='reconstructed'
    elif bad=='options': scan.pulseq.acquisition_mode='koma_mrpro'
    elif bad=='other_exam': exam_id='another'
    elif bad=='legacy': scan.sequence='gre_3D'
    elif bad=='results': scan.results=[NS()]
    elif bad=='number': scan.scan_number=9
    elif bad=='root': root=tmp_path/'complete'
    if bad is None:
        assert compiler._read_draft(folder,queue_root=root,exam_id=exam_id)==(scan,snapshot)
    else:
        with pytest.raises(ImportRejected): compiler._read_draft(folder,queue_root=root,exam_id=exam_id)


@pytest.mark.parametrize('rotated',[False,True])
@pytest.mark.parametrize('bad',[None,'compiler','wrong_metadata','wrong_identity','changed_source','changed_reference'])
def test_offline_preview_transaction(completed,tmp_path,monkeypatch,rotated,bad):
    """Explicit fake compiler only: checks orchestration and atomic output."""
    from sequence_backend import library,soft_delay
    refroot,refdir,*_=completed; reference=read(completed)
    queue=tmp_path/'queue'; queue.mkdir(); folder=queue/'exam#scan_3'; (folder/'seq').mkdir(parents=True)
    original=folder/'seq/template.seq'; original.write_bytes(b'original-template')
    source=make_source(); source['template_id']=digest(original)
    plan=planning.create_plan(source,reference)
    plan=planning.update_plan(plan,source,reference,center_m=[.0053,-.004,.006],frame=TILT if rotated else np.eye(3))
    reads=[]; refs=[]; calls=[]
    def source_reader(*args,**kwargs):
        reads.append(1)
        return {**source,'execution_sha256':'e'*64} if bad=='changed_source' and len(reads)>1 else deepcopy(source)
    def reference_reader(*args,**kwargs):
        refs.append(1)
        if bad=='changed_reference' and len(refs)>1: raise ImportRejected('reference changed')
        return reference
    def derive(kind,path,output,geometry):
        calls.append(kind); assert path==original
        np.testing.assert_array_equal(geometry.fov_local_m,source['recon_fov_m'])
        if bad=='compiler': raise ImportRejected('cannot represent rotation')
        output.mkdir(); template=output/'template.seq'; template.write_bytes(b'derived-template')
        (output/'derivation.json').write_text('{}')
        return dict(source_template_sha256=source['template_id'],derived_template_sha256=digest(template))
    def materialize(path,output,values):
        assert values==source['parameters_s']; output.mkdir()
        p=output/'execution_candidate.seq'; p.write_bytes(b'final-execution')
        report=dict(execution_sha256=digest(p),source_sha256=digest(path),requested_s=values,
                    physical_timing_s=values,duration_s=1.)
        if bad=='wrong_identity': report['execution_sha256']='f'*64
        (output/'materialization.json').write_text(json.dumps(report))
        return report
    def position(path):
        return dict(status=OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov',
            execution_sha256=digest(path),**plan['target'])
    def validation(path,*args):
        metadata={key:deepcopy(source[key]) for key in ('recon_fov_m','encoded_fov_m','recon_matrix','encoded_matrix')}
        if bad=='wrong_metadata': metadata['recon_fov_m'][0]=.2
        return dict(metadata=metadata,fov_position=position(path))
    monkeypatch.setattr(compiler,'read_planning_source',source_reader)
    monkeypatch.setattr(planning,'resolve_bound_reference',reference_reader)
    monkeypatch.setattr(compiler,'derive_fov_template',lambda *a:derive('orthogonal',*a))
    monkeypatch.setattr(compiler,'derive_oblique_template',lambda *a:derive('oblique',*a))
    monkeypatch.setattr(soft_delay,'materialize',materialize,raising=False)
    monkeypatch.setattr(library,'validate_execution',validation)
    monkeypatch.setattr(compiler,'audit_fov_execution',lambda path,snapshot:position(path))
    monkeypatch.setattr(compiler,'check_preview_request',lambda *a:fake_rf_audit(fake_source_snapshot()))
    before=hashes(folder); before_ref=hashes(refdir); output=tmp_path/'preview'
    args=dict(queue_root=queue,completed_root=refroot,exam_id='exam')
    if bad is None:
        report=compiler.compile_plan(folder,plan,output,**args)
        assert report['execution_sha256']==digest(output/'execution.seq')
        assert report['status']=='compiled_planning_preview_only' and report['acquisition']=='not_authorized'
        assert report['plan']==plan and not (output/'protocol.json').exists()
        assert json.loads((output/'planning.json').read_text())==report
        assert len(reads)==len(refs)==2
        with pytest.raises(ImportRejected): compiler.compile_plan(folder,plan,output,**args)
    else:
        with pytest.raises(ImportRejected): compiler.compile_plan(folder,plan,output,**args)
        assert not output.exists()
    assert calls==['oblique' if rotated else 'orthogonal']
    assert hashes(folder)==before and hashes(refdir)==before_ref


def test_preview_not_written_inside_tasks(tmp_path):
    q=tmp_path/'queue'; q.mkdir(); c=tmp_path/'complete'; c.mkdir()
    for path in (q/'preview',c/'preview',q,c):
        with pytest.raises(ImportRejected): compiler._check_output(path,q,c)
    link=tmp_path/'link'; link.symlink_to(c,target_is_directory=True)
    with pytest.raises(ImportRejected): compiler._check_output(link/'preview',q,c)


@pytest.mark.parametrize('rotated',[False,True],ids=['translation','rotation'])
def test_pulseq_real_planning_compile(completed,tmp_path,monkeypatch,rotated):
    """Real library, Task, both pinned Pulseq readers and existing compilers.

    Reference provenance uses the explicitly synthetic e3b fixture. The
    existing opt-in Localizer queue test separately verifies real reference data.
    """
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation,PatientInformation,SystemInformation
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    from test_fov_position import write_spoiled_template
    refroot,refdir,refscan,*_=completed; reference=read(completed)
    queue=tmp_path/'actual_queue'; queue.mkdir(); monkeypatch.setattr(mri4all_paths,'DATA_QUEUE_ACQ',str(queue))
    lib=SequenceLibrary(tmp_path/'library'); source_file=tmp_path/'axial.seq'; write_spoiled_template(source_file,'axial')
    entry=lib.import_template(source_file); values={r['hint']:r['default_s'] for r in entry['parameters']}
    values['TE']=round(values['TE']+.0001,6); values['TR']=round(values['TR']+.001,6)
    preset=lib.save_protocol(entry['id'],'Planned GRE',values)
    snapshot_dir=tmp_path/'snapshot'; snapshot=prepare_snapshot(lib,entry['id'],preset['id'],snapshot_dir)
    exam=ExamInformation(id='exam',scan_counter=3)
    name=task.create_task(exam.id,'imaging-draft',3,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        snapshot['parameters_s'],snapshot['name'],SystemInformation(),exam,pulseq_snapshot=snapshot_dir)
    assert name; folder=queue/name; before=hashes(folder); before_ref=hashes(refdir); before_lib=hashes(lib.root)
    real_read_task=task.read_task; refscan.scan_number=1
    monkeypatch.setattr(task,'read_task',lambda p:refscan if Path(p)==refdir else real_read_task(p))
    args=dict(queue_root=queue,completed_root=refroot,exam_id='exam')
    plan=compiler.initial_plan(folder,**args)
    assert plan['reference']['scan_id']==reference.scan_id and plan['source']['parameters_s']==values
    np.testing.assert_allclose(plan['target']['center_scanner_m'],[0.,0.,.004],atol=1e-6,rtol=0)
    frame=np.asarray(plan['target']['logical_to_scanner']); target_frame=frame@TILT if rotated else frame
    center=target_frame@np.array([.0053,-.004,.006]); plan=planning.update_plan(plan,plan['source'],reference,center_m=center,frame=target_frame)
    output=tmp_path/'preview'; report=compiler.compile_plan(folder,plan,output,**args)
    assert report['execution_sha256']==digest(output/'execution.seq')
    assert report['derived_template_sha256']==digest(output/'template.seq')
    record=report['validation']['fov_position']
    np.testing.assert_allclose(record['center_scanner_m'],center,atol=1e-8,rtol=0)
    np.testing.assert_allclose(record['logical_to_scanner'],target_frame,atol=1e-8,rtol=0)
    assert record['status']==(OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov')
    for hint in values: assert abs(report['physical_timing_s'][hint]-values[hint])<=1e-6
    assert hashes(folder)==before and hashes(refdir)==before_ref and hashes(lib.root)==before_lib
    assert not (output/'protocol.json').exists()
