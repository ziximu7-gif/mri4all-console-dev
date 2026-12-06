"""Staged snapshot provenance tests, plus real locked PyPulseq compilation."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common import pulseq_planning as planning
from sequence_backend import planned_execution as compiler, planned_snapshot as ps
from sequence_backend import library
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import FILES, read_snapshot, copy_snapshot
from test_localizer_reference import completed, read
from test_pulseq_planning import make_source, fake_source_snapshot, hashes, TILT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.fixture
def staging(completed,tmp_path,monkeypatch):
    refroot,refdir,*_=completed
    reference=read(completed)
    queue=tmp_path/'queue'; queue.mkdir(); folder=queue/'exam#scan_3'; seq=folder/'seq'; seq.mkdir(parents=True)
    (seq/'template.seq').write_bytes(b'original-template'); (seq/'execution.seq').write_bytes(b'original-execution')
    tid,eid=(digest(seq/n) for n in ('template.seq','execution.seq'))
    seed=fake_source_snapshot(); seed.update(template_id=tid,execution_sha256=eid)
    m=seed['validation']['metadata']; params=seed['parameters_s']; pid=seed['protocol_id']
    write(seq/'protocol.json',dict(schema_version=1,id=pid,name='Imaging',template_id=tid,parameters_s=params))
    write(seq/'materialization.json',dict(source_sha256=tid,execution_sha256=eid,requested_s=params,
              physical_timing_s=params,duration_s=1.,verification={'serialization':'passed'}))
    write(seq/'validation.json',dict(schema_version=1,template_id=tid,execution_sha256=eid,parameters_s=params,
              physical_timing_s=params,duration_s=1.,metadata=m,grid={'source_sha256':eid,'status':'passed_grid_only'},
              status='validated_for_editing',verification={'hardware':'not_checked'}))
    original=read_snapshot(seq); source=make_source(original)
    args=dict(queue_root=queue,completed_root=refroot,exam_id='exam')
    plan=planning.create_plan(source,reference)
    plan=planning.update_plan(plan,source,reference,center_m=[.0053,-.004,.006],frame=TILT)
    reads=[]; refs=[]; calls=[]
    state=dict(bad=None,checks=None)
    def draft_reader(*a,**kw):
        reads.append(1)
        changed=state['bad']=='changed_draft' and len(reads)>1
        return NS(id='different' if changed else source['scan_id']),deepcopy(original)
    def preview_reader(folder,plan,output,**kw):
        calls.append(1)
        if state['bad']=='compiler': raise ImportRejected('compiler failure')
        output.mkdir()
        (output/'template.seq').write_bytes(b'derived-template')
        (output/'execution.seq').write_bytes(b'planned-execution')
        new_tid,new_eid=(digest(output/n) for n in ('template.seq','execution.seq'))
        if state['bad']=='changed_source': (seq/'template.seq').write_bytes(b'changed source')
        position=dict(execution_sha256=new_eid,status=compiler.OBLIQUE_STATUS,
              **plan['target'],hardware='not_checked')
        checks=dict(metadata=deepcopy(m),grid={'source_sha256':new_eid,'status':'passed_grid_only'},
                    fov_position=position,name='Derived')
        state['checks']=deepcopy(checks)
        material=dict(source_sha256=new_tid,execution_sha256=new_eid,requested_s=params,
                physical_timing_s=params,duration_s=1.,verification={'serialization':'passed'})
        write(output/'materialization.json',material)
        write(output/'derivation.json',dict(schema_version=1,operation='rigid_fov_rotation_offline_v1',
              source_template_sha256=tid,derived_template_sha256=new_tid,hardware='not_checked',
              fov_position={**position,'execution_sha256':'d'*64}))
        report=dict(schema_version=1,status='compiled_planning_preview_only',plan=plan,
             derived_template_sha256=new_tid,execution_sha256=new_eid,validation=checks,
             physical_timing_s=params,final_rf_half_power_width_m=.0078,thickness_scope=ps.THICKNESS_SCOPE,
             acquisition='not_authorized',hardware='not_checked')
        if state['bad']=='identity': report['execution_sha256']='e'*64
        if state['bad']=='status': report['acquisition']='authorized'
        write(output/'planning.json',report)
        if state['bad']=='report_changed': report['status']='different'
        return report
    def validate(*a):
        result=deepcopy(state['checks'])
        if state['bad']=='physical': result['metadata']['recon_fov_m'][0]=.2
        return result
    def ref_reader(*a):
        refs.append(1)
        if state['bad']=='reference': raise ImportRejected('reference changed')
        return reference
    monkeypatch.setattr(compiler,'_read_draft',draft_reader)
    monkeypatch.setattr(compiler,'compile_plan',preview_reader)
    monkeypatch.setattr(library,'validate_execution',validate)
    monkeypatch.setattr(planning,'resolve_bound_reference',ref_reader)
    return NS(folder=folder,refdir=refdir,plan=plan,args=args,output=tmp_path/'prepared',
              original=original,reads=reads,refs=refs,calls=calls,state=state)


def prepare(s):
    return ps.prepare_planned_snapshot(s.folder,s.plan,s.output,**s.args)


def test_planning_file_readers_keep_seq_boundary(tmp_path,monkeypatch):
    # Use the actual registry reader, not a generic Path.read_bytes stub.
    from sequence_backend.registry import read_bytes
    seq=tmp_path/'execution.seq'; seq.write_bytes(b'fixed execution\n')
    report=tmp_path/'report.json'; raw=b'{ "value": 7 }\r\n'; report.write_bytes(raw)
    with pytest.raises(ImportRejected,match='Select an existing .seq file'):
        read_bytes(report)
    calls=[]
    def strict_reader(path):
        calls.append(Path(path))
        return read_bytes(path)
    monkeypatch.setattr(ps,'read_bytes',strict_reader)
    assert ps._digest(seq)==digest(seq)
    assert ps._digest(report)==hashlib.sha256(raw).hexdigest()
    assert ps._json(report)=={'value':7}
    assert calls==[seq]
    # Hash original bytes, not a canonicalized JSON object.
    report.write_bytes(b'{"value":7}')
    assert ps._json(report)=={'value':7}
    assert ps._digest(report)!=hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('bad',['missing','directory','symlink','oversized','unsupported','seq_as_json'])
def test_planning_file_reader_rejects_bad_inputs(tmp_path,monkeypatch,bad):
    path=tmp_path/'report.json'
    if bad=='missing':
        pass
    elif bad=='directory':
        path.mkdir()
    elif bad=='symlink':
        actual=tmp_path/'actual.json'; actual.write_bytes(b'{}'); path.symlink_to(actual)
    elif bad=='oversized':
        monkeypatch.setattr(ps,'MAX_FILE_BYTES',2)
        path.write_bytes(b'{} ')
    elif bad=='unsupported':
        path=tmp_path/'report.txt'; path.write_bytes(b'{}')
    elif bad=='seq_as_json':
        path=tmp_path/'report.seq'; path.write_bytes(b'{}')
    if bad!='seq_as_json':
        with pytest.raises(ImportRejected): ps._digest(path)
    with pytest.raises(ImportRejected): ps._json(path)


def test_planning_json_size_boundary(tmp_path,monkeypatch):
    report=tmp_path/'report.json'; report.write_bytes(b'{}')
    monkeypatch.setattr(ps,'MAX_FILE_BYTES',2)
    assert ps._digest(report)==digest(report)
    assert ps._json(report)=={}


def test_prepare_and_copy(staging,tmp_path):
    s=staging; before=hashes(s.folder); ref=hashes(s.refdir)
    result=prepare(s); link=result['validation']['planning']
    assert link['status']==ps.STATUS and link['plan']==s.plan
    assert result['template_id']!=s.original['template_id']
    assert result['execution_sha256']!=s.original['execution_sha256']
    assert result['protocol_id']==s.original['protocol_id'] and result['parameters_s']==s.original['parameters_s']
    assert set(p.name for p in s.output.iterdir())==set(FILES)|{ps.SOURCE_DIRECTORY,ps.DERIVATION_FILE}
    assert read_snapshot(s.output/ps.SOURCE_DIRECTORY)==s.original
    assert result==read_snapshot(s.output)
    dst=tmp_path/'copy'; dst.mkdir(); assert copy_snapshot(s.output,dst)==result
    assert hashes(dst)==hashes(s.output)
    assert hashes(s.folder)==before and hashes(s.refdir)==ref
    assert len(s.calls)==1 and len(s.reads)==2 and len(s.refs)==1
    with pytest.raises(ImportRejected): prepare(s)


@pytest.mark.parametrize('bad',['compiler','changed_draft','changed_source','identity','status','report_changed','physical','reference'])
def test_failed_prepare_no_publication(staging,bad):
    s=staging; s.state['bad']=bad
    with pytest.raises(ImportRejected): prepare(s)
    assert not s.output.exists()


@pytest.mark.parametrize('bad',['source_template','source_execution','source_protocol','source_validation',
    'source_materialization','archive_extra','archive_missing','archive_symlink','derivation','derived_template',
    'execution','planning_missing','planning_status','plan_profile','source_identity','source_protocol_id',
    'reference_hash','reference_exam','reference_scan','reference_missing','target_center','target_frame',
    'dimensions','rf_scope','rf_width','archive_hash','derivation_hash','derivation_identity','nested'])
def test_invalid_planned_snapshot(staging,bad,tmp_path):
    s=staging; prepare(s); root=s.output; archive=root/ps.SOURCE_DIRECTORY; v=read_json(root/'validation.json'); l=v['planning']
    if bad.startswith('source_') and bad in ('source_template','source_execution','source_protocol','source_validation','source_materialization'):
        name=bad.removeprefix('source_'); name+= '.seq' if name in ('template','execution') else '.json'
        (archive/name).write_bytes(b'changed')
    elif bad=='archive_extra': (archive/'extra.txt').write_text('unexpected')
    elif bad=='archive_missing': (archive/'template.seq').unlink()
    elif bad=='archive_symlink':
        p=archive/'template.seq'; other=tmp_path/'same_bytes'; other.write_bytes(p.read_bytes()); p.unlink(); p.symlink_to(other)
    elif bad=='derivation': (root/ps.DERIVATION_FILE).write_bytes(b'changed')
    elif bad=='derived_template': (root/'template.seq').write_bytes(b'changed')
    elif bad=='execution': (root/'execution.seq').write_bytes(b'changed')
    elif bad=='planning_missing': del v['planning']
    elif bad=='planning_status': l['status']='scheduled'
    elif bad=='plan_profile': l['plan']['profile']='unknown'
    elif bad=='source_identity': l['plan']['source']['execution_sha256']='0'*64
    elif bad=='source_protocol_id': l['plan']['source']['protocol_id']='0'*32
    elif bad=='reference_hash': l['plan']['reference']['mrd_sha256']='bad'
    elif bad=='reference_exam': l['plan']['reference']['exam_id']='other'
    elif bad=='reference_scan': l['plan']['reference']['scan_id']=l['plan']['source']['scan_id']
    elif bad=='reference_missing': del l['plan']['reference']['image_sha256']
    elif bad=='target_center': l['plan']['target']['center_scanner_m'][0]+=.001
    elif bad=='target_frame': l['plan']['target']['logical_to_scanner']=np.eye(3).tolist()
    elif bad=='dimensions': v['metadata']['recon_fov_m'][0]+=.001
    elif bad=='rf_scope': l['thickness_scope']='measured'
    elif bad=='rf_width': l['final_rf_half_power_width_m']=0
    elif bad=='archive_hash': l['source_files_sha256']['execution.seq']='0'*64
    elif bad=='derivation_hash': l['derivation_sha256']='0'*64
    elif bad=='derivation_identity':
        d=read_json(root/ps.DERIVATION_FILE); d['source_template_sha256']='0'*64; write(root/ps.DERIVATION_FILE,d)
        l['derivation_sha256']=digest(root/ps.DERIVATION_FILE)
    elif bad=='nested':
        av=read_json(archive/'validation.json'); av['planning']=deepcopy(l); write(archive/'validation.json',av)
        l['source_files_sha256']['validation.json']=digest(archive/'validation.json')
    write(root/'validation.json',v)
    with pytest.raises(ImportRejected): read_snapshot(root)


def test_ordinary_snapshot_copy_unchanged(staging,tmp_path):
    s=staging; dst=tmp_path/'old'; dst.mkdir()
    assert copy_snapshot(s.folder/'seq',dst)==s.original
    assert set(p.name for p in dst.iterdir())==set(FILES)


@pytest.mark.parametrize('rotated',[False,True],ids=['translation','rotation'])
def test_pulseq_real_planned_snapshot(completed,tmp_path,monkeypatch,rotated):
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation,PatientInformation,SystemInformation
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    from test_fov_position import write_spoiled_template
    refroot,refdir,refscan,*_=completed; reference=read(completed)
    queue=tmp_path/'actual_queue'; queue.mkdir(); monkeypatch.setattr(mri4all_paths,'DATA_QUEUE_ACQ',str(queue))
    monkeypatch.setattr(mri4all_paths,'DATA_COMPLETE',str(refroot))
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
    frame=np.asarray(plan['target']['logical_to_scanner']); target_frame=frame@TILT if rotated else frame
    center=target_frame@np.array([.0053,-.004,.006]); plan=planning.update_plan(plan,plan['source'],reference,center_m=center,frame=target_frame)
    output=tmp_path/'prepared'; result=ps.prepare_planned_snapshot(folder,plan,output,**args)
    assert result==read_snapshot(output)
    assert read_snapshot(output/ps.SOURCE_DIRECTORY)==snapshot
    assert result['execution_sha256']==digest(output/'execution.seq')
    assert result['template_id']==digest(output/'template.seq') and result['parameters_s']==values
    position=result['validation']['fov_position']
    np.testing.assert_allclose(position['center_scanner_m'],center,atol=1e-8,rtol=0)
    np.testing.assert_allclose(position['logical_to_scanner'],target_frame,atol=1e-8,rtol=0)
    assert position['status']==(compiler.OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov')
    dst=tmp_path/'copy'; dst.mkdir(); assert copy_snapshot(output,dst)==result
    assert hashes(dst)==hashes(output)
    assert hashes(folder)==before and hashes(refdir)==before_ref and hashes(lib.root)==before_lib
    # The existing draft is unmodified. A staged snapshot cannot enter the
    # acquisition queue even if a caller uses the generic create_task API.
    name2=task.create_task(exam.id,'planned-staging-test',4,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        result['parameters_s'],result['name'],SystemInformation(),exam,pulseq_snapshot=output)
    assert name2
    from common.koma_preview import ObliqueWaterPreviewOptions,SharedWaterPreviewOptions
    options=(ObliqueWaterPreviewOptions(threads=1) if rotated else SharedWaterPreviewOptions(
             sampling='shared_water',threads=1,normal_axis='z',offset_mm=float(center[2])*1000))
    with pytest.raises(ValueError,match='must be committed'): task.schedule_koma(queue/name2,options=options)
    assert not (queue/name2/'PREPARED').exists()
    assert not (queue/name2/'LOCK').exists()
    from common import planned_task as commit
    from common.koma_preview import default_koma_preview
    rev=commit.draft_revision(folder,exam_id='exam')
    committed=commit.commit_plan(folder,plan,exam_id='exam',expected_revision=rev)
    saved=task.read_task(folder)
    assert saved.id=='imaging-draft' and saved.scan_number==3 and saved.exam.id=='exam'
    assert task.read_imported_snapshot(folder,saved)==committed
    assert commit.require_committed_plan(folder,saved,committed)['plan']==result['validation']['planning']['plan']
    assert not (folder/'PREPARED').exists() and not (folder/'LOCK').exists()
    assert hashes(folder/'seq'/ps.SOURCE_DIRECTORY)==hashes(snapshot_dir)
    reopened=compiler.initial_plan(folder,**args)
    assert reopened==committed['validation']['planning']['plan']
    # Second commit uses the ORIGINAL template, not the last rotated output.
    moved=planning.update_plan(reopened,reopened['source'],reference,
        center_m=target_frame@np.array([.003,-.002,.005]),frame=target_frame)
    # Also exercise the actual GUI controller against the real pinned compiler.
    # No Qt/OpenGL or Julia is needed for this controller integration.
    from services.ui.pulseq_planning import PlanningSession
    session=PlanningSession.open(folder,exam_id='exam',scan_id='imaging-draft')
    assert session.plan==reopened
    session.update_pose(center_m=moved['target']['center_scanner_m'],
                        frame=moved['target']['logical_to_scanner'])
    assert session.plan==moved
    second=session.commit()
    assert session.state=='committed'
    saved=task.read_task(folder)
    assert second['execution_sha256']!=committed['execution_sha256']
    assert saved.id=='imaging-draft' and saved.parameters==values
    assert hashes(folder/'seq'/ps.SOURCE_DIRECTORY)==hashes(snapshot_dir)
    assert read_snapshot(folder/'seq')==second
    assert hashes(refdir)==before_ref and hashes(lib.root)==before_lib
    task.schedule_koma(folder)
    queued=task.read_task(folder)
    defaults=default_koma_preview()
    assert queued.pulseq.koma_preview==commit.planned_preview_options(second,
        threads=defaults.threads,timeout_s=defaults.timeout_s)
    assert (folder/'PREPARED').is_file() and not (folder/'LOCK').exists()
    assert commit.require_committed_plan(folder,queued,second) is not None
