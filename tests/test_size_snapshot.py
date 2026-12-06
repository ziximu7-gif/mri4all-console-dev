"""Shared snapshot entry, byte linkage and real atomic exchange; physics doubles.

The companion real test module runs the pinned Pulseq/PP compiler, actual Task
creation and scheduling. These tests never execute Koma or live services.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest
from pydantic import BaseModel, Field

from common import planned_task as commit
from sequence_backend import planned_snapshot as ps, snapshot as snapshots
from sequence_backend import size_planning as sized, inplane_scaling as scale
from sequence_backend.registry import ImportRejected

TILT=[[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tree(path):
    return {p.relative_to(path).as_posix():sha(p.read_bytes()) for p in path.rglob('*') if p.is_file()}


class Pulseq(BaseModel):
    template_id: str
    protocol_id: str
    execution_sha256: str
    status: str = 'validated_draft'
    acquisition_mode: str | None = None
    koma_preview: dict | None = None


class Exam(BaseModel):
    id: str = 'exam'


class Journal(BaseModel):
    fail_stage: str = 'none'
    failed_at: str = ''
    acquisition_start: str = ''
    reconstruction_start: str = ''


class Scan(BaseModel):
    id: str = 'imaging-draft'
    scan_number: int = 3
    exam: Exam = Field(default_factory=Exam)
    sequence: str = 'imported_pulseq'
    pulseq: Pulseq
    parameters: dict
    other: dict = Field(default_factory=lambda:{'unrelated':{'value':7}})
    journal: Journal = Field(default_factory=Journal)
    results: list = Field(default_factory=list)


@pytest.fixture
def draft(tmp_path,monkeypatch):
    from common import task,constants,koma_preview, pulseq_planning as planning
    from sequence_backend import planned_execution as compiler,library
    from sequence_backend.fov_position import OBLIQUE_STATUS
    queue=tmp_path/'queue'; queue.mkdir(); complete=tmp_path/'complete'; complete.mkdir()
    folder=queue/'exam#scan_3'; seq=folder/'seq'; seq.mkdir(parents=True)
    for name in commit.EMPTY_DIRS: (folder/name).mkdir()
    (seq/'template.seq').write_bytes(b'original-template\n'); (seq/'execution.seq').write_bytes(b'original-execution\n')
    tid,eid=(ps._digest(seq/n) for n in ('template.seq','execution.seq'))
    params={'TE':.006,'TR':.04}; pid='b'*32
    meta=dict(recon_matrix=[12,10,1],encoded_matrix=[24,10,1],recon_fov_m=[.06,.04,.008],encoded_fov_m=[.12,.04,.008])
    protocol=dict(schema_version=1,id=pid,name='Imaging',template_id=tid,parameters_s=params)
    material=dict(source_sha256=tid,execution_sha256=eid,requested_s=params,physical_timing_s=params,duration_s=1.,verification={'serialization':'passed'})
    validation=dict(schema_version=1,template_id=tid,execution_sha256=eid,parameters_s=params,physical_timing_s=params,
        duration_s=1.,metadata=meta,grid={'source_sha256':eid,'status':'passed_grid_only'},
        status='validated_for_editing',verification={'hardware':'not_checked'})
    for name,obj in (('protocol.json',protocol),('materialization.json',material),('validation.json',validation)): ps._write(seq/name,obj)
    original=snapshots.read_snapshot(seq)
    scan=Scan(pulseq=Pulseq(template_id=tid,protocol_id=pid,execution_sha256=eid),parameters=params)
    ps._write(folder/'scan.json',scan.model_dump())
    source=dict(scan_id=scan.id,exam_id='exam',template_id=tid,protocol_id=pid,execution_sha256=eid,
        parameters_s=params,**meta,source_center_scanner_m=[0.,0.,0.],source_logical_to_scanner=np.eye(3).tolist(),
        rf_half_power_width_m=.0078,thickness_scope=ps.THICKNESS_SCOPE,
        capabilities=dict(translate=True,request_rotation=True,resize=False,change_thickness=False),hardware='not_checked')
    binding=dict(exam_id='exam',scan_id='localizer',execution_sha256='1'*64,mrd_sha256='2'*64,
        image_sha256=['3'*64,'4'*64,'5'*64],geometry_sha256='6'*64,reference_fov_m=.08)
    reference=NS(binding=binding)
    plan=dict(schema_version=2,profile=sized.PROFILE,source=deepcopy(source),reference=deepcopy(binding),
              target=dict(center_scanner_m=[.003,-.002,.005],logical_to_scanner=deepcopy(TILT),read_phase_fov_m=[.075,.035]))
    limits=scale.GradientLimits(1e6,1e10)
    state=dict(bad=None,checks=None,compiles=0,admission=0)
    paths=NS(DATA_QUEUE_ACQ=str(queue),DATA_COMPLETE=str(complete)); files=NS(LOCK='LOCK',STOP='STOP',EDITING='EDITING',PREPARED='PREPARED')
    defs=NS(SEP='#',IMPORTED_PULSEQ='imported_pulseq')
    for module in (task,constants):
        for k,v in [('mri4all_paths',paths),('mri4all_files',files),('mri4all_defs',defs)]: monkeypatch.setattr(module,k,v,raising=False)
    def reader(path): return Scan.model_validate(ps._json(Path(path)/'scan.json'))
    def snapshot_reader(path,scan):
        result=snapshots.read_snapshot(Path(path)/'seq')
        assert all(result[k]==getattr(scan.pulseq,k) for k in ('template_id','protocol_id','execution_sha256'))
        assert result['parameters_s']==scan.parameters
        return result
    monkeypatch.setattr(task,'read_task',reader)
    monkeypatch.setattr(task,'read_imported_snapshot',snapshot_reader)
    monkeypatch.setattr(compiler,'read_planning_source',lambda *a,**kw:deepcopy(source))
    def resolve(b,*args):
        if state['bad']=='reference' or b!=binding: raise ImportRejected('reference changed')
        return reference
    monkeypatch.setattr(planning,'resolve_bound_reference',resolve)
    monkeypatch.setattr(planning,'resolve_reference',lambda *a,**kw:reference)
    monkeypatch.setattr(planning,'reference_binding',lambda r:deepcopy(r.binding))
    # Only physics source/target resolution is doubled. The revision, draft
    # reader, snapshot readers, byte copies, receipt and exchange are real.
    def target_guard(s,b,center,frame):
        return dict(center_scanner_m=np.asarray(center,dtype=float).tolist(),logical_to_scanner=sized._rotation(frame).tolist())
    monkeypatch.setattr(planning,'_target',target_guard)
    def compile_preview(folder_arg,p,*,exam_id,expected_revision,limits):
        state['compiles']+=1
        if state['bad']=='compiler': raise ImportRejected('compiler failure')
        if state['bad']=='reference': raise ImportRejected('reference changed')
        scan2,active=compiler._read_draft(folder_arg,queue_root=queue,exam_id=exam_id)
        origin_path,origin=compiler._original_snapshot(folder_arg,active)
        assert origin==original and ps._digest(origin_path/'template.seq')==tid
        p=dict(deepcopy(p),target=sized.validate_size_plan(p,source,reference))
        if state['bad']=='wrong_target': p['target']['center_scanner_m'][0]=.004
        spec=sized.plan_dimensions(p)
        fov=dict(recon=list(spec.target_recon_fov_m),encoded=list(spec.target_encoded_fov_m))
        src_fov=dict(recon=list(spec.source_recon_fov_m),encoded=list(spec.source_encoded_fov_m))
        native=json.dumps(dict(fov,normal_scale=spec.logical_scale[2]),sort_keys=True).encode(); final=json.dumps(p['target'],sort_keys=True).encode()
        st=b'scaled-template:'+native; se=b'scaled-execution:'+native; ft=b'posed-template:'+final; fe=b'posed-execution:'+final
        stid,seid,ftid,feid=map(sha,(st,se,ft,fe))
        peaks={'max_grad_hz_per_m':1234.,'max_slew_hz_per_m_per_s':5678.}
        comparison={'samples':120,'max_error_scanner_cycles_per_m':[0.,0.,0.],'max_error_normalized':[0.,0.,0.]}
        middle=dict(schema_version=1,status='compiled_inplane_preview_only',source_template_sha256=tid,source_execution_sha256=eid,
            derived_template_sha256=stid,execution_sha256=seid,source_fov_m=src_fov,target_fov_m=fov,
            logical_gradient_scale=list(spec.logical_scale),scanner_gradient_scale=list(spec.scanner_scale),
            logical_to_scanner=[list(r) for r in spec.frame],physical_timing_s=params,duration_s=1.,
            rf_half_power_width_m=.0078,thickness_scope=ps.THICKNESS_SCOPE,source_gradient_peaks=peaks,target_gradient_peaks=peaks,
            offline_limits=vars(limits).copy(),trajectory_comparison=comparison,acquisition='not_authorized',hardware='not_checked')
        width=source['rf_half_power_width_m']
        if spec.target_rf_width_m is not None:
            width=spec.target_rf_width_m
            middle.update(status='compiled_selective_geometry_preview_only',source_rf_width_m=spec.source_rf_width_m,
                          target_rf_width_m=width,rf_half_power_width_m=width)
        changed=not np.allclose(p['target']['logical_to_scanner'],spec.frame,rtol=0,atol=1e-10)
        pos=dict(execution_sha256=feid,status=OBLIQUE_STATUS if changed else 'passed_orthogonal_rf_adc_fov',
            hardware='not_checked',center_scanner_m=p['target']['center_scanner_m'],logical_to_scanner=p['target']['logical_to_scanner'])
        checks=dict(metadata=dict(meta,recon_fov_m=fov['recon'],encoded_fov_m=fov['encoded']),
            grid=dict(source_sha256=feid,status='passed_grid_only'),fov_position=pos)
        state['checks']=deepcopy(checks)
        mat=dict(material,source_sha256=ftid,execution_sha256=feid)
        pose=dict(schema_version=1,operation='rigid_fov_rotation_offline_v1' if changed else 'orthogonal_rf_adc_fov_position_v1',
            source_template_sha256=stid,derived_template_sha256=ftid,hardware='not_checked',fov_position=dict(pos,execution_sha256='f'*64))
        report=dict(schema_version=2,status=sized.PREVIEW_STATUS,plan=p,source_template_sha256=tid,source_execution_sha256=eid,
            scaled_template_sha256=stid,scaled_execution_sha256=seid,derived_template_sha256=ftid,execution_sha256=feid,
            target_fov_m=fov,physical_timing_s=params,duration_s=1.,validation=checks,final_rf_half_power_width_m=width,
            thickness_scope=ps.THICKNESS_SCOPE,offline_limits=vars(limits).copy(),final_gradient_peaks=peaks,
            trajectory_comparison=dict(comparison,max_error_logical_cycles_per_m=[0.,0.,0.]),acquisition='not_authorized',hardware='not_checked')
        if state['bad']=='middle': se+=b'changed'
        if state['bad']=='report': report['scaled_template_sha256']='a'*64
        if state['bad']=='wrong_limits': report['offline_limits']['max_grad_hz_per_m']*=2
        return sized.SizePosePreview(scale.ScaledPreview(st,se,middle),ft,fe,mat,pose,report)
    monkeypatch.setattr(sized,'compile_size_plan',compile_preview)
    def validate(*args):
        checks=deepcopy(state['checks'])
        if state['bad']=='validation': checks['metadata']['recon_fov_m'][0]=.001
        return checks
    monkeypatch.setattr(library,'validate_execution',validate)
    def admit(snap,path,opts):
        assert sha(Path(path).read_bytes())==snap['execution_sha256']
        state['admission']+=1
        if state['bad']=='admission': raise ImportRejected('admission failure')
    monkeypatch.setattr(koma_preview,'check_preview_request',admit)
    return NS(folder=folder,queue=queue,complete=complete,source=source,plan=plan,original=original,reader=reader,limits=limits,state=state,
              revision=lambda:commit.draft_revision(folder,exam_id='exam'),reference=reference)


def prepare(d,path):
    return ps.prepare_planned_snapshot(d.folder,d.plan,path,queue_root=d.queue,completed_root=d.complete,exam_id='exam',expected_revision=d.revision(),limits=d.limits)


def apply(d,plan=None,revision=None,limits='default'):
    return commit.commit_plan(d.folder,d.plan if plan is None else plan,exam_id='exam',
        expected_revision=d.revision() if revision is None else revision,limits=d.limits if limits=='default' else limits)


def test_prepare_copy_and_uncommitted_receipt(draft,tmp_path):
    d=draft; before=tree(d.folder); dest=tmp_path/'prepared'; result=prepare(d,dest)
    assert snapshots.read_snapshot(dest)==result and tree(d.folder)==before
    assert tree(dest/ps.SOURCE_DIRECTORY)=={n.split('/',1)[1]:v for n,v in before.items() if n.startswith('seq/')}
    assert result['validation']['planning']['profile']==ps.SIZE_PROFILE
    copied=tmp_path/'copy'; copied.mkdir(); assert snapshots.copy_snapshot(dest,copied)==result
    assert tree(copied)==tree(dest) and len(tree(dest))==11
    assert not (dest/'planning_scaled').exists()
    with pytest.raises(ValueError,match='must be committed'): commit.require_committed_plan(d.folder,d.reader(d.folder),result)


def test_atomic_commit_reopen_and_replan(draft):
    d=draft; old=tree(d.folder/'seq'); revision=d.revision(); identity=d.reader(d.folder)
    first=apply(d,revision=revision); live=d.reader(d.folder)
    assert live.id==identity.id and live.scan_number==identity.scan_number and live.exam==identity.exam and live.parameters==identity.parameters
    assert live.other['unrelated']==identity.other['unrelated']
    receipt=live.other[commit.COMMIT_KEY]; assert receipt['schema_version']==2 and receipt['profile']==commit.COMMIT_PROFILE_V2
    assert len(receipt['snapshot_files_sha256'])==11
    assert receipt['snapshot_files_sha256'][ps.DERIVATION_FILE]==first['validation']['planning']['derivation_sha256']
    assert not (d.folder/'seq'/'planning_scaled').exists()
    assert commit.require_committed_plan(d.folder,live,first)['plan']==d.plan
    assert d.revision()!=revision and tree(d.folder/'seq'/ps.SOURCE_DIRECTORY)==old
    rev,opened,ref=sized.open_size_plan(d.folder,exam_id='exam')
    assert opened==d.plan and rev==d.revision() and ref is d.reference
    updated=sized.update_size_plan(opened,opened['source'],ref,target_read_phase_m=[.065,.045],center_m=[.004,-.002,.005])
    second=apply(d,updated,rev); assert first['execution_sha256']!=second['execution_sha256']
    assert tree(d.folder/'seq'/ps.SOURCE_DIRECTORY)==old
    assert not (d.folder/'seq'/ps.SOURCE_DIRECTORY/ps.SOURCE_DIRECTORY).exists()
    assert sized.open_size_plan(d.folder,exam_id='exam')[1]==updated
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()
    assert d.state['admission']==2 and len(list(d.queue.iterdir()))==1
    assert not list(d.queue.parent.glob('.planning-commit-*'))


@pytest.mark.parametrize('bad',['stale','compiler','reference','middle','report','wrong_limits','wrong_target','validation','admission','exchange','scheduled','extra','no_limits'])
def test_failed_commit_preserves_draft(draft,monkeypatch,bad):
    d=draft; rev=d.revision(); limits=d.limits
    if bad=='stale': rev='0'*64
    elif bad=='exchange':
        def fail(*a): raise OSError('injected exchange failure')
        monkeypatch.setattr(commit,'_exchange_directories',fail)
    elif bad=='scheduled': (d.folder/'PREPARED').touch()
    elif bad=='extra': (d.folder/'other'/'unknown').touch()
    elif bad=='no_limits': limits=None
    else: d.state['bad']=bad
    before=tree(d.folder)
    with pytest.raises((ValueError,OSError)): apply(d,revision=rev,limits=limits)
    assert tree(d.folder)==before and not (d.folder/'LOCK').exists()
    assert len(list(d.queue.iterdir()))==1 and not list(d.queue.parent.glob('.planning-commit-*'))


def test_rigid_editor_cannot_downgrade_committed_size(draft,tmp_path):
    from sequence_backend import planned_execution as compiler
    d=draft; apply(d); before=tree(d.folder); rev=d.revision()
    rigid=dict(deepcopy(d.plan),schema_version=1,profile='imported_selective_2d_plan_v1')
    rigid['target'].pop('read_phase_fov_m')
    with pytest.raises(ValueError,match='Size-aware'): apply(d,rigid,rev,limits=None)
    for pin in (None,'localizer'):
        with pytest.raises(ValueError,match='Size-aware'): compiler.initial_plan(d.folder,queue_root=d.queue,completed_root=d.complete,exam_id='exam',reference_scan_id=pin)
    with pytest.raises(ValueError,match='Size-aware'): ps.prepare_planned_snapshot(d.folder,rigid,tmp_path/'bad',queue_root=d.queue,completed_root=d.complete,exam_id='exam')
    assert tree(d.folder)==before and d.revision()==rev


@pytest.mark.parametrize('bad',['unexpected_intermediate','intermediate_symlink','intermediate_hash','intermediate_chain','source_bytes','nested','extra_top','proof_bytes','plan_fov','reference','metadata','matrix','width','profile','schema','status','proof_scale','proof_chain','proof_limits','proof_peaks','proof_target','proof_samples','proof_scope','proof_validation','proof_negative_error','proof_error_shape','receipt'])
def test_size_linkage_fail_closed(draft,tmp_path,bad):
    d=draft; dest=tmp_path/'prepared'; result=prepare(d,dest)
    v=ps._json(dest/'validation.json'); link=v['planning']; proof_path=dest/ps.DERIVATION_FILE; proof=ps._json(proof_path)
    changed=False
    if bad=='unexpected_intermediate': (dest/'planning_scaled').mkdir()
    elif bad=='intermediate_symlink': (dest/'planning_scaled').symlink_to(tmp_path/'missing')
    elif bad=='source_bytes': (dest/ps.SOURCE_DIRECTORY/'execution.seq').write_bytes(b'changed')
    elif bad=='nested': (dest/ps.SOURCE_DIRECTORY/'planning_scaled').mkdir()
    elif bad=='extra_top': (dest/'extra').touch()
    elif bad=='proof_bytes': proof_path.write_bytes(b'{}')
    elif bad=='plan_fov': link['plan']['target']['read_phase_fov_m'][0]=.065
    elif bad=='reference': link['plan']['reference']['exam_id']='other'
    elif bad=='metadata': v['metadata']['encoded_fov_m'][0]*=.9
    elif bad=='matrix': v['metadata']['recon_matrix'][0]+=1
    elif bad=='width': link['final_rf_half_power_width_m']*=2
    elif bad=='profile': link['profile']='unknown'
    elif bad=='schema': link['schema_version']=1
    elif bad=='status': link['status']='authorized'
    elif bad=='receipt':
        applied=apply(d); live=d.reader(d.folder); live.other[commit.COMMIT_KEY]['snapshot_files_sha256'].pop(ps.DERIVATION_FILE)
        with pytest.raises(ValueError,match='receipt mismatch'): commit.require_committed_plan(d.folder,live,applied)
        return
    else:
        changed=True
        if bad=='intermediate_hash': proof['scaling']['execution_sha256']='bad'
        elif bad=='intermediate_chain': proof['composition']['scaled_execution_sha256']='a'*64
        elif bad=='proof_scale': proof['scaling']['scanner_gradient_scale'][0]=2.
        elif bad=='proof_chain': proof['positioning']['source_template_sha256']='0'*64
        elif bad=='proof_limits': proof['composition']['offline_limits']['max_grad_hz_per_m']*=2
        elif bad=='proof_peaks': proof['composition']['final_gradient_peaks']['max_grad_hz_per_m']=1e20
        elif bad=='proof_target': proof['composition']['target_fov_m']['recon'][0]=.01
        elif bad=='proof_samples': proof['composition']['trajectory_comparison']['samples']+=1
        elif bad=='proof_scope': proof['scaling']['thickness_scope']='measured'
        elif bad=='proof_validation': proof['composition']['validation']['grid']['source_sha256']='0'*64
        elif bad=='proof_negative_error': proof['composition']['trajectory_comparison']['max_error_normalized'][0]=-1.
        elif bad=='proof_error_shape': proof['scaling']['trajectory_comparison']['max_error_normalized']=[0.]
    if changed: ps._write(proof_path,proof); link['derivation_sha256']=ps._digest(proof_path)
    ps._write(dest/'validation.json',v)
    with pytest.raises(ImportRejected): snapshots.read_snapshot(dest)


def test_ordinary_snapshot_cannot_carry_scaled_archive(draft,tmp_path):
    dest=tmp_path/'copy'; dest.mkdir(); assert snapshots.copy_snapshot(draft.folder/'seq',dest)==draft.original
    assert set(p.name for p in dest.iterdir())==set(snapshots.FILES)
    (dest/'planning_scaled').mkdir()
    with pytest.raises(ImportRejected,match='Unexpected intermediate'): snapshots.read_snapshot(dest)


def test_v1_commit_copy_and_upgrade_to_v2(draft,tmp_path,monkeypatch):
    from common import pulseq_planning as planning
    from sequence_backend import planned_execution as compiler, library
    d=draft; original=tree(d.folder/'seq'); revision=d.revision()
    rigid=dict(deepcopy(d.plan),schema_version=1,profile='imported_selective_2d_plan_v1')
    rigid['target'].pop('read_phase_fov_m'); rigid['target']['logical_to_scanner']=np.eye(3).tolist()
    source=d.source
    def compile_rigid(folder,plan,output,**kwargs):
        assert plan==rigid
        output.mkdir(); template=b'rigid-template'; execution=b'rigid-execution'; tid,eid=map(sha,(template,execution))
        (output/'template.seq').write_bytes(template); (output/'execution.seq').write_bytes(execution)
        params=source['parameters_s']; meta=deepcopy(d.original['validation']['metadata'])
        mat=dict(source_sha256=tid,execution_sha256=eid,requested_s=params,physical_timing_s=params,duration_s=1.,verification={'serialization':'passed'})
        pos=dict(execution_sha256=eid,status='passed_orthogonal_rf_adc_fov',hardware='not_checked',**plan['target'])
        checks=dict(metadata=meta,grid=dict(source_sha256=eid,status='passed_grid_only'),fov_position=pos)
        d.state['checks']=deepcopy(checks)
        pose=dict(schema_version=1,operation='orthogonal_rf_adc_fov_position_v1',source_template_sha256=source['template_id'],derived_template_sha256=tid,
                  hardware='not_checked',fov_position=dict(pos,execution_sha256='e'*64))
        report=dict(schema_version=1,status='compiled_planning_preview_only',plan=plan,derived_template_sha256=tid,execution_sha256=eid,
            validation=checks,physical_timing_s=params,final_rf_half_power_width_m=source['rf_half_power_width_m'],
            thickness_scope=source['thickness_scope'],acquisition='not_authorized',hardware='not_checked')
        for name,obj in (('materialization.json',mat),('derivation.json',pose),('planning.json',report)): ps._write(output/name,obj)
        return report
    shared_compile=compiler.compile_plan
    monkeypatch.setattr(compiler,'compile_plan',compile_rigid)
    def validate_rigid(plan,src,ref):
        assert src==source and ref is d.reference and plan==rigid
        return deepcopy(plan['target'])
    monkeypatch.setattr(planning,'validate_plan',validate_rigid,raising=False)
    with pytest.raises(ValueError,match='limits supplied'): apply(d,rigid,revision)
    v1=apply(d,rigid,revision,limits=None); scan=d.reader(d.folder)
    assert scan.other[commit.COMMIT_KEY]['schema_version']==1
    assert scan.other[commit.COMMIT_KEY]['profile']==commit.COMMIT_PROFILE
    assert len(scan.other[commit.COMMIT_KEY]['snapshot_files_sha256'])==11
    assert not (d.folder/'seq'/'planning_scaled').exists()
    copied=tmp_path/'v1copy'; copied.mkdir(); assert snapshots.copy_snapshot(d.folder/'seq',copied)==v1
    assert tree(copied)==tree(d.folder/'seq')
    monkeypatch.setattr(compiler,'compile_plan',shared_compile)
    rev,p,ref=sized.open_size_plan(d.folder,exam_id='exam')
    assert p['target']['read_phase_fov_m']==source['recon_fov_m'][:2]
    assert p['target']['center_scanner_m']==rigid['target']['center_scanner_m']
    p=sized.update_size_plan(p,source,ref,target_read_phase_m=[.075,.035])
    v2=apply(d,p,rev); assert v2['validation']['planning']['profile']==ps.SIZE_PROFILE
    assert tree(d.folder/'seq'/ps.SOURCE_DIRECTORY)==original
    assert d.reader(d.folder).other[commit.COMMIT_KEY]['schema_version']==2
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()


def test_refuses_stale_after_preparation(draft,monkeypatch):
    from common import koma_preview
    d=draft; revision=d.revision(); original=tree(d.folder/'seq')
    def changed(*args):
        live=d.reader(d.folder); live.other['external_edit']=True
        ps._write(d.folder/'scan.json',live.model_dump())
    monkeypatch.setattr(koma_preview,'check_preview_request',changed)
    with pytest.raises(ValueError,match='Stale'): apply(d,revision=revision)
    assert d.reader(d.folder).other['external_edit'] is True
    assert tree(d.folder/'seq')==original and not (d.folder/'LOCK').exists()
    assert not list(d.queue.parent.glob('.planning-commit-*'))


def test_refuses_reference_change_after_preparation(draft,monkeypatch):
    from common import koma_preview
    d=draft; before=tree(d.folder)
    def changed(*args): d.state['bad']='reference'
    monkeypatch.setattr(koma_preview,'check_preview_request',changed)
    with pytest.raises(ValueError,match='reference changed'): apply(d)
    assert tree(d.folder)==before and not (d.folder/'LOCK').exists()


def test_receipt_not_transferable_to_other_scan(draft):
    d=draft; result=apply(d); live=d.reader(d.folder); live.id='different-task'
    with pytest.raises(ValueError,match='does not belong'): commit.require_committed_plan(d.folder,live,result)


def test_shared_compiler_preview_has_no_snapshot_or_intermediate(draft,tmp_path):
    from sequence_backend import planned_execution as compiler
    d=draft; before=tree(d.folder); dest=tmp_path/'preview'; rev=d.revision()
    args=dict(queue_root=d.queue,completed_root=d.complete,exam_id='exam',expected_revision=rev,limits=d.limits)
    report=compiler.compile_plan(d.folder,d.plan,dest,**args)
    assert report==ps._json(dest/'planning.json')
    assert set(p.name for p in dest.iterdir())=={'template.seq','execution.seq','materialization.json','derivation.json','planning.json'}
    proof=ps._json(dest/'derivation.json')
    assert proof['scaling']['execution_sha256']==report['scaled_execution_sha256']
    assert proof['positioning']['source_template_sha256']==report['scaled_template_sha256']
    assert tree(d.folder)==before and d.revision()==rev
    with pytest.raises(ImportRejected): snapshots.read_snapshot(dest)


@pytest.mark.parametrize('bad',['wrong_queue','wrong_completed','missing_revision','missing_limits'])
def test_shared_compiler_rejects_bad_dispatch(draft,tmp_path,bad):
    from sequence_backend import planned_execution as compiler
    d=draft; dest=tmp_path/'preview'; before=tree(d.folder)
    args=dict(queue_root=d.queue,completed_root=d.complete,exam_id='exam',expected_revision=d.revision(),limits=d.limits)
    if bad=='wrong_queue': args['queue_root']=tmp_path/'other_queue'
    elif bad=='wrong_completed': args['completed_root']=tmp_path/'other_completed'
    elif bad=='missing_revision': args['expected_revision']=None
    else: args['limits']=None
    with pytest.raises(ValueError): compiler.compile_plan(d.folder,d.plan,dest,**args)
    assert not dest.exists() and d.state['compiles']==0 and tree(d.folder)==before


@pytest.mark.parametrize('width',[.0064,.00975])
def test_rf_width_commit_reopens_same_original_and_receipt(draft,width):
    d=draft; original=tree(d.folder/'seq')
    d.plan=sized.update_size_plan(d.plan,d.source,d.reference,target_rf_width_m=width)
    first=apply(d); scan=d.reader(d.folder)
    assert len(scan.other[commit.COMMIT_KEY]['snapshot_files_sha256'])==11
    assert first['validation']['planning']['final_rf_half_power_width_m']==width
    rev,plan,ref=sized.open_size_plan(d.folder,exam_id='exam')
    assert plan==d.plan and plan['target']['target_rf_width_m']==width
    d.plan=sized.update_size_plan(plan,d.source,ref,target_rf_width_m=width*1.1)
    second=apply(d)
    assert second['execution_sha256']!=first['execution_sha256']
    assert second['validation']['planning']['final_rf_half_power_width_m']==width*1.1
    assert tree(d.folder/'seq'/ps.SOURCE_DIRECTORY)==original
    assert not (d.folder/'PREPARED').exists() and d.revision()!=rev


@pytest.mark.parametrize('bad',['native_status','source_width','target_width','intermediate_width','final_width','target','scale','null_width'])
def test_rf_width_snapshot_rejects_mismatched_proof(draft,tmp_path,bad):
    d=draft; d.plan=sized.update_size_plan(d.plan,d.source,d.reference,target_rf_width_m=.0064)
    dest=tmp_path/'prepared';prepare(d,dest)
    v=ps._json(dest/'validation.json');link=v['planning']; proof_path=dest/ps.DERIVATION_FILE;proof=ps._json(proof_path)
    r=proof['scaling']
    if bad=='native_status':r['status']='compiled_inplane_preview_only'
    elif bad=='source_width':r['source_rf_width_m']*=1.1
    elif bad=='target_width':r['target_rf_width_m']*=1.1
    elif bad=='intermediate_width':r['rf_half_power_width_m']*=1.1
    elif bad=='final_width':link['final_rf_half_power_width_m']*=1.1;proof['composition']['final_rf_half_power_width_m']=link['final_rf_half_power_width_m']
    elif bad=='target':link['plan']['target']['target_rf_width_m']*=1.1;proof['composition']['plan']=link['plan']
    elif bad=='scale':r['logical_gradient_scale'][2]=1.
    elif bad=='null_width':link['plan']['target']['target_rf_width_m']=None;proof['composition']['plan']=link['plan']
    ps._write(proof_path,proof);link['derivation_sha256']=ps._digest(proof_path);ps._write(dest/'validation.json',v)
    with pytest.raises(ImportRejected): snapshots.read_snapshot(dest)
