"""Pinned VM integration for the v2 size/pose preparation API.

Use a real imported library/preset/draft and real compiler/materializer. The
completed Localizer is the existing validated synthetic reference fixture;
no Koma worker, real patient data, live dispatcher or GUI is involved.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from common import planned_task, pulseq_planning as planning
from sequence_backend import planned_execution as compiler, size_planning as sized
from sequence_backend import inplane_scaling as scale
from sequence_backend.slice_position import _read_sequence
from test_inplane_scaling import real_source, centred_rf_source, tree_hashes
from test_localizer_reference import completed

TILT=np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def actual_draft(real_source,completed,tmp_path,monkeypatch):
    return _actual_draft(real_source,completed,tmp_path,monkeypatch)

@pytest.fixture
def centred_draft(centred_rf_source,completed,tmp_path,monkeypatch):
    return _actual_draft(centred_rf_source,completed,tmp_path,monkeypatch)

def _actual_draft(real_source,completed,tmp_path,monkeypatch):
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation,PatientInformation,SystemInformation
    directory,snap,lib,limits=real_source
    refroot,refdir,refscan,*_=completed
    queue=tmp_path/'size_queue'; queue.mkdir()
    monkeypatch.setattr(mri4all_paths,'DATA_QUEUE_ACQ',str(queue))
    monkeypatch.setattr(mri4all_paths,'DATA_COMPLETE',str(refroot))
    exam=ExamInformation(id='exam',scan_counter=3)
    name=task.create_task(exam.id,'imaging-draft',3,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        snap['parameters_s'],snap['name'],SystemInformation(),exam,pulseq_snapshot=directory)
    assert name; folder=queue/name
    reader=task.read_task; refscan.scan_number=1
    monkeypatch.setattr(task,'read_task',lambda p:refscan if Path(p)==refdir else reader(p))
    return dict(folder=folder,queue=queue,refroot=refroot,refdir=refdir,directory=directory,
                snapshot=snap,library=lib,limits=limits,exam_id=exam.id)


def protected(d):
    return [tree_hashes(d[k]) for k in ('folder','refdir','directory')]+[tree_hashes(d['library'].root)]


def opened(d):
    return sized.open_size_plan(d['folder'],exam_id=d['exam_id'])


def compile_checked(d,plan,revision,tmp_path):
    before=protected(d)
    result=sized.compile_size_plan(d['folder'],plan,exam_id=d['exam_id'],expected_revision=revision,limits=d['limits'])
    r=result.report; s=plan['source']; spec=sized.plan_dimensions(plan)
    assert r['status']==sized.PREVIEW_STATUS and r['acquisition']=='not_authorized' and r['hardware']=='not_checked'
    assert r['plan']==plan
    assert r['source_template_sha256']==d['snapshot']['template_id']==s['template_id']
    assert r['source_execution_sha256']==d['snapshot']['execution_sha256']==s['execution_sha256']
    assert r['scaled_template_sha256']==digest(result.scaled.template_bytes)==result.derivation['source_template_sha256']
    assert r['scaled_execution_sha256']==digest(result.scaled.execution_bytes)==result.scaled.report['execution_sha256']
    assert r['derived_template_sha256']==digest(result.template_bytes)==result.materialization['source_sha256']
    assert r['execution_sha256']==digest(result.execution_bytes)==result.materialization['execution_sha256']
    assert r['execution_sha256']!=s['execution_sha256'] and r['derived_template_sha256']!=s['template_id']
    assert result.materialization['requested_s']==s['parameters_s']
    assert r['thickness_scope']==s['thickness_scope']
    sized.verify_final_metadata(s,r['validation']['metadata'],spec)
    np.testing.assert_allclose(r['target_fov_m']['recon'],spec.target_recon_fov_m,rtol=0,atol=1e-12)
    np.testing.assert_allclose(r['target_fov_m']['encoded'],spec.target_encoded_fov_m,rtol=0,atol=1e-12)
    position=r['validation']['fov_position']
    np.testing.assert_allclose(position['center_scanner_m'],plan['target']['center_scanner_m'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(position['logical_to_scanner'],plan['target']['logical_to_scanner'],rtol=0,atol=1e-8)
    assert r['trajectory_comparison']['samples']>0
    # Independent check using actual returned execution bytes, not report
    # metadata. Express the composed transform in scanner coordinates.
    output=tmp_path/'returned_execution.seq'; output.write_bytes(result.execution_bytes)
    old=_read_sequence(d['directory']/'execution.seq',template=False)
    new=_read_sequence(output,template=False)
    a=old.calculate_kspace()[0]; b=new.calculate_kspace()[0]
    r0=np.asarray(s['source_logical_to_scanner']); r1=np.asarray(plan['target']['logical_to_scanner'])
    expected=r1@np.diag(spec.logical_scale)@r0.T@a
    err=float(np.max(np.linalg.norm(b-expected,axis=0)))
    assert err<=scale.KSPACE_REL_BOUND*float(np.max(np.linalg.norm(expected,axis=0)))+1e-8
    assert protected(d)==before
    assert planned_task.draft_revision(d['folder'],exam_id=d['exam_id'])==revision
    assert not (d['folder']/'PREPARED').exists() and not (d['folder']/'LOCK').exists()
    print('Size/pose:',r['target_fov_m'], 'position:',position['center_scanner_m'],
          'scanner k-space error:',err,'peaks:',r['final_gradient_peaks'],flush=True)
    return result


@pytest.mark.parametrize('rotated',[False,True],ids=['resize_translation','resize_oblique'])
def test_real_size_pose_compiler(actual_draft,tmp_path,rotated):
    d=actual_draft; revision,p,reference=opened(d); s=p['source']; original=deepcopy(p)
    frame=np.asarray(p['target']['logical_to_scanner']); target_frame=frame@TILT if rotated else frame
    factors=[1.25,1.125] if rotated else [.875,1.25]
    target_fov=np.asarray(s['recon_fov_m'])[:2]*factors
    center=target_frame@np.array([.003,-.002,.005])
    plan=sized.update_size_plan(p,s,reference,target_read_phase_m=target_fov,center_m=center,frame=target_frame)
    assert p==original and plan['source']==original['source'] and plan['reference']==original['reference']
    assert sized.display_geometry(plan).fov_local_m[2]==s['rf_half_power_width_m']
    assert sized.compiler_geometry(plan).fov_local_m[2]==s['recon_fov_m'][2]
    compile_checked(d,plan,revision,tmp_path)


def test_real_size_pose_reopens_rigid_archive(actual_draft,tmp_path):
    d=actual_draft; folder=d['folder']; exam_id=d['exam_id']
    args=dict(queue_root=d['queue'],completed_root=d['refroot'],exam_id=exam_id)
    rigid=compiler.initial_plan(folder,**args)
    reference=planning.resolve_bound_reference(rigid['reference'],d['refroot'],exam_id)
    frame=np.asarray(rigid['target']['logical_to_scanner'])
    moved=planning.update_plan(rigid,rigid['source'],reference,center_m=frame@np.array([.003,-.002,.005]),frame=frame)
    before=tree_hashes(folder/'seq')
    committed=planned_task.commit_plan(folder,moved,exam_id=exam_id,expected_revision=planned_task.draft_revision(folder,exam_id=exam_id))
    from sequence_backend.planned_snapshot import SOURCE_DIRECTORY
    assert tree_hashes(folder/'seq'/SOURCE_DIRECTORY)==before
    revision,p,reference=opened(d)
    assert p['source']==rigid['source'] and p['reference']==moved['reference']
    assert p['target']['center_scanner_m']==moved['target']['center_scanner_m']
    assert p['target']['logical_to_scanner']==moved['target']['logical_to_scanner']
    target=np.asarray(p['source']['recon_fov_m'])[:2]*[1.25,1.125]
    plan=sized.update_size_plan(p,p['source'],reference,target_read_phase_m=target)
    result=compile_checked(d,plan,revision,tmp_path)
    assert result.report['execution_sha256']!=committed['execution_sha256']
    assert tree_hashes(folder/'seq'/SOURCE_DIRECTORY)==before


def test_real_size_plan_fail_closed_before_publication(actual_draft):
    d=actual_draft; revision,p,reference=opened(d); s=p['source']; before=protected(d)
    frame=np.asarray(s['source_logical_to_scanner'])
    # The existing target guard receives the smaller encoded FOV, so a centre
    # outside the resized periodic field is rejected, not clamped.
    with pytest.raises(ValueError):
        sized.update_size_plan(p,s,reference,target_read_phase_m=[.0002,.0002],center_m=frame@np.array([.003,-.002,.005]),frame=frame)
    plan=sized.update_size_plan(p,s,reference,target_read_phase_m=np.asarray(s['recon_fov_m'])[:2]*[1.25,1.125])
    with pytest.raises(ValueError,match='Stale'):
        sized.compile_size_plan(d['folder'],plan,exam_id=d['exam_id'],expected_revision='0'*64,limits=d['limits'])
    with pytest.raises(ValueError,match='amplitude limit'):
        sized.compile_size_plan(d['folder'],plan,exam_id=d['exam_id'],expected_revision=revision,
            limits=scale.GradientLimits(d['limits'].max_grad_hz_per_m*.1,d['limits'].max_slew_hz_per_m_per_s))
    # Version 2 is NOT an admitted v1 snapshot. The existing commit API must
    # still refuse it, rather than silently ignoring the size prescription.
    with pytest.raises(ValueError):
        planned_task.commit_plan(d['folder'],plan,exam_id=d['exam_id'],expected_revision=revision)
    assert protected(d)==before
    assert planned_task.draft_revision(d['folder'],exam_id=d['exam_id'])==revision
    assert not (d['folder']/'PREPARED').exists() and not (d['folder']/'LOCK').exists()
