"""VM-only actual compiler, immutable snapshot and same-task transaction tests.

Synthetic validated reference fixture; real Pulseq/PP, real Task and scheduler.
No Koma worker, patient files or live acquisition/reconstruction services.
"""
from pathlib import Path
import numpy as np
import pytest

from common import planned_task, task
from common.types import ExamInformation, PatientInformation, SystemInformation
from common.constants import mri4all_defs
from sequence_backend import planned_snapshot as ps, size_planning as sized
from sequence_backend.snapshot import read_snapshot, copy_snapshot
from test_size_planning_real import actual_draft, centred_draft, opened, TILT, protected
from test_inplane_scaling import real_source, centred_rf_source, tree_hashes
from test_localizer_reference import completed


@pytest.mark.parametrize('rotated',[False,True],ids=['translation','oblique'])
def test_real_size_commit_and_reopen(actual_draft,tmp_path,rotated):
    _commit_and_reopen(actual_draft,tmp_path,rotated)

@pytest.mark.parametrize('rotated',[False,True],ids=['wider_translation','narrower_oblique'])
def test_real_rf_width_commit_and_reopen(centred_draft,tmp_path,rotated):
    _commit_and_reopen(centred_draft,tmp_path,rotated,rf_width_factor=.8 if rotated else 1.25)

def _commit_and_reopen(d,tmp_path,rotated,rf_width_factor=None):
    folder=d['folder']; exam_id=d['exam_id']; limits=d['limits']
    rev,p,ref=opened(d); s=p['source']; frame=np.asarray(p['target']['logical_to_scanner'])
    target_frame=frame@TILT if rotated else frame
    factors=[1.25,1.125] if rotated else [.875,1.25]
    desired=np.asarray(s['recon_fov_m'])[:2]*factors
    center=target_frame@np.array([.003,-.002,.005])
    width_kwargs={} if rf_width_factor is None else dict(target_rf_width_m=s['rf_half_power_width_m']*rf_width_factor)
    plan=sized.update_size_plan(p,s,ref,target_read_phase_m=desired,center_m=center,frame=target_frame,**width_kwargs)
    before=protected(d); original=tree_hashes(folder/'seq'); old_scan=task.read_task(folder)
    staged_path=tmp_path/'staged'; staged=ps.prepare_planned_snapshot(folder,plan,staged_path,queue_root=d['queue'],completed_root=d['refroot'],exam_id=exam_id,expected_revision=rev,limits=limits)
    assert read_snapshot(staged_path)==staged and protected(d)==before
    copy=tmp_path/'copy'; copy.mkdir(); assert copy_snapshot(staged_path,copy)==staged
    assert tree_hashes(copy)==tree_hashes(staged_path)
    assert not (staged_path/'planning_scaled').exists()
    # An otherwise valid snapshot copied into a different task cannot schedule.
    exam=ExamInformation(id=exam_id,scan_counter=4)
    name=task.create_task(exam_id,'staged-size-copy',4,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
        staged['parameters_s'],staged['name'],SystemInformation(),exam,pulseq_snapshot=staged_path)
    assert name; other=d['queue']/name
    with pytest.raises(ValueError,match='must be committed'): task.schedule_koma(other)
    assert not (other/'PREPARED').exists() and not (other/'LOCK').exists()
    # Exercise the actual editor controller, including promotion from a v1
    # plan and source-derived simulation limit suggestion (same c1a budget).
    from services.ui.pulseq_planning import PlanningSession
    session=PlanningSession.open(folder,exam_id=exam_id,scan_id=old_scan.id,suggest_limits=True)
    assert not session.is_sized and session.offline_limits==limits and session.revision==rev
    session.update_pose(center_m=center,frame=target_frame,target_read_phase_m=desired,**width_kwargs)
    assert session.plan==plan and session.is_sized and protected(d)==before
    committed=session.commit(); assert session.state=='committed'
    saved=task.read_task(folder); assert saved.id==old_scan.id and saved.scan_number==old_scan.scan_number and saved.exam==old_scan.exam
    assert saved.parameters==old_scan.parameters and task.read_imported_snapshot(folder,saved)==committed
    assert committed['validation']['planning']['plan']==plan
    assert planned_task.require_committed_plan(folder,saved,committed)['profile']==ps.SIZE_PROFILE
    assert tree_hashes(folder/'seq'/ps.SOURCE_DIRECTORY)==original
    assert not (folder/'PREPARED').exists() and not (folder/'LOCK').exists()
    assert len(saved.other[planned_task.COMMIT_KEY]['snapshot_files_sha256'])==11
    rev2,reopened,ref2=opened(d); assert reopened==plan and rev2!=rev
    spec=sized.plan_dimensions(plan); sized.verify_final_metadata(s,committed['validation']['metadata'],spec)
    if width_kwargs:
        assert session.can_resize_rf_width and session.geometry.fov_local_m[2]==width_kwargs['target_rf_width_m']
        assert committed['validation']['planning']['final_rf_half_power_width_m']!=s['rf_half_power_width_m']
    # Recompile from the original, not the previously scaled or rotated output.
    second_target=np.asarray(s['recon_fov_m'])[:2]*[1.125,1.25]
    second_width={} if not width_kwargs else dict(target_rf_width_m=s['rf_half_power_width_m']*(1.25 if rotated else .8))
    moved=sized.update_size_plan(reopened,s,ref2,target_read_phase_m=second_target,
        center_m=target_frame@np.array([.004,-.001,.005]),**second_width)
    reopened_session=PlanningSession.open(folder,exam_id=exam_id,scan_id=saved.id)
    assert reopened_session.is_sized and reopened_session.plan==reopened and reopened_session.offline_limits==limits
    reopened_session.update_pose(center_m=moved['target']['center_scanner_m'],
        frame=moved['target']['logical_to_scanner'],target_read_phase_m=second_target,**second_width)
    assert reopened_session.plan==moved
    reopened_session.reset();assert reopened_session.plan==reopened
    reopened_session.update_pose(center_m=moved['target']['center_scanner_m'],
        frame=moved['target']['logical_to_scanner'],target_read_phase_m=second_target,**second_width)
    second=reopened_session.commit()
    assert second['execution_sha256']!=committed['execution_sha256'] and second['validation']['planning']['plan']==moved
    assert tree_hashes(folder/'seq'/ps.SOURCE_DIRECTORY)==original and protected(d)[1:]==before[1:]
    assert opened(d)[1]==moved
    with pytest.raises(ValueError,match='Stale'): planned_task.commit_plan(folder,moved,exam_id=exam_id,expected_revision=rev2,limits=limits)
    task.schedule_koma(folder)
    queued=task.read_task(folder)
    assert (folder/'PREPARED').is_file() and not (folder/'LOCK').exists()
    assert planned_task.require_committed_plan(folder,queued,second) is not None
    assert queued.pulseq.koma_preview==planned_task.planned_preview_options(second,threads=queued.pulseq.koma_preview.threads,timeout_s=queued.pulseq.koma_preview.timeout_s)
    print('Committed v2 FOV:',second['validation']['metadata']['recon_fov_m'],'task:',queued.id,flush=True)
