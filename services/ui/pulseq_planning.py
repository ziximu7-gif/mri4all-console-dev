"""One imported-draft planning session; no Qt, queue scheduling or physics math.

The backend owns the prescription and admission checks. GUI coordinates are
only input/display representations of the absolute scanner-space plan.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from common import planned_task, pulseq_planning as planning
from common.geometry import planning_euler_to_matrix, planning_matrix_to_euler
from sequence_backend import planned_execution as compiler
from sequence_backend.snapshot import require


def can_offer_planning(snapshot):
    """UI routing hint, NOT admission; initial_plan performs actual audits."""
    report = snapshot.get('validation', {})
    if not isinstance(report, dict) or report.get('localizer_audit'):
        return False
    if 'planning' in report:
        return True  # a committed draft must reopen its bound original
    if report.get('fov_position'):
        return False  # already positioned outside this planning workflow
    metadata = report.get('metadata', {})
    if not isinstance(metadata, dict):
        return False
    for key in ('recon_matrix', 'encoded_matrix'):
        matrix = metadata.get(key)
        if (not isinstance(matrix, (list, tuple)) or len(matrix) != 3
                or matrix[2] != 1):
            return False
    return True


def pose_fields(plan):
    """Absolute centre in mm and legacy MRI4ALL Euler angles in degrees."""
    target = plan['target']
    return (np.asarray(target['center_scanner_m'], dtype=float) * 1000.,
            np.asarray(planning_matrix_to_euler(target['logical_to_scanner']), dtype=float))


def _vector(value, name):
    a = np.asarray(value, dtype=float)
    require(a.shape == (3,) and np.all(np.isfinite(a)), 'Invalid ' + name)
    return a


def pose_from_fields(plan, *, shown_center_mm, shown_angles_deg,
                     center_mm, angles_deg):
    """Preserve every untouched physical component, even if display rounded.

    Euler conversion uses the existing MRI4ALL Rz @ Ry @ Rx convention. It is
    only used when angles have actually changed. A translation-only operation
    never reconstructs an exact signed or oblique frame from rounded angles.
    """
    old_center = _vector(shown_center_mm, 'displayed centre')
    old_angles = _vector(shown_angles_deg, 'displayed angles')
    new_center = _vector(center_mm, 'centre in mm')
    new_angles = _vector(angles_deg, 'angles in degrees')
    target = plan['target']
    center = np.array(target['center_scanner_m'], dtype=float, copy=True)
    changed = new_center != old_center
    center[changed] = new_center[changed] / 1000.
    if np.array_equal(new_angles, old_angles):
        frame = np.array(target['logical_to_scanner'], dtype=float, copy=True)
    else:
        frame = planning_euler_to_matrix(*new_angles)
    return center, frame


class PlanningSession:
    """Single-use edit token bound to the selected draft and completed reference.

    Opening and committing may be slow and are called by an application worker.
    All intermediate edits are in memory. There is no global planning state, no
    EDITING flag that would invalidate the backend's draft guard, and no queue
    scheduling from this controller. The dialog serializes all access.
    """
    def __init__(self, folder, exam_id, revision, plan, reference):
        self.folder = Path(folder).absolute()
        self.exam_id = exam_id
        self.revision = revision
        self.reference = reference
        self._source = deepcopy(plan['source'])
        self._opening = deepcopy(plan)
        self._plan = deepcopy(plan)
        self.state = 'editing'

    @classmethod
    def open(cls, folder, *, exam_id, scan_id):
        from common.constants import mri4all_paths
        folder = Path(folder).absolute()
        require(isinstance(scan_id, str) and scan_id, 'Missing selected ScanTask ID')
        revision = planned_task.draft_revision(folder, exam_id=exam_id)
        plan = compiler.initial_plan(folder, queue_root=mri4all_paths.DATA_QUEUE_ACQ,
                                    completed_root=mri4all_paths.DATA_COMPLETE,
                                    exam_id=exam_id)
        require(plan['source']['scan_id'] == scan_id and plan['source']['exam_id'] == exam_id,
                'Selected ScanTask changed before planning opened')
        reference = planning.resolve_bound_reference(plan['reference'],
                         mri4all_paths.DATA_COMPLETE, exam_id)
        planning.validate_plan(plan, plan['source'], reference)
        require(planned_task.draft_revision(folder, exam_id=exam_id) == revision,
                'Draft changed while opening planning; reopen the task')
        return cls(folder, exam_id, revision, plan, reference)

    @property
    def plan(self):
        return deepcopy(self._plan)

    @property
    def geometry(self):
        return planning.display_geometry(self._plan)

    def _require_editing(self):
        require(self.state == 'editing', 'Planning session is closed or stale; reopen the draft')

    def update_pose(self, *, center_m, frame):
        self._require_editing()
        # update_plan validates size locks, proper rotation, reference binding
        # and both source/target physical bounds. Assignment only on success.
        self._plan = planning.update_plan(self._plan, self._source, self.reference,
                                          center_m=center_m, frame=frame)
        return self.geometry

    def reset(self):
        self._require_editing()
        target = self._opening['target']
        return self.update_pose(center_m=target['center_scanner_m'],
                                frame=target['logical_to_scanner'])

    def cancel(self):
        require(self.state != 'committing', 'Cannot cancel an active planning commit')
        if self.state != 'committed':
            self.state = 'closed'

    def commit(self):
        self._require_editing()
        self.state = 'committing'
        try:
            result = planned_task.commit_plan(self.folder, deepcopy(self._plan),
                         exam_id=self.exam_id, expected_revision=self.revision)
        except Exception:
            # In particular, do NOT retry using a fresh revision. A late I/O
            # error (e.g. failure to remove LOCK after exchange) might occur
            # after publication. Only an unchanged readable revision permits
            # further editing in this session; otherwise reopen and inspect.
            self.state = 'invalidated'
            try:
                if planned_task.draft_revision(self.folder, exam_id=self.exam_id) == self.revision:
                    self.state = 'editing'
            except Exception:
                pass
            raise
        self.state = 'committed'
        return result
