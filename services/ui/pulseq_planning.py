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
from sequence_backend.snapshot import read_snapshot, require
from sequence_backend import planned_snapshot as ps, size_planning as sized
from sequence_backend.inplane_scaling import GradientLimits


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


def read_phase_fields(plan):
    """Display absolute read/phase sizes, not scanner-axis extents."""
    return np.asarray(plan['target'].get('read_phase_fov_m', plan['source']['recon_fov_m'][:2]), dtype=float)*1000.


def size_from_fields(plan, *, shown_mm, entered_mm):
    """Only explicitly changed components pass through the mm display."""
    shown, entered = np.asarray(shown_mm,dtype=float), np.asarray(entered_mm,dtype=float)
    require(shown.shape == entered.shape == (2,) and np.all(np.isfinite(entered))
            and np.all(entered > 0) and np.all(np.isfinite(shown)), 'Invalid read/phase FOV')
    current = np.array(plan['target'].get('read_phase_fov_m', plan['source']['recon_fov_m'][:2]),dtype=float)
    changed = entered != shown
    current[changed] = entered[changed]/1000.
    return current


def rf_width_from_field(plan, *, shown_mm, entered_mm):
    require(np.isfinite(entered_mm) and entered_mm>0,'Invalid RF spectral width')
    if entered_mm==shown_mm:
        return None  # preserve exact prior prescription and absent key
    return float(entered_mm)/1000.


def suggested_simulation_limits(folder):
    """Optional UI suggestion, the same 2x original vector peaks as c1a tests.

    This is an editable *offline* budget, not system or T510 specifications.
    The compiler independently checks actual source, scaled and final peaks.
    """
    from sequence_backend.inplane_scaling import gradient_peaks
    from sequence_backend.slice_position import _read_sequence
    g, s = gradient_peaks(_read_sequence(compiler._original_seqdir(folder)/'execution.seq', template=False))
    return GradientLimits(float(2*g), float(2*s))


class PlanningSession:
    """Single-use edit token bound to the selected draft and completed reference.

    Opening and committing may be slow and are called by an application worker.
    All intermediate edits are in memory. There is no global planning state, no
    EDITING flag that would invalidate the backend's draft guard, and no queue
    scheduling from this controller. The dialog serializes all access.
    """
    def __init__(self, folder, exam_id, revision, plan, reference, offline_limits=None):
        self.folder = Path(folder).absolute()
        self.exam_id = exam_id
        self.revision = revision
        self.reference = reference
        self._source = deepcopy(plan['source'])
        self._opening = deepcopy(plan)
        self._plan = deepcopy(plan)
        self.offline_limits = offline_limits
        self._opening_limits = offline_limits
        self.state = 'editing'

    @classmethod
    def open(cls, folder, *, exam_id, scan_id, suggest_limits=False):
        from common.constants import mri4all_paths
        folder = Path(folder).absolute()
        require(isinstance(scan_id, str) and scan_id, 'Missing selected ScanTask ID')
        revision = planned_task.draft_revision(folder, exam_id=exam_id)
        active = read_snapshot(folder/'seq')
        link = active['validation'].get('planning', {})
        limits = None
        if link.get('profile') == ps.SIZE_PROFILE:
            opened_revision, plan, reference = sized.open_size_plan(folder, exam_id=exam_id)
            require(opened_revision == revision, 'Draft changed while opening planning; reopen the task')
            sized.validate_size_plan(plan, plan['source'], reference)
            proof = ps._json(folder/'seq'/ps.DERIVATION_FILE)
            limits = GradientLimits(**proof['composition']['offline_limits'])
        else:
            plan = compiler.initial_plan(folder, queue_root=mri4all_paths.DATA_QUEUE_ACQ,
                                        completed_root=mri4all_paths.DATA_COMPLETE,
                                        exam_id=exam_id)
            reference = planning.resolve_bound_reference(plan['reference'],
                             mri4all_paths.DATA_COMPLETE, exam_id)
            planning.validate_plan(plan, plan['source'], reference)
            if suggest_limits:
                try:
                    limits = suggested_simulation_limits(folder)
                except (ValueError, OSError):
                    # No fallback hardware limits. A rigid plan remains usable;
                    # size Apply requires explicit finite limits in the editor.
                    limits = None
        require(plan['source']['scan_id'] == scan_id and plan['source']['exam_id'] == exam_id,
                'Selected ScanTask changed before planning opened')
        require(planned_task.draft_revision(folder, exam_id=exam_id) == revision,
                'Draft changed while opening planning; reopen the task')
        return cls(folder, exam_id, revision, plan, reference, limits)

    @property
    def plan(self):
        return deepcopy(self._plan)

    @property
    def geometry(self):
        return (sized.display_geometry(self._plan) if self.is_sized
                else planning.display_geometry(self._plan))

    @property
    def is_sized(self):
        return ps.is_size_plan(self._plan)

    @property
    def can_resize_rf_width(self):
        return sized.can_resize_rf_width(self._source)

    def set_offline_limits(self, limits):
        self._require_editing()
        require(limits is None or isinstance(limits, GradientLimits), 'Expected offline GradientLimits')
        self.offline_limits = limits

    def _require_editing(self):
        require(self.state == 'editing', 'Planning session is closed or stale; reopen the draft')

    def update_pose(self, *, center_m, frame, target_read_phase_m=None,target_rf_width_m=None):
        self._require_editing()
        if target_rf_width_m is not None:
            require(self.can_resize_rf_width,'RF width scaling requires a centred native slice')
        if self.is_sized:
            candidate = sized.update_size_plan(self._plan, self._source, self.reference,
                center_m=center_m, frame=frame, target_read_phase_m=target_read_phase_m,target_rf_width_m=target_rf_width_m)
        elif target_rf_width_m is not None or (target_read_phase_m is not None and not np.array_equal(
                target_read_phase_m, self._source['recon_fov_m'][:2])):
            candidate = sized.create_size_plan(self._plan, self._source, self.reference,
                center_m=center_m, frame=frame, target_read_phase_m=(self._source['recon_fov_m'][:2]
                if target_read_phase_m is None else target_read_phase_m),target_rf_width_m=target_rf_width_m)
        else:
            candidate = planning.update_plan(self._plan, self._source, self.reference,
                                             center_m=center_m, frame=frame)
        # Compute display geometry before assignment as well: failed validation
        # must retain the last accepted absolute prescription.
        geom = (sized.display_geometry(candidate) if ps.is_size_plan(candidate)
                else planning.display_geometry(candidate))
        self._plan = candidate
        return geom

    def reset(self):
        self._require_editing()
        self._plan = deepcopy(self._opening)
        self.offline_limits = self._opening_limits
        return self.geometry

    def cancel(self):
        require(self.state != 'committing', 'Cannot cancel an active planning commit')
        if self.state != 'committed':
            self.state = 'closed'

    def commit(self):
        self._require_editing()
        kwargs = {}
        if self.is_sized:
            require(isinstance(self.offline_limits, GradientLimits), 'Set explicit offline gradient and slew limits')
            kwargs['limits'] = self.offline_limits
        self.state = 'committing'
        try:
            result = planned_task.commit_plan(self.folder, deepcopy(self._plan),
                         exam_id=self.exam_id, expected_revision=self.revision, **kwargs)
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
