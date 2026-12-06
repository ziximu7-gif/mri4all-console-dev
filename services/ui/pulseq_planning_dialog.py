"""Physical pose and in-plane FOV editor using the existing MRI4ALL viewers.

Phase 4.3e4c1c: reuse the same modal dialog, absolute physical geometry,
mouse adapter and unified commit. RF spectral width is editable on centred sources;
never attach legacy normalized ROIs to the acquired reference images.
"""
from __future__ import annotations

import logging

import numpy as np
from PyQt5.QtCore import Qt, QThread
from PyQt5.QtWidgets import (QDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget,
    QCheckBox, QScrollArea)

from services.ui.pulseq_planning import (PlanningSession, pose_fields, pose_from_fields,
    read_phase_fields, size_from_fields, rf_width_from_field)
from sequence_backend.inplane_scaling import GradientLimits
from services.ui.pulseq_drag_adapter import PlaneDragAdapter, VolumeDragAdapter
from services.ui.viewerwidget import ViewerWidget
from services.ui.planning3dwidget import Planning3DWidget

log = logging.getLogger(__name__)


def choose_imported_action(parent, summary):
    """Keep planning, launching simulation, and cancellation distinct."""
    box = QMessageBox(parent)
    box.setWindowTitle('Imported Pulseq draft')
    box.setTextFormat(Qt.PlainText)
    box.setText(summary)
    box.setInformativeText('Plan the FOV or explicitly run the current execution. '
                           'Planning and Apply never schedule a scan.')
    plan = box.addButton('Plan FOV...', QMessageBox.ActionRole)
    run = box.addButton('Run Koma simulation...', QMessageBox.ActionRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    clicked = box.clickedButton()
    return 'plan' if clicked is plan else 'run' if clicked is run else 'cancel'


class _PlanningJob(QThread):
    """Backend work only; widget updates happen in the GUI-thread finished slot."""
    def __init__(self, kind, operation, parent):
        super().__init__(parent)
        self.kind = kind
        self.operation = operation
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.operation()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            log.exception('Pulseq planning %s failed', self.kind)


class PlanningDialog(QDialog):
    def __init__(self, folder, *, exam_id, scan_id, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Pulseq FOV planning - simulation only')
        self.setModal(True)
        self.resize(1150, 780)
        self.folder = folder
        self.exam_id = exam_id
        self.scan_id = scan_id
        self.session = None
        self._job = None
        self._shown_fields = None
        self._shown_width_mm = None
        self._dirty = True
        self._rendered = False
        self.viewers = ()
        self.planning3d = None
        self._drag_adapters = ()
        self._dragging = False

        outer = QVBoxLayout(self)
        self.summary = QLabel('Opening the selected draft and its verified Localizer...')
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        outer.addWidget(self.summary)
        splitter = QSplitter(Qt.Horizontal)
        view_panel = QWidget()
        self.view_layout = QGridLayout(view_panel)
        self.view_layout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(view_panel)
        controls = QWidget()
        form = QFormLayout(controls)
        controls.setMinimumWidth(255)
        self.center_fields = [QLineEdit() for _ in range(3)]
        self.angle_fields = [QLineEdit() for _ in range(3)]
        self.size_fields = [QLineEdit() for _ in range(2)]
        self.width_field = QLineEdit()
        self.limit_fields = [QLineEdit() for _ in range(2)]
        self.resize_mode = QCheckBox('Resize FOV (uncheck to move/rotate)')
        for axis, field in zip('XYZ', self.center_fields):
            form.addRow('Centre ' + axis + ' (mm)', field)
        for axis, field in zip('XYZ', self.angle_fields):
            form.addRow('Euler ' + axis + ' (deg)', field)
        for name, field in zip(('Read FOV (mm)', 'Phase FOV (mm)'), self.size_fields):
            form.addRow(name, field)
        form.addRow('RF spectral width (mm)',self.width_field)
        form.addRow(self.resize_mode)
        for name, field in zip(('Offline |G| (Hz/m)', 'Offline |slew| (Hz/m/s)'), self.limit_fields):
            form.addRow(name, field)
        limits_hint = QLabel('Simulation only. Suggested budgets are 2x original vector peaks, '
                             'or the previously committed budget. Editable; NOT hardware limits. '
                             'Size Apply requires positive finite limits.')
        limits_hint.setWordWrap(True)
        form.addRow(limits_hint)
        hint = QLabel('Absolute scanner XYZ centre. Absolute MRI4ALL Euler angles '
                      '(Rz @ Ry @ Rx, existing Y-axis sign convention). '
                      'Dashed = projection; solid = intersection. Move/Rotate: square '
                      'or arrow to translate, round marker/corner to rotate. Resize: '
                      'diamond or 3D face handle changes size about the fixed centre '
                      '(0.1 mm steps). RF width requires a centred native source; '
                      'matrix and third recon extent are locked. '
                      'Preview typed fields before dragging.')
        hint.setWordWrap(True)
        hint.setTextFormat(Qt.PlainText)
        form.addRow(hint)
        self.extent = QLabel('')
        self.extent.setTextFormat(Qt.PlainText)
        self.extent.setWordWrap(True)
        form.addRow(self.extent)
        self.preview_button = QPushButton('Preview pose')
        self.reset_button = QPushButton('Reset opening pose')
        form.addRow(self.preview_button)
        form.addRow(self.reset_button)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(295)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        outer.addWidget(splitter, 1)

        self.status = QLabel('Waiting for verified planning inputs.')
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton('Cancel')
        self.apply_button = QPushButton('Apply plan')
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.apply_button)
        outer.addLayout(buttons)
        for button in (self.preview_button, self.reset_button, self.cancel_button, self.apply_button):
            button.setAutoDefault(False)
        for field in self.center_fields + self.angle_fields + self.size_fields + self.limit_fields:
            field.textChanged.connect(self._fields_changed)
        self.width_field.textChanged.connect(self._fields_changed)
        self.resize_mode.toggled.connect(self._change_resize_mode)
        self.preview_button.clicked.connect(self._preview)
        self.reset_button.clicked.connect(self._reset)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._apply)
        self._sync_controls()

    def start(self):
        if self._job is not None or self.session is not None:
            raise RuntimeError('Planning dialog has already started')
        self._start_job('open', lambda: PlanningSession.open(self.folder,
                        exam_id=self.exam_id, scan_id=self.scan_id, suggest_limits=True))

    def _sync_controls(self):
        idle = self._job is None
        editing = idle and self.session is not None and self.session.state == 'editing'
        ready = editing and len(self.viewers) == 3 and self.planning3d is not None
        controls_ready = ready and not self._dragging
        for field in self.center_fields + self.angle_fields + self.size_fields + self.limit_fields:
            field.setEnabled(bool(controls_ready))
        self.width_field.setEnabled(bool(controls_ready and self.session.can_resize_rf_width))
        self.preview_button.setEnabled(bool(controls_ready))
        self.reset_button.setEnabled(bool(controls_ready))
        valid_pose = ready and self._rendered and not self._dirty
        ready_to_commit = valid_pose and (not self.session.is_sized or self.session.offline_limits is not None)
        self.apply_button.setEnabled(bool(ready_to_commit and not self._dragging))
        self.resize_mode.setEnabled(bool(valid_pose and not self._dragging))
        self.cancel_button.setEnabled(idle)
        # The current gesture retains its pointer capture while the preview is
        # redrawn. Dirty text, invalidated sessions and workers disable handles.
        for adapter in self._drag_adapters:
            adapter.set_enabled(bool(valid_pose))

    def _start_job(self, kind, operation):
        if self._job is not None:
            raise RuntimeError('Planning worker is already running')
        self._job = _PlanningJob(kind, operation, self)
        self._job.finished.connect(self._finish_job, Qt.QueuedConnection)
        self._sync_controls()
        self._job.start()

    def _finish_job(self):
        job = self._job
        if job is None:
            return
        job.wait()  # finished signal: ensure the thread is no longer running
        self._job = None
        kind, result, error = job.kind, job.result, job.error
        job.deleteLater()
        if error is not None:
            if kind == 'open':
                self.status.setText('Cannot open this planning source: ' + error)
            elif self.session.state == 'editing':
                self.status.setText('Apply rejected: ' + error + '\nRevise the pose or cancel.')
            else:
                self.status.setText('Apply did not complete normally: ' + error
                    + '\nDraft state may have changed. Close and reopen to inspect it. '
                      'No scan was scheduled by this editor.')
            self._sync_controls()
            return
        if kind == 'commit':
            # commit_plan has returned successfully; never schedule here.
            self._sync_controls()
            self.accept()
            return
        try:
            self._load_session(result)
        except Exception as exc:
            log.exception('Unable to render the native planning reference')
            self._rendered = False
            self._dirty = True
            if self.session is not None:
                self.session.cancel()
            self.status.setText('Reference display failed: ' + str(exc) + '\nClose and reopen the editor.')
        self._sync_controls()

    def _load_session(self, session):
        # Only after all input files were independently verified by the worker.
        self.session = session
        ref = session.reference
        self.summary.setText('ScanTask: ' + self.scan_id + '\nLocalizer: ' + ref.scan_id
            + ' | scanner-space reference, simulation only')
        viewers = []
        for i, plane in enumerate(ref.planes):
            viewer = ViewerWidget()
            self.view_layout.addWidget(viewer, i // 2, i % 2)
            # No result routing in this isolated modal viewer. The reference
            # identity is the already verified session binding, not a GUI task.
            viewer.load_imported_localizer_plane(plane, ref.reference_fov_m, None)
            viewers.append(viewer)
        self.viewers = tuple(viewers)
        self.planning3d = Planning3DWidget()
        self.view_layout.addWidget(self.planning3d, 1, 1)
        self.planning3d.set_planning_context(None, ref.reference_fov_m, show_fov=False)
        self.planning3d.set_localizer_images([(p.name, p.image, p.geometry) for p in ref.planes])
        self.planning3d.view.setToolTip('Move/Rotate: arrow tips or round corners. '
            'Resize: original face handles. RF spectral width only on centred sources. '
            'Empty space: orbit; middle/Ctrl+left: pan; wheel: zoom.')
        callbacks = dict(begin=self._begin_drag, propose=self._drag_pose,
                         resize=self._drag_size, end=self._end_drag, error=self._drag_error,
                         resize_width=session.can_resize_rf_width)
        self._drag_adapters = tuple(PlaneDragAdapter(v, **callbacks) for v in self.viewers) + (
            VolumeDragAdapter(self.planning3d, **callbacks),)
        self._show_pose()
        self._sync_controls()

    def _show_pose(self):
        self._rendered = False
        self._dirty = True
        geom = self.session.geometry
        for viewer in self.viewers:
            viewer.show_imported_planning_geometry(geom)
        self.planning3d.show_imported_planning_geometry(geom)
        for adapter in self._drag_adapters:
            adapter.show_geometry(geom)
        # If any rendering call failed, Apply remains disabled. No disk write.
        values = pose_fields(self.session.plan) + (read_phase_fields(self.session.plan),)
        fields = self.center_fields + self.angle_fields + self.size_fields
        limits = self.session.offline_limits
        limit_values = ('','') if limits is None else (
            format(limits.max_grad_hz_per_m,'.17g'), format(limits.max_slew_hz_per_m_per_s,'.17g'))
        texts = [format(float(value),'.12g') for value in np.concatenate(values)] + list(limit_values)
        for field, value in zip(fields+self.limit_fields,texts):
            blocked = field.blockSignals(True)
            try:
                field.setText(value)
            finally:
                field.blockSignals(blocked)
        self._shown_fields = self._read_fields()
        sizes = np.asarray(geom.fov_local_m) * 1000.
        blocked=self.width_field.blockSignals(True)
        try:
            self.width_field.setText(format(float(sizes[2]),'.12g'))
        finally:
            self.width_field.blockSignals(blocked)
        self._shown_width_mm=float(self.width_field.text())
        width_note=('Editable' if self.session.can_resize_rf_width else 'Locked: non-centred source')
        self.width_field.setToolTip(width_note+'; zero RF carrier also checked at Apply.')
        self.extent.setText(f'Read / phase: {sizes[0]:.6g} / {sizes[1]:.6g} mm\n'
                            f'RF spectral half-power width: {sizes[2]:.6g} mm ({width_note})\n'
                            'Not a nominal or measured Bloch slice thickness.')
        self._dirty = False
        self._rendered = True
        if self.session.is_sized and self.session.offline_limits is None:
            self.status.setText('Geometry preview only. Set both offline gradient limits, then Preview before Apply.')
        else:
            self.status.setText('Geometry preview only. Apply compiles and audits the exact '
                                'Pulseq execution; unsupported dimensions/rotations may be rejected.')
        self._sync_controls()

    def _change_resize_mode(self, enabled):
        if self._dragging or self._job is not None or not self._rendered:
            return
        try:
            for adapter in self._drag_adapters:
                adapter.set_resize_mode(enabled)
        except Exception as exc:
            self.session.cancel()
            self._rendered = False
            self._dirty = True
            self.status.setText('Handle mode failed: '+str(exc)+'\nClose and reopen the editor.')
        self._sync_controls()

    def _begin_drag(self):
        if (self._dragging or self._job is not None or self.session is None
                or self.session.state != 'editing' or self._dirty or not self._rendered):
            return False
        self._dragging = True
        self._sync_controls()
        return True

    def _drag_pose(self, center_m, frame):
        if (not self._dragging or self._job is not None or self.session is None
                or self.session.state != 'editing' or self._dirty or not self._rendered):
            return
        # Backend validation is exactly the same as numeric Preview. The
        # gesture supplies only centre and a proper absolute scanner frame.
        try:
            self.session.update_pose(center_m=center_m, frame=frame)
        except Exception as exc:
            self._drag_error(str(exc))
            return
        self._render_updated_pose()

    def _drag_size(self, sizes_m):
        if (not self._dragging or self._job is not None or self.session is None
                or self.session.state != 'editing' or self._dirty or not self._rendered):
            return
        target = self.session.plan['target']
        try:
            sizes=np.asarray(sizes_m,dtype=float)
            if sizes.shape not in ((2,),(3,)):
                raise ValueError('Invalid resize gesture')
            width=None
            if sizes.shape==(3,) and sizes[2]!=self.session.geometry.fov_local_m[2]:
                width=float(sizes[2])
            self.session.update_pose(center_m=target['center_scanner_m'],
                frame=target['logical_to_scanner'], target_read_phase_m=sizes[:2],target_rf_width_m=width)
        except Exception as exc:
            self._drag_error(str(exc))
            return
        self._render_updated_pose()

    def _drag_error(self, message):
        self.status.setText('Drag rejected: ' + message +
            '\nLast valid preview retained. Move back within bounds or use numeric fields.')

    def _end_drag(self):
        self._dragging = False
        self._sync_controls()

    def _read_fields(self):
        return tuple(np.asarray([float(f.text()) for f in fields], dtype=float)
                     for fields in (self.center_fields, self.angle_fields, self.size_fields))

    def _read_limits(self):
        values = [field.text().strip() for field in self.limit_fields]
        if not any(values):
            return None
        if not all(values):
            raise ValueError('Enter both offline gradient and slew limits')
        return GradientLimits(*map(float, values))

    def _fields_changed(self, *_):
        self._dirty = True
        self.status.setText('Edited fields are not yet previewed. Preview pose before Apply.')
        self._sync_controls()

    def _preview(self):
        if self._dragging or self._job is not None or self.session is None or self._shown_fields is None:
            return
        if self.session.state != 'editing':
            return
        self._dirty = True
        self._sync_controls()
        try:
            center, angles, sizes = self._read_fields()
            shown_center, shown_angles, shown_sizes = self._shown_fields
            limits = self._read_limits()
            plan = self.session.plan
            center, frame = pose_from_fields(plan, shown_center_mm=shown_center,
                shown_angles_deg=shown_angles, center_mm=center, angles_deg=angles)
            size = size_from_fields(plan, shown_mm=shown_sizes, entered_mm=sizes)
            width=rf_width_from_field(plan,shown_mm=self._shown_width_mm,entered_mm=float(self.width_field.text()))
            self.session.update_pose(center_m=center, frame=frame, target_read_phase_m=size,target_rf_width_m=width)
            self.session.set_offline_limits(limits)
        except Exception as exc:
            self.status.setText('Pose preview rejected: ' + str(exc) + '\nCorrect the fields or reset.')
            self._dirty = True
            self._sync_controls()
            return
        self._render_updated_pose()

    def _render_updated_pose(self):
        try:
            self._show_pose()
        except Exception as exc:
            # A partly rendered new pose must not be used as an editing baseline.
            self.session.cancel()
            self._rendered = False
            self._dirty = True
            self.status.setText('Pose display failed: ' + str(exc) + '\nClose and reopen the editor.')
            self._sync_controls()

    def _reset(self):
        if self._dragging or self._job is not None or self.session is None or self.session.state != 'editing':
            return
        self._dirty = True
        self._sync_controls()
        try:
            self.session.reset()
        except Exception as exc:
            self.status.setText('Unable to restore the opening pose: ' + str(exc))
            self._dirty = True
            self._sync_controls()
            return
        self._render_updated_pose()

    def _apply(self):
        if self._dragging or not self.apply_button.isEnabled() or self._job is not None:
            return
        self.status.setText('Compiling and atomically committing this draft. '
                            'The scanner will not be scheduled.')
        self._start_job('commit', self.session.commit)

    def reject(self):
        if self._job is not None:
            return  # do not interrupt a potentially publishing transaction
        if self.session is not None:
            self.session.cancel()
        self._dragging = False
        self._sync_controls()
        super().reject()

    def closeEvent(self, event):
        if self._job is not None:
            event.ignore()
            return
        super().closeEvent(event)


def edit_imported_plan(parent, folder, *, exam_id, scan_id):
    dialog = PlanningDialog(folder, exam_id=exam_id, scan_id=scan_id, parent=parent)
    try:
        dialog.start()
        return dialog.exec_() == QDialog.Accepted
    finally:
        # Avoid accumulating hidden modal viewers and GL textures on re-edit.
        # Normal exit occurs only after the worker's finished slot ran.
        if dialog._job is not None:
            dialog._job.wait()
        dialog.deleteLater()
