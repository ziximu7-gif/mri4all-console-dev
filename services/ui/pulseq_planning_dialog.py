"""Numeric rigid-pose editor using the existing MRI4ALL physical viewers.

Phase 4.3e4b3b: isolated modal dialog, numeric and mouse rigid-pose edits,
physical 2D/3D previews, explicit Apply/Cancel. Native mouse handles never
attach legacy normalized ROIs or resize controls to the reference images.
"""
from __future__ import annotations

import logging

import numpy as np
from PyQt5.QtCore import Qt, QThread
from PyQt5.QtWidgets import (QDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget)

from services.ui.pulseq_planning import PlanningSession, pose_fields, pose_from_fields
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
        for axis, field in zip('XYZ', self.center_fields):
            form.addRow('Centre ' + axis + ' (mm)', field)
        for axis, field in zip('XYZ', self.angle_fields):
            form.addRow('Euler ' + axis + ' (deg)', field)
        hint = QLabel('Absolute scanner XYZ centre. Absolute MRI4ALL Euler angles '
                      '(Rz @ Ry @ Rx, existing Y-axis sign convention). '
                      'Only centre and orientation are editable. Dashed = projection; '
                      'solid = intersection. In each image drag the square to move '
                      'or the round marker to rotate about the image normal. '
                      'In 3D drag an arrow tip to translate on a scanner axis or '
                      'a round corner to rotate. Preview typed fields before dragging.')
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
        splitter.addWidget(controls)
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
        for field in self.center_fields + self.angle_fields:
            field.textChanged.connect(self._fields_changed)
        self.preview_button.clicked.connect(self._preview)
        self.reset_button.clicked.connect(self._reset)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._apply)
        self._sync_controls()

    def start(self):
        if self._job is not None or self.session is not None:
            raise RuntimeError('Planning dialog has already started')
        self._start_job('open', lambda: PlanningSession.open(self.folder,
                        exam_id=self.exam_id, scan_id=self.scan_id))

    def _sync_controls(self):
        idle = self._job is None
        editing = idle and self.session is not None and self.session.state == 'editing'
        ready = editing and len(self.viewers) == 3 and self.planning3d is not None
        controls_ready = ready and not self._dragging
        for field in self.center_fields + self.angle_fields:
            field.setEnabled(bool(controls_ready))
        self.preview_button.setEnabled(bool(controls_ready))
        self.reset_button.setEnabled(bool(controls_ready))
        valid_pose = ready and self._rendered and not self._dirty
        self.apply_button.setEnabled(bool(valid_pose and not self._dragging))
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
        self.planning3d.view.setToolTip('Drag arrow tips to translate in scanner XYZ; '
            'round corners to rotate. Empty space: orbit; middle/Ctrl+left: pan; '
            'wheel: zoom. Size and RF width are locked.')
        callbacks = dict(begin=self._begin_drag, propose=self._drag_pose,
                         end=self._end_drag, error=self._drag_error)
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
        values = pose_fields(self.session.plan)
        fields = self.center_fields + self.angle_fields
        for field, value in zip(fields, np.concatenate(values)):
            blocked = field.blockSignals(True)
            try:
                field.setText(format(float(value), '.12g'))
            finally:
                field.blockSignals(blocked)
        self._shown_fields = self._read_fields()
        sizes = np.asarray(geom.fov_local_m) * 1000.
        self.extent.setText(f'Locked read FOV: {sizes[0]:.6g} mm\n'
                            f'Locked phase FOV: {sizes[1]:.6g} mm\n'
                            f'RF spectral half-power width: {sizes[2]:.6g} mm\n'
                            'Not a nominal or measured Bloch slice thickness.')
        self._dirty = False
        self._rendered = True
        self.status.setText('Geometry preview only. Apply compiles and audits the exact '
                            'Pulseq execution; unsupported rotations may be rejected.')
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

    def _drag_error(self, message):
        self.status.setText('Drag rejected: ' + message +
            '\nLast valid preview retained. Move back within bounds or use numeric fields.')

    def _end_drag(self):
        self._dragging = False
        self._sync_controls()

    def _read_fields(self):
        return tuple(np.asarray([float(f.text()) for f in fields], dtype=float)
                     for fields in (self.center_fields, self.angle_fields))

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
            center, angles = self._read_fields()
            shown_center, shown_angles = self._shown_fields
            center, frame = pose_from_fields(self.session.plan, shown_center_mm=shown_center,
                shown_angles_deg=shown_angles, center_mm=center, angles_deg=angles)
            self.session.update_pose(center_m=center, frame=frame)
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
