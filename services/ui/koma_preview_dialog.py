"""Explicit simulation, offline compile, or site-authorized acquisition request."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QLabel,
                             QSpinBox, QVBoxLayout, QComboBox, QDoubleSpinBox, QMessageBox)

from common.koma_preview import (KomaPreviewOptions, MAX_PREVIEW_TIMEOUT_S,
                                 available_cpu_count, default_koma_preview,
                                 SharedWaterPreviewOptions, ObliqueWaterPreviewOptions, PreviewOptions,
                                 check_shared_preview_profile, SHARED_HALF_EXTENT_M,
                                 LocalizerWaterPreviewOptions)


class KomaPreviewDialog(QDialog):
    HardwareCompile = 2  # distinct from Accepted and Rejected
    HardwareRun = 3

    def __init__(self, summary: str, parent=None, *, snapshot=None):
        super().__init__(parent)
        self.setWindowTitle('Run Imported Pulseq')
        self.resize(600, 440)
        layout = QVBoxLayout(self)
        details = QLabel(summary)
        details.setTextFormat(Qt.PlainText)
        details.setWordWrap(True)
        details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(details)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        defaults = default_koma_preview()
        form = QFormLayout()
        layout.addLayout(form)
        self.model = QComboBox()
        self.model.addItem('Central brain slab (existing)', 'stratified')
        self.model.addItem('Shared 3D water (orthogonal slice)', 'shared_water')
        form.addRow('Simulation phantom', self.model)
        self.plane = QComboBox()
        self.plane.addItem('Axial (scanner Z)', 'z')
        self.plane.addItem('Coronal (scanner Y)', 'y')
        self.plane.addItem('Sagittal (scanner X)', 'x')
        form.addRow('Requested plane', self.plane)
        self.offset_mm = QDoubleSpinBox()
        self.offset_mm.setDecimals(3)
        self.offset_mm.setSingleStep(1.)
        self.offset_mm.setSuffix(' mm')
        form.addRow('Signed scanner coordinate', self.offset_mm)
        self.shared_profile_note = ''
        self.oblique_profile_note = ''
        from sequence_backend.localizer import checked_localizer_validation
        localizer = (checked_localizer_validation(snapshot['validation'])
                     if snapshot is not None else None)
        self._planned_snapshot = (snapshot if snapshot is not None and
                                  'planning' in snapshot['validation'] else None)
        if self._planned_snapshot is not None:
            from common.planned_task import planned_preview_options
            request = planned_preview_options(snapshot, threads=defaults.threads,
                                              timeout_s=defaults.timeout_s)
            self.model.clear()
            self.model.addItem('Shared 3D water (compiled FOV)', request.sampling)
            self.model.setEnabled(False)
            if isinstance(request, SharedWaterPreviewOptions):
                self.plane.setCurrentIndex(self.plane.findData(request.normal_axis))
                self._update_offset_range()
                self.offset_mm.setValue(request.offset_mm)
        elif localizer is not None:
            self.model.clear()
            self.model.addItem('Shared 3D water (three-plane Localizer)', 'localizer_water')
            self.model.setEnabled(False)
        elif snapshot is not None:
            try:
                frame = check_shared_preview_profile(snapshot)
                axis = 'xyz'[int(abs(frame[:,2]).argmax())]
                self.shared_profile_note = f'ADC grid normal: scanner {axis.upper()}. '
                self.plane.setCurrentIndex(self.plane.findData(axis))
            except (ValueError, AssertionError, KeyError) as exc:
                self.shared_profile_note = f'Shared grid not admitted: {exc}. '
                self.model.model().item(1).setEnabled(False)
            record = snapshot['validation'].get('fov_position') or {}
            if record.get('status') == 'passed_oblique_rf_adc_fov_offline':
                # Explicit compiled-only option; do not allow an axis/offset override.
                from sequence_backend.fov_position import compiled_oblique_prescription
                self.model.model().item(0).setEnabled(False)
                self.model.model().item(1).setEnabled(False)
                self.model.addItem('Shared 3D water (compiled oblique FOV)', 'oblique_water')
                self.model.setCurrentIndex(self.model.findData('oblique_water'))
                try:
                    _, normal, _ = compiled_oblique_prescription(snapshot)
                    xyz = ', '.join(f'{v*1000:+.4g}' for v in record['center_scanner_m'])
                    n = ', '.join(f'{v:+.6g}' for v in normal)
                    self.oblique_profile_note = f'Centre XYZ: ({xyz}) mm; signed normal: ({n}). '
                except (ValueError, AssertionError, KeyError, TypeError) as exc:
                    self.oblique_profile_note = f'Compiled oblique FOV not admitted: {exc}. '
                    self.model.model().item(self.model.currentIndex()).setEnabled(False)
        self.model.currentIndexChanged.connect(self._update_model)
        self.plane.currentIndexChanged.connect(self._update_offset_range)
        self._update_model()
        self.threads = QSpinBox()
        self.threads.setRange(1, available_cpu_count())
        self.threads.setValue(defaults.threads)
        form.addRow('Julia CPU threads', self.threads)
        self.timeout_s = QSpinBox()
        self.timeout_s.setRange(1, MAX_PREVIEW_TIMEOUT_S)
        self.timeout_s.setValue(defaults.timeout_s)
        self.timeout_s.setSuffix(' s')
        form.addRow('Worker timeout', self.timeout_s)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.hardware_button = buttons.addButton('Prepare MaRCoS (offline)', QDialogButtonBox.ActionRole)
        self.hardware_button.setAutoDefault(False)
        self.hardware_button.setDefault(False)
        self.hardware_button.setEnabled(snapshot is not None)
        self.hardware_button.setToolTip('Compile real legacy client machine code. No connection or scanner output.')
        self.hardware_button.clicked.connect(lambda: self.done(self.HardwareCompile))
        from services.acq.marcos_live import live_unavailable_reason
        reason = live_unavailable_reason() if snapshot is not None else 'No execution snapshot'
        self.hardware_run_button = buttons.addButton('Run MaRCoS Hardware (raw RX0)', QDialogButtonBox.ActionRole)
        self.hardware_run_button.setAutoDefault(False)
        self.hardware_run_button.setDefault(False)
        self.hardware_run_button.setEnabled(not reason)
        self.hardware_run_button.setToolTip(reason or 'Queue a site-authorized bench acquisition; no reconstruction.')
        if reason:
            unavailable = QLabel('Live MaRCoS unavailable: ' + reason)
            unavailable.setWordWrap(True)
            layout.addWidget(unavailable)
        self.hardware_run_button.clicked.connect(self._confirm_hardware_run)
        self.run_button = buttons.addButton('Run Koma simulation', QDialogButtonBox.AcceptRole)
        self.run_button.setAutoDefault(False)
        self.run_button.setDefault(False)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if self.model.currentData() == 'oblique_water' and not self.model.model().item(self.model.currentIndex()).isEnabled():
            self.run_button.setEnabled(False)

    def _confirm_hardware_run(self):
        from services.acq.marcos_live import live_unavailable_reason
        reason = live_unavailable_reason()
        if reason:
            QMessageBox.warning(self, 'Hardware unavailable', reason)
            return
        if QMessageBox.question(self, 'Request bench acquisition',
                'Request execution of this exact Pulseq sequence on the commissioned scanner? '
                'No patient. The site adapter must independently authorize the exact machine program '
                'and enforce scanner safety and abort. This is not a simulation.',
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) == QMessageBox.Yes:
            self.done(self.HardwareRun)

    def _update_offset_range(self):
        axis = self.plane.currentData()
        extent_mm = float(SHARED_HALF_EXTENT_M['xyz'.index(axis)] * 1000.)
        self.offset_mm.setRange(-extent_mm, extent_mm)

    def _update_model(self):
        if self._planned_snapshot is not None:
            self.plane.setEnabled(False)
            self.offset_mm.setEnabled(False)
            record = self._planned_snapshot['validation']['fov_position']
            xyz = ', '.join(f'{v*1000:+.6g}' for v in record['center_scanner_m'])
            self.note.setText('CPU-only fixed 3D water model. Compiled centre XYZ: ('+xyz+
                ') mm. Exact plane and position come from execution.seq, not the display controls. '
                'No scanner hardware.')
            return
        shared = self.model.currentData() == 'shared_water'
        self.plane.setEnabled(shared)
        self.offset_mm.setEnabled(shared)
        self._update_offset_range()
        if self.model.currentData() == 'localizer_water':
            self.note.setText('CPU-only fixed 3D water model. One continuous execution; '
                'Axial, Coronal, Sagittal. No plane or position override. No scanner hardware.')
        elif self.model.currentData() == 'oblique_water':
            self.note.setText('CPU-only fixed 3D water model. ' + self.oblique_profile_note +
                'Execute the verified compiled FOV. Plane and position are read-only; '
                'no changes to RF, ADC, gradients or phantom. No scanner hardware.')
        elif shared:
            self.note.setText('CPU-only fixed 3D water model. ' + self.shared_profile_note +
                'Select the requested plane and signed coordinate along positive scanner X/Y/Z. '
                'The RF carrier plane must already match this position; this does not change RF, '
                'move the phantom, or edit the sequence. No scanner hardware.')
        else:
            self.note.setText('CPU-only simulation followed by MRpro reconstruction. '
                'Fixed central brain slab with seeded stratified sampling. '
                'No scanner hardware. Preview model; not a convergence certificate.')

    def options(self) -> PreviewOptions:
        resources = dict(threads=self.threads.value(), timeout_s=self.timeout_s.value())
        if self._planned_snapshot is not None:
            from common.planned_task import planned_preview_options
            return planned_preview_options(self._planned_snapshot, **resources)
        if self.model.currentData() == 'localizer_water':
            return LocalizerWaterPreviewOptions(**resources)
        if self.model.currentData() == 'oblique_water':
            return ObliqueWaterPreviewOptions(**resources)
        if self.model.currentData() == 'shared_water':
            return SharedWaterPreviewOptions(sampling='shared_water', normal_axis=self.plane.currentData(),
                                              offset_mm=self.offset_mm.value(), **resources)
        return KomaPreviewOptions(sampling='stratified', **resources)
