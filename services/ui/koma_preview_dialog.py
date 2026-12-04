"""Explicit simulation-only launch dialog for an imported execution snapshot."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QLabel,
                             QSpinBox, QVBoxLayout)

from common.koma_preview import (KomaPreviewOptions, MAX_PREVIEW_TIMEOUT_S,
                                 available_cpu_count, default_koma_preview)


class KomaPreviewDialog(QDialog):
    def __init__(self, summary: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Run KomaMRI simulation')
        self.resize(540, 360)
        layout = QVBoxLayout(self)
        details = QLabel(summary)
        details.setTextFormat(Qt.PlainText)
        details.setWordWrap(True)
        details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(details)
        note = QLabel('CPU-only simulation followed by MRpro reconstruction. '
                      'Fixed central brain slab with seeded stratified sampling. '
                      'No scanner hardware. Preview model; not a convergence certificate.')
        note.setWordWrap(True)
        layout.addWidget(note)
        defaults = default_koma_preview()
        form = QFormLayout()
        layout.addLayout(form)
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
        self.run_button = buttons.addButton('Run Koma simulation', QDialogButtonBox.AcceptRole)
        self.run_button.setAutoDefault(False)
        self.run_button.setDefault(False)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def options(self) -> KomaPreviewOptions:
        return KomaPreviewOptions(sampling='stratified', threads=self.threads.value(),
                                  timeout_s=self.timeout_s.value())
