"""Schema-driven parameter editor for imported Pulseq templates."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from .sequence_worker import LibraryWorker


def _ms(value):
    return f'{value * 1000:.12g}'


class ProtocolEditor(QDialog):
    def __init__(self, library, template_id, protocol_id=None, parent=None):
        super().__init__(parent)
        self.library = library
        self.template_id = template_id
        self.protocol_id = protocol_id
        self.template = library.get(template_id)
        existing = library.get_protocol(template_id, protocol_id) if protocol_id else None
        self.parameters = self.template['parameters']
        self._worker = None
        self.saved_protocol = None
        self.last_validation = None
        self.setWindowTitle('Pulseq protocol editor')
        self.resize(640, 480)
        layout = QVBoxLayout(self)
        title = QLabel(self.template['name'])
        title.setTextFormat(Qt.PlainText)
        title.setWordWrap(True)
        layout.addWidget(title)
        metadata = self.template['metadata']
        geometry = QLabel('Matrix: ' + ' x '.join(map(str, metadata['recon_matrix']))
                          + '\nFOV (mm): ' + ' x '.join(f'{v*1000:g}' for v in metadata['recon_fov_m']))
        layout.addWidget(geometry)
        note = QLabel('Only Soft Delay timing parameters are editable. Ranges are mathematical '
                      'limits, not scanner limits. Each request must pass execution validation.')
        note.setWordWrap(True)
        layout.addWidget(note)

        form = QFormLayout()
        layout.addLayout(form)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(128)
        self.name_edit.setText(existing['name'] if existing else self.template['name'] + ' protocol')
        form.addRow('Protocol name', self.name_edit)
        self.parameter_inputs = {}
        values = existing['parameters_s'] if existing else {
            row['hint']: row['default_s'] for row in self.parameters}
        for row in self.parameters:
            if row['unit'] != 's':
                raise ValueError('Unsupported parameter unit: ' + str(row['unit']))
            hint = row['hint']
            field = QLineEdit(_ms(values[hint]))
            field.setMaxLength(40)
            self.parameter_inputs[hint] = field
            maximum = 'unbounded' if row['max_s'] is None else _ms(row['max_s']) + ' ms'
            limits = QLabel(f"Min {_ms(row['min_s'])} ms; max {maximum}")
            limits.setWordWrap(True)
            container = QWidget()
            row_layout = QVBoxLayout(container)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(field)
            row_layout.addWidget(limits)
            form.addRow(hint + ' (ms)', container)
            field.textChanged.connect(self._invalidate)

        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        layout.addWidget(self.result, 1)
        buttons = QHBoxLayout()
        self.reset_button = QPushButton('Reset defaults')
        self.validate_button = QPushButton('Validate')
        self.save_button = QPushButton('Save protocol')
        self.cancel_button = QPushButton('Cancel')
        for button in (self.reset_button, self.validate_button, self.save_button, self.cancel_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.reset_button.clicked.connect(self.reset_defaults)
        self.validate_button.clicked.connect(self.validate_clicked)
        self.save_button.clicked.connect(self.save_clicked)
        self.cancel_button.clicked.connect(self.reject)
        self._invalidate()

    def _invalidate(self, *_):
        self.last_validation = None
        self.result.setPlainText('Validate the current parameters to see measured timing and duration. '
                                 'Save also revalidates before writing the preset.\n'
                                 'No acquisition authorization.')

    def reset_defaults(self):
        for row in self.parameters:
            self.parameter_inputs[row['hint']].setText(_ms(row['default_s']))
        self._invalidate()

    def values_s(self):
        values = {}
        for hint, field in self.parameter_inputs.items():
            try:
                values[hint] = float(field.text()) / 1000
            except ValueError as exc:
                raise ValueError(f'{hint}: enter a number in milliseconds (decimal point).') from exc
        return values

    def _set_busy(self, busy):
        for widget in (*self.parameter_inputs.values(), self.name_edit, self.reset_button,
                       self.validate_button, self.save_button, self.cancel_button):
            widget.setEnabled(not busy)

    def validate_clicked(self):
        self._start(False)

    def save_clicked(self):
        self._start(True)

    def _start(self, save):
        if self._worker is not None:
            return
        self.last_validation = None
        try:
            values = self.values_s()
        except ValueError as exc:
            self.result.setPlainText('Rejected: ' + str(exc))
            return
        if save:
            self._worker = LibraryWorker(self.library.save_protocol, self.template_id,
                                         self.name_edit.text(), values,
                                         protocol_id=self.protocol_id, parent=self)
            self._worker.succeeded.connect(self._saved)
        else:
            self._worker = LibraryWorker(self.library.preview, self.template_id, values, parent=self)
            self._worker.succeeded.connect(self._validated)
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._finished)
        self._set_busy(True)
        self.result.setPlainText('Generating and validating execution file...')
        self._worker.start()

    def _validated(self, report):
        self.last_validation = report
        lines = ['Execution validation passed (offline only).', '']
        for hint, value in report['parameters_s'].items():
            actual = report['physical_timing_s'][hint]
            lines.append(f'{hint}: requested {_ms(value)} ms; measured {_ms(actual)} ms')
        lines += [f"Duration: {report['duration_s']:.9g} s", '',
                  'Format/timing, metadata and physical grid checks passed.',
                  'Simulation, reconstruction and hardware not checked.']
        self.result.setPlainText('\n'.join(lines))

    def _saved(self, record):
        self.saved_protocol = record
        self._validated(record['validation'])

    def _failed(self, message):
        self.last_validation = None
        self.result.setPlainText('Rejected: ' + message)

    def _finished(self):
        self._worker.deleteLater()
        self._worker = None
        self._set_busy(False)
        if self.saved_protocol is not None:
            self.accept()

    def reject(self):
        if self._worker is None:
            super().reject()

    def closeEvent(self, event):
        if self._worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
