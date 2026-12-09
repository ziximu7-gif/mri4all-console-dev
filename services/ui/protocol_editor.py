"""Schema-driven parameter editor for imported Pulseq templates."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from .sequence_worker import LibraryWorker
from sequence_backend import fid_profile as fid, parameter_schema as typed
from sequence_backend.library import NATIVE_ENTRY_KIND
from .native_protocol_view import native_report_lines, native_summary
from .native_parameter_fields import NativeParameterFields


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
        self.is_fid = fid.is_fid(self.template)
        self.is_native = self.template.get('entry_kind') == NATIVE_ENTRY_KIND
        self.is_typed = self.is_fid or self.is_native
        self._native_fields = NativeParameterFields()
        if self.is_native:
            self.parameters = [row for row in self.parameters if row['editable']]
        if self.is_fid:
            self.initial_observed = (existing['validation']['observed_values'] if existing
                                     else self.template['default_observed'])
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
        if self.is_fid:
            self.resize(760, 760)
            geometry = QLabel('Non-imaging FID: one RF excitation, one ADC window')
            layout.addWidget(geometry)
            note = QLabel('Offline profile only. RF start, ADC offsets and unedited padding remain fixed. '
                          'The gap is measured from RF end to ADC start; changing it adjusts only '
                          'the last recovery block (or ADC delay). Raster and serialization checks '
                          'may reject a request. Nominal flip is not calibrated. No scanner authorization.')
        elif self.is_native:
            self.resize(800, 760)
            report = existing['validation'] if existing else self.template['default_generation']
            summary = native_summary(report)
            geometry = QLabel('Opening report, main member declared Matrix: ' + summary['matrix']
                              + '\nFOV (mm): ' + summary['fov_mm'])
            layout.addWidget(geometry)
            note = QLabel('Native generator parameters. Auto preserves upstream automatic selection. '
                          'The adapter selects Soft Delay only for an eligible complete request; '
                          'otherwise it uses the generator. Validate or Save to compile and check the '
                          'current request. No Native execution scheduling, reconstruction or scanner admission.')
        else:
            metadata = self.template['metadata']
            geometry = QLabel('Matrix: ' + ' x '.join(map(str, metadata['recon_matrix']))
                              + '\nFOV (mm): ' + ' x '.join(f'{v*1000:g}' for v in metadata['recon_fov_m']))
            layout.addWidget(geometry)
            note = QLabel('Only Soft Delay timing parameters are editable. Ranges are mathematical '
                          'limits, not scanner limits. Each request must pass execution validation.')
        note.setWordWrap(True)
        layout.addWidget(note)

        if self.is_typed:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            form_widget = QWidget()
            form = QFormLayout(form_widget)
            scroll.setWidget(form_widget)
            layout.addWidget(scroll, 2)
        else:
            form = QFormLayout()
            layout.addLayout(form)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(128)
        self.name_edit.setText(existing['name'] if existing else self.template['name'] + ' protocol')
        form.addRow('Protocol name', self.name_edit)
        self.parameter_inputs = {}
        if self.is_typed:
            values = existing['parameter_values'] if existing else typed.select_values(self.parameters, {})
        else:
            values = existing['parameters_s'] if existing else {
                row['hint']: row['default_s'] for row in self.parameters}
        for row in self.parameters:
            if self.is_typed:
                hint = row['id']
                label = f"{row['name']} ({row['display_unit']})" if row['display_unit'] else row['name']
                if self.is_native:
                    field = self._native_input(row, values[hint])
                else:
                    field = QLineEdit(typed.display(row, values[hint]))
                limits = QLabel(typed.limits_text(row))
                if self.is_native and row.get('description'):
                    field.setToolTip(row['description'])
            else:
                if row['unit'] != 's':
                    raise ValueError('Unsupported parameter unit: ' + str(row['unit']))
                hint = row['hint']
                label = hint + ' (ms)'
                field = QLineEdit(_ms(values[hint]))
                maximum = 'unbounded' if row['max_s'] is None else _ms(row['max_s']) + ' ms'
                limits = QLabel(f"Min {_ms(row['min_s'])} ms; max {maximum}")
            if isinstance(field, QLineEdit) and not self.is_native:
                field.setMaxLength(40)
            self.parameter_inputs[hint] = field
            limits.setWordWrap(True)
            container = QWidget()
            row_layout = QVBoxLayout(container)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(field)
            row_layout.addWidget(limits)
            form.addRow(label, container)
            if isinstance(field, QComboBox):
                field.currentIndexChanged.connect(self._invalidate)
            else:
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

    def _native_input(self, row, value):
        return self._native_fields.create(row, value)

    def _set_native_value(self, row, field, value):
        self._native_fields.set_value(row, field, value)

    def _invalidate(self, *_):
        self.last_validation = None
        if self.is_fid:
            self.result.setPlainText('Current request not validated. Last saved or template measurements:\n'
                                     + '\n'.join(fid.observed_lines(self.initial_observed))
                                     + '\nNo acquisition authorization.')
            return
        if self.is_native:
            self.result.setPlainText('Current request not validated. Validate or Save to determine '
                                     'the compiler, per-file checks and timing. Native execution scheduling not enabled.')
            return
        self.result.setPlainText('Validate the current parameters to see measured timing and duration. '
                                 'Save also revalidates before writing the preset.\n'
                                 'No acquisition authorization.')

    def reset_defaults(self):
        for row in self.parameters:
            if self.is_native:
                self._set_native_value(row, self.parameter_inputs[row['id']], row['default'])
            elif self.is_fid:
                self.parameter_inputs[row['id']].setText(typed.display(row, row['default']))
            else:
                self.parameter_inputs[row['hint']].setText(_ms(row['default_s']))
        self._invalidate()

    def values(self):
        if self.is_native:
            return self._native_fields.values(self.parameters)
        if self.is_fid:
            return {row['id']: typed.parse_display(row, self.parameter_inputs[row['id']].text())
                    for row in self.parameters}
        return self.values_s()

    def values_s(self):
        if self.is_fid:
            raise ValueError('FID parameters have mixed canonical units; use values()')
        if self.is_native:
            raise ValueError('Native parameters have mixed canonical units; use values()')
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
            values = self.values()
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
        if self.is_native:
            lines += native_report_lines(report)
            self.result.setPlainText('\n'.join(lines))
            return
        if self.is_fid:
            lines += fid.observed_lines(report['observed_values'])
            lines += ['', 'Signed file and actual RF/ADC events verified.',
                      'No spatial encoding; simulation and hardware not checked.',
                      f"Execution SHA256: {report['execution_sha256']}"]
            self.result.setPlainText('\n'.join(lines))
            return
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
