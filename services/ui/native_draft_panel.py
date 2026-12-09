"""Embedded, scan-specific Native parameter editor for Examination.SEQUENCE."""
from pathlib import Path

from PyQt5 import sip
from PyQt5.QtCore import QEvent, QTimer, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
    QDialogButtonBox, QFormLayout, QSpinBox,
)

from common import native_draft_edit, task
from sequence_backend import parameter_schema as typed
from .native_parameter_fields import NativeParameterFields
from .native_protocol_view import native_report_lines, native_summary
from .sequence_worker import LibraryWorker

# Presentation order only. The official schema supplies types, units,
# defaults and choices; do not infer missing bounds or imaging geometry.
_PRIMARY = {
    'te': 'TE', 'tr': 'TR',
    'fov_x': 'FOV X', 'fov_y': 'FOV Y', 'fov_z': 'FOV Z',
    'n_x': 'Matrix X', 'n_y': 'Matrix Y', 'n_z': 'Matrix Z',
    'n_slices': 'Slices', 'slice_thickness': 'Slice thickness',
    'slice_spacing': 'Slice spacing', 'flip_angle_deg': 'Flip angle',
    'readout_bandwidth_hz': 'Readout BW', 'ry': 'Acceleration Y',
    'n_dummy': 'Dummy reps',
}


# Keep the axis pairs and the timing pair together when the viewport permits.
# Grouping is only a display concern; never change the canonical schema order.
_PRIMARY_GROUPS = (
    ('te', 'tr'),
    ('fov_x', 'fov_y', 'fov_z'),
    ('n_x', 'n_y', 'n_z'),
    ('n_slices', 'slice_thickness', 'slice_spacing'),
    ('flip_angle_deg', 'readout_bandwidth_hz'),
    ('ry', 'n_dummy'),
)


class _CompactParameterGrid(QWidget):
    """Reflow existing label/input pairs; resizing never rebuilds a field."""

    MIN_COLUMN_WIDTH = 280
    MAX_COLUMN_WIDTH = 320
    COLUMN_GAP = 12
    MAX_COLUMNS = 4

    def __init__(self, groups, parent=None):
        super().__init__(parent)
        self.groups = [tuple(group) for group in groups if group]
        self.columns = 0
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(self.COLUMN_GAP)
        self.grid.setVerticalSpacing(6)
        self.reflow(self.MIN_COLUMN_WIDTH)

    def reflow(self, available_width):
        # Reserve a minimum usable pair width. On exceptionally narrow views
        # the scroll area may scroll horizontally rather than clip the input.
        available_width = max(180, int(available_width))
        count = sum(map(len, self.groups))
        columns = max(1, min(self.MAX_COLUMNS, count,
                             (available_width + self.COLUMN_GAP) //
                             (self.MIN_COLUMN_WIDTH + self.COLUMN_GAP)))
        width = min(available_width, columns * self.MAX_COLUMN_WIDTH +
                    (columns - 1) * self.COLUMN_GAP)
        if self.width() != width or self.minimumWidth() != width:
            self.setFixedWidth(width)
        if columns == self.columns:
            return
        self.columns = columns
        while self.grid.count():
            self.grid.takeAt(0)  # widgets retain their parent, value and signals
        for column in range(self.MAX_COLUMNS):
            self.grid.setColumnStretch(column, int(column < columns))
        row, column = 0, 0
        for group in self.groups:
            if column and len(group) > columns - column:
                row, column = row + 1, 0
            for cell in group:
                self.grid.addWidget(cell, row, column)
                column += 1
                if column == columns:
                    row, column = row + 1, 0


def _wrapped_label(label):
    # Long report text must wrap to the available panel width, not enlarge the
    # Examination window or push the Apply button outside the viewport.
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    label.setMinimumWidth(0)
    return label


def _label(row):
    name = _PRIMARY.get(row['id'], row['name'])
    return f"{name} ({row['display_unit']})" if row['display_unit'] else name


class _CommitDialog(QDialog):
    """Modal progress owns the worker even if a queue refresh replaces a panel."""
    def __init__(self, parent, operation, *args, **kwargs):
        super().__init__(parent)
        self.setWindowTitle('Applying Native scan parameters')
        self.setWindowModality(Qt.ApplicationModal)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        layout = QVBoxLayout(self)
        message = QLabel('Compiling and validating the new offline scan draft...')
        message.setWordWrap(True)
        layout.addWidget(message)
        progress = QProgressBar(self)
        progress.setRange(0, 0)
        layout.addWidget(progress)
        self.report = None
        self.error = None
        self.worker = LibraryWorker(operation, *args, parent=self, **kwargs)
        self.worker.succeeded.connect(self._success)
        self.worker.failed.connect(self._failure)
        self.worker.finished.connect(self.accept)

    def _success(self, report):
        self.report = report

    def _failure(self, error):
        self.error = error

    def reject(self):
        # Do not destroy a running QThread or interrupt a directory exchange.
        pass

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)

    def run(self):
        self.worker.start()
        self.exec_()
        self.worker.wait()
        if self.error is not None:
            raise ValueError(self.error)
        if self.report is None:
            raise RuntimeError('Native draft compiler returned no result')
        return self.report


class NativeDraftPanel(QWidget):
    """Edits only the selected scan, not its library template or saved preset."""
    queued = pyqtSignal()

    def __init__(self, library, folder, *, exam_id, parent=None):
        # Do not publish a child of Examination until construction succeeds.
        # The acquisition service may move the folder during either bundle read.
        super().__init__()
        self._loaded = False
        self.setObjectName('nativeDraftPanel')
        self.library = library
        self.folder = Path(folder).absolute()
        self.exam_id = exam_id
        self.scan = task.read_task(self.folder)
        self.bundle = task.read_native_draft(self.folder, self.scan)
        self.scan_id = self.scan.id
        entry = library.get(self.bundle['template_id'])
        self.rows = [row for row in entry['parameters'] if row['editable']]
        if set(self.bundle['parameter_values']) != {row['id'] for row in self.rows}:
            raise ValueError('Native draft parameters differ from the installed schema')
        self.fields = NativeParameterFields()
        self.parameter_inputs = self.fields.inputs
        self.revision = None
        self._busy = False
        self._loading = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.heading = QLabel(self)
        self.heading.setTextFormat(Qt.PlainText)
        _wrapped_label(self.heading)
        layout.addWidget(self.heading)
        self.summary = QLabel(self)
        self.summary.setTextFormat(Qt.PlainText)
        _wrapped_label(self.summary)
        layout.addWidget(self.summary)
        note = _wrapped_label(QLabel('Apply saves this scan only. Switching scans discards unapplied inputs. '
                                     'Run Koma is CPU-only raw ADC simulation for supported GRE 2D; no hardware.'))
        layout.addWidget(note)

        scroll = QScrollArea(self)
        scroll.setObjectName('nativeParameterScroll')
        scroll.setWidgetResizable(True)
        scroll.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        scroll.setMinimumWidth(0)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(6, 6, 6, 6)
        content_layout.setSpacing(8)
        known = {row['id']: row for row in self.rows}
        primary_groups = [[known[key] for key in group if key in known]
                          for group in _PRIMARY_GROUPS]
        primary = [row for group in primary_groups for row in group]
        if not primary:
            primary = self.rows
            primary_groups = [[row] for row in primary]
        other = [row for row in self.rows if row not in primary]
        main = _CompactParameterGrid([[self._make_field(row) for row in group]
                                      for group in primary_groups], content)
        main.setObjectName('nativePrimaryGrid')
        self._parameter_grids = [main]
        content_layout.addWidget(main, 0, Qt.AlignLeft)
        if other:
            toggle = QCheckBox(f'Show advanced parameters ({len(other)})', content)
            toggle.setObjectName('nativeAdvancedParameters')
            content_layout.addWidget(toggle)
            advanced = _CompactParameterGrid([[self._make_field(row)] for row in other], content)
            advanced.setObjectName('nativeAdvancedGrid')
            self._parameter_grids.append(advanced)
            content_layout.addWidget(advanced, 0, Qt.AlignLeft)
            advanced.hide()
            toggle.toggled.connect(advanced.setVisible)
        content_layout.addStretch(1)
        self._parameter_scroll = scroll
        self._parameter_content_layout = content_layout
        scroll.setWidget(content)
        # Coalesce scrollbar/viewport resize events. Do not mutate the layout
        # recursively inside QScrollArea's own geometry update.
        self._grid_reflow_timer = QTimer(self)
        self._grid_reflow_timer.setSingleShot(True)
        self._grid_reflow_timer.timeout.connect(self._reflow_parameter_grids)
        scroll.viewport().installEventFilter(self)
        layout.addWidget(scroll, 1)
        self._reflow_parameter_grids()
        self.status = QLabel(self)
        self.status.setTextFormat(Qt.PlainText)
        _wrapped_label(self.status)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.reload_button = QPushButton('Reload saved', self)
        self.apply_button = QPushButton('Apply parameters', self)
        self.apply_button.setObjectName('applyNativeDraftParameters')
        # Keep the actions together at the left, even on very wide screens.
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.reload_button)
        self.run_button = QPushButton('Run Koma', self)
        self.run_button.setObjectName('runNativeKomaRaw')
        buttons.addWidget(self.run_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        details_toggle = QCheckBox('Show last saved validation report', self)
        layout.addWidget(details_toggle)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(180)
        self.details.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.details)
        self.details.hide()
        details_toggle.toggled.connect(self.details.setVisible)
        self.apply_button.clicked.connect(self.apply_clicked)
        self.reload_button.clicked.connect(self.reload_clicked)
        self.run_button.clicked.connect(self.run_koma_clicked)
        self.reload_clicked()
        if parent is not None:
            self.setParent(parent)

    def matches_scan(self, folder, scan):
        """Reuse only a fully loaded, unchanged scan/location and bundle.

        A failed constructor or reload must not become a cache hit on the next
        monitor tick. An unchanged, editable draft keeps its unapplied inputs.
        """
        info = getattr(scan, 'native_bundle', None)
        return (getattr(self, '_loaded', False) and info is not None
                and self.scan_id == scan.id and self.folder == Path(folder).absolute()
                and self.folder.is_dir()
                and self.scan.native_bundle.status == info.status
                and self.bundle['bundle_id'] == info.bundle_id)

    def eventFilter(self, watched, event):
        scroll = getattr(self, '_parameter_scroll', None)
        if scroll is not None and watched is scroll.viewport() and event.type() == QEvent.Resize:
            self._grid_reflow_timer.start(0)
        return super().eventFilter(watched, event)

    def _reflow_parameter_grids(self):
        margins = self._parameter_content_layout.contentsMargins()
        width = self._parameter_scroll.viewport().width() - margins.left() - margins.right()
        for grid in self._parameter_grids:
            grid.reflow(width)

    def _make_field(self, row):
        field = self.fields.create(row, self.bundle['parameter_values'][row['id']])
        tooltip = '\n'.join(filter(None, (row['id'], row.get('description'), typed.limits_text(row))))
        field.setToolTip(tooltip)
        label = _wrapped_label(QLabel(_label(row)))
        label.setTextFormat(Qt.PlainText)
        label.setBuddy(field)
        label.setToolTip(tooltip)
        cell = QWidget()
        pair = QHBoxLayout(cell)
        pair.setContentsMargins(0, 0, 0, 0)
        pair.setSpacing(8)
        # Numeric inputs need room for decimals/Auto, not the entire row.
        # Strings/choices retain the full data even if display text is long.
        if isinstance(field, QComboBox):
            field.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            field.setMinimumContentsLength(8)
            field.setFixedWidth(144)
        else:
            field.setFixedWidth(144 if row['type'] == 'string' else 112)
        pair.addWidget(label, 1)
        pair.addWidget(field, 0, Qt.AlignTop)
        if isinstance(field, QComboBox):
            field.currentIndexChanged.connect(self._changed)
        else:
            field.textChanged.connect(self._changed)
        return cell

    def values(self):
        return self.fields.values(self.rows)

    def _set_controls(self):
        enabled = self.revision is not None and not self._busy
        for field in self.parameter_inputs.values():
            field.setEnabled(enabled)
        self.reload_button.setEnabled(not self._busy)
        self.apply_button.setEnabled(enabled)
        self._update_run_button()

    def _update_run_button(self):
        from sequence_backend.native_koma import check_profile
        self.run_button.setEnabled(False)
        try:
            if self.revision is None or self._busy:
                raise ValueError('Only an unscheduled Native draft can run')
            check_profile(self.bundle)
            if self.values() != self.bundle['parameter_values']:
                raise ValueError('Apply parameters before starting simulation')
        except Exception as exc:
            self.run_button.setToolTip(str(exc))
        else:
            self.run_button.setEnabled(True)
            self.run_button.setToolTip('Run KomaMRI CPU simulation; raw ADC only, no reconstruction or hardware')

    def _changed(self, *_):
        if not self._loading and not self._busy and self.revision is not None:
            self.status.setText('Unapplied parameters. The saved execution has not changed.')
            self._update_run_button()

    def reload_clicked(self):
        if self._busy:
            return
        self._loading = True
        self._loaded = False
        self.revision = None
        try:
            scan = task.read_task(self.folder)
            bundle = task.read_native_draft(self.folder, scan)
            if scan.id != self.scan_id or bundle['template_id'] != self.bundle['template_id']:
                raise ValueError('Selected draft identity changed; select the scan again')
            self.scan, self.bundle = scan, bundle
            for row in self.rows:
                self.fields.set_value(row, self.parameter_inputs[row['id']], bundle['parameter_values'][row['id']])
            state = scan.native_bundle.status
            self.heading.setText(scan.protocol_name + (' | Native offline draft' if state == 'offline_draft'
                                                      else ' | ' + state))
            report = bundle['validation']
            summary = native_summary(report)
            self.summary.setText(f"Saved: {report['duration_s']:.9g} s | {bundle['compilation_mode']} | "
                                 f"Matrix: {summary['matrix']}")
            self.details.setPlainText('\n'.join(native_report_lines(report)))
            if state != 'offline_draft':
                message = 'CPU simulation: ' + state
                options = scan.native_bundle.koma_preview
                if options is not None:
                    message += f' | {options.threads} threads | timeout {options.timeout_s} s'
                if state == 'acquired_raw_only':
                    message += '\nRaw ADC: ' + str(self.folder / 'rawdata') + '\nReconstruction not enabled.'
                elif state == 'koma_failed':
                    from common.native_koma import FAILURE_KEY
                    failure = scan.other.get(FAILURE_KEY)
                    if isinstance(failure, dict):
                        message += (f"\n{failure.get('error_type', 'Error')}: {failure.get('message', '')}"
                                    f"\nElapsed: {failure.get('elapsed_s', '?')} s")
                    worker_log = self.folder / 'rawdata-koma-failed.log'
                    if worker_log.is_file():
                        message += '\nJulia log: ' + str(worker_log)
                self.status.setText(message)
                self._loaded = True
                return
            checked_scan, checked_bundle, revision = native_draft_edit.open_draft(self.folder, exam_id=self.exam_id)
            if checked_scan != scan or checked_bundle != bundle:
                raise ValueError('Draft changed during reload; try again')
            self.revision = revision
            self._loaded = True
            self.status.setText('Saved parameters loaded. Apply recompiles only this scan.')
        except Exception as exc:
            self.status.setText('Read-only or reload rejected: ' + str(exc))
        finally:
            self._loading = False
            self._set_controls()

    def run_koma_clicked(self):
        from common import native_koma
        from common.koma_preview import (KomaPreviewOptions, available_cpu_count,
                                         MAX_PREVIEW_TIMEOUT_S)
        self._update_run_button()
        if not self.run_button.isEnabled():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Native KomaMRI raw simulation')
        layout = QVBoxLayout(dialog)
        layout.addWidget(_wrapped_label(QLabel(
            'Simulate the saved GRE 2D execution on CPU. Raw ADC only. No MRpro or scanner output. '
            'Worker timeout is elapsed compute time, not sequence duration.')))
        form = QFormLayout()
        layout.addLayout(form)
        defaults = native_koma.default_native_koma_options()
        threads = QSpinBox(dialog)
        threads.setRange(1, available_cpu_count())
        threads.setValue(defaults.threads)
        form.addRow('Julia CPU threads', threads)
        timeout = QSpinBox(dialog)
        timeout.setRange(1, MAX_PREVIEW_TIMEOUT_S)
        timeout.setValue(defaults.timeout_s)
        timeout.setSuffix(' s')
        form.addRow('Worker timeout', timeout)
        sampling = QComboBox(dialog)
        sampling.addItem('Central brain slab (lattice)', 'lattice')
        sampling.addItem('Central brain slab (stratified)', 'stratified')
        form.addRow('Phantom', sampling)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel, parent=dialog)
        run = buttons.addButton('Queue CPU simulation', QDialogButtonBox.AcceptRole)
        run.clicked.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            if self.values() != self.bundle['parameter_values']:
                raise ValueError('Apply parameters before starting simulation')
            options = KomaPreviewOptions(threads=threads.value(), timeout_s=timeout.value(),
                                         sampling=sampling.currentData())
            native_koma.schedule_native_koma(self.folder, exam_id=self.exam_id,
                                             expected_revision=self.revision, options=options)
            self.revision = None
            self._loaded = False  # refresh from the new persisted CPU request/location
            self.status.setText('CPU simulation queued. Editing disabled; wait for acquisition service.')
            self._set_controls()
            self.queued.emit()
        except Exception as exc:
            self.status.setText('Simulation request rejected: ' + str(exc))
        finally:
            dialog.deleteLater()

    def apply_clicked(self):
        if self._busy or self.revision is None:
            return
        try:
            values = self.values()
        except Exception as exc:
            self.status.setText('Rejected: ' + str(exc))
            return
        if values == self.bundle['parameter_values']:
            self.status.setText('Parameters unchanged; nothing to apply.')
            return
        self._busy = True
        self._set_controls()
        dialog = None
        try:
            dialog = _CommitDialog(self.window(), native_draft_edit.commit_draft,
                                   self.library, self.folder, values,
                                   exam_id=self.exam_id, expected_revision=self.revision)
            report = dialog.run()
            if not sip.isdeleted(self):
                self._busy = False
                self.reload_clicked()
                if self.bundle['bundle_id'] == report['bundle_id'] and self.revision is not None:
                    self.status.setText('Applied and saved. Validation passed (offline only).')
        except Exception as exc:
            if not sip.isdeleted(self):
                self.status.setText('Rejected: ' + str(exc))
        finally:
            if dialog is not None and not sip.isdeleted(dialog):
                dialog.deleteLater()
            if not sip.isdeleted(self):
                self._busy = False
                self._set_controls()
