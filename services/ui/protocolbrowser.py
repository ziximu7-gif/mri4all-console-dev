"""MRI4ALL's persistent Pulseq template library (offline editing admission)."""
from pathlib import Path
from uuid import uuid4

from PyQt5 import uic
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QFileDialog, QMessageBox, QTreeWidgetItem, QInputDialog

from common.constants import mri4all_paths
from sequence_backend.library import SequenceLibrary, NATIVE_ENTRY_KIND
from sequence_backend.snapshot import prepare_snapshot, prepare_bundle, prepare_draft
from sequence_backend import fid_profile as fid
from sequence_backend import pypulseqpp_adapter as native
from .native_protocol_view import native_summary, native_report_lines
from .protocol_editor import ProtocolEditor
from .sequence_worker import LibraryWorker


def _columns(record, preset=None):
    name = preset['name'] if preset is not None else record['name']
    if fid.is_fid(record):
        return [name, 'Non-imaging', 'N/A', 'N/A']
    if record.get('entry_kind') == NATIVE_ENTRY_KIND:
        generation = preset['validation'] if preset is not None else record['default_generation']
        summary = native_summary(generation)
        # The table displays declared timing, including for generator reports.
        te, tr = summary['declared_te'], summary['declared_tr']
        return [name, summary['matrix'],
                f'{te * 1000:.3f}' if te is not None else 'N/A',
                f'{tr * 1000:.3f}' if tr is not None else 'N/A']
    matrix = ' x '.join(map(str, record['metadata']['recon_matrix']))
    timing = (preset['validation']['physical_timing_s'] if preset is not None
              else record['default_materialization']['physical_timing_s'])
    return [name, matrix, f"{timing['TE']*1000:.3f}", f"{timing['TR']*1000:.3f}"]


def show_protocol_browser():
    ProtocolBrowser().exec_()


class ProtocolBrowser(QDialog):
    def __init__(self, parent=None, *, library=None, snapshot_destination=None,
                 allow_native_drafts=False):
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name('forms') / 'protocolbrowser.ui'), self)
        self.library = library if library is not None else SequenceLibrary(mri4all_paths.DATA_SEQUENCE_LIBRARY)
        self._worker = None
        self.snapshot_destination = snapshot_destination
        # Only the examination controller opts into Native draft creation.
        self.allow_native_drafts = bool(allow_native_drafts and snapshot_destination is not None)
        self.prepared_snapshot = None
        self.prepared_bundle = None
        self._records = {}
        self._protocols = {}
        self.importButton.clicked.connect(self.import_clicked)
        self.nativeButton.clicked.connect(self.add_native_clicked)
        self.refreshButton.clicked.connect(self.refresh)
        self.deleteButton.clicked.connect(self.delete_clicked)
        self.editButton.clicked.connect(self.edit_clicked)
        self.insertButton.clicked.connect(self.insert_clicked)
        self.exportBundleButton.clicked.connect(self.export_bundle_clicked)
        self._insert_text = self.insertButton.text()
        self.insertButton.setVisible(snapshot_destination is not None)
        self.closeButton.clicked.connect(self.reject)
        self.treeWidget.currentItemChanged.connect(self._selection_changed)
        self.treeWidget.setRootIsDecorated(True)
        self.refresh()

    def refresh(self, selected_id=None, protocol_id=None):
        # Qt's clicked(bool) may supply False rather than a template ID.
        if not isinstance(selected_id, str):
            selected_id = self.selected_id()
            protocol_id = self.selected_protocol_id()
        self.treeWidget.clear()
        self._records = {}
        self._protocols = {}
        selected = None
        try:
            records = self.library.list()
            for record in records:
                template_id = record['id']
                self._records[template_id] = record
                item = QTreeWidgetItem(_columns(record))
                item.setData(0, Qt.UserRole, template_id)
                self.treeWidget.addTopLevelItem(item)
                if template_id == selected_id:
                    selected = item
                for preset in self.library.list_protocols(template_id):
                    pid = preset['id']
                    self._protocols[(template_id, pid)] = preset
                    child = QTreeWidgetItem(_columns(record, preset))
                    child.setData(0, Qt.UserRole, template_id)
                    child.setData(0, Qt.UserRole + 1, pid)
                    item.addChild(child)
                    if template_id == selected_id and pid == protocol_id:
                        selected = child
                item.setExpanded(True)
            if selected is not None:
                self.treeWidget.setCurrentItem(selected)
            elif records:
                self.treeWidget.setCurrentItem(self.treeWidget.topLevelItem(0))
            self.statusLabel.setText(f'{len(records)} imported template(s), '
                                     f'{len(self._protocols)} saved protocol(s)')
        except Exception as exc:
            self.treeWidget.clear()
            self._records.clear()
            self._protocols.clear()
            self.statusLabel.setText('Unable to read sequence library')
            QMessageBox.critical(self, 'Sequence library', str(exc))
            self._selection_changed()
            return False
        self._selection_changed()
        return True

    def selected_id(self):
        item = self.treeWidget.currentItem()
        return item.data(0, Qt.UserRole) if item else None

    def selected_protocol_id(self):
        item = self.treeWidget.currentItem()
        return item.data(0, Qt.UserRole + 1) if item else None

    def _selection_changed(self, *_):
        template_id, protocol_id = self.selected_id(), self.selected_protocol_id()
        record = self._records.get(template_id)
        preset = self._protocols.get((template_id, protocol_id))
        enabled = record is not None and self._worker is None
        self.deleteButton.setEnabled(enabled)
        self.editButton.setEnabled(enabled)
        is_fid = record is not None and fid.is_fid(record)
        is_native = record is not None and record.get('entry_kind') == NATIVE_ENTRY_KIND
        native_allowed = is_native and self.allow_native_drafts
        self.insertButton.setText('Add Native draft' if native_allowed else
                                  'Native queue unavailable' if is_native else
                                  'Export offline snapshot...' if is_fid else self._insert_text)
        self.insertButton.setVisible(is_fid or self.snapshot_destination is not None)
        can_insert = ((is_fid and preset is not None) or
                      (self.snapshot_destination is not None and not is_fid
                       and (not is_native or native_allowed)))
        self.insertButton.setEnabled(enabled and can_insert)
        self.exportBundleButton.setVisible(is_native)
        self.exportBundleButton.setEnabled(enabled and is_native and preset is not None)
        if record is None:
            self.details.clear()
            return
        if is_native:
            report = preset['validation'] if preset is not None else record['default_generation']
            lines = [record['name'], f"Source: {record['source_name']}",
                     f"PyPulseqPP: {record['provider_version']}",
                     f"Library entry ID: {record['id']}", '']
            if preset is not None:
                lines += ['Saved protocol: ' + preset['name'], '']
            else:
                lines += ['Default generator report; edit and validate to select a compiler.', '']
            lines += native_report_lines(report)
            if self.allow_native_drafts:
                lines += ['', 'Add Native draft creates an offline exam task. '
                          'Select the template to use defaults; a saved preset is optional.']
            self.details.setPlainText('\n'.join(lines))
            return
        if is_fid:
            report = preset['validation'] if preset is not None else None
            obs = report['observed_values'] if report is not None else record['default_observed']
            lines = [record['name'], f"Source: {record['source_name']}",
                     f"Pulseq: {record['source_format']}", 'Non-imaging rectangular FID',
                     'No FOV, matrix, or Cartesian grid.', '']
            if preset is not None:
                lines += ['Saved protocol: ' + preset['name'], '']
            lines += fid.observed_lines(obs)
            lines += ['', 'Not approved for acquisition. Offline snapshot export only.',
                      'T510/Koma/legacy queue admission is not enabled for this profile.',
                      f"Template SHA256: {record['id']}"]
            if report is not None:
                lines.append(f"Execution SHA256: {report['execution_sha256']}")
            self.details.setPlainText('\n'.join(lines))
            return
        metadata = record['metadata']
        lines = [record['name'], f"Source: {record['source_name']}",
                 f"Pulseq: {record['source_format']}",
                 'FOV (mm): ' + ' x '.join(f'{v*1000:g}' for v in metadata['recon_fov_m']),
                 'Matrix: ' + ' x '.join(map(str, metadata['recon_matrix']))]
        if preset is not None:
            report = preset['validation']
            lines += ['', 'Saved protocol: ' + preset['name'],
                      f"Duration: {report['duration_s']:.9g} s"]
            for hint, value in preset['parameters_s'].items():
                actual = report['physical_timing_s'][hint]
                lines.append(f'{hint}: requested {value*1000:.12g} ms; measured {actual*1000:.12g} ms')
            lines += ['', 'Saved parameter validation passed. Revalidate before preparing a scan.']
        else:
            lines += [f"Default duration: {record['default_materialization']['duration_s']:.6g} s", '',
                      'Editable timing parameters (mathematical limits only):']
            for param in record['parameters']:
                upper = 'unbounded' if param['max_s'] is None else f"{param['max_s']*1000:g} ms"
                lines.append(f"{param['hint']}: {param['default_s']*1000:g} ms "
                             f"({param['min_s']*1000:g} ms to {upper})")
            lines += ['', 'Default timing, metadata and Cartesian grid checks passed.']
        grid = preset['validation']['grid'] if preset is not None else record['default_grid']
        from sequence_backend.localizer import PROFILE as LOCALIZER_PROFILE
        if grid.get('profile') == LOCALIZER_PROFILE:
            lines += ['', 'Role: Localizer (verified three-plane profile)',
                      'One execution; Axial / Coronal / Sagittal; independent SLC groups.']
        if grid.get('profile') == 'oriented_single_plane_cartesian_grid_v1':
            lines += ['', 'Physical ADC encoding frame (scanner XYZ, columns read/phase/normal):']
            lines += ['  ' + ' '.join(f'{v:+.6f}' for v in row) for row in grid['logical_to_scanner']]
            lines += ['Slice position and RF selection not verified; oriented Koma preview not enabled.']
        lines += ['Not approved for acquisition. Simulation and hardware are not checked.', '',
                  f"Template SHA256: {record['id']}"]
        self.details.setPlainText('\n'.join(lines))

    def edit_clicked(self):
        template_id, protocol_id = self.selected_id(), self.selected_protocol_id()
        if not template_id or self._worker is not None:
            return
        try:
            editor = ProtocolEditor(self.library, template_id, protocol_id, self)
        except Exception as exc:
            QMessageBox.warning(self, 'Unable to edit protocol', str(exc))
            return
        try:
            if editor.exec_() == QDialog.Accepted and editor.saved_protocol is not None:
                self.refresh(template_id, editor.saved_protocol['id'])
        finally:
            editor.deleteLater()

    def import_clicked(self):
        source, _ = QFileDialog.getOpenFileName(self, 'Import Pulseq template', '', 'Pulseq (*.seq)')
        if source:
            self.start_import(source)

    def add_native_clicked(self):
        if self._worker is not None:
            return
        try:
            names = sorted(native.list_sequences(), key=str.casefold)
            if not names:
                raise ValueError('No Native generators available')
        except Exception as exc:
            QMessageBox.warning(self, 'Native catalogue unavailable', str(exc))
            return
        name, accepted = QInputDialog.getItem(
            self, 'Add Native sequence', 'PyPulseqPP generator', names, 0, False)
        if accepted and name:
            self.start_native_import(name)

    def start_native_import(self, name):
        self._start_import(self.library.import_native, name, 'Generating Native template...')

    def start_import(self, source):
        self._start_import(self.library.import_template, source, 'Validating template...')

    def _start_import(self, operation, argument, status):
        if self._worker is not None:
            return
        self._worker = LibraryWorker(operation, argument, parent=self)
        self._worker.succeeded.connect(self._import_succeeded)
        self._worker.failed.connect(self._import_failed)
        self._worker.finished.connect(self._import_finished)
        self.importButton.setEnabled(False)
        self.nativeButton.setEnabled(False)
        self.refreshButton.setEnabled(False)
        self.deleteButton.setEnabled(False)
        self.editButton.setEnabled(False)
        self.insertButton.setEnabled(False)
        self.exportBundleButton.setEnabled(False)
        self.closeButton.setEnabled(False)
        self.treeWidget.setEnabled(False)
        self.statusLabel.setText(status)
        self._worker.start()

    def _import_succeeded(self, record):
        if self.refresh(record['id']):
            self.statusLabel.setText('Imported: ' + record['name'])

    def _import_failed(self, message):
        self.statusLabel.setText('Import rejected')
        QMessageBox.warning(self, 'Import rejected', message)

    def _import_finished(self):
        self._worker.deleteLater()
        self._worker = None
        self.importButton.setEnabled(True)
        self.nativeButton.setEnabled(True)
        self.treeWidget.setEnabled(True)
        self.refreshButton.setEnabled(True)
        self.closeButton.setEnabled(True)
        self._selection_changed()

    def insert_clicked(self):
        tid, pid = self.selected_id(), self.selected_protocol_id()
        if self._worker is not None or not tid:
            return
        record = self._records.get(tid)
        if record is None or (pid is not None and (tid, pid) not in self._protocols):
            return
        if fid.is_fid(record):
            if pid is not None:
                self._start_fid_export(tid, pid)
            return
        if self.snapshot_destination is None:
            return
        if record.get('entry_kind') == NATIVE_ENTRY_KIND and not self.allow_native_drafts:
            return
        self._worker = LibraryWorker(prepare_draft, self.library, tid, pid,
                                     self.snapshot_destination, parent=self)
        self._worker.succeeded.connect(self._insert_succeeded)
        self._worker.failed.connect(self._insert_failed)
        self._worker.finished.connect(self._insert_finished)
        for button in (self.importButton, self.nativeButton, self.refreshButton, self.deleteButton,
                       self.editButton, self.insertButton, self.exportBundleButton, self.closeButton):
            button.setEnabled(False)
        self.treeWidget.setEnabled(False)
        self.statusLabel.setText('Preparing validated scan draft...')
        self._worker.start()

    def export_bundle_clicked(self):
        """Export a saved Native protocol without creating a queue draft."""
        tid, pid = self.selected_id(), self.selected_protocol_id()
        record = self._records.get(tid)
        if (self._worker is not None or not tid or not pid or record is None
                or record.get('entry_kind') != NATIVE_ENTRY_KIND
                or (tid, pid) not in self._protocols):
            return
        share = Path.home() / 'MRI_Share'
        directory = QFileDialog.getExistingDirectory(
            self, 'Choose parent directory for Native offline bundle',
            str(share if share.is_dir() else Path.home()))
        if not directory:
            return
        # Stable name, no random output path. Never overwrite an earlier bundle.
        destination = Path(directory) / ('native-bundle-' + pid)
        self._export_destination = destination
        self._worker = LibraryWorker(prepare_bundle, self.library, tid, pid, destination, parent=self)
        self._worker.succeeded.connect(self._native_export_succeeded)
        self._worker.failed.connect(self._native_export_failed)
        self._worker.finished.connect(self._offline_export_finished)
        for button in (self.importButton, self.nativeButton, self.refreshButton, self.deleteButton,
                       self.editButton, self.insertButton, self.exportBundleButton, self.closeButton):
            button.setEnabled(False)
        self.treeWidget.setEnabled(False)
        self.statusLabel.setText('Preparing Native offline bundle...')
        self._worker.start()

    def _native_export_succeeded(self, _):
        self.statusLabel.setText('Exported Native offline bundle: ' + str(self._export_destination))

    def _native_export_failed(self, message):
        self.statusLabel.setText('Native bundle export rejected')
        QMessageBox.warning(self, 'Native bundle export rejected', message)

    def _start_fid_export(self, tid, pid):
        directory = QFileDialog.getExistingDirectory(self, 'Choose parent directory for offline FID snapshot')
        if not directory:
            return
        destination = Path(directory) / ('fid-execution-' + uuid4().hex)
        self._export_destination = destination
        self._worker = LibraryWorker(prepare_snapshot, self.library, tid, pid, destination, parent=self)
        self._worker.succeeded.connect(self._fid_export_succeeded)
        self._worker.failed.connect(self._insert_failed)
        self._worker.finished.connect(self._offline_export_finished)
        for button in (self.importButton, self.nativeButton, self.refreshButton, self.deleteButton,
                       self.editButton, self.insertButton, self.exportBundleButton, self.closeButton):
            button.setEnabled(False)
        self.treeWidget.setEnabled(False)
        self.statusLabel.setText('Preparing offline FID snapshot...')
        self._worker.start()

    def _fid_export_succeeded(self, _):
        self.statusLabel.setText('Exported offline snapshot: ' + str(self._export_destination))

    def _offline_export_finished(self):
        self._export_destination = None
        self._import_finished()
        self.treeWidget.setEnabled(True)

    def _insert_succeeded(self, report):
        self.prepared_bundle = report
        self.prepared_snapshot = Path(self.snapshot_destination)

    def _insert_failed(self, message):
        self.statusLabel.setText('Scan preparation rejected')
        QMessageBox.warning(self, 'Scan preparation rejected', message)

    def _insert_finished(self):
        self._import_finished()
        self.treeWidget.setEnabled(True)
        if self.prepared_snapshot is not None:
            self.accept()

    def delete_clicked(self):
        template_id, protocol_id = self.selected_id(), self.selected_protocol_id()
        if not template_id or self._worker is not None:
            return
        kind = 'protocol' if protocol_id else 'template'
        message = ('Remove this saved parameter preset?' if protocol_id else
                   'Remove this library copy? Remove its saved protocols first. '
                   'The original .seq and scans are not deleted.')
        reply = QMessageBox.question(self, 'Remove ' + kind, message,
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            try:
                if protocol_id:
                    self.library.remove_protocol(template_id, protocol_id)
                    self.refresh(template_id)
                else:
                    self.library.remove(template_id)
                    self.refresh()
            except Exception as exc:
                QMessageBox.warning(self, 'Remove failed', str(exc))

    def reject(self):
        if self._worker is None:
            super().reject()

    def closeEvent(self, event):
        if self._worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
