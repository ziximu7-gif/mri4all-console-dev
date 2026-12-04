"""MRI4ALL's persistent Pulseq template library (offline editing admission)."""
from pathlib import Path

from PyQt5 import uic
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import QDialog, QFileDialog, QMessageBox, QTreeWidgetItem

from common.constants import mri4all_paths
from sequence_backend.library import SequenceLibrary


def show_protocol_browser():
    ProtocolBrowser().exec_()


class _ImportWorker(QThread):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, library, source, parent=None):
        super().__init__(parent)
        self.library = library
        self.source = source

    def run(self):
        try:
            self.succeeded.emit(self.library.import_template(self.source))
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')


class ProtocolBrowser(QDialog):
    def __init__(self, parent=None, *, library=None):
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name('forms') / 'protocolbrowser.ui'), self)
        self.library = library if library is not None else SequenceLibrary(mri4all_paths.DATA_SEQUENCE_LIBRARY)
        self._worker = None
        self._records = {}
        self.importButton.clicked.connect(self.import_clicked)
        self.refreshButton.clicked.connect(self.refresh)
        self.deleteButton.clicked.connect(self.delete_clicked)
        self.closeButton.clicked.connect(self.reject)
        self.treeWidget.currentItemChanged.connect(self._selection_changed)
        self.treeWidget.setRootIsDecorated(False)
        self.refresh()

    def refresh(self, selected_id=None):
        # Qt's clicked(bool) may supply False rather than a template ID.
        if not isinstance(selected_id, str):
            selected_id = self.selected_id()
        self.treeWidget.clear()
        self._records = {}
        try:
            records = self.library.list()
            for record in records:
                self._records[record['id']] = record
                matrix = ' x '.join(map(str, record['metadata']['recon_matrix']))
                timing = record['default_materialization']['physical_timing_s']
                item = QTreeWidgetItem([record['name'], matrix,
                                        f"{timing['TE']*1000:.3f}", f"{timing['TR']*1000:.3f}"])
                item.setData(0, Qt.UserRole, record['id'])
                self.treeWidget.addTopLevelItem(item)
                if record['id'] == selected_id:
                    self.treeWidget.setCurrentItem(item)
            if self.treeWidget.currentItem() is None and records:
                self.treeWidget.setCurrentItem(self.treeWidget.topLevelItem(0))
            self.statusLabel.setText(f'{len(records)} imported template(s)')
        except Exception as exc:
            self.statusLabel.setText('Unable to read sequence library')
            QMessageBox.critical(self, 'Sequence library', str(exc))
            self._selection_changed()
            return False
        self._selection_changed()
        return True

    def selected_id(self):
        item = self.treeWidget.currentItem()
        return item.data(0, Qt.UserRole) if item else None

    def _selection_changed(self, *_):
        record = self._records.get(self.selected_id())
        self.deleteButton.setEnabled(record is not None and self._worker is None)
        if record is None:
            self.details.clear()
            return
        metadata = record['metadata']
        lines = [record['name'], f"Source: {record['source_name']}",
                 f"Pulseq: {record['source_format']}",
                 'FOV (mm): ' + ' x '.join(f'{v*1000:g}' for v in metadata['recon_fov_m']),
                 'Matrix: ' + ' x '.join(map(str, metadata['recon_matrix'])),
                 f"Default duration: {record['default_materialization']['duration_s']:.6g} s", '',
                 'Editable timing parameters (mathematical limits only):']
        for param in record['parameters']:
            upper = 'unbounded' if param['max_s'] is None else f"{param['max_s']*1000:g} ms"
            lines.append(f"{param['hint']}: {param['default_s']*1000:g} ms "
                         f"({param['min_s']*1000:g} ms to {upper})")
        lines += ['', 'Default timing, metadata and Cartesian grid checks passed.',
                  'Not approved for acquisition. Simulation and hardware are not checked.', '',
                  f"Template SHA256: {record['id']}"]
        self.details.setPlainText('\n'.join(lines))

    def import_clicked(self):
        source, _ = QFileDialog.getOpenFileName(self, 'Import Pulseq template', '', 'Pulseq (*.seq)')
        if source:
            self.start_import(source)

    def start_import(self, source):
        if self._worker is not None:
            return
        self._worker = _ImportWorker(self.library, source, self)
        self._worker.succeeded.connect(self._import_succeeded)
        self._worker.failed.connect(self._import_failed)
        self._worker.finished.connect(self._import_finished)
        self.importButton.setEnabled(False)
        self.refreshButton.setEnabled(False)
        self.deleteButton.setEnabled(False)
        self.closeButton.setEnabled(False)
        self.statusLabel.setText('Validating template...')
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
        self.refreshButton.setEnabled(True)
        self.closeButton.setEnabled(True)
        self._selection_changed()

    def delete_clicked(self):
        template_id = self.selected_id()
        if not template_id or self._worker is not None:
            return
        reply = QMessageBox.question(self, 'Remove template',
                                     'Remove this library copy? The original .seq and scans are not deleted.',
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            try:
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
