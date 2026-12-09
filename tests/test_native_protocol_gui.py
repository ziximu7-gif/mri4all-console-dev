"""Headless Qt Native browser/editor regression, including the real provider."""
import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

# This module creates only ordinary Qt widgets, not an OpenGL viewer.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5.QtWidgets')
from PyQt5.QtCore import QEventLoop, QTimer
from PyQt5.QtWidgets import QApplication, QComboBox, QInputDialog, QMessageBox

from sequence_backend import parameter_schema as typed, pypulseqpp_adapter as native
from sequence_backend.library import NATIVE_ENTRY_KIND, SequenceLibrary
from services.ui.protocol_editor import ProtocolEditor
from services.ui.protocolbrowser import ProtocolBrowser
from test_native_sequence_library import catalogue


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def messages(monkeypatch):
    failures = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: failures.append(str(args[-1])))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: failures.append(str(args[-1])))
    return failures


def finish(widget, app):
    worker = widget._worker
    assert worker is not None
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(30000, loop.quit)
    if widget._worker is not None:
        loop.exec_()
    if widget._worker is not None:
        worker.wait()
        app.processEvents()
    assert widget._worker is None


def test_add_native_save_and_queue_guard(app, catalogue, messages, monkeypatch, tmp_path):
    library, calls, defaults = catalogue
    destination = tmp_path / 'never-queue'
    browser = ProtocolBrowser(library=library, snapshot_destination=destination)
    assert browser.treeWidget.topLevelItemCount() == 0
    assert browser.nativeButton.isEnabled()
    choices = []

    def select(*args):
        choices.extend(args[3])
        return 'gre2D_sequence', True

    monkeypatch.setattr(QInputDialog, 'getItem', select)
    browser.nativeButton.click()
    assert not browser.nativeButton.isEnabled()
    assert not browser.importButton.isEnabled()
    finish(browser, app)
    assert not messages, messages
    assert choices == sorted(native.list_sequences(), key=str.casefold)
    assert browser.nativeButton.isEnabled()
    assert browser.treeWidget.topLevelItemCount() == 1
    tid = browser.selected_id()
    assert 'PyPulseqPP' in browser.details.toPlainText()
    editor = ProtocolEditor(library, tid)
    assert editor.values() == defaults
    editor.parameter_inputs['tr'].setText('0.251')  # synthetic schema uses seconds
    editor.name_edit.setText('GUI GRE 251')
    editor.validate_clicked()
    finish(editor, app)
    assert editor.last_validation['compilation_mode'] == 'soft_delay'
    assert 'Soft Delay equivalence: passed' in editor.result.toPlainText()
    editor.save_clicked()
    finish(editor, app)
    assert editor.saved_protocol is not None
    pid = editor.saved_protocol['id']
    editor.close()
    reopened = ProtocolEditor(SequenceLibrary(library.root), tid, pid)
    assert reopened.values()['tr'] == 0.251
    reopened.close()
    assert browser.refresh(tid, pid)
    assert not browser.insertButton.isEnabled()
    assert 'Native queue unavailable' in browser.insertButton.text()
    assert 'Compilation: soft_delay' in browser.details.toPlainText()
    browser.insert_clicked()  # direct calls must also fail closed
    assert browser._worker is None
    assert browser.prepared_snapshot is None
    assert not destination.exists()
    assert not messages, messages
    browser.close()


def test_typed_controls_preserve_auto_and_literal_none(app, catalogue):
    library, _, defaults = catalogue
    tid = library.import_native('gre2D_sequence')['id']
    editor = ProtocolEditor(library, tid)
    fields = editor.parameter_inputs
    assert isinstance(fields['volume_output'], QComboBox)
    assert isinstance(fields['mode'], QComboBox)
    assert fields['mode'].currentData() == 'none'
    assert fields['n_dummy'].text() == 'Auto'
    fields['n_x'].setText('64')
    fields['n_dummy'].setText('4')
    fields['volume_output'].setCurrentIndex(fields['volume_output'].findData(True))
    fields['mode'].setCurrentIndex(fields['mode'].findData('test'))
    values = editor.values()
    assert type(values['n_x']) is int and values['n_x'] == 64
    assert values['n_dummy'] == 4
    assert values['volume_output'] is True and values['mode'] == 'test'
    fields['n_x'].setText('3.5')
    editor.validate_clicked()
    assert editor._worker is None and 'Rejected:' in editor.result.toPlainText()
    editor.reset_defaults()
    assert editor.values() == defaults
    assert editor.last_validation is None
    editor.close()


def test_untouched_canonical_numbers_and_optional_choice(app):
    precise = .123456789012345
    rows = [typed.field('precise', 'precise', 's', precise, display_unit='ms', display_scale=1000),
            typed.field('mode', 'mode', '', None, kind='string', optional=True, choices=('none', 'test'))]
    record = dict(id='test', name='Test', entry_kind=NATIVE_ENTRY_KIND, parameters=rows,
                  default_generation=dict(files=[], duration_s=1))
    library = SimpleNamespace(get=lambda tid: deepcopy(record))
    editor = ProtocolEditor(library, 'test')
    assert editor.values() == {'precise': precise, 'mode': None}
    mode = editor.parameter_inputs['mode']
    mode.setCurrentIndex(mode.findData('none'))
    assert editor.values()['mode'] == 'none'
    editor.parameter_inputs['precise'].setText('125')
    assert editor.values()['precise'] == .125
    editor.reset_defaults()
    assert editor.values() == {'precise': precise, 'mode': None}
    editor.close()


def test_native_import_cancel_and_failure_restore_controls(app, catalogue, messages, monkeypatch):
    library, calls, _ = catalogue
    browser = ProtocolBrowser(library=library)
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *args: ('', False))
    browser.nativeButton.click()
    assert browser._worker is None and not calls

    def reject(name):
        raise ValueError('synthetic generator rejection')

    monkeypatch.setattr(library, 'import_native', reject)
    browser.start_native_import('gre2D_sequence')
    finish(browser, app)
    assert len(messages) == 1 and 'synthetic generator rejection' in messages[0]
    assert browser.nativeButton.isEnabled() and browser.importButton.isEnabled()
    assert browser.treeWidget.isEnabled() and browser.closeButton.isEnabled()
    assert browser.treeWidget.topLevelItemCount() == 0
    browser.close()


def test_real_gre2d_gui_protocol(app, messages, tmp_path):
    pytest.importorskip('pypulseqpp')
    library = SequenceLibrary(tmp_path / 'library')
    browser = ProtocolBrowser(library=library, snapshot_destination=tmp_path / 'never-queue')
    browser.start_native_import('gre2D_sequence')
    finish(browser, app)
    assert not messages, messages
    tid = browser.selected_id()
    assert tid is not None
    editor = ProtocolEditor(library, tid)
    assert editor.values() == native.default_values('gre2D_sequence')
    editor.parameter_inputs['tr'].setText('251')  # real display unit: ms
    assert editor.values()['tr'] == .251
    editor.name_edit.setText('Native GUI GRE 251')
    editor.validate_clicked()
    finish(editor, app)
    assert editor.last_validation is not None, editor.result.toPlainText()
    assert editor.last_validation['compilation_mode'] == 'soft_delay'
    assert editor.last_validation['verification']['soft_delay_equivalence'] == 'passed'
    assert 'TR measured: 251 ms' in editor.result.toPlainText()
    editor.save_clicked()
    finish(editor, app)
    assert editor.saved_protocol is not None, editor.result.toPlainText()
    pid = editor.saved_protocol['id']
    assert library.get_protocol(tid, pid)['parameter_values']['tr'] == .251
    editor.close()
    assert browser.refresh(tid, pid)
    assert 'Reconstruction metadata: blocked' in browser.details.toPlainText()
    assert not browser.insertButton.isEnabled()
    assert not (tmp_path / 'never-queue').exists()
    assert not messages, messages
    browser.close()


def test_export_native_bundle_keeps_queue_closed(app, catalogue, messages, monkeypatch, tmp_path):
    from PyQt5.QtWidgets import QFileDialog
    from sequence_backend.snapshot import read_bundle

    library, _, _ = catalogue
    entry = library.import_native('test_chain')
    tid = entry['id']
    preset = library.save_protocol(tid, 'Chain', {})
    pid = preset['id']
    browser = ProtocolBrowser(library=library, snapshot_destination=tmp_path / 'never-queue')
    assert browser.refresh(tid)
    assert not browser.exportBundleButton.isEnabled()
    assert browser.refresh(tid, pid)
    assert browser.exportBundleButton.isEnabled()
    assert not browser.insertButton.isEnabled()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: '')
    browser.export_bundle_clicked()
    assert browser._worker is None
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(tmp_path))
    browser.export_bundle_clicked()
    assert browser._worker is not None
    assert not browser.exportBundleButton.isEnabled()
    finish(browser, app)
    target = tmp_path / ('native-bundle-' + pid)
    report = read_bundle(target)
    assert report['protocol_id'] == pid and len(report['execution_files']) == 2
    assert browser.exportBundleButton.isEnabled()
    assert str(target) in browser.statusLabel.text()
    assert not messages, messages
    assert browser.prepared_snapshot is None
    assert not (tmp_path / 'never-queue').exists()
    # Same stable name: refuse overwrite, restore controls.
    browser.export_bundle_clicked()
    finish(browser, app)
    assert len(messages) == 1 and 'new bundle directory' in messages[0]
    assert read_bundle(target) == report
    assert browser.exportBundleButton.isEnabled()
    assert browser.prepared_snapshot is None
    browser.close()


def test_exam_browser_add_default_native_draft(app, catalogue, messages, tmp_path):
    from sequence_backend.snapshot import read_bundle

    library, _, defaults = catalogue
    tid = library.import_native('test_chain')['id']
    dest = tmp_path / 'exam-draft'
    browser = ProtocolBrowser(library=library, snapshot_destination=dest,
                              allow_native_drafts=True)
    assert browser.refresh(tid)
    assert browser.selected_protocol_id() is None
    assert browser.insertButton.isEnabled()
    assert browser.insertButton.text() == 'Add Native draft'
    browser.insertButton.click()
    finish(browser, app)
    assert not messages, messages
    assert browser.prepared_snapshot == dest
    assert browser.prepared_bundle == read_bundle(dest)
    assert browser.prepared_bundle['parameter_values'] == defaults
    assert len(browser.prepared_bundle['execution_files']) == 2
    assert library.list_protocols(tid) == []
    browser.close()


def test_exam_browser_add_saved_native_draft(app, catalogue, messages, tmp_path):
    from sequence_backend.snapshot import read_bundle

    library, _, _ = catalogue
    tid = library.import_native('gre2D_sequence')['id']
    preset = library.save_protocol(tid, 'GRE TR251', {'tr': .251})
    dest = tmp_path / 'exam-draft'
    browser = ProtocolBrowser(library=library, snapshot_destination=dest,
                              allow_native_drafts=True)
    assert browser.refresh(tid, preset['id'])
    assert browser.insertButton.isEnabled()
    browser.insert_clicked()
    finish(browser, app)
    assert not messages, messages
    assert browser.prepared_bundle == read_bundle(dest)
    assert browser.prepared_bundle['parameter_values']['tr'] == .251
    assert library.get_protocol(tid, preset['id']) == preset
    browser.close()
