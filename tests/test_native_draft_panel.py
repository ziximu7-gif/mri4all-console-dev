"""Qt control-level regression of the embedded Native scan parameter form."""
import os
from copy import deepcopy

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5.QtWidgets')
from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QLineEdit

from common import task
from common.constants import mri4all_files
from sequence_backend import pypulseqpp_adapter as native
from services.ui.native_draft_panel import NativeDraftPanel
from test_native_draft_edit import EXAM, _draft
from test_native_scan_draft import queue_root
from test_native_sequence_library import catalogue


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_embedded_fields_apply_and_reload(app, catalogue, queue_root, tmp_path, monkeypatch):
    library, _, defaults = catalogue
    describe = native.describe
    def describe_display(name):
        schema = deepcopy(describe(name))
        for row in schema['parameters']:
            if row['id'] in ('te', 'tr'):
                row.update(display_unit='ms', display_scale=1000.)
        return schema
    monkeypatch.setattr(native, 'describe', describe_display)
    folder, _, _, _, _, _ = _draft(library, queue_root, tmp_path)
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        fields = panel.parameter_inputs
        assert isinstance(fields['tr'], QLineEdit) and fields['tr'].text() == '250'
        assert isinstance(fields['n_x'], QLineEdit)
        assert fields['n_dummy'].text() == 'Auto'
        assert isinstance(fields['volume_output'], QComboBox)
        assert isinstance(fields['mode'], QComboBox)
        assert panel.findChild(QCheckBox, 'nativeAdvancedParameters') is not None
        assert panel.values() == defaults
        fields['n_x'].setText('64.5')
        panel.apply_clicked()
        assert 'Rejected:' in panel.status.text()
        assert task.read_task(folder).parameters == defaults
        panel.reload_clicked()
        fields['tr'].setText('251')
        assert panel.values()['tr'] == .251
        assert task.read_task(folder).parameters['tr'] == .25  # not applied yet
        panel.apply_clicked()
        assert 'Applied and saved' in panel.status.text(), panel.status.text()
        assert panel.bundle['compilation_mode'] == 'soft_delay'
        assert task.read_task(folder).parameters['tr'] == .251
        fields['tr'].setText('250')
        panel.reload_clicked()
        assert fields['tr'].text() == '251'
        assert not (folder / mri4all_files.PREPARED).exists()
    finally:
        panel.close()


def test_scheduled_panel_read_only(app, catalogue, queue_root, tmp_path):
    library, _, _ = catalogue
    folder, _, _, _, _, _ = _draft(library, queue_root, tmp_path)
    (folder / mri4all_files.PREPARED).touch()
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        assert panel.revision is None
        assert not panel.apply_button.isEnabled()
        assert all(not field.isEnabled() for field in panel.parameter_inputs.values())
    finally:
        panel.close()


def test_compact_layout_resizes_without_resetting_parameters(app, catalogue, queue_root, tmp_path):
    library, _, defaults = catalogue
    folder, _, _, _, _, _ = _draft(library, queue_root, tmp_path)
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        fields = dict(panel.parameter_inputs)
        main, advanced = panel._parameter_grids
        toggle = panel.findChild(QCheckBox, 'nativeAdvancedParameters')
        fields['n_x'].setText('64')
        fields['mode'].setCurrentIndex(fields['mode'].findData('test'))
        toggle.setChecked(True)
        panel.show()
        for width, columns in ((1320, 4), (960, 3), (680, 2), (400, 1), (1320, 4)):
            panel.resize(width, 600)
            # Layout requests and the coalesced viewport resize timer are queued.
            for _ in range(5):
                app.processEvents()
            assert main.columns == columns, (width, main.columns, panel._parameter_scroll.viewport().width())
            te_pos = main.grid.getItemPosition(main.grid.indexOf(fields['te'].parentWidget()))
            tr_pos = main.grid.getItemPosition(main.grid.indexOf(fields['tr'].parentWidget()))
            if columns > 1:
                assert te_pos[0] == tr_pos[0] and tr_pos[1] == te_pos[1] + 1
            else:
                assert te_pos[0] != tr_pos[0]
            assert all(panel.parameter_inputs[key] is field for key, field in fields.items())
            assert panel.values() == dict(defaults, n_x=64, mode='test')
            assert fields['n_x'].width() <= 112
            assert fields['mode'].width() <= 144
            assert not advanced.isHidden()
            assert panel.apply_button.isVisible() and panel.reload_button.isVisible()
            assert panel.apply_button.geometry().right() < panel.reload_button.geometry().left()
            assert panel.reload_button.geometry().right() < panel.width()
            assert not panel._parameter_scroll.horizontalScrollBar().isVisible()
        toggle.setChecked(False)
        assert advanced.isHidden()
        assert panel.values() == dict(defaults, n_x=64, mode='test')
        assert task.read_task(folder).parameters == defaults  # reflow is never a commit
    finally:
        panel.close()


def test_run_koma_requires_applied_parameters(app, catalogue, queue_root, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QDialog
    from common import native_koma as scheduling
    from sequence_backend import native_koma as admission
    library, _, _ = catalogue
    folder, _, _, _, _, _ = _draft(library, queue_root, tmp_path)
    # This UI test intentionally isolates the profile check, not the scheduler.
    monkeypatch.setattr(admission, 'check_profile', lambda bundle: None)
    monkeypatch.setattr(scheduling, 'check_profile', lambda bundle: None)
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        assert panel.run_button.isEnabled()
        original = panel.parameter_inputs['tr'].text()
        panel.parameter_inputs['tr'].setText('0.251')
        assert not panel.run_button.isEnabled()
        panel.parameter_inputs['tr'].setText(original)
        assert panel.run_button.isEnabled()
        monkeypatch.setattr(QDialog, 'exec_', lambda self: QDialog.Accepted)
        panel.run_koma_clicked()
        scan = task.read_task(folder)
        assert scan.native_bundle.status == 'koma_queued'
        assert scan.native_bundle.koma_preview == scheduling.default_native_koma_options()
        assert (folder / mri4all_files.PREPARED).exists()
        assert not panel.run_button.isEnabled() and not panel.apply_button.isEnabled()
    finally:
        panel.close()


def test_failed_constructor_leaves_no_child_during_queue_move(app, catalogue, queue_root, tmp_path, monkeypatch):
    """The exact failure in C3.1: scan.json read, then the directory moves."""
    from PyQt5.QtWidgets import QWidget
    library, _, _ = catalogue
    folder, scan, bundle, _, _, _ = _draft(library, queue_root, tmp_path)
    parent = QWidget()
    moved = tmp_path / 'moved-acquisition' / folder.name
    moved.parent.mkdir()
    original = task.read_native_draft

    def move_before_bundle_read(path, saved):
        folder.rename(moved)
        return original(path, saved)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(task, 'read_native_draft', move_before_bundle_read)
            with pytest.raises(ValueError):
                NativeDraftPanel(library, folder, exam_id=EXAM, parent=parent)
        assert parent.findChild(NativeDraftPanel) is None
        assert not folder.exists()
        assert task.read_native_draft(moved, scan) == bundle
        # Opening the moved task succeeds; a task outside QUEUE_ACQ is read-only.
        recovered = NativeDraftPanel(library, moved, exam_id=EXAM, parent=parent)
        assert recovered.scan_id == scan.id
        assert recovered.bundle == bundle
        assert not recovered.apply_button.isEnabled()
        assert not recovered.run_button.isEnabled()
    finally:
        parent.close()


def test_failed_reload_invalidates_cache_and_recovers(app, catalogue, queue_root, tmp_path, monkeypatch):
    library, _, _ = catalogue
    folder, scan, bundle, _, _, _ = _draft(library, queue_root, tmp_path)
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        assert panel.matches_scan(folder, scan)
        def fail(*args):
            raise ValueError('Missing or invalid bundle directory: soft_delay')
        with monkeypatch.context() as patch:
            patch.setattr(task, 'read_native_draft', fail)
            panel.reload_clicked()
            assert 'soft_delay' in panel.status.text()
            assert not panel.matches_scan(folder, scan)
            assert not panel.run_button.isEnabled()
            assert not panel.apply_button.isEnabled()
        panel.reload_clicked()
        assert panel.matches_scan(folder, scan)
        assert panel.bundle == bundle
        assert panel.apply_button.isEnabled()
    finally:
        panel.close()


def test_panel_cache_preserves_inputs_only_for_same_scan_and_bundle(app, catalogue, queue_root, tmp_path):
    library, _, _ = catalogue
    folder, scan, _, _, _, _ = _draft(library, queue_root, tmp_path)
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        panel.parameter_inputs['n_x'].setText('64')
        assert panel.matches_scan(folder, scan)
        assert panel.parameter_inputs['n_x'].text() == '64'
        changed = scan.model_copy(deep=True)
        changed.native_bundle.status = 'koma_queued'
        assert not panel.matches_scan(folder, changed)
        changed = scan.model_copy(deep=True)
        changed.native_bundle.bundle_id = '0' * 64
        assert not panel.matches_scan(folder, changed)
        assert not panel.matches_scan(tmp_path / 'different-location', scan)
        assert not panel.matches_scan(folder, None)
    finally:
        panel.close()


def test_failed_panel_reports_timeout(app, catalogue, queue_root, tmp_path):
    from common import native_koma as scheduling
    from common.koma_preview import KomaPreviewOptions
    library, _, _ = catalogue
    folder, _, _, _, _, _ = _draft(library, queue_root, tmp_path)
    scan = task.read_task(folder)
    scan.native_bundle.status = 'koma_failed'
    scan.native_bundle.koma_preview = KomaPreviewOptions(threads=1, timeout_s=90, sampling='lattice')
    scan.other[scheduling.FAILURE_KEY] = dict(reason='timeout', error_type='TimeoutError',
        message='Koma CPU preview exceeded 90 s', elapsed_s=91.0, timeout_s=90,
        worker_log='rawdata-koma-failed.log')
    assert task.write_task(folder, scan)
    (folder / 'rawdata-koma-failed.log').write_text('Synthetic log')
    panel = NativeDraftPanel(library, folder, exam_id=EXAM)
    try:
        text = panel.status.text()
        assert 'timeout 90 s' in text and 'TimeoutError' in text and 'Elapsed: 91.0 s' in text
        assert 'rawdata-koma-failed.log' in text
        assert not panel.apply_button.isEnabled() and not panel.run_button.isEnabled()
    finally:
        panel.close()
