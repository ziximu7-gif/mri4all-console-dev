"""Native official PyPulseq and Qt tests, strictly offline."""
import hashlib
import json
from pathlib import Path
import socket

import pytest

from sequence_backend import fid_profile as fid, t510_fid
from sequence_backend.library import SequenceLibrary
from sequence_backend.registry import ImportRejected, official_pypulseq
from sequence_backend.snapshot import FILES, prepare_snapshot, read_snapshot


@pytest.fixture(autouse=True)
def no_board(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected network access in offline FID tests')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def independent_fid(path, *, use='excitation', extra_rf=False, gradient=False, imaging=False):
    pp = official_pypulseq()
    opts = pp.Opts(grad_raster_time=10e-6, block_duration_raster=10e-6,
                   rf_raster_time=1e-6, adc_raster_time=125e-9,
                   rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    seq = pp.Sequence(system=opts)
    seq.set_definition('Name', 'External rectangular experiment')
    if imaging:
        seq.set_definition('FOV', [.2,.2,.01])
    rf = pp.make_block_pulse(flip_angle=2*3.141592653589793*250*20e-6,
                             duration=20e-6, delay=30e-6, freq_offset=1200,
                             phase_offset=.25, use=use, system=opts)
    seq.add_block(pp.make_delay(20e-6))
    seq.add_block(rf)
    if extra_rf:
        seq.add_block(rf)
    if gradient:
        seq.add_block(pp.make_trapezoid(channel='x', amplitude=1000, rise_time=10e-6,
                                        flat_time=20e-6, fall_time=10e-6, system=opts))
    seq.add_block(pp.make_delay(100e-6))
    seq.add_block(pp.make_adc(num_samples=64, dwell=20e-6, delay=10e-6,
                              freq_offset=-300, phase_offset=.5, system=opts))
    seq.add_block(pp.make_delay(40e-6))
    ok, errors = seq.check_timing()
    assert ok, errors
    seq.write(str(path), create_signature=True, remove_duplicates=False)
    return path


@pytest.fixture
def sources(tmp_path):
    return [t510_fid.generate(tmp_path/'first.seq'), independent_fid(tmp_path/'second.seq')]


def test_two_imports_two_presets_and_actual_execution(sources, tmp_path):
    library = SequenceLibrary(tmp_path/'library')
    entries = [library.import_template(p) for p in sources]
    assert entries[0]['id'] != entries[1]['id']
    assert all(fid.is_fid(e) and 'metadata' not in e and 'default_grid' not in e for e in entries)
    originals = [p.read_bytes() for p in sources]
    assert entries[0]['default_observed']['rf_duration_s'] == pytest.approx(10e-6)
    assert entries[1]['default_observed']['rf_duration_s'] == pytest.approx(20e-6)
    assert entries[1]['default_observed']['rf_start_s'] == pytest.approx(50e-6)
    changes = [{'rf_duration_s':20e-6, 'rf_amplitude_hz':200, 'rf_adc_delay_s':180e-6,
                'adc_samples':256, 'adc_dwell_s':25e-6},
               {'rf_duration_s':30e-6, 'rf_amplitude_hz':375, 'rf_phase_rad':.75,
                'rf_frequency_hz':1500, 'adc_samples':80, 'adc_dwell_s':25e-6}]
    snapshots = []
    for i, (entry, request) in enumerate(zip(entries, changes)):
        tid = entry['id']
        preset_a = library.save_protocol(tid, 'Default preset', {})
        preset_b = library.save_protocol(tid, 'Edited preset', request)
        fresh = SequenceLibrary(library.root)
        assert fresh.get_protocol(tid, preset_a['id']) == preset_a
        assert fresh.get_protocol(tid, preset_b['id']) == preset_b
        assert preset_a['validation']['execution_sha256'] != preset_b['validation']['execution_sha256']
        target = tmp_path/f'export-{i}'
        saved = prepare_snapshot(fresh, tid, preset_b['id'], target)
        assert saved == read_snapshot(target)
        assert saved['profile'] == fid.PROFILE
        assert set(p.name for p in target.iterdir()) == set(FILES)
        assert (target/'template.seq').read_bytes() == originals[i] == sources[i].read_bytes()
        audit = fid.audit_file(target/'execution.seq', signed=True)
        assert audit['sha256'] == hashlib.sha256((target/'execution.seq').read_bytes()).hexdigest()
        assert audit['sha256'] == saved['execution_sha256'] == preset_b['validation']['execution_sha256']
        assert audit['observed'] == saved['validation']['observed_values']
        for k, v in request.items():
            assert audit['values'][k] == pytest.approx(v, abs=1e-12)
        assert saved['validation']['backend_admission'] == 'offline_only'
        snapshots.append(target)
    assert snapshots[0].joinpath('execution.seq').read_bytes() != snapshots[1].joinpath('execution.seq').read_bytes()
    assert fid.audit_file(snapshots[1]/'execution.seq')['observed']['adc_frequency_hz'] == -300
    assert fid.audit_file(snapshots[1]/'execution.seq')['observed']['adc_phase_rad'] == .5
    assert fid.audit_file(snapshots[1]/'execution.seq')['observed']['rf_start_s'] == pytest.approx(50e-6)


@pytest.mark.parametrize('kwargs', [{'use':'refocusing'}, {'extra_rf':True}, {'gradient':True}, {'imaging':True}])
def test_wrong_profile_rejected(tmp_path, kwargs):
    source = independent_fid(tmp_path/'fid.seq', **kwargs)
    library = SequenceLibrary(tmp_path/'library')
    with pytest.raises(ImportRejected):
        library.import_template(source)
    assert library.list() == []


def test_signature_and_snapshot_tampering(sources, tmp_path):
    source = sources[1]
    bad = tmp_path/'wrong.seq'
    bad.write_bytes(source.read_bytes().replace(b'External rectangular experiment', b'Modified rectangular experiment'))
    library = SequenceLibrary(tmp_path/'library')
    with pytest.raises(ImportRejected, match='signature mismatch'):
        library.import_template(bad)
    entry = library.import_template(source)
    tid = entry['id']
    for values in ({'adc_samples':True}, {'adc_samples':12.5}, {'adc_dwell_s':21.001e-6},
                   {'rf_start_s':0}, {'rf_amplitude_hz':float('nan')}):
        with pytest.raises(ImportRejected):
            library.save_protocol(tid, 'Bad', values)
    assert library.list_protocols(tid) == []
    preset = library.save_protocol(tid, 'Valid', {})
    target = tmp_path/'export'
    prepare_snapshot(library, tid, preset['id'], target)
    path = target/'validation.json'
    report = json.loads(path.read_text())
    report['observed_values']['rf_amplitude_hz'] += 1
    path.write_text(json.dumps(report))
    with pytest.raises(ImportRejected):
        read_snapshot(target)


@pytest.fixture(scope='module')
def app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def finish(widget, app):
    from PyQt5.QtCore import QEventLoop, QTimer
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


def test_real_protocol_editor_browser_export(app, sources, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog, QMessageBox
    from services.ui.protocolbrowser import ProtocolBrowser
    from services.ui.protocol_editor import ProtocolEditor

    failures = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: failures.append(args[-1]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: failures.append(args[-1]))
    library = SequenceLibrary(tmp_path/'library')
    browser = ProtocolBrowser(library=library, snapshot_destination=tmp_path/'never-queue')
    for source in sources:
        browser.start_import(str(source))
        finish(browser, app)
    assert not failures, failures
    assert browser.treeWidget.topLevelItemCount() == 2
    entry = library.import_template(sources[1])
    tid = entry['id']
    editor = ProtocolEditor(library, tid)
    assert editor.values()['adc_samples'] == 64
    assert 'ADC start' in editor.result.toPlainText()
    editor.parameter_inputs['rf_duration_s'].setText('30')
    editor.parameter_inputs['adc_samples'].setText('80')
    editor.parameter_inputs['adc_dwell_s'].setText('25')
    editor.name_edit.setText('GUI FID')
    editor.validate_clicked()
    finish(editor, app)
    assert editor.last_validation is not None, editor.result.toPlainText()
    assert 'Signed file and actual RF/ADC events verified' in editor.result.toPlainText()
    editor.save_clicked()
    finish(editor, app)
    assert editor.saved_protocol is not None, editor.result.toPlainText()
    pid = editor.saved_protocol['id']
    editor.close()
    reopened = ProtocolEditor(SequenceLibrary(library.root), tid, pid)
    assert reopened.values()['adc_samples'] == 80
    reopened.parameter_inputs['rf_amplitude_hz'].setText('375')
    reopened.save_clicked()
    finish(reopened, app)
    assert reopened.saved_protocol['parameter_values']['rf_amplitude_hz'] == 375
    reopened.close()
    assert browser.refresh(tid, pid)
    assert browser.insertButton.isEnabled()
    assert 'Export offline snapshot' in browser.insertButton.text()
    assert 'Non-imaging' in browser.details.toPlainText()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(tmp_path))
    browser.insert_clicked()
    finish(browser, app)
    exports = list(tmp_path.glob('fid-execution-*'))
    assert len(exports) == 1 and not failures, failures
    assert browser.prepared_snapshot is None
    assert not (tmp_path/'never-queue').exists()
    report = read_snapshot(exports[0])
    assert report['parameter_values']['rf_amplitude_hz'] == 375
    assert fid.audit_file(exports[0]/'execution.seq')['values']['adc_samples'] == 80
    browser.close()
