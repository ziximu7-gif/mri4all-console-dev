"""Actual library integration; a tiny physically specified GRE test fixture.

This test is not a scanner sequence design or a device approval.
"""
import pytest

from sequence_backend.library import SequenceLibrary
from sequence_backend.registry import ImportRejected, official_pypulseq
from sequence_backend.soft_delay import materialize, provider


@pytest.fixture
def gre_template(tmp_path, request):
    pp = official_pypulseq()
    # Import the provider first: it changes PyPulseq global defaults.
    provider()

    # Explicit fixture settings, independent of global defaults.
    system = pp.Opts(
        grad_raster_time=10e-6,
        block_duration_raster=10e-6,
        rf_raster_time=1e-6,
        adc_raster_time=100e-9,
        rf_dead_time=0,
        rf_ringdown_time=0,
        adc_dead_time=0,
        max_grad=40,
        grad_unit='mT/m',
        max_slew=170,
        slew_unit='T/m/s',
    )

    seq = pp.Sequence(system=system)
    read_axis, phase_axis = {'axial': ('x','y'), 'coronal': ('x','z'),
                            'sagittal': ('y','z')}[getattr(request, 'param', 'axial')]
    rf = pp.make_block_pulse(flip_angle=.25, duration=100e-6, use='excitation', system=system)
    gx_pre = pp.make_trapezoid(channel=read_axis, amplitude=-81250, rise_time=50e-6,
                              flat_time=150e-6, fall_time=50e-6, system=system)
    gy_pre = pp.make_trapezoid(channel=phase_axis, amplitude=-25000, rise_time=50e-6,
                              flat_time=150e-6, fall_time=50e-6, system=system)
    gx = pp.make_trapezoid(channel=read_axis, amplitude=250000, rise_time=50e-6,
                          flat_time=80e-6, fall_time=50e-6, system=system)
    adc = pp.make_adc(num_samples=4, dwell=20e-6, delay=50e-6, system=system)
    # kx = [-7.5, -2.5, 2.5, 7.5], ky = [-5, 0] cycles/m.
    # RF center at 50 us, readout zero crossing 90 us into ADC block.
    # TE = 390 us + d1; d1+d2=610 us; TR=1140 us+d3.
    for lin in range(2):
        seq.add_block(rf)
        seq.add_block(gx_pre, *([gy_pre] if lin == 0 else []))
        seq.add_block(pp.make_soft_delay('TE', numID=0, offset=-390e-6,
                                        factor=1, default_duration=200e-6))
        seq.add_block(gx, adc, pp.make_label('LIN', 'SET', lin))
        seq.add_block(pp.make_soft_delay('TE', numID=0, offset=1e-3,
                                        factor=-1, default_duration=410e-6))
        seq.add_block(pp.make_soft_delay('TR', numID=1, offset=-1140e-6,
                                        factor=1, default_duration=860e-6))
    for key, value in {'Name':'library_test_gre', 'FOV':[.2,.2,.01],
                       'ReconMatrix':[4,2,1], 'EncodedMatrix':[4,2,1],
                       'EncodedFOV':[.2,.2,.01], 'ReadoutOversamplingFactor':1,
                       'TrajectoryType':'cartesian', 'TE':590e-6, 'TR':2e-3}.items():
        seq.set_definition(key, value)
    ok, errors = seq.check_timing()
    assert ok, errors
    source = tmp_path / 'template.seq'
    seq.write(str(source), create_signature=True, remove_duplicates=False)
    return source


def test_real_template_admission(gre_template, tmp_path):
    source = gre_template
    data = source.read_bytes()
    library = SequenceLibrary(tmp_path / 'library')
    entry = library.import_template(source)
    assert entry['metadata']['recon_matrix'] == [4,2,1]
    assert entry['default_grid']['readout_center_convention'] == 'symmetric_center'
    assert entry['default_materialization']['physical_timing_s'] == pytest.approx({'TE':590e-6, 'TR':2e-3}, abs=1e-9)
    assert entry['verification']['hardware'] == 'not_checked'
    assert source.read_bytes() == library.template_path(entry['id']).read_bytes() == data
    assert SequenceLibrary(library.root).list() == [entry]


def test_real_fixed_file_rejected(gre_template, tmp_path):
    output = tmp_path / 'fixed'
    materialize(gre_template, output, {})
    library = SequenceLibrary(tmp_path / 'library')
    with pytest.raises(ImportRejected, match='No Soft Delay extension'):
        library.import_template(output / 'execution_candidate.seq')
    assert library.list() == []


@pytest.fixture(scope='module')
def app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_protocol_browser_import_and_remove(app, gre_template, tmp_path, monkeypatch):
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QMessageBox
    from services.ui.protocolbrowser import ProtocolBrowser

    library = SequenceLibrary(tmp_path / 'library')
    browser = ProtocolBrowser(library=library)
    assert browser.treeWidget.topLevelItemCount() == 0
    assert not browser.deleteButton.isEnabled()
    failures = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: failures.append(args[-1]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: failures.append(args[-1]))
    browser.start_import(str(gre_template))
    worker = browser._worker
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(30000, loop.quit)
    if browser._worker is not None:
        loop.exec_()
    # Do not destroy a QThread while running even if the test times out.
    if browser._worker is not None:
        worker.wait()
        app.processEvents()
    assert not failures, failures
    assert browser._worker is None
    assert browser.treeWidget.topLevelItemCount() == 1
    assert browser.deleteButton.isEnabled()
    assert 'library_test_gre' in browser.details.toPlainText()
    assert 'Not approved for acquisition' in browser.details.toPlainText()
    # Reopen the same persistent library, as after restarting the application.
    reopened = ProtocolBrowser(library=SequenceLibrary(library.root))
    assert reopened.treeWidget.topLevelItemCount() == 1
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.Yes)
    reopened.delete_clicked()
    assert reopened.treeWidget.topLevelItemCount() == 0
    assert gre_template.exists()
    assert library.list() == []
    browser.close()
    reopened.close()


def test_edited_real_protocol(gre_template, tmp_path):
    library = SequenceLibrary(tmp_path / 'library')
    entry = library.import_template(gre_template)
    tid = entry['id']
    original = gre_template.read_bytes()
    values = {'TE': .0007, 'TR': .003}
    output = tmp_path / 'edited'
    report = library.prepare_execution(tid, values, output)
    assert report['physical_timing_s'] == pytest.approx(values, abs=1e-9)
    assert report['duration_s'] == pytest.approx(.006, abs=1e-9)
    assert report['grid']['status'] == 'passed_grid_only'
    saved = library.save_protocol(tid, 'Edited GRE', values)
    assert SequenceLibrary(library.root).get_protocol(tid, saved['id']) == saved
    assert saved['validation']['execution_sha256'] == report['execution_sha256']
    assert gre_template.read_bytes() == library.template_path(tid).read_bytes() == original
    with pytest.raises(ImportRejected):
        library.save_protocol(tid, 'Invalid', {'TE': .0002, 'TR': .003})
    assert library.list_protocols(tid) == [saved]


def test_protocol_editor_and_persistent_tree(app, gre_template, tmp_path, monkeypatch):
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QMessageBox
    from services.ui.protocol_editor import ProtocolEditor
    from services.ui.protocolbrowser import ProtocolBrowser

    library = SequenceLibrary(tmp_path / 'library')
    tid = library.import_template(gre_template)['id']
    editor = ProtocolEditor(library, tid)
    assert set(editor.parameter_inputs) == {'TE', 'TR'}
    assert editor.values_s() == pytest.approx({'TE': .00059, 'TR': .002})

    def finish():
        worker = editor._worker
        assert worker is not None
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        QTimer.singleShot(30000, loop.quit)
        if editor._worker is not None:
            loop.exec_()
        if editor._worker is not None:
            worker.wait()
            app.processEvents()
        assert editor._worker is None

    editor.parameter_inputs['TE'].setText('0.2')
    editor.validate_clicked()
    finish()
    assert editor.last_validation is None
    assert 'Rejected:' in editor.result.toPlainText()
    assert library.list_protocols(tid) == []
    editor.parameter_inputs['TE'].setText('0.7')
    editor.parameter_inputs['TR'].setText('3')
    editor.validate_clicked()
    finish()
    assert editor.last_validation['duration_s'] == pytest.approx(.006, abs=1e-9)
    assert 'Execution validation passed' in editor.result.toPlainText()
    editor.parameter_inputs['TR'].setText('4')
    assert editor.last_validation is None
    editor.name_edit.setText('GUI protocol')
    editor.save_clicked()
    finish()
    saved = editor.saved_protocol
    assert saved is not None and saved['parameters_s'] == pytest.approx({'TE': .0007, 'TR': .004})
    reopened = ProtocolBrowser(library=SequenceLibrary(library.root))
    parent = reopened.treeWidget.topLevelItem(0)
    assert parent.childCount() == 1
    reopened.treeWidget.setCurrentItem(parent.child(0))
    assert reopened.selected_id() == tid
    assert reopened.selected_protocol_id() == saved['id']
    assert 'GUI protocol' in reopened.details.toPlainText()
    existing = ProtocolEditor(library, tid, saved['id'])
    assert existing.values_s() == pytest.approx(saved['parameters_s'])
    existing.close()
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.Yes)
    reopened.delete_clicked()
    assert reopened.treeWidget.topLevelItem(0).childCount() == 0
    assert library.list_protocols(tid) == []
    assert library.get(tid)['id'] == tid
    reopened.close()
    editor.close()


def test_imported_scan_task_snapshot(gre_template, tmp_path, monkeypatch):
    from common import task, queue
    from common.constants import mri4all_defs, mri4all_files, mri4all_paths
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from sequence_backend.snapshot import prepare_snapshot

    library = SequenceLibrary(tmp_path / 'library')
    tid = library.import_template(gre_template)['id']
    values = {'TE': .0007, 'TR': .003}
    preset = library.save_protocol(tid, 'Draft GRE', values)
    source = tmp_path / 'snapshot'
    expected = prepare_snapshot(library, tid, preset['id'], source)
    queue_dir = tmp_path / 'acq_queue'
    queue_dir.mkdir()
    monkeypatch.setattr(mri4all_paths, 'DATA_QUEUE_ACQ', str(queue_dir))
    exam = ExamInformation(id='offline-test', scan_counter=1)
    patient, system = PatientInformation(), SystemInformation()

    def create(counter, parameters=values, sequence=mri4all_defs.IMPORTED_PULSEQ, snapshot=source):
        return task.create_task(exam.id, str(counter), counter, sequence,
                                patient, parameters, preset['name'], system, exam,
                                pulseq_snapshot=snapshot)

    name = create(1)
    assert name
    folder = queue_dir / name
    loaded = task.read_task(folder)
    assert loaded.pulseq.status == 'validated_draft'
    assert loaded.pulseq.execution_sha256 == expected['execution_sha256']
    assert task.read_imported_snapshot(folder, loaded) == expected
    assert not (folder / mri4all_files.PREPARED).exists()
    assert not task.set_task_state(str(folder), mri4all_files.PREPARED, True)
    assert queue.get_scan_ready_for_acq() == ''
    # Existing task remains usable when the source library is deleted.
    library.remove_protocol(tid, preset['id'])
    library.remove(tid)
    assert task.read_imported_snapshot(folder, task.read_task(folder)) == expected
    duplicate = create(2, snapshot=folder / 'seq')
    assert duplicate
    assert task.read_imported_snapshot(queue_dir / duplicate,
                                      task.read_task(queue_dir / duplicate)) == expected
    assert not create(3, parameters={'TE': .0008, 'TR': .003})
    assert not (queue_dir / 'offline-test#scan_3').exists()
    assert not create(4, snapshot=None)
    assert not (queue_dir / 'offline-test#scan_4').exists()
    (source / 'execution.seq').write_bytes(b'tampered')
    assert not create(5)
    assert not (queue_dir / 'offline-test#scan_5').exists()
    # Old task entry point remains available, without requiring a Pulseq snapshot.
    legacy = create(6, parameters={}, sequence='legacy_test', snapshot=None)
    assert legacy and task.read_task(queue_dir / legacy).pulseq is None
    assert task.set_task_state(str(queue_dir / legacy), mri4all_files.PREPARED, True)
    assert queue.get_scan_ready_for_acq() == legacy


def test_browser_prepares_scan_selection(app, gre_template, tmp_path):
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QDialog
    from services.ui.protocolbrowser import ProtocolBrowser
    from sequence_backend.snapshot import read_snapshot

    library = SequenceLibrary(tmp_path / 'library')
    tid = library.import_template(gre_template)['id']
    values = {'TE': .0007, 'TR': .003}
    preset = library.save_protocol(tid, 'Draft GRE', values)
    destination = tmp_path / 'selection'
    browser = ProtocolBrowser(library=library, snapshot_destination=destination)
    item = browser.treeWidget.topLevelItem(0)
    browser.treeWidget.setCurrentItem(item)
    assert not browser.insertButton.isEnabled()
    browser.treeWidget.setCurrentItem(item.child(0))
    assert browser.insertButton.isEnabled()
    browser.insert_clicked()
    worker = browser._worker
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(30000, loop.quit)
    if browser._worker is not None:
        loop.exec_()
    if browser._worker is not None:
        worker.wait()
        app.processEvents()
    assert browser._worker is None
    assert browser.result() == QDialog.Accepted
    assert browser.prepared_snapshot == destination
    snapshot = read_snapshot(destination)
    assert snapshot['protocol_id'] == preset['id']
    assert snapshot['parameters_s'] == values
    browser.close()


@pytest.mark.parametrize('gre_template,frame', [
    ('coronal', [[1,0,0],[0,0,-1],[0,1,0]]),
    ('sagittal', [[0,0,1],[1,0,0],[0,1,0]]),
], indirect=['gre_template'])
def test_oriented_template_offline_admission(gre_template, frame, tmp_path):
    import numpy as np
    from services.acq.pulseq_backend import check_profile
    from sequence_backend.trajectory import ORIENTED_PROFILE
    original = gre_template.read_bytes()
    library = SequenceLibrary(tmp_path/'oriented_library')
    entry = library.import_template(gre_template)
    assert entry['default_grid']['profile'] == ORIENTED_PROFILE
    np.testing.assert_allclose(entry['default_grid']['logical_to_scanner'],frame,atol=1e-8,rtol=0)
    report = library.prepare_execution(entry['id'], {'TE':.0007,'TR':.003},tmp_path/'oriented_execution')
    assert report['physical_timing_s'] == pytest.approx({'TE':.0007,'TR':.003},abs=1e-9)
    assert report['grid']['status'] == 'passed_grid_only'
    np.testing.assert_allclose(report['grid']['logical_to_scanner'],frame,atol=1e-8,rtol=0)
    assert original == gre_template.read_bytes() == library.template_path(entry['id']).read_bytes()
    with pytest.raises(ImportRejected,match='editable offline only'):
        check_profile({'validation':report})
