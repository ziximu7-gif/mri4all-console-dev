"""Real MRD IO and actual task/service lifecycle (opt-in Julia execution)."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_sequence_library_integration import gre_template
from sequence_backend.library import SequenceLibrary
from sequence_backend.snapshot import prepare_snapshot
from services.acq.mrd import write_mrd
from test_acquisition_data import fixture_acquisition


def test_mrd_fractional_dwell_and_encoded_fov(tmp_path):
    m = dict(encoded_matrix=[8,2,1], recon_matrix=[4,2,1], encoded_fov_m=[.4,.2,.01],
             recon_fov_m=[.2,.2,.01], center_sample=4, center_line=1, center_partition=0,
             te_s=.001,tr_s=.003)
    s = {'execution_sha256': 'a'*64, 'validation': {'metadata': m}}
    x = (np.arange(8)-3.5)/.4
    k = np.column_stack((np.tile(x,2),np.repeat([5.,0.],8),np.zeros(16)))
    samples = np.column_stack((np.arange(16)*15.625e-6,k,np.arange(16)+1.,-np.arange(16)))
    adc = np.array([[3,8,15.625e-6,0.,0.,0], [7,8,15.625e-6,0.,0.,1]])
    acquisition = fixture_acquisition(s,np.diag([1.,-1.,-1.]),samples,np.array([0,1]),adc)
    report = write_mrd(tmp_path/'acquisition.mrd',s,acquisition)
    assert report['roundtrip']=='passed' and report['readouts']==2
    assert report['trajectory_float32_max_error_cycles_m'] < 1e-5
    import ismrmrd
    with ismrmrd.Dataset(str(tmp_path/'acquisition.mrd'),create_if_needed=False) as ds:
        a = ds.read_acquisition(0)
        assert a.sample_time_us == 15.625
        assert a.traj.shape == (8,3)
        np.testing.assert_array_equal(a.data[0],(samples[:8,4]+1j*samples[:8,5]).astype(np.complex64))


@pytest.mark.parametrize('mode', ['mock_success', 'mock_failure', 'no_request', 'real_koma', 'mock_mrpro', 'missing_options'])
def test_imported_acquisition_lifecycle(mode, gre_template, tmp_path, monkeypatch):
    if mode == 'real_koma' and os.environ.get('MRI4ALL_TEST_KOMA') != '1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 to run the pinned Julia worker')
    from common import task, queue
    from common.constants import mri4all_defs, mri4all_paths, mri4all_files
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from services.acq import imported
    from common.koma_preview import KomaPreviewOptions, default_koma_preview
    source = Path(os.environ.get('MRI4ALL_TEST_TEMPLATE', str(gre_template))) if mode == 'real_koma' else gre_template
    library = SequenceLibrary(tmp_path/'library')
    tid = library.import_template(source)['id']
    values = {} if mode == 'real_koma' else {'TE':.0007,'TR':.003}
    if mode == 'real_koma' and os.environ.get('MRI4ALL_TEST_TEMPLATE'):
        values = {'TE':.006,'TR':.03}
    preset = library.save_protocol(tid,'Koma integration',values)
    snap = tmp_path/'snapshot'
    expected = prepare_snapshot(library,tid,preset['id'],snap)
    if mode == 'real_koma' and os.environ.get('MRI4ALL_TEST_EXECUTION_SHA256'):
        assert expected['execution_sha256'] == os.environ['MRI4ALL_TEST_EXECUTION_SHA256']
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        path = tmp_path/key
        path.mkdir()
        monkeypatch.setattr(mri4all_paths,key,str(path))
    exam = ExamInformation(id='koma-test',scan_counter=1)
    name = task.create_task(exam.id,'test-id',1,mri4all_defs.IMPORTED_PULSEQ,PatientInformation(),
                            preset['parameters_s'],preset['name'],SystemInformation(),exam,pulseq_snapshot=snap)
    folder = Path(mri4all_paths.DATA_QUEUE_ACQ)/name
    assert not (folder/mri4all_files.PREPARED).exists()
    assert not task.set_task_state(str(folder),mri4all_files.PREPARED,True)
    full_recon = mode in ('mock_mrpro', 'real_koma')
    if mode != 'no_request':
        options = default_koma_preview() if mode == 'real_koma' else KomaPreviewOptions(threads=1, timeout_s=123)
        # Invalid options must not publish the PREPARED marker or alter the draft.
        with pytest.raises(ValueError):
            task.schedule_koma(folder, options={'threads': 0})
        assert not (folder/mri4all_files.PREPARED).exists()
        assert task.read_task(folder).pulseq.koma_preview is None
        task.schedule_koma(folder, raw_only=not full_recon,
                           options=None if mode == 'real_koma' else options)
        loaded = task.read_task(folder)
        assert loaded.pulseq.acquisition_mode == ('koma_mrpro' if full_recon else 'koma_raw_only')
        assert loaded.pulseq.koma_preview == options
        if mode == 'missing_options':
            # Simulate an old scheduled task with no resource request.
            loaded.pulseq.koma_preview = None
            assert task.write_task(folder, loaded)
    else:
        # A manually created marker without explicit Koma request is rejected.
        (folder/mri4all_files.PREPARED).touch()
    assert queue.get_scan_ready_for_acq() == name
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    folder = Path(mri4all_paths.DATA_ACQ)/name
    calls = []
    def fake(source_dir,raw_dir,**kwargs):
        calls.append(kwargs)
        assert hashlib.sha256((source_dir/'execution.seq').read_bytes()).hexdigest() == expected['execution_sha256']
        assert kwargs == dict(stop_path=raw_dir.parent/'STOP', **options.model_dump())
        if mode == 'mock_failure': raise RuntimeError('simulation failed')
        assert mode in ('mock_success','mock_mrpro')
        (raw_dir/'acquisition.mrd').write_bytes(b'mock raw')
        return {'status':'acquired_raw_only'}
    if mode != 'real_koma': monkeypatch.setattr(imported,'acquire',fake)
    ok = imported.process_imported_task(folder,task.read_task(folder),lambda text:None)
    success = mode in ('mock_success','real_koma','mock_mrpro')
    assert ok == success
    if mode != 'real_koma':
        assert len(calls) == (0 if mode in ('no_request', 'missing_options') else 1)
    result = Path(mri4all_paths.DATA_QUEUE_RECON if full_recon else (mri4all_paths.DATA_COMPLETE if success else mri4all_paths.DATA_FAILURE))/name
    saved = task.read_task(result)
    assert task.read_imported_snapshot(result,saved) == expected
    if full_recon:
        assert queue.get_scan_ready_for_recon() == name
        assert not list(Path(mri4all_paths.DATA_COMPLETE).iterdir())
    else:
        assert not list(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())
    if success:
        assert saved.pulseq.status == ('acquired_pending_recon' if full_recon else 'acquired_raw_only')
        assert saved.journal.acquisition_end and not saved.journal.reconstruction_start
        assert (result/'rawdata/acquisition.mrd').is_file()
    else:
        assert saved.journal.fail_stage == 'acquisition'
        assert not list((result/'rawdata').iterdir())
    if mode == 'real_koma':
        report = json.loads((result/'rawdata/acquisition.json').read_text())
        assert report['mrd']['roundtrip'] == 'passed'
        assert report['execution_sha256'] == expected['execution_sha256']
        from services.acq.pulseq_backend import KOMA_STRATIFIED_PHANTOM_MODEL, summarize_phantom
        assert report['model']['phantom'] == KOMA_STRATIFIED_PHANTOM_MODEL
        assert report['runtime_request'] == options.model_dump()
        assert report['worker']['threads'] == options.threads
        phantom_path = result/'rawdata/phantom_spins.tsv'
        sampling = summarize_phantom(np.loadtxt(phantom_path, ndmin=2), report['worker']['spins'], sampling=options.sampling)
        sampling['file_sha256'] = hashlib.sha256(phantom_path.read_bytes()).hexdigest()
        assert sampling == report['model']['phantom_sampling']
        assert report['model']['through_plane_phase_span_bound_rad'] <= .01
        print(json.dumps(report,indent=2))
        # Run the actual imported recon service on the exact new acquisition.
        from services.recon.imported import process_imported_reconstruction
        assert queue.move_task(str(result), mri4all_paths.DATA_RECON)
        staged = Path(mri4all_paths.DATA_RECON)/name
        assert process_imported_reconstruction(staged, task.read_task(staged))
        complete = Path(mri4all_paths.DATA_COMPLETE)/name
        done = task.read_task(complete)
        assert done.pulseq.status == 'reconstructed' and done.pulseq.koma_preview == options
        assert done.journal.acquisition_end and done.journal.reconstruction_end
        assert done.results[0].type == 'image' and done.results[0].autoload_viewer == 1
        image = np.load(complete/done.results[0].file_path, allow_pickle=False)
        nx, ny, _ = expected['validation']['metadata']['recon_matrix']
        assert image.shape == (ny, nx) and np.isfinite(image).all() and image.max() > 0
        recon = json.loads((complete/'other/mrpro/reconstruction.json').read_text())
        assert recon['execution_sha256'] == report['execution_sha256']
        assert recon['mrd_sha256'] == report['mrd']['sha256']
        print(json.dumps(recon, indent=2))
        print('KOMA TASK RESULT:', complete)


def test_preview_dialog_options(monkeypatch):
    from PyQt5.QtWidgets import QApplication, QDialog
    from common import koma_preview
    from services.ui import koma_preview_dialog
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(koma_preview, 'available_cpu_count', lambda: 12)
    monkeypatch.setattr(koma_preview_dialog, 'available_cpu_count', lambda: 12)
    dialog = koma_preview_dialog.KomaPreviewDialog('Verified execution snapshot')
    assert dialog.options().model_dump() == {'sampling': 'stratified', 'threads': 8, 'timeout_s': 900}
    dialog.threads.setValue(6)
    dialog.timeout_s.setValue(1200)
    dialog.run_button.click()
    assert dialog.result() == QDialog.Accepted
    assert dialog.options().model_dump() == {'sampling': 'stratified', 'threads': 6, 'timeout_s': 1200}
    dialog.close()


def test_execution_adc_event_table(gre_template, tmp_path):
    from sequence_backend.adc_events import load_adc_events
    from sequence_backend.registry import ImportRejected
    library = SequenceLibrary(tmp_path/'event-library')
    tid = library.import_template(gre_template)['id']
    preset = library.save_protocol(tid, 'ADC plan', {})
    folder = tmp_path/'event-snapshot'
    snapshot = prepare_snapshot(library, tid, preset['id'], folder)
    plan = load_adc_events(folder/'execution.seq', snapshot)
    nx, ny, nz = snapshot['validation']['metadata']['encoded_matrix']
    assert nz == 1 and len(plan.block_ids) == ny
    assert plan.execution_sha256 == snapshot['execution_sha256']
    assert np.all(plan.counts == nx)
    assert sorted(plan.labels['LIN'].tolist()) == list(range(ny))
    assert np.all(plan.block_ids[1:] > plan.block_ids[:-1])
    assert plan.trajectory_cycles_m.shape == (nx*ny,3)
    np.testing.assert_allclose(np.diff(plan.sample_times_s.reshape(ny,nx),axis=1),
                               np.broadcast_to(plan.dwell_s[:,None],(ny,nx-1)),atol=1e-9,rtol=0)
    with pytest.raises(ImportRejected, match='Execution hash mismatch'):
        load_adc_events(folder/'execution.seq', {**snapshot,'execution_sha256':'0'*64})
