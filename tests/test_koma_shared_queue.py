"""Shared-water GUI/queue admission, persistence, dispatch and reconstruction."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from common import koma_preview as preview
from sequence_backend.registry import ImportRejected
from test_koma_multiplane import PLANES, N, write_template, snapshot_stub


def options_for(plane):
    *_, frame, offset = PLANES[plane]
    axis = 'xyz'[int(np.argmax(np.abs(frame[:,2])))]
    return preview.SharedWaterPreviewOptions(sampling='shared_water', threads=1, timeout_s=900,
        normal_axis=axis, offset_mm=float((frame[:,2]*offset).sum()*1000.))


@pytest.mark.parametrize('plane', list(PLANES))
def test_shared_option_roundtrip(plane):
    opts = options_for(plane)
    assert preview.parse_preview_options(json.loads(opts.model_dump_json())) == opts
    assert isinstance(preview.parse_preview_options(opts), preview.SharedWaterPreviewOptions)
    *_,frame,offset = PLANES[plane]
    normal, offset_m = opts.prescription()
    np.testing.assert_allclose(np.asarray(normal)*offset_m, frame[:,2]*offset, rtol=0, atol=1e-12)
    assert preview.preview_acquire_kwargs(opts) == dict(threads=1, timeout_s=900,
        sampling='lattice', slice_prescription=(normal,offset_m))


@pytest.mark.parametrize('change', [dict(sampling='hardware'), dict(normal_axis='oblique'),
    dict(offset_mm=float('nan')), dict(offset_mm=float('inf')), dict(offset_mm=True),
    dict(offset_mm='4'), dict(offset_mm=21.), dict(threads=True), dict(threads=0),
    dict(gpu=True), dict(timeout_s=0)])
def test_invalid_shared_options(change):
    raw = options_for('axial').model_dump()
    raw.update(change)
    with pytest.raises(ValidationError):
        preview.parse_preview_options(raw)


def test_missing_or_unexpected_prescription():
    with pytest.raises(ValidationError):
        preview.parse_preview_options(dict(sampling='shared_water', threads=1))
    with pytest.raises(ValidationError):
        preview.parse_preview_options(dict(threads=1, normal_axis='z', offset_mm=0.))
    with pytest.raises(ValidationError):
        preview.parse_preview_options(dict(sampling='stratified', threads=1, normal_axis='z', offset_mm=0.))
    old = preview.KomaPreviewOptions(threads=1)
    assert preview.preview_acquire_kwargs(old) == old.model_dump()


@pytest.mark.parametrize('plane', list(PLANES))
def test_queue_report_binding(plane):
    opts = options_for(plane)
    normal, offset = opts.prescription()
    sha = 'a'*64
    report = dict(execution_sha256=sha, runtime_request=dict(sampling='shared_water',
        threads=1, timeout_s=900), model=dict(phantom=preview.SHARED_PHANTOM_NAME,
        slice_geometry=dict(execution_sha256=sha,prescribed_normal=list(normal),
                            prescribed_plane_offset_m=offset)))
    preview.check_queued_preview_report(opts, report, sha)
    for wrong in (None, preview.KomaPreviewOptions(threads=1),
                  opts.model_copy(update={'offset_mm':opts.offset_mm+1.}),
                  opts.model_copy(update={'threads':2})):
        with pytest.raises(ImportRejected):
            preview.check_queued_preview_report(wrong, report, sha)
    with pytest.raises(ImportRejected):
        preview.check_queued_preview_report(opts, report, 'b'*64)
    # Legacy data do not need a new request field to remain readable.
    preview.check_queued_preview_report(None, dict(model={'phantom':'historical brain'}), sha)


@pytest.mark.parametrize('plane', list(PLANES))
def test_gui_shared_request(plane, monkeypatch):
    from PyQt5.QtWidgets import QApplication, QDialog
    from services.ui import koma_preview_dialog
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(koma_preview_dialog,'available_cpu_count',lambda: 4)
    monkeypatch.setattr(preview,'available_cpu_count',lambda: 4)
    *_,frame,offset = PLANES[plane]
    dialog = koma_preview_dialog.KomaPreviewDialog('Verified execution',snapshot=snapshot_stub(frame))
    try:
        assert isinstance(dialog.options(),preview.KomaPreviewOptions)
        assert not dialog.plane.isEnabled()
        dialog.model.setCurrentIndex(dialog.model.findData('shared_water'))
        assert dialog.plane.isEnabled() and dialog.offset_mm.isEnabled()
        assert dialog.plane.currentData() == options_for(plane).normal_axis
        dialog.offset_mm.setValue(options_for(plane).offset_mm)
        dialog.threads.setValue(1)
        dialog.run_button.click()
        assert dialog.result() == QDialog.Accepted
        assert dialog.options() == options_for(plane)
    finally:
        dialog.close()


@pytest.fixture(params=list(PLANES))
def draft(request,tmp_path,monkeypatch):
    from common import task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    plane = request.param
    template = tmp_path/'template.seq'
    write_template(template,plane)
    library = SequenceLibrary(tmp_path/'library')
    tid = library.import_template(template)['id']
    preset = library.save_protocol(tid,'Shared '+plane,{})
    source = tmp_path/'snapshot'
    snap = prepare_snapshot(library,tid,preset['id'],source)
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        path = tmp_path/key
        path.mkdir()
        monkeypatch.setattr(mri4all_paths,key,str(path))
    exam = ExamInformation(id='shared-queue-test',scan_counter=1)
    name = task.create_task(exam.id,'shared-test-id',1,mri4all_defs.IMPORTED_PULSEQ,
        PatientInformation(),preset['parameters_s'],preset['name'],SystemInformation(),exam,pulseq_snapshot=source)
    assert name
    folder = Path(mri4all_paths.DATA_QUEUE_ACQ)/name
    return plane, name, folder, snap


def test_wrong_prescription_does_not_schedule(draft):
    from common import task
    from common.constants import mri4all_files
    plane,name,folder,snap = draft
    opts = options_for(plane)
    original = (folder/mri4all_files.TASK).read_bytes()
    for wrong in (opts.model_copy(update={'offset_mm':opts.offset_mm+1.}),
                  opts.model_copy(update={'normal_axis':next(a for a in 'xyz' if a != opts.normal_axis)})):
        with pytest.raises(ImportRejected):
            task.schedule_koma(folder,options=wrong)
        assert not (folder/mri4all_files.PREPARED).exists()
        assert not (folder/mri4all_files.LOCK).exists()
        assert (folder/mri4all_files.TASK).read_bytes() == original
    if plane != 'axial':
        with pytest.raises(ImportRejected):
            task.schedule_koma(folder,options=preview.KomaPreviewOptions(threads=1))
        assert (folder/mri4all_files.TASK).read_bytes() == original


@pytest.mark.parametrize('mode',['mock','failure','tampered','real'])
def test_shared_queue_lifecycle(draft,mode,monkeypatch):
    if mode=='real' and os.environ.get('MRI4ALL_TEST_KOMA')!='1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 for real queued Koma/MRpro')
    from common import task,queue
    from common.constants import mri4all_paths,mri4all_files
    from services.acq import imported
    from services.recon.imported import process_imported_reconstruction
    plane,name,folder,snap = draft
    opts = options_for(plane)
    original = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'seq').iterdir()}
    task.schedule_koma(folder,options=opts)
    saved = task.read_task(folder)
    assert isinstance(saved.pulseq.koma_preview,preview.SharedWaterPreviewOptions)
    assert saved.pulseq.koma_preview == opts
    assert saved.pulseq.acquisition_mode == 'koma_mrpro'
    assert (folder/mri4all_files.PREPARED).exists()
    assert queue.get_scan_ready_for_acq()==name
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    folder = Path(mri4all_paths.DATA_ACQ)/name
    calls = []
    def fake(source,raw,**kwargs):
        calls.append(kwargs)
        assert kwargs == dict(stop_path=folder/mri4all_files.STOP,**preview.preview_acquire_kwargs(opts))
        assert task.read_imported_snapshot(folder,task.read_task(folder)) == snap
        if mode=='failure':
            raise RuntimeError('deliberate shared worker failure')
        (raw/'acquisition.mrd').write_bytes(b'mock acquisition; never reconstructed')
        if mode=='tampered':
            normal,offset_m = opts.prescription()
            report = dict(execution_sha256=snap['execution_sha256'],
                runtime_request=dict(sampling='shared_water',threads=opts.threads,timeout_s=opts.timeout_s),
                model=dict(phantom=preview.SHARED_PHANTOM_NAME,
                    slice_geometry=dict(execution_sha256=snap['execution_sha256'],
                        prescribed_normal=list(normal),prescribed_plane_offset_m=offset_m+.001)))
            (raw/'acquisition.json').write_text(json.dumps(report),encoding='utf-8')
        return {'status':'acquired_raw_only'}
    if mode!='real':
        monkeypatch.setattr(imported,'acquire',fake)
    assert imported.process_imported_task(folder,task.read_task(folder),lambda text:None) == (mode!='failure')
    if mode!='real':
        assert len(calls)==1
    dest = Path(mri4all_paths.DATA_FAILURE if mode=='failure' else mri4all_paths.DATA_QUEUE_RECON)/name
    saved = task.read_task(dest)
    assert saved.pulseq.koma_preview == opts
    assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'seq').iterdir()} == original
    if mode=='failure':
        assert saved.journal.fail_stage=='acquisition' and not list((dest/'rawdata').iterdir())
        assert not list(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())
        return
    assert saved.pulseq.status=='acquired_pending_recon'
    assert queue.get_scan_ready_for_recon()==name
    if mode=='mock':
        return
    if mode=='tampered':
        from services.recon import imported as recon_service
        calls = []
        def forbidden(*args,**kwargs):
            calls.append(True)
            raise AssertionError('Mismatched prescription reached numerical recon')
        monkeypatch.setattr(recon_service,'reconstruct',forbidden)
        assert queue.move_task(str(dest),mri4all_paths.DATA_RECON)
        dest = Path(mri4all_paths.DATA_RECON)/name
        assert not process_imported_reconstruction(dest,task.read_task(dest))
        dest = Path(mri4all_paths.DATA_FAILURE)/name
        saved = task.read_task(dest)
        assert not calls and saved.journal.fail_stage=='reconstruction' and not saved.results
        assert not (dest/'other/mrpro').exists()
        return
    report = json.loads((dest/'rawdata/acquisition.json').read_text())
    preview.check_queued_preview_report(opts, report, snap['execution_sha256'])
    assert report['mrd']['roundtrip']=='passed'
    assert queue.move_task(str(dest),mri4all_paths.DATA_RECON)
    dest = Path(mri4all_paths.DATA_RECON)/name
    assert process_imported_reconstruction(dest,task.read_task(dest))
    dest = Path(mri4all_paths.DATA_COMPLETE)/name
    saved = task.read_task(dest)
    assert saved.pulseq.status=='reconstructed' and saved.pulseq.koma_preview==opts
    assert saved.journal.acquisition_end and saved.journal.reconstruction_end
    assert saved.results[0].type=='image' and saved.results[0].autoload_viewer==1
    image = np.load(dest/saved.results[0].file_path,allow_pickle=False)
    assert image.shape==(N,N) and np.isfinite(image).all() and image.max()>0
    assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'seq').iterdir()} == original
    print('SHARED QUEUE RESULT:',dest)
    print('PREVIEW:',dest/'other/mrpro/preview.png')
