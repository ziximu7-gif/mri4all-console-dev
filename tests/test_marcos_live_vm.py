"""VM-only GUI and native queue regression, with no network or scanner."""
from contextlib import contextmanager
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import numpy as np
import pytest
from test_marcos_execution_vm import native_draft  # noqa: F401
from test_marcos_execution import WireFixture
from services.acq import marcos_live as live, marcos_execution as bridge


def test_gui_live_unavailable_without_site(native_draft,monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from services.ui.koma_preview_dialog import KomaPreviewDialog
    from common import task
    from common.constants import mri4all_files
    folder,snap,acq=native_draft
    monkeypatch.setattr(live.util,'find_spec',lambda _:None)
    app=QApplication.instance() or QApplication([])
    dialog=KomaPreviewDialog('Native MaRCoS candidate',snapshot=snap)
    try:
        assert dialog.hardware_button.isEnabled() and dialog.run_button.isEnabled()
        assert not dialog.hardware_run_button.isEnabled()
        assert 'not installed' in dialog.hardware_run_button.toolTip()
        with pytest.raises(ValueError,match='not installed'):
            task.schedule_marcos_run(folder)
        assert not (folder/mri4all_files.PREPARED).exists()
        assert task.read_task(folder).pulseq.acquisition_mode is None
    finally:
        dialog.close()


def test_native_live_queue_exact_run_seq_and_raw_rx0(native_draft,monkeypatch):
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from services.ui.koma_preview_dialog import KomaPreviewDialog
    from common import task,queue
    from common.constants import mri4all_paths,mri4all_files
    from services.acq import imported
    folder,snap,acq=native_draft
    app=QApplication.instance() or QApplication([])
    # The only admission/transport test double is injected in this test.
    # Never install a fake provider or send a device packet.
    monkeypatch.setattr(live,'live_unavailable_reason',lambda:'')
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k:QMessageBox.Yes)
    dialog=KomaPreviewDialog('Native MaRCoS candidate',snapshot=snap)
    try:
        assert dialog.hardware_run_button.isEnabled()
        dialog.hardware_run_button.click()
        assert dialog.result()==KomaPreviewDialog.HardwareRun
    finally:
        dialog.close()
    task.schedule_marcos_run(folder)
    with pytest.raises(ValueError):task.schedule_marcos_run(folder)
    saved=task.read_task(folder)
    assert saved.pulseq.acquisition_mode=='marcos_run' and saved.pulseq.koma_preview is None
    assert queue.get_scan_ready_for_acq()==folder.name
    bridge._native_client()
    def no_socket(*a,**k): raise AssertionError('Network forbidden in tests')
    monkeypatch.setattr(socket,'socket',no_socket)
    monkeypatch.setattr(socket,'create_connection',no_socket)
    captured=[]
    original=bridge.prepare_client_snapshot
    def prepare(*a,**k):
        p,r=original(*a,**k)
        captured.append(p)
        # Do not suppress or remove the real compiler warnings.
        return p,r
    monkeypatch.setattr(bridge,'prepare_client_snapshot',prepare)
    wires=[];closed=[]
    @contextmanager
    def session(request,*,cancelled):
        assert not cancelled()
        assert (request.candidate_dir/'run_intent.json').is_file()
        wire=WireFixture(request.expected_samples);wires.append(wire)
        try:
            yield SimpleNamespace(approved_request=request,approval_id='TEST-ONLY',transport=wire)
        finally:
            closed.append(True)
    monkeypatch.setattr(live,'_site_session',lambda:session)
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    active=Path(mri4all_paths.DATA_ACQ)/folder.name
    messages=[]
    assert imported.process_imported_task(active,task.read_task(active),messages.append), messages
    done=Path(mri4all_paths.DATA_COMPLETE)/folder.name
    assert len(captured)==len(wires)==len(closed)==1
    p=captured[0];wire=wires[0]
    assert wire.sent[0][4]=={'run_seq':p.machine_code} and len(wire.sent)==1
    saved=task.read_task(done)
    assert saved.pulseq.status=='hardware_rx0_acquired' and saved.journal.acquisition_end
    assert not list(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())
    out=done/'other/marcos'
    rec=json.loads((out/'execution_result.json').read_text())
    report=json.loads((out/'report.json').read_text())
    assert rec['execution_sha256']==report['execution_sha256']==snap['execution_sha256']
    assert rec['machine_code_sha256']==bridge.sha(p.machine_code)
    assert rec['rx0']['logical_shape']==[16,1,16] and rec['mrd_published'] is False
    assert report['hardware_ready'] is False and report['transport_attempted'] is False
    raw=done/'rawdata/raw.npy'
    expected=np.arange(256,dtype=float)
    np.testing.assert_allclose(np.load(raw,allow_pickle=False),
        (expected-1j*expected)*p._client._rx0_cic_factor/(1<<24))
    assert bridge.sha(raw.read_bytes())==rec['rx0']['sha256']
    assert not (done/'rawdata/acquisition.mrd').exists()
