"""VM tests using the real PyPulseq and legacy client, never network hardware."""
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
import pytest

from services.acq.marcos_pulseq import compile_snapshot
from services.acq import marcos_execution as bridge
from test_marcos_execution import WireFixture, config_data


@pytest.fixture
def native_draft(tmp_path, monkeypatch, request):
    from common import config, runtime, task
    from common.constants import mri4all_defs,mri4all_paths
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    from test_koma_multiplane import write_template
    # 25 us -> 3072 CIC clocks at 122.88 MHz. The fixture regenerates the
    # read/prephase gradients and timing, preserving the original Cartesian grid.
    template=tmp_path/'template.seq'; write_template(template,'axial',dwell=getattr(request,'param',25e-6))
    library=SequenceLibrary(tmp_path/'library'); tid=library.import_template(template)['id']
    preset=library.save_protocol(tid,'Native MaRCoS candidate',{})
    snapdir=tmp_path/'snapshot'; snap=prepare_snapshot(library,tid,preset['id'],snapdir)
    for key in ('DATA_QUEUE_ACQ','DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON','DATA_RECON'):
        d=tmp_path/key; d.mkdir(); monkeypatch.setattr(mri4all_paths,key,str(d))
    c=tmp_path/'config';c.mkdir();acq=c/'config_acq.json';acq.write_text(json.dumps(config_data()))
    main=c/'mri4all.json';main.write_text(json.dumps({'scanner_ip':'192.0.2.1','hardware_simulation':'False'}))
    monkeypatch.setattr(config,'mri4_all_config_path',main)
    monkeypatch.setattr(runtime,'get_base_path',lambda:str(tmp_path))
    exam=ExamInformation(id='marcos-client-test',scan_counter=1)
    name=task.create_task(exam.id,'marcos-client-id',1,mri4all_defs.IMPORTED_PULSEQ,
          PatientInformation(),preset['parameters_s'],preset['name'],SystemInformation(),exam,pulseq_snapshot=snapdir)
    assert name
    folder=Path(mri4all_paths.DATA_QUEUE_ACQ)/name
    return folder,snap,acq


def test_original_client_real_snapshot(native_draft,monkeypatch):
    folder,snap,acq=native_draft
    # Import the real client before disabling the socket constructor. The
    # preparation itself still must use only the closed in-memory gate.
    bridge._native_client()
    def no_socket(*a,**k): raise AssertionError('Network forbidden in tests')
    monkeypatch.setattr(socket,'socket',no_socket)
    monkeypatch.setattr(socket,'create_connection',no_socket)
    settings=bridge.LegacySettings.read(acq)
    program,events,checked=compile_snapshot(folder/'seq',settings.profile)
    assert checked==snap and program.rx_t_us==25.
    prepared=bridge.prepare_client(program,settings)
    assert prepared.report['client_rx_divider']==3072
    assert prepared.report['client_cic_divider_limits']==[4,4095]
    assert prepared.report['hardware_ready'] is False and prepared.report['machine_code_words']>0
    assert prepared.report['expected_rx0_samples']==int(events.counts.sum())
    assert prepared.report['client_actual_rx_t_us']==float(prepared._client.get_rx_ts()[0])
    wire=WireFixture(program.readout_number)
    data,msgs=bridge.run_prepared(prepared,transport=wire,expected_machine_sha256=prepared.report['machine_code_sha256'])
    assert wire.sent[0][4]=={'run_seq':prepared.machine_code} and len(wire.sent)==1
    assert data.shape==(len(events.counts),1,int(events.counts[0]))
    expected=np.arange(program.readout_number,dtype=float)
    np.testing.assert_allclose(data.ravel(),(expected-1j*expected)*prepared._client._rx0_cic_factor/(1<<24))
    assert msgs=={}


def test_gui_hardware_button_and_actual_queue(native_draft,monkeypatch):
    from PyQt5.QtWidgets import QApplication,QDialog
    from services.ui.koma_preview_dialog import KomaPreviewDialog
    from common import task,queue
    from common.constants import mri4all_paths,mri4all_files
    from services.acq import imported
    folder,snap,acq=native_draft
    app=QApplication.instance() or QApplication([])
    dialog=KomaPreviewDialog('Native MaRCoS candidate',snapshot=snap)
    try:
        assert dialog.hardware_button.isEnabled()
        dialog.hardware_button.click()
        assert dialog.result()==KomaPreviewDialog.HardwareCompile!=QDialog.Accepted
    finally:
        dialog.close()
    original={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (folder/'seq').iterdir()}
    task.schedule_marcos_compile(folder)
    with pytest.raises(ValueError):task.schedule_marcos_compile(folder)
    saved=task.read_task(folder)
    assert saved.pulseq.acquisition_mode=='marcos_compile' and saved.pulseq.koma_preview is None
    assert (folder/mri4all_files.PREPARED).exists()
    assert queue.get_scan_ready_for_acq()==folder.name
    bridge._native_client()
    def no_socket(*a,**k): raise AssertionError('Network forbidden in tests')
    monkeypatch.setattr(socket,'socket',no_socket); monkeypatch.setattr(socket,'create_connection',no_socket)
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    active=Path(mri4all_paths.DATA_ACQ)/folder.name
    messages=[]
    assert imported.process_imported_task(active,task.read_task(active),messages.append)
    done=Path(mri4all_paths.DATA_COMPLETE)/folder.name
    saved=task.read_task(done)
    assert saved.pulseq.status=='hardware_prepared' and saved.journal.acquisition_end
    assert not list((done/'rawdata').iterdir()) and not saved.results
    assert not list(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())
    out=done/'other/marcos'; report=json.loads((out/'report.json').read_text())
    assert report['execution_sha256']==snap['execution_sha256']
    assert not report['transport_attempted'] and not report['hardware_ready']
    assert bridge.sha((out/'machine_code.bin').read_bytes())==report['machine_code_sha256']
    assert all(bridge.sha((out/n).read_bytes())==h for n,h in report['files_sha256'].items())
    assert {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (done/'seq').iterdir()}==original
    assert any('no RF, gradient or ADC execution' in m for m in messages)


def test_cancelled_hardware_preparation_never_compiles(native_draft,monkeypatch):
    from common import task,queue
    from common.constants import mri4all_paths,mri4all_files
    from services.acq import imported,marcos_queue
    folder,snap,acq=native_draft
    task.schedule_marcos_compile(folder)
    assert queue.move_task(str(folder),mri4all_paths.DATA_ACQ)
    active=Path(mri4all_paths.DATA_ACQ)/folder.name
    (active/mri4all_files.STOP).touch()
    def no_compile(*a,**k): raise AssertionError('Cancelled task must not compile')
    monkeypatch.setattr(bridge,'compile_snapshot',no_compile)
    assert not imported.process_imported_task(active,task.read_task(active),lambda _:None)
    failed=Path(mri4all_paths.DATA_FAILURE)/folder.name
    assert task.read_task(failed).journal.fail_stage=='acquisition'
    assert not (failed/'other/marcos').exists()


@pytest.mark.parametrize('native_draft',[40e-6],indirect=True)
def test_original_client_rejects_incompatible_dwell(native_draft,monkeypatch):
    from services.acq.marcos_pulseq import BridgeError
    folder,snap,acq=native_draft
    factory,clock,board,limits=bridge._native_client()
    assert clock==122.88 and tuple(limits)==(4,4095)
    def no_socket(*a,**k): raise AssertionError('Network forbidden in tests')
    monkeypatch.setattr(socket,'socket',no_socket)
    monkeypatch.setattr(socket,'create_connection',no_socket)
    settings=bridge.LegacySettings.read(acq)
    program,events,checked=compile_snapshot(folder/'seq',settings.profile)
    assert checked==snap and program.rx_t_us==40.
    old_hash=hashlib.sha256((folder/'seq/execution.seq').read_bytes()).hexdigest()
    with pytest.raises(BridgeError,match=r'40 us: rounded CIC divider 4915 outside'):
        bridge.prepare_client(program,settings)
    assert hashlib.sha256((folder/'seq/execution.seq').read_bytes()).hexdigest()==old_hash==snap['execution_sha256']
