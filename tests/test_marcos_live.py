"""Device-free queue/format regressions. All sessions in tests are in-memory."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from services.acq import marcos_live as live
from services.acq import marcos_execution as bridge
from services.acq.marcos_pulseq import BridgeError, compile_nominal
from common.acquisition_data import (RAW_RECEIVER_PHASE_CONVENTION,
                                     load_acquisition_data_npz)
from test_marcos_execution import WireFixture, factory, config_data
from test_marcos_pulseq import seq

REMOVED = 'Instruction at tick 68996383, buffer 6, value 0xfffb, mask 0xffff will have no effect. Skipping...'
SUMMARY = 'NOTE: Fewer than 1000 removed-instruction warnings will not be printed -- keep this in mind when searching for the root cause.'


def zero_offsets(s):
    for block in s.block_events.values():
        if block.adc is not None:
            block.adc.freq_offset = block.adc.phase_offset = 0.
    return s


@pytest.mark.parametrize('bad', ['simulation', 'missing', 'boolean', 'loopback', 'multicast', 'bad_ip'])
def test_read_target_fails_closed(tmp_path, bad):
    path = tmp_path/'mri4all.json'
    data = dict(scanner_ip='192.0.2.1', hardware_simulation='False')
    if bad == 'simulation': data['hardware_simulation'] = 'True'
    elif bad == 'missing': data.pop('hardware_simulation')
    elif bad == 'boolean': data['hardware_simulation'] = False
    elif bad == 'loopback': data['scanner_ip'] = '127.0.0.1'
    elif bad == 'multicast': data['scanner_ip'] = '224.0.0.1'
    elif bad == 'bad_ip': data['scanner_ip'] = 'invalid'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError): live.read_target(path)


def test_missing_site_does_not_import_or_connect(monkeypatch):
    monkeypatch.setattr(live.util, 'find_spec', lambda _: None)
    def forbidden(*a, **k): raise AssertionError('Site must not be imported')
    monkeypatch.setattr(live, 'import_module', forbidden)
    assert 'not installed' in live.live_unavailable_reason()
    with pytest.raises(BridgeError, match='not installed'): live._site_session()


class Task(NS):
    def model_dump(self):
        return deepcopy(vars(self))


def _module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    parent, key = name.rsplit('.',1)
    if parent in sys.modules:
        monkeypatch.setattr(sys.modules[parent], key, module, raising=False)
    return module


@pytest.fixture
def queue_case(tmp_path, monkeypatch):
    # The VM regression uses actual task/queue/PyPulseq; this fixture lets
    # the failure paths run even in an environment without Qt or PyPulseq.
    import common
    import sequence_backend
    base = tmp_path/'data'; base.mkdir()
    paths = NS(DATA_ACQ=str(base/'acq'), DATA_COMPLETE=str(base/'complete'), DATA_FAILURE=str(base/'failure'), DATA_QUEUE_RECON=str(base/'recon_queue'))
    for path in vars(paths).values(): Path(path).mkdir()
    active = Path(paths.DATA_ACQ)/'exam#scan_1'; active.mkdir()
    for name in ('seq','rawdata','other'): (active/name).mkdir()
    (active/'PREPARED').touch()
    (tmp_path/'config').mkdir()
    acq = tmp_path/'config/config_acq.json'; acq.write_text(json.dumps(config_data()))
    main = tmp_path/'config/mri4all.json'; main.write_text(json.dumps(dict(scanner_ip='192.0.2.1',hardware_simulation='False')))
    snap = dict(execution_sha256='e'*64,template_id='a'*64,protocol_id='b'*32,validation={})
    scan = Task(id='scan-id', pulseq=NS(acquisition_mode='marcos_run',koma_preview=None,status='validated_draft'),
                journal=NS(fail_stage='none',acquisition_start='',acquisition_end='',failed_at=''), results=[])
    state = NS(scan=deepcopy(scan))
    def write(folder, obj): state.scan = deepcopy(obj); return True
    def move(folder, target): shutil.move(folder,str(Path(target)/Path(folder).name)); return True
    _module(monkeypatch,'common.config',mri4_all_config_path=main)
    _module(monkeypatch,'common.runtime',get_base_path=lambda:str(tmp_path))
    _module(monkeypatch,'common.helper',get_datetime=lambda:'time',is_terminated=lambda:False)
    _module(monkeypatch,'common.queue',move_task=move)
    _module(monkeypatch,'common.task',read_imported_snapshot=lambda *_:deepcopy(snap),read_task=lambda _:deepcopy(state.scan),write_task=write)
    _module(monkeypatch,'common.constants',mri4all_paths=paths,mri4all_files=NS(STOP='STOP',PREPARED='PREPARED'),
            mri4all_taskdata=NS(SEQ='seq',RAWDATA='rawdata',OTHER='other'),mri4all_scanfiles=NS(RAWDATA='raw.npy'))
    import logging
    _module(monkeypatch,'common.logger',get_logger=lambda:logging.getLogger('marcos-test'))
    _module(monkeypatch,'common.planned_task',require_committed_plan=lambda *_:None)
    _module(monkeypatch,'sequence_backend.snapshot',read_snapshot=lambda _:deepcopy(snap))
    profile = bridge.LegacySettings.read(acq).profile
    program = compile_nominal(zero_offsets(seq()),profile)
    events = NS(execution_sha256=snap['execution_sha256'],
        block_ids=program.adc_block_ids,counts=program.adc_counts,
        dwell_s=program.adc_dwell_ns*1e-9,frequency_hz=program.adc_frequency_hz,
        phase_rad=program.adc_phase_rad,sample_times_s=np.arange(program.readout_number)*25e-6,
        trajectory_cycles_m=np.zeros((program.readout_number,3)),labels={'LIN':np.array([0,1])})
    monkeypatch.setattr(bridge,'compile_snapshot',lambda *_:(program,events,deepcopy(snap)))
    monkeypatch.setattr(bridge,'_native_client',factory)
    return NS(active=active,scan=scan,state=state,paths=paths,program=program,main=main,acq=acq,snap=snap)


@pytest.mark.parametrize('scenario', ['success','missing_site','refused','wrong_approval','no_approval_id',
    'stop_before','stop_after_authorize','config_changed','report_changed','machine_changed','task_changed',
    'server_error','server_warning','truncated','transport_error','bad_warning','adc_offset','dwell_error'])
def test_queue_device_free(queue_case, monkeypatch, scenario):
    c=queue_case
    def modify(reply):
        if scenario=='server_error': reply[5]={'errors':['simulated failure']}
        if scenario=='server_warning': reply[5]={'warnings':['simulated warning']}
        if scenario=='truncated': reply[4]['run_seq']['rx0_i']=[]
    wire = WireFixture(c.program.readout_number, modify=modify)
    if scenario=='transport_error':
        def fail(packet):
            wire.sent.append(packet)
            raise OSError('simulated I/O failure')
        wire.sendall=fail
    opened=[]
    closed=[]
    @contextmanager
    def session(request, *, cancelled):
        opened.append(request)
        assert (request.candidate_dir/'run_intent.json').is_file()
        assert not cancelled()
        try:
            if scenario=='refused': raise BridgeError('Site denied request')
            if scenario=='config_changed': c.main.write_text(c.main.read_text()+' ')
            if scenario=='report_changed': (request.candidate_dir/'report.json').write_text('{}')
            if scenario=='machine_changed': (request.candidate_dir/'machine_code.bin').write_bytes(b'changed')
            if scenario=='task_changed': c.state.scan.id='changed'
            if scenario=='stop_after_authorize': (c.active/'STOP').touch()
            yield NS(approved_request=None if scenario=='wrong_approval' else request,
                     approval_id='' if scenario=='no_approval_id' else 'TEST-ONLY',transport=wire)
        finally:
            closed.append(True)
    def get_session():
        if scenario=='missing_site': raise BridgeError('Site adapter is not installed')
        return session
    monkeypatch.setattr(live,'_site_session',get_session)
    original=bridge.prepare_client_snapshot
    def prepare(*a,**k):
        p,r=original(*a,**k)
        r['client_compile_warnings']=[REMOVED,SUMMARY]
        if scenario=='bad_warning': r['client_compile_warnings'].append('Gradient updates are too frequent for selected SPI divider. Missed samples are likely!')
        if scenario=='adc_offset': p.program.adc_phase_rad[0]=1.
        if scenario=='dwell_error': r['client_dwell_error_ns']=.1
        (Path(a[2])/'report.json').write_text(json.dumps(r))
        return p,r
    monkeypatch.setattr(bridge,'prepare_client_snapshot',prepare)
    if scenario=='stop_before': (c.active/'STOP').touch()
    messages=[]
    ok=live.process_marcos_run(c.active,c.scan,messages.append)
    assert ok == (scenario=='success')
    assert len(closed)==len(opened)
    root=Path(c.paths.DATA_COMPLETE if ok else c.paths.DATA_FAILURE)/c.active.name
    assert root.is_dir() and not c.active.exists()
    assert not list(Path(c.paths.DATA_QUEUE_RECON).iterdir())
    attempted=scenario in ('success','server_error','server_warning','truncated','transport_error')
    assert len(wire.sent)==int(attempted)
    if not ok:
        assert c.state.scan.journal.fail_stage=='acquisition'
        assert not (root/'rawdata/raw.npy').exists()
        rec=root/'other/marcos/execution_result.json'
        if rec.exists():
            r=json.loads(rec.read_text()); assert r['run_seq_attempted'] is attempted
            assert r['automatic_retry'] is False
    else:
        assert c.state.scan.pulseq.status=='hardware_rx0_acquired'
        assert c.state.scan.journal.acquisition_end
        report=json.loads((root/'other/marcos/report.json').read_text())
        rec=json.loads((root/'other/marcos/execution_result.json').read_text())
        assert report['transport_attempted'] is False and rec['run_seq_attempted'] is True
        assert rec['mrd_published'] is False and rec['rx0']['logical_shape']==[2,1,4]
        assert rec['machine_code_sha256']==report['machine_code_sha256']
        raw=root/'rawdata/raw.npy'; assert bridge.sha(raw.read_bytes())==rec['rx0']['sha256']
        np.testing.assert_array_equal(np.load(raw,allow_pickle=False),np.arange(8)-1j*np.arange(8))
        acq_path=root/'rawdata/acquisition_data.npz'
        acq=load_acquisition_data_npz(acq_path)
        assert rec['acquisition_data']['sha256'] == bridge.sha(acq_path.read_bytes())
        assert acq.backend == 't510' and acq.signal.shape == (2,1,4)
        assert acq.phase_convention == RAW_RECEIVER_PHASE_CONVENTION
        assert acq.trajectory_source == 'nominal_execution'
        assert acq.channel_names == ('rx0',)
        np.testing.assert_array_equal(acq.signal.reshape(-1), np.load(raw, allow_pickle=False))
        np.testing.assert_array_equal(acq.labels['LIN'], np.array([0,1]))
        assert wire.sent[0][4]=={'run_seq':(root/'other/marcos/machine_code.bin').read_bytes()}


def test_native_client_from_uploaded_source_with_wire(tmp_path, monkeypatch):
    """Real NumPy 2 native compiler; input events are an offline Python fixture."""
    import common.config as cfg
    import logging
    main=tmp_path/'mri4all.json';main.write_text(json.dumps(dict(scanner_ip='192.0.2.1',hardware_simulation='False')))
    monkeypatch.setattr(cfg,'mri4_all_config_path',main)
    # In a partial source snapshot the logger module is not present. Do not
    # replace the actual client's compiler, codec, gradient board or run().
    try:
        from common import logger
    except ImportError:
        _module(monkeypatch,'common.logger',get_logger=lambda:logging.getLogger('native-test'))
    import socket
    def no_socket(*a,**k): raise AssertionError('Network forbidden')
    monkeypatch.setattr(socket,'socket',no_socket)
    monkeypatch.setattr(socket,'create_connection',no_socket)
    acq=tmp_path/'config_acq.json';acq.write_text(json.dumps(config_data()))
    settings=bridge.LegacySettings.read(acq)
    program=compile_nominal(zero_offsets(seq()),settings.profile)
    prepared=bridge.prepare_client(program,settings)
    assert prepared.report['machine_code_words']>0
    wire=WireFixture(program.readout_number)
    data,msgs=bridge.run_prepared(prepared,transport=wire,expected_machine_sha256=prepared.report['machine_code_sha256'])
    assert len(wire.sent)==1 and wire.sent[0][4]=={'run_seq':prepared.machine_code}
    np.testing.assert_allclose(data.ravel(),(np.arange(8)-1j*np.arange(8))*prepared._client._rx0_cic_factor/(1<<24))
    assert msgs=={}
