"""Local, device-free tests of the native client integration boundary."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from test_marcos_pulseq import seq, profile
from services.acq.marcos_pulseq import compile_nominal, BridgeError
from services.acq import marcos_execution as bridge


class WireFixture:
    """In-memory protocol peer, no socket or real scanner. Used only in tests."""
    def __init__(self, samples, *, modify=None):
        self.sent = []
        self.samples = samples
        self.modify = modify
        self.pending = b''

    def sendall(self, packet):
        request = msgpack.unpackb(packet, raw=False)
        self.sent.append(request)
        n = self.samples
        reply = [128, 1, 0, request[3],
                 {'run_seq': {'rx0_i': list(range(n)), 'rx0_q': [-i for i in range(n)]}}, {}]
        if self.modify:
            self.modify(reply)
        self.pending = msgpack.packb(reply, use_bin_type=True)

    def recv(self, size):
        # Exercise fragmented MessagePack replies.
        take = min(size, 17)
        data, self.pending = self.pending[:take], self.pending[take:]
        return data


class FakeClient:
    """Test double for compiler API only; VM tests exercise actual client."""
    def __init__(self, **kw):
        self.kw = kw
        self._s = kw['prev_socket']
        assert kw['init_gpa'] is False and kw['halt_and_reset'] is False
        assert kw['flush_old_rx'] is False and kw['auto_leds'] is False
        self._seq_compiled = False
        self.run_count = 0

    def add_flodict(self, fd):
        self.fd = fd

    def compile(self):
        self._machine_code = np.array([3,5,7,9],dtype=np.uint32)
        self._seq_compiled = True

    def get_rx_ts(self):
        dwell = round(self.kw['rx_t'] * 122.88)/122.88
        return [dwell, dwell]

    def run(self):
        self.run_count += 1
        self._s.sendall(msgpack.packb([0,0,0,65541,{'run_seq': self._machine_code.tobytes()}], use_bin_type=True))
        unpack = msgpack.Unpacker(raw=False)
        while True:
            unpack.feed(self._s.recv(1024))
            for reply in unpack:
                r = reply[4]['run_seq']
                return {'rx0': np.array(r['rx0_i']) + 1j*np.array(r['rx0_q'])}, reply[5]


def factory():
    return FakeClient, 122.88, 'gpa-fhdo', (4,4095)


def settings(p, shim=(.1,-.2,.3)):
    return bridge.LegacySettings(p, shim, 'a'*64)


def make():
    p = profile()
    return bridge.prepare_client(compile_nominal(seq(),p),settings(p),client_factory=factory)


def test_prepare_native_interface_and_shim():
    prepared = make()
    assert prepared.report['status']=='legacy_machine_code_prepared_offline'
    assert prepared.report['hardware_ready'] is False and prepared.report['transport_attempted'] is False
    assert prepared.report['client_actual_rx_t_us']==25
    assert prepared.report['client_rx_divider']==3072
    assert prepared.report['client_cic_divider_limits']==[4,4095]
    assert prepared.report['machine_code_sha256']==hashlib.sha256(prepared.machine_code).hexdigest()
    assert prepared._client.run_count==0
    assert prepared._gate.transport is None and not prepared._gate.sent
    for k,v in zip(('grad_vx','grad_vy','grad_vz'),(.1,-.2,.3)):
        np.testing.assert_array_equal(prepared.updates[k][0],prepared.program.flodict[k][0])
        np.testing.assert_allclose(prepared.updates[k][1][:-1],prepared.program.flodict[k][1][:-1]+v)
        assert prepared.updates[k][1][-1]==0
    # No accidental command during compile is permitted.
    with pytest.raises(BridgeError,match='Transport is closed'):
        prepared._gate.sendall(b'x')


def test_one_shot_run_actual_command_and_raw_order():
    p=make(); w=WireFixture(8)
    data,msgs=bridge.run_prepared(p,transport=w,expected_machine_sha256=p.report['machine_code_sha256'])
    assert len(w.sent)==1 and w.sent[0][4]=={'run_seq':p.machine_code}
    np.testing.assert_array_equal(data.ravel(),np.arange(8)-1j*np.arange(8))
    assert data.shape==(2,1,4) and msgs=={}
    assert p._gate.transport is None and p._client.run_count==1
    with pytest.raises(BridgeError,match='one-shot'):
        bridge.run_prepared(p,transport=w,expected_machine_sha256=p.report['machine_code_sha256'])
    assert len(w.sent)==1


@pytest.mark.parametrize('bad', ['sha','changed','uncompiled'])
def test_identity_rejected_before_send(bad):
    p=make(); w=WireFixture(8); expected=p.report['machine_code_sha256']
    if bad=='sha': expected='f'*64
    elif bad=='changed': p._client._machine_code[0]=42
    else: p._client._seq_compiled=False
    with pytest.raises(BridgeError,match='identity mismatch|machine code changed'):
        bridge.run_prepared(p,transport=w,expected_machine_sha256=expected)
    assert not w.sent


@pytest.mark.parametrize('bad', ['reset','wrong_code','two_commands','wrong_header'])
def test_only_exact_run_seq_permitted(bad):
    p=make(); w=WireFixture(8)
    def run():
        payload={'run_seq':p.machine_code}
        header=0
        if bad=='reset': payload={'halt_and_reset':0}
        if bad=='wrong_code': payload={'run_seq':b'bad'}
        if bad=='two_commands': payload['are_you_real']=0
        if bad=='wrong_header': header=2
        p._gate.sendall(msgpack.packb([header,0,0,65541,payload],use_bin_type=True))
    p._client.run=run
    with pytest.raises(BridgeError,match='Only the reviewed'):
        bridge.run_prepared(p,transport=w,expected_machine_sha256=p.report['machine_code_sha256'])
    assert not w.sent and p._gate.transport is None


@pytest.mark.parametrize('bad', ['error','header','missing','short','float','overrange','rx1','truncated'])
def test_bad_replies_fail_without_retry(bad):
    p=make()
    def change(r):
        if bad=='error': r[5]={'errors':['rejected']}
        elif bad=='header': r[0]=0
        elif bad=='missing': r[4]={}
        elif bad=='short': r[4]['run_seq']['rx0_q']=[0]
        elif bad=='float': r[4]['run_seq']['rx0_i'][0]=0.1
        elif bad=='overrange': r[4]['run_seq']['rx0_i'][0]=2**40
        elif bad=='rx1': r[4]['run_seq']['rx1_i']=[1]
    w=WireFixture(8,modify=change)
    if bad=='truncated':
        send=w.sendall
        def truncated(data):
            send(data); w.pending=w.pending[:-2]
        w.sendall=truncated
    with pytest.raises(BridgeError):
        bridge.run_prepared(p,transport=w,expected_machine_sha256=p.report['machine_code_sha256'])
    assert len(w.sent)==1 and p._gate.transport is None
    with pytest.raises(BridgeError,match='one-shot'):
        bridge.run_prepared(p,transport=w,expected_machine_sha256=p.report['machine_code_sha256'])


def test_client_send_failure_no_retry():
    p=make()
    class Bad:
        def sendall(self, _): raise TimeoutError('ambiguous send')
        def recv(self, _): raise AssertionError('not reached')
    with pytest.raises(TimeoutError):
        bridge.run_prepared(p,transport=Bad(),expected_machine_sha256=p.report['machine_code_sha256'])
    assert p._used and p._gate.transport is None


@pytest.mark.parametrize('bad', ['profile','clock','board','shim','amplitude','timeline'])
def test_compile_rejects_bad_candidate(bad):
    p=profile(); program=compile_nominal(seq(),p); s=settings(p); f=factory
    if bad=='profile': s=settings(profile(larmor_mhz=14.))
    elif bad=='clock': f=lambda:(FakeClient,125.,'gpa-fhdo',(4,4095))
    elif bad=='board': f=lambda:(FakeClient,122.88,'unknown',(4,4095))
    elif bad=='shim': s=settings(p,(-.9,0.,0.)) # X gradient negative, outside scale
    elif bad=='amplitude': program.flodict['tx0'][1][1]=2
    elif bad=='timeline': program.flodict['tx0'][0][1]=0
    with pytest.raises(BridgeError): bridge.prepare_client(program,s,client_factory=f)


def test_client_compile_cannot_send():
    p=profile()
    class Bad(FakeClient):
        def compile(self): self._s.sendall(b'x')
    with pytest.raises(BridgeError,match='Transport is closed'):
        bridge.prepare_client(compile_nominal(seq(),p),settings(p),client_factory=lambda:(Bad,122.88,'gpa-fhdo',(4,4095)))


def config_data():
    return {'rf_parameters':{'rf_maximum_amplitude_Hze':100000.,'larmor_frequency_MHz':15.58},
            'gradients_parameters':{'gx_maximum':1e7,'gy_maximum':1e7,'gz_maximum':1e7},
            'shim_parameters':{'shim_x':0.,'shim_y':0.,'shim_z':0.}}


@pytest.mark.parametrize('bad',[True,1.1,'0','nan'])
def test_config_rejects_bad_shims(tmp_path,bad):
    d=config_data(); d['shim_parameters']['shim_x']=bad
    path=tmp_path/'config.json';path.write_text(json.dumps(d))
    with pytest.raises(BridgeError): bridge.LegacySettings.read(path)


def test_config_is_read_only(tmp_path):
    path=tmp_path/'config.json';path.write_text(json.dumps(config_data()))
    original=path.read_bytes()
    s=bridge.LegacySettings.read(path)
    assert s.config_sha256==bridge.sha(original) and s.shim==(0.,0.,0.)
    assert path.read_bytes()==original


def test_export_candidate_and_atomic_rejection(tmp_path,monkeypatch):
    import sys
    import types
    path=tmp_path/'config.json';path.write_text(json.dumps(config_data()))
    source=tmp_path/'seq';source.mkdir()
    snapshot={'execution_sha256':'e'*64,'template_id':'a'*64,'protocol_id':'b'*32}
    p=bridge.LegacySettings.read(path).profile
    program=compile_nominal(seq(),p)
    n=program.readout_number
    events=SimpleNamespace(block_ids=program.adc_block_ids,counts=program.adc_counts,
        dwell_s=program.adc_dwell_ns*1e-9,frequency_hz=program.adc_frequency_hz,
        phase_rad=program.adc_phase_rad,sample_times_s=np.arange(n)*25e-6,
        trajectory_cycles_m=np.zeros((n,3)),labels={'LIN':np.array([0,1])})
    module=types.ModuleType('sequence_backend.snapshot');module.read_snapshot=lambda _:snapshot
    monkeypatch.setitem(sys.modules,'sequence_backend.snapshot',module)
    monkeypatch.setattr(bridge,'compile_snapshot',lambda folder,profile:(program,events,snapshot))
    out=tmp_path/'output'
    r=bridge.export_client_snapshot(source,path,out,client_factory=factory)
    assert r['execution_sha256']==snapshot['execution_sha256']
    assert set(x.name for x in out.iterdir())=={'machine_code.bin','client_flodict.npz','nominal_adc.npz','report.json'}
    assert all(bridge.sha((out/k).read_bytes())==v for k,v in r['files_sha256'].items())
    with np.load(out/'nominal_adc.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['label_LIN'],events.labels['LIN'])
    with pytest.raises(BridgeError,match='new candidate'):
        bridge.export_client_snapshot(source,path,out,client_factory=factory)
    stop=tmp_path/'STOP'; stop.touch()
    with pytest.raises(BridgeError,match='cancelled'):
        bridge.export_client_snapshot(source,path,tmp_path/'cancelled',stop_path=stop,client_factory=factory)
    assert not (tmp_path/'cancelled').exists()
    def mutated(folder,profile):
        path.write_text(path.read_text()+' ')
        return program,events,snapshot
    monkeypatch.setattr(bridge,'compile_snapshot',mutated)
    with pytest.raises(BridgeError,match='changed during'):
        bridge.export_client_snapshot(source,path,tmp_path/'changed',client_factory=factory)
    assert not (tmp_path/'changed').exists()


@pytest.mark.parametrize('dwell,clock,expected',[(25.,122.88,3072),(.032,125.,4),
                                                  (32.76,125.,4095),(33.3,122.88,4092)])
def test_legacy_rx_divider_valid(dwell,clock,expected):
    assert bridge.legacy_rx_divider(dwell,clock,(4,4095))==expected


@pytest.mark.parametrize('dwell,clock,divider',[(40.,122.88,4915),(.024,125.,3),
                                                 (32.768,125.,4096)])
def test_legacy_rx_divider_rejects(dwell,clock,divider):
    with pytest.raises(BridgeError,match=rf'rounded CIC divider {divider} outside'):
        bridge.legacy_rx_divider(dwell,clock,(4,4095))


@pytest.mark.parametrize('limits',[(4,3000),(3073,4095)])
def test_native_limits_used_before_client_construction(limits):
    p=profile(); program=compile_nominal(seq(),p)
    def no_client(**kwargs):
        raise AssertionError('Out of range dwell must be rejected before construction')
    with pytest.raises(BridgeError,match='Unsupported legacy RX dwell'):
        bridge.prepare_client(program,settings(p),client_factory=lambda:(no_client,122.88,'gpa-fhdo',limits))
    assert program.rx_t_us==25.
