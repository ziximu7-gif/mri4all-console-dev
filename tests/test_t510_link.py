"""Offline tests: no sockets to hardware and no MRI/Qt dependencies."""
from types import ModuleType, SimpleNamespace as NS
import sys

import msgpack
import pytest
from services.acq import t510_link as link


class FakeSocket:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = []
        self.timeouts = []
        self.closed = False
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.closed = True
    def settimeout(self, value):
        self.timeouts.append(value)
    def sendall(self, value):
        self.sent.append(value)
    def recv(self, size):
        if not self.chunks:
            return b''
        part = self.chunks.pop(0)
        if len(part) > size:
            self.chunks.insert(0, part[size:])
        return part[:size]


def identity_reply():
    return [128, 1, 0, 0x010005, {'are_you_real':'hardware'}, {}]


@pytest.fixture
def fake_codec(monkeypatch):
    """Explicit codec double; installed codec is tested separately on VM."""
    external = ModuleType('external'); external.__path__ = []
    client = ModuleType('external.marcos_client'); client.__path__ = []
    codec = ModuleType('external.marcos_client.server_comms')
    codec.request_pkt = 0; codec.reply_pkt = 128
    codec.version_major = 1; codec.version_full = 0x010005
    codec.construct_packet = lambda data,idx:[0,idx,0,codec.version_full,data]
    def send(packet, sock):
        sock.sendall(msgpack.packb(packet))
        decoder=msgpack.Unpacker()
        while True:
            raw=sock.recv(1024)
            if not raw:
                return None
            decoder.feed(raw)
            for reply in decoder:
                return reply
    codec.send_packet=send
    external.marcos_client=client; client.server_comms=codec
    for module in (external,client,codec):
        monkeypatch.setitem(sys.modules,module.__name__,module)
    return codec


def inject_reply(monkeypatch, reply=None, *, chunks=None):
    if chunks is None:
        raw=msgpack.packb(identity_reply() if reply is None else reply)
        chunks=[raw[:3],raw[3:]]
    sock=FakeSocket(chunks)
    calls=[]
    def connect(address, timeout):
        calls.append((address,timeout))
        return sock
    monkeypatch.setattr(link.socket,'create_connection',connect)
    return sock,calls


@pytest.mark.parametrize('sim',[False,'False'])
def test_endpoint_uses_gui_config(sim):
    assert link.checked_endpoint(NS(scanner_ip=link.TARGET_IP,hardware_simulation=sim),11111)==(link.TARGET_IP,11111)


@pytest.mark.parametrize('sim,host,port',[(True,link.TARGET_IP,11111),('True',link.TARGET_IP,11111),
    (None,link.TARGET_IP,11111),('false',link.TARGET_IP,11111),(0,link.TARGET_IP,11111),
    ('False','127.0.0.1',11111),('False','192.168.2.98',11111),('False',link.TARGET_IP,True),
    ('False',link.TARGET_IP,0),('False',link.TARGET_IP,65536),('False',link.TARGET_IP,'11111')])
def test_bad_endpoint(sim,host,port):
    with pytest.raises(link.T510LinkError):
        link.checked_endpoint(NS(scanner_ip=host,hardware_simulation=sim),port)


def test_one_fixed_identity_query(monkeypatch,fake_codec):
    sock,calls=inject_reply(monkeypatch)
    logs=[]; report=link.query_identity(link.TARGET_IP,11111,notify=logs.append)
    assert calls==[((link.TARGET_IP,11111),5.)] and sock.closed
    assert len(sock.sent)==1 and msgpack.unpackb(sock.sent[0])==[0,0,0,0x010005,{'are_you_real':0}]
    assert report['status']=='hardware_identity_reply' and report['protocol_version']=='1.0.5'
    assert report['sequence_uploaded'] is report['waveform_executed'] is False
    assert report['adc_samples']==0 and report['hardware_execution']=='not_authorized'
    assert all(0<t<=5. for t in sock.timeouts)
    assert 'TCP_CONNECTED' in logs[0] and 'PROTOCOL_OK' in logs[-1]


@pytest.mark.parametrize('bad',['simulation','software','missing_key','wrong_header','wrong_index','reserved',
    'version','bool_header','errors','malformed_status','bad_messages','truncated','closed','oversize','invalid_wire'])
def test_bad_response_is_not_success(monkeypatch,fake_codec,bad):
    reply=identity_reply(); chunks=None
    if bad in ('simulation','software'): reply[4]['are_you_real']=bad
    elif bad=='missing_key': reply[4]={}
    elif bad=='wrong_header': reply[0]=0
    elif bad=='wrong_index': reply[1]=0
    elif bad=='reserved': reply[2]=1
    elif bad=='version': reply[3]=0x020005
    elif bad=='bool_header': reply[1]=True
    elif bad=='errors': reply[5]={'errors':['unknown command']}
    elif bad=='malformed_status': reply[5]=None
    elif bad=='bad_messages': reply[5]={'warnings':'not a list'}
    elif bad=='truncated': reply=reply[:5]
    elif bad=='closed': chunks=[]
    elif bad=='oversize': chunks=[b'\xdb'+(link.MAX_REPLY_BYTES+5).to_bytes(4,'big')+b'a'*(link.MAX_REPLY_BYTES+5)]
    elif bad=='invalid_wire': chunks=[b'\xc1']
    sock,calls=inject_reply(monkeypatch,reply,chunks=chunks)
    logs=[]
    with pytest.raises(link.T510LinkError): link.query_identity(link.TARGET_IP,11111,notify=logs.append)
    assert sock.closed and len(calls)==len(sock.sent)==1
    assert not any('PROTOCOL_OK' in s for s in logs)


@pytest.mark.parametrize('bad',['cancelled','wrong_ip','wrong_port','modified_packet'])
def test_no_connection_before_admission(monkeypatch,fake_codec,bad):
    sock,calls=inject_reply(monkeypatch)
    host,port=link.TARGET_IP,11111
    if bad=='wrong_ip': host='192.168.2.98'
    elif bad=='wrong_port': port=0
    elif bad=='modified_packet': fake_codec.construct_packet=lambda *args:[0,0,0,0x010005,{'different':0}]
    with pytest.raises(link.T510LinkError): link.query_identity(host,port,cancelled=lambda:bad=='cancelled')
    assert not calls and not sock.sent


@pytest.mark.parametrize('error',[ConnectionRefusedError('refused'),TimeoutError('timed out')])
def test_tcp_failure_no_retry(monkeypatch,fake_codec,error):
    calls=[]
    def refused(*args,**kwargs):
        calls.append(1)
        raise error
    monkeypatch.setattr(link.socket,'create_connection',refused)
    with pytest.raises(link.T510LinkError,match='TCP connect'): link.query_identity(link.TARGET_IP,11111)
    assert calls==[1]


def test_absolute_deadline(monkeypatch,fake_codec):
    sock,calls=inject_reply(monkeypatch)
    now=[0.]
    monkeypatch.setattr(link.time,'monotonic',lambda:now[0])
    recv=sock.recv
    def slow(size):
        now[0]+=3.
        return recv(size)
    sock.recv=slow
    with pytest.raises(link.T510LinkError,match='deadline'): link.query_identity(link.TARGET_IP,11111)
    assert sock.closed and len(sock.sent)==1


def test_cancel_after_connect_before_send(monkeypatch,fake_codec):
    sock,calls=inject_reply(monkeypatch)
    with pytest.raises(link.T510LinkError,match='cancelled'):
        link.query_identity(link.TARGET_IP,11111,cancelled=lambda:bool(calls))
    assert sock.closed and not sock.sent
