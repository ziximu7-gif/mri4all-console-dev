"""Actual MRI4ALL registry, Qt editor and installed MaRCoS codec; no hardware."""
import json
from types import SimpleNamespace as NS

import msgpack
import pytest

from services.acq import t510_link as link
from test_t510_link import FakeSocket, identity_reply, inject_reply


@pytest.fixture
def registered(tmp_path, monkeypatch):
    from sequences import SequenceBase
    from common import config
    from external.marcos_client import local_config
    assert 't510_link' in SequenceBase.installed_sequences()
    cls=SequenceBase.get_sequence('t510_link')
    assert cls.get_readable_name()=='T510 Link Test (read-only)'
    obj=cls()
    root=tmp_path/'task'; root.mkdir()
    for sub in ('seq','rawdata','other'): (root/sub).mkdir()
    (root/'scan.json').write_text('{}')
    assert obj.set_working_folder(str(root))
    task=NS(sequence='t510_link',pulseq=None,parameters=cls.get_default_parameters(),
            processing=NS(recon_mode=''),results=[])
    monkeypatch.setattr(config,'get_config',lambda:NS(scanner_ip=link.TARGET_IP,hardware_simulation='False'))
    monkeypatch.setattr(local_config,'port',11111)
    return obj,root,task


def confirm(obj,task):
    task.parameters={'confirm_query':True}
    assert obj.set_parameters(task.parameters,task)
    assert obj.calculate_sequence(task)


def test_real_codec_through_registered_sequence(registered,monkeypatch):
    obj,root,task=registered
    from external.marcos_client import server_comms as codec
    reply=[codec.reply_pkt,1,0,codec.version_full,{'are_you_real':'hardware'},{}]
    sock,calls=inject_reply(monkeypatch,reply)
    confirm(obj,task)
    assert not calls and task.processing.recon_mode=='bypass'
    assert obj.run_sequence(task) and sock.closed and len(calls)==1
    assert len(sock.sent)==1 and msgpack.unpackb(sock.sent[0])==codec.construct_packet({'are_you_real':0},0)
    report=json.loads((root/'other/t510_link.json').read_text())
    assert report['status']=='hardware_identity_reply' and not report['waveform_executed']
    assert report['adc_samples']==0 and len(task.results)==1
    assert task.results[0].file_path=='other/t510_link.plot'
    assert (root/task.results[0].file_path).is_file() and not list((root/'rawdata').iterdir())
    assert not list((root/'seq').iterdir())
    with pytest.raises(link.T510LinkError): obj.run_sequence(task)
    assert len(calls)==1


@pytest.mark.parametrize('bad',['unconfirmed','invalid_params','imported','stop','simulation','wrong_ip','stale_result','error_reply'])
def test_sequence_fails_closed(registered,monkeypatch,bad):
    obj,root,task=registered
    from common import config
    reply=identity_reply()
    if bad=='error_reply': reply[5]={'errors':['identity refused']}
    sock,calls=inject_reply(monkeypatch,reply)
    if bad=='unconfirmed':
        assert obj.set_parameters(task.parameters,task)
        with pytest.raises(link.T510LinkError): obj.calculate_sequence(task)
    elif bad=='invalid_params': assert not obj.set_parameters({'confirm_query':'True'},task)
    else:
        confirm(obj,task)
        if bad=='imported': task.pulseq=object()
        elif bad=='stop': (root/'STOP').touch()
        elif bad=='simulation': monkeypatch.setattr(config,'get_config',lambda:NS(scanner_ip=link.TARGET_IP,hardware_simulation='True'))
        elif bad=='wrong_ip': monkeypatch.setattr(config,'get_config',lambda:NS(scanner_ip='127.0.0.1',hardware_simulation='False'))
        elif bad=='stale_result': task.results.append(object())
        with pytest.raises(link.T510LinkError): obj.run_sequence(task)
    assert len(calls)==(1 if bad=='error_reply' else 0)
    assert not (root/'other/t510_link.json').exists() and not (root/'other/t510_link.plot').exists()


def test_qt_diagnostic_editor(registered,monkeypatch):
    from PyQt5.QtWidgets import QApplication,QWidget,QLabel
    app=QApplication.instance() or QApplication([])
    obj,root,task=registered
    sock,calls=inject_reply(monkeypatch)
    widget=QWidget(); info=QLabel()
    assert obj.set_parameters(task.parameters,task)
    try:
        assert obj.init_ui(widget,info)
        assert obj.write_parameters_to_ui(widget)
        assert not obj._confirm_box.isChecked()
        assert not obj.read_parameters_from_ui(widget,task)
        obj._confirm_box.setChecked(True)
        assert obj.read_parameters_from_ui(widget,task)
        assert obj.get_parameters()=={'confirm_query':True}
        assert not calls and not sock.sent
    finally:
        widget.close(); info.close()
