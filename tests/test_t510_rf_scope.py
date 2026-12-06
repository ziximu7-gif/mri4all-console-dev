"""Offline only: reviewed package compiler, protocol, queue sequence, failures."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
from services.acq import t510_rf_scope as bridge


@pytest.fixture
def folder(tmp_path):
    root = tmp_path/'task'; root.mkdir()
    for sub in ('seq','rawdata','other'): (root/sub).mkdir()
    (root/'scan.json').write_text('{}')
    shutil.copyfile(bridge.check_package()/'sequences/fid.seq', root/'seq/execution.seq')
    stage = tmp_path/'stage'; stage.mkdir()
    return root, stage


def test_original_package_snapshot(folder):
    root, stage = folder
    rx, meta = bridge.run_worker(root, stage, 'simulate')
    assert rx.shape == (8,512) and rx.dtype.kind == 'c'
    assert meta['program_sha256'] == bridge.PROGRAM_SHA
    assert meta['program_words'] == 47 and meta['dma_windows_verified'] is True
    assert meta['mode'] == 'simulate' and 'board' not in meta
    # The original synthetic server has distinct I/Q patterns per channel.
    assert np.all(rx.imag < 0) and np.all(rx.real > 0)
    assert np.all(rx.real[1] > rx.real[0])


@pytest.mark.parametrize('bad',[{'run_on_board':True,'confirm_bench':False},
    {'run_on_board':False,'confirm_bench':True}, {'run_on_board':'True','confirm_bench':True},
    {'run_on_board':True,'confirm_bench':True,'extra':0}, {}])
def test_invalid_parameters(bad):
    with pytest.raises(bridge.BenchError): bridge.check_parameters(bad)


def test_modes():
    assert bridge.check_parameters({'run_on_board':False,'confirm_bench':False})=='simulate'
    assert bridge.check_parameters({'run_on_board':True,'confirm_bench':True})=='board'


@pytest.mark.parametrize('cfg',[NS(scanner_ip='localhost',hardware_simulation='False'),
                                NS(scanner_ip=bridge.HOST,hardware_simulation='True')])
def test_live_config(cfg):
    with pytest.raises(bridge.BenchError): bridge.check_config(cfg)


def test_stop_and_changed_fid(folder):
    root, stage = folder
    (root/'STOP').touch()
    with pytest.raises(bridge.BenchError): bridge.run_worker(root,stage,'simulate')
    (root/'STOP').unlink()
    (root/'seq/execution.seq').write_text('changed')
    with pytest.raises(bridge.BenchError): bridge.run_worker(root,stage,'simulate')
    assert not list(stage.iterdir()) and not list((root/'other').iterdir())


def test_registered_sequence_offline(tmp_path, monkeypatch):
    from sequences import SequenceBase
    from common import config
    cls = SequenceBase.get_sequence('t510_rf_scope_fid')
    assert cls.get_readable_name()=='T510 RF-scope FID (bench)'
    obj=cls(); root=tmp_path/'task'; root.mkdir()
    for sub in ('seq','rawdata','other'): (root/sub).mkdir()
    (root/'scan.json').write_text('{}')
    assert obj.set_working_folder(str(root))
    params=cls.get_default_parameters()
    task=NS(sequence='t510_rf_scope_fid',pulseq=None,parameters=params,
            processing=NS(recon_mode=''),results=[])
    monkeypatch.setattr(config,'get_config',lambda:NS(scanner_ip=bridge.HOST,hardware_simulation='True'))
    assert obj.set_parameters(params,task) and obj.calculate_sequence(task)
    assert task.processing.recon_mode=='bypass'
    assert obj.run_sequence(task)
    raw=np.load(root/'rawdata/raw.npy',allow_pickle=False)
    rx=np.load(root/'rawdata/raw_rx8.npy',allow_pickle=False)
    assert raw.shape==(512,) and rx.shape==(8,512)
    np.testing.assert_array_equal(raw,rx[0])
    meta=json.loads((root/'other/t510_rf_scope.json').read_text())
    assert meta['hardware_acquired'] is False and meta['image_acquired'] is False
    assert task.results[0].file_path=='other/t510_rf_scope.plot'
    with pytest.raises(bridge.BenchError): obj.run_sequence(task)
    with pytest.raises(bridge.BenchError): obj.calculate_sequence(task)


@pytest.mark.parametrize('timing', [False, True])
def test_real_board_protocol_on_local_socketpair(tmp_path, timing):
    # New process avoids importing the OCRA1 package into the console test
    # interpreter. socket.create_connection is replaced with a local socketpair
    # before the live adapter is invoked. No external socket can be opened.
    code = r'''
import sys, socket, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
package=Path(sys.argv[1]); sys.path.insert(0,sys.argv[2])
import t510_rf_scope as b
import t510_rf_scope_worker as w
sys.path.insert(0,str(package))
from bench import run_mri_sequence as r
from host.alpha_dma_session import AlphaCapture
from host.alpha_rf_scope import prepare_program
from host.alpha_server import serve_connection
timing = sys.argv[4] == 'True'
args=SimpleNamespace(sequence=package/'sequences/fid.seq',group=package/'group',rf_max_hz=5000,
    grad_max_hz_m=1e7,gx_max_hz_m=None,gy_max_hz_m=None,gz_max_hz_m=None,tx_warmup_us=0,center_hz=b.CENTER_HZ)
exp,program,meta=r.compile_sequence(args); b.validate_compilation(meta,program)
w.verify_rf_only_program(program, meta)
# No altered program may reach the transport, including when timing is enabled.
changed = exp._machine_code.copy()
exp._machine_code[0] ^= np.uint32(1)
with patch.object(socket,'create_connection',side_effect=AssertionError('unexpected network')) as blocked:
    try: w.run_board(exp,args,meta,r,Path(sys.argv[3]))
    except b.BenchError: pass
    else: raise AssertionError('modified program admitted')
    blocked.assert_not_called()
exp._machine_code = changed
seen=[]
def diagnostics():
    return dict(profile='rf-scope',design_id=0x54353130,abi=0x20000,faults=0,armed_request=False,
        status=190,startup_clocks={'image':b.IMAGE},physical_gradients=False,physical_tx_gate=False,
        external_interlock_required=False,gradient_timing=timing,program_words_loaded=47 if seen else 0,
        sequence_limits=dict(max_bytes=8388608,max_windows=256,timeout_s=30,max_program_bytes=16777216))
def acquire(sent, *, cancelled):
    assert not cancelled() and sent==program
    seen.append(sent)
    data=np.ones((512,8,2),dtype=np.int32); data[:,:,1]=-2
    return AlphaCapture(data,np.empty((0,2),dtype=np.int32),(512,))
for invalid in (False, True):
    seen.clear()
    a,c=socket.socketpair()
    def server():
        def status():
            value=diagnostics()
            if invalid: value['physical_gradients']=True
            return value
        with c:
            serve_connection(c,acquire,identity='hardware',center_hz=b.CENTER_HZ,diagnostics=status,
                scope_prepare=lambda p:prepare_program(p,timeout_s=30,gradient_timing=timing),idle_s=5)
    with ThreadPoolExecutor(max_workers=1) as pool, a:
        f=pool.submit(server)
        with patch.object(socket,'create_connection',return_value=a) as connect:
            if invalid:
                try: w.run_board(exp,args,meta,r,Path(sys.argv[3]))
                except b.BenchError: pass
                else: raise AssertionError('unsafe profile admitted')
                assert not seen
            else:
                rx,offsets=w.run_board(exp,args,meta,r,Path(sys.argv[3]))
                assert len(seen)==1 and rx.shape==(8,512) and offsets.tolist()==[0,512]
                assert meta['status_after']['program_words_loaded']==47
                assert meta['status_before']['gradient_timing'] is timing
                assert meta['bench_gradient_timing'] is False
                assert np.all(rx.real>0) and np.allclose(rx.imag,-2*rx.real)
            connect.assert_called_once_with((b.HOST,b.PORT),timeout=10)
        a.close(); f.result(timeout=10)
'''
    completed=subprocess.run([sys.executable,'-I','-B','-c',code,str(bridge.check_package()),
        str(bridge.WORKER.parent),str(tmp_path/'STOP'),str(timing)],capture_output=True,text=True,timeout=30)
    assert completed.returncode==0, completed.stdout+'\n'+completed.stderr


def status_fixture(timing=True):
    return dict(profile='rf-scope', design_id=0x54353130, abi=0x20000, faults=0,
                armed_request=False, status=190, startup_clocks={'image': bridge.IMAGE},
                physical_gradients=False, physical_tx_gate=False,
                external_interlock_required=False, gradient_timing=timing)


@pytest.mark.parametrize('timing', [False, True])
def test_explicit_timing_capability(timing):
    bridge.validate_status(status_fixture(timing))


@pytest.mark.parametrize('key,wrong', [
    ('gradient_timing', None), ('gradient_timing', 1), ('gradient_timing', 'true'),
    ('physical_gradients', True), ('physical_tx_gate', True),
    ('external_interlock_required', True), ('profile', 'other'), ('abi', 0),
    ('design_id', 0), ('faults', 1), ('armed_request', True), ('status', 0),
    ('startup_clocks', {'image': 'other.bit'}),
])
def test_timing_enabled_does_not_relax_other_status_checks(key, wrong):
    status = status_fixture(True)
    status[key] = wrong
    with pytest.raises(bridge.BenchError, match=key):
        bridge.validate_status(status)


def test_missing_timing_capability():
    status = status_fixture()
    del status['gradient_timing']
    with pytest.raises(bridge.BenchError, match='gradient_timing'):
        bridge.validate_status(status)
