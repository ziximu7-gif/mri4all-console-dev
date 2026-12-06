"""MRI4ALL-authored FID: offline only, including real OCRA1 and wire parser."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from sequence_backend import t510_fid as recipe
from services.acq import t510_rf_scope as bridge


def decoded():
    rf = NS(type='rf', shape_dur=10e-6, delay=100e-6, t=np.array([0.,10e-6]),
            signal=np.array([312.5,312.5],complex), use='excitation', freq_offset=0.,
            phase_offset=0., freq_ppm=0., phase_ppm=0.)
    adc = NS(type='adc', num_samples=512, dwell=15.625e-6, delay=0.,
             freq_offset=0., phase_offset=0., freq_ppm=0., phase_ppm=0., phase_modulation=np.array([]))
    def block(rf=None,adc=None):
        return NS(rf=rf,adc=adc,gx=None,gy=None,gz=None,label=None,trigger=None,soft_delay=None)
    blocks={1:block(rf),2:block(),3:block(adc=adc)}
    seq=NS(block_events={1:[0,1,0,0,0,0,0],2:[0,0,0,0,0,0,0],3:[0,0,0,0,0,1,0]},
           definitions={'Name':recipe.NAME},block_durations={1:110e-6,2:160e-6,3:8e-3},
           check_timing=lambda:(True,[]),get_block=blocks.__getitem__,**recipe.RASTERS)
    return seq,blocks


def test_own_recipe_is_distinct_from_uploaded_fid():
    seq,_=decoded(); data=recipe.lower_decoded(seq)
    assert hashlib.sha256(data).hexdigest()==bridge.GENERATED_LEGACY_SHA
    assert hashlib.sha256(data).hexdigest()!=bridge.FID_SHA
    assert b'MRI4ALL_T510_Generated_FID' in data
    assert b'num_samples 10\n' in data
    assert b'1 160\n' in data
    assert b'1 512 15625 0 0 0' in data


@pytest.mark.parametrize('bad', ['gradient','extension','freq','phase','duration','rf_amplitude',
    'rf_duration','adc_count','adc_dwell','adc_modulation','rf_shape','adc_delay','block_order','raster','timing'])
def test_reject_outside_exact_generated_profile(bad):
    seq,b=decoded()
    if bad=='gradient': b[0+1].gx=NS()
    elif bad=='extension': seq.block_events[1][-1]=1
    elif bad=='freq': b[1].rf.freq_offset=1.
    elif bad=='phase': b[3].adc.phase_offset=.1
    elif bad=='duration': seq.block_durations[2]+=10e-6
    elif bad=='rf_amplitude': b[1].rf.signal*=1.1
    elif bad=='rf_duration': b[1].rf.shape_dur=20e-6
    elif bad=='adc_count': b[3].adc.num_samples=513
    elif bad=='adc_dwell': b[3].adc.dwell=25e-6
    elif bad=='adc_modulation': b[3].adc.phase_modulation=np.ones(512)
    elif bad=='rf_shape': b[1].rf.signal[0]=0
    elif bad=='adc_delay': b[3].adc.delay=1e-6
    elif bad=='block_order': seq.block_events={2:seq.block_events[2],1:seq.block_events[1],3:seq.block_events[3]}
    elif bad=='raster': seq.adc_raster_time=100e-9
    elif bad=='timing': seq.check_timing=lambda:(False,['test'])
    with pytest.raises(ValueError): recipe.lower_decoded(seq)


def test_t510_own_fid_wire_and_real_compiler(tmp_path):
    # Native T510 package compiler + real protocol server, no board socket.
    seq,_=decoded(); source=tmp_path/'t510_execution.seq'
    source.write_bytes(recipe.lower_decoded(seq))
    code=r'''
import sys, socket, hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import numpy as np
package=Path(sys.argv[1]); sys.path.insert(0,sys.argv[2])
import t510_rf_scope as b
import t510_rf_scope_worker as w
sys.path.insert(0,str(package))
from bench import run_mri_sequence as r
from host.alpha_dma_session import AlphaCapture
from host.alpha_rf_scope import prepare_program
from host.alpha_server import serve_connection
source=Path(sys.argv[3]); stop=source.parent/'STOP'
args=SimpleNamespace(sequence=source,group=package/'group',rf_max_hz=5000,
    grad_max_hz_m=1e7,gx_max_hz_m=None,gy_max_hz_m=None,gz_max_hz_m=None,tx_warmup_us=0,center_hz=b.CENTER_HZ)
exp,program,meta=r.compile_sequence(args)
meta.update(sequence_origin=b.GENERATED_ORIGIN,execution_sha256='a'*64,pulseq_format='1.5.0',
    rf_pulse_us=10,rf_amplitude_hz=312.5)
w.verify_rf_only_program(program,meta)
assert meta['program_sha256']==b.GENERATED_PROGRAM_SHA and meta['program_sha256']!=b.PROGRAM_SHA
assert meta['longest_tx_gate_ticks']==1475 and meta['window_samples']==[512]
assert meta['window_start_us']==[270.0]
old=exp._machine_code.copy(); exp._machine_code[0]^=np.uint32(1)
with patch.object(socket,'create_connection',side_effect=AssertionError('unexpected network')) as blocked:
    try: w.run_board(exp,args,meta,r,stop)
    except b.BenchError: pass
    else: raise AssertionError('mutated program admitted')
    blocked.assert_not_called()
exp._machine_code=old
for timing in (False,True):
    seen=[]
    def status():
        return dict(profile='rf-scope',design_id=0x54353130,abi=0x20000,faults=0,armed_request=False,
            status=190,startup_clocks={'image':b.IMAGE},physical_gradients=False,physical_tx_gate=False,
            external_interlock_required=False,gradient_timing=timing,program_words_loaded=47 if seen else 0,
            sequence_limits=dict(max_bytes=8388608,max_windows=256,timeout_s=30,max_program_bytes=16777216))
    def acquire(sent, *, cancelled):
        assert sent==program and not cancelled(); seen.append(sent)
        raw=np.ones((512,8,2),dtype=np.int32); raw[:,:,1]=-2
        return AlphaCapture(raw,np.empty((0,2),dtype=np.int32),(512,))
    a,c=socket.socketpair()
    def server():
        with c: serve_connection(c,acquire,identity='hardware',center_hz=b.CENTER_HZ,diagnostics=status,
             scope_prepare=lambda p:prepare_program(p,timeout_s=30,gradient_timing=timing),idle_s=5)
    with ThreadPoolExecutor(max_workers=1) as pool, a:
        f=pool.submit(server)
        with patch.object(socket,'create_connection',return_value=a) as connect:
            rx,offsets=w.run_board(exp,args,meta,r,stop)
            connect.assert_called_once_with((b.HOST,b.PORT),timeout=10)
        a.close(); f.result(timeout=10)
    assert len(seen)==1 and rx.shape==(8,512) and offsets.tolist()==[0,512]
    assert np.all(rx.real>0) and np.allclose(rx.imag,-2*rx.real)
    assert meta['status_before']['gradient_timing'] is timing
'''
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(bridge.check_package()),
        str(bridge.WORKER.parent),str(source)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stdout+'\n'+p.stderr


def test_native_generated_pulseq_and_gui_sequence_queue(tmp_path,monkeypatch):
    # VM has the locked official PyPulseq; no skip on that installed system.
    pytest.importorskip('pypulseq')
    from sequences import SequenceBase
    from common import config
    cls=SequenceBase.get_sequence('t510_generated_fid')
    assert cls.get_readable_name()=='MRI4ALL FID (T510 bench)'
    obj=cls(); root=tmp_path/'task'; root.mkdir()
    for sub in ('seq','rawdata','other'): (root/sub).mkdir()
    (root/'scan.json').write_text('{}')
    assert obj.set_working_folder(str(root))
    params=cls.get_default_parameters()
    task=NS(sequence='t510_generated_fid',pulseq=None,parameters=params,
            processing=NS(recon_mode=''),results=[])
    monkeypatch.setattr(config,'get_config',lambda:NS(scanner_ip=bridge.HOST,hardware_simulation='True'))
    assert obj.set_parameters(params,task) and obj.calculate_sequence(task)
    content=(root/'seq/execution.seq').read_bytes()
    from sequence_backend.registry import preflight
    assert preflight(content)[0]==(1,5,0)
    assert hashlib.sha256(content).hexdigest()!=bridge.FID_SHA
    assert recipe.lower_bytes(content)==recipe.encode_legacy(10,100,160)
    assert obj.run_sequence(task) and task.processing.recon_mode=='bypass'
    report=json.loads((root/'other/t510_rf_scope.json').read_text())
    assert report['sequence_origin']==bridge.GENERATED_ORIGIN
    assert report['program_sha256']==bridge.GENERATED_PROGRAM_SHA
    assert report['execution_sha256']==hashlib.sha256(content).hexdigest()
    assert report['rf_pulse_us']==10 and report['hardware_acquired'] is False
    assert (root/'seq/t510_execution.seq').read_bytes()==recipe.lower_bytes(content)
    rx=np.load(root/'rawdata/raw_rx8.npy',allow_pickle=False)
    assert rx.shape==(8,512)
    np.testing.assert_array_equal(np.load(root/'rawdata/raw.npy',allow_pickle=False),rx[0])
    with pytest.raises(bridge.BenchError): obj.run_sequence(task)
