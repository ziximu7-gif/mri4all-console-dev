"""Offline ABI regression. Never import Experiment, sockets or hardware services."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json
from pathlib import Path

import numpy as np
import pytest

from services.acq.marcos_pulseq import (BridgeError, CHANNELS, LegacyProfile,
    compile_nominal, compile_snapshot, export_snapshot, unpack_legacy_rx0)


def profile(**kwargs):
    p=dict(rf_max_hz=1000.,grad_max_hz_m=(1e6,2e6,3e6),larmor_mhz=15.58)
    p.update(kwargs)
    return LegacyProfile(**p)


def rf(**kwargs):
    p=dict(freq_ppm=0.,phase_ppm=0.,delay=20e-6,shape_dur=4e-6,
           t=np.array([.5,1.5,2.5,3.5])*1e-6,
           signal=np.array([100.,200.,200.,100.],complex),freq_offset=1234.,phase_offset=.4)
    p.update(kwargs)
    return NS(**p)


def grad(**kwargs):
    p=dict(type='trap',delay=0.,rise_time=20e-6,flat_time=40e-6,fall_time=20e-6,amplitude=-5e5)
    p.update(kwargs)
    return NS(**p)


def adc(**kwargs):
    p=dict(freq_ppm=0.,phase_ppm=0.,delay=20e-6,dwell=25e-6,num_samples=4,
           freq_offset=-30.,phase_offset=.7,phase_modulation=None)
    p.update(kwargs)
    return NS(**p)


def block(**kwargs):
    p=dict(rf=None,gx=None,gy=None,gz=None,adc=None,soft_delay=None,trigger=None,label=None)
    p.update(kwargs)
    return NS(**p)


def seq():
    blocks={1:block(rf=rf(),gz=grad()),2:block(),3:block(adc=adc(),gx=grad(flat_time=100e-6)),
            4:block(),5:block(adc=adc(phase_offset=-.3))}
    durations={1:100e-6,2:150e-6,3:160e-6,4:40e-6,5:150e-6}
    return NS(rf_raster_time=1e-6,grad_raster_time=10e-6,
              block_events=blocks,block_durations=durations,get_block=blocks.__getitem__)


def test_nominal_channels_time_and_offsets():
    p=compile_nominal(seq(),profile())
    assert tuple(p.flodict)==CHANNELS
    assert p.duration_ns==600_000 and p.sequence_origin_ns==110_000
    assert p.readout_number==8 and p.rx_t_us==25
    np.testing.assert_array_equal(p.adc_block_ids,[3,5])
    np.testing.assert_array_equal(p.adc_delay_ns,[270_000,470_000])
    np.testing.assert_array_equal(p.adc_dwell_ns,[25_000,25_000])
    np.testing.assert_array_equal(p.adc_frequency_hz,[-30.,-30.])
    np.testing.assert_array_equal(p.adc_phase_rad,[.7,-.3])
    t,v=p.flodict['tx0']
    np.testing.assert_array_equal(t,[0,130,131,132,133,134,710])
    np.testing.assert_allclose(v[1:5],rf().signal*np.exp(1j*(.4+2*np.pi*1234*rf().t))/1000)
    t,v=p.flodict['grad_vz']
    np.testing.assert_array_equal(t,[0,110,120,170,180,710])
    np.testing.assert_allclose(v,[0,-1/12,-1/6,-1/12,0,0])
    t,v=p.flodict['rx0_en']
    np.testing.assert_array_equal(t,[0,380,480,580,680,710])
    np.testing.assert_array_equal(v,[0,1,0,1,0,0])
    t,v=p.flodict['tx_gate']
    np.testing.assert_array_equal(t,[0,30,134,710])
    np.testing.assert_array_equal(v,[0,1,0,0])
    for t,v in p.flodict.values():
        assert len(t)==len(v) and t[0]==0 and t[-1]==710 and v[-1]==0
        assert np.all(np.diff(t)>0)
    r=p.report()
    assert r['hardware_ready'] is False and r['transport_attempted'] is False
    assert r['adc_receiver_offsets_applied'] is False
    assert r['legacy_clock_dwell_error_ns']==0
    assert r['rf_events'][0]['frequency_hz']==1234.


def test_rectangular_rf_and_clock_report():
    s=seq()
    s.block_events[1].rf=rf(signal=[200.,200.],t=[0,4e-6],freq_offset=0)
    for i in [3,5]: s.block_events[i].adc.dwell=20e-6
    p=compile_nominal(s,profile())
    t,v=p.flodict['tx0']
    np.testing.assert_array_equal(t,[0,130,134,710])
    assert v[1]==pytest.approx(.2*np.exp(.4j))
    assert p.rx_t_us==20
    assert p.report()['legacy_clock_dwell_error_ns'] != 0


@pytest.mark.parametrize('which, value, match',[
    ('soft_delay',NS(), 'Unresolved'),('trigger',{'x':1}, 'trigger'),
    ('rf_raster_time',2e-6,'rasters'),('grad_raster_time',20e-6,'rasters'),
    ('rf_freq_ppm',1.,'ppm'),('rf_signal',[float('nan')]*4,'Invalid RF'),
    ('rf_signal',[2000.]*4,'RF exceeds'),('rf_t',[0,1e-6,2e-6,3e-6],'Nonuniform'),
    ('rf_delay',101e-6,'RF event'),('gradient_type','grad','trapezoid'),
    ('gradient_amplitude',4e6,'Gradient exceeds'),('gradient_rise_time',15e-6,'Gradient event'),
    ('adc_phase_modulation',[.1,.2],'modulation'),('adc_freq_ppm',1.,'ppm'),
    ('adc_num_samples',4.5,'sample count'),('adc_dwell',25.5e-6,'constant ADC dwell'),
    ('adc_delay',140e-6,'ADC timing'),('adc_freq_offset',float('inf'),'ADC offsets'),
])
def test_reject_unsupported(which,value,match):
    s=seq()
    if which.endswith('raster_time'): setattr(s,which,value)
    elif which in ('soft_delay','trigger'): setattr(s.block_events[1],which,value)
    else:
        typ,name=which.split('_',1)
        target={'rf':s.block_events[1].rf,'gradient':s.block_events[1].gz,'adc':s.block_events[3].adc}[typ]
        setattr(target,name,value)
    with pytest.raises(BridgeError,match=match): compile_nominal(s,profile())


def test_reject_rx_tx_warmup_overlap():
    s=seq();s.block_events[4].rf=rf(delay=0)
    with pytest.raises(BridgeError,match='overlaps ADC'):compile_nominal(s,profile())


@pytest.mark.parametrize('bad',[dict(rf_max_hz=0),dict(rf_max_hz=True),dict(grad_max_hz_m=(1,2)),
    dict(grad_max_hz_m=(1,float('nan'),2)),dict(larmor_mhz=-1),dict(clock_mhz=0)])
def test_invalid_scale(bad):
    with pytest.raises(BridgeError): profile(**bad)


def test_legacy_config_read_only(tmp_path):
    p=tmp_path/'config_acq.json'
    p.write_text(json.dumps({'rf_parameters':{'rf_maximum_amplitude_Hze':1000.,'larmor_frequency_MHz':15.58},
           'gradients_parameters':{'gx_maximum':1e6,'gy_maximum':2e6,'gz_maximum':3e6}}))
    before=p.read_bytes()
    assert LegacyProfile.from_legacy_json(p)==profile()
    assert p.read_bytes()==before


def test_legacy_rx0_abi_with_fake_experiment():
    program=compile_nominal(seq(),profile())
    raw=np.arange(8,dtype=np.float32)+1j*np.arange(8,dtype=np.float32)[::-1]
    class FakeExperiment:
        def add_flodict(self,flodict):
            assert tuple(flodict)==CHANNELS
            self.received=flodict
        def run(self):
            assert self.received is program.flodict
            return {'rx0':raw}, {'infos':['synthetic test double only']}
    expt=FakeExperiment(); expt.add_flodict(program.flodict)
    rxd,msgs=expt.run()
    result=unpack_legacy_rx0(rxd,program.adc_counts)
    assert result.shape==(2,1,4) and result.dtype==raw.dtype
    np.testing.assert_array_equal(result.ravel(),raw)
    assert not np.shares_memory(result,raw)
    assert unpack_legacy_rx0({'rx0':np.zeros(8,complex)},[4,4]).shape==(2,1,4)


@pytest.mark.parametrize('data,counts', [({},[4,4]),({'rx0':np.zeros(7,complex)},[4,4]),
    ({'rx0':np.zeros(8)},[4,4]),({'rx0':np.zeros((2,4),complex)},[4,4]),
    ({'rx0':np.full(8,complex('nan'))},[4,4]),({'rx0':np.zeros(8,complex)},[4.,4.]),
    ({'rx0':np.zeros(8,complex)},[3,5]),({'rx0':np.zeros(0,complex)},[]),
    ({'rx0':np.zeros(8,complex)},[0,8])])
def test_bad_rx(data,counts):
    with pytest.raises(BridgeError):unpack_legacy_rx0(data,counts)


def test_real_imported_gre_snapshot(tmp_path):
    # Uses the project's existing native 16x16 selective GRE fixture, not a
    # rewritten Pulseq header or a second sequence generator. No hardware.
    pytest.importorskip('pypulseq')
    pytest.importorskip('pypulseqpp')
    from test_koma_multiplane import write_template,N
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    template=tmp_path/'template.seq'
    write_template(template,'axial')
    library=SequenceLibrary(tmp_path/'library')
    tid=library.import_template(template)['id']
    protocol=library.save_protocol(tid,'MaRCoS ABI regression',{})
    folder=tmp_path/'snapshot'
    snapshot=prepare_snapshot(library,tid,protocol['id'],folder)
    p=LegacyProfile(rf_max_hz=1e5,grad_max_hz_m=(1e7,1e7,1e7),larmor_mhz=15.58)
    program,events,checked=compile_snapshot(folder,p)
    assert checked==snapshot and program.readout_number==N*N
    assert program.rx_t_us==40.
    np.testing.assert_array_equal(program.adc_counts,events.counts)
    out=tmp_path/'nominal'
    report=export_snapshot(folder,p,out)
    assert report['hardware_ready'] is False
    assert report['execution_sha256']==snapshot['execution_sha256']
    with np.load(out/'nominal_flodict.npz',allow_pickle=False) as data:
        for k,(t,v) in program.flodict.items():
            np.testing.assert_array_equal(data[k+'_time_us'],t)
            np.testing.assert_array_equal(data[k+'_value'],v)
    with np.load(out/'nominal_adc.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(data['label_LIN'],events.labels['LIN'])
        np.testing.assert_array_equal(data['sample_times_s'],events.sample_times_s)
    with pytest.raises(BridgeError,match='new output'):export_snapshot(folder,p,out)


def test_original_gradient_staircase_contract(tmp_path):
    legacy=pytest.importorskip('external.flocra_pulseq.interpreter')
    psi=legacy.PSInterpreter(tx_t=1,grad_t=10,log_file=str(tmp_path/'legacy'))
    psi._grad_events={1:dict(amp=-5e5,rise=20,flat=40,fall=20,delay=0)}
    psi._compile_grad_data()
    t=np.asarray(psi._grad_times[1])+110
    v=np.asarray(psi._grad_data[1])/3e6
    p=compile_nominal(seq(),profile())
    nt,nv=p.flodict['grad_vz']
    # Compare every original update, including repeated zeros, against the
    # candidate's compressed zero-order hold on the same timeline.
    np.testing.assert_allclose(nv[np.searchsorted(nt,t,side='right')-1],v,rtol=0,atol=1e-14)
