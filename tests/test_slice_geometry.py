"""Independent RF plane and spectral tests, plus real signed Pulseq fixtures."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sequence_backend.registry import ImportRejected
from sequence_backend.slice_geometry import audit_rf_blocks, audit_slice_file, small_tip_half_power_bandwidth_hz
from sequence_backend.trajectory import PROFILE, ORIENTED_PROFILE

AXIAL = np.eye(3)
CORONAL = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
SAGITTAL = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])


def model(frame, offset=.004, polarity=1):
    grid = dict(status='passed_grid_only', profile=ORIENTED_PROFILE, encoded_matrix=[4,2,1],
                encoded_fov_m=[.2,.2,.01], rev_values=[0], logical_to_scanner=frame.tolist())
    normal = frame[:,2]
    g = 200000.*polarity*normal
    blocks = {}
    for i in range(2):
        rf = NS(use='excitation', freq_ppm=0, phase_ppm=0, freq_offset=float(g@normal)*offset,
                phase_offset=i*.5, delay=50e-6, shape_dur=.001, center=.0005,
                t=np.array([0.,.001]), signal=np.array([10.+0j,10.+0j]))
        gradients = [None if v==0 else NS(type='trap', amplitude=v, delay=0., rise_time=50e-6,
                                           flat_time=.001, fall_time=50e-6) for v in g]
        blocks[2*i+1] = NS(rf=rf, adc=None, gx=gradients[0], gy=gradients[1], gz=gradients[2])
        blocks[2*i+2] = NS(rf=None, adc=NS())
    seq = NS(block_events=blocks, get_block=blocks.__getitem__,
             evaluate_labels=lambda **kwargs: {'LIN': np.array([0,1])})
    return seq,grid,normal


@pytest.mark.parametrize('frame',[AXIAL,CORONAL,SAGITTAL])
@pytest.mark.parametrize('polarity',[-1,1])
def test_carrier_plane_and_rectangular_profile(frame, polarity):
    seq,grid,n = model(frame, polarity=polarity)
    r = audit_rf_blocks(seq,grid,n,.004)
    assert r['status']=='passed_offline_rf_geometry'
    assert r['max_carrier_offset_error_m'] < 1e-12
    assert [row['adc_block_id'] for row in r['excitations']] == [2,4]
    # sinc(x)^2=1/2 at x=0.44294647: full half-power width 0.88589294 / T.
    assert r['small_tip_half_power_width_m'] == pytest.approx(.88589294/(.001*200000),rel=1e-5)
    assert r['bloch_slice_profile']=='not_checked' and r['hardware']=='not_checked'


def test_signed_normal_is_not_patient_orientation():
    seq,grid,n = model(CORONAL)
    r = audit_rf_blocks(seq,grid,-n,-.004)
    assert r['adc_normal_dot_prescribed'] == -1
    assert r['max_carrier_offset_error_m'] < 1e-12


def test_aligned_grid_report():
    seq,grid,n = model(AXIAL)
    grid.update(profile=PROFILE, positive_x_readouts=2, negative_x_readouts=0,
                rev_disagreements_if_logical_read_is_positive_x=0, lin_to_scanner_y_sign=1)
    np.testing.assert_array_equal(audit_rf_blocks(seq,grid,n,.004)['logical_to_scanner'],AXIAL)


@pytest.mark.parametrize('bad',['wrong_plane','wrong_offset','no_gradient','ramp','wrong_gradient',
                                'offset_drift','ppm','phase_modulation','asymmetric','rf_center',
                                'unpaired','profile','reverse','changed_envelope'])
def test_reject_invalid_geometry(bad):
    seq,grid,n = model(AXIAL)
    offset=.004
    blocks=seq.block_events
    rf=blocks[1].rf
    if bad=='wrong_plane': n=np.array([1.,0.,0.])
    if bad=='wrong_offset': offset=-.004
    if bad=='no_gradient': blocks[1].gz=None
    if bad=='ramp': rf.delay=0.
    if bad=='wrong_gradient': blocks[1].gx=deepcopy(blocks[1].gz)
    if bad=='offset_drift': blocks[3].rf.freq_offset+=20.
    if bad=='ppm': rf.freq_ppm=1.
    if bad=='phase_modulation': rf.signal[1]=10j
    if bad=='asymmetric': rf.signal[1]=8.
    if bad=='rf_center': rf.center=.0004
    if bad=='unpaired': blocks[2].adc=None
    if bad=='profile': grid['encoded_matrix'][2]=2
    if bad=='reverse': grid['rev_values']=[1]
    if bad=='changed_envelope': blocks[3].rf.signal*=2.
    with pytest.raises(ImportRejected): audit_rf_blocks(seq,grid,n,offset)


def test_midpoint_rectangular_spectrum():
    assert small_tip_half_power_bandwidth_hz(np.ones(1000),1e-6) == pytest.approx(.88589294/.001,rel=1e-5)


def write_selective_gre(path, plane, offset_m, *, selective=True):
    """Tiny offline GRE; deliberately no claim of scanner-safe pulse design."""
    from sequence_backend.registry import official_pypulseq
    from sequence_backend.soft_delay import measure_gre
    pp=official_pypulseq()
    system=pp.Opts(grad_raster_time=10e-6,block_duration_raster=10e-6,rf_raster_time=1e-6,
                   adc_raster_time=100e-9,rf_dead_time=0,rf_ringdown_time=0,adc_dead_time=0,
                   max_grad=40,grad_unit='mT/m',max_slew=170,slew_unit='T/m/s')
    seq=pp.Sequence(system=system)
    read_axis,phase_axis,select_axis,normal_sign,frame={
        'axial':('x','y','z',1,AXIAL),'coronal':('x','z','y',-1,CORONAL),
        'sagittal':('y','z','x',1,SAGITTAL)}[plane]
    if selective:
        rf,gs,gr=pp.make_sinc_pulse(flip_angle=.1,duration=.002,slice_thickness=.01,
                     time_bw_product=4,apodization=.5,return_gz=True,use='excitation',system=system)
        gs.channel=select_axis
        # A symmetric RF at the flat-top midpoint needs -half the selection
        # area. Use exactly half the original amplitude and identical raster
        # times: the expected zero normal k is not sensitive to writer
        # rounding of an automatically chosen rephaser amplitude.
        gr=pp.make_trapezoid(channel=select_axis,amplitude=-gs.amplitude/2,
                  rise_time=gs.rise_time,flat_time=gs.flat_time,fall_time=gs.fall_time,system=system)
        rf.freq_offset=gs.amplitude*normal_sign*offset_m
    else:
        rf=pp.make_block_pulse(flip_angle=.1,duration=.002,use='excitation',system=system)
    gx_pre=pp.make_trapezoid(channel=read_axis,amplitude=-81250,rise_time=50e-6,
                 flat_time=150e-6,fall_time=50e-6,system=system)
    gy_pre=pp.make_trapezoid(channel=phase_axis,amplitude=-25000,rise_time=50e-6,
                 flat_time=150e-6,fall_time=50e-6,system=system)
    gx=pp.make_trapezoid(channel=read_axis,amplitude=250000,rise_time=50e-6,
                 flat_time=80e-6,fall_time=50e-6,system=system)
    adc=pp.make_adc(num_samples=4,dwell=20e-6,delay=50e-6,system=system)
    for lin in range(2):
        rf.phase_offset=.5*lin
        if selective:
            seq.add_block(rf,gs)
            seq.add_block(gr)
        else:
            seq.add_block(rf)
        seq.add_block(gx_pre,*([gy_pre] if lin==0 else []))
        seq.add_block(gx,adc,pp.make_label('LIN','SET',lin))
        seq.add_block(pp.make_delay(.002))
    timing,_=measure_gre(seq)
    for key,value in {'Name':'slice_geometry_test','FOV':[.2,.2,.01],
                      'ReconMatrix':[4,2,1],'EncodedMatrix':[4,2,1],
                      'EncodedFOV':[.2,.2,.01],'ReadoutOversamplingFactor':1,
                      'TrajectoryType':'cartesian',**timing}.items():
        seq.set_definition(key,value)
    ok,errors=seq.check_timing()
    assert ok,errors
    seq.write(str(path),create_signature=True,remove_duplicates=False)
    return frame


@pytest.mark.parametrize('plane,offset',[('axial',.004),('coronal',-.004),('sagittal',.004)])
def test_serialized_selective_gre(plane,offset,tmp_path):
    p=tmp_path/'execution.seq'
    frame=write_selective_gre(p,plane,offset)
    original=p.read_bytes()
    r=audit_slice_file(p,frame[:,2],offset)
    assert r['status']=='passed_offline_rf_geometry'
    assert r['max_carrier_offset_error_m'] <= 10e-6
    np.testing.assert_allclose(r['logical_to_scanner'],frame,atol=1e-8,rtol=0)
    assert r['small_tip_half_power_width_m'] > 0
    assert p.read_bytes()==original
    with pytest.raises(ImportRejected,match='offset disagrees'):
        audit_slice_file(p,frame[:,2],offset+.003)


def test_serialized_nonselective_gre_is_not_a_slice(tmp_path):
    p=tmp_path/'execution.seq'
    frame=write_selective_gre(p,'coronal',0.,selective=False)
    with pytest.raises(ImportRejected,match='No slice-select gradient'):
        audit_slice_file(p,frame[:,2],0.)
