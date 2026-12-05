"""Orthogonal shared-water preview: analytic Fourier and opt-in real Koma tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from common.acquisition_data import audit_acquisition_grid
from common.koma_preview import (SHARED_PHANTOM_NAME, SHARED_SAMPLING,
    SHARED_GEOMETRY_SCOPE, check_shared_preview_profile, check_shared_slice,
    summarize_shared_phantom, shared_normal_phase_bounds, available_cpu_count)
from sequence_backend.registry import ImportRejected, official_pypulseq
from sequence_backend.slice_geometry import audit_slice_file, orthogonal_encoding_frame
from sequence_backend.trajectory import audit_cartesian_grid
from test_koma_slice_profile import expected_spins

PLANES = {
    'axial': ('x','y','z',1, np.eye(3), .004),
    'coronal': ('x','z','y',-1, np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]), .004),
    'sagittal': ('y','z','x',1, np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]), -.004),
}
N = 16
FOV = .064
LIN = np.roll(np.arange(N),5)


def physical_grid(frame):
    grid = np.column_stack((np.tile(np.arange(N)-(N-1)/2,N),
                            np.repeat(LIN-N//2,N), np.zeros(N*N)))
    return (grid / [FOV,FOV,.01]) @ frame.T


def snapshot_stub(frame):
    k = physical_grid(frame)
    m = dict(encoded_matrix=[N,N,1],recon_matrix=[N,N,1],encoded_fov_m=[FOV,FOV,.01],
             recon_fov_m=[FOV,FOV,.01], center_sample=N//2,center_line=N//2,
             center_partition=0,te_s=.005,tr_s=.04)
    grid = audit_cartesian_grid(k.T,[N]*N,{'LIN':LIN},m['encoded_matrix'],m['encoded_fov_m'])
    return dict(execution_sha256='a'*64,validation=dict(metadata=m,grid=grid,duration_s=.64))


@pytest.mark.parametrize('plane',list(PLANES))
def test_orthogonal_grid(plane):
    *_,frame,offset = PLANES[plane]
    snap = snapshot_stub(frame)
    r = check_shared_preview_profile(snap)
    np.testing.assert_array_equal(r,frame)
    k = physical_grid(frame)
    audit_acquisition_grid(k,snap['validation']['metadata'],r,{'LIN':LIN},snap['validation']['grid'])
    assert shared_normal_phase_bounds(k,r) == (0.,0.)
    # Corrupt physical k and the normal component independently.
    k[0] += .2*frame[:,0]
    with pytest.raises((ImportRejected,AssertionError)):
        audit_acquisition_grid(k,snap['validation']['metadata'],r,{'LIN':LIN},snap['validation']['grid'])
    with pytest.raises(ImportRejected):
        shared_normal_phase_bounds(k + frame[:,2],r)


def test_oblique_still_rejected():
    theta = .3
    r = np.array([[1.,0.,0.],[0.,np.cos(theta),-np.sin(theta)],[0.,np.sin(theta),np.cos(theta)]])
    snap = snapshot_stub(r)
    with pytest.raises(ImportRejected,match='orthogonal'):
        check_shared_preview_profile(snap)


@pytest.mark.parametrize('plane',['coronal','sagittal'])
def test_orthogonal_fit_with_serialization_residual(plane):
    # A tiny read-axis offset, like the 2.38e-5 cell readout offset seen
    # in the serialized GRE, interacts with the nonzero mean of LIN.
    # A Procrustes fit is then slightly rotated even on exact scanner axes.
    *_,frame,offset = PLANES[plane]
    snap = snapshot_stub(frame)
    m = snap['validation']['metadata']
    k = physical_grid(frame) + (2.38e-5/FOV)*frame[:,0]
    before = k.copy()
    grid = audit_cartesian_grid(k.T,[N]*N,{'LIN':LIN},m['encoded_matrix'],m['encoded_fov_m'])
    snap['validation']['grid'] = grid
    fitted = np.asarray(grid['logical_to_scanner'])
    assert 1e-8 < np.max(np.abs(fitted-frame)) < 1e-4
    np.testing.assert_array_equal(check_shared_preview_profile(snap),frame)
    # The RF report preserves the fitted frame. Only MRD geometry uses the
    # signed permutation; never pretend the fit itself was already exact.
    normal = frame[:,2]
    row = dict(gradient_hz_m=(2e5*normal).tolist(),rf_frequency_hz=2e5*offset,
               nominal_on_resonance_flip_rad=.1)
    geometry = dict(schema_version=1,status='passed_offline_rf_geometry',
        execution_sha256=snap['execution_sha256'],hardware='not_checked',
        logical_to_scanner=fitted.tolist(),prescribed_normal=normal.tolist(),
        prescribed_plane_offset_m=offset,excitations=[row]*N)
    r,position = check_shared_slice(snap,geometry)
    np.testing.assert_array_equal(r,frame)
    np.testing.assert_allclose(position,normal*offset,rtol=0,atol=1e-12)
    audit_acquisition_grid(k,m,r,{'LIN':LIN},grid)
    np.testing.assert_array_equal(k,before)
    # Canonical frame cannot substitute for the recorded original fit.
    geometry['logical_to_scanner'] = frame.tolist()
    with pytest.raises(AssertionError):
        check_shared_slice(snap,geometry)


def test_small_oblique_still_rejected():
    theta = 2e-4  # greater than the RF audit angular bound of 1e-4
    delta = np.array([[1.,0.,0.],[0.,np.cos(theta),-np.sin(theta)],[0.,np.sin(theta),np.cos(theta)]])
    r = PLANES['coronal'][-2] @ delta
    with pytest.raises(ImportRejected,match='orthogonal'):
        check_shared_preview_profile(snapshot_stub(r))


@pytest.mark.parametrize('mode',['near_repeat','full','wrong_value','nonrepeat','wrong_order'])
def test_mrpro_repeat_reduction_contract(mode):
    from services.recon.pulseq_reconstruction import _check_mrpro_reduced_coordinate
    # Preserve sub-microcell differences; reproduce MRpro's documented
    # singleton reduction but reject any other substitution or permutation.
    expected = (np.arange(4,dtype=np.float32)[None,None,None,:,None]
                + np.arange(3,dtype=np.float32)[None,None,None,None,:]*1e-7)
    actual = expected[...,:1].copy()
    if mode == 'full':
        actual = expected.copy()
    elif mode == 'wrong_value':
        actual[0,0,0,0,0] += 1e-8
    elif mode == 'nonrepeat':
        expected[0,0,0,0,-1] += 2e-6
    elif mode == 'wrong_order':
        actual = actual[:,:,:,::-1,:].copy()
    if mode in ('near_repeat','full'):
        _check_mrpro_reduced_coordinate(actual,expected)
    else:
        with pytest.raises((ImportRejected,AssertionError)):
            _check_mrpro_reduced_coordinate(actual,expected)


def test_mrpro_two_consecutive_reductions():
    from services.recon.pulseq_reconstruction import _check_mrpro_reduced_coordinate
    # The read-axis is initially reducible; the phase axis only becomes
    # reducible AFTER the first reduction. Both passes select real samples.
    expected = np.array([[0., .5e-6], [.8e-6, 1.7e-6]], dtype=np.float32)[None,None,None,:,:]
    actual = expected[...,:1,:1].copy()
    _check_mrpro_reduced_coordinate(actual,expected)
    with pytest.raises((ImportRejected,AssertionError)):
        _check_mrpro_reduced_coordinate(actual + 1e-8,expected)


@pytest.mark.parametrize('layout',['chronological','lin_sorted'])
def test_mrpro_exact_trajectory_construction(layout):
    import torch
    from mrpro.data import KTrajectory
    from services.recon.pulseq_reconstruction import _exact_mrpro_trajectory
    lin = np.array([2,0,3,1])
    xyz = np.empty((4,1,1,1,3,3),dtype=np.float32)
    xyz[...,0] = np.arange(3,dtype=np.float32)
    xyz[...,1] = lin[:,None,None,None,None]
    xyz[...,2] = np.array([2.842171e-16,5.4569681e-14,-8.9528385e-13,1.1368684e-15],
                          dtype=np.float32)[:,None,None,None,None]
    if layout == 'lin_sorted':
        xyz = xyz[np.argsort(lin)].reshape(1,1,1,4,3,3)
    before = xyz.copy()
    # This reproduces the failure, even with repeat_detection_tolerance=None.
    ordinary = KTrajectory.from_tensor(torch.from_numpy(xyz.copy()), stack_dim=-1,
        axes_order='xyz', repeat_detection_tolerance=None, grid_detection_tolerance=0.0)
    assert ordinary.kz.numel() == 1
    assert not np.array_equal(ordinary.kz.expand(xyz.shape[:-1]).cpu().numpy(),xyz[...,2])
    exact = _exact_mrpro_trajectory(xyz)
    assert isinstance(exact,KTrajectory)
    for axis,key in enumerate(('kx','ky','kz')):
        np.testing.assert_array_equal(getattr(exact,key).detach().cpu().numpy(),before[...,axis])
    # Independent input storage, even if a future operator mutates its tensor.
    exact.kz.add_(1.)
    np.testing.assert_array_equal(xyz,before)


def test_fixed_water_contract():
    spins = expected_spins()
    r = summarize_shared_phantom(spins,len(spins))
    assert r['sampling'] == SHARED_SAMPLING and r['spins']==6783
    spins[0,0] += .002
    with pytest.raises(AssertionError):
        summarize_shared_phantom(spins,len(spins))


def write_template(path,plane):
    """Independent 16x16, 64 mm FOV selective GRE with editable TE/TR."""
    from sequence_backend.soft_delay import provider, measure_gre
    pp = official_pypulseq()
    provider()
    system = pp.Opts(grad_raster_time=10e-6,block_duration_raster=10e-6,rf_raster_time=1e-6,
                   adc_raster_time=100e-9,rf_dead_time=0,rf_ringdown_time=0,adc_dead_time=0,
                   max_grad=40,grad_unit='mT/m',max_slew=170,slew_unit='T/m/s')
    seq = pp.Sequence(system=system)
    read_axis,phase_axis,select_axis,normal_sign,frame,offset = PLANES[plane]
    rf,gs,_ = pp.make_sinc_pulse(flip_angle=.1,duration=.002,slice_thickness=.01,
                     time_bw_product=4,apodization=.5,return_gz=True,use='excitation',system=system)
    gs.channel = select_axis
    gr = pp.make_trapezoid(channel=select_axis,amplitude=-gs.amplitude/2,
                  rise_time=gs.rise_time,flat_time=gs.flat_time,fall_time=gs.fall_time,system=system)
    rf.freq_offset = gs.amplitude*normal_sign*offset
    dwell = 40e-6
    amplitude = 1/(FOV*dwell)
    ro = pp.make_trapezoid(channel=read_axis,amplitude=amplitude,rise_time=100e-6,
                           flat_time=N*dwell,fall_time=100e-6,system=system)
    pre = pp.make_trapezoid(channel=read_axis,amplitude=-amplitude/2,rise_time=ro.rise_time,
                           flat_time=ro.flat_time,fall_time=ro.fall_time,system=system)
    adc = pp.make_adc(num_samples=N,dwell=dwell,delay=ro.rise_time,system=system)
    # Fixed duration of the prephasing block is set by the read prephaser.
    # The phase gradient (500 us effective area) fits entirely inside it.
    rf_block = pp.calc_duration(rf,gs)
    rephase_block = pp.calc_duration(gr)
    pre_block = pp.calc_duration(pre)
    ro_block = pp.calc_duration(ro,adc)
    te_base = rf_block-(rf.delay+rf.center)+rephase_block+pre_block+ro.rise_time+ro.flat_time/2
    d1,d2,d3 = .001,.001,.030
    tr_base = rf_block+rephase_block+pre_block+ro_block+d1+d2
    # Quantities are computed from event times, never adjusted to fit Koma.
    for lin in LIN:
        phase = (int(lin)-N//2)/FOV
        pe = [] if phase == 0 else [pp.make_trapezoid(channel=phase_axis,amplitude=phase/.0005,
                     rise_time=100e-6,flat_time=400e-6,fall_time=100e-6,system=system)]
        seq.add_block(rf,gs)
        seq.add_block(gr)
        seq.add_block(pre,*pe)
        seq.add_block(pp.make_soft_delay('TE',numID=0,offset=-te_base,factor=1,default_duration=d1))
        seq.add_block(ro,adc,pp.make_label('LIN','SET',int(lin)))
        seq.add_block(pp.make_soft_delay('TE',numID=0,offset=te_base+d1+d2,factor=-1,default_duration=d2))
        seq.add_block(pp.make_soft_delay('TR',numID=1,offset=-tr_base,factor=1,default_duration=d3))
    timing,_ = measure_gre(seq)
    assert timing['TE'] == pytest.approx(te_base+d1,abs=1e-9,rel=0)
    assert timing['TR'] == pytest.approx(tr_base+d3,abs=1e-9,rel=0)
    for key,value in dict(Name='shared_water_'+plane,FOV=[FOV,FOV,.01],
                ReconMatrix=[N,N,1],EncodedMatrix=[N,N,1],EncodedFOV=[FOV,FOV,.01],
                ReadoutOversamplingFactor=1,TrajectoryType='cartesian',**timing).items():
        seq.set_definition(key,value)
    ok,errors=seq.check_timing()
    assert ok,errors
    seq.write(str(path),create_signature=True,remove_duplicates=False)


@pytest.fixture(scope='module',params=list(PLANES))
def prepared(request,tmp_path_factory):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    plane = request.param
    *_,frame,offset = PLANES[plane]
    root = tmp_path_factory.mktemp('shared_'+plane)
    template = root/'template.seq'
    write_template(template,plane)
    lib = SequenceLibrary(root/'library')
    tid = lib.import_template(template)['id']
    preset = lib.save_protocol(tid,'Shared '+plane,{})
    folder = root/'snapshot'
    snapshot = prepare_snapshot(lib,tid,preset['id'],folder)
    geometry = audit_slice_file(folder/'execution.seq',frame[:,2],offset)
    r,position = check_shared_slice(snapshot,geometry)
    np.testing.assert_array_equal(r,frame)
    np.testing.assert_allclose(position,frame[:,2]*offset,rtol=0,atol=1e-12)
    return plane,root,folder,snapshot,geometry,r,position


def fourier_matrix(traj):
    yy,xx = np.meshgrid(np.arange(N)-N//2,np.arange(N)-N//2,indexing='ij')
    k = np.asarray(traj).reshape(-1,3)
    phase = (k[:,0,None]*xx.ravel()[None,:]+k[:,1,None]*yy.ravel()[None,:])/N
    return np.exp(-2j*np.pi*phase)/N


def test_analytic_rotated_complex_image(prepared):
    from services.acq.pulseq_backend import load_execution, koma_acquisition_data
    from services.acq.mrd import write_mrd
    from services.recon.pulseq_reconstruction import reconstruct_mrd
    plane,root,folder,snap,geometry,frame,position = prepared
    plan = load_execution(folder/'execution.seq',snap)
    events = plan['events']
    np.testing.assert_array_equal(events.labels['LIN'],LIN)
    # Complex asymmetric target in logical axes. No Koma output used to define
    # reference values. Use the actual nominal sample locations, not rounding.
    k = events.trajectory_cycles_m
    traj = (k @ frame)*np.asarray(snap['validation']['metadata']['encoded_fov_m'])
    truth = np.zeros((N,N),dtype=np.complex64)
    truth[3,5]=1+2j; truth[11,7]=-.25+.6j; truth[6,13]=.4-.2j
    signal = fourier_matrix(traj) @ truth.ravel()
    samples = np.column_stack((events.sample_times_s,k,signal.real,signal.imag))
    a = koma_acquisition_data(snap,frame,samples,plan['adc'],events,
                             position_m=position,geometry_scope=SHARED_GEOMETRY_SCOPE)
    path = root/'analytic.mrd'
    mrd = write_mrd(path,snap,a)
    span,absolute = shared_normal_phase_bounds(k,frame)
    report = dict(schema_version=1,backend='koma',status='acquired_raw_only',
        execution_sha256=snap['execution_sha256'],koma_version='0.15.0',hardware='not_checked',
        worker=dict(execution_sha256=snap['execution_sha256'],phantom=SHARED_PHANTOM_NAME,spins=6783),
        runtime_request=dict(sampling=SHARED_SAMPLING),
        model=dict(phantom=SHARED_PHANTOM_NAME,coils=1,slice_geometry=geometry,
             phantom_sampling=dict(sampling=SHARED_SAMPLING),
             through_plane_phase_span_bound_rad=span,through_plane_absolute_phase_bound_rad=absolute),mrd=mrd)
    image,result = reconstruct_mrd(path,snap,report)
    error = np.linalg.norm(image-truth)/np.linalg.norm(truth)
    assert error < 2e-4, error
    assert result['forward_residual_nrmse'] < 2e-4
    np.testing.assert_array_equal(result['logical_to_scanner'],frame)
    np.testing.assert_allclose(result['position_m'],position,rtol=0,atol=1e-12)
    print(plane,'analytic complex NRMSE:',float(error))


def test_real_shared_multiplane(prepared):
    if os.environ.get('MRI4ALL_TEST_KOMA')!='1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 to run shared-water Bloch acquisition')
    import ismrmrd
    from services.acq.shared_preview import run
    plane,root,folder,snap,geometry,frame,position = prepared
    output = root/'real_preview'
    before = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    report = run(folder,output,frame[:,2],PLANES[plane][-1],threads=min(4,available_cpu_count()))
    assert before == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    raw = output/'rawdata'
    acq,recon = report['acquisition'],report['reconstruction']
    assert acq['model']['phantom']==SHARED_PHANTOM_NAME
    assert acq['model']['slice_geometry']==geometry
    spins = np.loadtxt(raw/'phantom_spins.tsv',ndmin=2)
    np.testing.assert_allclose(spins,expected_spins(),rtol=0,atol=1e-12)
    assert acq['mrd']['roundtrip']=='passed' and acq['mrd']['readouts']==N
    with ismrmrd.File(str(raw/'acquisition.mrd'),'r') as f:
        rows = list(f['dataset'].acquisitions)
    for i,a in enumerate(rows):
        assert a.idx.kspace_encode_step_1 == LIN[i]
        np.testing.assert_array_equal(a.position,(position*1000).astype(np.float32))
        np.testing.assert_array_equal(np.column_stack((a.read_dir,a.phase_dir,a.slice_dir)),frame)
    data = np.stack([a.data[0] for a in rows]).ravel()
    traj = np.stack([a.traj for a in rows])
    # Independent direct DFT adjoint of the actual raw samples. This is an
    # end-to-end numerical check, not an analytical solution of continuous Bloch.
    expected = (fourier_matrix(traj).conj().T @ data).reshape(N,N)
    image = np.load(output/'mrpro/image_complex.npy',allow_pickle=False)
    assert image.shape == (N,N) and np.isfinite(image).all() and np.max(np.abs(image))>0
    error = np.linalg.norm(image-expected)/np.linalg.norm(expected)
    assert error < 2e-4, error
    assert recon['mrd_sha256']==acq['mrd']['sha256']
    print(plane,'real Fourier adjoint NRMSE:',float(error))
    print('PHANTOM SHA256:',acq['model']['phantom_sampling']['file_sha256'])
    print('PREVIEW:',output/'mrpro/preview.png')
