"""Offline rigid FOV transform and real Koma worker/receiver regression.

Legacy queue/MRD paths must still reject oblique files; the explicit mode is tested separately.
"""
from copy import deepcopy
import hashlib
import os
from types import SimpleNamespace

import numpy as np
import pytest

from common.geometry import ScanGeometry
from common.koma_preview import (check_shared_preview_profile, check_preview_request,
                                 SharedWaterPreviewOptions, KomaPreviewOptions)
from sequence_backend.registry import ImportRejected
from sequence_backend.slice_geometry import proper_rotation, audit_slice_file, rf_envelope
from sequence_backend.fov_position import (audit_fov_execution, FRAME_DEFINITION,
                                            CENTER_DEFINITION, OBLIQUE_STATUS)
from sequence_backend.oblique_rotation import rotation_between, derive_oblique_template

# Exactly representable, non-axis-aligned rotation about the logical read
# direction: source prephaser has DIFFERENT read and phase timing, so a
# general mixing of those waveforms cannot remain a single trap on each axis.
LOCAL_TILT = np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])
LOCAL_CENTER = np.array([.0053,-.004,.006])
FOV = np.array([.064,.064,.01])


def trap(channel, amplitude, flat=400e-6):
    return SimpleNamespace(type='trap',channel=channel,amplitude=amplitude,
                           delay=20e-6,rise_time=100e-6,flat_time=flat,fall_time=100e-6)


@pytest.mark.parametrize('bad',[np.zeros((3,3)),np.diag([1.,1.,-1.]),
                                 np.diag([1.01,1.,1.]),np.ones((3,3)),
                                 np.full((3,3),np.nan),np.eye(2)])
def test_invalid_rotation(bad):
    with pytest.raises(ImportRejected): proper_rotation(bad)


@pytest.mark.parametrize('plane',['axial','coronal','sagittal'])
def test_position_phase_invariant(plane):
    from test_koma_multiplane import PLANES
    frame=PLANES[plane][-2]
    target=frame@LOCAL_TILT
    q=rotation_between(frame,target)
    center=target@LOCAL_CENTER
    np.testing.assert_allclose(q@frame,target,atol=1e-12,rtol=0)
    k=np.random.default_rng(42).normal(size=(30,3))@frame.T*100
    old_center=q.T@center
    np.testing.assert_allclose((k@q.T)@center,k@old_center,atol=1e-12,rtol=0)
    g=frame[:,2]*200000.
    assert (q@g)@center == pytest.approx(g@old_center,abs=1e-10)


def test_exact_trap_general_rotation():
    from sequences.common.gradient_transform import _rotate_trapezoid_specs
    q=LOCAL_TILT@np.array([[.6,-.8,0.],[.8,.6,0.],[0.,0.,1.]])
    grads=[trap('x',1000.),trap('y',-2300.),trap('z',1700.)]
    specs=_rotate_trapezoid_specs(grads,q)
    expected=q@np.array([1000.,-2300.,1700.])
    assert len(specs)==3
    for axis,amplitude,delay,rise,flat,fall in specs:
        assert amplitude==pytest.approx(expected['xyz'.index(axis)],abs=1e-10)
        assert (delay,rise,flat,fall)==(20e-6,100e-6,400e-6,100e-6)


def test_exact_trap_different_timing_disjoint_axes():
    from sequences.common.gradient_transform import _rotate_trapezoid_specs
    specs=_rotate_trapezoid_specs([trap('x',1000.,640e-6),trap('y',400.)],LOCAL_TILT)
    assert [(s[0],s[4]) for s in specs]==[('x',640e-6),('y',400e-6),('z',400e-6)]
    np.testing.assert_allclose([s[1] for s in specs],[1000.,320.,240.],atol=1e-10,rtol=0)


@pytest.mark.parametrize('case',['incompatible','arbitrary','duplicate','negative','nan','reflection'])
def test_reject_inexact_traps(case):
    from sequences.common.gradient_transform import _rotate_trapezoid_specs
    q=LOCAL_TILT
    grads=[trap('y',1000.),trap('z',-2000.)]
    if case=='incompatible': grads[1].flat_time=200e-6
    if case=='arbitrary': grads[1].type='grad'
    if case=='duplicate': grads[1].channel='y'
    if case=='negative': grads[1].delay=-1e-6
    if case=='nan': grads[1].amplitude=np.nan
    if case=='reflection': q=np.diag([1.,1.,-1.])
    with pytest.raises(ValueError): _rotate_trapezoid_specs(grads,q)


def test_actual_constructor_limits_and_timing():
    from sequence_backend.registry import official_pypulseq
    from sequences.common.gradient_transform import transform_gradient_events
    pp=official_pypulseq()
    system=pp.Opts(max_grad=40,grad_unit='mT/m',max_slew=170,slew_unit='T/m/s')
    g=pp.make_trapezoid(channel='y',amplitude=1000.,rise_time=100e-6,
                        flat_time=400e-6,fall_time=100e-6,system=system)
    # The official get_block trap does not require legacy first/last attributes.
    for key in ('first','last'):
        if hasattr(g,key): delattr(g,key)
    out=transform_gradient_events([g],LOCAL_TILT,system,preserve_trapezoids=True)
    assert all(x.type=='trap' for x in out)
    np.testing.assert_allclose([x.amplitude for x in out],[800.,600.],atol=1e-10,rtol=0)
    bad=deepcopy(g); bad.amplitude=system.max_grad*2
    with pytest.raises(ValueError,match='limits'):
        transform_gradient_events([bad],LOCAL_TILT,system,preserve_trapezoids=True)


@pytest.fixture(scope='module',params=['axial','coronal','sagittal'])
def compiled(request,tmp_path_factory):
    from test_koma_multiplane import PLANES
    from test_fov_position import write_spoiled_template
    from sequence_backend.library import SequenceLibrary
    from test_koma_adc_receiver import materialized
    root=tmp_path_factory.mktemp('oblique_'+request.param)
    frame=PLANES[request.param][-2]
    target=frame@LOCAL_TILT
    center=target@LOCAL_CENTER
    source=root/'source.seq'; write_spoiled_template(source,request.param)
    saved=source.read_bytes()
    library=SequenceLibrary(root/'library')
    output=root/'rotated'
    report=derive_oblique_template(source,output,ScanGeometry(center,FOV,target))
    assert source.read_bytes()==saved
    assert report['acquisition']=='not_authorized'
    item=materialized(root,output/'template.seq',library,'edited')
    return SimpleNamespace(root=root,frame=target,center=center,source=source,
                           item=item,library=library,report=report,template=output/'template.seq')


def test_rotated_serialized_execution(compiled):
    c=compiled
    item=c.item
    position=item.snapshot['validation']['fov_position']
    assert position['status']==OBLIQUE_STATUS
    assert position==audit_fov_execution(item.path,item.snapshot,events=item.plan['events'])
    np.testing.assert_allclose(position['logical_to_scanner'],c.frame,atol=1e-8,rtol=0)
    np.testing.assert_allclose(position['center_scanner_m'],c.center,atol=1e-8,rtol=0)
    grid=item.plan['events'].trajectory_cycles_m @ c.frame
    assert np.max(np.abs(grid[:,2])) < .01
    assert np.any(item.plan['events'].frequency_hz != 0.)
    # Metadata, TE/TR and offsets are validated by the real library even
    # after materialized() changes TE/TR from the template defaults.
    assert c.report['verification']['max_trajectory_error_cells'] <= 2e-4


def test_rotated_legacy_queue_stays_closed(compiled):
    c=compiled; item=c.item
    with pytest.raises(ImportRejected,match='offline-only'):
        check_preview_request(item.snapshot,item.path,KomaPreviewOptions(threads=1))
    with pytest.raises(ImportRejected,match='offline-only'):
        check_preview_request(item.snapshot,item.path,SharedWaterPreviewOptions(
            sampling='shared_water',threads=1,normal_axis='z',offset_mm=0.))
    from services.acq.pulseq_backend import require_verified_mrd_reference
    with pytest.raises(ImportRejected):
        require_verified_mrd_reference(item.plan['events'],item.snapshot['validation']['fov_position'])


def test_resigned_false_frame_rejected(compiled,tmp_path):
    from sequence_backend.slice_position import _read_sequence
    c=compiled
    seq=_read_sequence(c.template,template=True)
    # Valid proper rotation, but not the physical direction of this sequence.
    seq.set_definition(FRAME_DEFINITION,(c.frame@LOCAL_TILT).ravel().tolist())
    path=tmp_path/'false_frame.seq'; seq.write(str(path),create_signature=True,remove_duplicates=False)
    with pytest.raises(ImportRejected,match='frame disagrees'):
        c.library.import_template(path)


def test_resigned_false_center_rejected(compiled,tmp_path):
    from sequence_backend.slice_position import _read_sequence
    c=compiled
    seq=_read_sequence(c.template,template=True)
    seq.set_definition(CENTER_DEFINITION,(c.center+.001*c.frame[:,1]).tolist())
    path=tmp_path/'false_center.seq'; seq.write(str(path),create_signature=True,remove_duplicates=False)
    with pytest.raises(ImportRejected,match='ADC phase disagrees'):
        c.library.import_template(path)


def test_incompatible_rotation_does_not_publish(tmp_path):
    from test_fov_position import write_spoiled_template
    source=tmp_path/'source.seq'; write_spoiled_template(source,'axial')
    q=np.array([[.6,-.8,0.],[.8,.6,0.],[0.,0.,1.]])
    out=tmp_path/'invalid'
    before=source.read_bytes()
    with pytest.raises(ValueError,match='incompatible trapezoid timing'):
        derive_oblique_template(source,out,ScanGeometry(q@LOCAL_CENTER,FOV,q))
    assert not out.exists() and source.read_bytes()==before


def test_real_rotated_worker(compiled):
    if os.environ.get('MRI4ALL_TEST_KOMA')!='1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 for actual rotated worker')
    from test_koma_adc_receiver import run_worker
    from test_koma_slice_profile import check_phantom
    from common.koma_preview import shared_normal_phase_bounds
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.library import SequenceLibrary
    from test_koma_adc_receiver import materialized, receiver_ramp, nrmse
    c=compiled; item=c.item
    got=run_worker(c,item,'rotated')
    check_phantom(np.loadtxt(got.output/'phantom_spins.tsv',ndmin=2))
    shared_normal_phase_bounds(got.samples[:,1:4],c.frame)
    # Recompile an identical tilted acquisition at the same normal distance,
    # but at zero in-plane offset. This is a separate actual simulation.
    out=c.root/'normal_only'
    derive_oblique_template(c.source,out,ScanGeometry(c.frame[:,2]*LOCAL_CENTER[2],FOV,c.frame))
    base=materialized(c.root,out/'template.seq',c.library,'normal_only_edited')
    baseline=run_worker(c,base,'normal_only')
    assert got.phantom_hash==baseline.phantom_hash
    np.testing.assert_allclose(got.samples[:,:4],baseline.samples[:,:4],atol=1e-9,rtol=0)
    # Compare against independent spatial phase, not the receiver implementation.
    shift=c.frame[:,:2]@LOCAL_CENTER[:2]
    expected=baseline.signal*np.exp(2j*np.pi*(baseline.samples[:,1:4]@shift))
    error=nrmse(got.signal,expected)
    assert error<3e-4, error
    assert nrmse(got.signal,baseline.signal)>1e-2
    print('ROTATED WORKER / POSITIONED RECEIVER NRMSE:',error)


def test_real_rotated_rf_profile(compiled,tmp_path):
    if os.environ.get('MRI4ALL_TEST_KOMA')!='1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 for actual rotated RF state')
    import shutil
    import subprocess
    from pathlib import Path
    from common.koma_preview import available_cpu_count
    from sequence_backend.slice_position import _read_sequence, _gradient
    from test_koma_slice_profile import ROOT, PHANTOM_NAME, check_phantom, small_tip_response
    c=compiled; item=c.item
    src=_read_sequence(c.source,template=True)
    old_rf=next(src.get_block(i) for i in src.block_events if src.get_block(i).rf is not None)
    q=np.asarray(c.report['source_to_target_scanner'])
    gradient=q@_gradient(old_rf)
    frequency=float(gradient@c.center)
    envelope,dt=rf_envelope(old_rf.rf)
    normal=c.frame[:,2]; offset=float(normal@c.center)
    report=audit_slice_file(item.path,normal,offset)
    row=report['excitations'][0]
    sha=hashlib.sha256(item.path.read_bytes()).hexdigest()
    assert report['execution_sha256']==sha
    block=row['rf_block_id']
    seq=_read_sequence(item.path)
    duration=float(seq.block_durations[block])
    output=tmp_path/'profile'; output.mkdir()
    project=ROOT/'simulation/koma'
    launcher=(os.environ.get('MRI4ALL_JULIA') or shutil.which('julia')
              or str(Path.home()/'.juliaup/bin/julia'))
    threads=min(4,available_cpu_count())
    cmd=[launcher,'+1.13.4','--startup-file=no',f'--threads={threads}',
         f'--project={project}',str(project/'check_slice_profile.jl'),str(output),str(item.path),sha]
    log=tmp_path/'profile.log'
    try:
        with log.open('w') as stream:
            subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,JULIA_PKG_OFFLINE='true'),
                           stdout=stream,stderr=subprocess.STDOUT,timeout=900,check=True)
    except (OSError,subprocess.SubprocessError):
        print(log.read_text(errors='replace')[-10000:] if log.exists() else 'No Julia log')
        raise
    spins_path=output/'phantom_spins.tsv'
    spins=np.loadtxt(spins_path,ndmin=2); check_phantom(spins)
    info=(output/'profile_1.info').read_text().splitlines()
    assert len(info)==6 and info[0]==sha and int(info[1])==block and int(info[2])==threads
    assert float(info[3])==pytest.approx(duration,abs=1e-9,rel=0)
    assert info[4:]==[PHANTOM_NAME,hashlib.sha256(spins_path.read_bytes()).hexdigest()]
    state=np.loadtxt(output/'profile_1.tsv',ndmin=2)
    assert state.shape==(len(spins),6) and np.isfinite(state).all()
    np.testing.assert_allclose(state[:,:3],spins[:,:3],atol=1e-12,rtol=0)
    mxy=np.hypot(state[:,3],state[:,4])/spins[:,3]
    mz=state[:,5]/spins[:,3]
    assert np.all(np.hypot(mxy,mz)<=1.+1e-5) and np.all(mz>.98)
    flip=float(2*np.pi*dt*abs(np.sum(envelope)))
    l1_angle=float(2*np.pi*dt*np.sum(np.abs(envelope)))
    assert .08<=flip<=.12 and l1_angle<=.15
    tolerance=float(l1_angle/flip*(.5*l1_angle**2+duration/np.min(spins[:,5]))+.005)
    assert tolerance<=.04
    expected=small_tip_response(spins[:,:3],gradient,frequency,envelope,dt)
    error=float(np.max(np.abs(mxy-expected))/flip)
    assert error<=tolerance, (error,tolerance)
    distance=spins[:,:3]@normal
    near=np.abs(distance-offset)<=.0005
    mirror=np.abs(distance+offset)<=.0005
    outside=np.abs(distance-offset)>=.012-1e-12
    assert near.any() and mirror.any() and outside.any()
    assert .93<=float(np.mean(mxy[near])/flip)<=1.03
    assert float(np.max(mxy[mirror])/flip)<.15
    assert float(np.max(mxy[outside])/flip)<.08
    assert hashlib.sha256(item.path.read_bytes()).hexdigest()==sha
    print('ROTATED BLOCH RF MAX ERROR / FLIP:',error,'BOUND:',tolerance)
