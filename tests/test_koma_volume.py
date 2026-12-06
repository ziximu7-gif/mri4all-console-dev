"""Native 3D CPU preview: independent contracts and opt-in real Koma/MRpro."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common.acquisition_data import validate_acquisition, volume_grid_context
from sequence_backend import adc_events, slice_position
from sequence_backend.registry import ImportRejected
from sequence_backend.slice_geometry import audit_rf_blocks
from services.acq import pulseq_backend as backend, mrd
from test_cartesian_volume import fixture_grid
from test_volume_mrd import context_from_grid


def make_context(path):
    path.write_bytes(b'local unit-test bytes; not a Pulseq file')
    ctx, events = context_from_grid(fixture_grid(), sha=sha256(path.read_bytes()).hexdigest())
    return ctx, events


def slab_sequence(ctx, events):
    frame = np.array(volume_grid_context(ctx)['logical_to_scanner'])
    g = 200000.*frame[:,2]
    blocks = {}
    for i, (rid, aid) in enumerate(zip(events.rf_block_ids, events.block_ids)):
        rf = NS(use='excitation', freq_ppm=0, phase_ppm=0, freq_offset=0.,
                phase_offset=i*.1, delay=50e-6, shape_dur=.001, center=.0005,
                t=np.array([0., .001]), signal=np.array([10.+0j, 10.+0j]))
        grad = [None if x == 0 else NS(type='trap', amplitude=x, delay=0., rise_time=50e-6,
                                      flat_time=.001, fall_time=50e-6) for x in g]
        blocks[int(rid)] = NS(rf=rf, adc=None, gx=grad[0], gy=grad[1], gz=grad[2])
        blocks[int(aid)] = NS(rf=None, adc=NS(), gx=None, gy=None, gz=None)
    return NS(block_events=blocks, get_block=blocks.__getitem__,
              evaluate_labels=lambda **kwargs: events.labels)


@pytest.fixture
def setup_volume(tmp_path, monkeypatch):
    execution = tmp_path/'volume.seq'
    ctx, events = make_context(execution)
    seq = slab_sequence(ctx, events)
    monkeypatch.setattr(adc_events, 'load_volume_context', lambda p: (ctx, events))
    monkeypatch.setattr(slice_position, '_read_sequence', lambda *args, **kwargs: seq)
    return execution, ctx, events, seq


def test_volume_reuses_rf_geometry_but_not_2d_admission(setup_volume):
    execution, ctx, events, seq = setup_volume
    got, e, slab = backend.audit_volume_preview(execution)
    assert got == ctx and e is events
    assert slab['execution_sha256'] == ctx['execution_sha256']
    assert len(slab['excitations']) == 20
    assert slab['small_tip_half_power_width_m'] == pytest.approx(.88589294/200., rel=1e-5)
    assert slab['hardware'] == slab['bloch_slice_profile'] == 'not_checked'
    with pytest.raises(ImportRejected):
        audit_rf_blocks(seq, volume_grid_context(ctx), [0.,0.,1.], 0.)
    with pytest.raises(ImportRejected):
        backend.shared_normal_phase_bounds(events.trajectory_cycles_m, np.eye(3))


@pytest.mark.parametrize('bad', ['rf_carrier','rf_ppm','rf_phase','wrong_axis','missing_gradient','ramp',
    'flip','width','unpaired','changed_envelope','arbitrary_gradient','missing_rf','duration', 'hash'])
def test_volume_slab_rejects_bad_geometry(setup_volume, monkeypatch, bad):
    execution, ctx, events, seq = setup_volume
    first = seq.get_block(events.rf_block_ids[0]); second = seq.get_block(events.rf_block_ids[1])
    if bad == 'rf_carrier':
        for rid in events.rf_block_ids: seq.get_block(rid).rf.freq_offset = 1.
    if bad == 'rf_ppm': first.rf.freq_ppm = 1.
    if bad == 'rf_phase': first.rf.phase_offset = np.nan
    if bad == 'wrong_axis': first.gx, first.gz = first.gz, None
    if bad == 'missing_gradient': first.gz = None
    if bad == 'ramp': first.rf.delay = 0.
    if bad == 'flip':
        for rid in events.rf_block_ids: seq.get_block(rid).rf.signal *= 3.
    if bad == 'width':
        for rid in events.rf_block_ids: seq.get_block(rid).gz.amplitude = 1000.
    if bad == 'unpaired': seq.get_block(events.block_ids[0]).adc = None
    if bad == 'changed_envelope': second.rf.signal *= 1.1
    if bad == 'arbitrary_gradient': seq.get_block(events.block_ids[0]).gx = NS(type='grad')
    if bad == 'missing_rf': first.rf = None
    if bad == 'duration':
        monkeypatch.setattr(adc_events, 'load_volume_context', lambda p: (ctx, replace(events, duration_s=61.)))
    if bad == 'hash': execution.write_bytes(b'changed')
    with pytest.raises((ImportRejected, AssertionError)):
        backend.audit_volume_preview(execution)


def volume_tables(events):
    ref = backend._execution_reference(events)
    signal = np.arange(len(ref['t']))*.001 + 1j*np.linspace(1.,2.,len(ref['t']))
    samples = np.column_stack((ref['t'],ref['k'],signal.real,signal.imag))
    partitions = np.column_stack((events.block_ids,events.labels['PAR']))
    slices = np.column_stack((events.block_ids,events.labels['SLC']))
    return samples, ref['adc'], ref['rf'], partitions, slices


def fixed_spins():
    # The existing shared phantom geometry, not an actual worker run.
    xyz = np.asarray([(x,y,z) for z in range(-16,17,2) for y in range(-18,19,2) for x in range(-20,21,2)])
    rho = np.ones(len(xyz))
    rho[np.sum((xyz-[-8,6,4])**2,axis=1)<=9] = 1.4
    rho[np.sum((xyz-[8,-6,-4])**2,axis=1)<=16] = .6
    return np.column_stack((xyz*1e-3,rho,np.tile([1.2,.12,.12,0.],(len(xyz),1))))


def write_worker_fixture(directory, events, threads=1):
    samples, adc, rf, par, slc = volume_tables(events)
    for name,value in [('adc_samples.tsv',samples),('adc_events.tsv',adc),('rf_centers.tsv',rf),
                       ('adc_partitions.tsv',par),('adc_slices.tsv',slc),('phantom_spins.tsv',fixed_spins())]:
        np.savetxt(directory/name,value,delimiter='\t')
    (directory/'koma.log').write_text('test fixture, no real worker\n')
    (directory/'koma_info.txt').write_text('\n'.join(map(str,[events.execution_sha256,len(fixed_spins()),threads,
                                                events.duration_s,backend.SHARED_PHANTOM_NAME]))+'\n')
    return backend._volume_worker_info(directory)


@pytest.mark.parametrize('bad', [None,'partition','partition_id','partition_order','slice','slice_id','shape','nan'])
def test_independent_partition_slice_verification(setup_volume, bad):
    _, _, e, _ = setup_volume
    _, _, _, par, slc = volume_tables(e)
    if bad == 'partition': par[0,1] += 1
    if bad == 'partition_id': par[0,0] += 1
    if bad == 'partition_order': par = par[::-1]
    if bad == 'slice': slc[0,1] = 1
    if bad == 'slice_id': slc[0,0] += 1
    if bad == 'shape': slc = slc[:,:1]
    if bad == 'nan': par = par.astype(float); par[0,1] = np.nan
    if bad is None: backend.compare_volume_labels(e, par, slc)
    else:
        with pytest.raises((ImportRejected, AssertionError)): backend.compare_volume_labels(e, par, slc)


@pytest.mark.parametrize('bad', [None,'k','lin','time','par','rf','phantom','zero'])
def test_volume_worker_data(setup_volume, tmp_path, bad):
    _, ctx, e, _ = setup_volume
    raw = tmp_path/'worker'; raw.mkdir(); info = write_worker_fixture(raw,e)
    if bad:
        name,col = {'k':('adc_samples.tsv',1),'lin':('adc_events.tsv',5),'time':('adc_samples.tsv',0),
            'par':('adc_partitions.tsv',1),'rf':('rf_centers.tsv',1),'phantom':('phantom_spins.tsv',0),
            'zero':('adc_samples.tsv',4)}[bad]
        values = np.loadtxt(raw/name,ndmin=2)
        if bad == 'zero': values[:,4:]=0
        else: values[0,col]+=1.
        np.savetxt(raw/name,values)
        with pytest.raises((ImportRejected, AssertionError)): backend._volume_worker_data(ctx,e,raw,info)
    else:
        a, errors, phantom = backend._volume_worker_data(ctx,e,raw,info)
        samples=np.loadtxt(raw/'adc_samples.tsv')
        np.testing.assert_array_equal(a.signal.ravel(),samples[:,4]+1j*samples[:,5])
        np.testing.assert_array_equal(a.trajectory.reshape(-1,3),samples[:,1:4])
        assert validate_acquisition(a,ctx)['readout_count']==20
        assert a.backend=='koma' and a.trajectory_source=='koma_simulated'
        assert max(errors.values())==0. and phantom['spins']==6783


@pytest.fixture
def fake_run(setup_volume, tmp_path, monkeypatch):
    execution, ctx, e, _ = setup_volume
    calls=[]
    def run(source,out,expected_hash,**kwargs):
        assert source==execution and expected_hash==ctx['execution_sha256'] and kwargs['sampling']=='volume_water'
        calls.append('worker')
        return write_worker_fixture(out,e,kwargs['threads'])
    def writer(path,snapshot,acquisition,*,events):
        calls.append('writer')
        assert snapshot==ctx and events is e
        validate_acquisition(acquisition,snapshot)
        path.write_bytes(b'fake MRD for transaction test; not actual ISMRMRD')
        return dict(sha256=sha256(path.read_bytes()).hexdigest(),backend='koma')
    monkeypatch.setattr(backend,'run_koma',run)
    monkeypatch.setattr(mrd,'write_mrd',writer)
    raw=tmp_path/'rawdata'; raw.mkdir()
    return execution,ctx,e,raw,calls


@pytest.mark.parametrize('bad',[None,'raw_hash','report_file','slab_report','worker_report','error_report',
                               'phantom_report','hardware','mrd_hash','sampling','symlink'])
def test_atomic_volume_and_bundle_verification(fake_run,bad):
    execution,ctx,e,raw,calls=fake_run
    report=backend.acquire_volume(execution,raw,threads=1)
    assert calls==['worker','writer'] and report['acquisition']=='not_authorized'
    assert set(report['files_sha256'])==set(backend.VOLUME_RAW_FILES)
    assert set(p.name for p in raw.iterdir())==set(backend.VOLUME_RAW_FILES)|{'acquisition.json'}
    if bad is None:
        a=backend.verify_volume_bundle(execution,raw,ctx,e,report)
        assert a.signal.shape==(20,1,8)
    else:
        if bad=='raw_hash': (raw/'adc_partitions.tsv').write_text('tampered')
        elif bad=='report_file': (raw/'acquisition.json').write_text('{}')
        elif bad=='slab_report': report['slab_geometry']['small_tip_half_power_width_m']*=2
        elif bad=='worker_report': report['worker']['spins']-=1
        elif bad=='error_report': report['interpreter_comparison']['adc_time_max_error_s']=1.
        elif bad=='phantom_report': report['phantom']['spins']-=1
        elif bad=='hardware': report['hardware']='checked'
        elif bad=='mrd_hash': report['mrd']['sha256']='0'*64
        elif bad=='sampling': report['runtime_request']['sampling']='shared_water'
        elif bad=='symlink':
            path=raw/'koma.log'; target=raw.parent/'copy.log'; path.rename(target); path.symlink_to(target)
        if bad!='report_file': (raw/'acquisition.json').write_text(json.dumps(report))
        with pytest.raises((ImportRejected,AssertionError)): backend.verify_volume_bundle(execution,raw,ctx,e,report)


@pytest.mark.parametrize('failure',['cancel_before','nonempty','worker','bad_par','writer','changed_source','cancel_after'])
def test_volume_failure_never_publishes(fake_run,monkeypatch,failure):
    execution,ctx,e,raw,calls=fake_run
    stop=raw.parent/'STOP'; before=set(raw.iterdir())
    if failure=='cancel_before': stop.touch()
    if failure=='nonempty': (raw/'existing').touch(); before=set(raw.iterdir())
    old_worker=backend.run_koma; old_writer=mrd.write_mrd
    def run(*args,**kwargs):
        if failure=='worker': raise RuntimeError('test worker failure')
        info=old_worker(*args,**kwargs)
        if failure=='bad_par': (args[1]/'adc_partitions.tsv').write_text('0 0')
        if failure=='cancel_after': stop.touch()
        return info
    def write(*args,**kwargs):
        if failure=='writer': raise RuntimeError('test writer failure')
        result=old_writer(*args,**kwargs)
        if failure=='changed_source': execution.write_bytes(b'changed')
        return result
    monkeypatch.setattr(backend,'run_koma',run); monkeypatch.setattr(mrd,'write_mrd',write)
    with pytest.raises((ImportRejected,AssertionError,RuntimeError)):
        backend.acquire_volume(execution,raw,threads=1,stop_path=stop)
    assert set(raw.iterdir())==before


@pytest.mark.parametrize('matrix,centric',[((8,5,4),False),((7,4,3),True)],ids=['linear','centric'])
def test_real_volume_slab_audit(tmp_path,matrix,centric):
    from test_cartesian_volume_real import write_native_volume
    execution=tmp_path/'volume.seq'; write_native_volume(execution,matrix=matrix,centric=centric)
    ctx,events,slab=backend.audit_volume_preview(execution)
    assert len(slab['excitations'])==matrix[1]*matrix[2]
    assert 0<slab['small_tip_half_power_width_m']<=ctx['validation']['metadata']['encoded_fov_m'][2]
    assert slab['execution_sha256']==ctx['execution_sha256']
    print('Native slab spectral width [mm]:',slab['small_tip_half_power_width_m']*1000,flush=True)


@pytest.mark.skipif(os.environ.get('MRI4ALL_REAL_KOMA_VOLUME')!='1',reason='opt-in real Julia/KomaMRI run')
@pytest.mark.parametrize('matrix,centric',[((8,5,4),False),((7,4,3),True)],ids=['linear','centric'])
def test_real_koma_volume(tmp_path,monkeypatch,matrix,centric):
    import ismrmrd
    from common.koma_preview import available_cpu_count
    from services.recon.pulseq_reconstruction import reconstruct_volume_mrd
    from test_cartesian_volume_real import write_native_volume
    from test_volume_mrd_real import independent_adjoint,compare_complex
    execution=tmp_path/'volume.seq'; pairs=write_native_volume(execution,matrix=matrix,centric=centric)
    original=execution.read_bytes(); raw=tmp_path/'rawdata'; raw.mkdir()
    calls=[]; real=backend.run_koma
    def observed(*args,**kwargs):
        calls.append((Path(args[0]),args[2],kwargs['sampling']))
        return real(*args,**kwargs)
    monkeypatch.setattr(backend,'run_koma',observed)
    report=backend.acquire_volume(execution,raw,threads=min(2,available_cpu_count()))
    assert calls==[(execution,sha256(original).hexdigest(),'volume_water')]
    assert report['worker']['phantom']==backend.SHARED_PHANTOM_NAME
    path=raw/'acquisition.mrd'
    with ismrmrd.File(str(path),'r') as f: acqs=list(f['dataset'].acquisitions)
    assert [(int(q.idx.kspace_encode_step_2),int(q.idx.kspace_encode_step_1)) for q in acqs]==pairs
    assert all(q.idx.slice==0 for q in acqs)
    samples=np.loadtxt(raw/'adc_samples.tsv',ndmin=2)
    nx,ny,nz=matrix
    data=np.stack([q.data for q in acqs]); traj=np.stack([q.traj for q in acqs])
    np.testing.assert_array_equal(data,(samples[:,4]+1j*samples[:,5]).reshape(ny*nz,1,nx).astype(np.complex64))
    # Native fixture is scanner XYZ; actual Koma coordinates are not snapped.
    np.testing.assert_array_equal(traj,(samples[:,1:4].reshape(ny*nz,nx,3)*[.064,.080,.032]).astype(np.float32))
    image,result=reconstruct_volume_mrd(path,execution,report['mrd'],koma_report=report)
    assert image.shape==(1,nz,ny,nx) and result['status']=='reconstructed_offline_koma_volume'
    assert not result['additional_phase_correction'] and result['coil_combination']=='none'
    err,_=compare_complex(image,independent_adjoint(data,traj,matrix))
    np.save(tmp_path/'volume_complex.npy',image)
    np.save(tmp_path/'volume_magnitude.npy',np.abs(image))
    (tmp_path/'reconstruction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Real 3D Koma/MRpro complex NRMSE:',err,'output:',tmp_path,flush=True)
    assert execution.read_bytes()==original and backend._volume_files(raw)==report['files_sha256']
    with pytest.raises(ImportRejected): reconstruct_volume_mrd(path,execution,report['mrd'])
