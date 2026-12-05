"""Independent fixed-phantom and small-tip checks; actual Julia is opt-in.

No service queues, hardware, or historical task data are touched.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PHANTOM_NAME = 'fixed_water_xyz_v1'
# Fixed physical slice prescriptions, not inferred from the simulated response.
PLANES = [('axial', [0., 0., 1.], .004),
          ('coronal', [0., -1., 0.], .004),
          ('sagittal', [1., 0., 0.], -.004)]


def expected_spins():
    """Independent specification of the coordinates, marker weights and tissue."""
    xyz = np.array([(x,y,z) for z in range(-16,17,2)
                    for y in range(-18,19,2) for x in range(-20,21,2)])
    rho = np.ones(len(xyz))
    rho[np.sum((xyz-[-8,6,4])**2,axis=1) <= 9] = 1.4
    rho[np.sum((xyz-[8,-6,-4])**2,axis=1) <= 16] = .6
    return np.column_stack((xyz*1e-3,rho,np.tile([1.2,.12,.12,0.],(len(xyz),1))))


def check_phantom(spins):
    expected = expected_spins()
    assert spins.shape == (6783,8)
    assert np.isfinite(spins).all()
    np.testing.assert_allclose(spins,expected,rtol=0,atol=1e-12)
    assert len(np.unique(spins[:,:3],axis=0)) == len(spins)


def small_tip_response(xyz, gradient_hz_m, frequency_hz, envelope, dt):
    """Magnitude of the independent small-tip, zero-order-held RF integral.

    Return Mxy / density, not a curve fitted to the Koma output. This omits
    relaxation and higher-order excitation effects; the test bounds both.
    """
    detuning = np.asarray(xyz) @ np.asarray(gradient_hz_m) - frequency_hz
    values, inverse = np.unique(detuning,return_inverse=True)
    t = (np.arange(len(envelope))+.5)*dt
    result = np.empty(len(values))
    # Chunk for bounded memory, even with a non-axis-aligned gradient.
    for start in range(0,len(values),128):
        f = values[start:start+128]
        result[start:start+len(f)] = (2*np.pi*dt * np.abs(np.exp(2j*np.pi*f[:,None]*t) @ envelope)
                                      * np.abs(np.sinc(f*dt)))
    return result[inverse]


def validate_profile(spins, state, normal, offset_m, gradient, frequency, envelope, dt, duration_s):
    """Check every spin against a physics reference and prescribed plane."""
    check_phantom(spins)
    assert state.shape == (len(spins),6) and np.isfinite(state).all()
    np.testing.assert_allclose(state[:,:3],spins[:,:3],rtol=0,atol=1e-12)
    rho = spins[:,3]
    mxy = np.hypot(state[:,3],state[:,4])/rho
    mz = state[:,5]/rho
    assert np.all(np.hypot(mxy,mz) <= 1.+1e-5), 'Magnetization exceeds equilibrium norm'
    assert np.all(mz > .98), 'Unexpected longitudinal saturation for the small-tip fixture'
    flip = float(2*np.pi*dt*abs(np.sum(envelope)))
    l1_angle = float(2*np.pi*dt*np.sum(np.abs(envelope)))
    assert .08 <= flip <= .12 and l1_angle <= .15
    reference = small_tip_response(spins[:,:3],gradient,frequency,envelope,dt)
    # Bound small-tip truncation by L1-angle^2/2 (longitudinal depletion)
    # and neglect of T2 decay by duration/T2. Add 0.005 of carrier flip as
    # a predeclared experimental sampling/serialization allowance. Do not
    # normalize by measured peak or shift a profile to make it pass.
    tolerance = float(l1_angle/flip*(.5*l1_angle**2+duration_s/np.min(spins[:,5]))+.005)
    assert tolerance <= .04, 'Fixture outside the narrow small-tip error budget'
    max_error = float(np.max(np.abs(mxy-reference))/flip)
    assert max_error <= tolerance, f'Pointwise slice profile error {max_error:.6g} > {tolerance:.6g}'
    distance = spins[:,:3] @ np.asarray(normal)
    # These orthogonal, grid-centred fixtures have planes sampled every 2 mm.
    centre = np.isclose(distance,offset_m,rtol=0,atol=1e-12)
    mirror = np.isclose(distance,-offset_m,rtol=0,atol=1e-12)
    outside = np.abs(distance-offset_m) >= .012-1e-12
    assert centre.any() and mirror.any() and outside.any()
    centre_mean = float(np.mean(mxy[centre])/flip)
    mirror_max = float(np.max(mxy[mirror])/flip)
    outside_max = float(np.max(mxy[outside])/flip)
    # Independent absolute excitation requirements for this 10 mm nominal,
    # apodized sinc test pulse (not for arbitrary imported RF families).
    assert .95 <= centre_mean <= 1.03, 'Carrier excitation amplitude incorrect'
    assert mirror_max < .15, 'Wrong sign of selected slice or excessive mirror leakage'
    assert outside_max < .08, 'Unexpected far-outside-slice excitation'
    positions = np.unique(distance)
    means = [np.mean(mxy[np.isclose(distance,d,rtol=0,atol=1e-12)]) for d in positions]
    peak_offset = float(positions[np.argmax(means)])
    assert abs(peak_offset-offset_m) <= .002+1e-12, 'Slice peak at wrong location'
    return dict(peak_offset_mm=peak_offset*1000, carrier_mxy_over_flip=centre_mean,
                mirror_mxy_over_flip=mirror_max, outside_mxy_over_flip=outside_max,
                pointwise_max_error_over_flip=max_error, tolerance=tolerance)


def analytic_fixture(plane):
    _, normal, offset = plane
    spins = expected_spins()
    dt = 1e-6
    t = (np.arange(2000)+.5)*dt-.001
    envelope = (.5+.5*np.cos(2*np.pi*t/.002))*np.sinc(2000*t)
    envelope *= .1/(2*np.pi*dt*np.sum(envelope))
    gradient = 200000*np.asarray(normal)
    freq = float(gradient @ (np.asarray(normal)*offset))
    profile = small_tip_response(spins[:,:3],gradient,freq,envelope,dt)
    rho = spins[:,3]
    state = np.column_stack((spins[:,:3],rho*profile,np.zeros(len(rho)),rho*np.sqrt(1-profile**2)))
    return spins,state,normal,offset,gradient,freq,envelope,dt,.0021


def test_shared_phantom_contract():
    spins = expected_spins()
    check_phantom(spins)
    np.testing.assert_allclose(spins[:,:3].min(axis=0),[-.02,-.018,-.016],rtol=0,atol=1e-12)
    np.testing.assert_allclose(spins[:,:3].max(axis=0),[.02,.018,.016],rtol=0,atol=1e-12)
    assert set(spins[:,3]) == {.6,1.,1.4}
    assert not np.array_equal(spins[:,3],spins[::-1,3])


def test_rectangular_small_tip_integral():
    xyz = np.array([[0.,0.,0.],[0.,0.,.002],[0.,0.,.005]])
    envelope = np.ones(1000)*10.
    actual = small_tip_response(xyz,[0.,0.,100000.],200.,envelope,1e-6)
    expected = 2*np.pi*10*.001*np.abs(np.sinc((100000*xyz[:,2]-200)*.001))
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('plane',PLANES,ids=[p[0] for p in PLANES])
def test_profile_reference(plane):
    result = validate_profile(*analytic_fixture(plane))
    assert result['pointwise_max_error_over_flip'] < 1e-12


@pytest.mark.parametrize('bad',['mirrored','wrong_axis','rescaled','zero','nan','coordinates','density','state_order'])
def test_reject_bad_profile(bad):
    args = list(analytic_fixture(PLANES[0]))
    spins,state,normal,offset,gradient,freq,envelope,dt,_ = args
    if bad in ('mirrored','wrong_axis'):
        g,f = (gradient,-freq) if bad=='mirrored' else (np.array([200000.,0.,0.]),freq)
        state[:,3] = spins[:,3]*small_tip_response(spins[:,:3],g,f,envelope,dt)
    if bad=='rescaled': state[:,3] *= .8
    if bad=='zero': state[:,3:5] = 0
    if bad=='nan': state[0,3] = np.nan
    if bad=='coordinates': state[0,0] += .001
    if bad=='density': spins[0,3] = 2.
    if bad=='state_order': state[:,3:] = state[::-1,3:]
    with pytest.raises(AssertionError):
        validate_profile(*args)


def test_real_koma_shared_slice_profiles(tmp_path):
    if os.environ.get('MRI4ALL_TEST_KOMA') != '1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 to run three real Koma RF profiles')
    from sequence_backend.registry import RASTERS, official_pypulseq, preflight
    from sequence_backend.slice_geometry import audit_slice_file, rf_envelope
    from test_slice_geometry import write_selective_gre

    output = tmp_path/'profiles'
    output.mkdir()
    fixtures = []
    for plane,normal,offset in PLANES:
        path = tmp_path/f'{plane}.seq'
        frame = write_selective_gre(path,plane,offset)
        np.testing.assert_allclose(frame[:,2],normal,rtol=0,atol=1e-12)
        data = path.read_bytes()
        report = audit_slice_file(path,normal,offset)
        assert report['status'] == 'passed_offline_rf_geometry'
        sha = hashlib.sha256(data).hexdigest()
        assert report['execution_sha256'] == sha
        _,rasters = preflight(data)
        pp = official_pypulseq()
        opts = pp.Opts(**{RASTERS[k]:v for k,v in rasters.items()},rf_dead_time=0,
                       rf_ringdown_time=0,adc_dead_time=0)
        seq = pp.Sequence(opts,use_block_cache=False)
        seq.read(str(path),detect_rf_use=False,remove_duplicates=False)
        row = report['excitations'][0]
        b = row['rf_block_id']
        envelope,dt = rf_envelope(seq.get_block(b).rf)
        fixtures.append((plane,path,sha,b,float(seq.block_durations[b]),normal,offset,
                         np.asarray(row['gradient_hz_m']),row['rf_frequency_hz'],envelope,dt))

    project = ROOT/'simulation/koma'
    launcher = (os.environ.get('MRI4ALL_JULIA') or shutil.which('julia')
                or str(Path.home()/'.juliaup/bin/julia'))
    available = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    threads = max(1,min(4,available))
    command = [launcher,'+1.13.4','--startup-file=no',f'--threads={threads}',
               f'--project={project}',str(project/'check_slice_profile.jl'),str(output)]
    for _,path,sha,*_ in fixtures:
        command.extend((str(path),sha))
    log = tmp_path/'koma_slice_profiles.log'
    try:
        with log.open('w') as stream:
            subprocess.run(command,cwd=ROOT,env=dict(os.environ,JULIA_PKG_OFFLINE='true'),
                           stdout=stream,stderr=subprocess.STDOUT,timeout=900,check=True)
    except (OSError,subprocess.SubprocessError):
        print(log.read_text(errors='replace')[-10000:] if log.exists() else 'No Julia log')
        raise
    spins_path = output/'phantom_spins.tsv'
    spins = np.loadtxt(spins_path,ndmin=2)
    check_phantom(spins)
    phantom_hash = hashlib.sha256(spins_path.read_bytes()).hexdigest()
    for i,(plane,path,sha,b,duration,normal,offset,gradient,freq,envelope,dt) in enumerate(fixtures,1):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        info = (output/f'profile_{i}.info').read_text().splitlines()
        assert len(info)==6 and info[0]==sha and int(info[1])==b and int(info[2])==threads
        assert float(info[3]) == pytest.approx(duration,abs=1e-9,rel=0)
        assert info[4:]==[PHANTOM_NAME,phantom_hash]
        state = np.loadtxt(output/f'profile_{i}.tsv',ndmin=2)
        result = validate_profile(spins,state,normal,offset,gradient,freq,envelope,dt,duration)
        print(f'{plane}: {result}')
    assert hashlib.sha256(spins_path.read_bytes()).hexdigest() == phantom_hash
    print('SHARED PHANTOM SHA256:',phantom_hash)
    print('FIXED 3D PHANTOM / THREE BLOCH RF PROFILES PASSED')
