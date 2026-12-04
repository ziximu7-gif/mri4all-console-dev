"""Pure profile and interpreter contract tests; no Julia or scanner needed."""
import numpy as np
import pytest

from sequence_backend.registry import ImportRejected
from services.acq.pulseq_backend import (
    check_profile, compare_interpreters, summarize_phantom, through_plane_phase_span,
)


def snapshot():
    return {'validation': {'metadata': {'encoded_matrix': [8, 2, 1], 'recon_matrix': [4, 2, 1]},
                           'duration_s': .006, 'grid': {'positive_x_readouts': 2,
                               'negative_x_readouts': 0, 'rev_disagreements_if_logical_read_is_positive_x': 0,
                               'lin_to_scanner_y_sign': -1}}}


def test_preview_profile():
    np.testing.assert_array_equal(check_profile(snapshot()), np.diag([1., -1., -1.]))
    s = snapshot()
    s['validation']['grid']['lin_to_scanner_y_sign'] = 1
    np.testing.assert_array_equal(check_profile(s), np.eye(3))


@pytest.mark.parametrize('bad', ['3d', 'matrix', 'duration', 'reverse', 'sign', 'rev'])
def test_reject_outside_preview(bad):
    s = snapshot()
    v = s['validation']
    if bad == '3d': v['metadata']['encoded_matrix'][2] = 2
    if bad == 'matrix': v['metadata']['encoded_matrix'][0] = 512
    if bad == 'duration': v['duration_s'] = 61
    if bad == 'reverse': v['grid']['negative_x_readouts'] = 1
    if bad == 'sign': v['grid']['lin_to_scanner_y_sign'] = None
    if bad == 'rev': v['grid']['rev_disagreements_if_logical_read_is_positive_x'] = 1
    with pytest.raises(ImportRejected): check_profile(s)


def tables():
    t = np.array([.001, .00102, .004, .00402])
    k = np.array([[-2., 1., 0.], [2., 1., 0.], [-2., 0., 0.], [2., 0., 0.]])
    adc = np.array([[3, 2, 20e-6, 0, .1, 0], [8, 2, 20e-6, 0, .3, 1]])
    rf = np.array([[1, .0001], [6, .0031]])
    return dict(t=t, k=k, adc=adc, rf=rf, duration_s=.006), np.column_stack((t, k, [1,2,3,4], [-1,2,-3,4])), adc.copy(), rf.copy()


def test_compare_exact_native_samples():
    reference, samples, adc, rf = tables()
    saved = samples.copy()
    assert compare_interpreters(reference, samples, adc, rf, .006) == {
        'adc_time_max_error_s': 0., 'kspace_max_error_cycles_m': 0., 'rf_center_max_error_s': 0.}
    np.testing.assert_array_equal(saved, samples)


@pytest.mark.parametrize('bad', ['time', 'k', 'count', 'phase', 'lin', 'rf', 'duration', 'zero', 'nan'])
def test_reject_interpreter_mismatch(bad):
    ref, samples, adc, rf = tables()
    duration = .006
    if bad == 'time': samples[0,0] += 1e-6
    if bad == 'k': samples[0,1] += .01
    if bad == 'count': adc[0,1] += 1
    if bad == 'phase': adc[0,4] += .1
    if bad == 'lin': adc[0,5] = 1
    if bad == 'rf': rf[0,1] += 1e-6
    if bad == 'duration': duration += 1e-5
    if bad == 'zero': samples[:,4:] = 0
    if bad == 'nan': samples[0,4] = np.nan
    with pytest.raises((ImportRejected, AssertionError)):
        compare_interpreters(ref, samples, adc, rf, duration)


def slab_spins():
    z = np.arange(-6, 7) * .0005
    lo = np.column_stack((np.zeros(13), np.zeros(13), z-.000125,
                          np.tile([.5, 1., .1, .05, 0.], (13, 1))))
    hi = lo.copy()
    hi[:, 2] += .00025
    return np.concatenate((lo, hi))


def test_finite_thickness_phantom_sampling():
    report = summarize_phantom(slab_spins(), 26)
    assert report['spin_spacing_m'] == [.002, .002, .00025]
    assert report['z_layers'] == 26 and report['density_weight_sum'] == 13
    np.testing.assert_allclose(report['scanner_bounds_m'][2], [-.003125,.003125])
    assert through_plane_phase_span([-.00096,-.00096], report['scanner_bounds_m']) == 0
    assert through_plane_phase_span([0.,.1], report['scanner_bounds_m']) == pytest.approx(2*np.pi*.003125*.1)


@pytest.mark.parametrize('bad', ['planar', 'pair', 'nan', 'density', 'count', 'spacing'])
def test_invalid_phantom_sampling(bad):
    spins = slab_spins()
    n = 26
    if bad == 'planar': spins[:, 2] = 0
    if bad == 'pair': spins[0, 4] += .1
    if bad == 'nan': spins[0, 0] = np.nan
    if bad == 'density': spins[0, 3] = 0
    if bad == 'count': n -= 2
    if bad == 'spacing': spins[[0,13], 0] = .001
    with pytest.raises((AssertionError, ImportRejected)): summarize_phantom(spins, n)


def test_through_plane_variation_rejected():
    report = summarize_phantom(slab_spins(), 26)
    with pytest.raises(ImportRejected): through_plane_phase_span([0.,1.], report['scanner_bounds_m'])


@pytest.mark.parametrize('timeout,threads', [(0,2), (float('inf'),2), (True,2), (900,0), (900,True), (900,2.5)])
def test_invalid_worker_options(timeout, threads):
    from services.acq.pulseq_backend import validate_worker_options
    with pytest.raises(ImportRejected):
        validate_worker_options(timeout, threads)


def test_worker_options_and_failure_log(tmp_path):
    from services.acq.pulseq_backend import validate_worker_options, preserve_worker_log
    validate_worker_options(3600, 4)
    task = tmp_path / 'task'
    task.mkdir()
    raw = task / 'rawdata'
    raw.mkdir()
    output = tmp_path / 'stage'
    output.mkdir()
    assert preserve_worker_log(output, task) is None
    (output / 'koma.log').write_text('timed out')
    first = preserve_worker_log(output, task)
    second = preserve_worker_log(output, task)
    assert first != second
    assert first.read_text() == second.read_text() == 'timed out'
    assert not list(raw.iterdir())


def stratified_spins():
    spins = slab_spins()
    rng = np.random.default_rng(20261204)
    dx = (rng.random((13,3))-.5)*[.002,.002,.00025]
    spins[:13,:3] += dx
    spins[13:,:3] -= dx
    return spins


def test_stratified_sampling_report():
    from services.acq.pulseq_backend import phantom_model_name
    base = slab_spins()
    spins = stratified_spins()
    report = summarize_phantom(spins, 26, sampling='stratified')
    assert report['sampling'] == 'antithetic_stratified'
    assert report['seed'] == 20261204 and report['nominal_z_strata'] == 26
    assert report['density_weight_sum'] == 13
    assert 'spin_spacing_m' not in report
    assert phantom_model_name('stratified').endswith('seed=20261204')
    np.testing.assert_allclose(spins[:13,:3]+spins[13:,:3],base[:13,:3]+base[13:,:3],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(spins[:,3:],base[:,3:])


@pytest.mark.parametrize('bad', ['outside_xy','outside_z','tissue','no_jitter','centroid','mode'])
def test_reject_invalid_stratification(bad):
    spins = stratified_spins()
    mode = 'stratified'
    if bad == 'outside_xy': spins[0,0] += .003; spins[13,0] -= .003
    if bad == 'outside_z': spins[0,2] -= .001; spins[13,2] += .001
    if bad == 'tissue': spins[0,4] += .2
    if bad == 'no_jitter': spins = slab_spins()
    if bad == 'centroid': spins[0,2] += .00002
    if bad == 'mode': mode = 'unknown'
    with pytest.raises((ImportRejected, AssertionError)):
        summarize_phantom(spins,26,sampling=mode)
