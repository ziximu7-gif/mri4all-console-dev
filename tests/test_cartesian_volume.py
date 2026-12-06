"""Independent numerical tests of the new full 3D grid primitive."""
from copy import deepcopy
from itertools import permutations, product

import numpy as np
import pytest
from sequence_backend.trajectory import (audit_cartesian_volume_grid,
        VOLUME_GRID_ATOL, VOLUME_TIME_ATOL_S)


def signed_frames():
    for perm in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            frame = np.eye(3)[:, perm] * signs
            if np.linalg.det(frame) == 1:
                yield frame


def fixture_grid(matrix=(8, 5, 4), frame=None, ordering='shuffled'):
    nx, ny, nz = matrix
    fov = np.array([.064, .080, .032])
    frame = np.eye(3) if frame is None else frame
    pairs = np.array(list(product(range(nz), range(ny))))
    if ordering == 'shuffled':
        pairs = pairs[np.random.default_rng(42).permutation(len(pairs))]
    elif ordering == 'centric':
        pairs = pairs[np.argsort(np.sum((pairs - [nz//2, ny//2])**2, axis=1), kind='stable')]
    par, lin = pairs.T
    logical = np.empty((len(pairs), nx, 3))
    logical[:, :, 0] = (np.arange(nx) - nx//2)/fov[0]
    logical[:, :, 1] = (lin[:, None] - ny//2)/fov[1]
    logical[:, :, 2] = (par[:, None] - nz//2)/fov[2]
    dwell = 50e-6
    times = .005 + np.arange(len(pairs))[:, None]*.02 + np.arange(nx)[None, :]*dwell
    return dict(counts=np.full(len(pairs), nx, dtype=float),
                labels={'LIN': lin.copy(), 'PAR': par.copy(), 'SLC': np.zeros(len(pairs), int)},
                k_scanner=(logical @ frame.T).reshape(-1, 3), sample_times_s=times.ravel(),
                encoded_matrix=np.array(matrix), encoded_fov_m=fov, dwell_s=dwell)


@pytest.mark.parametrize('frame', list(signed_frames()))
def test_all_proper_signed_frames(frame):
    x = fixture_grid(frame=frame)
    prior = deepcopy(x)
    result = audit_cartesian_volume_grid(**x)
    assert result['status'] == 'passed_volume_grid_only'
    assert result['hardware'] == 'not_checked' and result['acquisition'] == 'not_authorized'
    np.testing.assert_array_equal(result['logical_to_scanner'], frame)
    assert result['readout_count'] == 20 and result['samples'] == 160
    np.testing.assert_array_equal(x['labels']['PAR'][result['readout_order']], np.repeat(np.arange(4), 5))
    np.testing.assert_array_equal(x['labels']['LIN'][result['readout_order']], np.tile(np.arange(5), 4))
    assert max(result['max_error_normalized']) < 1e-12
    for name in ('counts','k_scanner','sample_times_s','encoded_matrix','encoded_fov_m'):
        np.testing.assert_array_equal(x[name], prior[name])
    for key in x['labels']:
        np.testing.assert_array_equal(x['labels'][key], prior['labels'][key])


@pytest.mark.parametrize('matrix', [(7, 5, 3), (8, 4, 6), (7, 4, 5)])
@pytest.mark.parametrize('ordering', ['linear', 'centric', 'shuffled'])
def test_odd_even_full_volume(matrix, ordering):
    r = audit_cartesian_volume_grid(**fixture_grid(matrix, ordering=ordering))
    assert r['kspace_center_indices'] == [n//2 for n in matrix]
    assert r['samples'] == int(np.prod(matrix))


@pytest.mark.parametrize('bad', ['missing_par', 'missing_lin', 'repeat_pair', 'lin_negative',
    'par_high', 'lin_fraction', 'par_nan', 'lin_bool', 'multiple_slabs', 'echo', 'repeat',
    'active_flag', 'malformed_label', 'missing_readout', 'different_count', 'count_fraction',
    'count_nan', 'count_bool', 'k_shape', 'time_shape', 'k_nan', 'k_inf', 'time_nan',
    'time_repeated', 'time_reversed', 'negative_time', 'wrong_dwell', 'dwell_zero', 'dwell_bool',
    'matrix_2d', 'matrix_fraction', 'matrix_overflow', 'fov_zero', 'fov_nan', 'fov_wrong',
    'no_partition_gradient', 'kz_shift', 'kx_reverse_one', 'ky_ramp', 'label_swap',
    'left_handed', 'oblique', 'metadata_only_2d'])
def test_reject_invalid_3d_grid(bad):
    x = fixture_grid(); labels = x['labels']; k = x['k_scanner']; t = x['sample_times_s']
    if bad == 'missing_par': labels.pop('PAR')
    elif bad == 'missing_lin': labels.pop('LIN')
    elif bad == 'repeat_pair':
        for key in ('LIN', 'PAR'): labels[key][1] = labels[key][0]
    elif bad == 'lin_negative': labels['LIN'][0] = -1
    elif bad == 'par_high': labels['PAR'][0] = 4
    elif bad == 'lin_fraction': labels['LIN'] = labels['LIN'].astype(float); labels['LIN'][0] += .5
    elif bad == 'par_nan': labels['PAR'] = labels['PAR'].astype(float); labels['PAR'][0] = np.nan
    elif bad == 'lin_bool': labels['LIN'] = labels['LIN'].astype(bool)
    elif bad == 'multiple_slabs': labels['SLC'][0] = 1
    elif bad == 'echo': labels['ECO'] = np.ones(20)
    elif bad == 'repeat': labels['REP'] = np.ones(20)
    elif bad == 'active_flag': labels['NAV'] = np.ones(20, bool)
    elif bad == 'malformed_label': labels['SET'] = [0]
    elif bad == 'missing_readout': x['counts'] = x['counts'][:-1]
    elif bad == 'different_count': x['counts'][0] = 7
    elif bad == 'count_fraction': x['counts'][0] = 8.5
    elif bad == 'count_nan': x['counts'][0] = np.nan
    elif bad == 'count_bool': x['counts'] = np.ones(20, bool)
    elif bad == 'k_shape': x['k_scanner'] = k.T
    elif bad == 'time_shape': x['sample_times_s'] = t.reshape(-1, 8)
    elif bad == 'k_nan': k[0, 0] = np.nan
    elif bad == 'k_inf': k[0, 1] = np.inf
    elif bad == 'time_nan': t[0] = np.nan
    elif bad == 'time_repeated': t[1] = t[0]
    elif bad == 'time_reversed': t[1] = t[0] - .001
    elif bad == 'negative_time': x['sample_times_s'] -= 1
    elif bad == 'wrong_dwell': x['dwell_s'] *= 1.01
    elif bad == 'dwell_zero': x['dwell_s'] = 0
    elif bad == 'dwell_bool': x['dwell_s'] = True
    elif bad == 'matrix_2d': x['encoded_matrix'][2] = 1
    elif bad == 'matrix_fraction': x['encoded_matrix'] = [8, 5, 4.1]
    elif bad == 'matrix_overflow': x['encoded_matrix'][2] = 65536
    elif bad == 'fov_zero': x['encoded_fov_m'][0] = 0
    elif bad == 'fov_nan': x['encoded_fov_m'][0] = np.nan
    elif bad == 'fov_wrong': x['encoded_fov_m'][2] *= 1.01
    elif bad == 'no_partition_gradient': k[:, 2] = 0
    elif bad == 'kz_shift': k[:, 2] += .01/x['encoded_fov_m'][2]
    elif bad == 'kx_reverse_one': k[:8, 0] = k[:8, 0][::-1]
    elif bad == 'ky_ramp': k[:8, 1] += np.arange(8)*.001
    elif bad == 'label_swap':
        # Preserve coverage but attach wrong labels to the actual gradient.
        for key in ('LIN', 'PAR'): labels[key][[0, 1]] = labels[key][[1, 0]]
    elif bad == 'left_handed': k[:, 2] *= -1
    elif bad == 'oblique': k[:] = k @ np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]]).T
    elif bad == 'metadata_only_2d': k[:, 2] = 0; labels['SLC'] = labels['PAR'].copy()
    else: raise AssertionError(bad)
    with pytest.raises(ValueError, match='3D Cartesian grid'):
        audit_cartesian_volume_grid(**x)


@pytest.mark.parametrize('fraction', [.25, .75, 1.25, 2.])
def test_normalized_error_bound_no_snapping(fraction):
    x = fixture_grid(); x['k_scanner'][3, 0] += fraction*VOLUME_GRID_ATOL/x['encoded_fov_m'][0]
    before = x['k_scanner'].copy()
    if fraction < 1:
        r = audit_cartesian_volume_grid(**x)
        assert r['max_error_normalized'][0] == pytest.approx(fraction*VOLUME_GRID_ATOL)
    else:
        with pytest.raises(ValueError, match='physical ADC samples'):
            audit_cartesian_volume_grid(**x)
    np.testing.assert_array_equal(x['k_scanner'], before)


@pytest.mark.parametrize('matrix', [(7, 5, 3), (8, 4, 6)])
@pytest.mark.parametrize('channels', [1, 8])
def test_complex_multichannel_partition_order(matrix, channels):
    """Test-only Fourier oracle; not MRpro or MRD integration.

    Known complex point voxels have distinct coil weights. Use unsorted
    physical k and the audit's permutation, not synthetic label remapping.
    """
    frame = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    x = fixture_grid(matrix, frame=frame)
    nx, ny, nz = matrix; fov = x['encoded_fov_m']
    r = audit_cartesian_volume_grid(**x)
    p = np.array([1, -1, 1])*fov/np.array(matrix)
    q = np.array([-1, 1, 0])*fov/np.array(matrix)
    weights = (1 + .2*np.arange(channels))*np.exp(1j*.37*np.arange(channels))
    weights2 = (.35 + .1j)*np.exp(-1j*.19*np.arange(channels))
    k = x['k_scanner'] @ frame
    signal = np.exp(-2j*np.pi*(k @ p))[:, None]*weights + np.exp(-2j*np.pi*(k @ q))[:, None]*weights2
    raw = signal.reshape(ny*nz, nx, channels).transpose(0, 2, 1).astype(np.complex64)
    before = raw.copy()
    # Evaluate the oracle in double precision after the MRD-style complex64
    # conversion; avoid introducing single-precision FFT roundoff into the oracle.
    grid = raw[r['readout_order']].reshape(nz, ny, channels, nx).transpose(2, 0, 1, 3).astype(np.complex128)
    axes = (-3,-2,-1)
    image = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(grid, axes=axes), axes=axes), axes=axes)
    expected = np.zeros((channels,nz,ny,nx), complex)
    expected[:, nz//2+1, ny//2-1, nx//2+1] = weights
    expected[:, nz//2, ny//2+1, nx//2-1] = weights2
    np.testing.assert_allclose(image, expected, rtol=0, atol=2e-7)
    np.testing.assert_array_equal(raw, before)


@pytest.mark.parametrize('bad', [None, 'marker', 'grouped', 'positioned', 'oversampling',
    'timing', 'rf_carrier', 'adc_carrier', 'adc_shape', 'dwell', 'refocusing', 'rf_chronology', 'changed_bytes'])
def test_file_adapter_contract(tmp_path, monkeypatch, bad):
    """Use explicit reader doubles: only test the adapter/provenance boundary."""
    import hashlib
    import sys
    from types import ModuleType, SimpleNamespace as NS
    from sequence_backend.trajectory import audit_cartesian_volume_file, VOLUME_GRID_PROFILE
    x = fixture_grid(); n = len(x['counts'])
    path = tmp_path/'sample.seq'; path.write_bytes(b'fake reader input')
    definition = dict(MRI4ALLVolumeProfile=VOLUME_GRID_PROFILE, EncodedMatrix=x['encoded_matrix'],
        ReconMatrix=x['encoded_matrix'].copy(), EncodedFOV=x['encoded_fov_m'], FOV=x['encoded_fov_m'].copy())
    rf = NS(freq_offset=0., phase_offset=0.); adc = NS(freq_offset=0., phase_offset=0., dwell=x['dwell_s'], num_samples=8)
    blocks = [NS(rf=rf, adc=None) if i%2==0 else NS(rf=None, adc=deepcopy(adc)) for i in range(2*n)]
    excitation = x['sample_times_s'].reshape(n,8)[:,0]-.001
    refocusing = []
    if bad == 'marker': definition.pop('MRI4ALLVolumeProfile')
    elif bad == 'grouped': definition['MRI4ALLLocalizerProfile']='three_plane_cartesian_v1'
    elif bad == 'positioned': definition['MRI4ALLFOVCenterScannerM']=[0,0,0]
    elif bad == 'oversampling': definition['ReconMatrix'][0]=4
    elif bad == 'rf_carrier': rf.freq_offset=1.
    elif bad == 'adc_carrier': blocks[1].adc.freq_offset=1.
    elif bad == 'adc_shape': blocks[1].adc.phase_modulation=[.1]*8
    elif bad == 'dwell': blocks[1].adc.dwell *= 2
    elif bad == 'refocusing': refocusing=[.001]
    elif bad == 'rf_chronology': excitation[0]=x['sample_times_s'][0]+.001
    def kspace():
        if bad == 'changed_bytes': path.write_bytes(b'changed during audit')
        return x['k_scanner'].T, None, excitation, refocusing, x['sample_times_s']
    seq=NS(definitions=definition, block_events=range(len(blocks)), get_block=blocks.__getitem__,
           check_timing=lambda: (bad!='timing', []), evaluate_labels=lambda evolution: x['labels'],
           calculate_kspace=kspace)
    registry=ModuleType('sequence_backend.registry'); registry.read_bytes=lambda p: p.read_bytes()
    reader=ModuleType('sequence_backend.slice_position')
    def read(p, *, template):
        assert p==path and not template
        return seq
    reader._read_sequence=read
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setitem(sys.modules, reader.__name__, reader)
    if bad is None:
        report=audit_cartesian_volume_file(path)
        assert report['source_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        assert report['samples']==160 and report['acquisition']=='not_authorized'
    else:
        with pytest.raises(ValueError,match='3D Cartesian file'):
            audit_cartesian_volume_file(path)
