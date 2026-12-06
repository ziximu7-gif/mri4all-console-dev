"""Actual signed fixed-execution Pulseq files; no library/queue admission."""
from hashlib import sha256
from itertools import product

import numpy as np
import pytest
from sequence_backend.trajectory import audit_cartesian_volume_file, VOLUME_GRID_PROFILE, VOLUME_GRID_ATOL


def write_native_volume(path, *, matrix=(8,5,4), centric=False, bad_label=False,
                        wrong_partition=False, marker=True):
    """Small centred slab-selective GRE fixture, not a production authoring API.

    The slab rephaser is distinct from the second phase encoding gradient.
    Exact fixed timing deliberately isolates the full-volume grid from Soft
    Delay materialization; no new fixed-file library admission is implied.
    """
    import pypulseq as pp
    nx,ny,nz=matrix; fov=np.array([.064,.080,.032]); dwell=50e-6
    system=pp.Opts(max_grad=40, grad_unit='mT/m', max_slew=100, slew_unit='T/m/s',
                   rf_dead_time=100e-6, rf_ringdown_time=20e-6, adc_dead_time=10e-6)
    seq=pp.Sequence(system=system)
    rf,gz,gzr=pp.make_sinc_pulse(flip_angle=np.deg2rad(5), duration=.002, slice_thickness=.024,
                    time_bw_product=4, apodization=.5, return_gz=True, system=system, use='excitation')
    gx=pp.make_trapezoid(channel='x', amplitude=1/(fov[0]*dwell), rise_time=.0001,
                         flat_time=nx*dwell, fall_time=.0001, system=system)
    adc=pp.make_adc(num_samples=nx, dwell=dwell, delay=gx.rise_time, system=system)
    def trap(axis,area):
        return pp.make_trapezoid(channel=axis, amplitude=area/.001, rise_time=.0001,
                                flat_time=.0009, fall_time=.0001, system=system)
    gxpre=trap('x',-(nx//2+.5)/fov[0] - gx.amplitude*gx.rise_time/2)
    spoiler=trap('x', 160.)
    pairs=list(product(range(nz),range(ny)))
    if centric:
        pairs.sort(key=lambda q:(q[0]-nz//2)**2+(q[1]-ny//2)**2)
    for i,(par,lin) in enumerate(pairs):
        seq.add_block(rf,gz)
        seq.add_block(gzr)
        pre=[gxpre]
        if lin!=ny//2: pre.append(trap('y',(lin-ny//2)/fov[1]))
        if not wrong_partition and par!=nz//2: pre.append(trap('z',(par-nz//2)/fov[2]))
        seq.add_block(*pre)
        pl, ll = (pairs[0] if bad_label and i==1 else (par,lin))
        seq.add_block(gx,adc,pp.make_label(label='LIN',type='SET',value=int(ll)),
                            pp.make_label(label='PAR',type='SET',value=int(pl)),
                            pp.make_label(label='SLC',type='SET',value=0))
        seq.add_block(spoiler)
        seq.add_block(pp.make_delay(.010))
    for name in ('FOV','ReconFOV','EncodedFOV'): seq.set_definition(name, fov.tolist())
    for name in ('ReconMatrix','EncodedMatrix'): seq.set_definition(name, list(matrix))
    if marker: seq.set_definition('MRI4ALLVolumeProfile',VOLUME_GRID_PROFILE)
    seq.set_definition('Name','offline_volume_grid_fixture')
    ok, errors = seq.check_timing(); assert ok, errors
    seq.write(str(path))
    assert path.is_file() and b'[SIGNATURE]' in path.read_bytes()
    return pairs


@pytest.mark.parametrize('matrix,centric', [((8,5,4),False),((7,4,3),True)], ids=['linear_even','centric_mixed'])
def test_real_volume_grid(tmp_path,matrix,centric):
    path=tmp_path/'volume.seq'; pairs=write_native_volume(path,matrix=matrix,centric=centric)
    raw=path.read_bytes()
    r=audit_cartesian_volume_file(path)
    assert r['source_sha256']==sha256(raw).hexdigest()
    assert r['encoded_matrix']==r['recon_matrix']==list(matrix)
    assert r['readout_count']==matrix[1]*matrix[2]
    assert r['samples']==int(np.prod(matrix))
    assert [pairs[i] for i in r['readout_order']]==sorted(pairs)
    np.testing.assert_array_equal(r['logical_to_scanner'],np.eye(3))
    assert max(r['max_error_normalized'])<=VOLUME_GRID_ATOL
    assert path.read_bytes()==raw
    print('3D grid:', r['encoded_matrix'], 'readouts:',r['readout_count'],
          'max normalized errors:',r['max_error_normalized'],flush=True)


@pytest.mark.parametrize('bad,match', [('duplicate','missing or duplicate'),
                                      ('no_partition','physical encoding axis'),
                                      ('no_profile','explicit single-volume profile')])
def test_real_volume_grid_rejects_bad_file(tmp_path,bad,match):
    path=tmp_path/'bad_volume.seq'
    write_native_volume(path,bad_label=bad=='duplicate',wrong_partition=bad=='no_partition',marker=bad!='no_profile')
    raw=path.read_bytes()
    # Missing partition encoding can also be caught as a degenerate frame
    # when tiny floating-point residuals survive physical integration.
    if bad=='no_partition': match='encoding axis|encoding frame|physical ADC samples'
    with pytest.raises(ValueError,match=match):
        audit_cartesian_volume_file(path)
    assert path.read_bytes()==raw
