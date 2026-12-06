"""Pure parameter and timing tests; no PyPulseq or Qt runtime required."""
import hashlib

import pytest

from sequence_backend import fid_profile as fid, parameter_schema as schema
from sequence_backend.registry import ImportRejected


def example():
    values = dict(rf_duration_s=10e-6, rf_amplitude_hz=312.5, rf_phase_rad=0.0,
                  rf_frequency_hz=0.0, rf_adc_delay_s=160e-6,
                  adc_samples=512, adc_dwell_s=15.625e-6)
    observed = fid.observed(values, rf_start=100e-6, adc_start=270e-6, adc_delay=0,
                            adc_frequency=-150, adc_phase=.25, duration=.00827)
    return dict(values=values, observed=observed, block_durations_s=[110e-6, 160e-6, .008],
                rf_block_id=1, adc_block_id=3, rf_delay_s=100e-6,
                rasters=dict(rf_raster_time=1e-6, block_duration_raster=10e-6,
                             grad_raster_time=10e-6, adc_raster_time=125e-9))


def test_typed_defaults_and_display():
    rows = fid.parameter_rows(example())
    values = schema.select_values(rows, {})
    assert type(values['adc_samples']) is int
    by_id = {row['id']: row for row in rows}
    for key, value in values.items():
        assert schema.parse_display(by_id[key], schema.display(by_id[key], value)) == pytest.approx(value)
    assert schema.display(by_id['rf_duration_s'], 10e-6) == '10'
    with pytest.raises(ImportRejected):
        schema.parse_display(by_id['adc_samples'], '512.5')


@pytest.mark.parametrize('bad', [{'adc_samples': True}, {'adc_samples': 4.5}, {'adc_samples': 0},
                                  {'rf_amplitude_hz': float('nan')}, {'rf_frequency_hz': float('inf')},
                                  {'rf_start_s': 0}, {'adc_dwell_s': 15.626e-6},
                                  {'rf_duration_s': 15e-6}, {'rf_adc_delay_s': 0},
                                  {'rf_amplitude_hz': 0}])
def test_invalid_requests(bad):
    with pytest.raises(ImportRejected):
        fid.plan(example(), bad)


def test_timing_link_preserves_unedited_events():
    orig = example()
    plan = fid.plan(orig, {'rf_duration_s': 20e-6, 'rf_amplitude_hz': 250,
                           'rf_adc_delay_s': 180e-6, 'adc_samples': 256, 'adc_dwell_s': 25e-6})
    assert plan['block_durations_s'] == pytest.approx([120e-6, 180e-6, 6400e-6])
    obs = plan['observed']
    assert obs['rf_start_s'] == pytest.approx(100e-6)
    assert obs['adc_start_s'] == pytest.approx(300e-6)
    assert obs['nominal_flip_deg'] == pytest.approx(1.8)
    assert obs['bandwidth_hz'] == pytest.approx(40_000)
    assert obs['adc_frequency_hz'] == -150 and obs['adc_phase_rad'] == .25
    assert orig['block_durations_s'] == [110e-6, 160e-6, .008]


def test_gap_without_recovery_block():
    a = example()
    a['block_durations_s'] = [110e-6, .00816]
    a['adc_block_id'] = 2
    a['observed']['adc_delay_s'] = 160e-6
    plan = fid.plan(a, {'rf_adc_delay_s': 180e-6})
    assert plan['observed']['adc_delay_s'] == pytest.approx(180e-6)
    assert plan['block_durations_s'] == pytest.approx([110e-6, .00818])


def test_signature_exact_bytes():
    body = b'# test\n[VERSION]\nmajor 1\n\n'
    signed = body + b'\n[SIGNATURE]\nType md5\nHash ' + hashlib.md5(body).hexdigest().encode() + b'\n'
    assert fid.signature(signed, required=True) == 'md5_verified'
    assert fid.signature(body) == 'unsigned'
    with pytest.raises(ImportRejected, match='signature mismatch'):
        fid.signature(signed.replace(b'# test', b'# edit'))
    with pytest.raises(ImportRejected):
        fid.signature(body, required=True)


def test_decoded_rectangular_events_and_rejection():
    from types import SimpleNamespace as NS
    import numpy as np
    base = example()
    r = base['rasters']
    rf = NS(use='excitation', shape_dur=10e-6, delay=100e-6, center=5e-6,
            signal=np.array([312.5, 312.5]), t=np.array([0.,10e-6]),
            phase_offset=0., freq_offset=0., freq_ppm=0., phase_ppm=0.)
    adc = NS(num_samples=512., dwell=15.625e-6, delay=0., freq_offset=-150.,
             phase_offset=.25, freq_ppm=0., phase_ppm=0., phase_modulation=None)
    def block(rf=None, adc=None):
        return NS(rf=rf, adc=adc, gx=None, gy=None, gz=None, label=None, trigger=None, soft_delay=None)
    blocks = {1:block(rf=rf), 2:block(), 3:block(adc=adc)}
    seq = NS(**r, definitions={'Name':'not a FID name'},
             block_events={1:[0,1,0,0,0,0,0],2:[0,0,0,0,0,0,0],3:[0,0,0,0,0,1,0]},
             block_durations=dict(enumerate(base['block_durations_s'], 1)),
             rf_library=NS(data={1:()}), adc_library=NS(data={1:()}), get_block=blocks.__getitem__)
    decoded = fid._audit_decoded(seq,r)
    assert decoded['values'] == pytest.approx(base['values'])
    assert type(decoded['values']['adc_samples']) is int
    adc.num_samples = 512.5
    with pytest.raises(ImportRejected):
        fid._audit_decoded(seq,r)
    adc.num_samples = 512
    rf.signal[1] = 300
    with pytest.raises(ImportRejected, match='constant RF envelope'):
        fid._audit_decoded(seq,r)
    rf.signal[1] = 312.5
    seq.block_events[1][-1] = 1
    with pytest.raises(ImportRejected, match='extension'):
        fid._audit_decoded(seq,r)
