"""Offline tests using tiny files written by the pinned official PyPulseq."""
import hashlib
import json

import pytest

from sequence_backend.registry import (
    ImportRejected, inspect_file, official_pypulseq, register_file,
)


@pytest.fixture(params=[False, True], ids=['v150', 'v141'])
def sample(tmp_path, request):
    pp = official_pypulseq()
    seq = pp.Sequence()
    rf = pp.make_block_pulse(flip_angle=0.25, duration=100e-6, use='excitation')
    gx = pp.make_trapezoid(channel='x', amplitude=10000, rise_time=20e-6,
                           flat_time=160e-6, fall_time=20e-6)
    adc = pp.make_adc(num_samples=8, dwell=20e-6, delay=20e-6)
    for line in (0, 1):
        seq.add_block(rf)
        seq.add_block(gx, adc, pp.make_label('LIN', 'SET', line))
        seq.add_block(pp.make_delay(1e-3))
    seq.set_definition('FOV', [0.2, 0.2, 0.01])
    assert seq.check_timing()[0]
    path = tmp_path / 'fixture.seq'
    seq.write(str(path), v141_compat=request.param)
    return path, '1.4.1' if request.param else '1.5.0'


def test_inspect(sample):
    path, version = sample
    original = path.read_bytes()
    r = inspect_file(path)
    assert r['pulseq_format'] == version
    assert r['format_timing_ok']
    assert r['blocks'] == 6
    assert r['rf_events'] == 2
    assert r['adc_readouts'] == 2 and r['adc_samples_total'] == 16
    assert r['adc_samples_per_readout_values'] == [8]
    assert r['adc_dwell_s_values'] == pytest.approx([20e-6])
    assert r['duration_s'] == pytest.approx(2.6e-3)
    assert r['observed_label_names'] == ['LIN']
    assert r['definitions_as_parsed']['FOV'] == pytest.approx([0.2, 0.2, 0.01])
    assert r['sha256'] == hashlib.sha256(original).hexdigest()
    assert r['verification']['reconstruction_metadata'] == 'blocked'
    assert all(r['verification'][k] == 'not_checked' for k in ('physical_trajectory', 'simulation', 'hardware'))
    assert path.read_bytes() == original


def test_registration_is_byte_exact_and_idempotent(sample, tmp_path):
    path, _ = sample
    original = path.read_bytes()
    library = tmp_path / 'library'
    entry = register_file(path, library, research_only=True)
    assert entry.name == hashlib.sha256(original).hexdigest()
    assert (entry / 'sequence.seq').read_bytes() == original
    manifest = (entry / 'protocol.json').read_bytes()
    assert json.loads(manifest)['parameter_mode'] == 'fixed_file'
    assert register_file(path, library, research_only=True) == entry
    assert (entry / 'protocol.json').read_bytes() == manifest
    assert list(library.iterdir()) == [entry]
    assert path.read_bytes() == original
    (entry / 'sequence.seq').write_bytes(b'changed')
    with pytest.raises(ImportRejected):
        register_file(path, library, research_only=True)
    assert (entry / 'sequence.seq').read_bytes() == b'changed'


def test_invalid_version_rejected_without_registry(sample, tmp_path):
    path, _ = sample
    bad = tmp_path / 'old.seq'
    s = path.read_text().replace('major 1', 'major 0', 1)
    assert s != path.read_text()
    bad.write_text(s)
    library = tmp_path / 'library'
    with pytest.raises(ImportRejected, match='not enabled'):
        register_file(bad, library)
    assert not library.exists()


def test_off_raster_adc_rejected(sample, tmp_path):
    path, _ = sample
    lines = path.read_text().splitlines()
    i = lines.index('[ADC]') + 1
    cols = lines[i].split()
    cols[2] = '20050'  # 20.05 us is not on the declared 100 ns raster
    lines[i] = ' '.join(cols)
    bad = tmp_path / 'off_raster.seq'
    bad.write_text('\n'.join(lines) + '\n')
    r = inspect_file(bad)
    assert not r['format_timing_ok']
    assert r['timing_error_count'] > 0
    library = tmp_path / 'library'
    with pytest.raises(ImportRejected, match='timing check failed'):
        register_file(bad, library)
    assert not library.exists()


def test_unknown_extension_rejected(sample, tmp_path):
    path, _ = sample
    bad = tmp_path / 'unsupported.seq'
    bad.write_bytes(path.read_bytes() + b'\nextension TRIGGERS 99\n')
    with pytest.raises(ImportRejected, match='Extension not enabled'):
        inspect_file(bad)


def test_file_defined_rasters_and_no_inferred_geometry(tmp_path):
    pp = official_pypulseq()
    system = pp.Opts(grad_raster_time=20e-6, block_duration_raster=20e-6,
                     rf_raster_time=2e-6, adc_raster_time=125e-9)
    seq = pp.Sequence(system=system)
    seq.add_block(pp.make_block_pulse(flip_angle=0.25, duration=100e-6,
                                     use='excitation', system=system))
    seq.add_block(pp.make_adc(num_samples=8, dwell=12.375e-6, delay=20e-6,
                              system=system), pp.make_delay(120e-6))
    assert seq.check_timing()[0]
    path = tmp_path / 'custom_rasters.seq'
    seq.write(str(path))
    r = inspect_file(path)
    assert r['format_timing_ok']
    assert r['raster_s']['AdcRasterTime'] == pytest.approx(125e-9)
    assert r['adc_dwell_s_values'] == pytest.approx([12.375e-6])
    assert r['observed_label_names'] == []
    assert 'FOV' not in r['definitions_as_parsed']
    assert r['verification']['reconstruction_metadata'] == 'blocked'
