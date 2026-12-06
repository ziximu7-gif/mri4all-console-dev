"""MRI4ALL-authored RF-only FID and lossless lowering to the T510 1.3 subset.

This deliberately has a single approved bench recipe, not general 1.5->1.3
conversion. Hardware admission is separately guarded by the RF-scope bridge.
"""
from pathlib import Path
import math
import tempfile

import numpy as np

RF_US = 10
RF_HZ = 312.5
RF_DELAY_US = 100
ADC_START_US = 270
ADC_SAMPLES = 512
ADC_DWELL_NS = 15625
WARMUP_US = 2
NAME = 'MRI4ALL_T510_Generated_FID'
ORIGIN = 'mri4all_generated_pypulseq_1_5'
RASTERS = dict(grad_raster_time=10e-6, block_duration_raster=10e-6,
               rf_raster_time=1e-6, adc_raster_time=125e-9)


def need(ok, message):
    if not ok:
        raise ValueError('MRI4ALL FID: ' + message)


def _system(pp):
    return pp.Opts(**RASTERS, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)


def generate(path):
    """Use the same pinned official PyPulseq as the MRI4ALL importer."""
    from .registry import official_pypulseq
    pp = official_pypulseq()
    system = _system(pp)
    seq = pp.Sequence(system=system)
    seq.set_definition('Name', NAME)
    duration = RF_US * 1e-6
    rf = pp.make_block_pulse(flip_angle=2*math.pi*RF_HZ*duration,
                             duration=duration, delay=RF_DELAY_US*1e-6,
                             use='excitation', system=system)
    seq.add_block(rf)
    seq.add_block(pp.make_delay((ADC_START_US-RF_DELAY_US-RF_US)*1e-6))
    seq.add_block(pp.make_adc(num_samples=ADC_SAMPLES, dwell=ADC_DWELL_NS*1e-9,
                              delay=0, system=system))
    ok, errors = seq.check_timing()
    need(ok, f'generated sequence timing failed: {errors}')
    path = Path(path)
    # Write/read the real Pulseq file; no fabricated data, no existing FID copy.
    with tempfile.TemporaryDirectory(prefix='mri4all-own-fid-') as td:
        tmp = Path(td)/'execution.seq'
        seq.write(str(tmp), create_signature=True, remove_duplicates=False)
        content = tmp.read_bytes()
        lower_bytes(content)
        with path.open('xb') as f:
            f.write(content)
    return path


def _same(value, target, atol=1e-12):
    return math.isfinite(float(value)) and abs(float(value)-target) <= atol


def _integer_us(value, field):
    ticks = float(value)*1e6
    need(math.isfinite(ticks) and abs(ticks-round(ticks)) <= 1e-6, field+' must be integer us')
    return int(round(ticks))


def lower_decoded(seq):
    """Validate the actual read-back events and serialize their 1.3 meaning.

    No silently ignored offsets, extensions, gradient events, or block time.
    Numeric snapping is only to the exact approved recipe within roundoff;
    it does not admit a different event, time or amplitude.
    """
    need(list(seq.block_events) == [1,2,3], 'expected exactly three blocks')
    need(seq.definitions.get('Name') == NAME, 'unexpected sequence name')
    for key, value in RASTERS.items():
        need(_same(getattr(seq, key), value), 'unexpected '+key)
    ok, errors = seq.check_timing()
    need(ok, f'file timing failed: {errors}')
    blocks = [seq.get_block(i) for i in (1,2,3)]
    for i, block in enumerate(blocks, 1):
        need(all(getattr(block, k, None) is None for k in ('gx','gy','gz','label','trigger','soft_delay')),
             f'unsupported gradient or extension in block {i}')
        need(int(seq.block_events[i][-1]) == 0, f'extension ID in block {i}')
    rf, adc = blocks[0].rf, blocks[2].adc
    need(rf is not None and adc is not None and blocks[0].adc is None
         and blocks[1].rf is None and blocks[1].adc is None and blocks[2].rf is None,
         'expected one RF, one delay, one ADC')
    for event in (rf, adc):
        need(all(_same(getattr(event,k,0),0) for k in ('freq_offset','phase_offset','freq_ppm','phase_ppm')),
             'nonzero RF/ADC offset not admitted')
    need(not np.asarray(getattr(adc, 'phase_modulation', []) if getattr(adc, 'phase_modulation', None) is not None else []).size,
         'ADC phase modulation not admitted')
    need(getattr(rf,'use',None)=='excitation', 'RF use must be excitation')
    width = _integer_us(rf.shape_dur, 'RF width')
    delay = _integer_us(rf.delay, 'RF delay')
    durations = [_integer_us(seq.block_durations[i], 'block duration') for i in (1,2,3)]
    need(width == RF_US and delay == RF_DELAY_US and durations[0] == delay+width,
         'unexpected RF timing')
    need(durations[1] == ADC_START_US-delay-width, 'unexpected recovery delay')
    need(int(adc.num_samples) == ADC_SAMPLES and _same(adc.dwell,ADC_DWELL_NS*1e-9)
         and _same(adc.delay,0) and durations[2] == ADC_SAMPLES*ADC_DWELL_NS//1000,
         'unexpected ADC timing')
    signal = np.asarray(rf.signal, dtype=np.complex128)
    times = np.asarray(rf.t, dtype=float)
    rectangular = (signal.shape == (2,) and times.shape == (2,) and
                   np.allclose(times, [0, width*1e-6], rtol=0, atol=1e-12))
    sampled = (signal.shape == (width,) and times.shape == (width,) and
               np.allclose(times, (np.arange(width)+.5)*1e-6, rtol=0, atol=1e-12))
    need((rectangular or sampled) and np.allclose(signal, RF_HZ+0j, rtol=0, atol=1e-7),
         'RF envelope is not the approved rectangular pulse')
    return encode_legacy(width, delay, durations[1])


def encode_legacy(width, delay, recovery):
    """Explicit 1.3 derivative RLE, reconstructed from verified 1.5 events."""
    need((width,delay,recovery)==(RF_US, RF_DELAY_US, ADC_START_US-RF_DELAY_US-RF_US),
         'unapproved RF/ADC profile')
    return (f'# Generated by MRI4ALL from its own decoded Pulseq 1.5 FID.\n'
            f'[VERSION]\nmajor 1\nminor 3\nrevision 0\n\n'
            f'[DEFINITIONS]\nName {NAME}\ntx_t 1\ntx_warmup {WARMUP_US}\n\n'
            '[BLOCKS]\n1 0 1 0 0 0 0 0\n2 1 0 0 0 0 0 0\n3 0 0 0 0 0 1 0\n\n'
            f'[RF]\n1 {RF_HZ:g} 1 2 {delay} 0 0\n\n'
            f'[ADC]\n1 {ADC_SAMPLES} {ADC_DWELL_NS} 0 0 0\n\n'
            f'[DELAYS]\n1 {recovery}\n\n'
            f'[SHAPES]\nshape_id 1\nnum_samples {width}\n1\n0\n0\n{width-3}\n\n'
            f'shape_id 2\nnum_samples {width}\n0\n0\n{width-2}\n').encode('ascii')


def lower_bytes(content):
    """Read exact modern bytes with the official reader, then lower."""
    from .registry import official_pypulseq, preflight, RASTERS as HEADER_RASTERS
    need(0 < len(content) <= 65536, 'unexpected FID file size')
    version, rasters = preflight(content)
    need(version == (1,5,0), 'expected Pulseq 1.5.0')
    need(all(_same(rasters[k], RASTERS[v]) for k,v in HEADER_RASTERS.items()),
         'unexpected file raster definitions')
    # Only the standard sections used by this recipe. No hidden extension/event.
    sections = {line.strip() for line in content.decode('utf-8').splitlines()
                if line.strip().startswith('[')}
    need(sections <= {'[VERSION]','[DEFINITIONS]','[BLOCKS]','[RF]','[ADC]','[SHAPES]','[SIGNATURE]'},
         'unsupported section in FID')
    pp = official_pypulseq()
    with tempfile.TemporaryDirectory(prefix='mri4all-fid-read-') as td:
        path = Path(td)/'input.seq'; path.write_bytes(content)
        seq = pp.Sequence(system=_system(pp), use_block_cache=False)
        seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
        return lower_decoded(seq)
