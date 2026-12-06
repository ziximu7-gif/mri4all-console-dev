"""Strict non-imaging rectangular single-excitation / single-ADC profile.

No network, no device compiler and no scanner admission. Rebuild actual Pulseq
blocks using the installed official reader/writer. The separate T510 bench
recipe and its approved fingerprints are deliberately not imported here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from . import parameter_schema as params
from .registry import ImportRejected, RASTERS, jsonable, official_pypulseq, preflight, read_bytes

PROFILE = 'non_imaging_rectangular_fid_v1'
ENTRY_KIND = 'fid_template'
SCHEMA_VERSION = 2
TIME_TOL = 1e-12
MAX_BLOCKS = 4096
MAX_SAMPLES = 1_000_000
MAX_DURATION_S = 60.0  # Offline resource guard, NOT a hardware/safety limit.
SECTION_NAMES = {'VERSION', 'DEFINITIONS', 'BLOCKS', 'RF', 'ADC', 'SHAPES', 'SIGNATURE'}
DEFINITION_NAMES = set(RASTERS) | {'Name', 'TotalDuration'}
HEX = re.compile(r'[0-9a-f]{64}')


def require(ok, message):
    if not ok:
        raise ImportRejected('FID: ' + message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sections(data):
    names = set()
    for raw in data.splitlines():
        line = raw.split(b'#', 1)[0].strip()
        if line.startswith(b'[') and line.endswith(b']'):
            names.add(line[1:-1].decode('utf-8', errors='replace'))
    return names


def candidate(data):
    """Only a dispatch hint. Never treat it as the actual profile audit."""
    names = sections(data)
    return {'RF', 'ADC'} <= names and not names.intersection({'TRAP', 'GRADIENTS'})


def is_fid(record):
    return record.get('schema_version') == SCHEMA_VERSION and record.get('profile') == PROFILE


def signature(data, *, required=False):
    """Pulseq MD5 covers the exact bytes before the newline preceding SIGNATURE."""
    marker = re.search(rb'(?:\r\n|\n)\[SIGNATURE\][ \t]*\r?\n', data)
    if marker is None:
        require(not required and 'SIGNATURE' not in sections(data), 'missing/malformed signature')
        return 'unsigned'
    fields = {}
    for raw in data[marker.end():].splitlines():
        line = raw.split(b'#', 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        require(len(parts) == 2 and parts[0] not in fields, 'invalid signature fields')
        fields[parts[0]] = parts[1]
    require(set(fields) == {b'Type', b'Hash'} and fields[b'Type'].lower() == b'md5'
            and re.fullmatch(rb'[0-9A-Fa-f]{32}', fields[b'Hash']) is not None,
            'unsupported signature')
    require(hashlib.md5(data[:marker.start()]).hexdigest().encode() == fields[b'Hash'].lower(),
            'Pulseq MD5 signature mismatch')
    return 'md5_verified'


def close(a, b, tol=TIME_TOL):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def finite(value, name):
    return params.numeric(value, 'number', name)


def aligned(value, raster, name):
    q = value / raster
    require(math.isfinite(q) and abs(q - round(q)) <= 1e-6,
            f'{name} does not align to its raster ({raster:g} s)')


def observed(values, *, rf_start, adc_start, adc_delay, adc_frequency, adc_phase, duration):
    width = values['rf_duration_s']
    readout = values['adc_samples'] * values['adc_dwell_s']
    result = dict(values, rf_start_s=rf_start, rf_end_s=rf_start + width,
                  rf_center_s=rf_start + width / 2, adc_start_s=adc_start,
                  adc_delay_s=adc_delay, adc_frequency_hz=adc_frequency,
                  adc_phase_rad=adc_phase, nominal_flip_deg=360 * values['rf_amplitude_hz'] * width,
                  bandwidth_hz=1 / values['adc_dwell_s'], readout_duration_s=readout,
                  total_duration_s=duration)
    require(all(math.isfinite(v) for v in result.values()), 'non-finite derived values')
    return result


def _audit_decoded(seq, rasters):
    """Physical inspection of actual event objects, not a Name/definition hint."""
    require(set(seq.definitions) <= DEFINITION_NAMES,
            'definitions outside the initial FID profile (no imaging or dynamic semantics)')
    defs = jsonable({k: v for k, v in seq.definitions.items() if k != 'TotalDuration'})
    require('Name' not in defs or isinstance(defs['Name'], str), 'Name must be text')
    for key, raster in rasters.items():
        require(close(float(getattr(seq, key)), raster), 'reader raster mismatch: ' + key)
    ids = list(seq.block_events)
    require(2 <= len(ids) <= MAX_BLOCKS and ids == list(range(1, len(ids) + 1)),
            'requires sequential block IDs and separate RF/ADC blocks')
    durations = [finite(seq.block_durations[i], 'block duration') for i in ids]
    total = math.fsum(durations)
    require(0 < total <= MAX_DURATION_S and all(d > 0 for d in durations),
            'positive block durations and offline duration bound required')
    for d in durations:
        aligned(d, rasters['block_duration_raster'], 'block duration')
    if 'TotalDuration' in seq.definitions:
        declared = finite(seq.definitions['TotalDuration'], 'TotalDuration')
        require(math.isclose(declared, total, rel_tol=5e-9, abs_tol=TIME_TOL),
                'declared TotalDuration conflicts with blocks')
    rf_rows, adc_rows = [], []
    for i, d in zip(ids, durations):
        raw = seq.block_events[i]
        require(len(raw) == 7 and all(v == 0 for v in raw[2:5]) and raw[-1] == 0,
                f'gradient or extension event in block {i}')
        b = seq.get_block(i)
        require(all(getattr(b, k, None) is None for k in ('gx', 'gy', 'gz'))
                and not any(getattr(b, k, None) for k in ('label', 'trigger', 'soft_delay')),
                f'unsupported event in block {i}')
        if b.rf is not None:
            rf_rows.append((i, b.rf))
        if b.adc is not None:
            adc_rows.append((i, b.adc))
    require(len(rf_rows) == len(adc_rows) == 1, 'requires exactly one RF and one ADC event')
    require(len(seq.rf_library.data) == len(seq.adc_library.data) == 1,
            'unused or additional RF/ADC library entries not admitted')
    (ri, rf), (ai, adc) = rf_rows[0], adc_rows[0]
    require(ri < ai and getattr(rf, 'use', None) == 'excitation',
            'RF must be explicit excitation before a separate ADC block')
    for event in (rf, adc):
        require(all(finite(getattr(event, k, 0), k) == 0 for k in ('freq_ppm', 'phase_ppm')),
                'PPM offsets are not enabled')
    modulation = getattr(adc, 'phase_modulation', None)
    require(modulation is None or np.asarray(modulation).size == 0,
            'per-sample ADC phase modulation is not enabled')
    width = finite(rf.shape_dur, 'RF duration')
    rd = finite(rf.delay, 'RF delay')
    ad = finite(adc.delay, 'ADC delay')
    dwell = finite(adc.dwell, 'ADC dwell')
    n = params.numeric(adc.num_samples, 'integer', 'adc_samples')
    require(width > 0 and rd >= 0 and ad >= 0 and dwell > 0 and 1 <= n <= MAX_SAMPLES,
            'invalid RF/ADC time or sample count')
    rr = rasters['rf_raster_time']
    for v, r, name in ((width, rr, 'RF duration'), (rd, rr, 'RF delay'), (ad, rr, 'ADC delay'),
                       (dwell, rasters['adc_raster_time'], 'ADC dwell'),
                       (rd, 1e-6, 'serialized RF delay'), (ad, 1e-6, 'serialized ADC delay'),
                       (dwell, 1e-9, 'serialized ADC dwell')):
        aligned(v, r, name)
    require(close(finite(rf.center, 'RF center'), width / 2), 'RF center is not rectangle midpoint')
    signal = np.asarray(rf.signal, dtype=np.complex128)
    times = np.asarray(rf.t, dtype=float)
    require(signal.ndim == times.ndim == 1 and signal.shape == times.shape and signal.size > 0
            and np.isfinite(signal).all() and np.isfinite(times).all(), 'invalid RF waveform')
    amp = float(signal[0].real)
    require(amp > 0 and np.allclose(signal, amp + 0j, rtol=1e-12, atol=1e-12),
            'only a positive real constant RF envelope is enabled (phase in phase_offset)')
    ticks = round(width / rr)
    endpoint = times.size == 2 and np.allclose(times, [0, width], rtol=0, atol=TIME_TOL)
    sampled = times.size == ticks and np.allclose(times, (np.arange(times.size) + .5) * rr,
                                                   rtol=0, atol=TIME_TOL)
    require(endpoint or sampled, 'RF time shape is not a supported rectangle')
    require(rd + width <= durations[ri-1] + TIME_TOL
            and ad + n*dwell <= durations[ai-1] + TIME_TOL, 'RF/ADC exceeds its block')
    rf_start = math.fsum(durations[:ri-1]) + rd
    adc_start = math.fsum(durations[:ai-1]) + ad
    gap = adc_start - (rf_start + width)
    require(gap >= -TIME_TOL, 'ADC precedes RF end')
    if abs(gap) <= TIME_TOL:
        gap = 0.0
    values = dict(rf_duration_s=width, rf_amplitude_hz=amp,
                  rf_phase_rad=finite(rf.phase_offset, 'RF phase'),
                  rf_frequency_hz=finite(rf.freq_offset, 'RF frequency'), rf_adc_delay_s=gap,
                  adc_samples=n, adc_dwell_s=dwell)
    obs = observed(values, rf_start=rf_start, adc_start=adc_start, adc_delay=ad,
                   adc_frequency=finite(adc.freq_offset, 'ADC frequency'),
                   adc_phase=finite(adc.phase_offset, 'ADC phase'), duration=total)
    return dict(values=values, observed=obs, block_durations_s=durations, rf_block_id=ri,
                adc_block_id=ai, rf_delay_s=rd, rasters=rasters, definitions=defs)


def audit_bytes(data, *, signed=False):
    version, header_rasters = preflight(data)
    require(version == (1, 5, 0), 'initial editable profile requires explicit Pulseq 1.5.0 RF use')
    require(sections(data) <= SECTION_NAMES and not re.search(rb'(?m)^\s*extension\s+', data),
            'unsupported section or extension')
    sig = signature(data, required=signed)
    rasters = {RASTERS[k]: v for k, v in header_rasters.items()}
    pp = official_pypulseq()
    opts = pp.Opts(**rasters, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    with tempfile.TemporaryDirectory(prefix='mri4all-fid-audit-') as tmp:
        path = Path(tmp) / 'source.seq'
        path.write_bytes(data)
        seq = pp.Sequence(system=opts, use_block_cache=False)
        seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
        ok, errors = seq.check_timing()
        require(ok, f'file timing failed: {errors[:5]}')
        audit = _audit_decoded(seq, rasters)
    return dict(audit, sha256=sha(data), signature=sig, source_format='1.5.0')


def audit_file(path, *, signed=False):
    return audit_bytes(read_bytes(Path(path)), signed=signed)


def parameter_rows(audit):
    v = audit['values']
    r = audit['rasters']
    d = audit['block_durations_s']
    ri, ai = audit['rf_block_id'], audit['adc_block_id']
    # Keep topology; only the last intervening delay block (or ADC delay) can
    # absorb a requested change in RF-end to ADC-start time.
    if ai > ri + 1:
        lower = v['rf_adc_delay_s'] - d[ai-2] + r['block_duration_raster']
    else:
        lower = v['rf_adc_delay_s'] - audit['observed']['adc_delay_s']
    lower = max(0.0, min(v['rf_adc_delay_s'], lower))
    f = params.field
    return [
        f('rf_duration_s', 'RF duration', 's', v['rf_duration_s'], minimum=r['rf_raster_time'],
          maximum=MAX_DURATION_S, display_unit='us', display_scale=1e6),
        f('rf_amplitude_hz', 'RF amplitude', 'Hz', v['rf_amplitude_hz'], minimum=0),
        f('rf_phase_rad', 'RF phase offset', 'rad', v['rf_phase_rad']),
        f('rf_frequency_hz', 'RF frequency offset', 'Hz', v['rf_frequency_hz']),
        f('rf_adc_delay_s', 'RF end to ADC start', 's', v['rf_adc_delay_s'], minimum=lower,
          maximum=MAX_DURATION_S, display_unit='us', display_scale=1e6),
        f('adc_samples', 'ADC samples', 'samples', v['adc_samples'], kind='integer', minimum=1, maximum=MAX_SAMPLES),
        f('adc_dwell_s', 'ADC dwell', 's', v['adc_dwell_s'], minimum=r['adc_raster_time'],
          maximum=MAX_DURATION_S, display_unit='us', display_scale=1e6),
    ]


def describe(source):
    audit = audit_file(source)
    return dict(schema_version=SCHEMA_VERSION, profile=PROFILE, source_sha256=audit['sha256'],
                source_format=audit['source_format'], parameters=parameter_rows(audit),
                range_scope='offline raster/topology and resource constraints; not scanner limits',
                observed_values=audit['observed'])


def plan(audit, overrides):
    """Resolve values into expected event times, preserving all other blocks/padding."""
    values = params.select_values(parameter_rows(audit), overrides)
    base, obs = audit['values'], audit['observed']
    require(values['rf_amplitude_hz'] > 0, 'RF amplitude must be positive')
    r = audit['rasters']
    aligned(values['rf_duration_s'], r['rf_raster_time'], 'RF duration')
    aligned(values['adc_dwell_s'], r['adc_raster_time'], 'ADC dwell')
    aligned(values['adc_dwell_s'], 1e-9, 'serialized ADC dwell')
    durations = list(audit['block_durations_s'])
    ri, ai = audit['rf_block_id'], audit['adc_block_id']
    durations[ri-1] += values['rf_duration_s'] - base['rf_duration_s']
    readout = values['adc_samples'] * values['adc_dwell_s']
    durations[ai-1] += readout - obs['readout_duration_s']
    delta_gap = values['rf_adc_delay_s'] - base['rf_adc_delay_s']
    ad = obs['adc_delay_s']
    if ai > ri + 1:
        durations[ai-2] += delta_gap
    else:
        ad += delta_gap
        durations[ai-1] += delta_gap
    if abs(ad) <= TIME_TOL:
        ad = 0.0
    require(ad >= 0, 'negative ADC delay')
    aligned(ad, r['rf_raster_time'], 'ADC delay')
    aligned(ad, 1e-6, 'serialized ADC delay')
    for i, d in enumerate(durations, 1):
        require(d > 0 and math.isfinite(d), f'block {i} must remain positive')
        aligned(d, r['block_duration_raster'], f'block {i} duration (padding preserved)')
    total = math.fsum(durations)
    require(0 < total <= MAX_DURATION_S, 'offline duration bound exceeded')
    adc_start = math.fsum(durations[:ai-1]) + ad
    expected = observed(values, rf_start=obs['rf_start_s'], adc_start=adc_start, adc_delay=ad,
                        adc_frequency=obs['adc_frequency_hz'], adc_phase=obs['adc_phase_rad'], duration=total)
    require(close(adc_start - expected['rf_end_s'], values['rf_adc_delay_s']), 'gap linkage failed')
    return dict(values=values, observed=expected, block_durations_s=durations)


def compare_observed(actual, expected):
    require(set(actual) == set(expected), 'observed field set differs')
    for key, target in expected.items():
        value = actual[key]
        if key == 'adc_samples':
            require(type(value) is int and type(target) is int and value == target, 'sample count differs')
        elif key.endswith('_s'):
            require(close(finite(value, key), finite(target, key)), f'{key}: time differs from requested/source')
        else:
            # Writer uses limited decimal precision. Reject rather than silently
            # accepting a different requested amplitude, frequency or phase.
            require(math.isclose(finite(value, key), finite(target, key), rel_tol=1e-10, abs_tol=1e-9),
                    f'{key}: value changed on serialization; use representable precision')


def compare_plan(actual, original, expected):
    require(actual['definitions'] == original['definitions'] and actual['rasters'] == original['rasters']
            and actual['rf_block_id'] == original['rf_block_id']
            and actual['adc_block_id'] == original['adc_block_id']
            and close(actual['rf_delay_s'], original['rf_delay_s']), 'source semantics changed')
    require(len(actual['block_durations_s']) == len(expected['block_durations_s'])
            and all(close(a, b) for a, b in zip(actual['block_durations_s'], expected['block_durations_s'])),
            'serialized block durations differ')
    compare_observed(actual['observed'], expected['observed'])


def _materialization(original, actual, expected):
    return dict(schema_version=SCHEMA_VERSION, profile=PROFILE, source_sha256=original['sha256'],
                execution_sha256=actual['sha256'], requested_values=expected['values'],
                observed_values=actual['observed'], block_durations_s=actual['block_durations_s'],
                duration_s=actual['observed']['total_duration_s'], status='offline_candidate_only',
                verification=dict(serialization='passed', physical_events='passed',
                                  signature='md5_verified', hardware='not_checked'))


def materialize(source, output, overrides):
    source, output = Path(source), Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(), 'choose a new output directory')
    data = read_bytes(source)
    original = audit_bytes(data)
    expected = plan(original, overrides)
    v, obs = expected['values'], expected['observed']
    pp = official_pypulseq()
    opts = pp.Opts(**original['rasters'], rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    seq = pp.Sequence(system=opts, use_block_cache=False)
    for key, value in original['definitions'].items():
        seq.set_definition(key, value)
    rf = pp.make_block_pulse(flip_angle=2*math.pi*v['rf_amplitude_hz']*v['rf_duration_s'],
                             duration=v['rf_duration_s'], delay=original['rf_delay_s'],
                             freq_offset=v['rf_frequency_hz'], phase_offset=v['rf_phase_rad'],
                             use='excitation', system=opts)
    adc = pp.make_adc(num_samples=v['adc_samples'], dwell=v['adc_dwell_s'], delay=obs['adc_delay_s'],
                      freq_offset=obs['adc_frequency_hz'], phase_offset=obs['adc_phase_rad'], system=opts)
    for i, d in enumerate(expected['block_durations_s'], 1):
        event = rf if i == original['rf_block_id'] else adc if i == original['adc_block_id'] else None
        seq.add_block(*([event] if event is not None else []), pp.make_delay(d))
        require(close(seq.block_durations[i], d), f'block {i} changed during construction')
    ok, errors = seq.check_timing()
    require(ok, f'candidate timing failed: {errors[:5]}')
    with tempfile.TemporaryDirectory(prefix='.fid-stage-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'candidate'
        stage.mkdir()
        path = stage / 'execution_candidate.seq'
        seq.write(str(path), create_signature=True, remove_duplicates=False)
        actual = audit_file(path, signed=True)
        compare_plan(actual, original, expected)
        result = _materialization(original, actual, expected)
        require(read_bytes(source) == data, 'source changed during materialization')
        (stage / 'materialization.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        require(not output.exists() and not output.is_symlink(), 'output already exists')
        stage.rename(output)
    return result


def validation_report(materialization, template_id):
    return dict(schema_version=SCHEMA_VERSION, profile=PROFILE, encoding='non_imaging',
                template_id=template_id, execution_sha256=materialization['execution_sha256'],
                parameter_values=materialization['requested_values'], observed_values=materialization['observed_values'],
                duration_s=materialization['duration_s'], status='validated_for_editing',
                verification=dict(format_timing='passed', physical_events='passed', signature='md5_verified',
                                  physical_grid='not_applicable', simulation='not_checked',
                                  reconstruction='not_applicable', hardware='not_checked'),
                backend_admission='offline_only')


def validate_execution(path, materialization, template_id):
    actual = audit_file(path, signed=True)
    require(is_fid(materialization) and materialization['source_sha256'] == template_id
            and materialization['execution_sha256'] == actual['sha256']
            and materialization['verification'] == dict(serialization='passed', physical_events='passed',
                                                        signature='md5_verified', hardware='not_checked')
            and materialization['observed_values'] == actual['observed']
            and materialization['block_durations_s'] == actual['block_durations_s']
            and materialization['duration_s'] == actual['observed']['total_duration_s']
            and materialization['status'] == 'offline_candidate_only', 'execution materialization mismatch')
    requested = materialization['requested_values']
    require(set(requested) == set(actual['values']), 'request field set differs')
    compare_observed(actual['values'], requested)
    return dict(name=actual['definitions'].get('Name'), report=validation_report(materialization, template_id))


def check_template(record, source, template_id):
    audit = audit_file(source)
    require(is_fid(record) and record['entry_kind'] == ENTRY_KIND and record['id'] == template_id == audit['sha256']
            and record['status'] == 'registered_for_editing' and isinstance(record['name'], str)
            and record['source_format'] == audit['source_format'] and record['parameters'] == parameter_rows(audit)
            and record['verification']['hardware'] == 'not_checked'
            and record['verification']['physical_grid'] == 'not_applicable'
            and 'metadata' not in record and 'default_grid' not in record,
            'invalid FID template manifest')
    m = record['default_materialization']
    expected = plan(audit, {})
    require(is_fid(m) and m['source_sha256'] == template_id and HEX.fullmatch(m['execution_sha256'])
            and m['requested_values'] == expected['values'] and record['default_observed'] == m['observed_values'],
            'invalid FID default materialization')
    compare_observed(m['observed_values'], expected['observed'])
    require(m['duration_s'] == m['observed_values']['total_duration_s']
            and m['verification'] == dict(serialization='passed', physical_events='passed',
                                          signature='md5_verified', hardware='not_checked')
            and m['status'] == 'offline_candidate_only'
            and len(m['block_durations_s']) == len(expected['block_durations_s'])
            and all(close(a, b) for a, b in zip(m['block_durations_s'], expected['block_durations_s'])),
            'default duration or verification mismatch')


def check_preset(record, template, protocol_id, source):
    v = record['validation']
    values = record['parameter_values']
    require(is_fid(record) and record['template_id'] == template['id'] and record['id'] == protocol_id
            and record['status'] == 'saved_for_editing' and is_fid(v)
            and params.select_values(template['parameters'], values) == values
            and v['parameter_values'] == values and v['template_id'] == template['id']
            and HEX.fullmatch(v['execution_sha256']) and v['status'] == 'validated_for_editing'
            and v['encoding'] == 'non_imaging' and v['backend_admission'] == 'offline_only'
            and v['verification']['hardware'] == 'not_checked'
            and v['verification']['physical_grid'] == 'not_applicable'
            and 'grid' not in v and 'metadata' not in v, 'invalid saved FID protocol')
    expected = plan(audit_file(source), values)
    require(type(values['adc_samples']) is int and set(values) == set(expected['values']),
            'invalid persisted FID parameter types or field set')
    compare_observed(v['observed_values'], expected['observed'])
    report = validation_report(dict(execution_sha256=v['execution_sha256'], requested_values=values,
                                    observed_values=v['observed_values'], duration_s=v['duration_s']), template['id'])
    require(v == report and v['duration_s'] == v['observed_values']['total_duration_s'] > 0,
            'saved duration or verification mismatch')


def check_snapshot(directory, protocol, validation, materialization, tid, eid):
    original = audit_file(directory / 'template.seq')
    actual = audit_file(directory / 'execution.seq', signed=True)
    require(is_fid(protocol) and is_fid(validation) and is_fid(materialization)
            and original['sha256'] == tid and actual['sha256'] == eid
            and protocol['parameter_values'] == validation['parameter_values'] == materialization['requested_values'],
            'snapshot profile/parameter mismatch')
    expected = plan(original, protocol['parameter_values'])
    require(type(protocol['parameter_values']['adc_samples']) is int
            and set(protocol['parameter_values']) == set(expected['values'])
            and 'parameters_s' not in protocol, 'invalid persisted FID parameter schema')
    compare_plan(actual, original, expected)
    require(materialization == _materialization(original, actual, expected)
            and validation == validation_report(materialization, tid), 'snapshot reports differ from actual events')
    require(not any((directory / k).exists() or (directory / k).is_symlink() for k in
                    ('planning_source', 'planning_derivation.json', 'planning_scaled')), 'FID cannot contain planning archive')
    return dict(template_id=tid, protocol_id=protocol['id'], name=protocol['name'],
                execution_sha256=eid, profile=PROFILE, parameter_values=protocol['parameter_values'], validation=validation)


def observed_lines(obs):
    specs = [
        ('RF duration', 'rf_duration_s', 1e6, 'us'), ('RF amplitude', 'rf_amplitude_hz', 1, 'Hz'),
        ('RF phase offset', 'rf_phase_rad', 1, 'rad'), ('RF frequency offset', 'rf_frequency_hz', 1, 'Hz'),
        ('RF start', 'rf_start_s', 1e6, 'us'), ('RF end to ADC start', 'rf_adc_delay_s', 1e6, 'us'),
        ('ADC start', 'adc_start_s', 1e6, 'us'), ('ADC block delay', 'adc_delay_s', 1e6, 'us'),
        ('ADC samples', 'adc_samples', 1, 'samples'), ('ADC dwell', 'adc_dwell_s', 1e6, 'us'),
        ('ADC phase offset', 'adc_phase_rad', 1, 'rad'), ('ADC frequency offset', 'adc_frequency_hz', 1, 'Hz'),
        ('Nominal flip (uncalibrated)', 'nominal_flip_deg', 1, 'deg'),
        ('Acquisition bandwidth', 'bandwidth_hz', 1, 'Hz'), ('Readout duration', 'readout_duration_s', 1e3, 'ms'),
        ('Total duration', 'total_duration_s', 1e3, 'ms'),
    ]
    return [f'{label}: {obs[key]*scale:.12g} {unit}' for label, key, scale, unit in specs]
