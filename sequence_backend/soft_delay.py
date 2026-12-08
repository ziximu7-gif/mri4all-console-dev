"""Offline Soft Delay worker using the pinned project dependencies.

Uses library parsers, duration adjustment and serialization, not custom RF or
waveform design. The materialization profile is straight-readout single-echo
GRE with trapezoids and one ADC per excitation. No scanner approval.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import importlib.metadata as md
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from .registry import (ImportRejected, RASTERS, official_pypulseq, preflight,
                       read_bytes, jsonable)

PROVIDER_VERSION = '0.0.58'
PHYSICAL_SLOTS = ('rf', 'gx', 'gy', 'gz', 'adc')
PROFILE = 'soft_delay_gre_1_5_0_offline_v1'


def provider():
    import pypulseqpp as ppp
    dist = md.distribution('pypulseqpp')
    expected = Path(dist.locate_file('pypulseqpp/__init__.py')).resolve()
    if dist.version != PROVIDER_VERSION or Path(ppp.__file__).resolve() != expected:
        raise ImportRejected('Expected installed pypulseqpp ' + PROVIDER_VERSION)
    return ppp


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def template_header(data):
    version, rasters = preflight(data, allow_soft_delay=True)
    require(version == (1, 5, 0), 'Initial Soft Delay worker requires Pulseq 1.5.0')
    text = data.decode('utf-8')
    require(re.search(r'(?m)^\s*extension\s+DELAYS\s+\d+\s*$', text) is not None,
            'No Soft Delay extension declared')
    extension_names = set(re.findall(r'(?m)^\s*extension\s+([A-Z_]+)\s+\d+\s*$', text))
    require(bool(extension_names & {'LABELSET', 'LABELINC'}),
            'No Label Extension declared; require LABELSET and/or LABELINC')
    # This gate is deliberately narrower than a general Pulseq parser.
    sections = set(re.findall(r'(?m)^\s*\[([^\]\r\n]+)\]\s*$', text))
    require(sections <= {'VERSION', 'DEFINITIONS', 'BLOCKS', 'RF', 'TRAP',
                         'ADC', 'EXTENSIONS', 'SHAPES', 'SIGNATURE'},
            'Initial Soft Delay worker supports only the reference trapezoid GRE subset')
    require(not re.search(r'(?m)^\s*CustomLabels\s+', text),
            'Custom label names are not enabled in this profile')
    return {RASTERS[k]: v for k, v in rasters.items()}


def parameter_schema(defaults, errors, limits):
    require(not errors, 'Inconsistent soft delays: ' + '; '.join(map(str, errors)))
    require(bool(defaults), 'No referenced Soft Delay parameter')
    rows = []
    for i, item in enumerate(limits):
        if item is None:
            continue
        hint = item['hint']
        default, lo, hi = map(float, (item['def'], item['min'], item['max']))
        require(hint in defaults and math.isfinite(default) and math.isfinite(lo)
                and (math.isfinite(hi) or hi == math.inf)
                and lo <= default <= hi,
                'Invalid Soft Delay range/default for ' + str(hint))
        require(math.isclose(float(defaults[hint]), default, rel_tol=0, abs_tol=1e-12),
                'Conflicting Soft Delay default for ' + str(hint))
        rows.append(dict(id=i, hint=hint, unit='s', default_s=default,
                         min_s=lo, max_s=None if hi == math.inf else hi))
    require(len(rows) == len(defaults) and {r['hint'] for r in rows} == set(defaults),
            'Inconsistent Soft Delay identifiers')
    return rows


def select_values(rows, overrides):
    names = {r['hint'] for r in rows}
    require(set(overrides) <= names, 'Unknown Soft Delay hint')
    values = {}
    for row in rows:
        hint = row['hint']
        value = float(overrides.get(hint, row['default_s']))
        hi = row['max_s']
        require(math.isfinite(value) and value >= row['min_s']
                and (hi is None or value <= hi), 'Outside mathematical range: ' + hint)
        values[hint] = value
    return values


def load_template(path, rasters):
    ppp = provider()
    seq = ppp.Sequence(ppp.Opts(**rasters, rf_dead_time=0,
                               rf_ringdown_time=0, adc_dead_time=0))
    seq.read(str(path), verify=True, remove_duplicates=False)
    return seq


def describe(source):
    data = read_bytes(source)
    rasters = template_header(data)
    with tempfile.TemporaryDirectory(prefix='mri4all-soft-delay-') as tmp:
        path = Path(tmp) / 'source.seq'
        path.write_bytes(data)
        seq = load_template(path, rasters)
        rows = parameter_schema(*seq.get_default_soft_delay_values())
    return dict(schema_version=1, profile=PROFILE, source_sha256=sha(data),
                source_format='1.5.0', parameter_mode='soft_delay_template',
                provider={'name': 'pypulseqpp', 'version': PROVIDER_VERSION},
                parameters=rows, range_scope='mathematical nonnegative block durations only',
                verification={'physical_timing': 'not_checked', 'reconstruction': 'not_checked',
                              'hardware': 'not_checked'})


def measure_gre(seq):
    """Explicit Localizer profile, otherwise the unchanged single-plane path."""
    if 'MRI4ALLLocalizerProfile' in getattr(seq, 'definitions', {}):
        from .localizer import measure_localizer_gre
        return measure_localizer_gre(seq, _measure_single_plane_gre)
    return _measure_single_plane_gre(seq)


def _measure_single_plane_gre(seq):
    """Measure GRE timing along the physical straight readout axis."""
    import numpy as np
    k, _, exc, ref, adc_times = seq.calculate_kspace()
    exc, adc_times, k = np.asarray(exc), np.asarray(adc_times), np.asarray(k)
    blocks = [seq.get_block(i) for i in seq.block_events]
    counts = [int(b.adc.num_samples) for b in blocks if b.adc is not None]
    require(len(counts) >= 2 and len(set(counts)) == 1 and counts[0] >= 2,
            'Need >=2 equal-length GRE readouts')
    n, m = len(counts), counts[0]
    require(k.shape == (3, n*m) and adc_times.shape == (n*m,)
            and exc.shape == (n,) and len(ref) == 0
            and all(np.all(np.isfinite(v)) for v in (k, exc, adc_times)),
            'Not the supported one-excitation/one-readout GRE timing profile')
    # Require exactly one excitation before each readout, no other RF uses.
    waiting = False
    for b in blocks:
        if b.rf is not None:
            require(not waiting and b.rf.use == 'excitation', 'Unexpected RF event')
            waiting = True
        if b.adc is not None:
            require(waiting, 'ADC without corresponding excitation')
            waiting = False
    require(not waiting, 'Unmatched excitation')
    t = adc_times.reshape(n, m)
    require(np.all(t[:, 0] > exc) and np.all(t[:-1, -1] < exc[1:]),
            'ADC/RF order inconsistent')
    traj = k.reshape(3, n, m)
    # Preserve the old X-aligned arithmetic, including its rounding, so
    # existing saved protocols reproduce the exact same execution bytes.
    if np.max(np.ptp(traj[1:], axis=2)) <= 1e-4:
        read = traj[0]
    else:
        direction = traj[:, 0, -1] - traj[:, 0, 0]
        norm = float(np.linalg.norm(direction))
        require(math.isfinite(norm) and norm > 0, 'Degenerate physical readout direction')
        direction /= norm
        read = np.einsum('i,ijk->jk', direction, traj)
        perpendicular = traj - direction[:, None, None] * read[None, :, :]
        require(np.max(np.ptp(perpendicular, axis=2)) <= 1e-4,
                'Readouts not parallel or transverse coordinates change during readout')
    echo_times = []
    for line, times in zip(read, t):
        diff = np.diff(line)
        require((np.all(diff > 0) or np.all(diff < 0)) and line.min() < 0 < line.max(),
                'Expected monotonic readout crossing logical k_read=0')
        order = np.argsort(line)
        echo_times.append(np.interp(0.0, line[order], times[order]))
    te, tr = np.asarray(echo_times) - exc, np.diff(exc)
    require(np.all(te > 0) and np.all(tr > 0)
            and np.ptp(te) <= 1e-9 and np.ptp(tr) <= 1e-9,
            'Nonuniform or invalid TE/TR: unsupported profile')
    return dict(TE=float(np.median(te)), TR=float(np.median(tr))), (k, exc, np.asarray(ref), adc_times)


def _event_list(value):
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def labels_in_block(block):
    return [(str(label.type), str(label.label), int(label.value))
            for label in _event_list(getattr(block, 'label', None))]


def check_events(before, after):
    """Narrow reference-event regression; no arbitrary gradients/ppm modulation."""
    import numpy as np
    rf_error = 0.0
    require(list(before.block_events) == list(after.block_events), 'Block IDs changed')
    for i in before.block_events:
        a, b = before.get_block(i), after.get_block(i)
        require(b.soft_delay is None, 'Unresolved Soft Delay')
        require(labels_in_block(a) == labels_in_block(b), f'Label events changed in block {i}')
        for key in PHYSICAL_SLOTS:
            x, y = getattr(a, key), getattr(b, key)
            require((x is None) == (y is None), f'Event presence changed in block {i}: {key}')
            if x is None:
                continue
            require(x.type == y.type, 'Event type changed')
            if key == 'rf':
                fields = ('t', 'center', 'delay', 'shape_dur', 'freq_offset',
                          'phase_offset', 'freq_ppm', 'phase_ppm')
                require(x.use == y.use == 'excitation', 'Unsupported RF use')
                require(float(x.freq_ppm) == float(x.phase_ppm) == 0, 'RF ppm offsets not enabled')
                require(np.all(np.isfinite(x.signal)) and np.all(np.isfinite(y.signal)), 'Nonfinite RF')
                scale = float(np.max(np.abs(x.signal)))
                require(scale > 0, 'Zero RF amplitude')
                rf_error = max(rf_error, float(np.max(np.abs(x.signal-y.signal)))/scale)
            elif key == 'adc':
                fields = ('num_samples', 'dwell', 'delay', 'freq_offset', 'phase_offset',
                          'freq_ppm', 'phase_ppm')
                require(float(x.freq_ppm) == float(x.phase_ppm) == 0, 'ADC ppm offsets not enabled')
                for event in (x, y):
                    require(event.phase_modulation is None or np.size(event.phase_modulation) == 0,
                            'ADC phase modulation not enabled')
            else:
                require(x.type == 'trap' and x.channel == y.channel, 'Unsupported gradient')
                fields = ('amplitude', 'rise_time', 'flat_time', 'fall_time', 'delay')
            for field in fields:
                np.testing.assert_allclose(getattr(x, field), getattr(y, field),
                                           atol=1e-12, rtol=1e-12, equal_nan=False,
                                           err_msg=f'Block {i}: {key}.{field}')
    require(rf_error <= 1e-5, 'RF serialization error exceeds experimental limit')
    return rf_error


def materialize(source, output, overrides):
    """Create a NEW offline candidate directory; never register a scan."""
    import numpy as np
    source, output = Path(source), Path(output).absolute()
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(),
            'Choose a new output directory under an existing experiment directory')
    data = read_bytes(source)
    rasters = template_header(data)
    pp = official_pypulseq()
    ppp = provider()
    opts = dict(**rasters, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    with tempfile.TemporaryDirectory(prefix='mri4all-soft-delay-') as tmp:
        snapshot = Path(tmp) / 'source.seq'
        snapshot.write_bytes(data)
        native = load_template(snapshot, rasters)
        rows = parameter_schema(*native.get_default_soft_delay_values())
        require({r['hint'] for r in rows} == {'TE', 'TR'}, 'Initial materialization requires TE and TR hints')
        requested = select_values(rows, overrides)
        original = pp.Sequence(pp.Opts(**opts), use_block_cache=False)
        original.read(str(snapshot), detect_rf_use=False, remove_duplicates=False)
        require(original.check_timing()[0], 'Original file timing check failed')
        # Do not silently carry claims of unsupported dynamic timing parameters.
        require(not (set(original.definitions) & {'TI', 'ESP', 'EchoSpacing', 'TE2'}),
                'Additional timing definitions need an explicit profile')
        baseline_timing, _ = measure_gre(native)
        native.apply_soft_delay(**requested)
        resolved, errors, limits = native.get_default_soft_delay_values()
        parameter_schema(resolved, errors, limits)
        actual, expected_physics = measure_gre(native)
        fixed = pp.Sequence(pp.Opts(**opts), use_block_cache=False)
        for key, value in original.definitions.items():
            if key not in ('TotalDuration', 'TE', 'TR'):
                fixed.set_definition(key, value)
        # For this verified narrow timing profile only, replace existing TE/TR
        # claims with measured values. Do not invent missing reconstruction fields.
        updated = {}
        for key in ('TE', 'TR'):
            if key in original.definitions:
                value = float(original.definitions[key])
                require(math.isfinite(value) and abs(value-baseline_timing[key]) <= 1e-9,
                        'Original declared timing conflicts with measured ' + key)
                fixed.set_definition(key, actual[key])
                updated[key] = {'old_s': value, 'new_s': actual[key]}
        soft_count = 0
        for i in original.block_events:
            block = original.get_block(i)
            d = float(native.block_durations[i])
            require(math.isfinite(d) and d >= 0, 'Invalid resolved duration')
            events = [getattr(block, k) for k in PHYSICAL_SLOTS if getattr(block, k) is not None]
            labels = _event_list(getattr(block, 'label', None))
            triggers = _event_list(getattr(block, 'trig', None))
            require(not triggers and not getattr(block, 'trigger', None), 'Trigger not supported')
            events.extend(labels)
            if block.soft_delay is not None:
                require(not any(getattr(block, k) is not None for k in PHYSICAL_SLOTS)
                        and not triggers and d > 0,
                        'Only positive-duration pure Delay Soft Delay blocks supported')
                soft_count += 1
            else:
                require(abs(d-original.block_durations[i]) <= 1e-12, 'Non-delay duration changed')
            fixed.add_block(*events, pp.make_delay(d))
            require(abs(fixed.block_durations[i]-d) <= 1e-12, 'Block duration changed during serialization')
        require(soft_count > 0, 'No referenced soft delays')
        require(fixed.check_timing()[0], 'Fixed sequence timing check failed')
        # All files are staged and verified before publishing the directory.
        with tempfile.TemporaryDirectory(prefix='.soft-delay-stage-', dir=output.parent) as stage:
            directory = Path(stage) / 'candidate'
            directory.mkdir()
            path = directory / 'execution_candidate.seq'
            fixed.write(str(path), create_signature=True, remove_duplicates=False)
            written = path.read_bytes()
            preflight(written)  # Existing fixed-file subset. DELAYS is forbidden.
            loaded = pp.Sequence(pp.Opts(**opts), use_block_cache=False)
            loaded.read(str(path), detect_rf_use=False, remove_duplicates=False)
            require(loaded.check_timing()[0], 'Written file timing check failed')
            rf_error = check_events(original, loaded)
            result = ppp.Sequence(ppp.Opts(**opts))
            result.read(str(path), verify=True, remove_duplicates=False)
            remaining, errors, limits = result.get_default_soft_delay_values()
            require(not remaining and not errors and not limits, 'Remaining Soft Delay')
            np.testing.assert_allclose(list(result.block_durations.values()),
                                       list(native.block_durations.values()), atol=1e-12, rtol=0)
            measured, observed_physics = measure_gre(result)
            for a, b, tol in zip(expected_physics, observed_physics, (1e-4, 1e-10, 1e-10, 1e-10)):
                np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)
            l1, l2 = native.evaluate_labels(evolution='adc'), result.evaluate_labels(evolution='adc')
            require(l1.keys() == l2.keys(), 'ADC label names changed')
            for key in l1:
                np.testing.assert_array_equal(l1[key], l2[key])
            for key in actual:
                require(abs(actual[key]-measured[key]) <= 1e-9, 'Physical timing changed on export')
            require(sha(read_bytes(source)) == sha(data), 'Source changed during operation')
            report = dict(schema_version=1, profile=PROFILE, source_sha256=sha(data),
                          execution_sha256=sha(written), requested_s=requested,
                          resolved_soft_delay_s=jsonable(resolved), physical_timing_s=measured,
                          physical_minus_requested_s={key: measured[key]-requested[key] for key in measured},
                          updated_definitions=updated, resolved_blocks=soft_count,
                          blocks=len(result.block_durations), duration_s=math.fsum(result.block_durations.values()),
                          adc_samples=int(observed_physics[0].shape[1]), rf_relative_peak_error=rf_error,
                          kspace_max_error_cycles_m=float(np.max(np.abs(expected_physics[0]-observed_physics[0]))),
                          adc_time_max_error_s=float(np.max(np.abs(expected_physics[3]-observed_physics[3]))),
                          verification={'serialization': 'passed', 'physical_timing': 'measured_gre',
                                        'reconstruction_metadata': 'not_checked', 'koma': 'not_checked',
                                        'hardware': 'not_checked'},
                          status='offline_candidate_only')
            (directory / 'materialization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            require(not output.exists() and not output.is_symlink(), 'Output already exists')
            directory.rename(output)
    return report


def parse_overrides(items):
    values = {}
    for item in items:
        key, sep, value = item.partition('=')
        require(bool(sep and key and key not in values), 'Use unique --set HINT=SECONDS entries')
        values[key] = float(value)
    return values


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    d = sub.add_parser('describe')
    d.add_argument('source', type=Path)
    m = sub.add_parser('materialize')
    m.add_argument('source', type=Path)
    m.add_argument('--output-dir', required=True, type=Path)
    m.add_argument('--set', action='append', default=[], metavar='HINT=SECONDS')
    args = cli.parse_args(argv)
    try:
        report = (describe(args.source) if args.command == 'describe' else
                  materialize(args.source, args.output_dir, parse_overrides(args.set)))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, AssertionError, RuntimeError, OSError) as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
