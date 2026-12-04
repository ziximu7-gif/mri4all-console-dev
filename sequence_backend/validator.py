"""Static reconstruction metadata gate (not a trajectory or safety validator)."""
from __future__ import annotations

from dataclasses import asdict
import math
from numbers import Real

from .metadata import PROFILE
from .normalizer import normalize


def _index(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('not numeric')
    value = float(value)
    if not math.isfinite(value) or not value.is_integer() or value < 0:
        raise ValueError('not a nonnegative integer')
    return int(value)


def validate_reconstruction_metadata(definitions, adc_rows, adc_labels):
    """Validate file claims and per-ADC label evolution, in acquisition order.

    adc_rows: (block ID, number of samples, dwell seconds, initialized labels).
    adc_labels: official PyPulseq evaluate_labels(evolution='adc') result,
    converted into plain Python values. Missing optional singleton dimensions
    and flags are zero by Pulseq convention. No geometry is guessed.
    """
    meta, errors = normalize(definitions)
    errors = list(errors)
    n = len(adc_rows)
    summary = {'adc_readouts': n, 'unique_lin_par_pairs': None,
               'expected_lin_par_pairs': None, 'label_ranges': {}}
    if not n:
        errors.append('No ADC readouts')
    clean = {}
    for name, values in sorted(adc_labels.items()):
        if not isinstance(values, (tuple, list)) or len(values) != n:
            errors.append(f'{name}: ADC label length differs from readout count')
            continue
        try:
            clean[name] = [_index(v) for v in values]
        except (ValueError, OverflowError) as exc:
            errors.append(f'{name}: invalid ADC label value ({exc})')
            continue
        if n:
            summary['label_ranges'][name] = [min(clean[name]), max(clean[name])]
        # Initial scope: one slice/slab, echo, average, repetition, set, etc.
        # IMA can indicate an imaging readout; REV is retained for later trajectory checks.
        # Nonzero REF/NOISE/NAV/SMS/ONCE at ADC and all other nonzero labels
        # are not handled by this initial reconstruction profile.
        if name in ('IMA', 'REV'):
            if any(v not in (0, 1) for v in clean[name]):
                errors.append(f'{name}: expected binary flag')
        elif name not in ('LIN', 'PAR') and any(clean[name]):
            errors.append(f'{name}: nonzero ADC label not supported by {PROFILE}')

    if meta is not None:
        nx, ny, nz = meta.encoded_matrix
        summary['expected_lin_par_pairs'] = ny * nz
        if n != ny * nz:
            errors.append(f'Expected {ny*nz} imaging readouts for complete Cartesian grid, found {n}')
        if any(row[1] != nx for row in adc_rows):
            errors.append(f'Every ADC must have {nx} samples for full readout')
        if adc_rows:
            d0 = adc_rows[0][2]
            if any(not math.isfinite(row[2]) or row[2] <= 0 or
                   not math.isclose(row[2], d0, rel_tol=1e-9, abs_tol=1e-12)
                   for row in adc_rows):
                errors.append('Invalid or varying ADC dwell; initial profile requires constant dwell')
        for name, dim in (('LIN', ny), ('PAR', nz)):
            if dim > 1 and (name not in clean or any(name not in row[3] for row in adc_rows)):
                errors.append(f'{name}: explicit label initialization required by first ADC and throughout')
        # Range + uniqueness + count proves full coverage without allocating an entire grid.
        if all(name not in adc_labels or name in clean for name in ('LIN', 'PAR')):
            pairs = set(zip(clean.get('LIN', [0]*n), clean.get('PAR', [0]*n)))
            summary['unique_lin_par_pairs'] = len(pairs)
            if any(y >= ny or z >= nz for y, z in pairs):
                errors.append('LIN/PAR out of declared encoding grid range')
            if len(pairs) != n:
                errors.append('Duplicate LIN/PAR imaging pair')
            if len(pairs) != ny * nz:
                errors.append('Incomplete LIN/PAR coverage')
    return {
        'profile': PROFILE,
        'status': 'blocked' if errors else 'passed_static_profile',
        'errors': errors,
        'normalized': asdict(meta) if meta is not None else None,
        'acquisition_summary': summary,
        'limitations': [
            'Definitions are claims; trajectory, center samples, RF/ADC phase and label polarity not verified.',
            'Scanner/patient geometry, physical trajectory, simulation, reconstruction and hardware not approved.',
            'Initial profile only: full Cartesian, one slice/slab, echo, average and repetition; no calibration or noise acquisitions.',
        ],
    }
