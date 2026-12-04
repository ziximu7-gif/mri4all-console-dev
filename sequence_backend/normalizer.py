"""Normalize declared metadata; never infer missing semantics from a name alone.

The initial profile treats FOV and Matrix as claimed reconstruction-space
aliases. Those claims must later be checked against physical ADC trajectories.
Only full readout sampling with oversampling along read is supported here.
"""
from __future__ import annotations

import math
from numbers import Real

from .metadata import CartesianMetadata


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(float(x)):
        raise ValueError('expected a finite number')
    return float(x)


def _scalar(x):
    if isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    return _number(x)


def _positive(x):
    x = _scalar(x)
    if x <= 0:
        raise ValueError('expected a positive scalar')
    return x


def _vector(x, integer=False):
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        raise ValueError('expected exactly three values in logical read/phase/partition order')
    values = tuple(_number(v) for v in x)
    if any(v <= 0 for v in values):
        raise ValueError('all three values must be positive')
    if integer:
        if any(not v.is_integer() or v > 65535 for v in values):
            raise ValueError('matrix dimensions must be positive integers <= 65535')
        return tuple(int(v) for v in values)
    return values


def _center(x):
    v = _scalar(x)
    if v < 0 or not v.is_integer():
        raise ValueError('expected a nonnegative integer index')
    return int(v)


def _same(a, b):
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)
    return a == b


def _cartesian(x):
    if not isinstance(x, str) or x.strip().lower() != 'cartesian':
        raise ValueError('only the declared cartesian trajectory is enabled')
    return 'cartesian'


def normalize(definitions: dict):
    """Return (CartesianMetadata | None, list[str]); never mutate definitions."""
    errors = []
    sources = {}

    def read(field, names, convert, required=True):
        present = [name for name in names if name in definitions]
        if not present:
            if required:
                errors.append('Missing ' + ' / '.join(names))
            return None
        vals = []
        for name in present:
            try:
                vals.append(convert(definitions[name]))
            except (TypeError, ValueError, OverflowError) as exc:
                errors.append(f'{name}: {exc}')
        if len(vals) != len(present):
            return None
        if any(not _same(vals[0], val) for val in vals[1:]):
            errors.append('Conflicting aliases: ' + ' / '.join(present))
            return None
        sources[field] = ' + '.join(present)
        return vals[0]

    rm = read('recon_matrix', ('ReconMatrix', 'Matrix'), lambda x: _vector(x, True))
    rf = read('recon_fov_m', ('ReconFOV', 'FOV'), _vector)
    em = read('encoded_matrix', ('EncodedMatrix',), lambda x: _vector(x, True), False)
    ef = read('encoded_fov_m', ('EncodedFOV',), _vector, False)
    os = read('readout_oversampling_factor', ('ReadoutOversamplingFactor',), _positive, False)
    traj = read('trajectory_type', ('TrajectoryType',), _cartesian)
    te = read('te_s', ('TE',), _positive)
    tr = read('tr_s', ('TR',), _positive)
    if te is not None and tr is not None and te > tr:
        errors.append('TE must not exceed TR in the initial profile')

    if os is None and 'ReadoutOversamplingFactor' not in definitions:
        if em is not None and rm is not None:
            os = em[0] / rm[0]
            sources['readout_oversampling_factor'] = 'derived: EncodedMatrix[0] / recon_matrix[0]'
        else:
            errors.append('Missing ReadoutOversamplingFactor or explicit EncodedMatrix')
    if os is not None and os < 1:
        errors.append('ReadoutOversamplingFactor must be >= 1')
    if rm is not None and os is not None:
        n = rm[0] * os
        if not math.isfinite(n) or n > 65535 or abs(n - round(n)) > 1e-7:
            errors.append('Oversampling does not yield a supported integer readout matrix size')
        else:
            expected = (round(n), rm[1], rm[2])
            if em is None and 'EncodedMatrix' not in definitions:
                em = expected
                sources['encoded_matrix'] = 'derived: recon_matrix and readout_oversampling_factor'
            elif em is not None and em != expected:
                errors.append('EncodedMatrix conflicts with recon matrix and readout oversampling')
    if rf is not None and os is not None:
        expected = (rf[0] * os, rf[1], rf[2])
        if not all(math.isfinite(v) and v > 0 for v in expected):
            errors.append('Invalid derived encoded FOV')
        elif ef is None and 'EncodedFOV' not in definitions:
            ef = expected
            sources['encoded_fov_m'] = 'derived: recon_fov_m and readout_oversampling_factor'
        elif ef is not None and not _same(ef, expected):
            errors.append('EncodedFOV conflicts with recon FOV and readout oversampling')

    centers = []
    for i, (field, name) in enumerate((('center_sample', 'kSpaceCenterSample'),
                                       ('center_line', 'kSpaceCenterLine'),
                                       ('center_partition', 'kSpaceCenterPartition'))):
        center = read(field, (name,), _center, False)
        if em is not None:
            expected = em[i] // 2
            if center is None and name not in definitions:
                center = expected
                sources[field] = 'derived: centered full Cartesian grid'
            elif center is not None and center != expected:
                errors.append(f'{name} does not match the initial centered full Cartesian profile')
        centers.append(center)
    if errors:
        return None, errors
    return CartesianMetadata(rm, em, rf, ef, os, traj, te, tr, *centers, sources), []
