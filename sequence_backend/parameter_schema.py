"""Version 2 parameter descriptors for offline profiles.

Values are stored in the descriptor's canonical units, never all as seconds.
Legacy Soft Delay schema v1 and its parameters_s records stay unchanged.
"""
from collections.abc import Mapping
import math
from numbers import Real
import re

from .registry import ImportRejected

SCHEMA_VERSION = 2
VALUES_KEY = 'parameter_values'


def require(ok, message):
    if not ok:
        raise ImportRejected(message)


def field(identifier, name, unit, value, *, minimum=None, maximum=None,
          kind='number', display_unit=None, display_scale=1, editable=True,
          source='measured_event'):
    return dict(id=identifier, name=name, unit=unit, type=kind, default=value,
                min=minimum, max=maximum, editable=editable,
                display_unit=display_unit or unit, display_scale=display_scale,
                source=source)


def numeric(value, kind, name):
    require(isinstance(value, Real) and not isinstance(value, bool),
            f'{name}: expected a finite number')
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    require(finite, f'{name}: expected a finite number')
    if kind == 'integer':
        require(value == int(value), f'{name}: expected an integer')
        return int(value)
    require(kind == 'number', f'{name}: unsupported parameter type')
    return float(value)


def select_values(rows, overrides):
    require(isinstance(overrides, Mapping), 'Parameters must be a mapping')
    editable = {row['id']: row for row in rows if row['editable'] is True}
    require(set(overrides) <= set(editable), 'Unknown or read-only parameter')
    result = {}
    for key, row in editable.items():
        value = numeric(overrides.get(key, row['default']), row['type'], key)
        # Permit floating-point display roundoff at time boundaries, but do
        # not snap requests; the physical plan still checks exact rasters.
        def near(bound):
            return row['unit'] == 's' and math.isclose(value, bound, rel_tol=1e-12, abs_tol=1e-15)
        require(row['min'] is None or value >= row['min'] or near(row['min']), f'{key}: below minimum')
        require(row['max'] is None or value <= row['max'] or near(row['max']), f'{key}: above maximum')
        result[key] = value
    return result


def display(row, value):
    if row['type'] == 'integer':
        return str(int(value))
    return f"{value * row['display_scale']:.12g}"


def parse_display(row, text):
    key = row['id']
    try:
        if row['type'] == 'integer':
            if re.fullmatch(r'[+-]?\d+', text.strip()) is None:
                raise ValueError('integer required')
            value = int(text)
        else:
            value = float(text) / row['display_scale']
        return numeric(value, row['type'], key)
    except (ValueError, OverflowError) as exc:
        raise ImportRejected(f"{key}: enter a finite {row['type']} in {row['display_unit']}") from exc


def limits_text(row):
    lo = 'unbounded' if row['min'] is None else display(row, row['min'])
    hi = 'unbounded' if row['max'] is None else display(row, row['max'])
    return f"Min {lo}; max {hi} {row['display_unit']} (offline only)"
