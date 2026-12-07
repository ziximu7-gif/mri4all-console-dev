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
          source='measured_event', optional=False, choices=(), description=''):
    return dict(id=identifier, name=name, unit=unit, type=kind, default=value,
                min=minimum, max=maximum, editable=editable,
                display_unit=display_unit or unit, display_scale=display_scale,
                source=source, optional=bool(optional), choices=list(choices),
                description=str(description))


def numeric(value, kind, name):
    if kind == 'boolean':
        require(type(value) is bool, f'{name}: expected true or false')
        return value
    if kind == 'string':
        require(isinstance(value, str), f'{name}: expected text')
        return value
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
        value = overrides.get(key, row['default'])
        if value is None:
            require(row.get('optional', False), f'{key}: None is not allowed')
            result[key] = None
            continue
        value = numeric(value, row['type'], key)
        choices = row.get('choices') or []
        require(not choices or value in choices,
                f'{key}: value must be one of {choices!r}')
        # Permit floating-point display roundoff at time boundaries, but do
        # not snap requests; the physical plan still checks exact rasters.
        def near(bound):
            return row['unit'] == 's' and isinstance(value, Real) and math.isclose(
                value, bound, rel_tol=1e-12, abs_tol=1e-15)
        require(row['min'] is None or value >= row['min'] or near(row['min']), f'{key}: below minimum')
        require(row['max'] is None or value <= row['max'] or near(row['max']), f'{key}: above maximum')
        result[key] = value
    return result


def display(row, value):
    if value is None:
        return 'Auto'
    if row['type'] == 'boolean':
        return 'true' if value else 'false'
    if row['type'] == 'string':
        return value
    if row['type'] == 'integer':
        return str(int(value))
    return f"{value * row['display_scale']:.12g}"


def parse_display(row, text):
    key = row['id']
    raw = text.strip()
    if row.get('optional', False) and raw.lower() in {'auto', 'none'}:
        return None
    try:
        if row['type'] == 'integer':
            if re.fullmatch(r'[+-]?\d+', raw) is None:
                raise ValueError('integer required')
            value = int(raw)
        elif row['type'] == 'boolean':
            if raw.lower() not in {'true', 'false'}:
                raise ValueError('true or false required')
            value = raw.lower() == 'true'
        elif row['type'] == 'string':
            value = raw
        else:
            value = float(raw) / row['display_scale']
        value = numeric(value, row['type'], key)
        choices = row.get('choices') or []
        require(not choices or value in choices, f'{key}: value must be one of {choices!r}')
        return value
    except (ValueError, OverflowError) as exc:
        raise ImportRejected(f"{key}: invalid {row['type']} value in {row['display_unit']}") from exc


def limits_text(row):
    choices = row.get('choices') or []
    if choices:
        return 'Choices: ' + ', '.join(map(str, choices)) + ' (offline only)'
    if row['type'] in {'boolean', 'string'}:
        return ('Optional: Auto; ' if row.get('optional') else '') + 'Offline only'
    lo = 'unbounded' if row['min'] is None else display(row, row['min'])
    hi = 'unbounded' if row['max'] is None else display(row, row['max'])
    suffix = 'Optional: Auto; ' if row.get('optional') else ''
    return f"{suffix}Min {lo}; max {hi} {row['display_unit']} (offline only)"
