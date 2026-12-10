"""Native GRE 3D extended-gradient support; no waveform is modified."""
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.slice_geometry import (
    flat_gradient_during_rf,
    validate_volume_gradient_event,
)


def _grad(waveform, times, *, duration, first=0.0, last=0.0, delay=0.0):
    return SimpleNamespace(
        type="grad",
        channel="z",
        waveform=np.asarray(waveform, dtype=float),
        tt=np.asarray(times, dtype=float),
        shape_dur=float(duration),
        delay=float(delay),
        first=float(first),
        last=float(last),
    )


def test_extended_trapezoid_grad_event_is_valid_and_flat_during_rf():
    gradient = _grad(
        [0.0, 1200.0, 1200.0, 0.0],
        [0.0, 1e-3, 4e-3, 5e-3],
        duration=5e-3,
    )
    block = SimpleNamespace(gx=None, gy=None, gz=gradient)

    validate_volume_gradient_event(gradient)
    result = flat_gradient_during_rf(block, 2e-3, 3e-3)

    np.testing.assert_allclose(result, [0.0, 0.0, 1200.0], rtol=0, atol=1e-9)


def test_sampled_grad_event_uses_explicit_boundary_values():
    gradient = _grad(
        [0.0, 1200.0, 1200.0, 1200.0, 0.0],
        [0.5e-3, 1.5e-3, 2.5e-3, 3.5e-3, 4.5e-3],
        duration=5e-3,
    )
    block = SimpleNamespace(gx=None, gy=None, gz=gradient)

    result = flat_gradient_during_rf(block, 2e-3, 3e-3)
    np.testing.assert_allclose(result, [0.0, 0.0, 1200.0], rtol=0, atol=1e-9)


def test_extended_grad_event_with_ramp_during_rf_is_rejected():
    gradient = _grad(
        [0.0, 400.0, 1000.0, 1000.0, 0.0],
        [0.0, 1e-3, 2e-3, 3e-3, 4e-3],
        duration=4e-3,
    )
    block = SimpleNamespace(gx=None, gy=None, gz=gradient)

    with pytest.raises(ValueError, match="constant extended-gradient plateau"):
        flat_gradient_during_rf(block, 1.5e-3, 2.5e-3)


def test_malformed_extended_gradient_is_rejected():
    gradient = _grad(
        [0.0, 1000.0, 0.0],
        [0.0, 1e-3, 0.5e-3],
        duration=1e-3,
    )
    with pytest.raises(ValueError, match="Invalid extended gradient time knots"):
        validate_volume_gradient_event(gradient)


def test_unknown_gradient_event_type_is_rejected():
    gradient = SimpleNamespace(type="unsupported")
    with pytest.raises(ValueError, match="Unsupported Pulseq gradient event type"):
        validate_volume_gradient_event(gradient)


def test_trapezoid_behavior_is_preserved():
    gradient = SimpleNamespace(
        type="trap", channel="z", amplitude=1200.0, delay=0.0,
        rise_time=1e-3, flat_time=3e-3, fall_time=1e-3,
    )
    block = SimpleNamespace(gx=None, gy=None, gz=gradient)

    validate_volume_gradient_event(gradient)
    result = flat_gradient_during_rf(block, 2e-3, 3e-3)
    np.testing.assert_allclose(result, [0.0, 0.0, 1200.0], rtol=0, atol=1e-9)

def test_pulseq_text_rounding_endpoint_mismatch_is_accepted():
    # Observed from the official GRE 3D 1.5.1 round trip:
    # first=1136360, waveform[0]=1136365.94054512.
    gradient = _grad(
        [1136365.94054512, 1136365.94054512, 900000.0, 0.0],
        [0.0, 1e-3, 4e-3, 5e-3],
        duration=5e-3,
        first=1136360.0,
        last=0.0,
    )
    gradient.amplitude = 1136360.0

    validate_volume_gradient_event(gradient)


def test_pulseq_text_endpoint_mismatch_outside_rounding_bound_is_rejected():
    gradient = _grad(
        [1136460.0, 1136460.0, 900000.0, 0.0],
        [0.0, 1e-3, 4e-3, 5e-3],
        duration=5e-3,
        first=1136360.0,
        last=0.0,
    )
    gradient.amplitude = 1136360.0

    with pytest.raises(ValueError, match="Extended gradient first boundary is inconsistent"):
        validate_volume_gradient_event(gradient)

