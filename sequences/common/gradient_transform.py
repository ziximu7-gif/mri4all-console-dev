from copy import copy

import numpy as np

from pypulseq.add_gradients import (
    add_gradients,
)


_GRADIENT_AXES = (
    "x",
    "y",
    "z",
)

_GRADIENT_AXIS_INDEX = {
    "x": 0,
    "y": 1,
    "z": 2,
}


def scale_gradient_event(
    gradient,
    scale,
):
    """
    Scale a gradient event without relying on
    newer PyPulseq scale_grad().
    """

    scaled = copy(gradient)

    if gradient.type == "trap":
        scaled.amplitude = (
            gradient.amplitude
            * scale
        )

        scaled.area = (
            gradient.area
            * scale
        )

        scaled.flat_area = (
            gradient.flat_area
            * scale
        )

        scaled.first = (
            gradient.first
            * scale
        )

        scaled.last = (
            gradient.last
            * scale
        )

    elif gradient.type == "grad":
        scaled.waveform = (
            np.asarray(
                gradient.waveform,
                dtype=float,
            )
            * scale
        )

        scaled.first = (
            gradient.first
            * scale
        )

        scaled.last = (
            gradient.last
            * scale
        )

    else:
        raise ValueError(
            "Unsupported gradient type: "
            + str(gradient.type)
        )

    return scaled


def _rotate_trapezoid_specs(gradients, matrix):
    """Exact scalar trapezoid sums on each output axis, or fail closed.

    Return (axis, amplitude, delay, rise, flat, fall) specs. Different
    nonzero timing groups on one output axis need an arbitrary waveform;
    they are intentionally outside the current imported-GRE profile.
    """
    r = np.asarray(matrix, dtype=float)
    if (r.shape != (3, 3) or not np.all(np.isfinite(r))
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0)
            or abs(np.linalg.det(r)-1.) > 1e-8):
        raise ValueError('Expected proper rotation, not reflection, scale or shear')
    groups = {}
    used = set()
    for g in gradients:
        if g is None:
            continue
        if g.type != 'trap' or g.channel not in _GRADIENT_AXIS_INDEX:
            raise ValueError('Exact-trapezoid rotation requires trapezoids')
        axis = _GRADIENT_AXIS_INDEX[g.channel]
        if axis in used:
            raise ValueError('Multiple source gradients on one physical axis')
        used.add(axis)
        amp = float(g.amplitude)
        timing = tuple(float(getattr(g, k)) for k in ('delay','rise_time','flat_time','fall_time'))
        if not np.all(np.isfinite((amp, *timing))) or min(timing) < 0:
            raise ValueError('Nonfinite gradient or negative timing')
        if amp == 0:
            continue
        if min(timing[1],timing[3]) <= 0:
            raise ValueError('Nonzero trapezoid requires positive ramp times')
        groups.setdefault(timing, np.zeros(3))[axis] = amp
    rotated = [(timing, r @ amps) for timing, amps in groups.items()]
    result = []
    for axis, channel in enumerate(_GRADIENT_AXES):
        # Only discard roundoff-level cancellation; no raster resampling.
        terms = [(timing, float(amps[axis])) for timing, amps in rotated
                 if abs(amps[axis]) > 1e-9]
        if len(terms) > 1:
            raise ValueError('Rotation needs arbitrary gradient: incompatible trapezoid timing on '+channel)
        if terms:
            timing, amplitude = terms[0]
            result.append((channel, amplitude, *timing))
    return result


def _transform_exact_trapezoids(gradients, matrix, system):
    # Use the pinned official constructor rather than the old scale helper:
    # get_block() trapezoids in PyPulseq 1.5 need not have first/last attributes.
    from pypulseq import make_trapezoid
    out = []
    for channel, amp, delay, rise, flat, fall in _rotate_trapezoid_specs(gradients, matrix):
        if (abs(amp) > system.max_grad or max(abs(amp)/rise, abs(amp)/fall) > system.max_slew):
            raise ValueError('Rotated trapezoid exceeds software system gradient/slew limits')
        g = make_trapezoid(channel=channel, amplitude=amp, delay=delay,
            rise_time=rise, flat_time=flat, fall_time=fall, system=system)
        if not np.allclose((g.delay,g.rise_time,g.flat_time,g.fall_time),
                           (delay,rise,flat,fall), atol=1e-12, rtol=0):
            raise ValueError('Rotated trapezoid changed timing')
        out.append(g)
    return out


def transform_gradient_events(
    gradients,
    logical_to_scanner,
    system,
    *,
    preserve_trapezoids=False,
):
    """
    Transform logical X/Y/Z gradient events
    into physical scanner X/Y/Z gradients.

    G_scanner = M @ G_logical
    """

    if preserve_trapezoids:
        return _transform_exact_trapezoids(gradients, logical_to_scanner, system)

    contributions = {
        "x": [],
        "y": [],
        "z": [],
    }

    for gradient in gradients:
        if gradient is None:
            continue

        if gradient.type not in (
            "trap",
            "grad",
        ):
            raise ValueError(
                "Only gradient events can "
                "be transformed."
            )

        logical_axis_index = (
            _GRADIENT_AXIS_INDEX[
                gradient.channel
            ]
        )

        for (
            scanner_axis_index,
            scanner_axis,
        ) in enumerate(
            _GRADIENT_AXES
        ):
            coefficient = float(
                logical_to_scanner[
                    scanner_axis_index,
                    logical_axis_index,
                ]
            )

            if abs(coefficient) < 1e-12:
                continue

            transformed = (
                scale_gradient_event(
                    gradient=gradient,
                    scale=coefficient,
                )
            )

            transformed.channel = (
                scanner_axis
            )

            contributions[
                scanner_axis
            ].append(
                transformed
            )

    scanner_gradients = []

    for scanner_axis in (
        _GRADIENT_AXES
    ):
        axis_gradients = (
            contributions[
                scanner_axis
            ]
        )

        if not axis_gradients:
            continue

        if len(axis_gradients) == 1:
            scanner_gradients.append(
                axis_gradients[0]
            )

        else:
            scanner_gradients.append(
                add_gradients(
                    grads=axis_gradients,
                    system=system,
                )
            )

    return scanner_gradients


def add_gradient_block(
    seq,
    gradients,
    logical_to_scanner,
    system,
    extra_events=None,
):
    """
    Add a gradient block.

    If logical_to_scanner is provided,
    logical gradients are first transformed
    into scanner physical X/Y/Z.
    """

    if logical_to_scanner is None:
        output_gradients = [
            gradient
            for gradient in gradients
            if gradient is not None
        ]

    else:
        output_gradients = (
            transform_gradient_events(
                gradients=gradients,
                logical_to_scanner=(
                    logical_to_scanner
                ),
                system=system,
            )
        )

    events = list(
        output_gradients
    )

    if extra_events is not None:
        events.extend(
            extra_events
        )

    seq.add_block(
        *events
    )

def logical_gradient_safety_scale(
    logical_to_scanner,
    safety_margin=0.95,
):
    """
    Return a conservative logical gradient limit scale
    for an oblique logical-to-scanner transform.

    If several logical gradients are active at the same
    time:

        G_scanner = M @ G_logical

    then the worst physical-axis amplification is bounded
    by the largest absolute row sum of M.
    """

    if logical_to_scanner is None:
        return 1.0, 1.0

    matrix = np.asarray(
        logical_to_scanner,
        dtype=float,
    )

    if matrix.shape != (3, 3):
        raise ValueError(
            "logical_to_scanner must be 3x3."
        )

    if not np.all(
        np.isfinite(matrix)
    ):
        raise ValueError(
            "logical_to_scanner must be finite."
        )

    mixing_bound = float(
        np.max(
            np.sum(
                np.abs(matrix),
                axis=1,
            )
        )
    )

    if mixing_bound <= 1.0 + 1e-9:
        return mixing_bound, 1.0

    limit_scale = (
        float(safety_margin)
        / mixing_bound
    )

    return (
        mixing_bound,
        limit_scale,
    )