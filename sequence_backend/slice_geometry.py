"""Offline RF slice-selection audit for fixed single-plane Cartesian GRE.

This is a deliberately narrow diagnostic, not scan admission. All coordinates
are scanner XYZ in metres and gradients are Pulseq Hz/m. A carrier plane is
not a full FOV prescription. No RF, sequence or signal is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .registry import ImportRejected, RASTERS, official_pypulseq, preflight, read_bytes
from .snapshot import require
from .trajectory import PROFILE, ORIENTED_PROFILE, audit_file

# Experimental SOFTWARE comparisons, not device calibration tolerances.
# 10 um corresponds to 1 Hz at 100 kHz/m. The angular bound is on sin(angle).
PLANE_OFFSET_ATOL_M = 10e-6
NORMAL_SIN_ATOL = 1e-4
TIME_ATOL_S = 1e-9
RF_REL_ATOL = 2e-5


def _unit_normal(normal):
    n = np.asarray(normal, dtype=float)
    require(n.shape == (3,) and np.all(np.isfinite(n)), 'Invalid prescribed normal')
    norm = float(np.linalg.norm(n))
    require(norm > 0 and abs(norm - 1.) <= 1e-6, 'Prescribed normal must be a unit vector')
    return n / norm


def encoding_frame(grid):
    """Use the already verified ADC grid, not a patient orientation guess."""
    require(grid['status'] == 'passed_grid_only', 'Physical ADC grid did not pass')
    nx, ny, nz = grid['encoded_matrix']
    require(nx >= 2 and ny >= 2 and nz == 1, 'Expected one complete 2D Cartesian plane')
    if grid.get('profile') == ORIENTED_PROFILE:
        require(grid['rev_values'] == [0], 'Reverse readouts are not enabled')
        frame = np.asarray(grid['logical_to_scanner'], dtype=float)
    else:
        require(grid.get('profile') == PROFILE and grid['positive_x_readouts'] == ny
                and grid['negative_x_readouts'] == 0
                and grid['rev_disagreements_if_logical_read_is_positive_x'] == 0
                and grid['lin_to_scanner_y_sign'] in (-1, 1), 'Unsupported aligned ADC grid')
        sign = float(grid['lin_to_scanner_y_sign'])
        frame = np.diag([1., sign, sign])
    require(frame.shape == (3, 3) and np.all(np.isfinite(frame))
            and np.allclose(frame.T @ frame, np.eye(3), atol=1e-8, rtol=0)
            and np.linalg.det(frame) > 0, 'Invalid ADC encoding frame')
    return frame


def proper_rotation(value):
    a = np.asarray(value)
    require(a.shape == (3, 3) and a.dtype.kind in 'iuf'
            and np.all(np.isfinite(a)), 'Expected finite numeric 3x3 rotation')
    a = a.astype(float)
    require(np.allclose(a.T @ a, np.eye(3), rtol=0, atol=1e-8)
            and abs(float(np.linalg.det(a)) - 1.) <= 1e-8,
            'Expected proper rotation, not reflection, scale or shear')
    return a


def check_declared_encoding_frame(grid, prescribed_frame):
    """Check a declared physical frame against the independently fitted ADC grid."""
    frame = proper_rotation(prescribed_frame)
    fitted = encoding_frame(grid)
    require(np.max(np.linalg.norm(np.cross(fitted.T,frame.T),axis=1)) <= NORMAL_SIN_ATOL
            and np.all(np.sum(fitted*frame,axis=0)>0),
            'Declared rotated frame disagrees with actual ADC encoding')
    return frame


def orthogonal_encoding_frame(grid):
    """Canonical signed axis permutation for the orthogonal preview only.

    Round only the already verified FRAME (not samples) to exact scanner axes.
    Oblique frames, scaling and shearing remain outside this acquisition profile.
    """
    frame = encoding_frame(grid)
    axes = np.rint(frame)
    require(np.array_equal(axes.T @ axes, np.eye(3))
            and np.linalg.det(axes) == 1, 'Only orthogonal scanner-axis planes are enabled')
    # Match the existing RF audit sin(angle) tolerance. This classifies an
    # already validated fit; it does not rotate or snap any physical sample.
    sin_error = float(np.max(np.linalg.norm(np.cross(frame.T, axes.T), axis=1)))
    require(sin_error <= NORMAL_SIN_ATOL
            and np.all(np.sum(frame * axes, axis=0) > 0),
            f'Only orthogonal scanner-axis planes are enabled (fit sin error {sin_error:.9g})')
    return axes


def _significant_digit_quantum(value, digits):
    # Decimal quantum used by printf-style significant-digit formatting.
    value = abs(float(value))
    if not math.isfinite(value) or value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(value))
    return 10.0 ** (exponent - int(digits) + 1)


def _pulseq_grad_endpoint_atol(gradient, endpoint, waveform_sample, fallback_scale):
    # PyPulseqPP 0.0.58 writes arbitrary-gradient amplitude/first/last with
    # C printf %g (six significant digits), and shape samples with %.9g.
    # compress_shape() also quantises normalized samples on a 1e-7 grid.
    # This bounds the independent text/shape representations of one original
    # endpoint; it does not modify either value or accept arbitrary jumps.
    strict_atol = max(1e-8, float(fallback_scale) * 1e-10)
    try:
        amplitude = float(gradient.amplitude)
        endpoint = float(endpoint)
        waveform_sample = float(waveform_sample)
    except (AttributeError, TypeError, ValueError):
        return strict_atol

    if (not math.isfinite(amplitude) or amplitude == 0.0
            or not math.isfinite(endpoint) or not math.isfinite(waveform_sample)):
        return strict_atol

    shape_sample = waveform_sample / amplitude
    if not math.isfinite(shape_sample):
        return strict_atol

    endpoint_quantum = max(
        _significant_digit_quantum(endpoint, 6),
        _significant_digit_quantum(waveform_sample, 6),
    )
    amplitude_quantum = _significant_digit_quantum(amplitude, 6)
    shape_quantum = _significant_digit_quantum(shape_sample, 9)

    # The correction term in the Pulseq shape codec bounds reconstructed
    # normalized samples to half its 1e-7 quantisation step.
    shape_atol = 0.5e-7 + 0.5 * shape_quantum
    waveform_atol = (
        0.5 * amplitude_quantum * (abs(shape_sample) + shape_atol)
        + abs(amplitude) * shape_atol
    )
    endpoint_atol = 0.5 * endpoint_quantum + waveform_atol
    return max(strict_atol, endpoint_atol)


def _extended_gradient_knots(gradient):
    """Return a validated piecewise-linear GradEvent as local-time knots.

    PyPulseq extended trapezoids use vertex times. Arbitrary sampled gradients
    use sample-centre times plus explicit first/last boundary amplitudes. Both
    are represented without resampling or changing the original event.
    """
    waveform = np.asarray(gradient.waveform, dtype=float)
    times = np.asarray(gradient.tt, dtype=float)
    delay = float(gradient.delay)
    duration = float(gradient.shape_dur)
    first = float(gradient.first)
    last = float(gradient.last)
    require(waveform.ndim == times.ndim == 1 and waveform.shape == times.shape
            and waveform.size >= 2, 'Invalid extended gradient waveform')
    require(np.all(np.isfinite(waveform)) and np.all(np.isfinite(times))
            and np.isfinite(delay) and np.isfinite(duration)
            and np.isfinite(first) and np.isfinite(last)
            and delay >= 0 and duration > 0,
            'Non-finite extended gradient metadata')
    require(times[0] >= -TIME_ATOL_S
            and times[-1] <= duration + TIME_ATOL_S
            and np.all(np.diff(times) > 0),
            'Invalid extended gradient time knots')

    scale = max(1.0, float(np.max(np.abs(waveform))), abs(first), abs(last))
    first_atol = _pulseq_grad_endpoint_atol(
        gradient, first, waveform[0], scale
    )
    last_atol = _pulseq_grad_endpoint_atol(
        gradient, last, waveform[-1], scale
    )
    knot_times = times.copy()
    knot_values = waveform.copy()

    if knot_times[0] > TIME_ATOL_S:
        knot_times = np.concatenate(([0.0], knot_times))
        knot_values = np.concatenate(([first], knot_values))
    else:
        require(abs(float(knot_times[0])) <= TIME_ATOL_S
                and abs(float(knot_values[0]) - first) <= first_atol,
                'Extended gradient first boundary is inconsistent')

    if duration - knot_times[-1] > TIME_ATOL_S:
        knot_times = np.concatenate((knot_times, [duration]))
        knot_values = np.concatenate((knot_values, [last]))
    else:
        require(abs(float(knot_times[-1]) - duration) <= TIME_ATOL_S
                and abs(float(knot_values[-1]) - last) <= last_atol,
                'Extended gradient last boundary is inconsistent')

    require(np.all(np.diff(knot_times) > 0)
            and np.all(np.isfinite(knot_values)),
            'Invalid extended gradient boundary knots')
    return delay, duration, knot_times, knot_values


def validate_volume_gradient_event(gradient):
    """Validate supported Pulseq gradient event structure without rewriting it.

    PyPulseqPP's GRE 3D uses both trapezoids and piecewise-linear GradEvents:
    the slab selection plus rephaser is concatenated into one GradEvent, and
    the readout lobe may be an extended trapezoid. Koma receives these exact
    serialized events. RF selection is separately required to lie on a
    constant portion of its gradient by flat_gradient_during_rf().
    """
    kind = getattr(gradient, 'type', None)
    if kind == 'trap':
        values = np.asarray([
            gradient.amplitude, gradient.delay, gradient.rise_time,
            gradient.flat_time, gradient.fall_time,
        ], dtype=float)
        require(np.all(np.isfinite(values)) and np.all(values[1:] >= 0),
                'Invalid trapezoid gradient event')
        require(values[0] == 0 or values[2] > 0 and values[4] > 0,
                'Nonzero trapezoid gradient requires positive ramps')
        return
    require(kind == 'grad', 'Unsupported Pulseq gradient event type')
    _extended_gradient_knots(gradient)


def flat_gradient_during_rf(block, start, end):
    """Get the constant scanner-axis gradient vector over the entire RF support.

    Trapezoids retain the original flat-top check. Extended/arbitrary GradEvents
    are accepted only when their piecewise-linear waveform is constant over
    the complete RF support. No gradient is approximated, resampled or changed.
    """
    require(np.isfinite(start) and np.isfinite(end) and 0 <= start < end,
            'Invalid RF support interval')
    vector = np.zeros(3)
    for i, key in enumerate(('gx', 'gy', 'gz')):
        gradient = getattr(block, key)
        if gradient is None:
            continue
        validate_volume_gradient_event(gradient)
        kind = gradient.type
        if kind == 'trap':
            amplitude = float(gradient.amplitude)
            delay = float(gradient.delay)
            rise = float(gradient.rise_time)
            flat = float(gradient.flat_time)
            fall = float(gradient.fall_time)
            if (amplitude == 0 or end <= delay + TIME_ATOL_S
                    or start >= delay + rise + flat + fall - TIME_ATOL_S):
                continue
            require(start >= delay + rise - TIME_ATOL_S
                    and end <= delay + rise + flat + TIME_ATOL_S,
                    'RF is not entirely on a constant gradient flat top')
            vector[i] = amplitude
            continue

        delay, duration, knot_times, knot_values = _extended_gradient_knots(gradient)
        gradient_end = delay + duration
        if end <= delay + TIME_ATOL_S or start >= gradient_end - TIME_ATOL_S:
            continue
        require(start >= delay - TIME_ATOL_S
                and end <= gradient_end + TIME_ATOL_S,
                'RF support is only partially covered by extended gradient')

        local_start = max(0.0, start - delay)
        local_end = min(duration, end - delay)
        interior = knot_times[
            (knot_times > local_start + TIME_ATOL_S)
            & (knot_times < local_end - TIME_ATOL_S)
        ]
        query = np.concatenate(([local_start], interior, [local_end]))
        values = np.interp(query, knot_times, knot_values)
        scale = max(1.0, float(np.max(np.abs(values))))
        amplitude_atol = max(1e-8, scale * 1e-10)
        require(float(np.max(values) - np.min(values)) <= amplitude_atol,
                'RF is not entirely on a constant extended-gradient plateau')
        plateau = float(np.mean(values))
        if abs(plateau) > amplitude_atol:
            vector[i] = plateau

    require(np.linalg.norm(vector) > 0, 'No slice-select gradient during RF')
    return vector


def rf_envelope(rf):
    """Real symmetric envelope up to a common phase; rectangular or raster-centred RF.

    Small-tip spectral diagnostic only. Phase-modulated, asymmetric or
    nonuniform pulses need a different validated model. RF spoiling through
    the event phase_offset is independent of the envelope.
    """
    require(rf.use == 'excitation' and rf.freq_ppm == rf.phase_ppm == 0,
            'Only explicit excitation without ppm offsets is supported')
    duration = float(rf.shape_dur)
    t = np.asarray(rf.t, dtype=float)
    s = np.asarray(rf.signal, dtype=complex)
    require(t.ndim == 1 and t.shape == s.shape and 2 <= len(t) <= 65536
            and np.all(np.isfinite(t)) and np.all(np.isfinite(s))
            and np.isfinite(duration) and duration > 0, 'Invalid RF envelope')
    peak = float(np.max(np.abs(s)))
    require(peak > 0, 'Empty RF envelope')
    # Use the coherent sum to remove global RF phase. Reject near cancellation.
    total = np.sum(s)
    require(abs(total) > 1e-8 * np.sum(np.abs(s)), 'RF envelope has no stable central response')
    rotated = s * np.conj(total / abs(total))
    require(np.max(np.abs(rotated.imag)) <= RF_REL_ATOL * peak,
            'Intrinsic RF phase modulation is outside this profile')
    envelope = rotated.real
    require(np.max(np.abs(envelope - envelope[::-1])) <= RF_REL_ATOL * peak,
            'Asymmetric RF envelope is outside this profile')
    require(np.isfinite(rf.center) and abs(float(rf.center)-duration/2) <= TIME_ATOL_S,
            'RF center is not at the symmetric envelope midpoint')
    if (len(t) == 2 and np.allclose(t, [0., duration], atol=TIME_ATOL_S, rtol=0)
            and abs(envelope[0]-envelope[1]) <= RF_REL_ATOL * peak):
        return np.array([np.mean(envelope)]), duration
    dt = duration / len(t)
    require(np.allclose(t, (np.arange(len(t))+.5)*dt, atol=TIME_ATOL_S, rtol=0),
            'Only uniform midpoint-sampled or rectangular RF is supported')
    return envelope, dt


def small_tip_half_power_bandwidth_hz(envelope, dt):
    """First symmetric half-power crossing of the zero-order-held RF spectrum.

    Relative to the carrier response, NOT an arbitrary finite-flip Bloch FWHM.
    Zero padding improves frequency sampling; sinc corrects the sample hold.
    """
    x = np.asarray(envelope, dtype=float)
    require(x.ndim == 1 and len(x) > 0 and np.all(np.isfinite(x))
            and np.isfinite(dt) and dt > 0 and abs(np.sum(x)) > 0, 'Invalid RF spectral input')
    nfft = 1 << (max(2048, 32*len(x))-1).bit_length()
    freq = np.fft.rfftfreq(nfft, dt)
    power = (np.abs(np.fft.rfft(x, nfft))/abs(np.sum(x)) * np.sinc(freq*dt))**2
    crossings = np.flatnonzero(power <= .5)
    require(len(crossings) > 0 and crossings[0] > 0, 'No resolved RF half-power crossing')
    i = int(crossings[0])
    # Refine the FFT bracket against the actual discrete-time Fourier sum.
    # This avoids making the acceptance tolerance depend on FFT bin width.
    lo, hi = float(freq[i-1]), float(freq[i])
    sample_t = (np.arange(len(x))+.5)*dt
    dc = abs(np.sum(x))
    for _ in range(32):
        mid = (lo+hi)/2
        response = abs(np.dot(x, np.exp(-2j*np.pi*mid*sample_t)))/dc
        if (response*np.sinc(mid*dt))**2 > .5:
            lo = mid
        else:
            hi = mid
    return lo+hi


def audit_rf_blocks(seq, grid, normal, offset_m):
    """Check every excitation/ADC pair against an independent plane prescription."""
    frame = encoding_frame(grid)
    return _audit_rf_pairs(seq, grid, normal, offset_m, frame, grid['encoded_matrix'][1])


def _audit_rf_pairs(seq, grid, normal, offset_m, frame, expected_readouts):
    """Shared RF geometry core; the caller must independently verify its grid."""
    normal = _unit_normal(normal)
    require(np.isfinite(offset_m), 'Invalid prescribed plane offset')
    require(np.linalg.norm(np.cross(frame[:, 2], normal)) <= NORMAL_SIN_ATOL,
            'ADC encoding plane disagrees with prescribed normal')
    labels = seq.evaluate_labels(evolution='adc')
    require(np.all(np.asarray(labels.get('IMA', [0])) == 0), 'Calibration readouts not supported')
    rows = []
    pending = None
    first = None
    for block_id in seq.block_events:
        block = seq.get_block(block_id)
        if block.rf is not None:
            require(pending is None and block.adc is None, 'Expected one RF excitation before each ADC')
            rf = block.rf
            envelope, dt = rf_envelope(rf)
            start = float(rf.delay)
            end = start + float(rf.shape_dur)
            require(np.isfinite(start) and start >= 0, 'Invalid RF delay')
            g = flat_gradient_during_rf(block, start, end)
            gnorm = float(np.linalg.norm(g))
            sin_angle = float(np.linalg.norm(np.cross(g/gnorm, normal)))
            require(sin_angle <= NORMAL_SIN_ATOL, 'RF slice gradient is not normal to the prescribed/ADC plane')
            freq = float(rf.freq_offset)
            require(np.isfinite(freq) and np.isfinite(rf.phase_offset), 'Invalid RF offset')
            # Nominal carrier plane at zero off-resonance. The signed gradient
            # projection handles either slice-gradient polarity without guessing.
            centre = freq / float(np.dot(g, normal))
            require(abs(centre-offset_m) <= PLANE_OFFSET_ATOL_M,
                    f'RF carrier plane offset disagrees with prescription in block {block_id}')
            if first is None:
                bandwidth = small_tip_half_power_bandwidth_hz(envelope, dt)
                first = (envelope.copy(), dt, g.copy(), bandwidth)
            else:
                ref, ref_dt, ref_g, bandwidth = first
                require(ref.shape == envelope.shape and abs(ref_dt-dt) <= TIME_ATOL_S
                        and np.allclose(envelope, ref, atol=RF_REL_ATOL*np.max(np.abs(ref)), rtol=0)
                        and np.allclose(g, ref_g, atol=1e-6*np.linalg.norm(ref_g), rtol=0),
                        'Excitation envelope or slice gradient changed between readouts')
            pending = dict(rf_block_id=int(block_id), gradient_hz_m=g.tolist(),
                           gradient_normal_sin_error=sin_angle, rf_frequency_hz=freq,
                           rf_phase_offset_rad=float(rf.phase_offset), carrier_plane_offset_m=centre,
                           small_tip_half_power_bandwidth_hz=bandwidth,
                           small_tip_half_power_width_m=bandwidth/gnorm,
                           nominal_on_resonance_flip_rad=float(2*np.pi*abs(np.sum(envelope))*dt))
        if block.adc is not None:
            require(pending is not None, 'ADC without corresponding excitation')
            pending['adc_block_id'] = int(block_id)
            rows.append(pending)
            pending = None
    require(pending is None and len(rows) == expected_readouts, 'Incomplete RF/ADC pairing')
    return dict(schema_version=1, status='passed_offline_rf_geometry',
                prescribed_normal=normal.tolist(), prescribed_plane_offset_m=float(offset_m),
                logical_to_scanner=frame.tolist(), adc_normal_dot_prescribed=float(frame[:,2]@normal),
                max_carrier_offset_error_m=max(abs(r['carrier_plane_offset_m']-offset_m) for r in rows),
                max_gradient_normal_sin_error=max(r['gradient_normal_sin_error'] for r in rows),
                small_tip_half_power_width_m=rows[0]['small_tip_half_power_width_m'],
                declared_encoded_extent_normal_m=float(grid['encoded_fov_m'][2]),
                offset_tolerance_m=PLANE_OFFSET_ATOL_M, normal_sin_tolerance=NORMAL_SIN_ATOL,
                excitations=rows, thickness_scope='small_tip_spectral_prediction_not_bloch_or_nominal_thickness',
                geometry_scope='carrier_plane_in_scanner_coordinates_at_zero_off_resonance_only',
                in_plane_position='not_checked', bloch_slice_profile='not_checked', hardware='not_checked')


def audit_slice_file(source, normal, offset_m):
    """Audit the exact fixed execution bytes read-only, with static metadata required."""
    data = read_bytes(source)
    digest = hashlib.sha256(data).hexdigest()
    version, rasters = preflight(data)
    require(version == (1, 5, 0), 'Slice audit requires fixed Pulseq 1.5.0')
    pp = official_pypulseq()
    with tempfile.TemporaryDirectory(prefix='mri4all-slice-audit-') as tmp:
        path = Path(tmp)/'execution.seq'
        path.write_bytes(data)
        grid = audit_file(path)
        require(grid['source_sha256'] == digest, 'ADC audit execution hash mismatch')
        opts = pp.Opts(**{RASTERS[k]: v for k,v in rasters.items()},
                       rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
        seq = pp.Sequence(opts, use_block_cache=False)
        seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
        result = audit_rf_blocks(seq, grid, normal, offset_m)
    require(hashlib.sha256(read_bytes(source)).hexdigest() == digest, 'Execution changed during slice audit')
    result['execution_sha256'] = digest
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('execution', type=Path)
    parser.add_argument('--normal', nargs=3, type=float, required=True, metavar=('X','Y','Z'),
                        help='Independent prescribed signed unit normal in scanner XYZ')
    parser.add_argument('--offset-mm', type=float, required=True,
                        help='Signed plane distance along that normal, in mm')
    args = parser.parse_args(argv)
    try:
        report = audit_slice_file(args.execution, args.normal, args.offset_mm*1e-3)
    except (ImportRejected, OSError, ValueError, AssertionError) as exc:
        parser.exit(1, f'SLICE AUDIT REJECTED: {exc}\n')
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
