"""Offline native-axis, fixed-matrix selective-2D Pulseq geometry scaling.

No new ScanTask admission. The narrow serialized-template adapter edits only
standard Pulseq 1.5.0 trap amplitudes/references and recognized FOV definitions;
existing readers, materializer and validators remain authoritative. Returned
bytes are a preview, not a queue snapshot or a hardware authorization.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import re
import tempfile

import numpy as np

# Comparison of separately serialized trapezoids, not a new grid/RF admission
# tolerance. The existing physical validators run unchanged on the candidate.
AMPLITUDE_RTOL = 5e-6  # six-significant-digit Pulseq writer roundoff
TRAP_AMPLITUDE_FORMAT = '.6g'  # same precision as PyPulseq [TRAP] {:12g}
FOV_DEFINITION_FORMAT = '.9g'  # PyPulseq numeric [DEFINITIONS] precision
FOV_ATOL_M = 1e-12  # existing physical metadata comparison, not a new tolerance
KSPACE_REL_BOUND = 1e-5
TIME_ATOL_S = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(value, length, name):
    a = np.asarray(value)
    require(a.shape == (length,) and a.dtype.kind in 'iuf'
            and np.all(np.isfinite(a)) and np.all(a > 0), 'Invalid ' + name)
    return a.astype(float)


@dataclass(frozen=True)
class InplaneScale:
    source_recon_fov_m: tuple
    source_encoded_fov_m: tuple
    target_recon_fov_m: tuple
    target_encoded_fov_m: tuple
    logical_scale: tuple
    scanner_scale: tuple
    frame: tuple
    source_rf_width_m: float | None = None
    target_rf_width_m: float | None = None


def _width(value, name):
    a = np.asarray(value)
    require(a.shape == () and a.dtype.kind in 'iuf'
            and np.isfinite(a) and float(a) > 0, 'Invalid ' + name)
    return float(a)


def prescribe_scale(metadata, frame, target_read_phase_m, *,
                     source_rf_width_m=None, target_rf_width_m=None):
    """Fixed matrix/dwell, exact signed orthogonal source encoding frame.

    Frame columns = read, phase, slice. Scale each complete gradient waveform,
    not just its ADC plateau. Preserve encoded/recon oversampling ratios.
    An explicit RF spectral-width pair additionally scales the whole native
    slice axis, including excitation, rephaser and spoiler. It does NOT set
    either reconstruction or encoded FOV's third component.
    """
    rfov = _vector(metadata['recon_fov_m'], 3, 'source reconstruction FOV')
    efov = _vector(metadata['encoded_fov_m'], 3, 'source encoded FOV')
    for key in ('recon_matrix', 'encoded_matrix'):
        m = np.asarray(metadata[key])
        require(m.shape == (3,) and m.dtype.kind in 'iuf' and np.all(np.isfinite(m))
                and np.array_equal(m, np.rint(m)) and np.all(m[:2] >= 2)
                and m[2] == 1, 'Expected one selective 2D matrix: ' + key)
    target = _vector(target_read_phase_m, 2, 'target read/phase FOV')
    r = np.asarray(frame)
    require(r.shape == (3, 3) and r.dtype.kind in 'iuf' and np.all(np.isfinite(r))
            and np.array_equal(r, np.rint(r)) and np.array_equal(r.T @ r, np.eye(3))
            and np.linalg.det(r) == 1, 'Expected exact proper signed scanner-axis frame')
    new_r = rfov.copy(); new_r[:2] = target
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        size_ratio = new_r / rfov
        new_e = efov * size_ratio
        logical = 1.0 / size_ratio
        scanner = np.abs(r) @ logical
    require((source_rf_width_m is None) == (target_rf_width_m is None),
            'Both source and target RF spectral widths are required')
    if target_rf_width_m is not None:
        source_rf_width_m = _width(source_rf_width_m, 'source RF spectral width')
        target_rf_width_m = _width(target_rf_width_m, 'target RF spectral width')
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            logical[2] = np.divide(source_rf_width_m, target_rf_width_m)
            scanner = np.abs(r) @ logical
    require(np.all(np.isfinite(np.r_[new_e, logical, scanner]))
            and np.all(np.r_[new_e, logical, scanner] > 0), 'Unrepresentable FOV or RF width scale')
    require(new_e[2] == efov[2] and new_r[2] == rfov[2], 'Third encoding dimension must not change')
    return InplaneScale(tuple(rfov), tuple(efov), tuple(new_r), tuple(new_e),
                        tuple(logical), tuple(scanner), tuple(tuple(float(x) for x in row) for row in r),
                        source_rf_width_m, target_rf_width_m)


_SECTION = re.compile(r'^\s*\[([A-Za-z0-9_]+)\]\s*(?:#.*)?$')
_ID = re.compile(r'^[0-9]+$')
_MAX_ID = 2**31 - 1


def _integer(token):
    require(_ID.fullmatch(token) is not None, 'Expected nonnegative integer Pulseq field')
    value = int(token)
    require(value <= _MAX_ID, 'Pulseq integer field exceeds supported range')
    return value


def _rows(lines, bounds):
    for i in range(bounds[0] + 1, bounds[1]):
        code = lines[i].split('#', 1)[0].strip()
        if code:
            yield i, code.split()


def _replace_row(line, fields):
    # Preserve the inline comment, if any. Whitespace has no event semantics.
    comment = line.partition('#')
    return ' '.join(fields) + (' #' + comment[2].rstrip('\r\n') if comment[1] else '') + '\n'


def _serialized_fov_component(value):
    """Use a writer-stable definition before signing the derived template.

    Float products can have extra binary digits (e.g. 0.064 * 1.125).
    The rigid slice compiler compares parsed non-name definitions exactly
    after serialization. Canonicalize only the requested in-plane FOV and
    reject a prescription not representable within the EXISTING physical
    FOV bound. Never change the target plan, gradient prescription, third
    extent or other sequence definitions to make that check pass.
    """
    value = float(value)
    require(math.isfinite(value) and value > 0, 'Invalid FOV definition component')
    token = format(value, FOV_DEFINITION_FORMAT)
    represented = float(token)
    require(math.isfinite(represented) and represented > 0
            and abs(represented - value) <= FOV_ATOL_M,
            'FOV definition exceeds existing serialization error bound')
    return token


def _fov_fields(fields, spec):
    key = fields[0].lower()
    require(len(fields) == 4, 'Expected three components for ' + fields[0])
    try:
        old = _vector([float(x) for x in fields[1:]], 3, fields[0])
    except (ValueError, OverflowError) as exc:
        raise ValueError('Invalid FOV definition: ' + fields[0]) from exc
    pairs = []
    if key in ('fov', 'reconfov'):
        pairs.append((spec.source_recon_fov_m, spec.target_recon_fov_m))
    if key in ('fov', 'encodedfov'):
        pairs.append((spec.source_encoded_fov_m, spec.target_encoded_fov_m))
    matches = [np.asarray(new)[:2] for before, new in pairs
               if np.allclose(old[:2], np.asarray(before)[:2], rtol=0, atol=1e-12)]
    require(bool(matches) and all(np.allclose(x, matches[0], rtol=0, atol=1e-12)
                                 for x in matches), 'Unrecognized or ambiguous FOV definition: ' + fields[0])
    return [fields[0], *(_serialized_fov_component(x) for x in matches[0]), fields[3]]


def _scaled_trap_amplitude(old, factor):
    """Canonicalize a changed amplitude BEFORE materialization and signing.

    PyPulseq's trap writer uses general format with six significant digits.
    Materializer check_events compares the decoded template and its execution
    at 1e-12, so writing an ideal 17-digit scaled value into the template
    would make serialization itself change that event. Restrict only changed
    trap amplitudes to the writer's existing representation. The independent
    scaling and trajectory audits still compare against the ideal prescription.
    """
    new = old * factor
    require(math.isfinite(new) and (old == 0 or new != 0), 'Unrepresentable scaled amplitude')
    token = format(new, TRAP_AMPLITUDE_FORMAT)
    serialized = float(token)
    require(math.isfinite(serialized) and (old == 0 or serialized != 0),
            'Unrepresentable serialized scaled amplitude')
    require(abs(serialized - new) <= AMPLITUDE_RTOL * abs(new),
            'Scaled amplitude exceeds existing serialization error bound')
    return token


def scale_template_bytes(raw, spec):
    """Narrow exact-trap serialized-template transform, NOT an admission parser.

    Source must be separately admitted by existing readers. Preserve RF, ADC,
    shapes, label/soft-delay extensions and all their block references. Split a
    shared gradient ID if different scanner-axis scales require it. Replace the
    obsolete source signature with a fresh Pulseq MD5 checksum of the derived
    bytes, required by the existing PyPulseqPP verify=True template reader.
    Unscaled gradients retain their original amplitude and times exactly.
    If the RF-width pair is supplied, all normal-axis traps scale with it;
    native-centred RF admission and physical checks belong to the compiler.
    """
    require(isinstance(raw, bytes) and isinstance(spec, InplaneScale), 'Expected template bytes and scale')
    # Sign the exact bytes that will be written, using canonical LF so a text
    # reader's universal-newline handling cannot change the checksum.
    lines = raw.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n').splitlines(keepends=True)
    headers = []
    for i, line in enumerate(lines):
        m = _SECTION.fullmatch(line.rstrip('\r\n'))
        if m:
            headers.append((m.group(1).upper(), i))
    names = [name for name, _ in headers]
    require(len(set(names)) == len(names), 'Duplicate Pulseq section')
    sections = {name: (i, headers[j+1][1] if j+1 < len(headers) else len(lines))
                for j, (name, i) in enumerate(headers)}
    require({'VERSION', 'DEFINITIONS', 'BLOCKS', 'TRAP'} <= sections.keys(), 'Missing required Pulseq sections')
    version = list(_rows(lines, sections['VERSION']))
    require(len(version) == 3 and all(len(f) == 2 for _, f in version)
            and {f[0]: f[1] for _, f in version} == {'major': '1', 'minor': '5', 'revision': '0'},
            'Only serialized Pulseq 1.5.0 is supported by this adapter')
    if 'GRADIENTS' in sections:
        require(not list(_rows(lines, sections['GRADIENTS'])), 'Arbitrary or extended gradients not supported')
    if 'SIGNATURE' in sections:
        require(names[-1] == 'SIGNATURE', 'Unexpected nonterminal Pulseq signature')
    edits = {}
    fovs = set()
    for i, fields in _rows(lines, sections['DEFINITIONS']):
        key = fields[0].lower()
        if key in ('fov', 'reconfov', 'encodedfov'):
            require(key not in fovs, 'Duplicate FOV definition')
            edits[i] = _replace_row(lines[i], _fov_fields(fields, spec))
            fovs.add(key)
    require(bool(fovs), 'No supported FOV definition to update')
    traps = {}
    for i, fields in _rows(lines, sections['TRAP']):
        require(len(fields) == 6, 'Unsupported trap row layout')
        gid = _integer(fields[0]); amplitude = float(fields[1])
        times = [_integer(x) for x in fields[2:]]
        require(gid > 0 and gid not in traps and math.isfinite(amplitude)
                and times[0] > 0 and times[2] > 0, 'Invalid exact trapezoid')
        traps[gid] = (i, fields)
    require(bool(traps), 'No exact trapezoids')
    blocks = []
    seen = set()
    used = {gid: set() for gid in traps}
    for i, fields in _rows(lines, sections['BLOCKS']):
        require(len(fields) == 8, 'Unsupported Pulseq 1.5 block row layout')
        numbers = [_integer(x) for x in fields]
        require(numbers[0] > 0 and numbers[0] not in seen, 'Invalid block ID')
        seen.add(numbers[0])
        for axis, gid in enumerate(numbers[3:6]):
            if gid:
                require(gid in traps, 'Non-trap gradient ID in block')
                used[gid].add(spec.scanner_scale[axis])
        blocks.append((i, fields, numbers))
    require(bool(blocks) and any(used.values()), 'No gradient blocks')
    mapping = {}; added = []; next_id = max(traps) + 1
    for gid, scales in used.items():
        i, original = traps[gid]
        # Prefer retaining the original ID and exact row on any unscaled axis.
        for n, scale in enumerate(sorted(scales, key=lambda x: (x != 1.0, x))):
            fields = original.copy()
            if n:
                require(next_id <= _MAX_ID, 'No spare gradient ID')
                fields[0] = str(next_id); next_id += 1
            if scale != 1.0:
                fields[1] = _scaled_trap_amplitude(float(original[1]), scale)
            mapping[gid, scale] = fields[0]
            if n:
                added.append(' '.join(fields) + '\n')
            elif scale != 1.0:
                edits[i] = _replace_row(lines[i], fields)
    for i, fields, numbers in blocks:
        updated = fields.copy()
        for axis, gid in enumerate(numbers[3:6]):
            if gid:
                updated[3 + axis] = mapping[gid, spec.scanner_scale[axis]]
        if updated != fields:
            edits[i] = _replace_row(lines[i], updated)
    end = sections.get('SIGNATURE', (len(lines), len(lines)))[0]
    trap_end = sections['TRAP'][1]
    result = []
    for i in range(end + 1):
        if i == trap_end and added:
            if result and not result[-1].endswith('\n'):
                result.append('\n')
            result.extend(added); result.append('\n')
        if i < end:
            result.append(edits.get(i, lines[i]))
    # Pulseq specification section 2.4: hash the exported file BEFORE adding
    # the extra newline and terminal [SIGNATURE] section. Preserve event text;
    # canonicalize only trailing newlines, then append exactly one separator.
    body = ''.join(result).encode('utf-8').rstrip(b'\n') + b'\n'
    digest = hashlib.md5(body, usedforsecurity=False).hexdigest().encode('ascii')
    return body + b'\n[SIGNATURE]\nType md5\nHash ' + digest + b'\n'


@dataclass(frozen=True)
class GradientLimits:
    """Explicit offline vector-norm limits, in Pulseq Hz/m and Hz/m/s.

    Not T510 specifications. No defaults, and no authority to run hardware.
    """
    max_grad_hz_per_m: float
    max_slew_hz_per_m_per_s: float

    def __post_init__(self):
        for value in (self.max_grad_hz_per_m, self.max_slew_hz_per_m_per_s):
            require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                    'Explicit positive finite gradient and slew limits required')


def _trap_values(grad, duration):
    if grad is None:
        return None
    require(grad.type == 'trap', 'Only exact trapezoids may be scaled')
    amp, delay, rise, flat, fall = (float(getattr(grad, name)) for name in
                                   ('amplitude', 'delay', 'rise_time', 'flat_time', 'fall_time'))
    require(np.all(np.isfinite([amp, delay, rise, flat, fall])) and delay >= 0
            and rise > 0 and flat >= 0 and fall > 0
            and delay + rise + flat + fall <= duration + TIME_ATOL_S, 'Invalid trap timing')
    return amp, delay, rise, flat, fall


def gradient_peaks(sequence):
    """Exact piecewise-linear vector gradient/slew peaks at trap knots.

    On each interval the gradient norm is convex and slew is constant. Include
    every axis' knots, so simultaneous gradients are not underestimated.
    """
    peak_g = peak_s = 0.0
    for block_id in sequence.block_events:
        b = sequence.get_block(block_id); duration = float(b.block_duration)
        require(math.isfinite(duration) and duration >= 0, 'Invalid block duration')
        traps = [_trap_values(getattr(b, axis), duration) for axis in ('gx', 'gy', 'gz')]
        times = {0.0, duration}
        for item in traps:
            if item is not None:
                _, d, rise, flat, fall = item
                times.update((d, d+rise, d+rise+flat, d+rise+flat+fall))
        t = np.array(sorted(times)); g = np.zeros((len(t), 3)); slew = np.zeros((max(0, len(t)-1), 3))
        for axis, item in enumerate(traps):
            if item is None:
                continue
            a, d, rise, flat, fall = item
            end_rise = d+rise; end_flat = end_rise+flat; end_fall = end_flat+fall
            g[:, axis] = a * np.minimum(np.clip((t-d)/rise, 0, 1), np.clip((end_fall-t)/fall, 0, 1))
            slew[(t[:-1] >= d) & (t[1:] <= end_rise), axis] = a/rise
            slew[(t[:-1] >= end_flat) & (t[1:] <= end_fall), axis] = -a/fall
        peak_g = max(peak_g, float(np.max(np.linalg.norm(g, axis=1))))
        if len(slew):
            peak_s = max(peak_s, float(np.max(np.linalg.norm(slew, axis=1))))
    require(math.isfinite(peak_g) and math.isfinite(peak_s), 'Nonfinite gradient or slew')
    return peak_g, peak_s


def check_gradient_limits(sequence, limits):
    require(isinstance(limits, GradientLimits), 'Explicit offline GradientLimits required')
    g, s = gradient_peaks(sequence)
    require(g <= limits.max_grad_hz_per_m, 'Offline gradient amplitude limit exceeded')
    require(s <= limits.max_slew_hz_per_m_per_s, 'Offline gradient slew limit exceeded')
    return {'max_grad_hz_per_m': g, 'max_slew_hz_per_m_per_s': s}


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, '__dict__') or hasattr(b, '__dict__'):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return bool(a == b)


def verify_scaled_blocks(original, candidate, spec):
    """Independent block/event check after the existing native materializer.

    Exact same RF, ADC, labels, trigger, block duration and all other non-gradient
    event fields. Trap timing unchanged; amplitude/area scaled on each axis.
    No reliance on gradient IDs (the native writer may deduplicate events).
    """
    require(list(original.block_events) == list(candidate.block_events), 'Block order or count changed')
    axes = ('gx', 'gy', 'gz'); scaled_fields = {'amplitude', 'area', 'flat_area'}
    for bid in original.block_events:
        a, b = original.get_block(bid), candidate.get_block(bid)
        require(_same({k:v for k,v in vars(a).items() if k not in axes},
                      {k:v for k,v in vars(b).items() if k not in axes}),
                f'Non-gradient event or timing changed in block {bid}')
        for axis, factor in zip(axes, spec.scanner_scale):
            ga, gb = getattr(a, axis), getattr(b, axis)
            require((ga is None) == (gb is None), f'Gradient support changed: {bid}/{axis}')
            if ga is None:
                continue
            _trap_values(ga, float(a.block_duration)); _trap_values(gb, float(b.block_duration))
            require(_same({k:v for k,v in vars(ga).items() if k not in scaled_fields},
                          {k:v for k,v in vars(gb).items() if k not in scaled_fields}),
                    f'Gradient shape/timing changed: {bid}/{axis}')
            for key in scaled_fields:
                require(hasattr(ga, key) == hasattr(gb, key), 'Gradient field mismatch: '+key)
                if hasattr(ga, key):
                    expected = float(getattr(ga, key))*factor; actual = float(getattr(gb, key))
                    # No tolerance for unscaled gradients or zero-valued fields.
                    tolerance = 0.0 if factor == 1.0 else AMPLITUDE_RTOL * abs(expected)
                    require(math.isfinite(actual) and math.isfinite(expected)
                            and abs(actual-expected) <= tolerance, f'Gradient scaling mismatch: {bid}/{axis}/{key}')


def verify_scaled_kspace(original, candidate, spec):
    """Use actual native k-space ADC samples and times, not declared FOV."""
    a, _, exc_a, ref_a, ta = original.calculate_kspace()
    b, _, exc_b, ref_b, tb = candidate.calculate_kspace()
    a = np.asarray(a); b = np.asarray(b)
    require(a.ndim == 2 and a.shape[0] == 3 and a.shape == b.shape and a.shape[1] > 0
            and np.all(np.isfinite(a)) and np.all(np.isfinite(b)), 'Invalid ADC trajectory')
    for left, right in ((ta, tb), (exc_a, exc_b), (ref_a, ref_b)):
        left, right = np.asarray(left), np.asarray(right)
        require(left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right))
                and np.allclose(left, right, rtol=0, atol=TIME_ATOL_S), 'ADC/RF sample times changed')
    expected = np.asarray(spec.scanner_scale)[:,None] * a
    error = np.max(np.abs(b-expected), axis=1)
    bound = KSPACE_REL_BOUND * np.max(np.abs(expected), axis=1) + 1e-8
    require(np.all(error <= bound), 'Physical ADC trajectory does not match FOV scaling')
    # In-plane dimensionless MRD trajectory is invariant at fixed matrix.
    # The third encoded extent is NOT the RF spectral width. The physical
    # residual normal moment, if nonzero, scales with the normal gradient;
    # preserve the same comparison bound against that predicted residual.
    frame = np.asarray(spec.frame)
    old_k = (frame.T @ a) * np.asarray(spec.source_encoded_fov_m)[:,None]
    new_k = (frame.T @ b) * np.asarray(spec.target_encoded_fov_m)[:,None]
    ideal_k = old_k.copy()
    if spec.logical_scale[2] != 1.0:
        ideal_k[2] *= spec.logical_scale[2]
    delta = np.max(np.abs(new_k-ideal_k), axis=1)
    require(np.all(delta <= KSPACE_REL_BOUND*np.max(np.abs(ideal_k),axis=1)+1e-8),
            'Encoded-FOV normalized ADC trajectory changed')
    return {'samples': int(a.shape[1]), 'max_error_scanner_cycles_per_m': error.tolist(),
            'max_error_normalized': delta.tolist()}


@dataclass(frozen=True)
class ScaledPreview:
    template_bytes: bytes
    execution_bytes: bytes
    report: dict


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _require_centered_rf_source(sequence, offset_m):
    """Thickness scaling preserves RF bytes; never retain an off-centre carrier.

    This first extension supports only a genuinely centred native excitation.
    The existing positioning compiler can set RF/ADC offsets AFTER scaling.
    Reject nonzero ppm carriers too; do not silently recenter a prescription.
    """
    require(float(offset_m) == 0.0, 'RF width scaling requires a centred native slice')
    count = 0
    for bid in sequence.block_events:
        rf = sequence.get_block(bid).rf
        if rf is not None:
            count += 1
            require(float(rf.freq_offset) == 0.0 and float(getattr(rf, 'freq_ppm', 0.0)) == 0.0,
                    'RF width scaling requires zero RF carrier frequency/ppm')
    require(count > 0, 'RF width scaling requires selective RF events')


def verify_rf_width(spec, actual):
    """Verify native RF spectral width with reciprocal trap writer error.

    Small-tip half-power width is inversely proportional to plateau gradient
    magnitude for an unchanged RF envelope. A relative amplitude serialization
    error epsilon gives a reciprocal width interval w/(1+eps)..w/(1-eps).
    Keep the previous absolute width bound for no normal-axis change.
    This is an extra check on the existing audit, not a Bloch thickness claim.
    """
    actual = _width(actual, 'audited RF spectral width')
    expected = _width(spec.target_rf_width_m, 'requested RF spectral width')
    epsilon = AMPLITUDE_RTOL if spec.logical_scale[2] != 1.0 else 0.0
    require(expected/(1+epsilon)-FOV_ATOL_M <= actual <= expected/(1-epsilon)+FOV_ATOL_M,
            'RF spectral width differs from the requested scale')
    return actual


def compile_inplane_preview(snapshot_dir, target_read_phase_m, *, limits, target_rf_width_m=None):
    """Revalidate an ordinary original snapshot; compile in an isolated tmp dir.

    Existing callers with no RF width retain exactly the in-plane-only path.
    An explicit target RF width uses the same scaler/materializer and actual
    RF audit; only centred selective native sources are eligible for it.
    In-plane/oblique positioning must happen AFTER resizing. The RF target is
    a small-tip spectral half-power width, never a nominal slab or measured
    Bloch thickness. Third encoded/reconstruction FOV remains unchanged.
    No files are published to a queue, library, completed scan or user output.
    """
    from sequence_backend.snapshot import FILES, read_snapshot
    from sequence_backend.planned_snapshot import _read_planning_file
    from sequence_backend.library import validate_execution
    from sequence_backend.soft_delay import materialize
    from sequence_backend.slice_position import _read_sequence, SUPPORTED_DEFINITIONS
    from sequence_backend.fov_position import _source_geometry
    from sequence_backend.slice_geometry import audit_slice_file

    require(isinstance(limits, GradientLimits), 'Explicit offline GradientLimits required')
    directory = Path(snapshot_dir).absolute()
    original = read_snapshot(directory, _allow_planned=False)
    contents = {name: _read_planning_file(directory/name) for name in FILES}
    require(_sha(contents['template.seq']) == original['template_id']
            and _sha(contents['execution.seq']) == original['execution_sha256'],
            'Source snapshot bytes changed during read')
    v = original['validation']
    require(not v.get('localizer_audit') and not v.get('fov_position'), 'Expected unpositioned single-plane source')
    material = json.loads(contents['materialization.json'].decode('utf-8'))
    src_template = directory/'template.seq'; src_exec = directory/'execution.seq'
    native_template = _read_sequence(src_template, template=True)
    require(set(native_template.definitions) <= SUPPORTED_DEFINITIONS, 'Unsupported source template definitions')
    source_checks = validate_execution(src_exec, material, original['template_id'])
    require(source_checks['metadata'] == v['metadata'] and source_checks['grid'] == v['grid']
            and not source_checks.get('fov_position') and not source_checks.get('localizer_audit'), 'Source execution audit changed')
    frame, _, offset = _source_geometry(src_exec, original)
    normal = np.abs(np.asarray(frame)[:,2]); offset = float(offset)
    rf = audit_slice_file(src_exec, normal, offset)
    require(rf['status'] == 'passed_offline_rf_geometry' and rf['execution_sha256'] == original['execution_sha256']
            and rf['hardware'] == 'not_checked', 'Source RF geometry did not pass')
    source = _read_sequence(src_exec, template=False)
    require(source.check_timing()[0], 'Source timing check failed')
    width_requested = target_rf_width_m is not None
    if width_requested:
        _require_centered_rf_source(source, offset)
        spec = prescribe_scale(v['metadata'], frame, target_read_phase_m,
            source_rf_width_m=rf['small_tip_half_power_width_m'],
            target_rf_width_m=target_rf_width_m)
    else:
        spec = prescribe_scale(v['metadata'], frame, target_read_phase_m)
    for bid in source.block_events:
        adc = source.get_block(bid).adc
        if adc is not None:
            require(float(adc.freq_offset) == 0.0, 'Source ADC frequency must be zero before resizing')
    before_peaks = check_gradient_limits(source, limits)
    derived = scale_template_bytes(contents['template.seq'], spec)
    with tempfile.TemporaryDirectory(prefix='mri4all-inplane-offline-') as tmp:
        root = Path(tmp); template = root/'template.seq'; template.write_bytes(derived)
        # The existing soft-delay adapter and serializer remain the only path
        # to a fixed execution; no handcrafted final sequence or report.
        mat = materialize(template, root/'materialized', original['parameters_s'])
        path = root/'materialized'/'execution_candidate.seq'
        checks = validate_execution(path, mat, _sha(derived))
        execution = _read_planning_file(path); eid = _sha(execution)
        require(mat['source_sha256'] == _sha(derived) and mat['execution_sha256'] == eid
                and mat['requested_s'] == original['parameters_s'], 'Materialized identity or TE/TR preset changed')
        require(not checks.get('fov_position') and not checks.get('localizer_audit'), 'Unexpected positioned/grouped result')
        require(set(mat['physical_timing_s']) == set(v['physical_timing_s'])
                and all(abs(float(mat['physical_timing_s'][k])-float(v['physical_timing_s'][k])) <= TIME_ATOL_S
                        for k in v['physical_timing_s'])
                and abs(float(mat['duration_s'])-float(v['duration_s'])) <= TIME_ATOL_S, 'Physical TE/TR or duration changed')
        meta = checks['metadata']
        for key in ('encoded_matrix', 'recon_matrix'):
            require(meta[key] == v['metadata'][key], 'Fixed matrix changed: '+key)
        for key, expected in (('recon_fov_m', spec.target_recon_fov_m), ('encoded_fov_m', spec.target_encoded_fov_m)):
            require(np.allclose(_vector(meta[key],3,key), expected, rtol=0, atol=1e-12), 'Derived FOV not admitted: '+key)
        candidate_snapshot = dict(original, template_id=_sha(derived), execution_sha256=eid,
            validation=dict(checks, duration_s=mat['duration_s'], physical_timing_s=mat['physical_timing_s']))
        candidate_frame, _, candidate_offset = _source_geometry(path, candidate_snapshot)
        require(np.array_equal(candidate_frame, frame) and abs(float(candidate_offset)-offset) <= 1e-12,
                'Scaling changed native frame or slice centre')
        candidate_rf = audit_slice_file(path, normal, offset)
        require(candidate_rf['execution_sha256'] == eid and candidate_rf['status'] == rf['status']
                and candidate_rf['thickness_scope'] == rf['thickness_scope']
                and candidate_rf['hardware'] == 'not_checked', 'RF geometry audit changed')
        if width_requested:
            verify_rf_width(spec, candidate_rf['small_tip_half_power_width_m'])
        else:
            require(abs(float(candidate_rf['small_tip_half_power_width_m'])-float(rf['small_tip_half_power_width_m'])) <= 1e-12,
                    'RF spectral width or audit changed')
        candidate = _read_sequence(path, template=False)
        require(candidate.check_timing()[0], 'Scaled timing check failed')
        after_peaks = check_gradient_limits(candidate, limits)
        verify_scaled_blocks(source, candidate, spec)
        kspace = verify_scaled_kspace(source, candidate, spec)
        report = {'schema_version': 1, 'status': ('compiled_selective_geometry_preview_only'
                                                   if width_requested else 'compiled_inplane_preview_only'),
                  'source_template_sha256': original['template_id'], 'source_execution_sha256': original['execution_sha256'],
                  'derived_template_sha256': _sha(derived), 'execution_sha256': eid,
                  'source_fov_m': {'recon': list(spec.source_recon_fov_m), 'encoded': list(spec.source_encoded_fov_m)},
                  'target_fov_m': {'recon': list(spec.target_recon_fov_m), 'encoded': list(spec.target_encoded_fov_m)},
                  'logical_gradient_scale': list(spec.logical_scale), 'scanner_gradient_scale': list(spec.scanner_scale),
                  'logical_to_scanner': [list(row) for row in spec.frame], 'physical_timing_s': mat['physical_timing_s'],
                  'duration_s': mat['duration_s'], 'rf_half_power_width_m': float(candidate_rf['small_tip_half_power_width_m']),
                  'thickness_scope': candidate_rf['thickness_scope'], 'source_gradient_peaks': before_peaks,
                  'target_gradient_peaks': after_peaks, 'offline_limits': vars(limits), 'trajectory_comparison': kspace,
                  'acquisition': 'not_authorized', 'hardware': 'not_checked'}
        if width_requested:
            report.update(source_rf_width_m=spec.source_rf_width_m,
                          target_rf_width_m=spec.target_rf_width_m)
        json.dumps(report, allow_nan=False)
        require(read_snapshot(directory, _allow_planned=False) == original
                and all(_read_planning_file(directory/name) == raw for name, raw in contents.items()),
                'Source snapshot changed during resizing')
        return ScaledPreview(derived, execution, report)
