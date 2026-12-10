"""Derive a new selective GRE Soft Delay template at an absolute scanner-axis plane.

Only RF frequency and RF phase offset change. The source template and every
existing execution snapshot remain read-only. This is a shared-water CPU
preview operation, not a patient prescription or scanner approval.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from common.koma_preview import (SHARED_HALF_EXTENT_M, SharedWaterPreviewOptions,
                                 check_preview_request)
from sequence_backend.registry import (RASTERS, official_pypulseq, preflight,
                                       read_bytes, jsonable)
from sequence_backend.slice_geometry import (flat_gradient_during_rf, rf_envelope,
                                             PLANE_OFFSET_ATOL_M, NORMAL_SIN_ATOL)
from sequence_backend.snapshot import require

# Pulseq 1.5 RF frequency and phase are serialized using six significant
# digits. This is an experimental absolute phase budget after serialization.
CENTER_PHASE_ATOL_RAD = 1e-4
# Unknown definitions might carry stale position/orientation claims. Until
# their semantics are supported explicitly, refuse to derive such templates.
SUPPORTED_DEFINITIONS = frozenset(RASTERS) | {
    'Name', 'TotalDuration', 'FOV', 'ReconMatrix', 'EncodedMatrix',
    'EncodedFOV', 'ReadoutOversamplingFactor', 'TrajectoryType', 'TE', 'TR',
}


def signed_axis(axis, offset_mm):
    """Positive scanner axis; signed absolute offset, not a relative move."""
    require(isinstance(axis, str) and axis in ('x', 'y', 'z'), 'Unknown scanner axis')
    require(isinstance(offset_mm, Real) and not isinstance(offset_mm, (bool, np.bool_))
            and math.isfinite(offset_mm), 'Offset must be finite numeric mm')
    n = np.asarray([float(a == axis) for a in 'xyz'])
    d = float(offset_mm) * 1e-3
    require(abs(d) <= float(n @ SHARED_HALF_EXTENT_M), 'Carrier plane outside fixed water volume')
    return n, d


def wrap_phase(value):
    return float((value + np.pi) % (2 * np.pi) - np.pi)


def shifted_rf_offsets(frequency_hz, phase_rad, center_s, gradient_hz_m, normal, offset_m):
    """Absolute carrier target; preserve old RF phase at the RF centre mod 2pi.

    Pulseq defines RF phase relative to RF onset. At the pulse centre the
    carrier contributes 2*pi*f*center. ADC phase, envelope and timing stay put.
    This is not a correction of any pre-existing RF spoiling convention.
    """
    g, n = np.asarray(gradient_hz_m, dtype=float), np.asarray(normal, dtype=float)
    scalars = [frequency_hz, phase_rad, center_s, offset_m]
    require(all(isinstance(x, Real) and not isinstance(x, (bool, np.bool_))
                and math.isfinite(x) for x in scalars) and center_s > 0,
            'Invalid RF frequency, phase, centre or offset')
    require(g.shape == n.shape == (3,) and np.all(np.isfinite(g))
            and np.all(np.isfinite(n)) and np.count_nonzero(n) == 1
            and np.all((n == 0) | (n == 1)) and np.linalg.norm(g) > 0,
            'Expected nonzero gradient and positive scanner-axis normal')
    require(np.linalg.norm(np.cross(g/np.linalg.norm(g), n)) <= NORMAL_SIN_ATOL,
            'RF gradient is not parallel to the selected axis')
    f = float(g @ n) * float(offset_m)
    phase = wrap_phase(float(phase_rad) - 2*np.pi*(f-float(frequency_hz))*float(center_s))
    require(math.isfinite(f) and math.isfinite(phase), 'Nonfinite shifted RF offset')
    return f, phase


def _read_sequence(path, *, template=False, allow_native_volume=False):
    from sequence_backend.soft_delay import template_header
    data = read_bytes(path)
    native_volume_151 = False
    if template:
        opts = template_header(data)
        pp = official_pypulseq()
    else:
        version, rasters = preflight(data, allow_pypulseqpp_151=allow_native_volume)
        opts = {RASTERS[k]: v for k, v in rasters.items()}
        if version == (1, 5, 1):
            require(allow_native_volume, 'Pulseq 1.5.1 is not enabled for this reader')
            from sequence_backend.soft_delay import provider as native_provider
            pp = native_provider()
            native_volume_151 = True
        else:
            require(version == (1, 5, 0), 'Expected fixed Pulseq 1.5.0 execution')
            pp = official_pypulseq()
    seq = pp.Sequence(pp.Opts(**opts, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0),
                      use_block_cache=False)
    seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
    if native_volume_151:
        from sequence_backend.trajectory import NATIVE_GRE3D_PROFILE
        require(seq.definitions.get('MRI4ALLNativeProfile') == NATIVE_GRE3D_PROFILE,
                'Pulseq 1.5.1 is restricted to the marked Native GRE 3D profile')
    require(seq.check_timing()[0], 'Sequence timing check failed')
    return seq


def _gradient(block):
    rf = block.rf
    rf_envelope(rf)  # same validated RF family as 4.2a
    return flat_gradient_during_rf(block, float(rf.delay), float(rf.delay + rf.shape_dur))


def _soft_delay_rows(seq):
    rows = []
    for i in seq.block_events:
        s = seq.get_block(i).soft_delay
        if s is not None:
            rows.append((int(i), str(s.hint), int(s.numID), float(s.offset),
                         float(s.factor), float(s.default_duration)))
    return rows


def _phase_error(before, after):
    return abs(wrap_phase((float(after.phase_offset) - float(before.phase_offset))
                          + 2*np.pi*(float(after.freq_offset)-float(before.freq_offset))*float(before.center)))


def _frequency_rounding_bound(value):
    if value == 0:
        return 1e-9
    # %g (six significant digits) half of the last decimal place.
    return max(1e-9, .50001 * 10.**(math.floor(math.log10(abs(value)))-5))


def _compare_fixed(before, after, normal, target_m):
    """Reuse the existing event verifier, with only the intended offsets exempted.

    The exempted fields are independently checked against the physical target
    and centre-phase invariant before comparing all other events. No RF, ADC
    or trajectory data are changed on disk by this validation.
    """
    from sequence_backend.soft_delay import check_events, measure_gre
    require(list(before.block_events) == list(after.block_events), 'Block IDs changed')
    np.testing.assert_allclose(list(before.block_durations.values()),
                               list(after.block_durations.values()), rtol=0, atol=1e-12)
    rows = []
    checked = {}
    for i in before.block_events:
        old, new = before.get_block(i), after.get_block(i)
        if old.rf is not None:
            require(new.rf is not None, 'RF event removed')
            gradient = _gradient(old)
            desired_f, _ = shifted_rf_offsets(old.rf.freq_offset, old.rf.phase_offset,
                                               old.rf.center, gradient, normal, target_m)
            f_error = abs(float(new.rf.freq_offset)-desired_f)
            p_error = _phase_error(old.rf, new.rf)
            require(f_error <= _frequency_rounding_bound(desired_f),
                    f'Unexpected serialized RF carrier in block {i}')
            require(p_error <= CENTER_PHASE_ATOL_RAD,
                    f'RF centre phase changed in block {i}: {p_error:g} rad')
            rows.append(dict(block_id=int(i), old_frequency_hz=float(old.rf.freq_offset),
                             new_frequency_hz=float(new.rf.freq_offset),
                             frequency_rounding_error_hz=f_error, center_phase_error_rad=p_error))
            # For the already checked RF offsets only, match the observed values
            # in an in-memory copy before invoking the unchanged event verifier.
            old = deepcopy(old)
            old.rf.freq_offset = new.rf.freq_offset
            old.rf.phase_offset = new.rf.phase_offset
        checked[i] = old
    require(bool(rows), 'No RF excitations to translate')
    check_events(SimpleNamespace(block_events=before.block_events,
                                 get_block=checked.__getitem__), after)
    timing_before, physics_before = measure_gre(before)
    timing_after, physics_after = measure_gre(after)
    for key in ('TE', 'TR'):
        require(abs(timing_before[key]-timing_after[key]) <= 1e-9, 'TE/TR changed')
    for a, b, atol in zip(physics_before, physics_after, (1e-4, 1e-10, 1e-10, 1e-10)):
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)
    la = before.evaluate_labels(evolution='adc')
    lb = after.evaluate_labels(evolution='adc')
    require(la.keys() == lb.keys(), 'ADC labels changed')
    for label in la:
        np.testing.assert_array_equal(la[label], lb[label])
    return rows


def _validated_default(path, output):
    from sequence_backend.soft_delay import materialize
    from sequence_backend.library import validate_execution
    result = materialize(path, output, {})
    execution = output/'execution_candidate.seq'
    v = validate_execution(execution, result, result['source_sha256'])
    snapshot = dict(execution_sha256=result['execution_sha256'],
                    validation=dict(v, duration_s=result['duration_s']))
    return execution, snapshot


def derive_slice_template(source, output, axis, offset_mm):
    """Publish a new signed Soft Delay template and derivation report atomically.

    Both default executions must pass existing shared-water queue admission.
    Other TE/TR presets are validated normally when the template is used.
    Existing library entries and task folders are never edited.
    """
    from sequence_backend.soft_delay import describe, provider
    n, target = signed_axis(axis, offset_mm)
    source, output = Path(source), Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new derivation directory under an existing parent')
    data = read_bytes(source)
    source_sha = hashlib.sha256(data).hexdigest()
    provider()  # load the pinned Soft Delay provider before constructing Opts
    pp = official_pypulseq()
    with tempfile.TemporaryDirectory(prefix='.slice-position-', dir=output.parent) as tmp:
        root = Path(tmp)
        original = root/'source.seq'
        original.write_bytes(data)
        original_schema = describe(original)
        old_path, old_snapshot = _validated_default(original, root/'old_default')
        old_fixed = _read_sequence(old_path)
        seq = _read_sequence(original, template=True)
        require(set(seq.definitions) <= SUPPORTED_DEFINITIONS,
                'Unsupported definitions: '+', '.join(sorted(set(seq.definitions)-SUPPORTED_DEFINITIONS)))
        definitions = jsonable(seq.definitions)
        old_soft = _soft_delay_rows(seq)
        require(bool(old_soft), 'Expected TE/TR Soft Delay template')
        rf_blocks = [int(i) for i in old_fixed.block_events if old_fixed.get_block(i).rf is not None]
        require(bool(rf_blocks), 'No RF excitation found')
        first = old_fixed.get_block(rf_blocks[0])
        g = _gradient(first)
        require(abs(float(g@n)) > 0, 'Wrong scanner axis for source RF plane')
        old_offset = float(first.rf.freq_offset)/float(g@n)
        old_options = SharedWaterPreviewOptions(sampling='shared_water', threads=1,
                                               normal_axis=axis, offset_mm=old_offset*1000)
        old_geometry = check_preview_request(old_snapshot, old_path, old_options)
        require(abs(old_offset-target) > PLANE_OFFSET_ATOL_M,
                'Target already equals current carrier plane')
        # Change only RF-bearing blocks through the public PyPulseq API.
        for i in rf_blocks:
            block = seq.get_block(i)
            require(block.rf is not None and block.soft_delay is None
                    and not getattr(block, 'trigger', None), 'Unsupported RF block')
            rf = deepcopy(block.rf)
            f, phase = shifted_rf_offsets(rf.freq_offset, rf.phase_offset, rf.center,
                                          _gradient(block), n, target)
            rf.freq_offset, rf.phase_offset = f, phase
            # Avoid reusing a cached RF library ID if the reader supplies one.
            if hasattr(rf, 'id'):
                delattr(rf, 'id')
            duration = float(seq.block_durations[i])
            events = [rf] + [getattr(block, key) for key in ('gx','gy','gz','adc')
                             if getattr(block, key) is not None]
            if block.label:
                events.extend(block.label.values())
            seq.set_block(i, *events, pp.make_delay(duration))
            require(abs(float(seq.block_durations[i])-duration) <= 1e-12,
                    'RF block duration changed')
        require(seq.check_timing()[0], 'Derived template timing failed')
        # Give the genuine new library entry a distinguishable display name.
        name = definitions.get('Name') or 'Selective GRE'
        require(isinstance(name, str) and '\n' not in name and '\r' not in name, 'Invalid template name')
        new_name = f'{name} [{axis.upper()}={float(offset_mm):+.6g} mm]'
        seq.set_definition('Name', new_name)
        stage = root/'publish'
        stage.mkdir()
        candidate = stage/'template.seq'
        seq.write(str(candidate), create_signature=True, remove_duplicates=False)
        # Verify the derived file with the same provider and materializer as
        # the actual Protocol Browser. Compare Soft Delay events too, not
        # merely the default materialized timing.
        derived_schema = describe(candidate)
        require(derived_schema['parameters'] == original_schema['parameters'],
                'Soft Delay parameter ranges/defaults changed')
        reloaded = _read_sequence(candidate, template=True)
        require(_soft_delay_rows(reloaded) == old_soft, 'Soft Delay blocks changed')
        d1 = {k:v for k,v in definitions.items() if k not in ('Name','TotalDuration')}
        d2 = {k:v for k,v in jsonable(reloaded.definitions).items() if k not in ('Name','TotalDuration')}
        require(d1 == d2, 'Non-name sequence definitions changed')
        new_path, new_snapshot = _validated_default(candidate, root/'new_default')
        new_fixed = _read_sequence(new_path)
        new_options = SharedWaterPreviewOptions(sampling='shared_water', threads=1,
                                               normal_axis=axis, offset_mm=float(offset_mm))
        geometry = check_preview_request(new_snapshot, new_path, new_options)
        require(old_snapshot['validation']['metadata'] == new_snapshot['validation']['metadata'],
                'Reconstruction metadata changed')
        rows = _compare_fixed(old_fixed, new_fixed, n, target)
        report = dict(schema_version=1, operation='orthogonal_slice_carrier_translation_v1',
                      source_template_sha256=source_sha,
                      derived_template_sha256=derived_schema['source_sha256'],
                      source_default_execution_sha256=old_snapshot['execution_sha256'],
                      derived_default_execution_sha256=new_snapshot['execution_sha256'],
                      normal_axis=axis, source_offset_mm=old_offset*1000,
                      target_offset_mm=float(offset_mm), rf_blocks=rows,
                      source_geometry=old_geometry, derived_geometry=geometry,
                      center_phase_atol_rad=CENTER_PHASE_ATOL_RAD,
                      max_center_phase_error_rad=max(r['center_phase_error_rad'] for r in rows),
                      validation_scope='default_execution_shared_water_admission_not_bloch_or_hardware',
                      adc_phase_changed=False, in_plane_position='unchanged_not_verified',
                      hardware='not_checked')
        (stage/'derivation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n',encoding='utf-8')
        require(hashlib.sha256(read_bytes(source)).hexdigest() == source_sha, 'Source changed during derivation')
        require(not output.exists() and not output.is_symlink(), 'Output already exists')
        stage.rename(output)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='Existing selective GRE Soft Delay template (read only)')
    p.add_argument('--axis', choices=('x','y','z'), required=True, help='Positive scanner axis')
    p.add_argument('--offset-mm', type=float, required=True, help='Signed absolute coordinate in mm')
    p.add_argument('--output-dir', type=Path, required=True, help='New directory for derived template and report')
    args = p.parse_args(argv)
    try:
        report = derive_slice_template(args.source,args.output_dir,args.axis,args.offset_mm)
    except (ValueError, AssertionError, OSError) as exc:
        p.exit(1, f'SLICE POSITION REJECTED: {exc}\n')
    print(f'DERIVED TEMPLATE: {args.output_dir / "template.seq"}')
    print(f'SCANNER {args.axis.upper()}: {report["source_offset_mm"]:g} -> {report["target_offset_mm"]:g} mm')
    print(f'MAX RF CENTRE PHASE ERROR: {report["max_center_phase_error_rad"]:.9g} rad')
    print(f'DERIVATION REPORT: {args.output_dir / "derivation.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
