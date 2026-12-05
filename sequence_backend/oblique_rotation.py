"""Offline exact-trapezoid FOV rotation for the verified selective GRE subset.

Position in the original encoding frame first (4.3c), then rotate ALL gradient
vectors and the geometry together. RF/ADC scalar offsets remain unchanged.
No hardware permission, normal queue admission or reconstruction changes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from common.geometry import ScanGeometry, mm_to_m
from common.koma_preview import check_shared_preview_profile, shared_normal_phase_bounds
from sequence_backend.adc_events import load_adc_events
from sequence_backend.fov_position import (
    CENTER_DEFINITION, FRAME_DEFINITION, OBLIQUE_STATUS, _centre, derive_fov_template,
    audit_fov_execution,
)
from sequence_backend.registry import official_pypulseq, read_bytes, jsonable
from sequence_backend.slice_position import _read_sequence, _validated_default, _soft_delay_rows
from sequence_backend.snapshot import require
from sequence_backend.slice_geometry import proper_rotation

# File precision (six significant digits for trapezoid amplitudes) is checked
# per event below. These are additional independent software bounds on the
# re-read nominal trajectory, not measured hardware performance claims.
ROTATED_GRID_ATOL_CELLS = 2e-4


def rotation_between(source_frame, target_frame):
    return proper_rotation(proper_rotation(target_frame) @ proper_rotation(source_frame).T)


def _gradients(block):
    return [getattr(block, slot) for slot in ('gx', 'gy', 'gz') if getattr(block, slot) is not None]


def _write_rotated(source, destination, rotation, frame, center):
    """Use existing MRI4ALL transform in exact-trapezoid mode, no resampling."""
    from sequences.common.gradient_transform import transform_gradient_events
    pp = official_pypulseq()
    seq = _read_sequence(source, template=True)
    soft = _soft_delay_rows(seq)
    require(bool(soft), 'Expected TE/TR Soft Delay template')
    for i in seq.block_events:
        block = seq.get_block(i)
        gradients = _gradients(block)
        if not gradients:
            continue
        require(block.soft_delay is None and not getattr(block, 'trigger', None),
                'Unsupported gradient block extensions')
        transformed = transform_gradient_events(gradients, rotation, seq.system,
                                                preserve_trapezoids=True)
        events = [deepcopy(e) for e in (block.rf, block.adc) if e is not None]
        for event in events:
            if hasattr(event, 'id'):
                delattr(event, 'id')
        if block.label:
            events.extend(block.label.values())
        duration = float(seq.block_durations[i])
        seq.set_block(i, *transformed, *events, pp.make_delay(duration))
        require(abs(float(seq.block_durations[i]) - duration) <= 1e-12,
                'Rotated block duration changed')
    seq.set_definition(CENTER_DEFINITION, center.tolist())
    # Row-major flattened matrix. Nine-significant-digit definition writer
    # precision is independently validated after serialization.
    seq.set_definition(FRAME_DEFINITION, frame.ravel().tolist())
    seq.set_definition('Name', str(seq.definitions.get('Name', 'Selective GRE')) + ' [rotated]')
    require(seq.check_timing()[0], 'Rotated template timing failed')
    seq.write(str(destination), create_signature=True, remove_duplicates=False)
    require(_soft_delay_rows(_read_sequence(destination, template=True)) == soft,
            'Soft Delay blocks changed during rotation')


def _waveform(block, times):
    """Independent continuous piecewise-linear trap evaluation in Hz/m."""
    values = np.zeros((len(times), 3))
    for axis, key in enumerate(('gx', 'gy', 'gz')):
        g = getattr(block, key)
        if g is None:
            continue
        require(g.type == 'trap', 'Only trapezoids are supported in this profile')
        t = np.array([g.delay, g.delay+g.rise_time, g.delay+g.rise_time+g.flat_time,
                      g.delay+g.rise_time+g.flat_time+g.fall_time])
        values[:, axis] = np.interp(times, t, [0., g.amplitude, g.amplitude, 0.], left=0., right=0.)
    return values


def _knots(block):
    result = [0.]
    for g in _gradients(block):
        result.extend((g.delay, g.delay+g.rise_time, g.delay+g.rise_time+g.flat_time,
                       g.delay+g.rise_time+g.flat_time+g.fall_time))
    return result


def check_rotated_events(before, after, rotation, old_events, new_events, metadata):
    """Compare actual serialized waveforms, offsets, labels and all ADC samples.

    Linear interpolation between union knots is exact for continuous traps;
    check every knot, not merely integrated area or a sampled waveform.
    """
    from sequence_backend.soft_delay import check_events, measure_gre
    rotation = proper_rotation(rotation)
    require(list(before.block_events) == list(after.block_events), 'Block IDs changed')
    np.testing.assert_allclose(list(before.block_durations.values()), list(after.block_durations.values()),
                               atol=1e-12, rtol=0)
    checked = {}
    max_gradient_error = 0.
    for i in before.block_events:
        a, b = before.get_block(i), after.get_block(i)
        t = np.unique(_knots(a) + _knots(b))
        expected = _waveform(a, t) @ rotation.T
        observed = _waveform(b, t)
        # Six significant digits, bounded relative to each physical axis peak.
        # At zero expected amplitude only a tiny numerical residual is allowed.
        limit = np.maximum(1e-8, 5.1e-6 * np.max(np.abs(expected), axis=0))
        error = np.max(np.abs(observed-expected), axis=0)
        require(np.all(error <= limit), f'Rotated gradient waveform changed in block {i}')
        max_gradient_error = max(max_gradient_error, float(np.max(error)))
        a = deepcopy(a)
        for key in ('gx', 'gy', 'gz'):
            setattr(a, key, getattr(b, key))
        checked[i] = a
    # Exempt only the independently verified gradient fields. Existing event
    # verification checks RF envelope, RF/ADC offsets and label events.
    check_events(SimpleNamespace(block_events=before.block_events, get_block=checked.__getitem__), after)
    for key in ('block_ids','counts','rf_block_ids','dwell_s','frequency_hz','phase_rad'):
        np.testing.assert_array_equal(getattr(old_events,key), getattr(new_events,key))
    for key in ('sample_times_s','excitation_times_s','refocusing_times_s'):
        np.testing.assert_allclose(getattr(old_events,key), getattr(new_events,key), atol=1e-10, rtol=0)
    require(old_events.labels.keys()==new_events.labels.keys(), 'ADC labels changed')
    for key in old_events.labels:
        np.testing.assert_array_equal(old_events.labels[key],new_events.labels[key])
    # Convert to dimensionless encoded cells using the same physical FOV.
    # The conservative max extent avoids understating any physical error.
    error = (new_events.trajectory_cycles_m-old_events.trajectory_cycles_m@rotation.T)
    max_cells = float(np.max(np.linalg.norm(error,axis=1))*max(metadata['encoded_fov_m']))
    require(max_cells <= ROTATED_GRID_ATOL_CELLS, 'Rotated physical ADC trajectory differs from rigid transform')
    ta,_ = measure_gre(before); tb,_ = measure_gre(after)
    for key in ('TE','TR'):
        require(abs(ta[key]-tb[key]) <= 1e-9, f'{key} changed during rotation')
    return dict(max_waveform_error_hz_m=max_gradient_error,max_trajectory_error_cells=max_cells)


def derive_oblique_template(source, output, geometry):
    """Compile absolute centre + proper target logical frame, with unchanged FOV.

    The source is an unpositioned-in-plane orthogonal selective GRE Soft Delay
    template (RF carrier shift is allowed). The target centre expressed in the
    source frame must also fit the existing 4.3c diagnostic phantom bounds.
    Derivation is read-only and atomically publishes a new signed template.
    """
    from sequence_backend.soft_delay import describe, provider
    require(isinstance(geometry, ScanGeometry), 'Expected existing ScanGeometry')
    frame = proper_rotation(geometry.rotation_local_to_scanner)
    source, output = Path(source), Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new oblique derivation directory')
    data = read_bytes(source); digest = hashlib.sha256(data).hexdigest()
    provider()
    with tempfile.TemporaryDirectory(prefix='.oblique-', dir=output.parent) as tmp:
        root = Path(tmp); original = root/'source.seq'; original.write_bytes(data)
        schema = describe(original)
        old_path, old_snap = _validated_default(original,root/'source_default')
        old_frame = check_shared_preview_profile(old_snap)
        q = rotation_between(old_frame,frame)
        require(not np.allclose(q,np.eye(3),atol=1e-10,rtol=0), 'Use 4.3c for unchanged frame')
        m = old_snap['validation']['metadata']
        require(np.shape(geometry.fov_local_m)==(3,) and
                np.allclose(geometry.fov_local_m,m['recon_fov_m'],atol=1e-10,rtol=0),
                'FOV size changes are not enabled')
        center = _centre(geometry.center_scanner_m,frame,m)
        # Rigidly transform both gradients and the intended centre. The scalar
        # dot products determining RF carrier and ADC offsets are invariant.
        source_center = q.T @ center
        derive_fov_template(original,root/'positioned',
            ScanGeometry(source_center,np.asarray(m['recon_fov_m']),old_frame))
        positioned = root/'positioned/template.seq'
        base_path, base_snap = _validated_default(positioned,root/'positioned_default')
        stage = root/'publish'; stage.mkdir(); candidate = stage/'template.seq'
        _write_rotated(positioned,candidate,q,frame,center)
        result_schema = describe(candidate)
        require(result_schema['parameters']==schema['parameters'], 'Soft Delay parameter schema changed')
        new_path, new_snap = _validated_default(candidate,root/'rotated_default')
        require(new_snap['validation']['metadata']==m, 'Reconstruction metadata changed')
        before_defs = jsonable(_read_sequence(positioned,template=True).definitions)
        after_defs = jsonable(_read_sequence(candidate,template=True).definitions)
        ignore={'Name','TotalDuration',CENTER_DEFINITION,FRAME_DEFINITION}
        require({k:v for k,v in before_defs.items() if k not in ignore} ==
                {k:v for k,v in after_defs.items() if k not in ignore}, 'Unexpected definition changes')
        verified = audit_fov_execution(new_path,new_snap)
        require(verified is not None and verified['status']==OBLIQUE_STATUS,
                'Missing offline rotated FOV audit')
        np.testing.assert_allclose(verified['center_scanner_m'],center,atol=1e-8,rtol=0)
        np.testing.assert_allclose(verified['logical_to_scanner'],frame,atol=1e-8,rtol=0)
        old_events = load_adc_events(base_path,base_snap); new_events = load_adc_events(new_path,new_snap)
        checks = check_rotated_events(_read_sequence(base_path),_read_sequence(new_path),q,old_events,new_events,m)
        shared_normal_phase_bounds(new_events.trajectory_cycles_m,frame)
        report = dict(schema_version=1,operation='rigid_fov_rotation_offline_v1',
            source_template_sha256=digest,derived_template_sha256=result_schema['source_sha256'],
            source_to_target_scanner=q.tolist(),fov_position=verified,verification=checks,
            acquisition='not_authorized',hardware='not_checked')
        (stage/'derivation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(hashlib.sha256(read_bytes(source)).hexdigest()==digest, 'Source changed during derivation')
        require(not output.exists() and not output.is_symlink(), 'Output already exists')
        stage.rename(output)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--center-mm',type=float,nargs=3,required=True,metavar=('X','Y','Z'))
    p.add_argument('--frame',type=float,nargs=9,required=True,metavar='R',
                   help='Absolute 3x3 logical-to-scanner frame, row-major, columns read/phase/normal')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(argv)
    from sequence_backend.soft_delay import provider
    provider()
    with tempfile.TemporaryDirectory(prefix='mri4all-oblique-cli-') as tmp:
        _,snap=_validated_default(a.source,Path(tmp)/'default')
        geometry=ScanGeometry(mm_to_m(a.center_mm),np.asarray(snap['validation']['metadata']['recon_fov_m']),
                              np.asarray(a.frame).reshape(3,3))
        report=derive_oblique_template(a.source,a.output_dir,geometry)
    print(json.dumps(report,indent=2,allow_nan=False))
    print('DERIVED OFFLINE TEMPLATE:',a.output_dir/'template.seq')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
