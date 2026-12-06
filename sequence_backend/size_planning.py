"""Versioned selective-2D size/pose planning; read-only composite compiler.

This is the Pulseq-specific size/pose compiler, not a transaction layer.
The shared planned_execution and planned_snapshot APIs own publication. A v2 plan
binds the ORIGINAL source and completed reference. Only its target contains
new dimensions. Reuse the audited native-axis scaling and existing rigid
compiler, in that order. Return bytes and reports, never a queue snapshot.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from sequence_backend import inplane_scaling as scale

PROFILE = 'imported_selective_2d_inplane_plan_v2'
PREVIEW_STATUS = 'compiled_size_pose_preview_only'
TARGET_KEYS = {'center_scanner_m', 'logical_to_scanner', 'read_phase_fov_m'}
RF_WIDTH_KEY = 'target_rf_width_m'

def valid_target_keys(target):
    return isinstance(target,dict) and set(target) in (TARGET_KEYS,TARGET_KEYS|{RF_WIDTH_KEY})

def can_resize_rf_width(source):
    """Conservative UI hint: original centre must be exactly zero.

    The compiler also checks every RF carrier, including ppm.
    """
    c=np.asarray(source.get('source_center_scanner_m'))
    return c.shape==(3,) and c.dtype.kind in 'iuf' and np.array_equal(c,np.zeros(3))

def prescribed_rf_width(plan):
    return float(plan['target'].get(RF_WIDTH_KEY,plan['source']['rf_half_power_width_m']))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _rotation(value):
    r = np.asarray(value)
    require(r.shape == (3, 3) and r.dtype.kind in 'iuf' and np.all(np.isfinite(r))
            and np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-8)
            and abs(float(np.linalg.det(r))-1.0) <= 1e-8,
            'Expected proper rotation, not reflection, scale or shear')
    return r.astype(float)


def dimensions(source, target_read_phase_m, *, target_rf_width_m=None):
    """Third encoded/recon extent is locked, independent of RF width."""
    kwargs={}
    if target_rf_width_m is not None:
        require(can_resize_rf_width(source), 'RF width scaling requires a centred native slice')
        kwargs=dict(source_rf_width_m=source['rf_half_power_width_m'],target_rf_width_m=target_rf_width_m)
    return scale.prescribe_scale(source,source['source_logical_to_scanner'],target_read_phase_m,**kwargs)

def plan_dimensions(plan):
    t=plan['target']
    if RF_WIDTH_KEY in t:
        scale._width(t[RF_WIDTH_KEY],'target RF spectral width')
    return dimensions(plan['source'],t['read_phase_fov_m'],target_rf_width_m=t.get(RF_WIDTH_KEY))


def _target(source, binding, *, center_m, frame, target_read_phase_m, target_rf_width_m=None):
    from common import pulseq_planning as planning
    spec = dimensions(source, target_read_phase_m,target_rf_width_m=target_rf_width_m)
    # This is ONLY a geometric view for the existing centre/rotation guard.
    # Do not change the stored source, hashes, or original source description.
    geometry_view = dict(source, recon_fov_m=list(spec.target_recon_fov_m),
                         encoded_fov_m=list(spec.target_encoded_fov_m))
    target = planning._target(geometry_view, binding, center_m, frame)
    # Use the same unchanged-frame convention as the existing rigid compiler.
    if np.allclose(target['logical_to_scanner'], spec.frame, rtol=0, atol=1e-10):
        target = planning._target(geometry_view, binding, center_m, spec.frame)
    result=dict(target,read_phase_fov_m=list(spec.target_recon_fov_m[:2]))
    if spec.target_rf_width_m is not None:
        result[RF_WIDTH_KEY]=spec.target_rf_width_m
    return result


def validate_size_plan(plan, source, reference):
    """Validate complete record against independently re-read inputs."""
    from common import pulseq_planning as planning
    require(isinstance(plan, dict)
            and set(plan) == {'schema_version','profile','source','reference','target'}
            and type(plan['schema_version']) is int and plan['schema_version'] == 2
            and plan['profile'] == PROFILE, 'Expected versioned in-plane size plan')
    require(plan['source'] == source, 'Size planning draft source has changed')
    binding = planning.reference_binding(reference)
    require(plan['reference'] == binding, 'Size planning reference has changed')
    target = plan['target']
    require(valid_target_keys(target), 'Only centre, frame, read/phase FOV and explicit RF width may change')
    if RF_WIDTH_KEY in target:
        scale._width(target[RF_WIDTH_KEY],'target RF spectral width')
    return _target(source, binding, center_m=target['center_scanner_m'],
                   frame=target['logical_to_scanner'], target_read_phase_m=target['read_phase_fov_m'],
                   target_rf_width_m=target.get(RF_WIDTH_KEY))


def create_size_plan(rigid_plan, source, reference, *, target_read_phase_m,
                     center_m=None, frame=None, target_rf_width_m=None):
    """Convert a verified v1 plan, not an already resized/positioned source."""
    from common import pulseq_planning as planning
    pose = planning.validate_plan(rigid_plan, source, reference)
    binding = planning.reference_binding(reference)
    target = _target(source, binding,
                     center_m=pose['center_scanner_m'] if center_m is None else center_m,
                     frame=pose['logical_to_scanner'] if frame is None else frame,
                     target_read_phase_m=target_read_phase_m,target_rf_width_m=target_rf_width_m)
    return dict(schema_version=2, profile=PROFILE, source=deepcopy(source),
                reference=deepcopy(binding), target=target)


def update_size_plan(plan, source, reference, *, target_read_phase_m=None,
                     center_m=None, frame=None,target_rf_width_m=None):
    old = validate_size_plan(plan, source, reference)
    target = _target(source, plan['reference'],
                     center_m=old['center_scanner_m'] if center_m is None else center_m,
                     frame=old['logical_to_scanner'] if frame is None else frame,
                     target_read_phase_m=old['read_phase_fov_m'] if target_read_phase_m is None else target_read_phase_m,
                     target_rf_width_m=old.get(RF_WIDTH_KEY) if target_rf_width_m is None else target_rf_width_m)
    return dict(deepcopy(plan), target=target)


def compiler_geometry(plan):
    from common.geometry import ScanGeometry
    spec = plan_dimensions(plan)
    return ScanGeometry(np.asarray(plan['target']['center_scanner_m'],dtype=float),
                        np.asarray(spec.target_recon_fov_m,dtype=float),
                        _rotation(plan['target']['logical_to_scanner']))


def display_geometry(plan):
    from common.geometry import ScanGeometry
    g = compiler_geometry(plan)
    fov = g.fov_local_m.copy()
    width = prescribed_rf_width(plan)
    require(np.isfinite(width) and width > 0, 'Invalid source RF spectral width')
    fov[2] = width
    return ScanGeometry(g.center_scanner_m, fov, g.rotation_local_to_scanner)


def open_size_plan(folder, *, exam_id, reference_scan_id=None):
    """Open using the current rigid draft and original archive, no task writes.

    Return (revision, v2 plan, validated reference). Do not use the legacy
    EDITING/LOCK markers: the transaction layer owns locking at publication.
    """
    from common.constants import mri4all_paths
    from common import planned_task, pulseq_planning as planning
    from sequence_backend import planned_execution as compiler
    folder = Path(folder).absolute()
    args = dict(queue_root=mri4all_paths.DATA_QUEUE_ACQ, completed_root=mri4all_paths.DATA_COMPLETE,
                exam_id=exam_id)
    revision = planned_task.draft_revision(folder, exam_id=exam_id)
    from .planned_snapshot import SIZE_PROFILE
    _,active=compiler._read_draft(folder,queue_root=args['queue_root'],exam_id=exam_id)
    source=compiler.read_planning_source(folder,queue_root=args['queue_root'],exam_id=exam_id)
    link=active['validation'].get('planning',{})
    if link.get('profile')==SIZE_PROFILE:
        prior=deepcopy(link['plan'])
        if reference_scan_id is None:
            reference=planning.resolve_bound_reference(prior['reference'],args['completed_root'],exam_id)
        else:
            reference=planning.resolve_reference(args['completed_root'],exam_id,scan_id=reference_scan_id)
            prior['reference']=planning.reference_binding(reference)
        plan=dict(prior,target=validate_size_plan(prior,source,reference))
    else:
        rigid=compiler.initial_plan(folder,reference_scan_id=reference_scan_id,**args)
        reference=planning.resolve_bound_reference(rigid['reference'],args['completed_root'],exam_id)
        plan=create_size_plan(rigid,source,reference,target_read_phase_m=source['recon_fov_m'][:2])
    require(planned_task.draft_revision(folder,exam_id=exam_id) == revision,
            'Stale planning draft revision')
    return revision, plan, reference


def verify_final_metadata(source, metadata, spec):
    for key in ('recon_matrix','encoded_matrix'):
        require(metadata[key] == source[key], 'Fixed matrix changed: '+key)
    for key, expected in (('recon_fov_m',spec.target_recon_fov_m),
                          ('encoded_fov_m',spec.target_encoded_fov_m)):
        actual = np.asarray(metadata[key])
        require(actual.shape == (3,) and actual.dtype.kind in 'iuf'
                and np.all(np.isfinite(actual)) and np.all(actual>0)
                and np.allclose(actual, expected, rtol=0, atol=1e-12),
                'Final FOV differs from prescription: '+key)


def verify_composed_kspace(original, final, spec, target_frame):
    """Independent physical ADC comparison across BOTH transforms.

    Project original/final samples into their signed logical frames. Compare
    final k to the ideal scaled original and check normalized encoded k too.
    No trajectory rounding, reordering, or signal correction. Same additional
    numerical comparison bounds as c1a; existing RF/grid audits still run.
    """
    r0 = _rotation(spec.frame); r1 = _rotation(target_frame)
    a, _, exc_a, ref_a, ta = original.calculate_kspace()
    b, _, exc_b, ref_b, tb = final.calculate_kspace()
    a,b = np.asarray(a),np.asarray(b)
    require(a.ndim == 2 and a.shape[0] == 3 and a.shape == b.shape and a.shape[1] > 0
            and a.dtype.kind in 'iuf' and b.dtype.kind in 'iuf'
            and np.all(np.isfinite(a)) and np.all(np.isfinite(b)), 'Invalid final ADC trajectory')
    for left,right in ((ta,tb),(exc_a,exc_b),(ref_a,ref_b)):
        left,right = np.asarray(left),np.asarray(right)
        require(left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right))
                and np.allclose(left,right,rtol=0,atol=scale.TIME_ATOL_S),
                'ADC/RF sample times changed in composed plan')
    old = r0.T @ a; new = r1.T @ b
    expected = np.asarray(spec.logical_scale)[:,None]*old
    error = np.max(np.abs(new-expected),axis=1)
    old_norm = old*np.asarray(spec.source_encoded_fov_m)[:,None]
    new_norm = new*np.asarray(spec.target_encoded_fov_m)[:,None]
    # The normal encoded extent stays fixed. Its residual k moment scales.
    old_norm[2] *= spec.logical_scale[2]
    normalized = np.max(np.abs(new_norm-old_norm),axis=1)
    # Native-axis scaling keeps the c1a componentwise comparison. Oblique
    # serialization mixes scanner axes: even a zero ideal logical component
    # can receive roundoff from a nonzero component. Compare full vector
    # residual norms with the same 10 ppm peak-relative + 1e-8 bound. The
    # existing independent normal/grid/rigid-waveform audits are unchanged.
    for observed, ideal, message in ((new,expected,'Composed physical ADC trajectory differs from prescription'),
                                      (new_norm,old_norm,'Composed normalized ADC trajectory differs from original')):
        if np.array_equal(r0,r1):
            require(np.all(np.max(np.abs(observed-ideal),axis=1)
                    <= scale.KSPACE_REL_BOUND*np.max(np.abs(ideal),axis=1)+1e-8),message)
        else:
            require(np.max(np.linalg.norm(observed-ideal,axis=0))
                    <= scale.KSPACE_REL_BOUND*np.max(np.linalg.norm(ideal,axis=0))+1e-8,message)
    scanner_error = np.max(np.abs(b-r1@expected),axis=1)
    require(np.all(np.isfinite(scanner_error)), 'Nonfinite scanner trajectory error')
    return dict(samples=int(a.shape[1]),max_error_logical_cycles_per_m=error.tolist(),
                max_error_scanner_cycles_per_m=scanner_error.tolist(),max_error_normalized=normalized.tolist())


def _check_timing(original, material):
    before = original['physical_timing_s']; after = material['physical_timing_s']
    require(set(before)==set(after) and all(np.isfinite(float(after[k]))
            and abs(float(before[k])-float(after[k]))<=scale.TIME_ATOL_S for k in before)
            and np.isfinite(float(material['duration_s']))
            and abs(float(original['duration_s'])-float(material['duration_s']))<=scale.TIME_ATOL_S,
            'Composed physical TE/TR or duration changed')


def _check_width(source, actual, *, rotated):
    expected = float(source['rf_half_power_width_m']); actual = float(actual)
    # This is an additional comparison, not a new RF audit tolerance. c1a
    # already verifies unchanged width before rotation. Rigid serialized trap
    # amplitudes have existing six-significant-digit roundoff; RF audit must
    # pass independently for the exact final execution.
    bound = (scale.AMPLITUDE_RTOL*expected if rotated else 0.0)+1e-12
    require(np.isfinite(expected) and expected>0 and np.isfinite(actual) and actual>0
            and abs(actual-expected)<=bound, 'Composed RF spectral width changed')
    return actual


def verify_width_chain(source,spec,scaling_report,actual,*,rotated):
    """Reuse c2a native-width and existing rigid-width audits independently."""
    width_requested=spec.target_rf_width_m is not None
    require(scaling_report['status']==('compiled_selective_geometry_preview_only' if width_requested else 'compiled_inplane_preview_only'),
            'Invalid intermediate scaling status')
    if width_requested:
        require(scaling_report.get('source_rf_width_m')==spec.source_rf_width_m
                and scaling_report.get('target_rf_width_m')==spec.target_rf_width_m,
                'RF width provenance differs from prescription')
        intermediate=scale.verify_rf_width(spec,scaling_report['rf_half_power_width_m'])
        return _check_width(dict(rf_half_power_width_m=intermediate),actual,rotated=rotated)
    require(not {'source_rf_width_m','target_rf_width_m'} & set(scaling_report),
            'Unexpected RF width provenance on an in-plane-only plan')
    _check_width(source,scaling_report['rf_half_power_width_m'],rotated=False)
    return _check_width(source,actual,rotated=rotated)


@dataclass(frozen=True)
class SizePosePreview:
    scaled: scale.ScaledPreview
    template_bytes: bytes
    execution_bytes: bytes
    materialization: dict
    derivation: dict
    report: dict


def compile_size_plan(folder, plan, *, exam_id, expected_revision, limits):
    """Original -> verified scaled native template -> rigid pose -> execution.

    No writes to task, reference, library or output dirs. Return intermediate
    bytes for verification by the common compiler adapter. The published
    snapshot stores their hashes, not the intermediate files.
    """
    from common.constants import mri4all_paths
    from common import planned_task, pulseq_planning as planning
    from common.koma_preview import (SharedWaterPreviewOptions, ObliqueWaterPreviewOptions,
                                     check_preview_request)
    from sequence_backend import planned_execution as compiler
    from sequence_backend.planned_snapshot import _read_planning_file
    from sequence_backend.library import validate_execution
    from sequence_backend.soft_delay import materialize
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.fov_position import derive_fov_template, audit_fov_execution, OBLIQUE_STATUS
    from sequence_backend.oblique_rotation import derive_oblique_template

    require(isinstance(limits,scale.GradientLimits), 'Explicit offline GradientLimits required')
    folder = Path(folder).absolute(); queue_root=mri4all_paths.DATA_QUEUE_ACQ
    completed_root=mri4all_paths.DATA_COMPLETE
    args=dict(queue_root=queue_root,exam_id=exam_id)
    revision=planned_task.draft_revision(folder,exam_id=exam_id)
    require(revision == expected_revision, 'Stale planning draft revision')
    source=compiler.read_planning_source(folder,**args)
    require(isinstance(plan,dict),'Invalid size plan')
    reference=planning.resolve_bound_reference(plan.get('reference'),completed_root,exam_id)
    target=validate_size_plan(plan,source,reference)
    plan=dict(deepcopy(plan),target=target)
    spec=plan_dimensions(plan); geometry=compiler_geometry(plan)
    _, active=compiler._read_draft(folder,**args)
    directory, original=compiler._original_snapshot(folder,active)
    require(original['template_id']==source['template_id'] and original['execution_sha256']==source['execution_sha256']
            and original['protocol_id']==source['protocol_id'] and original['parameters_s']==source['parameters_s'],
            'Original snapshot identity changed')
    width_kwargs=({'target_rf_width_m':spec.target_rf_width_m} if spec.target_rf_width_m is not None else {})
    scaled=scale.compile_inplane_preview(directory,target['read_phase_fov_m'],limits=limits,**width_kwargs)
    scaled_hash=_sha(scaled.template_bytes); scaled_exec_hash=_sha(scaled.execution_bytes)
    require(scaled.report['source_template_sha256']==source['template_id']
            and scaled.report['source_execution_sha256']==source['execution_sha256']
            and scaled.report['derived_template_sha256']==scaled_hash
            and scaled.report['execution_sha256']==scaled_exec_hash
            and scaled.report['acquisition']=='not_authorized' and scaled.report['hardware']=='not_checked',
            'Invalid intermediate scaling provenance')
    old_frame=np.asarray(spec.frame); frame=geometry.rotation_local_to_scanner
    rotated=not np.allclose(old_frame,frame,rtol=0,atol=1e-10)
    with tempfile.TemporaryDirectory(prefix='mri4all-size-pose-offline-') as tmp:
        root=Path(tmp); native=root/'scaled.seq'; native.write_bytes(scaled.template_bytes)
        derived=root/'derived'; derive=derive_oblique_template if rotated else derive_fov_template
        derivation=derive(native,derived,geometry)
        template=derived/'template.seq'; template_bytes=_read_planning_file(template); tid=_sha(template_bytes)
        require(derivation['source_template_sha256']==scaled_hash and derivation['derived_template_sha256']==tid
                and derivation['hardware']=='not_checked','Composed derivation provenance mismatch')
        mat=materialize(template,root/'materialized',source['parameters_s'])
        execution=root/'materialized'/'execution_candidate.seq'
        checks=validate_execution(execution,mat,tid)
        execution_bytes=_read_planning_file(execution); eid=_sha(execution_bytes)
        require(mat['source_sha256']==tid and mat['execution_sha256']==eid
                and mat['requested_s']==source['parameters_s'],'Final materialization identity/preset changed')
        _check_timing(original['validation'],mat)
        verify_final_metadata(source,checks['metadata'],spec)
        require(not checks.get('localizer_audit'),'Unexpected grouped result')
        snapshot=dict(execution_sha256=eid,validation=dict(checks,duration_s=mat['duration_s']))
        position=audit_fov_execution(execution,snapshot)
        require(position is not None and position==checks.get('fov_position')
                and position['status']==(OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov')
                and position['execution_sha256']==eid and position['hardware']=='not_checked',
                'Final RF/ADC position audit did not pass')
        np.testing.assert_allclose(position['center_scanner_m'],target['center_scanner_m'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(position['logical_to_scanner'],target['logical_to_scanner'],rtol=0,atol=1e-8)
        if rotated:
            options=ObliqueWaterPreviewOptions(threads=1)
        else:
            normal=np.abs(frame[:,2]); axis='xyz'[int(np.argmax(normal))]
            options=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis=axis,
                offset_mm=float(normal @ geometry.center_scanner_m)*1000)
        rf=check_preview_request(snapshot,execution,options)
        require(rf['thickness_scope']==source['thickness_scope'],'RF spectral thickness scope changed')
        width=verify_width_chain(source,spec,scaled.report,rf['small_tip_half_power_width_m'],rotated=rotated)
        original_seq=_read_sequence(directory/'execution.seq',template=False)
        final_seq=_read_sequence(execution,template=False)
        require(final_seq.check_timing()[0],'Composed sequence timing failed')
        peaks=scale.check_gradient_limits(final_seq,limits)
        trajectory=verify_composed_kspace(original_seq,final_seq,spec,frame)
        require(_sha(_read_planning_file(template))==tid and _sha(_read_planning_file(execution))==eid
                and _sha(_read_planning_file(native))==scaled_hash,'Composed candidate bytes changed')
        report=dict(schema_version=2,status=PREVIEW_STATUS,plan=plan,
                    source_template_sha256=source['template_id'],source_execution_sha256=source['execution_sha256'],
                    scaled_template_sha256=scaled_hash,scaled_execution_sha256=scaled_exec_hash,
                    derived_template_sha256=tid,execution_sha256=eid,
                    target_fov_m=dict(recon=list(spec.target_recon_fov_m),encoded=list(spec.target_encoded_fov_m)),
                    physical_timing_s=mat['physical_timing_s'],duration_s=mat['duration_s'],validation=checks,
                    final_rf_half_power_width_m=width,thickness_scope=rf['thickness_scope'],
                    offline_limits=vars(limits).copy(),final_gradient_peaks=peaks,trajectory_comparison=trajectory,
                    acquisition='not_authorized',hardware='not_checked')
        # Return detached serializable reports (not paths to temporary files).
        json.dumps([report,mat,derivation],allow_nan=False)
        require(compiler.read_planning_source(folder,**args)==source,'Draft changed during size compilation')
        planning.resolve_bound_reference(plan['reference'],completed_root,exam_id)
        require(planned_task.draft_revision(folder,exam_id=exam_id)==revision,'Stale planning draft revision')
        return SizePosePreview(scaled,template_bytes,execution_bytes,deepcopy(mat),deepcopy(derivation),deepcopy(report))
