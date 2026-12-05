"""Build a read-only offline FOV preview from an existing imported draft.

No new queue admission: the output is intentionally NOT a ScanTask snapshot.
It contains a derived template and exact final execution for later integration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from common.koma_preview import (SharedWaterPreviewOptions, ObliqueWaterPreviewOptions,
                                 check_preview_request)
from common import pulseq_planning as planning
from sequence_backend.fov_position import (_source_geometry, derive_fov_template,
    audit_fov_execution, OBLIQUE_STATUS)
from sequence_backend.oblique_rotation import derive_oblique_template
from sequence_backend.registry import jsonable, read_bytes
from sequence_backend.slice_geometry import audit_slice_file
from sequence_backend.slice_position import _read_sequence, SUPPORTED_DEFINITIONS
from sequence_backend.snapshot import require


def _hash(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def _read_draft(folder, *, queue_root, exam_id, _locked=False):
    from common import task
    from common.constants import mri4all_defs, mri4all_files
    folder = Path(folder).absolute()
    require(folder.is_dir() and not folder.is_symlink()
            and folder.parent.resolve() == Path(queue_root).resolve(), 'Planning needs an acquisition-queue draft')
    forbidden = (mri4all_files.PREPARED,mri4all_files.EDITING,mri4all_files.STOP)
    if not _locked:
        forbidden += (mri4all_files.LOCK,)
    else:
        lock = folder/mri4all_files.LOCK
        require(lock.is_file() and not lock.is_symlink(), 'Planning commit lock missing')
    require(not any((folder / state).exists() or (folder / state).is_symlink() for state in forbidden),
            'Planning draft is busy, scheduled or cancelled')
    scan = task.read_task(folder)
    require(scan is not None and scan.sequence == mri4all_defs.IMPORTED_PULSEQ and scan.pulseq is not None
            and scan.exam.id == exam_id and exam_id and scan.id
            and type(scan.scan_number) is int and scan.scan_number > 0
            and folder.name == exam_id + mri4all_defs.SEP + 'scan_' + str(scan.scan_number),
            'Expected an imported draft from this examination')
    p = scan.pulseq
    raw = folder/'rawdata'
    require(p.status == 'validated_draft' and p.acquisition_mode is None and p.koma_preview is None
            and not scan.results and raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()),
            'Planning needs an unscheduled, empty imported draft')
    require(not (folder/'seq').is_symlink(), 'Unsafe draft sequence directory')
    snapshot = task.read_imported_snapshot(folder,scan)
    from common.planned_task import require_committed_plan
    require_committed_plan(folder,scan,snapshot)
    return scan,snapshot


def _original_seqdir(folder):
    from .planned_snapshot import SOURCE_DIRECTORY
    seqdir = Path(folder)/'seq'
    archive = seqdir/SOURCE_DIRECTORY
    # The validated active snapshot binds this exact archive. Any concurrent
    # replacement is rejected by source hashes and the commit revision check.
    return archive if archive.exists() or archive.is_symlink() else seqdir


def _original_snapshot(folder, active):
    from .snapshot import read_snapshot
    seqdir = _original_seqdir(folder)
    if 'planning' in active['validation']:
        return seqdir, read_snapshot(seqdir, _allow_planned=False)
    require(seqdir == Path(folder)/'seq', 'Unexpected planning source archive')
    return seqdir, active


def read_planning_source(folder, *, queue_root, exam_id):
    """Require existing physics admission, not merely a metadata declaration."""
    from sequence_backend.library import validate_execution
    from sequence_backend.soft_delay import provider
    folder = Path(folder).absolute()
    scan,active = _read_draft(folder,queue_root=queue_root,exam_id=exam_id)
    seqdir,snapshot = _original_snapshot(folder,active)
    v = snapshot['validation']
    require(not v.get('localizer_audit') and not v.get('fov_position'),
            'Grouped or already positioned sources are not editable by this compiler')
    provider()
    template = _read_sequence(seqdir/'template.seq',template=True)
    require(set(template.definitions) <= SUPPORTED_DEFINITIONS, 'Unsupported or already positioned source definitions')
    execution = seqdir/'execution.seq'
    materialization = json.loads((seqdir/'materialization.json').read_text(encoding='utf-8'))
    checks = validate_execution(execution,materialization,snapshot['template_id'])
    require(checks['metadata'] == v['metadata'] and checks['grid'] == v['grid']
            and not checks.get('fov_position') and not checks.get('localizer_audit'),
            'Stored source validation differs from actual execution')
    frame,axis,offset = _source_geometry(execution,snapshot)
    normal = np.abs(frame[:,2]); center = normal * offset
    audit = audit_slice_file(execution,normal,offset)
    result = planning.source_description(snapshot,scan_id=scan.id,exam_id=exam_id,
                                         frame=frame,center_m=center,rf_audit=audit)
    scan2,snapshot2 = _read_draft(folder,queue_root=queue_root,exam_id=exam_id)
    require(scan2.id == scan.id and snapshot2 == active, 'Draft changed during planning source audit')
    return result


def initial_plan(folder, *, queue_root, completed_root, exam_id, reference_scan_id=None):
    source = read_planning_source(folder,queue_root=queue_root,exam_id=exam_id)
    from .snapshot import read_snapshot
    if _original_seqdir(folder) != Path(folder)/'seq':
        active = read_snapshot(Path(folder)/'seq')
        prior = active['validation']['planning']['plan']
        if reference_scan_id is None:
            reference = planning.resolve_bound_reference(prior['reference'],completed_root,exam_id)
            planning.validate_plan(prior,source,reference)
            return prior
        reference = planning.resolve_reference(completed_root,exam_id,scan_id=reference_scan_id)
        plan = planning.create_plan(source,reference)
        return planning.update_plan(plan,source,reference,
            center_m=prior['target']['center_scanner_m'],frame=prior['target']['logical_to_scanner'])
    reference = planning.resolve_reference(completed_root,exam_id,scan_id=reference_scan_id)
    return planning.create_plan(source,reference)


def _check_output(output, queue_root, completed_root):
    path = Path(output).absolute()
    require(path.parent.is_dir() and not path.exists() and not path.is_symlink(),
            'Choose a new preview directory under an existing parent')
    resolved = path.parent.resolve()/path.name
    for root in (queue_root,completed_root):
        root = Path(root).resolve()
        require(resolved != root and root not in resolved.parents and resolved not in root.parents,
                'Offline preview must be outside task directories')
    return resolved


def compile_plan(folder, plan, output, *, queue_root, completed_root, exam_id):
    """Re-audit inputs, derive a new template, materialize original TE/TR preset.

    The current draft and the completed reference are never edited. No protocol
    or queue authorization is created; the GUI commit transaction is a later step.
    """
    from sequence_backend.library import validate_execution
    from sequence_backend.soft_delay import materialize
    output = _check_output(output,queue_root,completed_root)
    folder = Path(folder).absolute()
    require(isinstance(plan,dict), 'Invalid planning record')
    source = read_planning_source(folder,queue_root=queue_root,exam_id=exam_id)
    reference = planning.resolve_bound_reference(plan.get('reference'),completed_root,exam_id)
    target = planning.validate_plan(plan,source,reference)
    # Use freshly audited source and reference, not the caller's cached fields.
    plan = planning.create_plan(source,reference)
    plan['target'] = target
    geometry = planning.compiler_geometry(plan)
    old_frame = np.asarray(source['source_logical_to_scanner'])
    # Match the existing compiler's unchanged-frame tolerance. Canonicalize
    # only a numerically identical prescription, not the actual trajectory.
    changed_frame = not np.allclose(old_frame,geometry.rotation_local_to_scanner,rtol=0,atol=1e-10)
    if not changed_frame:
        plan['target']['logical_to_scanner'] = old_frame.tolist()
        geometry = planning.compiler_geometry(plan)
        target = plan['target']
    with tempfile.TemporaryDirectory(prefix='.planned-preview-',dir=output.parent) as tmp:
        root = Path(tmp); derived = root/'derived'; candidate = root/'materialized'
        derive = derive_oblique_template if changed_frame else derive_fov_template
        derivation = derive(_original_seqdir(folder)/'template.seq',derived,geometry)
        template = derived/'template.seq'; derived_sha = _hash(template)
        require(derivation['source_template_sha256'] == source['template_id']
                and derivation['derived_template_sha256'] == derived_sha,
                'Derived template provenance mismatch')
        material = materialize(template,candidate,source['parameters_s'])
        execution = candidate/'execution_candidate.seq'
        checks = validate_execution(execution,material,derived_sha)
        sha = _hash(execution)
        require(sha == material['execution_sha256'] and material['requested_s'] == source['parameters_s'],
                'Planned execution identity or preset changed')
        for name in ('recon_matrix','encoded_matrix','recon_fov_m','encoded_fov_m'):
            require(checks['metadata'][name] == source[name], 'Locked planning dimension changed: '+name)
        snapshot = dict(execution_sha256=sha,validation=dict(checks,duration_s=material['duration_s']))
        record = audit_fov_execution(execution,snapshot)
        require(record is not None and record == checks.get('fov_position')
                and record['status'] == (OBLIQUE_STATUS if changed_frame else 'passed_orthogonal_rf_adc_fov'),
                'Missing or inconsistent final RF/ADC FOV audit')
        np.testing.assert_allclose(record['center_scanner_m'],target['center_scanner_m'],rtol=0,atol=1e-8)
        np.testing.assert_allclose(record['logical_to_scanner'],target['logical_to_scanner'],rtol=0,atol=1e-8)
        frame = geometry.rotation_local_to_scanner
        if changed_frame:
            options = ObliqueWaterPreviewOptions(threads=1)
        else:
            normal = np.abs(frame[:,2]); axis = 'xyz'[int(np.argmax(normal))]
            options = SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis=axis,
                                                offset_mm=float(normal @ geometry.center_scanner_m)*1000)
        rf_audit = check_preview_request(snapshot,execution,options)
        # Same envelope and rigidly transformed gradients have already passed
        # the existing derivation audit. Retain the measured spectral estimate
        # from the final serialized execution separately, without treating it
        # as nominal thickness or changing the sequence based on it.
        width = float(rf_audit['small_tip_half_power_width_m'])
        require(np.isfinite(width) and width > 0, 'Invalid final RF spectral width')
        report = jsonable(dict(schema_version=1,status='compiled_planning_preview_only',
            plan=plan,derived_template_sha256=derived_sha,execution_sha256=sha,
            validation=checks,physical_timing_s=material['physical_timing_s'],
            final_rf_half_power_width_m=width,thickness_scope=rf_audit['thickness_scope'],
            acquisition='not_authorized',hardware='not_checked'))
        stage = root/'publish'; stage.mkdir()
        shutil.copyfile(template,stage/'template.seq')
        shutil.copyfile(execution,stage/'execution.seq')
        shutil.copyfile(candidate/'materialization.json',stage/'materialization.json')
        shutil.copyfile(derived/'derivation.json',stage/'derivation.json')
        (stage/'planning.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(_hash(stage/'template.seq') == derived_sha and _hash(stage/'execution.seq') == sha,
                'Preview bytes changed during staging')
        # Re-read both independent tasks before publishing, not a GUI cache.
        require(read_planning_source(folder,queue_root=queue_root,exam_id=exam_id) == source,
                'Draft changed during planning compilation')
        planning.resolve_bound_reference(plan['reference'],completed_root,exam_id)
        require(not output.exists() and not output.is_symlink(), 'Preview output already exists')
        stage.rename(output)
    return report
