"""Read-only planning contracts for imported selective 2D Pulseq drafts.

Reference images and acquisition geometry are independent. This module owns
no GUI state, changes no ScanTask, and does not authorize acquisition.
"""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from copy import deepcopy

import numpy as np

from common.geometry import ScanGeometry
from common.localizer_reference import (is_imported_localizer,
                                        read_completed_localizer_reference)
from sequence_backend.fov_position import _centre
from sequence_backend.registry import jsonable
from sequence_backend.slice_geometry import proper_rotation
from sequence_backend.snapshot import require


def reference_binding(reference):
    """Store identities, never a GUI object, path, or a previous target FOV."""
    require(len(reference.planes) == 3 and [p.slc for p in reference.planes] == [0,1,2],
            'Expected complete Localizer reference')
    geometry = []
    for plane in reference.planes:
        g = plane.geometry
        geometry.append(dict(slc=plane.slc,position_m=list(plane.position_m),
            midpoint_m=g.center_scanner_m.tolist(),basis_scanner=g.basis_scanner.tolist(),
            width_m=g.width_m,height_m=g.height_m,rows=g.rows,columns=g.columns))
    geometry_bytes = json.dumps(jsonable(geometry),sort_keys=True,separators=(',',':'),
                                allow_nan=False).encode('utf-8')
    return dict(exam_id=reference.exam_id, scan_id=reference.scan_id,
                execution_sha256=reference.execution_sha256, mrd_sha256=reference.mrd_sha256,
                image_sha256=[p.image_sha256 for p in reference.planes],
                geometry_sha256=hashlib.sha256(geometry_bytes).hexdigest(),
                reference_fov_m=reference.reference_fov_m)


def resolve_reference(completed_root, exam_id, *, scan_id=None):
    """Select latest completed imported reference, or exactly the bound ID.

    No display cache or filename/sequence-name guessing. The folder name is
    only the existing queue naming convention, checked against ScanTask.
    Never fall back silently if the selected reference's files fail validation.
    """
    from common import task
    from common.constants import mri4all_defs
    root = Path(completed_root).resolve()
    require(isinstance(exam_id,str) and exam_id and root.is_dir(), 'Missing completed exam directory')
    require(scan_id is None or isinstance(scan_id,str) and scan_id, 'Invalid reference scan ID')
    prefix = exam_id + mri4all_defs.SEP + 'scan_'
    candidates = []
    for folder in root.iterdir():
        if not folder.name.startswith(prefix) or folder.is_symlink() or not folder.is_dir():
            continue
        scan = task.read_task(folder)
        if scan is None or scan.exam.id != exam_id or not is_imported_localizer(scan):
            continue
        p = scan.pulseq
        if (p is None or p.status != 'reconstructed' or p.acquisition_mode != 'koma_mrpro'
                or scan.journal.fail_stage != 'none' or not scan.journal.reconstruction_end):
            continue
        require(type(scan.scan_number) is int and scan.scan_number > 0 and scan.id
                and folder.name == prefix + str(scan.scan_number), 'Invalid completed Localizer task identity')
        if scan_id is None or scan.id == scan_id:
            candidates.append((scan.scan_number,folder,scan))
    require(candidates, 'No completed imported Localizer reference in this examination')
    require(len({x[2].id for x in candidates}) == len(candidates), 'Duplicate Localizer scan ID')
    if scan_id is not None:
        require(len(candidates) == 1, 'Ambiguous bound Localizer reference')
    _, folder, scan = max(candidates, key=lambda x:x[0])
    return read_completed_localizer_reference(folder,scan,completed_root=root,exam_id=exam_id)


def resolve_bound_reference(binding, completed_root, exam_id):
    require(isinstance(binding,dict) and binding.get('exam_id') == exam_id
            and isinstance(binding.get('scan_id'),str) and binding['scan_id'],
            'Invalid or cross-examination Localizer binding')
    reference = resolve_reference(completed_root,exam_id,scan_id=binding['scan_id'])
    require(reference_binding(reference) == binding, 'Bound Localizer reference has changed')
    return reference


def _positive_vector(values, name):
    a = np.asarray(values)
    require(a.shape == (3,) and a.dtype.kind in 'iuf' and np.all(np.isfinite(a))
            and np.all(a > 0), 'Invalid ' + name)
    return a.astype(float)


def source_description(snapshot, *, scan_id, exam_id, frame, center_m, rf_audit):
    """Create the locked geometry contract from an independently audited source.

    Compiler extent uses the recon FOV, while display thickness is the RF
    small-tip spectral half-power width, not nominal or measured Bloch width.
    """
    v = snapshot['validation']; m = v['metadata']
    require(not v.get('localizer_audit') and not v.get('fov_position'),
            'Planning source must be an unpositioned single-plane template')
    require(isinstance(scan_id,str) and scan_id and isinstance(exam_id,str) and exam_id
            and m['recon_matrix'][2] == m['encoded_matrix'][2] == 1,
            'Expected a selective 2D draft')
    frame = proper_rotation(frame)
    require(np.array_equal(frame,np.rint(frame)), 'Initial planning source must have an orthogonal scanner frame')
    rfov = _positive_vector(m['recon_fov_m'],'reconstruction FOV')
    efov = _positive_vector(m['encoded_fov_m'],'encoded FOV')
    center = _centre(center_m,frame,m)
    require(np.max(np.abs((frame.T @ center)[:2])) <= 1e-12,
            'Unpositioned source must have zero in-plane centre')
    require(rf_audit['execution_sha256'] == snapshot['execution_sha256']
            and rf_audit['status'] == 'passed_offline_rf_geometry'
            and rf_audit['hardware'] == 'not_checked'
            and rf_audit['thickness_scope'] == 'small_tip_spectral_prediction_not_bloch_or_nominal_thickness',
            'Invalid RF planning source audit')
    width = rf_audit['small_tip_half_power_width_m']
    require(isinstance(width,(float,int)) and not isinstance(width,bool)
            and math.isfinite(width) and width > 0, 'Invalid RF spectral width')
    return jsonable(dict(scan_id=scan_id,exam_id=exam_id,template_id=snapshot['template_id'],
        protocol_id=snapshot['protocol_id'],execution_sha256=snapshot['execution_sha256'],
        parameters_s=snapshot['parameters_s'],recon_matrix=m['recon_matrix'],encoded_matrix=m['encoded_matrix'],
        recon_fov_m=rfov.tolist(),encoded_fov_m=efov.tolist(),source_center_scanner_m=center.tolist(),
        source_logical_to_scanner=frame.tolist(),rf_half_power_width_m=float(width),
        thickness_scope=rf_audit['thickness_scope'],capabilities=dict(translate=True,
            request_rotation=True,resize=False,change_thickness=False),hardware='not_checked'))


def _target(source, binding, center_m, frame):
    require(source['exam_id'] == binding['exam_id'], 'Planning reference belongs to a different examination')
    require(source['scan_id'] != binding['scan_id'], 'A draft cannot reference itself')
    frame = proper_rotation(frame)
    center = _centre(center_m,frame,source)
    fov = binding['reference_fov_m']
    require(isinstance(fov,(int,float)) and not isinstance(fov,bool) and math.isfinite(fov) and fov > 0,
            'Invalid Localizer reference extent')
    require(np.all(np.abs(center) <= fov/2), 'Planning centre outside the Localizer reference volume')
    # The existing compiler first translates in the original scanner frame,
    # then rotates; enforce its source-space limits as well.
    old = proper_rotation(source['source_logical_to_scanner'])
    _centre((old @ frame.T) @ center,old,source)
    return dict(center_scanner_m=center.tolist(),logical_to_scanner=frame.tolist())


def create_plan(source, reference):
    binding = reference_binding(reference)
    return dict(schema_version=1,profile='imported_selective_2d_plan_v1',
                source=deepcopy(source),reference=binding,
                target=_target(source,binding,source['source_center_scanner_m'],
                               source['source_logical_to_scanner']))


def validate_plan(plan, source, reference):
    """Rebind to freshly read input identities before using a serialized plan."""
    require(isinstance(plan,dict) and set(plan) == {'schema_version','profile','source','reference','target'}
            and plan['schema_version'] == 1 and plan['profile'] == 'imported_selective_2d_plan_v1',
            'Unsupported planning record')
    require(plan['source'] == source, 'Planning draft source has changed')
    binding = reference_binding(reference)
    require(plan['reference'] == binding, 'Planning reference has changed')
    target = plan['target']
    require(isinstance(target,dict) and set(target) == {'center_scanner_m','logical_to_scanner'},
            'Planning allows centre and frame only; dimensions are locked')
    return _target(source,binding,target['center_scanner_m'],target['logical_to_scanner'])


def update_plan(plan, source, reference, *, center_m, frame):
    validate_plan(plan,source,reference)
    updated = deepcopy(plan)
    updated['target'] = _target(source,reference_binding(reference),center_m,frame)
    return updated


def compiler_geometry(plan):
    """Existing compiler requires the declared recon FOV, including third extent."""
    target = plan['target']
    return ScanGeometry(np.asarray(target['center_scanner_m'],dtype=float),
                        np.asarray(plan['source']['recon_fov_m'],dtype=float),
                        proper_rotation(target['logical_to_scanner']))


def display_geometry(plan):
    """Use actual RF spectral width for the 3D box, not recon FOV[2]."""
    geom = compiler_geometry(plan)
    fov = np.asarray(geom.fov_local_m,dtype=float).copy()
    fov[2] = plan['source']['rf_half_power_width_m']
    return ScanGeometry(geom.center_scanner_m,fov,geom.rotation_local_to_scanner)
