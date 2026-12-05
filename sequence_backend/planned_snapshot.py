"""Prepare immutable planned snapshots, before task commit or queue authorization.

The five standard files describe the derived template and its final execution.
The original five-file snapshot is archived, not executed. No ScanTask is edited.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .registry import read_bytes, ImportRejected, jsonable, MAX_FILE_BYTES
from .snapshot import FILES, require

SOURCE_DIRECTORY = 'planning_source'
DERIVATION_FILE = 'planning_derivation.json'
PROFILE = 'planned_selective_2d_snapshot_v1'
STATUS = 'prepared_not_committed'
DIMENSIONS = ('recon_matrix', 'encoded_matrix', 'recon_fov_m', 'encoded_fov_m')
THICKNESS_SCOPE = 'small_tip_spectral_prediction_not_bloch_or_nominal_thickness'


def _read_planning_file(path):
    """Read exact bytes of a known snapshot input, with a bounded size.

    registry.read_bytes is a Pulseq-specific reader, not a generic file API.
    Preserve its .seq admission policy; JSON reports have their own bounded
    binary read so whitespace and encoding bytes remain part of the digest.
    """
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe planning file: '+str(path.name))
    suffix = path.suffix.lower()
    if suffix == '.seq':
        return read_bytes(path)
    require(suffix == '.json', 'Unsupported planning file type: '+str(path.name))
    with path.open('rb') as f:
        data = f.read(MAX_FILE_BYTES + 1)
    require(len(data) <= MAX_FILE_BYTES, 'Planning JSON exceeds file size limit: '+str(path.name))
    return data


def _digest(path):
    return hashlib.sha256(_read_planning_file(path)).hexdigest()


def _json(path):
    path = Path(path)
    require(path.suffix.lower() == '.json', 'Expected a planning JSON report')
    return json.loads(_read_planning_file(path).decode('utf-8'))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _files(directory):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), 'Missing or unsafe planning source directory')
    require({p.name for p in directory.iterdir()} == set(FILES), 'Unexpected archived source files')
    return {name: _digest(directory/name) for name in FILES}


def _sha(value):
    return isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _positive(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value > 0


def _nonempty(value):
    return isinstance(value,str) and bool(value.strip())


def _near(a,b,shape):
    aa,bb=np.asarray(a),np.asarray(b)
    return (aa.shape==bb.shape==shape and aa.dtype.kind in 'iuf' and bb.dtype.kind in 'iuf'
            and np.all(np.isfinite(aa)) and np.all(np.isfinite(bb))
            and np.allclose(aa,bb,rtol=0,atol=1e-8))


def validate_linkage(directory, snapshot, materialization):
    """Verify report/byte linkage only; never grant acquisition authorization."""
    from .snapshot import read_snapshot
    from .slice_geometry import proper_rotation
    from .fov_position import OBLIQUE_STATUS
    directory = Path(directory)
    v = snapshot['validation']
    link = v['planning']
    require(isinstance(link,dict) and set(link)=={'schema_version','profile','status','plan',
            'source_files_sha256','derivation_sha256','final_rf_half_power_width_m','thickness_scope'},
            'Invalid planned snapshot record')
    require(link['schema_version']==1 and link['profile']==PROFILE and link['status']==STATUS,
            'Unsupported planned snapshot status/profile')
    archived=directory/SOURCE_DIRECTORY
    require(_files(archived)==link['source_files_sha256'], 'Archived planning source hash mismatch')
    source=read_snapshot(archived, _allow_planned=False)
    require(not source['validation'].get('localizer_audit') and not source['validation'].get('fov_position'),
            'Planning source must be the original unpositioned single-plane snapshot')
    plan=link['plan']
    require(isinstance(plan,dict) and set(plan)=={'schema_version','profile','source','reference','target'}
            and plan['schema_version']==1 and plan['profile']=='imported_selective_2d_plan_v1',
            'Invalid archived planning record')
    p=plan['source']; reference=plan['reference']; target=plan['target']
    require(all(p[k]==source[k] for k in ('template_id','protocol_id','execution_sha256','parameters_s'))
            and snapshot['protocol_id']==source['protocol_id']
            and snapshot['parameters_s']==source['parameters_s']
            and snapshot['name']==source['name'], 'Planning source or protocol identity mismatch')
    require(all(p[k]==source['validation']['metadata'][k]==v['metadata'][k] for k in DIMENSIONS),
            'Locked planning dimensions changed')
    require(v['metadata']['recon_matrix'][2]==v['metadata']['encoded_matrix'][2]==1
            and v.get('localizer_audit') is None, 'Expected one selective 2D planned image')
    require(_nonempty(p['exam_id']) and _nonempty(p['scan_id'])
            and isinstance(reference,dict) and set(reference)=={'exam_id','scan_id','execution_sha256',
                'mrd_sha256','image_sha256','geometry_sha256','reference_fov_m'}
            and reference['exam_id']==p['exam_id'] and _nonempty(reference['scan_id'])
            and reference['scan_id']!=p['scan_id'] and _positive(reference['reference_fov_m'])
            and all(_sha(reference[k]) for k in ('execution_sha256','mrd_sha256','geometry_sha256'))
            and isinstance(reference['image_sha256'],list) and len(reference['image_sha256'])==3
            and all(_sha(x) for x in reference['image_sha256']), 'Invalid archived Localizer reference binding')
    require(isinstance(target,dict) and set(target)=={'center_scanner_m','logical_to_scanner'},
            'Invalid archived planning target')
    frame=proper_rotation(target['logical_to_scanner'])
    old=proper_rotation(p['source_logical_to_scanner'])
    # The existing compiler, not this linkage check, verifies physical bounds.
    require(_near(target['center_scanner_m'],target['center_scanner_m'],(3,)), 'Invalid planning centre')
    changed=not np.allclose(frame,old,rtol=0,atol=1e-10)
    expected_status=OBLIQUE_STATUS if changed else 'passed_orthogonal_rf_adc_fov'
    expected_operation='rigid_fov_rotation_offline_v1' if changed else 'orthogonal_rf_adc_fov_position_v1'
    position=v['fov_position']
    require(position['execution_sha256']==snapshot['execution_sha256']
            and position['status']==expected_status and position['hardware']=='not_checked'
            and _near(position['center_scanner_m'],target['center_scanner_m'],(3,))
            and _near(position['logical_to_scanner'],frame,(3,3)), 'Planned final geometry or identity mismatch')
    require(materialization['verification']['serialization']=='passed', 'Planned serialization not verified')
    require(link['thickness_scope']==p['thickness_scope']==THICKNESS_SCOPE
            and _positive(link['final_rf_half_power_width_m']) and _positive(p['rf_half_power_width_m']),
            'Invalid planned RF width estimate')
    derivative=directory/DERIVATION_FILE
    require(_digest(derivative)==link['derivation_sha256'], 'Planning derivation hash mismatch')
    d=_json(derivative)
    require(d['schema_version']==1 and d['operation']==expected_operation
            and d['source_template_sha256']==source['template_id']
            and d['derived_template_sha256']==snapshot['template_id']
            and d['hardware']=='not_checked', 'Planning derivation identity mismatch')
    # Derivation audit is for the derived default timing. It need not have the
    # same execution hash as the final edited TE/TR. Compare spatial target only.
    da=d['fov_position']
    require(da['status']==expected_status and da['hardware']=='not_checked'
            and _sha(da['execution_sha256'])
            and _near(da['center_scanner_m'],target['center_scanner_m'],(3,))
            and _near(da['logical_to_scanner'],frame,(3,3)), 'Planning derivation geometry mismatch')


def prepare_planned_snapshot(folder, plan, destination, *, queue_root, completed_root, exam_id):
    """Compile from the unmodified draft and bind an immutable source archive.

    This is a staged snapshot, not a commit operation. Only the same-task
    transaction in common.planned_task can publish a schedulable receipt.
    """
    from . import planned_execution as compiler
    from .snapshot import read_snapshot, copy_snapshot
    from .library import validate_execution
    from common import pulseq_planning as planning
    args=dict(queue_root=queue_root,completed_root=completed_root,exam_id=exam_id)
    destination=compiler._check_output(destination,queue_root,completed_root)
    folder=Path(folder).absolute()
    scan,active=compiler._read_draft(folder,queue_root=queue_root,exam_id=exam_id)
    source_dir,original=compiler._original_snapshot(folder,active)
    with tempfile.TemporaryDirectory(prefix='.planned-snapshot-',dir=destination.parent) as tmp:
        root=Path(tmp); stage=root/'snapshot'; stage.mkdir()
        archive=stage/SOURCE_DIRECTORY; archive.mkdir()
        source_files=_files(source_dir)
        require(copy_snapshot(source_dir,archive)==original and _files(archive)==source_files,
                'Original draft changed during archive')
        preview=root/'preview'
        report=compiler.compile_plan(folder,plan,preview,**args)
        require(_json(preview/'planning.json')==report
                and report['schema_version']==1 and report['status']=='compiled_planning_preview_only'
                and report['acquisition']=='not_authorized' and report['hardware']=='not_checked',
                'Invalid compiled preview report')
        for name in ('template.seq','execution.seq','materialization.json'):
            _digest(preview/name)
            shutil.copyfile(preview/name,stage/name)
        _digest(preview/'derivation.json')
        shutil.copyfile(preview/'derivation.json',stage/DERIVATION_FILE)
        tid,eid=(_digest(stage/n) for n in ('template.seq','execution.seq'))
        material=_json(stage/'materialization.json')
        require(report['derived_template_sha256']==tid and report['execution_sha256']==eid
                and report['physical_timing_s']==material['physical_timing_s']
                and material['requested_s']==original['parameters_s'], 'Compiled planning identity or timing mismatch')
        checks=validate_execution(stage/'execution.seq',material,tid)
        require(checks==report['validation'], 'Fresh planned execution validation differs from preview')
        p=report['plan']['source']
        require(p['scan_id']==scan.id and p['exam_id']==exam_id, 'Planning draft task identity mismatch')
        # Preserve saved preset identity; the derived template ID is the actual
        # template bytes from which the final execution was materialized.
        protocol=dict(schema_version=1,id=original['protocol_id'],template_id=tid,
                      name=original['name'],parameters_s=original['parameters_s'])
        validation=dict(schema_version=1,template_id=tid,execution_sha256=eid,
            parameters_s=original['parameters_s'],physical_timing_s=material['physical_timing_s'],
            duration_s=material['duration_s'],metadata=checks['metadata'],grid=checks['grid'],
            fov_position=checks['fov_position'],status='validated_for_editing',
            verification=dict(format_timing='passed',static_metadata='passed',physical_grid='passed',
                requested_timing='passed',simulation='not_checked',reconstruction='not_checked',hardware='not_checked'),
            planning=dict(schema_version=1,profile=PROFILE,status=STATUS,plan=report['plan'],
                source_files_sha256=source_files,derivation_sha256=_digest(stage/DERIVATION_FILE),
                final_rf_half_power_width_m=report['final_rf_half_power_width_m'],
                thickness_scope=report['thickness_scope']))
        _write(stage/'protocol.json',protocol); _write(stage/'validation.json',jsonable(validation))
        result=read_snapshot(stage)
        scan2,active2=compiler._read_draft(folder,queue_root=queue_root,exam_id=exam_id)
        require(scan2.id==scan.id and active2==active and _files(source_dir)==source_files,
                'Original draft changed during planned snapshot preparation')
        planning.resolve_bound_reference(result['validation']['planning']['plan']['reference'],completed_root,exam_id)
        require(not destination.exists() and not destination.is_symlink(), 'Planned snapshot output already exists')
        stage.rename(destination)
    return result
