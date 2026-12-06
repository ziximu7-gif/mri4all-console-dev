"""Atomic publication of a compiled selective-2D plan into the same draft.

Linux only: exchange whole directories, while both carry the existing LOCK.
A commit is a local provenance receipt, not a scanner safety authorization.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from sequence_backend.snapshot import FILES, read_snapshot, require
from sequence_backend import planned_snapshot as ps

COMMIT_KEY = 'pulseq_planning_commit'
COMMIT_PROFILE = 'committed_selective_2d_plan_v1'
COMMIT_PROFILE_V2 = 'committed_selective_2d_inplane_plan_v2'
EMPTY_DIRS = ('rawdata', 'dicom', 'temp', 'other')


def _snapshot_files(directory, snapshot):
    directory = Path(directory)
    if 'planning' not in snapshot['validation']:
        return ps._files(directory)
    require(directory.is_dir() and not directory.is_symlink()
            and {p.name for p in directory.iterdir()} == set(FILES) | {ps.SOURCE_DIRECTORY, ps.DERIVATION_FILE},
            'Unexpected planned snapshot files')
    result = {name: ps._digest(directory/name) for name in (*FILES, ps.DERIVATION_FILE)}
    result.update({ps.SOURCE_DIRECTORY+'/'+key: value for key,value in ps._files(directory/ps.SOURCE_DIRECTORY).items()})
    return result


def _receipt(scan, snapshot, directory):
    link = snapshot['validation']['planning']
    source = link['plan']['source']
    require(source['scan_id'] == scan.id and source['exam_id'] == scan.exam.id,
            'Planned snapshot does not belong to this ScanTask')
    sized=link['profile']==ps.SIZE_PROFILE
    return dict(schema_version=2 if sized else 1, profile=COMMIT_PROFILE_V2 if sized else COMMIT_PROFILE, scan_id=scan.id,
                exam_id=scan.exam.id, execution_sha256=snapshot['execution_sha256'],
                template_id=snapshot['template_id'], protocol_id=snapshot['protocol_id'],
                snapshot_files_sha256=_snapshot_files(directory, snapshot), hardware='not_checked')


def require_committed_plan(folder, scan, snapshot):
    """Verify same-task receipt and exact bytes; ordinary tasks are unchanged.

    This is not a signature against a malicious local user. A prepared snapshot
    copied into a different ScanTask, or with a missing receipt, stays blocked.
    No live reference is needed after admission: execution.seq is authoritative.
    """
    other = getattr(scan, 'other', {})
    require(isinstance(other, dict), 'Invalid task metadata')
    if 'planning' not in snapshot['validation']:
        require(COMMIT_KEY not in other, 'Unexpected planning commit on an ordinary snapshot')
        return None
    require(COMMIT_KEY in other, 'Planned snapshot must be committed before scheduling or execution')
    directory = Path(folder)/'seq'
    require(read_snapshot(directory) == snapshot, 'Committed snapshot changed')
    expected = _receipt(scan, snapshot, directory)
    require(other[COMMIT_KEY] == expected, 'Planned snapshot commit receipt mismatch')
    p = scan.pulseq
    require(p is not None and all(getattr(p,k) == snapshot[k] for k in ('template_id','protocol_id','execution_sha256'))
            and scan.parameters == snapshot['parameters_s'], 'Committed task identity mismatch')
    return snapshot['validation']['planning']


def planned_preview_options(snapshot, *, threads, timeout_s):
    """Construct only the exact prescribed mode, never a new geometry request."""
    from common.koma_preview import SharedWaterPreviewOptions, ObliqueWaterPreviewOptions
    from sequence_backend.fov_position import OBLIQUE_STATUS
    require('planning' in snapshot['validation'], 'Expected a planned snapshot')
    position = snapshot['validation']['fov_position']
    if position['status'] == OBLIQUE_STATUS:
        return ObliqueWaterPreviewOptions(threads=threads, timeout_s=timeout_s)
    require(position['status'] == 'passed_orthogonal_rf_adc_fov', 'Unsupported planned position status')
    normal = np.abs(np.asarray(position['logical_to_scanner'],dtype=float)[:,2])
    axis = int(normal.argmax()); unit = np.eye(3)[axis]
    require(np.array_equal(normal,unit), 'Expected signed orthogonal planned normal')
    offset = float(unit @ np.asarray(position['center_scanner_m'],dtype=float))*1000.
    return SharedWaterPreviewOptions(sampling='shared_water',normal_axis='xyz'[axis],
                                     offset_mm=offset,threads=threads,timeout_s=timeout_s)


def _capture(folder, *, queue_root, exam_id, locked=False):
    from sequence_backend.planned_execution import _read_draft
    folder = Path(folder).absolute()
    require(folder.is_dir() and not folder.is_symlink(), 'Missing or unsafe draft folder')
    before = folder.stat()
    scan_bytes = ps._read_planning_file(folder/'scan.json')
    kwargs = dict(queue_root=queue_root,exam_id=exam_id)
    if locked:
        kwargs['_locked'] = True
    scan, snapshot = _read_draft(folder, **kwargs)
    require_committed_plan(folder,scan,snapshot)
    require(scan.journal.fail_stage == 'none' and not scan.journal.failed_at
            and not scan.journal.acquisition_start and not scan.journal.reconstruction_start,
            'Only an untouched acquisition draft can be replanned')
    names = {'scan.json','seq',*EMPTY_DIRS}
    if locked:
        names.add('LOCK')
    require({p.name for p in folder.iterdir()} == names, 'Unexpected files in planning draft')
    for name in EMPTY_DIRS:
        path = folder/name
        require(path.is_dir() and not path.is_symlink() and not any(path.iterdir()),
                'Planning requires empty task output directories: '+name)
    files = _snapshot_files(folder/'seq',snapshot)
    after = folder.stat()
    require((before.st_dev,before.st_ino)==(after.st_dev,after.st_ino)
            and ps._read_planning_file(folder/'scan.json')==scan_bytes
            and read_snapshot(folder/'seq')==snapshot
            and _snapshot_files(folder/'seq',snapshot)==files,
            'Draft changed during revision read')
    # The inode makes even an identical replacement a new local edit revision.
    revision = hashlib.sha256(json.dumps(dict(device=before.st_dev,inode=before.st_ino,
        scan_sha256=hashlib.sha256(scan_bytes).hexdigest(),files=files),sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return scan,snapshot,revision


def draft_revision(folder, *, exam_id):
    from common.constants import mri4all_paths
    return _capture(folder,queue_root=mri4all_paths.DATA_QUEUE_ACQ,exam_id=exam_id)[2]


def _exchange_directories(left, right):
    """One Linux renameat2 transaction; no unsafe two-rename fallback."""
    require(sys.platform.startswith('linux'), 'Atomic planning commit requires Linux renameat2')
    libc = ctypes.CDLL(None,use_errno=True)
    require(hasattr(libc,'renameat2'), 'Atomic planning commit requires renameat2 support')
    exchange = libc.renameat2
    exchange.argtypes = [ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    exchange.restype = ctypes.c_int
    AT_FDCWD, RENAME_EXCHANGE = -100, 2
    if exchange(AT_FDCWD,os.fsencode(left),AT_FDCWD,os.fsencode(right),RENAME_EXCHANGE) != 0:
        err = ctypes.get_errno()
        raise OSError(err,os.strerror(err),str(left))


def commit_plan(folder, plan, *, exam_id, expected_revision, limits=None):
    """Compile outside the queue, then atomically replace an unscheduled draft.

    The caller obtains expected_revision before presenting a plan for editing.
    Recheck it under LOCK immediately before publishing. Failed compilation,
    stale drafts, changed references or unsupported filesystems publish nothing.
    Do not mark PREPARED: scheduling remains a separate explicit operation.
    """
    from common.constants import mri4all_paths, mri4all_files
    from common import pulseq_planning as planning
    from common.koma_preview import check_preview_request
    root = Path(mri4all_paths.DATA_QUEUE_ACQ).resolve()
    completed = Path(mri4all_paths.DATA_COMPLETE).resolve()
    folder = Path(folder).absolute()
    args = dict(queue_root=root,exam_id=exam_id)
    scan, current, revision = _capture(folder,**args)
    require(revision == expected_revision, 'Stale planning draft revision')
    sized=ps.is_size_plan(plan)
    if sized:
        from sequence_backend.inplane_scaling import GradientLimits
        require(isinstance(limits,GradientLimits),'Explicit offline GradientLimits required for size commit')
    else:
        require(limits is None,'Offline size limits supplied for a rigid plan')
        require(current['validation'].get('planning',{}).get('profile')!=ps.SIZE_PROFILE,
                'Size-aware draft requires a size-aware plan')
    # Stage beside (not inside) the queue. Same-filesystem is essential.
    with tempfile.TemporaryDirectory(prefix='.planning-commit-',dir=root.parent,ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp)/'replacement'; stage.mkdir()
        require(stage.stat().st_dev == folder.stat().st_dev, 'Planning commit requires the same filesystem')
        for name in EMPTY_DIRS:
            (stage/name).mkdir()
        candidate = stage/'seq'
        kwargs=dict(expected_revision=revision,limits=limits) if sized else {}
        prepared = ps.prepare_planned_snapshot(folder,plan,candidate,completed_root=completed,**args,**kwargs)
        link = prepared['validation']['planning']
        require((link['profile']==ps.SIZE_PROFILE)==sized,'Prepared plan profile differs from requested commit')
        require(read_snapshot(candidate) == prepared, 'Prepared snapshot changed')
        source_dir = folder/'seq'
        if 'planning' in current['validation']:
            source_dir /= ps.SOURCE_DIRECTORY
        require(ps._files(source_dir) == link['source_files_sha256'], 'Prepared source differs from current original')
        # Reuse the same queue admission physics (no Koma worker here).
        options = planned_preview_options(prepared,threads=1,timeout_s=900)
        check_preview_request(prepared,candidate/'execution.seq',options)
        planning.resolve_bound_reference(link['plan']['reference'],completed,exam_id)
        updated = scan.model_copy(deep=True)
        updated.pulseq.template_id = prepared['template_id']
        updated.pulseq.execution_sha256 = prepared['execution_sha256']
        require(updated.pulseq.protocol_id == prepared['protocol_id']
                and updated.parameters == prepared['parameters_s'], 'Planning changed protocol parameters')
        updated.other[COMMIT_KEY] = _receipt(updated,prepared,candidate)
        (stage/'scan.json').write_text(json.dumps(updated.model_dump(),indent=4,allow_nan=False)+'\n',encoding='utf-8')
        require_committed_plan(stage,updated,prepared)
        lock = folder/mri4all_files.LOCK
        (stage/mri4all_files.LOCK).touch(exist_ok=False)
        lock.touch(exist_ok=False)
        try:
            _, _, last_revision = _capture(folder,**args,locked=True)
            require(last_revision == revision, 'Stale planning draft revision')
            planning.resolve_bound_reference(link['plan']['reference'],completed,exam_id)
            require_committed_plan(stage,updated,prepared)
            # Keep task folder permissions; preserve the public folder name and
            # scan number. Neither the old nor new directory is unlocked here.
            shutil.copystat(folder,stage)
            _exchange_directories(folder,stage)
        finally:
            # After exchange this is the new lock; on failure it is the old one.
            # No PREPARED marker was ever created. Old task now outside queue.
            lock.unlink()
    return prepared


def require_planned_options(snapshot, options):
    """The planned geometry cannot be overridden by a worker launch request."""
    from common.koma_preview import parse_preview_options
    if 'planning' in snapshot['validation']:
        require(options is not None, 'Missing planned preview request')
        options = parse_preview_options(options)
        expected = planned_preview_options(snapshot,threads=options.threads,timeout_s=options.timeout_s)
        require(options == expected, 'Worker request differs from the committed FOV prescription')
