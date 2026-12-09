"""Compile and atomically replace an untouched Native scan draft.

Only the existing acquisition-queue draft is edited, never a library preset.
No PREPARED marker or acquisition authorization is created here.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
import shutil
import tempfile

from common.constants import mri4all_files, mri4all_paths, mri4all_taskdata
from common.types import ScanTask
from common import task
from sequence_backend.native_bundle import prepare_native_request_bundle, require

EMPTY_DIRS = (mri4all_taskdata.RAWDATA, mri4all_taskdata.DICOM,
              mri4all_taskdata.TEMP, mri4all_taskdata.OTHER)


def _capture(folder, *, exam_id, locked=False):
    folder = Path(folder).absolute()
    root = Path(mri4all_paths.DATA_QUEUE_ACQ).resolve()
    require(folder.is_dir() and not folder.is_symlink() and folder.parent.resolve() == root,
            'Only an existing acquisition-queue draft may be edited')
    names = {mri4all_files.TASK, mri4all_taskdata.SEQ, *EMPTY_DIRS}
    if locked:
        names.add(mri4all_files.LOCK)
    require({p.name for p in folder.iterdir()} == names,
            'Draft is locked, scheduled or contains unexpected files')
    for name in EMPTY_DIRS:
        path = folder / name
        require(path.is_dir() and not path.is_symlink() and not any(path.iterdir()),
                'Draft output directory is not empty: ' + name)
    path = folder / mri4all_files.TASK
    require(path.is_file() and not path.is_symlink(), 'Invalid draft scan.json')
    before = folder.stat()
    data = path.read_bytes()
    scan = ScanTask(**json.loads(data))
    require(bool(exam_id) and scan.exam.id == exam_id and bool(scan.id),
            'Draft does not belong to the current examination')
    journal = scan.journal
    require(not scan.results and journal.fail_stage == 'none'
            and not any(getattr(journal, key, '') for key in (
                'prepared_at', 'acquisition_start', 'acquisition_end',
                'reconstruction_start', 'reconstruction_end', 'failed_at')),
            'Only an untouched offline draft may be edited')
    bundle = task.read_native_draft(folder, scan)
    require(scan.native_bundle.status == 'offline_draft' and scan.native_bundle.koma_preview is None,
            'Only an unscheduled Native draft may be edited')
    after = folder.stat()
    require((before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)
            and path.read_bytes() == data and task.read_native_draft(folder, scan) == bundle,
            'Draft changed during revision read')
    identity = dict(device=before.st_dev, inode=before.st_ino,
                    task_sha256=hashlib.sha256(data).hexdigest(), bundle_id=bundle['bundle_id'])
    revision = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return scan, bundle, revision


def open_draft(folder, *, exam_id):
    """Return the verified scan, bundle and optimistic edit revision."""
    return _capture(folder, exam_id=exam_id)


def commit_draft(library, folder, values, *, exam_id, expected_revision):
    """Validate complete values and atomically replace scan.json and seq together.

    Reuse the commissioned Linux directory-exchange primitive used by planning.
    A stale edit, compiler rejection or unsupported filesystem changes nothing.
    """
    from common.planned_task import _exchange_directories
    folder = Path(folder).absolute()
    scan, current, revision = _capture(folder, exam_id=exam_id)
    require(revision == expected_revision, 'Stale Native draft revision; reload saved parameters')
    require(isinstance(values, Mapping) and set(values) == set(current['parameter_values']),
            'Supply the complete Native parameter selection')
    entry = library.get(current['template_id'])
    require(entry['sequence_name'] == current['sequence_name']
            and entry['provider_version'] == current['provider_version'],
            'Native draft provider or template changed')
    root = Path(mri4all_paths.DATA_QUEUE_ACQ).resolve()
    with tempfile.TemporaryDirectory(prefix='.native-draft-edit-', dir=root.parent,
                                     ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp) / 'replacement'
        stage.mkdir()
        require(stage.stat().st_dev == folder.stat().st_dev, 'Draft commit requires the same filesystem')
        for name in EMPTY_DIRS:
            (stage / name).mkdir()
        prepared = prepare_native_request_bundle(library, current['template_id'], values,
                                                 stage / mri4all_taskdata.SEQ,
                                                 name=scan.protocol_name)
        require(prepared['source_files'] == current['source_files']
                and prepared['template_id'] == current['template_id']
                and prepared['sequence_name'] == current['sequence_name']
                and prepared['provider_version'] == current['provider_version'],
                'Recompiled draft source differs from the original')
        updated = scan.model_copy(deep=True)
        updated.parameters = prepared['parameter_values']
        updated.native_bundle.bundle_id = prepared['bundle_id']
        updated.native_bundle.protocol_id = prepared['protocol_id']
        (stage / mri4all_files.TASK).write_text(
            json.dumps(updated.model_dump(), indent=4, allow_nan=False) + '\n', encoding='utf-8')
        require(task.read_native_draft(stage, updated) == prepared, 'Invalid replacement draft')
        lock = folder / mri4all_files.LOCK
        (stage / mri4all_files.LOCK).touch(exist_ok=False)
        lock.touch(exist_ok=False)
        try:
            _, _, last_revision = _capture(folder, exam_id=exam_id, locked=True)
            require(last_revision == revision, 'Stale Native draft revision; reload saved parameters')
            require(task.read_native_draft(stage, updated) == prepared, 'Replacement draft changed')
            shutil.copystat(folder, stage)
            _exchange_directories(folder, stage)
        finally:
            lock.unlink()
    return prepared
