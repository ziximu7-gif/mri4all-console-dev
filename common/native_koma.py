"""Explicit, CPU-only scheduling for a verified Native raw acquisition draft."""
import json
from pathlib import Path
import tempfile

from common import helper, task, native_draft_edit
from common.constants import mri4all_files, mri4all_paths
from common.koma_preview import (KomaPreviewOptions, default_koma_preview,
                                 validate_cpu_capacity)
from sequence_backend.native_bundle import require
from sequence_backend.native_koma import check_profile


# Match the validated standalone GRE run without changing the legacy preview.
DEFAULT_NATIVE_KOMA_TIMEOUT_S = 1800
FAILURE_KEY = 'native_koma_failure'


def default_native_koma_options():
    return KomaPreviewOptions(threads=default_koma_preview().threads,
                              timeout_s=DEFAULT_NATIVE_KOMA_TIMEOUT_S,
                              sampling='lattice')


def validate_options(options):
    # Never accept the legacy hardware modes or shared/oblique prescriptions.
    return validate_cpu_capacity(KomaPreviewOptions.model_validate(options))


def _atomic_json(folder, data):
    with tempfile.TemporaryDirectory(prefix='.native-koma-request-', dir=folder) as tmp:
        candidate = Path(tmp) / mri4all_files.TASK
        candidate.write_bytes(data)
        candidate.replace(folder / mri4all_files.TASK)


def schedule_native_koma(folder, *, exam_id, expected_revision, options):
    """Publish the persisted Native request under the same queue LOCK as edits."""
    options = validate_options(options)
    folder = Path(folder).absolute()
    require(folder.is_dir() and not folder.is_symlink()
            and folder.parent.resolve() == Path(mri4all_paths.DATA_QUEUE_ACQ).resolve(),
            'Only acquisition-queue Native drafts may be scheduled')
    lock = folder / mri4all_files.LOCK
    lock.touch(exist_ok=False)
    try:
        scan, bundle, revision = native_draft_edit._capture(folder, exam_id=exam_id, locked=True)
        require(revision == expected_revision, 'Stale Native draft revision; reload saved parameters')
        check_profile(bundle)
        require(scan.native_bundle.status == 'offline_draft' and scan.native_bundle.koma_preview is None,
                'Native draft already has a simulation request')
        before = (folder / mri4all_files.TASK).read_bytes()
        scan.native_bundle.status = 'koma_queued'
        scan.native_bundle.koma_preview = options
        scan.journal.prepared_at = helper.get_datetime()
        data = (json.dumps(scan.model_dump(), indent=4, allow_nan=False) + '\n').encode('utf-8')
        _atomic_json(folder, data)
        try:
            (folder / mri4all_files.PREPARED).touch(exist_ok=False)
        except Exception:
            _atomic_json(folder, before)
            raise
    finally:
        lock.unlink()
