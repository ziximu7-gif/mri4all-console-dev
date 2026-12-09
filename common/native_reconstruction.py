from __future__ import annotations

import json
import tempfile
from pathlib import Path

from common import task
from common.constants import (
    mri4all_defs,
    mri4all_files,
    mri4all_paths,
    mri4all_taskdata,
)
from common.types import ScanTask
from sequence_backend.native_bundle import require
from sequence_backend.native_koma import check_profile


def _candidate(folder, scan_task, *, locked: bool) -> bool:
    # Cheap UI/scheduler eligibility check; full cache validation runs in C3.2.
    try:
        path = Path(folder).absolute()
        if (not path.is_dir() or path.is_symlink()
                or path.parent.resolve() != Path(mri4all_paths.DATA_COMPLETE).resolve()):
            return False
        if not locked and (path / mri4all_files.LOCK).exists():
            return False
        info = getattr(scan_task, "native_bundle", None)
        if (info is None or scan_task.pulseq is not None
                or scan_task.sequence != mri4all_defs.IMPORTED_PULSEQ
                or info.status != "acquired_raw_only"
                or info.koma_preview is None
                or scan_task.journal.fail_stage != "none"
                or not scan_task.journal.acquisition_start
                or not scan_task.journal.acquisition_end
                or scan_task.journal.failed_at or scan_task.results):
            return False

        seq_dir = path / mri4all_taskdata.SEQ
        raw_dir = path / mri4all_taskdata.RAWDATA
        other_dir = path / mri4all_taskdata.OTHER
        for directory in (seq_dir, raw_dir, other_dir):
            if not directory.is_dir() or directory.is_symlink():
                return False
        manifest = seq_dir / "manifest.json"
        acquisition = raw_dir / "acquisition.json"
        if (not manifest.is_file() or manifest.is_symlink()
                or not acquisition.is_file() or acquisition.is_symlink()):
            return False
        report = json.loads(acquisition.read_text(encoding="utf-8"))
        if (report.get("status") != "acquired_raw_only"
                or report.get("bundle_id") != info.bundle_id
                or not isinstance(report.get("execution_sha256"), str)):
            return False
        if ((other_dir / "native_mrd").exists()
                or (other_dir / "native_mrd").is_symlink()
                or (other_dir / "native_gre2d_mrpro").exists()
                or (other_dir / "native_gre2d_mrpro").is_symlink()):
            return False
        return True
    except Exception:
        return False


def can_schedule_native_reconstruction(folder, scan_task) -> bool:
    return _candidate(folder, scan_task, locked=False)


def _atomic_task_json(folder: Path, data: bytes) -> None:
    with tempfile.TemporaryDirectory(prefix=".native-recon-schedule-", dir=folder) as tmp:
        candidate = Path(tmp) / mri4all_files.TASK
        candidate.write_bytes(data)
        candidate.replace(folder / mri4all_files.TASK)


def schedule_native_reconstruction(folder, *, expected_bundle_id: str) -> Path:
    # Move one verified completed Native raw-only task into the existing Recon Queue.
    source = Path(folder).absolute()
    require(source.is_dir() and not source.is_symlink()
            and source.parent.resolve() == Path(mri4all_paths.DATA_COMPLETE).resolve(),
            "Only completed Native tasks can be scheduled for reconstruction")
    queue_root = Path(mri4all_paths.DATA_QUEUE_RECON)
    require(queue_root.is_dir() and not queue_root.is_symlink(),
            "Recon Queue directory is missing or unsafe")
    require(source.stat().st_dev == queue_root.stat().st_dev,
            "Native task and Recon Queue must share a filesystem")
    target = queue_root / source.name
    require(not target.exists() and not target.is_symlink(),
            "A task with this name already exists in the Recon Queue")

    lock = source / mri4all_files.LOCK
    lock.touch(exist_ok=False)
    original_task = None
    moved = False
    try:
        # We own LOCK here; parse the locked snapshot directly instead of
        # calling read_task(), which correctly warns about any existing LOCK.
        task_path = source / mri4all_files.TASK
        scan = ScanTask(**json.loads(task_path.read_text(encoding="utf-8")))
        require(scan is not None and _candidate(source, scan, locked=True),
                "Native task is not eligible for reconstruction")
        require(scan.native_bundle.bundle_id == expected_bundle_id,
                "Selected Native bundle changed; reload Study Viewer")
        bundle = task.read_native_draft(source, scan)
        check_profile(bundle)

        raw_report_path = source / mri4all_taskdata.RAWDATA / "acquisition.json"
        raw_report = json.loads(raw_report_path.read_text(encoding="utf-8"))
        execution_hashes = {
            item.get("sha256") for item in bundle.get("execution_files", [])
            if isinstance(item, dict)
        }
        require(raw_report.get("bundle_id") == bundle["bundle_id"]
                and raw_report.get("status") == "acquired_raw_only"
                and raw_report.get("execution_sha256") in execution_hashes,
                "C3.1 acquisition does not match the archived Native execution")

        task_path = source / mri4all_files.TASK
        original_task = task_path.read_bytes()
        scan.native_bundle.status = "recon_queued"
        updated = (json.dumps(scan.model_dump(), indent=4, allow_nan=False) + "\n").encode("utf-8")
        _atomic_task_json(source, updated)

        require(not target.exists() and not target.is_symlink(),
                "Recon Queue target appeared during scheduling")
        source.rename(target)
        moved = True
        (target / mri4all_files.LOCK).unlink()
        return target
    except Exception:
        if moved and target.exists() and not source.exists():
            try:
                target.rename(source)
                moved = False
            except Exception as rollback_error:
                raise RuntimeError(
                    "Native reconstruction scheduling failed and directory rollback failed; "
                    f"task remains locked at {target}: {rollback_error}"
                )
        if source.exists() and original_task is not None:
            _atomic_task_json(source, original_task)
        raise
    finally:
        if source.exists():
            try:
                (source / mri4all_files.LOCK).unlink(missing_ok=True)
            except OSError:
                pass
