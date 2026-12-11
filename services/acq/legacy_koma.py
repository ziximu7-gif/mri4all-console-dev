"""Run an offline KomaMRI simulation for a supported Legacy Pulseq file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import traceback
import uuid

from .pulseq_backend import acquire_legacy_execution, require


def _write_scan_manifest(task_dir, task_id, source, *, status, created_at,
                         report=None, error=None):
    """Write a standard MRI4ALL scan.json for a standalone Legacy Koma run."""
    from common.helper import get_datetime
    from common.types import ResultItem, ScanTask, SystemInformation

    scan_task = ScanTask(
        id=task_id,
        sequence=source.stem or "legacy_pulseq_koma",
        protocol_name=f"Legacy Pulseq Koma: {source.name}",
        system=SystemInformation(
            name="MRI4ALL",
            model="KomaMRI CPU simulation",
            software_version=f"KomaMRI {report.get('koma_version', 'unknown')}" if report else "KomaMRI",
        ),
        parameters={"execution_file": "seq/execution.seq"},
    )
    scan_task.exam.initialize()
    scan_task.journal.created_at = created_at
    scan_task.journal.acquisition_start = created_at

    if status == "acquired_raw_only":
        scan_task.journal.acquisition_end = get_datetime()
        scan_task.results.append(ResultItem(
            type="rawdata",
            name="Koma Raw Data",
            description="Legacy Pulseq CPU simulation; no hardware acquisition or reconstruction.",
            file_path="/rawdata/raw.npy",
            primary=True,
        ))
    else:
        scan_task.journal.failed_at = get_datetime()
        scan_task.journal.fail_stage = "acquisition"

    report = report or {}
    scan_task.other["legacy_koma"] = {
        "status": status,
        "backend": report.get("backend", "koma"),
        "execution_file": source.name,
        "execution_sha256": report.get("execution_sha256"),
        "encoding_kind": report.get("encoding_kind"),
        "scanner": report.get("scanner", {}),
        "reconstruction": report.get("reconstruction", "not_run"),
        "error_type": type(error).__name__ if error is not None else None,
        "error": str(error)[:1000] if error is not None else None,
    }
    manifest = task_dir / "scan.json"
    manifest.write_text(
        json.dumps(scan_task.model_dump(), indent=4, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _create_managed_stage(source):
    """Create an unpublished staging task under MRI4ALL data/, not ~/MRI_Share."""
    from common.constants import mri4all_paths, mri4all_taskdata
    from common.helper import get_datetime

    data_root = Path(mri4all_paths.DATA)
    complete_root = Path(mri4all_paths.DATA_COMPLETE)
    failure_root = Path(mri4all_paths.DATA_FAILURE)
    data_root.mkdir(parents=True, exist_ok=True)
    complete_root.mkdir(parents=True, exist_ok=True)
    failure_root.mkdir(parents=True, exist_ok=True)

    task_id = f"legacy-koma-{uuid.uuid4().hex[:16]}"
    stage = Path(tempfile.mkdtemp(prefix=".legacy-koma-stage-", dir=data_root))
    for name in (
        mri4all_taskdata.SEQ,
        mri4all_taskdata.RAWDATA,
        mri4all_taskdata.DICOM,
        mri4all_taskdata.TEMP,
        mri4all_taskdata.OTHER,
    ):
        (stage / name).mkdir()
    shutil.copy2(source, stage / mri4all_taskdata.SEQ / "execution.seq")
    return task_id, stage, complete_root / task_id, failure_root / task_id, get_datetime()


def main(argv=None):
    from common.koma_preview import available_cpu_count, MAX_PREVIEW_TIMEOUT_S

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution', required=True, type=Path,
                        help='Legacy Pulseq .seq execution file')
    parser.add_argument('--task-dir', type=Path, default=None,
                        help='Optional explicit output directory; by default publish a managed task under /opt/mri4all/data/complete')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--timeout-s', type=int, default=900)
    args = parser.parse_args(argv)

    stage = None
    final_task_dir = None
    task_id = None
    created_at = None
    source = args.execution.expanduser().absolute()

    try:
        require(type(args.threads) is int and 1 <= args.threads <= available_cpu_count(),
                'Koma thread count exceeds available CPU affinity')
        require(type(args.timeout_s) is int and 1 <= args.timeout_s <= MAX_PREVIEW_TIMEOUT_S,
                'Koma timeout exceeds the configured CPU preview limit')
        require(source.is_file() and not source.is_symlink() and source.suffix.lower() == ".seq",
                'Expected a regular Legacy Pulseq .seq execution file')

        managed = args.task_dir is None
        if managed:
            task_id, stage, complete_target, failure_target, created_at = _create_managed_stage(source)
            task_dir = stage
        else:
            task_dir = args.task_dir.expanduser().absolute()
            require(not task_dir.is_symlink(), 'Task directory must not be a symlink')
            task_dir.mkdir(parents=True, exist_ok=True)
            require(task_dir.is_dir(), 'Task directory must be a regular directory')

        raw = task_dir / 'rawdata'
        other = task_dir / 'other'
        raw.mkdir(exist_ok=True)
        other.mkdir(exist_ok=True)

        try:
            report = acquire_legacy_execution(
                source, raw, other,
                timeout_s=args.timeout_s, threads=args.threads)
            if managed:
                _write_scan_manifest(
                    task_dir, task_id, source, status="acquired_raw_only",
                    created_at=created_at, report=report)
                require(not complete_target.exists(), 'Completed Koma task destination already exists')
                stage.rename(complete_target)
                final_task_dir = complete_target
            else:
                final_task_dir = task_dir

            print(json.dumps(report, indent=2, allow_nan=False))
            print(f"RAW: {final_task_dir / 'rawdata' / 'raw.npy'}")
            print(f"REPORT: {final_task_dir / 'other' / 'koma' / 'acquisition.json'}")
            if managed:
                print(f"TASK: {final_task_dir}")
            return 0
        except Exception as exc:
            if managed and stage is not None and stage.exists():
                try:
                    _write_scan_manifest(
                        stage, task_id, source, status="failed",
                        created_at=created_at, error=exc)
                    require(not failure_target.exists(), 'Failed Koma task destination already exists')
                    stage.rename(failure_target)
                    print(f"FAILED TASK: {failure_target}")
                except Exception as publish_exc:
                    print(f"Unable to publish failed task diagnostics: {publish_exc}")
            raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
