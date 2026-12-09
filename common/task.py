import json
import os
from pathlib import Path
from typing import Any
import shutil
import glob
import tempfile

import common.logger as logger

log = logger.get_logger()

import common.helper as helper
from common.constants import *
from common.types import (
    ScanTask,
    PulseqTaskInfo,
    NativeBundleTaskInfo,
    ExamInformation,
    PatientInformation,
    SystemInformation,
)
from sequence_backend.snapshot import copy_snapshot, read_snapshot, copy_bundle, read_bundle
from sequence_backend.native_bundle import KIND as NATIVE_BUNDLE_KIND
from sequence_backend.fid_profile import PROFILE as FID_PROFILE


def create_task(
    exam_id: str,
    scan_id: str,
    scan_counter: int,
    sequence: str,
    patient_information: PatientInformation,
    default_seq_parameters: dict,
    default_protocol_name: str,
    system_information: SystemInformation,
    exam_information: ExamInformation,
    *,
    pulseq_snapshot=None,
) -> str:
    """Publish a complete scan draft, or return an empty string on failure.

    Imported Pulseq drafts have immutable inputs in seq/; explicit scheduling
    selects CPU simulation, offline preparation, or site-authorized acquisition.
    """
    scan_name = str(exam_id + mri4all_defs.SEP + f"scan_{scan_counter}")
    folder_name = Path(mri4all_paths.DATA_QUEUE_ACQ) / scan_name
    imported = sequence == mri4all_defs.IMPORTED_PULSEQ
    try:
        if not exam_id or Path(scan_name).name != scan_name:
            raise ValueError("Invalid exam ID")
        if imported != (pulseq_snapshot is not None):
            raise ValueError("Imported Pulseq requires a validated snapshot")
        if folder_name.exists() or folder_name.is_symlink():
            raise FileExistsError(folder_name)

        scan_task = ScanTask(
            id=scan_id, sequence=sequence, protocol_name=default_protocol_name,
            scan_number=scan_counter, system=system_information,
            exam=exam_information, patient=patient_information,
            parameters=default_seq_parameters,
        )
        scan_task.journal.created_at = helper.get_datetime()

        # Stage outside the queue but on the same filesystem. The queue only
        # sees a complete scan folder; a failure leaves no partial task.
        with tempfile.TemporaryDirectory(prefix=".scan-stage-", dir=folder_name.parent.parent) as tmp:
            stage = Path(tmp) / "scan"
            stage.mkdir()
            for subfolder in (mri4all_taskdata.SEQ, mri4all_taskdata.RAWDATA,
                              mri4all_taskdata.DICOM, mri4all_taskdata.TEMP,
                              mri4all_taskdata.OTHER):
                (stage / subfolder).mkdir()
            if imported:
                seqdir = stage / mri4all_taskdata.SEQ
                marker = Path(pulseq_snapshot) / "manifest.json"
                if marker.exists() or marker.is_symlink():
                    # Native has no single execution SHA or legacy scheduling state.
                    # copy_bundle requires a new destination, not an empty directory.
                    seqdir.rmdir()
                    bundle = copy_bundle(pulseq_snapshot, seqdir)
                    if (bundle["bundle_kind"] != NATIVE_BUNDLE_KIND
                            or bundle["parameter_values"] != scan_task.parameters):
                        raise ValueError("Scan parameters differ from Native bundle")
                    scan_task.native_bundle = NativeBundleTaskInfo(
                        template_id=bundle["template_id"],
                        protocol_id=bundle["protocol_id"],
                        bundle_id=bundle["bundle_id"],
                        sequence_name=bundle["sequence_name"],
                        provider_version=bundle["provider_version"],
                    )
                    read_native_draft(stage, scan_task)
                else:
                    snapshot = copy_snapshot(pulseq_snapshot, seqdir)
                    if snapshot.get('profile') == FID_PROFILE:
                        raise ValueError('FID snapshot is offline only; imported queue backend not enabled')
                    if snapshot["parameters_s"] != scan_task.parameters:
                        raise ValueError("Scan parameters differ from execution snapshot")
                    scan_task.pulseq = PulseqTaskInfo(
                        template_id=snapshot["template_id"],
                        protocol_id=snapshot["protocol_id"],
                        execution_sha256=snapshot["execution_sha256"],
                    )
            with (stage / mri4all_files.TASK).open("w", encoding="utf-8") as task_file:
                json.dump(scan_task.model_dump(), task_file, indent=4, allow_nan=False)
            if folder_name.exists() or folder_name.is_symlink():
                raise FileExistsError(folder_name)
            stage.rename(folder_name)
    except Exception:
        log.exception(f"Unable to create scan task {folder_name}")
        return ""
    return scan_name


def read_native_draft(folder, scan_task: ScanTask):
    """Verify the archived Native bundle independently of the library or task state."""
    info = getattr(scan_task, "native_bundle", None)
    if (info is None or scan_task.sequence != mri4all_defs.IMPORTED_PULSEQ
            or scan_task.pulseq is not None):
        raise ValueError("Not a Native bundle task")
    bundle = read_bundle(Path(folder) / mri4all_taskdata.SEQ)
    if bundle["bundle_kind"] != NATIVE_BUNDLE_KIND:
        raise ValueError("Native draft requires a Native sequence bundle")
    for key in ("template_id", "protocol_id", "bundle_id", "sequence_name", "provider_version"):
        if bundle[key] != getattr(info, key):
            raise ValueError(f"Native draft bundle {key} mismatch")
    if bundle["parameter_values"] != scan_task.parameters:
        raise ValueError("Native draft parameter bundle mismatch")
    return bundle


def read_imported_snapshot(folder, scan_task: ScanTask):
    """Read a legacy imported execution; Native drafts cannot use this gate."""
    if getattr(scan_task, "native_bundle", None) is not None:
        raise ValueError("Native draft is offline only; scheduling is not enabled")
    if scan_task is None or scan_task.sequence != mri4all_defs.IMPORTED_PULSEQ or scan_task.pulseq is None:
        raise ValueError("Not an imported Pulseq task")
    snapshot = read_snapshot(Path(folder) / mri4all_taskdata.SEQ)
    if snapshot.get('profile') == FID_PROFILE:
        raise ValueError('FID snapshot is offline only; imported queue backend not enabled')
    for key in ("template_id", "protocol_id", "execution_sha256"):
        if snapshot[key] != getattr(scan_task.pulseq, key):
            raise ValueError(f"Scan task snapshot {key} mismatch")
    if snapshot["parameters_s"] != scan_task.parameters:
        raise ValueError("Scan task parameter snapshot mismatch")
    return snapshot


def schedule_koma(folder, *, raw_only=False, options=None):
    """Explicitly queue an imported draft for CPU simulation, never hardware.

    Publish the request and PREPARED marker while holding the existing queue
    lock. This entry point never selects a hardware execution mode.
    """
    from common.koma_preview import (default_koma_preview, parse_preview_options,
                                     validate_cpu_capacity, check_preview_request)

    from common.planned_task import (require_committed_plan, planned_preview_options,
                                     require_planned_options)
    from common.pulseq_planning import resolve_bound_reference

    if options is not None:
        options = validate_cpu_capacity(parse_preview_options(options))

    folder = Path(folder)
    if folder.is_symlink() or folder.parent.resolve() != Path(mri4all_paths.DATA_QUEUE_ACQ).resolve():
        raise ValueError("Only drafts in the acquisition queue may be scheduled")
    lock_file = folder / mri4all_files.LOCK
    lock_file.touch(exist_ok=False)
    try:
        scan_task = read_task(folder)
        snapshot = read_imported_snapshot(folder, scan_task)
        link = require_committed_plan(folder, scan_task, snapshot)
        if options is None:
            options = default_koma_preview()
            if link is not None:
                options = planned_preview_options(snapshot, threads=options.threads,
                                                  timeout_s=options.timeout_s)
            options = validate_cpu_capacity(options)
        if link is not None:
            require_planned_options(snapshot, options)
            resolve_bound_reference(link['plan']['reference'], mri4all_paths.DATA_COMPLETE,
                                    scan_task.exam.id)
        if (scan_task.pulseq.status != "validated_draft"
                or any((folder / state).exists() for state in (
                    mri4all_files.PREPARED, mri4all_files.EDITING, mri4all_files.STOP))
                or any((folder / mri4all_taskdata.RAWDATA).iterdir())):
            raise ValueError("Only an unscheduled, empty imported draft can be simulated")
        check_preview_request(snapshot, folder / mri4all_taskdata.SEQ / 'execution.seq', options)
        scan_task.pulseq.acquisition_mode = "koma_raw_only" if raw_only else "koma_mrpro"
        scan_task.pulseq.koma_preview = options
        scan_task.journal.prepared_at = helper.get_datetime()
        # Atomic scan.json update, then make the task visible to the acq loop.
        with tempfile.TemporaryDirectory(prefix=".schedule-", dir=folder) as tmp:
            candidate = Path(tmp) / mri4all_files.TASK
            candidate.write_text(json.dumps(scan_task.model_dump(), indent=4, allow_nan=False), encoding="utf-8")
            candidate.replace(folder / mri4all_files.TASK)
        (folder / mri4all_files.PREPARED).touch(exist_ok=False)
    finally:
        lock_file.unlink()


def schedule_marcos_compile(folder):
    """Queue offline legacy machine-code preparation; never authorize scanner output."""
    _schedule_marcos(folder, 'marcos_compile')


def schedule_marcos_run(folder):
    """Queue an explicit request; the commissioned site adapter must authorize it in ACQ."""
    if getattr(read_task(folder), "native_bundle", None) is not None:
        raise ValueError("Native draft is offline only; scheduling is not enabled")
    from services.acq.marcos_live import live_unavailable_reason
    reason = live_unavailable_reason()
    if reason:
        raise ValueError(reason)
    _schedule_marcos(folder, 'marcos_run')


def _schedule_marcos(folder, mode):
    if mode not in ('marcos_compile', 'marcos_run'):
        raise ValueError('Unknown MaRCoS queue mode')
    from common.planned_task import require_committed_plan
    from common.pulseq_planning import resolve_bound_reference
    folder = Path(folder)
    if folder.is_symlink() or folder.parent.resolve() != Path(mri4all_paths.DATA_QUEUE_ACQ).resolve():
        raise ValueError("Only drafts in the acquisition queue may be scheduled")
    lock_file = folder / mri4all_files.LOCK
    lock_file.touch(exist_ok=False)
    try:
        scan_task = read_task(folder)
        snapshot = read_imported_snapshot(folder, scan_task)
        link = require_committed_plan(folder, scan_task, snapshot)
        if link is not None:
            resolve_bound_reference(link['plan']['reference'], mri4all_paths.DATA_COMPLETE,
                                    scan_task.exam.id)
        if (scan_task.pulseq.status != 'validated_draft' or scan_task.results
                or scan_task.journal.fail_stage != 'none' or scan_task.journal.acquisition_start
                or any((folder / state).exists() for state in
                       (mri4all_files.PREPARED, mri4all_files.EDITING, mri4all_files.STOP))
                or any((folder / mri4all_taskdata.RAWDATA).iterdir())
                or any((folder / mri4all_taskdata.OTHER).iterdir())):
            raise ValueError('Only an unscheduled, empty imported draft can be prepared')
        scan_task.pulseq.acquisition_mode = mode
        scan_task.pulseq.koma_preview = None
        scan_task.journal.prepared_at = helper.get_datetime()
        with tempfile.TemporaryDirectory(prefix='.schedule-', dir=folder) as tmp:
            candidate = Path(tmp) / mri4all_files.TASK
            candidate.write_text(json.dumps(scan_task.model_dump(), indent=4, allow_nan=False), encoding='utf-8')
            candidate.replace(folder / mri4all_files.TASK)
        (folder / mri4all_files.PREPARED).touch(exist_ok=False)
    finally:
        lock_file.unlink()


def read_task(folder) -> Any:
    """
    Reads the task file from the provided dictionary.
    """
    task_filename = Path(folder) / mri4all_files.TASK
    lock_file = Path(folder) / mri4all_files.LOCK
    scan_task = ScanTask()

    # Check if lock file exists (should not happen)
    if os.path.isfile(lock_file):
        log.warning(
            f"Lock file {lock_file} exists. Task might be open in other service."
        )

    try:
        with open(task_filename, "r") as task_file:
            scan_task = ScanTask(**json.load(task_file))
    except Exception:
        log.error(f"Unable to read task file {task_filename}")
        return None

    return scan_task


def write_task(folder, scan_task: ScanTask) -> bool:
    """
    Writes the provided scan task into the task file in JSON format.
    """
    task_filename = Path(folder) / mri4all_files.TASK

    # Create an internal lock file to secure the scan task from other processes while writing it.
    lock_file = Path(folder) / mri4all_files.LOCK
    # Create lock file in the folder to prevent other services from accessing it
    try:
        lock = helper.FileLock(lock_file)
    except:
        # Can't create lock file, so something must be seriously wrong
        log.error(f"Unable to create lock file {lock_file}")
        return False

    try:
        with open(task_filename, "w") as task_file:
            json.dump(scan_task.model_dump(), task_file, indent=4)
    except Exception:
        log.error(f"Unable to write task file {task_filename}")
        return False

    try:
        lock.free()
    except Exception:
        log.error(f"Unable to remove lock file {lock_file}")
        return False

    return True


def delete_task(folder) -> bool:
    # Create an internal lock file to secure the scan task from other processes while writing it.
    # Not using the helper lock class here, as the folder will be deleted, so that the destructor
    # would trigger an exception.
    lock_file = Path(folder) / mri4all_files.LOCK
    try:
        lock_file.touch(exist_ok=False)
    except Exception:
        log.error(f"Error locking folder to be deleted {folder}")
        return False

    # Delete the folder
    try:
        shutil.rmtree(folder)
    except Exception:
        log.error(f"Unable to delete task folder {folder}")
        return False

    return True


def set_task_state(folder: str, state: str, value: bool) -> bool:
    """
    Sets the state of the task to the provided value. Returns True on success.
    """
    # Check if valid state is provided
    if state == mri4all_files.PREPARED:
        state_file = Path(folder) / mri4all_files.PREPARED
    elif state == mri4all_files.EDITING:
        state_file = Path(folder) / mri4all_files.EDITING
    elif state == mri4all_files.STOP:
        state_file = Path(folder) / mri4all_files.STOP
    else:
        log.error(f"Unknown state {state}.")
        return False

    if not Path(folder).is_dir():
        log.error(f"Task folder {folder} does not exist.")
        return False

    if state == mri4all_files.PREPARED and value:
        scan_task = read_task(folder)
        if (scan_task is None or scan_task.pulseq is not None
                or getattr(scan_task, "native_bundle", None) is not None
                or scan_task.sequence == mri4all_defs.IMPORTED_PULSEQ):
            log.error("Imported Pulseq tasks must use the explicit backend scheduling interface")
            return False

    lock_file = Path(folder) / mri4all_files.LOCK
    if lock_file.is_file():
        log.error(f"Task is locked. Unable to set state.")
        return False

    # Create lock file in the folder to prevent other services from accessing it
    try:
        lock = helper.FileLock(lock_file)
    except:
        # Can't create lock file, so something must be seriously wrong
        log.error(f"Unable to create lock file {lock_file}")
        return False

    # Create or remove the state file, depending on the value
    if value == True:
        if not state_file.is_file():
            try:
                open(state_file, "w").close()
            except Exception:
                log.error(f"Unable to create state file {state_file}")
                return False
    else:
        if state_file.is_file():
            try:
                os.remove(state_file)
            except Exception:
                log.error(f"Unable to remove state file {state_file}")
                return False

    try:
        lock.free()
    except Exception:
        log.error(f"Unable to remove lock file {lock_file}")
        return False

    return True


def has_task_state(folder: str, state: str) -> bool:
    if not state in [mri4all_files.PREPARED, mri4all_files.EDITING, mri4all_files.STOP]:
        log.error(f"Unknown state {state}.")
        return False
    state_file = Path(folder) / state
    if state_file.is_file():
        return True
    else:
        return False


def clear_task_subfolder(folder: str, subfolder: str) -> bool:
    if not Path(folder).is_dir():
        log.error(f"Task folder {folder} does not exist.")
        return False

    # Make sure the subfolder exists. Otherwise, an invalid option has been provided.
    subfolder_path = Path(folder) / subfolder
    if not Path(subfolder_path).is_dir():
        log.error(f"Invalid subfolder {subfolder} selected for clearing.")
        return False

    # Remove content from folder
    try:
        files = glob.glob(str(subfolder_path) + "/*")
        for f in files:
            os.remove(f)
    except:
        log.error(f"Unable to clear subfolder {subfolder_path}.")
        return False

    log.info(f"Cleared subfolder {subfolder_path}")
    return True
