"""MRI4ALL queue integration for explicit Koma simulation requests."""
from pathlib import Path

from common import helper, queue, task
from common.constants import mri4all_files, mri4all_paths, mri4all_taskdata
from common.logger import get_logger
from common.koma_preview import (validate_cpu_capacity, preview_acquire_kwargs,
                                 LocalizerWaterPreviewOptions)

from .pulseq_backend import acquire

log = get_logger()


def process_imported_task(folder, scan_task, notify):
    """Use the normal acquisition journal and queue, bypass legacy generators."""
    folder = Path(folder)
    if scan_task.pulseq is not None and scan_task.pulseq.acquisition_mode == 'marcos_compile':
        from .marcos_queue import process_marcos_compile
        return process_marcos_compile(folder, scan_task, notify)
    if scan_task.pulseq is not None and scan_task.pulseq.acquisition_mode == 'marcos_run':
        from .marcos_live import process_marcos_run
        return process_marcos_run(folder, scan_task, notify)
    try:
        if (scan_task.pulseq is None or scan_task.pulseq.acquisition_mode not in ('koma_raw_only', 'koma_mrpro')
                or scan_task.pulseq.status != 'validated_draft'
                or not (folder / mri4all_files.PREPARED).is_file()):
            raise ValueError('Imported acquisition requires an explicit Koma simulation request')
        snapshot = task.read_imported_snapshot(folder, scan_task)
        from common.planned_task import require_committed_plan, require_planned_options
        require_committed_plan(folder, scan_task, snapshot)
        if scan_task.pulseq.koma_preview is None:
            # Old completed tasks remain readable, but new execution must use
            # an explicit persisted request. Unschedule/reschedule old drafts.
            raise ValueError('Missing Koma preview request; reschedule the draft before acquisition')
        options = validate_cpu_capacity(scan_task.pulseq.koma_preview)
        require_planned_options(snapshot, options)
        scan_task.journal.acquisition_start = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist acquisition start')
        notify(f'KomaMRI simulation (CPU, {options.threads} threads, {options.sampling})...')
        from sequence_backend.localizer import checked_localizer_validation
        audit = checked_localizer_validation(snapshot['validation'])
        if isinstance(options, LocalizerWaterPreviewOptions):
            from .localizer import acquire_queued_localizer
            acquire_queued_localizer(folder, snapshot, options,
                                     stop_path=folder / mri4all_files.STOP)
        else:
            if audit is not None:
                raise ValueError('Localizer requires the grouped preview request')
            acquire(folder / mri4all_taskdata.SEQ, folder / mri4all_taskdata.RAWDATA,
                    stop_path=folder / mri4all_files.STOP, **preview_acquire_kwargs(options))
        if 'planning' in snapshot['validation']:
            require_committed_plan(folder, scan_task, snapshot)
        scan_task.journal.acquisition_end = helper.get_datetime()
        raw_only = scan_task.pulseq.acquisition_mode == 'koma_raw_only'
        scan_task.pulseq.status = 'acquired_raw_only' if raw_only else 'acquired_pending_recon'
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist acquisition completion')
        target = mri4all_paths.DATA_COMPLETE if raw_only else mri4all_paths.DATA_QUEUE_RECON
        if not queue.move_task(str(folder), target):
            raise RuntimeError('Unable to move acquired task to its next queue')
    except Exception:
        log.exception('Imported Pulseq acquisition failed')
        scan_task.journal.failed_at = helper.get_datetime()
        scan_task.journal.fail_stage = 'acquisition'
        task.write_task(folder, scan_task)
        queue.move_task(str(folder), mri4all_paths.DATA_FAILURE)
        notify('KomaMRI acquisition failed or cancelled')
        return False
    notify('KomaMRI raw acquisition complete' if raw_only else 'KomaMRI acquisition complete; MRpro queued')
    return True
