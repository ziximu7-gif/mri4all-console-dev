"""Imported Pulseq hardware preparation in the ordinary queue, without transport."""
from pathlib import Path

from common import helper, queue, task
from common.constants import mri4all_files, mri4all_paths, mri4all_taskdata
from common.logger import get_logger
from .marcos_execution import export_client_snapshot

log = get_logger()


def process_marcos_compile(folder, scan_task, notify):
    folder = Path(folder)
    try:
        if (scan_task.pulseq is None or scan_task.pulseq.acquisition_mode != 'marcos_compile'
                or scan_task.pulseq.koma_preview is not None or scan_task.pulseq.status != 'validated_draft'
                or scan_task.journal.fail_stage != 'none' or scan_task.journal.acquisition_start
                or scan_task.results or not (folder/mri4all_files.PREPARED).is_file()
                or any((folder/mri4all_taskdata.RAWDATA).iterdir())
                or any((folder/mri4all_taskdata.OTHER).iterdir())):
            raise ValueError('Hardware preparation requires a new, explicitly queued draft')
        snapshot = task.read_imported_snapshot(folder, scan_task)
        from common.planned_task import require_committed_plan
        require_committed_plan(folder, scan_task, snapshot)
        scan_task.journal.acquisition_start = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist hardware preparation start')
        notify('Preparing MaRCoS machine code (offline; no scanner output)...')
        from common import runtime
        config_path = Path(runtime.get_base_path())/'config/config_acq.json'
        output = folder/mri4all_taskdata.OTHER/'marcos'
        report = export_client_snapshot(folder/mri4all_taskdata.SEQ, config_path, output,
                                        stop_path=folder/mri4all_files.STOP)
        if (report['execution_sha256'] != scan_task.pulseq.execution_sha256
                or report['hardware_ready'] is not False or report['transport_attempted'] is not False
                or task.read_imported_snapshot(folder, scan_task) != snapshot
                or (folder/mri4all_files.STOP).exists()):
            raise ValueError('Hardware candidate identity/status changed or preparation cancelled')
        require_committed_plan(folder, scan_task, snapshot)
        scan_task.pulseq.status = 'hardware_prepared'
        scan_task.journal.acquisition_end = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist hardware preparation completion')
        if not queue.move_task(str(folder), mri4all_paths.DATA_COMPLETE):
            raise RuntimeError('Unable to move prepared candidate to complete')
    except Exception:
        log.exception('MARCOS_PREPARE failed; no device command sent')
        scan_task.pulseq.status = 'validated_draft'
        scan_task.journal.failed_at = helper.get_datetime()
        scan_task.journal.fail_stage = 'acquisition'
        task.write_task(folder, scan_task)
        queue.move_task(str(folder), mri4all_paths.DATA_FAILURE)
        notify('MaRCoS hardware preparation failed or cancelled')
        return False
    log.info('MARCOS_PREPARE complete; execution=%s machine=%s words=%d samples=%d; no device command sent',
             report['execution_sha256'], report['machine_code_sha256'], report['machine_code_words'],
             report['expected_rx0_samples'])
    notify('MaRCoS machine code prepared; no RF, gradient or ADC execution')
    return True
