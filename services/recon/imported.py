"""Imported Pulseq reconstruction in the existing MRI4ALL service lifecycle."""
from pathlib import Path
import json

from common import helper, queue, task
from common.constants import mri4all_paths, mri4all_taskdata
from common.logger import get_logger
from common.types import ResultItem
from common.koma_preview import check_queued_preview_report, SharedWaterPreviewOptions
from .pulseq_reconstruction import reconstruct, checked_file

log = get_logger()


def process_imported_reconstruction(folder, scan_task):
    folder = Path(folder)
    try:
        if (scan_task.pulseq is None or scan_task.pulseq.acquisition_mode != 'koma_mrpro'
                or scan_task.pulseq.status != 'acquired_pending_recon'
                or scan_task.journal.fail_stage != 'none' or scan_task.results):
            raise ValueError('Imported reconstruction requires a pending native acquisition')
        task.read_imported_snapshot(folder, scan_task)
        acquisition = json.loads(checked_file(folder / mri4all_taskdata.RAWDATA / 'acquisition.json')
                                 .read_text(encoding='utf-8'))
        check_queued_preview_report(scan_task.pulseq.koma_preview, acquisition,
                                    scan_task.pulseq.execution_sha256)
        scan_task.journal.reconstruction_start = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist reconstruction start')
        output = folder / mri4all_taskdata.OTHER / 'mrpro'
        report = reconstruct(folder, output)
        if report['execution_sha256'] != scan_task.pulseq.execution_sha256:
            raise ValueError('Reconstruction result execution hash mismatch')
        scan_task.processing.recon_mode = 'mrpro_pulseq_2d'
        scan_task.pulseq.status = 'reconstructed'
        options = scan_task.pulseq.koma_preview
        description = 'KomaMRI phantom; logical plane, not patient geometry'
        if isinstance(options, SharedWaterPreviewOptions):
            description = (f'Fixed shared water; scanner {options.normal_axis.upper()} = '
                           f'{options.offset_mm:g} mm; logical plane, not patient geometry')
        positioned = acquisition['model'].get('fov_position')
        if positioned is not None:
            xyz = ', '.join(f'{v*1000:+g}' for v in positioned['center_scanner_m'])
            description = f'Fixed shared water; scanner XYZ = ({xyz}) mm; not patient geometry'
        scan_task.results = [ResultItem(type='image', name='MRpro simulated magnitude',
                           description=description,
                           file_path=str((output/'image_magnitude.npy').relative_to(folder)),
                           autoload_viewer=1, primary=True)]
        scan_task.journal.reconstruction_end = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist reconstruction completion')
        if not queue.move_task(str(folder), mri4all_paths.DATA_COMPLETE):
            raise RuntimeError('Unable to move reconstructed task to complete')
        log.info('MRpro imported simulation reconstruction complete')
        return True
    except Exception:
        log.exception('Imported Pulseq reconstruction failed')
        scan_task.journal.failed_at = helper.get_datetime()
        scan_task.journal.fail_stage = 'reconstruction'
        task.write_task(folder, scan_task)
        queue.move_task(str(folder), mri4all_paths.DATA_FAILURE)
        return False
