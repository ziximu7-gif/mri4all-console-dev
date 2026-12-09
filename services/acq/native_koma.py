"""Run the pinned Koma worker on a Native bundle; publish verified raw ADC only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from sequence_backend.native_bundle import read_native_bundle, require
from sequence_backend.native_koma import PROFILE, load_reference


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire_native_raw(bundle_directory, output_directory, *, options, stop_path=None, progress=None):
    """No MRD, image reconstruction, sequence regeneration or hardware fallback.

    Output is a new directory (CLI) or the existing empty task rawdata folder.
    Use the original Koma worker and compare all samples/RF centres, including
    the 25 dummy excitations, to the independently parsed fixed Native file.
    """
    from common.native_koma import validate_options
    from .pulseq_backend import run_koma, compare_interpreters, summarize_phantom

    opts = validate_options(options)
    source_dir = Path(bundle_directory).absolute()
    output = Path(output_directory).absolute()
    require(output.parent.is_dir() and not output.is_symlink()
            and (not output.exists() or (output.is_dir() and not any(output.iterdir()))),
            'Native raw output must be new or an empty directory')
    def emit(message):
        if progress is not None:
            progress(message)

    emit('[1/4] Verifying Native bundle and ADC reference')
    bundle = read_native_bundle(source_dir)
    reference = load_reference(source_dir, bundle)
    require(stop_path is None or not Path(stop_path).exists(), 'Native Koma acquisition cancelled')
    with tempfile.TemporaryDirectory(prefix='.native-koma-', dir=output.parent) as tmp:
        out = Path(tmp) / 'rawdata'
        out.mkdir()
        try:
            emit(f'[2/4] Running KomaMRI CPU worker ({opts.threads} threads, timeout {opts.timeout_s} s)')
            worker_started = time.monotonic()
            info = run_koma(reference['source'], out, reference['execution_sha256'],
                            stop_path=stop_path, **opts.model_dump())
            worker_elapsed_s = time.monotonic() - worker_started
            emit('[3/4] Comparing ADC samples, physical trajectory, RF centres and labels')
            samples = np.loadtxt(out / 'adc_samples.tsv', ndmin=2)
            adc = np.loadtxt(out / 'adc_events.tsv', ndmin=2)
            rf = np.loadtxt(out / 'rf_centers.tsv', ndmin=2)
            errors = compare_interpreters(reference, samples, adc, rf, info['duration_s'])
            slices = np.loadtxt(out / 'adc_slices.tsv', ndmin=2)
            np.testing.assert_array_equal(slices, np.column_stack((reference['adc'][:, 0],
                                                                  reference['labels']['SLC'])),
                                          err_msg='SLC label mismatch')
            phantom = summarize_phantom(np.loadtxt(out / 'phantom_spins.tsv', ndmin=2),
                                        info['spins'], sampling=opts.sampling)
            n, nx = 128, 256
            signal = (samples[:, 4] + 1j * samples[:, 5]).reshape(n, nx)
            np.save(out / 'raw.npy', signal, allow_pickle=False)
            np.save(out / 'trajectory.npy', samples[:, 1:4].reshape(n, nx, 3), allow_pickle=False)
            np.save(out / 'sample_times.npy', samples[:, 0].reshape(n, nx), allow_pickle=False)
            (out / 'reference_labels.json').write_text(json.dumps({
                'source': 'pypulseqpp_execution_adc_evolution',
                'koma_cross_checked': ['LIN', 'SLC'],
                'labels': {name: values.astype(int).tolist() for name, values in reference['labels'].items()},
            }, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            report = dict(schema_version=1, profile=PROFILE, status='acquired_raw_only',
                          bundle_id=bundle['bundle_id'], execution_sha256=reference['execution_sha256'],
                          backend='KomaMRI 0.15.0 / Julia 1.13.4 CPU', options=opts.model_dump(),
                          worker_elapsed_s=worker_elapsed_s,
                          duration_s=reference['duration_s'], measured_timing_s=reference['timing'],
                          rf_excitations=len(rf), adc_readouts=n, dummy_excitations=len(rf)-n,
                          samples_per_readout=nx, total_adc_samples=n*nx, raw_shape=list(signal.shape),
                          raw_dtype=str(signal.dtype), signal_max_abs=float(np.max(np.abs(signal))),
                          trajectory_units='cycles/m, scanner XYZ', sample_time_units='seconds',
                          cross_interpreter_errors=errors, phantom=phantom,
                          phantom_model=info['phantom'], reconstruction='not_checked', hardware='not_checked',
                          verified_labels=['LIN', 'SLC'],
                          files={p.name: _sha(p) for p in sorted(out.iterdir()) if p.is_file()})
            (out / 'acquisition.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n',
                                                  encoding='utf-8')
            require(read_native_bundle(source_dir) == bundle, 'Native bundle changed during Koma acquisition')
            require(stop_path is None or not Path(stop_path).exists(), 'Native Koma acquisition cancelled')
            require(not output.is_symlink() and (not output.exists() or
                    (output.is_dir() and not any(output.iterdir()))), 'Native raw output changed')
            emit('[4/4] Publishing verified raw ADC and acquisition report')
            out.replace(output)
        except Exception as exc:
            try:
                # Fixed diagnostics beside the requested output; never overwrite.
                worker_log = out / 'koma.log'
                if worker_log.is_file():
                    destination = output.parent / (output.name + '-koma-failed.log')
                    with destination.open('xb') as f:
                        f.write(worker_log.read_bytes())
                    exc.add_note(f'Koma worker log: {destination}')
            except OSError as log_exc:
                exc.add_note(f'Could not retain Koma worker log: {log_exc}')
            raise
    return report


def process_native_task(folder, scan_task, notify):
    """ACQ service entry: only an explicit Native CPU request can run."""
    from common import helper, queue, task
    from common.constants import mri4all_files, mri4all_paths, mri4all_taskdata
    from common.logger import get_logger
    from common.native_koma import FAILURE_KEY, validate_options
    from sequence_backend.native_koma import check_profile

    log = get_logger()
    folder = Path(folder).absolute()
    if (not folder.is_dir() or folder.is_symlink()
            or folder.parent.resolve() != Path(mri4all_paths.DATA_ACQ).resolve()):
        log.error('Native acquisition must be dispatched in the ACQ directory')
        return False
    started = time.monotonic()
    try:
        current = task.read_task(folder)
        require(current == scan_task, 'Native task changed before dispatch')
        info = scan_task.native_bundle
        require(info is not None and info.status == 'koma_queued' and info.koma_preview is not None
                and (folder / mri4all_files.PREPARED).is_file() and not scan_task.results
                and scan_task.journal.prepared_at and scan_task.journal.fail_stage == 'none'
                and not scan_task.journal.acquisition_start and not scan_task.journal.failed_at,
                'Native acquisition requires an explicit queued Koma raw request')
        bundle = task.read_native_draft(folder, scan_task)
        check_profile(bundle)
        options = validate_options(info.koma_preview)
        info.status = 'koma_running'
        scan_task.journal.acquisition_start = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist Native acquisition start')
        notify(f'Native KomaMRI CPU raw simulation ({options.threads} threads)...')
        acquire_native_raw(folder / mri4all_taskdata.SEQ, folder / mri4all_taskdata.RAWDATA,
                           options=options, stop_path=folder / mri4all_files.STOP,
                           progress=notify)
        info.status = 'acquired_raw_only'
        scan_task.journal.acquisition_end = helper.get_datetime()
        if not task.write_task(folder, scan_task):
            raise RuntimeError('Unable to persist Native acquisition completion')
        if not queue.move_task(str(folder), mri4all_paths.DATA_COMPLETE):
            raise RuntimeError('Unable to move Native raw acquisition to completed tasks')
    except Exception as exc:
        log.exception('Native KomaMRI raw acquisition failed or cancelled')
        info = scan_task.native_bundle
        if info is not None:
            info.status = 'koma_failed'
        request = info.koma_preview if info is not None else None
        # Keep a small, persistent reason in scan.json; the detailed Julia log
        # stays alongside rawdata, which remains empty on simulation failure.
        reason = ('timeout' if isinstance(exc, TimeoutError) else
                  'cancelled' if (folder / mri4all_files.STOP).exists() else 'error')
        worker_log = folder / 'rawdata-koma-failed.log'
        failure = dict(reason=reason, error_type=type(exc).__name__,
                       message=str(exc)[:1000],
                       elapsed_s=round(time.monotonic() - started, 3),
                       timeout_s=request.timeout_s if request is not None else None,
                       worker_log=worker_log.name if worker_log.is_file() else None)
        scan_task.other[FAILURE_KEY] = failure
        scan_task.journal.failed_at = helper.get_datetime()
        scan_task.journal.fail_stage = 'acquisition'
        task.write_task(folder, scan_task)
        queue.move_task(str(folder), mri4all_paths.DATA_FAILURE)
        if reason == 'timeout':
            notify(f'Native KomaMRI CPU timeout (limit {failure["timeout_s"]} s)')
        elif reason == 'cancelled':
            notify('Native KomaMRI CPU simulation cancelled')
        else:
            notify(f'Native KomaMRI acquisition failed: {failure["error_type"]}')
        return False
    notify('Native KomaMRI raw ADC complete; reconstruction not enabled')
    return True


def main(argv=None):
    import traceback
    from common.koma_preview import KomaPreviewOptions
    from common.native_koma import default_native_koma_options
    defaults = default_native_koma_options()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=defaults.threads)
    parser.add_argument('--timeout-s', type=int, default=defaults.timeout_s)
    parser.add_argument('--sampling', choices=('lattice', 'stratified'), default=defaults.sampling)
    args = parser.parse_args(argv)
    try:
        require(not args.output_dir.exists(), 'Choose a new output directory')
        print('Running Native GRE 2D CPU simulation; raw ADC only', flush=True)
        result = acquire_native_raw(args.bundle, args.output_dir,
            options=KomaPreviewOptions(threads=args.threads, timeout_s=args.timeout_s, sampling=args.sampling),
            progress=lambda message: print(message, flush=True))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
