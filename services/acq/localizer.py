"""One fixed three-plane Pulseq execution, one Koma run, one ISMRMRD dataset.

CPU diagnostic, offline or explicitly queued. No image-dependent sequence
mutation, additional phase correction, hardware or patient geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from common.koma_preview import (SHARED_PHANTOM_NAME, SHARED_SAMPLING,
    available_cpu_count, summarize_shared_phantom, shared_normal_phase_bounds)
from sequence_backend.localizer import (PROFILE, PlaneGroup, partition_readouts,
    audit_localizer_execution, _subevents)
from sequence_backend.registry import read_bytes
from sequence_backend.snapshot import require

GEOMETRY_SCOPE = 'synthetic centered three-plane Localizer; not patient geometry'
RAW_FILES = ('adc_samples.tsv','adc_events.tsv','adc_slices.tsv','rf_centers.tsv',
             'phantom_spins.tsv','koma_info.txt','acquisition.mrd')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked_file(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or invalid Localizer file: '+path.name)
    return path


def verify_worker_slices(events, slc_rows):
    """Independent Koma interpreter SLC/block mapping, not a row-number guess."""
    a = np.asarray(slc_rows)
    n = len(events.block_ids)
    require(a.shape == (n,2) and np.all(np.isfinite(a)) and 'SLC' in events.labels,
            'Invalid worker SLC table')
    np.testing.assert_array_equal(a[:,0],events.block_ids,err_msg='Koma SLC block mismatch')
    np.testing.assert_array_equal(a[:,1],events.labels['SLC'],err_msg='Koma SLC label mismatch')


def group_acquisitions(audit, reference, samples, adc, slc_rows):
    """Reuse AcquisitionData adapter for read-only views of the full signal.

    Call only after the actual interpreter comparison and exact-file audit.
    No sub-sequence is executed. All times and event IDs remain global.
    """
    from services.acq.pulseq_backend import koma_acquisition_data
    events = reference['events']
    require(audit['profile'] == PROFILE and audit['status'] == 'passed_localizer_offline'
            and audit['execution_sha256'] == events.execution_sha256,
            'Localizer acquisition/plan identity mismatch')
    verify_worker_slices(events,slc_rows)
    require(np.all(events.frequency_hz == 0), 'Centred Localizer requires zero ADC frequency offset')
    m = audit['metadata']
    groups = partition_readouts(events.counts,events.labels,m['encoded_matrix'])
    require(len(audit['groups']) == len(groups), 'Localizer audit group count mismatch')
    require(np.shape(samples) == (len(events.sample_times_s),6) and np.shape(adc) == (len(events.block_ids),6),
            'Unexpected Localizer worker array shape')
    result, bounds = [], []
    for group,row in zip(groups,audit['groups']):
        require(all(row[key] == getattr(group,key) for key in ('slc','name','first_readout','readout_count','first_sample','sample_count')),
                'Localizer audited ranges differ from execution')
        sub = _subevents(events,group)
        np.testing.assert_array_equal(row['adc_block_ids'],sub.block_ids)
        np.testing.assert_array_equal(row['rf_block_ids'],sub.rf_block_ids)
        np.testing.assert_array_equal(row['lin'],sub.labels['LIN'])
        frame = np.asarray(row['logical_to_scanner'],dtype=float)
        np.testing.assert_array_equal(row['center_scanner_m'],np.zeros(3))
        # Context for generic writer only, not a separate valid scan snapshot.
        context = dict(execution_sha256=events.execution_sha256,
                       validation=dict(metadata=m,grid=row['grid']))
        group_samples = samples[group.samples]
        group_adc = adc[group.readouts]
        span,absolute = shared_normal_phase_bounds(group_samples[:,1:4],frame)
        a = koma_acquisition_data(context,frame,group_samples,group_adc,sub,
            position_m=np.zeros(3),geometry_scope=GEOMETRY_SCOPE)
        result.append((context,a))
        bounds.append(dict(slc=group.slc,variation_rad=span,absolute_rad=absolute))
    return tuple(result), bounds


def _read_worker(output, audit, reference, info):
    from services.acq.pulseq_backend import compare_interpreters
    output = Path(output)
    info_lines = checked_file(output/'koma_info.txt').read_text().splitlines()
    require(len(info_lines) == 5 and info == dict(execution_sha256=info_lines[0],
            spins=int(info_lines[1]),threads=int(info_lines[2]),duration_s=float(info_lines[3]),phantom=info_lines[4]),
            'Koma worker information changed')
    require(info['execution_sha256'] == audit['execution_sha256']
            and info['phantom'] == SHARED_PHANTOM_NAME and info['spins'] == 6783,
            'Wrong Localizer worker identity or phantom')
    samples, adc, slc, rf, spins = (np.loadtxt(checked_file(output/name),ndmin=2) for name in RAW_FILES[:5])
    errors = compare_interpreters(reference,samples,adc,rf,info['duration_s'])
    phantom = summarize_shared_phantom(spins,info['spins'])
    phantom['file_sha256'] = digest(output/'phantom_spins.tsv')
    groups,bounds = group_acquisitions(audit,reference,samples,adc,slc)
    return groups, bounds, phantom, errors


def acquire_localizer(execution, output, *, threads=2, timeout_s=900, stop_path=None,
                      expected_audit=None, diagnostics_directory=None):
    """Publish one complete, self-contained offline acquisition directory."""
    from services.acq.pulseq_backend import run_koma, load_execution, preserve_worker_log, validate_worker_options
    from services.acq.mrd import write_grouped_mrd
    validate_worker_options(timeout_s,threads)
    require(threads <= available_cpu_count(), 'Localizer threads exceed available CPUs')
    output = Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(), 'Choose a new Localizer acquisition directory')
    source = checked_file(execution)
    data = read_bytes(source)
    sha = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory(prefix='.localizer-acq-',dir=output.parent) as tmp:
        stage = Path(tmp)/'candidate'; stage.mkdir()
        seq = stage/'execution.seq'; seq.write_bytes(data)
        audit = audit_localizer_execution(seq)
        require(audit['execution_sha256'] == sha, 'Localizer execution hash mismatch')
        require(expected_audit is None or audit == expected_audit,
                'Stored Localizer audit differs from execution')
        reference = load_execution(seq,{'execution_sha256':sha})
        raw = stage/'rawdata'; raw.mkdir()
        try:
            # THE ONLY simulation call. One continuous magnetic history.
            info = run_koma(seq,raw,sha,threads=threads,timeout_s=timeout_s,
                            stop_path=stop_path,sampling=SHARED_SAMPLING)
            require(info['threads'] == threads, 'Koma worker thread count differs from request')
            groups,bounds,phantom,errors = _read_worker(raw,audit,reference,info)
            report_mrd = write_grouped_mrd(raw/'acquisition.mrd',groups)
            require(report_mrd['readouts'] == audit['total_readouts'], 'Localizer MRD readout count mismatch')
            report = dict(schema_version=1,profile=PROFILE,status='acquired_localizer_offline',backend='koma',
                 execution_sha256=sha,localizer_audit=audit,worker=info,koma_version='0.15.0',julia_version='1.13.4',
                 runtime_request=dict(sampling=SHARED_SAMPLING,threads=threads,timeout_s=timeout_s),
                 model=dict(phantom=SHARED_PHANTOM_NAME,coils=1,geometry_scope=GEOMETRY_SCOPE,
                            phantom_sampling=phantom,normal_phase_bounds=bounds,
                            magnetization_history='one_continuous_execution'),
                 interpreter_comparison=errors,mrd=report_mrd,additional_phase_correction=False,
                 files_sha256={name:digest(raw/name) for name in RAW_FILES},hardware='not_checked')
            (raw/'acquisition.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            require(digest(source)==sha and digest(seq)==sha, 'Execution changed during Localizer acquisition')
            require(stop_path is None or not Path(stop_path).exists(), 'Localizer cancelled')
            require(not output.exists() and not output.is_symlink(), 'Output already exists')
            stage.rename(output)
        except Exception as exc:
            try:
                saved = preserve_worker_log(raw,output.parent if diagnostics_directory is None
                                            else Path(diagnostics_directory))
                if saved is not None: exc.add_note(f'Koma worker log: {saved}')
            except OSError as log_exc:
                exc.add_note(f'Could not retain Koma worker log: {log_exc}')
            raise
    return report


def acquire_queued_localizer(folder, snapshot, options, *, stop_path=None):
    """Reuse the verified offline worker and atomically publish into task rawdata/."""
    from common.constants import mri4all_taskdata
    from common.koma_preview import LocalizerWaterPreviewOptions, validate_cpu_capacity, check_queued_preview_report
    from sequence_backend.localizer import checked_localizer_validation
    from sequence_backend.snapshot import read_snapshot
    folder=Path(folder)
    seq=folder/mri4all_taskdata.SEQ
    raw=folder/mri4all_taskdata.RAWDATA
    options=validate_cpu_capacity(options)
    require(isinstance(options,LocalizerWaterPreviewOptions), 'Expected grouped Localizer preview request')
    audit=checked_localizer_validation(snapshot['validation'])
    require(audit is not None and read_snapshot(seq)==snapshot, 'Localizer task snapshot mismatch')
    require(raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()), 'Raw data directory must be empty')
    require(stop_path is None or not Path(stop_path).exists(), 'Localizer cancelled')
    # A same-filesystem staging directory is removed on any error. Preserve
    # diagnostics outside rawdata, as in the original single-plane queue.
    with tempfile.TemporaryDirectory(prefix='.localizer-task-',dir=folder) as tmp:
        run=Path(tmp)/'run'
        report=acquire_localizer(seq/'execution.seq',run,threads=options.threads,
                    timeout_s=options.timeout_s,stop_path=stop_path,expected_audit=audit,
                    diagnostics_directory=folder)
        check_queued_preview_report(options,report,snapshot['execution_sha256'])
        require(report['localizer_audit']==audit and read_snapshot(seq)==snapshot,
                'Localizer snapshot changed during acquisition')
        require(stop_path is None or not Path(stop_path).exists(), 'Localizer cancelled')
        require(raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()), 'Raw directory changed')
        # POSIX rename replaces an existing empty directory atomically. Do
        # not unlink rawdata or copy individual files into a visible task.
        (run/'rawdata').rename(raw)
    return report


def verify_localizer_acquisition(folder, *, execution_path=None, expected_audit=None):
    """Re-audit the immutable execution and all raw provenance before recon."""
    from services.acq.pulseq_backend import load_execution
    folder=Path(folder)
    raw=folder/'rawdata'
    report=json.loads(checked_file(raw/'acquisition.json').read_text(encoding='utf-8'))
    execution=checked_file(folder/'execution.seq' if execution_path is None else execution_path)
    audit=audit_localizer_execution(execution)
    require(expected_audit is None or audit == expected_audit,
            'Stored Localizer audit differs from execution')
    sha=audit['execution_sha256']
    require(report['schema_version']==1 and report['profile']==PROFILE
            and report['status']=='acquired_localizer_offline' and report['backend']=='koma'
            and report['koma_version']=='0.15.0' and report['julia_version']=='1.13.4'
            and report['hardware']=='not_checked' and report['additional_phase_correction'] is False
            and report['execution_sha256']==sha and report['localizer_audit']==audit,
            'Localizer acquisition provenance mismatch')
    actual={name:digest(checked_file(raw/name)) for name in RAW_FILES}
    require(actual==report['files_sha256'] and actual['acquisition.mrd']==report['mrd']['sha256']
            and report['mrd']['roundtrip']=='passed','Localizer raw file hash mismatch')
    require(report['runtime_request']['sampling']==SHARED_SAMPLING
            and report['runtime_request']['threads']==report['worker']['threads'], 'Localizer runtime request mismatch')
    reference=load_execution(execution,{'execution_sha256':sha})
    groups,bounds,phantom,errors=_read_worker(raw,audit,reference,report['worker'])
    require(report['model']==dict(phantom=SHARED_PHANTOM_NAME,coils=1,geometry_scope=GEOMETRY_SCOPE,
                        phantom_sampling=phantom,normal_phase_bounds=bounds,
                        magnetization_history='one_continuous_execution')
            and report['interpreter_comparison']==errors, 'Localizer raw verification differs from report')
    require(digest(execution)==sha and all(digest(raw/name)==value for name,value in actual.items()),
            'Localizer input changed during verification')
    return report, groups


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('execution',type=Path)
    cli.add_argument('--output-dir',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=min(4,available_cpu_count()))
    cli.add_argument('--timeout-s',type=int,default=900)
    cli.add_argument('--acquire-only',action='store_true')
    args=cli.parse_args(argv)
    report=acquire_localizer(args.execution,args.output_dir,threads=args.threads,timeout_s=args.timeout_s)
    if not args.acquire_only:
        from services.recon.localizer import reconstruct_localizer
        report=dict(acquisition=report,reconstruction=reconstruct_localizer(args.output_dir,args.output_dir/'mrpro'))
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
