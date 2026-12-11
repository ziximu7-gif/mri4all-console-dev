"""Queue boundary for a commissioned MaRCoS site adapter.

This module does not open a device socket. A site-specific adapter, installed
and validated separately, owns admission, connection, safe initialization,
exclusive access, timeouts, interlock monitoring, abort, and cleanup. No
adapter (the default) means no hardware execution. No simulation fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module, util
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from common.acquisition_data import (
    AcquisitionSystem, RAW_RECEIVER_PHASE_CONVENTION, PROTON_GAMMA_HZ_PER_T,
    build_acquisition_data, classify_snapshot_encoding, nominal_acquisition_geometry,
    save_acquisition_data_npz,
)
from . import marcos_execution as bridge
from .marcos_pulseq import require

SITE_MODULE = 'services.acq.marcos_site'
# Original compiler emits these only for an unchanged masked buffer value.
_REMOVED = re.compile(r'Instruction at tick -?\d+, buffer \d+, value 0x[0-9a-f]+, mask 0x[0-9a-f]+ will have no effect\. Skipping\.\.\.')
_REMOVED_SUMMARY = re.compile(r'NOTE: Fewer than \d+ removed-instruction warnings will not be printed -- keep this in mind when searching for the root cause\.')


@dataclass(frozen=True)
class RunRequest:
    task_id: str
    scanner_ip: str
    main_config_sha256: str
    config_sha256: str
    execution_sha256: str
    machine_code_sha256: str
    snapshot_dir: Path
    candidate_dir: Path
    expected_samples: int
    duration_s: float


def read_target(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Existing scanner configuration required')
    raw = path.read_bytes()
    cfg = json.loads(raw)
    require(cfg.get('hardware_simulation') == 'False', 'Hardware Simulation must be explicitly False')
    value = cfg.get('scanner_ip')
    require(isinstance(value, str), 'Scanner IP is missing')
    ip = ip_address(value)
    require(not (ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local),
            'Explicit scanner IP required')
    return str(ip), bridge.sha(raw)


def live_unavailable_reason():
    """GUI/queue preflight. Never import or contact the site adapter here."""
    try:
        if util.find_spec(SITE_MODULE) is None:
            return 'Commissioned MaRCoS site adapter is not installed'
        from common import config
        read_target(config.mri4_all_config_path)
    except Exception as exc:
        return f'Hardware preflight rejected: {exc}'
    return ''


def _site_session():
    reason = live_unavailable_reason()
    require(not reason, reason)
    provider = import_module(SITE_MODULE)
    require(getattr(provider, 'API_VERSION', None) == 1, 'Unsupported commissioned site adapter API')
    open_session = getattr(provider, 'open_authorized_session', None)
    require(callable(open_session), 'Commissioned site session interface is missing')
    return open_session


def check_candidate(report, prepared):
    """Restrict the first RX0 profile; no silent ADC retiming or offsets."""
    require(report['machine_code_sha256'] == bridge.sha(prepared.machine_code)
            == prepared.report['machine_code_sha256'], 'Candidate machine hash mismatch')
    require(report['hardware_ready'] is False and report['transport_attempted'] is False,
            'Expected an offline candidate, not an earlier execution')
    require(report['expected_rx0_samples'] == prepared.program.readout_number
            and report['files_sha256']['machine_code.bin'] == report['machine_code_sha256']
            and set(report['files_sha256']) == {'machine_code.bin', 'client_flodict.npz', 'nominal_adc.npz'},
            'Candidate metadata/file identity mismatch')
    require(report['client_dwell_error_ns'] == 0, 'Live RX0 profile requires exact ADC divider timing')
    require(np.all(prepared.program.adc_phase_rad == 0) and np.all(prepared.program.adc_frequency_hz == 0),
            'Live RX0 profile does not implement nonzero ADC offsets')
    for w in report['client_compile_warnings']:
        require(isinstance(w, str) and (_REMOVED.fullmatch(w) or _REMOVED_SUMMARY.fullmatch(w)),
                'Unreviewed native compiler warning: ' + str(w))
    require(not prepared._used and not prepared._gate.sent, 'Prepared client has already been used')


def _write_record(path, data):
    """Atomic publication; no overwrite of a pre-existing audit record."""
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'Execution record already exists')
    with tempfile.TemporaryDirectory(prefix='.record-', dir=path.parent) as tmp:
        p = Path(tmp)/path.name
        with p.open('w', encoding='utf-8') as stream:
            stream.write(json.dumps(data, indent=2, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        p.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _save_rx0(path, signal, counts):
    """Compatibility wrapper for MRI4ALL's shared flat complex raw.npy writer."""
    from common.rawdata import save_legacy_complex_raw
    return save_legacy_complex_raw(path, signal, counts)


def _check_session(session, request):
    """The trusted site provider, not a GUI flag, grants per-program admission."""
    require(getattr(session, 'approved_request', None) == request,
            'Site authorization is not bound to this exact execution request')
    aid = getattr(session, 'approval_id', None)
    require(isinstance(aid, str) and bool(aid.strip()) and len(aid) <= 256,
            'Site session approval ID missing')
    transport = getattr(session, 'transport', None)
    require(callable(getattr(transport, 'sendall', None)) and callable(getattr(transport, 'recv', None)),
            'Site session did not provide the legacy client transport')
    return transport, aid


def process_marcos_run(folder, scan_task, notify):
    """Execute a new imported draft once through the commissioned session owner.

    The offline report stays offline. A separate result records the exchange.
    An ambiguous/failed execution is never automatically retried or routed to
    reconstruction. STOP alone is not an emergency stop; the site adapter must
    monitor cancellation and own the physical abort/interlock mechanism.
    """
    from common import config, helper, queue, runtime, task
    from common.constants import mri4all_files, mri4all_paths, mri4all_taskdata, mri4all_scanfiles
    from common.logger import get_logger
    from common.planned_task import require_committed_plan
    log = get_logger()
    folder = Path(folder)
    stop = folder/mri4all_files.STOP
    output = folder/mri4all_taskdata.OTHER/'marcos'
    prepared = None
    request = None
    approval_id = None
    raw_metadata = None
    acquisition_artifact = None
    messages = None
    def cancelled():
        return stop.exists() or stop.is_symlink() or helper.is_terminated()
    def check_stop():
        require(not cancelled(), 'Hardware request cancelled')
    try:
        require(scan_task.pulseq is not None and scan_task.pulseq.acquisition_mode == 'marcos_run'
                and scan_task.pulseq.koma_preview is None and scan_task.pulseq.status == 'validated_draft'
                and scan_task.journal.fail_stage == 'none' and not scan_task.journal.acquisition_start
                and not scan_task.results and not folder.is_symlink()
                and folder.parent.resolve() == Path(mri4all_paths.DATA_ACQ).resolve()
                and (folder/mri4all_files.PREPARED).is_file()
                and all((folder/d).is_dir() and not (folder/d).is_symlink()
                        and not any((folder/d).iterdir()) for d in (mri4all_taskdata.RAWDATA, mri4all_taskdata.OTHER)),
                'Hardware acquisition requires a new, explicitly queued draft')
        check_stop()
        snapshot = task.read_imported_snapshot(folder, scan_task)
        link = require_committed_plan(folder, scan_task, snapshot)
        if link is not None:
            from common.pulseq_planning import resolve_bound_reference
            resolve_bound_reference(link['plan']['reference'], mri4all_paths.DATA_COMPLETE, scan_task.exam.id)
        # Fail before any compilation or transport if no approved provider exists.
        open_session = _site_session()
        main_path = Path(config.mri4_all_config_path)
        host, main_sha = read_target(main_path)
        config_path = Path(runtime.get_base_path())/'config/config_acq.json'
        scan_task.journal.acquisition_start = helper.get_datetime()
        require(task.write_task(folder, scan_task), 'Unable to persist hardware acquisition start')
        notify('Preparing exact MaRCoS hardware request; site authorization pending...')
        prepared, report = bridge.prepare_client_snapshot(folder/mri4all_taskdata.SEQ, config_path, output,
                                                           stop_path=stop)
        check_candidate(report, prepared)
        request = RunRequest(scan_task.id, host, main_sha, report['config_sha256'],
                             snapshot['execution_sha256'], report['machine_code_sha256'],
                             folder/mri4all_taskdata.SEQ, output, report['expected_rx0_samples'],
                             report['duration_s'])
        require(report['execution_sha256'] == request.execution_sha256, 'Candidate execution changed')
        def recheck():
            check_stop()
            require(read_target(main_path) == (host, main_sha)
                    and bridge.sha(config_path.read_bytes()) == request.config_sha256,
                    'Scanner configuration changed after compilation')
            current = task.read_task(folder)
            require(current is not None and current.model_dump() == scan_task.model_dump(),
                    'ScanTask changed after compilation')
            require(task.read_imported_snapshot(folder, current) == snapshot, 'Execution snapshot changed')
            require_committed_plan(folder, current, snapshot)
            require(bridge.sha((output/'report.json').read_bytes()) == report_sha,
                    'Candidate report changed')
            for name, digest in report['files_sha256'].items():
                require(bridge.sha((output/name).read_bytes()) == digest, 'Candidate file changed: '+name)
            check_candidate(report, prepared)
        report_bytes = (output/'report.json').read_bytes()
        require(json.loads(report_bytes) == report, 'Candidate report differs from prepared metadata')
        report_sha = bridge.sha(report_bytes)
        recheck()
        # Durable intent precedes handing the request to the session owner.
        _write_record(output/'run_intent.json', dict(schema_version=1, task_id=request.task_id,
            scanner_ip=host, config_sha256=request.config_sha256, main_config_sha256=main_sha,
            execution_sha256=request.execution_sha256, machine_code_sha256=request.machine_code_sha256,
            candidate_report_sha256=report_sha, status='dispatch_intent_no_automatic_retry',
            expected_rx0_samples=request.expected_samples))
        # Provider must authorize this exact request, return an exclusive
        # monitored session, and safely clean up even on exceptions.
        with open_session(request, cancelled=cancelled) as session:
            transport, approval_id = _check_session(session, request)
            recheck()
            log.info('MARCOS_RUN dispatching authorized machine=%s samples=%d',
                     request.machine_code_sha256, request.expected_samples)
            notify('MaRCoS hardware execution requested; scanner interlocks owned by site adapter')
            check_stop()
            signal, messages = bridge.run_prepared(prepared, transport=transport,
                                                   expected_machine_sha256=request.machine_code_sha256)
        check_stop()
        require(not messages.get('warnings'), 'Server reported warnings; acquisition not admitted')
        events = getattr(prepared, 'adc_events', None)
        require(events is not None, 'Prepared MaRCoS client is missing its exact ADC event table')
        directions, position_m, geometry_scope = nominal_acquisition_geometry(snapshot)
        larmor_mhz = float(prepared.program.profile.larmor_mhz)
        require(np.isfinite(larmor_mhz) and larmor_mhz > 0, 'Invalid MaRCoS Larmor frequency')
        b0_tesla = larmor_mhz * 1e6 / PROTON_GAMMA_HZ_PER_T
        scanner = getattr(scan_task, 'system', None)
        vendor = str(getattr(scanner, 'name', '') or '').strip()
        model = str(getattr(scanner, 'model', '') or '').strip()
        if not vendor or vendor.lower() == 'unknown':
            vendor = 'MRI4ALL'
        if not model or model.lower() == 'unknown':
            model = 'T510 / MaRCoS Client'
        system = AcquisitionSystem(
            vendor, model, b0_tesla, int(round(larmor_mhz * 1e6)), geometry_scope,
            'nominal Pulseq ADC sample centres; no hardware clock timestamps',
            'T510 MaRCoS RX0 complex I/Q; no software phase/frequency correction; ADC offsets constrained to zero')
        acquisition = build_acquisition_data(
            events, backend='t510', signal=signal, logical_to_scanner=directions,
            position_m=position_m, phase_convention=RAW_RECEIVER_PHASE_CONVENTION,
            trajectory_source='nominal_execution', system=system,
            encoding_kind=classify_snapshot_encoding(snapshot, events), channel_names=('rx0',))
        acquisition_artifact = save_acquisition_data_npz(
            folder/mri4all_taskdata.RAWDATA/'acquisition_data.npz', acquisition)
        acquisition_artifact['path'] = 'rawdata/acquisition_data.npz'
        raw_metadata = _save_rx0(folder/mri4all_taskdata.RAWDATA/mri4all_scanfiles.RAWDATA,
                                 signal, tuple(map(int, prepared.program.adc_counts)))
        _write_record(output/'execution_result.json', dict(schema_version=1,
            status='legacy_rx0_received', execution_sha256=request.execution_sha256,
            machine_code_sha256=request.machine_code_sha256, approval_id=approval_id,
            run_seq_attempted=True, reply_validated=True, server_messages=messages,
            actual_client_dwell_us=report['client_actual_rx_t_us'], rx0=raw_metadata,
            acquisition_data=acquisition_artifact,
            phase_convention=acquisition.phase_convention,
            trajectory_source=acquisition.trajectory_source,
            mrd_published=False, reconstruction_performed=False))
        scan_task.pulseq.status = 'hardware_rx0_acquired'
        scan_task.journal.acquisition_end = helper.get_datetime()
        require(task.write_task(folder, scan_task), 'Unable to persist RX0 acquisition completion')
        require(queue.move_task(str(folder), mri4all_paths.DATA_COMPLETE), 'Unable to move RX0 task to complete')
    except Exception:
        attempted = bool(prepared is not None and prepared._gate.sent)
        log.exception('MARCOS_RUN failed; run_seq attempted=%s; no automatic retry', attempted)
        if output.is_dir() and not (output/'execution_result.json').exists():
            try:
                _write_record(output/'execution_result.json', dict(schema_version=1,
                    status='failed_or_execution_outcome_unknown' if attempted else 'request_failed_before_run_seq',
                    run_seq_attempted=attempted, approval_id=approval_id, automatic_retry=False,
                    server_messages=messages, rx0=raw_metadata,
                    acquisition_data=acquisition_artifact, mrd_published=False,
                    reconstruction_performed=False))
            except Exception:
                log.exception('Unable to persist hardware failure record')
        scan_task.journal.failed_at = helper.get_datetime()
        scan_task.journal.fail_stage = 'acquisition'
        if scan_task.pulseq is not None:
            scan_task.pulseq.status = 'validated_draft'
        task.write_task(folder, scan_task)
        queue.move_task(str(folder), mri4all_paths.DATA_FAILURE)
        notify('MaRCoS request failed; execution may be uncertain. Do not retry automatically.')
        return False
    log.info('MARCOS_RUN RX0 received: %d samples; no reconstruction', raw_metadata['flat_samples'])
    notify('MaRCoS RX0 received; raw data only, no MRD or reconstruction')
    return True
