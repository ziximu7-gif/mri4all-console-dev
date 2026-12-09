"""C3.1 Native raw-only admission and publication; no hardware or Julia in unit tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from common import native_draft_edit, native_koma as scheduling, task
from common.constants import mri4all_files, mri4all_paths
from common.koma_preview import KomaPreviewOptions
from sequence_backend import native_soft_delay as engine, snapshot, native_koma as admission
from sequence_backend.registry import ImportRejected
from services.acq import native_koma as worker, pulseq_backend as backend
from test_native_draft_edit import EXAM, _draft, _files
from test_native_scan_draft import queue_root
from test_native_sequence_library import catalogue

OPTIONS = KomaPreviewOptions(threads=1, timeout_s=90, sampling='lattice')


@pytest.fixture
def profile(monkeypatch):
    defaults = {'tr': .25, 'te': .008, 'n_x': 128}
    monkeypatch.setattr(engine, '_DEFAULT_PARAMETER_SHA256', engine.parameter_fingerprint(defaults))
    return dict(bundle_kind='native_sequence_bundle', sequence_name='gre2D_sequence',
                provider_version='0.0.58', compilation_mode='soft_delay',
                parameter_values=dict(defaults, tr=.251), duration_s=38.403,
                execution_files=[dict(pulseq_format='1.5.1', next_sequence=None)],
                validation=dict(profile_id=engine.PROFILE_ID, template_parameter_values=defaults,
                                verification={'soft_delay_equivalence': 'passed'},
                                files=[dict(blocks=918, rf_events=153, adc_readouts=128)]))


def test_admitted_profile(profile):
    assert admission.check_profile(profile)['target_tr_s'] == .251


@pytest.mark.parametrize('bad', ['name', 'version', 'tr', 'matrix', 'chain', 'generator', 'blocks'])
def test_profile_rejects_unverified_requests(profile, bad):
    if bad == 'name': profile['sequence_name'] = 'epi2D_sequence'
    elif bad == 'version': profile['provider_version'] = '0.0.59'
    elif bad == 'tr': profile['parameter_values']['tr'] = .3
    elif bad == 'matrix': profile['parameter_values']['n_x'] = 64
    elif bad == 'chain': profile['execution_files'].append(profile['execution_files'][0])
    elif bad == 'generator': profile['compilation_mode'] = 'generator'
    elif bad == 'blocks': profile['validation']['files'][0]['blocks'] = 919
    with pytest.raises(ImportRejected):
        admission.check_profile(profile)


def test_native_cpu_request_is_explicit(catalogue, queue_root, tmp_path, monkeypatch):
    library, _, _ = catalogue
    folder, scan, bundle, revision, _, _ = _draft(library, queue_root, tmp_path)
    before = _files(folder)
    # Synthetic compiler is intentionally NOT admitted by the real profile.
    with pytest.raises(ImportRejected):
        scheduling.schedule_native_koma(folder, exam_id=EXAM, expected_revision=revision, options=OPTIONS)
    assert _files(folder) == before
    monkeypatch.setattr(scheduling, 'check_profile', lambda b: None)
    with pytest.raises(ImportRejected, match='Stale'):
        scheduling.schedule_native_koma(folder, exam_id=EXAM, expected_revision='stale', options=OPTIONS)
    assert _files(folder) == before
    scheduling.schedule_native_koma(folder, exam_id=EXAM, expected_revision=revision, options=OPTIONS)
    saved = task.read_task(folder)
    assert saved.native_bundle.status == 'koma_queued'
    assert saved.native_bundle.koma_preview == OPTIONS
    assert saved.pulseq is None and saved.parameters == scan.parameters
    assert task.read_native_draft(folder, saved) == bundle
    assert (folder / mri4all_files.PREPARED).is_file()
    assert not (folder / mri4all_files.LOCK).exists()
    with pytest.raises(ImportRejected):
        native_draft_edit.open_draft(folder, exam_id=EXAM)
    with pytest.raises(ValueError, match='Native draft is offline only'):
        task.read_imported_snapshot(folder, saved)


@pytest.mark.parametrize('bad', [dict(threads=1, sampling='shared_water'),
                                 dict(threads=1, hardware=True), dict(threads=True)])
def test_native_options_reject_hardware_and_other_modes(bad):
    with pytest.raises(ValueError):
        scheduling.validate_options(bad)


@pytest.fixture
def raw_fixture(tmp_path, monkeypatch):
    n, nx = 128, 256
    labels = {'LIN': np.arange(n), 'SLC': np.zeros(n, dtype=int), 'SEG': np.ones(n, dtype=int)}
    reference = dict(source=tmp_path / 'execution.seq', execution_sha256='a'*64,
                     duration_s=38.403, timing={'TE': .008, 'TR': .251},
                     t=np.arange(n*nx)*1e-5, k=np.column_stack((np.arange(n*nx)*.001,
                                                                  np.zeros(n*nx), np.zeros(n*nx))),
                     adc=np.column_stack((np.arange(n)+100, np.full(n,nx), np.full(n,1e-5),
                                          np.zeros(n), np.zeros(n), labels['LIN'])),
                     rf=np.column_stack((np.arange(153)+1, np.arange(153)*.251)), labels=labels)
    bundle = dict(bundle_id='b'*64)
    source = tmp_path / 'bundle'; source.mkdir()
    output = tmp_path / 'output'
    monkeypatch.setattr(worker, 'read_native_bundle', lambda _: deepcopy(bundle))
    monkeypatch.setattr(worker, 'load_reference', lambda *args: reference)
    def fake_run(source, out, expected_hash, **kwargs):
        assert expected_hash == reference['execution_sha256']
        assert kwargs['threads'] == 1 and kwargs['sampling'] == 'lattice'
        samples = np.column_stack((reference['t'], reference['k'], np.ones(n*nx), -np.ones(n*nx)))
        np.savetxt(out / 'adc_samples.tsv', samples)
        np.savetxt(out / 'adc_events.tsv', reference['adc'])
        np.savetxt(out / 'adc_slices.tsv', np.column_stack((reference['adc'][:,0], labels['SLC'])))
        np.savetxt(out / 'rf_centers.tsv', reference['rf'])
        base = np.column_stack((np.zeros(13), np.zeros(13), np.arange(-6,7)*.0005,
                                np.full(13,.5), np.ones(13), np.ones(13), np.ones(13), np.zeros(13)))
        lo, hi = base.copy(), base.copy()
        lo[:,2] -= .000125; hi[:,2] += .000125
        np.savetxt(out / 'phantom_spins.tsv', np.concatenate((lo,hi)))
        (out / 'koma.log').write_text('Synthetic test worker only')
        return dict(duration_s=reference['duration_s'], spins=26, phantom=backend.KOMA_PHANTOM_MODEL,
                    execution_sha256=expected_hash, threads=1)
    monkeypatch.setattr(backend, 'run_koma', fake_run)
    return source, output, reference, fake_run


@pytest.mark.parametrize('existing', [False, True])
def test_verified_raw_publication(raw_fixture, existing):
    source, output, reference, _ = raw_fixture
    if existing:
        output.mkdir()
    report = worker.acquire_native_raw(source, output, options=OPTIONS)
    signal = np.load(output / 'raw.npy', allow_pickle=False)
    assert signal.shape == (128,256) and np.all(signal == 1-1j)
    np.testing.assert_array_equal(np.load(output / 'trajectory.npy'), reference['k'].reshape(128,256,3))
    assert report['dummy_excitations'] == 25 and report['total_adc_samples'] == 32768
    assert report['worker_elapsed_s'] >= 0
    assert report['verified_labels'] == ['LIN','SLC']
    assert report['hardware'] == report['reconstruction'] == 'not_checked'
    assert not (output / 'acquisition.mrd').exists()
    assert json.loads((output / 'acquisition.json').read_text()) == report
    for name, digest in report['files'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('bad', ['trajectory', 'time', 'slice', 'rf', 'zero', 'cancel', 'bundle'])
def test_rejected_raw_never_publishes(raw_fixture, monkeypatch, tmp_path, bad):
    source, output, _, fake = raw_fixture
    stop = tmp_path / 'STOP'
    output.mkdir()
    def corrupted(source_path, out, expected_hash, **kwargs):
        info = fake(source_path, out, expected_hash, **kwargs)
        if bad == 'cancel': stop.touch()
        elif bad == 'bundle': monkeypatch.setattr(worker,'read_native_bundle',lambda _: {'bundle_id':'changed'})
        else:
            name = {'slice':'adc_slices.tsv','rf':'rf_centers.tsv'}.get(bad,'adc_samples.tsv')
            data = np.loadtxt(out / name, ndmin=2)
            if bad == 'zero': data[:,4:] = 0
            else: data[0, {'trajectory':1,'time':0,'slice':1,'rf':1}[bad]] += 1
            np.savetxt(out / name,data)
        return info
    monkeypatch.setattr(backend,'run_koma',corrupted)
    with pytest.raises((ImportRejected, AssertionError)):
        worker.acquire_native_raw(source, output, options=OPTIONS, stop_path=stop)
    assert not any(output.iterdir())
    assert (tmp_path / 'output-koma-failed.log').is_file()


def test_real_native_adc_reference(tmp_path):
    """Real installed provider; no Julia launch. Confirm assumptions on actual bytes."""
    from sequence_backend.library import SequenceLibrary
    library = SequenceLibrary(tmp_path / 'library')
    tid = library.import_native('gre2D_sequence')['id']
    source = tmp_path / 'gre'
    bundle = snapshot.prepare_draft(library, tid, None, source)
    reference = admission.load_reference(source, bundle)
    assert reference['adc'].shape == (128,6)
    assert reference['rf'].shape == (153,2)
    assert reference['k'].shape == (32768,3)
    assert reference['t'].shape == (32768,)
    assert reference['timing']['TR'] == pytest.approx(.25, abs=1e-9)


@pytest.mark.parametrize('scheduled', [True, False])
def test_service_only_executes_explicit_native_requests(catalogue, queue_root, tmp_path, monkeypatch, scheduled):
    library, _, _ = catalogue
    folder, _, _, revision, _, _ = _draft(library, queue_root, tmp_path)
    for key in ('DATA_ACQ','DATA_COMPLETE','DATA_FAILURE','DATA_QUEUE_RECON'):
        root = tmp_path / key; root.mkdir()
        monkeypatch.setattr(mri4all_paths,key,str(root))
    monkeypatch.setattr(scheduling, 'check_profile', lambda _: None)
    monkeypatch.setattr(admission, 'check_profile', lambda _: None)
    if scheduled:
        scheduling.schedule_native_koma(folder, exam_id=EXAM, expected_revision=revision, options=OPTIONS)
    acq = Path(mri4all_paths.DATA_ACQ) / folder.name
    folder.rename(acq)
    calls = []
    def fake_acquisition(bundle_dir, raw_dir, *, options, stop_path, progress):
        assert options == OPTIONS and stop_path == acq / mri4all_files.STOP
        calls.append(bundle_dir)
        (raw_dir / 'raw.npy').write_bytes(b'synthetic worker result')
    monkeypatch.setattr(worker,'acquire_native_raw',fake_acquisition)
    assert worker.process_native_task(acq,task.read_task(acq),lambda _:None) is scheduled
    target = Path(mri4all_paths.DATA_COMPLETE if scheduled else mri4all_paths.DATA_FAILURE)/acq.name
    assert target.is_dir() and not acq.exists()
    assert task.read_task(target).native_bundle.status == ('acquired_raw_only' if scheduled else 'koma_failed')
    assert len(calls) == int(scheduled)
    assert not any(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())


def test_native_defaults_match_verified_cli_configuration(monkeypatch):
    monkeypatch.setattr(scheduling, 'default_koma_preview',
                        lambda: KomaPreviewOptions(threads=2, timeout_s=900))
    options = scheduling.default_native_koma_options()
    assert options == KomaPreviewOptions(threads=2, timeout_s=1800, sampling='lattice')
    # The explicit per-task limit is not silently overridden.
    assert scheduling.validate_options(OPTIONS) == OPTIONS


def test_worker_timeout_keeps_raw_empty_and_log(raw_fixture, monkeypatch, tmp_path):
    source, output, _, _ = raw_fixture
    output.mkdir()
    def timed_out(source, out, expected_hash, **kwargs):
        assert kwargs['timeout_s'] == OPTIONS.timeout_s
        (out / 'koma.log').write_text('Synthetic Julia timeout')
        raise TimeoutError('Koma CPU preview exceeded 90 s')
    monkeypatch.setattr(backend, 'run_koma', timed_out)
    with pytest.raises(TimeoutError):
        worker.acquire_native_raw(source, output, options=OPTIONS)
    assert not any(output.iterdir())
    assert (tmp_path / 'output-koma-failed.log').read_text() == 'Synthetic Julia timeout'


@pytest.mark.parametrize('kind', ['timeout', 'cancelled', 'error'])
def test_service_persists_failure_reason(catalogue, queue_root, tmp_path, monkeypatch, kind):
    library, _, _ = catalogue
    folder, _, _, revision, _, _ = _draft(library, queue_root, tmp_path)
    for key in ('DATA_ACQ', 'DATA_COMPLETE', 'DATA_FAILURE', 'DATA_QUEUE_RECON'):
        root = tmp_path / key
        root.mkdir()
        monkeypatch.setattr(mri4all_paths, key, str(root))
    monkeypatch.setattr(scheduling, 'check_profile', lambda _: None)
    monkeypatch.setattr(admission, 'check_profile', lambda _: None)
    scheduling.schedule_native_koma(folder, exam_id=EXAM, expected_revision=revision, options=OPTIONS)
    acq = Path(mri4all_paths.DATA_ACQ) / folder.name
    folder.rename(acq)
    messages = []

    def fail(bundle_dir, raw_dir, *, options, stop_path, progress):
        assert options == OPTIONS
        (acq / 'rawdata-koma-failed.log').write_text('Synthetic worker failure')
        if kind == 'timeout':
            raise TimeoutError('Koma CPU preview exceeded 90 s')
        if kind == 'cancelled':
            stop_path.touch()
            raise RuntimeError('Koma acquisition cancelled')
        raise ValueError('Interpreter mismatch')

    monkeypatch.setattr(worker, 'acquire_native_raw', fail)
    assert not worker.process_native_task(acq, task.read_task(acq), messages.append)
    target = Path(mri4all_paths.DATA_FAILURE) / acq.name
    saved = task.read_task(target)
    assert saved.native_bundle.status == 'koma_failed'
    assert saved.journal.fail_stage == 'acquisition'
    record = saved.other[scheduling.FAILURE_KEY]
    assert record['reason'] == kind and record['timeout_s'] == 90
    assert record['elapsed_s'] >= 0 and record['message']
    assert record['worker_log'] == 'rawdata-koma-failed.log'
    assert not any((target / 'rawdata').iterdir())
    assert not any(Path(mri4all_paths.DATA_QUEUE_RECON).iterdir())
    if kind == 'timeout':
        assert record['error_type'] == 'TimeoutError'
        assert 'timeout (limit 90 s)' in messages[-1]
