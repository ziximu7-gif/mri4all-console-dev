"""Dependency-light tests of the new real-MRI verification oracles.

These never execute MRI, and cannot substitute for test_real_planned_queue.
"""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from pulseq_planned_e2e_support import (QueueCall, check_worker_readout,
    direct_adjoint, read_worker_samples, unit_complex_nrmse)


@pytest.mark.parametrize('shape', [(8, 6), (7, 5), (8, 5), (7, 6)])
def test_direct_adjoint_signed_voxel_grid(shape):
    nx, ny = shape
    metadata = dict(recon_matrix=[nx, ny, 1], recon_fov_m=[.08, .054, .01],
                    encoded_fov_m=[.16, .054, .01])
    trajectory = np.array([[-3.4, .25], [2.4, -1.5], [.1, 2.3], [0., 0.]])
    signal = np.array([1.+2j, -.4+1j, .7-.5j, -.3j])
    observed = direct_adjoint(signal, trajectory, metadata)
    expected = np.empty((ny, nx), complex)
    for j in range(ny):
        for i in range(nx):
            x = (i-nx//2)*.08/nx
            y = (j-ny//2)*.054/ny
            expected[j, i] = sum(s*np.exp(2j*np.pi*(kx/.16*x+ky/.054*y))
                                for s, (kx, ky) in zip(signal, trajectory))
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize('operation', ['phase', 'conjugate', 'flip', 'shift'])
def test_normalized_complex_comparison_rejects_signal_changes(operation):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(6, 8)) + 1j*rng.normal(size=(6, 8))
    assert unit_complex_nrmse(a*.031, a) < 1e-14
    changed = {'phase': a*np.exp(.3j), 'conjugate': a.conj(),
               'flip': a[:, ::-1], 'shift': np.roll(a, 1, axis=0)}[operation]
    assert unit_complex_nrmse(changed, a) > .1


@pytest.mark.parametrize('bad', ['zero', 'nan', 'real', 'shape'])
def test_complex_comparison_requires_nonzero_finite_complex_result(bad):
    a = np.ones((2, 3), complex)
    b = {'zero': a*0, 'nan': a*np.nan, 'real': a.real, 'shape': a.T}[bad]
    with pytest.raises(AssertionError):
        unit_complex_nrmse(b, a)


def _samples():
    frame = np.array([[1.,0.,0.], [0.,.8,-.6], [0.,.6,.8]])
    logical_k = np.array([[-40.,20.,0.],[-20.,20.,0.],[0.,20.,0.],[20.,20.,0.]])
    signal = np.array([.4+1.3j, -.2+.3j, -1.1-.6j, .2-.9j])
    raw = np.column_stack((np.arange(4)*1e-5, logical_k@frame.T, signal.real, signal.imag))
    fov = np.array([.08,.06,.008])
    data = signal.astype(np.complex64)[None,:]
    trajectory = (logical_k*fov).astype(np.float32)
    return raw, frame, fov, data, trajectory


@pytest.mark.parametrize('dimensions', [2,3])
def test_worker_readout_roundtrip(dimensions):
    raw, frame, fov, data, trajectory = _samples()
    check_worker_readout(data, trajectory[:, :dimensions], raw, frame, fov)


@pytest.mark.parametrize('bad', ['phase', 'conjugation', 'scale', 'order', 'traj', 'frame', 'nonfinite'])
def test_worker_readout_rejects_changed_values(bad):
    raw, frame, fov, data, trajectory = _samples()
    if bad == 'phase': data *= np.complex64(np.exp(.01j))
    elif bad == 'conjugation': data = data.conj()
    elif bad == 'scale': data *= np.float32(.99)
    elif bad == 'order': data = data[:, ::-1]
    elif bad == 'traj': trajectory[0, 0] += .003
    elif bad == 'frame': frame = np.eye(3)
    elif bad == 'nonfinite': trajectory[0, 0] = np.nan
    with pytest.raises(AssertionError):
        check_worker_readout(data, trajectory, raw, frame, fov)


@pytest.mark.parametrize('header', ['', 't\tkx\tky\tkz\tRe\tIm\n'])
def test_worker_samples_exact_tsv(tmp_path, header):
    raw, *_ = _samples()
    path = tmp_path/'adc_samples.tsv'
    with path.open('w') as stream:
        stream.write(header)
        np.savetxt(stream, raw, delimiter='\t', fmt='%.18e')
    np.testing.assert_array_equal(read_worker_samples(path), raw)


@pytest.mark.parametrize('bad', ['time', 'nan', 'columns', 'header'])
def test_worker_samples_fail_closed(tmp_path, bad):
    raw, *_ = _samples()
    path = tmp_path/'adc_samples.tsv'
    if bad == 'time': raw[1, 0] = raw[0, 0]
    elif bad == 'nan': raw[1, 3] = np.nan
    elif bad == 'columns': raw = raw[:, :-1]
    np.savetxt(path, raw, delimiter='\t')
    if bad == 'header': path.write_text('foo\tbar\tbad\tbad\tbad\tbad\n'+path.read_text())
    with pytest.raises((AssertionError, ValueError)):
        read_worker_samples(path)


def _queue(tmp_path):
    q = tmp_path/'queue'; q.mkdir()
    old = q/'exam#scan_1'; old.mkdir(); (old/'scan.json').touch()
    new = q/'exam#scan_2'; new.mkdir(); (new/'scan.json').touch()
    scan = lambda i: NS(id=f'scan-{i}', sequence='imported_pulseq', exam=NS(id='exam'),
                        scan_number=i, pulseq=NS())
    return old, new, scan(1), scan(2)


@pytest.mark.parametrize('as_string', [False, True])
def test_queue_call_rebinds_only_task_specific_arguments(tmp_path, as_string):
    old, new, oldscan, newscan = _queue(tmp_path)
    def service(folder, scan, *, stop_path, flag=False): return folder, scan, stop_path, flag
    cast = str if as_string else Path
    call = QueueCall.capture(service, (cast(old), oldscan), {'stop_path':cast(old/'STOP'), 'flag':True},
                             root=tmp_path, read_task=lambda p: oldscan)
    result = call.run(new, newscan)
    assert result == (cast(new), newscan, cast(new/'STOP'), True)


def test_queue_call_supports_existing_queue_name_argument(tmp_path):
    old, new, oldscan, newscan = _queue(tmp_path)
    def service(name, *, scan_id): return name, scan_id
    call = QueueCall.capture(service, (old.name,), {'scan_id':oldscan.id},
                             root=tmp_path, read_task=lambda p: oldscan)
    assert call.run(new, newscan) == (new.name, newscan.id)


@pytest.mark.parametrize('bad', ['outside', 'different_exam', 'same_id', 'unknown_object'])
def test_queue_call_refuses_unsafe_replay(tmp_path, bad):
    old, new, oldscan, newscan = _queue(tmp_path)
    def service(folder, *, extra=None): return folder, extra
    extra = object() if bad == 'unknown_object' else None
    call = QueueCall.capture(service, (old,), {'extra':extra}, root=tmp_path, read_task=lambda p: oldscan)
    if bad == 'outside': new = tmp_path.parent/'other'
    elif bad == 'different_exam': newscan.exam.id = 'other'
    elif bad == 'same_id': newscan.id = oldscan.id
    with pytest.raises(AssertionError):
        call.run(new, newscan)


def test_queue_call_rejects_ambiguous_folder_name(tmp_path):
    old, new, oldscan, _ = _queue(tmp_path)
    duplicate = tmp_path/'other'/old.name; duplicate.mkdir(parents=True); (duplicate/'scan.json').touch()
    with pytest.raises(AssertionError, match='one real temporary task folder'):
        QueueCall.capture(lambda folder: folder, (old.name,), {}, root=tmp_path, read_task=lambda p: oldscan)


def _lifecycle(tmp_path):
    from pulseq_planned_e2e_support import QUEUE_STAGES
    paths = {key: tmp_path/key for key in QUEUE_STAGES}
    for path in paths.values():
        path.mkdir()
    entry = lambda stage: NS(folder=paths[stage]/'exam#scan_1', scan_id='scan-1',
                             exam_id='exam', scan_number=1)
    probe = NS(root=tmp_path, calls={'acq':entry('DATA_ACQ'), 'recon':entry('DATA_RECON')})
    return paths, probe


def test_active_service_entry_is_not_waiting_queue(tmp_path):
    from pulseq_planned_e2e_support import checked_queue_layout
    paths, probe = _lifecycle(tmp_path)
    # The failure seen on the real VM: the call was captured AFTER promotion.
    assert paths['DATA_QUEUE_ACQ'] != probe.calls['acq'].folder.parent
    assert paths['DATA_QUEUE_RECON'] != probe.calls['recon'].folder.parent
    assert checked_queue_layout(paths, probe) == paths


@pytest.mark.parametrize('bad', ['acq_pending', 'recon_pending', 'missing', 'alias',
                                 'outside', 'symlink', 'nested', 'identity', 'exam', 'number', 'name'])
def test_active_service_entry_fails_closed(tmp_path, bad):
    from pulseq_planned_e2e_support import checked_queue_layout
    paths, probe = _lifecycle(tmp_path)
    if bad == 'acq_pending': probe.calls['acq'].folder = paths['DATA_QUEUE_ACQ']/'exam#scan_1'
    elif bad == 'recon_pending': probe.calls['recon'].folder = paths['DATA_QUEUE_RECON']/'exam#scan_1'
    elif bad == 'missing': del paths['DATA_ACQ']
    elif bad == 'alias': paths['DATA_QUEUE_RECON'] = paths['DATA_QUEUE_ACQ']
    elif bad == 'outside': paths['DATA_ACQ'] = tmp_path.parent
    elif bad == 'symlink':
        link = tmp_path/'link'; link.symlink_to(paths['DATA_ACQ'], target_is_directory=True)
        paths['DATA_ACQ'] = link
    elif bad == 'nested':
        nested = paths['DATA_ACQ']/'nested'; nested.mkdir(); paths['DATA_QUEUE_ACQ'] = nested
    elif bad == 'identity': probe.calls['recon'].scan_id = 'scan-2'
    elif bad == 'exam': probe.calls['recon'].exam_id = 'other'
    elif bad == 'number': probe.calls['recon'].scan_number = 2
    elif bad == 'name': probe.calls['recon'].folder = paths['DATA_RECON']/'exam#scan_2'
    with pytest.raises(AssertionError):
        checked_queue_layout(paths, probe)


def test_promotions_rebind_both_active_service_calls(tmp_path):
    from pulseq_planned_e2e_support import checked_queue_layout, promote_test_task, hashes
    paths, probe = _lifecycle(tmp_path)
    dirs = checked_queue_layout(paths, probe)
    oldscan = NS(id='scan-1', sequence='imported_pulseq', exam=NS(id='exam'), scan_number=1, pulseq=NS())
    newscan = NS(id='scan-2', sequence='imported_pulseq', exam=NS(id='exam'), scan_number=2, pulseq=NS())
    # Explicit service doubles only. Their folder moves model the destination
    # of each real service; no actual MRI is claimed by this regression.
    def acq_service(folder, scan, *, stop_path):
        assert Path(folder).parent == dirs['DATA_ACQ'] and scan is newscan
        assert Path(stop_path) == Path(folder)/'STOP'
        Path(folder).rename(dirs['DATA_QUEUE_RECON']/Path(folder).name)
    def recon_service(folder, scan):
        assert Path(folder).parent == dirs['DATA_RECON'] and scan is newscan
        Path(folder).rename(dirs['DATA_COMPLETE']/Path(folder).name)
    old = probe.calls['acq'].folder; old.mkdir(); (old/'scan.json').touch()
    acq = QueueCall.capture(acq_service, (str(old), oldscan), {'stop_path':str(old/'STOP')},
                           root=tmp_path, read_task=lambda p: oldscan)
    old = old.rename(probe.calls['recon'].folder)
    recon = QueueCall.capture(recon_service, (old, oldscan), {}, root=tmp_path, read_task=lambda p: oldscan)
    old.rename(dirs['DATA_COMPLETE']/old.name)
    draft = dirs['DATA_QUEUE_ACQ']/'exam#scan_2'; draft.mkdir()
    (draft/'scan.json').write_text('same task bytes'); (draft/'PREPARED').touch()
    (draft/'seq').mkdir(); (draft/'seq/execution.seq').write_bytes(b'exact signed sequence')
    before = hashes(draft)
    active = promote_test_task(draft, dirs['DATA_QUEUE_ACQ'], dirs['DATA_ACQ'], tmp_path)
    assert hashes(active) == before
    acq.run(active, newscan)
    pending = dirs['DATA_QUEUE_RECON']/draft.name
    assert hashes(pending) == before
    active = promote_test_task(pending, dirs['DATA_QUEUE_RECON'], dirs['DATA_RECON'], tmp_path)
    assert hashes(active) == before
    recon.run(active, newscan)
    assert hashes(dirs['DATA_COMPLETE']/draft.name) == before
    assert all(not any(dirs[key].iterdir()) for key in dirs if key != 'DATA_COMPLETE')


@pytest.mark.parametrize('bad', ['same_root', 'wrong_pending', 'outside', 'destination_exists',
                                 'destination_symlink', 'source_symlink', 'missing_scan', 'scan_symlink'])
def test_promotions_reject_unsafe_paths(tmp_path, bad):
    from pulseq_planned_e2e_support import promote_test_task, hashes
    paths, _ = _lifecycle(tmp_path)
    pending, active = paths['DATA_QUEUE_ACQ'], paths['DATA_ACQ']
    folder = pending/'exam#scan_2'; folder.mkdir(); (folder/'scan.json').write_text('original')
    before = hashes(folder)
    actual_folder = folder
    if bad == 'same_root': active = pending
    elif bad == 'wrong_pending': pending = paths['DATA_QUEUE_RECON']
    elif bad == 'outside': active = tmp_path.parent
    elif bad == 'destination_exists':
        occupied = active/folder.name; occupied.mkdir(); (occupied/'keep').write_text('untouched')
    elif bad == 'destination_symlink': (active/folder.name).symlink_to(tmp_path/'missing')
    elif bad == 'source_symlink':
        actual_folder = pending/'alias'; actual_folder.symlink_to(folder, target_is_directory=True)
    elif bad == 'missing_scan': (folder/'scan.json').unlink(); before = hashes(folder)
    elif bad == 'scan_symlink':
        (folder/'scan.json').unlink(); (tmp_path/'other.json').write_text('original')
        (folder/'scan.json').symlink_to(tmp_path/'other.json')
    with pytest.raises(AssertionError):
        promote_test_task(actual_folder, pending, active, tmp_path)
    assert folder.is_dir() and hashes(folder) == before
    if bad == 'destination_exists': assert (active/folder.name/'keep').read_text() == 'untouched'


@pytest.mark.parametrize('keyword', [False, True])
def test_queue_call_fresh_notify_recorder(tmp_path, keyword):
    from pulseq_planned_e2e_support import QueueNotifications
    old, new, oldscan, newscan = _queue(tmp_path)
    original_calls = []
    def old_notify(*args, **kwargs):
        original_calls.append((args, kwargs))
        raise AssertionError('Bootstrap callback must not be replayed')
    observed = []
    def service(folder, scan, notify):
        assert folder == new and scan is newscan
        assert isinstance(notify, QueueNotifications)
        assert notify.events == []
        assert notify('started', scan.id) is None
        assert notify(stage='finished', folder=folder) is None
        observed.append(notify)
        return 'original service result'
    args = (old, oldscan) if keyword else (old, oldscan, old_notify)
    kwargs = {'notify':old_notify} if keyword else {}
    call = QueueCall.capture(service, args, kwargs, root=tmp_path, read_task=lambda p: oldscan)
    call.check_replay_contract(oldscan)
    assert observed == original_calls == []
    assert call.arguments['notify'] is old_notify
    assert call.run(new, newscan) == 'original service result'
    assert call.run(new, newscan) == 'original service result'
    assert observed[0] is not observed[1]
    for recorder in observed:
        assert recorder.events == [(('started', newscan.id), {}), ((), {'stage':'finished', 'folder':new})]
    assert original_calls == [] and call.arguments['notify'] is old_notify


def test_queue_call_optional_notify_none(tmp_path):
    old, new, oldscan, newscan = _queue(tmp_path)
    def service(folder, scan, *, notify=None):
        assert scan is newscan and folder == new and notify is None
        return True
    call = QueueCall.capture(service, (old, oldscan), {'notify':None}, root=tmp_path, read_task=lambda p:oldscan)
    call.check_replay_contract(oldscan)
    assert call.run(new, newscan) is True


@pytest.mark.parametrize('bad', ['stop_requested', 'callback', 'notify_object', 'notify_string', 'notify_bool'])
def test_replay_preflight_rejects_unrecognized_callbacks(tmp_path, bad):
    old, new, oldscan, newscan = _queue(tmp_path)
    called = []
    def original_callback():
        called.append('callback')
    def service(folder, scan, *, stop_requested=None, callback=None, notify=None):
        called.append('service')
    key = bad if bad in ('stop_requested', 'callback') else 'notify'
    value = {'notify_object':object(), 'notify_string':'not a callback', 'notify_bool':True}.get(bad, original_callback)
    call = QueueCall.capture(service, (old, oldscan), {key:value}, root=tmp_path, read_task=lambda p:oldscan)
    with pytest.raises(AssertionError, match='Unsupported'):
        call.check_replay_contract(oldscan)
    with pytest.raises(AssertionError, match='Unsupported'):
        call.run(new, newscan)
    assert called == []


def test_replay_preflight_does_not_authorize_same_task(tmp_path):
    old, new, oldscan, newscan = _queue(tmp_path)
    def service(folder, scan, *, notify):
        raise AssertionError('Must not execute during preflight or same-task replay')
    call = QueueCall.capture(service, (old, oldscan), {'notify':lambda *_:None}, root=tmp_path, read_task=lambda p:oldscan)
    call.check_replay_contract(oldscan)
    with pytest.raises(AssertionError):
        call.run(old, oldscan)
    with pytest.raises(AssertionError):
        call.check_replay_contract(newscan)
