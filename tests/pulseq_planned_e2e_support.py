"""Test-only real planned-task lifecycle; no new MRI execution implementation.

The Localizer queue test is the existing real service harness. Its two direct
service invocations are recorded, not mocked. Only their task-specific paths
and task model are rebound to the new independent drafts. The explicit notify
callback is replaced by a fresh test-local recorder. All queue directories
must be pytest temporary directories, never the running console's data roots.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import os
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(folder):
    folder = Path(folder)
    return {p.relative_to(folder).as_posix(): digest(p)
            for p in folder.rglob('*') if p.is_file()}


def inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path != root and root in path.parents


def _task_paths(value, root, folders):
    """Recognize full paths and the existing queue folder-name convention."""
    if not isinstance(value, (str, os.PathLike)) or not str(value):
        return set()
    path = Path(value)
    matches = set()
    for folder in folders:
        if path.is_absolute():
            if path == folder or folder in path.parents:
                matches.add(folder)
        elif path == Path(folder.name):
            matches.add(folder)
        else:
            candidate = path.absolute()
            if inside(candidate, root) and (candidate == folder or folder in candidate.parents):
                matches.add(folder)
    return matches


class QueueNotifications:
    """Record service notifications for ONE replay without reusing a closure.

    This is a test-only sink for the explicit notify parameter. Notification
    delivery is not the MRI computation or a stop/cancellation predicate.
    Other callable parameters are not granted an implicit compatibility rule.
    """

    def __init__(self):
        self.events = []

    def __call__(self, *args, **kwargs):
        self.events.append((args, dict(kwargs)))


@dataclass
class QueueCall:
    function: object
    signature: object
    arguments: dict
    folder: Path
    scan_id: str
    exam_id: str
    scan_number: int
    root: Path

    @classmethod
    def capture(cls, function, args, kwargs, *, root, read_task):
        signature = inspect.signature(function)
        bound = signature.bind(*args, **kwargs)
        # No hidden variadic arguments: the old tested call must have a clear
        # task binding. Reject unfamiliar signatures rather than guessing.
        assert all(signature.parameters[k].kind not in (inspect.Parameter.VAR_POSITIONAL,
                   inspect.Parameter.VAR_KEYWORD) for k in bound.arguments), 'Unsupported variadic queue invocation'
        root = Path(root).resolve()
        folders = [p.parent for p in root.rglob('scan.json') if inside(p.parent, root)]
        candidates = set().union(*(_task_paths(value, root, folders) for value in bound.arguments.values()))
        if not candidates:
            model_ids = {value.id for value in bound.arguments.values() if hasattr(value, 'pulseq') and hasattr(value, 'id')}
            if len(model_ids) == 1:
                candidates = {folder for folder in folders if getattr(read_task(folder), 'id', None) in model_ids}
        assert len(candidates) == 1, 'Expected one real temporary task folder in the existing queue call'
        folder = candidates.pop()
        scan = read_task(folder)
        assert scan is not None and scan.sequence == 'imported_pulseq'
        return cls(function, signature, dict(bound.arguments), folder, scan.id,
                   scan.exam.id, scan.scan_number, root)

    def arguments_for(self, folder, scan):
        folder = Path(folder).absolute()
        assert inside(folder, self.root) and folder.parent == self.folder.parent
        assert folder.is_dir() and scan.exam.id == self.exam_id and scan.id != self.scan_id
        return self._rebind(folder, scan)

    def check_replay_contract(self, scan):
        """Preflight the captured call before running the real bootstrap service.

        Use its current identity to check all captured argument types/paths.
        Never invoke the service or its notification callback in preflight.
        Public replay still requires a different scan ID and a real target.
        """
        assert scan is not None and scan.id == self.scan_id and scan.exam.id == self.exam_id
        assert scan.scan_number == self.scan_number and self.folder.is_dir()
        self._rebind(self.folder, scan)

    def _rebind(self, folder, scan):
        updated = {}
        for key, value in self.arguments.items():
            if getattr(value, 'id', None) == self.scan_id and hasattr(value, 'pulseq'):
                updated[key] = scan
            elif key == 'notify':
                # Preserve the notification interface, not the bootstrap's
                # function/closure (which may refer to a Localizer-only list,
                # task or monkeypatch that is no longer alive). The real
                # service still calls notify normally for every new task.
                assert value is None or callable(value), 'Unsupported notify argument: expected callable or None'
                updated[key] = None if value is None else QueueNotifications()
            elif isinstance(value, (str, os.PathLike)):
                p = Path(value)
                if p == Path(self.folder.name):
                    new = Path(folder.name)
                elif p.absolute() == self.folder or self.folder in p.absolute().parents:
                    new = folder / p.absolute().relative_to(self.folder)
                elif value == self.scan_id:
                    updated[key] = scan.id
                    continue
                else:
                    # A different path can only be an existing test root.
                    # Do not silently reuse a path to the Localizer elsewhere.
                    assert not p.is_absolute() or inside(p, self.root), f'Unsafe queue argument: {key}'
                    assert not isinstance(value, os.PathLike) or p.is_absolute(), f'Unexpected relative queue path: {key}'
                    updated[key] = value
                    continue
                updated[key] = str(new) if isinstance(value, str) else new
            elif key in ('scan_number', 'scan_no') and value == self.scan_number:
                updated[key] = scan.scan_number
            elif value is None or type(value) in (bool, int, float):
                updated[key] = value
            else:
                raise AssertionError(f'Unsupported queue argument {key}: {type(value).__name__}')
        return inspect.BoundArguments(self.signature, updated)

    def run(self, folder, scan):
        args = self.arguments_for(folder, scan)
        result = self.function(*args.args, **args.kwargs)
        notifications = args.arguments.get('notify')
        if isinstance(notifications, QueueNotifications):
            print(f'Planned E2E {Path(folder).name}: {self.function.__name__} '
                  f'recorded {len(notifications.events)} notifications', flush=True)
        return result


class LocalizerProbe:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.calls = {}

    def invoke(self, stage, function, *args, **kwargs):
        from common import task
        assert stage not in self.calls, 'Expected one existing real service invocation per stage'
        assert function.__module__ == f'services.{stage}.imported', 'Expected the real imported-task service'
        call = QueueCall.capture(function, args, kwargs, root=self.root,
                                 read_task=task.read_task)
        # Catch unsupported argument shapes before an expensive real worker.
        # The bootstrap itself still receives exactly its original arguments.
        call.check_replay_contract(task.read_task(call.folder))
        self.calls[stage] = call
        return function(*args, **kwargs)


def invoke(probe, stage, function, *args, **kwargs):
    # Existing real Localizer test uses exactly its old service call if the
    # optional probe was not requested. No monkeypatch of production services.
    if probe is None:
        return function(*args, **kwargs)
    return probe.invoke(stage, function, *args, **kwargs)


QUEUE_STAGES = ('DATA_QUEUE_ACQ', 'DATA_ACQ', 'DATA_QUEUE_RECON', 'DATA_RECON', 'DATA_COMPLETE')


def checked_queue_layout(paths, probe):
    """The dispatcher queues and service working directories are distinct."""
    missing = set(QUEUE_STAGES) - paths.keys()
    assert not missing, f'Missing temporary lifecycle roots: {sorted(missing)}'
    dirs = {}
    for key in QUEUE_STAGES:
        raw = Path(paths[key])
        path = raw.resolve()
        assert raw.is_absolute() and raw.is_dir() and not raw.is_symlink() and inside(path, probe.root), (
            f'Unsafe temporary lifecycle root {key}: {raw}')
        dirs[key] = path
    assert len(set(dirs.values())) == len(QUEUE_STAGES), 'Aliased lifecycle roots'
    assert not any(a in b.parents for a in dirs.values() for b in dirs.values()), 'Nested lifecycle roots'
    assert set(probe.calls) == {'acq', 'recon'}
    acq, recon = probe.calls['acq'], probe.calls['recon']
    assert acq.folder.parent.resolve() == dirs['DATA_ACQ'], (
        f'Acquisition service entry is {acq.folder.parent}, expected {dirs["DATA_ACQ"]}')
    assert recon.folder.parent.resolve() == dirs['DATA_RECON'], (
        f'Reconstruction service entry is {recon.folder.parent}, expected {dirs["DATA_RECON"]}')
    assert (acq.scan_id, acq.exam_id, acq.scan_number, acq.folder.name) == (
        recon.scan_id, recon.exam_id, recon.scan_number, recon.folder.name), 'Bootstrap task identity changed'
    return dirs


def promote_test_task(folder, pending, active, root):
    """Model the dispatcher's directory promotion in this isolated test only.

    This is not a daemon/dispatcher implementation or a replacement for the
    console's queue API. The existing real Localizer bootstrap exercises its
    own actual moves. The imaging test calls the real services AFTER promotion,
    as the bootstrap did. Do not edit scan.json, markers or snapshot files.
    """
    folder, pending, active = map(Path, (folder, pending, active))
    pending, active = pending.resolve(), active.resolve()
    assert pending != active and all(inside(p, root) and p.is_dir() for p in (pending, active)), (
        'Promotion requires separate real temporary roots')
    assert (folder.is_absolute() and folder.parent.resolve() == pending and folder.is_dir()
            and not folder.is_symlink() and inside(folder, root)
            and (folder/'scan.json').is_file() and not (folder/'scan.json').is_symlink()), 'Invalid queued task'
    target = active/folder.name
    assert not target.exists() and not target.is_symlink(), 'Active task destination already exists'
    assert folder.stat().st_dev == active.stat().st_dev, 'Promotion requires the same filesystem'
    folder.rename(target)
    assert not folder.exists() and target.is_dir()
    return target


def capture_queue_paths(probe):
    """Capture only the test's temporary DATA_* roots, not worker/test doubles."""
    from common import constants, task, queue
    from services.acq import imported as acq
    from services.recon import imported as recon
    assert set(probe.calls) == {'acq', 'recon'}
    paths = {}
    for module in (constants, task, queue, acq, recon):
        obj = getattr(module, 'mri4all_paths', None)
        if obj is None:
            continue
        for key in dir(obj):
            if not key.startswith('DATA_'):
                continue
            value = getattr(obj, key)
            if isinstance(value, (str, os.PathLike)) and (inside(value, probe.root) or Path(value).resolve() == probe.root):
                path = Path(value).resolve()
                if key in paths:
                    assert Path(paths[key]).resolve() == path, 'Inconsistent temporary queue roots'
                paths[key] = value
    dirs = checked_queue_layout(paths, probe)
    complete = dirs['DATA_COMPLETE'] / probe.calls['acq'].folder.name
    assert complete.is_dir() and not complete.is_symlink() and inside(complete, probe.root)
    print(f'Planned E2E service entry roots: acq={dirs["DATA_ACQ"]}, recon={dirs["DATA_RECON"]}', flush=True)
    return paths, complete


def install_queue_paths(paths, monkeypatch, root):
    from common import constants, task, queue
    from services.acq import imported as acq
    from services.recon import imported as recon
    # The Localizer bootstrap's instrumentation is now undone. Reinstall only
    # the isolated filesystem roots on the real path objects.
    seen = set()
    sandbox = Path(root) / 'planned_e2e_isolated_paths'
    sandbox.mkdir(exist_ok=True)
    for module in (constants, task, queue, acq, recon):
        obj = getattr(module, 'mri4all_paths', None)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        for key in dir(obj):
            if not key.startswith('DATA_'):
                continue
            value = getattr(obj, key)
            if not isinstance(value, (str, os.PathLike)) or not str(value):
                continue
            if key in paths:
                destination = paths[key]
            else:
                # Failed acquisition or reconstruction must not move any
                # test task into the real console's failure/archive roots.
                # No production path values are changed outside this process.
                destination = sandbox/key
                destination.mkdir(exist_ok=True)
                destination = str(destination) if isinstance(value, str) else destination
            assert inside(destination, root) or Path(destination).resolve() == Path(root).resolve()
            monkeypatch.setattr(obj, key, destination)
    for key in QUEUE_STAGES:
        assert Path(getattr(constants.mri4all_paths, key)).resolve() == Path(paths[key]).resolve(), (
            'Unable to reinstall temporary root: '+key)


def read_worker_samples(path):
    """Native Koma worker exports chronological t,kx,ky,kz,real,imag rows."""
    path = Path(path)
    with path.open(encoding='utf-8') as stream:
        first = stream.readline().strip().split('\t')
    try:
        [float(v) for v in first]
        skip = 0
    except ValueError:
        names = [s.lower().strip() for s in first]
        assert len(names) == 6 and names[0] in ('t', 'time', 'time_s', 't_s') and all(
            name.startswith(axis) for name, axis in zip(names[1:4], ('kx', 'ky', 'kz'))) and names[4] in (
            're', 'real', 'signal_real') and names[5] in ('im', 'imag', 'imaginary', 'signal_imag'), 'Unknown worker sample header'
        skip = 1
    table = np.loadtxt(path, delimiter='\t', skiprows=skip, ndmin=2)
    assert table.ndim == 2 and table.shape[0] and table.shape[1] == 6
    assert np.isfinite(table).all() and np.all(np.diff(table[:, 0]) > 0), 'Invalid worker sample chronology'
    return table


def worker_observer(monkeypatch, folder, expected_hash, root):
    """Observe the actual worker return and exact input, forwarding unchanged."""
    from services.acq import imported, pulseq_backend
    original = pulseq_backend.run_koma
    signature = inspect.signature(original)
    assert {'source', 'output', 'expected_hash'} <= set(signature.parameters)
    observed = []

    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        source = Path(bound.arguments['source']).resolve()
        output = Path(bound.arguments['output']).resolve()
        assert source == (Path(folder) / 'seq/execution.seq').resolve()
        assert inside(output, root) and bound.arguments['expected_hash'] == expected_hash
        assert digest(source) == expected_hash
        result = original(*args, **kwargs)
        assert result['execution_sha256'] == expected_hash
        paths = list(output.rglob('adc_samples.tsv'))
        assert len(paths) == 1, 'Expected the native worker ADC sample table'
        observed.append(read_worker_samples(paths[0]))
        return result

    # The service may import the function directly, or through its module.
    # Replace only aliases of this exact real function, never its computation.
    for module in (imported, pulseq_backend):
        for name, value in list(vars(module).items()):
            if value is original:
                monkeypatch.setattr(module, name, run)
    return observed


def direct_adjoint(data, trajectory, metadata):
    """Independent positive-exponent DFT on the MRpro physical voxel grid.

    trajectory is dimensionless MRD k (encoded FOV units), not physical k.
    This returns the unnormalized complex adjoint; no translation, conjugation,
    image-axis changes, trajectory snapping, or fitted complex phase.
    """
    data = np.asarray(data, dtype=np.complex128)
    trajectory = np.asarray(trajectory, dtype=float)
    nx, ny, nz = map(int, metadata['recon_matrix'])
    rfov = np.asarray(metadata['recon_fov_m'], dtype=float)
    efov = np.asarray(metadata['encoded_fov_m'], dtype=float)
    assert nz == 1 and nx > 1 and ny > 1
    assert data.ndim == 1 and trajectory.shape == (len(data), 2)
    assert np.isfinite(data).all() and np.isfinite(trajectory).all()
    assert rfov.shape == efov.shape == (3,) and np.all(rfov > 0) and np.all(efov > 0)
    kx, ky = (trajectory / efov[:2]).T
    x = (np.arange(nx) - nx//2) * rfov[0] / nx
    y = (np.arange(ny) - ny//2) * rfov[1] / ny
    return np.exp(2j*np.pi*y[:, None]*ky[None, :]) @ (
        data[:, None]*np.exp(2j*np.pi*kx[:, None]*x[None, :]))


def unit_complex_nrmse(actual, expected):
    """Ignore only positive real normalization; preserve complex phase."""
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape and np.iscomplexobj(a) and np.iscomplexobj(e)
    assert np.isfinite(a).all() and np.isfinite(e).all()
    na, ne = np.linalg.norm(a), np.linalg.norm(e)
    assert np.isfinite(na) and np.isfinite(ne) and na > 0 and ne > 0
    return float(np.linalg.norm(a/na - e/ne))


def _check_header(header, metadata):
    assert len(header.encoding) == 1
    enc = header.encoding[0]
    for name, space in (('encoded', enc.encodedSpace), ('recon', enc.reconSpace)):
        assert [getattr(space.matrixSize, k) for k in 'xyz'] == metadata[name+'_matrix']
        np.testing.assert_allclose([getattr(space.fieldOfView_mm, k) for k in 'xyz'],
            np.asarray(metadata[name+'_fov_m'])*1000, rtol=0, atol=1e-5)


def check_worker_readout(data, trajectory, raw, frame, encoded_fov_m):
    data, trajectory, raw = map(np.asarray, (data, trajectory, raw))
    n = len(raw)
    assert raw.shape == (n, 6) and data.shape == (1, n)
    assert trajectory.shape in ((n, 2), (n, 3))
    assert np.iscomplexobj(data) and np.isfinite(data).all() and np.isfinite(trajectory).all()
    # The worker already implements the ADC receiver. MRD may cast to
    # complex64 but must not conjugate, rephase, scale, or reorder it.
    np.testing.assert_array_equal(data[0], (raw[:, 4]+1j*raw[:, 5]).astype(np.complex64))
    expected = (raw[:, 1:4] @ frame)*encoded_fov_m
    np.testing.assert_allclose(trajectory, expected[:, :trajectory.shape[1]], rtol=0, atol=2e-4)
    if trajectory.shape[1] == 2:
        np.testing.assert_allclose(expected[:, 2], 0, rtol=0, atol=2e-4)


def verify_mrd(path, snapshot, target, worker_samples):
    import ismrmrd
    import ismrmrd.xsd
    metadata = snapshot['validation']['metadata']
    nx, ny, nz = metadata['encoded_matrix']
    assert nz == 1
    frame = np.asarray(target['logical_to_scanner'], dtype=float)
    position = np.asarray(target['center_scanner_m'], dtype=float)*1000
    assert worker_samples.shape == (nx*ny, 6), 'Worker count does not match Cartesian encoding'
    dataset = ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False)
    data, traj, lines = [], [], []
    try:
        _check_header(ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header()), metadata)
        assert dataset.number_of_acquisitions() == ny
        for i in range(ny):
            acq = dataset.read_acquisition(i)
            assert acq.number_of_samples == nx and acq.active_channels == 1
            assert acq.idx.slice == 0
            lines.append(int(acq.idx.kspace_encode_step_1))
            np.testing.assert_allclose(acq.position, position, rtol=0, atol=1e-5)
            for axis, vector in enumerate((acq.read_dir, acq.phase_dir, acq.slice_dir)):
                np.testing.assert_allclose(vector, frame[:, axis], rtol=0, atol=1e-6)
            d = np.asarray(acq.data).copy()
            k = np.asarray(acq.traj).copy()
            raw = worker_samples[i*nx:(i+1)*nx]
            check_worker_readout(d, k, raw, frame, metadata['encoded_fov_m'])
            data.append(d[0]); traj.append(k[:, :2])
    finally:
        dataset.close()
    assert sorted(lines) == list(range(ny)), 'Incomplete or duplicate LIN coverage'
    return np.concatenate(data), np.concatenate(traj)


def verify_reconstruction(folder, snapshot, target, samples):
    mrd = folder / 'rawdata/acquisition.mrd'
    assert mrd.is_file()
    data, trajectory = verify_mrd(mrd, snapshot, target, samples)
    paths = list((folder/'other/mrpro').rglob('image_complex.npy'))
    assert len(paths) == 1, 'Expected one native complex reconstruction result'
    image = np.load(paths[0], allow_pickle=False)
    metadata = snapshot['validation']['metadata']
    nx, ny, _ = metadata['recon_matrix']
    assert image.shape[-2:] == (ny, nx) and image.size == nx*ny
    image = image.reshape(ny, nx)
    expected = direct_adjoint(data, trajectory, metadata)
    error = unit_complex_nrmse(image, expected)
    assert error < 2e-4, f'Complex direct-adjoint NRMSE: {error:g}'
    print(f'Planned MRI: {folder.name}, {len(data)} samples, complex NRMSE={error:.6g}', flush=True)
    return error


def gesture_target(session, rotated):
    """Use b3b's actual physical mouse calculation with real Localizer planes."""
    from services.ui.pulseq_pose_drag import plane_gesture
    initial = session.geometry
    source_frame = initial.rotation_local_to_scanner.copy()
    tilt = np.array([[1.,0.,0.], [0.,.8,-.6], [0.,.6,.8]])
    expected_frame = source_frame @ tilt if rotated else source_frame
    if rotated:
        candidates = [p.geometry for p in session.reference.planes if abs(np.dot(
            np.cross(p.geometry.horizontal_scanner, p.geometry.vertical_scanner), source_frame[:, 0])) > .999999]
        assert len(candidates) == 1
        g = candidates[0]
        sign = float(np.dot(np.cross(g.horizontal_scanner, g.vertical_scanner), source_frame[:, 0]))
        pivot = g.image_xy_to_scanner_m(g.scanner_to_image_xy(initial.center_scanner_m))
        radius = .008
        start = g.scanner_to_image_xy(pivot + radius*g.horizontal_scanner)
        end = g.scanner_to_image_xy(pivot + radius*(.8*g.horizontal_scanner + sign*.6*g.vertical_scanner))
        center, frame = plane_gesture(initial, g, 'rotate', start)(end)
        np.testing.assert_allclose(frame, expected_frame, rtol=0, atol=1e-12)
        session.update_pose(center_m=center, frame=frame)
    expected_center = expected_frame @ np.array([.0053,-.004,.006])
    for plane in session.reference.planes:
        geom, g = session.geometry, plane.geometry
        start = g.scanner_to_image_xy(geom.center_scanner_m)
        end = g.scanner_to_image_xy(expected_center)
        center, frame = plane_gesture(geom, g, 'translate', start)(end)
        session.update_pose(center_m=center, frame=frame)
    np.testing.assert_allclose(session.geometry.center_scanner_m, expected_center, rtol=0, atol=1e-12)
    np.testing.assert_allclose(session.geometry.rotation_local_to_scanner, expected_frame, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(session.geometry.fov_local_m, initial.fov_local_m)
    return deepcopy(session.plan['target'])


def resize_gesture_target(session, rotated):
    """Change physical sizes via the same 2D resize helper used by the dialog."""
    from services.ui.pulseq_pose_drag import plane_resize_gesture
    before=session.geometry
    wanted=np.asarray(before.fov_local_m[:2])*([1.25,1.125] if rotated else [.875,1.25])
    for index in (0,1):
        geom=session.geometry;axis=geom.rotation_local_to_scanner[:,index]
        # Prefer the plane with the largest signed-axis projection.
        def score(plane):
            return np.hypot(axis@plane.horizontal_scanner,axis@plane.vertical_scanner)
        plane=max((p.geometry for p in session.reference.planes),key=score)
        start=plane.scanner_to_image_xy(geom.center_scanner_m+axis*geom.fov_local_m[index]/2)
        end=plane.scanner_to_image_xy(geom.center_scanner_m+axis*wanted[index]/2)
        size=plane_resize_gesture(geom,plane,index,1,start)(end)
        session.update_pose(center_m=geom.center_scanner_m,frame=geom.rotation_local_to_scanner,target_read_phase_m=size)
    assert session.is_sized
    np.testing.assert_allclose(session.geometry.fov_local_m[:2],wanted,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(session.geometry.fov_local_m[2:],before.fov_local_m[2:])
    np.testing.assert_array_equal(session.geometry.center_scanner_m,before.center_scanner_m)
    np.testing.assert_array_equal(session.geometry.rotation_local_to_scanner,before.rotation_local_to_scanner)
    return deepcopy(session.plan['target'])


def width_target(session,rotated):
    # Use the exact numeric width factors already verified by c2a, rather
    # than round a physical RF width to a mouse step. The Qt suite checks
    # actual width-handle drag events separately.
    assert session.can_resize_rf_width
    g=session.geometry; width=session.plan['source']['rf_half_power_width_m']*(.8 if rotated else 1.25)
    session.update_pose(center_m=g.center_scanner_m,frame=g.rotation_local_to_scanner,target_rf_width_m=width)
    assert session.geometry.fov_local_m[2]==width
    return deepcopy(session.plan['target'])


def run_planned_queue(probe, paths, localizer_folder, monkeypatch):
    from common import task, planned_task, pulseq_planning as planning
    from common.constants import mri4all_defs
    from common.types import ExamInformation, PatientInformation, SystemInformation
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot, read_snapshot
    from sequence_backend.planned_snapshot import SOURCE_DIRECTORY
    from services.ui.pulseq_planning import PlanningSession
    from test_fov_position import write_spoiled_template

    import os
    width_resize = os.environ.get('MRI4ALL_REAL_PLANNED_WIDTH')=='1'
    resize = width_resize or os.environ.get('MRI4ALL_REAL_PLANNED_RESIZE')=='1'
    dirs = checked_queue_layout(paths, probe)
    install_queue_paths(paths, monkeypatch, probe.root)
    acq, recon = probe.calls['acq'], probe.calls['recon']
    queue, acq_active, recon_pending, recon_active, completed = (dirs[key] for key in QUEUE_STAGES)
    assert localizer_folder == completed/acq.folder.name and inside(localizer_folder, probe.root)
    transient_roots = (queue, acq_active, recon_pending, recon_active)
    localizer = task.read_task(localizer_folder)
    assert localizer is not None and localizer.id == acq.scan_id
    ref = planning.resolve_reference(completed, acq.exam_id, scan_id=localizer.id)
    binding = planning.reference_binding(ref)
    ref_hashes = hashes(localizer_folder)
    assert all(not any(root.iterdir()) for root in transient_roots)
    lib = SequenceLibrary(probe.root/'planned_e2e_library')
    template = probe.root/'planned_e2e_axial.seq'
    write_spoiled_template(template, 'axial')  # exact existing real compiler fixture
    entry = lib.import_template(template)
    values = {row['hint']: row['default_s'] for row in entry['parameters']}
    values['TE'] = round(values['TE']+.0001, 6)
    values['TR'] = round(values['TR']+.001, 6)
    preset = lib.save_protocol(entry['id'], 'Planned GRE E2E', values)
    seed_dir = probe.root/'planned_e2e_snapshot'
    seed = prepare_snapshot(lib, entry['id'], preset['id'], seed_dir)
    if width_resize:
        from sequence_backend.fov_position import _source_geometry
        from sequence_backend.slice_position import derive_slice_template
        _,axis,offset=_source_geometry(seed_dir/'execution.seq',seed)
        if offset!=0.:
            centred=probe.root/'planned_e2e_centred'
            derive_slice_template(seed_dir/'template.seq',centred,axis,0.)
            entry=lib.import_template(centred/'template.seq')
            preset=lib.save_protocol(entry['id'],'Centred GRE width E2E',values)
            seed_dir=probe.root/'planned_e2e_centred_snapshot'
            seed=prepare_snapshot(lib,entry['id'],preset['id'],seed_dir)
        assert _source_geometry(seed_dir/'execution.seq',seed)[2]==0.
    seed_hashes, lib_hashes = hashes(seed_dir), hashes(lib.root)
    original_completed = set(completed.iterdir())

    for index, rotated in enumerate((False, True), 1):
        scan_id = 'planned-oblique-e2e' if rotated else 'planned-translation-e2e'
        number = localizer.scan_number + index
        exam = ExamInformation(id=acq.exam_id, scan_counter=number)
        name = task.create_task(exam.id, scan_id, number, mri4all_defs.IMPORTED_PULSEQ,
            PatientInformation(), seed['parameters_s'], seed['name'], SystemInformation(), exam,
            pulseq_snapshot=seed_dir)
        assert name
        folder = queue/name
        assert inside(folder, probe.root) and folder.is_dir()
        before = hashes(folder)
        session = PlanningSession.open(folder, exam_id=exam.id, scan_id=scan_id, suggest_limits=resize)
        assert session.plan['reference'] == binding
        gesture_target(session, rotated)
        if resize:
            resize_gesture_target(session,rotated)
        if width_resize:
            width_target(session,rotated)
        session.cancel()
        assert hashes(folder) == before
        session = PlanningSession.open(folder, exam_id=exam.id, scan_id=scan_id, suggest_limits=resize)
        target = gesture_target(session, rotated)
        if resize:
            target = resize_gesture_target(session,rotated)
        if width_resize:
            target=width_target(session,rotated)
        snapshot = session.commit()
        scan = task.read_task(folder)
        assert scan.id == scan_id and scan.scan_number == number and scan.parameters == values
        assert scan.pulseq.status == 'validated_draft' and scan.pulseq.koma_preview is None
        assert not (folder/'PREPARED').exists() and not (folder/'LOCK').exists()
        assert planned_task.require_committed_plan(folder, scan, snapshot)['plan']['reference'] == binding
        assert read_snapshot(folder/'seq') == snapshot
        assert hashes(folder/'seq'/SOURCE_DIRECTORY) == seed_hashes
        assert snapshot['execution_sha256'] != seed['execution_sha256']
        actual = snapshot['validation']['fov_position']
        np.testing.assert_allclose(actual['center_scanner_m'], target['center_scanner_m'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual['logical_to_scanner'], target['logical_to_scanner'], rtol=0, atol=1e-8)
        if resize:
            from sequence_backend import size_planning as sized
            from sequence_backend.planned_snapshot import SIZE_PROFILE
            assert snapshot['validation']['planning']['profile']==SIZE_PROFILE
            spec=sized.plan_dimensions(session.plan)
            sized.verify_final_metadata(session.plan['source'],snapshot['validation']['metadata'],spec)
            assert snapshot['validation']['metadata']['recon_fov_m']!=seed['validation']['metadata']['recon_fov_m']
            if width_resize:
                assert target['target_rf_width_m']==spec.target_rf_width_m
                assert snapshot['validation']['planning']['final_rf_half_power_width_m']!=session.plan['source']['rf_half_power_width_m']
                assert snapshot['validation']['metadata']['recon_fov_m'][2]==seed['validation']['metadata']['recon_fov_m'][2]
        else:
            for key in ('recon_matrix', 'encoded_matrix', 'recon_fov_m', 'encoded_fov_m'):
                assert snapshot['validation']['metadata'][key] == seed['validation']['metadata'][key]
        reopened = PlanningSession.open(folder, exam_id=exam.id, scan_id=scan_id)
        assert reopened.plan == snapshot['validation']['planning']['plan']
        if resize:
            assert reopened.offline_limits == session.offline_limits
        reopened.cancel()
        seq_hashes = hashes(folder/'seq')
        options = planned_task.planned_preview_options(snapshot, threads=1, timeout_s=900)
        assert options.sampling == ('oblique_water' if rotated else 'shared_water')
        task.schedule_koma(folder, options=options)
        scan = task.read_task(folder)
        assert scan.pulseq.koma_preview == options and (folder/'PREPARED').is_file()
        # create_task/schedule_koma belong to DATA_QUEUE_ACQ; the recorded
        # service entry receives DATA_ACQ after dispatcher promotion.
        active_folder = promote_test_task(folder, queue, acq_active, probe.root)
        scan = task.read_task(active_folder)
        assert scan.id == scan_id and scan.pulseq.koma_preview == options
        assert task.read_imported_snapshot(active_folder, scan) == snapshot
        assert hashes(active_folder/'seq') == seq_hashes
        with monkeypatch.context() as observe:
            samples = worker_observer(observe, active_folder, snapshot['execution_sha256'], probe.root)
            acq.run(active_folder, scan)
        assert len(samples) == 1, 'Expected one real Koma worker invocation per planned task'
        recon_folder = recon_pending/name
        assert not folder.exists() and not active_folder.exists() and recon_folder.is_dir()
        scan = task.read_task(recon_folder)
        assert scan.id == scan_id and scan.pulseq.status == 'acquired_pending_recon'
        assert scan.pulseq.acquisition_mode == 'koma_mrpro' and scan.pulseq.koma_preview == options
        assert task.read_imported_snapshot(recon_folder, scan) == snapshot
        assert hashes(recon_folder/'seq') == seq_hashes
        planned_task.require_committed_plan(recon_folder, scan, snapshot)
        mrd_hash = digest(recon_folder/'rawdata/acquisition.mrd')
        recon_work = promote_test_task(recon_folder, recon_pending, recon_active, probe.root)
        scan = task.read_task(recon_work)
        assert scan.id == scan_id and scan.pulseq.status == 'acquired_pending_recon'
        assert task.read_imported_snapshot(recon_work, scan) == snapshot
        assert digest(recon_work/'rawdata/acquisition.mrd') == mrd_hash
        recon.run(recon_work, scan)
        result_folder = completed/name
        assert not recon_folder.exists() and not recon_work.exists() and result_folder.is_dir()
        scan = task.read_task(result_folder)
        assert scan.id == scan_id and scan.scan_number == number
        assert scan.pulseq.status == 'reconstructed' and scan.journal.fail_stage == 'none'
        assert scan.journal.reconstruction_end and scan.results
        assert scan.pulseq.koma_preview == options and scan.pulseq.acquisition_mode == 'koma_mrpro'
        assert task.read_imported_snapshot(result_folder, scan) == snapshot
        planned_task.require_committed_plan(result_folder, scan, snapshot)
        assert hashes(result_folder/'seq') == seq_hashes
        assert len(list((result_folder/'rawdata').rglob('*.mrd'))) == 1
        assert digest(result_folder/'rawdata/acquisition.mrd') == mrd_hash
        verify_reconstruction(result_folder, snapshot, target, samples[0])
        assert hashes(localizer_folder) == ref_hashes
        assert hashes(lib.root) == lib_hashes and hashes(seed_dir) == seed_hashes
        assert all(not any(root.iterdir()) for root in transient_roots)
    assert len(set(completed.iterdir())-original_completed) == 2
