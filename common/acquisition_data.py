"""Device-neutral acquired samples for full Cartesian planes and offline volumes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from sequence_backend.snapshot import require
from sequence_backend.trajectory import audit_grid, ORIENTED_PROFILE
from sequence_backend.slice_geometry import orthogonal_encoding_frame

TRAJECTORY_CONVENTION = 'logical_xyz_cycles_per_m_times_encoded_fov_m'
PHASE_CONVENTION = 'adc_demodulated_complex'
RAW_RECEIVER_PHASE_CONVENTION = 'raw_receiver_iq_unverified'
PHASE_CONVENTIONS = {PHASE_CONVENTION, RAW_RECEIVER_PHASE_CONVENTION}
ACQUISITION_DATA_SCHEMA_VERSION = 1
PROTON_GAMMA_HZ_PER_T = 42.5774688e6
NATIVE_GRE2D_MRD_PROFILE = 'native_gre2d_full_cartesian_mrd_v1'
TRAJECTORY_SOURCES = {'koma_simulated', 'nominal_execution', 'measured', 'analytic_fixture'}


@dataclass(frozen=True)
class AcquisitionSystem:
    vendor: str
    model: str
    field_strength_t: float
    resonance_frequency_hz: int
    geometry_scope: str
    timestamp_scope: str
    signal_source: str


@dataclass(frozen=True)
class AcquisitionData:
    execution_sha256: str
    backend: str
    signal: np.ndarray  # [readout, channel, sample], complex
    trajectory: np.ndarray  # [readout, sample, 3], scanner XYZ cycles/m
    sample_times_s: np.ndarray  # [readout, sample], sequence-relative seconds
    adc_event_ids: np.ndarray  # Pulseq block IDs, chronological and unique
    labels: dict[str, np.ndarray]
    dwell_s: np.ndarray
    logical_to_scanner: np.ndarray  # columns: read, phase, partition
    position_m: np.ndarray  # scanner-frame centre in metres
    phase_convention: str
    trajectory_source: str
    system: AcquisitionSystem
    encoding_kind: str = 'cartesian'
    channel_names: tuple[str, ...] = ()
    adc_frequency_hz: np.ndarray | None = None
    adc_phase_rad: np.ndarray | None = None

    def __post_init__(self):
        names = tuple(self.channel_names)
        signal = np.asarray(self.signal)
        if not names:
            count = signal.shape[1] if signal.ndim == 3 else 0
            names = tuple(f'rx{i}' for i in range(count))
        object.__setattr__(self, 'channel_names', names)
        nread = np.asarray(self.adc_event_ids).size
        if self.adc_frequency_hz is None:
            object.__setattr__(self, 'adc_frequency_hz', np.zeros(nread, dtype=float))
        else:
            object.__setattr__(self, 'adc_frequency_hz', np.asarray(self.adc_frequency_hz, dtype=float))
        if self.adc_phase_rad is None:
            object.__setattr__(self, 'adc_phase_rad', np.zeros(nread, dtype=float))
        else:
            object.__setattr__(self, 'adc_phase_rad', np.asarray(self.adc_phase_rad, dtype=float))


def build_acquisition_data(
    events,
    *,
    backend,
    signal,
    logical_to_scanner,
    position_m,
    phase_convention,
    trajectory_source,
    system,
    encoding_kind='unclassified',
    trajectory=None,
    sample_times_s=None,
    adc_event_ids=None,
    labels=None,
    dwell_s=None,
    channel_names=None,
    adc_frequency_hz=None,
    adc_phase_rad=None,
):
    """Build the shared device-neutral object and align it to one ADC plan.

    Koma supplies its simulated trajectory/timestamps explicitly. MaRCoS uses
    the nominal ADC event table because its current RX0 protocol does not
    return measured trajectory or hardware sample timestamps.
    """
    counts = np.asarray(events.counts, dtype=np.int64)
    require(counts.ndim == 1 and counts.size > 0 and np.all(counts > 0)
            and np.all(counts == counts[0]), 'AcquisitionData requires equal ADC readout lengths')
    nread, nsample = len(counts), int(counts[0])
    data = np.asarray(signal)
    require(data.ndim == 3 and data.shape[0] == nread and data.shape[2] == nsample
            and data.dtype.kind == 'c', 'Invalid complex signal for AcquisitionData')
    if trajectory is None:
        trajectory = np.asarray(events.trajectory_cycles_m, dtype=float).reshape(nread, nsample, 3)
    if sample_times_s is None:
        sample_times_s = np.asarray(events.sample_times_s, dtype=float).reshape(nread, nsample)
    if adc_event_ids is None:
        adc_event_ids = np.asarray(events.block_ids, dtype=np.int64)
    if labels is None:
        labels = events.labels
    if dwell_s is None:
        dwell_s = np.asarray(events.dwell_s, dtype=float)
    if adc_frequency_hz is None:
        adc_frequency_hz = np.asarray(events.frequency_hz, dtype=float)
    if adc_phase_rad is None:
        adc_phase_rad = np.asarray(events.phase_rad, dtype=float)
    frame = np.asarray(logical_to_scanner, dtype=float)
    position = np.asarray(position_m, dtype=float)
    require(frame.shape == (3, 3) and np.all(np.isfinite(frame)),
            'Invalid logical-to-scanner frame')
    require(position.shape == (3,) and np.all(np.isfinite(position)),
            'Invalid scanner position')
    require(isinstance(system, AcquisitionSystem), 'Missing acquisition system information')
    require(isinstance(backend, str) and backend.strip(), 'Missing acquisition backend')
    require(phase_convention in PHASE_CONVENTIONS, 'Unknown acquisition phase convention')
    require(trajectory_source in TRAJECTORY_SOURCES, 'Unknown trajectory source')
    names = tuple(channel_names) if channel_names is not None else ()
    acquisition = AcquisitionData(
        execution_sha256=events.execution_sha256,
        backend=backend,
        signal=data,
        trajectory=np.asarray(trajectory, dtype=float),
        sample_times_s=np.asarray(sample_times_s, dtype=float),
        adc_event_ids=np.asarray(adc_event_ids, dtype=np.int64),
        labels={key: np.asarray(value, dtype=np.int64) for key, value in labels.items()},
        dwell_s=np.asarray(dwell_s, dtype=float),
        logical_to_scanner=frame,
        position_m=position,
        phase_convention=phase_convention,
        trajectory_source=trajectory_source,
        system=system,
        encoding_kind=encoding_kind,
        channel_names=names,
        adc_frequency_hz=np.asarray(adc_frequency_hz, dtype=float),
        adc_phase_rad=np.asarray(adc_phase_rad, dtype=float),
    )
    validate_event_alignment(acquisition, events)
    return acquisition


def nominal_acquisition_geometry(snapshot):
    """Return the best declared logical frame and centre without inventing patient geometry.

    The grid audit can establish an encoding frame, not a patient position. A
    compiled FOV prescription is used only when its execution identity matches.
    """
    validation = snapshot.get('validation', {})
    positioned = validation.get('fov_position')
    if positioned is not None:
        require(isinstance(positioned, dict)
                and positioned.get('execution_sha256') == snapshot.get('execution_sha256')
                and positioned.get('status') in (
                    'passed_oblique_rf_adc_fov_offline', 'passed_orthogonal_rf_adc_fov'),
                'Invalid or stale Pulseq FOV prescription')
        frame = np.asarray(positioned.get('logical_to_scanner'), dtype=float)
        position = np.asarray(positioned.get('center_scanner_m'), dtype=float)
        scope = 'compiled Pulseq FOV prescription; patient position not independently measured'
    else:
        grid = validation.get('grid')
        position = np.zeros(3, dtype=float)
        if isinstance(grid, dict) and grid.get('status') == 'passed_grid_only':
            if grid.get('profile') == ORIENTED_PROFILE:
                frame = orthogonal_encoding_frame(grid)
            else:
                sign_y = grid.get('lin_to_scanner_y_sign')
                matrix = validation.get('metadata', {}).get('encoded_matrix')
                nz = int(matrix[2]) if isinstance(matrix, (tuple, list)) and len(matrix) == 3 else 1
                sign_z = (sign_y if nz == 1
                          else grid.get('par_to_scanner_z_sign', sign_y))
                require(sign_y in (-1, 1) and sign_z in (-1, 1),
                        'Invalid aligned Pulseq grid orientation')
                frame = np.diag([1.0, float(sign_y), float(sign_z)])
            scope = 'Pulseq ADC grid frame; no measured patient position'
        else:
            frame = np.eye(3)
            scope = 'identity coordinate placeholder; no validated scanner geometry supplied'
    require(frame.shape == (3, 3) and np.all(np.isfinite(frame))
            and position.shape == (3,) and np.all(np.isfinite(position)),
            'Invalid Pulseq acquisition geometry')
    return frame, position, scope


def classify_snapshot_encoding(snapshot, events):
    """Classify only an independently grid-audited Cartesian execution."""
    validation = snapshot.get('validation', {})
    grid = validation.get('grid')
    if (isinstance(grid, dict) and grid.get('status') == 'passed_grid_only'
            and 'LIN' in events.labels):
        return 'cartesian'
    trajectory = np.asarray(events.trajectory_cycles_m, dtype=float)
    has_spatial = any(name in events.labels and np.any(np.asarray(events.labels[name]) != 0)
                      for name in ('LIN', 'PAR', 'SLC', 'SEG'))
    if not has_spatial and trajectory.size and float(np.max(np.abs(trajectory))) <= 1e-4:
        return 'non_imaging'
    return 'unclassified'


def _acquisition_metadata(acquisition):
    return dict(
        schema_version=ACQUISITION_DATA_SCHEMA_VERSION,
        execution_sha256=acquisition.execution_sha256,
        backend=acquisition.backend,
        encoding_kind=acquisition.encoding_kind,
        logical_shape=list(np.asarray(acquisition.signal).shape),
        logical_axes=['readout', 'channel', 'sample'],
        channel_names=list(acquisition.channel_names),
        phase_convention=acquisition.phase_convention,
        trajectory_source=acquisition.trajectory_source,
        trajectory_units='cycles/m, scanner XYZ',
        sample_time_units='seconds, sequence-relative ADC sample centres',
        dwell_units='seconds',
        position_units='metres, scanner XYZ',
        label_names=sorted(acquisition.labels),
        adc_frequency_units='Hz',
        adc_phase_units='radians',
        system=asdict(acquisition.system),
    )


def save_acquisition_data_npz(path, acquisition):
    """Atomically serialize the shared AcquisitionData contract without pickle.

    The legacy raw.npy file remains a separate MRI4ALL compatibility artifact.
    This NPZ is the complete, backend-neutral representation used by new code.
    """
    require(isinstance(acquisition, AcquisitionData), 'Expected AcquisitionData')
    path = Path(path)
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink(),
            'AcquisitionData output must be new in an existing regular directory')
    metadata = _acquisition_metadata(acquisition)
    arrays = dict(
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
        signal=np.asarray(acquisition.signal),
        trajectory=np.asarray(acquisition.trajectory, dtype=np.float64),
        sample_times_s=np.asarray(acquisition.sample_times_s, dtype=np.float64),
        adc_event_ids=np.asarray(acquisition.adc_event_ids, dtype=np.int64),
        dwell_s=np.asarray(acquisition.dwell_s, dtype=np.float64),
        adc_frequency_hz=np.asarray(acquisition.adc_frequency_hz, dtype=np.float64),
        adc_phase_rad=np.asarray(acquisition.adc_phase_rad, dtype=np.float64),
        logical_to_scanner=np.asarray(acquisition.logical_to_scanner, dtype=np.float64),
        position_m=np.asarray(acquisition.position_m, dtype=np.float64),
    )
    for name, values in acquisition.labels.items():
        require(isinstance(name, str) and name and name.replace('_', '').isalnum(),
                'Invalid Pulseq label name for AcquisitionData serialization')
        arrays['label_' + name] = np.asarray(values, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix='.acquisition-data-', dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        with candidate.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        candidate.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return dict(path=path.name, sha256=digest, schema_version=ACQUISITION_DATA_SCHEMA_VERSION,
                logical_shape=metadata['logical_shape'], logical_axes=metadata['logical_axes'],
                channel_names=metadata['channel_names'],
        phase_convention=metadata['phase_convention'],
                trajectory_source=metadata['trajectory_source'])


def load_acquisition_data_npz(path):
    """Load the shared NPZ representation with pickle disabled."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe AcquisitionData NPZ')
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json'].item()))
        require(metadata.get('schema_version') == ACQUISITION_DATA_SCHEMA_VERSION,
                'Unsupported AcquisitionData schema version')
        labels = {name[6:]: archive[name].copy()
                  for name in archive.files if name.startswith('label_')}
        require(sorted(labels) == sorted(metadata.get('label_names', [])),
                'AcquisitionData label manifest mismatch')
        system = AcquisitionSystem(**metadata['system'])
        acquisition = AcquisitionData(
            execution_sha256=metadata['execution_sha256'],
            backend=metadata['backend'],
            signal=archive['signal'].copy(),
            trajectory=archive['trajectory'].copy(),
            sample_times_s=archive['sample_times_s'].copy(),
            adc_event_ids=archive['adc_event_ids'].copy(),
            labels=labels,
            dwell_s=archive['dwell_s'].copy(),
            adc_frequency_hz=archive['adc_frequency_hz'].copy(),
            adc_phase_rad=archive['adc_phase_rad'].copy(),
            logical_to_scanner=archive['logical_to_scanner'].copy(),
            position_m=archive['position_m'].copy(),
            phase_convention=metadata['phase_convention'],
            trajectory_source=metadata['trajectory_source'],
            system=system,
            encoding_kind=metadata['encoding_kind'],
            channel_names=tuple(metadata['channel_names']),
        )
    require(list(acquisition.signal.shape) == metadata['logical_shape']
            and metadata['logical_axes'] == ['readout', 'channel', 'sample']
            and len(acquisition.channel_names) == acquisition.signal.shape[1]
            and np.asarray(acquisition.adc_frequency_hz).shape == (acquisition.signal.shape[0],)
            and np.asarray(acquisition.adc_phase_rad).shape == (acquisition.signal.shape[0],),
            'AcquisitionData signal/channel/offset manifest mismatch')
    return acquisition


def audit_acquisition_grid(k_scanner, metadata, directions, labels, grid=None, *, prescribed_frame=None):
    """Validate every physical sample without changing its stored coordinates."""
    nx, ny, nz = map(int, metadata['encoded_matrix'])
    require(nz == 1, 'Only one Cartesian plane is supported')
    k = np.asarray(k_scanner, dtype=float).reshape(-1, 3)
    r = np.asarray(directions, dtype=float)
    oriented = prescribed_frame is not None or (grid is not None and grid.get('profile') == ORIENTED_PROFILE)
    if prescribed_frame is not None:
        from sequence_backend.slice_geometry import check_declared_encoding_frame
        require(grid is not None, 'Compiled frame needs a verified physical grid')
        np.testing.assert_array_equal(r, check_declared_encoding_frame(grid,prescribed_frame))
    elif oriented:
        np.testing.assert_array_equal(r, orthogonal_encoding_frame(grid))
    checked = k @ r if oriented else k
    audit = audit_grid(checked.T, [nx]*ny, labels,
                       metadata['encoded_matrix'], metadata['encoded_fov_m'])
    require(audit['status'] == 'passed_grid_only' and audit['positive_x_readouts'] == ny
            and audit['lin_to_scanner_y_sign'] in (-1, 1)
            and audit['rev_disagreements_if_logical_read_is_positive_x'] == 0,
            'Unsupported physical ADC grid')
    if oriented:
        require(audit['lin_to_scanner_y_sign'] == 1, 'Oriented logical phase direction disagrees with LIN')
    else:
        sign = float(audit['lin_to_scanner_y_sign'])
        np.testing.assert_array_equal(r, np.diag([1., sign, sign]))
    return audit


def volume_grid_context(snapshot):
    """Require the explicit native 3D offline profile, not a 2D/queue record.

    The native file audit supplies the nominal frame and readout order; the
    acquired trajectory must be audited independently. This record never
    authorizes hardware or queue execution.
    """
    from sequence_backend.trajectory import VOLUME_GRID_PROFILE, VOLUME_GRID_ATOL
    v = snapshot['validation']
    m = v['metadata']
    g = v.get('volume_grid')
    require(v.get('status') == 'offline_volume_grid_only' and isinstance(g, dict)
            and not any(key in v for key in ('localizer_audit', 'fov_position', 'planning', 'grid')),
            'Expected an explicit offline single-volume grid context')
    sha = snapshot['execution_sha256']
    require(isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha) is not None
            and g.get('schema_version') == 1 and g.get('profile') == VOLUME_GRID_PROFILE
            and g.get('status') == 'passed_volume_grid_only'
            and g.get('acquisition') == 'not_authorized' and g.get('hardware') == 'not_checked'
            and g.get('source_sha256') == sha, 'Volume grid provenance mismatch')
    matrix = m['encoded_matrix']
    require(isinstance(matrix, (tuple,list)) and len(matrix) == 3
            and all(type(n) is int and 2 <= n <= 65535 for n in matrix), 'Invalid volume matrix')
    nx, ny, nz = matrix
    require(list(matrix) == list(m['recon_matrix']) == g.get('encoded_matrix') == g.get('recon_matrix')
            and [m[key] for key in ('center_sample','center_line','center_partition')]
                == [nx//2,ny//2,nz//2] == g.get('kspace_center_indices')
            and g.get('readout_count') == ny*nz and g.get('samples') == nx*ny*nz
            and m.get('trajectory_type') == 'cartesian'
            and m.get('readout_oversampling_factor') == 1., 'Volume encoding dimensions mismatch')
    fov = np.asarray(m['encoded_fov_m'])
    require(fov.shape == (3,) and fov.dtype.kind in 'iuf' and np.all(np.isfinite(fov)) and np.all(fov > 0)
            and np.array_equal(fov, m['recon_fov_m']) and np.array_equal(fov, g.get('encoded_fov_m'))
            and np.array_equal(fov, g.get('recon_fov_m')), 'Volume FOV mismatch')
    from sequence_backend.trajectory import NATIVE_GRE3D_LABEL_PROFILE
    center_convention = g.get('readout_center_convention', 'integer_center')
    label_profile = g.get('label_profile')
    require(center_convention in ('integer_center', 'symmetric_center')
            and (label_profile is None or label_profile == NATIVE_GRE3D_LABEL_PROFILE)
            and (label_profile is None or center_convention == 'symmetric_center'),
            'Invalid Native volume centre/label convention')
    require(all(isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) and x > 0
                for x in (m['te_s'], m['tr_s'], g.get('dwell_s'))) and m['te_s'] <= m['tr_s'],
            'Invalid volume timing')
    frame = np.asarray(g.get('logical_to_scanner'))
    require(frame.shape == (3,3) and frame.dtype.kind in 'iuf'
            and np.all(np.isin(frame,[-1,0,1])) and np.array_equal(frame.T @ frame,np.eye(3))
            and np.linalg.det(frame) == 1., 'Expected signed native volume frame')
    order = np.asarray(g.get('readout_order'))
    ids = np.asarray(g.get('adc_block_ids'))
    errors = np.asarray(g.get('max_error_normalized'))
    require(order.shape == ids.shape == (ny*nz,) and order.dtype.kind in 'iu' and ids.dtype.kind in 'iu'
            and np.array_equal(np.sort(order),np.arange(ny*nz))
            and np.all(ids > 0) and np.all(ids[1:] > ids[:-1])
            and errors.shape == (3,) and errors.dtype.kind in 'iuf' and np.all(np.isfinite(errors))
            and np.all((errors >= 0) & (errors <= VOLUME_GRID_ATOL)), 'Invalid volume grid audit record')
    return g


def audit_volume_acquisition_grid(k_scanner, metadata, directions, labels, grid, *, sample_times_s, dwell_s):
    """Compare actual samples with the native volume grid, without snapping."""
    from sequence_backend.trajectory import audit_cartesian_volume_grid
    nx, ny, nz = metadata['encoded_matrix']
    k = np.asarray(k_scanner)
    require(k.shape == (ny*nz,nx,3) or k.shape == (ny*nz*nx,3), 'Invalid volume trajectory shape')
    np.testing.assert_array_equal(directions, grid['logical_to_scanner'])
    audit = audit_cartesian_volume_grid(counts=np.full(ny*nz,nx,dtype=int), labels=labels,
        k_scanner=k.reshape(-1,3), sample_times_s=np.asarray(sample_times_s).reshape(-1),
        encoded_matrix=metadata['encoded_matrix'], encoded_fov_m=metadata['encoded_fov_m'], dwell_s=dwell_s,
        readout_center_convention=grid.get('readout_center_convention', 'integer_center'),
        label_profile=grid.get('label_profile'))
    np.testing.assert_array_equal(audit['logical_to_scanner'], grid['logical_to_scanner'])
    np.testing.assert_array_equal(audit['readout_order'], grid['readout_order'])
    return audit


def validate_acquisition(a, snapshot, *, slice_index=0):
    """Reject invalid data; never normalize, reorder, conjugate or snap it."""
    require(type(slice_index) is int and 0 <= slice_index <= 65535, 'Invalid slice index')
    require(isinstance(a, AcquisitionData), 'Expected AcquisitionData')
    require(isinstance(a.execution_sha256, str)
            and re.fullmatch(r'[0-9a-f]{64}', a.execution_sha256) is not None
            and a.execution_sha256 == snapshot['execution_sha256'], 'Execution identity mismatch')
    require(isinstance(a.backend, str) and a.backend.strip(), 'Missing acquisition backend')
    require(a.phase_convention == PHASE_CONVENTION, 'Unknown or uncompensated ADC phase convention')
    require(a.trajectory_source in TRAJECTORY_SOURCES, 'Unknown trajectory source')
    m = snapshot['validation']['metadata']
    nx, ny, nz = map(int, m['encoded_matrix'])
    volume = nz > 1
    grid = volume_grid_context(snapshot) if volume else None
    if volume:
        require(slice_index == 0, 'Volume acquisition must have SLC=0')
    else:
        require(nx >= 2 and ny >= 2 and nz == 1 and m['recon_matrix'][2] == 1,
                'Only the current single-plane Cartesian writer profile is supported')
        require('volume_grid' not in snapshot['validation'], 'Unexpected volume grid on a plane')
    native_gre2d = snapshot['validation'].get('native_mrd_profile') == NATIVE_GRE2D_MRD_PROFILE
    if native_gre2d:
        require(slice_index == 0 and not volume and (nx, ny, nz) == (256, 128, 1)
                and list(m['recon_matrix']) == [128, 128, 1]
                and m.get('readout_oversampling_factor') == 2.
                and a.backend == 'koma' and a.trajectory_source == 'koma_simulated',
                'Native GRE 2D MRD profile mismatch')
        require({'SEG', 'IMA', 'SLC', 'LIN'} <= set(a.labels),
                'Missing Native GRE 2D labels')
        require([m['center_sample'], m['center_line'], m['center_partition']] == [128,64,0],
                'Native GRE 2D center indices mismatch')
        np.testing.assert_allclose(m['encoded_fov_m'],
                                   np.asarray(m['recon_fov_m'], dtype=float)*[2.,1.,1.],
                                   atol=1e-12, rtol=0, err_msg='Native encoded/recon FOV mismatch')
    nread = ny*nz
    fov = np.asarray(m['encoded_fov_m'], dtype=float)
    require(fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0), 'Invalid encoded FOV')
    signal = np.asarray(a.signal)
    require(signal.ndim == 3 and signal.shape[0] == nread and signal.shape[2] == nx
            and 1 <= signal.shape[1] <= 64 and signal.dtype.kind == 'c'
            and np.all(np.isfinite(signal)) and np.max(np.abs(signal)) > 0,
            'Invalid or empty complex acquisition data')
    k = np.asarray(a.trajectory, dtype=float)
    t = np.asarray(a.sample_times_s, dtype=float)
    dwell = np.asarray(a.dwell_s, dtype=float)
    require(k.shape == (nread, nx, 3) and np.all(np.isfinite(k)), 'Invalid physical trajectory')
    require(t.shape == (nread, nx) and np.all(np.isfinite(t)) and t[0, 0] >= 0
            and np.all(np.diff(t.ravel()) > 0), 'Invalid chronological ADC sample times')
    require(dwell.shape == (nread,) and np.all(np.isfinite(dwell)) and np.all(dwell > 0),
            'Invalid ADC dwell')
    np.testing.assert_allclose(np.diff(t, axis=1), np.broadcast_to(dwell[:, None], (nread, nx-1)),
                               atol=1e-9, rtol=0, err_msg='ADC dwell/sample-time mismatch')
    np.testing.assert_allclose(dwell, dwell[0], atol=1e-12, rtol=0, err_msg='Nonuniform ADC dwell')
    ids = np.asarray(a.adc_event_ids)
    require(ids.shape == (nread,) and ids.dtype.kind in 'iu' and np.all(ids > 0)
            and np.all(ids[1:] > ids[:-1]), 'Missing, duplicate or out-of-order ADC event IDs')
    if volume:
        np.testing.assert_array_equal(ids, grid['adc_block_ids'])
        np.testing.assert_allclose(dwell, grid['dwell_s'], atol=1e-12, rtol=0)
        require('PAR' in a.labels, 'Missing PAR label for volume')
    require('LIN' in a.labels, 'Missing LIN label')
    for name, values in a.labels.items():
        v = np.asarray(values)
        require(v.shape == (nread,) and v.dtype.kind in 'iu', f'Invalid ADC label {name}')
        if volume and name in ('LIN','PAR'):
            # Pair coverage, range and physical coordinates are checked below.
            pass
        elif name == 'LIN':
            require(sorted(v.tolist()) == list(range(ny)), 'Incomplete or duplicate LIN coverage')
        elif name == 'SLC':
            require(np.all(v == slice_index), 'Unexpected SLC for acquisition group')
        elif name == 'IMA' and not volume:
            require(np.all((v == 0) | (v == 1)), 'Invalid IMA label')
        elif native_gre2d and name == 'SEG':
            require(np.all((v == 0) | (v == 1)), 'Invalid Native SEG label')
        else:
            require(np.all(v == 0), f'Unsupported active ADC label {name}')
    if native_gre2d:
        require(np.array_equal(np.asarray(a.labels['SEG']), 1 - np.asarray(a.labels['IMA'])),
                'Native GRE 2D SEG/IMA relationship changed')
    r = np.asarray(a.logical_to_scanner, dtype=float)
    require(r.shape == (3, 3) and np.all(np.isfinite(r)), 'Invalid logical frame')
    positioned = snapshot['validation'].get('fov_position') or {}
    prescribed_frame = None
    if positioned.get('status') == 'passed_oblique_rf_adc_fov_offline':
        from sequence_backend.fov_position import compiled_oblique_prescription
        prescribed_frame, _, _ = compiled_oblique_prescription(snapshot)
        np.testing.assert_array_equal(r,prescribed_frame)
        np.testing.assert_array_equal(a.position_m,positioned['center_scanner_m'])
    # The verified declared frame is serialized at nine significant digits;
    # keep its actual values, without projecting/snapping it to another frame.
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-8 if prescribed_frame is not None else 1e-12, rtol=0)
    require(np.linalg.det(r) > 0, 'Expected right-handed logical frame')
    position = np.asarray(a.position_m, dtype=float)
    require(position.shape == (3,) and np.all(np.isfinite(position)), 'Invalid acquisition position')
    if volume:
        np.testing.assert_array_equal(position, np.zeros(3))
        audit = audit_volume_acquisition_grid(k, m, r, a.labels, grid,
                                               sample_times_s=t, dwell_s=dwell[0])
    else:
        audit = audit_acquisition_grid(k, m, r, a.labels, snapshot['validation'].get('grid'),
                                       prescribed_frame=prescribed_frame)
    require(isinstance(a.system, AcquisitionSystem), 'Missing acquisition system information')
    for value in (a.system.vendor, a.system.model, a.system.geometry_scope,
                  a.system.timestamp_scope, a.system.signal_source):
        require(isinstance(value, str) and value.strip(), 'Missing acquisition provenance')
    require(np.isfinite(a.system.field_strength_t) and a.system.field_strength_t > 0
            and type(a.system.resonance_frequency_hz) is int and a.system.resonance_frequency_hz > 0,
            'Invalid acquisition system field/frequency')
    return audit


def validate_event_alignment(a, events):
    """Match acquired readouts to the exact execution, not just their count.

    This data-contract check also accepts non-imaging Legacy acquisitions. It
    does not infer a Cartesian grid or authorize ISMRMRD reconstruction.
    """
    require(isinstance(a, AcquisitionData), 'Expected AcquisitionData')
    require(a.execution_sha256 == events.execution_sha256, 'ADC plan identity mismatch')
    require(a.encoding_kind in {'cartesian', 'non_imaging', 'unclassified'},
            'Unknown acquisition encoding kind')
    signal = np.asarray(a.signal)
    require(len(a.channel_names) == (signal.shape[1] if signal.ndim == 3 else 0)
            and len(set(a.channel_names)) == len(a.channel_names)
            and all(isinstance(name, str) and name.strip() for name in a.channel_names),
            'Invalid acquisition channel names')
    nread = len(events.block_ids)
    counts = np.asarray(events.counts)
    require(signal.ndim == 3 and signal.shape[0] == nread
            and signal.shape[1] >= 1 and signal.shape[1] <= 64
            and counts.shape == (nread,) and np.all(counts > 0)
            and np.all(counts == signal.shape[2]) and signal.dtype.kind == 'c'
            and np.all(np.isfinite(signal)), 'Invalid acquired signal layout')
    trajectory = np.asarray(a.trajectory, dtype=float)
    times = np.asarray(a.sample_times_s, dtype=float)
    dwell = np.asarray(a.dwell_s, dtype=float)
    frequency = np.asarray(a.adc_frequency_hz, dtype=float)
    phase = np.asarray(a.adc_phase_rad, dtype=float)
    require(trajectory.shape == (nread, signal.shape[2], 3)
            and np.all(np.isfinite(trajectory)), 'Invalid acquired trajectory shape')
    require(times.shape == (nread, signal.shape[2]) and np.all(np.isfinite(times))
            and np.all(np.diff(times.ravel()) > 0), 'Invalid acquired sample times')
    require(dwell.shape == (nread,) and np.all(np.isfinite(dwell)) and np.all(dwell > 0),
            'Invalid acquired dwell values')
    ids = np.asarray(a.adc_event_ids)
    require(ids.shape == (nread,) and ids.dtype.kind in 'iu'
            and np.all(ids > 0) and np.all(ids[1:] > ids[:-1]),
            'Invalid acquired ADC event IDs')
    np.testing.assert_array_equal(ids, events.block_ids)
    require(set(a.labels) == set(events.labels), 'ADC label set mismatch')
    for key in events.labels:
        values = np.asarray(a.labels[key])
        require(values.shape == (nread,) and values.dtype.kind in 'iu',
                f'Invalid acquired ADC label: {key}')
        np.testing.assert_array_equal(values, events.labels[key], err_msg=f'ADC label mismatch: {key}')
    np.testing.assert_allclose(dwell, events.dwell_s, atol=1e-9, rtol=0)
    require(frequency.shape == phase.shape == (nread,)
            and np.all(np.isfinite(frequency)) and np.all(np.isfinite(phase)),
            'Invalid ADC frequency/phase offsets')
    np.testing.assert_allclose(frequency, events.frequency_hz, atol=1e-9, rtol=0)
    np.testing.assert_allclose(phase, events.phase_rad, atol=1e-12, rtol=0)
    np.testing.assert_allclose(times.ravel(), events.sample_times_s, atol=1e-9, rtol=0)
    np.testing.assert_allclose(trajectory.reshape(-1, 3), events.trajectory_cycles_m,
                               atol=1e-4, rtol=0, err_msg='ADC trajectory/event mismatch')
