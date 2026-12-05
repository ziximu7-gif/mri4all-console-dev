"""Device-neutral acquired samples for the current full Cartesian 2D profile."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from sequence_backend.snapshot import require
from sequence_backend.trajectory import audit_grid, ORIENTED_PROFILE
from sequence_backend.slice_geometry import orthogonal_encoding_frame

TRAJECTORY_CONVENTION = 'logical_xyz_cycles_per_m_times_encoded_fov_m'
PHASE_CONVENTION = 'adc_demodulated_complex'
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
    require(nx >= 2 and ny >= 2 and nz == 1 and m['recon_matrix'][2] == 1,
            'Only the current single-plane Cartesian writer profile is supported')
    fov = np.asarray(m['encoded_fov_m'], dtype=float)
    require(fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0), 'Invalid encoded FOV')
    signal = np.asarray(a.signal)
    require(signal.ndim == 3 and signal.shape[0] == ny and signal.shape[2] == nx
            and 1 <= signal.shape[1] <= 64 and signal.dtype.kind == 'c'
            and np.all(np.isfinite(signal)) and np.max(np.abs(signal)) > 0,
            'Invalid or empty complex acquisition data')
    k = np.asarray(a.trajectory, dtype=float)
    t = np.asarray(a.sample_times_s, dtype=float)
    dwell = np.asarray(a.dwell_s, dtype=float)
    require(k.shape == (ny, nx, 3) and np.all(np.isfinite(k)), 'Invalid physical trajectory')
    require(t.shape == (ny, nx) and np.all(np.isfinite(t)) and t[0, 0] >= 0
            and np.all(np.diff(t.ravel()) > 0), 'Invalid chronological ADC sample times')
    require(dwell.shape == (ny,) and np.all(np.isfinite(dwell)) and np.all(dwell > 0),
            'Invalid ADC dwell')
    np.testing.assert_allclose(np.diff(t, axis=1), np.broadcast_to(dwell[:, None], (ny, nx-1)),
                               atol=1e-9, rtol=0, err_msg='ADC dwell/sample-time mismatch')
    np.testing.assert_allclose(dwell, dwell[0], atol=1e-12, rtol=0, err_msg='Nonuniform ADC dwell')
    ids = np.asarray(a.adc_event_ids)
    require(ids.shape == (ny,) and ids.dtype.kind in 'iu' and np.all(ids > 0)
            and np.all(ids[1:] > ids[:-1]), 'Missing, duplicate or out-of-order ADC event IDs')
    require('LIN' in a.labels, 'Missing LIN label')
    for name, values in a.labels.items():
        v = np.asarray(values)
        require(v.shape == (ny,) and v.dtype.kind in 'iu', f'Invalid ADC label {name}')
        if name == 'LIN':
            require(sorted(v.tolist()) == list(range(ny)), 'Incomplete or duplicate LIN coverage')
        elif name == 'SLC':
            require(np.all(v == slice_index), 'Unexpected SLC for acquisition group')
        elif name == 'IMA':
            require(np.all((v == 0) | (v == 1)), 'Invalid IMA label')
        else:
            require(np.all(v == 0), f'Unsupported active ADC label {name}')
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

    This is not a measured-trajectory check: Koma compares its physical
    trajectory independently; future devices must qualify their own source.
    """
    require(a.execution_sha256 == events.execution_sha256, 'ADC plan identity mismatch')
    np.testing.assert_array_equal(a.adc_event_ids, events.block_ids)
    np.testing.assert_array_equal(np.full(len(a.adc_event_ids), a.signal.shape[2]), events.counts)
    require(set(a.labels) == set(events.labels), 'ADC label set mismatch')
    for key in events.labels:
        np.testing.assert_array_equal(a.labels[key], events.labels[key], err_msg=f'ADC label mismatch: {key}')
    np.testing.assert_allclose(a.dwell_s, events.dwell_s, atol=1e-9, rtol=0)
    np.testing.assert_allclose(a.sample_times_s.ravel(), events.sample_times_s, atol=1e-9, rtol=0)
