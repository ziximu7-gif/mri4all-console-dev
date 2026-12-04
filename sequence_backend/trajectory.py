"""Offline aligned Cartesian grid audit; never grants scan admission.

The library calculates the trajectory. This module checks it against an
explicit encoded matrix/FOV in logical read/phase/partition order, initially
assuming the corresponding scanner axes are X/Y/Z (signs are reported). No
rotation, coordinate rounding, phase correction or geometry inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from .registry import (ImportRejected, RASTERS, inspect_bytes, jsonable,
                       official_pypulseq, preflight, read_bytes)

PROFILE = 'aligned_full_cartesian_grid_v1'
# Experimental software comparison threshold, in units of one k-space cell.
GRID_TOLERANCE_CELLS = 1e-3


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def integer_vector(values, length, name):
    a = np.asarray(values)
    require(a.shape == (length,) and a.dtype.kind in 'iuf',
            f'{name}: expected {length} numeric values')
    require(np.all(np.isfinite(a)) and np.all(a == np.floor(a))
            and np.all(a >= 0) and np.all(a <= 65535),
            f'{name}: invalid nonnegative integer values')
    return a.astype(np.int64)


def audit_grid(k_adc, counts, labels, encoded_matrix, encoded_fov_m):
    """Check every ADC sample. k_adc has shape (3, total ADC samples).

    Forward/reverse physical readouts are compared in ascending coordinate
    order only for the test; no data or trajectory is changed. Both integer
    zero-centered and symmetric half-cell grids are accepted, but all lines
    must use the same grid. LIN/PAR signs are measured, not silently changed.
    """
    nx, ny, nz = map(int, integer_vector(encoded_matrix, 3, 'EncodedMatrix'))
    fov = np.asarray(encoded_fov_m, dtype=float)
    require(nx >= 2 and ny >= 1 and nz >= 1, 'Invalid encoded matrix for this profile')
    require(fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0),
            'Invalid encoded FOV')
    n = len(counts)
    require(n == ny * nz, f'Expected {ny*nz} readouts, found {n}')
    require(np.all(integer_vector(counts, n, 'ADC counts') == nx),
            'ADC sample count differs from encoded readout size')
    k = np.asarray(k_adc, dtype=float)
    require(k.shape == (3, n*nx) and np.all(np.isfinite(k)),
            'Invalid or nonfinite ADC trajectory')

    def label(name, size, optional=False):
        if name not in labels:
            require(size == 1 or optional, f'Missing {name} label')
            return np.zeros(n, dtype=np.int64)
        values = integer_vector(labels[name], n, name)
        require(np.all(values < size), f'{name} outside declared range')
        return values

    lin, par = label('LIN', ny), label('PAR', nz)
    require(len(set(zip(lin.tolist(), par.tolist()))) == n,
            'Duplicate LIN/PAR pair or incomplete grid coverage')
    rev = label('REV', 2, optional=True)
    # Coordinates in units of the declared encoded-grid spacing; no snapping.
    cells = k.reshape(3, n, nx) * fov[:, None, None]
    require(np.all(np.isfinite(cells)), 'Nonfinite scaled trajectory')
    read = cells[0]
    steps = np.diff(read, axis=1)
    forward, backward = np.all(steps > 0, axis=1), np.all(steps < 0, axis=1)
    require(np.all(forward | backward), 'Readout is not strictly monotonic on X')
    ascending = np.where(forward[:, None], read, read[:, ::-1])
    conventions = [('integer_center', nx // 2),
                   ('symmetric_center', (nx - 1) / 2)]
    errors = []
    for name, center in conventions:
        expected = np.arange(nx) - center
        error = float(np.max(np.abs(ascending - expected)))
        errors.append((error, name, float(center)))
    err_x, convention, zero_index = min(errors, key=lambda x: x[0])

    def phase(axis, indices, size):
        target = indices - size // 2
        positive = float(np.max(np.abs(cells[axis] - target[:, None])))
        negative = float(np.max(np.abs(cells[axis] + target[:, None])))
        if size == 1:
            return positive, None
        return (positive, 1) if positive <= negative else (negative, -1)

    err_y, sign_y = phase(1, lin, ny)
    err_z, sign_z = phase(2, par, nz)
    error_cells = np.array([err_x, err_y, err_z])
    failures = [axis + ' grid residual exceeds tolerance'
                for axis, err in zip('XYZ', error_cells)
                if err > GRID_TOLERANCE_CELLS]
    return {
        'profile': PROFILE,
        'status': 'blocked' if failures else 'passed_grid_only',
        'errors': failures,
        'encoded_matrix': [nx, ny, nz],
        'encoded_fov_m': fov.tolist(),
        'readouts': n,
        'adc_samples': n*nx,
        'unique_lin_par_pairs': n,
        'nominal_spacing_cycles_m': (1/fov).tolist(),
        'max_grid_error_cells_xyz': error_cells.tolist(),
        'max_grid_error_cycles_m_xyz': (error_cells/fov).tolist(),
        'tolerance_cells': GRID_TOLERANCE_CELLS,
        'readout_center_convention': convention,
        'zero_crossing_index_ascending_nominal': zero_index,
        'observed_readout_steps_cycles_m': [float(np.min(np.abs(steps))/fov[0]),
                                           float(np.max(np.abs(steps))/fov[0])],
        'positive_x_readouts': int(np.count_nonzero(forward)),
        'negative_x_readouts': int(np.count_nonzero(backward)),
        'lin_to_scanner_y_sign': sign_y,
        'par_to_scanner_z_sign': sign_z,
        'rev_values': np.unique(rev).tolist(),
        'rev_disagreements_if_logical_read_is_positive_x': int(np.count_nonzero(rev != backward)),
        'rev_scope': 'Diagnostic only: logical read direction and REV semantics require a verified mapping.',
        'limitations': ['Aligned scanner XYZ hypothesis; no patient geometry or signed orientation approval.',
                        'Only sample locations tested; label semantics, TE/TR, RF phase, reconstruction and hardware require separate checks.',
                        'Coordinates are not rounded, corrected, or reordered for execution.'],
    }


def audit_file(source, *, reference_matrix=None, reference_fov=None):
    data = read_bytes(source)
    version, rasters = preflight(data)
    require(version == (1, 5, 0), 'Initial trajectory audit requires Pulseq 1.5.0 with explicit RF use')
    info = inspect_bytes(data)
    require(info['format_timing_ok'], 'File timing check failed')
    require(info['rf_uses_as_read'] == ['excitation'], 'Initial audit requires explicit excitation RF events only')
    require(not (set(info['definitions_as_parsed']) & {'RequiredExtensions', 'CustomLabels'}),
            'Required extensions or custom labels not enabled')
    static = info['reconstruction_metadata']
    reference = reference_matrix is not None or reference_fov is not None
    if reference:
        require(reference_matrix is not None and reference_fov is not None,
                'Reference matrix and FOV must be supplied together')
        matrix, fov = reference_matrix, reference_fov
        geometry_source = 'test_reference_only_not_file_metadata'
    else:
        require(static['status'] == 'passed_static_profile',
                'Static metadata blocked; no physical admission without a declared geometry')
        matrix = static['normalized']['encoded_matrix']
        fov = static['normalized']['encoded_fov_m']
        geometry_source = 'declared_normalized_metadata'
    pp = official_pypulseq()
    opts = pp.Opts(**{RASTERS[k]: v for k,v in rasters.items()},
                   rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    with tempfile.TemporaryDirectory(prefix='mri4all-grid-audit-') as tmp:
        p = Path(tmp)/'snapshot.seq'
        p.write_bytes(data)
        seq = pp.Sequence(opts, use_block_cache=False)
        seq.read(str(p), detect_rf_use=False, remove_duplicates=False)
        counts = []
        for i in seq.block_events:
            b = seq.get_block(i)
            if b.rf is not None:
                require(b.rf.freq_ppm == b.rf.phase_ppm == 0,
                        'RF ppm offsets not enabled in the initial audit')
            if b.adc is not None:
                require(b.adc.freq_ppm == b.adc.phase_ppm == 0,
                        'ADC ppm offsets not enabled in the initial audit')
                require(b.adc.phase_modulation is None or np.size(b.adc.phase_modulation)==0,
                        'ADC phase modulation not enabled in the initial audit')
                counts.append(int(b.adc.num_samples))
        k, _, _, _, t_adc = seq.calculate_kspace()
        require(np.asarray(t_adc).shape == (sum(counts),) and np.all(np.isfinite(t_adc)),
                'Invalid ADC sample times')
        report = audit_grid(k, counts, seq.evaluate_labels(evolution='adc'), matrix, fov)
    report.update(source_sha256=info['sha256'], geometry_source=geometry_source,
                  static_metadata_status=static['status'],
                  static_metadata_errors=static['errors'],
                  status_scope='offline_grid_diagnostic_not_scan_approval',
                  registration='not_attempted', hardware='not_checked')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--reference-matrix', type=int, nargs=3,
                        help='Offline test reference ONLY; not inferred reconstruction metadata')
    parser.add_argument('--reference-encoded-fov-m', type=float, nargs=3,
                        help='Offline test reference ONLY; encoded FOV in meters')
    args = parser.parse_args(argv)
    try:
        result = audit_file(args.source, reference_matrix=args.reference_matrix,
                            reference_fov=args.reference_encoded_fov_m)
        print(json.dumps(jsonable(result), indent=2, allow_nan=False))
        return 0 if result['status']=='passed_grid_only' else 2
    except Exception as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
