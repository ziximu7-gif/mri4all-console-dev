"""Offline Cartesian grid audit; never grants scan admission.

Keep the original aligned-grid report for existing snapshots. For a fixed
nonaligned single-plane acquisition, also support a label-conditioned fit
of the physical encoding frame. A fitted ADC plane is not a slice
prescription: RF selection, position and patient coordinates are unverified.
No rotation of the execution file, coordinate snapping or phase correction.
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
ORIENTED_PROFILE = 'oriented_single_plane_cartesian_grid_v1'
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


def audit_oriented_grid(k_adc, counts, labels, encoded_matrix, encoded_fov_m):
    """Fit a right-handed encoding frame to a complete single-plane grid.

    LIN determines the positive phase axis; chronological ADC order determines
    the positive read axis (REV must be zero). Both readout-center conventions
    are checked. The fit is constrained to orthonormal axes, not a free affine
    warp. Compare every original sample in that frame to its nominal location.
    No translation is fitted. The normal is a cross product, not an RF slice
    position or a statement about patient geometry. This is offline only.
    """
    nx, ny, nz = map(int, integer_vector(encoded_matrix, 3, 'EncodedMatrix'))
    fov = np.asarray(encoded_fov_m, dtype=float)
    require(nx >= 2 and ny >= 2 and nz == 1,
            'Oriented audit requires a complete single-plane Cartesian grid')
    require(fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0),
            'Invalid encoded FOV')
    require(len(counts) == ny and np.all(integer_vector(counts, ny, 'ADC counts') == nx),
            'Incomplete or inconsistent oriented ADC readouts')
    require('LIN' in labels, 'Missing LIN label for oriented grid')
    lin = integer_vector(labels['LIN'], ny, 'LIN')
    require(sorted(lin.tolist()) == list(range(ny)), 'Duplicate LIN or incomplete oriented grid')
    par = integer_vector(labels.get('PAR', np.zeros(ny)), ny, 'PAR')
    rev = integer_vector(labels.get('REV', np.zeros(ny)), ny, 'REV')
    require(np.all(par == 0) and np.all(rev == 0),
            'Oriented audit currently requires PAR=0 and REV=0')
    k = np.asarray(k_adc, dtype=float)
    require(k.shape == (3, ny*nx) and np.all(np.isfinite(k)),
            'Invalid or nonfinite oriented ADC trajectory')

    candidates = []
    for convention, center in (('integer_center', nx//2), ('symmetric_center', (nx-1)/2)):
        x = np.broadcast_to(np.arange(nx) - center, (ny, nx))
        y = np.broadcast_to((lin - ny//2)[:, None], (ny, nx))
        expected = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3)
        design = expected[:, :2] / fov[:2]
        # Orthogonal Procrustes fit, preserving physical scale. Maximizing
        # trace(R.T @ (k @ design)) gives the best orthonormal two-column
        # frame in cycles/m. Fitting unconstrained scales/shear is forbidden.
        try:
            u, singular, vh = np.linalg.svd(k @ design, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise ImportRejected('Cannot fit oriented Cartesian frame') from exc
        if not np.all(np.isfinite(singular)) or singular[-1] <= 0:
            continue
        axes = u @ vh
        frame = np.column_stack((axes, np.cross(axes[:, 0], axes[:, 1])))
        observed = (k.T @ frame) * fov
        residual = np.max(np.abs(observed - expected), axis=0)
        if np.all(np.isfinite(residual)):
            candidates.append((float(np.max(residual)), convention, center, frame, residual))
    require(bool(candidates), 'Degenerate oriented encoding frame')
    _, convention, center, frame, residual = min(candidates, key=lambda row: row[0])
    errors = [f'{axis} logical grid residual exceeds tolerance'
              for axis, error in zip(('read', 'phase', 'normal'), residual)
              if error > GRID_TOLERANCE_CELLS]
    return {
        'profile': ORIENTED_PROFILE,
        'status': 'blocked' if errors else 'passed_grid_only',
        'errors': errors,
        'encoded_matrix': [nx, ny, nz],
        'encoded_fov_m': fov.tolist(),
        'readouts': ny,
        'adc_samples': ny*nx,
        'unique_lin_par_pairs': ny,
        'logical_to_scanner': frame.tolist(),
        'frame_source': 'fit_to_physical_adc_samples_and_lin_rev',
        'frame_column_order': ['read', 'phase', 'normal'],
        'origin_scope': 'centered_kspace_grid_only_no_spatial_position_inference',
        'readout_center_convention': convention,
        'zero_crossing_index_ascending_nominal': float(center),
        'max_grid_error_cells_logical_xyz': residual.tolist(),
        'max_grid_error_cycles_m_logical_xyz': (residual/fov).tolist(),
        'tolerance_cells': GRID_TOLERANCE_CELLS,
        'rev_values': [0],
        'acquisition_geometry_status': 'not_checked',
        'limitations': ['Frame inferred from the ADC encoding grid; slice-select gradient and RF position not validated.',
                        'Normal is right-handed by construction; not patient orientation or a prescription.',
                        'No acquisition admission; all physical samples and source bytes are unchanged.'],
    }


def audit_cartesian_grid(k_adc, counts, labels, matrix, fov):
    """Retain the original report on success; try the oriented 2D profile otherwise.

    Do not bypass an aligned REV disagreement: callers still reject it using
    the original report. Invalid metadata/labels must pass the new profile's
    own independent checks before it can return a passed status.
    """
    try:
        aligned = audit_grid(k_adc, counts, labels, matrix, fov)
    except ImportRejected:
        aligned = None
    if aligned is not None and aligned['status'] == 'passed_grid_only':
        return aligned
    try:
        oriented = audit_oriented_grid(k_adc, counts, labels, matrix, fov)
    except ImportRejected:
        if aligned is not None:
            return aligned
        raise
    if oriented['status'] == 'passed_grid_only' or aligned is None:
        return oriented
    return aligned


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
        report = audit_cartesian_grid(k, counts, seq.evaluate_labels(evolution='adc'), matrix, fov)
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


# Phase 4.4a: independent full-volume Cartesian grid admission primitive.
# This is deliberately separate from the existing 2D and Localizer gates.
VOLUME_GRID_PROFILE = 'single_volume_cartesian_v1'
VOLUME_PROFILE_DEFINITION = 'MRI4ALLVolumeProfile'
VOLUME_GRID_ATOL = 2e-4  # dimensionless k * encoded FOV, for this new profile
VOLUME_TIME_ATOL_S = 1e-9
NATIVE_GRE3D_PROFILE = 'native_gre3d_volume_water_v1'
NATIVE_GRE3D_LABEL_PROFILE = 'native_gre3d_labels_v1'


def audit_cartesian_volume_grid(*, counts, labels, k_scanner, sample_times_s,
                                encoded_matrix, encoded_fov_m, dwell_s,
                                readout_center_convention='integer_center',
                                label_profile=None):
    """Audit one full 3D Cartesian grid, in chronological ADC order.

    This is a grid audit, NOT a GRE/RF/slab/hardware/queue authorization.
    The caller supplies real ADC samples from the sequence interpreter. k is
    [readout*sample, scanner xyz] in cycles/m; time is in seconds; counts and
    each label are per readout. Only a single unaccelerated volume with an
    exact proper signed scanner-axis frame is supported at this stage.

    LIN -> k1, PAR -> k2, both zero-based; other labels must be neutral.
    The returned order indexes chronological readouts in [PAR,LIN] order.
    Neither the original arrays nor the physical trajectory is changed.
    """
    from collections.abc import Mapping
    import numpy as np

    def need(ok, message):
        if not ok:
            raise ValueError('3D Cartesian grid: ' + message)

    def numeric(value, shape, name):
        a = np.asarray(value)
        need(a.shape == shape and a.dtype.kind in 'iuf'
             and np.isfinite(a).all(), 'invalid ' + name)
        return a

    def integers(value, shape, lo, hi, name):
        a = numeric(value, shape, name)
        need(np.all(a == np.floor(a)) and np.all(a >= lo) and np.all(a <= hi),
             'invalid integer ' + name)
        return a.astype(np.int64)

    matrix = integers(encoded_matrix, (3,), 2, 65535, 'encoded matrix')
    nx, ny, nz = map(int, matrix)
    fov = numeric(encoded_fov_m, (3,), 'encoded FOV').astype(float)
    need(np.isfinite(fov).all() and np.all(fov > 0), 'encoded FOV must be finite and positive')
    dwell = float(numeric(dwell_s, (), 'dwell'))
    need(np.isfinite(dwell) and dwell > 0, 'dwell must be finite and positive')
    nread = ny * nz
    total = nread * nx
    ns = integers(counts, (nread,), nx, nx, 'ADC counts')
    need(isinstance(labels, Mapping) and {'LIN', 'PAR'} <= set(labels),
         'explicit LIN and PAR labels required')
    lin = integers(labels['LIN'], (nread,), 0, ny - 1, 'LIN')
    par = integers(labels['PAR'], (nread,), 0, nz - 1, 'PAR')
    need(readout_center_convention in ('integer_center', 'symmetric_center'),
         'unsupported readout centre convention')
    if label_profile is None:
        for key, value in labels.items():
            need(isinstance(key, str), 'invalid label name')
            if key not in ('LIN', 'PAR'):
                a = np.asarray(value)
                need(a.shape == (nread,) and a.dtype.kind in 'biuf'
                     and np.isfinite(a).all() and np.all(a == 0),
                     'non-neutral or malformed label: ' + key)
    elif label_profile == NATIVE_GRE3D_LABEL_PROFILE:
        need(readout_center_convention == 'symmetric_center',
             'Native GRE 3D labels require symmetric readout centre')
        need(set(labels) == {'LIN', 'PAR', 'SEG', 'IMA', 'ONCE'},
             'Native GRE 3D requires the exact LIN/PAR/SEG/IMA/ONCE label set')
        for key, expected in (('SEG', 1), ('IMA', 0), ('ONCE', 0)):
            a = np.asarray(labels[key])
            need(a.shape == (nread,) and a.dtype.kind in 'iuf'
                 and np.isfinite(a).all() and np.all(a == expected),
                 'Native GRE 3D label has unexpected values: ' + key)
    else:
        need(False, 'unsupported Native volume label profile')
    flat = par * ny + lin
    order = np.argsort(flat, kind='stable')
    need(np.array_equal(flat[order], np.arange(nread, dtype=np.int64)),
         'missing or duplicate (PAR, LIN) encoding pair')

    k = numeric(k_scanner, (total, 3), 'scanner trajectory').astype(float, copy=False)
    times = numeric(sample_times_s, (total,), 'ADC sample times').astype(float, copy=False)
    need(np.isfinite(times).all() and np.isfinite(k).all() and times[0] >= 0
         and np.all(np.diff(times) > 0), 'invalid ADC samples or chronology')
    kr = k.reshape(nread, nx, 3)
    tr = times.reshape(nread, nx)
    need(np.allclose(np.diff(tr, axis=1), dwell, rtol=0, atol=VOLUME_TIME_ATOL_S),
         'sample intervals do not match ADC dwell')

    # Infer signed native axes from actual sample/line/partition increments.
    # The entire unsnapped trajectory must subsequently agree with this frame;
    # picking the dominant axis alone never grants acceptance.
    def signed_axis(delta):
        need(np.isfinite(delta).all() and np.max(np.abs(delta)) > 0,
             'missing physical encoding axis')
        axis = int(np.argmax(np.abs(delta)))
        result = np.zeros(3, dtype=np.int64)
        result[axis] = 1 if delta[axis] > 0 else -1
        return result

    first = order[0]
    with np.errstate(over='ignore', invalid='ignore'):
        read = signed_axis(kr[first, -1] - kr[first, 0])
        phase = signed_axis(kr[order[1], 0] - kr[first, 0])
        part = signed_axis(kr[order[ny], 0] - kr[first, 0])
        frame = np.column_stack((read, phase, part))
        need(np.array_equal(frame.T @ frame, np.eye(3))
             and round(float(np.linalg.det(frame))) == 1,
             'encoding frame must be proper signed orthogonal scanner axes')
        normalized = (kr @ frame) * fov
    need(np.isfinite(normalized).all(), 'nonfinite normalized trajectory')
    expected_read = (np.arange(nx, dtype=float) - (nx - 1) / 2.0
                     if readout_center_convention == 'symmetric_center'
                     else np.arange(nx, dtype=float) - nx//2)
    expected_phase = lin.astype(float) - ny//2
    expected_part = par.astype(float) - nz//2
    errors = [float(np.max(np.abs(normalized[:, :, 0] - expected_read[None, :]))),
              float(np.max(np.abs(normalized[:, :, 1] - expected_phase[:, None]))),
              float(np.max(np.abs(normalized[:, :, 2] - expected_part[:, None])))]
    need(max(errors) <= VOLUME_GRID_ATOL,
         'physical ADC samples disagree with full LIN/PAR Cartesian grid: ' + str(errors))
    return dict(schema_version=1, profile=VOLUME_GRID_PROFILE,
                status='passed_volume_grid_only', acquisition='not_authorized',
                hardware='not_checked', encoded_matrix=matrix.tolist(),
                encoded_fov_m=fov.tolist(), logical_to_scanner=frame.tolist(),
                kspace_center_indices=[nx//2, ny//2, nz//2],
                readout_count=int(ns.size), samples=total, dwell_s=dwell,
                max_error_normalized=errors, readout_order=order.tolist(),
                readout_center_convention=readout_center_convention,
                label_profile=label_profile)


def audit_cartesian_volume_file(path):
    """Read an actual final Pulseq file through the existing native reader.

    This small adapter uses PyPulseq's own ADC label evolution and integrated
    physical trajectory, not a second serialized-event parser. It is an
    offline grid check only, intentionally not installed as a library/queue
    gate. A future GRE admission must add the existing dual-reader, RF, timing,
    receiver and provenance checks before permitting execution.
    """
    import hashlib
    from pathlib import Path
    import numpy as np
    from sequence_backend.registry import read_bytes
    from sequence_backend.slice_position import _read_sequence

    def need(ok, message):
        if not ok:
            raise ValueError('3D Cartesian file: ' + message)

    path = Path(path)
    need(path.is_file() and not path.is_symlink(), 'unsafe execution path')
    before = read_bytes(path)
    version, _ = preflight(before, allow_pypulseqpp_151=True)
    seq = _read_sequence(path, template=False, allow_native_volume=True)
    definitions = seq.definitions
    need(definitions.get(VOLUME_PROFILE_DEFINITION) == VOLUME_GRID_PROFILE,
         'explicit single-volume profile required')
    native_profile = definitions.get('MRI4ALLNativeProfile')
    if native_profile is None:
        need(version == (1, 5, 0), 'Unmarked Native Pulseq 1.5.1 volume is not enabled')
        readout_center_convention, label_profile = 'integer_center', None
    else:
        need(native_profile == NATIVE_GRE3D_PROFILE and version == (1, 5, 1),
             'Unsupported Native volume profile/version')
        readout_center_convention = definitions.get('MRI4ALLReadoutCenterConvention')
        label_profile = definitions.get('MRI4ALLVolumeLabelProfile')
        need(readout_center_convention == 'symmetric_center'
             and label_profile == NATIVE_GRE3D_LABEL_PROFILE,
             'Native GRE 3D centre/label profile mismatch')
    need('MRI4ALLLocalizerProfile' not in definitions and
         'MRI4ALLFOVCenterScannerM' not in definitions,
         'grouped or positioned file not in the native volume grid profile')
    need(all(name in definitions for name in ('EncodedMatrix', 'ReconMatrix', 'EncodedFOV', 'FOV')),
         'explicit encoded/reconstruction dimensions required')
    # First native file profile has identical encoded/recon spaces. The pure
    # grid checker itself has no reconstruction-space assumption.
    need(np.array_equal(np.asarray(definitions['EncodedMatrix']), np.asarray(definitions['ReconMatrix']))
         and np.array_equal(np.asarray(definitions['EncodedFOV']), np.asarray(definitions['FOV']))
         and ('ReconFOV' not in definitions or
              np.array_equal(np.asarray(definitions['ReconFOV']), np.asarray(definitions['FOV']))),
         'oversampling or conflicting reconstruction definitions not enabled')
    need(seq.check_timing()[0], 'native sequence timing check failed')
    counts, dwells = [], []
    for bid in seq.block_events:
        block = seq.get_block(bid)
        rf = block.rf
        if rf is not None:
            need(float(rf.freq_offset) == 0.0 and float(getattr(rf, 'freq_ppm', 0.0)) == 0.0
                 and np.isfinite(float(rf.phase_offset)), 'nonzero RF carrier or invalid RF phase not enabled')
        adc = block.adc
        if adc is not None:
            need(float(adc.freq_offset) == 0.0 and float(getattr(adc, 'freq_ppm', 0.0)) == 0.0
                 and float(getattr(adc, 'phase_ppm', 0.0)) == 0.0
                 and np.isfinite(float(adc.phase_offset)),
                 'nonzero ADC carrier or invalid phase not enabled for native volume grid')
            # Only scalar receiver phase is covered by this initial profile.
            phase_shape = getattr(adc, 'phase_modulation', None)
            need(phase_shape is None or np.size(phase_shape) == 0 or np.all(np.asarray(phase_shape) == 0),
                 'ADC phase modulation not enabled')
            counts.append(adc.num_samples)
            dwells.append(adc.dwell)
    need(bool(dwells) and np.isfinite(dwells).all() and min(dwells) > 0
         and np.allclose(dwells, dwells[0], rtol=0, atol=VOLUME_TIME_ATOL_S),
         'missing or nonuniform ADC dwell')
    labels = seq.evaluate_labels(evolution='adc')
    k_adc, _, excitation, refocusing, times = seq.calculate_kspace()
    result = audit_cartesian_volume_grid(counts=counts, labels=labels,
                    k_scanner=np.asarray(k_adc).T, sample_times_s=times,
                    encoded_matrix=definitions['EncodedMatrix'],
                    encoded_fov_m=definitions['EncodedFOV'], dwell_s=dwells[0],
                    readout_center_convention=readout_center_convention,
                    label_profile=label_profile)
    # Require one excitation before each readout and no refocusing. This is
    # a limited GRE-shaped chronology check, not a full RF/slab audit.
    excitation = np.asarray(excitation, dtype=float)
    need(excitation.shape == (result['readout_count'],) and np.isfinite(excitation).all()
         and np.size(refocusing) == 0, 'expected one excitation per readout without refocusing')
    t = np.asarray(times).reshape(result['readout_count'], result['encoded_matrix'][0])
    need(np.all(excitation < t[:, 0]) and np.all(excitation[1:] > t[:-1, -1]),
         'RF/ADC chronology does not match one excitation per readout')
    need(read_bytes(path) == before, 'execution file changed during audit')
    result.update(source_sha256=hashlib.sha256(before).hexdigest(),
                  recon_matrix=list(result['encoded_matrix']),
                  recon_fov_m=list(result['encoded_fov_m']),
                  native_profile=native_profile)
    return result
