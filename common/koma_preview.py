"""Explicit, serializable CPU preview request. No scanner/hardware configuration."""
import os
from typing import Literal
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

import numpy as np

from sequence_backend.snapshot import require
from sequence_backend.trajectory import PROFILE
from sequence_backend.slice_geometry import (encoding_frame, orthogonal_encoding_frame,
                                             PLANE_OFFSET_ATOL_M)


MAX_PREVIEW_THREADS = 256
MAX_PREVIEW_TIMEOUT_S = 7200
DEFAULT_PREVIEW_TIMEOUT_S = 900


def available_cpu_count() -> int:
    """Use the process affinity, not the host CPU count, where supported."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        count = os.cpu_count() or 1
    return max(1, min(count, MAX_PREVIEW_THREADS))


class KomaPreviewOptions(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    sampling: Literal['stratified', 'lattice'] = 'stratified'
    threads: int = Field(ge=1, le=MAX_PREVIEW_THREADS)
    timeout_s: int = Field(default=DEFAULT_PREVIEW_TIMEOUT_S, ge=1,
                           le=MAX_PREVIEW_TIMEOUT_S)


class SharedWaterPreviewOptions(BaseModel):
    """Fixed shared scanner-space phantom; positive scanner axis + signed mm.

    This is a request to verify an existing RF carrier plane, not to change
    the execution sequence or prescribe patient geometry.
    """
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    sampling: Literal['shared_water']
    threads: int = Field(ge=1, le=MAX_PREVIEW_THREADS)
    timeout_s: int = Field(default=DEFAULT_PREVIEW_TIMEOUT_S, ge=1,
                           le=MAX_PREVIEW_TIMEOUT_S)
    normal_axis: Literal['x', 'y', 'z']
    offset_mm: float = Field(ge=-20., le=20., allow_inf_nan=False)

    def prescription(self):
        normal = tuple(float(axis == self.normal_axis) for axis in 'xyz')
        return normal, self.offset_mm * 1e-3


class ObliqueWaterPreviewOptions(BaseModel):
    """Execute the compiled oblique FOV, with no second geometry input."""
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    sampling: Literal['oblique_water'] = 'oblique_water'
    threads: int = Field(ge=1, le=MAX_PREVIEW_THREADS)
    timeout_s: int = Field(default=DEFAULT_PREVIEW_TIMEOUT_S, ge=1,
                           le=MAX_PREVIEW_TIMEOUT_S)


class LocalizerWaterPreviewOptions(BaseModel):
    """One fixed scanner-space phantom and one continuous three-plane execution."""
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    sampling: Literal['localizer_water'] = 'localizer_water'
    threads: int = Field(ge=1, le=MAX_PREVIEW_THREADS)
    timeout_s: int = Field(default=DEFAULT_PREVIEW_TIMEOUT_S, ge=1,
                           le=MAX_PREVIEW_TIMEOUT_S)


PreviewOptions = (KomaPreviewOptions | SharedWaterPreviewOptions |
                  ObliqueWaterPreviewOptions | LocalizerWaterPreviewOptions)


def parse_preview_options(options) -> PreviewOptions:
    if isinstance(options, (KomaPreviewOptions, SharedWaterPreviewOptions, ObliqueWaterPreviewOptions, LocalizerWaterPreviewOptions)):
        options = options.model_dump()
    sampling = options.get('sampling') if isinstance(options, Mapping) else None
    if sampling == 'localizer_water':
        model = LocalizerWaterPreviewOptions
    elif sampling == 'oblique_water':
        model = ObliqueWaterPreviewOptions
    elif sampling == 'shared_water':
        model = SharedWaterPreviewOptions
    else:
        model = KomaPreviewOptions
    return model.model_validate(options)


def preview_acquire_kwargs(options) -> dict:
    """Translate the persisted request into the already verified 4.2c API."""
    options = parse_preview_options(options)
    require(not isinstance(options, LocalizerWaterPreviewOptions),
            'Localizer must use the grouped acquisition entry point')
    if isinstance(options, ObliqueWaterPreviewOptions):
        return dict(threads=options.threads, timeout_s=options.timeout_s,
                    sampling='lattice', oblique_preview=True)
    if isinstance(options, SharedWaterPreviewOptions):
        return dict(threads=options.threads, timeout_s=options.timeout_s,
                    sampling='lattice', slice_prescription=options.prescription())
    return options.model_dump()


def default_koma_preview() -> KomaPreviewOptions:
    # The validated reference used 8 threads on a 12-vCPU VM. Cap the
    # default, without imposing the same fixed thread count on smaller VMs.
    return KomaPreviewOptions(threads=min(8, available_cpu_count()))


def validate_cpu_capacity(options: PreviewOptions) -> PreviewOptions:
    # Check again in the acquisition service: it can have a different affinity.
    # Never silently change the serialized simulation request.
    options = parse_preview_options(options)
    if options.threads > available_cpu_count():
        raise ValueError(f'Koma request needs {options.threads} threads; '
                         f'only {available_cpu_count()} CPUs available')
    return options


MAX_MATRIX = 256
MAX_DURATION_S = 60.0
# Provisional pointwise phase-variation bound for the CPU 2D preview.
MAX_THROUGH_PLANE_PHASE_SPAN_RAD = .01


def check_koma_preview_profile(snapshot):
    """Admission for this CPU preview implementation, not hardware safety."""
    v = snapshot['validation']
    m, grid = v['metadata'], v['grid']
    # Oriented grid validation is not slice-selection or phantom admission.
    require(grid.get('profile', PROFILE) == PROFILE,
            'Oriented sequences are editable offline only; Koma preview still requires the aligned central slab')
    nx, ny, nz = m['encoded_matrix']
    require(nz == 1 and m['recon_matrix'][2] == 1 and nx >= 2 and ny >= 2,
            'Koma CPU preview currently supports one 2D slice/slab with at least two readouts')
    require(nx <= MAX_MATRIX and ny <= MAX_MATRIX and 0 < v['duration_s'] <= MAX_DURATION_S,
            'Koma CPU preview limit: encoded matrix <= 256 x 256, duration <= 60 s')
    require(grid['positive_x_readouts'] == ny and grid['negative_x_readouts'] == 0
            and grid['rev_disagreements_if_logical_read_is_positive_x'] == 0
            and grid['lin_to_scanner_y_sign'] in (-1, 1),
            'Koma preview requires aligned +X readouts and a consistent signed Y grid')
    # Synthetic right-handed scanner axes; no inferred patient position.
    sign = grid['lin_to_scanner_y_sign']
    return np.diag([1., float(sign), float(sign)])


SHARED_PHANTOM_NAME = 'fixed_water_xyz_v1'
SHARED_SAMPLING = 'shared_water'
SHARED_GEOMETRY_SCOPE = 'synthetic orthogonal RF carrier plane; not patient geometry or in-plane translation'
# Fixed scanner coordinate limits, metres; identical to shared_phantom.jl.
SHARED_HALF_EXTENT_M = np.array([.020, .018, .016])


def check_shared_preview_profile(snapshot, *, prescribed_frame=None):
    """Shared CPU profile; explicit compiled frames are independently audited.

    Legacy callers omit the frame, retaining the orthogonal gate.
    """
    v = snapshot['validation']
    m = v['metadata']
    nx, ny, nz = m['encoded_matrix']
    require(nz == 1 and m['recon_matrix'][2] == 1 and nx >= 2 and ny >= 2,
            'Shared water preview requires one complete Cartesian plane')
    require(nx <= MAX_MATRIX and ny <= MAX_MATRIX and 0 < v['duration_s'] <= MAX_DURATION_S,
            'Koma CPU preview limit: encoded matrix <= 256 x 256, duration <= 60 s')
    if prescribed_frame is None:
        return orthogonal_encoding_frame(v['grid'])
    from sequence_backend.slice_geometry import check_declared_encoding_frame
    return check_declared_encoding_frame(v['grid'],prescribed_frame)


def check_shared_slice(snapshot, geometry, *, prescribed_frame=None):
    """Validate the audited signed prescription; return frame and position in m.

    This is carrier-plane geometry, not an independently verified in-plane
    centre, finite-flip slice thickness, or scanner calibration.
    """
    frame = check_shared_preview_profile(snapshot,prescribed_frame=prescribed_frame)
    require(geometry['schema_version'] == 1 and geometry['status'] == 'passed_offline_rf_geometry'
            and geometry['execution_sha256'] == snapshot['execution_sha256']
            and geometry['hardware'] == 'not_checked', 'Shared RF audit identity/status mismatch')
    fitted_frame = encoding_frame(snapshot['validation']['grid'])
    np.testing.assert_allclose(geometry['logical_to_scanner'], fitted_frame, atol=1e-8, rtol=0)
    normal = np.asarray(geometry['prescribed_normal'], dtype=float)
    offset = geometry['prescribed_plane_offset_m']
    require(normal.shape == (3,) and np.all(np.isfinite(normal))
            and np.isclose(np.linalg.norm(normal), 1., atol=1e-8, rtol=0)
            and np.linalg.norm(np.cross(normal, frame[:,2])) <= 1e-8
            and isinstance(offset, (int,float)) and not isinstance(offset, bool)
            and np.isfinite(offset), 'Invalid shared slice prescription')
    if prescribed_frame is None:
        # Existing queue and acquisition gate remains scanner-axis-only.
        n = np.rint(normal)
        require(np.allclose(normal,n,atol=1e-8,rtol=0) and np.count_nonzero(n)==1,
                'Only exact scanner-axis prescriptions are supported')
    else:
        n = normal
        require(np.allclose(n,frame[:,2],atol=1e-8,rtol=0),
                'Rotated RF prescription disagrees with declared normal')
    position = n * offset
    require(np.all(np.abs(position) <= SHARED_HALF_EXTENT_M), 'Carrier plane outside fixed water volume')
    rows = geometry['excitations']
    require(len(rows) == snapshot['validation']['metadata']['encoded_matrix'][1], 'RF/ADC pairing mismatch')
    for row in rows:
        g = np.asarray(row['gradient_hz_m'], dtype=float)
        f = row['rf_frequency_hz']
        flip = row['nominal_on_resonance_flip_rad']
        require(g.shape == (3,) and np.all(np.isfinite(g)) and np.linalg.norm(g)>0
                and np.linalg.norm(np.cross(g/np.linalg.norm(g), n)) <= 1e-4
                and np.isfinite(f) and np.isfinite(flip) and 0 < flip <= .12,
                'Shared water diagnostic requires the verified small-tip RF geometry')
        require(abs(f/float(g@n)-offset) <= PLANE_OFFSET_ATOL_M,
                'RF carrier offset disagrees with shared slice prescription')
    return frame, position


def summarize_shared_phantom(spins, expected_count):
    """Check the exact 4.2b coordinate, tissue and marker contract."""
    xyz = np.asarray([(x,y,z) for z in range(-16,17,2)
                       for y in range(-18,19,2) for x in range(-20,21,2)])
    rho = np.ones(len(xyz))
    rho[np.sum((xyz-[-8,6,4])**2,axis=1) <= 9] = 1.4
    rho[np.sum((xyz-[8,-6,-4])**2,axis=1) <= 16] = .6
    expected = np.column_stack((xyz*1e-3,rho,np.tile([1.2,.12,.12,0.],(len(xyz),1))))
    spins = np.asarray(spins,dtype=float)
    require(expected_count == len(expected) and spins.shape == expected.shape
            and np.all(np.isfinite(spins)), 'Unexpected shared phantom dimensions')
    np.testing.assert_allclose(spins,expected,atol=1e-12,rtol=0)
    return dict(sampling=SHARED_SAMPLING, spins=len(spins),
                scanner_bounds_m=np.column_stack((spins[:,:3].min(axis=0),spins[:,:3].max(axis=0))).tolist(),
                spin_spacing_m=[.002,.002,.002], density_weight_sum=float(spins[:,3].sum()))


def shared_normal_phase_bounds(k_scanner, directions):
    """Absolute and variation bounds across the entire fixed scanner volume.

    Restrict both: a constant nonzero normal moment can also weight the
    through-plane projection. Do not remove or snap any measured trajectory.
    """
    k = np.asarray(k_scanner,dtype=float)
    n = np.asarray(directions,dtype=float)[:,2]
    require(k.ndim==2 and k.shape[1]==3 and len(k)>0 and np.all(np.isfinite(k)),
            'Invalid normal phase input')
    normal_k = k @ n
    extent = float(np.abs(n) @ SHARED_HALF_EXTENT_M)
    variation = float(2*np.pi*extent*np.ptp(normal_k))
    absolute = float(2*np.pi*extent*np.max(np.abs(normal_k)))
    require(max(variation,absolute) <= MAX_THROUGH_PLANE_PHASE_SPAN_RAD,
            'Normal k-space moment exceeds shared 2D projection bound')
    return variation, absolute



def check_preview_request(snapshot, execution_path, options):
    """Queue admission for the requested mode, never scanner authorization.

    A shared request must independently match the actual signed RF plane and
    nominal ADC trajectory before PREPARED is published. Acquisition repeats
    verification of the execution and checks the actual simulated trajectory.
    """
    options = parse_preview_options(options)
    from sequence_backend.localizer import checked_localizer_validation, audit_localizer_execution
    audit = checked_localizer_validation(snapshot['validation'])
    is_localizer = isinstance(options, LocalizerWaterPreviewOptions)
    require((audit is not None) == is_localizer,
            'Localizer execution requires its explicit grouped preview mode')
    if is_localizer:
        require(audit['execution_sha256'] == snapshot['execution_sha256']
                and audit_localizer_execution(execution_path) == audit,
                'Stored Localizer audit differs from execution')
        return audit
    from sequence_backend.fov_position import OBLIQUE_STATUS, compiled_oblique_prescription
    positioned = snapshot['validation'].get('fov_position') or {}
    oblique = isinstance(options, ObliqueWaterPreviewOptions)
    require(positioned.get('status') != OBLIQUE_STATUS or oblique,
            'Rotated FOV is offline-only for legacy requests; select compiled oblique preview')
    require(not oblique or positioned.get('status') == OBLIQUE_STATUS,
            'Explicit oblique preview needs a compiled oblique execution')
    if isinstance(options, KomaPreviewOptions):
        check_koma_preview_profile(snapshot)
        require(snapshot['validation'].get('fov_position') is None,
                'Positioned FOV requires explicit shared-water preview')
        return None
    from sequence_backend.adc_events import load_adc_events
    from sequence_backend.slice_geometry import audit_slice_file
    prescribed_frame = None
    if oblique:
        prescribed_frame, normal, offset_m = compiled_oblique_prescription(snapshot)
    else:
        normal, offset_m = options.prescription()
        # Reject incompatible grid/extent before expensive file interpretation.
        frame = check_shared_preview_profile(snapshot)
        n = np.asarray(normal)
        require(np.array_equal(np.abs(frame[:, 2]), n),
                'Requested plane does not match the execution ADC normal')
        require(abs(offset_m) <= float(n @ SHARED_HALF_EXTENT_M),
                'Requested carrier plane outside fixed water volume')
    geometry = audit_slice_file(execution_path, normal, offset_m)
    directions, slice_position = check_shared_slice(snapshot, geometry,prescribed_frame=prescribed_frame)
    events = load_adc_events(execution_path, snapshot)
    require(len(events.refocusing_times_s) == 0, 'Unsupported RF refocusing')
    from sequence_backend.fov_position import audit_fov_execution, checked_fov_center
    positioned = audit_fov_execution(execution_path,snapshot,events=events)
    require(positioned == snapshot['validation'].get('fov_position'), 'Stored FOV audit differs from execution')
    if positioned is None:
        require(np.all(events.frequency_hz == 0), 'Unsupported ADC frequency offset without verified FOV centre')
    else:
        checked_fov_center(positioned,snapshot,directions,slice_position,allow_oblique=oblique)
    np.testing.assert_array_equal([row['adc_block_id'] for row in geometry['excitations']],
                                  events.block_ids)
    shared_normal_phase_bounds(events.trajectory_cycles_m, directions)
    return geometry


def check_queued_preview_report(options, report, execution_sha256):
    """Bind a shared acquisition report to the persisted queue request.

    Old central-slab reports remain readable; a shared result can never be
    accepted as a central-slab or missing request. Core reconstruction also
    re-audits the actual RF geometry and checks MRD identity and contents.
    """
    runtime = report.get('runtime_request', {})
    model = report.get('model', {})
    shared = (runtime.get('sampling') == SHARED_SAMPLING
              or model.get('phantom') == SHARED_PHANTOM_NAME
              or 'slice_geometry' in model)
    if options is not None:
        options = parse_preview_options(options)
    from sequence_backend.localizer import PROFILE as LOCALIZER_PROFILE
    localizer = isinstance(options, LocalizerWaterPreviewOptions)
    require((report.get('profile') == LOCALIZER_PROFILE or 'localizer_audit' in report) == localizer,
            'Localizer result requires its persisted grouped preview request')
    if localizer:
        require(report.get('profile') == LOCALIZER_PROFILE
                and report.get('status') == 'acquired_localizer_offline'
                and report.get('execution_sha256') == execution_sha256
                and report.get('localizer_audit', {}).get('execution_sha256') == execution_sha256
                and model.get('phantom') == SHARED_PHANTOM_NAME
                and model.get('magnetization_history') == 'one_continuous_execution'
                and runtime == dict(sampling=SHARED_SAMPLING, threads=options.threads,
                                    timeout_s=options.timeout_s),
                'Localizer report disagrees with queued request')
        return
    if options is None or isinstance(options, KomaPreviewOptions):
        require(not shared, 'Shared acquisition requires a persisted shared preview request')
        return
    require(isinstance(options, (SharedWaterPreviewOptions, ObliqueWaterPreviewOptions)) and shared
            and report.get('execution_sha256') == execution_sha256
            and model.get('phantom') == SHARED_PHANTOM_NAME
            and runtime == dict(sampling=SHARED_SAMPLING, threads=options.threads,
                                timeout_s=options.timeout_s),
            'Acquisition report disagrees with queued shared preview request')
    geometry = model.get('slice_geometry', {})
    from sequence_backend.fov_position import OBLIQUE_STATUS
    positioned = model.get('fov_position') or {}
    if isinstance(options, ObliqueWaterPreviewOptions):
        from sequence_backend.slice_geometry import proper_rotation
        require(positioned.get('status') == OBLIQUE_STATUS
                and positioned.get('execution_sha256') == execution_sha256,
                'Missing compiled oblique acquisition identity')
        frame = proper_rotation(positioned.get('logical_to_scanner'))
        center = np.asarray(positioned.get('center_scanner_m'))
        require(center.shape == (3,) and center.dtype.kind in 'iuf'
                and np.all(np.isfinite(center)), 'Invalid compiled oblique centre')
        normal = tuple(frame[:,2].tolist())
        offset_m = float(frame[:,2] @ center.astype(float))
    else:
        require(positioned.get('status') != OBLIQUE_STATUS,
                'Oblique result requires explicit compiled oblique request')
        normal, offset_m = options.prescription()
    require(geometry.get('execution_sha256') == execution_sha256
            and np.shape(geometry.get('prescribed_normal')) == (3,)
            and np.allclose(geometry['prescribed_normal'],normal,atol=1e-12 if isinstance(options,ObliqueWaterPreviewOptions) else 0.,rtol=0)
            and geometry.get('prescribed_plane_offset_m') == offset_m,
            'Acquisition RF prescription disagrees with queued request')
