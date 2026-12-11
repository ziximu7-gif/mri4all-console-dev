"""Read the final execution's ADC events, in chronological block order.

The trajectory is nominal scanner XYZ in cycles/m. This module does not
apply ADC phase, grant scan admission, or interpret hardware data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .registry import RASTERS, official_pypulseq, preflight, read_bytes
from .snapshot import require


@dataclass(frozen=True)
class ADCEventTable:
    execution_sha256: str
    block_ids: np.ndarray
    counts: np.ndarray
    dwell_s: np.ndarray
    frequency_hz: np.ndarray
    phase_rad: np.ndarray
    labels: dict[str, np.ndarray]
    sample_times_s: np.ndarray  # flattened chronological ADC sample centres
    trajectory_cycles_m: np.ndarray  # [total_samples, 3], scanner XYZ
    rf_block_ids: np.ndarray
    excitation_times_s: np.ndarray
    refocusing_times_s: np.ndarray
    duration_s: float
    rf_center_times_s: np.ndarray | None = None


def check_supported_adc_offsets(adc):
    """Only scalar Hz/radian receiver settings are verified in this profile."""
    require(float(adc.freq_ppm) == float(adc.phase_ppm) == 0,
            'ADC ppm offsets not enabled')
    require(adc.phase_modulation is None or np.size(adc.phase_modulation) == 0,
            'ADC phase modulation not enabled')
    require(np.isfinite(adc.freq_offset) and np.isfinite(adc.phase_offset),
            'Non-finite ADC offsets')


def load_adc_events(path, snapshot, *, allow_native_volume=False, allow_unlabelled=False):
    """Read the exact execution's ADC plan.

    Imaging profiles keep the historical LIN requirement. The explicit
    ``allow_unlabelled`` path is for Legacy Pulseq diagnostics such as FID;
    it does not infer a Cartesian encoding or authorize reconstruction.
    """
    data = read_bytes(path)
    digest = hashlib.sha256(data).hexdigest()
    require(digest == snapshot['execution_sha256'], 'Execution hash mismatch')
    version, rasters = preflight(data, allow_pypulseqpp_151=allow_native_volume)
    if version == (1, 5, 1):
        require(allow_native_volume, 'Pulseq 1.5.1 ADC parsing is not enabled for this profile')
        from .soft_delay import provider as native_provider
        pp = native_provider()
    else:
        supported = {(1, 5, 0)} | ({(1, 4, 1)} if allow_unlabelled else set())
        require(version in supported,
                'ADC event table requires Pulseq 1.5.0 or explicitly enabled Legacy 1.4.1')
        pp = official_pypulseq()
    seq = pp.Sequence(pp.Opts(**{RASTERS[k]: v for k, v in rasters.items()},
                               rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0),
                      use_block_cache=False)
    seq.read(str(path), detect_rf_use=False, remove_duplicates=False)
    if version == (1, 5, 1):
        from .trajectory import NATIVE_GRE3D_PROFILE
        require(seq.definitions.get('MRI4ALLNativeProfile') == NATIVE_GRE3D_PROFILE,
                'Pulseq 1.5.1 ADC parsing requires the marked Native GRE 3D profile')
    k, _, exc, ref, t = seq.calculate_kspace()
    ids, counts, dwell, freq, phase, rf_ids = [], [], [], [], [], []
    for i in seq.block_events:
        b = seq.get_block(i)
        if b.rf is not None:
            if allow_unlabelled:
                require(float(b.rf.freq_ppm) == float(b.rf.phase_ppm) == 0,
                        'Legacy RX0 profile does not enable RF ppm offsets')
            rf_ids.append(int(i))
        if b.adc is not None:
            a = b.adc
            check_supported_adc_offsets(a)
            ids.append(int(i))
            counts.append(int(a.num_samples))
            dwell.append(float(a.dwell))
            freq.append(float(a.freq_offset))
            phase.append(float(a.phase_offset))
    n = len(ids)
    require(n > 0 and len(set(ids)) == n and all(c > 0 for c in counts),
            'Missing or invalid ADC events')
    dwell, freq, phase = (np.asarray(x, dtype=float) for x in (dwell, freq, phase))
    require(np.all(np.isfinite(dwell)) and np.all(dwell > 0)
            and np.all(np.isfinite(freq)) and np.all(np.isfinite(phase)),
            'Invalid ADC timing or offsets')
    labels = {}
    for name, values in seq.evaluate_labels(evolution='adc').items():
        a = np.asarray(values)
        require(a.shape == (n,) and a.dtype.kind in 'iuf'
                and np.all(np.isfinite(a)) and np.all(a == np.floor(a)),
                f'Invalid ADC label {name}')
        labels[name] = a.astype(np.int64)
    if not allow_unlabelled:
        require('LIN' in labels, 'Missing LIN label in execution')
    k, t = np.asarray(k, dtype=float).T, np.asarray(t, dtype=float)
    require(k.shape == (sum(counts), 3) and t.shape == (sum(counts),)
            and np.all(np.isfinite(k)) and np.all(np.isfinite(t))
            and np.all(np.diff(t) > 0), 'Invalid ADC trajectory or sample times')
    duration = float(sum(seq.block_durations.values()))
    require(np.isfinite(duration) and duration > 0 and t[0] >= 0
            and t[-1] <= duration + 1e-9, 'Invalid ADC duration')
    # Record every RF centre, including refocusing/inversion pulses. The older
    # excitation/refocusing arrays remain available to existing GRE profiles.
    rf_centres = []
    block_start = 0.0
    for block_id in seq.block_events:
        block = seq.get_block(block_id)
        if block.rf is not None:
            centre = pp.calc_rf_center(block.rf)[0]
            rf_centres.append(block_start + float(block.rf.delay) + float(centre))
        block_start += float(seq.block_durations[block_id])
    require(len(rf_centres) == len(rf_ids), 'RF centre/event count mismatch')
    require(hashlib.sha256(read_bytes(path)).hexdigest() == digest,
            'Execution changed during ADC event parsing')
    return ADCEventTable(digest, np.asarray(ids, dtype=np.int64),
                         np.asarray(counts, dtype=np.int64), dwell, freq, phase,
                         labels, t, k, np.asarray(rf_ids, dtype=np.int64),
                         np.asarray(exc, dtype=float), np.asarray(ref, dtype=float), duration,
                         np.asarray(rf_centres, dtype=float))


def load_volume_context(path):
    """Offline single-volume context and exact ADC table, not a task snapshot.

    Reuse the native full-volume audit and existing physical GRE timing
    measurement. No Soft Delay, Library, scheduling or slab safety admission.
    """
    from pathlib import Path
    from .trajectory import audit_cartesian_volume_file, VOLUME_TIME_ATOL_S
    from .slice_position import _read_sequence
    from .soft_delay import measure_gre

    path = Path(path)
    grid = audit_cartesian_volume_file(path)
    digest = grid['source_sha256']
    events = load_adc_events(path, {'execution_sha256': digest}, allow_native_volume=True)
    timing, (k, exc, ref, t) = measure_gre(
        _read_sequence(path, template=False, allow_native_volume=True))
    np.testing.assert_array_equal(k.T, events.trajectory_cycles_m)
    np.testing.assert_array_equal(t, events.sample_times_s)
    np.testing.assert_array_equal(exc, events.excitation_times_s)
    np.testing.assert_array_equal(ref, events.refocusing_times_s)
    nx, ny, nz = grid['encoded_matrix']
    require(events.execution_sha256 == digest and events.block_ids.shape == (ny*nz,)
            and np.all(events.counts == nx)
            and np.all(events.frequency_hz == 0)
            and np.allclose(events.dwell_s, grid['dwell_s'], rtol=0, atol=1e-12),
            'Volume ADC events disagree with grid audit')
    require(0 < timing['TE'] <= timing['TR'] and np.isfinite(timing['TR'])
            and events.duration_s + VOLUME_TIME_ATOL_S >= events.sample_times_s[-1],
            'Invalid physical GRE timing')
    grid['adc_block_ids'] = events.block_ids.tolist()
    m = dict(encoded_matrix=grid['encoded_matrix'], recon_matrix=grid['recon_matrix'],
             encoded_fov_m=grid['encoded_fov_m'], recon_fov_m=grid['recon_fov_m'],
             center_sample=nx//2, center_line=ny//2, center_partition=nz//2,
             trajectory_type='cartesian', readout_oversampling_factor=1.,
             readout_center_convention=grid.get('readout_center_convention', 'integer_center'),
             native_profile=grid.get('native_profile'),
             te_s=timing['TE'], tr_s=timing['TR'])
    context = dict(execution_sha256=digest, validation=dict(metadata=m,
        volume_grid=grid, status='offline_volume_grid_only'))
    from common.acquisition_data import volume_grid_context, audit_volume_acquisition_grid
    volume_grid_context(context)
    audit_volume_acquisition_grid(events.trajectory_cycles_m, m, grid['logical_to_scanner'],
        events.labels, grid, sample_times_s=events.sample_times_s, dwell_s=events.dwell_s[0])
    require(hashlib.sha256(read_bytes(path)).hexdigest() == digest,
            'Execution changed during volume context read')
    return context, events
