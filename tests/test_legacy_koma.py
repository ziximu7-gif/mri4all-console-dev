"""Legacy Pulseq -> Koma raw-data adapter tests; no Julia or scanner required."""
from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np
import pytest

from common.rawdata import save_legacy_complex_raw
from services.acq import pulseq_backend as backend


def _events():
    nread, nsamp = 1, 4
    times = np.array([0.001, 0.002, 0.003, 0.004], dtype=float)
    trajectory = np.zeros((nsamp, 3), dtype=float)
    return SimpleNamespace(
        execution_sha256='a' * 64,
        block_ids=np.array([3], dtype=np.int64),
        counts=np.array([nsamp], dtype=np.int64),
        dwell_s=np.array([0.001], dtype=float),
        frequency_hz=np.array([0.0], dtype=float),
        phase_rad=np.array([0.0], dtype=float),
        labels={},
        sample_times_s=times,
        trajectory_cycles_m=trajectory,
        rf_block_ids=np.array([1], dtype=np.int64),
        rf_center_times_s=np.array([0.0001], dtype=float),
        excitation_times_s=np.array([0.0001], dtype=float),
        refocusing_times_s=np.array([], dtype=float),
        duration_s=0.00691,
    )


def _tables(events):
    signal = np.array([1 + 0j, 0.8 + 0.1j, 0.5 + 0.2j, 0.2 + 0.1j])
    samples = np.column_stack((events.sample_times_s, events.trajectory_cycles_m,
                               signal.real, signal.imag))
    adc = np.array([[3, 4, 0.001, 0.0, 0.0, 0.0]], dtype=float)
    rf = np.array([[1, 0.0001]], dtype=float)
    labels = np.zeros((1, len(backend.LEGACY_LABEL_NAMES) + 1), dtype=float)
    labels[0, 0] = 3
    return samples, adc, rf, labels


def test_legacy_comparison_accepts_unlabelled_fid():
    events = _events()
    samples, adc, rf, labels = _tables(events)
    result = backend.compare_legacy_interpreters(
        events, samples, adc, rf, labels, events.duration_s)
    assert result['labels_checked'] == []
    assert result['adc_time_max_error_s'] == 0
    assert result['kspace_max_error_cycles_m'] == 0


def test_legacy_acquisition_data_uses_marcos_rx0_axes():
    events = _events()
    samples, _, _, _ = _tables(events)
    acquisition = backend.legacy_koma_acquisition_data(events, samples)
    assert acquisition.signal.shape == (1, 1, 4)
    assert acquisition.encoding_kind == 'non_imaging'
    assert acquisition.labels == {}
    assert acquisition.trajectory.shape == (1, 4, 3)
    assert acquisition.phase_convention == 'adc_demodulated_complex'


def test_shared_raw_writer_saves_flat_complex_array(tmp_path):
    signal = np.array([[[1 + 2j, 3 + 4j, 5 + 6j, 7 + 8j]]], dtype=np.complex128)
    metadata = save_legacy_complex_raw(tmp_path / 'raw.npy', signal, (4,))
    saved = np.load(tmp_path / 'raw.npy', allow_pickle=False)
    np.testing.assert_array_equal(saved, signal.reshape(-1))
    assert metadata['logical_shape'] == [1, 1, 4]
    assert metadata['logical_axes'] == ['readout', 'channel', 'sample']
    assert metadata['format'] == 'legacy_experiment_complex_iq'


def test_acquire_legacy_execution_publishes_mri4all_raw_and_other_report(tmp_path, monkeypatch):
    events = _events()
    samples, adc, rf, labels = _tables(events)
    source = tmp_path / 'fid.seq'
    source.write_text('# test fixture\n', encoding='utf-8')
    events.execution_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = tmp_path / 'task' / 'rawdata'
    other = tmp_path / 'task' / 'other'
    raw.mkdir(parents=True)
    other.mkdir()

    from common import koma_preview
    monkeypatch.setattr(koma_preview, 'available_cpu_count', lambda: 2)
    monkeypatch.setattr(backend, 'load_legacy_execution', lambda _path: events)
    monkeypatch.setattr(backend, 'legacy_larmor_profile', lambda _path: {
        'larmor_frequency_mhz': backend.PROTON_GAMMA_HZ_PER_T * 1.5 / 1e6,
        'b0_tesla': 1.5,
        'frequency_source': 'legacy_default_1p5T',
    })
    monkeypatch.setattr(backend, 'preflight', lambda _data: ((1, 5, 0), {}))
    monkeypatch.setattr(backend, 'summarize_phantom', lambda _spins, _count, sampling='lattice':
                        {'spin_count': int(_count), 'sampling': sampling})

    def fake_run_koma(_source, output, _digest, **kwargs):
        assert kwargs['sampling'] == 'legacy'
        assert kwargs['b0_tesla'] == pytest.approx(1.5)
        np.savetxt(output / 'adc_samples.tsv', samples, delimiter='\t')
        np.savetxt(output / 'adc_events.tsv', adc, delimiter='\t')
        np.savetxt(output / 'rf_centers.tsv', rf, delimiter='\t')
        np.savetxt(output / 'adc_labels.tsv', labels, delimiter='\t')
        np.savetxt(output / 'adc_slices.tsv', np.array([[3, 0.0]]), delimiter='\t')
        np.savetxt(output / 'phantom_spins.tsv', np.zeros((2, 8)), delimiter='\t')
        (output / 'koma.log').write_text('mock Koma worker\n', encoding='utf-8')
        (output / 'koma_info.txt').write_text(
            f'{events.execution_sha256}\n2\n2\n{events.duration_s}\n{backend.KOMA_PHANTOM_MODEL}\n',
            encoding='utf-8')
        return dict(execution_sha256=events.execution_sha256, spins=2, threads=2,
                    duration_s=events.duration_s, phantom=backend.KOMA_PHANTOM_MODEL)

    monkeypatch.setattr(backend, 'run_koma', fake_run_koma)
    report = backend.acquire_legacy_execution(source, raw, other, threads=2, timeout_s=10)

    saved = np.load(raw / 'raw.npy', allow_pickle=False)
    expected = samples[:, 4] + 1j * samples[:, 5]
    np.testing.assert_array_equal(saved, expected)
    assert report['status'] == 'simulated_raw_only'
    assert report['encoding_kind'] == 'non_imaging'
    assert report['raw']['logical_shape'] == [1, 1, 4]
    assert report['reconstruction'] == 'not_applicable_non_imaging'
    assert report['scanner']['b0_tesla'] == pytest.approx(1.5)
    assert report['scanner']['frequency_source'] == 'legacy_default_1p5T'
    assert (other / 'koma' / 'acquisition.json').is_file()
    acquisition_path = raw / 'acquisition_data.npz'
    assert acquisition_path.is_file()
    from common.acquisition_data import load_acquisition_data_npz
    acquisition = load_acquisition_data_npz(acquisition_path)
    assert acquisition.backend == 'koma'
    assert acquisition.signal.shape == (1, 1, 4)
    assert acquisition.phase_convention == 'adc_demodulated_complex'


def test_hardware_rx0_wrapper_uses_same_shared_raw_writer(tmp_path):
    from services.acq.marcos_live import _save_rx0

    signal = np.array([[[1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j]]], dtype=np.complex128)
    metadata = _save_rx0(tmp_path / 'raw.npy', signal, (4,))
    saved = np.load(tmp_path / 'raw.npy', allow_pickle=False)
    np.testing.assert_array_equal(saved, signal.reshape(-1))
    assert metadata['format'] == 'legacy_experiment_complex_iq'
    assert metadata['demodulation_verified'] is False



def test_fid_with_non_spatial_counters_is_still_non_imaging():
    events = _events()
    events.labels = {
        'AVG': np.array([2], dtype=np.int64),
        'REP': np.array([1], dtype=np.int64),
    }
    samples, _, _, _ = _tables(events)
    acquisition = backend.legacy_koma_acquisition_data(events, samples)
    assert acquisition.encoding_kind == 'non_imaging'
    assert acquisition.labels.keys() == events.labels.keys()


def test_spatial_label_prevents_non_imaging_classification():
    events = _events()
    events.labels = {'LIN': np.array([1], dtype=np.int64)}
    samples, _, _, _ = _tables(events)
    acquisition = backend.legacy_koma_acquisition_data(events, samples)
    assert acquisition.encoding_kind == 'unclassified'


def test_zero_signal_is_reported_not_rejected():
    events = _events()
    samples, adc, rf, labels = _tables(events)
    samples[:, 4:6] = 0.0
    result = backend.compare_legacy_interpreters(
        events, samples, adc, rf, labels, events.duration_s)
    assert result['signal_nonzero'] is False
    assert result['signal_peak_abs'] == 0.0


def test_empty_rf_event_table_is_normalized_by_acquisition(tmp_path, monkeypatch):
    events = _events()
    events.rf_block_ids = np.array([], dtype=np.int64)
    events.rf_center_times_s = np.array([], dtype=float)
    events.excitation_times_s = np.array([], dtype=float)
    samples, adc, _, labels = _tables(events)
    source = tmp_path / 'noise.seq'
    source.write_text('# test fixture\n', encoding='utf-8')
    events.execution_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = tmp_path / 'task' / 'rawdata'
    other = tmp_path / 'task' / 'other'
    raw.mkdir(parents=True)
    other.mkdir()

    from common import koma_preview
    monkeypatch.setattr(koma_preview, 'available_cpu_count', lambda: 2)
    monkeypatch.setattr(backend, 'load_legacy_execution', lambda _path: events)
    monkeypatch.setattr(backend, 'legacy_larmor_profile', lambda _path: {
        'larmor_frequency_mhz': backend.PROTON_GAMMA_HZ_PER_T * 1.5 / 1e6,
        'b0_tesla': 1.5,
        'frequency_source': 'legacy_default_1p5T',
    })
    monkeypatch.setattr(backend, 'preflight', lambda _data: ((1, 5, 0), {}))
    monkeypatch.setattr(backend, 'summarize_phantom', lambda _spins, _count, sampling='lattice':
                        {'spin_count': int(_count), 'sampling': sampling})

    def fake_run_koma(_source, output, _digest, **kwargs):
        assert kwargs['sampling'] == 'legacy'
        assert kwargs['b0_tesla'] == pytest.approx(1.5)
        np.savetxt(output / 'adc_samples.tsv', samples, delimiter='\t')
        np.savetxt(output / 'adc_events.tsv', adc, delimiter='\t')
        np.savetxt(output / 'rf_centers.tsv', np.zeros((0, 2)), delimiter='\t')
        np.savetxt(output / 'adc_labels.tsv', labels, delimiter='\t')
        np.savetxt(output / 'adc_slices.tsv', np.array([[3, 0.0]]), delimiter='\t')
        np.savetxt(output / 'phantom_spins.tsv', np.zeros((2, 8)), delimiter='\t')
        (output / 'koma.log').write_text('mock Koma worker\n', encoding='utf-8')
        (output / 'koma_info.txt').write_text(
            f'{events.execution_sha256}\n2\n2\n{events.duration_s}\n{backend.KOMA_PHANTOM_MODEL}\n',
            encoding='utf-8')
        return dict(execution_sha256=events.execution_sha256, spins=2, threads=2,
                    duration_s=events.duration_s, phantom=backend.KOMA_PHANTOM_MODEL)

    monkeypatch.setattr(backend, 'run_koma', fake_run_koma)
    report = backend.acquire_legacy_execution(source, raw, other, threads=2, timeout_s=10)
    assert report['interpreter_comparison']['signal_nonzero'] is True
    assert (raw / 'raw.npy').is_file()


def test_legacy_acquire_api_enforces_cpu_preview_limits(tmp_path, monkeypatch):
    from common import koma_preview

    monkeypatch.setattr(koma_preview, 'available_cpu_count', lambda: 1)
    raw = tmp_path / 'task' / 'rawdata'
    other = tmp_path / 'task' / 'other'
    raw.mkdir(parents=True)
    other.mkdir()
    with pytest.raises(backend.ImportRejected, match='CPU preview limits'):
        backend.acquire_legacy_execution(tmp_path / 'unused.seq', raw, other,
                                         threads=2, timeout_s=10)



def test_legacy_timing_error_formats_structured_registry_details(tmp_path, monkeypatch):
    from sequence_backend import registry

    source = tmp_path / 'invalid.seq'
    source.write_text('# invalid timing fixture\n', encoding='utf-8')
    monkeypatch.setattr(registry, 'inspect_file', lambda _path: {
        'format_timing_ok': False,
        'timing_errors_first_50': [{
            'block': 3,
            'event': 'adc',
            'field': 'dwell',
            'value': 1.5625e-6,
            'value_rounded': 1.6e-6,
            'error': -3.75e-8,
            'raster': 'adc_raster_time',
            'error_type': 'RASTER',
        }],
    })

    with pytest.raises(backend.ImportRejected, match='format/timing validation failed') as exc:
        backend.load_legacy_execution(source)

    assert '\"field\": \"dwell\"' in str(exc.value)
    assert '\"block\": 3' in str(exc.value)



def test_legacy_larmor_profile_reads_pulseq_definition(tmp_path, monkeypatch):
    from sequence_backend import registry

    source = tmp_path / 'fid.seq'
    source.write_text('# frequency metadata fixture\n', encoding='utf-8')
    monkeypatch.setattr(registry, 'inspect_file', lambda _path: {
        'definitions_as_parsed': {'LARMOR_FREQUENCY_MHZ': 21.3}
    })

    profile = backend.legacy_larmor_profile(source)
    assert profile['larmor_frequency_mhz'] == pytest.approx(21.3)
    assert profile['b0_tesla'] == pytest.approx(21.3e6 / backend.PROTON_GAMMA_HZ_PER_T)
    assert profile['frequency_source'] == 'pulseq_definition'


def test_legacy_larmor_profile_rejects_invalid_pulseq_definition(tmp_path, monkeypatch):
    from sequence_backend import registry

    source = tmp_path / 'fid.seq'
    source.write_text('# invalid frequency metadata fixture\n', encoding='utf-8')
    monkeypatch.setattr(registry, 'inspect_file', lambda _path: {
        'definitions_as_parsed': {'LARMOR_FREQUENCY_MHZ': float('nan')}
    })

    with pytest.raises(backend.ImportRejected, match='finite and positive'):
        backend.legacy_larmor_profile(source)


def test_legacy_acquisition_system_uses_selected_b0():
    events = _events()
    samples, _, _, _ = _tables(events)
    acquisition = backend.legacy_koma_acquisition_data(events, samples, b0_tesla=0.5)
    assert acquisition.system.field_strength_t == pytest.approx(0.5)
    assert acquisition.system.resonance_frequency_hz == int(round(backend.PROTON_GAMMA_HZ_PER_T * 0.5))



def test_legacy_larmor_profile_uses_historical_default_when_definition_missing(tmp_path, monkeypatch):
    from sequence_backend import registry

    source = tmp_path / 'legacy.seq'
    source.write_text('# no center frequency definition\n', encoding='utf-8')
    monkeypatch.setattr(registry, 'inspect_file', lambda _path: {'definitions_as_parsed': {}})

    profile = backend.legacy_larmor_profile(source)
    assert profile['b0_tesla'] == pytest.approx(1.5)
    assert profile['larmor_frequency_mhz'] == pytest.approx(
        backend.PROTON_GAMMA_HZ_PER_T * 1.5 / 1e6)
    assert profile['frequency_source'] == 'legacy_default_1p5T'
