"""Legacy Pulseq -> Koma raw-data adapter tests; no Julia or scanner required."""
from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np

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

    monkeypatch.setattr(backend, 'load_legacy_execution', lambda _path: events)
    monkeypatch.setattr(backend, 'preflight', lambda _data: ((1, 5, 0), {}))
    monkeypatch.setattr(backend, 'summarize_phantom', lambda _spins, _count, sampling='lattice':
                        {'spin_count': int(_count), 'sampling': sampling})

    def fake_run_koma(_source, output, _digest, **kwargs):
        assert kwargs['sampling'] == 'legacy'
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
    assert (other / 'koma' / 'acquisition.json').is_file()
    assert (other / 'koma' / 'acquisition_data.npz').is_file()


def test_hardware_rx0_wrapper_uses_same_shared_raw_writer(tmp_path):
    from services.acq.marcos_live import _save_rx0

    signal = np.array([[[1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j]]], dtype=np.complex128)
    metadata = _save_rx0(tmp_path / 'raw.npy', signal, (4,))
    saved = np.load(tmp_path / 'raw.npy', allow_pickle=False)
    np.testing.assert_array_equal(saved, signal.reshape(-1))
    assert metadata['format'] == 'legacy_experiment_complex_iq'
    assert metadata['demodulation_verified'] is False
