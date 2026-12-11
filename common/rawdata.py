"""MRI4ALL-compatible raw RX0 storage shared by hardware and simulation."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import numpy as np


def save_legacy_complex_raw(path, signal, counts):
    """Atomically save complex RX0 as the original flat ``raw.npy`` array.

    ``signal`` is supplied in logical [readout, channel, sample] order. The
    on-disk MRI4ALL convention remains one flat complex NumPy array, matching
    the original MaRCoS Client path. This function performs no demodulation,
    conjugation, normalization, channel reordering or sample reordering.
    """
    path = Path(path)
    arr = np.asarray(signal)
    c = np.asarray(counts)
    if (c.ndim != 1 or c.size == 0 or c.dtype.kind not in 'iu'
            or np.any(c <= 0) or np.any(c != c[0])):
        raise ValueError('Invalid RX0 ADC readout layout')
    if (arr.shape != (len(c), 1, int(c[0])) or arr.dtype.kind != 'c'
            or not np.all(np.isfinite(arr))):
        raise ValueError('Invalid acquired RX0 complex data')
    if (not path.parent.is_dir() or path.parent.is_symlink()
            or path.exists() or path.is_symlink()):
        raise ValueError('Raw RX0 output must be new in an existing regular directory')
    with tempfile.TemporaryDirectory(prefix='.rx0-', dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        np.save(candidate, arr.reshape(-1), allow_pickle=False)
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        candidate.replace(path)
    return {
        'path': 'rawdata/' + path.name,
        'sha256': digest,
        'dtype': str(arr.dtype),
        'flat_samples': int(arr.size),
        'logical_shape': list(arr.shape),
        'logical_axes': ['readout', 'channel', 'sample'],
        'channel': 'rx0',
        'format': 'legacy_experiment_complex_iq',
        'demodulation_verified': False,
    }
