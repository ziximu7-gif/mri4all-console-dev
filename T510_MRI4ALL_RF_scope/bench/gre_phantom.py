"""Analytic Fourier signal for the bundled Cartesian GRE, in raw ADC units.

Three point objects sit on different pixels of the Cartesian grid. Eight coils have
different complex gains at each object. This linear model exercises ordering
and receive phase without modeling relaxation, electronics, or noise.
"""

import hashlib
import numpy as np
from sequences.make_cartesian_gre import generate


def matrix_for_sequence(sequence_sha256):
    for n in (8, 32):
        source = generate(n)
        for newline in ("\n", "\r\n"):
            if hashlib.sha256(source.replace("\n", newline).encode("ascii")).hexdigest() == sequence_sha256:
                return n
    return None


def matches_sequence(sequence_sha256):
    return matrix_for_sequence(sequence_sha256) is not None


def phantom_rx8(sequence_sha256):
    n = matrix_for_sequence(sequence_sha256)
    if n is None:
        raise ValueError("unknown synthetic GRE geometry")
    # Positions as fractions of FOV / 8, independent of matrix size.
    objects = [(-2, 1, 1.0), (1, -3, 0.56), (2, 2, 0.30)]
    ky, kx = np.mgrid[-n//2:n//2, -n//2:n//2]
    coil_angle = np.arange(8) * np.pi / 4
    signal = np.zeros((n, n, 8), dtype=complex)  # ky, kx, coil
    for y, x, density in objects:
        gain = (1.0 + .05 * (x * np.cos(coil_angle) + y * np.sin(coil_angle)))
        phase = coil_angle + .08 * (y * np.cos(coil_angle) - x * np.sin(coil_angle))
        spatial = np.exp(-2j * np.pi * (ky * y + kx * x) / 8)
        signal += density * spatial[:, :, None] * gain * np.exp(1j * phase)
    signal = signal.reshape(n*n, 8) * (1 << 19)
    return np.rint(np.stack([signal.real, signal.imag], axis=-1)).astype(np.int32)
