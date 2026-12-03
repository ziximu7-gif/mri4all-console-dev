"""Reconstruct the numerical compatibility format from gre_adapter."""

from pathlib import Path

import numpy as np
from mrpro.data import KData
from mrpro.data.traj_calculators import KTrajectoryCartesian
from mrpro.operators import FastFourierOp


def reconstruct_legacy_gre(filename: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return image and k-space in legacy (read, phase, partition) order.

    Only call this on files produced by export_legacy_gre. Conjugation,
    normalization and empirical phase ramp deliberately reproduce basic3d.
    These corrections must not be blindly applied to general ISMRMRD files.
    """
    kdata = KData.from_file(str(filename), KTrajectoryCartesian())
    enc = kdata.header.encoding_matrix
    rec = kdata.header.recon_matrix
    nz, ny, nx = int(enc.z), int(enc.y), int(enc.x)
    if tuple(kdata.data.shape) != (1, 1, nz, ny, nx):
        raise ValueError(f"Unexpected KData dimensions: {tuple(kdata.data.shape)}")
    if (int(rec.z), int(rec.y), int(rec.x)) != (nz, ny, nx // 2) or nx % 4:
        raise ValueError("Unsupported reconstruction matrix")

    kspace = kdata.data[0, 0].cpu().numpy().transpose(2, 1, 0).conj()
    fft = FastFourierOp(
        dim=(-3, -2, -1),
        recon_matrix=rec,
        encoding_matrix=enc,
    )
    (image,) = fft.H(kdata.data)
    result = image[0, 0].cpu().numpy().transpose(2, 1, 0).conj()
    result = result * np.sqrt(nx * ny * nz)
    indices = np.arange(nx // 4, 3 * nx // 4)
    correction = np.exp(1j * (np.pi + (indices - nx / 2) * np.pi / 32))
    result = result * correction[:, None, None]
    return result, kspace
