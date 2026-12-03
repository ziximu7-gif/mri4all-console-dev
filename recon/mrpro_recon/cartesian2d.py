"""MRpro reconstruction of the simulated Localizer compatibility format."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from recon.mrpro_recon.engine import (
    load_cartesian_mrd, reconstruct_cartesian_coilwise,
)

from recon.ismrmrd.localizer_adapter import export_legacy_localizer


def reconstruct_legacy_localizer(filename: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return complex (phase, read) image and k-space in the legacy convention."""
    kdata = load_cartesian_mrd(filename)
    enc = kdata.header.encoding_matrix
    rec = kdata.header.recon_matrix
    nz, ny, nx = int(enc.z), int(enc.y), int(enc.x)
    if nz != 1 or min(nx, ny) <= 0 or nx % 2 or ny % 2:
        raise ValueError("Unsupported 2D localizer encoded matrix")
    if (int(rec.z), int(rec.y), int(rec.x)) != (nz, ny, nx):
        raise ValueError("Localizer must not have readout oversampling")
    if tuple(kdata.data.shape) != (1, 1, 1, ny, nx):
        raise ValueError(f"Unexpected Localizer KData dimensions: {tuple(kdata.data.shape)}")

    image = reconstruct_cartesian_coilwise(kdata)
    # Undo compatibility conjugation and match legacy FFT normalization.
    result = image[0, 0, 0].cpu().numpy().conj() * np.sqrt(nx * ny)
    kspace = kdata.data[0, 0, 0].cpu().numpy().conj()
    return result, kspace


def reconstruct_localizer_plane(folder, task: dict, orientation: str, kspace: np.ndarray):
    """Run the production reconstruction with a temporary ISMRMRD file."""
    with TemporaryDirectory(prefix="mri4all_localizer_") as workdir:
        filename = export_legacy_localizer(folder, task, orientation, kspace, Path(workdir) / "localizer.h5")
        return reconstruct_legacy_localizer(filename)
