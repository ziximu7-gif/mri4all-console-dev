"""Shared MRpro engine. No sequence-specific phase or scale corrections."""
from pathlib import Path

from mrpro.data import KData
from mrpro.data.traj_calculators import KTrajectoryCartesian
from mrpro.operators import FastFourierOp


def load_cartesian_mrd(filename: str | Path) -> KData:
    """Load a file with validated regular Cartesian acquisition indices."""
    return KData.from_file(str(filename), KTrajectoryCartesian())


def reconstruct_cartesian_coilwise(kdata: KData):
    """Coil-resolved complex images for the verified full Cartesian grid.

    MRpro tensor axes are (*other, coils, z, y, x). No squeeze, conjugation,
    coil combination, or magnitude conversion. Caller must establish full,
    centered Cartesian sampling before calling this compatibility path.
    """
    enc, rec = kdata.header.encoding_matrix, kdata.header.recon_matrix
    nz, ny, nx = int(enc.z), int(enc.y), int(enc.x)
    if kdata.data.ndim < 5 or tuple(kdata.data.shape[-3:]) != (nz, ny, nx):
        raise ValueError(f"Expected complete Cartesian data, got {tuple(kdata.data.shape)}")
    if (int(rec.z), int(rec.y)) != (nz, ny) or not 0 < int(rec.x) <= nx:
        raise ValueError("Unsupported reconstruction matrix for full Cartesian path")
    dim = (-2, -1) if nz == 1 else (-3, -2, -1)
    fft = FastFourierOp(dim=dim, recon_matrix=rec, encoding_matrix=enc)
    (image,) = fft.H(kdata.data)
    return image


def reconstruct_direct_mrd(filename: str | Path, trajectory, *, combine_coils: bool = False):
    """Experimental native-MRD path; no legacy corrections are applied.

    The caller must supply a verified MRpro trajectory calculator (or the
    appropriate explicit trajectory), select coil combination, and validate
    acquisition-specific preprocessing. Returns MRpro IData.
    Not used by current GRE/Localizer compatibility services.
    """
    from mrpro.algorithms.reconstruction import DirectReconstruction

    kdata = KData.from_file(str(filename), trajectory)
    if combine_coils:
        reconstruction = DirectReconstruction(kdata)
    else:
        reconstruction = DirectReconstruction(kdata, csm=None)
    return reconstruction(kdata)
