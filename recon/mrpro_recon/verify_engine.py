"""Synthetic end-to-end checks for shared Cartesian writer and MRpro engine.

Run: uv run --locked python -m recon.mrpro_recon.verify_engine
Use --direct to additionally test the experimental high-level DirectReconstruction.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mrpro.data.traj_calculators import KTrajectoryCartesian

from recon.ismrmrd.cartesian_writer import write_cartesian_mrd
from recon.mrpro_recon.engine import (
    load_cartesian_mrd, reconstruct_cartesian_coilwise, reconstruct_direct_mrd,
)


def nrmse(actual, expected):
    if actual.shape != expected.shape:
        raise AssertionError(f"Shape mismatch: {actual.shape} != {expected.shape}")
    value = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    if not np.isfinite(value) or value >= 1e-5:
        raise AssertionError(f"NRMSE exceeds tolerance: {value}")
    return value


def verify(direct=False):
    rng = np.random.default_rng(42)
    with TemporaryDirectory(prefix="mri4all_engine_test_") as workdir:
        for nz, ny, nx, rx, nc in [(1, 24, 32, 32, 1), (8, 24, 64, 32, 1), (1, 24, 32, 32, 2)]:
            enc, rec = (nz, ny, nx), (nz, ny, rx)
            expected = (rng.normal(size=(nc, *enc)) + 1j * rng.normal(size=(nc, *enc))).astype(np.complex64)
            dims = (-2, -1) if nz == 1 else (-3, -2, -1)
            kspace = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(expected, axes=dims), axes=dims, norm="ortho"), axes=dims)
            permutation = rng.permutation(nz * ny)
            kz, ky = np.divmod(permutation, ny)
            lines = kspace[:, kz, ky, :].transpose(1, 0, 2)
            filename = Path(workdir) / f"{nz}_{nx}_{nc}.mrd"
            args = dict(data=lines, ky=ky, kz=kz, encoding_matrix=enc, recon_matrix=rec,
                        encoded_fov_mm=tuple(2.0 * n for n in enc), recon_fov_mm=tuple(2.0 * n for n in rec),
                        sample_time_us=15.625, resonance_hz=15580000)
            write_cartesian_mrd(filename, **args)
            kdata = load_cartesian_mrd(filename)
            loaded = kdata.data.detach().cpu().numpy()
            crop = (nx-rx)//2
            reference = expected[None, ..., crop:crop+rx]
            image = reconstruct_cartesian_coilwise(kdata).detach().cpu().numpy()
            ke, ie = nrmse(loaded, kspace[None]), nrmse(image, reference)
            print(f"enc={enc}, rec={rec}, coils={nc}: k-space NRMSE={ke:.3e}, image NRMSE={ie:.3e}")
            invalid_ky = ky.copy()
            invalid_kz = kz.copy()
            invalid_ky[0], invalid_kz[0] = ky[1], kz[1]
            try:
                write_cartesian_mrd(Path(workdir)/"invalid.mrd", **(args | {"ky":invalid_ky, "kz":invalid_kz}))
            except ValueError:
                pass
            else:
                raise AssertionError("Duplicate readout was accepted")
            if direct:
                native = reconstruct_direct_mrd(filename, KTrajectoryCartesian()).data.detach().cpu().numpy()
                print(f"  DirectReconstruction NRMSE={nrmse(native, reference):.3e}")
    print("Unified Cartesian writer and MRpro engine: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Also exercise experimental DirectReconstruction")
    verify(parser.parse_args().direct)
