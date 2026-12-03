"""Offline regression against MRI4ALL basic3d.

Usage: uv run --locked python -m recon.mrpro_recon.verify_gre SCAN_FOLDER
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from recon.ismrmrd.gre_adapter import export_legacy_gre, load_legacy_gre, legacy_gre_geometry
from recon.mrpro_recon.cartesian3d import reconstruct_legacy_gre
from recon.recon_utils.cartesian3d import reconstruct_cartesian_3d_complex


def _nrmse(actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} != {expected.shape}")
    norm = np.linalg.norm(expected)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Reference must be finite and nonzero")
    return float(np.linalg.norm(actual - expected) / norm)


def verify(folder: Path) -> None:
    task, raw, order, phase, dims = load_legacy_gre(folder)
    center, fov = legacy_gre_geometry(task)
    planned = task.get("other", {}).get("resolved_encoding") is not None
    images, kspaces = reconstruct_cartesian_3d_complex(
        raw=raw, order=order, adc_phases=phase, dims=dims,
        echo_count=1, oversampling_read=2,
        center_logical_m=center if planned else None,
        fov_logical_m=fov if planned else None,
    )
    reference, reference_kspace = images[0], kspaces[0]
    outdir = Path(tempfile.mkdtemp(prefix="mri4all_mrpro_"))
    filename = export_legacy_gre(folder, outdir / "legacy_gre_compat.h5")
    image, kspace = reconstruct_legacy_gre(filename)
    k_error = _nrmse(kspace, reference_kspace)
    error = _nrmse(image, reference)
    np.save(outdir / "reference.npy", reference)
    np.save(outdir / "mrpro.npy", image)
    print("Reference shape:", reference.shape)
    print("MRpro image shape:", image.shape)
    print("K-space NRMSE:", k_error)
    print("Complex image NRMSE:", error)
    print("Output directory:", outdir)
    if not (k_error < 1e-5 and error < 1e-5):
        raise SystemExit("MRI4ALL -> ISMRMRD -> MRpro: FAILED")
    print("MRI4ALL -> ISMRMRD -> MRpro: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_folder", type=Path)
    verify(parser.parse_args().scan_folder)
