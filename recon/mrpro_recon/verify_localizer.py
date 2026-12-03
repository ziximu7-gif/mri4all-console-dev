"""Compare all three Localizer planes against the old centered 2D FFT."""

import argparse
import json
from pathlib import Path

import numpy as np

from recon.ismrmrd.localizer_adapter import ORIENTATIONS
from recon.mrpro_recon.cartesian2d import reconstruct_localizer_plane


def nrmse(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} != {expected.shape}")
    norm = np.linalg.norm(expected)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Reference must be finite and nonzero")
    return float(np.linalg.norm(actual - expected) / norm)


def verify(folder: Path, legacy_simulation_larmor_mhz: float | None = None):
    task = json.loads((folder / "scan.json").read_text())
    # Historical simulations did not record source or Larmor frequency.
    # Explicit test-only opt-in; do not write these assumptions to scan.json.
    if legacy_simulation_larmor_mhz is not None:
        other = task.setdefault("other", {})
        source = other.get("localizer_acquisition_source")
        if source not in (None, "mri4all_simulation"):
            raise ValueError("Cannot override a recorded non-simulation source")
        other["localizer_acquisition_source"] = "mri4all_simulation"
        rf = task["adjustment"]["rf"]
        if not rf.get("larmor_frequency"):
            rf["larmor_frequency"] = legacy_simulation_larmor_mhz
        print("Historical simulation assumption (offline test only):", legacy_simulation_larmor_mhz, "MHz if frequency missing")

    ny, nx = map(int, task["processing"]["dim_size"].split(","))
    nsa = int(task["parameters"]["NSA"])
    for orientation in ORIENTATIONS:
        raw = np.load(folder / "rawdata" / f"localizer_{orientation.lower()}.npy", allow_pickle=False)
        if raw.size != nsa * ny * nx or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid {orientation} localizer raw data")
        kspace = raw.reshape(nsa, ny, nx).mean(axis=0)
        reference = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(kspace)))
        result, loaded = reconstruct_localizer_plane(folder, task, orientation, kspace)
        k_error, i_error = nrmse(loaded, kspace), nrmse(result, reference)
        print(f"{orientation}: shape={result.shape}, K-space NRMSE={k_error:.9e}, Complex image NRMSE={i_error:.9e}")
        if not (k_error < 1e-5 and i_error < 1e-5):
            raise SystemExit(f"{orientation}: FAILED")
    print("MRI4ALL Localizer -> ISMRMRD -> MRpro: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_folder", type=Path)
    parser.add_argument("--legacy-simulation-larmor-mhz", type=float, help="Test-only opt-in for known historical simulation lacking acquisition metadata")
    args = parser.parse_args()
    verify(args.scan_folder, args.legacy_simulation_larmor_mhz)
