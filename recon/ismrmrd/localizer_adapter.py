"""ISMRMRD compatibility export for MRI4ALL's centered simulated localizer.

Input is the legacy coherently averaged (phase, read) k-space matrix.
This is not a lossless raw-data archive or a calibrated patient-space export.
"""

from pathlib import Path

import numpy as np

from recon.ismrmrd.cartesian_writer import write_cartesian_mrd

from recon.ismrmrd.gre_adapter import _nominal_adc_dwell_us


ORIENTATIONS = ("Axial", "Coronal", "Sagittal")


def export_legacy_localizer(
    folder: str | Path,
    task: dict,
    orientation: str,
    kspace: np.ndarray,
    outfile: str | Path,
) -> Path:
    """Export one full, single-coil, isocenter-centered 2D simulated plane."""
    folder, outfile = Path(folder), Path(outfile)
    proc, params = task["processing"], task["parameters"]
    if (
        task["sequence"] != "localizer"
        or proc["recon_mode"] != "localizer2d"
        or proc["dim"] != 2
        or proc["trajectory"].lower() != "cartesian"
        or proc["oversampling_read"] != 0
        or task.get("other", {}).get("localizer_acquisition_source") != "mri4all_simulation"
        or orientation not in ORIENTATIONS
    ):
        raise ValueError("Only the centered Cartesian MRI4ALL simulation localizer is supported")

    ny, nx = map(int, proc["dim_size"].split(","))
    if min(nx, ny) <= 0 or nx % 2 or ny % 2:
        raise ValueError("Expected positive even localizer dimensions")
    if nx != ny or nx != int(params["Base_Resolution"]) or int(params["NSA"]) < 1:
        raise ValueError("Localizer matrix or NSA disagrees with sequence parameters")
    kspace = np.asarray(kspace)
    if kspace.shape != (ny, nx) or not np.iscomplexobj(kspace) or not np.isfinite(kspace).all():
        raise ValueError("Invalid averaged localizer k-space")

    fov_mm = float(params["FOV"]) * 10.0
    thickness_mm = float(params["Slice_Thickness"])
    frequency_mhz = float(task["adjustment"]["rf"]["larmor_frequency"])
    if not np.isfinite([fov_mm, thickness_mm, frequency_mhz]).all() or min(fov_mm, thickness_mm, frequency_mhz) <= 0:
        raise ValueError("Invalid localizer FOV, thickness, or Larmor frequency")
    frequency = round(frequency_mhz * 1e6)
    seq_file = folder / "seq" / f"localizer_{ORIENTATIONS.index(orientation)}_{orientation}.seq"
    dwell_us = _nominal_adc_dwell_us(seq_file, nx)
    if outfile.exists():
        raise FileExistsError(outfile)

    return write_cartesian_mrd(
        outfile,
        data=kspace[:, None, :].conj(),
        ky=np.arange(ny), kz=np.zeros(ny, dtype=int),
        encoding_matrix=(1, ny, nx),
        recon_matrix=(1, ny, nx),
        encoded_fov_mm=(thickness_mm, fov_mm, fov_mm),
        recon_fov_mm=(thickness_mm, fov_mm, fov_mm),
        sample_time_us=dwell_us,
        resonance_hz=frequency,
    )
