"""Export the legacy single-coil simulated 3D GRE format for MRpro.

This is a numerical compatibility adapter, not a lossless raw-data archive.
It applies the legacy ADC phase correction and conjugates the samples so an
IFFT-based reconstruction can reproduce MRI4ALL's FFT convention. Keep the
original scan folder and do not use this adapter for T510 or KomaMRI data
without validating their acquisition conventions and physical geometry.
"""

import json
from pathlib import Path

import ismrmrd
import ismrmrd.xsd
import numpy as np

from recon.recon_utils.cartesian_translation import apply_cartesian_center_translation


def _nominal_adc_dwell_us(seq_file: Path, nx: int) -> float:
    """Read the ADC event table written by MRI4ALL's bundled Pulseq writer."""
    section = ""
    specs = set()
    for line in seq_file.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("["):
            section = line
        elif section == "[ADC]" and line:
            fields = line.split()
            if len(fields) != 6:
                raise ValueError("Unsupported legacy Pulseq ADC row")
            specs.add((int(fields[1]), float(fields[2])))
    if len(specs) != 1:
        raise ValueError(f"Expected a single ADC sample count/dwell: {specs}")
    samples, dwell_ns = specs.pop()
    if samples != nx or not np.isfinite(dwell_ns) or dwell_ns <= 0:
        raise ValueError(f"Unexpected ADC specification: {samples}, {dwell_ns}")
    return dwell_ns / 1000.0


def legacy_gre_geometry(task: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the logical image center and reconstruction FOV in meters.

    This is the existing MRI4ALL scanner-coordinate planning convention,
    not a calibrated ISMRMRD patient-space geometry.
    """
    other = task.get("other", {})
    resolved = other.get("resolved_encoding")
    if resolved is None:
        fov = float(task["parameters"]["FOV"]) / 100.0
        center = np.zeros(3)
        fov_m = np.array([fov, fov, fov / 2.0])
    else:
        if not isinstance(resolved, dict):
            raise ValueError("Invalid resolved GRE encoding geometry")
        if other.get("gre_simulation_model") == "legacy_phantom":
            raise ValueError("Planned GRE was acquired using the unplanned phantom")
        center = np.asarray(resolved["center_logical_m"], dtype=float)
        fov_m = np.asarray(resolved["fov_logical_m"], dtype=float)
        basis = np.asarray(resolved["logical_to_scanner"], dtype=float)
        if (
            basis.shape != (3, 3)
            or not np.isfinite(basis).all()
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6)
        ):
            raise ValueError("Invalid logical-to-scanner orientation")
    if (
        center.shape != (3,) or fov_m.shape != (3,)
        or not np.isfinite(center).all() or not np.isfinite(fov_m).all()
        or np.any(fov_m <= 0)
    ):
        raise ValueError("Invalid logical center or FOV")
    return center, fov_m


def load_legacy_gre(folder: str | Path):
    """Read and validate the currently supported legacy scan layout."""
    folder = Path(folder)
    task = json.loads((folder / "scan.json").read_text())
    proc, params = task["processing"], task["parameters"]
    if (
        task["sequence"] != "gre_3D"
        or proc["recon_mode"] != "basic3d"
        or proc["dim"] != 3
        or proc["trajectory"].lower() != "cartesian"
        or proc["oversampling_read"] != 2
        or params["NSA"] != 1
        or params["orientation"] not in ("Axial", "Coronal", "Sagittal")
        or params.get("readout_direction", "Horizontal") not in ("Horizontal", "Vertical")
        or task.get("other", {}).get("gre_acquisition_source", "mri4all_simulation")
        != "mri4all_simulation"
    ):
        raise ValueError("Only the single-average Cartesian MRI4ALL simulation GRE layout is supported")
    legacy_gre_geometry(task)

    nz, ny, nx = map(int, proc["dim_size"].split(","))
    if min(nz, ny, nx) <= 0 or nz % 2 or ny % 2 or nx % 4:
        raise ValueError("Expected positive even GRE dimensions and readout divisible by four")
    if (ny, nx, nz) != (int(params["baseresolution"]), 2 * int(params["baseresolution"]), int(params["slices"])):
        raise ValueError("GRE dimensions disagree with sequence parameters")

    rawdir = folder / "rawdata"
    raw = np.load(rawdir / "raw.npy", allow_pickle=False)
    order = np.load(rawdir / "pe_order.npy", allow_pickle=False)
    phase = np.load(rawdir / "adc_phase.npy", allow_pickle=False)
    if raw.shape != (nz * ny * nx,) or not np.iscomplexobj(raw):
        raise ValueError(f"Unexpected raw data shape/type: {raw.shape}, {raw.dtype}")
    if order.shape != (nz * ny, 2) or not np.issubdtype(order.dtype, np.integer):
        raise ValueError("Invalid phase-encoding table")
    if phase.shape != (nz * ny,) or not np.isrealobj(phase):
        raise ValueError("Invalid ADC phase table")
    if not np.isfinite(raw).all() or not np.isfinite(phase).all():
        raise ValueError("Non-finite raw data or ADC phase")

    # Match the existing basic3d reconstruction, including its sign convention.
    ky = (ny - ny // 2 - order[:, 0]) % ny
    kz = (nz - nz // 2 - order[:, 1]) % nz
    if np.unique(kz * ny + ky).size != nz * ny:
        raise ValueError("Duplicate or missing Cartesian encoding positions")
    return task, raw, order, phase, (nz, ny, nx)


def export_legacy_gre(folder: str | Path, outfile: str | Path) -> Path:
    """Write a new compatibility ISMRMRD HDF5 dataset for legacy 3D GRE."""
    folder, outfile = Path(folder), Path(outfile)
    task, raw, order, phase, (nz, ny, nx) = load_legacy_gre(folder)
    dwell_us = _nominal_adc_dwell_us(folder / "seq/acq0.seq", nx)
    center, fov_m = legacy_gre_geometry(task)
    fx, fy, fz = fov_m * 1000.0
    frequency = round(float(task["adjustment"]["rf"]["larmor_frequency"]) * 1e6)
    if frequency <= 0:
        raise ValueError("Invalid Larmor frequency")
    if outfile.exists():
        raise FileExistsError(f"Choose a new output file: {outfile}")

    # This compatibility dataset is expressed in a centered logical XYZ frame.
    # The scanner-space orientation and position remain in scan.json and are
    # used by MRI4ALL DICOM export, not inferred as patient coordinates here.
    # Dwell is nominal, not measured hardware dwell.
    header = f"""
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
  <acquisitionSystemInformation>
    <receiverChannels>1</receiverChannels>
  </acquisitionSystemInformation>
  <experimentalConditions>
    <H1resonanceFrequency_Hz>{frequency}</H1resonanceFrequency_Hz>
  </experimentalConditions>
  <encoding>
    <encodedSpace>
      <matrixSize><x>{nx}</x><y>{ny}</y><z>{nz}</z></matrixSize>
      <fieldOfView_mm><x>{2*fx}</x><y>{fy}</y><z>{fz}</z></fieldOfView_mm>
    </encodedSpace>
    <reconSpace>
      <matrixSize><x>{nx//2}</x><y>{ny}</y><z>{nz}</z></matrixSize>
      <fieldOfView_mm><x>{fx}</x><y>{fy}</y><z>{fz}</z></fieldOfView_mm>
    </reconSpace>
    <encodingLimits>
      <kspace_encoding_step_1><minimum>0</minimum><maximum>{ny-1}</maximum><center>{ny//2}</center></kspace_encoding_step_1>
      <kspace_encoding_step_2><minimum>0</minimum><maximum>{nz-1}</maximum><center>{nz//2}</center></kspace_encoding_step_2>
    </encodingLimits>
    <trajectory>cartesian</trajectory>
  </encoding>
</ismrmrdHeader>
""".strip()
    ismrmrd.xsd.CreateFromDocument(header)

    # Preserve MRI4ALL's acquisition convention and the planning center ramp.
    # Do this before conversion to the ISMRMRD/MRpro complex convention.
    ky = (ny - ny // 2 - order[:, 0]) % ny
    kz = (nz - nz // 2 - order[:, 1]) % nz
    lines = raw.reshape(-1, nx) * np.exp(1j * np.deg2rad(phase[:, None]))
    if task.get("other", {}).get("resolved_encoding") is not None:
        grid = np.empty((nx, ny, nz), dtype=lines.dtype)
        grid[:, ky, kz] = lines.T
        grid = apply_cartesian_center_translation(
            grid, center, fov_m, oversampling_read=2,
            center_indices=(nx // 2, ny // 2, nz // 2),
        )
        lines = grid[:, ky, kz].T

    dataset = ismrmrd.Dataset(str(outfile), "dataset", True)
    try:
        dataset.write_xml_header(header)
        for i in range(len(order)):
            acq = ismrmrd.Acquisition()
            acq.resize(nx, 1)
            acq.version = 1
            acq.available_channels = 1
            acq.channel_mask[0] = 1
            acq.scan_counter = i
            acq.center_sample = nx // 2
            acq.sample_time_us = dwell_us
            acq.idx.kspace_encode_step_1 = int(ky[i])
            acq.idx.kspace_encode_step_2 = int(kz[i])
            acq.idx.slice = 0
            acq.read_dir[0] = 1
            acq.phase_dir[1] = 1
            acq.slice_dir[2] = 1
            acq.data[0, :] = lines[i].conj()
            dataset.append_acquisition(acq)
    finally:
        dataset.close()
    return outfile
