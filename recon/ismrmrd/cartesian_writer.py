"""Write a complete Cartesian acquisition group in logical coordinates.

Array order: data=(readouts, coils, samples), matrix and FOV=(z,y,x).
This writer handles one slice/contrast/average group. No correction, implicit
conjugation, averaging or patient-space inference is performed here.
"""
from pathlib import Path

import ismrmrd
import ismrmrd.xsd
import numpy as np


def _matrix(value, name):
    a = np.asarray(value)
    if a.shape != (3,) or not np.issubdtype(a.dtype, np.integer) or np.any(a <= 0) or np.any(a > 65535):
        raise ValueError(f"Invalid {name}: expected three positive integer dimensions")
    return tuple(map(int, a))


def _fov(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError(f"Invalid {name}: expected positive finite FOV in mm")
    return tuple(map(float, a))


def _space(matrix, fov):
    nz, ny, nx = matrix
    fz, fy, fx = fov
    return f"""<matrixSize><x>{nx}</x><y>{ny}</y><z>{nz}</z></matrixSize>
      <fieldOfView_mm><x>{fx}</x><y>{fy}</y><z>{fz}</z></fieldOfView_mm>"""


def write_cartesian_mrd(outfile: str | Path, *, data, ky, kz,
                        encoding_matrix, recon_matrix, encoded_fov_mm,
                        recon_fov_mm, sample_time_us, resonance_hz) -> Path:
    """Export full Cartesian readouts to one new MRD file.

    This is the common writer for the existing simulated GRE and Localizer
    adapters. Only one complete acquisition group with centered readouts is
    supported. Multiple coils are represented independently (up to 64).
    """
    outfile = Path(outfile)
    if outfile.exists():
        raise FileExistsError(outfile)
    enc = _matrix(encoding_matrix, "encoding matrix")
    rec = _matrix(recon_matrix, "reconstruction matrix")
    efov = _fov(encoded_fov_mm, "encoded FOV")
    rfov = _fov(recon_fov_mm, "reconstruction FOV")
    nz, ny, nx = enc
    if rec[:2] != enc[:2] or rec[2] > nx:
        raise ValueError("Only full Cartesian grids with optional readout cropping are supported")
    if not np.allclose(np.array(efov) / np.array(enc), np.array(rfov) / np.array(rec), rtol=1e-6, atol=1e-9):
        raise ValueError("Encoded and reconstructed voxel spacing disagree")
    data = np.asarray(data)
    if (data.ndim != 3 or data.shape[0] != nz * ny or data.shape[2] != nx
            or not 1 <= data.shape[1] <= 64 or not np.iscomplexobj(data)
            or not np.isfinite(data).all()):
        raise ValueError("Expected finite complex (readouts, coils, samples) data")
    data = data.astype(np.complex64, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Samples exceed the ISMRMRD complex64 range")
    nc = data.shape[1]
    ky, kz = np.asarray(ky), np.asarray(kz)
    for index, size, name in [(ky, ny, "ky"), (kz, nz, "kz")]:
        if (index.shape != (nz * ny,) or not np.issubdtype(index.dtype, np.integer)
                or np.any(index < 0) or np.any(index >= size)):
            raise ValueError(f"Invalid {name} indices")
    if np.unique(kz.astype(np.int64) * ny + ky.astype(np.int64)).size != nz * ny:
        raise ValueError("Duplicate or missing Cartesian readouts")
    dwell = float(sample_time_us)
    frequency = int(resonance_hz)
    if not np.isfinite(dwell) or dwell <= 0 or frequency <= 0:
        raise ValueError("Invalid nominal ADC dwell or resonance frequency")
    header = f"""
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
  <acquisitionSystemInformation><receiverChannels>{nc}</receiverChannels></acquisitionSystemInformation>
  <experimentalConditions><H1resonanceFrequency_Hz>{frequency}</H1resonanceFrequency_Hz></experimentalConditions>
  <encoding>
    <encodedSpace>{_space(enc, efov)}</encodedSpace>
    <reconSpace>{_space(rec, rfov)}</reconSpace>
    <encodingLimits>
      <kspace_encoding_step_1><minimum>0</minimum><maximum>{ny-1}</maximum><center>{ny//2}</center></kspace_encoding_step_1>
      <kspace_encoding_step_2><minimum>0</minimum><maximum>{nz-1}</maximum><center>{nz//2}</center></kspace_encoding_step_2>
    </encodingLimits>
    <trajectory>cartesian</trajectory>
  </encoding>
</ismrmrdHeader>
""".strip()
    ismrmrd.xsd.CreateFromDocument(header)
    dataset = ismrmrd.Dataset(str(outfile), "dataset", True)
    try:
        dataset.write_xml_header(header)
        for i, line in enumerate(data):
            acq = ismrmrd.Acquisition()
            acq.resize(nx, nc)
            acq.version = 1
            acq.available_channels = nc
            acq.channel_mask[0] = (1 << nc) - 1
            acq.scan_counter = i
            acq.center_sample = nx // 2
            acq.sample_time_us = dwell
            acq.idx.kspace_encode_step_1 = int(ky[i])
            acq.idx.kspace_encode_step_2 = int(kz[i])
            acq.idx.slice = 0
            # Logical coordinates, not calibrated scanner/patient geometry.
            acq.read_dir[0] = 1
            acq.phase_dir[1] = 1
            acq.slice_dir[2] = 1
            acq.data[:, :] = line
            dataset.append_acquisition(acq)
    finally:
        dataset.close()
    return outfile
