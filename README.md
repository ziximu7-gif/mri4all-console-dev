# MRI4ALL Console Development
An extended version of the open-source [MRI4ALL Console](https://github.com/mri4all/console), focusing on spatial scan planning, MRI simulation, modern reconstruction algorithms, and future RFSoC-based hardware integration.

## Main Improvements
### Scan Planning
- Three-plane Localizer imaging (Axial, Coronal, and Sagittal).
- Interactive 3D FOV positioning, resizing, and rotation.
- Geometry-aware sequence generation and phantom simulation.

### Image Reconstruction
- Integration of [MRpro](https://github.com/PTB-MR/mrpro) as the new reconstruction engine.
- ISMRMRD compatibility adapters for simulated 3D GRE and Localizer data.
- Improved DICOM UID generation and file metadata.

### Development Environment
- Migration from pip-based dependency management to uv.
- Reproducible Python and Julia environments.
- [KomaMRI](https://github.com/JuliaHealth/KomaMRI.jl) environment for future Bloch simulation.

## Development Status
| Feature | Status |
|---|---|
| Three-plane Localizer | Implemented |
| 3D spatial scan planning | Implemented |
| MRpro 3D GRE reconstruction | Numerically validated |
| MRpro Localizer reconstruction | Integrated; visual validation pending |
| KomaMRI integration | In progress |
| DICOM spatial geometry | In progress |
| T510 RFSoC acquisition | Planned |
| Multi-channel reconstruction | Planned |

## Installation
### Prerequisites
- Ubuntu Linux
- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Juliaup](https://julialang.org/install/)
- Required Linux system libraries

### Clone the Repository
```bash
sudo mkdir -p /opt/mri4all
sudo chown "$(id -u):$(id -g)" /opt/mri4all

git clone -b feature/localizer-planning \
    https://github.com/ziximu7-gif/mri4all-console-dev.git \
    /opt/mri4all/console

cd /opt/mri4all/console
```

### Set Up the Environment
```bash
bash installation/setup_env.sh
```

Python and Julia dependencies are restored from their respective lockfiles (`uv.lock` and `Manifest.toml`).

### Set Up Background Services
```bash
bash installation/setup_services.sh
```

## Launch
```bash
bash installation/run_mri4all.sh
```

The GUI automatically manages the acquisition and reconstruction services.

To manually stop the background services after closing the GUI:

```bash
sudo systemctl stop mri4all_acq mri4all_recon
```

## Technology Stack
- Python 3.11 / PyQt5 / uv
- Pulseq / PyPulseq
- ISMRMRD
- MRpro / PyTorch
- Julia / KomaMRI
- DICOM / pydicom

### Enable Simulation Mode
For development without physical MRI hardware, enable simulation before launching the console:

```bash
uv run --locked python - <<'PY'
from common.config import Configuration

cfg = Configuration.load_from_file()
cfg.hardware_simulation = "True"
cfg.save_to_file()
PY
```

The current MRpro GRE and Localizer adapters are intended for simulated acquisition data.

## License
This project is derived from [MRI4ALL Console](https://github.com/mri4all/console) and retains the GNU General Public License v3.0.
This software is under active development and is intended for research purposes only.