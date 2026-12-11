"""Shared acquisition configuration without importing the sequences package.

The old implementation lived under sequences.common.util. Importing that
submodule first executes sequences/__init__.py, which eagerly imports every
sequence. Adjustment modules import this configuration while the sequence
registry is being built, creating a circular import. Keep the models and JSON
loader in common so hardware/calibration configuration is independent of the
sequence registry.
"""

import json
from pathlib import Path
from typing import List

from pydantic import BaseModel

from common import runtime


class RfParameters(BaseModel):
    larmor_frequency_MHz: float = 400.0
    rf_maximum_amplitude_Hze: float = 7661.29
    rf_pi2_fraction: float = 0.6744


class GradientsParameters(BaseModel):
    gx_maximum: float = 8000000.0
    gy_maximum: float = 9000000.0
    gz_maximum: float = 10000000.0


class ShimParameters(BaseModel):
    shim_x: float = 0.0
    shim_y: float = 0.0
    shim_z: float = 0.0
    shim_mc: List[float] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]


class MarcosParameters(BaseModel):
    port: int = 11111
    fpga_clock_frequency_MHz: float = 122.8
    gradient_board_type: str = "gpa-fhdo"
    gpa_fhdo_current_per_volt: float = 2.5
    flocra_pulseq_path: str = "./external/flocra_pulseq"


class Config(BaseModel):
    rf_parameters: RfParameters
    gradients_parameters: GradientsParameters
    shim_parameters: ShimParameters
    marcos_parameters: MarcosParameters


path = Path(runtime.get_base_path()) / "config/config_acq.json"


def configCreator():
    return Config(
        rf_parameters=RfParameters(),
        gradients_parameters=GradientsParameters(),
        shim_parameters=ShimParameters(),
        marcos_parameters=MarcosParameters(),
    )


def reading_json_parameter():
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        configuration_data = configCreator()
        path.write_text(
            json.dumps(configuration_data.model_dump(mode="json"), indent=4),
            encoding="utf-8",
        )

    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    return Config(**data)


def writing_json_parameter(config_data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(config_data.model_dump(mode="json"), indent=4))
        out_file.flush()
