"""Internal metadata contract for the initial full Cartesian profile.

Values are *claims* extracted from the source, not a physical or scanner approval.
XYZ here means logical read, phase, partition. It does not assert scanner XYZ.
"""
from dataclasses import dataclass

PROFILE = 'cartesian_full_single_echo_v1'


@dataclass(frozen=True)
class CartesianMetadata:
    recon_matrix: tuple[int, int, int]
    encoded_matrix: tuple[int, int, int]
    recon_fov_m: tuple[float, float, float]
    encoded_fov_m: tuple[float, float, float]
    readout_oversampling_factor: float
    trajectory_type: str
    te_s: float
    tr_s: float
    center_sample: int
    center_line: int
    center_partition: int
    source_fields: dict[str, str]
