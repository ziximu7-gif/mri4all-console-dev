"""Backward-compatible exports for the shared acquisition configuration models.

The implementation lives in common.sequence_config so importing the MaRCoS
configuration does not have to import the sequences package.
"""

from common.sequence_config import (
    Config,
    GradientsParameters,
    MarcosParameters,
    RfParameters,
    ShimParameters,
    configCreator,
    path,
)

__all__ = [
    "Config",
    "GradientsParameters",
    "MarcosParameters",
    "RfParameters",
    "ShimParameters",
    "configCreator",
    "path",
]
