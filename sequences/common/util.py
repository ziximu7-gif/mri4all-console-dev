"""Backward-compatible access to the shared sequence acquisition config."""

from common.sequence_config import (
    Config,
    configCreator,
    path,
    reading_json_parameter,
    writing_json_parameter,
)

__all__ = [
    "Config",
    "configCreator",
    "path",
    "reading_json_parameter",
    "writing_json_parameter",
]
