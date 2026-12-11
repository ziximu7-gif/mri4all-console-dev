"""Regression tests for the adjustment-config / sequence-registry import cycle."""

import os
from pathlib import Path
import subprocess
import sys


def test_adjustment_config_import_does_not_eagerly_import_sequences():
    repo_root = Path(__file__).resolve().parents[1]
    code = r'''
import sys
import tempfile
from pathlib import Path

import common.runtime as runtime
runtime.base_path = tempfile.mkdtemp(prefix="mri4all-config-import-")
Path(runtime.base_path, "config").mkdir(parents=True, exist_ok=True)

import external.seq.adjustments_acq.config as cfg
assert cfg.LARMOR_FREQ == 400.0
assert "sequences" not in sys.modules, "config import eagerly loaded sequence registry"

# The registry can subsequently import all adjustment modules with cfg complete.
import sequences
assert sequences.SequenceBase is not None
'''
    env = dict(os.environ)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
