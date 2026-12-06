"""Reproduce the two sequences packages colliding in the generated FID worker.

Uses the reviewed compiler and simulated wire. Stub only the already-verified
Pulseq lowering step so the regression does not need PyPulseq or Qt.
"""
import hashlib
from pathlib import Path
import subprocess
import sys

from sequence_backend import t510_fid as recipe
from services.acq import t510_rf_scope as bridge


def test_generated_worker_keeps_t510_sequences_namespace(tmp_path):
    root = tmp_path / 'console'
    (root / 'sequences').mkdir(parents=True)
    (root / 'sequences/__init__.py').write_text(
        'raise RuntimeError("Wrong MRI4ALL sequences package imported")\n', encoding='utf-8')
    (root / 'sequence_backend').mkdir()
    (root / 'sequence_backend/t510_fid.py').write_text(
        f'ORIGIN = {recipe.ORIGIN!r}\nRF_US = {recipe.RF_US!r}\nRF_HZ = {recipe.RF_HZ!r}\n'
        f'def lower_bytes(content):\n    assert content == b"test-only-lowering-input"\n'
        f'    return {recipe.encode_legacy(10, 100, 160)!r}\n', encoding='utf-8')
    source = tmp_path / 'execution.seq'
    source.write_bytes(b'test-only-lowering-input')
    stage = tmp_path / 'stage'
    stage.mkdir()
    code = r'''
import hashlib, json, socket, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import t510_rf_scope as b
import t510_rf_scope_worker as w
package, root, source, stage = map(Path, sys.argv[2:])
b.CONSOLE = root
with patch.object(socket, 'create_connection', side_effect=AssertionError('unexpected board access')):
    w.execute(package, source, stage, source.parent/'STOP', 'simulate',
              generated=True, source_sha=hashlib.sha256(source.read_bytes()).hexdigest())
assert str(root) not in sys.path
from sequences import make_cartesian_gre
assert Path(make_cartesian_gre.__file__).resolve().is_relative_to(package.resolve())
rx, meta = b.read_capture(stage/'capture.npz', stage/'machine_code.bin', 'simulate')
assert rx.shape == (8,512)
assert meta['simulation_model'] == 'synthetic_channel_pattern'
assert meta['program_sha256'] == b.GENERATED_PROGRAM_SHA
assert meta['execution_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
'''
    p = subprocess.run([sys.executable, '-I', '-B', '-c', code,
                        str(bridge.WORKER.parent), str(bridge.check_package().resolve()),
                        str(root), str(source), str(stage)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stdout + '\n' + p.stderr
