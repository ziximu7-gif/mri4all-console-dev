"""Offline GPA-FHDO packing regression; never instantiate a hardware client."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def pack():
    # Execute the actual production method in isolation, not a copied formula.
    # Avoid importing local_config or calling GPAFHDO.__init__ (hardware setup).
    source = Path(__file__).resolve().parents[1] / "external/marcos_client/grad_board.py"
    module = ast.parse(source.read_text(), filename=str(source))
    cls, = [n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "GPAFHDO"]
    method, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "float2bin"]
    isolated = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    scope = {"np": np}
    exec(compile(isolated, str(source), "exec"), scope)
    return scope["float2bin"]


@pytest.mark.parametrize("channel", range(4))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_word_and_dtype(pack, channel, dtype):
    values = np.array([-1., -.75, -.25, 0., .25, .75, 1.], dtype=dtype)
    got = pack(SimpleNamespace(), values, channel)
    dac = np.round(32767.51 * (values + 1)).astype(np.uint16)
    expected = np.array([int(x) | 0x80000 | (channel << 16) | (channel << 25)
                         for x in dac], dtype=np.uint32)
    assert got.dtype == np.uint32
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(got & np.uint32(0xffff), dac.astype(np.uint32))
    assert int(got[0]) & 0xffff == 0
    assert int(got[-1]) & 0xffff == 0xffff
    assert int(got[3]) & 0xffff == 0x8000


@pytest.mark.parametrize("channel", range(4))
def test_scalar_word(pack, channel):
    got = pack(SimpleNamespace(), 0.0, channel)
    assert np.asarray(got).dtype == np.uint32
    assert int(got) == 0x8000 | 0x80000 | (channel << 16) | (channel << 25)


def test_calibration_path_unchanged(pack):
    values = np.array([-.5, 0., .5])
    calls = []
    def apply_cal(data, channel):
        calls.append(channel)
        np.testing.assert_array_equal(data, values)
        return data / 2
    got = pack(SimpleNamespace(apply_cal=apply_cal), values, 2, cal=True)
    assert calls == [2]
    np.testing.assert_array_equal(got, pack(SimpleNamespace(), values / 2, 2))
