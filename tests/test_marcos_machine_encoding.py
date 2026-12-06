"""Offline regression of the original MaRCoS instruction packer (no sockets)."""
import ast
from pathlib import Path
import warnings

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "external/marcos_client"


@pytest.fixture(scope="module")
def machine():
    # The real production source, executed without importing the rest of MRI4ALL.
    source = ROOT / "marmachine.py"
    scope = {"__name__": "_offline_marmachine"}
    exec(compile(source.read_text(), str(source), "exec"), scope)
    return scope


@pytest.fixture(scope="module")
def compiler(machine):
    source = ROOT / "marcompile.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    # Use the real compiler, but omit its import of live scanner configuration.
    # Both removed import sites are checked, so an unfamiliar module fails closed.
    mm = [n for n in tree.body if isinstance(n, ast.ImportFrom)
          and n.module == "external.marcos_client.marmachine"]
    lc = [n for n in tree.body if isinstance(n, ast.Try)
          and any(isinstance(c, ast.ImportFrom)
                  and c.module == "external.marcos_client.local_config"
                  for c in n.body)]
    assert len(mm) == len(lc) == 1
    tree.body = [n for n in tree.body if n not in mm + lc]
    scope = dict(machine, __name__="_offline_marcompile", grad_board="gpa-fhdo")
    exec(compile(tree, str(source), "exec"), scope)
    return scope


@pytest.mark.parametrize("dtype", [int, np.uint8, np.uint16, np.uint32, np.int32, np.int64])
def test_instruction_b_small_scalar_types(machine, dtype):
    got = machine["instb"](dtype(16), dtype(7), dtype(0xab))
    assert int(got) == 0x900700ab


@pytest.mark.parametrize("dtype", [int, np.uint16, np.uint32, np.int32, np.int64])
def test_instruction_b_full_data_word(machine, dtype):
    assert int(machine["instb"](dtype(24), dtype(255), dtype(65535))) == 0x98ffffff


@pytest.mark.parametrize("dtype", [int, np.uint32, np.int32, np.int64])
def test_instruction_a_full_counter(machine, dtype):
    assert int(machine["insta"](dtype(2), dtype(0xffffff))) == 0x02ffffff


@pytest.mark.parametrize("args", [(25, 0, 0), (0, 256, 0), (0, -1, 0),
                                  (0, 0, 65536), (0, 0, -1)])
def test_instruction_b_existing_range_checks(machine, args):
    with pytest.raises(AssertionError):
        machine["instb"](*args)


@pytest.mark.parametrize("args", [(99, 0), (2, 0x1000000), (2, -1)])
def test_instruction_a_existing_range_checks(machine, args):
    with pytest.raises(AssertionError):
        machine["insta"](*args)


def test_no_float_coercion(machine):
    with pytest.raises(TypeError):
        machine["instb"](0, 0, 1.5)
    with pytest.raises(TypeError):
        machine["insta"](2, 1.5)


def initial_words(initial):
    # Independent literal reference for the original initialization word layout.
    return [0x80000000 | ((len(initial) - 1 - i) << 24) | (i << 16) | int(v)
            for i, v in enumerate(reversed(initial))]


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.int32, np.int64])
def test_combined_rx_control_masks_exact_words(compiler, dtype):
    initial = np.zeros(17, dtype=np.uint16)
    initial[16] = 0x8001
    # Combine two independent masked bits at t=100 and preserve all other bits.
    changes = [(100, 16, dtype(0x40), 0x40),
               (100, 16, dtype(0x80), 0x80),
               (120, 16, dtype(0x100), 0x100),
               (140, 16, dtype(0), 0x40),
               (160, 16, dtype(0), 0x100)]
    got = compiler["cl2bin"](changes, [], initial)
    expected = initial_words(initial) + [
        0x02000060, 0x900080c1,
        0x02000010, 0x900081c1,
        0x02000010, 0x90008181,
        0x02000010, 0x90008081,
        0x01000000,
    ]
    assert [int(w) for w in got] == expected


def test_overlapping_conflicting_updates_still_rejected(compiler):
    # Two distinct assignments to the same bit at the same tick remain invalid.
    changes = [(100, 16, np.uint16(0x40), 0x40),
               (100, 16, np.uint16(0), 0x40)]
    with pytest.raises(AssertionError, match="two values at once"):
        compiler["cl2bin"](changes, [], np.zeros(17, dtype=np.uint16))


def test_dict_to_machine_code_exact_words(compiler):
    # Actual full dict2bin path, including RX, TX I/Q, and packed GPA-FHDO DAC words.
    def event(t, v, dtype):
        return np.array([t], dtype=np.int64), np.array([v], dtype=dtype)
    initial = np.zeros(17, dtype=np.uint16)
    sd = {"rx0_rst_n": event(100, 1, np.int32),
          "tx0_i": event(200, 0xfffe, np.uint16),
          "tx0_q": event(220, 0x1234, np.uint16),
          "fhdo_vy": event(300, 0x02098123, np.uint32),
          "rx0_en": event(400, 1, np.int32),
          "tx_gate": event(500, 1, np.int32)}
    got = compiler["dict2bin"](sd, initial, np.zeros(17, dtype=np.int32))
    expected = initial_words(initial) + [
        0x02000060, 0x90000040,
        0x02000060, 0x8500fffe,
        0x02000010, 0x86001234,
        0x0200004b, 0x81018123, 0x82000209,
        0x02000060, 0x90000140,
        0x02000060, 0x8f000001,
        0x01000000,
    ]
    assert [int(w) for w in got] == expected


def test_ocra1_broadcast_mask_uses_integral_word(compiler):
    # Exercise the other explicit negative-mask operation. Do not change
    # the existing OCRA1 timing/broadcast algorithm.
    previous = compiler["grad_board"]
    compiler["grad_board"] = "ocra1"
    try:
        grad = [(200, 2, np.uint32(0x0110), 0xffff),
                (200, 1, np.uint32(0x0100), 0xffff),
                (200, 2, np.uint32(0x0310), 0xffff),
                (200, 1, np.uint32(0x0200), 0xffff)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            words = compiler["cl2bin"]([], grad, np.zeros(17, dtype=np.uint16))
        msb_words = [int(w) & 0xffff for w in words[17:]
                     if (int(w) >> 24) == 0x82]
        assert 0x0210 in msb_words
        assert 0x0310 not in msb_words
        assert 0x0110 in msb_words
        assert int(words[-1]) == 0x01000000
    finally:
        compiler["grad_board"] = previous
