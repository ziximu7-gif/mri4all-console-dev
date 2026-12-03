"""Phase B1: OFFLINE-only Localizer gradient-rotation Pulseq tests.

Deliberately call the generator directly. Acquisition and UI guards remain
unchanged, so passing these tests does not authorize scanner operation.
Tests inspect re-read .seq artifacts, not just intermediate NumPy matrices.
"""

from types import SimpleNamespace

import numpy as np
import pypulseq as pp
import pytest

from common.geometry import (
    orientation_channels,
    orientation_encoding_matrix,
    planning_euler_to_matrix,
)
from sequences.common import make_se_2D
from sequences.common.localizer_geometry import resolve_localizer_prescriptions


ORIENTATIONS = ("Axial", "Coronal", "Sagittal")
AXES = "xyz"


def _inputs(orientation, matrix=None):
    params = {
        "TE": 20,
        "TR": 3000,
        "NSA": 1,
        "FOV": 20,
        "Slice_Thickness": 10.0,
        "Orientation": orientation,
        "Base_Resolution": 8,
        "BW": 32000,
        "view_traj": False,
    }
    if matrix is not None:
        params["logical_to_scanner"] = matrix
    return params


def _run(tmp_path, orientation, matrix=None, *, name=None, check_timing=True):
    filename = tmp_path / f"{name or orientation}.seq"
    result = make_se_2D.pypulseq_se2D(
        inputs=_inputs(orientation, matrix),
        check_timing=check_timing,
        output_file=str(filename),
        output_folder=str(tmp_path),
    )
    assert result is True
    assert filename.exists()
    seq = pp.Sequence()
    seq.read(str(filename))
    return seq


def _adc_block(seq):
    blocks = [
        seq.get_block(i)
        for i in range(1, len(seq.dict_block_events) + 1)
        if hasattr(seq.get_block(i), "adc")
    ]
    assert len(blocks) == 8
    assert all(block.adc.num_samples == 8 for block in blocks)
    return blocks[0]


def _gradient_amplitudes(block):
    return np.array([
        getattr(block, f"g{axis}").amplitude
        if hasattr(block, f"g{axis}") else 0.0
        for axis in AXES
    ], dtype=float)


def _seq_serialized(values):
    """Reproduce the .seq writer's ``%12g`` gradient amplitude precision.

    ``pypulseq/Sequence/write_seq.py`` stores gradient amplitudes with
    six significant digits, so a re-read amplitude can never match the
    in-memory float more closely than that quantization. Comparing
    against the quantized value keeps the assertion exact instead of
    loosening the tolerance until the test stops meaning anything.
    """
    return np.array([
        float(f"{value:12g}") for value in np.atleast_1d(values)
    ], dtype=float)


def _expected_matrix(orientation, angles):
    return (
        planning_euler_to_matrix(*angles)
        @ orientation_encoding_matrix(orientation)
    )


def _assert_echo_timing(seq, te_ms=20):
    elapsed = 0.0
    excitation = None
    refocusing = None
    adc_center = None
    for i in range(1, len(seq.dict_block_events) + 1):
        block = seq.get_block(i)
        if hasattr(block, "rf"):
            center = elapsed + block.rf.delay + pp.calc_rf_center(block.rf)[0]
            if excitation is None:
                excitation = center
            elif refocusing is None:
                refocusing = center
        if hasattr(block, "adc") and adc_center is None:
            adc_center = (
                elapsed + block.adc.delay
                + 0.5 * block.adc.num_samples * block.adc.dwell
            )
        if adc_center is not None:
            break
        duration = pp.calc_duration(block)
        if isinstance(duration, np.ndarray):
            duration = float(np.max(duration))
        elapsed += float(duration)
    assert excitation is not None and refocusing is not None
    assert adc_center is not None
    tolerance = 2 * seq.grad_raster_time
    np.testing.assert_allclose(
        refocusing - excitation, te_ms / 2000, atol=tolerance
    )
    np.testing.assert_allclose(
        adc_center - refocusing, te_ms / 2000, atol=tolerance
    )


@pytest.mark.parametrize(
    "orientation,angles",
    [
        ("Axial", (20, 0, 0)),
        ("Coronal", (0, 0, 30)),
        ("Sagittal", (0, 25, 0)),
        ("Axial", (17, -24, 33)),
    ],
)
def test_oblique_slice_and_readout_axes_in_written_sequence(
    tmp_path, orientation, angles
):
    """All physical X/Y/Z amplitudes must match scanner M column vectors."""
    matrix = _expected_matrix(orientation, angles)
    baseline = _run(tmp_path, orientation, name=f"base_{orientation}")
    oblique = _run(tmp_path, orientation, matrix, name="oblique")

    ch_read, _, ch_slice = orientation_channels(orientation)
    base_excitation = getattr(baseline.get_block(1), f"g{ch_slice}")
    base_readout = getattr(_adc_block(baseline), f"g{ch_read}")
    excitation = oblique.get_block(1)
    assert hasattr(excitation, "rf")
    np.testing.assert_allclose(
        _gradient_amplitudes(excitation),
        _seq_serialized(matrix[:, 2] * base_excitation.amplitude),
        rtol=0,
        atol=1e-5,
    )
    readout = _adc_block(oblique)
    np.testing.assert_allclose(
        _gradient_amplitudes(readout),
        _seq_serialized(matrix[:, 0] * base_readout.amplitude),
        rtol=0,
        atol=1e-5,
    )
    ok, errors = oblique.check_timing()
    assert ok, errors
    _assert_echo_timing(oblique)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_explicit_identity_rotation_preserves_legacy_orientation(
    tmp_path, orientation
):
    matrix = orientation_encoding_matrix(orientation)
    baseline = _run(tmp_path, orientation, name=f"legacy_{orientation}")
    planned = _run(tmp_path, orientation, matrix, name=f"planned_{orientation}")
    np.testing.assert_allclose(
        _gradient_amplitudes(planned.get_block(1)),
        _gradient_amplitudes(baseline.get_block(1)),
        rtol=0, atol=1e-6,
    )
    np.testing.assert_allclose(
        _gradient_amplitudes(_adc_block(planned)),
        _gradient_amplitudes(_adc_block(baseline)),
        rtol=0, atol=1e-6,
    )
    assert planned.check_timing()[0]


def test_phase_a_prescription_matrix_feeds_b1(tmp_path):
    """Exercise the real Phase A resolver -> B1 input contract."""
    boxes = {}
    normalized = {
        "Axial": (1.0, 1.0, 0.05),
        "Coronal": (1.0, 0.05, 1.0),
        "Sagittal": (0.05, 1.0, 1.0),
    }
    rotations = {
        "Axial": (20.0, 0.0, 0.0),
        "Coronal": (0.0, 0.0, 30.0),
        "Sagittal": (0.0, 25.0, 0.0),
    }
    for orientation in ORIENTATIONS:
        sizes = normalized[orientation]
        angles = rotations[orientation]
        boxes[orientation] = {
            **{f"center_{axis}": 0.5 for axis in AXES},
            **{f"size_{axis}": size for axis, size in zip(AXES, sizes)},
            **{f"rotation_{axis}": angle for axis, angle in zip(AXES, angles)},
        }
    plan = {
        "version": 1,
        "coordinate_system": "scanner_xyz_v1",
        "source_localizer_id": "source-1",
        "reference_fov_mm": [200.0] * 3,
        "boxes": boxes,
    }
    task = SimpleNamespace(
        sequence="localizer",
        parameters={"FOV": 20, "Slice_Thickness": 10.0},
        other={"next_localizer": plan},
    )
    prescriptions = resolve_localizer_prescriptions(task)
    for orientation, prescription in prescriptions.items():
        matrix = prescription.encoding_geometry.logical_to_scanner
        np.testing.assert_allclose(
            matrix, _expected_matrix(orientation, rotations[orientation])
        )
        seq = _run(
            tmp_path, orientation, matrix, name=f"resolved_{orientation}"
        )
        assert seq.check_timing()[0]


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((3, 3)),
        np.diag([2.0, 1.0, 1.0]),
        np.ones((3, 2)),
        np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ],
)
def test_invalid_oblique_frame_rejected_without_writing(tmp_path, matrix):
    output = tmp_path / "invalid.seq"
    with pytest.raises(ValueError, match="logical_to_scanner"):
        make_se_2D.pypulseq_se2D(
            inputs=_inputs("Axial", matrix),
            check_timing=False,
            output_file=str(output),
            output_folder=str(tmp_path),
        )
    assert not output.exists()


def test_oblique_non_slice_selective_path_is_rejected(tmp_path):
    inputs = _inputs("Axial", np.eye(3))
    inputs.pop("Slice_Thickness")
    with pytest.raises(ValueError, match="Slice_Thickness"):
        make_se_2D.pypulseq_se2D(
            inputs=inputs,
            output_file=str(tmp_path / "missing_slice.seq"),
        )


def test_oblique_timing_failure_does_not_write_seq(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pp.Sequence,
        "check_timing",
        lambda self: (False, ["forced offline timing failure"]),
    )
    target = tmp_path / "unsafe.seq"
    result = make_se_2D.pypulseq_se2D(
        inputs=_inputs("Axial", np.eye(3)),
        check_timing=False,
        output_file=str(target),
        output_folder=str(tmp_path),
    )
    assert result is False
    assert not target.exists()
