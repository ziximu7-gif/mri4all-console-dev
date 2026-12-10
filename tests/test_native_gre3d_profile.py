"""4.4c2a correction: use the upstream PyPulseqPP GRE 3D generator."""
import numpy as np
import pytest

from sequence_backend.pypulseqpp_adapter import (
    NATIVE_GRE3D_DEFAULTS, NATIVE_GRE3D_LABEL_PROFILE, NATIVE_GRE3D_PROFILE,
    describe, generate,
)
from sequence_backend.library import SequenceLibrary
from sequence_backend.trajectory import VOLUME_GRID_ATOL, audit_cartesian_volume_grid


def test_official_gre3d_profile_defaults_are_pinned():
    schema = describe("gre3D_sequence")
    values = {row["id"]: row["default"] for row in schema["parameters"]}
    assert schema["default_profile"] == NATIVE_GRE3D_PROFILE
    assert values == NATIVE_GRE3D_DEFAULTS


def test_sequence_library_import_uses_official_gre3d_profile_defaults(tmp_path):
    library = SequenceLibrary(tmp_path / "library")
    entry = library.import_native("gre3D_sequence")
    assert entry["sequence_name"] == "gre3D_sequence"
    assert entry["default_parameter_values"] == NATIVE_GRE3D_DEFAULTS
    assert entry["default_generation"]["volume_profile"]["profile"] == NATIVE_GRE3D_PROFILE
    assert entry["default_generation"]["files"][0]["pulseq_format"] == "1.5.1"


def test_official_gre3d_generator_passes_existing_volume_audits(tmp_path):
    from services.acq.pulseq_backend import audit_volume_preview

    execution = tmp_path / "official-gre3d.seq"
    report = generate("gre3D_sequence", {}, execution)
    assert report["sequence_name"] == "gre3D_sequence"
    assert report["files"][0]["pulseq_format"] == "1.5.1"
    assert report["volume_profile"]["profile"] == NATIVE_GRE3D_PROFILE
    assert report["volume_profile"]["queue_admission"] == "not_enabled"

    context, events, slab = audit_volume_preview(execution)
    grid = context["validation"]["volume_grid"]
    assert grid["status"] == "passed_volume_grid_only"
    assert grid["readout_center_convention"] == "symmetric_center"
    assert grid["label_profile"] == NATIVE_GRE3D_LABEL_PROFILE
    assert len(events.block_ids) == 128
    assert len(events.rf_block_ids) == len(events.block_ids)
    assert set(events.labels) == {"LIN", "PAR", "SEG", "IMA", "ONCE"}
    np.testing.assert_array_equal(events.labels["SEG"], np.ones(128, dtype=int))
    np.testing.assert_array_equal(events.labels["IMA"], np.zeros(128, dtype=int))
    np.testing.assert_array_equal(events.labels["ONCE"], np.zeros(128, dtype=int))
    assert max(grid["max_error_normalized"]) <= VOLUME_GRID_ATOL
    assert slab["status"] == "passed_offline_rf_geometry"


def _symmetric_grid(nx=16, ny=4, nz=2):
    fov = np.array([0.044, 0.040, 0.036])
    pairs = [(par, lin) for par in range(nz) for lin in range(ny)]
    k = []
    for par, lin in pairs:
        read = (np.arange(nx, dtype=float) - (nx - 1) / 2.0) / fov[0]
        phase = np.full(nx, (lin - ny // 2) / fov[1])
        part = np.full(nx, (par - nz // 2) / fov[2])
        k.extend(np.column_stack((read, phase, part)))
    labels = {
        "LIN": np.array([lin for par, lin in pairs]),
        "PAR": np.array([par for par, lin in pairs]),
        "SEG": np.ones(ny * nz, dtype=int),
        "IMA": np.zeros(ny * nz, dtype=int),
        "ONCE": np.zeros(ny * nz, dtype=int),
    }
    return nx, ny, nz, fov, np.asarray(k), labels


def test_symmetric_grid_and_official_label_contract():
    nx, ny, nz, fov, k, labels = _symmetric_grid()
    result = audit_cartesian_volume_grid(
        counts=np.full(ny * nz, nx), labels=labels, k_scanner=k,
        sample_times_s=np.arange(nx * ny * nz, dtype=float) * 20e-6,
        encoded_matrix=[nx, ny, nz], encoded_fov_m=fov, dwell_s=20e-6,
        readout_center_convention="symmetric_center",
        label_profile=NATIVE_GRE3D_LABEL_PROFILE,
    )
    assert result["status"] == "passed_volume_grid_only"
    assert max(result["max_error_normalized"]) < 1e-12


def test_symmetric_grid_rejects_changed_native_label():
    nx, ny, nz, fov, k, labels = _symmetric_grid(nx=16, ny=2, nz=2)
    labels["IMA"][0] = 1
    with pytest.raises(ValueError, match="Native GRE 3D label"):
        audit_cartesian_volume_grid(
            counts=np.full(ny * nz, nx), labels=labels, k_scanner=k,
            sample_times_s=np.arange(nx * ny * nz, dtype=float) * 20e-6,
            encoded_matrix=[nx, ny, nz], encoded_fov_m=fov, dwell_s=20e-6,
            readout_center_convention="symmetric_center",
            label_profile=NATIVE_GRE3D_LABEL_PROFILE,
        )


def test_non_profile_gre3d_does_not_receive_volume_marker(tmp_path):
    execution = tmp_path / "accelerated-gre3d.seq"
    report = generate("gre3D_sequence", {"ry": 2}, execution)
    assert report["volume_profile"] is None
    assert "MRI4ALLNativeProfile" not in report["files"][0]["definitions"]
