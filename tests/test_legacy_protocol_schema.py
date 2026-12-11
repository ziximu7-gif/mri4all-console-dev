from pathlib import Path

import pytest

from sequence_backend.legacy_protocol_schema import (
    build_legacy_inventory,
    describe_legacy_sequence,
    list_legacy_sequences,
)
from sequence_backend.legacy_parameter_adapter import (
    describe_gre3d_mapping,
    map_gre3d_legacy_values,
    LegacyMappingIncomplete,
)


SEQUENCE_ROOT = Path(__file__).resolve().parents[1] / "sequences"


def _gre3d_schema():
    return describe_legacy_sequence("gre_3D", sequence_root=SEQUENCE_ROOT)


def _native_gre3d_schema():
    rows = []
    values = [
        ("fov_x", "number", 0.044, "m", False, []),
        ("fov_y", "number", 0.040, "m", False, []),
        ("fov_z", "number", 0.036, "m", False, []),
        ("n_x", "integer", 16, "", False, []),
        ("n_y", "integer", 16, "", False, []),
        ("n_z", "integer", 8, "", False, []),
        ("flip_angle_deg", "number", 5.0, "degrees", False, []),
        ("te", "number", 0.010, "s", True, []),
        ("tr", "number", 0.030, "s", True, []),
        ("readout_bandwidth_hz", "number", 125000.0, "Hz", False, []),
        ("ry", "integer", 1, "", False, []),
        ("rz", "integer", 1, "", False, []),
        ("caipi_shift", "integer", 0, "", False, []),
        ("partial_fourier_x", "number", 1.0, "", False, []),
        ("partial_fourier_y", "number", 1.0, "", False, []),
        ("partial_fourier_z", "number", 1.0, "", False, []),
        ("n_dummy", "integer", 0, "", True, []),
        ("excitation", "string", "slab", "", False, ["slab", "nonselective", "spsp"]),
        ("readout_oversampling", "number", 1.0, "", False, []),
        ("n_acs_y", "integer", 0, "", False, []),
        ("n_acs_z", "integer", 0, "", False, []),
        ("elliptical_sampling", "boolean", False, "", False, []),
        ("elliptical_acs", "boolean", False, "", False, []),
        ("wave", "string", "both", "", False, ["phase", "partition", "both"]),
        ("wave_cycles", "integer", 8, "", False, []),
        ("wave_amplitude", "number", 0.0, "T/m", False, []),
    ]
    for key, kind, default, unit, optional, choices in values:
        rows.append({
            "id": key, "name": key, "type": kind, "default": default,
            "unit": unit, "min": None, "max": None, "editable": True,
            "optional": optional, "choices": choices,
        })
    return {
        "schema_version": 2,
        "provider": "pypulseqpp",
        "provider_version": "0.0.58",
        "sequence_name": "gre3D_sequence",
        "parameters": rows,
    }


def test_inventory_discovers_legacy_sequences_without_qt_runtime():
    names = list_legacy_sequences(sequence_root=SEQUENCE_ROOT)
    assert "gre_3D" in names
    assert "se_2D" in names
    assert "tse_3D" in names
    assert len(names) >= 15


def test_gre3d_schema_preserves_original_parameters_and_defaults():
    schema = _gre3d_schema()
    rows = {row["id"]: row for row in schema["parameters"]}

    assert schema["readable_name"] == "3D Gradient Echo"
    assert rows["TE"]["default"] == 0
    assert rows["TR"]["default"] == 1000
    assert rows["FA"]["default"] == 20
    assert rows["FOV"]["default"] == 15
    assert rows["FOV"]["unit"] == "cm"
    assert rows["BW"]["unit"] == "Hz"
    assert rows["orientation"]["choices"] == ["Axial", "Coronal", "Sagittal"]
    assert rows["ordering"]["choices"] == ["center_out", "linear_up"]
    assert rows["readout_direction"]["choices"] == ["Horizontal", "Vertical"]
    assert rows["FOV"]["compile_mode"] == "generator"
    assert rows["orientation"]["compile_mode"] == "geometry"
    assert rows["TR"]["compile_mode"] == "generator"


def test_gre3d_schema_captures_planning_controls_and_hidden_default():
    schema = _gre3d_schema()
    controls = {row["name"]: row for row in schema["auxiliary_controls"]}
    internal = {row["id"]: row for row in schema["internal_parameters"]}

    assert "PlanningPositionX_Value" in controls
    assert "PlanningFOVRead_Value" in controls
    assert "PlanningRotation_Value" in controls
    assert controls["PlanningRotation_Value"]["type"] == "display"
    assert internal["dummy_shots"]["default"] == 20


def test_localizer_hidden_orientation_is_not_mistaken_for_editable():
    schema = describe_legacy_sequence("localizer", sequence_root=SEQUENCE_ROOT)
    orientation = next(row for row in schema["parameters"] if row["id"] == "Orientation")
    assert orientation["ui_exposed"] is False
    assert orientation["ui_hidden"] is True
    assert orientation["widget_name"] == "Orientation_ComboBox"


def test_missing_default_is_recovered_from_legacy_class_attribute():
    schema = describe_legacy_sequence("se_1D", sequence_root=SEQUENCE_ROOT)
    debug_plot = next(row for row in schema["parameters"] if row["id"] == "debug_plot")
    assert debug_plot["default"] is True
    assert debug_plot["default_known"] is True
    assert debug_plot["ui_exposed"] is False


def test_inventory_contains_all_schema_records():
    inventory = build_legacy_inventory(sequence_root=SEQUENCE_ROOT)
    assert inventory["sequence_count"] == len(inventory["sequences"])
    assert inventory["schema_kind"] == "mri4all_legacy_protocol_inventory"


def test_gre3d_mapping_plan_does_not_claim_unverified_compatibility():
    legacy = _gre3d_schema()
    native_schema = _native_gre3d_schema()
    plan = describe_gre3d_mapping(legacy, native_schema=native_schema)
    rows = {row["legacy_id"]: row for row in plan["parameters"]}

    assert rows["TE"]["status"] == "conditional"
    assert rows["TR"]["status"] == "candidate"
    assert rows["FOV"]["status"] == "derived_candidate"
    assert rows["NSA"]["status"] == "requires_acquisition_backend"
    assert rows["orientation"]["status"] == "geometry_adapter_required"
    assert rows["dummy_shots"]["status"] == "candidate"
    assert rows["Planning Geometry"]["targets"] == ["excitation"]
    assert "excitation" not in {row["id"] for row in plan["native_only_parameters"]}
    assert "ry" in {row["id"] for row in plan["native_only_parameters"]}
    assert plan["ready_for_generation"] is False


def test_gre3d_value_mapping_is_partial_and_keeps_unresolved_parameters():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    native_ids = {
        "te", "tr", "flip_angle_deg", "readout_bandwidth_hz",
        "fov_x", "fov_y", "fov_z", "n_x", "n_y", "n_z",
        "readout_oversampling", "n_dummy", "excitation",
    }

    result = map_gre3d_legacy_values(values, native_parameter_ids=native_ids)

    assert result["generator_values"]["te"] is None
    assert result["generator_values"]["tr"] == 1.0
    assert result["generator_values"]["flip_angle_deg"] == 20.0
    assert result["generator_values"]["fov_x"] == pytest.approx(0.15)
    assert result["generator_values"]["fov_z"] == pytest.approx(0.075)
    assert any(row["legacy_id"] == "NSA" for row in result["unresolved"])
    assert any(row["legacy_id"] == "ordering" for row in result["unresolved"])
    assert any(row["legacy_id"] == "TE" for row in result["verification_required"])
    assert result["generator_values"]["n_x"] == 32
    assert result["generator_values"]["n_y"] == 32
    assert result["generator_values"]["n_z"] == 8
    assert result["generator_values"]["readout_oversampling"] == 2.0
    assert result["generator_values"]["n_dummy"] == 20
    assert result["generator_values"]["excitation"] == "nonselective"
    assert result["ready_for_generation"] is False
    assert result["execution_authorized"] is False


def test_gre3d_value_mapping_converts_nonzero_te_and_planned_fov():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    values["TE"] = 15
    native_ids = {
        "te", "tr", "flip_angle_deg", "readout_bandwidth_hz",
        "fov_x", "fov_y", "fov_z", "n_x", "n_y", "n_z",
    }

    result = map_gre3d_legacy_values(
        values,
        native_parameter_ids=native_ids,
        planned_fov_m=[0.18, 0.16, 0.04],
    )

    assert result["generator_values"]["te"] == pytest.approx(0.015)
    assert result["generator_values"]["fov_x"] == pytest.approx(0.18)
    assert result["generator_values"]["fov_y"] == pytest.approx(0.16)
    assert result["generator_values"]["fov_z"] == pytest.approx(0.04)


def test_gre3d_native_schema_mapping_preserves_legacy_gui_semantics():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    result = map_gre3d_legacy_values(
        values,
        native_schema=_native_gre3d_schema(),
        dummy_shots=legacy["internal_parameters"][0]["default"],
    )

    native = result["generator_values"]
    assert native["te"] is None
    assert native["tr"] == 1.0
    assert native["flip_angle_deg"] == 20.0
    assert native["readout_bandwidth_hz"] == 32000.0
    assert (native["fov_x"], native["fov_y"], native["fov_z"]) == pytest.approx(
        (0.15, 0.15, 0.075)
    )
    assert (native["n_x"], native["n_y"], native["n_z"]) == (32, 32, 8)
    assert native["readout_oversampling"] == 2.0
    assert native["n_dummy"] == 20
    assert native["excitation"] == "nonselective"
    assert result["acquisition_options"]["averages"] == 1
    assert result["native_volume_profile_eligible"] is False
    assert any("n_dummy=0" in item for item in result["native_volume_profile_blockers"])
    assert any("readout_oversampling=1.0" in item for item in result["native_volume_profile_blockers"])
    assert result["offline_candidate_generation"] is True
    assert result["execution_authorized"] is False


def test_planned_gre3d_mapping_selects_slab_excitation_and_planned_fov():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    result = map_gre3d_legacy_values(
        values,
        native_schema=_native_gre3d_schema(),
        planned_fov_m=[0.18, 0.16, 0.04],
        logical_to_scanner=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        planned_center_logical_m=[0.0, 0.0, 0.0],
    )

    native = result["generator_values"]
    assert (native["fov_x"], native["fov_y"], native["fov_z"]) == pytest.approx(
        (0.18, 0.16, 0.04)
    )
    assert native["excitation"] == "slab"
    assert result["geometry"]["requires_gradient_transform"] is False
    assert result["geometry"]["requires_positioning"] is False


def test_non_axial_orientation_is_reported_as_unapplied_geometry():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    values["orientation"] = "Coronal"
    result = map_gre3d_legacy_values(
        values, native_schema=_native_gre3d_schema()
    )

    assert result["geometry"]["requires_gradient_transform"] is True
    assert any(row["legacy_id"] == "orientation/readout_direction"
               for row in result["unresolved"])
    assert result["ready_for_generation"] is False


def test_gre3d_value_mapping_rejects_missing_or_invalid_values():
    legacy = _gre3d_schema()
    values = {row["id"]: row["default"] for row in legacy["parameters"]}
    native_ids = {
        "te", "tr", "flip_angle_deg", "readout_bandwidth_hz",
        "fov_x", "fov_y", "fov_z",
    }

    with pytest.raises(LegacyMappingIncomplete):
        map_gre3d_legacy_values(
            {key: value for key, value in values.items() if key != "NSA"},
            native_parameter_ids=native_ids,
        )

    values["FOV"] = 0
    with pytest.raises(LegacyMappingIncomplete):
        map_gre3d_legacy_values(values, native_parameter_ids=native_ids)
