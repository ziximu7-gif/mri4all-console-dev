"""Offline tests for the PyPulseqPP native adapter."""
import inspect
from pathlib import Path

import pytest

from sequence_backend import parameter_schema as typed
from sequence_backend import pypulseqpp_adapter as adapter


def test_catalog_contains_the_pinned_28_sequences():
    names = adapter.list_sequences()
    assert len(names) == 28
    assert "gre2D_sequence" in names
    assert "epi2D_sequence" in names
    assert "zte3D_sequence" in names


def test_official_parameter_schema_preserves_types_and_auto():
    gre = adapter.describe("gre2D_sequence")
    by_id = {row["id"]: row for row in gre["parameters"]}
    assert by_id["fov_x"]["type"] == "number"
    assert by_id["n_x"]["type"] == "integer"
    if "excitation" in by_id:
        assert by_id["excitation"]["type"] == "string"
    epi = adapter.describe("epi2D_sequence")
    epi_rows = {row["id"]: row for row in epi["parameters"]}
    assert epi_rows["te"]["optional"] is True
    assert epi_rows["te"]["default"] is None
    assert typed.select_values(epi["parameters"], {})["te"] is None
    assert epi_rows["volume_output"]["type"] == "boolean"


def test_parameter_schema_bool_string_choices_and_auto():
    rows = [
        typed.field("enabled", "Enabled", "", True, kind="boolean"),
        typed.field("mode", "Mode", "", "none", kind="string",
                    choices=("none", "retrospective", "prospective")),
        typed.field("te", "TE", "s", None, kind="number", optional=True,
                    display_unit="ms", display_scale=1000),
    ]
    values = typed.select_values(rows, {})
    assert values == {"enabled": True, "mode": "none", "te": None}
    assert typed.parse_display(rows[0], "false") is False
    assert typed.parse_display(rows[1], "prospective") == "prospective"
    assert typed.parse_display(rows[2], "Auto") is None
    assert typed.parse_display(rows[2], "8") == pytest.approx(0.008)
    with pytest.raises(Exception):
        typed.parse_display(rows[1], "unknown")


def test_native_gre_generation_creates_a_valid_pulseq_file(tmp_path):
    pytest.importorskip("pypulseqpp")
    output = tmp_path / "gre2d.seq"
    report = adapter.generate(
        "gre2D_sequence",
        {"n_x": 32, "n_y": 16, "n_slices": 1, "n_dummy": 0, "tr": None},
        output,
    )
    assert output.is_file()
    assert report["entry_kind"] == "pypulseqpp_native"
    assert report["sequence_return_kind"] == "single"
    assert report["files"][0]["name"] == output.name
    assert report["verification"]["pulseq_format_timing"] == "passed"
    assert report["verification"]["hardware"] == "not_checked"


def test_sequence_chain_return_annotation_is_discovered():
    descriptor = adapter.describe("bssfp3D_sequence")
    assert "list" in descriptor["return_annotation"]
