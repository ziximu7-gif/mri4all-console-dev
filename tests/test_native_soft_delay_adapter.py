"""Request-policy tests and real, pinned-provider regressions for B3.1."""
import hashlib
import json

import numpy as np
import pytest

from sequence_backend import native_soft_delay as engine
from sequence_backend import native_soft_delay_poc as poc
from sequence_backend import native_soft_delay_probe as probe
from sequence_backend import parameter_schema as typed
from sequence_backend import pypulseqpp_adapter as native
from sequence_backend.registry import ImportRejected


@pytest.fixture
def control_schema(monkeypatch):
    """Use a small schema to exercise policy independently of the provider."""
    rows = [
        typed.field("tr", "tr", "s", 0.25, optional=True),
        typed.field("te", "te", "s", 0.008),
        typed.field("n_x", "n_x", "", 128, kind="integer"),
        typed.field("n_dummy", "n_dummy", "", None, kind="integer", optional=True),
    ]
    defaults = typed.select_values(rows, {})
    monkeypatch.setattr(native, "describe", lambda name: {"parameters": rows})
    monkeypatch.setattr(engine, "_DEFAULT_PARAMETER_SHA256", engine.parameter_fingerprint(defaults))
    return defaults


def test_probe_and_poc_share_the_production_implementation():
    assert probe._library_differences is engine.library_differences
    assert poc.inject_soft_delays is engine.inject_soft_delays
    assert poc.materialize_soft_delays is engine.materialize_soft_delays
    assert poc.write_materialized_sequence is engine.write_materialized_sequence


def test_capability_is_request_specific_and_does_not_generate(control_schema, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Capability lookup must not generate a sequence")

    monkeypatch.setattr(engine, "compile_gre2d", forbidden)
    monkeypatch.setattr(native, "generate", forbidden)
    result = native.get_capabilities("gre2D_sequence", {"tr": 0.251})
    assert result["soft_delay"]["status"] == "eligible_for_verification"
    assert result["soft_delay"]["requires_generator_reference"] is True
    assert result["parameter_modes"] == {
        "tr": "soft_delay", "te": "generator", "n_x": "generator", "n_dummy": "generator"
    }
    assert result["parameter_values"]["tr"] == 0.251
    assert result["hardware"] == "not_checked"


@pytest.mark.parametrize("name,overrides,reason", [
    ("se2D_sequence", {}, "No verified Native Soft Delay profile"),
    ("gre2D_sequence", {"te": 0.009}, "default generator configuration"),
    ("gre2D_sequence", {"n_x": 64}, "default generator configuration"),
    ("gre2D_sequence", {"n_dummy": 0}, "default generator configuration"),
    ("gre2D_sequence", {"tr": None}, "probe interval"),
    ("gre2D_sequence", {"tr": 0.249}, "probe interval"),
    ("gre2D_sequence", {"tr": 0.252}, "probe interval"),
    ("gre2D_sequence", {"tr": 0.25001}, "BlockDurationRaster"),
])
def test_unsupported_request_rejects_without_fallback(control_schema, monkeypatch, tmp_path,
                                                       name, overrides, reason):
    def forbidden(*args, **kwargs):
        pytest.fail("Unsupported request must not reach a compiler or fallback generator")

    monkeypatch.setattr(engine, "compile_gre2d", forbidden)
    monkeypatch.setattr(native, "generate", forbidden)
    result = native.get_capabilities(name, overrides)
    assert result["soft_delay"]["status"] == "not_enabled"
    assert reason in result["soft_delay"]["reason"]
    assert set(result["parameter_modes"].values()) == {"generator"}
    output = tmp_path / "not-published"
    with pytest.raises(ImportRejected, match=reason):
        native.prepare_soft_delay(name, overrides, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_default_parameter_fingerprint_and_provider_version_are_required(control_schema, monkeypatch):
    defaults = control_schema
    with pytest.raises(ImportRejected, match="provider version"):
        engine.resolve_profile(engine.SEQUENCE_NAME, defaults, defaults, "0.0.59")
    monkeypatch.setattr(engine, "_DEFAULT_PARAMETER_SHA256", "0" * 64)
    with pytest.raises(ImportRejected, match="defaults differ"):
        engine.resolve_profile(engine.SEQUENCE_NAME, defaults, defaults, native.PROVIDER_VERSION)


def test_compiler_failure_discards_private_stage(control_schema, monkeypatch, tmp_path):
    def fail(defaults, profile, stage):
        assert defaults == control_schema
        assert profile["target_tr_s"] == 0.251
        assert profile["mapping_count"] == 153
        (stage / "partial.seq").write_bytes(b"not an execution")
        raise ImportRejected("injected compilation failure")

    monkeypatch.setattr(engine, "compile_gre2d", fail)
    output = tmp_path / "result"
    with pytest.raises(ImportRejected, match="injected compilation failure"):
        native.prepare_soft_delay(engine.SEQUENCE_NAME, {"tr": 0.251}, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_not_overwritten(control_schema, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Existing destination must be rejected before compilation")

    monkeypatch.setattr(engine, "compile_gre2d", forbidden)
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(ImportRejected, match="new output directory"):
        native.prepare_soft_delay(engine.SEQUENCE_NAME, {}, output)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_cli_capabilities_uses_typed_overrides(control_schema, capsys):
    assert native.main(["capabilities", engine.SEQUENCE_NAME, "--set", "tr=0.251"]) == 0
    assert json.loads(capsys.readouterr().out)["soft_delay"]["status"] == "eligible_for_verification"


@pytest.mark.parametrize("target_tr", [0.25, 0.2505, 0.251])
def test_installed_provider_compiles_and_reloads_both_files(tmp_path, target_tr):
    """No mocks or skips: run the eight-stage compiler with installed 0.0.58."""
    ppp = native.provider()
    output = tmp_path / "compiled"
    result = native.prepare_soft_delay(engine.SEQUENCE_NAME, {"tr": target_tr}, output)
    assert result["status"] == "offline_candidate_only"
    assert result["profile_id"] == engine.PROFILE_ID
    assert result["candidate_block_count"] == 153
    assert result["candidate_block_ids"] == list(range(6, 919, 6))
    assert result["parameter_values"]["tr"] == target_tr
    assert result["template_parameter_values"]["tr"] == 0.25
    assert result["verification"]["hardware"] == "not_checked"
    assert result["verification"]["soft_delay_equivalence"] == "passed"
    unchecked = {"simulation", "reconstruction", "hardware"}
    assert all(value == ("not_checked" if key in unchecked else "passed")
               for key, value in result["checks"].items())
    assert json.loads((output / "validation.json").read_text(encoding="utf-8")) == result
    sequences = []
    for key in ("template_file", "execution_file"):
        record = result[key]
        path = output / record["name"]
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
        assert len(data) == record["size_bytes"]
        assert record["pulseq_format"] == "1.5.1"
        sequence = ppp.Sequence(ppp.Opts())
        sequence.read(str(path), verify=True, remove_duplicates=False)
        assert len(sequence.block_events) == 918
        sequences.append(sequence)
    template, execution = sequences
    defaults, errors, _ = template.get_default_soft_delay_values()
    assert not errors
    assert defaults == pytest.approx({"TR": 0.25}, abs=1e-9)
    remaining, errors, limits = execution.get_default_soft_delay_values()
    assert not remaining and not errors and not any(item is not None for item in limits)
    expected = np.zeros(918)
    expected[np.asarray(result["candidate_block_ids"]) - 1] = target_tr - 0.25
    np.testing.assert_allclose(
        np.asarray(list(execution.block_durations.values()))
        - np.asarray(list(template.block_durations.values())),
        expected, rtol=0.0, atol=1e-12,
    )
    engine.assert_label_evolution_equal(template, execution, "integration readback")
    assert result["execution_measured_timing_s"]["TR"] == pytest.approx(target_tr, abs=1e-9)
    assert result["execution_measured_timing_s"]["TE"] == pytest.approx(0.008, abs=1e-6)
    assert result["duration_s"] == pytest.approx(153 * target_tr, abs=1e-9)
