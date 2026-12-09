"""Native library dispatch and admission, plus installed-provider regressions."""
import hashlib
import json
from pathlib import Path

import pytest

from sequence_backend import library as lib
from sequence_backend import native_soft_delay as engine
from sequence_backend import parameter_schema as typed
from sequence_backend import pypulseqpp_adapter as native
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import prepare_snapshot


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_file(path, *, next_name=None, delays=False):
    # Control tests use a small header and a pure delay, not MRI waveforms.
    definitions = "" if next_name is None else f"NextSequence {next_name}\n"
    extension = "\n[EXTENSIONS]\nextension DELAYS 1\n" if delays else ""
    path.write_text(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n"
        "[DEFINITIONS]\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n"
        "AdcRasterTime 1e-7\nBlockDurationRaster 2e-5\n" + definitions
        + "[BLOCKS]\n1 50 0 0 0 0 0 0\n" + extension,
        encoding="utf-8",
    )


def _synthetic_inspection(path, **kwargs):
    data = path.read_bytes()
    definitions = {"TE": [0.008], "TR": [0.25]}
    for line in data.decode().splitlines():
        if line.startswith("NextSequence "):
            definitions["NextSequence"] = line.split(maxsplit=1)[1]
    return {
        "sha256": _digest(path), "format_timing_ok": True, "timing_error_count": 0,
        "pulseq_format": "1.5.1", "blocks": 1, "duration_s": 0.001,
        "rf_events": 0, "adc_readouts": 0, "definitions_as_parsed": definitions,
        "observed_label_names": [], "reconstruction_metadata": {"status": "blocked", "errors": []},
    }


def _report(name, values, files):
    return {
        "schema_version": 1, "entry_kind": lib.NATIVE_ENTRY_KIND,
        "provider": "pypulseqpp", "provider_version": native.PROVIDER_VERSION,
        "sequence_name": name, "parameter_values": dict(values),
        "sequence_return_kind": "chain" if len(files) > 1 else "single",
        "files": files, "duration_s": sum(item["duration_s"] for item in files),
        "status": "offline_candidate_only",
        "verification": {"pulseq_format_timing": "passed", "sequence_serialization": "passed",
                         "reconstruction": "not_admitted_by_this_adapter", "simulation": "not_checked",
                         "hardware": "not_checked"},
    }


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    rows = [typed.field("tr", "tr", "s", 0.25, optional=True),
            typed.field("te", "te", "s", 0.008),
            typed.field("n_x", "n_x", "", 128, kind="integer"),
            typed.field("n_dummy", "n_dummy", "", None, kind="integer", optional=True),
            typed.field("volume_output", "volume_output", "", False, kind="boolean"),
            typed.field("mode", "mode", "", "none", kind="string", choices=("none", "test"))]
    defaults = typed.select_values(rows, {})
    monkeypatch.setattr(native, "list_sequences", lambda: [engine.SEQUENCE_NAME, "test_chain"])
    monkeypatch.setattr(native, "describe", lambda name: {"parameters": rows})
    monkeypatch.setattr(engine, "_DEFAULT_PARAMETER_SHA256", engine.parameter_fingerprint(defaults))
    monkeypatch.setattr(native, "inspect_file", _synthetic_inspection)
    calls = []

    def generate(name, overrides, output_path):
        values = typed.select_values(rows, overrides)
        calls.append(("generator", values))
        output_path = Path(output_path)
        paths = [output_path]
        if name == "test_chain":
            paths.append(output_path.with_name(output_path.stem + "_scan.seq"))
        for i, path in enumerate(paths):
            _synthetic_file(path, next_name=paths[i + 1].name if i + 1 < len(paths) else None)
        return _report(name, values, [native._file_record(path, _synthetic_inspection(path)) for path in paths])

    def compile_soft_delay(name, overrides, output_dir):
        values = typed.select_values(rows, overrides)
        calls.append(("soft_delay", values))
        output_dir = Path(output_dir)
        output_dir.mkdir()
        template = output_dir / "gre2d_soft_delay_template.seq"
        execution = output_dir / "gre2d_execution.seq"
        _synthetic_file(template, delays=True)
        _synthetic_file(execution)
        report = _report(name, values, [])
        report.pop("files")
        report.pop("sequence_return_kind")
        report.update(profile_id=engine.PROFILE_ID,
                      template_file=native._file_record(template, _synthetic_inspection(template)),
                      execution_file=native._file_record(execution, _synthetic_inspection(execution)))
        report["verification"]["soft_delay_equivalence"] = "passed"
        (output_dir / "validation.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(native, "generate", generate)
    monkeypatch.setattr(native, "prepare_soft_delay", compile_soft_delay)
    return lib.SequenceLibrary(tmp_path / "library"), calls, defaults


def test_native_library_lifecycle_and_snapshot_boundary(catalogue, tmp_path):
    library, calls, defaults = catalogue
    entry = library.import_native(engine.SEQUENCE_NAME)
    tid = entry["id"]
    source = library.template_path(tid).read_bytes()
    assert library.import_native(engine.SEQUENCE_NAME)["id"] == tid
    calls.clear()
    preview = library.preview(tid, {"tr": 0.251})
    assert preview["compilation_mode"] == "soft_delay"
    assert preview["parameter_modes"]["tr"] == "soft_delay"
    assert preview["template_id"] == tid
    assert preview["source_files"][0]["sha256"] == entry["files"][0]["sha256"]
    preset = library.save_protocol(tid, "GRE 251", {"tr": 0.251})
    reopened = lib.SequenceLibrary(library.root)
    assert reopened.get_protocol(tid, preset["id"]) == preset
    output = tmp_path / "prepared"
    report = reopened.prepare_execution(tid, preset["parameter_values"], output)
    assert report["queue_admission"] == "not_enabled"
    assert report["verification"]["soft_delay_equivalence"] == "passed"
    assert report["files"][0]["name"] == report["execution_file"]["name"]
    assert json.loads((output / "validation.json").read_text()) == report
    assert _digest(output / report["files"][0]["name"]) == report["files"][0]["sha256"]
    assert _digest(output / report["template_file"]["name"]) == report["template_file"]["sha256"]
    assert calls == [("soft_delay", dict(defaults, tr=0.251))] * 3
    assert reopened.template_path(tid).read_bytes() == source
    assert sorted(p.name for p in (library.root / tid).iterdir()) == ["presets", "protocol.json", "sequence.seq"]
    destination = tmp_path / "task-snapshot"
    with pytest.raises(ImportRejected, match="Native task snapshots are not enabled"):
        prepare_snapshot(reopened, tid, preset["id"], destination)
    assert not destination.exists()
    assert len(calls) == 3


def test_generator_path_preserves_chain_and_link_order(catalogue, tmp_path):
    library, calls, _ = catalogue
    tid = library.import_native("test_chain")["id"]
    output = tmp_path / "chain"
    result = library.prepare_execution(tid, {"tr": None}, output)
    assert result["compilation_mode"] == "generator"
    assert result["soft_delay_capability"]["status"] == "not_enabled"
    assert result["verification"]["soft_delay_equivalence"] == "not_applicable"
    assert result["verification"]["next_sequence_links"] == "passed"
    assert [item["name"] for item in result["files"]] == ["execution.seq", "execution_scan.seq"]
    assert result["files"][0]["definitions"]["NextSequence"] == "execution_scan.seq"
    assert result["duration_s"] == pytest.approx(0.002)
    assert result["queue_admission"] == "not_enabled"
    assert {p.name for p in output.iterdir()} == {"execution.seq", "execution_scan.seq", "validation.json"}
    assert all(call[0] == "generator" for call in calls)


def test_changed_generator_parameters_are_not_given_soft_delay_mapping(catalogue, tmp_path):
    library, calls, _ = catalogue
    tid = library.import_native(engine.SEQUENCE_NAME)["id"]
    result = library.prepare_execution(tid, {"n_x": 64}, tmp_path / "fixed")
    assert result["compilation_mode"] == "generator"
    assert result["parameter_values"]["n_x"] == 64
    assert result["parameter_modes"]["tr"] == "generator"
    assert "default generator configuration" in result["soft_delay_capability"]["reason"]
    assert [mode for mode, _ in calls] == ["generator", "generator"]


def test_eligible_compiler_failure_no_fallback_or_preset_overwrite(catalogue, monkeypatch, tmp_path):
    library, calls, _ = catalogue
    tid = library.import_native(engine.SEQUENCE_NAME)["id"]
    saved = library.save_protocol(tid, "Original", {"tr": 0.251})
    calls.clear()

    def fail(name, values, path):
        path.mkdir()
        (path / "partial.seq").write_text("partial")
        raise ImportRejected("injected Soft Delay failure")

    monkeypatch.setattr(native, "prepare_soft_delay", fail)
    output = tmp_path / "failed"
    with pytest.raises(ImportRejected, match="injected Soft Delay failure"):
        library.prepare_execution(tid, {"tr": 0.251}, output)
    with pytest.raises(ImportRejected, match="injected Soft Delay failure"):
        library.save_protocol(tid, "Updated", {"tr": 0.2505}, protocol_id=saved["id"])
    assert not output.exists()
    assert calls == []
    assert library.get_protocol(tid, saved["id"]) == saved
    assert list(tmp_path.iterdir()) == [library.root]


@pytest.mark.parametrize("kind,match", [
    ("delays", "Unresolved DELAYS"), ("link", "NextSequence order mismatch"),
    ("hash", "hash/size mismatch"), ("extra", "Unexpected file"),
    ("queue", "offline request"),
])
def test_invalid_fixed_generation_is_not_published(catalogue, monkeypatch, tmp_path, kind, match):
    library, _, _ = catalogue
    tid = library.import_native("test_chain")["id"]
    original = native.generate

    def changed(name, overrides, path):
        report = original(name, overrides, path)
        if kind in {"delays", "link"}:
            _synthetic_file(path, next_name="missing.seq" if kind == "link" else report["files"][1]["name"],
                            delays=kind == "delays")
            report["files"][0] = native._file_record(path, _synthetic_inspection(path))
        elif kind == "hash":
            path.write_bytes(path.read_bytes() + b"# changed\n")
        elif kind == "extra":
            (path.parent / "unexpected.seq").write_text("extra")
        else:
            report["verification"]["hardware"] = "passed"
        return report

    monkeypatch.setattr(native, "generate", changed)
    output = tmp_path / "failed"
    with pytest.raises(ImportRejected, match=match):
        library.prepare_execution(tid, {}, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [library.root]


def test_existing_directory_and_tampered_source_are_rejected(catalogue, tmp_path):
    library, calls, _ = catalogue
    tid = library.import_native(engine.SEQUENCE_NAME)["id"]
    output = tmp_path / "existing"
    output.mkdir()
    calls.clear()
    with pytest.raises(ImportRejected, match="new execution directory"):
        library.prepare_execution(tid, {}, output)
    library.template_path(tid).write_bytes(b"tampered")
    with pytest.raises(ImportRejected, match="hash/size mismatch"):
        library.prepare_execution(tid, {}, tmp_path / "another")
    assert calls == []
    assert not list(output.iterdir())


def test_legacy_native_preset_remains_readable_and_is_recompiled(catalogue, tmp_path):
    library, calls, defaults = catalogue
    tid = library.import_native(engine.SEQUENCE_NAME)["id"]
    old_report = native.generate(engine.SEQUENCE_NAME, {"tr": 0.251}, tmp_path / "old.seq")
    old_report["template_id"] = tid
    pid = "1" * 32
    directory = library.root / tid / "presets"
    directory.mkdir()
    old = {"schema_version": 1, "entry_kind": lib.NATIVE_ENTRY_KIND, "id": pid,
           "template_id": tid, "name": "Old", "parameter_values": dict(defaults, tr=0.251),
           "validation": old_report, "status": "saved_for_editing"}
    (directory / (pid + ".json")).write_text(json.dumps(old))
    assert library.get_protocol(tid, pid) == old
    calls.clear()
    report = library.prepare_execution(tid, old["parameter_values"], tmp_path / "new")
    assert report["compilation_mode"] == "soft_delay"
    assert calls == [("soft_delay", old["parameter_values"])]
    assert library.get_protocol(tid, pid) == old


def test_cli_import_and_mixed_typed_overrides(catalogue, capsys):
    library, _, _ = catalogue
    prefix = ["--library", str(library.root)]
    assert lib.main(prefix + ["import-native", engine.SEQUENCE_NAME]) == 0
    tid = json.loads(capsys.readouterr().out)["id"]
    args = ["save-protocol", tid, "--name", "Typed", "--set", "tr=null", "--set", "n_x=32",
            "--set", "volume_output=true", "--set", "mode=test"]
    assert lib.main(prefix + args) == 0
    result = json.loads(capsys.readouterr().out)
    values = result["parameter_values"]
    assert values["tr"] is None and type(values["n_x"]) is int and values["n_x"] == 32
    assert values["volume_output"] is True and values["mode"] == "test"
    assert result["validation"]["compilation_mode"] == "generator"
    assert lib.main(prefix + ["preview", tid, "--set", "tr=0.251", "--set", "tr=0.25"]) == 2
    assert "duplicate" in capsys.readouterr().err


def test_installed_provider_gre2d_library_roundtrip(tmp_path):
    """Real provider, real native import, saved protocol and offline export."""
    native.provider()
    library = lib.SequenceLibrary(tmp_path / "library")
    entry = library.import_native(engine.SEQUENCE_NAME)
    tid = entry["id"]
    source_hash = _digest(library.template_path(tid))
    saved = library.save_protocol(tid, "GRE 251", {"tr": 0.251})
    assert saved["validation"]["compilation_mode"] == "soft_delay"
    reopened = lib.SequenceLibrary(library.root)
    assert reopened.get_protocol(tid, saved["id"]) == saved
    output = tmp_path / "gre2d"
    report = reopened.prepare_execution(tid, saved["parameter_values"], output)
    assert report["status"] == "offline_candidate_only"
    assert report["queue_admission"] == "not_enabled"
    assert report["verification"]["soft_delay_equivalence"] == "passed"
    assert report["execution_measured_timing_s"]["TR"] == pytest.approx(0.251, abs=1e-9)
    assert report["duration_s"] == pytest.approx(38.403, abs=1e-9)
    assert report["source_files"][0]["sha256"] == source_hash
    assert report["files"][0]["sha256"] == _digest(output / "gre2d_execution.seq")
    assert report["template_file"]["sha256"] == _digest(output / "gre2d_soft_delay_template.seq")
    assert report["files"][0]["blocks"] == 918
    assert report["verification"]["hardware"] == "not_checked"
    assert json.loads((output / "validation.json").read_text()) == report
    assert _digest(reopened.template_path(tid)) == source_hash
    with pytest.raises(ImportRejected, match="Native task snapshots are not enabled"):
        prepare_snapshot(reopened, tid, saved["id"], tmp_path / "snapshot")


def test_installed_provider_generator_only_library_request(tmp_path):
    """Use the already exercised small GRE generator configuration."""
    native.provider()
    library = lib.SequenceLibrary(tmp_path / "library")
    entry = library.import_native(engine.SEQUENCE_NAME)
    result = library.prepare_execution(entry["id"], {"n_x": 32, "n_y": 16, "n_slices": 1,
                                                    "n_dummy": 0, "tr": None}, tmp_path / "small")
    assert result["compilation_mode"] == "generator"
    assert result["verification"]["soft_delay_equivalence"] == "not_applicable"
    assert result["verification"]["pulseq_format_timing"] == "passed"
    assert result["verification"]["fixed_execution_no_delays"] == "passed"
    assert result["files"][0]["name"] == "execution.seq"
    assert result["parameter_values"]["tr"] is None
    assert result["queue_admission"] == "not_enabled"


def test_installed_provider_epi2d_chain_library_roundtrip(tmp_path):
    """The real default EPI 2D generator returns two linked files (R4 audit)."""
    native.provider()
    library = lib.SequenceLibrary(tmp_path / "library")
    entry = library.import_native("epi2D_sequence")
    assert len(entry["files"]) == 2
    output = tmp_path / "epi-chain"
    result = library.prepare_execution(entry["id"], {}, output)
    files = result["files"]
    assert result["compilation_mode"] == "generator"
    assert result["sequence_return_kind"] == "chain" and len(files) == 2
    assert files[0]["definitions"]["NextSequence"] == files[1]["name"]
    assert files[-1]["definitions"].get("NextSequence") in (None, "")
    assert all(_digest(output / item["name"]) == item["sha256"] for item in files)
    assert result["duration_s"] == pytest.approx(sum(item["duration_s"] for item in files))
    assert result["verification"]["next_sequence_links"] == "passed"
    assert result["queue_admission"] == "not_enabled"
