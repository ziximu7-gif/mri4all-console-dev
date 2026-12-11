"""Tests for standard MRI4ALL data-folder publication by the Legacy Koma CLI."""

import json
from pathlib import Path

import numpy as np

from services.acq import legacy_koma


def _patch_data_roots(monkeypatch, root):
    from common.constants import mri4all_paths

    monkeypatch.setattr(mri4all_paths, "DATA", str(root))
    monkeypatch.setattr(mri4all_paths, "DATA_COMPLETE", str(root / "complete"))
    monkeypatch.setattr(mri4all_paths, "DATA_FAILURE", str(root / "failure"))


def test_legacy_koma_cli_defaults_to_mri4all_complete_folder(tmp_path, monkeypatch, capsys):
    from common import koma_preview

    data_root = tmp_path / "data"
    _patch_data_roots(monkeypatch, data_root)
    monkeypatch.setattr(koma_preview, "available_cpu_count", lambda: 4)

    source = tmp_path / "fid.seq"
    source.write_text("# Pulseq fixture\n", encoding="utf-8")

    def fake_acquire(execution, raw, other, **kwargs):
        assert execution == source
        np.save(raw / "raw.npy", np.ones(8, dtype=np.complex128))
        report_dir = other / "koma"
        report_dir.mkdir()
        (report_dir / "acquisition.json").write_text("{}", encoding="utf-8")
        return {
            "status": "simulated_raw_only",
            "backend": "koma",
            "koma_version": "0.15.0",
            "execution_sha256": "a" * 64,
            "encoding_kind": "non_imaging",
            "scanner": {"larmor_frequency_mhz": 400.0, "b0_tesla": 9.3946},
            "reconstruction": "not_applicable_non_imaging",
        }

    monkeypatch.setattr(legacy_koma, "acquire_legacy_execution", fake_acquire)

    result = legacy_koma.main(["--execution", str(source), "--threads", "2", "--timeout-s", "30"])

    assert result == 0
    complete = data_root / "complete"
    tasks = list(complete.iterdir())
    assert len(tasks) == 1
    task_dir = tasks[0]
    assert (task_dir / "seq" / "execution.seq").read_bytes() == source.read_bytes()
    assert np.load(task_dir / "rawdata" / "raw.npy").shape == (8,)
    assert (task_dir / "other" / "koma" / "acquisition.json").is_file()

    scan = json.loads((task_dir / "scan.json").read_text(encoding="utf-8"))
    assert scan["sequence"] == "fid"
    assert scan["results"][0]["file_path"] == "/rawdata/raw.npy"
    assert scan["other"]["legacy_koma"]["status"] == "acquired_raw_only"
    assert not list(data_root.glob(".legacy-koma-stage-*"))

    output = capsys.readouterr().out
    assert f"TASK: {task_dir}" in output
    assert str(complete) in output


def test_legacy_koma_cli_publishes_failed_task_under_data_failure(tmp_path, monkeypatch):
    from common import koma_preview

    data_root = tmp_path / "data"
    _patch_data_roots(monkeypatch, data_root)
    monkeypatch.setattr(koma_preview, "available_cpu_count", lambda: 4)

    source = tmp_path / "bad.seq"
    source.write_text("# Pulseq fixture\n", encoding="utf-8")

    def fail_acquire(*args, **kwargs):
        raise RuntimeError("synthetic Koma failure")

    monkeypatch.setattr(legacy_koma, "acquire_legacy_execution", fail_acquire)

    result = legacy_koma.main(["--execution", str(source), "--threads", "2", "--timeout-s", "30"])

    assert result == 1
    failures = list((data_root / "failure").iterdir())
    assert len(failures) == 1
    scan = json.loads((failures[0] / "scan.json").read_text(encoding="utf-8"))
    assert scan["journal"]["fail_stage"] == "acquisition"
    assert scan["other"]["legacy_koma"]["status"] == "failed"
    assert "synthetic Koma failure" in scan["other"]["legacy_koma"]["error"]
    assert not list(data_root.glob(".legacy-koma-stage-*"))
