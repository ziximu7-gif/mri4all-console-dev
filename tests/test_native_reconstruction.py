import hashlib
import json

import numpy as np
import pytest

from common import native_reconstruction as scheduling, queue, task
from common.constants import mri4all_paths, mri4all_taskdata
from common.koma_preview import KomaPreviewOptions
from services.recon import native_gre2d as recon
from test_native_draft_edit import EXAM, _draft
from test_native_scan_draft import queue_root
from test_native_sequence_library import catalogue


@pytest.fixture
def completed_native_task(catalogue, queue_root, tmp_path, monkeypatch):
    library, _, _ = catalogue
    folder, scan, bundle, _, _, _ = _draft(library, queue_root, tmp_path)

    roots = {}
    for key in ("DATA_COMPLETE", "DATA_QUEUE_RECON", "DATA_RECON", "DATA_FAILURE"):
        root = tmp_path / key
        root.mkdir()
        roots[key] = root
        monkeypatch.setattr(mri4all_paths, key, str(root))

    completed = roots["DATA_COMPLETE"] / folder.name
    folder.rename(completed)
    scan = task.read_task(completed)
    scan.native_bundle.status = "acquired_raw_only"
    scan.native_bundle.koma_preview = KomaPreviewOptions(
        threads=1, timeout_s=90, sampling="lattice"
    )
    scan.journal.acquisition_start = "2026-12-09T10:00:00"
    scan.journal.acquisition_end = "2026-12-09T10:01:00"
    assert task.write_task(completed, scan)

    execution_sha = bundle["execution_files"][0]["sha256"]
    raw_report = {
        "status": "acquired_raw_only",
        "bundle_id": bundle["bundle_id"],
        "execution_sha256": execution_sha,
    }
    (completed / mri4all_taskdata.RAWDATA / "acquisition.json").write_text(
        json.dumps(raw_report), encoding="utf-8"
    )
    return completed, scan, bundle, roots


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _schedule(completed, scan, bundle, monkeypatch):
    monkeypatch.setattr(scheduling, "check_profile", lambda _: None)
    return scheduling.schedule_native_reconstruction(
        completed, expected_bundle_id=bundle["bundle_id"]
    )


def test_native_reconstruction_is_explicit_and_moves_task(completed_native_task, monkeypatch):
    completed, scan, bundle, roots = completed_native_task
    assert scheduling.can_schedule_native_reconstruction(completed, scan)

    queued = _schedule(completed, scan, bundle, monkeypatch)

    assert queued == roots["DATA_QUEUE_RECON"] / completed.name
    assert not completed.exists()
    assert not (queued / "LOCK").exists()
    saved = task.read_task(queued)
    assert saved.native_bundle.status == "recon_queued"
    assert saved.native_bundle.bundle_id == bundle["bundle_id"]
    assert (queued / "seq" / "manifest.json").is_file()
    assert (queued / "rawdata" / "acquisition.json").is_file()
    assert queue.get_scan_ready_for_recon() == queued.name


def test_native_reconstruction_rejects_stale_bundle_without_mutation(
    completed_native_task, monkeypatch
):
    completed, scan, bundle, roots = completed_native_task
    before = {
        str(path.relative_to(completed)): path.read_bytes()
        for path in completed.rglob("*") if path.is_file()
    }
    monkeypatch.setattr(scheduling, "check_profile", lambda _: None)

    with pytest.raises(Exception, match="bundle changed"):
        scheduling.schedule_native_reconstruction(
            completed, expected_bundle_id="0" * 64
        )

    after = {
        str(path.relative_to(completed)): path.read_bytes()
        for path in completed.rglob("*") if path.is_file()
    }
    assert after == before
    assert not (completed / "LOCK").exists()
    assert not any(roots["DATA_QUEUE_RECON"].iterdir())


def test_native_reconstruction_is_not_available_from_archive(completed_native_task, tmp_path):
    completed, scan, bundle, roots = completed_native_task
    archive = tmp_path / "archive"
    archive.mkdir()
    archived = archive / completed.name
    completed.rename(archived)
    assert not scheduling.can_schedule_native_reconstruction(archived, scan)


def test_native_reconstruction_worker_publishes_result_item(
    completed_native_task, monkeypatch
):
    completed, scan, bundle, roots = completed_native_task
    queued = _schedule(completed, scan, bundle, monkeypatch)
    recon_folder = roots["DATA_RECON"] / queued.name
    assert queue.move_task(str(queued), str(roots["DATA_RECON"]))

    monkeypatch.setattr(recon, "check_profile", lambda _: None)

    def fake_prepare(bundle_dir, raw_dir, output_dir, *, progress=None):
        output_dir.mkdir()
        mrd = output_dir / "acquisition.mrd"
        mrd.write_bytes(b"synthetic MRD bytes")
        labels = output_dir / "reference_labels.json"
        labels.write_text("{}", encoding="utf-8")
        report = {
            "status": "offline_native_mrd",
            "bundle_id": bundle["bundle_id"],
            "execution_sha256": bundle["execution_files"][0]["sha256"],
            "simulation": "reused_verified_cache",
            "mrd": {"sha256": _sha(mrd)},
        }
        (output_dir / "mrd_report.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    def fake_reconstruct(bundle_dir, raw_dir, mrd_dir, output_dir, *, progress=None):
        output_dir.mkdir()
        np.save(output_dir / "image_complex.npy",
                np.ones((128, 128), dtype=np.complex64), allow_pickle=False)
        np.save(output_dir / "image_magnitude.npy",
                np.ones((128, 128), dtype=np.float32), allow_pickle=False)
        (output_dir / "preview.png").write_bytes(b"preview")
        mrd_report = json.loads((mrd_dir / "mrd_report.json").read_text())
        result = {
            "status": "reconstructed_offline_native_gre2d",
            "bundle_id": bundle["bundle_id"],
            "execution_sha256": bundle["execution_files"][0]["sha256"],
            "mrd_sha256": mrd_report["mrd"]["sha256"],
            "acquisition": "not_authorized",
            "hardware": "not_checked",
            "lin_complete": True,
            "image_shape": [128, 128],
            "metadata": {"te_s": 0.008, "tr_s": 0.251},
            "geometry_scope": "synthetic scanner frame only; not patient geometry",
            "files_sha256": {
                name: _sha(output_dir / name)
                for name in ("image_complex.npy", "image_magnitude.npy", "preview.png")
            },
        }
        (output_dir / "reconstruction.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    monkeypatch.setattr(recon, "prepare_native_mrd", fake_prepare)
    monkeypatch.setattr(recon, "reconstruct_native_gre2d", fake_reconstruct)

    assert recon.process_native_reconstruction(
        recon_folder, task.read_task(recon_folder)
    )

    final = roots["DATA_COMPLETE"] / recon_folder.name
    saved = task.read_task(final)
    assert saved.native_bundle.status == "reconstructed"
    assert saved.processing.recon_mode == "mrpro_native_gre2d"
    assert len(saved.results) == 1
    assert saved.results[0].type == "image"
    assert saved.results[0].primary is True
    assert saved.results[0].autoload_viewer == 1
    assert saved.results[0].file_path == (
        "other/native_gre2d_mrpro/image_magnitude.npy"
    )
    assert (final / saved.results[0].file_path).is_file()
    assert (final / "other" / "native_mrd" / "acquisition.mrd").is_file()
    assert (final / "other" / "native_gre2d_mrpro" / "reconstruction.json").is_file()
    assert saved.journal.reconstruction_end


def test_native_reconstruction_failure_preserves_raw_and_marks_failure(
    completed_native_task, monkeypatch
):
    completed, scan, bundle, roots = completed_native_task
    queued = _schedule(completed, scan, bundle, monkeypatch)
    recon_folder = roots["DATA_RECON"] / queued.name
    assert queue.move_task(str(queued), str(roots["DATA_RECON"]))
    monkeypatch.setattr(recon, "check_profile", lambda _: None)

    def fail_prepare(*args, **kwargs):
        raise ValueError("synthetic MRD validation failure")

    monkeypatch.setattr(recon, "prepare_native_mrd", fail_prepare)

    assert not recon.process_native_reconstruction(
        recon_folder, task.read_task(recon_folder)
    )

    failed = roots["DATA_FAILURE"] / recon_folder.name
    saved = task.read_task(failed)
    assert saved.native_bundle.status == "recon_failed"
    assert saved.journal.fail_stage == "reconstruction"
    assert "synthetic MRD validation failure" in (
        saved.other["native_reconstruction_failure"]["message"]
    )
    assert (failed / "seq" / "manifest.json").is_file()
    assert (failed / "rawdata" / "acquisition.json").is_file()
    assert not saved.results
