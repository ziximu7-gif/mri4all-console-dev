"""C3.4 read-only Native offline result admission tests."""
import hashlib
import json

import numpy as np
import pytest

from services.ui.native_offline_result import verify_native_gre2d_result


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture
def result_tree(tmp_path):
    data_root = tmp_path / "data"
    session = data_root / "native_offline" / "c3-gre2d-251ms"
    bundle = session / "bundle"
    raw = session / "raw"
    mrd = session / "c32_native_mrd"
    output = session / "c33_native_gre2d_mrpro"
    for folder in (bundle, raw, mrd, output):
        folder.mkdir(parents=True)

    bundle_id = "a" * 64
    execution_dir = bundle / "execution"
    execution_dir.mkdir()
    execution_path = execution_dir / "execution.seq"
    execution_path.write_bytes(b"synthetic execution bytes")
    execution_sha = _sha(execution_path)
    labels = raw / "reference_labels.json"
    _write_json(labels, {"labels": {"LIN": list(range(128))}})
    raw_report = raw / "acquisition.json"
    _write_json(raw_report, {
        "status": "acquired_raw_only",
        "bundle_id": bundle_id,
        "execution_sha256": execution_sha,
    })
    manifest = bundle / "manifest.json"
    _write_json(manifest, {
        "bundle_id": bundle_id,
        "execution_files": [{"name": "execution.seq", "sha256": execution_sha}],
    })
    mrd_path = mrd / "acquisition.mrd"
    mrd_path.write_bytes(b"synthetic MRD test bytes")
    mrd_sha = _sha(mrd_path)

    image = np.ones((128, 128), dtype=np.float32)
    complex_image = np.ones((128, 128), dtype=np.complex64)
    np.save(output / "image_magnitude.npy", image, allow_pickle=False)
    np.save(output / "image_complex.npy", complex_image, allow_pickle=False)
    (output / "preview.png").write_bytes(b"test preview bytes")

    source_sha = _sha(raw_report)
    labels_sha = _sha(labels)
    mrd_report = mrd / "mrd_report.json"
    _write_json(mrd_report, {
        "status": "offline_native_mrd",
        "bundle_id": bundle_id,
        "execution_sha256": execution_sha,
        "source_acquisition_sha256": source_sha,
        "labels_sha256": labels_sha,
        "source_files": {},
        "mrd": {"sha256": mrd_sha},
    })

    files_sha = {
        name: _sha(output / name)
        for name in ("image_complex.npy", "image_magnitude.npy", "preview.png")
    }
    report = output / "reconstruction.json"
    _write_json(report, {
        "schema_version": 1,
        "profile": "native_gre2d_full_cartesian_mrd_v1",
        "status": "reconstructed_offline_native_gre2d",
        "engine": "mrpro",
        "algorithm": "2d_exact_trajectory_nufft_adjoint",
        "bundle_id": bundle_id,
        "execution_sha256": execution_sha,
        "source_acquisition_sha256": source_sha,
        "labels_sha256": labels_sha,
        "mrd_sha256": mrd_sha,
        "source_files": {},
        "acquisition": "not_authorized",
        "hardware": "not_checked",
        "lin_complete": True,
        "mrd_grid_audit": {"status": "passed_grid_only"},
        "image_shape": [128, 128],
        "files_sha256": files_sha,
        "metadata": {"te_s": 0.008, "tr_s": 0.251},
    })
    return data_root, report, output, mrd_path


def test_verified_native_result_is_admitted(result_tree):
    data_root, report_path, output, _ = result_tree
    result = verify_native_gre2d_result(report_path, data_root)
    assert result.image_path == output / "image_magnitude.npy"
    assert result.report["status"] == "reconstructed_offline_native_gre2d"


def test_rejects_modified_magnitude(result_tree):
    data_root, report_path, output, _ = result_tree
    with (output / "image_magnitude.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_native_gre2d_result(report_path, data_root)


def test_rejects_modified_mrd(result_tree):
    data_root, report_path, _, mrd_path = result_tree
    mrd_path.write_bytes(b"modified MRD")
    with pytest.raises(ValueError, match="MRD SHA256"):
        verify_native_gre2d_result(report_path, data_root)


def test_rejects_report_outside_native_data_root(result_tree, tmp_path):
    data_root, report_path, _, _ = result_tree
    outside = tmp_path / "outside" / "reconstruction.json"
    outside.parent.mkdir()
    outside.write_bytes(report_path.read_bytes())
    with pytest.raises(ValueError, match="outside Native offline data root"):
        verify_native_gre2d_result(outside, data_root)


def test_rejects_unauthorized_status_change(result_tree):
    data_root, report_path, _, _ = result_tree
    report = json.loads(report_path.read_text())
    report["hardware"] = "checked"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="acquisition or hardware status"):
        verify_native_gre2d_result(report_path, data_root)
