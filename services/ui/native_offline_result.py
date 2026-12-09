"""Read-only validation for Native GRE 2D offline MRpro viewer results."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


PROFILE = "native_gre2d_full_cartesian_mrd_v1"
STATUS = "reconstructed_offline_native_gre2d"
OUTPUT_FILES = ("image_complex.npy", "image_magnitude.npy", "preview.png")


@dataclass(frozen=True)
class NativeOfflineResult:
    image_path: Path
    report: dict


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checked_file(path: Path, allowed_root: Path) -> Path:
    candidate = Path(path)
    _require(not candidate.is_symlink(), f"Refusing symlink: {candidate}")
    resolved = candidate.resolve(strict=True)
    _require(resolved.is_relative_to(allowed_root),
             f"File is outside Native offline data root: {candidate}")
    _require(resolved.is_file(), f"Expected a regular file: {candidate}")
    return resolved


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {path.name}") from exc
    _require(isinstance(value, dict), f"Expected JSON object: {path.name}")
    return value


def verify_native_gre2d_result(report_path, data_root) -> NativeOfflineResult:
    """Verify C3.3 output hashes and C1/C3.1/C3.2 provenance before display.

    This is a viewer admission check only. It does not create a ScanTask,
    enqueue reconstruction, or authorize acquisition/hardware.
    """
    native_root = Path(data_root) / "native_offline"
    _require(native_root.is_dir() and not native_root.is_symlink(),
             "Native offline data directory is missing or unsafe")
    native_root = native_root.resolve(strict=True)

    report_file = _checked_file(Path(report_path), native_root)
    _require(report_file.name == "reconstruction.json"
             and report_file.parent.name == "c33_native_gre2d_mrpro",
             "Select a C3.3 reconstruction.json file")
    output_dir = report_file.parent
    session_dir = output_dir.parent
    _require(session_dir.is_dir() and not session_dir.is_symlink()
             and session_dir.resolve(strict=True).is_relative_to(native_root),
             "Invalid Native offline session directory")

    report = _read_json(report_file)
    _require(report.get("schema_version") == 1
             and report.get("profile") == PROFILE
             and report.get("status") == STATUS
             and report.get("engine") == "mrpro"
             and report.get("algorithm") == "2d_exact_trajectory_nufft_adjoint",
             "Unsupported Native GRE 2D reconstruction report")
    _require(report.get("acquisition") == "not_authorized"
             and report.get("hardware") == "not_checked",
             "Unexpected acquisition or hardware status in offline result")
    _require(report.get("lin_complete") is True
             and report.get("mrd_grid_audit", {}).get("status") == "passed_grid_only",
             "Native GRE 2D grid/label audit did not pass")

    files = report.get("files_sha256")
    _require(isinstance(files, dict), "Missing output file hashes")
    for name in OUTPUT_FILES:
        _require(Path(name).name == name and isinstance(files.get(name), str),
                 f"Missing output hash: {name}")
        path = _checked_file(output_dir / name, native_root)
        _require(_sha256(path) == files[name], f"Output SHA256 mismatch: {name}")

    shape = report.get("image_shape")
    _require(isinstance(shape, list) and len(shape) == 2
             and all(type(value) is int and value > 0 for value in shape),
             "Invalid reconstruction image shape")

    magnitude_path = _checked_file(output_dir / "image_magnitude.npy", native_root)
    complex_path = _checked_file(output_dir / "image_complex.npy", native_root)
    try:
        magnitude = np.load(magnitude_path, allow_pickle=False)
        complex_image = np.load(complex_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError("Unable to read Native reconstruction arrays") from exc
    _require(magnitude.ndim == 2 and list(magnitude.shape) == shape
             and magnitude.dtype.kind in "fiu"
             and np.all(np.isfinite(magnitude))
             and np.all(magnitude >= 0) and float(np.max(magnitude)) > 0,
             "Invalid Native magnitude image")
    _require(complex_image.shape == magnitude.shape
             and complex_image.dtype.kind == "c"
             and np.all(np.isfinite(complex_image))
             and float(np.max(np.abs(complex_image))) > 0,
             "Invalid Native complex image")

    manifest_path = _checked_file(session_dir / "bundle" / "manifest.json", native_root)
    raw_report_path = _checked_file(session_dir / "raw" / "acquisition.json", native_root)
    labels_path = _checked_file(session_dir / "raw" / "reference_labels.json", native_root)
    mrd_report_path = _checked_file(
        session_dir / "c32_native_mrd" / "mrd_report.json", native_root
    )
    mrd_path = _checked_file(
        session_dir / "c32_native_mrd" / "acquisition.mrd", native_root
    )

    manifest = _read_json(manifest_path)
    raw_report = _read_json(raw_report_path)
    mrd_report = _read_json(mrd_report_path)
    _read_json(labels_path)

    bundle_id = report.get("bundle_id")
    execution_sha = report.get("execution_sha256")
    source_sha = report.get("source_acquisition_sha256")
    labels_sha = report.get("labels_sha256")
    mrd_sha = report.get("mrd_sha256")

    _require(manifest.get("bundle_id") == bundle_id
             and raw_report.get("bundle_id") == bundle_id
             and mrd_report.get("bundle_id") == bundle_id,
             "C1/C3.1/C3.2/C3.3 bundle identity mismatch")
    _require(raw_report.get("status") == "acquired_raw_only"
             and raw_report.get("execution_sha256") == execution_sha
             and mrd_report.get("execution_sha256") == execution_sha,
             "C3.1/C3.2/C3.3 execution identity mismatch")

    execution_records = manifest.get("execution_files")
    _require(isinstance(execution_records, list),
             "Missing C1 execution file manifest")
    execution_record = next(
        (item for item in execution_records
         if isinstance(item, dict) and item.get("sha256") == execution_sha),
        None,
    )
    _require(isinstance(execution_record, dict),
             "C1 execution SHA256 mismatch")
    execution_name = execution_record.get("name")
    _require(isinstance(execution_name, str) and Path(execution_name).name == execution_name,
             "Invalid C1 execution filename")
    execution_path = _checked_file(
        session_dir / "bundle" / "execution" / execution_name, native_root
    )
    _require(_sha256(execution_path) == execution_sha,
             "C1 execution file SHA256 mismatch")

    _require(_sha256(raw_report_path) == source_sha
             and mrd_report.get("source_acquisition_sha256") == source_sha,
             "C3.1 acquisition report SHA256 mismatch")
    _require(_sha256(labels_path) == labels_sha
             and mrd_report.get("labels_sha256") == labels_sha,
             "Reference labels SHA256 mismatch")

    source_files = report.get("source_files")
    _require(isinstance(source_files, dict)
             and source_files == mrd_report.get("source_files"),
             "C3.1 source-file manifest mismatch")
    for name, digest in source_files.items():
        _require(isinstance(name, str) and Path(name).name == name
                 and isinstance(digest, str),
                 "Invalid C3.1 source-file manifest entry")
        source_path = _checked_file(session_dir / "raw" / name, native_root)
        _require(_sha256(source_path) == digest,
                 f"C3.1 source-file SHA256 mismatch: {name}")

    _require(_sha256(mrd_path) == mrd_sha
             and mrd_report.get("mrd", {}).get("sha256") == mrd_sha
             and mrd_report.get("status") == "offline_native_mrd",
             "C3.2 MRD SHA256/status mismatch")

    return NativeOfflineResult(image_path=magnitude_path, report=report)
