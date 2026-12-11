"""R4 report-driven regression for the verified Native GRE 2D compiler.

The physical implementation lives in native_soft_delay, shared with the
formal adapter. This diagnostic CLI only loads the report, validates its
provenance and defaults, and publishes the familiar POC files.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from . import parameter_schema as typed
from . import pypulseqpp_adapter as native
from . import native_soft_delay as engine
from .registry import ImportRejected
# Retain the diagnostic helper names used by existing tests and scripts.
from .native_soft_delay import (
    SEQUENCE_NAME, PARAMETER_NAME, SOFT_DELAY_HINT, PHYSICAL_SLOTS,
    require, _definition_scalar, event_list, label_signature, measure_gre2d,
    _generate_sequence, _candidate_block, inject_soft_delays,
    verify_soft_delay_blocks, materialize_soft_delays, write_materialized_sequence,
    _assert_array_equal, assert_physical_library_snapshots_equal,
    assert_physical_libraries_equal, assert_label_evolution_equal,
    assert_gre_physics_equal, _check_written_file, _sha,
)


def load_probe_report(path):
    path = Path(path).expanduser()
    require(path.is_file() and not path.is_symlink(), "R4 probe report does not exist")
    raw = path.read_bytes()
    try:
        payload = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        report = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportRejected(f"Cannot read R4 probe report: {exc}") from exc
    require(isinstance(report, dict) and report.get("schema_version") in {2, 3},
            "Unsupported R4 probe report schema")
    require(report.get("provider") == "pypulseqpp"
            and report.get("provider_version") == native.PROVIDER_VERSION,
            "R4 report provider/version does not match the installed adapter")
    require(report.get("run", {}).get("status") == "complete",
            "R4 probe report is not complete")
    return report, hashlib.sha256(raw).hexdigest()


def candidate_profile(report, sequence_name, target_value=None):
    require(sequence_name == SEQUENCE_NAME,
            "The initial Native Soft Delay POC is intentionally limited to gre2D_sequence")
    entry = next((item for item in report.get("sequences", [])
                  if item.get("sequence_name") == sequence_name), None)
    require(entry is not None and entry.get("status") == "probe_complete",
            "Sequence is missing or incomplete in the R4 report")
    parameter = next((item for item in entry.get("parameters", [])
                      if item.get("parameter") == PARAMETER_NAME), None)
    require(parameter is not None and parameter.get("status") == "soft_delay_candidate",
            "TR is not a Soft Delay candidate in the R4 report")
    default = float(parameter["default"])
    probe_values = [float(value) for value in parameter.get("probe_values", [])]
    require(len(probe_values) == 3 and math.isclose(probe_values[0], default,
            rel_tol=0.0, abs_tol=1e-12), "R4 report has no two-step TR confirmation")
    target = probe_values[-1] if target_value is None else float(target_value)
    require(math.isfinite(target) and probe_values[0] <= target <= probe_values[-1],
            "Target TR must stay inside the R4-tested local neighbourhood")
    require(not math.isclose(target, default, rel_tol=0.0, abs_tol=1e-12),
            "Target TR must differ from the default TR")

    mappings = parameter.get("mappings", [])
    require(bool(mappings), "R4 report contains no TR block mappings")
    require(all(int(item.get("chain_index", -1)) == 0 for item in mappings),
            "GRE 2D POC expects a single sequence-chain member")
    block_ids = [int(item["block_id"]) for item in mappings]
    require(len(block_ids) == len(set(block_ids)) and all(value > 0 for value in block_ids),
            "R4 report contains duplicate or invalid block IDs")

    factor = float(mappings[0]["factor"])
    offset = float(mappings[0]["offset_s"])
    default_duration = float(mappings[0]["default_duration_s"])
    require(math.isfinite(factor) and factor != 0 and math.isfinite(offset)
            and math.isfinite(default_duration) and default_duration > 0,
            "R4 mapping contains invalid Soft Delay coefficients")
    for item in mappings:
        require(math.isclose(float(item["factor"]), factor, rel_tol=1e-10, abs_tol=1e-12)
                and math.isclose(float(item["offset_s"]), offset, rel_tol=1e-10, abs_tol=1e-12)
                and math.isclose(float(item["default_duration_s"]), default_duration,
                                 rel_tol=0.0, abs_tol=1e-12),
                "GRE 2D candidate blocks do not share one consistent TR mapping")
    return {
        "default_tr_s": default,
        "target_tr_s": target,
        "probe_values_s": probe_values,
        "step_s": float(parameter["step_s"]),
        "factor": factor,
        "offset_s": offset,
        "default_block_duration_s": default_duration,
        "block_ids": block_ids,
        "mapping_count": len(mappings),
        "chain_members": entry.get("chain_members", []),
    }


def _markdown(report):
    checks = report["checks"]
    lines = [
        "# GRE 2D Native Soft Delay POC",
        "",
        f"- Status: `{report['status']}`",
        f"- PyPulseqPP: `{report['provider_version']}`",
        f"- Sequence: `{report['sequence_name']}`",
        f"- Default TR: `{report['default_tr_s'] * 1000:.6f} ms`",
        f"- Target TR: `{report['target_tr_s'] * 1000:.6f} ms`",
        f"- Soft Delay blocks: `{report['candidate_block_count']}`",
        f"- Factor: `{report['factor']:.12g}`",
        f"- Offset: `{report['offset_s'] * 1000:.6f} ms`",
        "",
        "## Verification",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for name, result in checks.items():
        lines.append(f"| `{name}` | `{result}` |")
    lines.extend([
        "",
        "## Files",
        "",
        f"- Template: `{report['template_file']['name']}`",
        f"- Execution: `{report['execution_file']['name']}`",
        "",
        "This is an offline POC. Simulation, reconstruction admission, scanner limits, and hardware execution are not checked.",
        "",
    ])
    return "\n".join(lines)


def run_poc(probe_report_path, output_dir, target_tr=None):
    report, report_sha = load_probe_report(probe_report_path)
    profile = candidate_profile(report, SEQUENCE_NAME, target_tr)
    output = Path(output_dir).expanduser().absolute()
    require(output.parent.is_dir(), "Output parent directory must already exist")
    require(not output.exists() and not output.is_symlink(),
            "Choose a new output directory; existing results will not be overwritten")

    values = typed.select_values(native.describe(SEQUENCE_NAME)["parameters"], {})
    entry = next(item for item in report["sequences"]
                 if item["sequence_name"] == SEQUENCE_NAME)
    require(values == entry["default_parameter_values"],
            "Installed generator defaults differ from the R4 report; rerun the probe")
    with tempfile.TemporaryDirectory(prefix=".gre2d-soft-delay-poc-", dir=output.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        result = engine.compile_gre2d(values, profile, stage,
                                     progress=lambda message: print(message, flush=True))
        result.update(status="offline_poc_passed", probe_report_sha256=report_sha)
        (stage / "poc_report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (stage / "poc_report.md").write_text(_markdown(result), encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), "Output already exists")
        stage.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-report", type=Path,
                        default=Path("~/MRI_Share/soft-delay-probe.json.gz").expanduser())
    parser.add_argument("--sequence", default=SEQUENCE_NAME)
    parser.add_argument("--target-tr", type=float, default=None,
                        help="Target TR inside the two-step R4-tested neighbourhood; defaults to its upper endpoint")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/tmp/pypulseqpp-gre2d-soft-delay-poc"))
    args = parser.parse_args(argv)
    try:
        report = run_poc(args.probe_report, args.output_dir, args.target_tr)
        print("JSON report:", Path(args.output_dir) / "poc_report.json")
        print("Markdown report:", Path(args.output_dir) / "poc_report.md")
        print("Template:", Path(args.output_dir) / report["template_file"]["name"])
        print("Execution:", Path(args.output_dir) / report["execution_file"]["name"])
        print("Summary:", json.dumps({"status": report["status"],
                                    "candidate_blocks": report["candidate_block_count"],
                                    "target_tr_s": report["target_tr_s"]}))
        return 0
    except Exception as exc:
        print(f"POC FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
