"""Offline structural audit of the pinned PyPulseqPP native sequence catalogue.

This is a Phase A diagnostic. It does not modify the sequence library, write
scan tasks, or authorize simulation or hardware execution.

Run from the MRI4ALL repository root:
    uv run --locked python -m sequence_backend.catalogue_audit \
        --output-dir /tmp/pypulseqpp-catalogue-audit
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import shlex
import tempfile
import time
from typing import Any

from . import parameter_schema as typed
from . import pypulseqpp_adapter as native

EXPECTED_CATALOGUE_SIZE = 28
_BLOCK_EVENT_FIELDS = ("rf", "gx", "gy", "gz", "adc")
_SYSTEM_CONSTANTS = (
    "MAX_GRAD",
    "MAX_SLEW",
    "MAX_B1",
    "MAX_RF",
    "MAX_RF_AMPLITUDE",
    "PULSE_DURATION",
    "TIME_BW_PRODUCT",
)


def _items(value: Any) -> list[Any]:
    """Normalize the list/dict/singleton forms used by decoded extension data."""
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _label_record(event: Any) -> dict[str, Any]:
    kind = getattr(event, "type", None)
    if kind is None:
        setting = getattr(event, "setting", None)
        if setting is not None:
            kind = "labelset" if bool(setting) else "labelinc"
        else:
            kind = "unknown"
    return {
        "type": str(kind).lower(),
        "name": str(getattr(event, "label", "")),
        "value": _json_safe(getattr(event, "value", None)),
    }


def _analyse_blocks(sequence: Any) -> dict[str, Any]:
    """Summarize physical events and extension use without changing a sequence.

    Delay candidates are structural candidates only: an empty positive-duration
    block may be a place to investigate, not proof that a TE/TR mapping is safe.
    Label-only blocks are included because Pulseq permits labels alongside a
    Soft Delay. Blocks with an existing Soft Delay are reported separately.
    """
    block_ids = list(sequence.block_events)
    counts: Counter[str] = Counter()
    label_names: Counter[str] = Counter()
    label_types: Counter[str] = Counter()
    delay_candidates: list[int] = []
    labelled_delay_candidates: list[int] = []
    soft_delay_blocks: list[int] = []
    soft_delay_with_labels: list[int] = []
    rotation_blocks: list[int] = []
    rf_shim_blocks: list[int] = []
    trigger_blocks: list[int] = []

    for raw_id in block_ids:
        block_id = int(raw_id)
        block = sequence.get_block(raw_id)
        labels = [_label_record(item) for item in _items(getattr(block, "label", None))]
        triggers = _items(getattr(block, "trig", None))
        if not triggers:
            triggers = _items(getattr(block, "trigger", None))

        physical = {
            name: getattr(block, name, None) is not None
            for name in _BLOCK_EVENT_FIELDS
        }
        has_physical = any(physical.values())
        has_rotation = getattr(block, "rotation", None) is not None
        has_rf_shim = getattr(block, "rf_shim", None) is not None
        has_soft_delay = getattr(block, "soft_delay", None) is not None
        duration = float(sequence.block_durations[raw_id])

        for name, present in physical.items():
            if present:
                counts[name + "_blocks"] += 1
        if labels:
            counts["label_blocks"] += 1
            counts["label_events"] += len(labels)
            for label in labels:
                label_names[label["name"]] += 1
                label_types[label["type"]] += 1
        if triggers:
            counts["trigger_blocks"] += 1
            counts["trigger_events"] += len(triggers)
            trigger_blocks.append(block_id)
        if has_rotation:
            counts["rotation_blocks"] += 1
            rotation_blocks.append(block_id)
        if has_rf_shim:
            counts["rf_shim_blocks"] += 1
            rf_shim_blocks.append(block_id)
        if has_soft_delay:
            counts["soft_delay_blocks"] += 1
            soft_delay_blocks.append(block_id)
            if labels:
                soft_delay_with_labels.append(block_id)

        # A label is a zero-duration extension event, so it does not disqualify
        # a positive-duration delay block as a structural Soft Delay candidate.
        has_non_label_extension = bool(
            triggers or has_rotation or has_rf_shim or has_soft_delay
        )
        if duration > 0 and not has_physical and not has_non_label_extension:
            delay_candidates.append(block_id)
            if labels:
                labelled_delay_candidates.append(block_id)

    return {
        "block_count": len(block_ids),
        "event_block_counts": dict(sorted(counts.items())),
        "label_names": dict(sorted(label_names.items())),
        "label_types": dict(sorted(label_types.items())),
        "delay_only_candidate_count": len(delay_candidates),
        "delay_only_candidate_block_ids": delay_candidates[:100],
        "delay_candidate_ids_truncated": len(delay_candidates) > 100,
        "labelled_delay_candidate_count": len(labelled_delay_candidates),
        "labelled_delay_candidate_block_ids": labelled_delay_candidates[:100],
        "soft_delay_block_ids": soft_delay_blocks[:100],
        "soft_delay_blocks_with_labels": soft_delay_with_labels[:100],
        "rotation_block_ids": rotation_blocks[:100],
        "rf_shim_block_ids": rf_shim_blocks[:100],
        "trigger_block_ids": trigger_blocks[:100],
    }


def _inventory_signature(inventory: Mapping[str, Any]) -> dict[str, Any]:
    """Fields that should survive a write/read round trip structurally."""
    counts = inventory["event_block_counts"]
    return {
        "block_count": inventory["block_count"],
        "event_block_counts": counts,
        "label_names": inventory["label_names"],
        "label_types": inventory["label_types"],
        "delay_only_candidate_count": inventory["delay_only_candidate_count"],
    }


def _json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except (TypeError, ValueError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return repr(value)


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _soft_delay_report(sequence: Any) -> dict[str, Any]:
    try:
        defaults, errors, limits = sequence.get_default_soft_delay_values()
        rows = []
        for number, item in enumerate(limits):
            if item is None:
                continue
            rows.append({
                "numeric_id": number,
                "hint": str(item.get("hint", "")),
                "source_block_id": _json_safe(item.get("blk")),
                "default_s": _finite_or_none(item.get("def")),
                "min_s": _finite_or_none(item.get("min")),
                # None means the provider reported an unbounded upper limit.
                "max_s": _finite_or_none(item.get("max")),
            })
        return {
            "defaults_s": _json_safe(defaults),
            "limits": rows,
            "errors": [str(error) for error in errors],
            "inspection_error": None,
        }
    except Exception as exc:  # Keep the other sequence diagnostics in the report.
        return {
            "defaults_s": {},
            "limits": [],
            "errors": [],
            "inspection_error": f"{type(exc).__name__}: {exc}",
        }


def _parse_seq_file(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    text = data.decode("utf-8")
    version: dict[str, int] = {}
    required_extensions: list[str] = []
    next_sequence = None
    section = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "VERSION":
            parts = line.split()
            if len(parts) == 2 and parts[0] in {"major", "minor", "revision"}:
                version[parts[0]] = int(parts[1])
        elif section == "DEFINITIONS":
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            if parts[0] == "RequiredExtensions":
                required_extensions = shlex.split(parts[1])
            elif parts[0] == "NextSequence":
                next_sequence = parts[1].strip().strip('"')

    declarations = [
        {"name": name, "id": int(identifier)}
        for name, identifier in re.findall(
            r"(?m)^\s*extension\s+([A-Za-z0-9_]+)\s+(\d+)\s*$", text
        )
    ]
    return {
        "name": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "pulseq_version": (
            ".".join(str(version[key]) for key in ("major", "minor", "revision"))
            if set(version) == {"major", "minor", "revision"} else None
        ),
        "extension_declarations": declarations,
        "extension_names": sorted({item["name"] for item in declarations}),
        "required_extensions": sorted(set(required_extensions)),
        "next_sequence": next_sequence,
    }


def _timing_report(sequence: Any) -> dict[str, Any]:
    try:
        ok, errors = sequence.check_timing()
        errors = list(errors or [])
        return {
            "ok": bool(ok),
            "error_count": len(errors),
            "errors_first_10": [str(error) for error in errors[:10]],
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_count": 1,
            "errors_first_10": [f"{type(exc).__name__}: {exc}"],
        }


def _roundtrip_report(ppp: Any, source_sequence: Any, path: Path,
                      source_inventory: Mapping[str, Any],
                      source_soft_delay: Mapping[str, Any]) -> dict[str, Any]:
    try:
        system = ppp.Opts(
            grad_raster_time=source_sequence.grad_raster_time,
            rf_raster_time=source_sequence.rf_raster_time,
            adc_raster_time=source_sequence.adc_raster_time,
            block_duration_raster=source_sequence.block_duration_raster,
            rf_dead_time=0,
            rf_ringdown_time=0,
            adc_dead_time=0,
        )
        restored = ppp.Sequence(system)
        restored.read(str(path), verify=True, remove_duplicates=False)
        timing = _timing_report(restored)
        restored_inventory = _analyse_blocks(restored)
        restored_soft_delay = _soft_delay_report(restored)
        source_defaults = source_soft_delay.get("defaults_s", {})
        restored_defaults = restored_soft_delay.get("defaults_s", {})
        soft_delay_defaults_match = (
            set(source_defaults) == set(restored_defaults)
            and all(
                math.isclose(float(source_defaults[key]), float(restored_defaults[key]),
                             rel_tol=0, abs_tol=1e-9)
                for key in source_defaults
            )
        )
        return {
            "read_ok": True,
            "timing": timing,
            "structural_match": (
                _inventory_signature(source_inventory)
                == _inventory_signature(restored_inventory)
            ),
            "soft_delay_defaults_match": soft_delay_defaults_match,
            "restored_inventory": restored_inventory,
            "restored_soft_delay": restored_soft_delay,
            "error": None,
        }
    except Exception as exc:
        return {
            "read_ok": False,
            "timing": {"ok": False, "error_count": 1,
                       "errors_first_10": [f"{type(exc).__name__}: {exc}"]},
            "structural_match": False,
            "soft_delay_defaults_match": False,
            "restored_inventory": None,
            "restored_soft_delay": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _system_metadata(module: Any, function: Any) -> dict[str, Any]:
    parameters = inspect.signature(function).parameters
    system = parameters.get("system")
    return {
        "system_argument": None if system is None else {
            "default": ("<required>" if system.default is inspect.Parameter.empty
                        else _json_safe(system.default)),
            "annotation": str(system.annotation),
        },
        "declared_constants": {
            name: _json_safe(getattr(module, name))
            for name in _SYSTEM_CONSTANTS if hasattr(module, name)
        },
    }


def _audit_one(name: str, sequences: Any, ppp: Any, *, metadata_only: bool) -> dict[str, Any]:
    schema = native.describe(name)
    module = getattr(sequences, name)
    function = module.main
    defaults = typed.select_values(schema["parameters"], {})
    record: dict[str, Any] = {
        "name": name,
        "status": "metadata_only" if metadata_only else "not_generated",
        "source_module": getattr(module, "__file__", None),
        "signature": str(inspect.signature(function)),
        "return_annotation": schema.get("return_annotation"),
        "system": _system_metadata(module, function),
        "parameters": schema["parameters"],
        "default_parameter_values": _json_safe(defaults),
    }
    if metadata_only:
        return record

    started = time.perf_counter()
    try:
        result = module(**defaults)
        chain = native._sequence_list(result, ppp)
        duration_s = float(sequences.duration(result))
        with tempfile.TemporaryDirectory(prefix="mri4all-pypulseqpp-audit-") as tmp:
            stage = Path(tmp)
            written = sequences.write(stage / "sequence.seq", result, offline=True)
            if len(written) != len(chain):
                raise ValueError("PyPulseqPP writer returned an unexpected sequence-chain length")

            chain_records = []
            file_records = []
            all_timing_ok = True
            all_roundtrip_ok = True
            all_soft_delay_ok = True
            for index, (sequence, raw_path) in enumerate(zip(chain, written, strict=True)):
                path = Path(raw_path).resolve()
                if path.parent != stage.resolve() or not path.is_file():
                    raise ValueError("PyPulseqPP writer emitted an unexpected output path")
                inventory = _analyse_blocks(sequence)
                soft_delay = _soft_delay_report(sequence)
                timing = _timing_report(sequence)
                file_info = _parse_seq_file(path)
                roundtrip = _roundtrip_report(
                    ppp, sequence, path, inventory, soft_delay
                )
                all_timing_ok = all_timing_ok and timing["ok"]
                all_roundtrip_ok = all_roundtrip_ok and (
                    roundtrip["read_ok"]
                    and roundtrip["timing"]["ok"]
                    and roundtrip["structural_match"]
                    and roundtrip["soft_delay_defaults_match"]
                )
                all_soft_delay_ok = all_soft_delay_ok and (
                    soft_delay["inspection_error"] is None
                    and not soft_delay["errors"]
                )
                chain_records.append({
                    "chain_index": index,
                    "duration_s": float(sequence.duration()[0]),
                    "raster_s": {
                        "rf": float(sequence.rf_raster_time),
                        "gradient": float(sequence.grad_raster_time),
                        "adc": float(sequence.adc_raster_time),
                        "block_duration": float(sequence.block_duration_raster),
                    },
                    "timing": timing,
                    "inventory": inventory,
                    "soft_delay": soft_delay,
                })
                file_records.append({
                    **file_info,
                    "chain_index": index,
                    "roundtrip": roundtrip,
                })

            extension_names = sorted({
                extension
                for item in file_records for extension in item["extension_names"]
            })
            record.update({
                "status": "passed" if (all_timing_ok and all_roundtrip_ok
                                         and all_soft_delay_ok) else "validation_failed",
                "sequence_return_kind": "chain" if len(chain) > 1 else "single",
                "sequence_count": len(chain),
                "duration_s": duration_s,
                "generation_and_audit_seconds": round(time.perf_counter() - started, 3),
                "extension_names": extension_names,
                "contains_soft_delay": any(
                    item["inventory"]["event_block_counts"].get("soft_delay_blocks", 0)
                    for item in chain_records
                ),
                "contains_labels": any(
                    item["inventory"]["event_block_counts"].get("label_events", 0)
                    for item in chain_records
                ),
                "contains_rotations": any(
                    item["inventory"]["event_block_counts"].get("rotation_blocks", 0)
                    for item in chain_records
                ),
                "delay_only_candidate_blocks": sum(
                    item["inventory"]["delay_only_candidate_count"]
                    for item in chain_records
                ),
                "labelled_delay_candidate_blocks": sum(
                    item["inventory"]["labelled_delay_candidate_count"]
                    for item in chain_records
                ),
                "chain": chain_records,
                "files": file_records,
                "checks": {
                    "timing_ok": all_timing_ok,
                    "write_read_roundtrip_ok": all_roundtrip_ok,
                    "soft_delay_api_consistent": all_soft_delay_ok,
                    "simulation": "not_checked",
                    "reconstruction": "not_checked",
                    "hardware": "not_checked",
                },
            })
    except Exception as exc:
        record.update({
            "status": "generation_failed",
            "generation_and_audit_seconds": round(time.perf_counter() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        })
    return record


def _markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# PyPulseqPP Native Catalogue Audit",
        "",
        f"- Provider: `{report['provider']}` `{report['provider_version']}`",
        f"- Catalogue entries: {report['catalogue_count']}",
        f"- Mode: `{report['mode']}`",
        f"- Passed: {report['summary'].get('passed', 0)}",
        f"- Validation failed: {report['summary'].get('validation_failed', 0)}",
        f"- Generation failed: {report['summary'].get('generation_failed', 0)}",
        "",
        "| Sequence | Status | Parameters | Format / extensions | Chain | Soft Delay candidates |",
        "|---|---|---|---|---:|---:|",
    ]
    for item in report["sequences"]:
        params = ", ".join(
            f"{row['id']} ({row['unit'] or 'unit n/a'})"
            for row in item.get("parameters", [])
        ) or "-"
        extensions = ", ".join(item.get("extension_names", [])) or "-"
        versions = sorted({
            file.get("pulseq_version")
            for file in item.get("files", []) if file.get("pulseq_version")
        })
        format_text = ", ".join(versions + ([extensions] if extensions != "-" else [])) or "-"
        chain_count = item.get("sequence_count", "-")
        candidates = item.get("delay_only_candidate_blocks", "-")
        lines.append(
            f"| `{item['name']}` | `{item['status']}` | {params} | {format_text} "
            f"| {chain_count} | {candidates} |"
        )
        if item.get("error"):
            lines.extend(["", f"**{item['name']} error:** `{item['error']}`"])

    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- Delay-only candidate blocks are structural candidates, not approved Soft Delay mappings.",
        "- This report does not perturb TE/TR or prove parameter-to-block sensitivity.",
        "- A successful round trip is a format/structure check, not proof of physical correctness.",
        "- Simulation, reconstruction, scanner limits, and hardware execution are not checked.",
        "- The audit deliberately uses PyPulseqPP's own writer/reader. It does not use the current",
        "  MRI4ALL registry preflight, whose extension allowlist has not yet been expanded for",
        "  Native `ROTATIONS` and `RF_SHIMS` extensions.",
        "",
    ])
    return "\n".join(lines)


def run_audit(*, selected: list[str] | None = None, metadata_only: bool = False) -> dict[str, Any]:
    ppp = native.provider()
    sequences = native._sequences()
    catalogue = native.list_sequences()
    if len(catalogue) != EXPECTED_CATALOGUE_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_CATALOGUE_SIZE} sequences in PyPulseqPP "
            f"{native.PROVIDER_VERSION}, found {len(catalogue)}"
        )
    names = selected if selected else catalogue
    unknown = sorted(set(names) - set(catalogue))
    if unknown:
        raise ValueError("Unknown PyPulseqPP sequence(s): " + ", ".join(unknown))

    records = [
        _audit_one(name, sequences, ppp, metadata_only=metadata_only)
        for name in names
    ]
    summary = dict(Counter(item["status"] for item in records))
    return {
        "schema_version": 1,
        "provider": "pypulseqpp",
        "provider_version": native.PROVIDER_VERSION,
        "catalogue_count": len(catalogue),
        "selected_count": len(names),
        "mode": "metadata_only" if metadata_only else "generate_write_read_audit",
        "summary": summary,
        "sequences": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("tmp/pypulseqpp-catalogue-audit"),
        help="Directory for catalogue.json and catalogue.md",
    )
    parser.add_argument(
        "--sequence", action="append", default=None,
        help="Audit one sequence (repeat the option to select several); default: all 28",
    )
    parser.add_argument(
        "--metadata-only", action="store_true",
        help="Read signatures and parameter schemas without generating .seq files",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_sequences",
        help="Print the pinned catalogue names and exit",
    )
    args = parser.parse_args(argv)

    try:
        if args.list_sequences:
            print(json.dumps({
                "provider": "pypulseqpp",
                "version": native.PROVIDER_VERSION,
                "sequences": native.list_sequences(),
            }, indent=2, ensure_ascii=False))
            return 0

        report = run_audit(selected=args.sequence, metadata_only=args.metadata_only)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "catalogue.json"
        markdown_path = args.output_dir / "catalogue.md"
        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        markdown_path.write_text(_markdown_report(report), encoding="utf-8")
        print(f"JSON report: {json_path.resolve()}")
        print(f"Markdown report: {markdown_path.resolve()}")
        print("Summary: " + json.dumps(report["summary"], ensure_ascii=False))
        if report["summary"].get("generation_failed", 0):
            return 1
        if report["summary"].get("validation_failed", 0):
            return 1
        return 0
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
