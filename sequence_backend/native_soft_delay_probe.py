"""Incremental, two-stage Soft Delay sensitivity probe for PyPulseqPP sequences.

The first perturbation is a cheap screen. Only parameters that change pure
Delay-block durations without changing any event library receive a second
perturbation to confirm an affine mapping. SequenceLibraries snapshots avoid
re-decoding every RF/gradient/ADC waveform for every block.

This is an offline design aid, not a physical, reconstruction, simulation, or
scanner approval.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from . import parameter_schema as typed
from . import pypulseqpp_adapter as native
from .registry import ImportRejected
from .soft_delay import PHYSICAL_SLOTS as _PHYSICAL_SLOTS, _event_list
from .native_soft_delay import library_differences as _library_differences, block_raster as _block_raster

_SCHEMA_VERSION = 3

_RETRYABLE_PARAMETER_STATUSES = {"probe_failed", "confirmation_failed"}


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _topology_changed(left, right):
    return (
        left.blocks.shape != right.blocks.shape
        or left.block_durations.shape != right.block_durations.shape
    )


def _changed_duration_ids(base, changed):
    before = np.asarray(base.block_durations, dtype=float)
    after = np.asarray(changed.block_durations, dtype=float)
    if before.shape != after.shape:
        return None
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
        raise ImportRejected("Non-finite block duration in native sequence")
    # Block durations are raster-rounded. The tolerance only removes floating
    # representation noise; it is intentionally much smaller than one raster.
    return [int(index) + 1 for index in np.flatnonzero(np.abs(after - before) > 1e-12)]


def _is_soft_delay_eligible(sequence, tables, block_id):
    """Only empty physical blocks, optionally carrying labels, are candidates."""
    row = block_id - 1
    if row < 0 or row >= tables.blocks.shape[0]:
        return False
    # SequenceLibraries.blocks columns are RF, gx, gy, gz, ADC, extension.
    # This rejects physical events without decoding their waveforms.
    if np.any(np.asarray(tables.blocks[row, :5]) != 0):
        return False
    block = sequence.get_block(block_id)
    if any(getattr(block, slot, None) is not None for slot in _PHYSICAL_SLOTS):
        return False
    if _event_list(getattr(block, "trig", None)):
        return False
    # Be conservative about non-label extensions. Label events are explicitly
    # allowed to coexist with DELAYS and are preserved by the materializer.
    if any(getattr(block, name, None) is not None
           for name in ("soft_delay", "rotation", "rf_shim")):
        return False
    labels = _event_list(getattr(block, "label", None))
    return all(getattr(label, "type", None) in {"labelset", "labelinc"}
               for label in labels)


def _probe_step(value, raster, row=None):
    """Choose a perturbation in the parameter's canonical unit."""
    row = row or {}
    kind = row.get("type", "number")
    unit = row.get("unit", "s")
    lower = row.get("min")
    upper = row.get("max")
    span = None if lower is None or upper is None else float(upper) - float(lower)

    if kind == "integer":
        scale = max(abs(float(value)) * 0.002,
                    0.0 if span is None else span * 0.002,
                    1.0)
        return max(1, int(math.ceil(scale)))
    if unit == "s":
        return max(20.0 * raster, abs(float(value)) * 0.002, 1e-6)
    return max(abs(float(value)) * 0.002,
               0.0 if span is None else span * 0.002,
               1e-3)


def _probe_delta(value, row, raster):
    """Choose a two-step perturbation without leaving declared bounds."""
    step = _probe_step(value, raster, row)
    integer = row.get("type") == "integer"
    lower = row.get("min")
    upper = row.get("max")
    lower_room = math.inf if lower is None else float(value) - float(lower)
    upper_room = math.inf if upper is None else float(upper) - float(value)

    if upper_room >= 2.0 * step or math.isinf(upper_room):
        return int(step) if integer else float(step)
    if lower_room >= 2.0 * step or math.isinf(lower_room):
        return -int(step) if integer else -float(step)

    positive = upper_room >= lower_room
    room = upper_room if positive else lower_room
    if not math.isfinite(room) or room <= 0:
        return None

    if integer:
        bounded = min(int(step), int(math.floor(room / 2.0)))
    else:
        bounded = min(float(step), room * 0.49)
    if bounded <= 0:
        return None
    return bounded if positive else -bounded


def _linear_mapping(value, step, durations, raster):
    d0, d1, d2 = map(float, durations)
    slope1 = (d1 - d0) / step
    slope2 = (d2 - d1) / step
    scale = max(abs(slope1), abs(slope2), 1e-12)
    tolerance = max(0.05 * scale, 2.0 * raster / abs(step) * scale)
    if not (math.isfinite(slope1) and math.isfinite(slope2)):
        return None
    if abs(slope1) <= 1e-12 or abs(slope2) <= 1e-12:
        return None
    if abs(slope1 - slope2) > tolerance:
        return None
    slope = (slope1 + slope2) / 2.0
    factor = 1.0 / slope
    offset = d0 - float(value) / factor
    if not (math.isfinite(factor) and factor != 0 and math.isfinite(offset)):
        return None
    return {
        "factor": factor,
        "offset_s": offset,
        "default_duration_s": d0,
        "slope_duration_per_parameter": slope,
    }


def _generate_chain(sequence_name, values, ppp):
    sequences = native._sequences()
    result = getattr(sequences, sequence_name)(**values)
    return native._sequence_list(result, ppp)


def _chain_snapshots(chain):
    return [sequence.libraries() for sequence in chain]


def _chain_metadata(chain, snapshots):
    members = []
    for index, (sequence, tables) in enumerate(zip(chain, snapshots)):
        durations = np.asarray(tables.block_durations, dtype=float)
        members.append({
            "chain_index": index,
            "blocks": int(len(durations)),
            "duration_s": float(np.sum(durations, dtype=np.float64)),
            "block_duration_raster_s": _block_raster(sequence),
        })
    return members


def _compare_event_libraries(base_chain, other_chain, base_tables, other_tables):
    if len(base_chain) != len(other_chain):
        return {"topology": "sequence_chain_length"}
    for index, (base, other, left, right) in enumerate(
        zip(base_chain, other_chain, base_tables, other_tables)
    ):
        if _topology_changed(left, right):
            return {"topology": f"block_count_chain_{index}"}
    differences = {}
    for index, (left, right) in enumerate(zip(base_tables, other_tables)):
        changed = _library_differences(left, right)
        if changed:
            differences[str(index)] = changed
    return differences


def _parameter_result(parameter, value, status, reason, **extra):
    result = {
        "parameter": parameter,
        "default": value,
        "status": status,
        "reason": reason,
        "mappings": [],
    }
    result.update(extra)
    return result


def _probe_parameter(sequence_name, base_values, base_chain, base_tables,
                    parameter, ppp, progress, parameter_row=None):
    """Probe one editable parameter and classify whether it can be a Soft Delay.

    Numeric parameters are tested in their canonical units. Integer parameters
    retain integer values. Boolean, string, Auto and discrete-choice parameters
    are reported but are not treated as continuous Soft Delay candidates.
    """
    row = parameter_row or {
        "id": parameter, "type": "number", "unit": "s",
        "min": None, "max": None, "choices": [],
    }
    value = base_values[parameter]
    if value is None:
        return _parameter_result(parameter, None, "auto_not_probeable",
                                 "Optional parameter defaults to Auto/None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _parameter_result(parameter, value, "not_numeric",
                                 "Parameter is not a numeric field")
    if row.get("type", "number") not in {"number", "integer"}:
        return _parameter_result(parameter, value, "not_numeric",
                                 "Parameter is not a continuous numeric field")
    if row.get("choices"):
        return _parameter_result(parameter, value, "discrete_choices_not_probeable",
                                 "Discrete choices cannot be represented by a continuous Soft Delay")

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        return _parameter_result(parameter, value, "invalid_default",
                                 "Numeric parameter default is not finite")

    raster = min(_block_raster(sequence) for sequence in base_chain)
    delta = _probe_delta(numeric_value, row, raster)
    if delta is None:
        return _parameter_result(
            parameter, value, "no_safe_probe_step",
            "No two-step perturbation fits inside the declared parameter range",
        )

    integer = row.get("type") == "integer"
    if integer:
        delta = int(delta)
        first_value = int(value) + delta
        second_value = int(value) + 2 * delta
    else:
        delta = float(delta)
        first_value = numeric_value + delta
        second_value = numeric_value + 2.0 * delta

    unit = row.get("unit", "")
    probe_meta = {"step": abs(float(delta)), "step_unit": unit}
    if unit == "s":
        probe_meta["step_s"] = abs(float(delta))

    first_values = dict(base_values)
    first_values[parameter] = first_value
    progress(
        f"{parameter}: screening at {delta:+.6g} {unit or 'unit'}; "
        "generating one perturbed sequence"
    )
    started = time.perf_counter()
    try:
        first_chain = _generate_chain(sequence_name, first_values, ppp)
        first_tables = _chain_snapshots(first_chain)
    except Exception as exc:
        return _parameter_result(
            parameter, value, "probe_failed",
            f"Screening generation failed: {type(exc).__name__}: {exc}",
            **probe_meta, elapsed_s=time.perf_counter() - started,
        )

    if len(first_chain) != len(base_chain):
        return _parameter_result(
            parameter, value, "topology_changed",
            "Sequence-chain length changed during screening",
            **probe_meta, elapsed_s=time.perf_counter() - started,
        )
    for left, right in zip(base_tables, first_tables):
        if _topology_changed(left, right):
            return _parameter_result(
                parameter, value, "topology_changed",
                "Block count changed during screening",
                **probe_meta, elapsed_s=time.perf_counter() - started,
            )

    event_differences = _compare_event_libraries(
        base_chain, first_chain, base_tables, first_tables
    )
    if event_differences:
        return _parameter_result(
            parameter, value, "generator_only",
            "Event libraries changed; parameter cannot be represented by delay durations alone",
            **probe_meta, event_library_differences=event_differences,
            elapsed_s=time.perf_counter() - started,
        )

    changed_by_chain = []
    for base_snapshot, first_snapshot in zip(base_tables, first_tables):
        changed = _changed_duration_ids(base_snapshot, first_snapshot)
        if changed is None:
            return _parameter_result(
                parameter, value, "topology_changed",
                "Block-duration table shape changed",
                **probe_meta, elapsed_s=time.perf_counter() - started,
            )
        changed_by_chain.append(changed)

    changed_pairs = [
        (chain_index, block_id)
        for chain_index, block_ids in enumerate(changed_by_chain)
        for block_id in block_ids
    ]
    if not changed_pairs:
        return _parameter_result(
            parameter, value, "no_delay_sensitivity",
            "No block duration changed at the screening perturbation",
            **probe_meta, changed_blocks=[],
            elapsed_s=time.perf_counter() - started,
        )

    ineligible = []
    for chain_index, block_id in changed_pairs:
        if not _is_soft_delay_eligible(
            base_chain[chain_index], base_tables[chain_index], block_id
        ) or not _is_soft_delay_eligible(
            first_chain[chain_index], first_tables[chain_index], block_id
        ):
            ineligible.append({"chain_index": chain_index, "block_id": block_id})
    if ineligible:
        return _parameter_result(
            parameter, value, "generator_only",
            "At least one changed-duration block contains a physical or unsupported extension event",
            **probe_meta,
            changed_blocks=[{"chain_index": c, "block_id": b} for c, b in changed_pairs],
            ineligible_blocks=ineligible,
            elapsed_s=time.perf_counter() - started,
        )

    progress(
        f"{parameter}: {len(changed_pairs)} provisional delay-only block(s); "
        "confirming linearity"
    )
    second_values = dict(base_values)
    second_values[parameter] = second_value
    try:
        second_chain = _generate_chain(sequence_name, second_values, ppp)
        second_tables = _chain_snapshots(second_chain)
    except Exception as exc:
        return _parameter_result(
            parameter, value, "confirmation_failed",
            f"Confirmation generation failed: {type(exc).__name__}: {exc}",
            **probe_meta,
            changed_blocks=[{"chain_index": c, "block_id": b} for c, b in changed_pairs],
            elapsed_s=time.perf_counter() - started,
        )

    if len(second_chain) != len(base_chain):
        return _parameter_result(
            parameter, value, "topology_changed",
            "Sequence-chain length changed during confirmation",
            **probe_meta, elapsed_s=time.perf_counter() - started,
        )
    event_differences = _compare_event_libraries(
        base_chain, second_chain, base_tables, second_tables
    )
    if event_differences:
        return _parameter_result(
            parameter, value, "generator_only",
            "Event libraries changed during confirmation",
            **probe_meta, event_library_differences=event_differences,
            elapsed_s=time.perf_counter() - started,
        )

    mappings = []
    changed_second_pairs = []
    for chain_index, (base_snapshot, second_snapshot) in enumerate(
        zip(base_tables, second_tables)
    ):
        changed = _changed_duration_ids(base_snapshot, second_snapshot)
        if changed is None:
            return _parameter_result(
                parameter, value, "topology_changed",
                "Block-duration table shape changed during confirmation",
                **probe_meta, elapsed_s=time.perf_counter() - started,
            )
        changed_second_pairs.extend((chain_index, block_id) for block_id in changed)

    if set(changed_pairs) != set(changed_second_pairs):
        return _parameter_result(
            parameter, value, "nonlinear_or_conditional_mapping",
            "The set of duration-changing blocks differed between the two perturbations",
            **probe_meta,
            screening_blocks=[{"chain_index": c, "block_id": b} for c, b in changed_pairs],
            confirmation_blocks=[{"chain_index": c, "block_id": b} for c, b in changed_second_pairs],
            elapsed_s=time.perf_counter() - started,
        )

    for chain_index, block_id in changed_pairs:
        if not _is_soft_delay_eligible(
            second_chain[chain_index], second_tables[chain_index], block_id
        ):
            return _parameter_result(
                parameter, value, "generator_only",
                "A changed-duration block was not delay-only during confirmation",
                **probe_meta, elapsed_s=time.perf_counter() - started,
            )

        d0 = float(base_tables[chain_index].block_durations[block_id - 1])
        d1 = float(first_tables[chain_index].block_durations[block_id - 1])
        d2 = float(second_tables[chain_index].block_durations[block_id - 1])
        mapping = _linear_mapping(
            numeric_value, delta, (d0, d1, d2),
            _block_raster(base_chain[chain_index]),
        )
        if mapping is None:
            return _parameter_result(
                parameter, value, "nonlinear_or_conditional_mapping",
                f"Block {block_id} in chain member {chain_index} did not show an affine duration response",
                **probe_meta, elapsed_s=time.perf_counter() - started,
            )
        mappings.append({"chain_index": chain_index, "block_id": block_id, **mapping})

    return _parameter_result(
        parameter, value, "soft_delay_candidate",
        "Only label-compatible pure delay-block durations changed linearly at the tested values",
        **probe_meta,
        probe_values=[value, first_value, second_value],
        changed_blocks=[{"chain_index": c, "block_id": b} for c, b in changed_pairs],
        mappings=mappings,
        elapsed_s=time.perf_counter() - started,
        probe_step=abs(float(delta)),
        probe_step_unit=unit,
    )


def _apply_conflicts(parameter_results):
    owners = {}
    for result in parameter_results:
        if result.get("status") not in {"soft_delay_candidate", "conflicting_parameter_mapping"}:
            continue
        for mapping in result.get("mappings", []):
            key = (mapping["chain_index"], mapping["block_id"])
            owners.setdefault(key, []).append(result["parameter"])
    conflicts = [
        {"chain_index": key[0], "block_id": key[1], "parameters": sorted(set(names))}
        for key, names in owners.items() if len(set(names)) > 1
    ]
    conflicted = {
        (item["chain_index"], item["block_id"])
        for item in conflicts
    }
    for result in parameter_results:
        if result.get("status") not in {"soft_delay_candidate", "conflicting_parameter_mapping"}:
            continue
        if any((m["chain_index"], m["block_id"]) in conflicted
               for m in result.get("mappings", [])):
            result["status"] = "conflicting_parameter_mapping"
            result["reason"] = "At least one delay block responds to more than one editable parameter"
    return conflicts


def _sequence_done(record):
    if record.get("status") != "probe_complete":
        return False
    expected = record.get("editable_parameter_count")
    parameters = record.get("parameters", [])
    if expected is None or len(parameters) != expected:
        return False
    return not any(
        item.get("status") in _RETRYABLE_PARAMETER_STATUSES
        for item in parameters
    )


def probe_sequence(sequence_name, record=None, *, progress=None, checkpoint=None):
    """Probe every editable parameter, checkpointing each completed analysis."""
    progress = progress or (lambda message: print(message, flush=True))
    checkpoint = checkpoint or (lambda _record: None)
    started = time.perf_counter()
    ppp = native.provider()
    schema = native.describe(sequence_name)
    values = typed.select_values(schema["parameters"], {})
    editable_parameters = [
        row for row in schema["parameters"]
        if row.get("editable", True) is True
    ]
    time_parameters = [
        row for row in editable_parameters
        if row["unit"] == "s" and row["type"] == "number"
    ]
    record = record or {"sequence_name": sequence_name, "parameters": []}
    record.update({
        "sequence_name": sequence_name,
        "provider": "pypulseqpp",
        "provider_version": native.PROVIDER_VERSION,
        "status": "running",
        "default_parameter_values": values,
        "time_parameter_count": len(time_parameters),
        "editable_parameter_count": len(editable_parameters),
    })

    progress(f"{sequence_name}: generating baseline sequence")
    base_chain = _generate_chain(sequence_name, values, ppp)
    base_tables = _chain_snapshots(base_chain)
    record["sequence_chain_length"] = len(base_chain)
    record["chain_members"] = _chain_metadata(base_chain, base_tables)
    record["scope"] = (
        "all editable parameters are inspected; only continuous numeric "
        "parameters can become Soft Delay candidates; no physical, "
        "reconstruction, simulation, or hardware approval"
    )
    checkpoint(record)
    progress(
        f"{sequence_name}: baseline ready; chain={len(base_chain)}, blocks="
        + str(sum(item["blocks"] for item in record["chain_members"]))
    )

    editable_ids = {row["id"] for row in editable_parameters}
    existing = {
        item["parameter"]: item
        for item in record.get("parameters", [])
        if item.get("parameter") in editable_ids
    }
    for index, row in enumerate(editable_parameters, start=1):
        parameter = row["id"]
        previous = existing.get(parameter)
        if previous is not None and previous.get("status") not in _RETRYABLE_PARAMETER_STATUSES:
            progress(
                f"{sequence_name} [{index}/{len(editable_parameters)}] "
                f"{parameter}: reused checkpoint"
            )
            continue
        progress(
            f"{sequence_name} [{index}/{len(editable_parameters)}] "
            f"{parameter}: starting"
        )
        result = _probe_parameter(
            sequence_name, values, base_chain, base_tables, parameter, ppp,
            lambda message: progress(
                f"{sequence_name} [{index}/{len(editable_parameters)}] {message}"
            ),
            parameter_row=row,
        )
        existing[parameter] = result
        record["parameters"] = list(existing.values())
        record["elapsed_s"] = time.perf_counter() - started
        checkpoint(record)
        progress(
            f"{sequence_name} [{index}/{len(editable_parameters)}] "
            f"{parameter}: {result['status']} "
            f"({len(result.get('mappings', []))} mapping(s))"
        )

    record["parameters"] = [
        existing[row["id"]] for row in editable_parameters if row["id"] in existing
    ]
    record["conflicts"] = _apply_conflicts(record["parameters"])
    record["status"] = "probe_complete"
    record["elapsed_s"] = time.perf_counter() - started
    checkpoint(record)
    progress(f"{sequence_name}: complete in {record['elapsed_s']:.2f}s")
    return record


def _summary(report):
    sequence_counts = Counter(item.get("status", "unknown") for item in report["sequences"])
    parameter_counts = Counter(
        parameter.get("status", "unknown")
        for sequence in report["sequences"]
        for parameter in sequence.get("parameters", [])
    )
    report["summary"] = {
        "sequences": dict(sorted(sequence_counts.items())),
        "parameters": dict(sorted(parameter_counts.items())),
    }
    report["run"]["completed_sequences"] = sum(
        1 for item in report["sequences"] if _sequence_done(item)
    )
    report["run"]["completed_parameters"] = sum(
        len(item.get("parameters", [])) for item in report["sequences"]
    )
    report["run"]["updated_at"] = _utc_now()


def _markdown(report):
    run = report["run"]
    lines = [
        "# PyPulseqPP Native Soft Delay Sensitivity Probe",
        "",
        f"- Provider: `{report['provider']}` `{report['provider_version']}`",
        f"- Run status: `{run['status']}`",
        f"- Completed sequences: {run['completed_sequences']}/{len(run['selected_sequences'])}",
        f"- Completed parameter probes: {run['completed_parameters']}",
        "",
        "| Sequence | Parameter | Status | Candidate blocks | Probe step | Elapsed (s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for sequence in report["sequences"]:
        parameters = sequence.get("parameters", [])
        if not parameters:
            lines.append(f"| `{sequence['sequence_name']}` | — | `{sequence.get('status', 'running')}` | 0 | — | — |")
        for parameter in parameters:
            count = len(parameter.get("mappings", []))
            step = parameter.get("step")
            step_unit = parameter.get("step_unit", "")
            if step is None and parameter.get("step_s") is not None:
                step = parameter["step_s"]
                step_unit = step_unit or "s"
            elapsed = parameter.get("elapsed_s")
            step_text = "—" if step is None else f"{step:.6g} {step_unit}".strip()
            elapsed_text = "—" if elapsed is None else f"{elapsed:.3f}"
            lines.append(
                f"| `{sequence['sequence_name']}` | `{parameter['parameter']}` | "
                f"`{parameter['status']}` | {count} | {step_text} | {elapsed_text} |"
            )
    lines.extend([
        "", "## Interpretation limits", "",
        "- The first perturbation is a screen; only provisional candidates receive a second perturbation.",
        "- Event libraries are compared through PyPulseqPP SequenceLibraries snapshots; block durations are compared separately.",
        "- Only changed-duration blocks with no RF, gradient, ADC, or trigger and with labels only are considered candidates.",
        "- A candidate is local to the tested default neighbourhood. It is not proof of global linearity or physical TE/TR correctness.",
        "- Every editable parameter is listed; continuous numeric parameters are perturbed, while Auto/None, boolean, string, and discrete-choice parameters are reported without a continuous Soft Delay probe.",
        "- Simulation, reconstruction, scanner limits, and hardware execution are not checked.",
        "",
    ])
    return "\n".join(lines)


def _persist(output_dir, report):
    _summary(report)
    json_path = output_dir / "soft-delay-probe.json"
    markdown_path = output_dir / "soft-delay-probe.md"
    json_tmp = json_path.with_suffix(".json.tmp")
    md_tmp = markdown_path.with_suffix(".md.tmp")
    json_tmp.write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_tmp.write_text(_markdown(report), encoding="utf-8")
    os.replace(json_tmp, json_path)
    os.replace(md_tmp, markdown_path)


def _new_report(selected):
    now = _utc_now()
    return {
        "schema_version": _SCHEMA_VERSION,
        "provider": "pypulseqpp",
        "provider_version": native.PROVIDER_VERSION,
        "run": {
            "status": "running",
            "selected_sequences": list(selected),
            "started_at": now,
            "updated_at": now,
            "completed_sequences": 0,
            "completed_parameters": 0,
            "current_sequence": None,
            "current_parameter": None,
            "current_stage": None,
        },
        "summary": {"sequences": {}, "parameters": {}},
        "sequences": [],
    }


def _load_resume(json_path, selected):
    if not json_path.is_file():
        raise ImportRejected("Cannot resume: checkpoint JSON does not exist")
    report = json.loads(json_path.read_text(encoding="utf-8"))
    version = report.get("schema_version")
    if version not in {2, _SCHEMA_VERSION}:
        raise ImportRejected("Checkpoint schema version does not match this probe")
    if version == 2:
        # v2 only probed seconds-valued floats. Re-run its parameter probes so
        # the upgraded report contains every editable parameter.
        for sequence in report.get("sequences", []):
            sequence["parameters"] = []
            sequence.pop("editable_parameter_count", None)
    report["schema_version"] = _SCHEMA_VERSION
    if report.get("provider_version") != native.PROVIDER_VERSION:
        raise ImportRejected("Checkpoint PyPulseqPP version does not match the installed provider")
    if report.get("run", {}).get("selected_sequences") != list(selected):
        raise ImportRejected("Resume sequence selection differs from the original run")
    report["run"]["status"] = "running"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", action="append", default=[],
                        help="Probe one sequence; repeat to select multiple. Default: all 28.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--list", action="store_true", help="List the pinned native catalogue and exit")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from soft-delay-probe.json in the output directory")
    args = parser.parse_args(argv)
    try:
        names = native.list_sequences()
        if args.list:
            print(json.dumps({"provider": "pypulseqpp", "version": native.PROVIDER_VERSION,
                              "sequences": names}, indent=2))
            return 0
        if args.output_dir is None:
            raise ImportRejected("--output-dir is required unless --list is used")
        selected = list(dict.fromkeys(args.sequence or names))
        unknown = sorted(set(selected) - set(names))
        if unknown:
            raise ImportRejected("Unknown native sequence(s): " + ", ".join(unknown))
        output_dir = args.output_dir.expanduser().absolute()
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "soft-delay-probe.json"
        if args.resume:
            report = _load_resume(json_path, selected)
        else:
            if any(output_dir.iterdir()):
                raise ImportRejected("Output directory is not empty; use --resume or choose a new directory")
            report = _new_report(selected)
            _persist(output_dir, report)

        records = {item["sequence_name"]: item for item in report["sequences"]}
        try:
            for index, name in enumerate(selected, start=1):
                record = records.get(name)
                if record is not None and _sequence_done(record):
                    print(f"[{index}/{len(selected)}] {name}: already complete; skipped", flush=True)
                    continue
                if record is None:
                    record = {"sequence_name": name, "status": "running", "parameters": []}
                    report["sequences"].append(record)
                    records[name] = record
                record["status"] = "running"
                report["run"].update(current_sequence=name, current_parameter=None,
                                     current_stage="baseline")
                _persist(output_dir, report)

                def progress(message, *, _index=index, _name=name):
                    report["run"]["current_sequence"] = _name
                    report["run"]["current_stage"] = message
                    print(f"[{_index}/{len(selected)}] {message}", flush=True)
                    _persist(output_dir, report)

                def checkpoint(updated, *, _name=name):
                    records[_name] = updated
                    report["run"]["current_sequence"] = _name
                    _persist(output_dir, report)

                try:
                    probe_sequence(name, record, progress=progress, checkpoint=checkpoint)
                except KeyboardInterrupt:
                    record["status"] = "interrupted"
                    report["run"].update(status="interrupted", current_sequence=name)
                    _persist(output_dir, report)
                    print("Interrupted. Completed parameter results are checkpointed; rerun with --resume.", flush=True)
                    return 130
                except Exception as exc:
                    record["status"] = "generation_failed"
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    checkpoint(record)
                    print(f"[{index}/{len(selected)}] {name}: generation_failed: {exc}", flush=True)

            report["run"].update(status="complete", current_sequence=None,
                                 current_parameter=None, current_stage=None)
            _persist(output_dir, report)
        except KeyboardInterrupt:
            report["run"]["status"] = "interrupted"
            _persist(output_dir, report)
            print("Interrupted. Completed parameter results are checkpointed; rerun with --resume.", flush=True)
            return 130

        print("JSON report:", json_path)
        print("Markdown report:", output_dir / "soft-delay-probe.md")
        print("Summary:", json.dumps(report["summary"], sort_keys=True))
        return 0 if all(_sequence_done(item) for item in report["sequences"]) else 1
    except Exception as exc:
        print(f"REJECTED: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
