"""Offline GRE 2D Native Soft Delay proof of concept.

This POC consumes the completed R4 sensitivity report, injects one shared TR
Soft Delay into the verified pure-delay blocks, writes and reloads a 1.5.1
Soft Delay template, applies a nearby TR value, and compares the resulting
fixed execution against a fresh PyPulseqPP generator output.

It is deliberately limited to the GRE 2D default protocol and the local TR
neighbourhood recorded in the R4 report. It does not modify SequenceLibrary,
scan tasks, or hardware execution paths.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from . import parameter_schema as typed
from . import pypulseqpp_adapter as native
from .registry import ImportRejected, inspect_file, preflight

SEQUENCE_NAME = "gre2D_sequence"
PARAMETER_NAME = "tr"
SOFT_DELAY_HINT = "TR"
PHYSICAL_SLOTS = ("rf", "gx", "gy", "gz", "adc")


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def _definition_scalar(definitions, name):
    """Read a scalar numeric Pulseq definition.

    PyPulseqPP's Pulseq text reader represents every numeric definition as a
    vector, including definitions that contain exactly one value (for example
    ``TR 0.251`` becomes ``{"TR": [0.251]}``). Accept scalar and singleton
    vector representations, but reject multi-value or non-finite definitions.
    """
    require(name in definitions, f"Missing numeric definition {name}")
    try:
        values = np.asarray(definitions[name], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ImportRejected(f"Definition {name} is not numeric") from exc
    require(values.size == 1,
            f"Definition {name} must contain exactly one numeric value")
    value = float(values.reshape(-1)[0])
    require(math.isfinite(value), f"Definition {name} must be finite")
    return value


def event_list(value):
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def label_signature(block):
    labels = event_list(getattr(block, "label", None))
    result = []
    for label in labels:
        kind = getattr(label, "type", None)
        require(kind in {"labelset", "labelinc"}, "Unsupported extension on candidate block")
        result.append((str(kind), str(label.label), int(label.value)))
    return result


def load_probe_report(path):
    path = Path(path).expanduser()
    require(path.is_file() and not path.is_symlink(), "R4 probe report does not exist")
    raw = path.read_bytes()
    try:
        payload = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        report = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportRejected(f"Cannot read R4 probe report: {exc}") from exc
    require(isinstance(report, dict) and report.get("schema_version") == 2,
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



def measure_gre2d(sequence):
    """Measure GRE 2D timing while allowing non-acquiring dummy excitations.

    PyPulseqPP's GRE 2D generator emits RF dummy repetitions before the first
    acquired line. Those excitations are present in ``t_excitation`` but have
    no ADC readout, so the single-excitation/one-readout helper in
    ``soft_delay.measure_gre`` is intentionally too strict for this sequence.
    Here each ADC readout is paired with its immediately preceding excitation.
    """
    k, _, excitation_times, refocusing_times, adc_times = sequence.calculate_kspace()
    excitation_times = np.asarray(excitation_times, dtype=float)
    refocusing_times = np.asarray(refocusing_times, dtype=float)
    adc_times = np.asarray(adc_times, dtype=float)
    k = np.asarray(k, dtype=float)

    blocks = [sequence.get_block(index) for index in sequence.block_events]
    adc_counts = [int(block.adc.num_samples) for block in blocks
                  if getattr(block, "adc", None) is not None]
    rf_uses = [str(block.rf.use) for block in blocks
               if getattr(block, "rf", None) is not None]
    require(len(adc_counts) >= 2 and len(set(adc_counts)) == 1
            and adc_counts[0] >= 2,
            "GRE 2D POC requires at least two equal-length ADC readouts")
    require(rf_uses and all(use == "excitation" for use in rf_uses)
            and len(rf_uses) == excitation_times.size,
            "GRE 2D POC requires one excitation timestamp per excitation RF event")

    readout_count, sample_count = len(adc_counts), adc_counts[0]
    require(k.shape == (3, readout_count * sample_count)
            and adc_times.shape == (readout_count * sample_count,)
            and excitation_times.ndim == 1 and excitation_times.size >= readout_count
            and refocusing_times.size == 0
            and all(np.all(np.isfinite(value)) for value in
                    (k, adc_times, excitation_times)),
            "Not a supported GRE 2D Cartesian acquisition profile")
    require(np.all(np.diff(excitation_times) > 0),
            "GRE 2D excitation timestamps are not strictly increasing")

    adc_by_readout = adc_times.reshape(readout_count, sample_count)
    # Dummy RF excitations have no ADC. Match each acquired readout to the
    # latest excitation centre before its first ADC sample. A readout must
    # finish before the next excitation and each acquired shot is unique.
    excitation_indices = np.searchsorted(
        excitation_times, adc_by_readout[:, 0], side="right"
    ) - 1
    require(np.all(excitation_indices >= 0),
            "An ADC readout occurs before its excitation")
    require(np.unique(excitation_indices).size == readout_count
            and np.all(np.diff(excitation_indices) > 0),
            "GRE 2D readouts do not map one-to-one to distinct excitations")
    last_sample_indices = np.searchsorted(
        excitation_times, adc_by_readout[:, -1], side="right"
    ) - 1
    require(np.array_equal(last_sample_indices, excitation_indices),
            "An ADC readout overlaps the following excitation")
    readout_excitation_times = excitation_times[excitation_indices]
    require(np.all(adc_by_readout[:, 0] > readout_excitation_times),
            "ADC/RF order is inconsistent")

    tr_values = np.diff(excitation_times)
    require(tr_values.size > 0 and np.all(tr_values > 0)
            and np.ptp(tr_values) <= 1e-9,
            "GRE 2D excitation TR is nonuniform or invalid")

    trajectory = k.reshape(3, readout_count, sample_count)
    if np.max(np.ptp(trajectory[1:], axis=2)) <= 1e-4:
        readout_axis = trajectory[0]
    else:
        direction = trajectory[:, 0, -1] - trajectory[:, 0, 0]
        norm = float(np.linalg.norm(direction))
        require(math.isfinite(norm) and norm > 0,
                "Degenerate physical GRE 2D readout direction")
        direction /= norm
        readout_axis = np.einsum("i,ijk->jk", direction, trajectory)
        perpendicular = trajectory - direction[:, None, None] * readout_axis[None, :, :]
        require(np.max(np.ptp(perpendicular, axis=2)) <= 1e-4,
                "GRE 2D readouts are not parallel")

    echo_times = []
    for line, times in zip(readout_axis, adc_by_readout, strict=True):
        difference = np.diff(line)
        require((np.all(difference > 0) or np.all(difference < 0))
                and line.min() < 0 < line.max(),
                "GRE 2D readout does not cross logical k_read=0 monotonically")
        order = np.argsort(line)
        echo_times.append(np.interp(0.0, line[order], times[order]))
    te_values = np.asarray(echo_times) - readout_excitation_times
    require(np.all(te_values > 0) and np.ptp(te_values) <= 1e-9,
            "GRE 2D TE is nonuniform or invalid")

    timing = {"TE": float(np.median(te_values)),
              "TR": float(np.median(tr_values))}
    physics = (k, readout_excitation_times, excitation_times,
               refocusing_times, adc_times)
    return timing, physics

def _generate_sequence(sequence_name, values, ppp):
    sequences = native._sequences()
    module = getattr(sequences, sequence_name)
    result = module(**values)
    chain = native._sequence_list(result, ppp)
    require(len(chain) == 1, "GRE 2D POC expects a single sequence, not a chain")
    return chain[0]


def _candidate_block(sequence, block_id, expected_duration):
    block = sequence.get_block(block_id)
    require(all(getattr(block, slot, None) is None for slot in PHYSICAL_SLOTS),
            f"Block {block_id} contains a physical event")
    require(not event_list(getattr(block, "trig", None))
            and getattr(block, "trigger", None) is None,
            f"Block {block_id} contains a trigger")
    require(getattr(block, "rotation", None) is None
            and getattr(block, "rf_shim", None) is None
            and getattr(block, "soft_delay", None) is None,
            f"Block {block_id} contains an unsupported extension")
    duration = float(sequence.block_durations[block_id])
    require(math.isfinite(duration) and duration > 0
            and math.isclose(duration, expected_duration, rel_tol=0.0, abs_tol=1e-12),
            f"Block {block_id} duration differs from the R4 mapping")
    return block, duration, label_signature(block)


def inject_soft_delays(sequence, profile, ppp):
    original_labels = {}
    for block_id in profile["block_ids"]:
        block, duration, labels = _candidate_block(
            sequence, block_id, profile["default_block_duration_s"]
        )
        original_labels[block_id] = labels
        events = [ppp.make_delay(duration), *event_list(getattr(block, "label", None))]
        events.append(ppp.make_soft_delay(
            SOFT_DELAY_HINT,
            numID=0,
            offset=profile["offset_s"],
            factor=profile["factor"],
            default_duration=duration,
        ))
        sequence.set_block(block_id, *events)
    defaults, errors, limits = sequence.get_default_soft_delay_values()
    require(not errors and set(defaults) == {SOFT_DELAY_HINT}
            and math.isclose(float(defaults[SOFT_DELAY_HINT]), profile["default_tr_s"],
                             rel_tol=0.0, abs_tol=1e-7),
            "PyPulseqPP did not recover the expected default TR Soft Delay")
    require(len(limits) == 1 and limits[0] is not None,
            "PyPulseqPP did not produce one consistent TR limit")
    for block_id in profile["block_ids"]:
        block = sequence.get_block(block_id)
        delay = getattr(block, "soft_delay", None)
        require(delay is not None and delay.hint == SOFT_DELAY_HINT
                and int(delay.numID) == 0
                and math.isclose(float(delay.factor), profile["factor"], abs_tol=1e-12)
                and math.isclose(float(delay.offset), profile["offset_s"], abs_tol=1e-12),
                f"Soft Delay did not round-trip on block {block_id}")
        require(label_signature(block) == original_labels[block_id],
                f"Label events changed during injection on block {block_id}")
    return original_labels


def verify_soft_delay_blocks(sequence, profile, original_labels):
    """Verify DELAYS metadata and its serialized default block duration.

    ``SoftDelayEvent.default_duration`` is an in-memory construction field; it
    is not part of Pulseq's DELAYS extension row. On readback, PyPulseqPP
    restores the delay's default from the block duration table, so validate
    ``sequence.block_durations`` and the derived defaults instead.
    """
    for block_id in profile["block_ids"]:
        block = sequence.get_block(block_id)
        delay = getattr(block, "soft_delay", None)
        duration = float(sequence.block_durations[block_id])
        require(delay is not None and delay.hint == SOFT_DELAY_HINT
                and int(delay.numID) == 0
                and math.isclose(float(delay.factor), profile["factor"], abs_tol=1e-12)
                and math.isclose(float(delay.offset), profile["offset_s"], abs_tol=1e-12),
                f"Soft Delay extension metadata changed after readback on block {block_id}")
        require(math.isclose(duration, profile["default_block_duration_s"],
                             rel_tol=0.0, abs_tol=1e-12),
                f"Soft Delay default block duration changed after readback on block {block_id}")
        require(label_signature(block) == original_labels[block_id],
                f"Label events changed after readback on block {block_id}")


def materialize_soft_delays(sequence, profile, ppp, original_labels):
    """Remove DELAYS links without decoding and re-registering physical events.

    PyPulseqPP's decoded RF/gradient events are suitable for inspection, but
    adding them to a new Sequence registers their waveform shapes again and
    can change the serialized RF/gradient/shape libraries. The pinned 0.0.58
    core exposes raw block IDs and a low-level set_block operation; use those
    to preserve every physical library reference and replace only the
    extension-chain head. The old Soft Delay rows remain allocated in memory,
    so the row-aware writer is used later to serialize only rows referenced
    by the complete block list.
    """
    candidate_ids = set(int(value) for value in profile["block_ids"])
    source_block_ids = [int(value) for value in sequence.block_events]
    require(source_block_ids == list(range(1, len(source_block_ids) + 1)),
            "GRE 2D blocks are not a contiguous 1-based sequence")
    require(hasattr(sequence, "_native")
            and callable(getattr(sequence._native, "set_block", None))
            and callable(getattr(sequence._native, "chain_extension", None)),
            "Pinned PyPulseqPP raw block API is unavailable")

    for block_id in source_block_ids:
        block = sequence.get_block(block_id)
        raw = sequence.get_raw_block_content_IDs(block_id)
        raw_extensions = np.asarray(raw.ext, dtype=np.int32)
        require(raw_extensions.ndim == 2 and raw_extensions.shape[0] == 2,
                f"Invalid raw extension chain on block {block_id}")

        soft_delay = getattr(block, "soft_delay", None)
        expected_labels = label_signature(block)
        if block_id in candidate_ids:
            require(soft_delay is not None
                    and soft_delay.hint == SOFT_DELAY_HINT
                    and int(soft_delay.numID) == 0
                    and math.isclose(float(soft_delay.factor), profile["factor"],
                                     rel_tol=0.0, abs_tol=1e-12)
                    and math.isclose(float(soft_delay.offset), profile["offset_s"],
                                     rel_tol=0.0, abs_tol=1e-12),
                    f"Missing or inconsistent TR Soft Delay on block {block_id}")
            require(expected_labels == original_labels[block_id],
                    f"Label events changed before materializing block {block_id}")
        else:
            require(soft_delay is None,
                    f"Unexpected Soft Delay outside mapped candidate block {block_id}")

        kept_links = []
        delays_seen = 0
        for column in range(raw_extensions.shape[1]):
            type_id = int(raw_extensions[0, column])
            reference_id = int(raw_extensions[1, column])
            type_name = sequence.get_extension_type_string(type_id)
            if type_name == "DELAYS":
                delays_seen += 1
                require(block_id in candidate_ids,
                        f"Unexpected DELAYS link on non-candidate block {block_id}")
                continue
            require(type_name in {"LABELSET", "LABELINC"},
                    f"Unsupported {type_name} extension on GRE 2D block {block_id}")
            kept_links.append((type_id, reference_id))

        if block_id in candidate_ids:
            require(delays_seen == 1,
                    f"Expected exactly one DELAYS link on candidate block {block_id}")
        else:
            require(delays_seen == 0,
                    f"Unexpected DELAYS link on non-candidate block {block_id}")

        # Rebuild only the extension chain, preserving its original order.
        new_head = 0
        for type_id, reference_id in reversed(kept_links):
            new_head = sequence._native.chain_extension(
                type_id, reference_id, new_head
            )

        duration = float(sequence.block_durations[block_id])
        require(math.isfinite(duration) and duration > 0,
                f"Invalid materialized duration on block {block_id}")
        physical_ids = tuple(int(getattr(raw, name)) for name in
                             ("rf", "gx", "gy", "gz", "adc"))
        sequence._native.set_block(
            block_id, *physical_ids, int(new_head), duration
        )

        rebuilt_raw = sequence.get_raw_block_content_IDs(block_id)
        rebuilt_ids = tuple(int(getattr(rebuilt_raw, name)) for name in
                            ("rf", "gx", "gy", "gz", "adc"))
        require(rebuilt_ids == physical_ids,
                f"Physical event references changed while materializing block {block_id}")
        rebuilt = sequence.get_block(block_id)
        require(getattr(rebuilt, "soft_delay", None) is None,
                f"Soft Delay remained on materialized block {block_id}")
        require(label_signature(rebuilt) == expected_labels,
                f"Label events changed while materializing block {block_id}")
        require(math.isclose(float(rebuilt.block_duration), duration,
                             rel_tol=0.0, abs_tol=1e-12),
                f"Block duration changed while materializing block {block_id}")

    defaults, errors, limits = sequence.get_default_soft_delay_values()
    require(not defaults and not errors and not any(item is not None for item in limits),
            "Unresolved Soft Delay references remain after materialization")
    return sequence


def write_materialized_sequence(sequence, ppp, output_path):
    """Write all blocks while pruning unreferenced DELAYS library rows.

    PyPulseqPP 0.0.58's row-aware text writer computes referenced libraries
    from the selected blocks. Passing every block preserves the full sequence
    while omitting the now-unreferenced Soft Delay library rows.
    """
    extension = getattr(ppp, "_ext", None)
    writer = getattr(extension, "write_text", None)
    require(callable(writer),
            "Pinned PyPulseqPP row-aware text writer is unavailable")
    block_ids = [int(value) for value in sequence.block_events]
    payload = writer(sequence._native, True, block_ids)
    require(isinstance(payload, (bytes, bytearray)),
            "PyPulseqPP row-aware writer did not return bytes")
    Path(output_path).write_bytes(payload)
    return bytes(payload)


def _assert_array_equal(name, left, right, *, atol=1e-12, rtol=1e-12):
    a, b = np.asarray(left), np.asarray(right)
    require(a.shape == b.shape, f"{name} shape changed: {a.shape} != {b.shape}")
    if a.dtype.kind in "iub" and b.dtype.kind in "iub":
        require(np.array_equal(a, b), f"{name} values changed")
    else:
        require(np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=False),
                f"{name} values changed")


def assert_physical_library_snapshots_equal(left, right, context):
    """Compare library snapshots while permitting only the POC's DELAYS changes."""
    from .native_soft_delay_probe import _library_differences

    require(left.blocks.shape == right.blocks.shape,
            f"{context}: block topology changed")
    _assert_array_equal(f"{context}: RF/gradient/ADC block IDs",
                        left.blocks[:, :5], right.blocks[:, :5])
    _assert_array_equal(f"{context}: block durations",
                        left.block_durations, right.block_durations, atol=1e-12, rtol=0.0)
    changed = set(_library_differences(left, right))
    allowed = {"blocks", "extensions", "soft_delays", "extension_types", "soft_delay_hints"}
    unexpected = changed - allowed
    require(not unexpected,
            f"{context}: physical or Label library changed: {sorted(unexpected)}")
    left_types = {key: value for key, value in left.extension_types.items() if key != "DELAYS"}
    right_types = {key: value for key, value in right.extension_types.items() if key != "DELAYS"}
    require(left_types == right_types, f"{context}: non-Soft-Delay extension types changed")
    left_hints = tuple(value for value in left.soft_delay_hints if value != SOFT_DELAY_HINT)
    right_hints = tuple(value for value in right.soft_delay_hints if value != SOFT_DELAY_HINT)
    require(left_hints == right_hints, f"{context}: unrelated Soft Delay hints changed")


def assert_physical_libraries_equal(left_sequence, right_sequence, context):
    """Compare two sequences through their PyPulseqPP library snapshots."""
    assert_physical_library_snapshots_equal(
        left_sequence.libraries(), right_sequence.libraries(), context
    )


def assert_label_evolution_equal(left_sequence, right_sequence, context):
    left = left_sequence.evaluate_labels(evolution="adc")
    right = right_sequence.evaluate_labels(evolution="adc")
    require(left.keys() == right.keys(), f"{context}: ADC label names changed")
    for name in left:
        _assert_array_equal(f"{context}: ADC label {name}", left[name], right[name],
                            atol=0.0, rtol=0.0)


def assert_gre_physics_equal(left_sequence, right_sequence, target_tr):
    left_timing, left_physics = measure_gre2d(left_sequence)
    right_timing, right_physics = measure_gre2d(right_sequence)
    require(len(left_physics) == len(right_physics), "GRE physics result count changed")
    for key in ("TE", "TR"):
        require(math.isclose(left_timing[key], right_timing[key],
                             rel_tol=0.0, abs_tol=1e-9),
                f"Measured {key} differs between Soft Delay and generator output")
    require(math.isclose(right_timing["TR"], target_tr, rel_tol=0.0, abs_tol=2e-5),
            "Measured TR does not match the requested target within one block raster")
    for index, (left, right) in enumerate(zip(left_physics, right_physics)):
        _assert_array_equal(f"GRE k-space/timing result {index}", left, right,
                            atol=1e-10, rtol=1e-12)
    return left_timing, right_timing


def _check_written_file(path, *, expect_soft_delay):
    data = path.read_bytes()
    version, _ = preflight(data, allow_pypulseqpp_151=True)
    require(version == (1, 5, 1), "Native POC file must remain Pulseq 1.5.1")
    text = data.decode("utf-8")
    has_delays = re.search(r"(?m)^\s*extension\s+DELAYS\s+\d+\s*$", text) is not None
    has_labels = re.search(r"(?m)^\s*extension\s+LABEL(?:SET|INC)\s+\d+\s*$", text) is not None
    require(has_delays is expect_soft_delay,
            "Written file has an unexpected DELAYS extension state")
    require(has_labels, "Written file lost its Label Extension")
    inspection = inspect_file(path, allow_pypulseqpp_151=True)
    require(inspection["format_timing_ok"] and inspection["timing_error_count"] == 0,
            "Written Native POC file failed Pulseq format/timing inspection")
    return inspection


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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

    ppp = native.provider()
    schema = native.describe(SEQUENCE_NAME)
    values = typed.select_values(schema["parameters"], {})
    entry = next(item for item in report["sequences"]
                 if item["sequence_name"] == SEQUENCE_NAME)
    require(values == entry["default_parameter_values"],
            "Installed generator defaults differ from the R4 report; rerun the probe")
    require(len(profile["chain_members"]) == 1
            and int(profile["chain_members"][0]["blocks"]) > 0,
            "R4 report does not describe one non-empty GRE 2D member")

    print("[1/8] Generating GRE 2D baseline", flush=True)
    baseline = _generate_sequence(SEQUENCE_NAME, values, ppp)
    require(len(baseline.block_events) == int(profile["chain_members"][0]["blocks"]),
            "GRE 2D block count differs from the R4 report; rerun the probe")

    with tempfile.TemporaryDirectory(prefix=".gre2d-soft-delay-poc-", dir=output.parent) as tmp:
        temporary = Path(tmp)
        stage = temporary / "candidate"
        stage.mkdir()
        baseline_reference_path = temporary / "gre2d_baseline_reference.seq"
        target_reference_path = temporary / "gre2d_target_reference.seq"
        template_path = stage / "gre2d_soft_delay_template.seq"
        execution_path = stage / "gre2d_execution.seq"

        # PyPulseqPP's text writer quantizes some floating-point fields and
        # compresses/publishes shape libraries. Compare round-tripped files
        # against round-tripped files, not an in-memory sequence against a
        # sequence reconstructed from Pulseq text.
        print("[2/8] Writing and reloading baseline reference", flush=True)
        baseline.write(str(baseline_reference_path), create_signature=True,
                       remove_duplicates=False)
        _check_written_file(baseline_reference_path, expect_soft_delay=False)
        baseline_reference = ppp.Sequence(ppp.Opts())
        baseline_reference.read(str(baseline_reference_path), verify=True,
                                remove_duplicates=False)
        baseline_tables = baseline.libraries()
        baseline_timing, _ = measure_gre2d(baseline_reference)
        require(math.isclose(baseline_timing["TR"], profile["default_tr_s"],
                             rel_tol=0.0, abs_tol=2e-5),
                "Measured baseline TR differs from the R4 default")

        print(f"[3/8] Injecting TR Soft Delay into {profile['mapping_count']} blocks", flush=True)
        original_labels = inject_soft_delays(baseline, profile, ppp)
        assert_physical_library_snapshots_equal(
            baseline_tables, baseline.libraries(), "in-memory Soft Delay injection"
        )
        timing_ok, timing_errors = baseline.check_timing()
        require(timing_ok and not timing_errors, "Soft Delay template failed timing check")
        baseline.write(str(template_path), create_signature=True, remove_duplicates=False)
        template_inspection = _check_written_file(template_path, expect_soft_delay=True)

        print("[4/8] Reloading and validating the Soft Delay template", flush=True)
        template = ppp.Sequence(ppp.Opts())
        template.read(str(template_path), verify=True, remove_duplicates=False)
        defaults, errors, limits = template.get_default_soft_delay_values()
        require(not errors and set(defaults) == {SOFT_DELAY_HINT}
                and math.isclose(float(defaults[SOFT_DELAY_HINT]), profile["default_tr_s"],
                                 rel_tol=0.0, abs_tol=1e-7),
                "Soft Delay defaults changed after write/read")
        assert_physical_libraries_equal(
            baseline_reference, template, "baseline versus template round-trip"
        )
        assert_label_evolution_equal(
            baseline_reference, template, "baseline versus template round-trip"
        )
        verify_soft_delay_blocks(template, profile, original_labels)

        print(f"[5/8] Applying TR={profile['target_tr_s']:.6f} s and building generator reference",
              flush=True)
        template.apply_soft_delay(**{SOFT_DELAY_HINT: profile["target_tr_s"]})
        template.set_definition("TR", profile["target_tr_s"])
        require(math.isclose(_definition_scalar(template.definitions, "TR"),
                             profile["target_tr_s"], rel_tol=0.0, abs_tol=1e-12),
                "TR definition was not updated after applying Soft Delay")
        target_values = dict(values)
        target_values[PARAMETER_NAME] = profile["target_tr_s"]
        reference = _generate_sequence(SEQUENCE_NAME, target_values, ppp)
        reference.write(str(target_reference_path), create_signature=True,
                        remove_duplicates=False)
        _check_written_file(target_reference_path, expect_soft_delay=False)
        reference_roundtrip = ppp.Sequence(ppp.Opts())
        reference_roundtrip.read(str(target_reference_path), verify=True,
                                 remove_duplicates=False)
        assert_physical_libraries_equal(
            template, reference_roundtrip, "Soft Delay versus generator round-trip"
        )
        assert_label_evolution_equal(
            template, reference_roundtrip, "Soft Delay versus generator round-trip"
        )
        soft_timing, reference_timing = assert_gre_physics_equal(
            template, reference_roundtrip, profile["target_tr_s"]
        )
        require(math.isclose(reference_timing["TE"], baseline_timing["TE"],
                             rel_tol=0.0, abs_tol=1e-9),
                "Changing TR unexpectedly changed measured TE")

        print("[6/8] Materializing a fixed execution file", flush=True)
        execution_sequence = materialize_soft_delays(
            template, profile, ppp, original_labels
        )
        timing_ok, timing_errors = execution_sequence.check_timing()
        require(timing_ok and not timing_errors, "Fixed execution failed timing check")
        write_materialized_sequence(execution_sequence, ppp, execution_path)
        execution_inspection = _check_written_file(execution_path, expect_soft_delay=False)

        print("[7/8] Reloading fixed execution", flush=True)
        execution = ppp.Sequence(ppp.Opts())
        execution.read(str(execution_path), verify=True, remove_duplicates=False)
        remaining, errors, limits = execution.get_default_soft_delay_values()
        require(not remaining and not errors and not any(item is not None for item in limits),
                "Fixed execution still contains unresolved Soft Delays")

        print("[8/8] Verifying fixed execution against generator reference", flush=True)
        assert_physical_libraries_equal(
            execution, reference_roundtrip, "fixed execution versus generator round-trip"
        )
        assert_label_evolution_equal(
            execution, reference_roundtrip, "fixed execution versus generator round-trip"
        )
        execution_timing, reference_timing = assert_gre_physics_equal(
            execution, reference_roundtrip, profile["target_tr_s"]
        )

        template_file = {
            "name": template_path.name, "sha256": _sha(template_path),
            "size_bytes": template_path.stat().st_size,
            "pulseq_format": template_inspection["pulseq_format"],
            "blocks": template_inspection["blocks"],
        }
        execution_file = {
            "name": execution_path.name, "sha256": _sha(execution_path),
            "size_bytes": execution_path.stat().st_size,
            "pulseq_format": execution_inspection["pulseq_format"],
            "blocks": execution_inspection["blocks"],
        }
        result = {
            "schema_version": 1,
            "status": "offline_poc_passed",
            "probe_report_sha256": report_sha,
            "provider": "pypulseqpp",
            "provider_version": native.PROVIDER_VERSION,
            "sequence_name": SEQUENCE_NAME,
            "parameter": PARAMETER_NAME,
            "soft_delay_hint": SOFT_DELAY_HINT,
            "default_tr_s": profile["default_tr_s"],
            "target_tr_s": profile["target_tr_s"],
            "probe_values_s": profile["probe_values_s"],
            "factor": profile["factor"],
            "offset_s": profile["offset_s"],
            "default_block_duration_s": profile["default_block_duration_s"],
            "candidate_block_count": profile["mapping_count"],
            "candidate_block_ids": profile["block_ids"],
            "baseline_measured_timing_s": baseline_timing,
            "soft_delay_measured_timing_s": soft_timing,
            "generator_measured_timing_s": reference_timing,
            "execution_measured_timing_s": execution_timing,
            "template_file": template_file,
            "execution_file": execution_file,
            "checks": {
                "template_pulseq_151_delays_and_labels": "passed",
                "baseline_reference_write_read": "passed",
                "template_write_read": "passed",
                "target_generator_reference_write_read": "passed",
                "soft_delay_defaults": "passed",
                "label_event_preservation": "passed",
                "physical_event_libraries": "passed",
                "block_duration_equivalence": "passed",
                "adc_label_evolution": "passed",
                "measured_te_tr": "passed",
                "kspace_and_adc_times": "passed",
                "fixed_execution_has_no_delays_extension": "passed",
                "execution_write_read": "passed",
                "simulation": "not_checked",
                "reconstruction": "not_checked",
                "hardware": "not_checked",
            },
        }
        (stage / "poc_report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (stage / "poc_report.md").write_text(_markdown(result), encoding="utf-8")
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
