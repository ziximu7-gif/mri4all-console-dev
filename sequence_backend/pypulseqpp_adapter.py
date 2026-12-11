"""Thin adapter for the installed PyPulseqPP native sequence catalogue.

This module does not implement MRI sequences. It discovers the official 28
sequence functions, maps their documented parameters to MRI4ALL's typed
schema, calls the upstream generator, and verifies the emitted Pulseq files.
All outputs are offline candidates; this module grants no scanner admission.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from . import parameter_schema as typed
from .registry import ImportRejected, inspect_file, preflight, read_bytes

PROVIDER_VERSION = "0.0.58"
ADAPTER_MARKER = "PHASE_4_5E3A2A_NATIVE_ADAPTER"


# MRI4ALL preset metadata for the upstream GRE 3D generator. This module does
# not design RF, gradients, ADC events or labels.
NATIVE_GRE3D_SEQUENCE_NAME = "gre3D_sequence"
NATIVE_GRE3D_PROFILE = "native_gre3d_volume_water_v1"
NATIVE_GRE3D_LABEL_PROFILE = "native_gre3d_labels_v1"
NATIVE_GRE3D_DEFAULTS = {
    "fov_x": 0.044, "fov_y": 0.040, "fov_z": 0.036,
    "n_x": 16, "n_y": 16, "n_z": 8,
    "flip_angle_deg": 5.0, "te": 0.010, "tr": 0.030,
    "readout_bandwidth_hz": 125000.0,
    "ry": 1, "rz": 1, "caipi_shift": 0,
    "partial_fourier_x": 1.0, "partial_fourier_y": 1.0, "partial_fourier_z": 1.0,
    "n_dummy": 0, "excitation": "slab", "readout_oversampling": 1.0,
    "n_acs_y": 0, "n_acs_z": 0,
    "elliptical_sampling": False, "elliptical_acs": False,
    "wave": "both", "wave_cycles": 8, "wave_amplitude": 0.0,
}


def _annotate_native_gre3d_volume(name, chain, values, sequences):
    """Add only explicit MRI4ALL metadata to an upstream-generated sequence."""
    if name != NATIVE_GRE3D_SEQUENCE_NAME:
        return None
    fixed = {
        "ry": 1, "rz": 1, "caipi_shift": 0,
        "partial_fourier_x": 1.0, "partial_fourier_y": 1.0, "partial_fourier_z": 1.0,
        "n_dummy": 0, "excitation": "slab", "readout_oversampling": 1.0,
        "n_acs_y": 0, "n_acs_z": 0,
        "elliptical_sampling": False, "elliptical_acs": False, "wave_amplitude": 0.0,
    }
    if len(chain) != 1 or any(values.get(k) != v for k, v in fixed.items()):
        return None
    import numpy as np
    from common.koma_preview import MAX_DURATION_S, SHARED_HALF_EXTENT_M
    from .trajectory import VOLUME_GRID_PROFILE
    nx, ny, nz = (int(values[k]) for k in ("n_x", "n_y", "n_z"))
    fov = np.asarray([values["fov_x"], values["fov_y"], values["fov_z"]], dtype=float)
    if (min(nx, ny, nz) < 2 or max(nx, ny, nz) > 64 or nx * ny * nz > 65536
            or nx % 2 or not np.all(np.isfinite(fov)) or np.any(fov <= 0)
            or np.any(2.0 * np.asarray(SHARED_HALF_EXTENT_M) > fov)):
        return None
    # Optional native TE=None means minimum TE. The current MRI4ALL volume
    # annotation requires an explicit measured TE, so leave this candidate
    # unannotated rather than raising while trying to coerce None to float.
    if values.get("te") is None:
        return None
    flip = math.radians(float(values["flip_angle_deg"]))
    te, tr = float(values["te"]), float(values["tr"])
    if not (0 < flip <= 0.12 and math.isfinite(te) and math.isfinite(tr) and 0 < te < tr):
        return None
    sequence = chain[0]
    duration = float(sequences.duration(sequence))
    if not (math.isfinite(duration) and 0 < duration <= MAX_DURATION_S):
        return None
    timing_ok, timing_errors = sequence.check_timing()
    if not timing_ok or timing_errors:
        raise ImportRejected("Official GRE 3D failed PyPulseqPP timing validation")
    definitions = {
        "EncodedMatrix": [nx, ny, nz], "ReconMatrix": [nx, ny, nz],
        "EncodedFOV": fov.tolist(), "ReconFOV": fov.tolist(),
        "ReadoutOversamplingFactor": 1.0, "TrajectoryType": "cartesian",
        "MRI4ALLVolumeProfile": VOLUME_GRID_PROFILE,
        "MRI4ALLNativeProfile": NATIVE_GRE3D_PROFILE,
        "MRI4ALLReadoutCenterConvention": "symmetric_center",
        "MRI4ALLVolumeLabelProfile": NATIVE_GRE3D_LABEL_PROFILE,
    }
    for key, value in definitions.items():
        sequence.set_definition(key=key, value=value)
    return {
        "profile": NATIVE_GRE3D_PROFILE,
        "status": "eligible_for_offline_volume_audit",
        "provider_sequence": NATIVE_GRE3D_SEQUENCE_NAME,
        "provider_version": PROVIDER_VERSION,
        "encoded_matrix": [nx, ny, nz], "encoded_fov_m": fov.tolist(),
        "readout_center_convention": "symmetric_center",
        "label_profile": NATIVE_GRE3D_LABEL_PROFILE,
        "readouts_expected": ny * nz, "duration_s": duration,
        "queue_admission": "not_enabled", "simulation": "not_checked",
        "reconstruction": "not_admitted", "hardware": "not_checked",
    }


def provider():
    import pypulseqpp as ppp
    expected = Path(md.distribution("pypulseqpp").locate_file("pypulseqpp/__init__.py")).resolve()
    if md.version("pypulseqpp") != PROVIDER_VERSION or Path(ppp.__file__).resolve() != expected:
        raise ImportRejected("Expected the installed official pypulseqpp " + PROVIDER_VERSION)
    return ppp


def _sequences():
    provider()
    from pypulseqpp import sequences
    return sequences


def list_sequences():
    return list(_sequences().ZOO)


def _display_unit(unit):
    return {
        "m": ("mm", 1000.0),
        "s": ("ms", 1000.0),
        "Hz": ("kHz", 0.001),
        "T/m": ("mT/m", 1000.0),
        "degrees": ("deg", 1.0),
        "beats per minute": ("bpm", 1.0),
    }.get(unit, (unit, 1.0))


def describe(name):
    sequences = _sequences()
    if name not in sequences.ZOO:
        raise ImportRejected("Unknown PyPulseqPP sequence: " + str(name))
    module = getattr(sequences, name)
    function = module.main
    descriptors = sequences.parameters(function)
    rows = []
    for key, parameter in descriptors.items():
        kinds = {bool: "boolean", int: "integer", float: "number", str: "string"}
        kind = kinds.get(parameter.type)
        if kind is None:
            raise ImportRejected(f"{name}.{key}: unsupported official parameter type {parameter.type!r}")
        default = None if parameter.default is inspect.Parameter.empty else parameter.default
        if default is not None:
            default = typed.numeric(default, kind, key)
        display_unit, display_scale = _display_unit(parameter.unit)
        rows.append(typed.field(
            key, key, parameter.unit, default,
            kind=kind, optional=parameter.optional,
            choices=parameter.choices, description=parameter.description,
            display_unit=display_unit, display_scale=display_scale,
            source="pypulseqpp_protocol_parameter",
        ))
    if name == NATIVE_GRE3D_SEQUENCE_NAME:
        for row in rows:
            if row["id"] in NATIVE_GRE3D_DEFAULTS:
                row["default"] = NATIVE_GRE3D_DEFAULTS[row["id"]]
                row["source"] = "mri4all_native_gre3d_volume_profile_default"
    return {
        "schema_version": typed.SCHEMA_VERSION,
        "entry_kind": "pypulseqpp_native",
        "provider": "pypulseqpp",
        "provider_version": PROVIDER_VERSION,
        "sequence_name": name,
        "default_profile": NATIVE_GRE3D_PROFILE if name == NATIVE_GRE3D_SEQUENCE_NAME else None,
        "return_annotation": str(inspect.signature(function).return_annotation),
        "parameters": rows,
    }


def default_values(name):
    schema = describe(name)
    return typed.select_values(schema["parameters"], {})


def _sequence_list(result, ppp):
    if isinstance(result, ppp.Sequence):
        sequences = [result]
    elif isinstance(result, (list, tuple)) and result:
        sequences = list(result)
    else:
        raise ImportRejected("PyPulseqPP generator returned neither Sequence nor a non-empty sequence chain")
    if any(not isinstance(item, ppp.Sequence) for item in sequences):
        raise ImportRejected("PyPulseqPP sequence chain contains a non-Sequence item")
    return sequences


def _file_record(path, inspection):
    data = read_bytes(path)
    digest = hashlib.sha256(data).hexdigest()
    if digest != inspection["sha256"]:
        raise ImportRejected("Native file changed after inspection: " + path.name)
    return {
        "name": path.name,
        "sha256": digest,
        "size_bytes": len(data),
        "duration_s": inspection["duration_s"],
        "blocks": inspection["blocks"],
        "rf_events": inspection["rf_events"],
        "adc_readouts": inspection["adc_readouts"],
        "pulseq_format": inspection["pulseq_format"],
        "definitions": inspection["definitions_as_parsed"],
        "observed_label_names": inspection["observed_label_names"],
        "reconstruction_status": inspection["reconstruction_metadata"]["status"],
        "reconstruction_errors": inspection["reconstruction_metadata"]["errors"],
    }


def generate(name, overrides, output_path):
    """Generate and verify one native sequence or a PyPulseqPP sequence chain.

    Files are staged in the destination directory and published only after
    every emitted .seq passes the existing Pulseq parser and timing checks.
    """
    sequences = _sequences()
    schema = describe(name)
    values = typed.select_values(schema["parameters"], overrides)
    output_path = Path(output_path).expanduser().absolute()
    if output_path.suffix.lower() != ".seq" or not output_path.parent.is_dir():
        raise ImportRejected("Output must be a .seq path under an existing directory")
    if output_path.exists() or output_path.is_symlink():
        raise ImportRejected("Output file already exists")
    module = getattr(sequences, name)
    result = module(**values)
    ppp = provider()
    chain = _sequence_list(result, ppp)
    volume_profile = _annotate_native_gre3d_volume(name, chain, values, sequences)
    with tempfile.TemporaryDirectory(prefix=".pypulseqpp-native-", dir=output_path.parent) as tmp:
        stage = Path(tmp)
        staged_primary = stage / output_path.name
        written = sequences.write(staged_primary, result, offline=True)
        if len(written) != len(chain):
            raise ImportRejected("PyPulseqPP writer returned an unexpected chain length")
        staged_files = []
        for item in written:
            path = Path(item).resolve()
            if path.parent != stage.resolve() or path.suffix.lower() != ".seq" or not path.is_file():
                raise ImportRejected("PyPulseqPP writer emitted an unexpected output path")
            report = inspect_file(path, allow_pypulseqpp_151=True)
            if not report["format_timing_ok"] or report["timing_error_count"]:
                raise ImportRejected(f"Generated sequence failed Pulseq timing validation: {path.name}")
            staged_files.append(_file_record(path, report))
        destinations = [output_path.parent / item["name"] for item in staged_files]
        if len({p.name for p in destinations}) != len(destinations):
            raise ImportRejected("PyPulseqPP writer emitted duplicate file names")
        if any(p.exists() or p.is_symlink() for p in destinations):
            raise ImportRejected("One or more sequence-chain output files already exist")
        published = []
        try:
            for item, destination in zip(staged_files, destinations):
                source = stage / item["name"]
                os.replace(source, destination)
                published.append(destination)
        except Exception:
            for path in published:
                path.unlink(missing_ok=True)
            raise
    duration = float(sequences.duration(result))
    return {
        "schema_version": 1,
        "entry_kind": "pypulseqpp_native",
        "provider": "pypulseqpp",
        "provider_version": PROVIDER_VERSION,
        "sequence_name": name,
        "parameter_values": values,
        "sequence_return_kind": "chain" if len(chain) > 1 else "single",
        "volume_profile": volume_profile,
        "files": staged_files,
        "duration_s": duration,
        "status": "offline_candidate_only",
        "verification": {
            "pulseq_format_timing": "passed",
            "sequence_serialization": "passed",
            "reconstruction": "not_admitted_by_this_adapter",
            "simulation": "not_checked",
            "hardware": "not_checked",
        },
    }


def _soft_delay_values(name, overrides):
    rows = describe(name)["parameters"]
    return typed.select_values(rows, {}), typed.select_values(rows, overrides)


def get_capabilities(name, overrides=None):
    """Describe request-specific parameter controls without generating a sequence.

    Eligibility does not grant physical, reconstruction or scanner admission.
    Other native sequences retain their existing generator-controlled path.
    """
    from . import native_soft_delay as engine

    defaults, values = _soft_delay_values(name, {} if overrides is None else overrides)
    modes = {key: "generator" for key in values}
    try:
        profile = engine.resolve_profile(name, defaults, values, PROVIDER_VERSION)
    except ImportRejected as exc:
        capability = {"status": "not_enabled", "reason": str(exc)}
    else:
        modes[engine.PARAMETER_NAME] = "soft_delay"
        capability = {
            "status": "eligible_for_verification",
            "profile_id": engine.PROFILE_ID,
            "parameter": engine.PARAMETER_NAME,
            "hint": engine.SOFT_DELAY_HINT,
            "probe_interval_s": [profile["probe_values_s"][0], profile["probe_values_s"][-1]],
            "block_duration_raster_s": profile["chain_members"][0]["block_duration_raster_s"],
            "previously_verified_target_s": 0.251,
            "requires_generator_reference": True,
        }
    return {
        "schema_version": 1,
        "provider": "pypulseqpp",
        "provider_version": PROVIDER_VERSION,
        "sequence_name": name,
        "parameter_values": values,
        "parameter_modes": modes,
        "soft_delay": capability,
        "hardware": "not_checked",
    }


def prepare_soft_delay(name, overrides, output_dir):
    """Publish a verified editable template and fixed execution, offline only.

    This is deliberately separate from generate(), which still supports the
    full native catalogue. An unsupported explicit Soft Delay request is
    rejected, not silently switched to generator-only execution.
    """
    from . import native_soft_delay as engine

    defaults, values = _soft_delay_values(name, overrides)
    profile = engine.resolve_profile(name, defaults, values, PROVIDER_VERSION)
    output = Path(output_dir).expanduser().absolute()
    engine.require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
                   "Choose a new output directory under an existing directory")
    with tempfile.TemporaryDirectory(prefix=".native-soft-delay-", dir=output.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        report = engine.compile_gre2d(defaults, profile, stage)
        # The public profile accepts only raster-aligned targets. Do not rely
        # on the broader diagnostic POC's one-raster timing tolerance.
        engine.require(math.isclose(report["execution_measured_timing_s"]["TR"],
                                    profile["target_tr_s"], rel_tol=0.0, abs_tol=1e-9),
                       "Measured execution TR differs from the requested raster-aligned TR")
        report.update({
            "entry_kind": "pypulseqpp_native",
            "profile_id": engine.PROFILE_ID,
            "parameter_values": values,
            "template_parameter_values": defaults,
            "default_parameter_sha256": engine.parameter_fingerprint(defaults),
            "parameter_modes": {key: "soft_delay" if key == engine.PARAMETER_NAME else "generator"
                                for key in values},
            "verification": {
                "pulseq_format_timing": "passed",
                "sequence_serialization": "passed",
                "soft_delay_equivalence": "passed",
                "reconstruction": "not_admitted_by_this_adapter",
                "simulation": "not_checked",
                "hardware": "not_checked",
            },
        })
        (stage / "validation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        engine.require(not output.exists() and not output.is_symlink(), "Output already exists")
        stage.rename(output)
    return report


def _check_fixed_files(directory, files):
    """Verify ordered fixed-file records and NextSequence links, not playback."""
    if not isinstance(files, list) or not files:
        raise ImportRejected("Native execution has no files")
    names = [item["name"] for item in files]
    if (any(not isinstance(name, str) or Path(name).name != name
            or not name.endswith(".seq") for name in names)
            or len(set(names)) != len(names)):
        raise ImportRejected("Invalid Native execution file name")
    for index, item in enumerate(files):
        path = directory / item["name"]
        if not path.is_file() or path.is_symlink():
            raise ImportRejected("Missing or invalid Native execution file: " + path.name)
        data = read_bytes(path)
        if (hashlib.sha256(data).hexdigest() != item["sha256"]
                or len(data) != item["size_bytes"]):
            raise ImportRejected("Native execution file hash/size mismatch: " + path.name)
        preflight(data, allow_pypulseqpp_151=True)
        # The native preflight opt-in also accepts DELAYS. An execution file
        # must not have even an unreferenced DELAYS declaration.
        for raw in data.decode("utf-8").splitlines():
            parts = raw.split("#", 1)[0].split()
            if parts[:2] == ["extension", "DELAYS"]:
                raise ImportRejected("Unresolved DELAYS in Native execution: " + path.name)
        next_name = item["definitions"].get("NextSequence")
        expected = names[index + 1] if index + 1 < len(names) else None
        if (next_name != expected and not (expected is None and next_name == "")):
            raise ImportRejected("Native NextSequence order mismatch: " + path.name)
        if not math.isfinite(item["duration_s"]) or item["duration_s"] <= 0:
            raise ImportRejected("Invalid Native execution file duration: " + path.name)


def prepare_execution(name, overrides, output_dir):
    """Choose a native compiler and publish an offline directory atomically.

    This is request-specific automatic dispatch, unlike the explicit strict
    prepare_soft_delay() entry point. Ineligible requests use the official
    generator. Once selected, a Soft Delay compilation failure is fatal.
    The ordered files are fixed candidates, not an acquisition snapshot.
    """
    output = Path(output_dir).expanduser().absolute()
    if not output.parent.is_dir() or output.exists() or output.is_symlink():
        raise ImportRejected("Choose a new output directory under an existing directory")
    capability = get_capabilities(name, overrides)
    values = capability["parameter_values"]
    with tempfile.TemporaryDirectory(prefix=".native-execution-", dir=output.parent) as tmp:
        stage = Path(tmp) / "candidate"
        state = capability["soft_delay"]["status"]
        if state == "eligible_for_verification":
            mode = "soft_delay"
            report = prepare_soft_delay(name, values, stage)
            filename = report["execution_file"]["name"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ImportRejected("Invalid Native Soft Delay execution file name")
            path = stage / filename
            if not path.is_file() or path.is_symlink():
                raise ImportRejected("Missing or invalid Native Soft Delay execution file")
            inspection = inspect_file(path, allow_pypulseqpp_151=True)
            if not inspection["format_timing_ok"] or inspection["timing_error_count"]:
                raise ImportRejected("Materialized Native execution failed format/timing validation")
            file_record = _file_record(path, inspection)
            if any(file_record[key] != report["execution_file"][key]
                   for key in ("name", "sha256", "size_bytes", "pulseq_format", "blocks")):
                raise ImportRejected("Materialized Native execution differs from compiler report")
            if (report["verification"]["soft_delay_equivalence"] != "passed"
                    or report["profile_id"] != capability["soft_delay"]["profile_id"]):
                raise ImportRejected("Native Soft Delay equivalence not verified")
            report["files"] = [file_record]
            report["sequence_return_kind"] = "single"
        elif state == "not_enabled":
            mode = "generator"
            stage.mkdir()
            report = generate(name, values, stage / "execution.seq")
            report["verification"]["soft_delay_equivalence"] = "not_applicable"
        else:
            raise ImportRejected("Unknown Native Soft Delay capability state")
        if (report["entry_kind"] != "pypulseqpp_native"
                or report["provider"] != "pypulseqpp"
                or report["provider_version"] != PROVIDER_VERSION
                or report["sequence_name"] != name or report["parameter_values"] != values
                or report["status"] != "offline_candidate_only"
                or report["verification"]["pulseq_format_timing"] != "passed"
                or report["verification"]["sequence_serialization"] != "passed"
                or report["verification"]["reconstruction"] != "not_admitted_by_this_adapter"
                or report["verification"]["simulation"] != "not_checked"
                or report["verification"]["hardware"] != "not_checked"):
            raise ImportRejected("Native compiler report differs from the offline request")
        files = report["files"]
        _check_fixed_files(stage, files)
        if report["sequence_return_kind"] != ("chain" if len(files) > 1 else "single"):
            raise ImportRejected("Native execution chain length mismatch")
        expected_names = {item["name"] for item in files}
        if mode == "soft_delay":
            template = report["template_file"]
            template_path = stage / template["name"]
            if (Path(template["name"]).name != template["name"]
                    or template["name"] in expected_names or template_path.is_symlink()):
                raise ImportRejected("Invalid Native Soft Delay template file")
            data = read_bytes(template_path)
            if (hashlib.sha256(data).hexdigest() != template["sha256"]
                    or len(data) != template["size_bytes"]):
                raise ImportRejected("Native Soft Delay template hash/size mismatch")
            expected_names.add(template["name"])
            expected_names.add("validation.json")
        if {path.name for path in stage.iterdir()} != expected_names:
            raise ImportRejected("Unexpected file in Native execution directory")
        report.update({
            "compilation_mode": mode,
            "parameter_modes": capability["parameter_modes"],
            "soft_delay_capability": capability["soft_delay"],
            # Use serialized per-file durations, not an estimated scan time.
            "duration_s": math.fsum(item["duration_s"] for item in files),
            "queue_admission": "not_enabled",
        })
        report["verification"]["fixed_execution_no_delays"] = "passed"
        report["verification"]["next_sequence_links"] = "passed"
        (stage / "validation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if output.exists() or output.is_symlink():
            raise ImportRejected("Output already exists")
        stage.rename(output)
    return report


def _parse_value(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_overrides(items):
    """Parse Native typed CLI values, including Auto/null and booleans."""
    overrides = {}
    for item in items:
        if "=" not in item:
            raise ImportRejected("--set must use NAME=JSON_VALUE")
        key, raw = item.split("=", 1)
        if not key or key in overrides:
            raise ImportRejected("Invalid or duplicate --set parameter: " + key)
        overrides[key] = _parse_value(raw)
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    describe_parser = sub.add_parser("describe")
    describe_parser.add_argument("sequence")
    generate_parser = sub.add_parser("generate")
    generate_parser.add_argument("sequence")
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--set", action="append", default=[], metavar="NAME=JSON_VALUE")
    capabilities_parser = sub.add_parser("capabilities")
    capabilities_parser.add_argument("sequence")
    capabilities_parser.add_argument("--set", action="append", default=[], metavar="NAME=JSON_VALUE")
    soft_delay_parser = sub.add_parser("prepare-soft-delay")
    soft_delay_parser.add_argument("sequence")
    soft_delay_parser.add_argument("--output-dir", type=Path, required=True)
    soft_delay_parser.add_argument("--set", action="append", default=[], metavar="NAME=JSON_VALUE")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = {"provider": "pypulseqpp", "version": PROVIDER_VERSION,
                      "sequences": list_sequences()}
        elif args.command == "describe":
            result = describe(args.sequence)
        else:
            overrides = parse_overrides(args.set)
            if args.command == "capabilities":
                result = get_capabilities(args.sequence, overrides)
            elif args.command == "prepare-soft-delay":
                result = prepare_soft_delay(args.sequence, overrides, args.output_dir)
            else:
                result = generate(args.sequence, overrides, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ImportRejected, ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"REJECTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
