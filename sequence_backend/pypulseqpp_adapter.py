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
import os
from pathlib import Path
import sys
import tempfile

from . import parameter_schema as typed
from .registry import ImportRejected, inspect_file

PROVIDER_VERSION = "0.0.58"
ADAPTER_MARKER = "PHASE_4_5E3A2A_NATIVE_ADAPTER"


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
    return {
        "schema_version": typed.SCHEMA_VERSION,
        "entry_kind": "pypulseqpp_native",
        "provider": "pypulseqpp",
        "provider_version": PROVIDER_VERSION,
        "sequence_name": name,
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
    with tempfile.TemporaryDirectory(prefix=".pypulseqpp-native-", dir=output_path.parent) as tmp:
        stage = Path(tmp)
        staged_primary = stage / output_path.name
        written = sequences.write(staged_primary, result, offline=True)
        if len(written) != len(chain):
            raise ImportRejected("PyPulseqPP writer returned an unexpected chain length")
        staged_files = []
        inspections = []
        for item in written:
            path = Path(item).resolve()
            if path.parent != stage.resolve() or path.suffix.lower() != ".seq" or not path.is_file():
                raise ImportRejected("PyPulseqPP writer emitted an unexpected output path")
            report = inspect_file(path, allow_pypulseqpp_151=True)
            if not report["format_timing_ok"] or report["timing_error_count"]:
                raise ImportRejected(f"Generated sequence failed Pulseq timing validation: {path.name}")
            data = path.read_bytes()
            staged_files.append({
                "name": path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
                "duration_s": report["duration_s"],
                "blocks": report["blocks"],
                "rf_events": report["rf_events"],
                "adc_readouts": report["adc_readouts"],
                "pulseq_format": report["pulseq_format"],
                "definitions": report["definitions_as_parsed"],
                "observed_label_names": report["observed_label_names"],
                "reconstruction_status": report["reconstruction_metadata"]["status"],
                "reconstruction_errors": report["reconstruction_metadata"]["errors"],
            })
            inspections.append(report)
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


def _parse_value(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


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
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = {"provider": "pypulseqpp", "version": PROVIDER_VERSION,
                      "sequences": list_sequences()}
        elif args.command == "describe":
            result = describe(args.sequence)
        else:
            overrides = {}
            for item in args.set:
                if "=" not in item:
                    raise ImportRejected("--set must use NAME=JSON_VALUE")
                key, raw = item.split("=", 1)
                if not key or key in overrides:
                    raise ImportRejected("Invalid or duplicate --set parameter: " + key)
                overrides[key] = _parse_value(raw)
            result = generate(args.sequence, overrides, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ImportRejected, ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"REJECTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
