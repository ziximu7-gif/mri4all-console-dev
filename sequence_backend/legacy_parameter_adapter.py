"""Conservative mappings from original MRI4ALL parameters to native generators.

This module describes parameter conversion only. It does not authorize scanner
execution or claim that the native GRE3D profile has the same physical and
reconstruction behavior as the original MRI4ALL GRE3D sequence.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from . import parameter_schema as typed


class LegacyMappingIncomplete(ValueError):
    """The legacy request contains parameters without a verified native mapping."""


_GRE3D_RULES = {
    "TE": {
        "targets": ["te"], "conversion": "milliseconds_to_seconds_auto_zero",
        "status": "conditional", "compile_mode": "generator",
        "reason": "Legacy TE=0 maps to native te=None (minimum TE); nonzero values convert ms to s and still require timing comparison.",
    },
    "TR": {
        "targets": ["tr"], "conversion": "milliseconds_to_seconds",
        "status": "candidate", "compile_mode": "generator",
        "reason": "Both describe repetition time per excitation; verify measured RF-center spacing.",
    },
    "FA": {
        "targets": ["flip_angle_deg"], "conversion": "identity",
        "status": "candidate", "compile_mode": "generator",
        "reason": "Same nominal flip-angle quantity; RF waveform and flip calibration still require comparison.",
    },
    "BW": {
        "targets": ["readout_bandwidth_hz"], "conversion": "identity",
        "status": "candidate", "compile_mode": "generator",
        "reason": "Legacy dwell is 1/BW; verify native ADC dwell and readout sample count.",
    },
    "FOV": {
        "targets": ["fov_x", "fov_y", "fov_z"], "conversion": "legacy_gre3d_fov_cm_or_planned_fov_m",
        "status": "derived_candidate", "compile_mode": "generator",
        "reason": "Without planning, legacy GRE uses [FOV, FOV, FOV/2] in metres; planned logical FOV overrides this.",
    },
    "baseresolution": {
        "targets": ["n_x", "n_y", "readout_oversampling"],
        "conversion": "square_matrix_with_twofold_readout_oversampling",
        "status": "derived_candidate_requires_audit", "compile_mode": "generator",
        "reason": "Legacy Nx=Ny=baseresolution, ADC samples=2*Nx and oversampling_read=2; confirm native encoded matrix and sample convention.",
    },
    "slices": {
        "targets": ["n_z"], "conversion": "partition_count",
        "status": "candidate", "compile_mode": "generator",
        "reason": "Legacy 3D slice count is the partition-encoding dimension; verify PAR labels and encoded matrix.",
    },
    "NSA": {
        "targets": [], "conversion": "acquisition_averages",
        "status": "requires_acquisition_backend", "compile_mode": "acquisition",
        "reason": "Legacy NSA repeats the full acquisition; gre3D_sequence has no NSA parameter. The acquisition backend must preserve average indexing and RF-spoiling continuity.",
    },
    "orientation": {
        "targets": [], "conversion": "orientation_encoding_matrix",
        "status": "geometry_adapter_required", "compile_mode": "geometry",
        "reason": "Legacy orientation selects the logical read/phase/partition axes; native gradients must be transformed into scanner coordinates.",
    },
    "readout_direction": {
        "targets": [], "conversion": "orientation_encoding_matrix_axis_swap",
        "status": "geometry_adapter_required", "compile_mode": "geometry",
        "reason": "Legacy readout direction swaps logical read and phase axes; native gradients and reconstruction geometry must use the same frame.",
    },
    "trajectory": {
        "targets": [], "conversion": "fixed_cartesian_constraint",
        "status": "fixed_constraint", "compile_mode": "fixed_constraint",
        "reason": "The original GRE3D implementation only supports Cartesian sampling, which is the native GRE3D volume profile trajectory.",
        "required_value": "Cartesian",
    },
    "ordering": {
        "targets": [], "conversion": None,
        "status": "ordering_adapter_required", "compile_mode": "generator",
        "reason": "The native schema exposes no ordering parameter; center_out and linear_up must be compared against generated LIN/PAR label order before either can be supported.",
    },
}


def _native_schema_parts(native_parameter_ids=None, native_schema=None):
    schema = native_schema
    if schema is None and isinstance(native_parameter_ids, Mapping):
        schema = native_parameter_ids
    if isinstance(schema, Mapping):
        rows = list(schema.get("parameters", []))
        ids = {row["id"] for row in rows}
        defaults = {row["id"]: row.get("default") for row in rows}
        return ids, defaults, rows
    ids = set(native_parameter_ids or ())
    return ids, {}, []


def describe_gre3d_mapping(legacy_schema, native_parameter_ids=None, *, native_schema=None):
    """Describe every legacy GRE3D parameter and list native-only controls."""
    if legacy_schema.get("sequence_name") != "gre_3D":
        raise ValueError("Expected the original gre_3D legacy schema")
    native_ids, _defaults, native_rows = _native_schema_parts(
        native_parameter_ids, native_schema
    )
    rows = []
    mapped_targets = set()
    for parameter in legacy_schema.get("parameters", []):
        key = parameter["id"]
        rule = _GRE3D_RULES.get(key)
        if rule is None:
            rows.append({
                "legacy_id": key, "targets": [], "compile_mode": "generator",
                "status": "unmapped",
                "reason": "No explicit legacy-to-native mapping has been reviewed.",
            })
            continue
        targets = list(rule["targets"])
        missing = [target for target in targets if target not in native_ids]
        mapped_targets.update(target for target in targets if target in native_ids)
        status = "native_target_missing" if missing else rule["status"]
        rows.append({
            "legacy_id": key,
            "targets": targets,
            "conversion": rule["conversion"],
            "compile_mode": rule["compile_mode"],
            "status": status,
            "reason": rule["reason"],
            "missing_targets": missing,
            **({"required_value": rule["required_value"]}
               if "required_value" in rule else {}),
        })

    for internal in legacy_schema.get("internal_parameters", []):
        key = internal["id"]
        rule = {"targets": ["n_dummy"], "conversion": "identity",
                "compile_mode": "generator", "status": "candidate",
                "reason": "The hidden legacy dummy_shots parameter has the same stated role as native n_dummy (non-acquiring repetitions before the first view); RF-spoiling and label equivalence still require sequence comparison."}
        missing = [target for target in rule["targets"] if target not in native_ids]
        mapped_targets.update(target for target in rule["targets"] if target in native_ids)
        rows.append({
            "legacy_id": key,
            "targets": list(rule["targets"]),
            "conversion": rule["conversion"],
            "compile_mode": rule["compile_mode"],
            "status": "native_target_missing" if missing else rule["status"],
            "reason": rule["reason"],
            "missing_targets": missing,
            "legacy_default": internal.get("default"),
            "hidden": True,
        })

    # The old GRE3D planning UI is an auxiliary geometry contract, not a
    # normal parameter row. It selects slab excitation in the native generator.
    if "excitation" in native_ids:
        mapped_targets.add("excitation")
        rows.append({
            "legacy_id": "Planning Geometry",
            "targets": ["excitation"],
            "conversion": "planned_geometry_to_excitation_mode",
            "compile_mode": "geometry",
            "status": "derived_candidate",
            "reason": "With planned geometry the legacy generator uses slab-selective RF; without it the legacy generator uses a nonselective block pulse.",
            "missing_targets": [],
            "source": "legacy_planning_geometry_presence",
        })

    native_only = [
        {"id": row["id"], "default": row.get("default"),
         "description": row.get("description", "")}
        for row in native_rows if row["id"] not in mapped_targets
    ]
    return {
        "schema_version": 2,
        "mapping_kind": "mri4all_legacy_gre3d_to_pypulseqpp",
        "legacy_sequence": "gre_3D",
        "native_sequence": "gre3D_sequence",
        "native_parameter_ids": sorted(native_ids),
        "parameters": rows,
        "native_only_parameters": native_only,
        "ready_for_generation": False,
        "note": "This is a mapping audit, not a scanner execution authorization. NSA, ordering, geometry transformation and profile compatibility must be resolved separately.",
    }


def _finite_number(values, key):
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LegacyMappingIncomplete(f"{key}: expected a finite numeric value")
    return float(value)


def _positive_integer(values, key, *, minimum=1):
    value = _finite_number(values, key)
    if value != int(value) or value < minimum:
        raise LegacyMappingIncomplete(f"{key}: expected an integer >= {minimum}")
    return int(value)


def _validated_geometry(values, planned_fov_m, logical_to_scanner,
                        planned_center_logical_m):
    import numpy as np
    from common.geometry import orientation_encoding_matrix

    if planned_fov_m is None:
        fov_cm = _finite_number(values, "FOV")
        if fov_cm <= 0:
            raise LegacyMappingIncomplete("FOV must be positive")
        fov_m = fov_cm / 100.0
        fov = [fov_m, fov_m, fov_m / 2.0]
    else:
        if not isinstance(planned_fov_m, (tuple, list, np.ndarray)) or len(planned_fov_m) != 3:
            raise LegacyMappingIncomplete("planned_fov_m must contain three dimensions")
        fov = [_finite_number({"fov": item}, "fov") for item in planned_fov_m]
        if any(value <= 0 for value in fov):
            raise LegacyMappingIncomplete("planned_fov_m dimensions must be positive")

    if logical_to_scanner is None:
        try:
            matrix = orientation_encoding_matrix(
                values["orientation"], values["readout_direction"]
            )
        except (KeyError, ValueError) as exc:
            raise LegacyMappingIncomplete(f"Unsupported GRE3D geometry choice: {exc}") from exc
    else:
        matrix = np.asarray(logical_to_scanner, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-8, rtol=0)
            or not math.isclose(abs(float(np.linalg.det(matrix))), 1.0, abs_tol=1e-8, rel_tol=0)):
        raise LegacyMappingIncomplete("logical_to_scanner must be an orthogonal 3x3 encoding matrix")

    center = None
    if planned_center_logical_m is not None:
        center = np.asarray(planned_center_logical_m, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise LegacyMappingIncomplete("planned_center_logical_m must contain three finite values")
        center = center.tolist()

    return fov, matrix, center


def map_gre3d_legacy_values(values, *, native_parameter_ids=None, native_schema=None,
                           planned_fov_m=None, logical_to_scanner=None,
                           planned_center_logical_m=None, dummy_shots=20):
    """Map legacy GRE3D values to native generator values without hiding gaps.

    The returned generator values are suitable for an offline comparison
    candidate only. NSA remains an acquisition-layer option; K-space ordering
    and non-identity geometry still require adapters and validation.
    """
    if not isinstance(values, Mapping):
        raise LegacyMappingIncomplete("Legacy GRE3D values must be a mapping")
    required = {
        "TE", "TR", "NSA", "orientation", "FOV", "baseresolution",
        "slices", "BW", "trajectory", "ordering", "FA", "readout_direction",
    }
    missing_values = sorted(required - set(values))
    if missing_values:
        raise LegacyMappingIncomplete("Missing legacy GRE3D values: " + ", ".join(missing_values))

    native_ids, native_defaults, native_rows = _native_schema_parts(
        native_parameter_ids, native_schema
    )
    if not native_ids:
        raise LegacyMappingIncomplete("Native GRE3D parameter schema or parameter IDs are required")
    if native_rows and any(row.get("editable") is not True for row in native_rows):
        raise LegacyMappingIncomplete("Native GRE3D schema contains a non-editable parameter")

    mapped = {}
    unresolved = []
    verification_required = []

    def put(target, value, legacy_id):
        if target in native_ids:
            mapped[target] = value
        else:
            unresolved.append({"legacy_id": legacy_id,
                               "reason": f"Native generator has no '{target}' parameter."})

    te_ms = _finite_number(values, "TE")
    if te_ms < 0:
        raise LegacyMappingIncomplete("TE cannot be negative")
    # The native schema explicitly declares optional te=None as minimum TE.
    put("te", None if te_ms == 0 else te_ms / 1000.0, "TE")
    verification_required.append({
        "legacy_id": "TE",
        "reason": "Compare the native echo-center time with the legacy TE calculation; TE=0 uses native te=None minimum-TE behavior.",
    })

    tr_ms = _finite_number(values, "TR")
    if tr_ms <= 0:
        raise LegacyMappingIncomplete("TR must be positive")
    put("tr", tr_ms / 1000.0, "TR")
    verification_required.append({
        "legacy_id": "TR",
        "reason": "Compare RF-center to RF-center repetition timing after Pulseq raster quantization.",
    })

    flip = _finite_number(values, "FA")
    if not 0 <= flip <= 99:
        raise LegacyMappingIncomplete("FA is outside the original GRE3D GUI range [0, 99] degrees")
    put("flip_angle_deg", flip, "FA")
    verification_required.append({
        "legacy_id": "FA",
        "reason": "Compare the effective flip angle and RF waveform duration; equal nominal degrees do not guarantee identical RF pulses.",
    })

    bandwidth = _finite_number(values, "BW")
    if not 1 <= bandwidth <= 99999:
        raise LegacyMappingIncomplete("BW is outside the original GRE3D GUI range [1, 99999] Hz")
    put("readout_bandwidth_hz", bandwidth, "BW")
    verification_required.append({
        "legacy_id": "BW",
        "reason": "Compare ADC dwell time, ADC sample count and readout duration.",
    })

    fov, frame, center = _validated_geometry(
        values, planned_fov_m, logical_to_scanner, planned_center_logical_m
    )
    for target, dimension in zip(("fov_x", "fov_y", "fov_z"), fov):
        put(target, dimension, "FOV")
    verification_required.append({
        "legacy_id": "FOV",
        "reason": "Compare logical FOV, gradient areas, encoded FOV definitions and slab thickness.",
    })

    base_resolution = _positive_integer(values, "baseresolution")
    slices = _positive_integer(values, "slices")
    put("n_x", base_resolution, "baseresolution")
    put("n_y", base_resolution, "baseresolution")
    put("n_z", slices, "slices")
    verification_required.append({
        "legacy_id": "slices",
        "reason": "Compare native partition count and PAR label range against the legacy phase-encode table.",
    })
    # The original GRE uses 2*Nx ADC samples and oversampling_read=2.
    put("readout_oversampling", 2.0, "baseresolution")

    dummy_shots = _positive_integer({"dummy_shots": dummy_shots}, "dummy_shots", minimum=0)
    put("n_dummy", dummy_shots, "dummy_shots")
    verification_required.append({
        "legacy_id": "dummy_shots",
        "reason": "Compare the RF-spoiling phase progression and first acquired LIN/PAR view against the legacy dummy-shot loop.",
    })
    verification_required.append({
        "legacy_id": "baseresolution",
        "reason": "Compare native ADC sample count, dwell, encoded matrix and readout oversampling against legacy 2*Nx samples and oversampling_read=2.",
    })

    planned = planned_fov_m is not None
    put("excitation", "slab" if planned else "nonselective", "Planning Geometry")

    if values["trajectory"] != "Cartesian":
        unresolved.append({
            "legacy_id": "trajectory",
            "reason": "The original GRE3D implementation only supports Cartesian trajectory.",
        })

    averages = _positive_integer(values, "NSA")
    ordering = values["ordering"]
    if ordering not in {"center_out", "linear_up"}:
        raise LegacyMappingIncomplete("Unsupported legacy GRE3D ordering value")
    unresolved.append({
        "legacy_id": "NSA",
        "reason": "NSA is preserved as an acquisition option but needs backend support for averaging and consistent average labels.",
    })
    unresolved.append({
        "legacy_id": "ordering",
        "reason": "Native gre3D_sequence exposes no ordering parameter; its LIN/PAR ordering must be compared or an ordering adapter implemented.",
    })

    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    frame_is_identity = all(
        abs(float(frame[i, j]) - identity[i][j]) <= 1e-8
        for i in range(3) for j in range(3)
    )
    center_is_zero = center is None or all(abs(float(item)) <= 1e-9 for item in center)
    if not frame_is_identity:
        unresolved.append({
            "legacy_id": "orientation/readout_direction",
            "reason": "The logical_to_scanner matrix is reported but has not yet been applied to native gradient events.",
        })
    if not center_is_zero:
        unresolved.append({
            "legacy_id": "Planning Position",
            "reason": "The planned center requires RF slab-frequency positioning and/or reconstruction phase-ramp handling.",
        })

    generator_values = dict(native_defaults)
    generator_values.update(mapped)
    if native_rows:
        # Validate all values, including the optional TE=None case, against the
        # exact installed PyPulseqPP schema supplied by the caller.
        generator_values = typed.select_values(native_rows, generator_values)

    profile_blockers = []
    if generator_values.get("te") is None:
        profile_blockers.append("Current native GRE3D volume annotation requires a finite explicit TE")
    if generator_values.get("excitation") != "slab":
        profile_blockers.append("Current native GRE3D volume annotation requires excitation='slab'")
    if generator_values.get("n_dummy") != 0:
        profile_blockers.append("Current native GRE3D volume annotation requires n_dummy=0")
    if generator_values.get("readout_oversampling") != 1.0:
        profile_blockers.append("Current native GRE3D volume annotation requires readout_oversampling=1.0")
    if math.radians(float(generator_values.get("flip_angle_deg", 0.0))) > 0.12:
        profile_blockers.append("Current native GRE3D volume annotation limits flip angle to 0.12 rad")

    targets = set(mapped)
    native_only = sorted(native_ids - targets)
    return {
        "schema_version": 2,
        "legacy_sequence": "gre_3D",
        "native_sequence": "gre3D_sequence",
        "generator_values": generator_values,
        "acquisition_options": {"averages": averages},
        "geometry": {
            "logical_to_scanner": frame.tolist(),
            "planned_fov_m": list(fov) if planned else None,
            "planned_center_logical_m": center,
            "requires_gradient_transform": not frame_is_identity,
            "requires_positioning": not center_is_zero,
            "excitation_mode": "slab" if planned else "nonselective",
        },
        "native_only_parameters": native_only,
        "unresolved": unresolved,
        "verification_required": verification_required,
        "native_volume_profile_eligible": not profile_blockers,
        "native_volume_profile_blockers": profile_blockers,
        "offline_candidate_generation": True,
        "ready_for_generation": not unresolved,
        "execution_authorized": False,
    }
