# Phase 4.3e1: single-file three-plane Localizer (offline)

This adds an explicit `MRI4ALLLocalizerProfile three_plane_cartesian_v1`
profile. It is not inferred from a filename and is not scan authorization.
The ordinary single-plane SequenceLibrary and queue gates remain closed for
multi-plane files until the corresponding MRD and MRpro path is verified.

## Build and inspect

Start with a previously validated, centred, unmarked axial selective GRE
Soft Delay template, with one LIN SET per ADC and no other source labels.
If needed use Phase 4.3a to derive its centred version first. The builder
uses the existing exact-trapezoid gradient transform and leaves RF/ADC
scalar settings unchanged. It writes one signed `localizer.seq` template,
one signed default `execution.seq`, and two JSON reports, atomically in a
new output directory. Original files are read-only.

    uv run --locked python -m sequence_backend.localizer build /path/centered_axial.seq --output-dir /path/new_localizer
    uv run --locked python -m sequence_backend.localizer audit /path/new_localizer/execution.seq
    uv run --locked python -m sequence_backend.localizer materialize /path/new_localizer/localizer.seq --output-dir /path/new_execution --set TE=0.006 --set TR=0.050

The example TE/TR values must be within the actual template's Soft Delay
ranges; otherwise select valid values. The `materialize` command uses
existing PyPulseqPP and the official writer, and validates the three groups
after serialization. The legacy `measure_gre` function is unchanged for
unmarked sequences; only the explicit profile dispatches to per-plane
measurement with a full chronological return value.

## Label and geometry contract

- One continuous sequence, sequential SLC 0=Axial, 1=Coronal, 2=Sagittal.
- LIN complete exactly once within each SLC; other labels are zero.
- Same matrix, FOV, TE/TR and ADC dwell for all three planes. Single-slice
  dimensions and square in-plane FOV. Explicit LIN/SLC initialization.
- RF excitation and physical ADC grid independently audited per plane,
  centered at isocenter, low-tip selective GRE, trapezoids only.
- SLC does not determine geometry by itself. Physical normal must match
  group, actual signed frame comes from the independently fitted grid.
- Physical TE/TR measured per group, inter-plane RF gap >= TR.
- Retain chronological original ADC/RF block IDs and index ranges. No
  signal mutation, no new phase offsets at reconstruction, no phantom
  transformation. Future Koma execution must preserve spin history across
  planes (no independent reset and no claim of equal Bloch contrast).
- The report is derived from the exact signed fixed file and contains SHA256,
  physical plane geometry and complete per-group validation. The synthetic
  reference FOV is not patient geometry.

The first profile is intentionally narrow. Interleaved SLC, nonzero offsets,
refocusing SE/TSE, arbitrary gradients, heterogeneous FOV/matrix, patient
coordinates and hardware are not admitted. No change to GUI or Shim Box yet.

## Tests

    uv run --locked pytest -vs tests/test_localizer_profile.py -k 'not pulseq and not single_plane_library'
    uv run --locked pytest -vs tests/test_localizer_profile.py

The first command tests pure synthetic arrays and timing dispatch. The
second additionally exercises the actual pinned PyPulseq/PyPulseqPP template
builder, materialization, serializer and rejection gates. Neither invokes
Koma, ISMRMRD, MRpro, Qt, or real hardware.
