# B1 — opt-in Localizer oblique 2D Pulseq generation (offline only)

Based on `feature/localizer-planning` at `a29cf451677fbb18ce7c25c7cad2c39505693310`.

## Scope

- Modify only `sequences/common/make_se_2D.py`.
- Add `tests/test_localizer_oblique_pulseq.py`.
- **Do not modify** `sequences/localizer.py`, `services/ui/examination.py`, simulation, reconstruction, or any hardware scan gate.
- The new generator path is selected only when `inputs["logical_to_scanner"]` is explicitly provided. It requires positive `Slice_Thickness`.
- Supply the full **logical read/phase/slice -> physical scanner XYZ** matrix from Phase A's `prescription.encoding_geometry.logical_to_scanner`, NOT the box rotation matrix alone.
- Matrix validation allows determinant -1, needed for legacy Coronal encoding. The matrix must be orthogonal and finite.
- All acquisition gradient events, including slice selection, slice rephasing, phase encoding, readout, and spoiling, are rotated using the same physical matrix.
- Refocusing remains the existing non-selective block pulse. No RF slab translation is attempted (isocenter only).
- New path fails closed when final `seq.check_timing()` reports errors. Existing legacy behavior is unchanged.
- No artificial scaling of prescribed gradient areas. If physical gradient constraints cannot be met, generation must reject rather than silently modify the FOV.

## Apply from the repository root

```
git switch feature/localizer-planning
git status --short
python /path/to/apply_phase_b1.py --check
python /path/to/apply_phase_b1.py
python -m py_compile sequences/common/make_se_2D.py tests/test_localizer_oblique_pulseq.py
git diff --check
git diff -- sequences/common/make_se_2D.py
```

## Run tests in the repository's working environment

```
python -m pytest -q tests/test_localizer_oblique_pulseq.py
python -m pytest -q tests/test_localizer_planning_geometry.py tests/test_geometry.py tests/test_localizer_slice_selection.py tests/test_gre_gradient_transform.py tests/test_gre_slab_selection.py tests/test_simulation_geometry.py
```

The new tests generate and reread actual Pulseq `.seq` artifacts and inspect orientation-dependent excitation and ADC gradient vectors, matrix-validation failures, spin-echo timing, and no-output behavior when timing fails.

## Hold points

B1 does not allow rotated FOV to enter the normal scan pipeline. Existing `localizer_plan_matches_legacy_acquisition()` checks in both UI and sequence acquisition stay enabled.

If an oblique test fails due to timing, gradient merging, or physical amplitude/slew constraints, do **not** suppress the check. Inspect the generated physical-gradient superposition and real block durations. The vendor Pulseq dependency is not available in the patch-build container, so full execution must happen in your project environment.
