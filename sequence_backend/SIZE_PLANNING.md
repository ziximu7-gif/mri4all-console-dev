# Phase 4.3e4c1b1: versioned size plan and composed offline compiler

Prerequisite: c1a_fix2 and its 89 VM tests. Keep all existing v1 rigid Plan,
Snapshot, receipt, task, queue admission, service, UI and reconstruction code
unchanged. This is the preparation half of c1b; it does not yet admit size
changes to Atomic Commit. No hardware authorization.

## API and provenance

`sequence_backend.size_planning`:

- `open_size_plan(folder, *, exam_id, reference_scan_id=None)` returns the
  opaque existing draft revision, a v2 plan, and a validated reference. It
  reads the original archived snapshot when the draft is already rigid-planned,
  retains its existing bound reference and target pose, and starts with its
  original read/phase FOV. No `EDITING`/`LOCK` or other task writes.
- `create_size_plan(rigid_plan, source, reference, *, target_read_phase_m,
  center_m=None, frame=None)` and `update_size_plan(...)` keep the source and
  reference records unchanged. v2 has exactly three target fields:
  `center_scanner_m`, `logical_to_scanner`, `read_phase_fov_m`.
  The encoded FOV is derived from the original encoded/recon ratio; it is not
  independently editable. Matrix, ADC dwell, selected TE/TR and third extent
  remain locked. Resize is always relative to the ORIGINAL source, never the
  last preview. Reuse v1 `_target` with a geometric view of the resized FOV
  for the periodic, phantom, Localizer and inverse-source-frame constraints.
- `compiler_geometry(plan)` uses the target recon FOV, including the original
  third extent. `display_geometry(plan)` uses the original audited small-tip
  RF spectral width for display thickness. Neither is a measured Bloch width.
- `compile_size_plan(folder, plan, *, exam_id, expected_revision, limits)`
  returns a `SizePosePreview`: c1a intermediate signed template and execution
  bytes/report, final signed template/execution bytes, materialization,
  rigid derivation, and a v2 report. No files are published. Caller must
  explicitly supply c1a `GradientLimits` (offline vector limits, not T510
  specs). The result carries source -> scaled -> positioned byte SHA256s;
  it is not a valid queue snapshot. Existing `commit_plan` rejects v2.

## Numerical pipeline

1. Re-read the existing draft revision, original source, and the bound
   completed reference. Check the v2 record exactly, including target keys.
2. Use c1a_fix2 `compile_inplane_preview` against the original five-file
   snapshot, at the selected TE/TR, with explicit gradient vector limits.
   This checks RF/ADC events, exact traps, six-significant-digit amplitude
   serialization, signature, k-space, matrix, physical timing, unchanged RF
   spectral width and source bytes. Never scale a positioned execution.
3. Pass the scaled, still-unpositioned native template into the existing
   `derive_fov_template` or `derive_oblique_template` using the target center,
   frame and resized recon FOV. The old compiler recalculates RF/ADC offsets
   and rotates the gradients; do not reuse prior positioned offsets.
4. Materialize the final template with the original selected TE/TR; invoke
   unchanged `validate_execution`, `audit_fov_execution`, and
   `check_preview_request`. Verify physical timing, exact matrices, expected
   new recon/encoded FOVs, final center/frame, and final actual gradient/slew
   vector peaks. For unchanged frame, retain c1a exact RF-width comparison;
   for rotation, compare spectral width using six-digit trap serialization
   roundoff (5 ppm + 1e-12 m) in addition to the unchanged RF/rigid audits.
5. Independently compare actual original and final ADC samples: with original
   signed frame R0, target R1 and logical inverse FOV ratio D, require
   k_final = R1 D R0^T k_original, with the original ADC/RF times. Compare
   normalized encoded-FOV k-space as well. Use c1a componentwise 10 ppm peak
   relative + 1e-8 bounds for unchanged frame; for rotated axes compare full
   vector residual norms to the corresponding peak vector norms with the
   same relative/absolute bound, because serialized scanner-axis roundoff
   mixes logical axes. This does not replace existing grid/normal/rotation
   audits. No rounding of actual trajectories or image/signal correction.
6. Recheck candidate bytes, source/reference and the opaque draft revision.
   Return detached in-memory output. No PREPARED, protocol.json, validation.json
   or planning receipt is created by the preview.

## VM verification

Run in the existing locked environment, no install or GitHub sync:

```bash
uv run --locked pytest -vs -x --tb=short tests/test_size_planning.py
uv run --locked pytest -vs -x --tb=short tests/test_size_planning_real.py
uv run --locked pytest -vs -x --tb=short tests/test_planned_snapshot.py
```

Expected: 76 independent tests, 4 real compiler tests, 49 unchanged rigid
snapshot tests. The independent wrapper tests explicitly double only the
v1 binding/target APIs; they are not actual MRI or transaction validation.
The real tests reuse the existing selective GRE fixture and synthetic but
validated completed reference. They exercise selected TE/TR, anisotropic
resize + translation, resize + oblique rotation, re-open a genuinely committed
rigid task from the original archive, and rejected stale/limit/v1-commit
requests without modifying the task. They do not launch Koma or write MRD.

Next c1b2: integrate the versioned plan and intermediate byte proof into the
existing `planned_snapshot.py` linkage and same-task atomic commit. Verify
both v1 and v2 provenance/receipts, stale revisions, source archives, explicit
limits, fail-closed scheduling and re-edit. Then c1c: enable GUI resize and
perform actual Koma/MRD/MRpro end-to-end verification. Do not remove the
existing v1 admission gate or treat this preview as a committed ScanTask.

## c1b1_fix1: numeric definition writer stability

The VM passed resize + translation but failed resize + oblique inside the
existing slice derivation's exact non-name definition comparison. The scaled
serialized FOV previously used 17 significant digits, whereas PyPulseq's
numeric definition writer uses 9. For example, 0.064 * 1.125 is
0.07200000000000001 in binary64, while the writer emits 0.072. Canonicalize
only the derived read/phase FOV tokens before signing; keep the exact user
prescription and gradient transform, and reject serialization error greater
than the existing absolute 1e-12 m FOV check. The existing strict equality,
MD5/SHA256, RF/ADC, timing, actual trajectory and gradient limits are unchanged.
The log did not include the changed definition key; the real VM regression
remains the authority on the cause and success of the fix. Run
`tests/test_inplane_scaling.py` (including the new real slice derivation test),
then `tests/test_size_planning_real.py` and the existing plan/snapshot tests.
