# Size-aware selective 2D Pulseq planning (c1b1 through c1b2 unified)

Prerequisite: c1b1_fix1. This patch replaces the unpublished-to-VM c1b2
proposal, not an update to it. Reuse the existing compiler, snapshot and
commit entry points. No second persistence module, no additional transaction,
and no additional permanent intermediate sequence files. Existing v1 records
remain compatible. No hardware authorization.

## API and provenance

`sequence_backend.size_planning`:

- `open_size_plan(folder, *, exam_id, reference_scan_id=None)` returns the
  opaque existing draft revision, a v2 plan, and a validated reference. It
  reads the original archived snapshot for a planned draft, retains its bound
  reference and target pose, and restores committed v2 sizes (or original
  read/phase FOV for v1). No `EDITING`/`LOCK` or other task writes.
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
  it is not a valid queue snapshot. The common compiler adapter verifies the
  returned bytes before passing the preview to the shared snapshot builder.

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

## Shared persistence and commit API (c1b2 unified)

```python
from common.planned_task import commit_plan
from sequence_backend.size_planning import open_size_plan, update_size_plan
from sequence_backend.inplane_scaling import GradientLimits

revision, plan, ref = open_size_plan(folder, exam_id=exam_id)
plan = update_size_plan(plan, plan['source'], ref, target_read_phase_m=[0.075, 0.035])
# limits: explicit offline policy, NOT T510 hardware qualification
assert isinstance(limits, GradientLimits)
committed = commit_plan(folder, plan, exam_id=exam_id,
                        expected_revision=revision, limits=limits)
```

The existing `planned_execution.compile_plan` accepts a v2 plan with an
explicit revision and GradientLimits, and adapts the already-tested size/pose
compiler to the same five-file preview contract as v1. The existing
`planned_snapshot.prepare_planned_snapshot` owns archive creation, final
physical validation and both linkage profiles. The existing `commit_plan`
owns the same revision, reference, LOCK and renameat2 checks. No alternative
commit function. No PREPARED marker until the existing scheduler is called.
A prepared copy without the same-task receipt cannot schedule. A committed
v2 draft must be reopened through the size-aware adapter; the old rigid
editor rejects it until c1c connects the GUI.

Both snapshot versions retain the same 11 files: the five active inputs,
`planning_source/` with the original five inputs, and
`planning_derivation.json`. The latter contains the v2 scale/pose/composition
reports and intermediate SHA256s. Intermediate bytes are verified at compilation
and discarded, not archived. The committed receipt covers exactly these 11
files. Reading a snapshot validates bytes and report linkage, not fresh MRI
physics, and cannot re-read discarded intermediate sequences. A new compilation
uses the original archive. This is reproducibility by re-compilation, not a
promise of byte-identical output across tool versions. The old (not applied)
13-file c1b2 proposal is not a supported on-disk format for this patch.

```bash
uv run --locked pytest -vs -x --tb=short tests/test_size_snapshot.py
uv run --locked pytest -vs -x --tb=short tests/test_size_snapshot_real.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_planned_snapshot.py tests/test_planned_task.py tests/test_size_planning_real.py
```

Expected: 53 independent transaction tests; 2 real size commit/reopen/schedule
cases; prior 49 + 46 + 4 regressions. Independent transaction tests explicitly
use physics/reference doubles and real local filesystem transactions. Actual
VM dependencies and integration must be tested separately. No GUI resize,
Koma acquisition, real dispatcher or hardware test in this patch.

Next c1c: reuse the existing PlanningSession and dialog/viewers; expose a
size-capable adapter and reuse the legacy resize interactions when their
coordinate contract permits. Do not create another planning dialog. Preserve
physical coordinates and single-source geometry, validate using the current
compiler, and run Koma/MRD/MRpro end-to-end before expanding slice thickness.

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

## Phase 4.3e4c2b: RF spectral width in the existing size plan

Requires c1b2_unified, c1c_fix1 and c2a_fix2. Do not apply superseded c1b2.
The existing v2 size/pose profile now accepts one optional target field,
`target_rf_width_m`. Old v1 and v2 records with no field retain their exact
shape, meaning and checks; an explicit width must be finite and positive.
Older software rejects the extended record rather than silently ignoring it.
The immutable source description remains unchanged (including its original
RF width and old rigid capability flags). The controller derives eligibility
from the original source centre; the compiler re-audits the actual RF carriers.
A non-centred source remains eligible for rigid and in-plane plans only.
This is not a generic slab/multislice or nonselective sequence transform.

`compile_plan` and `commit_plan` remain the common public entry points. The
existing size adapter forwards the optional RF width to the verified c2a
scaler, and then positions/rotates the result with the same rigid compiler.
`verify_width_chain` compares the actual native scaled RF width using c2a's
reciprocal writer bound and compares the final positioned/rotated width to
that audited native width using the existing rigid width check. For ADC
trajectory verification only the normal residual scales with the RF gradient;
the encoded third extent remains unchanged. This does not reinterpret RF
spectral width as nominal thickness, measured Bloch width or MRD encoding FOV.
The physical TE/TR and duration bound remains 1 ns. Existing trajectory,
waveform, receiver-offset and offline gradient limits remain in force.

There is no new snapshot layout, receipt, transaction or queue mode. The
same 11 committed files bind original bytes, reports and final execution.
The linked derivation records the native scaling status and source/target RF
width when the new field is present. Reopening retains the exact prescription
and recompiles from the original archive. Reset restores the opening plan;
Cancel never writes; Apply never schedules. The prior 11-file provenance
policy continues (intermediate bytes verified during compilation, not stored).
This extension is simulation only, not T510 authorization.
