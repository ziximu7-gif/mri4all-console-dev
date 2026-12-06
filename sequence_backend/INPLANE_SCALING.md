# Phase 4.3e4c1a: offline selective-2D in-plane scaling

The Phase 4.3e4b3c rigid-plan workflow remains unchanged. This patch is a
prerequisite numerical and serialization capability, not queue admission or a
GUI resize feature. No existing compiler, GUI, MRD, recon, task or service code
is modified. The new helper produces in-memory preview bytes and a report only.

## Prescription

For the original native logical-to-scanner signed orthogonal frame `R0`, let
`rho = target_recon_fov / original_recon_fov` in the logical read and phase
axes, with `rho[2] = 1`. The target encoded FOV is `old_encoded_fov * rho`,
so oversampling and both matrices stay fixed. All native-axis gradient samples
(including prephasers, rephasers, spoilers, and readout plateaus) are transformed
by `G_new(t) = R0 @ diag(1/rho) @ R0.T @ G_old(t)`. Since this profile only
supports exact signed axis permutations, this is a diagonal positive scale in
scanner XYZ. No RF, ADC, matrix, timing or third-axis changes.

This scope intentionally excludes arbitrary/extended gradients, grouped or 3D
sequences, previously positioned sequences and non-native source frames. The
normal RF carrier offset can remain unchanged because its gradient and slice
position remain unchanged. An in-plane or oblique target must subsequently be
compiled from the resized original template by the existing positioning/rotation
compiler; never reuse an old positioned execution's RF/ADC offsets.

## Serialization and validation

The narrow Pulseq 1.5.0 serialized-template adapter updates only recognized
`FOV`, `ReconFOV`, `EncodedFOV` definitions, exact trap amplitudes, and gradient
ID references in blocks. It retains all RF/ADC/shape/extension/soft-delay data,
including labels and durations. If an event ID is shared across axes with
unequal scales, it is split, rather than modifying the slice gradient by
accident. The obsolete source Pulseq signature is replaced with a new MD5
checksum over the derived template's exact LF-normalized bytes. As specified
in Pulseq file format section 2.4 (https://pulseq.github.io/specification.pdf),
the additional newline immediately before `[SIGNATURE]` is excluded from the
hashed body. This keeps the existing PyPulseqPP `verify=True` reader enabled;
the SHA256 snapshot and materialization identities remain unchanged in scope.
MD5 is a file-integrity checksum, not a cryptographic authorization signature.

Fix2: canonicalize only changed trap amplitudes to six significant digits
(`.6g`, equivalent to the PyPulseq `[TRAP]` writer's `{:12g}` precision) before
signing. The VM's strict materializer rejected -156249.6 Hz/m becoming
-156250 Hz/m during serialization, even though the relative change was within
the existing independent scaling bound. The derived template now contains the
actual representable value from the start. Reject nonfinite or underflowed
values and serialization error beyond the existing 5 ppm bound. Unscaled
trap records retain their original amplitude tokens, including shared slice
IDs; RF, ADC, timing, labels and shapes are unchanged. The ideal FOV/gradient
prescription and both independent amplitude/trajectory bounds are unchanged.
The existing materializer's strict 1e-12 event comparison and signature
verification remain in force; there is no fallback to unsigned or unverified
execution. Both the original and the final serialized execution still undergo
all of the existing physical audits and explicit gradient limit checks.

This is not a general new sequence parser or final serializer. The existing PyPulseq/PyPulseqPP readers, soft-delay materializer,
`library.validate_execution`, `_source_geometry`, and `audit_slice_file` perform
source and candidate verification. The materializer produces the fixed execution
and its new byte identities. Nonstandard file layouts or FOV definitions reject.

`compile_inplane_preview(snapshot_dir, target_read_phase_m, *, limits)` takes
an ordinary original snapshot and a positive two-element target FOV in metres.
It audits the original bytes and uses the original selected TE/TR. It stages
and materializes the transformed template in an isolated temporary directory,
validates the candidate, returns `ScaledPreview(template_bytes, execution_bytes,
report)`, and deletes the temporary working directory. It does not publish
protocol.json, validation.json, a planning receipt or a PREPARED marker. There
is no GUI action, library import action or scheduling integration in this patch.
The report says `acquisition=not_authorized`, `hardware=not_checked`.

Explicit `GradientLimits(max_grad_hz_per_m, max_slew_hz_per_m_per_s)` are
required, with no default hardware values. The checks use the scanner vector
norm, not just individual axes: exact trap knots and constant slew intervals
include simultaneous axes. Both source and serialized candidate must satisfy
these offline limits. These values are not T510 ratings or scanner authorization.
The real tests derive test-only limits from fixture peaks and exercise rejection
with an intentionally insufficient limit; they do not establish device limits.

The native parser checks block order and all decoded non-gradient events, trap
timing, scaled amplitude/area, ADC/RF times, actual physical k-space, and
encoded-FOV normalized k-space. Unscaled gradients are exact. A distinct
5 ppm relative comparison is used only for separately serialized trap values
(six significant digits), and a 10 ppm peak-relative plus 1e-8 absolute bound
only for independent physical/normalized ADC sample comparison. These do not
replace or loosen any existing grid, RF, hardware or queue admission threshold.
Existing source/derived RF spectral audits must agree; the slice half-power
width is a small-tip spectral estimate, not measured Bloch slice thickness.
All five original snapshot files are rechecked byte-for-byte before return.

## VM verification

Run from the console root, without installing dependencies:

```bash
uv run --locked pytest -vs -x --tb=short tests/test_inplane_scaling.py
```

Expected after c1b1_fix1: 104 collected, 99 independent serialization/numerical
checks and 5 real fixture integration tests. The 15 added tests check
nine-significant-digit numeric FOV definition writer stability, reject values
outside the existing 1e-12 m FOV bound (including encoded FOV), and invoke
the actual slice derivation's exact non-name definition check. The requested
physical FOV, gradient prescription, third extent, non-FOV definitions and
all existing admission thresholds are unchanged. Fix2 adds 12 tests for writer-stable
positive/negative and fractional amplitudes, the observed VM regression,
unrepresentable values, shared unchanged slice gradients and the unchanged
independent block-scaling bound. The added signature tests cover
stale or absent source signatures, LF/CRLF and EOF cases, exact checksum bytes,
changed content/prescriptions, and real materializer acceptance/rejection.
The original scaling and physical validation assertions are unchanged. The independent checks use synthetic decoded
events and a deliberately incomplete text fixture, not MRI simulation. The
real cases use `write_spoiled_template`, `SequenceLibrary`, `prepare_snapshot`,
real PyPulseq/PP materialization, nondefault TE/TR, unequal read/phase FOV
changes (expansion and one-axis shrink), and insufficient offline limits.
No external sequence, phantom, Koma worker, Qt/OpenGL or live service required.

Regression (unchanged rigid-plan functionality):

```bash
uv run --locked pytest -vs -x --tb=short tests/test_planned_snapshot.py
```

After the real compiler passes: implement a versioned size-aware plan and
snapshot linkage, preserve original template provenance, compile resize before
translation/rotation, and verify in the same Atomic Commit transaction; then
connect GUI resizing and perform a real Koma/MRD/MRpro end-to-end comparison.
Slice/RF width adjustment is a separate capability (Phase 4.3e4c2).

## Phase 4.3e4c2a: extend the same scaler to RF spectral width

The existing `InplaneScale`, `prescribe_scale`, and `compile_inplane_preview`
are extended rather than replaced. No new production module, transaction,
Snapshot format, or GUI window is introduced. Existing c1 calls with no
width argument keep their reports, third-axis gradient and comparison rules.

```python
preview = compile_inplane_preview(original_snapshot_dir, [read_m, phase_m],
                                 limits=offline_limits,
                                 target_rf_width_m=width_m)
```

The optional width is the physical **small-tip half-power spectral width** in
metres, using the existing `audit_slice_file` on the original execution as the
source. It is not necessarily the nominal slice-thickness parameter in a
researcher's sequence or the measured Bloch profile width. For unchanged RF
samples, duration and bandwidth, set the third entry of the existing logical
scale to `source_rf_width_m / target_rf_width_m`. The same trap transformer
scales every normal-axis gradient, including excitation, rephaser and spoiler;
read/phase scaling can be combined in one transform. The third encoded and
reconstruction FOV components and both matrices stay fixed. Preserve the RF,
ADC, label and soft-delay events. No metadata-only layer thickness change.

This first width capability is limited to native, selective orthogonal
Cartesian GRE sources with **zero native carrier-plane offset and zero RF
frequency/ppm offsets**. The previously supported nonzero native carrier
offset is still supported for in-plane-only changes. Do not retain nonzero
RF frequency while changing the normal gradient: that would silently move the
slice. After width scaling, the existing RF/ADC positioning and oblique
compiler calculate offsets for the desired centre and direction.

Source and candidate RF audits, full block comparisons, timing, MD5/SHA256,
actual ADC trajectory and offline gradient/slew limits are retained. The
normal-axis ADC residual must match its predicted scaled value, under the
same physical comparison bound; the first two encoded-normalized coordinates
remain invariant. Normal residual is not set to zero artificially and is not
confused with a third encoded-FOV change. Rephasing or trap rounding that
cannot satisfy the existing checks is rejected, not corrected in reconstruction.
For changed normal gradients the additional RF width check uses the reciprocal
of the existing 5 ppm trap amplitude serialization bound (plus 1e-12 m); if
the normal scale is one, the prior 1e-12 m width check remains. The existing
physical RF and grid audits are still required independently.

The new preview reports `compiled_selective_geometry_preview_only` and adds
`source_rf_width_m` and `target_rf_width_m` to the existing report; the actual
audited `rf_half_power_width_m` stays separate. `acquisition=not_authorized`,
`hardware=not_checked`. This is not a schedulable Snapshot. The original task,
library, and reference are not changed. The next patch integrates the width
prescription into the existing size-plan, common commit and GUI path; it must
retain the earlier rigid and in-plane plans. Do not unlock the layer control
or use this preview as a task execution before that integration is validated.

VM tests (the original 104 plus 58 new tests, 162 collected):

```bash
uv run --locked pytest -vs -x --tb=short tests/test_inplane_scaling.py
uv run --locked pytest -vs -x --tb=short tests/test_size_planning.py tests/test_size_snapshot.py
uv run --locked pytest -vs -x --tb=short tests/test_size_planning_real.py tests/test_size_snapshot_real.py
```

The 55 new independent checks cover signed frames, width/encoding separation,
shared traps, exact signature/unchanged events, centre/carrier rejection,
reciprocal width bounds, actual normal trajectory prediction and vector limits,
plus an independent piecewise-constant Bloch rotation model. The two new real
fixture cases widen a slice, and narrow a slice with in-plane resize; each
materializes with the original selected TE/TR and validates RF/ADC geometry,
then calls the existing native or oblique positioning compiler with a nonzero
centre. They include an independent spatial-scaling check using actual parsed
RF samples and gradient amplitude, not an absolute Bloch-width calibration
or KomaMRI execution. The original 5 real tests remain. In c2a_fix1, the RF-width cases use the
existing `derive_slice_template` to centre the original 4 mm GRE fixture in a
separate temporary library and ordinary snapshot, preserving its selected
TE/TR, metadata, gradient peaks and RF spectral width. The original source
and its library are hash-checked before and after the test. The additional
real off-centre rejection test explicitly retains the production zero-carrier
restriction; this is a fixture correction, not a new physics capability.
In c2a_fix2, the real scaled preview uses the existing composed timing guard
`size_planning._check_timing` for measured TE/TR and duration, just as the
final positioned execution does. The observed measured TE difference was
0.947199985 ns, below the existing `TIME_ATOL_S = 1e-9` s bound; exact
floating-point dictionary equality was not the compiler's acceptance rule.
A numerical regression reproduces that difference and rejects changes above
the existing bound for TE, TR and duration. No production tolerance, RF/ADC
event check, requested TE/TR or trajectory check is changed. No new dependencies,
external phantom, live service, or hardware use. No absolute RF width or
hardware limit claims; the physical profile and representability bounds can
still reject a prescription. Full Koma/MRD/MRpro queue regression and GUI
manual acceptance follow the shared planning integration.
