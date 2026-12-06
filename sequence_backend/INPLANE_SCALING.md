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
