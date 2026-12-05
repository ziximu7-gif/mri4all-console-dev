# Phase 4.3e4a: imported Pulseq planning contract and offline preview

Prerequisite: Phase 4.3e3b native reference tests and its extended real Localizer
queue test pass in the VM. This step is deliberately read-only with respect to
all library, draft, completed-task and queue files. No GUI or service routing
changes, no hardware authorization, and no new acquisition or recon algorithm.

## Reference vs acquisition geometry

`common.pulseq_planning.resolve_reference(completed_root, exam_id, scan_id=None)`
selects the highest scan number among completed successfully reconstructed
imported Localizers in the same examination. The existing queue folder naming
convention is checked against task identity; a filename or protocol name does
not grant eligibility. If an explicit scan ID is requested, select that exact
completed task. If the selected reference's files fail verification, reject it
rather than silently choose another scan. Existing e3b reference admission
validates the snapshot, reports, image data and hash links. The binding holds
exam and scan IDs, execution, MRD, image and geometry hashes and reference FOV.
It is not a GUI cache. It verifies existing acquisition/recon provenance,
not a cryptographic signature of editable JSON or an independent fresh audit
of the already acquired reference waveform. The target execution itself is
physically re-audited before any preview is published.

`sequence_backend.planned_execution.read_planning_source` independently checks
an unscheduled imported draft in the acq queue, its immutable snapshot, exact
materialized execution, actual signed frame and RF/ADC reference. It reuses
`library.validate_execution`, `fov_position._source_geometry` and the existing
slice audit. Initially support only the already verified unpositioned-in-plane,
orthogonal selective GRE Soft Delay template family. The template can have a
nonzero normal RF carrier offset. Localizer, already-positioned sources,
oblique source templates, arbitrary gradient mixing, 3D, refocusing and other
unsupported profiles are not made editable by this phase.

`create_plan` produces a JSON-compatible record. Its target defaults to the
source's actual acquisition centre and signed logical frame. Source matrix,
recon FOV, encoded FOV, TE/TR and RF spectral width are locked. A new task
inherits the reference, not a previous task's target FOV. `update_plan` takes
an absolute scanner centre in metres and proper rotation matrix. The existing
fixed-water and encoded-periodicity limits apply in the target frame and the
inverse-rotated source frame; the centre must also lie in the Localizer reference
volume. This checks only the centre, not whole box containment. Rotation is
requestable, not guaranteed representable: the existing exact-trapezoid
compiler can reject requests. No waveform approximation.

Keep the two geometry uses separate: `display_geometry` uses the independently
audited small-tip spectral half-power width along the slice normal (not nominal
or measured Bloch thickness); `compiler_geometry` uses recon FOV including the
existing declared third extent because this is the current compiler contract.
Neither changes the excitation thickness. Use the existing `ScanGeometry` and
`ImagePlaneGeometry`, scanner XYZ metres, signed logical axes. No shim work.

## Offline preview API

`initial_plan(folder, queue_root=..., completed_root=..., exam_id=...,
reference_scan_id=None)` uses the current immutable draft and independently
verified completed reference. `compile_plan(folder, plan, output, ...)`
re-reads both inputs, checks the plan and derives a template from the original
source, never a previously derived execution. It dispatches to the existing
4.3c translation compiler for unchanged frame, or the 4.3d1 exact-trapezoid
rotation compiler. Numerically unchanged frames within the existing 1e-10
rotation tolerance are canonicalized to the original frame. Resolve the
original selected TE/TR through Soft Delay, re-audit the final serialized file
with `validate_execution`, `audit_fov_execution` and `check_preview_request`,
check exact requested centre/frame and locked matrix/FOV. Store actual RF
spectral width of the final execution as a diagnostic; existing compiler
waveform and rotation checks constrain the physical RF/gradient shape.

Publish a new directory outside task roots containing derived `template.seq`,
`execution.seq`, `materialization.json`, `derivation.json`, `planning.json`.
The report binds original source, reference, requested geometry, derived and
final file hashes. It is intentionally not an official five-file snapshot
(no protocol.json, no validation.json, no PREPARED marker); `acquisition` is
`not_authorized`. Re-read inputs before publishing atomically, never edit or
replace the original draft/reference or library. No extra offset or rotation
in acquisition or recon. This offline API is for automated testing and the
future GUI, not a required user command or a new researcher-facing workflow.

## Verification

    uv run --locked pytest -vs -x --tb=short tests/test_pulseq_planning.py
    QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py -k real

Pure tests exercise actual reference file validation with synthetic MRD bytes,
source/target contracts, changed bindings, and explicit compiler doubles for
transaction tests. Two actual Pulseq integration tests use existing automated
GRE and reference fixtures, create a real imported task with non-default TE/TR,
and invoke the actual orthogonal/oblique compilers. No user template or phantom
needed. The extended real queue test also resolves a real completed reference
and verifies binding; it adds no second Koma simulation. These real integration
checks require the VM's pinned dependencies. No changes to deps or services.

Next 4.3e4b: integrate verified plan with editable 2D and 3D overlays, locked
size/thickness, reference binding and an explicit atomic draft commit before
queue authorization. Preserve original template/preset provenance alongside
derived execution; avoid claiming original template digest equals derived
bytes. Do not schedule from the offline preview directly. Keep all RF/ADC
geometry in final execution.seq, no recon phase correction.
