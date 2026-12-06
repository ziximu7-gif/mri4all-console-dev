# Imported Pulseq planning UI (Phase 4.3e4b3a)

This increment adds a numeric rigid-pose editor, not direct mouse manipulation of
FOV handles. The separate modal dialog prevents legacy editing state, result
autoload and queue selection from owning the planning views. It reuses the
existing native 2D image loader, physical projection/intersection code and 3D
texture/wireframe code, with an explicit `ScanGeometry` instead of a normalized
`Box3D`. The 3D camera remains interactive, but all prescription handles are
hidden. No Shim or resize controls are created. No DICOM conversion or image
reorientation is needed.

## Workflow

1. Reconstruct one verified native three-plane Localizer in the examination.
2. Select an unscheduled imported selective 2D draft. Open the existing task
   edit action. Choose **Plan FOV...** rather than **Run Koma simulation...**.
   Localizers and existing non-plannable profiles retain the old launch path.
3. The application worker captures the draft revision, audits the original
   source and resolves the exact bound reference (latest completed reference for
   a new ordinary draft). It checks the revision again before exposing the plan.
4. Edit absolute scanner XYZ centre in mm and absolute MRI4ALL Euler angles in
   degrees (`Rz @ Ry @ Rx`, the existing Y sign convention). **Preview pose**
   validates the in-memory pose and synchronizes all four physical views. It
   does not run the compiler. Translation-only edits keep the exact saved
   signed rotation matrix; untouched components are not rounded through fields.
   The RF spectral half-power width is displayed separately from recon FOV[2].
5. **Apply plan** is enabled only for the last successfully rendered pose with
   no unpreviewed input. A worker calls the existing atomic `commit_plan` with
   the original revision. Unsupported waveforms or stale sources are rejected.
   The editor does not schedule acquisition. A successful commit closes the
   dialog and refreshes the same queue item. Reopen to edit the committed plan.
   **Cancel** or the close button discards the in-memory plan without writes.
   While an open/commit worker is active, closing/cancelling is disabled; it is
   not safe to interrupt a publishing transaction. An unexpected late failure
   that changes the revision invalidates the session; reopen and inspect it.
6. To launch a simulation, open the task again and explicitly choose **Run
   Koma simulation...**. The existing dialog and scheduler apply all receipt,
   exact prescribed option and physics admission checks. No T510 path changes.

The UI only hints that a draft may support planning. The actual existing
source, reference, geometry and transaction gates decide admission. A geometry
preview is not proof that the requested gradient rotation is representable.
The reference is pinned by identity, not by whatever is currently on screen.
The draft must be empty and unscheduled. Apply does not resize or regenerate
matrix/TE/TR. Phase 4.3e4b3b can add native mouse translation and rotation by
calling `PlanningSession.update_pose` using the signed ImagePlaneGeometry or
scanner-space 3D interactions. Do not feed legacy unsigned ROI coordinates
into this controller. Phase 4.3e4b3c adds the real Koma/MRD/MRpro queue lifecycle.
The atomic commit retains the existing no-power-loss-durability limitation.

## VM verification

```bash
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_pulseq_planning_ui.py
uv run --locked pytest -vs -x --tb=short tests/test_planned_snapshot.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_planned_task.py tests/test_localizer_reference.py
```

The controller/transaction tests reuse synthetic reference and compiler
fixtures; they do not prove MRI physics. The two existing real Pulseq
integration cases now also use the controller for their second commit and
subsequent schedule validation. Actual GUI OpenGL rendering requires a normal
VM desktop and manual inspection of the three native images and 3D wireframe.
No Julia simulation is added in this increment.
