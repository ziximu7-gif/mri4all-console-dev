# Phase 4.3e4b3b — physical mouse planning

Prerequisite: Phase 4.3e4b3a applied and VM tests passed. This patch is a
local source transformation; it does not fetch GitHub, create a branch,
install dependencies, modify task data, start a service, commit or push.

## Workflow

1. Run the existing one-task three-plane imported Localizer and complete its
   reconstruction. Create an independent imported selective-2D draft.
2. Edit the draft, choose **Plan FOV...**. The modal editor reopens the bound
   reference and current committed pose, or selects the latest eligible reference
   for an unplanned draft (unchanged b3a controller behavior).
3. In the native 2D images, drag the yellow square to translate in the displayed
   physical plane; drag the orange round marker to rotate about the signed
   displayed image normal. Use manual pan/zoom if a marker is outside the view.
   In 3D, drag the existing XYZ arrow tips for scanner-axis translation, or the
   existing round box corners for trackball rotation. Face resize handles are
   hidden and never picked. Empty space retains camera navigation. Numeric
   fields remain available for exact supported poses.
4. All four views and the numeric fields update from one validated absolute
   physical pose. No sequence compilation occurs on mouse motion. Apply and
   numeric editing are disabled during a captured gesture. If the proposed pose
   is rejected, the last accepted preview remains visible. Dirty typed fields
   must be previewed or reset before gestures are enabled again.
5. **Apply plan** uses the unchanged revision-checked atomic commit, on the
   existing worker thread; it never schedules. **Cancel** changes no task files.
   Run Koma simulation is still a separate explicit action.

## Coordinate contract

2D motion maps ViewBox pixels to scanner metres using the actual signed
`ImagePlaneGeometry`, including the stored image-rectangle midpoint and pixel
spacing. Rotation uses physical displacement vectors and cross(horizontal,
vertical), not guessed Axial/Coronal/Sagittal signs or pixel-space angles.
The 3D adapter reads the existing GLViewWidget projection/view matrices; move
arrows solve a ray/axis closest-point problem. Nearly end-on axes fail closed
(use another camera or numerical input). Trackball rotates in the camera basis
and converts to scanner coordinates. These are interaction calculations only;
no modification of gradients, waveform, RF/ADC offsets or data. No Euler
round-trip or cumulative transform during a gesture. Source read/phase FOV,
RF spectral width, matrix, TE/TR and provenance remain locked by the backend.

The existing 3D handle renderer is shared with legacy mode; native mode draws
only corners and arrows, never sets `planning_editable=True`, and does not use
legacy Box3D movement or resize code. Native 2D overlays still use the existing
physical projection/intersection renderer. No new planning geometry model.

## VM verification

From `/opt/mri4all/console`:

```bash
uv run --locked pytest -vs -x --tb=short tests/test_pulseq_pose_drag.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short \
  tests/test_pulseq_planning_drag.py tests/test_pulseq_planning_ui.py
uv run --locked pytest -vs -x --tb=short tests/test_planned_snapshot.py
```

Expected: 31 passed (pure numerical); 38 passed (7 new Qt/session tests + 31
b3a regressions); 49 passed (including the existing two real pinned Pulseq
compiler cases). Qt tests use actual 2D viewer and camera matrices, renderer
item doubles for GL geometry, explicit compiler/reference doubles for draft
transactions. No Qt/OpenGL display or pinned MRI test is claimed locally.
Real GL mouse rendering should be checked in the VM's normal GUI after the
headless tests. Verify legacy controls still work in a legacy planning editor.
For mouse testing use a completed native Localizer, not a legacy DICOM one.
Use a valid small translation or numeric 3-4-5 rotation for compilation; an
arbitrary valid spatial rotation may not be representable by the narrow exact
trapezoid compiler and should be rejected without modifying the draft.

Next: b3c, real Koma/MRD/MRpro committed execution lifecycle regression;
then e4c, validated physical FOV/slice/slab sizing. No T510 authorization.
