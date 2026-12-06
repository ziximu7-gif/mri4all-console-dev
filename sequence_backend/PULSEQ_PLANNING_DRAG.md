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

## Phase 4.3e4c1c: in-plane size controls (supersedes the b3b size lock)

Requires c1b2 **unified** (not the superseded c1b2). The same PlanningDialog,
PlanningSession, physical overlay renderer, drag filter, and commit_plan now
support both plan profiles. No new production module or window. A draft with
no size change keeps v1. A changed size promotes to v2; a committed v2 always
reopens with its exact size prescription and previous recorded offline budget.
Reset restores the entire opening prescription and budget, not the original
library dimensions. Cancel never changes task files.

* Type Read FOV / Phase FOV in mm, then Preview pose. Unedited components
  retain their exact prior values. All four views share the same ScanGeometry.
* Check **Resize FOV** to switch existing mouse controls from move/rotate to
  resize. On the 2D native images use the diamond markers on the projected
  read/phase faces (nearly normal axes are omitted). On the 3D Box use the
  existing legacy face items for read/phase; slice faces remain hidden.
  Uncheck to restore the prior translation/rotation controls. Pan, orbit and
  zoom remain available outside the active gesture. Zoom out or use another
  plane/numeric fields if a handle is clipped or ambiguous.
* Resize is centre-fixed: the full dimension changes by twice the signed
  physical face displacement. Reuse the signed image mapping and existing
  perspective ray/axis calculation. Quantize only the changed size delta to
  0.1 mm; never quantize centre, orientation, or untouched dimensions.
* Offline vector gradient amplitude/slew budgets are editable in Pulseq Hz/m
  and Hz/m/s. For new plans, the UI suggests 2x measured original source peaks
  (same budget as c1a integration tests). This is an explicit simulation-only
  policy, not hardware specifications or authorization. If no suggestion is
  available, enter both positive finite budgets before size Apply. Rigid v1
  Apply does not use this budget. Do not inflate it just to bypass rejection.
* Preview validates geometry only. Apply runs the existing complete physical
  compiler and atomic commit; unsupported exact-trap rotations, unrepresentable
  FOV serialization, physical bounds and gradient budgets may reject a request.
  Preserve the last accepted geometry and unchanged draft on failure. Matrix,
  RF spectral width, nominal third extent, dwell and TE/TR stay locked. Run
  Koma simulation remains explicit and separate. No T510 changes.

Verification in the VM (all commands at repository root):

```bash
uv run --locked pytest -vs -x --tb=short tests/test_pulseq_pose_drag.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short \
  tests/test_pulseq_planning_drag.py tests/test_pulseq_planning_ui.py
uv run --locked pytest -vs -x --tb=short tests/test_size_snapshot_real.py tests/test_planned_snapshot.py
QT_QPA_PLATFORM=offscreen MRI4ALL_REAL_PLANNED_QUEUE=1 MRI4ALL_REAL_PLANNED_RESIZE=1 \
  uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py::test_real_planned_queue
```

Expected: 64 pure pose/size tests; 46 Qt/controller tests (38 prior + 8 new);
51 real/ordinary snapshot regressions; one opt-in real queue test (three
Koma invocations). With MRI4ALL_REAL_PLANNED_RESIZE unset, the earlier rigid
queue regression is unchanged. The new flag applies the tested size and pose
compositions via the physical mouse calculation and actual PlanningSession,
then checks receipt, real ADC/MRD signal and trajectory, and independent
complex MRpro direct Fourier NRMSE < 2e-4. It does not automate visible GUI
mouse actions or validate a real dispatcher. The Qt suite tests real Qt events
and existing renderer items/doubles; visible OpenGL requires manual desktop
verification. Check legacy planning independently. No new numerical tolerance.

## Phase 4.3e4c2b: RF spectral width on the existing resize controls

On an eligible native centred selective-2D source, the same dialog now has
an editable `RF spectral width (mm)` field and enables the signed third-axis
pair of the existing face handles in Resize FOV mode. A projected face that
is nearly normal to the current image plane is omitted, as for read/phase.
Resize about the fixed centre; mouse deltas remain 0.1 mm increments. The
RF width field is disabled on non-centred sources, and width gestures on
those tasks remain disabled. Apply also independently verifies zero RF
frequency/ppm, actual selective RF geometry, representable gradients, timing
and full physical admission; an enabled field is not a guarantee of success.
No silent recentering of a user's original template. The selected target
centre can be nonzero after scaling, and rotation remains separately editable.
The preview box's third extent is the requested small-tip spectral width;
recon/encoded FOV third components, matrices, RF waveform and dwell are fixed.
The actual audited width is stored separately in the existing snapshot link.

VM acceptance (from repository root):

```bash
uv run --locked pytest -vs -x --tb=short tests/test_size_planning.py tests/test_size_snapshot.py tests/test_pulseq_pose_drag.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_pulseq_planning_drag.py tests/test_pulseq_planning_ui.py
uv run --locked pytest -vs -x --tb=short tests/test_size_planning_real.py tests/test_size_snapshot_real.py tests/test_planned_snapshot.py
QT_QPA_PLATFORM=offscreen MRI4ALL_REAL_PLANNED_QUEUE=1 MRI4ALL_REAL_PLANNED_WIDTH=1 \
  uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py::test_real_planned_queue
```

Expected: 240 independent planning/transaction/mouse tests (106 + 63 + 71),
54 Qt/controller cases, 57 real/planned snapshot regression cases (4 + 4 + 49),
and one opt-in real queue test. The width flag implies in-plane resize and
uses a centred GRE fixture made in the existing temporary test library with
the established slice-position compiler. It verifies wider translated and
narrower oblique plans, exact numeric width factors (1.25 and 0.8), physical
in-plane gestures, same-task receipts, real Koma ADC data, MRD and complex
MRpro vs direct Fourier. It does not automate visible GUI interaction or
measure a physical Bloch slice thickness. Without the new flag, older queue
regressions retain their previous behavior. The actual Qt event test exercises
a third-axis face; visible OpenGL still requires desktop acceptance.
