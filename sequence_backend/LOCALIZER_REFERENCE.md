# Phase 4.3e3b: native three-plane reference display

Prerequisite: both 4.3e3a fix1 VM test runs pass. This adds read-only display
admission and viewer wiring, not a new scan type, acquisition or reconstruction.

The completed task, not the template name, identifies a reference. A reference
is eligible only from the current exam's complete directory, with a successful
reconstruction and explicit grouped request. Read the existing immutable
snapshot, compare execution/MRD hashes, reports, image geometry, exact expected
ResultItem paths, NPY hashes, dtype and shape, and magnitude against the complex
image. No pickle, symlink files or DICOM conversion. This checks existing
provenance and consistency, not a cryptographic signature of mutable JSON
or a fresh physical sequence audit. Do not treat cached GUI references as
scan authorization. A future planner must re-read its exact source task.

The verified image rows are (phase, read), not scanner Y/X. Retain the actual
signed logical-to-scanner frame and acquisition position. MRpro's voxel centre
at index (j,i) uses coordinates (i-Nx//2)*dx, (j-Ny//2)*dy. Existing
ImagePlaneGeometry and GLImageItem instead use pixel edge coordinates;
voxel centres are (i+.5,j+.5). Therefore the displayed rectangle midpoint
is acquisition position plus R @ [((Nx-1)/2-Nx//2)*dx,
((Ny-1)/2-Ny//2)*dy, 0]. This is a half-pixel translation of the display
geometry for even axes, not a signal, image or sequence correction. No
flip, resampling, offset recalculation or change to MRD. Keep the nominal
scanner-centred reference FOV separate from this display rectangle.

The 3 ordinary inline viewers load all 3 arrays at once via the existing
PyQtGraph ImageView with explicit signed ImagePlaneGeometry and upward
image Y. The existing fourth-slot 3D viewer gets the same arrays and
geometry through set_localizer_images. No editable FOV or Shim ROI is
created for the acquired native reference. Legacy Shim graphics are hidden
by a display-only flag; Shim state, persistence and acquisition stay unchanged.
Automatic loading on completion and manual inline result loading share one
validated group path. A legacy editor that currently owns the views is not
interrupted: open the completed reference manually after editing. Loading
another inline scan, legacy planning scene, or new exam invalidates the
native display group. A bad new source leaves the prior display untouched;
a render error clears partial results. The reference cache is display-only.

## Verification

    QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_localizer_reference.py
    QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py -k real

The existing real queue test now reads the actual completed reference from the
same single Koma run. The new synthetic test fixture has fake MRD bytes only
for hash/provenance checks; the real queue test validates real MRD, source
and recon data. Qt test checks the actual 2D viewer and the existing 3D
matrix math without requiring an OpenGL context. Actual OpenGL rendering,
manual and auto viewer behavior should also be checked in the VM GUI. The
existing test prints a generated Localizer template path, usable optionally
for GUI demonstration before pytest temp files are cleaned. No user-provided
sequence or phantom needed for tests. Do not manually import or run hardware.

Next: common imported planning, reference binding by completed ScanTask ID,
independent sequence FOV and compiled RF/ADC/gradient transforms prior to
final snapshot/scheduling. No shim work, no legacy class deletion yet.
