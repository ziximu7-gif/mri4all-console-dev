# Explicit compiled-oblique CPU preview (Phase 4.3d2)

Import an oblique template derived by Phase 4.3d1 and save a protocol with
TE/TR. Materialization and exact execution re-audit remain mandatory. The
run dialog now offers a read-only `oblique_water` request for such a file.
Its centre and signed frame are taken from the verified execution, not
entered a second time. No scanner dispatch. The persisted offline audit
status is intentionally not renamed and never authorizes hardware.

The queue saves `ObliqueWaterPreviewOptions` (threads and timeout, no new
plane or offset parameters). At acquisition the existing validated execution
and its fitted ADC grid are compared to the compiled frame/centre, with the
existing RF and ADC audits repeated. The same 6783-spin fixed scanner-space
water phantom and Koma receiver are used; no phase/rotation after receiver.
MRD stores float32 direction/position and actual logical trajectory computed
from the verified declared frame in float64. Roundtrip checks compare against
exact float32 representations, not an arbitrary loose angular tolerance.
MRpro uses the existing 2D numerical operator with explicit actual trajectory.
Report, queue request, immutable snapshot and MRD all have to agree.

Legacy central-slab and signed orthogonal modes retain their previous gates.
The original 4.3d1 tests rejecting legacy paths remain valid. This phase
admits only the existing exact-trapezoid, single-plane, small-tip selective
GRE profile, not arbitrary gradient shapes, FOV resizing, 3D imaging, patient
coordinates or T510. No extra offset calculation or phase correction at
reconstruction. No dependency changes.

    QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs tests/test_oblique_queue.py
    QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_oblique_queue.py -k real

The independent analytic reference uses a complex asymmetric target and
actual nominal trajectory. Real queued cases pair actual Bloch acquisitions
with and without in-plane offset at identical orientation and slice position.
Check frame, positions, every sample, queue transitions, exact raw file
identity, independent Fourier adjoint and no additional phase correction.
