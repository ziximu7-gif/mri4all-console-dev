# Phase 4.3e4b3c — real planned Pulseq lifecycle

Prerequisites: Phase 4.3e4b3a and b3b passed on the VM. This is a test-only
patch. No compiler, GUI, queue authorization, service, dependency or hardware
changes. Existing MRI tests remain available.

## Run on the VM

From the console repository root:

```bash
uv run --locked pytest -vs -x --tb=short tests/test_pulseq_planned_e2e_checks.py
```

Expected after b3c_fix2: 65 passed. These checks use NumPy and synthetic arrays only. They
exercise the direct-adjoint oracle, complex phase preservation, worker/MRD
sample comparison, sample-table parser and task-specific queue-call binding.
The fix1 regressions also exercise the five-root queue layout and both directory
promotions, including preservation of task bytes and rejection of unsafe paths.

```bash
QT_QPA_PLATFORM=offscreen MRI4ALL_REAL_PLANNED_QUEUE=1 uv run --locked \
  pytest -vs -x --tb=short tests/test_localizer_queue.py::test_real_planned_queue
```

Expected: 1 passed (NOT skipped). This single test runs the existing real
Localizer queue test, then two independent real planned GRE tasks, with three
actual Julia/Koma workers in total. The existing Localizer test's worker-count
and MRI assertions remain intact. No additional researcher template or phantom
is needed. No separate acquisition/reconstruction service process is launched.
The real test is intentionally opt-in. The original Localizer test retains its
existing marker and behavior. If the required bootstrap skips, the new test
fails instead of reporting a false success.

Optional previous regressions:

```bash
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short \
  tests/test_planned_task.py tests/test_planned_snapshot.py \
  tests/test_pulseq_planning_ui.py tests/test_pulseq_planning_drag.py \
  tests/test_pulseq_pose_drag.py
```

## Design and test scope

* Reuse the actual test_real_localizer_queue function and its fixture signature.
  The installer inspects the installed Python source, locates exactly one real
  acquisition and reconstruction entry call and instruments just those calls.
  With no probe the calls are forwarded unchanged. The new test invokes the
  existing function under its own monkeypatch context, records its actual call
  signatures and temporary roots, and undoes its instrumentation before the
  imaging tasks. Rebind the temporary DATA_* roots only, including isolated
  failure/archive directories. Replaying a task call rebinds its folder/ID and
  fresh model, not an old Localizer ScanTask. Unexpected source or invocation
  shape fails closed; no production API compatibility shim is installed.
* Fix1: distinguish waiting queues (`DATA_QUEUE_ACQ`, `DATA_QUEUE_RECON`)
  from the active service roots (`DATA_ACQ`, `DATA_RECON`). The VM bootstrap
  moves the task before each service call. Validate all five isolated roots
  and the exact recorded service entry paths. For the two imaging tasks, model
  dispatcher promotion using a guarded same-filesystem directory rename inside
  pytest temporary storage, without changing any task/marker/snapshot bytes.
  The actual service functions still perform acquisition, reconstruction and
  the downstream moves. This is a service lifecycle test, not a running
  dispatcher/daemon integration test. Observe the worker in the active folder.
  Print the captured entry roots and check that all four transient roots are
  empty after each successful task.
* Fix2: the real VM acquisition invocation includes a function-valued `notify`
  argument. For each new replay, replace only that explicit notification
  parameter with a fresh test-local recorder; preserve `None` if explicitly
  supplied, and never invoke the old Localizer closure. All other unknown
  callable arguments (including cancellation predicates) remain rejected.
  The existing Localizer service calls still receive their original arguments.
  Check captured argument types and paths before running each bootstrap service
  so incompatible replay contracts fail earlier. This tests MRI data and task
  lifecycle, not production notification delivery. Nine additional regressions
  exercise callback binding, isolation, optional absence, preflight and rejection.
* Generate the exact existing write_spoiled_template axial fixture, import it
  into a temporary SequenceLibrary, select nondefault TE/TR, and create two
  ordinary imported drafts. Their Localizer reference is the actual completed
  one, bound by exam and scan identity, not a synthetic report or display cache.
* Use the actual b3b plane_gesture and PlanningSession, first cancel a gesture
  then repeat and commit. Choose the previous real compiler test's center
  (5.3,-4,6 mm in logical coordinates) and representable 3-4-5 rotation around
  the source read axis. Translation follows the three actual image planes.
  Keep original FOV, RF spectral display width and original archive. Apply
  does not create PREPARED or schedule; reopening restores the committed plan.
* Schedule with the committed exact Koma options and exercise the real
  acquisition and reconstruction entry points in isolated pytest directories.
  Observe run_koma without changing its arguments, worker output or result.
  Verify the worker received the active execution.seq and exact hash, exactly
  one worker call per planned task, actual raw ADC sample count, same-task
  lifecycle, one MRD, unchanged receipt and all active/archived sequence bytes,
  reconstructed result, unchanged MRD bytes during reconstruction, and
  unchanged Localizer, library and original source snapshot.
* Check actual ISMRMRD encoded/recon matrices and FOV, all positions in mm,
  signed read/phase/slice directions, full LIN coverage, and actual trajectory
  against independent Koma scanner k transformed into the prescribed logical
  frame (tolerance 2e-4 dimensionless encoded-FOV grid units, not a compiler
  tolerance change). Complex MRD signals must equal the actual worker values
  after complex64 serialization, without phase or amplitude compensation.
* Compare actual saved complex MRpro image with independent positive-exponent
  DFT using the actual MRD k and signal, on the physical centered recon grid.
  Unit-L2 complex NRMSE must be < 2e-4. Only positive real normalization is
  removed; no complex phase fitting, conjugation, image-axis change, shift,
  rotation or resampling. This is a shape/phase comparison, not absolute image
  amplitude calibration. The existing worker and compiler numerical admission
  checks remain active and unchanged.

No claim of a hardware test or a universal oblique compiler. This real test
uses the b3b physical gesture calculation rather than driving a visible Qt
window; actual Qt event regression tests remain in the preceding phase.
Manually exercise the actual GUI with a completed Localizer as well if not
already done. KomaMRI runs only on the VM with the existing locked dependencies.
If a real test fails, retain the first full failure and worker diagnostics. Do
not relax physics/identity/phase assertions to make it pass. After all checks
pass, proceed to Phase 4.3e4c1 (verified in-plane FOV scaling).
