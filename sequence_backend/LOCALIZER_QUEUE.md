# Phase 4.3e3a: Localizer through the existing Sequence Library and ScanTask

Requires the actual VM tests from 4.3e1 (including fix2) and 4.3e2 to pass.
The existing explicit `MRI4ALLLocalizerProfile three_plane_cartesian_v1`
selects the validated grouped profile. A filename or Name alone never grants
Localizer capability. This is a role derived from the verified profile, not a
new SequenceBase class. The same template, protocol editor and five-file
snapshot are used. A Localizer grid summary describes three checked grids;
it must not be interpreted as a single encoding frame. The complete grouped
physical audit is retained in validation.json. TE/TR Soft Delay are editable
within the existing audited range. Fixed-file/no-Soft-Delay, noncentred,
interleaved, heterogeneous geometry and arbitrary-gradient profiles remain
out of scope. The static single-plane metadata gate is unchanged; marked
Localizers go through their own full physical audit instead.

One imported_pulseq ScanTask and one explicit `localizer_water` CPU request,
with threads/timeout but no plane/position override. Schedule re-audits the
actual signed execution before PREPARED. The acquisition service re-audits
again, uses the verified continuous 4.3e2 worker, writes one grouped MRD,
checks the queued request and immutable snapshot, then atomically renames a
complete rawdata directory into the task. No additional permanent execution
copy. Failure/cancellation cannot publish partial raw data. Reconstruction
binds the queued request and raw provenance to the exact snapshot and reuses
the existing grouped reconstruction. Exactly three image ResultItems (Axial,
Coronal, Sagittal) with intended viewer indices 1/2/3 are published via the
normal completion lifecycle. Geometry is in reconstruction.json; the viewer's
physical planning-reference integration is the next stage. No patient geometry,
hardware authorization, automatic planning or Shim Box changes in this patch.

## VM verification (the tests generate the required sequence and phantom)

    QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py
    QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs -x --tb=short tests/test_localizer_queue.py -k real
    uv run --locked pytest -vs -x --tb=short tests/test_localizer_profile.py tests/test_localizer_acquisition.py tests/test_sequence_library.py

The real test uses the same scanner-space phantom and makes exactly one
Julia worker call. It checks queue state transitions, a single MRD, the
three ResultItems and complex images against independent direct Fourier
adjoints, immutable snapshot bytes and the absence of a redundant execution
file. Test output prints the generated test template path, which may be
used for an optional GUI demonstration while that pytest temporary directory
exists. No extra user-supplied sequence or phantom is required for testing.
