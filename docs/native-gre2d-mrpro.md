# C3.3: Native GRE 2D offline MRpro reconstruction

## Scope

C3.3 reconstructs the already verified C3.2 Native GRE 2D MRD. It does not
run Julia/KomaMRI, modify the C1 bundle, C3.1 raw cache or C3.2 MRD, create a
scan task, enter the reconstruction queue, or authorize scanner hardware.

The command requires the matching C1 bundle, C3.1 raw acquisition and C3.2
MRD directory. It reuses `services.acq.native_mrd.load_cached_acquisition`
to re-verify the source execution, ADC tables, NPY/TSV equality, raw file
hashes, labels and physical trajectory before reconstructing.

## Run

From the console checkout:

```bash
uv run --locked python -m services.recon.native_gre2d \
  --bundle /opt/mri4all/data/native_offline/c3-gre2d-251ms/bundle \
  --raw-dir /opt/mri4all/data/native_offline/c3-gre2d-251ms/raw \
  --mrd-dir /opt/mri4all/data/native_offline/c3-gre2d-251ms/c32_native_mrd \
  --output-dir /opt/mri4all/data/native_offline/c3-gre2d-251ms/c33_native_gre2d_mrpro
```

The output directory must be new and outside all input directories. Publication
is staged and atomic. Output files are `image_complex.npy`,
`image_magnitude.npy`, `preview.png` and `reconstruction.json`.

## Admission and SEG/IMA semantics

- The only admitted profile is `native_gre2d_full_cartesian_mrd_v1`, with
  encoded matrix 256 x 128 x 1, reconstruction matrix 128 x 128 x 1, one
  receive channel and complete LIN coverage.
- The C3.2 report, its MRD SHA256, source acquisition report SHA256, bundle ID,
  execution SHA256, source-file hashes and exact `reference_labels.json` bytes
  must agree with the revalidated C1/C3.1 inputs.
- Every MRD acquisition is checked against the source signal, trajectory,
  dwell, LIN/SLC/SEG/IMA labels, encoding directions, position and channel
  metadata. The MRD trajectory is independently re-audited against the
  physical Cartesian grid. No sample is cropped, rounded, phase-corrected or
  reordered in the source MRD.
- `SEG` and `IMA` remain in the original MRD and label sidecar. They are not
  assumed to be two images. Only after verifying unique complete LIN coverage
  and the exact `SEG == 1 - IMA` relationship, the detached in-memory
  acquisitions passed to MRpro have `idx.segment` collapsed to zero. This
  creates one complete Cartesian grid for one reconstruction; the source MRD
  and its labels are never changed. The reconstruction report records the
  original SEG/IMA counts and this in-memory policy.
- The existing `_exact_mrpro_trajectory` and
  `_reconstruct_aligned_2d`/`_reconstruct_aligned_cartesian` implementation
  are reused. The NUFFT forward residual is diagnostic only; it is not an
  acceptance threshold for Bloch-simulated data.
- MRpro may emit an unknown-vendor timestamp-format warning for KomaMRI. The
  C3.2 writer sets every `acquisition_time_stamp` to zero, and C3.3 verifies
  that invariant; it does not interpret those timestamps as a measured clock.
  Sequence-relative ADC times remain in the original C3.1 cache.
- Output geometry is synthetic scanner-frame geometry, not patient geometry.
  Hardware remains `not_checked`, acquisition remains `not_authorized`, and
  no production queue admission is added.

## Validation

```bash
QT_QPA_PLATFORM=offscreen uv run --locked pytest -q \
  tests/test_native_mrd.py tests/test_acquisition_data.py \
  tests/test_koma_acquisition.py
```

The C3.3 tests use the existing analytic C3.2 cached-data fixture and real
ISMRMRD/MRpro operations, without a Julia process or scanner hardware. They
cover both mixed SEG/IMA readouts and a single nonzero SEG value, plus a
changed-label-sidecar rejection. The user's real C3.2 MRD remains a separate
acceptance run; analytic tests do not replace that run.
