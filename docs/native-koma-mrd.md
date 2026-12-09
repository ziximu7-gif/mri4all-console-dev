# C3.2: cached Native GRE 2D ADC to ISMRMRD

This is an offline conversion, not a simulator, reconstruction or scan
admission path. It works with the original C3.1 raw acquisition report and
both versions of the optional worker diagnostics. No changes to the task
scheduler or Native GUI are required. No Julia process is launched.

## Run with the existing C1 and C3.1 directories

From the console checkout, after applying the C3.2 patch:

```bash
uv run --locked python -m services.acq.native_mrd \
  --bundle "$HOME/MRI_Share/c1_native_bundle/gre2d-251ms" \
  --raw-dir "$HOME/MRI_Share/c31_native_koma" \
  --output-dir "$HOME/MRI_Share/c32_native_mrd"
```

The final output directory must be new; choose a different explicit name if
it already exists. The source bundle and raw acquisition are never edited.
The converter stages files on the same filesystem and publishes only after
all checks and MRD read-back pass. Output: `acquisition.mrd`,
`reference_labels.json`, and `mrd_report.json`. A failure publishes nothing.

## Admission and encoding

- This profile is restricted to the C3.1 verified GRE 2D single-file profile:
  PyPulseqPP 0.0.58, default non-TR parameters, 250--251 ms TR, 128 x 128 x 1
  reconstruction matrix, 2x readout oversampling, complete Cartesian sampling.
- Re-read the exact archived Pulseq 1.5.1 execution with the existing C3.1
  independent interpreter; match bundle ID, execution SHA256, cached report,
  file hashes, ADC/RF event tables, actual coordinates, sampling times and
  all saved reference labels. Require the NPY arrays to equal the TSV data.
- Use the actual archived FOV, Matrix, slice position/thickness, TE/TR and
  center definitions, checked against the verified protocol. In v0.0.58
  `LineReadout2D`, `delta_kx = 1/(oversampling * fov_x)` and the full acquired
  count is `round(oversampling * n_x)`. With the verified default profile,
  `encodedSpace` is 256 x 128 x 1 with FOV 440 x 220 x 5 mm and `reconSpace`
  is 128 x 128 x 1 with FOV 220 x 220 x 5 mm. Independently audit every
  sample against the existing Cartesian grid tolerance. If the physical
  grid fails, reject it; do not make a synthetic grid or change tolerance.
- Keep chronological ADC order. Infer the signed phase axis from LIN and
  physical k-space using the existing grid audit; the frame is synthetic
  scanner geometry, not patient coordinates. No sample reordering, cropping,
  phase correction or coordinate snapping. Standard MRD conversion to
  complex64 and float32 is recorded, including the maximum errors.
- In this specific generator, the acquisition labels set IMA for calibration
  lines and SEG for non-calibration lines. Preserve both, rather than
  guessing ISMRMRD calibration flags or dropping the calibration readouts.
  LIN maps to `idx.kspace_encode_step_1`, SLC to `idx.slice`, SEG to
  `idx.segment`, IMA to explicitly documented `user_int[0]`; preserve all
  original label arrays in the hashed `reference_labels.json` sidecar.
  Only LIN/SLC were independently checked against the Koma label table;
  the others are checked against the archived PyPulseqPP execution.
  Do not assume the MRD contains two separate complete images: the segments
  together cover one full grid. C3.3 must handle that explicitly.

The shared `AcquisitionData` validator and MRD writer retain their old
External/volume behaviour. An explicit Native GRE 2D context enables the
narrow SEG/IMA handling and checks the written fields on read-back.
The new context is not a legacy snapshot and does not grant acquisition,
reconstruction, hardware or safety admission. Integrity hashes are not
cryptographic authentication of the data producer.

## Validation

```bash
uv run --locked pytest -q tests/test_native_mrd.py tests/test_acquisition_data.py tests/test_koma_acquisition.py
```

The new tests use an analytic cached-data fixture (no Bloch simulation),
including real ISMRMRD writing/reading in the locked environment. The command
above converts the previously measured real cache separately. Do not rerun
KomaMRI to test this stage. Reconstruction and MRpro compatibility are
separate C3.3 work; no image is produced by C3.2.
