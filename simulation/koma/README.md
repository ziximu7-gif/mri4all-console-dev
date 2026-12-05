# Imported Pulseq acquisition (CPU preview)

The scan task owns the exact signed `seq/execution.seq`. No regeneration,
file-format downgrade, label guessing or waveform mutation takes place during
acquisition. `services/acq/pulseq_backend.py` launches `acquire.jl` with Julia
1.13.4 and the repository's existing KomaMRI 0.15.0 project/manifest. It
compares Koma physical k-space, ADC times/events, LIN labels and RF centers
against the pinned official PyPulseq reader. `services/acq/mrd.py` exports
and reads back the acquisition with the official Python ISMRMRD package.

## Runtime

Use the existing Juliaup installation. The launcher is resolved from
`MRI4ALL_JULIA` (path to juliaup's `julia` executable), PATH, or
`~/.juliaup/bin/julia`. The service account needs read access to that Julia
installation and an already instantiated project. The worker does not install
Julia/packages. Check that the normal service user can run
`julia +1.13.4 --project=simulation/koma --startup-file=no -e 'using KomaMRI'`.

This increment is a single-plane, aligned, full Cartesian GRE preview: +X
readout, consistent signed Y grid, one receive channel, zero ADC frequency
offset. The model uses KomaMRI's native `brain_phantom3D(ss=[4,4,1],
start_end=[174,186])` at fixed scanner-space positions: 2 mm in-plane sampling,
13 native 0.5 mm z planes. Each source z cell is represented by two 0.25 mm
spaced isochromats at +/-0.125 mm about its center, with half the original
proton density weight each. This preserves the source-cell weight and enables
through-plane gradient spoiling. It replaces the old sparse z=0 plane; it is
not a full-head phantom and does not establish spin-sampling convergence.
In-plane spoiler/coherence sampling and out-of-FOV anatomy still need checking.
An ideal uniform receive coil, 1.5 T simulated field, CPU f64,
max gradient step 250 us and max RF step 1 us remain unchanged. The queued
preview defaults to paired stratified sampling and up to 8 available CPUs. These are
preview defaults, not T510 settings or a numerical convergence certificate.
Encoded matrix <= 256 x 256, one partition, sequence duration <= 60 s,
worker timeout 900 s. Three-dimensional acquisitions, oblique, multichannel
and hardware are deferred. The acquired signal is still a single-slice
projection, with the pointwise phase variation bound from sampled kz limited
to 0.01 rad for this preview. Native signal amplitude is not fitted to the
historical phantom; absolute sums from different spatial samplings need
physical quadrature weights for quantitative comparison.

## Task lifecycle

Insert to queue creates an immutable draft. Double-click the imported draft
and explicitly select Run Koma simulation after choosing threads and timeout.
This writes `koma_mrpro` and the validated `pulseq.koma_preview` request in
scan.json, then publishes a PREPARED marker. The service uses exactly these
options and rejects a missing request or insufficient CPU affinity; a legacy
unscheduled draft can be scheduled again. Completed legacy tasks remain readable. The acquisition service uses the same normal
queue and journal, but dispatches directly to the new backend before any
legacy sequence generation/shim execution. The normal simulation mode sends
verified acquisitions to the reconstruction queue, where the imported task
uses MRpro rather than legacy reconstruction. The explicit `koma_raw_only`
mode remains available for raw-data regression tests and historical tasks.
STOP requests cancel simulation;
never call hardware restart for imported tasks. Failed jobs use the existing
failure queue. Raw data is staged before publication; an interrupted or
rejected worker does not publish an acquisition.

## Outputs (rawdata/)

- acquisition.mrd: ISMRMRD HDF5 dataset. Encoded/recon matrix and FOV remain
  distinct. Three trajectory coordinates are logical XYZ in cycles/m times
  encoded FOV (m), in chronological ADC sample order. Complex64 samples are
  the native Bloch results (Koma already compensates ADC phase). No additional
  conjugation, phase correction, normalization or reordering. Read directions
  describe only the synthetic scanner frame, not patient geometry. The integer
  center_sample describes the nominal grid center; physical k-space is kept.
  Acquisition clock timestamps are zero (not measured).
- adc_samples.tsv: t_s, kx_cycles_m, ky_cycles_m, kz_cycles_m, real, imaginary.
- adc_events.tsv: block ID, samples, dwell_s, frequency_Hz, phase_rad, LIN.
- rf_centers.tsv: block ID, RF center time_s.
- phantom_spins.tsv: scanner x_m, y_m, z_m, density weight, T1_s, T2_s,
  T2star_s, off-resonance_rad_s. Actual initial spin distribution; the report
  includes its hash, physical bounds and grid spacing. No density normalization
  fitted to the image is applied.
- koma_info.txt, koma.log, acquisition.json: runtime/provenance, comparison
  errors, MRD hash and roundtrip verification. No hardware authorization.

## Reconstruction outputs (other/mrpro/)

The imported reconstruction service verifies the MRD and execution identity,
uses MRpro's explicit 2D NUFFT adjoint on stored physical trajectories scaled
in encoded grid units, and writes `image_complex.npy`, `image_magnitude.npy`,
`preview.png` and `reconstruction.json`. The magnitude array is a normal image
result in the existing Viewer. The forward residual is diagnostic only, not a
Bloch-model accuracy guarantee. No legacy ADC phase correction, conjugation,
integer snapping or patient geometry is applied. Historical raw-only data
from the z=0 phantom are still supported. A finite-thickness phantom requires
a verified bound on sampled through-plane phase variation. DICOM and T510
remain deferred.

For an already acquired raw-only task, the same backend is available read-only:

```sh
uv run --locked python -m services.recon.pulseq_reconstruction \
    /path/to/acquired/task --output-dir /path/to/new/output
```

This does not change scan.json or move a task.


## CPU runtime calibration

The full 3D slab has many more spins than the original plane. Before increasing
resource limits, `benchmark.jl` runs only the first four complete repetitions
of the verified execution, using the same model from `preview_model.jl` as
`acquire.jl`. It reports a rough full-scan wall-clock estimate; it does not
publish ADC data, an MRD, or a completed scan task. The estimate excludes
startup, full-sequence setup and data IO. The Python `acquire` API accepts
explicit `threads` and `timeout_s` keyword arguments (defaults 2 and 900).
Queued tasks instead use the persisted CPU preview request (default threads
`min(8, available CPUs)`, timeout 900 s, sampling `stratified`). The launch
dialog allows changing threads and timeout. The acquisition report records
the actual `runtime_request`. Direct low-level API calls retain their original
defaults for diagnostic reproducibility.
On worker failure, a unique `koma-failed-*` directory beside rawdata retains
`koma.log`; rawdata remains empty. No hardware fallback or physics change.

### Stratified sampling (default for queued previews)

The controlled A/B comparison of the reference GRE produced visibly reduced
vertical stripes with the stratified model. It is now the queued preview
default, not a general image-quality or spin-convergence guarantee. For a
controlled A/B comparison, `acquire(..., sampling='stratified',
threads=8, timeout_s=900)` retains the same native tissue cells, same number of
isochromats, and same density weights, but uses paired antithetic jitter inside
their original subcells. Julia's `Random.Xoshiro(20261204)` is pinned by the
existing Julia version. The report records the actual coordinates, model name,
seed, nominal stratum dimensions, and bounds; it does not claim uniform spin
spacing. The original Pulseq snapshot and MRpro operator are unchanged.
The lattice mode is retained explicitly for diagnostics, not used by default
in the GUI. No guarantee of artifact-free/converged imaging is claimed.

For the specific 64-line RF-spoiled reference GRE, `check_phase.jl execution.seq
expected_sha256` checks single-spin isolated-repetition phase invariance at the
scanner origin before the more expensive stratified sampling comparison. It is
not a general sequence validation or a test of continuous RF spoiling.

## Multi-plane migration gate

The catalogue can now validate a physical nonaligned single-plane Cartesian
encoding frame offline. `check_profile` rejects the oriented grid profile
before scheduling or launching a Koma worker. The current phantom is still a
central axial slab; the frame derived from ADC coordinates does not establish
slice selection or position. Do not rotate or rescale this slab to emulate a
new scan plane. A shared scanner-space anatomical volume and independently
verified RF slice-selection geometry are prerequisites for orthogonal and
oblique Localizer acquisitions. Existing aligned tasks remain unchanged.


## Phase 4.1 acquisition data boundary

`sequence_backend.adc_events.load_adc_events` extracts the chronological ADC
plan from the exact signed execution using official PyPulseq. The Koma worker
still independently checks times, physical trajectories, RF centres and ADC
phase/LIN. Its Python adapter converts unchanged native complex samples to
`common.acquisition_data.AcquisitionData` and checks event IDs, labels and times
against the plan. No additional phase correction is performed. The existing
TSV diagnostics are preserved; the MRD report now records ADC block IDs,
phase convention and trajectory source. The MRD writer obtains its system
information and channel count from that data object, and an independent offline
8-channel writer test checks sample/channel ordering. MRpro's aligned 2D
numerical kernel is source-neutral; the Koma-specific report/header admission
and existing physical bounds are still enforced before calling it. Historical
v1 Koma MRD reports without the new provenance fields remain readable.

This increment does NOT authorize hardware, nonaligned/3D acquisitions, or
multi-channel reconstruction. Existing GUI and Julia worker remain unchanged.
