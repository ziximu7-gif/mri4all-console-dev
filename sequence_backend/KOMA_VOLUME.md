# Phase 4.4c1: offline native 3D GRE CPU preview

This extends the existing Koma worker and the 4.4b native-volume context,
MRD writer, and MRpro numerical core. No new production module, queue or
Library admission, task/GUI changes, hardware execution, or dependency changes.

## Profile

- Exact fixed Pulseq 1.5.0 execution with the explicit single-volume profile,
  native signed orthogonal axes, equal encoded and recon spaces, one slab,
  all LIN/PAR pairs and SLC=0, one excitation/readout, no refocusing.
- Centred small-tip selective RF (0 < nominal flip <= 0.12 rad), constant
  selection gradient during the RF support, consistent RF envelope/gradient,
  spectral half-power width no greater than encoded partition extent. No
  RF/ADC carrier offset, ppm modulation, arbitrary gradient, or second slab.
- CPU-only diagnostic limits: each encoded axis <= 64, total samples <= 65536,
  execution duration <= 60 s, explicit resource budget bounded by the existing
  preview CPU affinity and timeout limits. Fixed 6783-spin water phantom;
  encoded FOV must cover its scanner-space extent. This is not a guarantee of
  no aliasing or a measured slab profile. These are not scanner safety limits.
- One simulated receive channel. The independent 4.4b analytic eight-channel
  tests remain applicable; no multi-coil Koma or hardware claim.

## Existing interfaces reused

`services.acq.pulseq_backend.acquire_volume(execution, raw_directory, *,
threads=2, timeout_s=900, stop_path=None)` uses an existing empty raw
folder, one pinned worker call and atomic publication. Julia's existing
signature and SHA256 checks remain active. `volume_water` selects the exact
same shared phantom, not a resampled/rotated phantom. Existing TSV files are
unchanged; only this mode adds `adc_partitions.tsv`. Compare all ADC and RF
sample times, duration, k coordinates, LIN/PAR/SLC, receiver settings and
phantom values. No 2D normal-moment bound is applied to intentional PAR
encoding. The old 2D entry points retain all their guards.

`services.recon.pulseq_reconstruction.reconstruct_volume_mrd(path, execution,
report['mrd'], koma_report=report)` checks the full raw bundle against exact
bytes and re-audits the physical sequence and worker output, then compares
MRD complex64 data and float32 trajectories before the existing MRpro 3D
adjoint. Output is complex `[channel, partition, phase, read]`; no phase fit,
conjugation, resampling, or coil combination. Without the explicit Koma
bundle, only the previous analytic-fixture path is accepted. File hashes
are provenance checks, not protection against a malicious local user.

## Acceptance

```sh
uv run --locked pytest -vs -x --tb=short tests/test_koma_volume.py -k 'not test_real'
uv run --locked pytest -vs -x --tb=short tests/test_koma_volume.py -k test_real_volume_slab_audit
MRI4ALL_REAL_KOMA_VOLUME=1 uv run --locked pytest -vs -x --tb=short tests/test_koma_volume.py -k test_real_koma_volume
uv run --locked pytest -vs -x --tb=short tests/test_cartesian_volume.py tests/test_cartesian_volume_real.py tests/test_volume_mrd.py tests/test_volume_mrd_real.py tests/test_slice_geometry.py tests/test_koma_acquisition.py tests/test_acquisition_data.py tests/test_localizer_acquisition.py -k 'not test_real_localizer_one_execution'
```

49 independent tests, two actual RF/slab audits, two opt-in real Koma/MRD/MRpro
runs. Real tests generate signed volume sequences (8x5x4 linear, 7x4x3
centric), run one worker each, verify raw signal/trajectory serialization and
compare to an independent direct Fourier adjoint with complex NRMSE < 2e-4
using only one positive real normalization. The real tests save complex and
magnitude NPY arrays and a reconstruction JSON in pytest's temporary folder.
No global task/queue folders or actual scanner data are touched. This proves
consistency of the simulated samples and reconstruction, not absolute signal
calibration or an independent Bloch validation of slab selectivity.

Local validation uses a source-only baseline and import-only metadata stub;
real PyPulseq/ISMRMRD/MRpro and Julia/Koma dependencies must be verified in the
pinned VM environment. Library/queue/UI integration is the next stage.


See `docs/native-gre3d-volume.md` for the official PyPulseqPP GRE 3D profile.
