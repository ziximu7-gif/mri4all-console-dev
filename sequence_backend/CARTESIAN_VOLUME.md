# Phase 4.4a: full 3D Cartesian grid (offline)

## Scope

The existing 2D and three-plane Localizer admission paths are unchanged. This
patch extends `sequence_backend/trajectory.py` with a full-volume grid checker
and a small adapter to the existing native Pulseq reader. It is not a second
acquisition implementation and does not authorize library import, scheduling,
KomaMRI or hardware. In particular a grid pass does not imply a verified slab
RF profile, receiver convention, physical TE/TR or a complete GRE admission.

The initial explicit application marker is `MRI4ALLVolumeProfile
single_volume_cartesian_v1`. The file adapter expects one native, centred,
full Cartesian volume, equal encoded and reconstruction matrix/FOV, positive
uniform dwell, one excitation per readout, no refocusing, zero RF/ADC carrier,
and no nonzero extra ADC labels. Oblique, oversampling, partial Fourier,
acceleration, multiple slabs/echoes/averages, and active auxiliary flags are not
enabled in this initial file adapter. The pure grid primitive checks encoding
space only. The physical slab RF spectral width is NOT the third encoded FOV.

## Grid and units

- Chronological `counts`: one positive integral sample count `Nx` per readout.
- `LIN` in `0..Ny-1`, `PAR` in `0..Nz-1`, exactly one of each pair. A repeated
  LIN at different PAR is valid; SLC is not PAR.
- `k_scanner`: actual interpreter samples `[readout*sample, xyz]`, cycles/m.
- `sample_times_s`: actual chronological ADC times, strictly increasing.
- `R`: inferred proper signed native frame, columns read, phase, partition.
- Expected dimensionless samples: `(i-Nx//2, LIN-Ny//2, PAR-Nz//2)`.
- Check `(k_scanner @ R) * encoded_fov_m` against the expected values, with
  `VOLUME_GRID_ATOL=2e-4` for this new offline grid check and a 1 ns dwell
  comparison. No changes to previous tolerances. No snapping, regridding,
  signal phase changes or modifications to the chronological input arrays.
- `readout_order` is the index mapping from canonical `[PAR, LIN]` order to
  chronological readout indices. It is not a remapping of the physical labels.

`audit_cartesian_volume_file(path)` uses the existing `_read_sequence` native
reader, `evaluate_labels(evolution='adc')`, `calculate_kspace()` and actual
ADC block counts/dwell. It also checks native timing, simple excitation/ADC
chronology and exact input SHA256 before/after. It does NOT replace the strict
signed-template / dual-interpreter / materialization admission already used by
the library, nor does it enable fixed-file templates. The test-generated signed
fixed execution fixture is used only to isolate the new grid validation.

## Run on the locked VM

```bash
uv run --locked pytest -vs -x --tb=short tests/test_cartesian_volume.py
uv run --locked pytest -vs -x --tb=short tests/test_cartesian_volume_real.py
uv run --locked pytest -vs -x --tb=short tests/test_size_planning.py tests/test_size_snapshot.py
```

Expected: 97 independent tests, 5 real PyPulseq file tests, and 169 prior
planning/snapshot tests. The 97 independent tests include 13 explicitly
mocked file-reader boundary tests. The eight-channel tests use synthetic
complex point signals and a test-only FFT oracle, not MRD or MRpro.

## Next: extend the existing execution path

1. Reuse ADCEventTable and existing generic acquisition/writer contracts;
   extend full-volume label checks and Koma PAR observations.
2. Reuse the MRD writer and MRpro aligned reconstruction core; validate
   `kspace_encode_step_2`, actual three-component trajectory, exact complex64
   multi-channel samples, and the 3D direct Fourier oracle. No new writer or
   recon pipeline when the existing implementation can be extended.
3. Add complete selective 3D GRE physical/timing admission, slab versus
   encoded third FOV distinction, library/queue integration and real Koma
   execution. Only then enable volume planning and GUI results.

The next source bundle option in the patch is optional. It collects only
explicit code files and relevant test .py files for accurate offline review,
not .git, data directories, scan outputs, credentials or lockfiles. It never
updates the remote repository.

Reference: ISMRMRD raw acquisition encoding counters and trajectory layout,
https://ismrmrd.readthedocs.io/en/latest/mrd_raw_data.html
