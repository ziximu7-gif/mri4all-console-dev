# Sequence metadata contract (initial profile v1)

All registered sequences are offline-only. No hardware authorization is implemented.
`inspect` checks format/timing and reports metadata. `check-recon` additionally
requires the initial metadata profile. `register` defaults to requiring that
profile; `register --research-only` explicitly permits missing reconstruction
metadata, but still requires the existing parser and timing checks.

## `cartesian_full_single_echo_v1`

This intentionally narrow static profile supports one slab or slice, one echo,
one average, one repetition, fully sampled Cartesian readout/phase/partition.
All dimensions are logical read, phase, partition (not scanner XYZ). Units:
metres, seconds, dimensionless sample counts and zero-based indices.

Required declarations:

- `ReconMatrix` (alias `Matrix`), three positive integers;
- `FOV` (alias `ReconFOV`), three positive lengths, interpreted as claimed recon FOV;
- `TrajectoryType cartesian`;
- `ReadoutOversamplingFactor` >= 1 or `EncodedMatrix` (explicit 3D dimensions);
- single positive `TE` and `TR`, in seconds.

`EncodedMatrix` and `EncodedFOV` may be derived by the declared full-readout
oversampling relationship (read axis only), and are cross-checked if present.
Optional center indices `kSpaceCenterSample`, `kSpaceCenterLine`,
`kSpaceCenterPartition` must agree with the centered full-grid convention
(`N // 2`). This is a declared design target, not a measured center.
Conflicting aliases and duplicate definitions are rejected. No implicit default
oversampling, sequence type, or missing spatial geometry is guessed.
The validator uses official `Sequence.evaluate_labels(evolution='adc')` and
requires `LIN`/`PAR` initialization for non-singleton encoded dimensions before
or at the first readout, plus complete unique in-range coverage. It checks all
ADC sample counts and uniform dwell. Nonzero advanced ADC labels (including
NOISE, REF, NAV, ECO, AVG, REP, SLC and ONCE) are not supported here; IMA and REV
may be binary, but REV polarity is not yet verified.

The declarations and label checks do NOT prove physical trajectories, echo
timing, RF/ADC phases, scanner/patient geometry, reconstruction quality, or
hardware safety. Those are independent gates. `passed_static_profile` is
only a reconstruction candidate; it is not permission to simulate or scan.
Other sequence families require explicit future profiles. Do not assign these
fields to a downloaded file merely to make it pass.

The original `.seq` bytes are immutable in the registry. Manifest schema v2
stores normalized fields, provenance, check results, and registration mode.
Existing v1 entries or entries registered in a different mode are never
silently promoted or overwritten. Use a new library during migration.
