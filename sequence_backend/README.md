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

## Application template library

The existing `Protocol Browser` is the application's Soft Delay template
manager. Its default directory is `/opt/mri4all/data/sequence_library`, outside
scan queues and archives. `sequence_backend.library.SequenceLibrary` is the
same API used by the GUI and CLI. Entries use their source SHA256 as a stable
ID and store the original `sequence.seq` and a derived `protocol.json`.
Import uses the pinned libraries to describe and materialize the default
parameters, then checks static metadata, physical grid, REV (logical read +X),
and agreement of measured, requested and declared TE/TR within 1 microsecond.
No external reference matrix or FOV can be supplied to bypass the gate.
The math bounds shown in the browser are not device limits; endpoint/raster
validation and all these checks must be repeated for each edited execution.

The first release is for trusted local files and one GUI writer; it does not
handle patient geometry or authorize acquisition. Removing a template removes
only the library copy. Future scan tasks must snapshot the selected template
and execution file before queuing so library edits/removal cannot alter scans.

CLI equivalents (use `--library` before the command):

```sh
uv run --locked python -m sequence_backend.library --library /opt/mri4all/data/sequence_library import template.seq
uv run --locked python -m sequence_backend.library --library /opt/mri4all/data/sequence_library list
```

The existing fixed-file `register` CLI is a diagnostic/research tool, not the
application's catalogue. It is not exposed by the Protocol Browser.
