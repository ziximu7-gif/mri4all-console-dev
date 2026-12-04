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

### Parameter editor and saved protocols

Select a template and open **Edit parameters...** to create a named protocol.
The editor builds its fields from the template's Soft Delay parameter schema,
shows milliseconds, and sends seconds to the backend. Matrix/FOV are read-only.
Validate generates an ephemeral execution and displays measured TE/TR and
actual total duration. Save independently repeats the same validation before
publishing a preset. Select a saved child entry to edit it; select the parent
template to create another protocol. Names are unique within each template.

Presets are JSON records in `<template SHA256>/presets/<protocol ID>.json`.
They refer to the unchanged template and store the requested values and the
last validation report, not another waveform. A template with saved protocols
cannot be removed until those protocols are removed. A failed edit leaves the
previous record intact. The catalogue still assumes one local writer.

`SequenceLibrary.prepare_execution(template_id, overrides, output)` creates a
new output directory containing `execution_candidate.seq`,
`materialization.json` and `validation.json` only after all existing admission
checks pass. `preview` calls this method in a temporary directory. This is the
scan preparation entry point; no hardware execution is authorized by it.
Stored validation is informational; always regenerate and validate when
preparing an execution. The initial TE/TR GRE profile and all existing timing,
trajectory and hardware limitations remain unchanged.

CLI equivalents (SI seconds):

```sh
uv run --locked python -m sequence_backend.library --library /opt/mri4all/data/sequence_library preview TEMPLATE_ID --set TE=0.006 --set TR=0.03
uv run --locked python -m sequence_backend.library --library /opt/mri4all/data/sequence_library save-protocol TEMPLATE_ID --name 'GRE TE6 TR30' --set TE=0.006 --set TR=0.03
```


### Scan drafts

During an exam the Protocol Browser can insert a saved preset into the scan
queue. The worker regenerates and validates the execution before the UI creates
an actual ScanTask. The task owns `seq/template.seq`, `seq/execution.seq`,
`seq/protocol.json`, `seq/materialization.json` and `seq/validation.json`.
The original template and execution hashes, parameter values and preset ID are
linked to the task. Drafts are independent of later library changes. Queue
inspection is read-only for imported tasks; duplicate or remove drafts as
needed. Insert creates no PREPARED marker. Double-clicking an imported draft
and choosing Run Koma simulation explicitly schedules `koma_mrpro`.
Imported tasks bypass the legacy acquisition interpreter and hardware path.
See `simulation/koma/README.md` for the CPU preview limits and MRD contract.
