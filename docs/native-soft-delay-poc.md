# GRE 2D Native Soft Delay POC

This is the first end-to-end Native Soft Delay experiment. It deliberately
covers only `gre2D_sequence`, its default parameter set, and the local TR
neighbourhood confirmed by the completed R4 probe report.

Phase B3.1: the compiler now lives in `sequence_backend/native_soft_delay.py`
and is shared with the formal adapter. See [Native Soft Delay compiler](native-soft-delay.md)
for the report-independent API. The POC commands and reports below remain
available for report-driven regression.

The POC reuses the installed PyPulseqPP generator, the R4 report, and the
existing registry parser. Its GRE 2D timing check explicitly pairs acquired
readouts with their preceding excitation pulses, allowing non-acquiring dummy
excitations before the first ADC readout. Baseline, Soft Delay template, target
generator reference, and fixed execution are compared after the same Pulseq
text write/read round-trip; this avoids mistaking writer quantization for an
event change. It does not create a second sequence library or change
`SequenceLibrary`.

## What it verifies

1. Reads the completed R4 JSON report (plain JSON or gzip).
2. Verifies that all mapped GRE 2D TR blocks share one factor and offset.
3. Injects one `DELAYS` Soft Delay (`hint=TR`, `numID=0`) into the mapped
   label-compatible pure-delay blocks while preserving their Label events.
4. Writes and reloads a Pulseq 1.5.1 template containing both `DELAYS` and the
   existing Label extensions.
5. Applies a target TR inside the two-step R4-tested neighbourhood.
6. Materializes the selected blocks back to ordinary fixed delays and writes
   an execution file without a `DELAYS` extension.
7. Compares the fixed execution against a fresh PyPulseqPP generation at the
   same target TR: block topology, physical event libraries, block durations,
   ADC label evolution, measured TE/TR, k-space, and ADC times.

The default target is the upper value already probed by R4 (`0.251 s` for the
current report). Targets outside the R4 probe interval are rejected. This is
intentional: the R4 result is a local-neighbourhood observation, not a global
TR range. In particular, generator-side Auto parameters such as `n_dummy`
can change sequence topology outside that neighbourhood.

## Run

```sh
uv run --locked python -m sequence_backend.native_soft_delay_poc \
  --probe-report ~/MRI_Share/soft-delay-probe.json.gz \
  --output-dir /tmp/pypulseqpp-gre2d-soft-delay-poc
```

Optionally choose another target within the report's tested interval:

```sh
uv run --locked python -m sequence_backend.native_soft_delay_poc \
  --probe-report ~/MRI_Share/soft-delay-probe.json.gz \
  --target-tr 0.2508 \
  --output-dir /tmp/pypulseqpp-gre2d-soft-delay-poc-2508
```

The output directory must not already exist. On success it contains:

- `gre2d_soft_delay_template.seq`: editable Pulseq 1.5.1 template with
  `DELAYS` and Label extensions.
- `gre2d_execution.seq`: fixed Pulseq 1.5.1 execution file with no unresolved
  `DELAYS` extension.
- `poc_report.json` and `poc_report.md`: checks, timings, file hashes and sizes.

All files are offline candidates. Simulation, reconstruction admission,
scanner limits, and hardware execution are not checked. A successful POC does
not yet enable Native execution in `SequenceLibrary`.


### Soft Delay readback metadata

The Pulseq `DELAYS` extension stores the delay number, offset, factor and hint.
It does not store `SoftDelayEvent.default_duration` as an event field. The
default duration is represented by the block duration in `[BLOCKS]`. After
reading a file, validate the block duration and the value derived by
`Sequence.get_default_soft_delay_values()`; do not compare the transient
in-memory `default_duration` member.


### Numeric definition readback

PyPulseqPP reads numeric Pulseq definitions as numeric vectors, including
single-value definitions such as `TR`. The POC therefore accepts a scalar or
a one-element numeric vector when checking `TR`, and rejects multi-value or
non-finite values.


### Fixed execution materialization

The fixed execution removes only the `DELAYS` links from each candidate
block's extension chain. It uses PyPulseqPP 0.0.58's raw block IDs and low-level
`set_block` operation so RF, gradient and ADC library references are not
re-decoded and re-registered. The old Soft Delay rows remain allocated in
memory; the row-aware text writer is therefore called with the complete list
of block IDs. It writes the full sequence while pruning library rows that are
no longer referenced, including the obsolete `DELAYS` rows.
