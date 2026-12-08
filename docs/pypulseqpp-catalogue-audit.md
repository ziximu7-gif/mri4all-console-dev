# PyPulseqPP catalogue audit (Phase A)

This diagnostic audits the 28 complete sequence generators exposed by the
pinned `pypulseqpp==0.0.58` package. It does not modify MRI4ALL production
behavior, register library entries, create scan tasks, or authorize simulation
or hardware execution.

## Run

From the repository root, using the existing lock file:

```bash
uv run --locked python -m sequence_backend.catalogue_audit --list

uv run --locked python -m sequence_backend.catalogue_audit \
  --sequence gre2D_sequence \
  --sequence gre3D_sequence \
  --output-dir /tmp/pypulseqpp-catalogue-smoke

uv run --locked python -m sequence_backend.catalogue_audit \
  --output-dir /tmp/pypulseqpp-catalogue-audit
```

The full run generates each sequence using its documented default parameter
values, writes its single-file or chain result to a temporary directory, reads
each emitted file back with PyPulseqPP, and records timing, extension, Label,
Rotation, RF-shim, trigger, and Soft Delay information. Temporary `.seq` files
are removed after the report is produced.

For a fast parameter-schema-only inventory, add `--metadata-only`. That mode
does not inspect generated blocks and is not a substitute for the full audit.

## Outputs

- `catalogue.json`: machine-readable per-sequence and per-file details.
- `catalogue.md`: compact comparison table and validation summary.

The process exits with status `1` if any sequence generation, timing check,
Soft Delay inspection, or write/read structural round trip fails. Status `2`
indicates a command/configuration error.

## How to interpret delay candidates

`delay_only_candidate_block_ids` lists positive-duration blocks without RF,
gradient, ADC, trigger, Rotation, RF-shim, or existing Soft Delay events.
Label events do not disqualify a candidate: Pulseq permits labels alongside a
Soft Delay. These are structural candidates only. The audit does not prove
that a candidate represents TE, TR, TI, ESP, or another user-facing parameter.
That mapping requires parameter perturbation and waveform/timing regression in
the next implementation phase.

## Why the audit uses PyPulseqPP directly

The current MRI4ALL `sequence_backend.registry.preflight()` extension allowlist
has not yet been expanded for the Native catalogue's `ROTATIONS` and `RF_SHIMS`
extensions. The audit therefore uses the pinned PyPulseqPP generator, writer,
and reader directly. It deliberately does not weaken the production registry
or change admission behavior as part of this discovery phase.

## Scope limits

A successful report means that the generator ran, its timing check passed, and
its emitted file(s) survived the tested PyPulseqPP write/read structural round
trip. It does not establish physical trajectory correctness, KomaMRI support,
MRD/reconstruction compatibility, T510 compatibility, scanner safety, or
hardware readiness. Multi-file `NextSequence` chains are reported as chains;
they are not flattened into a single file.
