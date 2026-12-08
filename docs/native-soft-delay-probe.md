# Native Soft Delay sensitivity probe (R4)

This tool is an offline design aid. It does not modify native sequence files,
the application sequence library, or scan tasks.

## Probe strategy

1. Generate the default sequence once and capture its PyPulseqPP
   `SequenceLibraries` snapshot.
2. For each numeric parameter documented in seconds, generate one positive
   perturbation and compare event-library snapshots plus block durations.
3. If no block duration changes, stop probing that parameter.
4. If event libraries change, or a changed-duration block contains RF,
   gradient, ADC, trigger, rotation, or RF-shim content, classify the parameter
   as generator-only.
5. Only provisional pure-delay candidates receive a second perturbation.
   The same blocks must change and their durations must show an affine response
   before a factor/offset mapping is reported.

The library comparison uses `Sequence.libraries()` arrays and shape tables.
It does not decode every RF/gradient/ADC waveform for every block. Only
changed-duration blocks are decoded to confirm that they contain no physical
events and, optionally, Label events. Label events are allowed because Pulseq
Soft Delay and Label extensions can coexist on a block.

## Run a smoke test

```sh
uv run --locked python -m sequence_backend.native_soft_delay_probe \
  --sequence gre2D_sequence \
  --sequence gre3D_sequence \
  --output-dir /tmp/pypulseqpp-soft-delay-smoke
```

## Run the full catalogue

```sh
uv run --locked python -m sequence_backend.native_soft_delay_probe \
  --output-dir /tmp/pypulseqpp-soft-delay-full
```

The tool prints progress at sequence and parameter boundaries. It creates
`soft-delay-probe.json` and `soft-delay-probe.md` before starting and atomically
updates both after each completed parameter probe.

## Resume after interruption

```sh
uv run --locked python -m sequence_backend.native_soft_delay_probe \
  --output-dir /tmp/pypulseqpp-soft-delay-full \
  --resume
```

A resume requires the same selected sequence list and the same pinned
PyPulseqPP version. Completed parameter results are reused. A parameter whose
probe or confirmation failed is retried; a parameter interrupted during a
native generation is rerun from its last completed checkpoint.

## Scope and limitations

- The first perturbation is only a screen; only provisional candidates receive
  a second perturbation.
- Event libraries must remain unchanged. This is intentionally conservative:
  a library-table reordering can reject an otherwise equivalent sequence.
- A candidate is local to the tested default neighbourhood. It is not proof of
  global linearity, physical TE/TR correctness, or scanner safety.
- Parameters with Auto/None defaults are not probed.
- The first release is single-process. Parallel workers are deliberately
  deferred until single-worker timings and memory use have been measured.
- Simulation, reconstruction, scanner limits, and hardware execution are not
  checked.
