# Soft Delay worker

Run `uv run --locked python -m sequence_backend.soft_delay` in the console
project (pypulseqpp 0.0.58, official PyPulseq 1.5.0.post2). The fixed-file
research registry remains separate from the application template catalogue.
Use `sequence_backend.library` or the Protocol Browser for template import.

- `describe SOURCE.seq` exposes the library's hint/default/math limits in
  seconds; an unbounded upper limit is JSON null. These limits are not scanner
  limits, and hint names are not verified physical TE/TR. No Pulserver GUI
  dependency is introduced yet.
- `materialize SOURCE.seq --set TE=0.006 --set TR=0.03 --output-dir NEW_DIR`
  applies the library API and emits an offline candidate plus a JSON report.
  It uses a signed text Pulseq 1.5.0 template, the label/soft-delay extension
  subset, trapezoids and an aligned, single-echo, one-excitation/one-ADC GRE
  timing profile. No unsupported extension is silently removed. Only positive
  empty soft-delay blocks are materialized. Mathematical endpoint values may
  therefore be rejected. No ppm offsets or ADC phase modulation yet.
- The original bytes remain unchanged; only the resolved block durations are
  substituted. Standard library serialization and readback verify events,
  labels, duration, k-space and sampling times. Existing TE/TR definitions, if
  present and consistent at baseline, are updated to measured values for this
  narrow profile. Missing reconstruction fields are not fabricated.
- Output `execution_candidate.seq` and `materialization.json` are produced in a
  new directory after checks. `physical_minus_requested_s` reports differences
  between actual timing and requested hints; no hidden correction. The report
  is not scan authorization; an actual timing discrepancy requires an explicit
  future admission policy. Independent Koma verification of each new candidate,
  metadata/physical trajectory admission, Bloch/reconstruction validation,
  device constraints and hardware approval remain separate steps.
- This pilot operates on trusted local files. It is not a hostile-file sandbox,
  general Pulseq converter or general sequence editor. Pulseq 1.5.1, arbitrary
  gradients, extra timing parameters and other sequence families are deferred.
