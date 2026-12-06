# Phase 4.5b1 — modern Pulseq to legacy MaRCoS ABI (offline)

## Scope

Use the existing materialized and signed `execution.seq` from the Imported
Pulseq library, not the original editable `template.seq`. The official pinned
PyPulseq reader decodes Pulseq 1.5.0; the existing snapshot and ADC table verify
source identity, counts, times, offsets, labels and nominal trajectory.

The legacy console consumes a `flodict` with channels `tx0`, `grad_vx`,
`grad_vy`, `grad_vz`, `grad_vz2`, `rx0_en`, `tx_gate`. Each contains increasing
microsecond timestamps and values, with complex normalized TX, signed normalized
gradient and binary gates. The original MaRCoS client accepts these through
`Experiment.add_flodict` and `Experiment.run()` returns `(rxd, msgs)`; the
original run_pulseq returns `rxd['rx0']` and its receiver period in microseconds.
`unpack_legacy_rx0()` validates and reshapes that exact original complex sample
array to [readout, 1, sample]. It does not compensate phase, normalize, conjugate,
reverse samples, guess eight-channel ordering, or publish MRD.

This phase creates **nominal offline candidates only**, NOT physical output
programs certified for execution. No new GUI menu entry, no changes to any
existing acquisition mode, no socket or Experiment import, no communication
probe, no automatic hardware execution, no shim writes. The existing GUI and
Koma queue remain unchanged. Candidate channel arrays are stored without pickle.

## Translation choices and limitations

- Retain all fixed block durations, not legacy delay IDs. A fixed explicit
  common prelude (TX warmup + 10 us) keeps the first gate nonnegative; all
  relative Pulseq timing is unchanged and the sequence origin is recorded.
- 1 us RF and 10 us gradient raster, uniform RF or rectangular RF, trapezoid
  gradients, materialized delays, labels and constant ADC dwell. No arbitrary
  gradient waveform, trigger, unresolved soft delay, ppm or ADC phase modulation
  shape. Out-of-scope events fail rather than being dropped.
- RF uses complex samples and nominal positive TX phase, including scalar RF
  frequency modulation at nominal sample centres. RF carrier/LO sign and actual
  phase timing on T510 remain unverified.
- Gradient values use the original FLOCRA leading-edge staircase convention.
  This is not a continuous trapezoid and is NOT an assertion that the physical
  trajectory equals the original Pulseq trajectory. Hardware clock, update
  ordering, gradient amplifier response, slew/area, shim and limits still need
  independent validation.
- RF/gradient scales are read from the existing `config_acq.json`; they are not
  evidence of T510 calibration or safety. No shims are applied.
- ADC gates use exact requested nominal dwell. The original 122.88 MHz clock
  rounded dwell is reported separately, never silently substituted. Per-event
  ADC phase/frequency are preserved, not silently treated as already demodulated.
- `hardware_ready` is always false, and `transport_attempted` is always false.
  Do NOT load these files into a real Experiment or send them to hardware.
  Before enabling a hardware route, validate clock, normalization, gradient
  staircase/quantization and physical trajectory, RF/ADC phase, shims and
  interlocks and implement the receiver convention in the acquisition adapter.

## Offline use on a GUI-created snapshot

```bash
find /opt/mri4all/data -name execution.seq -print
uv run --locked python -m services.acq.marcos_pulseq \
  --snapshot /actual/task/seq \
  --config /opt/mri4all/config/config_acq.json \
  --output /tmp/marcos_nominal_example
```

Choose a new output directory; the source snapshot and its hashes remain
unchanged. Output `nominal_flodict.npz` contains `<channel>_time_us` and
`<channel>_value` arrays; `nominal_adc.npz` contains chronological ADC metadata,
nominal k-space and label arrays; `report.json` binds hashes and documents
execution blockers. If no GUI snapshot exists, use the existing native GRE
fixture through the tests below, not the T510 Link Test or original Noise Scan.

## Tests

```bash
uv run --locked pytest -vs -x --tb=short tests/test_marcos_pulseq.py
```

Tests exercise synthetic decoded blocks, a fake Experiment interface, exact raw
IQ organization, rejection of unsupported features, and (when installed) the
existing native 16x16 selective GRE library/snapshot fixture and actual legacy
gradient compiler. No test opens a socket or runs an Experiment on hardware.
The real native tests require the VM's locked MRI dependencies; skips in a
minimal test container are not evidence of real native integration success.
