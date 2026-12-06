# Phase 4.5b2 — native MaRCoS client preparation and execution boundary

Historical scope: Phase 4.5b3 adds a conditional native execution queue. See
[MARCOS_LIVE_QUEUE.md](MARCOS_LIVE_QUEUE.md). No site session provider is shipped;
all default hardware execution remains disabled.

## Scope

Use the exact existing Imported Pulseq `seq/execution.seq`, its snapshot identity,
physical ADC event table, and the original MRI4ALL MaRCoS client ABI. This is
not a link test. It adds a native `Experiment.add_flodict` / `compile` path and
an explicit one-shot `Experiment.run` adapter for an independently commissioned
transport. No production code creates or connects a socket. The GUI exposes
**Prepare MaRCoS (offline)**, not live scanner execution. KomaMRI remains the
unchanged default. The `hardware_prepared` status means only that the native
compiler produced machine-code bytes, never that a scan was executed.

## GUI

Choose an existing imported Pulseq protocol, apply the intended FOV planning if
needed, then open its Run Imported Pulseq dialog. Select **Prepare MaRCoS
(offline)** rather than Run Koma simulation. The same ScanTask is scheduled
through the normal acquisition queue. It becomes complete only after native
client compilation and identity checks. No RF, gradient, ADC, or T510 protocol
query is sent. No reconstruction or fake ADC data is created. Double-click the
completed task to see the report location. To run Koma as well, create another
draft from the same protocol; do not overwrite a completed task.

## Candidate output

`other/marcos/` contains:

- `machine_code.bin`: the original client's `_machine_code.tobytes()`, i.e. the
  bytes that `Experiment.run()` would put in its `run_seq` command.
- `client_flodict.npz`: original channel-update ABI, with XYZ shim offsets
  following the original `scripts.shim` convention. Time is microseconds;
  gradient and RF values are normalized. The source Pulseq is unchanged.
- `nominal_adc.npz`: expected ADC events, labels, nominal sample times and
  nominal trajectory. Not measured trajectory or acquired ADC data.
- `report.json`: sequence/config/machine-code SHA-256, native compiler warnings,
  client reference clock/gradient board, requested and actual client RX period,
  expected RX0 sample count, and unresolved physical commissioning conditions.

The native client uses the legacy 0.125 MSPS gradient update configuration,
10/3 us GPA-FHDO offset and its existing LO/RX quantization. LED animation is
intentionally disabled. The nominal converter's common prelude is retained.
No device initialization, reset, gradient calibration, or stale RX flush is
performed. A compile warning or successful compile is not a safety clearance.

## Execution interface (not exposed to the live GUI)

`prepare_client` constructs the original `Experiment` with an unarmed
socket-shaped gate. It calls the native compiler, not a replacement binary
encoder. `run_prepared` accepts a caller-owned transport and the expected
machine-code hash and invokes the original `Experiment.run()` once. It admits
only the exact `run_seq` payload, checks reply envelope and integer I/Q counts,
then returns the original normalized complex RX0 signal, organized as
`[readout, 1, sample]`, and server messages. There is no implicit retry, reset,
query, hardware connection, or simulation fallback. Hash matching establishes
identity only. It does not authorize hardware. The VM test uses an in-memory
MessagePack peer; that fixture is never imported by the production module.

A live integration must independently verify T510 protocol, physical clock and
DAC calibration, RF/gradient limits and slew/thermal/interlock/abort behavior,
physical waveform and ADC timing, receive sample-centre and phase/frequency
conventions. Nonzero ADC offsets in the source are retained as metadata; the
legacy RX gate alone does not implement these offsets. The present code does
not claim valid demodulated AcquisitionData, measured trajectory or MRD for
hardware data. No patient or uncommissioned real scanner execution.

## Native RX divider admission (4.5b2 fix2)

The original client rounds `rx_t_us * fpga_clk_freq_MHz` to an integer CIC
rate. The adapter now reads the native compiler's actual CIC limits and checks
the rate before constructing the client. The reference client permits 4..4095
at 122.88 MHz (nominal divider periods about 0.03255..33.3252 us). The original
40 us shared-water GRE is a valid simulation/nominal fixture, but gives divider
4915, which this client cannot encode. No automatic dwell clamp, oversampling,
resampling or modification of an imported sequence is performed. For native
compiler/GUI tests only, the existing generator accepts `dwell=25e-6` and
recalculates the read and prephase gradients, TE/TR and signature. Its default
40 us and existing callers remain unchanged. The native VM regression also
checks that the unchanged 40 us snapshot is rejected before compilation.
`report.json` records the actual accepted divider and native CIC limits.
A supported divider does not establish physical scanner compatibility.

## Tests

```
uv run --locked pytest -vs -x --tb=short tests/test_marcos_pulseq.py tests/test_marcos_execution.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_marcos_execution_vm.py
```

The second command requires the VM's actual PyPulseq/PP, Qt, complete MaRCoS
client, normal task helpers and native test fixture. It uses a real imported
GRE snapshot, the real compiler, and an in-memory server response. No network
or hardware is used by these tests. The full VM results are required before
claiming native client/GUI integration has passed.
