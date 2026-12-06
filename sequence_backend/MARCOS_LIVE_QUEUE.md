# Phase 4.5b3 — Imported Pulseq native execution queue boundary

## Scope and status

Reuse the actual 4.5b2 compiler and original `Experiment.run()` for one
`run_seq` command and the original complex RX0 signal format. KomaMRI and
`Prepare MaRCoS (offline)` are unchanged. This patch implements the GUI,
ScanTask mode, acquisition dispatch, once-only execution request, and raw
RX0 publication, but deliberately does **not** implement or authorize a T510
network/device session. No live session provider is shipped. The default live
button is disabled; the offline compiler still works. A successful TCP or
identity query is not physical commissioning or authorization.

## GUI / queue

After installation and service/UI restart (only when no scan is active),
create a NEW draft from the existing imported 25 us GRE protocol. The new
`Run MaRCoS Hardware (raw RX0)` option is distinct from the existing offline
button and Koma simulation. It stays disabled until an independently reviewed
site adapter is installed and the scanner configuration explicitly selects
hardware (not simulation). Selecting the new option requests authorization;
confirmation is not safety approval. The ACQ service revalidates the snapshot,
planning receipt, main/acquisition configuration, exact compiled bytecode and
candidate hashes. It compiles once, records a run intent, obtains a separately
authorized session, and calls the existing `run_prepared` exactly once.

For this initial raw RX0 profile, the actual legacy clock divider must give
exact dwell, ADC frequency/phase offsets must be zero, and all compiler
warnings except the original duplicate-buffer-value removal messages and
their summary block dispatch. This narrow software check is not a physical
waveform, gradient slew, RF heating or scanner safety validation.

## Contract for the other branch / commissioned site owner

The optional trusted deployment module is `services.acq.marcos_site`.
It is **not part of this patch**. A reviewed site implementation must expose
`API_VERSION = 1` and `open_authorized_session(request, *, cancelled)` as a
context manager. The `RunRequest` dataclass in `marcos_live.py` identifies the
exact task, configured scanner IP, main/acquisition configuration digests,
execution and machine digests, snapshot/candidate paths, duration and sample
count. The session owner must independently review and authorize that exact
program and configuration, including the actual transmitted machine bytes,
not just the nominal sequence or a successful compiler result. The context
must own the verified device/firmware/protocol identity, commissioned clock,
RF/gradient calibration, physical waveform/timing/receiver convention checks,
RF/gradient/slew/duty/thermal limits, independent interlocks, safe
initialization/idle state, exclusive control, bounded I/O, monitored abort,
and cleanup. No patient execution. It must reject missing or stale approvals
and prevent any dispatch or output after cancellation or loss of interlock.
The cancellation callback includes the normal STOP marker and service shutdown;
it is not an emergency stop mechanism. The site owner must independently
ensure physical abort works during blocked I/O and on process failure.

Only after those conditions are actually met may the context yield its
session object, whose `approved_request` equals the exact request,
`approval_id` identifies the real per-program approval, and `transport` is
the bounded, monitored, exclusive MaRCoS `sendall`/`recv` transport. The
original client and existing packet gate perform the one-shot `run_seq`
exchange. No hardcoded IP/port, retry, auto-reset, or simulation fallback is
added here. Do not supply a dummy approval, a generic raw socket, a checkbox,
or a fake session to enable actual hardware. If the T510 does not implement
the original MaRCoS bytecode ABI, a verified device-specific execution backend
is required rather than pretending that a TCP connection establishes
compatibility. The in-memory sessions in tests are only test fixtures.

## Output

`other/marcos/report.json` and the three original candidate files retain their
offline meaning (`hardware_ready=false`, `transport_attempted=false`).
`other/marcos/run_intent.json` records the dispatch intent before a session is
opened; `other/marcos/execution_result.json` separately records the actual
exchange, approval reference, machine identity, RX0 shape/hash and outcome.
After a successful validated reply and safe session exit, `rawdata/raw.npy`
is written in the original MRI4ALL flat complex RX0 format. Its logical
layout is `[readout, 1, sample]`. This is not yet a physically validated
ADC-demodulated AcquisitionData dataset. No MRD, reconstructed image or
measured trajectory is synthesized. The task is marked
`hardware_rx0_acquired` and bypasses reconstruction.

Failures move to `failure` using the ordinary queue. A failed/interrupted
exchange may have reached the device; it is not proof of no output or a safe
idle state. No automatic retry is performed. The site operator must establish
safe scanner state before any new request. An intent without a result after a
crash must be treated as potentially dispatched, not reused.

## Tests

```
uv run --locked pytest -vs -x --tb=short tests/test_marcos_live.py tests/test_marcos_pulseq.py tests/test_marcos_execution.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_marcos_execution_vm.py tests/test_marcos_live_vm.py
```

All tests are device-free. The first suite exercises success/failure paths and
uses the native client from the actual source for a synthetic event fixture;
the second exercises the VM's actual PyPulseq/Qt/task queue and compiler,
including a real snapshot sent to an in-memory peer (not T510). A passing
suite does not establish safety, physical execution, or protocol compatibility.
