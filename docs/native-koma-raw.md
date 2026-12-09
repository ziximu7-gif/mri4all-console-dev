# C3.1: Native GRE 2D raw-only CPU simulation

This phase reuses the pinned Julia 1.13.4 / KomaMRI 0.15.0 acquisition worker.
It does not create an MRD acquisition or grant reconstruction or hardware admission.
Only the B3.1 verified GRE 2D default configuration with a raster-aligned TR in
250–251 ms is admitted. EPI chains, other generators, changed matrix/FOV and
other profiles remain editable offline. C1 archive validation is unchanged:
`queue_admission: not_enabled` in a bundle is not an acquisition authorization.
The explicit scan-task request selects a **new CPU-only** admission gate.

## Examination

Add GRE 2D to the scan list, select it, edit TR if desired and Apply. Run Koma
is enabled only for an unchanged, verified saved draft. The confirmation dialog
requests CPU threads, timeout and central-brain-slab sampling. It does not show
any hardware options. The normal acquisition service must be running (do not
start scanner output). The CPU request writes PREPARED under the existing LOCK;
only the Native dispatcher accepts it. Edits are then blocked. Stop requests
cancellation (even if still waiting in the queue); the worker checks STOP and
never falls back to hardware. Failed/cancelled tasks are not automatically retried.
Duplicate the draft for another simulation. Completed tasks move directly to
DATA_COMPLETE, never DATA_QUEUE_RECON. They are raw-only, not image results.

## Independent CLI acceptance

Use the already verified C1 GRE bundle (no new library import required):

```bash
cd /opt/mri4all/console
set -o pipefail
uv run --locked python -m services.acq.native_koma \
  --bundle "$HOME/MRI_Share/c1_native_bundle/gre2d-251ms" \
  --output-dir "$HOME/MRI_Share/c31_native_koma" \
  --threads 8 --timeout-s 1800 --sampling lattice \
  2>&1 | tee "$HOME/MRI_Share/c31-koma-run.txt"
```

Set threads to the available VM CPU count (max 8 is a reasonable starting
point); the existing capacity guard rejects oversubscription. The output must
be a new directory. No output is published on worker error, cancellation or
interpreter mismatch. Diagnostic logs use a fixed `c31_native_koma-koma-failed.log`
name beside the requested output and never overwrite an existing diagnostic.

The archived fixed execution is independently interpreted with PyPulseqPP.
Compare the worker's ADC event IDs/count/dwell/frequency/phase, every ADC
sample time and physical k-space point, all RF centres including dummy RF,
sequence duration, LIN and SLC, and nonzero finite signal. No tolerance changes
from the existing Koma interpreter comparison. `reference_labels.json` preserves
all PyPulseqPP ADC label vectors; only LIN/SLC are cross-checked against the
existing Julia worker's outputs. ADC ppm and per-sample phase modulation are
not admitted. This is not a general 1.5.1 compatibility claim.

Expected verified raw files: `raw.npy` (128 readouts × 256 samples, complex128),
`trajectory.npy` (128 × 256 × scanner XYZ, cycles/m), `sample_times.npy` (seconds),
`reference_labels.json`, original Koma TSVs/log, `acquisition.json` (hashes,
physical comparison errors, phantom model and provenance). Preserve acquisition
order. The 25 dummy repetitions produce no ADC samples. This is not a phantom
image accuracy or reconstruction validation; MRD/SEG and MRpro are C3.2/C3.3.

## Queue-transition GUI regression fix

The acquisition service moves an entire task directory from `DATA_QUEUE_ACQ`
to `DATA_ACQ` and later to `DATA_COMPLETE` or `DATA_FAILURE`. The UI must not
assume that a successful `scan.json` read pins that location. A temporary
bundle read failure previously left an incomplete parented `NativeDraftPanel`
which the next monitor tick accessed before `scan_id` had been initialized.

Construct the editor detached, cache only successful reloads whose scan ID,
location, bundle ID and request state still agree, and retry a transient
missing task on the next queue refresh. Stable bundle integrity errors remain
visible and editing is disabled. Neither this fix nor the refresh path changes
the archived sequence, admission rules, acquisition data, or CPU request.


## Native CPU timeout and diagnostics

The Native GUI and CLI now share a 1800-second default worker timeout (the
limit used in the successful standalone GRE 2D acceptance run). An explicit
request still controls its own timeout, up to the existing 7200-second bound.
The legacy external-preview defaults are unchanged. Physical sequence duration
is not elapsed CPU compute time. Successful new acquisitions record
`worker_elapsed_s`; failed queue tasks record `other.native_koma_failure` in
`scan.json`, including reason, error type, message, elapsed service time and
requested timeout. If retained, the Julia log is `rawdata-koma-failed.log`
beside the rawdata directory. The GUI displays these details. Older failed
tasks have no failure record, but their existing worker log is still shown.
Timeouts never publish unverified ADC or trigger automatic retry or hardware.
Confirm the previous simulation has ended before duplicating/retrying a task.
Do not close/re-register an examination while acquisition is running: the
existing exam archive lifecycle has not been changed by this patch.
