# Phase 4.5e3a: imported non-imaging FID (offline)

Baseline: `0c643ec41095a1bc824659ad0a5700681073b36b` on
`feature/localizer-planning`. This stage adds to the existing SequenceLibrary,
ProtocolEditor and ProtocolBrowser, not SequenceBase or the T510 bench menu.

## Admission and parameter contract

The initial editable profile is `non_imaging_rectangular_fid_v1`. Standard
Pulseq 1.5.0 with explicit RF use `excitation`, exactly one positive real
rectangular RF envelope followed by a separate single ADC block, no gradients,
no extensions, no PPM offsets, no per-sample ADC phase, explicit file rasters,
and only Name/TotalDuration/raster definitions. Leading/intervening/trailing
positive idle blocks are allowed. The RF center is the rectangle midpoint.
Names are not used to select the profile. Existing Soft Delay imaging profiles
retain schema v1 and `parameters_s`. FID uses schema v2, `parameter_values`,
canonical seconds/Hz/rad/integer samples, and a typed display descriptor.
No FOV, matrix, physical grid, or TE/TR is invented. Other files are rejected
by the existing admission gates; a generic read-only catalogue is not added.
Unsigned inputs are allowed, signed inputs must pass their MD5. Outputs are
signed, re-read using official PyPulseq, and checked against the exact physical
request, source topology and SHA-256. MD5 here is file integrity, not trust or
scanner approval.

Editable: RF width, amplitude (Hz), phase (rad), frequency offset (Hz), RF-end
to ADC-start gap (seconds, GUI us), ADC sample count, dwell (seconds, GUI us).
Derived/read-only measurements include RF/ADC starts, ADC delay/offsets,
nominal flip, bandwidth, readout and total duration. The flip is nominal, not a
calibrated flip angle. Receiver phase and carrier configuration are separate.

The RF start and RF/ADC block-end padding stay fixed. Width and readout duration
changes adjust their block durations. Gap changes adjust only the last
intervening idle block, or the ADC event delay when no idle block is present.
All blocks must remain positive and aligned; exact RF and ADC file raster
alignment and the serialized event precision are required. No silent timing
quantization. The small offline resource bounds (4096 blocks, 1,000,000 ADC
samples, 60 s duration) are not device safety limits. The profile does not
establish RF safety, duty cycle, SAR, T510 compatibility or acquisition approval.

## GUI

Open the existing Protocol Browser, import a qualifying `.seq`, select the
entry, then Edit. Validate and save the named protocol. Reopen/edit it or save
another protocol by selecting its template. Selecting a saved FID preset
changes the existing Insert action to **Export offline snapshot...**. Choose a
parent directory; a fresh `fid-execution-<uuid>` directory contains the existing
five-file snapshot contract: `template.seq`, `execution.seq`, `protocol.json`,
`materialization.json`, `validation.json`. Export does not create an exam task,
and the original template is not modified. The snapshot can later be consumed
by a profile-aware backend, but current queue entry points refuse this profile.

The T510 fixed bench fingerprints, transport, worker, synthetic capture and all
hardware gates remain unchanged. No board connection, acquisition or device
machine code is produced by this stage. 4.5e3b will add the imported FID task
admission and offline T510 lowering, after this stage's regression passes.

## Verification

Run in the existing locked environment, without scanner access:

```bash
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short \
  tests/test_fid_parameter_schema.py tests/test_imported_fid.py \
  tests/test_sequence_library.py tests/test_sequence_library_integration.py \
  tests/test_sequence_backend_registry.py tests/test_sequence_soft_delay.py
```

Then run existing Localizer/size/planning/Koma tests and the existing T510
worker tests using their established offline settings. This patch does not
update the lock file, install packages, create a branch, commit or push.
