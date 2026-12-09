# Native Soft Delay compiler (Phase B3.1)

The native adapter now has an explicit, offline Soft Delay path in addition
to the existing 28-sequence `generate()` path. The validated R6 GRE 2D
implementation is shared with the report-driven POC. There is no dependency
on an audit report or on `~/MRI_Share` during normal adapter calls.

## Scope and parameter policy

`pypulseqpp_0_0_58_gre2d_default_tr_v1` is the only enabled profile. It is
bound to PyPulseqPP 0.0.58 and the complete typed default generator
configuration from the successful R4/R6 experiment. The default-parameter
fingerprint is a SHA256 of sorted compact JSON, not a fingerprint of a single
TR or of a source file. Changes in any generator input other than TR,
including explicit dummy repetitions or matrix size, are not admitted by
this profile. All other sequence families remain generator-controlled.

- Default TR: 250 ms; probe interval: 250–251 ms.
- The earlier R6 report verified the full conversion at 251 ms. The interval
  is an eligibility boundary, not a claim that every point is already proven.
- Requests must be on the 20 us block-duration raster; no silent rounding.
- 918 blocks, of which 153 (every sixth block) carry the one shared TR hint.
- The affine duration mapping is `duration = TR / factor + offset` with
  factor approximately 1 and offset approximately -12.24 ms.
- Each request regenerates the baseline and a target generator reference.
  Candidate durations, topology, event libraries, labels, ADC label
  evolution, TE/TR, k-space, ADC times and signed file readback are checked.
  The actual requested TR must match the measured execution TR to 1 ns.

Neither these bounds nor successful offline checks establish device limits,
reconstruction suitability, simulation support or permission to scan.

## API and CLI

`sequence_backend.pypulseqpp_adapter.get_capabilities(name, overrides=None)`
uses the existing typed parameter schema and reports request-specific modes
(`generator` or `soft_delay`). The Soft Delay status is
`eligible_for_verification` or `not_enabled` with a reason. It does not
construct a sequence or authorize execution. Values use canonical SI units.

`prepare_soft_delay(name, overrides, output_dir)` creates the editable
baseline template and its requested fixed execution in one transaction. This
combined operation deliberately avoids two independent conversion paths.
Unsupported requests fail instead of silently calling `generate()`.

```sh
uv run --locked python -m sequence_backend.pypulseqpp_adapter capabilities \
  gre2D_sequence --set tr=0.251

uv run --locked python -m sequence_backend.pypulseqpp_adapter prepare-soft-delay \
  gre2D_sequence --set tr=0.251 --output-dir "$HOME/MRI_Share/b31-gre2d-251ms"
```

The output directory must be new and have an existing parent. On success it
contains `gre2d_soft_delay_template.seq` (Pulseq 1.5.1, DELAYS and labels),
`gre2d_execution.seq` (fixed, labels preserved, no DELAYS), and
`validation.json`. The report records both file hashes, the profile, both
parameter sets, measured timing, duration and the verification results. Its
status is `offline_candidate_only`. Failed compilation publishes no output.

The original report-driven `native_soft_delay_poc` CLI and report filenames
remain supported. Its conversion uses the same compiler, not a second copy.
The R4 probe shares the compiler's library snapshot comparison and raster
reader. The external Pulseq worker in `soft_delay.py` is unchanged.

## Tests and next integration boundary

```sh
uv run --locked pytest -q tests/test_native_soft_delay_adapter.py \
  tests/test_native_soft_delay_poc.py tests/test_native_soft_delay_probe.py \
  tests/test_pypulseqpp_adapter.py tests/test_native_pulseq_extensions.py \
  tests/test_sequence_soft_delay.py tests/test_sequence_backend_registry.py \
  tests/test_sequence_library.py
```

The new installed-provider tests do not skip when the dependency is missing.
They compile 250, 250.5 and 251 ms without an external JSON fixture and
independently read back both files. Other tests verify rejection, capability
lookup and cleanup on failure. The original GRE2D POC can also be rerun with
the completed R4 report as an additional migration check.

B3.1 introduced the compiler; B3.2 connects it to the existing
`SequenceLibrary`. See [Native library integration](native-sequence-library.md)
for the offline preparation contract. Native task snapshots, GUI insertion,
simulation, reconstruction and scanner admission remain out of scope.
