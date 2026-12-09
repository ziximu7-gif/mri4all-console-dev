# Phase C1: Native sequence bundles (offline archives)

## Boundary

Native compilation and protocol editing already use `SequenceLibrary` and the
pinned PyPulseqPP adapter. C1 archives a saved request and every emitted file.
It does **not** make a Native scan draft, run KomaMRI, reconstruct, or authorize
hardware. Existing External and FID task snapshots remain in their current
format and use the same task admission rules as before.

## Public API

```python
from sequence_backend.snapshot import prepare_bundle, read_bundle, copy_bundle

report = prepare_bundle(library, template_id, protocol_id, destination)
assert read_bundle(destination) == report
assert copy_bundle(destination, another_new_directory) == report
```

Both destinations must be new paths under existing directories. Publication is
staged and verified; no existing output is overwritten. Native preparation
recompiles the saved protocol through `SequenceLibrary.prepare_execution`, not
from the saved validation cache. Native read/copy does not regenerate and does
not require the original library entry or saved preset.

The new bundle entry points dispatch to the existing five-file snapshot API
for External/FID archives; those results include `bundle_kind=legacy_snapshot`.
The existing `prepare_snapshot`, `read_snapshot`, and `copy_snapshot` functions
retain their task-specific contracts and reject Native bundles. Do not copy a
Native bundle directly into an acquisition queue directory.

## Native archive format, schema 2

```
manifest.json
protocol.json
validation.json
source/
    sequence.seq
    ...                   # all original registered chain members, in order
execution/
    ...                   # all fixed execution members, original names intact
soft_delay/               # present only for compilation_mode=soft_delay
    gre2d_soft_delay_template.seq
```

`source/` preserves the registered Native generator's default file(s), not the
edited protocol's output. `execution/` stores the newly verified, requested
parameter values' fixed files; `soft_delay/` preserves the editable compiler
output separately. `validation.json` is the complete, freshly compiled B3.2
report (including materialization evidence), not a duplicate generated from
`protocol.json` or an old validation cache.

The manifest records the bundle kind, version, library template identity,
protocol ID, provider/version, generator name, compilation mode, exact
ordered member names, byte lengths, SHA256 hashes, actual `NextSequence`
links and the hashes of both JSON records. The bundle ID is SHA256 of canonical
JSON of the manifest without the `bundle_id` field. Source identity is also
checked with the same ordered file-identity algorithm as `SequenceLibrary`.

Every file must be present in its proper directory. Member filenames and actual
header links are checked, including the last member's lack of a successor.
The existing text preflight is reused; execution DELAYS declarations are
rejected, and a Soft Delay archive must retain its separate DELAYS template.
No sequence is rewritten, concatenated, or truncated. Unexpected files and
symlinks are rejected. The compiler's offline validation and parameter
provenance must agree with the archived records. Read validates integrity and
stored evidence; it does not rerun waveform physics or authenticate the author.
A party able to rewrite all files and recompute all hashes is not stopped by
hashes alone. Neither a valid hash nor a bundle ID grants execution permission.

## GUI

Select a saved Native protocol in Protocol Browser and use **Export Native
bundle...**. The parent-directory selector opens at `~/MRI_Share` when it
exists. The output directory is `native-bundle-<saved-protocol-id>` in the
selected parent (stable for that preset); the status line shows the full path.
For a later export of the same preset, choose a different parent or move the
previous bundle yourself. No automatic overwrite or random output name.
The normal Insert to queue action remains disabled for Native entries.

## Regression scope

`tests/test_native_sequence_bundle.py` exercises single-file and ordered-chain
archives, copy/read independence, changed or missing members, rehashed false
chain claims, existing output, and failed compilation. Installed-provider cases
exercise the actual GRE 2D Soft Delay and EPI 2D chain. The Qt regression covers
export/cancel/duplicate-output rejection and verifies that no scan draft is
created. Continue running existing External/FID snapshot tests.

C2 must adapt Examination/task identity and the service routing boundary before
Native drafts can be inserted safely. C1 intentionally does not alter the
legacy task schema or acquisition/reconstruction consumers.
