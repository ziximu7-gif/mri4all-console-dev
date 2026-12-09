# Native SequenceLibrary integration (Phase B3.2)

The existing catalogue, typed parameter schema, protocol records and preview
API are reused. `import_native(name)` still registers the official generator's
immutable default files, using the existing content-based catalogue ID. No
schema/ID migration is needed for existing Native entries or saved protocols.
The catalogue ID is **not** the hash of an editable Soft Delay template.

## Offline preparation

`SequenceLibrary.prepare_execution(template_id, overrides, output)` resolves
typed canonical values and invokes `pypulseqpp_adapter.prepare_execution`.
The Native adapter selects a request-specific path using `get_capabilities`:

- Eligible GRE 2D TR requests use the B3.1 Soft Delay compiler and its fresh
  generator-reference equivalence checks. If this path fails, the request
  fails; there is no fallback after a compilation error.
- Other Native requests use the existing official `generate()` path. The
  report gives the reason Soft Delay is not enabled and marks equivalence
  `not_applicable`. These are generator candidates, not Soft Delay proofs.
- The explicit `prepare_soft_delay()` API remains strict and never falls back.

Native `preview()` now calls `prepare_execution()` in private temporary
storage just like External/FID preview. `save_protocol()` uses that preview;
only JSON is persisted as before. Each preparation regenerates the request
and verifies source identity, format/timing and fixed execution files; a saved
validation report is not reused as an execution proof. Capabilities are
request-specific rather than permanently attached to the default catalogue.

The Native output is a new directory containing `validation.json`, ordered
fixed execution `.seq` files (`files` in the report), and, for the Soft Delay
path only, its derived editable `.seq` template (`template_file`). Both
hashes and sizes are checked. The fixed files must have no `DELAYS`
declaration and `NextSequence` links must match the order of the file list;
file names and links are retained exactly. The total duration is the sum of
serialized file durations, not an estimated scan time. The registered default
file identities (`source_files`) and `template_id` remain separate from the
newly compiled files. This is not a self-contained task snapshot or a chain
runner. Links are checked, not chain playback or reconstruction.

`validation.json` records `compilation_mode`, `parameter_modes`,
`soft_delay_capability`, `files`, parameter values, verification and
`queue_admission: not_enabled`. The original `generate()` and explicit
`prepare_soft_delay()` APIs remain available. Native outputs keep
`status: offline_candidate_only`; no new physical trajectory/reconstruction
admission is implied for generator-only files.

## CLI example (canonical units)

Use a separate test library, not the console's live catalogue. All published
experiment files are in the fixed shared directory. The output directory must
not exist; use a different explicit name for a separate experiment.

```sh
mkdir -p "$HOME/MRI_Share/b32_native_library"
base="$HOME/MRI_Share/b32_native_library"
uv run --locked python -m sequence_backend.library --library "$base/library" \
  import-native gre2D_sequence > "$base/entry.json"
tid=$(uv run --locked python -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$base/entry.json")
uv run --locked python -m sequence_backend.library --library "$base/library" \
  save-protocol "$tid" --name 'GRE 2D TR251' --set tr=0.251 > "$base/protocol.json"
uv run --locked python -m sequence_backend.library --library "$base/library" \
  prepare-execution "$tid" --set tr=0.251 --output-dir "$base/gre2d-251ms"
```

Native CLI values accept JSON numbers, booleans, `null` (Auto), and strings.
Existing External/FID numeric CLI semantics are unchanged.

## Admission boundary

The existing five-file task Snapshot is not changed. Its preparation entry
point explicitly rejects Native presets even though offline preparation is now
available. No change to scan tasks, planning, GUI, Koma, MRpro, or hardware
admission is included. Native multi-file task snapshots and actual chain
execution need a separate versioned contract and consumer-side tests.
