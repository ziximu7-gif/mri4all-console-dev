# Native Protocol Browser (B3.3)

The existing Protocol Browser and Protocol Editor now accept Native library
entries. There is no separate GUI sequence library or compiler. The installed
PyPulseqPP catalogue is discovered from the existing adapter and sorted by name;
no unverified sequence categories or capabilities are inferred.

- **Add Native...** calls `SequenceLibrary.import_native` in the existing worker.
- The editor uses the existing typed schema for Native canonical values. Integer
  and numeric values use the documented display units, choices and booleans use
  drop-downs, and optional values accept Auto. A literal string choice `none`
  remains different from Python `None`. Untouched numeric values retain their
  canonical precision; Reset restores the upstream defaults.
- Validate and Save use the existing `preview` and `save_protocol` methods.
  Compilation mode is determined by the complete request in B3.2, not by the
  GUI. A failed eligible Soft Delay compile does not silently fall back.
- The Native details distinguish declared from measured timing. Multi-file
  reports show the last (main) member's declared Matrix/FOV and timing, and list
  all members in execution order. Reconstruction errors remain visible.
- Native Insert to queue is disabled, including direct insert calls. Neither
  Native task snapshots nor simulation/reconstruction/hardware admission are
  enabled. FID and external Pulseq behavior remains unchanged.

Run the widget tests using the installed locked Qt dependency:

```bash
QT_QPA_PLATFORM=offscreen uv run --locked pytest -q \
  tests/test_native_protocol_view.py tests/test_native_protocol_gui.py \
  tests/test_imported_fid.py
```

A manually opened Browser can use the existing B3.2 isolated library at
`~/MRI_Share/b32_native_library/library`. It does not write into the production
library unless the caller chooses that library explicitly. GUI validation uses
transient staging internally; this phase does not create user-visible exported
sequence files.
