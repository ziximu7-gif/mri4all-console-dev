# Examination Native draft parameters (C2.2/C2.3)

Select a Native scan draft in the Examination list. Its existing `SEQUENCE`
area now displays an editable form, not the canonical JSON preview. The
provider's typed schema supplies units, choices and Auto values. Common imaging
and timing fields appear first; expand Advanced to edit the remaining fields.
The same Native field codec is used in the Protocol Browser preset editor.

- **Apply parameters** compiles, validates and commits the complete parameter
  selection for this scan. The adapter chooses Soft Delay only for an eligible
  request and uses the generator otherwise. This does not start a scan.
- **Reload saved** discards the unapplied inputs and reloads the committed task.
  Switching to another scan also discards unapplied inputs. The previous
  execution is authoritative until Apply succeeds.
- A failed compile or stale revision leaves the previously committed execution
  and task parameters intact. Linux `renameat2` directory exchange is required
  (same filesystem), as for the existing planning commit. The whole replacement
  task directory is staged outside the queue and published under LOCK.
- Only untouched offline Native drafts in the active examination are editable;
  output directories must be empty and state markers must be absent. Edits
  create a new independent request ID, leaving the original template, saved
  library preset and all other scan tasks untouched. The installed provider and
  registered original template are needed to compile a new revision.
- The result is still an offline draft. No PREPARED marker is set, and Native
  simulation, reconstruction and hardware dispatch remain disabled. The
  External Pulseq and legacy editor paths are unchanged in this patch.

## Compact responsive layout

The Examination panel displays short label/input pairs in one to four columns,
according to the actual scroll viewport width. Timing and axis groups stay
adjacent when they fit on a row. Fields are bounded in width; resizing moves
existing widgets without recreating them, changing values, or compiling the
sequence. Advanced fields use the same compact layout. Apply and Reload are
next to one another at the left of the footer, independent of the scroll area.
The original Protocol Browser editor and the task commit path are unchanged.
