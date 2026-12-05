# Phase 4.3e4b2: atomic planned draft commit

Prerequisite: 4.3e4b1 + fix1 VM tests pass. No hardware authorization.
`common.planned_task.draft_revision(folder, exam_id=...)` captures the current
unscheduled draft identity and full byte hashes. `commit_plan(folder, plan,
exam_id=..., expected_revision=...)` compiles from the original source (the
archived original on subsequent edits), checks the existing physical preview
admission and reference binding, then publishes the whole replacement task
folder in a single Linux `renameat2(RENAME_EXCHANGE)` while both folders carry
LOCK. No partial sequence/scan.json replacement or unsafe fallback. Both
folders must be on the same filesystem with exchange support. A crash or
unlock failure may leave LOCK; this phase does not implement power-loss
recovery or fsync durability. Existing queue lock handling is retained. A draft
with unexpected output files is rejected rather than overwritten.

The `other.pulseq_planning_commit` receipt binds the active five files, original
archive, derivation and ScanTask ID. The prepared validation status itself is
unchanged: a standalone candidate is never an admission receipt. The receipt is
local provenance, not a cryptographic security boundary. Explicit scheduling
checks the receipt, live pinned reference and exact compiled request. Acquisition
and reconstruction verify the receipt and use the exact signed execution; no
live reference is needed after admission. The run dialog cannot override
compiled centre/frame; resources remain editable. Duplicate a planned task by
copying its original unplanned source, never its old task-bound receipt.

GUI FOV editing is not included: next phase supplies the revision and plan via
existing viewers and commits only on explicit Apply. Sizes remain locked until
the separate scaling compiler. No scan is created or scheduled by the patch.
