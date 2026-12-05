# Phase 4.3e4b1: staged planned snapshot

Prerequisite: Phase 4.3e4a tests pass on the VM. This phase is intentionally
limited to the input/provenance transaction; do not schedule its output yet.

`prepare_planned_snapshot(folder, plan, destination, *, queue_root,
completed_root, exam_id)` invokes the existing physically audited `compile_plan`
from the original draft at the saved TE/TR. It archives the original five
snapshot files and creates a new, standard five-file snapshot of the derived
template and exact final execution. `validation.json` links the source hashes,
reference binding, target, final FOV audit and the archived derivation. The
original protocol ID and requested TE/TR are retained, but `template_id` now
identifies the actual derived template bytes. The archived original `execution.seq`
is historical input, not a second executable scan. No phase correction or
image transforms are introduced. A fresh physical audit runs on the staged bytes.

The archive is copied and verified by the existing snapshot reader/copier;
ordinary snapshots remain compatible. The final validation planning status is
`prepared_not_committed`. The regular queue scheduler and acquisition dispatch
explicitly reject this staged status until the task commit mechanism is added.
The original ScanTask is never modified. The destination must be a new directory
outside the live acquisition/completed roots. Failure does not publish output.

Next: atomic draft commit (original-source reuse, existing task ID, no duplicate
scan); then GUI translate/rotate and commit. Implement FOV and slice/slab
scaling separately before 3D GRE, with explicit supported profiles and actual
gradient/RF/timing/trajectory verification. No hardware authorization.
