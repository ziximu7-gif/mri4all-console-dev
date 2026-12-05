# Phase 4.3a: orthogonal slice carrier translation

The shared-water preview currently accepts an explicit scanner-axis RF plane.
This tool derives a new, signed, editable GRE template at a new absolute plane:

```sh
uv run --locked python -m sequence_backend.slice_position /path/to/source.seq \
  --axis z --offset-mm -8 --output-dir /path/to/new_directory
```

The parent output directory must already exist, and the output must not.
Import its `template.seq` through the existing Protocol Browser, choose TE/TR,
queue a draft, then select Shared 3D water and the matching signed offset in
millimetres (Axial = Z, Coronal = Y, Sagittal = X). The existing launch dialog
checks the actual RF plane; it never edits the queued execution. The original
template, historical snapshots and images remain untouched. This new derived
template is an actual protocol variant, not a backup or duplicate code path.
`derivation.json` records both template hashes, default execution hashes,
source and target RF geometry, and measured RF-centre phase errors.

For scanner-axis normal n and absolute coordinate d in metres, with G in Hz/m:

- f_new = dot(G,n) * d.
- phi_new = phi_old - 2*pi*(f_new-f_old)*rf.center (mod 2*pi).

The latter preserves the original RF-centre phase in the Pulseq convention.
It does not fix a pre-existing RF-spoiling choice. See the upstream example
`pulseq/pypulseq` v1.5.0 `examples/scripts/write_tse.py` and the `rf_times`
implementation in `src/pypulseq/Sequence/sequence.py`. ADC phase is unchanged.
The 1e-4 rad centre-phase comparison after serialization is an experimental
software budget; it does not change the existing Bloch or image NRMSE gates.

This increment accepts only the previously verified selective, small-tip,
complete orthogonal Cartesian GRE profile with TE/TR Soft Delay. Unknown
sequence definitions are rejected because their geometric meaning is not
known. The same shared-water bounds, RF geometry, ADC grid and normal-moment
admission checks apply to source and derived default executions. Soft Delay
parameters and block events, gradient and ADC events, k-space, labels and
TE/TR are checked. Non-default presets undergo ordinary materialization and
queue admission. Tests also exercise an edited TE/TR and opt-in actual Bloch
profiles at three new signed scanner coordinates.

No patient coordinates, in-plane translation, FOV resizing, oblique rotations,
hardware execution, new dependencies or GUI changes are introduced. GUI FOV
planning will consume this verified operation in a subsequent increment.
