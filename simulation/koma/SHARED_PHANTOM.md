# Fixed 3D water phantom (Phase 4.2b, offline)

`shared_phantom.jl` defines one scanner XYZ volume in metres, independent of
scan direction, FOV and offset. The 6783 spin centres form a 2 mm isotropic
lattice (x -20..20 mm, y -18..18 mm, z -16..16 mm). Two unequal off-centre
spherical density markers (1.4 and 0.6 versus background 1) break inversion
symmetry. The relaxation constants are fixed at T1=1.2 s, T2=T2*=0.12 s,
with zero off-resonance. Equal voxel volumes of 8 mm^3 are implied; rho is a
relative spin weight, not a calibrated absolute volume integral. This is a
numerical geometry fixture, not an anatomical or converged clinical model.

`check_slice_profile.jl` reads exact signed Pulseq execution files, checks
SHA256 before and after each simulation, and runs the first RF block only,
starting from equilibrium every time. It uses KomaMRI 0.15.0's `state`
output (Mag.xy and Mag.z), the existing CPU/f64 simulation settings and the
same phantom coordinates and tissue for every execution. No signal phase
correction or interpolation is applied. The test stores raw magnetization
and verifies positions, density, physical time, provenance and source hash.

The opt-in test creates real signed selective GRE fixtures using the Phase
4.2a test helper and prescribes axial +4 mm, coronal +4 mm along -Y, and
sagittal -4 mm along +X. It verifies every spin's transverse magnitude
against an independent small-tip RF integral of the serialized RF envelope
and Hz/m gradient. The error budget covers linearization and omitted
relaxation with a fixed 0.005 of the nominal carrier flip allowance for
experimental numerical sampling. The budget must stay <= 0.04; neither
measured peak normalization nor profile recentering is used. Absolute
carrier, mirror and far-off-plane bounds are additional requirements for
this specific small-tip apodized sinc fixture. Negative unit cases reject
wrong plane, wrong sign, scaling, zero signal and corrupt spin order.

Run without Julia:

```sh
uv run --locked pytest -q tests/test_koma_slice_profile.py
```

Run the actual three Koma simulations:

```sh
MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_koma_slice_profile.py
```

The RF block diagnostic is intentionally not an MRD acquisition. It does not
establish continuous RF spoiling, slice rephaser accuracy, image orientation,
FOV translation, spin-sampling convergence or full-volume reconstruction.
The current aligned Koma service and brain slab are unchanged, and oriented
acquisition remains rejected. Phase 4.2c must connect this fixed model to the
full validated acquisition path and independently test complex image geometry.
No device authorization or hardware interaction is introduced.


## Phase 4.2c: explicit full-chain diagnostic

The shared water model can now be selected by supplying an independent signed
scanner-axis normal and carrier-plane offset to the existing acquisition
backend. The default queued Koma brain-slab path is unchanged. The explicit
standalone runner copies a verified five-file snapshot to a new result folder,
audits the RF against the independent prescription, runs the same Julia worker,
checks all ADC events and trajectories, publishes the existing MRD format, and
uses the same MRpro NUFFT kernel. No hardware/queue access or input mutation.

Example (use a prepared selective GRE snapshot, with valid Soft Delay materialization):

```sh
uv run --locked python -m services.acq.shared_preview \
    --snapshot-dir /path/to/scan/seq --output-dir /path/to/new-preview \
    --normal 0 0 1 --offset-mm 4 --threads 4
```

This mode accepts only orthogonal scanner-axis planes and small-tip excitation
(up to 0.12 rad). No measured scanner position, in-plane translation, nominal
slice thickness verification, arbitrary oblique geometry or clinical anatomy
is claimed. MRD position records the RF carrier-plane anchor in mm; the read,
phase and normal columns are canonical signed scanner axes. All physical ADC
samples are retained. The absolute and variable normal k-space phase across
the entire water volume are limited to 0.01 rad. The sequence must also pass
all existing resource, static metadata, event and timing checks.

`tests/test_koma_multiplane.py` generates selective 16x16 GRE templates with
64 mm FOV and nonchronological LIN for axial, coronal and sagittal planes,
materializes TE/TR via the existing library and checks an independently
specified complex Fourier image. Opt in with `MRI4ALL_TEST_KOMA=1` for the
three real shared-volume Bloch acquisitions and independent Fourier adjoint
regression. Each output prints the preview path and phantom SHA256. The
Fourier check is not a Bloch convergence or clinical image quality guarantee.
Existing GUI queue mode remains restricted to its original aligned preview;
persisting an independent slice prescription in ScanTask is a separate step.


## Explicit GUI/queue preview (Phase 4.2d)

Double-click an imported, unscheduled scan draft. Select `Shared 3D water
(orthogonal slice)`, the requested plane, and the signed coordinate along
positive scanner X (sagittal), Y (coronal), or Z (axial), in mm. For example,
the Phase 4.2c fixtures use Z=+4, Y=-4, and X=-4 mm. The ADC normal is shown
as guidance, not an RF position inference. The signed coordinate must match
existing RF frequency offset and slice gradient; it does not edit the sequence.
The legacy central brain slab is still the default.

The existing `scan.json` `pulseq.koma_preview` stores a discriminated request:
`sampling: shared_water`, `threads`, `timeout_s`, `normal_axis`, `offset_mm`.
The legacy `stratified`/`lattice` JSON format is unchanged. Before PREPARED,
queue admission re-audits the RF plane and nominal ADC normal moment. The
service translates the shared request to the existing `acquire` API with
`sampling=lattice` and explicit `slice_prescription`; the worker records
`shared_water`. The reconstruction service checks that the acquisition report
matches the persisted request before invoking the existing MRpro path. All
outputs, journal states, cancellation and failure handling use the normal
scan task lifecycle. No hardware fallback or oblique admission. This is a
small-tip orthogonal water diagnostic, not clinical or full-head anatomy.

Tests (existing environment, no dependency changes):

```sh
QT_QPA_PLATFORM=offscreen uv run --locked pytest -q tests/test_koma_shared_queue.py
QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs \
    tests/test_koma_shared_queue.py -k real
```
