# Phase 4.3e2: one continuous three-plane Localizer (offline)

Requires the actual VM tests from Phase 4.3e1 + fix1 to pass first. No
new dependency, no scanner approval, no change to the single-plane queue.
One signed fixed `execution.seq` is simulated exactly once using the existing
Koma CPU worker and fixed scanner-space water phantom. SLC comes from both
Pulseq interpreters; the Julia worker exports `adc_slices.tsv` in addition
to the original six-column `adc_events.tsv`. Magnetic history is continuous.

The shared MRD writer keeps its existing one-plane API and uses the same
serializer for a list of explicitly labelled groups with identical encoding
metadata. A group is a view of one execution, not a separately executed scan.
One encoding space, SLC mapped to `idx.slice`, LIN to `idx.kspace_encode_step_1`,
global scan_counter and ADC block IDs. Physical XYZ is projected onto the
verified read/phase/slice axes, then scaled by encoded FOV (MRpro grid units).
No signal conjugation, extra phase correction, sorting or trajectory snapping
at serialization. Coordinates in headers are scanner-space, not patient data.
The current profile is the already audited centred, orthogonal, low-flip GRE,
sequential three-plane Localizer, not general multislice or multi-echo MRI.

Reconstruction reads one MRD with a read-only ISMRMRD handle, rechecks the
source audit and all raw file hashes, then independently validates the actual
SLC, counters, samples, physical trajectory, direction and position of each
group against the original execution and worker data. It calls the existing
2D exact-trajectory MRpro numerical core with each group. No artificial SLC
remapping and no image-domain rotation. Forward residual is diagnostic only;
continuous Bloch history may produce different contrast between the planes.

## Tests (no user-provided sequence or phantom required)

    uv run --locked pytest -vs tests/test_localizer_profile.py
    uv run --locked pytest -vs tests/test_localizer_acquisition.py
    MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_localizer_acquisition.py -k real

The last test builds a single Localizer execution using the existing fixture,
counts exactly one Julia worker invocation, checks one MRD, compares all three
complex images against independent direct Fourier adjoints of their samples,
and checks input immutability and corruption rejection. It does not assert
that separate independent Bloch simulations would produce the same images.

## Optional offline CLI

If you already have the output of the `sequence_backend.localizer build`
command, the existing signed execution can be passed directly:

    uv run --locked python -m services.acq.localizer /path/to/execution.seq --output-dir /path/to/new_run

This produces `new_run/execution.seq`, `rawdata/acquisition.mrd`, original
worker TSVs and acquisition report, and `mrpro/{axial,coronal,sagittal}/`
with complex/magnitude NumPy images and preview PNGs, plus one reconstruction
report. `--acquire-only` allows offline reconstruction afterwards via
`python -m services.recon.localizer /path/to/new_run --output-dir /path/to/new_results`.
A failed reconstruction leaves the completed read-only acquisition available.
No sequence-library/GUI integration, Shim Box, real hardware or dependencies
are changed in this step. Those are intentionally separate future steps.
