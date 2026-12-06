# Phase 4.4b: native single-volume MRD and MRpro (offline)

This extends the existing ADC event table, AcquisitionData validation, MRD
writer and MRpro numerical core. No production module, queue authorization,
Library import rule, Soft Delay policy, GUI, dependency or hardware interface
is added. Existing 2D and grouped Localizer paths retain their interfaces.

## Scope and usage

The new profile is deliberately native centred, full Cartesian, one volume,
SLC=0, explicit LIN/PAR, signed right-handed orthogonal scanner axes, equal
encoded/recon spaces and uniform GRE timing. It uses the grid-only audit from
4.4a and the existing physical readout-zero-crossing TE/TR measurement.
It does not establish a slab RF audit or a Koma/hardware acquisition model.

```
from sequence_backend.adc_events import load_volume_context
from services.acq.mrd import write_mrd
from services.recon.pulseq_reconstruction import reconstruct_volume_mrd

context, events = load_volume_context(execution_seq)
# Construct AcquisitionData from the actual backend (analytic_fixture for
# this phase). The offline test generates independent complex point signals.
report = write_mrd(mrd_path, context, acquisition, events=events)
coil_images, diagnostics = reconstruct_volume_mrd(mrd_path, execution_seq, report)
```

The context is **not a ScanTask snapshot**. It records `offline_volume_grid_only`,
not `validated_for_editing`. The separate reconstruction entry point accepts
analytic fixtures only; the existing queue reconstruction entry point and
Koma source admission are unchanged. The writer also requires the exact ADC
event table for a volume. In future, the real Koma source must validate its
own physical samples, receiver convention and slab model before calling it.

MRD is chronological `[readout, channel, sample]`; logical trajectory is
`(k_scanner @ frame) * encoded_fov_m` in float32. SLC remains zero; PAR maps to
`kspace_encode_step_2`. Only the reconstruction sorter maps readouts into
`[1, channel, partition, phase, read]`. The shared MRpro numerical core
verifies MRpro sorting against the independent index map and uses the exact
uncompressed trajectory in the NUFFT. The returned volume is complex
`[channel, partition, phase, read]`, with no coil combination or phase fitting.
No trajectory is rounded or inferred from labels. Absolute timing is not
stored in ordinary MRD acquisitions: the reader checks stored dwell against
the exact execution and uses nominal sequence time for the grid audit, not a
claimed measured hardware clock. Position is zero for this profile, with a
synthetic scanner frame; not patient geometry.

## Tests

Run in the existing locked project environment:

```bash
uv run --locked pytest -vs -x --tb=short tests/test_cartesian_volume.py tests/test_cartesian_volume_real.py
uv run --locked pytest -vs -x --tb=short tests/test_volume_mrd.py
uv run --locked pytest -vs -x --tb=short tests/test_volume_mrd_real.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_acquisition_data.py tests/test_localizer_acquisition.py -k 'not test_real_localizer_one_execution'
```

The real tests automatically write native fixed Pulseq files. They use actual
ISMRMRD 1.14.2 and MRpro 0.261015 with analytic complex signals on one/eight
channels, not actual multi-coil Koma or scanner data. Compare the returned
volume to an independent direct Fourier adjoint from stored MRD samples and
trajectory with complex NRMSE < 2e-4, allowing only one global positive real
normalization (not phase or per-channel fitting). Odd/even matrices and
linear/centric order are included. In eight-channel tests, a small controlled
noninteger partition-trajectory deviation tests the actual trajectory path.

No dependency install, Koma worker, dispatcher, hardware, GUI or additional
source bundle is needed for these tests. The next phase must separately
implement/verify 3D source admission, real slab-selective GRE simulation,
worker label/provenance checks, publication/queue, and physical display.
