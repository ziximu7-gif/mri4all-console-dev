# Pulseq ADC receiver contract (Phase 4.3b)

The final signed execution.seq is the only source of ADC frequency/phase
instructions. Existing KomaMRI 0.15.0 simulate(mat) applies the constant ADC
phase (including the RF phase reference). The production Julia acquisition
worker completes only the missing frequency term before exporting samples.
Zero frequency preserves the original path exactly. No source package,
manifest, MRD writer, MRpro algorithm, trajectory, phantom, or queue protocol
is changed.

For zero ppm and no phase modulation shape, the receiver contract is
`output[j] = raw[j] * exp(-i*(phase + 2*pi*frequency*(j+0.5)*dwell))`, with
zero-based j relative to the beginning of each ADC event. Frequency is Hz,
phase is radians, dwell is seconds. The event delay within its block is NOT
added to this time. The sign is the existing Koma receiver convention; a
hardware client must establish its raw IQ convention independently.

References:
- https://github.com/JuliaHealth/KomaMRI.jl/issues/571 (event-relative time,
  ideal hardware-like oversampling/filtering vs. the initial phase-only fix)
- https://github.com/JuliaHealth/KomaMRI.jl/pull/815 (proposed frequency term;
  its times(adc) includes block-relative delay in Koma 0.15.0)
- https://github.com/JuliaHealth/KomaMRI.jl/blob/v0.15.0/KomaMRIBase/src/datatypes/sequence/ADC.jl
- https://github.com/pulseq/pulseq/blob/master/matlab/%2Bmr/%40TransformFOV/TransformFOV.m

This is the digital phase/frequency execution subset, not a simulation of
receiver filter/alias rejection or T510's RFSoC. Nonzero ppm and per-sample
ADC phase shapes remain rejected. The version and native phase behavior are
checked before completing frequency offsets, preventing an accidental
second correction after a dependency change. Do not upgrade Koma without
revalidating the adapter and the actual Bloch tests.

The low-level Koma worker now executes scalar nonzero frequency offsets.
`load_execution` parses them, and tests verify their serialization, exact
ADC/trajectory correspondence, actual complex receiver behavior and a known
in-plane shift. Phase 4.3c permits nonzero frequency only for a marked orthogonal RF/ADC
FOV centre independently verified from the signed execution. The ordinary
unmarked paths still reject nonzero frequency. The geometry claim is not
itself a phase instruction. See sequence_backend/FOV_POSITION.md. Do not
bypass these gates or add a second phase ramp in MRpro. Existing unmarked
phase-only preview behavior and slice-plane positioning are unchanged.

Run offline tests:

    uv run --locked pytest -vs tests/test_koma_adc_receiver.py

Then real tests (three worker launches: one baseline and two variants):

    MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_koma_adc_receiver.py -k real

The tests use the same fixed water phantom and previously validated axial
GRE fixture with nonzero ADC delay, and alter only scalar ADC offsets. Soft
Delay TE/TR is materialized by the existing library. The baseline and both
variants are independently interpreted by PyPulseq and Koma. A complex
signal comparison detects incorrect sign, missing/double demodulation,
wrong time origin, and unintended signal/trajectory changes. A test-only
FOV offset is generated from nominal physical k coordinates and the known
+8/-4 mm displacement; the actual received signal and Fourier adjoint must
agree without any added reconstruction correction. The test publishes
no MRD for unverified in-plane metadata, changes no historical task, and
never talks to scanner hardware.
