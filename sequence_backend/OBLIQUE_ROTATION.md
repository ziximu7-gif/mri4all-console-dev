# Rigid FOV rotation, offline validation (Phase 4.3d1)

Reuse `common.geometry.ScanGeometry`, the 4.3c FOV position compiler and
`sequences.common.gradient_transform.transform_gradient_events`. The legacy
transform keeps its default path. Its new opt-in `preserve_trapezoids` mode
combines contributions with identical timing and rejects combinations that
would need arbitrary gradients. No waveform resampling, automatic gradient
scaling, or duration adjustment. The official PyPulseq constructor and
software system limits check the output, not T510 safety/calibration.

Input: an unpositioned-in-plane orthogonal selective GRE Soft Delay template
with signed right-handed encoding frame. The requested ScanGeometry frame
columns are the absolute logical read/phase/normal scanner directions. FOV
size and layer thickness stay unchanged. Let Q = R_target @ R_source.T.
First use the existing FOV compiler with Q.T @ requested_center in the
original frame; then transform every gradient vector with Q, and transform
the declared centre/frame. This preserves gradient/position dot products,
so the RF and ADC offsets must be unchanged in the rotated template. The
final signed file contains standard Pulseq RF, ADC, trapezoid, label and
Soft Delay events. MRI4ALLFOVFrameScanner (nine row-major numbers) and
MRI4ALLFOVCenterScannerM are independently checked geometry declarations,
not extra execution instructions. The existing library revalidates the
frame, RF carrier and ADC receiver reference after every materialization.

A rotated template carries the existing `passed_oblique_rf_adc_fov_offline`
audit status. This remains an offline validation result, not scan authorization.
Phase 4.3d2 admits it only with an explicit `oblique_water` CPU preview
request, after exact execution re-audit. The legacy central-slab and
orthogonal requests remain closed for rotated templates. The receiver and
MRpro numerical operator are unchanged. See OBLIQUE_QUEUE.md.

A source can be rotated only when each rotated physical axis in each block
is still exactly a single trapezoid. For example, a tilt around the read
axis works for the prior 16x16 test template; mixing read and phase
prephasers with different timing on the same axis does not. Arbitrary
waveform support and FOV resizing remain separate work, not approximations.
The output must still pass all previous timing, grid and RF checks. Some
mathematically valid rotations may be rejected by the file-precision and
existing timing tolerance. Both requested centre and its inverse-rotated
source coordinate must fit the current fixed-water diagnostic bounds.

CLI example for an axial source, a tilt around read by atan2(.6,.8), and an
absolute scanner XYZ centre of (5.3,-6.8,2.4) mm:

    uv run --locked python -m sequence_backend.oblique_rotation source.seq \
        --center-mm 5.3 -6.8 2.4 --frame 1 0 0 0 .8 -.6 0 .6 .8 \
        --output-dir new_rotated

The resulting template can be imported for editing. For the compiled oblique
CPU preview, select the explicit compiled oblique option in the launch dialog.
The 4.3d1 opt-in tests run the existing Julia worker directly and use the same
fixed phantom; no new Koma backend and no reconstruction phase ramp.

    uv run --locked pytest -vs tests/test_oblique_rotation.py
    MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_oblique_rotation.py -k real

Independent validation covers every serialized trapezoid knot, every ADC
sample and label, RF/ADC scalar parameters, Soft Delay ranges, re-signed
false frame/centre, rotated RF small-tip pointwise state on fixed spins,
and paired real Bloch signals with identical rotation/normal position and
with/without in-plane receiver offsets. Test angles are exact decimal 3-4-5
rotations; general 3-axis matched-trap combination is tested separately.
No assertion of arbitrary oblique clinical/hardware support is implied.
