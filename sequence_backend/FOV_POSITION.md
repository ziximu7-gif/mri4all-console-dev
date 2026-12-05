# Orthogonal FOV position (Phase 4.3c)

Scope: imported 1.5.0 selective single-echo Cartesian GRE with TE/TR Soft
Delay, fixed small-tip shared water phantom, unchanged signed orthogonal
encoding frame and encoded/recon FOV. This is a simulation-only geometry
compiler, not a scanner safety or patient-space certificate. No resizing,
oblique rotation, non-affine ADC modulation, ppm, hardware RX filtering or
T510 support is authorized here.

The existing `common.geometry.ScanGeometry` is the input. For this API the
box-local axes are the actual signed logical read/phase/normal frame from
the source audit; the local FOV must equal the existing recon FOV. GUI
planning can adapt its existing box/encoding geometry to this convention
later. Never assume legacy handedness matches a new imported execution.

`derive_fov_template(source, output, geometry)` reuses the 4.3a RF slice
positioning operation when the normal coordinate changes. For each ADC
readout it obtains the actual nominal physical k(t) from `load_adc_events`.
Let c be the in-plane component of the requested scanner centre. The
additional receiver phase is -2*pi*k(t) dot c. Fit its affine scalar ADC
frequency and phase using ADC-onset-relative dwell centres, and validate
every sample after serialization. The final phase is added to the existing
ADC phase (e.g. RF spoiling), not substituted. A source must have zero ADC
frequency and a consistent RF-centre-relative receiver phase (up to one
constant global phase). Already positioned templates, unknown definitions,
non-affine readouts, incompatible geometry and unverified reference phases
are rejected, not silently reset. Always derive a new position from the
unpositioned source (an RF-only shifted template is also allowed).

For geometry/provenance only, the signed template and every fixed execution
contain `MRI4ALLFOVCenterScannerM x y z` in scanner metres. The existing
library revalidates the actual signed execution at every materialization,
including any new TE/TR preset. Its validation.json carries the verified
`fov_position` report. The metadata is not an execution instruction and
never drives signal compensation. Validation independently compares every
ADC's frequency and relative phase to the declared centre and RF centre,
and independently verifies the RF carrier plane. It restricts the centre to
the fixed water bounds and the unambiguous half encoded FOV in-plane.

The usual shared-water queue request must match the RF plane. Acquisition
revalidates materialization, checks the exact execution and then runs the
existing Koma worker (4.3b). Only the `.seq` RF/ADC events affect the signal.
The existing MRD writer receives the verified full scanner centre, and
records it in each acquisition header (mm). The reconstruction validates
report/snapshot/header position and re-audits the actual execution; the
MRpro numerical kernel and raw signal are unchanged. No FOV correction is
applied by Raw2Ismrmrd or MRpro. Unmarked sequences retain the old path and
nonzero frequency is rejected without a verified position. For now the
normal shared-water simulation dialog is unchanged; choose the appropriate
scanner axis and RF normal coordinate of the compiled template. The full
position is determined by the file, not by the dialog.

Usage (the absolute X,Y,Z centre is in mm, not a relative move):

    uv run --locked python -m sequence_backend.fov_position /path/to/source.seq \
        --center-mm 8 -4 -8 --output-dir /path/to/new_positioned_directory

Import new_positioned_directory/template.seq into the existing Protocol
Browser, set TE/TR, create a draft and choose Shared 3D water. For the
example with an axial source, select scanner Z = -8 mm. No old templates,
existing execution snapshots, queue records or dependency locks are edited.
The derived template is a standard Pulseq file with an extra geometry
claim; no private phase-execution extension or duplicate reconstruction.

Tests:

    uv run --locked pytest -vs tests/test_fov_position.py
    QT_QPA_PLATFORM=offscreen MRI4ALL_TEST_KOMA=1 uv run --locked pytest -vs tests/test_fov_position.py -k real

The three real tests run a baseline worker and a positioned queue task per
plane, with identical RF spoiling and physical phantom. Compare the actual
received signal with the independent spatial-phase prediction, then check
MRD header coordinates, complex data, and MRpro's image against a direct
Fourier adjoint of the predicted signal. Existing unverified-frequency
rejection in test_koma_adc_receiver.py remains a regression requirement.

References: Pulseq TransformFOV (constant-gradient RF/ADC event positioning);
KomaMRI Issue #571 and Phase 4.3b ADC-onset half-dwell convention. See
simulation/koma/ADC_RECEIVER.md. The new implementation uses actual nominal
Pulseq k sample positions for this verified single-echo subset; it does not
port general MATLAB TransformFOV or the legacy reconstruction phase ramp.
