# Aligned Cartesian trajectory audit

Run in the official PyPulseq 1.5.0.post2 environment. Only trusted, fixed
Pulseq 1.5.0 files with excitation RF events and the already enabled label
extension subset are considered. No changes to the registry or source file.

The audit uses the library's `calculate_kspace()` at ADC sample centers and
checks every coordinate against an explicitly supplied encoded grid, allowing
either integer-centered or symmetric half-cell-centered readouts. The
logical-to-scanner axis permutation is assumed to be XYZ for this first
profile; signs of phase/partition label coordinates are observed, not guessed
patient directions. Reversing the comparison order on a negative readout is
only a mathematical check, not a change to execution or raw data.

Normal invocation requires a passed static reconstruction metadata profile.
For diagnostic fixtures only, both `--reference-matrix` and
`--reference-encoded-fov-m` may be specified using independent reference
information. These do not replace file Definitions or grant registry access.

`passed_grid_only` never means scan-ready or reconstruction-ready. The
experimental tolerance is 0.001 encoded grid cells per coordinate. Residuals
are reported in grid-cell units and cycles/m; actual coordinates are retained
by the library, not rounded. This version does not resolve REV semantics,
scanner/patient geometry, oversampling provenance, absolute timing, RF phase,
reconstruction or hardware approval. Existing metadata rules remain in force.

## Oriented single-plane grid (offline only)

The original aligned-grid report and its REV policy are retained exactly for
existing files and task snapshots. `audit_file()` also tries the oriented
single-plane profile when the aligned grid check cannot pass. It requires a
complete two-dimensional Cartesian grid, both read and phase dimensions at
least two, one partition, LIN coverage, PAR=0 and REV=0. In this profile the
positive read direction is defined by chronological ADC sample order, and the
positive phase direction by increasing LIN. An orthogonal Procrustes fit to
physical ADC samples and nominal grid coordinates estimates the two axes. The
third axis is their cross product. Both readout-center conventions are tried;
all original points must match the nominal grid in the fitted frame to the same
0.001 cell tolerance. No translation, unconstrained scale, shear, waveform
rotation, or signal correction is fitted or applied. A reported frame is a
label-conditioned encoding basis, not an independently prescribed orientation.

The new report stores the 3x3 `logical_to_scanner` matrix, with columns in
read/phase/normal order and rows in scanner X/Y/Z order. The scanner-space
normal alone does not determine the position or thickness of an RF-selected
slice. Those require independent waveform and prescription checks, together
with a fixed common 3D phantom before enabling multi-plane acquisition. The
new profile is `oriented_single_plane_cartesian_grid_v1`; the catalogue can
import and edit it, but the existing Koma CPU preview scheduler rejects it.
No new sequence format extensions are enabled. Existing saved protocols and
acquisitions use their old report format. The existing aligned 3D audit stays
unchanged; no generalized 3D volume acquisition is enabled in this increment.

Soft Delay TE measurement projects along the observed straight readout axis
for non-X readouts. For X-aligned readouts, the original calculation remains
unchanged to preserve existing serialization. Coronal/sagittal integration
fixtures are synthetic grid/timing checks, not clinical or slice-selection
sequence designs.
