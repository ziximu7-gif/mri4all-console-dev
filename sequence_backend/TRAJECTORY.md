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
