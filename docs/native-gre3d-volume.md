# Native GRE 3D volume profile (PyPulseqPP 0.0.58)

The only GRE 3D sequence generator is the upstream
`pypulseqpp.sequences.gre3D_sequence` from the pinned PyPulseqPP 0.0.58
package. MRI4ALL does not assemble RF, gradient, ADC or label events.

MRI4ALL supplies a constrained parameter preset and adds explicit encoding
and profile definitions to the generated upstream `Sequence` before the
PyPulseqPP writer serializes it. No event waveform is modified and no Pulseq
header is rewritten.

## Default preset

| Parameter | Default |
|---|---:|
| FOV X/Y/Z | 44 / 40 / 36 mm |
| Matrix X/Y/Z | 16 / 16 / 8 |
| Flip angle | 5 degrees |
| TE / TR | 10 / 30 ms |
| Readout bandwidth | 125 kHz |
| Readout oversampling | 1 |
| `ry` / `rz` | 1 / 1 |
| Partial Fourier X/Y/Z | 1 / 1 / 1 |
| Dummy repetitions | 0 |
| ACS Y/Z | 0 / 0 |
| Elliptical sampling | false |
| Wave amplitude | 0 |

Only this constrained full-Cartesian profile receives the MRI4ALL Native
volume marker. Other valid PyPulseqPP GRE 3D configurations remain offline
Native candidates and do not receive volume audit or queue admission.

## Observed label contract

- `LIN`: phase encoding, mapped to ISMRMRD `kspace_encode_step_1`.
- `PAR`: partition encoding, mapped to ISMRMRD `kspace_encode_step_2`.
- `SEG`: constant 1 for imaging readouts; the next MRD adapter stage maps it
to `idx.segment`.
- `IMA`: constant 0; the next MRD adapter stage preserves it in a documented
user field.
- `ONCE`: constant 0; retained in the ADC label sidecar and MRD provenance.

The audit requires exactly these five labels and the observed values. It does
not delete or reset active labels.

## Physical audit conventions

The upstream `LineReadout3D` produces symmetric ADC sample centres. For an
even readout matrix of 16, the normalized coordinates are
`[-7.5, -6.5, ..., 6.5, 7.5]`. The existing volume audit therefore uses the
explicit `symmetric_center` convention for this profile. It does not shift
gradients, snap coordinates, or relax `VOLUME_GRID_ATOL`.

PyPulseqPP writes Pulseq 1.5.1. The existing Native volume reader accepts 1.5.1
only when the explicit GRE 3D profile marker is present. Ordinary Imported
Pulseq remains on the existing official PyPulseq 1.5.0 reader path. The pinned
KomaMRI reader also implements Pulseq 1.5.1 parsing.

## Scope

This stage verifies official sequence generation, serialization, ADC labels,
physical Cartesian trajectory and RF/slab geometry. It does not authorize
scanner hardware, create raw data, schedule a ScanTask, or claim patient
geometry. The next stage extends the existing ISMRMRD writer's Native volume
label mapping and verifies MRpro import; it does not add another writer or
reconstruction algorithm.

## Extended-gradient audit support

The offline RF/slab audit accepts both trapezoid events and validated
piecewise-linear `GradEvent` waveforms. The slab selection/rephaser is
required to be constant over the complete RF support; readout extended
trapezoids are retained unchanged. This does not relax the RF geometry
check and does not rewrite, resample or snap gradient waveforms.
