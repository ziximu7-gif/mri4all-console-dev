# Offline RF slice geometry (Phase 4.2a)

The existing aligned and oriented Cartesian grid reports describe ADC encoding,
not an RF-selected slice. `slice_geometry` checks the final fixed Pulseq 1.5.0
execution against an independently supplied scanner-space signed unit normal
and signed plane offset. It requires explicit excitation RF, a real symmetric
RF envelope up to constant phase, a trapezoid flat top spanning the whole RF,
and one RF/ADC pair per Cartesian readout. Gradient amplitude is Hz/m; the
carrier-plane offset at zero off-resonance is `rf.freq_offset / dot(G, normal)`.
The independently verified ADC encoding normal and slice-select gradient must
be parallel to the prescribed normal; opposite polarity is allowed. All
excitations must use the same envelope and gradient. No sequence changes occur.

The small-tip spectrum is calculated from the actual RF envelope, including
sample hold, and reports the first symmetric half-power width. This is a
linear-excitation diagnostic relative to the carrier, NOT the design nominal
slice thickness, a finite-flip Bloch profile, or verification of off-resonance,
through-plane signal, or in-plane FOV position. The encoded extent normal to
the ADC plane is reported separately. The software comparison thresholds are
10 micrometres for plane offset and 1e-4 for sin of the angular mismatch; neither
is a hardware calibration tolerance. No acquisition admission is changed.

Example for an independently known central axial prescription:

```sh
uv run --locked python -m sequence_backend.slice_geometry \
    /path/to/seq/execution.seq --normal 0 0 1 --offset-mm 0
```

A report of `passed_offline_rf_geometry` is only a prerequisite for a future
shared 3D phantom and actual Koma Bloch slice-profile test. Existing axial
preview and oriented-offline rejection remain unchanged. Other RF families,
arbitrary gradients, multi-slice, full FOV translation, and hardware remain
out of scope. Use `tests/test_slice_geometry.py` for offline regression,
including a signed fixed selective GRE for each orthogonal plane and a
non-selective GRE that must be rejected. The numerical tests use an analytic
rectangular-pulse spectrum rather than fitting expected values to Koma output.
