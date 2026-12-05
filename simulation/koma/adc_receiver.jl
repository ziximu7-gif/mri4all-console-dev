# Pulseq ADC receiver compatibility for the pinned KomaMRI 0.15.0 only.
# Koma's simulate(..., return_type="mat") already applies exp(-im*adc.ϕ).
# Complete ONLY the missing frequency term before exporting signal. Do not
# reinterpret FOV, rotate the phantom, change the trajectory, or demodulate twice.
# Ref: KomaMRI #571 (ADC-local time), #815 (frequency term), Pulseq TransformFOV.
function complete_adc_frequency_offset!(signal, seq)
    pkgversion(KomaMRI) == v"0.15.0" || error("Review ADC compatibility for this KomaMRI version")
    length(signal) == sum(a.N for a in seq.ADC) || error("ADC receiver sample count mismatch")
    active = [a for a in seq.ADC if a.N > 0]
    all(a -> isfinite(a.Δf) && isfinite(a.ϕ), active) || error("Non-finite ADC offsets")
    # Exactly preserve the old path, including its ComplexF32 phase factor,
    # when every frequency is zero.
    all(a -> iszero(a.Δf), active) && return signal

    # Fail closed if a locally modified Koma already applies frequency.
    # In v0.15.0, this native vector consists of constant per-event factors.
    native = get_adc_phase_compensation(seq)
    length(native) == length(signal) || error("Native ADC compensation length mismatch")
    i = 1
    frequency_events = 0
    for a in active
        n = a.N
        expected_native = ComplexF32(cis(-Float64(a.ϕ)))
        all(z -> abs(z - expected_native) <= 2e-7, @view(native[i:i+n-1])) ||
            error("Koma native ADC compensation changed; refusing possible double demodulation")
        if !iszero(a.Δf)
            n >= 2 || error("Nonzero ADC frequency requires at least two samples")
            dt = a.T / (n - 1)
            isfinite(dt) && dt > 0 || error("Invalid ADC dwell for frequency demodulation")
            # Pulseq ADC samples are at dwell midpoints, relative to ADC onset.
            # Koma's parsed a.delay already includes half a dwell; times(a)
            # includes the block-relative delay, which must NOT enter the phase.
            for j in 1:n
                tau = (j - 0.5) * dt
                theta = -2π * a.Δf * tau
                isfinite(theta) || error("Non-finite ADC frequency phase")
                signal[i+j-1] *= cis(theta)
            end
            frequency_events += 1
        end
        i += n
    end
    i == length(signal)+1 || error("ADC receiver event accounting mismatch")
    @info "Pulseq ADC receiver frequency term completed" frequency_events time_reference="ADC onset; dwell midpoint"
    return signal
end
