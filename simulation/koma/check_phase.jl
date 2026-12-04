# Reference GRE diagnostic only. No acquisition publication or sequence rewrite.
using KomaMRI
using SHA
using LinearAlgebra

length(ARGS) == 2 || error("Usage: check_phase.jl execution.seq expected_sha256")
VERSION == v"1.13.4" || error("Expected Julia 1.13.4")
pkgversion(KomaMRI) == v"0.15.0" || error("Expected KomaMRI 0.15.0")
source, expected_hash = ARGS
bytes2hex(sha256(read(source))) == expected_hash || error("Execution SHA256 mismatch")
seq = read_seq(source; verify_signature=true)
include(joinpath(@__DIR__, "preview_model.jl"))
sys, params = preview_system_and_parameters()
rf = [b for b in eachindex(seq.DUR) if is_RF_on(seq.RF[1,b])]
length(rf) >= 5 || error("Expected reference GRE with at least five repetitions")
# At scanner origin, linear gradients contribute no phase. These four isolated
# TRs must be the same single excitation/readout except for common RF/ADC phase.
# Each call starts at equilibrium; this does not test residual coherence.
obj = Phantom(x=[0.0], y=[0.0], z=[0.0], T1=[1.0], T2=[0.08], T2s=[0.08])
reference = nothing
for i in 1:4
    tr = seq[rf[i]:(rf[i+1]-1)]
    adc = findall(a -> a.N > 0, tr.ADC)
    length(adc) == 1 || error("Expected one ADC per reference repetition")
    phase = tr.ADC[only(adc)].ϕ
    signal = vec(simulate(copy(obj), tr, sys; sim_params=params, verbose=false))
    all(isfinite, signal) && norm(signal) > 0 || error("Invalid single-spin signal")
    if i == 1
        global reference = signal
    end
    length(signal) == length(reference) || error("Reference readout length mismatch")
    relative_error = norm(signal - reference) / norm(reference)
    println("TR=", i, " ADC_phase_rad=", phase, " phase_invariance_nrmse=", relative_error)
    relative_error < 1e-4 || error("Single-spin RF/ADC phase invariance failed")
end
bytes2hex(sha256(read(source))) == expected_hash || error("Execution changed")
println("PHASE INVARIANCE PASSED (isolated equilibrium repetitions only)")
