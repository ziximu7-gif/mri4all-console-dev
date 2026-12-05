# Offline RF selection diagnostic: no ADC acquisition or MRD publication.
using KomaMRI
using DelimitedFiles
using SHA

length(ARGS) >= 3 && isodd(length(ARGS)) ||
    error("Usage: check_slice_profile.jl empty_output_dir execution.seq sha256 [execution.seq sha256 ...]")
VERSION == v"1.13.4" || error("Expected Julia 1.13.4")
pkgversion(KomaMRI) == v"0.15.0" || error("Expected KomaMRI 0.15.0")
output = ARGS[1]
isdir(output) && isempty(readdir(output)) || error("Expected an existing empty output directory")
include(joinpath(@__DIR__, "shared_phantom.jl"))
include(joinpath(@__DIR__, "preview_model.jl"))
obj = shared_phantom()
spins_path = joinpath(output, "phantom_spins.tsv")
writedlm(spins_path, hcat(obj.x,obj.y,obj.z,obj.ρ,obj.T1,obj.T2,obj.T2s,obj.Δw), '\t')
phantom_hash = bytes2hex(sha256(read(spins_path)))
sys, params = preview_system_and_parameters()
params["return_type"] = "state"

for i in 1:((length(ARGS)-1) ÷ 2)
    source, expected_hash = ARGS[2*i:2*i+1]
    bytes2hex(sha256(read(source))) == expected_hash || error("Execution SHA256 mismatch")
    seq = read_seq(source; verify_signature=true)
    size(seq.RF,1) == 1 || error("Expected one RF transmit channel")
    rf_ids = [b for b in eachindex(seq.DUR) if is_RF_on(seq.RF[1,b])]
    isempty(rf_ids) && error("No RF excitation found")
    b = first(rf_ids)
    seq.ADC[b].N == 0 || error("First RF block contains ADC")
    # Every case starts in equilibrium with the same physical spin coordinates.
    # Simulate the actual first RF block including the gradient ramps; this is
    # not a full GRE repetition or steady-state acquisition.
    segment = seq[b:b]
    state = simulate(copy(obj), segment, sys; sim_params=params, verbose=true)
    length(state.xy) == length(state.z) == length(obj) || error("Spin state count mismatch")
    all(isfinite,state.xy) && all(isfinite,state.z) || error("Non-finite magnetization")
    bytes2hex(sha256(read(source))) == expected_hash || error("Execution changed during simulation")
    bytes2hex(sha256(read(spins_path))) == phantom_hash || error("Phantom table changed")
    prefix = joinpath(output, "profile_$(i)")
    writedlm(prefix * ".tsv", hcat(obj.x,obj.y,obj.z,real(state.xy),imag(state.xy),state.z), '\t')
    open(prefix * ".info", "w") do io
        println(io, expected_hash)
        println(io, b)
        println(io, Threads.nthreads())
        println(io, dur(segment))
        println(io, SHARED_PHANTOM_NAME)
        println(io, phantom_hash)
    end
end
