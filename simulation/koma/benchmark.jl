# Runtime estimate only. No acquisition files, no scanner I/O.
using KomaMRI
using SHA
using Printf

length(ARGS) == 2 || error("Usage: benchmark.jl execution.seq expected_sha256")
VERSION == v"1.13.4" || error("Expected Julia 1.13.4")
pkgversion(KomaMRI) == v"0.15.0" || error("Expected KomaMRI 0.15.0")
source, expected_hash = ARGS
bytes2hex(sha256(read(source))) == expected_hash || error("Execution SHA256 mismatch")
seq = read_seq(source; verify_signature=true)
include(joinpath(@__DIR__, "preview_model.jl"))
obj, phantom_name = preview_phantom()
sys, params = preview_system_and_parameters()

# First four complete repetitions (including the post-ADC delays/spoilers).
# This is a prefix of the verified sequence, not a new scan protocol.
active_rf = [b for b in eachindex(seq.DUR) if is_RF_on(seq.RF[1, b])]
active_adc = findall(a -> a.N > 0, seq.ADC)
length(active_rf) == length(active_adc) >= 5 || error("Expected at least five RF/ADC repetitions")
prefix = seq[1:(active_rf[5] - 1)]
count(a -> a.N > 0, prefix.ADC) == 4 || error("Unexpected benchmark prefix ADC count")
println("BENCHMARK ONLY; NOT ACQUISITION DATA")
println("phantom=", phantom_name)
println("spins=", length(obj), " threads=", Threads.nthreads())
println("full_readouts=", length(active_adc), " benchmark_readouts=4")
println("full_duration_s=", dur(seq), " prefix_duration_s=", dur(prefix))
flush(stdout)

# Warm the same compiled simulation path using a small spin subset.
# Warm-up is not part of the extrapolation.
warm = obj[1:min(128, length(obj))]
warm_s = @elapsed simulate(warm, prefix, sys; sim_params=params, verbose=false)
@printf("warmup_wall_s=%.3f\n", warm_s)
flush(stdout)
GC.gc()
local_signal = nothing
elapsed = @elapsed local_signal = simulate(obj, prefix, sys; sim_params=params, verbose=true)
length(local_signal) == sum(prefix.ADC.N) || error("Benchmark ADC sample mismatch")
all(isfinite, local_signal) || error("Benchmark returned non-finite signal")
bytes2hex(sha256(read(source))) == expected_hash || error("Execution changed during benchmark")
@printf("benchmark_wall_s=%.3f\n", elapsed)
@printf("estimated_full_simulation_wall_s=%.3f\n", elapsed * length(active_adc) / 4)
println("Estimate excludes Julia startup, full-sequence setup, MRD IO and reconstruction.")
println("BENCHMARK PASSED")
