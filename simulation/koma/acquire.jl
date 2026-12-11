# CPU-only, pinned KomaMRI acquisition worker. No sequence generation here.
using KomaMRI
using DelimitedFiles
using SHA

length(ARGS) in (3, 4, 5) || error("Usage: acquire.jl execution.seq output_directory expected_sha256 [sampling] [legacy_b0_tesla]")
VERSION == v"1.13.4" || error("Expected Julia 1.13.4")
pkgversion(KomaMRI) == v"0.15.0" || error("Expected KomaMRI 0.15.0")
source, output, expected_hash = ARGS[1:3]
sampling = length(ARGS) >= 4 ? ARGS[4] : "lattice"
b0_tesla = length(ARGS) == 5 ? parse(Float64, ARGS[5]) : 1.5
isfinite(b0_tesla) && b0_tesla > 0 || error("Invalid scanner B0")
length(ARGS) == 5 && sampling != "legacy" && error("Explicit B0 is only supported for Legacy Pulseq")
bytes2hex(sha256(read(source))) == expected_hash || error("Execution SHA256 mismatch")
# Existing Native/preview profiles retain Pulseq signature verification. The
# Legacy path is bound to the exact caller-provided SHA256 before and after
# simulation, so unsigned but otherwise supported external Pulseq is allowed.
seq = read_seq(source; verify_signature=(sampling != "legacy"))
_, k = get_kspace(seq)  # physical scanner XYZ, cycles/m
sampling_times = get_adc_sampling_times(seq)
starts = get_block_start_times(seq)
# get_block_start_times may include the end of the sequence; only index blocks.
active_adc = findall(a -> a.N > 0, seq.ADC)
size(seq.RF, 1) == 1 || error("Only single RF transmit channel supported")
active_rf = [b for b in eachindex(seq.DUR) if is_RF_on(seq.RF[1, b])]
# Use the actual events, not reconstructed timing from sequence definitions.
labels = get_labels(seq)
length(active_adc) > 0 || error("Pulseq execution contains no ADC events")
all(seq.ADC[b].N >= 2 for b in active_adc) ||
    error("Legacy Koma requires at least two samples per ADC event")
label_names = (:LIN, :PAR, :SLC, :SEG, :REP, :AVG, :SET, :ECO, :PHS,
    :NAV, :REV, :SMS, :REF, :IMA, :NOISE, :PMC, :NOR, :ACS, :LAST, :FIRST, :HP)
label_value(label, name) = hasproperty(label, name) ? Float64(getproperty(label, name)) : 0.0
adc_rows = reduce(vcat, [reshape(Float64[b, seq.ADC[b].N,
    seq.ADC[b].T / (seq.ADC[b].N - 1), seq.ADC[b].Δf, seq.ADC[b].ϕ,
    label_value(labels[b], :LIN)], 1, 6) for b in active_adc])
rf_rows = isempty(active_rf) ? zeros(Float64, 0, 2) :
    reduce(vcat, [reshape(Float64[b, starts[b] + seq.RF[1, b].delay + seq.RF[1, b].center], 1, 2)
        for b in active_rf])
adc_label_rows = reduce(vcat, [reshape(vcat(Float64[b],
    [label_value(labels[b], name) for name in label_names]), 1, length(label_names) + 1)
    for b in active_adc])
# Share the exact same physics model with benchmark.jl.
include(joinpath(@__DIR__, "preview_model.jl"))
if sampling in ("shared_water", "volume_water")
    include(joinpath(@__DIR__, "shared_phantom.jl"))
    obj, phantom_name = shared_phantom(), SHARED_PHANTOM_NAME
elseif sampling == "legacy"
    # The first generic Legacy adapter uses the pinned lattice brain phantom;
    # this is a simulation model, not patient geometry or a hardware calibration.
    obj, phantom_name = preview_phantom("lattice")
else
    obj, phantom_name = preview_phantom(sampling)
end
@info "Fixed scanner-space phantom" spins=length(obj) z_min=minimum(obj.z) z_max=maximum(obj.z)
# Keep the actual initial spin distribution for image-quality diagnosis.
writedlm(joinpath(output, "phantom_spins.tsv"),
    hcat(obj.x, obj.y, obj.z, obj.ρ, obj.T1, obj.T2, obj.T2s, obj.Δw), '\t')
sys, params = preview_system_and_parameters(B0=b0_tesla)
include(joinpath(@__DIR__, "adc_receiver.jl"))
signal = vec(simulate(obj, seq, sys; sim_params=params, verbose=true))
complete_adc_frequency_offset!(signal, seq)
length(signal) == length(sampling_times) == size(k, 1) || error("ADC sample count mismatch")
size(k, 2) == 3 || error("Expected scanner XYZ coordinates")
all(isfinite, signal) && all(isfinite, k) && all(isfinite, sampling_times) || error("Non-finite simulation output")
bytes2hex(sha256(read(source))) == expected_hash || error("Execution changed during simulation")
writedlm(joinpath(output, "adc_samples.tsv"), hcat(sampling_times, k, real(signal), imag(signal)), '\t')
writedlm(joinpath(output, "adc_events.tsv"), adc_rows, '\t')
writedlm(joinpath(output, "adc_slices.tsv"), hcat(active_adc,
    [label_value(labels[b], :SLC) for b in active_adc]), '\t')
writedlm(joinpath(output, "adc_labels.tsv"), adc_label_rows, '\t')
# Keep old TSVs unchanged; the explicit volume mode additionally verifies PAR.
if sampling == "volume_water"
    writedlm(joinpath(output, "adc_partitions.tsv"), hcat(active_adc, [labels[b].PAR for b in active_adc]), '\t')
end
writedlm(joinpath(output, "rf_centers.tsv"), rf_rows, '\t')
open(joinpath(output, "koma_info.txt"), "w") do io
    println(io, expected_hash)
    println(io, length(obj))
    println(io, Threads.nthreads())
    println(io, dur(seq))
    println(io, phantom_name)
end
