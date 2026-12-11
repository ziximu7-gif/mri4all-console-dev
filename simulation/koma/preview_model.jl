# Shared physics model for the acquisition worker and runtime benchmark.
# Callers must load KomaMRI first. No hardware I/O or sequence generation.
using Random

const STRATIFIED_SEED = 20261204

function preview_phantom(sampling="lattice")
    sampling in ("lattice", "stratified") || error("Unknown phantom sampling")
    # Fixed, genuinely three-dimensional central brain slab. KomaMRI's native
    # brain3D grid is 0.5 mm; index 180 is the documented center. The selected
    # 13 source planes span z = -3 to +3 mm in the scanner frame. Do not fit the
    # phantom to the requested FOV. Keep a margin beyond the nominal 3 mm slice.
    # Subdivide each native z cell into two equally weighted isochromats. This
    # samples the through-plane spoiler at 0.25 mm instead of 0.5 mm. Use Koma's
    # own Phantom copy/concatenation API; no change to the Bloch solver.
    phantom_name = "brain_phantom3D central slab ss=4,4,1 z_subspins=2"
    base = brain_phantom3D(; ss=[4, 4, 1], start_end=[174, 186])
    lo, hi = copy(base), copy(base)
    lo.z .-= 0.125e-3
    hi.z .+= 0.125e-3
    lo.ρ .*= 0.5
    hi.ρ .*= 0.5
    if sampling == "stratified"
        # One antithetic pair per source voxel, with each spin still inside its
        # original 2 x 2 x 0.25 mm subcell. Tissue and density are untouched.
        # Fixed RNG and seed make this a reproducible diagnostic, not noise added
        # to an already generated image. Pair centroids are unchanged.
        rng = Random.Xoshiro(STRATIFIED_SEED)
        n = length(base)
        dx = (rand(rng, n) .- 0.5) .* 2e-3
        dy = (rand(rng, n) .- 0.5) .* 2e-3
        dz = (rand(rng, n) .- 0.5) .* 0.25e-3
        lo.x .+= dx; hi.x .-= dx
        lo.y .+= dy; hi.y .-= dy
        lo.z .+= dz; hi.z .-= dz
        phantom_name *= " stratified seed=20261204"
    end
    obj = lo + hi
    obj.name = "brain3D_central_slab"
    length(obj) == 2 * length(base) || error("Unexpected phantom isochromat count")
    return obj, phantom_name
end

function preview_system_and_parameters(; B0=1.5)
    isfinite(B0) && B0 > 0 || error("Scanner B0 must be finite and positive")
    sys = Scanner(; limits=HardwareLimits(B0=B0), receiver=UniformCoilSens())
    params = Dict{String,Any}("gpu" => false, "precision" => "f64", "return_type" => "mat",
        "Nthreads" => Threads.nthreads(), "Δt" => 250e-6, "Δt_rf" => 1e-6,
        "preserve_samples" => (:gradients, :rf_center))
    return sys, params
end
