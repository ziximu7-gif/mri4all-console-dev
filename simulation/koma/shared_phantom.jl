# Fixed scanner-coordinate test volume for geometry validation.
# Callers load KomaMRI first. No scan prescription is accepted here.
const SHARED_PHANTOM_NAME = "fixed_water_xyz_v1"

function shared_phantom()
    x, y, z, rho = Float64[], Float64[], Float64[], Float64[]
    # Integer millimetres define a reproducible rectangular 2 mm lattice.
    # Keep x fastest, then y, then z; no orientation-dependent resampling.
    for iz in -16:2:16, iy in -18:2:18, ix in -20:2:20
        density = 1.0
        if (ix+8)^2 + (iy-6)^2 + (iz-4)^2 <= 3^2
            density = 1.4
        elseif (ix-8)^2 + (iy+6)^2 + (iz+4)^2 <= 4^2
            density = 0.6
        end
        push!(x, ix * 1e-3)
        push!(y, iy * 1e-3)
        push!(z, iz * 1e-3)
        push!(rho, density)
    end
    n = length(x)
    n == 6783 || error("Unexpected fixed phantom dimensions")
    # Equal voxel volumes: rho is relative density weight, not calibrated PD.
    return Phantom(; name=SHARED_PHANTOM_NAME, x=x, y=y, z=z,
        ρ=rho, T1=fill(1.2,n), T2=fill(0.12,n), T2s=fill(0.12,n), Δw=zeros(n))
end
