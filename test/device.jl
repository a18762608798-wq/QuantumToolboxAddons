using LinearAlgebra, Random, Test
using QuantumToolboxAddons

@testset "Device selection on small workloads" begin
    h = XXZChain(4, 0.53)
    spin = spin_sector(4, 2)
    sym = symmetry_sector(4)
    row(word) = ((word, count_ones(word)),)
    H = Matrix(Diagonal(fill(2.0, length(spin))))
    H_batch = reshape(H, size(H)..., 1)
    coeffs = ones(1, 1)
    mpo = pauli_mpo(4, [("ZZII", 1.0), ("IIZZ", 0.5)])
    opts = (; chi=4, sweeps_fp32=0, sweeps_fp64=1, return_tensors=false)
    a = sector_map(h, sym; device=:cpu)

    cases = (
        (; kwargs...) -> sector_map(h, spin; kwargs...).sector.states,
        (; kwargs...) -> sector_map(h, sym; kwargs...).rowptr,
        (; kwargs...) -> project_operator(row, spin; kwargs...).rowptr,
        (; kwargs...) -> project_operator(row, sym; kwargs...).rowptr,
        (; kwargs...) -> project_operator(row, 4; kwargs...).rowptr,
        (; kwargs...) -> project_operator(H, sym; kwargs...).rowptr,
        (; kwargs...) -> low_energy(h; rng=Xoshiro(1), kwargs...).vectors[1],
        (; kwargs...) -> low_energy(h, sym; rng=Xoshiro(1), kwargs...).vectors[1],
        (; kwargs...) -> low_energy(a; rng=Xoshiro(1), kwargs...).vectors[1],
        (; kwargs...) -> low_energy(a, sym; rng=Xoshiro(1), kwargs...).vectors[1],
        (; kwargs...) -> batched_eigen(H_batch; kwargs...).values,
        (; kwargs...) -> batched_ed([H], coeffs; kwargs...).values,
        (; kwargs...) -> batched_dmrg(4, [0.3]; opts..., kwargs...).energies,
        (; kwargs...) -> batched_dmrg([mpo]; opts..., kwargs...).energies,
        (; kwargs...) -> batched_dmrg(mpo; opts..., kwargs...).energy,
        (; kwargs...) -> solve_dmrg(mpo; opts..., kwargs...).energy,
    )

    pkg = QuantumToolboxAddons
    ext = Base.get_extension(pkg, :EDCUDAExt)
    cuda_available = !isnothing(ext) && ext.is_functional()
    for run in cases
        @test run() ≈ run(; device=:cpu)
        @test run(; device=:auto) isa Union{Array,Number}
        @test_throws ArgumentError run(; device=:invalid)
        @test_throws ArgumentError run(; device="gpu")
        if !cuda_available
            @test_throws ArgumentError run(; device=:gpu)
        end
    end
    if !cuda_available
        @test isnothing(pkg._ed_backend(:auto; profitable=true))
        @test pkg._resolve_dmrg_backend(:auto, 16, 32, 32) isa pkg._DMRGCPU
        H_eligible = zeros(Float64, 16, 16, 128)
        @test batched_eigen(H_eligible) == batched_eigen(H_eligible; device=:cpu)
    end
end
