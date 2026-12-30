using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

@testset "Orthogonally penalized DMRG" begin
    device = isdefined(Main, :CUDA) ? :gpu : :cpu
    params = [0.27, 0.53, 0.82]
    for L in (8, 10, 12)
        # Use a magnetization penalty to select the S_z=0 ED reference.
        result = batched_dmrg(L, params; device, nstates=2, chi=1<<(L÷2), zpenalty=2.0,
                              sweeps_fp32=2, sweeps_fp64=4, krylov_dim=24,
                              batch_size=L == 8 ? 2 : nothing)
        exact = hcat([low_energy(XXZChain(L, s); nev=2, rng=Xoshiro(8)).energies for s in params]...)
        @test size(result.energies) == (2, length(params))
        @test maximum(abs, result.energies - exact) < 1e-8
        @test maximum(abs, diff(result.energies; dims=1) - diff(exact; dims=1)) < 1e-8
        @test maximum(result.overlaps[1, 2, :]) < 1e-6
        sec = spin_sector(L)
        rows = Int.(sec.states) .+ 1
        for (j, s) in enumerate(params)
            states = [dmrg_dense_state(t, j) for t in result.tensors]
            H = sector_map(XXZChain(L, s), sec)
            @test abs(dot(states...)) ≈ result.overlaps[1, 2, j] atol=1e-12
            for (m, state) in enumerate(states)
                v = state[rows]
                @test norm(v) ≈ 1 atol=1e-10
                @test dot(v, H*v) ≈ result.energies[m, j] atol=1e-10 rtol=0
            end
        end
    end

    # At L=2 the first two excited levels coincide and lie outside S_z=0.
    h = XXZChain(2, 0.3)
    result = batched_dmrg(2, [h.s]; device, nstates=3, chi=2, return_tensors=false)
    exact = sort([energy for down in 0:2
                  for energy in low_energy(h; down, nev=length(spin_sector(2, down))).energies])
    @test result.tensors === nothing
    @test maximum(abs, vec(result.energies) - exact[1:3]) < 1e-10
    @test maximum(abs, result.overlaps[:, :, 1] - I) < 1e-6
    @test_throws ArgumentError batched_dmrg(2, [0.3]; nstates=0)
    @test_throws ArgumentError batched_dmrg(2, [0.3]; nstates=5)
    @test_throws ArgumentError batched_dmrg(2, [0.3]; nstates=2, ortho_weight=0)
    single = batched_dmrg(2, [0.3]; device, nstates=1, chi=2, return_tensors=false)
    @test keys(single) == (:energies, :tensors, :time_fp32, :time_fp64)
    @test single.energies isa Vector{Float64}
end
