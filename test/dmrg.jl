using LinearAlgebra
using QuantumToolboxAddons
using Test

function dmrg_dense_hamiltonian(L, s; delta=-2.0)
    X = [0 1; 1 0]
    Y = [0 -im; im 0]
    Z = [1 0; 0 -1]
    identity = Matrix{Float64}(I, 2, 2)
    H = zeros(2^L, 2^L)
    for site in 1:L-1
        weight = isodd(site) ? 1 - s : s
        for (pauli, coupling) in ((X, exp(-delta)), (Y, exp(-delta)), (Z, exp(delta)))
            operators = [i in (site, site + 1) ? pauli : identity for i in 1:L]
            H .+= weight * coupling .* real.(reduce(kron, operators))
        end
    end
    return Symmetric(H)
end

function dmrg_dense_state(tensors, parameter)
    state = ones(1, 1)
    for A in reverse(tensors)
        left, _, right, _ = size(A)
        rphys = size(state, 2)
        prod = reshape(reshape(A[:, :, :, parameter], left * 2, right) * state, left, 2, rphys)
        state = reshape(permutedims(prod, (1, 3, 2)), left, 2 * rphys)
    end
    return vec(state)
end

@testset "Batched two-site DMRG (CPU)" begin
    params = [0.0, 0.23, 0.5, 1.0]
    delta = -2.0
    hamiltonians = [dmrg_dense_hamiltonian(6, s; delta) for s in params]
    exact = eigmin.(hamiltonians)
    mixed = batched_dmrg(6, params; chi=8, delta, batch_size=3)
    @test mixed.energies ≈ exact atol=1e-9
    @test mixed.time_fp32 > 0 && mixed.time_fp64 > 0
    @test size.(mixed.tensors) == [(1, 2, 2, 4), (2, 2, 4, 4), (4, 2, 8, 4),
                                   (8, 2, 4, 4), (4, 2, 2, 4), (2, 2, 1, 4)]
    @test all(A -> eltype(A) === Float64, mixed.tensors)
    for i in eachindex(params)
        state = dmrg_dense_state(mixed.tensors, i)
        @test norm(state) ≈ 1 atol=1e-12
        @test dot(state, hamiltonians[i] * state) ≈ mixed.energies[i] atol=1e-10
    end
    single_batch = batched_dmrg(6, params; chi=8, delta, return_tensors=false)
    @test single_batch.energies ≈ mixed.energies atol=1e-10
    @test single_batch.tensors === nothing

    fp32 = batched_dmrg(6, params; chi=8, delta, sweeps_fp32=2, sweeps_fp64=0)
    @test fp32.energies ≈ exact atol=5e-5
    @test all(A -> eltype(A) === Float32, fp32.tensors)
    @test fp32.time_fp64 == 0
    fp64 = batched_dmrg(5, [0.41, 1.0]; chi=4, delta=0.3, sweeps_fp32=0,
                      sweeps_fp64=4, krylov_dim=24)
    @test fp64.energies ≈ [eigmin(dmrg_dense_hamiltonian(5, s; delta=0.3)) for s in [0.41, 1.0]] atol=1e-9
    @test fp64.time_fp32 == 0

    truncated = batched_dmrg(6, [0.5]; chi=2)
    state = dmrg_dense_state(truncated.tensors, 1)
    @test truncated.energies[1] ≈ dot(state, hamiltonians[3] * state) atol=1e-10
    @test truncated.energies[1] >= exact[3]
    zero_chain = batched_dmrg(2, [1.0]; chi=1)
    @test zero_chain.energies == [0.0]
    @test norm(dmrg_dense_state(zero_chain.tensors, 1)) ≈ 1 atol=1e-12

    empty = batched_dmrg(4, Float64[]; chi=3)
    @test isempty(empty.energies)
    @test size(empty.tensors[2]) == (2, 2, 3, 0)

    dimer_biased = batched_dmrg(6, params; chi=8, delta, initial=:dimers, xbias=2.0, zpenalty=0.7)
    @test dimer_biased.energies ≈ exact atol=1e-9
    for i in eachindex(params)
        state = dmrg_dense_state(dimer_biased.tensors, i)
        @test norm(state) ≈ 1 atol=1e-12
        @test dot(state, hamiltonians[i] * state) ≈ dimer_biased.energies[i] atol=1e-10
    end
    ed_ref = [low_energy(XXZChain(6, s; delta)).energies[1] for s in params]
    @test dimer_biased.energies ≈ ed_ref atol=1e-9

    @test_throws ArgumentError batched_dmrg(1, [0.5])
    @test_throws ArgumentError batched_dmrg(2, [Inf])
    @test_throws ArgumentError batched_dmrg(2, [0.5]; sweeps_fp32=0, sweeps_fp64=0)
    @test_throws ArgumentError batched_dmrg(2, [0.5]; batch_size=0)
    @test_throws ArgumentError batched_dmrg(6, [0.5]; initial=:unknown)
    @test_throws ArgumentError batched_dmrg(5, [0.5]; initial=:dimers)
    @test_throws ArgumentError batched_dmrg(6, [0.5]; zpenalty=-0.1)
    @test_throws ArgumentError batched_dmrg(6, [0.5]; xbias=NaN)
end
