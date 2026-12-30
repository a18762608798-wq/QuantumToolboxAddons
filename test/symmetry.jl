using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

function symmetry_dense(a)
    n = size(a)[1]
    basis = Matrix{Float64}(I, n, n)
    return stack(a * collect(v) for v in eachcol(basis))
end

@testset "Spin-flip and reflection sectors" begin
    @test_throws ArgumentError symmetry_sector(5)
    @test_throws ArgumentError symmetry_sector(6; z2=0)
    @test_throws ArgumentError symmetry_sector(6; refl=2)
    @test_throws DimensionMismatch sector_map(XXZChain(8, 0.5), symmetry_sector(6))
    empty = symmetry_sector(2; z2=1, refl=-1)
    @test isempty(sector_map(XXZChain(2, 0.5), empty) * Float64[])
    @test_throws ArgumentError low_energy(XXZChain(2, 0.5), empty)

    for L in (6, 8, 10, 12)
        h = XXZChain(L, 0.63)
        full = spin_sector(L)
        H = symmetry_dense(sector_map(h, full))
        lookup = Dict(word => i for (i, word) in enumerate(full.states))
        flip = [lookup[word ⊻ ((1 << L)-1)] for word in full.states]
        reflection = [lookup[parse(UInt64, reverse(bitstring(word)[end-L+1:end]); base=2)]
                      for word in full.states]
        cpu_spectrum, gpu_spectrum = Float64[], Float64[]
        for z2 in (-1, 1), refl in (-1, 1)
            sec = symmetry_sector(L; z2, refl)
            Q = zeros(length(full), length(sec))
            for (i, j) in enumerate(sec.membership)
                iszero(j) || (Q[i, abs(j)] = sign(j) / sqrt(sec.orbit_sizes[abs(j)]))
            end
            @test Q' * Q ≈ I atol=1e-14
            @test Q[flip, :] == z2 * Q
            @test Q[reflection, :] == refl * Q
            a = sector_map(h, sec)
            projected = symmetry_dense(a)
            @test maximum(abs, H*Q - Q*projected) < 1e-12
            nev = min(4, length(sec))
            exact = eigvals(Symmetric(Q' * H * Q))[1:nev]
            cpu = low_energy(h, sec; nev, rng=Xoshiro(412))
            @test maximum(abs, cpu.energies - exact) < 1e-11
            @test maximum(cpu.residuals) < 1e-10
            append!(cpu_spectrum, cpu.energies)
            if isdefined(Main, :CUDA)
                gpu = low_energy(h, sec; nev, device=:gpu, rng=Xoshiro(412))
                @test maximum(abs, gpu.energies - cpu.energies) < 1e-10
                @test maximum(gpu.residuals) < 1e-10
                @test all(v -> v isa CuVector, gpu.vectors)
                v = randn(Xoshiro(21), ComplexF64, length(sec))
                @test maximum(abs, Array(sector_map(h, sec; device=:gpu) * CuVector(v)) - a*v) < 1e-11
                append!(gpu_spectrum, gpu.energies)
            end
        end
        exact_low = eigvals(Symmetric(H))[1:4]
        @test maximum(abs, sort!(cpu_spectrum)[1:4] - exact_low) < 1e-11
        if isdefined(Main, :CUDA)
            @test maximum(abs, sort!(gpu_spectrum)[1:4] - exact_low) < 1e-10
        end
    end

    h = XXZChain(8, 0.0)
    sec = symmetry_sector(8)
    exact = eigvals(Symmetric(symmetry_dense(sector_map(h, sec))))[1:4]
    for device in (isdefined(Main, :CUDA) ? (:cpu, :gpu) : (:cpu,))
        res = low_energy(h, sec; nev=4, device, rng=Xoshiro(22))
        @test maximum(abs, res.energies - exact) < 1e-11
    end
end
