using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

function ed_dense_xxz(h::XXZChain)
    X = [0.0 1.0; 1.0 0.0]
    Y = [0.0 -im; im 0.0]
    Z = [1.0 0.0; 0.0 -1.0]
    I2 = Matrix{Float64}(I, 2, 2)
    H = zeros(Float64, 1 << h.L, 1 << h.L)
    xy = exp(-h.delta)
    zz = exp(h.delta)
    for j in 1:(h.L - 1)
        w = isodd(j) ? (1.0 - h.s) : h.s
        for (op, c) in ((X, xy), (Y, xy), (Z, zz))
            factors = [site in (j, j + 1) ? op : I2 for site in 1:h.L]
            H .+= (w * c) .* real.(reduce(kron, factors))
        end
    end
    return Symmetric(H)
end

function ed_dense_tfim(L::Int; J::Real=1.0, field::Real=1.0)
    X = [0.0 1.0; 1.0 0.0]
    Z = [1.0 0.0; 0.0 -1.0]
    I2 = Matrix{Float64}(I, 2, 2)
    H = zeros(Float64, 1 << L, 1 << L)
    for j in 1:(L - 1)
        factors = [site in (j, j + 1) ? X : I2 for site in 1:L]
        H .-= Float64(J) .* reduce(kron, factors)
    end
    for j in 1:L
        factors = [site == j ? Z : I2 for site in 1:L]
        H .-= Float64(field) .* reduce(kron, factors)
    end
    return Symmetric(H)
end

@testset "Matrix-free ED and analytic benchmarks" begin
    @testset "XXZChain & SpinSector validation" begin
        @test_throws ArgumentError XXZChain(1, 0.5)
        @test_throws ArgumentError XXZChain(63, 0.5)
        @test_throws ArgumentError XXZChain(4, NaN)
        @test_throws ArgumentError spin_sector(4, -1)
        @test_throws ArgumentError spin_sector(4, 5)
        @test_throws ArgumentError spin_sector(10, 5; max_states=10)

        sec = spin_sector(6, 3)
        @test length(sec) == binomial(6, 3)
        @test length(unique(sec.states)) == length(sec)
        @test all(x -> count_ones(x) == 3, sec.states)
        @test_throws ArgumentError sector_map(XXZChain(6, 0.3), sec; device=:unknown)
        @test_throws ArgumentError sector_map(XXZChain(6, 0.3), sec; precision=Float16)
        if isnothing(Base.get_extension(QuantumToolboxAddons, :EDCUDAExt))
            @test_throws ArgumentError sector_map(XXZChain(6, 0.3), sec; device=:gpu)
        end
    end

    @testset "SectorMap exact dense equivalence" begin
        rng = Xoshiro(123)
        for (h, downs) in ((XXZChain(5, 0.23; delta=-1.2), (1, 2)),
                           (XXZChain(8, 0.37; delta=-1.5), (0, 2, 4, 8)))
            H_full = ed_dense_xxz(h)
            for down in downs
                sec = spin_sector(h.L, down)
                idx = Int.(sec.states) .+ 1
                H_sec = H_full[idx, idx]
                a = sector_map(h, sec)
                @test size(a) == (length(sec), length(sec))
                v = randn(rng, length(sec))
                @test a * v ≈ H_sec * v atol=1e-12
                if length(sec) >= 2
                    res = low_energy(h; down, nev=2, rng=Xoshiro(7))
                    vals = eigvals(Symmetric(H_sec))
                    @test res.energies ≈ vals[1:2] atol=1e-10
                    @test all(r -> r < 1e-10, res.residuals)
                else
                    res = low_energy(h; down, nev=1, rng=Xoshiro(7))
                    @test res.energies[1] ≈ H_sec[1, 1] atol=1e-12
                end
            end
        end
    end

    @testset "Threaded SectorMap (L=18, N=48620)" begin
        h = XXZChain(18, 0.42; delta=-2.0)
        sec = spin_sector(18, 9)
        @test length(sec) == 48620
        a = sector_map(h, sec)
        rng = Xoshiro(99)
        u = randn(rng, length(sec))
        v = randn(rng, length(sec))
        au = a * u
        av = a * v
        # Hermiticity check across multithreaded path
        @test dot(u, av) ≈ dot(au, v) atol=1e-10
        # Confirm low allocation overhead (only output vector + small thread task metadata)
        alloc = @allocated a * u
        @test alloc < sizeof(au) + 64 * 1024
    end

    @testset "Transverse-field Ising analytic ground energy" begin
        for L in 1:7
            for (J, field) in ((1.0, 1.0), (0.7, 1.3), (1.8, 0.25), (0.0, 0.9))
                exact = eigmin(ed_dense_tfim(L; J, field))
                @test ising_ground_energy(L; J, field) ≈ exact atol=1e-12
            end
        end
        @test_throws ArgumentError ising_ground_energy(0)
        @test_throws ArgumentError ising_ground_energy(4; J=Inf)
    end
end
