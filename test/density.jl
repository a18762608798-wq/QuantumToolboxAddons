using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

function density_entropy(rho)
    probs = filter(>(1e-14), eigvals(Hermitian(rho)))
    return -sum(p -> p * log2(p), probs)
end

@testset "Reduced density matrices" begin
    bell = [1, 0, 0, im] / sqrt(2)
    @test reduced_density_matrix(bell, [1]) ≈ I / 2
    @test reduced_density_matrix(bell, [1, 2]) ≈ bell * bell'
    @test density_entropy(reduced_density_matrix(bell, [2])) ≈ 1
    ghz = [1, 0, 0, 0, 0, 0, 0, 1] / sqrt(2)
    @test density_entropy(reduced_density_matrix(ghz, [3, 1])) ≈ 1
    singlet = [0, 1, -1, 0] / sqrt(2)
    dimers = kron(singlet, singlet)
    @test density_entropy(reduced_density_matrix(dimers, [1, 2])) ≈ 0 atol=1e-14
    @test density_entropy(reduced_density_matrix(dimers, [1, 3])) ≈ 2
    @test reduced_density_matrix([0, 1, 0, 0], [2, 1]) == Diagonal([0, 0, 1, 0])
    @test reduced_density_matrix(2bell, Int[]) ≈ fill(4, 1, 1)
    @test reduced_density_matrix([1.0], Int[]) == fill(1.0, 1, 1)
    @test_throws DimensionMismatch reduced_density_matrix([1, 0, 0], [1])
    @test_throws DimensionMismatch reduced_density_matrix(bell, [1]; L=3)
    @test_throws DimensionMismatch reduced_density_matrix(bell, spin_sector(4), [1])
    @test_throws ArgumentError reduced_density_matrix(bell, [2, 2])
    @test_throws ArgumentError reduced_density_matrix(bell, [0])

    sec = spin_sector(6, 2)
    v = normalize!(randn(Xoshiro(17), ComplexF64, length(sec)))
    full = zeros(ComplexF64, 64)
    full[Int.(sec.states) .+ 1] .= v
    for kept in (Int[], [1], [6, 2, 3], [6, 5, 4, 3, 2, 1])
        rho = reduced_density_matrix(full, kept)
        reduced = reduced_density_matrix(v, sec, kept)
        @test reduced ≈ rho atol=1e-14
        @test ishermitian(reduced)
        @test tr(reduced) ≈ 1 atol=1e-14
        @test eigmin(Hermitian(reduced)) >= -1e-14
    end
end
