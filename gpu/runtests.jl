using CUDA
using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

CUDA.functional(true)
CUDA.allowscalar(false)

@testset "QuantumToolboxAddons CUDA extensions" begin
    include("dmrg.jl")
    include("../test/symmetry.jl")
    include("../test/mps_reference.jl")
    include("../test/excited.jl")
    include("../test/mpo_general.jl")
    include("../test/batched_ed.jl")
    include("../test/device.jl")
    include("device.jl")

    @testset "Matrix-free ED (CUDA)" begin
        @test !isnothing(Base.get_extension(QuantumToolboxAddons, :EDCUDAExt))
        rng = Xoshiro(42)
        for (L, down, s) in ((10, 5, 0.3), (12, 6, 0.65), (4, 0, 0.1))
            h = XXZChain(L, s; delta=-2.0)
            sec = spin_sector(L, down)
            a_cpu = sector_map(h, sec; device=:cpu)
            a_gpu = sector_map(h, sec; device=:gpu)
            v = randn(rng, length(sec))
            @test Array(a_gpu * CuVector(v)) ≈ a_cpu * v atol=1e-11
            nev = min(2, length(sec))
            e_cpu = low_energy(h; down, nev, device=:cpu, rng=Xoshiro(11)).energies
            e_gpu = low_energy(h; down, nev, device=:gpu, rng=Xoshiro(11)).energies
            @test e_gpu ≈ e_cpu atol=1e-10
        end

        # FP32 path on a larger sector (L=16, N=12870)
        h16 = XXZChain(16, 0.5; delta=-2.0)
        sec16 = spin_sector(16, 8)
        a_cpu32 = sector_map(h16, sec16; device=:cpu, precision=Float32)
        a_gpu32 = sector_map(h16, sec16; device=:gpu, precision=Float32)
        v32 = randn(rng, Float32, length(sec16))
        y_cpu32 = a_cpu32 * v32
        y_gpu32 = Array(a_gpu32 * CuVector(v32))
        @test maximum(abs, y_gpu32 .- y_cpu32) < 1e-4
        @test y_gpu32 ≈ y_cpu32 rtol=1e-5
    end
end
