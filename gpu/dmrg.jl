using CUDA
using LinearAlgebra
using QuantumToolboxAddons
using Test

CUDA.functional() || error("a functional CUDA device is required")
CUDA.allowscalar(false)

@testset "Batched two-site DMRG (CUDA)" begin
    params = [0.0, 0.23, 0.5, 1.0]
    settings = (; chi=8, sweeps_fp32=2, sweeps_fp64=2, seed=42)
    cpu = batched_dmrg(6, params; device=:cpu, settings...)
    gpu = batched_dmrg(6, params; device=:gpu, settings...)
    @test gpu.energies ≈ cpu.energies atol=1e-9
    @test gpu.energies[[1, 4]] ≈ -(2exp(2) + exp(-2)) .* [3, 2] atol=1e-9
    @test size.(gpu.tensors) == size.(cpu.tensors)
    @test all(A -> A isa Array{Float64,4}, gpu.tensors)
    @test gpu.time_fp32 > 0 && gpu.time_fp64 > 0

    fp32 = batched_dmrg(6, params; device=:gpu, chi=8, sweeps_fp32=2,
                       sweeps_fp64=0, batch_size=3)
    @test fp32.energies ≈ cpu.energies atol=5e-5
    @test all(A -> A isa Array{Float32,4}, fp32.tensors)

    flat = batched_dmrg(2, [1.0, 0.5]; device=:gpu, chi=2, return_tensors=false)
    @test flat.energies ≈ [0.0, -(2exp(2) + exp(-2)) / 2] atol=1e-10
    @test flat.tensors === nothing

    if "--long" in ARGS
        params32 = [0.2, 0.5]
        options = (; chi=32, sweeps_fp32=2, sweeps_fp64=2, return_tensors=false)
        chain_cpu = batched_dmrg(32, params32; device=:cpu, options...)
        chain_gpu = batched_dmrg(32, params32; device=:gpu, options...)
        @test chain_gpu.energies ≈ chain_cpu.energies atol=2e-4 rtol=0
        @info "L=32 CPU and CUDA" cpu=chain_cpu.energies gpu=chain_gpu.energies
    end
end
