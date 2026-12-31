@testset "CPU defaults with functional CUDA" begin
    pkg = QuantumToolboxAddons
    ed = Base.get_extension(pkg, :EDCUDAExt)
    dmrg = Base.get_extension(pkg, :DMRGCUDAExt)
    @test ed.is_functional()
    @test dmrg.is_functional()
    @test isnothing(pkg._ed_backend(:auto))
    @test pkg._ed_backend(:gpu) === ed
    @test pkg._resolve_dmrg_backend(:auto) isa pkg._DMRGCPU
    @test pkg._resolve_dmrg_backend(:gpu) isa dmrg._DMRGGPU

    @testset "Matrix-free and CSR ED" begin
        rng = Xoshiro(52)
        h = XXZChain(18, 0.53)
        gpu = sector_map(h; device=:gpu)
        @test gpu.sector.states isa CuVector
        v = randn(rng, size(gpu)[1])
        @test Array(gpu * CuVector(v)) ≈ gpu * v
        reference = low_energy(h; device=:gpu, rng=Xoshiro(53))
        @test only(reference.vectors) isa CuVector
        for kwargs in ((;), (; device=:auto))
            cpu = sector_map(h; kwargs...)
            @test cpu.sector.states isa Vector
            @test gpu * v ≈ cpu * v
            result = low_energy(h; kwargs..., rng=Xoshiro(53))
            @test only(result.vectors) isa Vector
            @test result.energies ≈ reference.energies atol=1e-10
        end

        h_csr = XXZChain(22, 0.53)
        s = symmetry_sector(22; z2=1, refl=1)
        gpu_csr = sector_map(h_csr, s; device=:gpu)
        @test gpu_csr.rowptr isa CuVector
        reference_csr = low_energy(gpu_csr; device=:gpu, rng=Xoshiro(54))
        @test only(reference_csr.vectors) isa CuVector
        for kwargs in ((;), (; device=:auto))
            @test sector_map(h_csr, s; kwargs...).rowptr isa Vector
            result = low_energy(gpu_csr; kwargs..., rng=Xoshiro(54))
            @test only(result.vectors) isa Vector
            @test result.energies ≈ reference_csr.energies atol=1e-10
        end

        row(word) = ntuple(k -> (word ⊻ UInt64(1 << (k - 1)), -1.0), 8)
        for kwargs in ((;), (; device=:auto))
            projected = project_operator(row, 17; kwargs...)
            @test projected.rowptr isa Vector
            @test projected * ones(size(projected, 1)) == fill(-8.0, size(projected, 1))
        end
    end

    @testset "Dense batched ED" begin
        N, B = 16, 128
        rng = Xoshiro(56)
        H = randn(rng, N, N, B)
        ops = [randn(rng, N, N) for _ in 1:4]
        coeffs = randn(rng, 4, B)
        for run in ((; kwargs...) -> batched_eigen(H; nev=2, kwargs...),
                    (; kwargs...) -> batched_ed(ops, coeffs; nev=2, kwargs...))
            cpu = run(; device=:cpu)
            @test run() == cpu
            @test run(; device=:auto) == cpu
            @test eltype(cpu.values) === Float32
            cpu64 = run(; device=:cpu, precision=Float64)
            gpu64 = run(; device=:gpu, precision=Float64, batch_size=8)
            @test gpu64.values ≈ cpu64.values atol=1e-11
            @test abs.(gpu64.vectors) ≈ abs.(cpu64.vectors) atol=1e-10
        end
        @test batched_eigen(CuArray(H); nev=2) == batched_eigen(H; nev=2, device=:cpu)
        gpu_input = CuArray(H)
        @test batched_eigen(gpu_input; device=:gpu, nev=2, batch_size=8).values ≈
              batched_eigen(H; device=:gpu, precision=Float32, nev=2, batch_size=8).values
        @test Array(gpu_input) == H
    end

    @testset "Batched DMRG" begin
        L, chi, B = 12, 8, 32
        opts = (; chi, sweeps_fp32=2, sweeps_fp64=4, return_tensors=false)
        # Keep the comparison in the gapped dimerized region at this finite bond dimension.
        params = range(0.05, 0.35; length=B)
        mpo = pauli_mpo(L, [("I"^(j - 1) * "ZZ" * "I"^(L - j - 1), 1.0) for j in 1:(L - 1)])
        for run in ((; kwargs...) -> batched_dmrg(L, params; opts..., kwargs...),
                    (; kwargs...) -> batched_dmrg(fill(mpo, B); opts..., kwargs...))
            cpu = run(; device=:cpu)
            @test run().energies == cpu.energies
            @test run(; device=:auto).energies == cpu.energies
            @test maximum(abs, run(; device=:gpu).energies - cpu.energies) < 1e-6
        end
    end
end
