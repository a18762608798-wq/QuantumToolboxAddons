@testset "CUDA automatic device selection" begin
    pkg = QuantumToolboxAddons
    ed = Base.get_extension(pkg, :EDCUDAExt)
    dmrg = Base.get_extension(pkg, :DMRGCUDAExt)
    @test ed.is_functional()
    @test dmrg.is_functional()

    @testset "Matrix-free and CSR ED" begin
        rng = Xoshiro(52)
        h = XXZChain(18, 0.53)
        a = sector_map(h)
        cpu = sector_map(h; device=:cpu)
        @test a.sector.states isa CuVector
        v = randn(rng, size(a)[1])
        @test Array(a * CuVector(v)) ≈ cpu * v
        @test a * v ≈ cpu * v
        automatic = low_energy(h; rng=Xoshiro(53))
        reference = low_energy(h; device=:cpu, rng=Xoshiro(53))
        @test only(automatic.vectors) isa CuVector
        @test automatic.energies ≈ reference.energies atol=1e-10

        h_csr = XXZChain(22, 0.53)
        s = symmetry_sector(22; z2=1, refl=1)
        a_csr = sector_map(h_csr, s)
        @test a_csr.rowptr isa CuVector
        automatic_csr = low_energy(h_csr, s; rng=Xoshiro(54))
        reference_csr = low_energy(h_csr, s; device=:cpu, rng=Xoshiro(54))
        @test only(automatic_csr.vectors) isa CuVector
        @test automatic_csr.energies ≈ reference_csr.energies atol=1e-10

        row(word) = ntuple(k -> (word ⊻ UInt64(1 << (k - 1)), -1.0), 8)
        projected = project_operator(row, 17)
        @test projected.rowptr isa CuVector
        @test length(projected.nzval) == 1_048_576
        @test projected * ones(size(projected, 1)) == fill(-8.0, size(projected, 1))
        sparse_row(word) = ((word, 1.0),)
        @test project_operator(sparse_row, 17).rowptr isa Vector

        small_h = XXZChain(4, 0.53)
        small_s = symmetry_sector(4)
        gpu_small = sector_map(small_h, small_s; device=:gpu)
        cpu_small = sector_map(small_h, small_s; device=:cpu)
        @test only(low_energy(gpu_small; rng=Xoshiro(55)).vectors) isa Vector
        @test only(low_energy(gpu_small; device=:cpu, rng=Xoshiro(55)).vectors) isa Vector
        @test only(low_energy(cpu_small; device=:gpu, rng=Xoshiro(55)).vectors) isa CuVector
    end

    @testset "Dense batched ED" begin
        N, B = 16, 128
        @test isnothing(pkg._dense_ed_backend(:auto, N, 8, Float64, true))
        @test isnothing(pkg._dense_ed_backend(:cpu, N, B, Float64, true))
        @test pkg._dense_ed_backend(:auto, N, B, Float64, true) === ed
        @test pkg._dense_ed_backend(:gpu, N, 8, Float64, true) === ed
        rng = Xoshiro(56)
        H = randn(rng, N, N, B)
        ops = [randn(rng, N, N) for _ in 1:4]
        coeffs = randn(rng, 4, B)
        for run in ((; kwargs...) -> batched_eigen(H; nev=2, kwargs...),
                    (; kwargs...) -> batched_ed(ops, coeffs; nev=2, kwargs...))
            auto = run()
            gpu = run(; device=:gpu)
            cpu = run(; device=:cpu)
            @test auto.values ≈ gpu.values atol=1e-11
            @test auto.values ≈ cpu.values atol=1e-11
            @test abs.(auto.vectors) ≈ abs.(cpu.vectors) atol=1e-10
        end
        @test batched_eigen(H; batch_size=8).values ≈ batched_eigen(H; device=:cpu).values
    end

    @testset "Batched DMRG" begin
        L, chi, B = 12, 8, 32
        @test pkg._resolve_dmrg_backend(:auto, L, chi, B) isa dmrg._DMRGGPU
        @test pkg._resolve_dmrg_backend(:auto, L, chi, 8) isa pkg._DMRGCPU
        @test pkg._resolve_dmrg_backend(:cpu, L, chi, B) isa pkg._DMRGCPU
        @test pkg._resolve_dmrg_backend(:gpu, L, chi, 8) isa dmrg._DMRGGPU
        @test pkg._resolve_dmrg_backend(:auto, 16, 32, 8) isa dmrg._DMRGGPU
        opts = (; chi, sweeps_fp32=2, sweeps_fp64=4, return_tensors=false)
        # Keep the comparison in the gapped dimerized region at this finite bond dimension.
        params = range(0.05, 0.35; length=B)
        mpo = pauli_mpo(L, [("I"^(j - 1) * "ZZ" * "I"^(L - j - 1), 1.0) for j in 1:(L - 1)])
        for run in ((; kwargs...) -> batched_dmrg(L, params; opts..., kwargs...),
                    (; kwargs...) -> batched_dmrg(fill(mpo, B); opts..., kwargs...))
            auto = run()
            gpu = run(; device=:gpu)
            cpu = run(; device=:cpu)
            @test auto.energies ≈ gpu.energies atol=1e-8
            @test maximum(abs, auto.energies - cpu.energies) < 1e-6
        end
    end
end
