using LinearAlgebra, Random, Test
using QuantumToolboxAddons

const _BATCHED_ED_DEVICE = isdefined(Main, :CUDA) ? :gpu : :cpu

@testset "Batched dense ED (batched_eigen & batched_ed, $(_BATCHED_ED_DEVICE))" begin
    dev = _BATCHED_ED_DEVICE
    rng = Xoshiro(2026)

    # 1. batched_eigen across real/complex & Float32/Float64 with chunking and nev
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        N, B = 16, 11
        H_batch = Array{T,3}(undef, N, N, B)
        for b in 1:B
            A = randn(rng, T, N, N)
            H_batch[:, :, b] = (A + A') / 2
        end
        tol = real(T) === Float32 ? 1e-4 : 1e-11

        res_full = batched_eigen(H_batch; device=dev, precision=real(T), batch_size=4)
        res_nev = batched_eigen(H_batch; device=dev, precision=real(T), batch_size=4, nev=3)
        res_novec = batched_eigen(H_batch; device=dev, precision=real(T), batch_size=4, vectors=false, nev=3)

        @test eltype(res_full.values) === real(T)
        @test eltype(res_full.vectors) === T
        @test size(res_full.values) == (N, B)
        @test size(res_full.vectors) == (N, N, B)
        @test size(res_nev.values) == (3, B)
        @test size(res_nev.vectors) == (N, 3, B)
        @test isnothing(res_novec.vectors)
        @test res_nev.values ≈ res_full.values[1:3, :] atol=tol
        @test res_novec.values ≈ res_full.values[1:3, :] atol=tol

        for b in 1:B
            Hb = H_batch[:, :, b]
            F = eigen(Hermitian(copy(Hb)))
            @test res_full.values[:, b] ≈ F.values atol=tol
            V = res_nev.vectors[:, :, b]
            @test norm(V' * V - I) < tol
            for k in 1:3
                @test norm(Hb * V[:, k] - res_nev.values[k, b] * V[:, k]) < tol * max(1.0, opnorm(Hb))
            end
        end
    end

    # 2. batched_ed on real linear-combination family (4 basis ops, 64 points)
    N = 32
    M, B = 4, 64
    ops_real = [let A = randn(rng, Float64, N, N); (A + A') / 2 end for _ in 1:M]
    coeffs_real = randn(rng, Float64, M, B)
    r_ed = batched_ed(ops_real, coeffs_real; device=dev, precision=Float64, batch_size=17, nev=2)
    @test eltype(r_ed.values) === Float64
    @test eltype(batched_ed(ops_real, coeffs_real; device=dev, nev=2).values) === Float32
    @test size(r_ed.values) == (2, B)
    @test size(r_ed.vectors) == (N, 2, B)
    for b in (1, 17, 18, 45, B)
        H = sum(coeffs_real[m, b] * ops_real[m] for m in 1:M)
        F = eigen(Hermitian(H))
        @test r_ed.values[:, b] ≈ F.values[1:2] atol=1e-11
        v0 = r_ed.vectors[:, 1, b]
        @test norm(H * v0 - r_ed.values[1, b] * v0) < 1e-11 * max(1.0, opnorm(H))
    end

    # 3. batched_ed on complex Hermitian basis ops + nev=3 + vectors=false
    ops_cplx = [let A = randn(rng, ComplexF64, 24, 24); (A + A') / 2 end for _ in 1:3]
    coeffs_c = randn(rng, Float64, 3, 25)
    r_c = batched_ed(ops_cplx, coeffs_c; device=dev, precision=Float64, batch_size=9, nev=3)
    r_cn = batched_ed(ops_cplx, coeffs_c; device=dev, precision=Float64, batch_size=9, nev=3, vectors=false)
    @test eltype(batched_ed(ops_cplx, coeffs_c; device=dev, nev=3).vectors) === ComplexF32
    @test r_c.values ≈ r_cn.values atol=1e-11
    for b in (1, 10, 25)
        H = sum(coeffs_c[m, b] * ops_cplx[m] for m in 1:3)
        F = eigen(Hermitian(H))
        @test r_c.values[:, b] ≈ F.values[1:3] atol=1e-11
        V = r_c.vectors[:, :, b]
        @test norm(V' * V - I) < 1e-11
    end

    # 4. Defaults and precision conversion independent of the input type
    H = reshape(ComplexF64[2 0; 0 4], 2, 2, 1)
    res_default = batched_eigen(H; device=dev)
    @test eltype(res_default.values) === Float32
    @test eltype(res_default.vectors) === ComplexF32
    res_double = batched_eigen(ComplexF32.(H); device=dev, precision=Float64)
    @test eltype(res_double.values) === Float64
    @test eltype(res_double.vectors) === ComplexF64
    @test vec(res_double.values) ≈ [2.0, 4.0]

    # 5. Input validation
    @test_throws DimensionMismatch batched_eigen(zeros(3, 4, 2); device=dev)
    @test_throws ArgumentError batched_eigen(zeros(4, 4, 2); device=dev, nev=5)
    @test_throws ArgumentError batched_eigen(H; device=dev, precision=Float16)
    @test_throws DimensionMismatch batched_ed(ops_real, zeros(3, 5); device=dev)
    @test_throws ArgumentError batched_ed(ops_real, coeffs_real; device=dev, precision=Float16)
end
