using LinearAlgebra
using QuantumToolboxAddons
using Random
using Test

function symmetry_dense(a)
    n = size(a)[1]
    T = eltype(a) <: Complex ? ComplexF64 : Float64
    basis = Matrix{T}(I, n, n)
    return stack(a * collect(v) for v in eachcol(basis))
end

@testset "General Abelian symmetry sectors (real, complex momentum, arbitrary H)" begin
    # Argument validation
    @test_throws ArgumentError symmetry_sector(5)                  # z2=1 default requires 2*down==L
    @test_throws ArgumentError symmetry_sector(6; z2=0)
    @test_throws ArgumentError symmetry_sector(6; refl=2)
    @test_throws DimensionMismatch sector_map(XXZChain(8, 0.5), symmetry_sector(6))
    empty = symmetry_sector(2; z2=1, refl=-1)
    @test isempty(sector_map(XXZChain(2, 0.5), empty) * Float64[])
    @test_throws ArgumentError low_energy(XXZChain(2, 0.5), empty)

    # 1) Non-zero magnetization & odd L with reflection only (z2=nothing)
    odd_sec_p = symmetry_sector(7; down=3, z2=nothing, refl=1)
    odd_sec_m = symmetry_sector(7; down=3, z2=nothing, refl=-1)
    @test length(odd_sec_p) + length(odd_sec_m) == length(spin_sector(7, 3))
    h7 = XXZChain(7, 0.4; delta=-1.2)
    # Wait: XXZChain(7, 0.4) has odd bond (1,2),(3,4),(5,6) and even (2,3),(4,5),(6,7) -> symmetric under reflection iff s==0.5!
    h7_sym = XXZChain(7, 0.5; delta=-1.2)
    e7_full = low_energy(h7_sym; down=3, nev=4, rng=Xoshiro(11)).energies
    e7_p = low_energy(h7_sym, odd_sec_p; nev=4, rng=Xoshiro(12)).energies
    e7_m = low_energy(h7_sym, odd_sec_m; nev=4, rng=Xoshiro(13)).energies
    @test sort!(vcat(e7_p, e7_m))[1:4] ≈ e7_full atol=1e-11

    # 2) Spin-flip + spatial reflection on XXZChain (L = 6, 8, 10, 12), CPU + CUDA
    for L in (6, 8, 10, 12)
        h = XXZChain(L, 0.63)
        full = spin_sector(L)
        H = symmetry_dense(sector_map(h, full))
        lookup = Dict(word => i for (i, word) in enumerate(full.states))
        flip = [lookup[word ⊻ ((UInt64(1) << L) - 1)] for word in full.states]
        reflection = [lookup[bitreverse(word) >> (64 - L)] for word in full.states]
        cpu_spectrum, gpu_spectrum = Float64[], Float64[]
        for z2 in (-1, 1), refl in (-1, 1)
            sec = symmetry_sector(L; z2, refl)
            Q = zeros(length(full), length(sec))
            for (i, j) in enumerate(sec.orbit_indices)
                iszero(j) || (Q[i, j] = sec.orbit_phases[i] / sqrt(sec.orbit_sizes[j]))
            end
            @test Q' * Q ≈ I atol=1e-14
            @test Q[flip, :] ≈ z2 * Q atol=1e-14
            @test Q[reflection, :] ≈ refl * Q atol=1e-14
            a = sector_map(h, sec)
            projected = symmetry_dense(a)
            @test projected ≈ projected' atol=1e-12
            @test maximum(abs, H * Q - Q * projected) < 1e-12
            nev = min(4, length(sec))
            exact = eigvals(Hermitian(Q' * H * Q))[1:nev]
            cpu = low_energy(h, sec; nev, rng=Xoshiro(412))
            @test maximum(abs, cpu.energies - exact) < 1e-11
            @test maximum(cpu.residuals) < 1e-10
            # expand_state & project_state round-trip + RDM consistency
            v0 = cpu.vectors[1]
            psi0 = expand_state(v0, sec)
            @test project_state(psi0, sec) ≈ v0 atol=1e-13
            @test real(dot(psi0, H * psi0)) ≈ cpu.energies[1] atol=1e-11
            append!(cpu_spectrum, cpu.energies)
            if isdefined(Main, :CUDA)
                gpu = low_energy(h, sec; nev, device=:gpu, rng=Xoshiro(412))
                @test maximum(abs, gpu.energies - cpu.energies) < 1e-10
                @test maximum(gpu.residuals) < 1e-10
                @test all(v -> v isa CuVector, gpu.vectors)
                v = randn(Xoshiro(21), ComplexF64, length(sec))
                @test maximum(abs, Array(sector_map(h, sec; device=:gpu) * CuVector(v)) - a * v) < 1e-11
                append!(gpu_spectrum, gpu.energies)
            end
        end
        exact_low = eigvals(Hermitian(H))[1:4]
        @test maximum(abs, sort!(cpu_spectrum)[1:4] - exact_low) < 1e-11
        if isdefined(Main, :CUDA)
            @test maximum(abs, sort!(gpu_spectrum)[1:4] - exact_low) < 1e-10
        end
    end

    # 3) Complex characters: periodic Heisenberg chain with translation momentum k = 0..L-1 (+ spin_flip)
    L = 8
    full_pbc = spin_sector(L, L ÷ 2)
    function pbc_heisenberg_row(word::UInt64)
        entries = Tuple{UInt64,Float64}[]
        diag = 0.0
        for j in 1:L
            jnext = mod1(j + 1, L)
            s1 = L - j
            s2 = L - jnext
            b1 = (word >> s1) & UInt64(1)
            b2 = (word >> s2) & UInt64(1)
            if b1 != b2
                diag -= 1.0
                push!(entries, (word ⊻ (UInt64(1) << s1) ⊻ (UInt64(1) << s2), 2.0))
            else
                diag += 1.0
            end
        end
        push!(entries, (word, diag))
        return entries
    end
    # Exact full PBC Hamiltonian matrix on full_pbc
    nfull = length(full_pbc)
    lookup_pbc = Dict(w => i for (i, w) in enumerate(full_pbc.states))
    H_pbc = zeros(Float64, nfull, nfull)
    for (r, w) in enumerate(full_pbc.states)
        for (dw, val) in pbc_heisenberg_row(w)
            H_pbc[r, lookup_pbc[dw]] += val
        end
    end
    exact_pbc = eigvals(Hermitian(H_pbc))

    all_k_eigs = Float64[]
    all_k_gpu_eigs = Float64[]
    for k in 0:(L - 1), z2 in (-1, 1)
        sec = symmetry_sector(full_pbc, [translation(L; momentum=k), spin_flip(L; parity=z2)])
        if k in (0, L ÷ 2)
            @test eltype(sec) == Float64
        else
            @test eltype(sec) == ComplexF64
        end
        isempty(sec.representatives) && continue
        Q = zeros(ComplexF64, nfull, length(sec))
        for (i, j) in enumerate(sec.orbit_indices)
            iszero(j) || (Q[i, j] = sec.orbit_phases[i] / sqrt(sec.orbit_sizes[j]))
        end
        @test Q' * Q ≈ I atol=1e-13
        # Verify both operator projection methods: bitstring action & matrix projection
        a_fn = project_operator(pbc_heisenberg_row, sec)
        a_mat = project_operator(H_pbc, sec)
        P_fn = symmetry_dense(a_fn)
        P_mat = symmetry_dense(a_mat)
        @test P_fn ≈ P_mat atol=1e-12
        @test P_fn ≈ P_fn' atol=1e-12
        @test maximum(abs, H_pbc * Q - Q * P_fn) < 1e-12
        nev = min(3, length(sec))
        res_cpu = low_energy(a_fn, sec; nev, rng=Xoshiro(77 + k))
        append!(all_k_eigs, res_cpu.energies)
        @test maximum(res_cpu.residuals) < 1e-10
        if isdefined(Main, :CUDA)
            a_gpu = project_operator(pbc_heisenberg_row, sec; device=:gpu)
            res_gpu = low_energy(a_gpu, sec; device=:gpu, nev, rng=Xoshiro(77 + k))
            @test res_gpu.energies ≈ res_cpu.energies atol=1e-10
            @test all(v -> v isa CuVector, res_gpu.vectors)
            append!(all_k_gpu_eigs, res_gpu.energies)
        end
    end
    @test sort!(all_k_eigs)[1:6] ≈ exact_pbc[1:6] atol=1e-11
    if isdefined(Main, :CUDA)
        @test sort!(all_k_gpu_eigs)[1:6] ≈ exact_pbc[1:6] atol=1e-10
    end

    # 4) Custom site_permutation (unit-cell swap on L=4) and non-commuting guard
    perm_sym = site_permutation(4, [3, 4, 1, 2]; sector=1)
    @test perm_sym.order == 2
    s4 = symmetry_sector(spin_sector(4, 2), [perm_sym])
    @test length(s4) == 2
    # Non-commuting generators (translation by 1 and reflection on L=4) must throw
    @test_throws ArgumentError symmetry_sector(spin_sector(4, 2), [translation(4; momentum=1), spatial_reflection(4; parity=1)])

    # 5) Degenerate-limit XXZChain check (s = 0.0)
    h0 = XXZChain(8, 0.0)
    sec0 = symmetry_sector(8)
    exact0 = eigvals(Hermitian(symmetry_dense(sector_map(h0, sec0))))[1:4]
    for device in (isdefined(Main, :CUDA) ? (:cpu, :gpu) : (:cpu,))
        res = low_energy(h0, sec0; nev=4, device, rng=Xoshiro(22))
        @test maximum(abs, res.energies - exact0) < 1e-11
    end
end
