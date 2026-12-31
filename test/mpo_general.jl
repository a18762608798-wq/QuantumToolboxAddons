using LinearAlgebra, Random, Test
using QuantumToolboxAddons

const _MPO_TEST_DEVICE = isdefined(Main, :CUDA) ? :gpu : :cpu

function _kron_pauli_matrix(L::Int, terms)
    mats = Dict(
        'I' => ComplexF64[1 0; 0 1],
        'X' => ComplexF64[0 1; 1 0],
        'Y' => ComplexF64[0 -im; im 0],
        'Z' => ComplexF64[1 0; 0 -1],
    )
    H = zeros(ComplexF64, 1 << L, 1 << L)
    for (label, coeff) in terms
        M = mats[label[1]]
        for q in 2:L
            M = kron(M, mats[label[q]])
        end
        H .+= ComplexF64(coeff) .* M
    end
    return H
end

function _tfim_terms(L::Int; J::Real=1.0, h::Real=1.0)
    terms = Tuple{String,Float64}[]
    for j in 1:(L - 1)
        push!(terms, ("I"^(j - 1) * "ZZ" * "I"^(L - j - 1), -Float64(J)))
    end
    for j in 1:L
        push!(terms, ("I"^(j - 1) * "X" * "I"^(L - j), -Float64(h)))
    end
    return terms
end

function _chiral_dm_terms(L::Int; J::Real=1.0, D::Real=0.6, hy::Real=0.25, hz::Real=0.15)
    terms = Tuple{String,Float64}[]
    for j in 1:(L - 1)
        pref = "I"^(j - 1)
        suf = "I"^(L - j - 1)
        push!(terms, (pref * "XX" * suf, Float64(J)))
        push!(terms, (pref * "YY" * suf, Float64(J)))
        push!(terms, (pref * "ZZ" * suf, 0.8 * Float64(J)))
        # Dzyaloshinskii-Moriya interaction: D * (X_j Y_{j+1} - Y_j X_{j+1}) (genuinely complex!)
        push!(terms, (pref * "XY" * suf, Float64(D)))
        push!(terms, (pref * "YX" * suf, -Float64(D)))
    end
    for j in 1:L
        push!(terms, ("I"^(j - 1) * "Y" * "I"^(L - j), Float64(hy)))
        push!(terms, ("I"^(j - 1) * "Z" * "I"^(L - j), Float64(hz) * (isodd(j) ? 1.0 : -1.0)))
    end
    return terms
end

function _spin1_heisenberg_mpo(L::Int; J::Real=1.0, D::Real=0.2)
    # Spin-1 (d=3) Heisenberg + single-ion anisotropy: J ∑ S_i·S_{i+1} + D ∑ (S_i^z)^2
    Id3 = Matrix{Float64}(I, 3, 3)
    Sz = Float64[1 0 0; 0 0 0; 0 0 -1]
    Sp = Float64[0 sqrt(2) 0; 0 0 sqrt(2); 0 0 0]
    Sm = transpose(Sp)
    Sz2 = Sz * Sz
    tensors = Vector{Array{Float64,4}}(undef, L)
    for i in 1:L
        W = zeros(Float64, 5, 3, 3, 5)
        W[1, :, :, 1] .= Id3
        W[5, :, :, 5] .= Id3
        W[1, :, :, 5] .= Float64(D) .* Sz2
        if i < L
            W[1, :, :, 2] .= (0.5 * Float64(J)) .* Sp
            W[1, :, :, 3] .= (0.5 * Float64(J)) .* Sm
            W[1, :, :, 4] .= Float64(J) .* Sz
        end
        W[2, :, :, 5] .= Sm
        W[3, :, :, 5] .= Sp
        W[4, :, :, 5] .= Sz
        left = i == 1 ? (1:1) : (1:5)
        right = i == L ? (5:5) : (1:5)
        tensors[i] = copy(W[left, :, :, right])
    end
    return DenseMPO(tensors)
end

@testset "Model-agnostic DenseMPO & pauli_mpo" begin
    # 1. Real auto-detection with even-Y multi-body terms (Y⊗Y and Y⊗Y⊗Y⊗Y)
    terms_even_y = [
        ("XXII", 1.2), ("YYII", 1.2), ("ZZII", -0.5),
        ("IIYY", 0.7), ("YYYY", -0.4), ("ZIZI", 0.3),
    ]
    mpo_real = pauli_mpo(4, terms_even_y)
    @test eltype(mpo_real) === Float64
    @test dense_matrix(mpo_real) ≈ real.(_kron_pauli_matrix(4, terms_even_y)) atol=1e-13

    # 2. Complex auto-detection for odd-Y (DM + Y field)
    terms_dm = _chiral_dm_terms(4; D=0.7, hy=0.3)
    mpo_cplx = pauli_mpo(4, terms_dm)
    @test eltype(mpo_cplx) === ComplexF64
    H_dm = _kron_pauli_matrix(4, terms_dm)
    @test dense_matrix(mpo_cplx) ≈ H_dm atol=1e-13
    @test ishermitian(dense_matrix(mpo_cplx))

    # 3. Algebraic add_mpo / scale_mpo and to_mpo(::XXZChain)
    m1 = pauli_mpo(4, [("ZZII", 1.0), ("IIXX", -0.5)])
    m2 = pauli_mpo(4, [("IZZI", 0.4), ("XYYI", 0.3)])
    @test dense_matrix(2.5 * m1 + m2) ≈ 2.5 * dense_matrix(m1) + dense_matrix(m2) atol=1e-13
    m_xxz = to_mpo(XXZChain(6, 0.35; delta=-1.2))
    @test eltype(m_xxz) === Float64
    @test maximum(bond_dims(m_xxz)) == 5
end

@testset "Model-agnostic batched_dmrg ($(_MPO_TEST_DEVICE))" begin
    dev = _MPO_TEST_DEVICE

    # 1. Batched TFIM (non-U(1), varying transverse field h)
    L = 8
    hs = [0.3, 1.0, 1.8]
    mpos_tfim = [pauli_mpo(L, _tfim_terms(L; J=1.0, h=h)) for h in hs]
    res_tfim = batched_dmrg(mpos_tfim; chi=16, device=dev, sweeps_fp32=2, sweeps_fp64=4, krylov_dim=10, seed=17)
    @test keys(res_tfim) == (:energies, :tensors, :time_fp32, :time_fp64)
    for (k, h) in enumerate(hs)
        exact = ising_ground_energy(L; J=1.0, field=h)
        @test abs(res_tfim.energies[k] - exact) < 1e-10
        st = [Array(res_tfim.tensors[i][:, :, :, k]) for i in 1:L]
        @test abs(mpo_expectation(st, mpos_tfim[k]) - res_tfim.energies[k]) < 1e-11
    end

    # 2. Complex chiral DM spin chain (ComplexF32 -> ComplexF64 mixed precision + excited states)
    L_dm = 6
    ds = [0.4, 0.9]
    mpos_dm = [pauli_mpo(L_dm, _chiral_dm_terms(L_dm; D=d, hy=0.25, hz=0.15)) for d in ds]
    @test all(m -> eltype(m) === ComplexF64, mpos_dm)
    res_dm = batched_dmrg(mpos_dm; chi=16, device=dev, sweeps_fp32=2, sweeps_fp64=6,
                          krylov_dim=12, nstates=2, ortho_weight=40.0, seed=29,
                          return_diagnostics=true)
    dm_history = res_dm.diagnostics
    @test dm_history.sweep_energies isa Array{Float64,3}
    @test dm_history.max_discarded_weights isa Array{Float64,3}
    @test size(dm_history.sweep_energies) == size(dm_history.max_discarded_weights) == (8, 2, 2)
    @test dm_history.sweep_precisions == [fill(Float32, 2); fill(Float64, 6)]
    @test dm_history.sweep_energies[end, :, :] ≈ res_dm.energies atol=1e-11 rtol=0
    @test all(weight -> 0 <= weight <= 1, dm_history.max_discarded_weights)
    for (k, d) in enumerate(ds)
        evals = eigvals(Hermitian(dense_matrix(mpos_dm[k])))
        @test abs(res_dm.energies[1, k] - evals[1]) < 1e-9
        @test abs(res_dm.energies[2, k] - evals[2]) < 1e-8
        @test res_dm.overlaps[1, 2, k] < 1e-7
        st0 = [Array(res_dm.tensors[1][i][:, :, :, k]) for i in 1:L_dm]
        st1 = [Array(res_dm.tensors[2][i][:, :, :, k]) for i in 1:L_dm]
        @test abs(real(mpo_expectation(st0, mpos_dm[k])) - res_dm.energies[1, k]) < 1e-10
        @test abs(real(mpo_expectation(st1, mpos_dm[k])) - res_dm.energies[2, k]) < 1e-10
    end

    # 3. Arbitrary local physical dimension d = 3 (Spin-1 Heisenberg chain)
    mpo_s1 = _spin1_heisenberg_mpo(5; J=1.0, D=0.3)
    H_s1 = dense_matrix(mpo_s1)
    evals_s1 = eigvals(Hermitian(H_s1))
    res_s1 = solve_dmrg(mpo_s1; chi=27, device=dev, sweeps_fp32=2, sweeps_fp64=6,
                        krylov_dim=12, nstates=2, ortho_weight=30.0, seed=31,
                        return_diagnostics=true)
    @test abs(res_s1.energies[1] - evals_s1[1]) < 1e-9
    @test abs(res_s1.energies[2] - evals_s1[2]) < 1e-8
    @test res_s1.overlaps[1, 2] < 1e-7
    @test size(res_s1.diagnostics.sweep_energies) == (8, 2, 1)
    @test res_s1.diagnostics.sweep_energies[end, :, 1] ≈ res_s1.energies atol=1e-11 rtol=0

    # 4. Penalty MPO excluded from returned physical energy
    m_phys = to_mpo(XXZChain(6, 0.4; delta=-1.5))
    # Penalty = 10 * (Z_1 + ... + Z_6)^2 built via pauli_mpo
    z_terms = Tuple{String,Float64}[]
    for i in 1:6, j in 1:6
        if i == j
            push!(z_terms, ("I"^6, 10.0))
        else
            a, b = minmax(i, j)
            push!(z_terms, ("I"^(a - 1) * "Z" * "I"^(b - a - 1) * "Z" * "I"^(6 - b), 10.0))
        end
    end
    m_pen = pauli_mpo(6, z_terms)
    res_pen = solve_dmrg(m_phys; penalty_mpo=m_pen, chi=16, device=dev, sweeps_fp32=2, sweeps_fp64=6, seed=41)
    ed_sz0 = low_energy(XXZChain(6, 0.4; delta=-1.5); down=3, nev=1).energies[1]
    @test abs(res_pen.energy - ed_sz0) < 1e-10
    @test keys(res_pen) == (:energy, :tensors, :time_fp32, :time_fp64)
end

@testset "Batched DMRG sweep diagnostics ($(_MPO_TEST_DEVICE))" begin
    dev = _MPO_TEST_DEVICE

    # For XX + YY + h ZI, the ground state lies in the |01⟩, |10⟩ block.
    # Its Schmidt weights are (1 ± h/hypot(h, 2))/2. Keeping one leaves |10⟩.
    fields = [0.75, 1.5]
    mpos = [pauli_mpo(2, [("XX", 1.0), ("YY", 1.0), ("ZI", h)]) for h in fields]
    penalty = pauli_mpo(2, [("II", 3.0)])
    settings = (; chi=1, device=dev, sweeps_fp32=1, sweeps_fp64=2, krylov_dim=4,
                batch_size=1, return_tensors=false, penalty_mpos=fill(penalty, 2))
    result = batched_dmrg(mpos; settings..., return_diagnostics=true)
    previous = batched_dmrg(mpos; settings..., return_diagnostics=false)
    history = result.diagnostics
    expected_discarded = (1 .- fields ./ hypot.(fields, 2)) ./ 2

    @test keys(previous) == (:energies, :tensors, :time_fp32, :time_fp64)
    @test result.tensors === previous.tensors === nothing
    @test result.energies ≈ previous.energies atol=1e-11 rtol=0
    @test size(history.sweep_energies) == size(history.max_discarded_weights) == (3, 1, 2)
    @test history.sweep_precisions == [Float32, Float64, Float64]
    for sweep in 1:3
        @test history.sweep_energies[sweep, 1, :] ≈ -fields atol=2e-5 rtol=0
        @test history.max_discarded_weights[sweep, 1, :] ≈ expected_discarded atol=2e-5 rtol=0
    end
    @test history.sweep_energies[end, 1, :] ≈ result.energies atol=1e-11 rtol=0

    single = batched_dmrg(first(mpos); chi=2, device=dev, sweeps_fp32=1, sweeps_fp64=0,
                          krylov_dim=4, return_diagnostics=true)
    @test size(single.diagnostics.sweep_energies) == (1, 1, 1)
    @test single.diagnostics.sweep_precisions == [Float32]
    @test single.diagnostics.sweep_energies[1, 1, 1] ≈ single.energy atol=1e-6 rtol=0
    @test single.energy ≈ -hypot(first(fields), 2) atol=2e-5 rtol=0
    @test iszero(single.diagnostics.max_discarded_weights)

    # On two sites the singlet has physical energy -3(1-s) and ⟨XX⟩ = -1.
    params = [0.25, 0.5]
    chain = batched_dmrg(2, params; chi=2, device=dev, delta=0.0, xbias=0.5,
                         sweeps_fp32=0, sweeps_fp64=1, krylov_dim=4,
                         return_diagnostics=true)
    @test size(chain.diagnostics.sweep_energies) == (1, 1, 2)
    @test chain.diagnostics.sweep_precisions == [Float64]
    @test chain.diagnostics.sweep_energies[1, 1, :] ≈ -3 .* (1 .- params) atol=1e-11 rtol=0
    @test chain.diagnostics.sweep_energies[1, 1, :] ≈ chain.energies atol=1e-11 rtol=0
end

@testset "DMRG continuation ($(_MPO_TEST_DEVICE))" begin
    settings = (; device=_MPO_TEST_DEVICE, sweeps_fp32=0, sweeps_fp64=3, krylov_dim=16)
    params = [0.2, 0.5, 0.8]
    mpos = [to_mpo(XXZChain(6, s; delta=-0.7)) for s in params]
    first_pass = batched_dmrg(mpos; settings..., chi=2)
    saved = deepcopy(first_pass.tensors)
    points = [3, 2]
    initial_mps = [view(A, :, :, :, points) for A in first_pass.tensors]
    refined = batched_dmrg(mpos[points]; settings..., initial_mps, chi=8, batch_size=1,
                            return_diagnostics=true)
    reference = [eigmin(Hermitian(dense_matrix(mpos[k]))) for k in points]
    @test size(refined.tensors[3], 3) == 8
    @test refined.energies ≈ reference atol=1e-10 rtol=0
    @test all(refined.energies .< first_pass.energies[points] .- 1e-3)
    @test refined.diagnostics.sweep_energies[end, 1, :] ≈ refined.energies
    @test first_pass.tensors == saved

    continued = batched_dmrg(6, params[points]; settings..., delta=-0.7, initial_mps,
                              return_diagnostics=true)
    @test size(continued.tensors[3], 3) == 2
    @test continued.energies ≈ first_pass.energies[points] atol=2e-5 rtol=0
    @test continued.diagnostics.sweep_precisions == fill(Float64, 3)
    @test_throws ArgumentError batched_dmrg(mpos[points]; settings..., initial_mps, chi=1)
    @test_throws DimensionMismatch batched_dmrg(mpos; settings..., initial_mps)

    # A zero Hamiltonian leaves the normalized input unchanged even when the
    # incoming MPS is complex, is not canonical, and needs new bond directions.
    zero_mpo = scale_mpo(0, mpos[1])
    start = [ComplexF64.(A[:, :, :, 1:1]) for A in first_pass.tensors]
    start[3][:, 2, :, :] .*= 2im
    psi = dmrg_dense_state(start, 1)
    single_start = [dropdims(A; dims=4) for A in start]
    larger = solve_dmrg(zero_mpo; settings..., initial_mps=single_start, chi=8)
    psi_out = dmrg_dense_state([reshape(A, size(A)..., 1) for A in larger.tensors], 1)
    @test norm(psi_out) ≈ 1 atol=1e-12
    @test abs(dot(psi, psi_out)) / norm(psi) ≈ 1 atol=1e-12
    @test all(A -> eltype(A) === ComplexF64, larger.tensors)
    @test_throws ArgumentError solve_dmrg(zero_mpo; settings..., initial_mps=zero.(single_start))

    # Each excited-state candidate uses its own starting tensors, with the
    # overlap penalties rebuilt against the candidates from the new run.
    mpo = pauli_mpo(4, _chiral_dm_terms(4))
    expected = eigvals(Hermitian(dense_matrix(mpo)))[1:2]
    options = (; settings..., nstates=2, ortho_weight=30.0)
    low = solve_dmrg(mpo; options..., chi=2)
    high = solve_dmrg(mpo; options..., chi=4, initial_mps=low.tensors, return_diagnostics=true)
    @test high.energies ≈ expected atol=1e-10 rtol=0
    @test high.overlaps[1, 2] < 1e-8
    @test high.diagnostics.sweep_energies[end, :, 1] ≈ high.energies
    @test_throws ArgumentError solve_dmrg(mpo; options..., initial_mps=low.tensors[1:1])
end

@testset "Model-agnostic CSR ED on SpinSector & full space ($(_MPO_TEST_DEVICE))" begin
    dev = _MPO_TEST_DEVICE

    # 1. Full 2^L space: TFIM (non-U(1))
    L = 8
    H_tfim_dense = _kron_pauli_matrix(L, _tfim_terms(L; J=1.0, h=0.75))
    tfim_row = function (word::UInt64)
        out = Tuple{UInt64,Float64}[]
        diag = 0.0
        for j in 1:(L - 1)
            b1 = (word >> (L - j)) & UInt64(1)
            b2 = (word >> (L - j - 1)) & UInt64(1)
            diag += (b1 == b2) ? -1.0 : 1.0
        end
        push!(out, (word, diag))
        for j in 1:L
            push!(out, (word ⊻ (UInt64(1) << (L - j)), -0.75))
        end
        return out
    end
    a_full = project_operator(tfim_row, L; device=dev)
    res_full = low_energy(a_full; nev=3, tol=1e-11, rng=Xoshiro(13))
    evals_tfim = eigvals(Hermitian(H_tfim_dense))
    @test res_full.energies ≈ evals_tfim[1:3] atol=1e-10
    @test all(<(1e-9), res_full.residuals)

    # 2. SpinSector: complex J1-J2 + DM-z (S_z conserving complex Hamiltonian: i(S+_j S-_{j+1} - S-_j S+_{j+1}))
    L2 = 8
    sec = spin_sector(L2, 4)
    # Build exact reference on SpinSector
    dmz_terms = Tuple{String,Float64}[]
    for j in 1:(L2 - 1)
        pref, suf = "I"^(j - 1), "I"^(L2 - j - 1)
        push!(dmz_terms, (pref * "XX" * suf, 1.0))
        push!(dmz_terms, (pref * "YY" * suf, 1.0))
        push!(dmz_terms, (pref * "ZZ" * suf, 0.5))
        push!(dmz_terms, (pref * "XY" * suf, 0.45))
        push!(dmz_terms, (pref * "YX" * suf, -0.45))
    end
    H_full = _kron_pauli_matrix(L2, dmz_terms)
    idx = [Int(w) + 1 for w in sec.states]
    evals_sec = eigvals(Hermitian(H_full[idx, idx]))

    dmz_row = function (word::UInt64)
        out = Tuple{UInt64,ComplexF64}[]
        diag = 0.0
        for j in 1:(L2 - 1)
            sh1, sh2 = L2 - j, L2 - j - 1
            b1 = (word >> sh1) & UInt64(1)
            b2 = (word >> sh2) & UInt64(1)
            if b1 == b2
                diag += 0.5
            else
                diag -= 0.5
                dest = word ⊻ ((UInt64(1) << sh1) | (UInt64(1) << sh2))
                # ⟨01| (XX+YY + 0.45(XY-YX)) |10⟩ = 2 + 0.9im; ⟨10| ... |01⟩ = 2 - 0.9im
                coeff = (b1 == 0 && b2 == 1) ? (2.0 + 0.9im) : (2.0 - 0.9im)
                push!(out, (dest, coeff))
            end
        end
        push!(out, (word, ComplexF64(diag)))
        return out
    end
    a_sec = project_operator(dmz_row, sec; device=dev, complex_op=true)
    res_sec = low_energy(a_sec, sec; nev=2, tol=1e-11, rng=Xoshiro(17))
    @test res_sec.energies ≈ evals_sec[1:2] atol=1e-10
    @test all(<(1e-9), res_sec.residuals)
end
