using ITensors
using ITensorMPS
using LinearAlgebra
using QuKitCore
using QuantumToolbox
using QuantumToolboxAddons
using Random
using Test

const qmat = qo -> Matrix(get_data(qo))

const _REF_PAULIS = Dict{Char,Matrix{ComplexF64}}(
    'I' => ComplexF64[1 0; 0 1],
    'X' => ComplexF64[0 1; 1 0],
    'Y' => ComplexF64[0 -im; im 0],
    'Z' => ComplexF64[1 0; 0 -1],
)

function ref_pauli_matrix(p::PauliString)
    p.nqubits == 0 && return fill(ComplexF64(1), 1, 1)
    # Big-endian: qubit 1 is the leftmost Kronecker factor, qubit n is rightmost.
    return reduce(kron, [_REF_PAULIS[p[q]] for q in 1:p.nqubits])
end

function ref_pauli_sum_matrix(h::PauliSum)
    dim = 1 << h.nqubits
    mat = zeros(ComplexF64, dim, dim)
    for (p, c) in h
        mat .+= c .* ref_pauli_matrix(p)
    end
    return mat
end

function ref_contract_mpo(mpo::MPO, sites)
    n = length(mpo)
    T = contract(mpo)
    arr = Array(T, [sites[i]' for i in n:-1:1]..., [sites[i] for i in n:-1:1]...)
    dim = 1 << n
    return reshape(arr, dim, dim)
end

function ref_dense_mps(tensors)
    state = ones(promote_type(map(eltype, tensors)...), 1, 1)
    for A in reverse(tensors)
        left, phys, right = size(A)
        rphys = size(state, 2)
        prod = reshape(reshape(A, left * phys, right) * state, left, phys, rphys)
        state = reshape(permutedims(prod, (1, 3, 2)), left, phys * rphys)
    end
    return vec(state)
end

function pauli_sum_approx(a::PauliSum, b::PauliSum; atol=1e-12)
    a.nqubits == b.nqubits || return false
    da = Dict{String,ComplexF64}()
    for (p, c) in a
        s = String(p)
        da[s] = get(da, s, 0.0 + 0.0im) + ComplexF64(c)
    end
    db = Dict{String,ComplexF64}()
    for (p, c) in b
        s = String(p)
        db[s] = get(db, s, 0.0 + 0.0im) + ComplexF64(c)
    end
    for k in union(keys(da), keys(db))
        abs(get(da, k, 0.0 + 0.0im) - get(db, k, 0.0 + 0.0im)) <= atol || return false
    end
    return true
end

function build_tfim_pauli_sum(n::Int; J=1.0, g=0.7)
    terms = PauliString{((n - 1) >>> 6) + 1}[]
    coeffs = ComplexF64[]
    chars = fill('I', n)
    for i in 1:(n - 1)
        chars[i] = 'Z'
        chars[i + 1] = 'Z'
        push!(terms, PauliString(String(chars)))
        push!(coeffs, ComplexF64(J))
        chars[i] = 'I'
        chars[i + 1] = 'I'
    end
    for i in 1:n
        chars[i] = 'X'
        push!(terms, PauliString(String(chars)))
        push!(coeffs, ComplexF64(g))
        chars[i] = 'I'
    end
    return PauliSum(n, terms, coeffs)
end

function build_xxz_pauli_sum(n::Int; s=0.37, delta=-1.2)
    xy = exp(-delta)
    zz = exp(delta)
    terms = String[]
    coeffs = ComplexF64[]
    for site in 1:(n - 1)
        w = isodd(site) ? 1 - s : s
        for (ch, coupling) in (('X', xy), ('Y', xy), ('Z', zz))
            buf = fill('I', n)
            buf[site] = ch
            buf[site + 1] = ch
            push!(terms, String(buf))
            push!(coeffs, ComplexF64(w * coupling))
        end
    end
    return PauliSum(n, terms, coeffs)
end

@testset "QuantumToolboxAddons Interop" begin
    @testset "PauliSum <-> QuantumObject" begin
        # Right-end LSB ordering and complex phases
        h_order = PauliSum(["XZI", "ZXI", "YII", "IYZ", "XYZ", "YYY"],
                           [1.2 - 0.3im, -0.5 + 0.8im, 2.0im, -1.5, 0.4 + 0.9im, -0.7im])
        qo = quantum_object(h_order)
        @test isoper(qo)
        @test size(qo) == (8, 8)
        @test qmat(qo) ≈ ref_pauli_sum_matrix(h_order) atol=1e-13
        @test pauli_sum_approx(pauli_sum(qo), h_order)

        # Explicit check that "XZ" = kron(X, Z) != kron(Z, X)
        qo_xz = quantum_object(PauliSum(["XZ"], [1.0]))
        @test qmat(qo_xz) ≈ kron(qmat(sigmax()), qmat(sigmaz())) atol=1e-15
        @test !(qmat(qo_xz) ≈ kron(qmat(sigmaz()), qmat(sigmax())))
        @test pauli_sum_approx(pauli_sum(qo_xz), PauliSum(["XZ"], [1.0]))

        # Single-qubit QuantumToolbox built-ins (including Diagonal qeye)
        for (label, op) in (("I", qeye(2)), ("X", sigmax()), ("Y", sigmay()), ("Z", sigmaz()))
            expected = PauliSum([label], [1.0 + 0.0im])
            @test qmat(quantum_object(expected)) ≈ qmat(op) atol=1e-15
            @test pauli_sum_approx(pauli_sum(op), expected)
        end
        @test pauli_sum_approx(pauli_sum(qeye(2) ⊗ qeye(2)), PauliSum(["II"], [1.0 + 0.0im]))

        # Pure imaginary Y phase roundtrip
        for c in (1.0 + 0.0im, -1.0 + 0.0im, 1.0im, -1.0im, 0.3 - 0.7im)
            h1 = PauliSum(["Y"], [c])
            @test qmat(quantum_object(h1)) ≈ c .* ComplexF64[0 -im; im 0] atol=1e-15
            @test pauli_sum_approx(pauli_sum(quantum_object(h1)), h1)
        end

        # Zero operators for n = 0, 1, 3
        for n in (0, 1, 3)
            hz = PauliSum(n, ComplexF64)
            qoz = quantum_object(hz)
            @test isoper(qoz)
            @test size(qoz) == (1 << n, 1 << n)
            @test iszero(qmat(qoz))
            hz_back = pauli_sum(qoz)
            @test hz_back.nqubits == n
            @test isempty(hz_back)
        end

        # 0-qubit scalar operator
        h0 = PauliSum(0, [PauliString("")], [2.5 - 1.25im])
        qo0 = quantum_object(h0)
        @test size(qo0) == (1, 1)
        @test qmat(qo0) == fill(2.5 - 1.25im, 1, 1)
        @test pauli_sum_approx(pauli_sum(qo0), h0)

        # Real antisymmetric matrix yields purely imaginary Y coefficient
        asym = Qobj([0.0 3.0; -3.0 0.0]; dims=(2,))
        @test pauli_sum_approx(pauli_sum(asym), PauliSum(["Y"], [3.0im]))

        # Dense random matrix (both tensor dims and flat dims) and sparse/dense parity
        rng = MersenneTwister(42)
        for n in 1:4
            mat = randn(rng, ComplexF64, 1 << n, 1 << n)
            qo_tensor = Qobj(mat; dims=ntuple(_ -> 2, n))
            qo_flat = Qobj(mat; dims=(1 << n,))
            h_tensor = pauli_sum(qo_tensor)
            h_flat = pauli_sum(qo_flat)
            @test pauli_sum_approx(h_tensor, h_flat)
            @test pauli_sum_approx(h_tensor, pauli_sum(to_sparse(qo_tensor)))
            @test qmat(quantum_object(h_tensor)) ≈ mat atol=1e-12
        end

        # atol filtering
        noisy = qmat(quantum_object(PauliSum(["ZI", "XX"], [1.0, 1e-9])))
        @test pauli_sum_approx(pauli_sum(Qobj(noisy; dims=(2, 2)); atol=1e-8), PauliSum(["ZI"], [1.0]))
        @test pauli_sum_approx(pauli_sum(Qobj(noisy; dims=(2, 2)); atol=0.0), PauliSum(["ZI", "XX"], [1.0, 1e-9]))

        # Float32 / ComplexF32 type preservation
        h32 = PauliSum(["XY"], Float32[2.0])
        qo32 = quantum_object(h32)
        @test eltype(qmat(qo32)) === ComplexF32
        @test eltype(pauli_sum(qo32).coeffs) === ComplexF32
        @test qmat(qo32) ≈ ref_pauli_sum_matrix(h32) atol=1e-6

        # Sparse high-qubit roundtrip (no dense allocation in quantum_object)
        h10 = build_tfim_pauli_sum(10; J=1.3, g=-0.4)
        qo10 = quantum_object(h10)
        @test QuantumToolbox.issparse(get_data(qo10))
        @test size(qo10) == (1024, 1024)
        @test pauli_sum_approx(pauli_sum(qo10; max_qubits=10), h10)

        # Guards and validation
        @test_throws ArgumentError quantum_object(PauliSum(13, ComplexF64))
        @test_throws ArgumentError quantum_object(PauliSum(["XYZ"], [1.0]); max_qubits=2)
        @test_throws ArgumentError pauli_sum(Qobj(zeros(ComplexF64, 512, 512); dims=(512,)))
        @test_throws ArgumentError pauli_sum(qo_xz; max_qubits=1)
        @test_throws ArgumentError pauli_sum(basis(2, 0))
        @test_throws ArgumentError pauli_sum(spre(sigmax()))
        @test_throws ArgumentError pauli_sum(Qobj(zeros(3, 3); dims=(3,)))
        @test_throws ArgumentError pauli_sum(Qobj(zeros(6, 6); dims=(2, 3)))
        @test_throws ArgumentError pauli_sum(Qobj(zeros(8, 8); dims=(2, 4)))
        @test_throws ArgumentError pauli_sum(qo_xz; atol=-1.0)
        @test_throws ArgumentError pauli_sum(qo_xz; atol=NaN)
        @test_throws ArgumentError pauli_sum(qo_xz; max_qubits=-1)
    end

    @testset "to_mps (ITensorsExt)" begin
        rng = MersenneTwister(123)

        # Big-endian product state: |q1=0, q2=1> -> computational index 1 + 1 = 2
        s2 = siteinds("Qubit", 2)
        t_q1 = reshape(ComplexF64[1.0, 0.0], 1, 2, 1)
        t_q2 = reshape(ComplexF64[0.0, 1.0], 1, 2, 1)
        psi_prod = to_mps([t_q1, t_q2], s2)
        vec_prod = vec(Array(contract(psi_prod), reverse(s2)...))
        @test vec_prod ≈ [0.0, 1.0, 0.0, 0.0] atol=1e-15
        @test vec_prod ≈ ref_dense_mps([t_q1, t_q2]) atol=1e-15

        # Single-site MPS (complex)
        s1 = siteinds("Qubit", 1)
        t1 = reshape(ComplexF64[0.6, 0.8im], 1, 2, 1)
        psi1 = to_mps([t1], s1)
        @test length(psi1) == 1
        @test vec(Array(contract(psi1), s1...)) ≈ [0.6, 0.8im] atol=1e-15

        # Multi-site random complex MPS, including views and untagged indices
        bonds = [1, 3, 5, 2, 1]
        tensors = [randn(rng, ComplexF64, bonds[i], 2, bonds[i + 1]) for i in 1:4]
        for sites in (siteinds("Qubit", 4), siteinds("S=1/2", 4), [Index(2, "custom=$i") for i in 1:4])
            psi = to_mps(tensors, sites)
            @test linkdims(psi) == [3, 5, 2]
            @test vec(Array(contract(psi), reverse(sites)...)) ≈ ref_dense_mps(tensors) atol=1e-12
        end

        # View inputs (simulating slice of 4D batched_dmrg tensors)
        batched = [randn(rng, Float32, bonds[i], 2, bonds[i + 1], 3) for i in 1:4]
        views_k = [@view A[:, :, :, 2] for A in batched]
        s4 = siteinds("Qubit", 4)
        psi_v = to_mps(views_k, s4)
        @test vec(Array(contract(psi_v), reverse(s4)...)) ≈ ref_dense_mps(views_k) atol=1e-5

        # Validation
        @test_throws ArgumentError to_mps(Array{Float64,3}[], Index[])
        @test_throws DimensionMismatch to_mps(tensors, s2)
        @test_throws DimensionMismatch to_mps([zeros(1, 3, 1)], s1)
        @test_throws DimensionMismatch to_mps([zeros(2, 2, 1)], s1)
        @test_throws DimensionMismatch to_mps([zeros(1, 2, 2)], s1)
        @test_throws DimensionMismatch to_mps([zeros(1, 2, 2), zeros(3, 2, 1)], s2)
        s_qn = siteinds("Qubit", 2; conserve_qns=true)
        @test_throws ArgumentError to_mps([t_q1, t_q2], s_qn)
    end

    @testset "PauliSum <-> ITensorMPS.MPO (PauliMPOExt)" begin
        # Right-end LSB ordering and complex phases across site types
        h = PauliSum(["XZI", "ZXI", "YII", "IYZ", "III", "XYZ", "YYY"],
                     [1.1 - 0.2im, -0.8 + 0.4im, 1.5im, -0.9, 2.3 + 0.1im, 0.5 + 0.7im, -0.6im])
        ref_mat = ref_pauli_sum_matrix(h)
        for sites in (siteinds("Qubit", 3), siteinds("S=1/2", 3), [Index(2, "p=$i") for i in 1:3])
            mpo = to_mpo(h, sites)
            @test ref_contract_mpo(mpo, sites) ≈ ref_mat atol=1e-13
            @test pauli_sum_approx(pauli_sum(mpo), h)
        end

        # Single-site MPO roundtrip
        s1 = siteinds("Qubit", 1)
        h1 = PauliSum(["I", "X", "Y", "Z"], [0.5, -1.2, 0.7im, 2.0 - 0.3im])
        mpo1 = to_mpo(h1, s1)
        @test ref_contract_mpo(mpo1, s1) ≈ ref_pauli_sum_matrix(h1) atol=1e-14
        @test pauli_sum_approx(pauli_sum(mpo1), h1)

        # Zero operator
        for n in (1, 4)
            sn = siteinds("Qubit", n)
            hz = PauliSum(n, ComplexF64)
            mpoz = to_mpo(hz, sn)
            @test all(==(1), linkdims(mpoz))
            @test iszero(ref_contract_mpo(mpoz, sn))
            hz_back = pauli_sum(mpoz)
            @test hz_back.nqubits == n
            @test isempty(hz_back)
        end

        # Independent OpSum cross-check (TFIM)
        n_tfim = 6
        s_tfim = siteinds("Qubit", n_tfim)
        os = OpSum()
        for i in 1:(n_tfim - 1)
            os += 1.3, "Z", i, "Z", i + 1
        end
        for i in 1:n_tfim
            os += -0.6, "X", i
        end
        mpo_os = MPO(os, s_tfim)
        h_tfim = build_tfim_pauli_sum(n_tfim; J=1.3, g=-0.6)
        @test pauli_sum_approx(pauli_sum(mpo_os), h_tfim)
        @test ref_contract_mpo(to_mpo(h_tfim, s_tfim), s_tfim) ≈ ref_contract_mpo(mpo_os, s_tfim) atol=1e-13

        # Large-n compact MPO roundtrip (avoids 2^n explosion)
        s30 = siteinds("Qubit", 30)
        h30 = build_tfim_pauli_sum(30; J=1.1, g=0.5)
        mpo30 = to_mpo(h30, s30)
        @test maximum(linkdims(mpo30)) <= 3
        @test pauli_sum_approx(pauli_sum(mpo30), h30)

        s20 = siteinds("Qubit", 20)
        h20 = build_xxz_pauli_sum(20; s=0.31, delta=-0.8)
        mpo20 = to_mpo(h20, s20)
        @test maximum(linkdims(mpo20)) <= 5
        @test pauli_sum_approx(pauli_sum(mpo20), h20)

        # Multi-word PauliString (> 64 qubits)
        s70 = siteinds("Qubit", 70)
        h70 = build_tfim_pauli_sum(70; J=-0.9, g=0.4)
        mpo70 = to_mpo(h70, s70)
        @test maximum(linkdims(mpo70)) <= 3
        @test pauli_sum_approx(pauli_sum(mpo70), h70)

        # atol filtering
        s2 = siteinds("Qubit", 2)
        h_noisy = PauliSum(["ZZ", "IX"], [1.0, 1e-10])
        mpo_noisy = to_mpo(h_noisy, s2)
        @test pauli_sum_approx(pauli_sum(mpo_noisy; atol=1e-8), PauliSum(["ZZ"], [1.0]))
        @test pauli_sum_approx(pauli_sum(mpo_noisy; atol=0.0), h_noisy)

        # Limits and validation
        @test_throws ArgumentError to_mpo(PauliSum(0, ComplexF64), Index[])
        @test_throws DimensionMismatch to_mpo(h_noisy, s1)
        @test_throws DimensionMismatch to_mpo(h_noisy, [Index(3), Index(2)])
        @test_throws ArgumentError to_mpo(h_noisy, siteinds("Qubit", 2; conserve_qns=true))
        @test_throws ArgumentError to_mpo(h_tfim, s_tfim; max_bond_dim=1)
        @test_throws ArgumentError pauli_sum(mpo_os; max_terms=5)
        @test_throws ArgumentError pauli_sum(mpo_os; max_nodes=3)
        @test_throws ArgumentError pauli_sum(mpo_os; atol=-1.0)
        @test_throws ArgumentError pauli_sum(mpo_os; atol=Inf)

        # All-Pauli product MPO (bond dim 1, 4^10 terms) must trip max_terms without OOM
        s10 = siteinds("Qubit", 10)
        all_p = ComplexF64[1 0; 0 1] + ComplexF64[0 1; 1 0] + ComplexF64[0 -im; im 0] + ComplexF64[1 0; 0 -1]
        mpo_dense = MPO([ITensor(all_p, s10[i]', s10[i]) for i in 1:10])
        @test_throws ArgumentError pauli_sum(mpo_dense; max_terms=1000)

        # Ambiguous unprimed physical indices
        t_amb = ITensor(zeros(ComplexF64, 2, 2), Index(2, "a"), Index(2, "b"))
        @test_throws ArgumentError pauli_sum(MPO([t_amb]))
    end

    @testset "Cross-ecosystem consistency (QuKitCore / QuantumToolbox / ITensorMPS)" begin
        rng = MersenneTwister(999)
        n = 4
        sites = siteinds("Qubit", n)
        # Random complex non-Hermitian PauliSum
        paulis = ['I', 'X', 'Y', 'Z']
        terms = [String([paulis[rand(rng, 1:4)] for _ in 1:n]) for _ in 1:12]
        coeffs = randn(rng, ComplexF64, 12)
        h = PauliSum(n, terms, coeffs)

        qo = quantum_object(h)
        mpo = to_mpo(h, sites)
        @test qmat(qo) ≈ ref_contract_mpo(mpo, sites) atol=1e-12
        @test pauli_sum_approx(pauli_sum(qo), pauli_sum(mpo))

        # Random complex MPS expectation value agrees across all representations
        bonds = [1, 2, 4, 2, 1]
        tensors = [randn(rng, ComplexF64, bonds[i], 2, bonds[i + 1]) for i in 1:n]
        psi_mps = to_mps(tensors, sites)
        psi_vec = ref_dense_mps(tensors)
        psi_vec ./= norm(psi_vec)
        @test dot(psi_vec, qmat(qo) * psi_vec) ≈ inner(psi_mps', mpo, psi_mps) / inner(psi_mps, psi_mps) atol=1e-12

        # batched_dmrg output -> to_mps & XXZ PauliSum -> to_mpo / quantum_object
        L = 6
        s_val = 0.37
        delta = -1.2
        res = batched_dmrg(L, [s_val]; chi=8, delta)
        tensors_dmrg = [A[:, :, :, 1] for A in res.tensors]
        sL = siteinds("Qubit", L)
        psi_dmrg = to_mps(tensors_dmrg, sL)
        h_xxz = build_xxz_pauli_sum(L; s=s_val, delta)
        mpo_xxz = to_mpo(h_xxz, sL)
        qo_xxz = quantum_object(h_xxz)
        psi_dmrg_vec = ref_dense_mps(tensors_dmrg)
        e_mpo = real(inner(psi_dmrg', mpo_xxz, psi_dmrg))
        e_qt = real(dot(psi_dmrg_vec, qmat(qo_xxz) * psi_dmrg_vec))
        @test norm(psi_dmrg) ≈ 1.0 atol=1e-12
        @test e_mpo ≈ res.energies[1] atol=1e-10
        @test e_qt ≈ res.energies[1] atol=1e-10

        # QuKitExt: pauli_sum(::XXZChain) matches QuantumToolbox, ITensorMPS, and ED
        chain = XXZChain(L, s_val; delta)
        h_chain = pauli_sum(chain)
        @test pauli_sum_approx(h_chain, h_xxz)
        @test qmat(quantum_object(h_chain)) ≈ qmat(qo_xxz) atol=1e-12
        @test low_energy(chain).energies[1] ≈ res.energies[1] atol=1e-10
    end

    @testset "QuKitExt model-agnostic PauliSum DMRG & ED" begin
        @testset "PauliSum device selection" begin
            h = pauli_sum(XXZChain(4, 0.53))
            spin = spin_sector(4)
            sym = symmetry_sector(4)
            opts = (; chi=4, sweeps_fp32=0, sweeps_fp64=1, return_tensors=false)
            cases = (
                (; kwargs...) -> sector_map(h; kwargs...).rowptr,
                (; kwargs...) -> sector_map(h, spin; kwargs...).rowptr,
                (; kwargs...) -> sector_map(h, sym; kwargs...).rowptr,
                (; kwargs...) -> low_energy(h; rng=Xoshiro(1), kwargs...).vectors[1],
                (; kwargs...) -> low_energy(h, spin; rng=Xoshiro(1), kwargs...).vectors[1],
                (; kwargs...) -> low_energy(h, sym; rng=Xoshiro(1), kwargs...).vectors[1],
                (; kwargs...) -> batched_ed([h], ones(1, 1); sector=spin, kwargs...).values,
                (; kwargs...) -> batched_dmrg([h]; opts..., kwargs...).energies,
                (; kwargs...) -> batched_dmrg(h; opts..., kwargs...).energy,
                (; kwargs...) -> solve_dmrg(h; opts..., kwargs...).energy,
            )
            ed = Base.get_extension(QuantumToolboxAddons, :EDCUDAExt)
            cuda_available = !isnothing(ed) && ed.is_functional()
            for run in cases
                cpu = run(; device=:cpu)
                for result in (run(), run(; device=:auto))
                    @test result isa Union{Array,Number}
                    @test result ≈ cpu
                end
                @test_throws ArgumentError run(; device=:invalid)
                if !cuda_available
                    @test_throws ArgumentError run(; device=:gpu)
                end
            end

            if cuda_available
                coeffs = ones(1, 128)
                cpu = batched_ed([h], coeffs; nev=2, device=:cpu)
                @test eltype(cpu.values) === Float32
                @test batched_ed([h], coeffs; nev=2) == cpu
                @test batched_ed([h], coeffs; nev=2, device=:auto) == cpu
                @test batched_ed([h], coeffs; nev=2, device=:gpu).values ≈ cpu.values

                L = 17
                labels = ["I"^(j - 1) * "X" * "I"^(L - j) for j in 1:8]
                large = PauliSum(labels, fill(-1.0, length(labels)))
                @test sector_map(large; device=:gpu).rowptr isa ed.CuVector
                gpu = low_energy(large; device=:gpu, rng=Xoshiro(7))
                @test only(gpu.vectors) isa ed.CuVector
                for kwargs in ((;), (; device=:auto))
                    @test sector_map(large; kwargs...).rowptr isa Vector
                    res = low_energy(large; kwargs..., rng=Xoshiro(7))
                    @test only(res.vectors) isa Vector
                    @test res.energies ≈ gpu.energies
                end
            end
        end

        # 1. Non-U(1) TFIM via PauliSum -> native DenseMPO, batched_dmrg, and full-space low_energy
        L = 8
        hs = [0.4, 1.0, 1.6]
        ps_tfim = map(hs) do h
            labels = String[]
            coeffs = Float64[]
            for j in 1:(L - 1)
                push!(labels, "I"^(j - 1) * "ZZ" * "I"^(L - j - 1))
                push!(coeffs, -1.0)
            end
            for j in 1:L
                push!(labels, "I"^(j - 1) * "X" * "I"^(L - j))
                push!(coeffs, -h)
            end
            PauliSum(labels, coeffs)
        end
        mpo0 = to_mpo(ps_tfim[2])
        @test mpo0 isa DenseMPO{Float64}
        @test dense_matrix(mpo0) ≈ real.(qmat(quantum_object(ps_tfim[2]))) atol=1e-12

        dmrg_tfim = batched_dmrg(ps_tfim; chi=16, sweeps_fp32=2, sweeps_fp64=4, krylov_dim=10, seed=7)
        for (k, h) in enumerate(hs)
            ed_full = low_energy(ps_tfim[k]; nev=2, tol=1e-11, rng=Xoshiro(11))
            @test abs(dmrg_tfim.energies[k] - ed_full.energies[1]) < 1e-10
            @test abs(ed_full.energies[1] - ising_ground_energy(L; J=1.0, field=h)) < 1e-10
        end

        # 2. Complex DM spin chain via PauliSum -> complex DenseMPO, dmrg (nstates=2), and SpinSector ED
        L2 = 6
        labels_dm = String[]
        coeffs_dm = Float64[]
        for j in 1:(L2 - 1)
            pref, suf = "I"^(j - 1), "I"^(L2 - j - 1)
            append!(labels_dm, [pref * "XX" * suf, pref * "YY" * suf, pref * "ZZ" * suf,
                                pref * "XY" * suf, pref * "YX" * suf])
            append!(coeffs_dm, [1.0, 1.0, 0.6, 0.5, -0.5])
        end
        ps_dm = PauliSum(labels_dm, coeffs_dm)
        mpo_dm = to_mpo(ps_dm)
        @test mpo_dm isa DenseMPO{ComplexF64}
        @test dense_matrix(mpo_dm) ≈ qmat(quantum_object(ps_dm)) atol=1e-12

        ed_dm_sec = low_energy(ps_dm; down=3, nev=2, tol=1e-11, rng=Xoshiro(19))
        ed_dm_full = low_energy(ps_dm; nev=2, tol=1e-11, rng=Xoshiro(19))
        dmrg_dm = solve_dmrg(ps_dm; chi=16, sweeps_fp32=2, sweeps_fp64=6, krylov_dim=12, nstates=2, ortho_weight=40.0, seed=23)
        @test dmrg_dm.energies ≈ ed_dm_full.energies atol=1e-9
        @test ed_dm_sec.energies[1] ≈ ed_dm_full.energies[1] atol=1e-10

        # 3. SymmetrySector ED directly from PauliSum (J1-J2 Heisenberg with spin_flip + spatial_reflection)
        L3 = 8
        labels_j12 = String[]
        coeffs_j12 = Float64[]
        for j in 1:(L3 - 1), ax in ("XX", "YY", "ZZ")
            push!(labels_j12, "I"^(j - 1) * ax * "I"^(L3 - j - 1))
            push!(coeffs_j12, 1.0)
        end
        for j in 1:(L3 - 2), ax in ("X", "Y", "Z")
            push!(labels_j12, "I"^(j - 1) * ax * "I" * ax * "I"^(L3 - j - 2))
            push!(coeffs_j12, 0.35)
        end
        ps_j12 = PauliSum(labels_j12, coeffs_j12)
        ed_j12_spin = low_energy(ps_j12; down=4, nev=1, tol=1e-11, rng=Xoshiro(5))
        ed_j12_sym = low_energy(ps_j12; down=4, symmetries=[spin_flip(L3; parity=1), spatial_reflection(L3; parity=1)],
                                nev=2, tol=1e-11, rng=Xoshiro(5))
        @test abs(ed_j12_sym.energies[1] - ed_j12_spin.energies[1]) < 1e-10
        dmrg_j12 = solve_dmrg(ps_j12; chi=24, sweeps_fp32=2, sweeps_fp64=6, krylov_dim=12, seed=5)
        @test abs(dmrg_j12.energy - ed_j12_spin.energies[1]) < 1e-9

        # 4. batched_ed directly from PauliSum basis (full space TFIM + SymmetrySector J1-J2)
        h_zz = PauliSum(["I"^(j - 1) * "ZZ" * "I"^(6 - j - 1) for j in 1:5], fill(-1.0, 5))
        h_x = PauliSum(["I"^(j - 1) * "X" * "I"^(6 - j) for j in 1:6], fill(-1.0, 6))
        h_vals = [0.2, 0.7, 1.0, 1.5]
        c_tfim = vcat(ones(1, length(h_vals)), reshape(h_vals, 1, :))
        @test eltype(batched_ed([h_zz, h_x], c_tfim; nev=2).values) === Float32
        bed = batched_ed([h_zz, h_x], c_tfim; nev=2, precision=Float64)
        for (k, hv) in enumerate(h_vals)
            @test abs(bed.values[1, k] - ising_ground_energy(6; J=1.0, field=hv)) < 1e-11
        end
        sec_j12 = symmetry_sector(8; down=4, z2=1, refl=1)
        h_nn = PauliSum(["I"^(j - 1) * ax * "I"^(7 - j) for j in 1:7 for ax in ("XX", "YY", "ZZ")], ones(21))
        h_nnn = PauliSum(["I"^(j - 1) * ax * "I" * ax * "I"^(6 - j) for j in 1:6 for ax in ("X", "Y", "Z")], ones(18))
        bed_sec = batched_ed([h_nn, h_nnn], [1.0 1.0; 0.0 0.35]; sector=sec_j12, nev=2, precision=Float64)
        @test bed_sec.values[:, 2] ≈ ed_j12_sym.energies atol=1e-10
    end
end
