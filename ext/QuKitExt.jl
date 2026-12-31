module QuKitExt

using QuKitCore
using Random
import QuantumToolboxAddons
import QuantumToolboxAddons: pauli_sum, to_mpo, solve_dmrg, batched_dmrg, sector_map, low_energy,
                             batched_ed, XXZChain, DenseMPO, pauli_mpo, SpinSector, SymmetrySector,
                             SymmetryMap, DiscreteSymmetry, spin_sector, symmetry_sector, project_operator

function pauli_sum(h::XXZChain)
    labels, coeffs = String[], Float64[]
    for j in 1:(h.L - 1), axis in ("XX", "YY", "ZZ")
        push!(labels, "I"^(j - 1) * axis * "I"^(h.L - j - 1))
        push!(coeffs, (isodd(j) ? 1 - h.s : h.s) * exp(axis == "ZZ" ? h.delta : -h.delta))
    end
    return PauliSum(labels, coeffs)
end

@inline function _pauli_code(p::PauliString, q::Int)::UInt8
    w = ((q - 1) >>> 6) + 1
    b = (q - 1) & 63
    @inbounds x = (p.xmask[w] >>> b) & UInt64(1)
    @inbounds z = (p.zmask[w] >>> b) & UInt64(1)
    if x == 0
        return z == 0 ? UInt8(0) : UInt8(3)
    else
        return z == 0 ? UInt8(1) : UInt8(2)
    end
end

function _paulisum_terms(h::PauliSum)
    n = h.nqubits
    terms = Vector{Tuple{Vector{UInt8},ComplexF64}}(undef, length(h.terms))
    for (k, (p, c)) in enumerate(zip(h.terms, h.coeffs))
        codes = Vector{UInt8}(undef, n)
        for q in 1:n
            codes[q] = _pauli_code(p, q)
        end
        terms[k] = (codes, ComplexF64(c))
    end
    return terms
end

"""
    to_mpo(h::PauliSum; max_bond_dim=512, force_complex=false) -> DenseMPO

Convert any `QuKitCore.PauliSum` into a lossless compressed native `DenseMPO`
(no ITensors dependency; feeds directly into `dmrg` / `batched_dmrg` on CPU or CUDA GPU).
"""
function to_mpo(h::PauliSum; max_bond_dim::Integer=512, force_complex::Bool=false)
    return pauli_mpo(h.nqubits, _paulisum_terms(h); max_bond_dim=max_bond_dim, force_complex=force_complex)
end

"""
    batched_dmrg(hs::AbstractVector{<:PauliSum}; device=:cpu, penalty_terms=nothing,
                 max_bond_dim=512, kwargs...)

Run model-agnostic CPU/CUDA GPU `batched_dmrg` directly on a batch of `QuKitCore.PauliSum` Hamiltonians.
Device selection and optional diagnostics follow the `DenseMPO` overload.
"""
function batched_dmrg(hs::AbstractVector{<:PauliSum};
                      penalty_terms::Union{Nothing,AbstractVector{<:PauliSum}}=nothing,
                      max_bond_dim::Integer=512, force_complex::Bool=false, kwargs...)
    mpos = [to_mpo(h; max_bond_dim=max_bond_dim, force_complex=force_complex) for h in hs]
    pm = isnothing(penalty_terms) ? nothing :
         [to_mpo(p; max_bond_dim=max_bond_dim, force_complex=force_complex) for p in penalty_terms]
    return batched_dmrg(mpos; penalty_mpos=pm, kwargs...)
end

"""
    solve_dmrg(h::PauliSum; device=:cpu, penalty=nothing, max_bond_dim=512, kwargs...)

Run model-agnostic CPU/CUDA GPU `solve_dmrg` directly on a single `QuKitCore.PauliSum`.
Device selection and optional diagnostics follow the `DenseMPO` overload with a batch of one Hamiltonian.
"""
function solve_dmrg(h::PauliSum; penalty::Union{Nothing,PauliSum}=nothing,
                    max_bond_dim::Integer=512, force_complex::Bool=false, kwargs...)
    mpo = to_mpo(h; max_bond_dim=max_bond_dim, force_complex=force_complex)
    pm = isnothing(penalty) ? nothing : to_mpo(penalty; max_bond_dim=max_bond_dim, force_complex=force_complex)
    return solve_dmrg(mpo; penalty_mpo=pm, kwargs...)
end

batched_dmrg(h::PauliSum; kwargs...) = solve_dmrg(h; kwargs...)

# ─────────────────────────────────────────────────────────────────────────────
# Model-agnostic PauliSum ED (full space, SpinSector, SymmetrySector; CPU + GPU)
# ─────────────────────────────────────────────────────────────────────────────

function _paulisum_bitmasks(h::PauliSum)
    L = h.nqubits
    L <= 63 || throw(ArgumentError("ED supports at most 63 qubits, got $L"))
    xmasks = UInt64[]
    zmasks = UInt64[]
    yphases = ComplexF64[]
    complex_op = false
    for (p, c) in zip(h.terms, h.coeffs)
        iszero(c) && continue
        xm = UInt64(0)
        zm = UInt64(0)
        ny = 0
        for q in 1:L
            code = _pauli_code(p, q)
            bit = UInt64(1) << (L - q)
            if code == UInt8(1)
                xm |= bit
            elseif code == UInt8(2)
                xm |= bit
                zm |= bit
                ny += 1
            elseif code == UInt8(3)
                zm |= bit
            end
        end
        coeff_eff = ComplexF64(c) * (im^ny)
        if abs(imag(coeff_eff)) > 1e-14
            complex_op = true
        end
        push!(xmasks, xm)
        push!(zmasks, zm)
        push!(yphases, coeff_eff)
    end
    return xmasks, zmasks, yphases, complex_op
end

function _paulisum_row_fn(h::PauliSum)
    xmasks, zmasks, yphases, complex_op = _paulisum_bitmasks(h)
    nterms = length(xmasks)
    row_fn = function (word::UInt64)
        out = Vector{Tuple{UInt64,ComplexF64}}(undef, nterms)
        @inbounds for k in 1:nterms
            dest = word ⊻ xmasks[k]
            sgn = isodd(count_ones(dest & zmasks[k])) ? -1.0 : 1.0
            out[k] = (dest, yphases[k] * sgn)
        end
        return out
    end
    return row_fn, complex_op
end

"""
    sector_map(h::PauliSum, s::Union{SpinSector,SymmetrySector}; device=:cpu, precision=Float64)

Build a CSR `SymmetryMap` for a `PauliSum` on the given sector.
Device selection follows [`project_operator`](@ref).
"""
function sector_map(h::PauliSum, s::Union{SpinSector,SymmetrySector};
                    device=:cpu, precision::Type{<:AbstractFloat}=Float64)
    L = s isa SpinSector ? s.L : s.spin.L
    h.nqubits == L || throw(DimensionMismatch("PauliSum nqubits $(h.nqubits) != sector L=$L"))
    row_fn, complex_op = _paulisum_row_fn(h)
    return project_operator(row_fn, s; device=device, precision=precision, complex_op=complex_op)
end

"""
    sector_map(h::PauliSum; device=:cpu, precision=Float64)

Build a CSR `SymmetryMap` for a `PauliSum` on the full `2^L` space.
Device selection follows [`project_operator`](@ref).
"""
function sector_map(h::PauliSum; device=:cpu, precision::Type{<:AbstractFloat}=Float64)
    row_fn, complex_op = _paulisum_row_fn(h)
    return project_operator(row_fn, h.nqubits; device=device, precision=precision, complex_op=complex_op)
end

"""
    low_energy(h::PauliSum, s::Union{SpinSector,SymmetrySector}; nev=1, device=:cpu, kwargs...)

Compute the lowest `nev` eigenpairs of a `PauliSum` on the given sector.
Device selection follows [`sector_map`](@ref). Ritz vectors reside on the selected device.
"""
function low_energy(h::PauliSum, s::Union{SpinSector,SymmetrySector};
                    nev::Integer=1, device=:cpu, precision::Type{<:AbstractFloat}=Float64,
                    tol::Real=1e-11, maxiter::Integer=100, rng=Random.default_rng())
    a = sector_map(h, s; device=device, precision=precision)
    return low_energy(a, s; device, nev, tol, maxiter, rng)
end

"""
    low_energy(h::PauliSum; down=nothing, symmetries=nothing, nev=1, device=:cpu,
               precision=Float64, tol=1e-11, maxiter=100, rng=Random.default_rng())

Model-agnostic low-energy ED for any `QuKitCore.PauliSum` on CPU or CUDA GPU:
- `down=nothing, symmetries=nothing`: full `2^L` Hilbert space (supports non-U(1) models like TFIM/XYZ).
- `down=<Int>, symmetries=nothing`: fixed magnetization `SpinSector(L, down)`.
- `symmetries=<Vector{DiscreteSymmetry}>`: arbitrary Abelian `SymmetrySector` on `spin_sector(L, down)`
  (defaults `down = L ÷ 2` if omitted).

Device selection follows [`sector_map`](@ref). Ritz vectors reside on the selected device.
"""
function low_energy(h::PauliSum;
                    down::Union{Nothing,Integer}=nothing,
                    symmetries::Union{Nothing,AbstractVector{<:DiscreteSymmetry}}=nothing,
                    nev::Integer=1, device=:cpu, precision::Type{<:AbstractFloat}=Float64,
                    tol::Real=1e-11, maxiter::Integer=100, rng=Random.default_rng())
    if !isnothing(symmetries)
        d = isnothing(down) ? (h.nqubits ÷ 2) : Int(down)
        sec = symmetry_sector(spin_sector(h.nqubits, d), symmetries)
        return low_energy(h, sec; nev=nev, device=device, precision=precision, tol=tol, maxiter=maxiter, rng=rng)
    elseif !isnothing(down)
        sec = spin_sector(h.nqubits, Int(down))
        return low_energy(h, sec; nev=nev, device=device, precision=precision, tol=tol, maxiter=maxiter, rng=rng)
    end
    a = sector_map(h; device=device, precision=precision)
    return low_energy(a; device, nev, tol, maxiter, rng)
end

function _symmetry_map_to_dense(a::SymmetryMap)
    n = size(a, 1)
    T = eltype(a.nzval)
    M = zeros(T, n, n)
    rp, cv, nz = Vector(a.rowptr), Vector(a.colval), Vector(a.nzval)
    @inbounds for r in 1:n
        for p in rp[r]:(rp[r + 1] - 1)
            M[r, cv[p]] = nz[p]
        end
    end
    return M
end

"""
    batched_ed(basis_ops::AbstractVector{<:PauliSum}, coeffs::AbstractMatrix{<:Number};
               sector=nothing, device=:cpu, precision=Float32, batch_size=nothing,
               vectors=true, nev=nothing)

High-throughput batched dense ED directly from a basis of `QuKitCore.PauliSum`
operators (optionally projected onto a `SpinSector` or `SymmetrySector`) and an
`(M, B)` coefficient matrix, on CPU or CUDA GPU.
The basis matrices are built on the CPU. Device and precision selection
follows the dense overload of [`batched_ed`](@ref).
"""
function batched_ed(
    basis_ops::AbstractVector{<:PauliSum},
    coeffs::AbstractMatrix{<:Number};
    sector::Union{Nothing,SpinSector,SymmetrySector}=nothing,
    device=:cpu,
    precision::Type{<:AbstractFloat}=Float32,
    batch_size::Union{Nothing,Integer}=nothing,
    vectors::Bool=true,
    nev::Union{Nothing,Integer}=nothing,
)
    !isempty(basis_ops) || throw(ArgumentError("expected at least one PauliSum basis operator"))
    dense_ops = map(basis_ops) do h
        a = isnothing(sector) ? sector_map(h; device=:cpu, precision=precision) :
            sector_map(h, sector; device=:cpu, precision=precision)
        _symmetry_map_to_dense(a)
    end
    return batched_ed(dense_ops, coeffs; device=device, precision=precision,
                      batch_size=batch_size, vectors=vectors, nev=nev)
end

end
