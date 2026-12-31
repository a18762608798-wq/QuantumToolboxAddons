# General Abelian discrete symmetry-sector projection for exact diagonalization.
#
# Works on any `SpinSector(L, down)` (big-endian bitstrings: site 1 is bit L-1,
# site L is bit 0) with any commuting set of finite-order discrete symmetries
# (spin flip, spatial reflection, cyclic translation / momentum, arbitrary site
# permutations, or custom basis bijections). Supports both real (±1) and complex
# (exp(2πi k / m)) characters, arbitrary operator projection (matrix-free bond
# actions, dense/sparse matrices, and XXZChain), and CUDA GPU CSR matvec.

"""
    DiscreteSymmetry(action, order, sector)

A finite-order bijection `action(::UInt64) -> ::UInt64` on `L`-bit big-endian
computational basis states with `action^order == identity` and symmetry sector
quantum number `sector ∈ 0:(order - 1)` corresponding to eigenvalue
`character = cis(2π * sector / order)`.
"""
struct DiscreteSymmetry{F}
    action::F
    order::Int
    sector::Int
    character::ComplexF64
    function DiscreteSymmetry(action::F, order::Integer, sector::Integer) where {F}
        ord = Int(order)
        ord >= 1 || throw(ArgumentError("symmetry order must be ≥ 1, got $ord"))
        sec = mod(Int(sector), ord)
        ch = if sec == 0
            ComplexF64(1.0)
        elseif iseven(ord) && 2 * sec == ord
            ComplexF64(-1.0)
        else
            cis(2π * sec / ord)
        end
        new{F}(action, ord, sec, ch)
    end
end

"""
    discrete_symmetry(action, order; sector=0) -> DiscreteSymmetry

Construct a custom discrete symmetry generator of finite order `order`.
"""
discrete_symmetry(action, order::Integer; sector::Integer=0) =
    DiscreteSymmetry(action, order, sector)

"""
    spin_flip(L; parity=1) -> DiscreteSymmetry

Global Z₂ spin-flip symmetry `X^⊗L` on `L` sites with `parity ∈ (-1, 1)`.
"""
function spin_flip(L::Integer; parity::Integer=1)
    L >= 1 || throw(ArgumentError("L must be ≥ 1, got $L"))
    parity in (-1, 1) || throw(ArgumentError("spin_flip parity must be ±1, got $parity"))
    mask = (UInt64(1) << L) - UInt64(1)
    return DiscreteSymmetry(word -> word ⊻ mask, 2, parity == 1 ? 0 : 1)
end

"""
    spatial_reflection(L; parity=1) -> DiscreteSymmetry

Spatial reflection symmetry `j ↔ L + 1 - j` on `L` sites with `parity ∈ (-1, 1)`.
"""
function spatial_reflection(L::Integer; parity::Integer=1)
    L >= 1 || throw(ArgumentError("L must be ≥ 1, got $L"))
    parity in (-1, 1) || throw(ArgumentError("spatial_reflection parity must be ±1, got $parity"))
    shift = 64 - Int(L)
    return DiscreteSymmetry(word -> bitreverse(word) >> shift, 2, parity == 1 ? 0 : 1)
end

"""
    translation(L; step=1, momentum=0) -> DiscreteSymmetry

Cyclic translation symmetry shifting site `j` to `mod1(j - step, L)` on an
`L`-site periodic chain. Has order `m = L ÷ gcd(L, step)` and eigenvalue
`exp(2πi * momentum / m)` for `momentum ∈ 0:(m - 1)`.
"""
function translation(L::Integer; step::Integer=1, momentum::Integer=0)
    n = Int(L)
    n >= 1 || throw(ArgumentError("L must be ≥ 1, got $L"))
    st = mod(Int(step), n)
    ord = st == 0 ? 1 : (n ÷ gcd(n, st))
    mask = (UInt64(1) << n) - UInt64(1)
    action = if st == 0
        word -> word
    else
        rshift = n - st
        word -> (((word << st) | (word >> rshift)) & mask)
    end
    return DiscreteSymmetry(action, ord, momentum)
end

"""
    site_permutation(L, perm; order=nothing, sector=0) -> DiscreteSymmetry

Site permutation sending the bit at site `j` (1-based, big-endian) to site
`perm[j]`. Computes permutation order automatically when `order === nothing`.
"""
function site_permutation(
    L::Integer,
    perm::AbstractVector{<:Integer};
    order::Union{Nothing,Integer}=nothing,
    sector::Integer=0,
)
    n = Int(L)
    length(perm) == n || throw(ArgumentError("perm length $(length(perm)) != L=$n"))
    p = Int.(perm)
    sort(p) == collect(1:n) || throw(ArgumentError("perm must be a permutation of 1:$n"))
    ord = if isnothing(order)
        visited = falses(n)
        acc = 1
        for i in 1:n
            visited[i] && continue
            len = 0
            cur = i
            while !visited[cur]
                visited[cur] = true
                cur = p[cur]
                len += 1
            end
            acc = lcm(acc, len)
        end
        acc
    else
        Int(order)
    end
    src_shifts = ntuple(j -> n - j, n)
    dst_shifts = ntuple(j -> n - p[j], n)
    action = function (word::UInt64)
        out = UInt64(0)
        @inbounds for j in 1:n
            bit = (word >> src_shifts[j]) & UInt64(1)
            out |= bit << dst_shifts[j]
        end
        return out
    end
    return DiscreteSymmetry(action, ord, sector)
end

struct SymmetrySector{C<:Number}
    spin::SpinSector{Vector{UInt64},Vector{Int}}
    symmetries::Vector{DiscreteSymmetry}
    representatives::Vector{UInt64}
    orbit_indices::Vector{Int32}
    orbit_phases::Vector{C}
    orbit_sizes::Vector{UInt32}
end

Base.length(s::SymmetrySector) = length(s.representatives)
Base.eltype(::Type{SymmetrySector{C}}) where {C} = C
Base.eltype(s::SymmetrySector) = eltype(typeof(s))

@inline function _spin_index(s::SpinSector, word::UInt64)
    k = s.L ÷ 2
    mask = (UInt64(1) << k) - UInt64(1)
    @inbounds return s.lowhalf[Int(word & mask) + 1] + s.highhalf[Int(word >> k) + 1]
end

# Expand finite Abelian group elements as (exponent_tuple, character) pairs
# and apply a word through the generator chain.
function _group_elements(syms::AbstractVector{<:DiscreteSymmetry})
    isempty(syms) && return [(Int[], ComplexF64(1.0))]
    elems = [(Int[], ComplexF64(1.0))]
    for sym in syms
        next = Tuple{Vector{Int},ComplexF64}[]
        sizehint!(next, length(elems) * sym.order)
        for (exps, ch) in elems
            cur_ch = ch
            for e in 0:(sym.order - 1)
                push!(next, (vcat(exps, e), cur_ch))
                cur_ch *= sym.character
            end
        end
        elems = next
    end
    return elems
end

@inline function _apply_group_element(word::UInt64, syms::Vector{DiscreteSymmetry}, exps::Vector{Int})
    w = word
    @inbounds for i in eachindex(syms)
        f = syms[i].action
        for _ in 1:exps[i]
            w = f(w)
        end
    end
    return w
end

"""
    symmetry_sector(spin::SpinSector, symmetries::AbstractVector{<:DiscreteSymmetry}) -> SymmetrySector

Project `spin` onto the joint irreducible subspace labeled by the commuting
finite-order discrete symmetries in `symmetries`.

Each surviving orbit is represented by its smallest big-endian bitstring `r`,
with normalized symmetrized basis state:
`|r; χ⟩ = (1 / √|O_r|) ∑_{x ∈ O_r} orbit_phases[x] |x⟩`,
where `orbit_phases[g(r)] = conj(χ(g))` so that `U_g |r; χ⟩ = χ(g) |r; χ⟩`.
"""
function symmetry_sector(
    spin::SpinSector{Vector{UInt64},Vector{Int}},
    symmetries::AbstractVector{<:DiscreteSymmetry},
)
    syms = DiscreteSymmetry[s for s in symmetries]
    # Validate generator orders, sector preservation, and pairwise commutativity on sample states
    nsamp = min(length(spin), 64)
    step = nsamp > 0 ? max(1, length(spin) ÷ nsamp) : 1
    for idx in 1:step:length(spin)
        w0 = spin.states[idx]
        for s in syms
            w1 = s.action(w0)
            count_ones(w1) == spin.down ||
                throw(ArgumentError("symmetry does not preserve spin sector (L=$(spin.L), down=$(spin.down))"))
            wk = w0
            for _ in 1:s.order
                wk = s.action(wk)
            end
            wk == w0 || throw(ArgumentError("symmetry action^$(s.order) != identity"))
        end
        for i in 1:length(syms), j in (i + 1):length(syms)
            a, b = syms[i].action, syms[j].action
            a(b(w0)) == b(a(w0)) ||
                throw(ArgumentError("symmetries $i and $j do not commute; Abelian group required"))
        end
    end

    all_real = all(s -> abs(imag(s.character)) < 1e-13, syms)
    C = all_real ? Float64 : ComplexF64
    group = _group_elements(syms)
    ng = length(group)
    nspin = length(spin)

    orbit_indices = zeros(Int32, nspin)
    orbit_phases = zeros(C, nspin)
    representatives = UInt64[]
    orbit_sizes = UInt32[]

    orbit_words = Vector{UInt64}(undef, ng)
    orbit_chars = Vector{ComplexF64}(undef, ng)
    seen = Dict{UInt64,ComplexF64}()
    sizehint!(seen, ng)

    for word in spin.states
        min_w = word
        @inbounds for g in 1:ng
            exps, ch = group[g]
            mw = _apply_group_element(word, syms, exps)
            orbit_words[g] = mw
            orbit_chars[g] = ch
            if mw < min_w
                min_w = mw
            end
        end
        word == min_w || continue

        # Stabilizer compatibility: if g(word) == word, character χ(g) must be 1.
        compatible = true
        empty!(seen)
        @inbounds for g in 1:ng
            mw = orbit_words[g]
            # ket phase φ(g(r)) = conj(χ(g)) so U_g |r;χ⟩ = χ(g) |r;χ⟩
            ph = conj(orbit_chars[g])
            if haskey(seen, mw)
                if abs(seen[mw] - ph) > 1e-11
                    compatible = false
                    break
                end
            else
                seen[mw] = ph
            end
        end
        compatible || continue

        push!(representatives, word)
        orb_id = Int32(length(representatives))
        push!(orbit_sizes, UInt32(length(seen)))
        for (mw, ph) in seen
            sidx = _spin_index(spin, mw)
            orbit_indices[sidx] = orb_id
            orbit_phases[sidx] = all_real ? real(ph) : ph
        end
    end
    return SymmetrySector{C}(spin, syms, representatives, orbit_indices, orbit_phases, orbit_sizes)
end

"""
    symmetry_sector(L; down=L÷2, z2=1, refl=1, momentum=nothing, symmetries=nothing, max_states=50_000_000)

Convenience constructor for `SymmetrySector` on `spin_sector(L, down)`:
- If `symmetries` is provided, uses those `DiscreteSymmetry` generators directly.
- Otherwise builds generators from the non-`nothing` keywords among `z2`
  (`spin_flip`), `refl` (`spatial_reflection`), and `momentum` (`translation`).
  Pass `z2=nothing` when `2*down != L` or when spin-flip symmetry is not desired.
"""
function symmetry_sector(
    L::Integer;
    down::Integer=L ÷ 2,
    z2::Union{Nothing,Integer}=1,
    refl::Union{Nothing,Integer}=1,
    momentum::Union{Nothing,Integer}=nothing,
    symmetries::Union{Nothing,AbstractVector{<:DiscreteSymmetry}}=nothing,
    max_states::Integer=50_000_000,
)
    L >= 2 || throw(ArgumentError("expected L ≥ 2, got $L"))
    if !isnothing(symmetries)
        spin = spin_sector(L, down; max_states=min(Int(max_states), typemax(Int32)))
        return symmetry_sector(spin, symmetries)
    end
    if !isnothing(z2) && 2 * Int(down) != Int(L)
        throw(ArgumentError("spin_flip (z2=$z2) requires 2*down == L (even L and zero magnetization); pass z2=nothing otherwise"))
    end
    syms = DiscreteSymmetry[]
    isnothing(z2) || push!(syms, spin_flip(L; parity=z2))
    isnothing(refl) || push!(syms, spatial_reflection(L; parity=refl))
    isnothing(momentum) || push!(syms, translation(L; momentum=momentum))
    spin = spin_sector(L, down; max_states=min(Int(max_states), typemax(Int32)))
    return symmetry_sector(spin, syms)
end

# ─────────────────────────────────────────────────────────────────────────────
# State expansion and projection between SymmetrySector and SpinSector
# ─────────────────────────────────────────────────────────────────────────────

"""
    expand_state(v::AbstractVector, s::SymmetrySector) -> Vector

Lift a state vector `v` from `SymmetrySector` back into `s.spin` (`Q * v`).
"""
function expand_state(v::AbstractVector, s::SymmetrySector)
    length(v) == length(s) || throw(DimensionMismatch("expected length $(length(s)), got $(length(v))"))
    T = promote_type(eltype(v), eltype(s))
    v_host = v isa Vector ? v : Vector(v)
    out = zeros(T, length(s.spin))
    @inbounds for i in eachindex(s.orbit_indices)
        orb = s.orbit_indices[i]
        iszero(orb) && continue
        out[i] = (s.orbit_phases[i] / sqrt(Float64(s.orbit_sizes[orb]))) * v_host[orb]
    end
    return out
end

"""
    project_state(psi::AbstractVector, s::SymmetrySector) -> Vector

Project a `SpinSector` state vector `psi` onto `SymmetrySector` (`Q' * psi`).
"""
function project_state(psi::AbstractVector, s::SymmetrySector)
    length(psi) == length(s.spin) ||
        throw(DimensionMismatch("expected length $(length(s.spin)), got $(length(psi))"))
    T = promote_type(eltype(psi), eltype(s))
    psi_host = psi isa Vector ? psi : Vector(psi)
    out = zeros(T, length(s))
    @inbounds for i in eachindex(s.orbit_indices)
        orb = s.orbit_indices[i]
        iszero(orb) && continue
        out[orb] += conj(s.orbit_phases[i]) * psi_host[i]
    end
    @inbounds for orb in eachindex(out)
        out[orb] /= sqrt(Float64(s.orbit_sizes[orb]))
    end
    return out
end

# ─────────────────────────────────────────────────────────────────────────────
# CSR projected operator `SymmetryMap` (CPU + CUDA GPU, real or complex)
# ─────────────────────────────────────────────────────────────────────────────

"""
    SymmetryMap(rowptr, colval, nzval)

CSR representation of a symmetry-projected operator `Q' * H * Q` acting on
vectors of length `length(rowptr) - 1`. Runs on CPU (threaded for large sectors)
or CUDA GPU (`EDCUDAExt`).
"""
struct SymmetryMap{P,I,V}
    rowptr::P
    colval::I
    nzval::V
end

Base.size(a::SymmetryMap) = (length(a.rowptr) - 1, length(a.rowptr) - 1)
Base.size(a::SymmetryMap, dim::Integer) = dim in (1, 2) ? (length(a.rowptr) - 1) : 1
Base.eltype(a::SymmetryMap) = eltype(a.nzval)

# Sparse Ritz solves need both enough rows and enough nonzeros to amortize
# GPU launches and reductions. See benchmark/device.jl.
const _AUTO_CSR_MIN_N = 131_072
const _AUTO_CSR_MIN_NNZ = 1_048_576

function _csr_backend(a::SymmetryMap, device)
    profitable = size(a, 1) >= _AUTO_CSR_MIN_N && length(a.nzval) >= _AUTO_CSR_MIN_NNZ
    return _ed_backend(device; profitable)
end

function _place_csr(a::SymmetryMap, ext)
    isnothing(ext) || return ext.upload(a)
    return a.rowptr isa Vector ? a : SymmetryMap(Vector(a.rowptr), Vector(a.colval), Vector(a.nzval))
end

function _finish_csr(rowptr, colval, nzval, device, ext)
    a = SymmetryMap(rowptr, colval, nzval)
    return _place_csr(a, device === :auto ? _csr_backend(a, device) : ext)
end

@inline function _symmetry_csr_row(i, v, rowptr, colval, nzval)
    @inbounds start = rowptr[i]
    @inbounds stop = rowptr[i + 1] - Int32(1)
    acc = zero(promote_type(eltype(v), eltype(nzval)))
    @inbounds for p in start:stop
        acc += nzval[p] * v[colval[p]]
    end
    return acc
end

function (a::SymmetryMap)(v::Vector)
    n = length(a.rowptr) - 1
    length(v) == n || throw(DimensionMismatch("sector dimension"))
    out = similar(v, promote_type(eltype(v), eltype(a.nzval)))
    isempty(v) && return out
    if n >= 16384 && Threads.nthreads() > 1
        Threads.@threads for i in 1:n
            out[i] = _symmetry_csr_row(i, v, a.rowptr, a.colval, a.nzval)
        end
    else
        for i in 1:n
            out[i] = _symmetry_csr_row(i, v, a.rowptr, a.colval, a.nzval)
        end
    end
    return out
end
Base.:*(a::SymmetryMap, v::AbstractVector) = a(v)

function _sym_scalar_type(::Type{C}, ::Type{P}) where {C,P<:AbstractFloat}
    return C <: Complex ? Complex{P} : P
end

"""
    project_operator(row_entries, s::SymmetrySector; device=:auto, precision=Float64, complex_op=false) -> SymmetryMap

Project an arbitrary `G`-invariant Hamiltonian onto `s::SymmetrySector`.
`row_entries(word::UInt64)` must return an iterable of `(dest_word::UInt64, coeff::Number)`
pairs giving the nonzero matrix elements `⟨word | H | dest_word⟩ = coeff` in the
`s.spin` computational basis.

`device=:auto` uploads the CSR operator when a functional CUDA extension is
loaded and the projected dimension and nonzero count meet the GPU thresholds.
Use `:cpu` or `:gpu` to select a backend explicitly. A host vector produces a
host result. For repeated GPU products, pass a CUDA vector to keep the result
on the GPU.
"""
function project_operator(
    row_entries,
    s::SymmetrySector{C};
    device=:auto,
    precision::Type{<:AbstractFloat}=Float64,
    complex_op::Bool=false,
) where {C}
    precision in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device)
    T = (complex_op || C <: Complex) ? Complex{precision} : precision
    n = length(s)
    rowptr = Vector{Int32}(undef, n + 1)
    colval = Int32[]
    nzval = T[]
    acc = Dict{Int32,ComplexF64}()
    rowptr[1] = Int32(1)

    for (i, word) in enumerate(s.representatives)
        empty!(acc)
        di = Float64(s.orbit_sizes[i])
        down = s.spin.down
        for (dest_word, coeff) in row_entries(word)
            iszero(coeff) && continue
            count_ones(dest_word) == down || continue
            sidx = _spin_index(s.spin, dest_word)
            col = s.orbit_indices[sidx]
            iszero(col) && continue
            # (Q' H Q)_{i, col} = sqrt(d_i / d_col) * ∑_{y ∈ O_col} φ(y) * H_{r_i, y}
            scale = sqrt(di / Float64(s.orbit_sizes[col]))
            contrib = ComplexF64(coeff) * ComplexF64(s.orbit_phases[sidx]) * scale
            acc[col] = get(acc, col, 0.0im) + contrib
        end
        if !isempty(acc)
            cols = sort!(collect(keys(acc)))
            for col in cols
                val = acc[col]
                abs(val) <= 1e-14 && continue
                push!(colval, col)
                push!(nzval, T <: Real ? precision(real(val)) : T(val))
            end
        end
        rowptr[i + 1] = Int32(length(colval) + 1)
    end
    return _finish_csr(rowptr, colval, nzval, device, ext)
end

"""
    project_operator(H::AbstractMatrix, s::SymmetrySector; device=:auto, precision=Float64) -> SymmetryMap

Project a `G`-invariant Hamiltonian matrix `H` defined on `s.spin` onto `s::SymmetrySector`.
Device selection follows the row-function overload of [`project_operator`](@ref).
"""
function project_operator(
    H::AbstractMatrix,
    s::SymmetrySector{C};
    device=:auto,
    precision::Type{<:AbstractFloat}=Float64,
) where {C}
    nspin = length(s.spin)
    size(H) == (nspin, nspin) ||
        throw(DimensionMismatch("H size $(size(H)) must match SpinSector size ($nspin, $nspin)"))
    states = s.spin.states
    row_fn = function (word::UInt64)
        r = _spin_index(s.spin, word)
        out = Tuple{UInt64,eltype(H)}[]
        @inbounds for c in 1:nspin
            v = H[r, c]
            iszero(v) || push!(out, (states[c], v))
        end
        return out
    end
    return project_operator(row_fn, s; device, precision, complex_op=(eltype(H) <: Complex))
end

"""
    project_operator(row_entries, s::SpinSector; device=:auto, precision=Float64, complex_op=false) -> SymmetryMap

Build a CSR linear operator `SymmetryMap` on `s::SpinSector` from an arbitrary
bitstring row function `row_entries(word::UInt64)` returning `(dest_word, coeff)` pairs
(`⟨word | H | dest_word⟩ = coeff`). Entries leaving the `s.down` magnetization sector are ignored.
Device selection uses the projected dimension and CSR nonzero count with `:auto`.
"""
function project_operator(
    row_entries,
    s::SpinSector;
    device=:auto,
    precision::Type{<:AbstractFloat}=Float64,
    complex_op::Bool=false,
)
    precision in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device)
    T = complex_op ? Complex{precision} : precision
    n = length(s)
    down = s.down
    rowptr = Vector{Int32}(undef, n + 1)
    colval = Int32[]
    nzval = T[]
    acc = Dict{Int32,ComplexF64}()
    rowptr[1] = Int32(1)

    for (i, word) in enumerate(s.states)
        empty!(acc)
        for (dest_word, coeff) in row_entries(word)
            iszero(coeff) && continue
            count_ones(dest_word) == down || continue
            col = Int32(_spin_index(s, dest_word))
            acc[col] = get(acc, col, 0.0im) + ComplexF64(coeff)
        end
        if !isempty(acc)
            cols = sort!(collect(keys(acc)))
            for col in cols
                val = acc[col]
                abs(val) <= 1e-14 && continue
                push!(colval, col)
                push!(nzval, T <: Real ? precision(real(val)) : T(val))
            end
        end
        rowptr[i + 1] = Int32(length(colval) + 1)
    end
    return _finish_csr(rowptr, colval, nzval, device, ext)
end

"""
    project_operator(row_entries, L::Integer; device=:auto, precision=Float64, complex_op=false) -> SymmetryMap

Build a CSR linear operator `SymmetryMap` on the full `2^L` computational basis
(big-endian, site 1 = bit `L-1`) from an arbitrary bitstring row function
`row_entries(word::UInt64)` returning `(dest_word, coeff)` pairs.
Device selection uses the full-space dimension and CSR nonzero count with `:auto`.
"""
function project_operator(
    row_entries,
    L::Integer;
    device=:auto,
    precision::Type{<:AbstractFloat}=Float64,
    complex_op::Bool=false,
)
    1 <= L <= 24 || throw(ArgumentError("full-space CSR operator requires 1 <= L <= 24, got $L"))
    precision in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device)
    T = complex_op ? Complex{precision} : precision
    n = 1 << Int(L)
    mask = (UInt64(1) << Int(L)) - UInt64(1)
    rowptr = Vector{Int32}(undef, n + 1)
    colval = Int32[]
    nzval = T[]
    acc = Dict{Int32,ComplexF64}()
    rowptr[1] = Int32(1)

    for i in 1:n
        word = UInt64(i - 1)
        empty!(acc)
        for (dest_word, coeff) in row_entries(word)
            iszero(coeff) && continue
            (dest_word & ~mask) == 0 || throw(ArgumentError("dest_word out of range for L=$L"))
            col = Int32(dest_word + 1)
            acc[col] = get(acc, col, 0.0im) + ComplexF64(coeff)
        end
        if !isempty(acc)
            cols = sort!(collect(keys(acc)))
            for col in cols
                val = acc[col]
                abs(val) <= 1e-14 && continue
                push!(colval, col)
                push!(nzval, T <: Real ? precision(real(val)) : T(val))
            end
        end
        rowptr[i + 1] = Int32(length(colval) + 1)
    end
    return _finish_csr(rowptr, colval, nzval, device, ext)
end

"""
    sector_map(h::XXZChain, s::SymmetrySector; device=:auto, precision=Float64) -> SymmetryMap

Build the CSR projected `XXZChain` Hamiltonian on any `SymmetrySector` (CPU or CUDA GPU).
Device selection follows [`project_operator`](@ref).
"""
function sector_map(h::XXZChain, s::SymmetrySector{C}; device=:auto, precision::Type{<:AbstractFloat}=Float64) where {C}
    h.L == s.spin.L || throw(DimensionMismatch("sector width"))
    precision in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device)
    T = _sym_scalar_type(C, precision)
    n, L = length(s), h.L
    odd, even = Float64(1 - h.s), Float64(h.s)
    xy, zz = 2.0 * exp(-Float64(h.delta)), exp(Float64(h.delta))

    rowptr = Vector{Int32}(undef, n + 1)
    colval = Int32[]
    nzval = T[]
    sizehint!(colval, n * L)
    sizehint!(nzval, n * L)
    acc = Dict{Int32,ComplexF64}()
    rowptr[1] = Int32(1)

    for (i, word) in enumerate(s.representatives)
        empty!(acc)
        di = Float64(s.orbit_sizes[i])
        changed = word ⊻ (word >> 1)
        diag = 0.0
        for j in 1:(L - 1)
            w = isodd(j) ? odd : even
            sh = L - 1 - j
            if isodd(changed >> sh)
                diag -= w
                sidx = _spin_index(s.spin, word ⊻ (UInt64(3) << sh))
                col = s.orbit_indices[sidx]
                iszero(col) && continue
                scale = sqrt(di / Float64(s.orbit_sizes[col]))
                contrib = (xy * w) * ComplexF64(s.orbit_phases[sidx]) * scale
                acc[col] = get(acc, col, 0.0im) + contrib
            else
                diag += w
            end
        end
        dval = zz * diag
        if !iszero(dval)
            acc[Int32(i)] = get(acc, Int32(i), 0.0im) + ComplexF64(dval)
        end
        if !isempty(acc)
            cols = sort!(collect(keys(acc)))
            for col in cols
                val = acc[col]
                abs(val) <= 1e-14 && continue
                push!(colval, col)
                push!(nzval, T <: Real ? precision(real(val)) : T(val))
            end
        end
        rowptr[i + 1] = Int32(length(colval) + 1)
    end
    return _finish_csr(rowptr, colval, nzval, device, ext)
end

function _sym_start(storage, ::Type{T}, n::Int, rng) where {T}
    v = similar(storage, T, n)
    return copyto!(v, randn(rng, T, n))
end

function _sym_ritz_n(a, n::Int, storage, ::Type{T}; nev, tol, maxiter, rng) where {T}
    v = _sym_start(storage, T, n, rng)
    vals, vecs, info = KrylovKit.eigsolve(
        a, v, nev, :SR;
        ishermitian=true, tol, maxiter,
        krylovdim=min(n, max(30, 2 * nev + 2)),
    )
    info.converged >= nev || error("only $(info.converged) Ritz pairs converged")
    return (; energies=real.(vals[1:nev]), vectors=vecs[1:nev], residuals=info.normres[1:nev])
end

function _sym_ritz(a, s::SymmetrySector, storage, ::Type{T}; nev, tol, maxiter, rng) where {T}
    res = _sym_ritz_n(a, length(s), storage, T; nev, tol, maxiter, rng)
    return (; res.energies, res.vectors, res.residuals, sector=s)
end

"""
    low_energy(a::SymmetryMap; device=:auto, nev=1, shift=nothing, tol=1e-11,
               maxiter=100, rng=Random.default_rng())

Compute the `nev` lowest eigenpairs of any Hermitian CSR `SymmetryMap` `a`
on CPU or CUDA GPU using `KrylovKit.eigsolve` (with deflation when `nev > 1`).
The CSR operator is transferred if needed to the backend selected by `device`.
With `:auto`, the projected dimension and nonzero count determine CUDA
eligibility. Ritz vectors reside on the selected device.
"""
function low_energy(
    a::SymmetryMap;
    device=:auto,
    nev::Integer=1,
    shift::Union{Nothing,Real}=nothing,
    tol::Real=1e-11,
    maxiter::Integer=100,
    rng=Random.default_rng(),
)
    n = size(a, 1)
    1 <= nev <= n || throw(ArgumentError("invalid eigenvalue count"))
    a = _place_csr(a, _csr_backend(a, device))
    T = eltype(a.nzval) <: Complex ? ComplexF64 : Float64
    nev == 1 && return _sym_ritz_n(a, n, a.nzval, T; nev=1, tol, maxiter, rng)

    defl_shift = if isnothing(shift)
        host_rp = Vector(a.rowptr)
        host_nz = Vector(a.nzval)
        max_row = 0.0
        for i in 1:n
            srow = 0.0
            for p in host_rp[i]:(host_rp[i + 1] - 1)
                srow += abs(host_nz[p])
            end
            max_row = max(max_row, srow)
        end
        2.0 * max(1.0, max_row)
    else
        Float64(shift)
    end

    vectors = typeof(similar(a.nzval, T, n))[]
    energies, residuals = Float64[], Float64[]
    function lifted(v)
        w = a(v)
        for q in vectors
            w .+= (defl_shift * dot(q, v)) .* q
        end
        return w
    end
    for _ in 1:nev
        pair = _sym_ritz_n(lifted, n, a.nzval, T; nev=1, tol, maxiter, rng)
        q = only(pair.vectors)
        w = a(q)
        energy = real(dot(q, w))
        push!(energies, energy)
        push!(residuals, norm(w .- energy .* q))
        push!(vectors, q)
    end
    order = sortperm(energies)
    return (; energies=energies[order], vectors=vectors[order], residuals=residuals[order])
end

"""
    low_energy(a::SymmetryMap, s::Union{SymmetrySector,SpinSector}; device=:auto,
               nev=1, shift=nothing, tol=1e-11, maxiter=100, rng=Random.default_rng())

Compute the `nev` lowest eigenpairs of a projected Hermitian `SymmetryMap` `a`
on CPU or CUDA GPU, attaching `sector=s` to the returned NamedTuple. Device
selection follows the overload without a sector argument.
"""
function low_energy(
    a::SymmetryMap,
    s::Union{SymmetrySector,SpinSector};
    device=:auto,
    nev::Integer=1,
    shift::Union{Nothing,Real}=nothing,
    tol::Real=1e-11,
    maxiter::Integer=100,
    rng=Random.default_rng(),
)
    size(a, 1) == length(s) || throw(DimensionMismatch("operator size $(size(a, 1)) != sector size $(length(s))"))
    res = low_energy(a; device, nev, shift, tol, maxiter, rng)
    return (; res.energies, res.vectors, res.residuals, sector=s)
end

"""
    low_energy(h::XXZChain, s::SymmetrySector; device=:auto, nev=1, tol=1e-11,
               maxiter=100, rng=Random.default_rng())

Compute Krylov low-energy Ritz pairs of `XXZChain` in any `SymmetrySector`.
Device selection follows the CSR overload of [`low_energy`](@ref).
"""
function low_energy(
    h::XXZChain,
    s::SymmetrySector;
    nev::Integer=1,
    device=:auto,
    tol::Real=1e-11,
    maxiter::Integer=100,
    rng=Random.default_rng(),
)
    1 <= nev <= length(s) || throw(ArgumentError("invalid eigenvalue count"))
    a = sector_map(h, s; device)
    bond_norm = 2 * exp(-Float64(h.delta)) + exp(Float64(h.delta))
    total_weight = (h.L ÷ 2) * abs(1 - Float64(h.s)) + (h.L ÷ 2 - 1) * abs(Float64(h.s))
    shift = 2.0 * max(1.0, total_weight * bond_norm)
    return low_energy(a, s; device, nev, shift, tol, maxiter, rng)
end
