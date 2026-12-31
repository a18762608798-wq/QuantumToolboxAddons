"""
    DenseMPO{T<:Number}

Model-agnostic finite open-boundary matrix product operator stored as a vector of
rank-4 site tensors `tensors[i]` with axis layout `(left_bond, phys_out, phys_in, right_bond)`.
Site `1` is the leftmost (most significant) site in big-endian ordering.
"""
struct DenseMPO{T<:Number}
    tensors::Vector{Array{T,4}}
    function DenseMPO{T}(tensors::Vector{Array{T,4}}) where {T<:Number}
        !isempty(tensors) || throw(ArgumentError("DenseMPO requires at least one site tensor"))
        size(tensors[1], 1) == 1 ||
            throw(DimensionMismatch("first MPO tensor must have left bond dimension 1, got $(size(tensors[1], 1))"))
        size(tensors[end], 4) == 1 ||
            throw(DimensionMismatch("last MPO tensor must have right bond dimension 1, got $(size(tensors[end], 4))"))
        for i in eachindex(tensors)
            wl, dout, din, wr = size(tensors[i])
            dout == din && dout >= 2 ||
                throw(DimensionMismatch("site $i physical dimensions must be square and >= 2, got ($dout, $din)"))
            if i < length(tensors)
                next_wl = size(tensors[i + 1], 1)
                wr == next_wl ||
                    throw(DimensionMismatch("MPO bond mismatch between site $i (right=$wr) and site $(i + 1) (left=$next_wl)"))
            end
        end
        return new{T}(tensors)
    end
end

function DenseMPO(tensors::AbstractVector{<:AbstractArray{<:Number,4}})
    !isempty(tensors) || throw(ArgumentError("DenseMPO requires at least one site tensor"))
    T = mapreduce(eltype, promote_type, tensors)
    return DenseMPO{T}([Array{T,4}(W) for W in tensors])
end

Base.length(mpo::DenseMPO) = length(mpo.tensors)
Base.eltype(::Type{DenseMPO{T}}) where {T} = T
Base.eltype(mpo::DenseMPO) = eltype(typeof(mpo))
Base.getindex(mpo::DenseMPO, i::Integer) = mpo.tensors[i]
Base.firstindex(mpo::DenseMPO) = firstindex(mpo.tensors)
Base.lastindex(mpo::DenseMPO) = lastindex(mpo.tensors)
Base.eachindex(mpo::DenseMPO) = eachindex(mpo.tensors)

"""Physical dimension at each site of `mpo`."""
site_dims(mpo::DenseMPO) = [size(W, 2) for W in mpo.tensors]

"""Virtual bond dimensions `[1, D_1, ..., D_{L-1}, 1]` of `mpo`."""
bond_dims(mpo::DenseMPO) = vcat(1, [size(W, 4) for W in mpo.tensors])

"""Scale a `DenseMPO` by a scalar `c` (applied on site 1)."""
function scale_mpo(c::Number, mpo::DenseMPO)
    T = promote_type(typeof(c), eltype(mpo))
    out = [Array{T,4}(W) for W in mpo.tensors]
    out[1] .*= T(c)
    return DenseMPO{T}(out)
end

Base.:*(c::Number, mpo::DenseMPO) = scale_mpo(c, mpo)
Base.:*(mpo::DenseMPO, c::Number) = scale_mpo(c, mpo)
Base.:-(mpo::DenseMPO) = scale_mpo(-1, mpo)

"""Exact direct-sum addition of two compatible `DenseMPO`s."""
function add_mpo(a::DenseMPO, b::DenseMPO)
    L = length(a)
    L == length(b) || throw(DimensionMismatch("MPO lengths differ: $L vs $(length(b))"))
    site_dims(a) == site_dims(b) || throw(DimensionMismatch("MPO site dimensions differ"))
    T = promote_type(eltype(a), eltype(b))
    if L == 1
        return DenseMPO{T}([Array{T,4}(a[1]) .+ Array{T,4}(b[1])])
    end
    out = Vector{Array{T,4}}(undef, L)
    for i in 1:L
        Wa, Wb = a[i], b[i]
        la, d, _, ra = size(Wa)
        lb, _, _, rb = size(Wb)
        if i == 1
            W = zeros(T, 1, d, d, ra + rb)
            W[1, :, :, 1:ra] .= Wa[1, :, :, :]
            W[1, :, :, (ra + 1):(ra + rb)] .= Wb[1, :, :, :]
            out[i] = W
        elseif i == L
            W = zeros(T, la + lb, d, d, 1)
            W[1:la, :, :, 1] .= Wa[:, :, :, 1]
            W[(la + 1):(la + lb), :, :, 1] .= Wb[:, :, :, 1]
            out[i] = W
        else
            W = zeros(T, la + lb, d, d, ra + rb)
            W[1:la, :, :, 1:ra] .= Wa
            W[(la + 1):(la + lb), :, :, (ra + 1):(ra + rb)] .= Wb
            out[i] = W
        end
    end
    return DenseMPO{T}(out)
end

Base.:+(a::DenseMPO, b::DenseMPO) = add_mpo(a, b)
Base.:-(a::DenseMPO, b::DenseMPO) = add_mpo(a, -b)

"""Contract a `DenseMPO` into its dense matrix representation (for small `L` verification)."""
function dense_matrix(mpo::DenseMPO{T}) where {T}
    L = length(mpo)
    dims = site_dims(mpo)
    total = prod(dims)
    total <= 16384 || throw(ArgumentError("dense_matrix dimension $total exceeds safety limit 16384"))
    # Accumulate matrix of shape (row_so_far, col_so_far, wr)
    cur = ones(T, 1, 1, 1)
    for i in 1:L
        W = mpo[i]
        wl, d, _, wr = size(W)
        nrows = size(cur, 1)
        nxt = zeros(T, nrows * d, nrows * d, wr)
        @inbounds for r in 1:wr, l in 1:wl, sout in 1:d, sin in 1:d
            wval = W[l, sout, sin, r]
            iszero(wval) && continue
            for c in 1:nrows, ro in 1:nrows
                nxt[(ro - 1) * d + sout, (c - 1) * d + sin, r] += cur[ro, c, l] * wval
            end
        end
        cur = nxt
    end
    return reshape(cur[:, :, 1], total, total)
end

"""
    mpo_expectation(mps, mpo::DenseMPO) -> ComplexF64 / Float64

Exact expectation value `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩` for a single MPS (vector of rank-3 tensors
with layout `(left, phys, right)`) and a `DenseMPO`. Works for real or complex tensors
and arbitrary local physical dimensions.
"""
function mpo_expectation(mps::AbstractVector{<:AbstractArray{<:Number,3}}, mpo::DenseMPO)
    L = length(mpo)
    length(mps) == L || throw(DimensionMismatch("MPS length $(length(mps)) != MPO length $L"))
    T = promote_type(mapreduce(eltype, promote_type, mps), eltype(mpo))
    env = ones(T, 1, 1, 1)   # (bra, ket, mpo_bond)
    ov = ones(T, 1, 1)       # (bra, ket)
    for i in 1:L
        A = mps[i]
        W = mpo[i]
        la, d, ra = size(A)
        wl, dw, _, wr = size(W)
        d == dw || throw(DimensionMismatch("site $i physical dim mismatch: $d vs $dw"))
        # Update norm overlap
        ov_next = zeros(T, ra, ra)
        for s in 1:d
            As = @view A[:, s, :]
            ov_next .+= As' * (ov * As)
        end
        ov = ov_next
        # Update MPO environment: env_next[ra', ra, r] = sum conj(A[la',sout,ra']) * env[la',la,l] * W[l,sout,sin,r] * A[la,sin,ra]
        # Step 1: tmp[la', ra, l, sin] = sum_la env[la', la, l] * A[la, sin, ra]
        env_next = zeros(T, ra, ra, wr)
        for l in 1:wl, r in 1:wr
            # Check if slice W[l, :, :, r] is nonzero
            any_nz = false
            for sin in 1:d, sout in 1:d
                if !iszero(W[l, sout, sin, r])
                    any_nz = true
                    break
                end
            end
            any_nz || continue
            El = @view env[:, :, l]
            acc = @view env_next[:, :, r]
            for sin in 1:d, sout in 1:d
                wval = W[l, sout, sin, r]
                iszero(wval) && continue
                Aout = @view A[:, sout, :]
                Ain = @view A[:, sin, :]
                acc .+= T(wval) .* (Aout' * (El * Ain))
            end
        end
        env = env_next
    end
    num = env[1, 1, 1]
    den = real(ov[1, 1])
    den > 0 || throw(ErrorException("MPS has non-positive norm $den"))
    val = num / den
    return T <: Real ? Float64(val) : ComplexF64(val)
end

# ─────────────────────────────────────────────────────────────────────────────
# Lossless FSM compression for arbitrary Pauli-string sums -> DenseMPO
# ─────────────────────────────────────────────────────────────────────────────

function _parse_pauli_char(ch::Char)::UInt8
    ch == 'I' && return UInt8(0)
    ch == 'X' && return UInt8(1)
    ch == 'Y' && return UInt8(2)
    ch == 'Z' && return UInt8(3)
    throw(ArgumentError("invalid Pauli character '$ch' (expected I, X, Y, Z)"))
end

function _normalize_pauli_term(L::Int, term)
    op, coeff = term
    codes = if op isa AbstractString
        length(op) == L || throw(DimensionMismatch("Pauli label length $(length(op)) != L=$L"))
        UInt8[_parse_pauli_char(ch) for ch in op]
    elseif op isa AbstractVector{<:Integer}
        length(op) == L || throw(DimensionMismatch("Pauli code length $(length(op)) != L=$L"))
        out = Vector{UInt8}(undef, L)
        for i in 1:L
            c = Int(op[i])
            0 <= c <= 3 || throw(ArgumentError("Pauli code must be in 0..3, got $c"))
            out[i] = UInt8(c)
        end
        out
    else
        throw(ArgumentError("term operator must be an AbstractString or Vector of codes 0..3"))
    end
    return codes, ComplexF64(coeff)
end

function _mpo_merge_duplicates(edges::Vector{Tuple{Int,UInt8,Int,T}}) where {T}
    isempty(edges) && return edges
    dict = Dict{Tuple{Int,UInt8,Int},T}()
    for (l, c, r, v) in edges
        iszero(v) && continue
        key = (l, c, r)
        nv = get(dict, key, zero(T)) + v
        if iszero(nv)
            delete!(dict, key)
        else
            dict[key] = nv
        end
    end
    out = Vector{Tuple{Int,UInt8,Int,T}}(undef, length(dict))
    idx = 0
    for ((l, c, r), v) in dict
        idx += 1
        out[idx] = (l, c, r, v)
    end
    return out
end

function _mpo_compress_rtl!(layers::Vector{Vector{Tuple{Int,UInt8,Int,T}}}) where {T}
    n = length(layers)
    changed = false
    for i in n:-1:2
        edges = _mpo_merge_duplicates(layers[i])
        if isempty(edges)
            layers[i] = edges
            empty!(layers[i - 1])
            return true
        end
        groups = Dict{Int,Vector{Tuple{UInt8,Int,T}}}()
        for (l, c, r, v) in edges
            push!(get!(() -> Tuple{UInt8,Int,T}[], groups, l), (c, r, v))
        end
        sig_to_id = Dict{Vector{Tuple{UInt8,Int,T}},Int}()
        remap = Dict{Int,Int}()
        new_edges = Tuple{Int,UInt8,Int,T}[]
        for (old_l, sig) in groups
            sort!(sig, by=x -> (x[1], x[2]))
            new_l = get(sig_to_id, sig, 0)
            if new_l == 0
                new_l = length(sig_to_id) + 1
                sig_to_id[sig] = new_l
                for (c, r, v) in sig
                    push!(new_edges, (new_l, c, r, v))
                end
            else
                changed = true
            end
            remap[old_l] = new_l
        end
        layers[i] = new_edges
        prev_edges = Tuple{Int,UInt8,Int,T}[]
        for (l, c, old_r, v) in layers[i - 1]
            new_r = get(remap, old_r, 0)
            if new_r != 0 && !iszero(v)
                push!(prev_edges, (l, c, new_r, v))
            else
                changed = true
            end
        end
        layers[i - 1] = _mpo_merge_duplicates(prev_edges)
    end
    return changed
end

function _mpo_compress_ltr!(layers::Vector{Vector{Tuple{Int,UInt8,Int,T}}}) where {T}
    n = length(layers)
    changed = false
    for i in 1:(n - 1)
        edges = _mpo_merge_duplicates(layers[i])
        if isempty(edges)
            layers[i] = edges
            empty!(layers[i + 1])
            return true
        end
        groups = Dict{Int,Vector{Tuple{UInt8,Int,T}}}()
        for (l, c, r, v) in edges
            push!(get!(() -> Tuple{UInt8,Int,T}[], groups, r), (l, c, v))
        end
        sig_to_id = Dict{Vector{Tuple{UInt8,Int,T}},Int}()
        remap = Dict{Int,Int}()
        new_edges = Tuple{Int,UInt8,Int,T}[]
        for (old_r, sig) in groups
            sort!(sig, by=x -> (x[1], x[2]))
            new_r = get(sig_to_id, sig, 0)
            if new_r == 0
                new_r = length(sig_to_id) + 1
                sig_to_id[sig] = new_r
                for (l, c, v) in sig
                    push!(new_edges, (l, c, new_r, v))
                end
            else
                changed = true
            end
            remap[old_r] = new_r
        end
        layers[i] = new_edges
        next_edges = Tuple{Int,UInt8,Int,T}[]
        for (old_l, c, r, v) in layers[i + 1]
            new_l = get(remap, old_l, 0)
            if new_l != 0 && !iszero(v)
                push!(next_edges, (new_l, c, r, v))
            else
                changed = true
            end
        end
        layers[i + 1] = _mpo_merge_duplicates(next_edges)
    end
    return changed
end

@inline function _add_pauli_site!(W::Array{T,4}, l::Int, code::UInt8, r::Int, coeff::T,
                                  real_y::Bool) where {T<:Number}
    if code == UInt8(0)
        @inbounds W[l, 1, 1, r] += coeff
        @inbounds W[l, 2, 2, r] += coeff
    elseif code == UInt8(1)
        @inbounds W[l, 1, 2, r] += coeff
        @inbounds W[l, 2, 1, r] += coeff
    elseif code == UInt8(2)
        if real_y
            # Real Y_tilde = -i * Y = [0 -1; 1 0]; factor (-1)^(n_Y/2) absorbed into term coeff.
            @inbounds W[l, 1, 2, r] -= coeff
            @inbounds W[l, 2, 1, r] += coeff
        else
            ic = T(im) * coeff
            @inbounds W[l, 1, 2, r] -= ic
            @inbounds W[l, 2, 1, r] += ic
        end
    else
        @inbounds W[l, 1, 1, r] += coeff
        @inbounds W[l, 2, 2, r] -= coeff
    end
    return W
end

"""
    pauli_mpo(L::Integer, terms; max_bond_dim=512, force_complex=false) -> DenseMPO

Build an exact compressed `DenseMPO` on `L` qubits from an arbitrary collection of
`(pauli, coeff)` pairs, where `pauli` is an `L`-character string (`'I'`, `'X'`, `'Y'`, `'Z'`,
site 1 leftmost) or a length-`L` vector of codes `0..3` (`0=I, 1=X, 2=Y, 3=Z`).

Uses lossless layered finite-state minimization (zero SVD truncation error).
Automatically produces a real `DenseMPO{Float64}` whenever all coefficients are real
and every term contains an even number of `Y` operators (using `Ỹ = -iY` with exact
sign `(-1)^(n_Y/2)`); otherwise produces `DenseMPO{ComplexF64}`.
"""
function pauli_mpo(L::Integer, terms; max_bond_dim::Integer=512, force_complex::Bool=false)
    n = Int(L)
    n >= 1 || throw(ArgumentError("pauli_mpo requires L >= 1, got $L"))
    max_bond_dim >= 1 || throw(ArgumentError("max_bond_dim must be >= 1, got $max_bond_dim"))

    # Aggregate identical Pauli strings first
    agg = Dict{Vector{UInt8},ComplexF64}()
    for raw in terms
        codes, coeff = _normalize_pauli_term(n, raw)
        iszero(coeff) && continue
        nv = get(agg, codes, zero(ComplexF64)) + coeff
        if iszero(nv)
            delete!(agg, codes)
        else
            agg[codes] = nv
        end
    end

    can_be_real = !force_complex
    if can_be_real
        for (codes, coeff) in agg
            if abs(imag(coeff)) > 1e-14 || isodd(count(==(UInt8(2)), codes))
                can_be_real = false
                break
            end
        end
    end

    T = can_be_real ? Float64 : ComplexF64
    if isempty(agg)
        return DenseMPO{T}([zeros(T, 1, 2, 2, 1) for _ in 1:n])
    end

    # Build initial layered graph with one path per term (absorbing (-1)^(n_Y/2) in real mode)
    layers = [Tuple{Int,UInt8,Int,T}[] for _ in 1:n]
    term_list = collect(agg)
    sort!(term_list, by=first)
    for (idx, (codes, coeff)) in enumerate(term_list)
        if can_be_real
            ny = count(==(UInt8(2)), codes)
            sgn = isodd(ny ÷ 2) ? -1.0 : 1.0
            cval = Float64(real(coeff)) * sgn
        else
            cval = ComplexF64(coeff)
        end
        if n == 1
            push!(layers[1], (1, codes[1], 1, cval))
        else
            push!(layers[1], (1, codes[1], idx, cval))
            for i in 2:(n - 1)
                push!(layers[i], (idx, codes[i], idx, one(T)))
            end
            push!(layers[n], (idx, codes[n], 1, one(T)))
        end
    end

    if n == 1
        layers[1] = _mpo_merge_duplicates(layers[1])
    else
        while true
            c1 = _mpo_compress_rtl!(layers)
            c2 = _mpo_compress_ltr!(layers)
            (c1 || c2) || break
        end
    end

    if isempty(layers[1])
        return DenseMPO{T}([zeros(T, 1, 2, 2, 1) for _ in 1:n])
    end

    bdims = ones(Int, n + 1)
    for i in 1:(n - 1)
        d = 0
        for (_, _, r, _) in layers[i]
            r > d && (d = r)
        end
        d <= max_bond_dim || throw(ArgumentError(
            "compressed MPO bond dimension $d at bond $i exceeds max_bond_dim=$max_bond_dim",
        ))
        bdims[i + 1] = max(1, d)
    end

    tensors = Vector{Array{T,4}}(undef, n)
    for i in 1:n
        W = zeros(T, bdims[i], 2, 2, bdims[i + 1])
        for (l, code, r, v) in layers[i]
            _add_pauli_site!(W, l, code, r, v, can_be_real)
        end
        tensors[i] = W
    end
    return DenseMPO{T}(tensors)
end

"""Convert an `XXZChain` preset into an exact compressed `DenseMPO{Float64}`."""
function to_mpo(h::XXZChain; xbias::Real=0.0, zpenalty::Real=0.0)
    L = h.L
    xy = exp(-Float64(h.delta))
    zz = exp(Float64(h.delta))
    D = !iszero(zpenalty) ? 7 : iszero(xbias) ? 5 : 6
    tensors = Vector{Array{Float64,4}}(undef, L)
    for site in 1:L
        W = zeros(Float64, D, 2, 2, D)
        weight = isodd(site) ? (1.0 - Float64(h.s)) : Float64(h.s)
        for p in 1:2
            W[1, p, p, 1] = W[5, p, p, 5] = 1.0
        end
        W[2, 2, 1, 5] = W[3, 1, 2, 5] = 1.0
        W[4, 1, 1, 5] = 1.0
        W[4, 2, 2, 5] = -1.0
        if D >= 6
            a, b = site == 1 ? 1 : 6, site == L ? 5 : 6
            W[a, 1, 2, b] = W[a, 2, 1, b] = site == 1 ? -Float64(xbias) : 1.0
        end
        if D == 7
            for p in 1:2
                z = p == 1 ? 1.0 : -1.0
                W[1, p, p, 7] = 2.0 * Float64(zpenalty) * z
                W[7, p, p, 7] = 1.0
                W[7, p, p, 5] = z
            end
        end
        if site < L
            W[1, 1, 2, 2] = W[1, 2, 1, 3] = 2.0 * xy * weight
            W[1, 1, 1, 4] = zz * weight
            W[1, 2, 2, 4] = -zz * weight
        end
        left = site == 1 ? (1:1) : (1:D)
        right = site == L ? (5:5) : (1:D)
        tensors[site] = copy(W[left, :, :, right])
    end
    return DenseMPO{Float64}(tensors)
end
