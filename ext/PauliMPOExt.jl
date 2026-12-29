module PauliMPOExt

import ITensors
import ITensorMPS
import QuKitCore
import QuantumToolboxAddons

@inline function _pauli_code(p::QuKitCore.PauliString, q::Int)::UInt8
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

@inline function _add_pauli_block!(
    W::Array{T,4},
    l::Int,
    code::UInt8,
    r::Int,
    coeff::T,
) where {T<:Complex}
    if code == UInt8(0)
        @inbounds W[l, 1, 1, r] += coeff
        @inbounds W[l, 2, 2, r] += coeff
    elseif code == UInt8(1)
        @inbounds W[l, 1, 2, r] += coeff
        @inbounds W[l, 2, 1, r] += coeff
    elseif code == UInt8(2)
        ic = T(im) * coeff
        @inbounds W[l, 1, 2, r] -= ic
        @inbounds W[l, 2, 1, r] += ic
    else
        @inbounds W[l, 1, 1, r] += coeff
        @inbounds W[l, 2, 2, r] -= coeff
    end
    return W
end

function _zero_mpo(sites::AbstractVector{<:ITensors.Index}, ::Type{T}) where {T<:Complex}
    n = length(sites)
    if n == 1
        return ITensorMPS.MPO([ITensors.ITensor(zeros(T, 2, 2), sites[1]', sites[1])])
    end
    links = [ITensors.Index(1, "Link,l=$i") for i in 1:(n - 1)]
    tensors = Vector{ITensors.ITensor}(undef, n)
    for i in 1:n
        if i == 1
            tensors[i] = ITensors.ITensor(zeros(T, 2, 2, 1), sites[1]', sites[1], links[1])
        elseif i == n
            tensors[i] = ITensors.ITensor(zeros(T, 1, 2, 2), links[n - 1], sites[n]', sites[n])
        else
            tensors[i] = ITensors.ITensor(zeros(T, 1, 2, 2, 1), links[i - 1], sites[i]', sites[i], links[i])
        end
    end
    return ITensorMPS.MPO(tensors)
end

function _merge_duplicates(edges::Vector{Tuple{Int,UInt8,Int,T}}) where {T}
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

function _compress_right_to_left!(layers::Vector{Vector{Tuple{Int,UInt8,Int,T}}}) where {T}
    n = length(layers)
    changed = false
    for i in n:-1:2
        edges = _merge_duplicates(layers[i])
        if isempty(edges)
            layers[i] = edges
            empty!(layers[i - 1])
            return true
        end
        groups = Dict{Int,Vector{Tuple{UInt8,Int,T}}}()
        for (l, c, r, v) in edges
            bucket = get!(groups, l) do
                Tuple{UInt8,Int,T}[]
            end
            push!(bucket, (c, r, v))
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
        layers[i - 1] = _merge_duplicates(prev_edges)
    end
    return changed
end

function _compress_left_to_right!(layers::Vector{Vector{Tuple{Int,UInt8,Int,T}}}) where {T}
    n = length(layers)
    changed = false
    for i in 1:(n - 1)
        edges = _merge_duplicates(layers[i])
        if isempty(edges)
            layers[i] = edges
            empty!(layers[i + 1])
            return true
        end
        groups = Dict{Int,Vector{Tuple{Int,UInt8,T}}}()
        for (l, c, r, v) in edges
            bucket = get!(groups, r) do
                Tuple{Int,UInt8,T}[]
            end
            push!(bucket, (l, c, v))
        end
        sig_to_id = Dict{Vector{Tuple{Int,UInt8,T}},Int}()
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
        layers[i + 1] = _merge_duplicates(next_edges)
    end
    return changed
end

function _validate_mpo_sites(sites::AbstractVector{<:ITensors.Index}, n::Int)
    n > 0 || throw(ArgumentError("MPO requires at least one qubit (got nqubits=$n)"))
    length(sites) == n || throw(DimensionMismatch(
        "expected $n site indices to match PauliSum, got $(length(sites))",
    ))
    for i in 1:n
        ITensors.hasqns(sites[i]) && throw(ArgumentError(
            "site index $i carries quantum numbers (QNs); PauliSum-to-MPO conversion requires plain indices",
        ))
        ITensors.dim(sites[i]) == 2 || throw(DimensionMismatch(
            "site index $i must have dimension 2, got $(ITensors.dim(sites[i]))",
        ))
    end
    return nothing
end

"""
    to_mpo(h::QuKitCore.PauliSum, sites; max_bond_dim::Int=512) -> ITensorMPS.MPO

Convert a `QuKitCore.PauliSum` into an exact `ITensorMPS.MPO` on `sites` using
exact layered transition minimization (zero SVD truncation error). Qubit `1` maps to
`sites[1]` (big-endian / leftmost qubit in computational basis ordering).

Works with any dimension-2 non-QN `ITensors.Index` vector (`"Qubit"`, `"S=1/2"`, or
untagged `Index(2)`). Throws `ArgumentError` if any resulting bond dimension exceeds
`max_bond_dim` before allocating dense MPO tensors.
"""
function QuantumToolboxAddons.to_mpo(
    h::QuKitCore.PauliSum{W,C},
    sites::AbstractVector{<:ITensors.Index};
    max_bond_dim::Int=512,
) where {W,C}
    max_bond_dim >= 1 || throw(ArgumentError("max_bond_dim must be >= 1, got $max_bond_dim"))
    n = h.nqubits
    _validate_mpo_sites(sites, n)
    T = Complex{real(float(C))}

    if isempty(h)
        return _zero_mpo(sites, T)
    end

    if n == 1
        W1 = zeros(T, 1, 2, 2, 1)
        for (p, c) in h
            iszero(c) && continue
            _add_pauli_block!(W1, 1, _pauli_code(p, 1), 1, T(c))
        end
        return ITensorMPS.MPO([ITensors.ITensor(reshape(W1, 2, 2), sites[1]', sites[1])])
    end

    layers = [Tuple{Int,UInt8,Int,T}[] for _ in 1:n]
    term_idx = 0
    for (p, c) in h
        iszero(c) && continue
        term_idx += 1
        # Place each term's scalar coefficient on its last non-identity site
        # (or site 1 for the all-identity term) so shared I-prefixes and
        # I-suffixes merge cleanly without rescaling or rounding error.
        coeff_site = 1
        for i in n:-1:1
            if _pauli_code(p, i) != UInt8(0)
                coeff_site = i
                break
            end
        end
        ct = T(c)
        for i in 1:n
            l = i == 1 ? 1 : term_idx
            r = i == n ? 1 : term_idx
            val = i == coeff_site ? ct : one(T)
            push!(layers[i], (l, _pauli_code(p, i), r, val))
        end
    end

    term_idx == 0 && return _zero_mpo(sites, T)

    for _ in 1:4
        c1 = _compress_right_to_left!(layers)
        c2 = _compress_left_to_right!(layers)
        if any(isempty, layers)
            return _zero_mpo(sites, T)
        end
        (!c1 && !c2) && break
    end

    bond_dims = Vector{Int}(undef, n - 1)
    for i in 1:(n - 1)
        d = maximum(e -> e[3], layers[i])
        d <= max_bond_dim || throw(ArgumentError(
            "compressed MPO bond $i has dimension $d, exceeding max_bond_dim=$max_bond_dim; pass a larger max_bond_dim explicitly to proceed",
        ))
        bond_dims[i] = d
    end

    links = [ITensors.Index(bond_dims[i], "Link,l=$i") for i in 1:(n - 1)]
    mpo_tensors = Vector{ITensors.ITensor}(undef, n)
    for i in 1:n
        dl = i == 1 ? 1 : bond_dims[i - 1]
        dr = i == n ? 1 : bond_dims[i]
        Wmat = zeros(T, dl, 2, 2, dr)
        for (l, code, r, v) in layers[i]
            _add_pauli_block!(Wmat, l, code, r, v)
        end
        if i == 1
            mpo_tensors[i] = ITensors.ITensor(reshape(Wmat, 2, 2, dr), sites[1]', sites[1], links[1])
        elseif i == n
            mpo_tensors[i] = ITensors.ITensor(reshape(Wmat, dl, 2, 2), links[n - 1], sites[n]', sites[n])
        else
            mpo_tensors[i] = ITensors.ITensor(Wmat, links[i - 1], sites[i]', sites[i], links[i])
        end
    end
    return ITensorMPS.MPO(mpo_tensors)
end

function _extract_mpo_site_array(mpo::ITensorMPS.MPO, i::Int)
    n = length(mpo)
    t = mpo[i]
    ITensors.hasqns(t) && throw(ArgumentError(
        "MPO tensor $i carries quantum numbers (QNs); convert to a dense MPO first",
    ))
    l_left = i == 1 ? nothing : ITensors.commonind(mpo[i - 1], t)
    l_right = i == n ? nothing : ITensors.commonind(t, mpo[i + 1])

    phys = ITensors.Index[]
    for ind in ITensors.inds(t)
        if (l_left !== nothing && ind == l_left) || (l_right !== nothing && ind == l_right)
            continue
        end
        push!(phys, ind)
    end
    length(phys) == 2 || throw(ArgumentError(
        "MPO tensor $i must have exactly 2 physical indices, got $(length(phys))",
    ))
    (ITensors.dim(phys[1]) == 2 && ITensors.dim(phys[2]) == 2) || throw(DimensionMismatch(
        "MPO tensor $i physical indices must both have dimension 2, got ($(ITensors.dim(phys[1])), $(ITensors.dim(phys[2])))",
    ))
    p1, p2 = ITensors.plev(phys[1]), ITensors.plev(phys[2])
    if p1 > p2
        s_out, s_in = phys[1], phys[2]
    elseif p2 > p1
        s_out, s_in = phys[2], phys[1]
    else
        throw(ArgumentError(
            "ambiguous bra/ket physical index ordering on MPO tensor $i (both indices have prime level $p1)",
        ))
    end

    dl = l_left === nothing ? 1 : ITensors.dim(l_left)
    dr = l_right === nothing ? 1 : ITensors.dim(l_right)
    if l_left === nothing && l_right === nothing
        return reshape(Array(t, s_out, s_in), 1, 2, 2, 1)
    elseif l_left === nothing
        return reshape(Array(t, s_out, s_in, l_right), 1, 2, 2, dr)
    elseif l_right === nothing
        return reshape(Array(t, l_left, s_out, s_in), dl, 2, 2, 1)
    else
        return Array(t, l_left, s_out, s_in, l_right)
    end
end

"""
    pauli_sum(mpo::ITensorMPS.MPO; atol::Real=1e-12, max_terms::Int=100_000, max_nodes::Int=2_000_000)

Decompose an `ITensorMPS.MPO` directly into a `QuKitCore.PauliSum` via branch-and-bound
Pauli transfer-matrix traversal, without forming the `2^n × 2^n` dense operator.

Site `1` maps to qubit `1` (big-endian / leftmost). Terms with `abs(coeff) <= atol` are dropped.
Explicit `max_terms` and `max_nodes` limits prevent exponential blowup on high-rank or
all-Pauli MPOs.
"""
function QuantumToolboxAddons.pauli_sum(
    mpo::ITensorMPS.MPO;
    atol::Real=1e-12,
    max_terms::Int=100_000,
    max_nodes::Int=2_000_000,
)
    (isfinite(atol) && atol >= 0) || throw(ArgumentError(
        "atol must be finite and non-negative, got $atol",
    ))
    max_terms >= 0 || throw(ArgumentError("max_terms must be non-negative, got $max_terms"))
    max_nodes >= 0 || throw(ArgumentError("max_nodes must be non-negative, got $max_nodes"))
    n = length(mpo)
    n > 0 || throw(ArgumentError("MPO must have at least one site"))

    site_arrays = [_extract_mpo_site_array(mpo, i) for i in 1:n]
    R = real(float(promote_type(map(eltype, site_arrays)...)))
    T = Complex{R}
    half = R(0.5)

    # ops[i][alpha + 1][l] holds sparse (r, coeff) transitions for Pauli alpha in 0:3.
    ops = Vector{NTuple{4,Vector{Vector{Tuple{Int,T}}}}}(undef, n)
    bond_dims = Vector{Int}(undef, n + 1)
    bond_dims[1] = 1
    for i in 1:n
        Wmat = site_arrays[i]
        dl, _, _, dr = size(Wmat)
        dl == bond_dims[i] || throw(DimensionMismatch(
            "internal bond mismatch at site $i: got left dimension $dl, expected $(bond_dims[i])",
        ))
        bond_dims[i + 1] = dr
        lists = ntuple(_ -> [Tuple{Int,T}[] for _ in 1:dl], 4)
        @inbounds for r in 1:dr, l in 1:dl
            w11 = T(Wmat[l, 1, 1, r])
            w12 = T(Wmat[l, 1, 2, r])
            w21 = T(Wmat[l, 2, 1, r])
            w22 = T(Wmat[l, 2, 2, r])
            cI = half * (w11 + w22)
            cX = half * (w12 + w21)
            cY = half * T(im) * (w12 - w21)
            cZ = half * (w11 - w22)
            !iszero(cI) && push!(lists[1][l], (r, cI))
            !iszero(cX) && push!(lists[2][l], (r, cX))
            !iszero(cY) && push!(lists[3][l], (r, cY))
            !iszero(cZ) && push!(lists[4][l], (r, cZ))
        end
        ops[i] = lists
    end
    bond_dims[n + 1] == 1 || throw(DimensionMismatch(
        "last MPO tensor must have right bond dimension 1, got $(bond_dims[n + 1])",
    ))

    # Backward suffix upper bound:
    # |v * M_i[a_i] * ... * M_n[a_n]| <= sum_l |v_l| * suffix_bound[i][l]
    suffix_bound = Vector{Vector{Float64}}(undef, n + 1)
    suffix_bound[n + 1] = [1.0]
    for i in n:-1:1
        dl = bond_dims[i]
        bnext = suffix_bound[i + 1]
        bcur = zeros(Float64, dl)
        lists = ops[i]
        @inbounds for l in 1:dl
            best = 0.0
            for a in 1:4
                s = 0.0
                for (r, val) in lists[a][l]
                    s += Float64(abs(val)) * bnext[r]
                end
                if s > best
                    best = s
                end
            end
            bcur[l] = best
        end
        suffix_bound[i] = bcur
    end

    nw = ((n - 1) >>> 6) + 1
    if suffix_bound[1][1] <= Float64(atol)
        return QuKitCore.PauliSum(n, T)
    end

    terms = QuKitCore.PauliString{nw}[]
    coeffs = T[]
    xwords = zeros(UInt64, nw)
    zwords = zeros(UInt64, nw)

    # Preallocated scratch buffers per depth for allocation-free sparse propagation.
    vbufs = [zeros(T, bond_dims[i + 1]) for i in 1:n]
    touched_flag = [falses(bond_dims[i + 1]) for i in 1:n]
    active_lists = [Int[] for _ in 1:(n + 1)]
    active_lists[1] = [1]
    v_cur = Vector{Vector{T}}(undef, n + 1)
    v_cur[1] = T[one(T)]
    for i in 1:n
        v_cur[i + 1] = vbufs[i]
    end

    next_alpha = ones(Int, n)
    prev_cleared = falses(n)
    site = 1
    nodes = 0
    atol_f = Float64(atol)

    while site >= 1
        a = next_alpha[site]
        if prev_cleared[site]
            # Undo previous branch's sparse writes at `site`.
            vb = vbufs[site]
            fl = touched_flag[site]
            al = active_lists[site + 1]
            @inbounds for r in al
                vb[r] = zero(T)
                fl[r] = false
            end
            empty!(al)
            w = ((site - 1) >>> 6) + 1
            bit = UInt64(1) << ((site - 1) & 63)
            @inbounds xwords[w] &= ~bit
            @inbounds zwords[w] &= ~bit
            prev_cleared[site] = false
        end

        if a > 4
            next_alpha[site] = 1
            site -= 1
            continue
        end
        next_alpha[site] = a + 1

        # Propagate active channels under Pauli `a - 1`.
        vin = v_cur[site]
        ain = active_lists[site]
        vb = vbufs[site]
        fl = touched_flag[site]
        al = active_lists[site + 1]
        adj = ops[site][a]
        @inbounds for l in ain
            vl = vin[l]
            for (r, mval) in adj[l]
                prod_val = vl * mval
                if !fl[r]
                    fl[r] = true
                    push!(al, r)
                    vb[r] = prod_val
                else
                    vb[r] += prod_val
                end
            end
        end

        if isempty(al)
            continue
        end

        bnext = suffix_bound[site + 1]
        bound = 0.0
        @inbounds for r in al
            vr = abs(vb[r])
            iszero(vr) && continue
            br = bnext[r]
            if isinf(br)
                bound = Inf
                break
            end
            bound += Float64(vr) * br
        end

        if bound <= atol_f
            @inbounds for r in al
                vb[r] = zero(T)
                fl[r] = false
            end
            empty!(al)
            continue
        end

        nodes += 1
        nodes <= max_nodes || throw(ArgumentError(
            "MPO-to-PauliSum search exceeded max_nodes=$max_nodes; raise max_nodes/max_terms or increase atol",
        ))

        w = ((site - 1) >>> 6) + 1
        bit = UInt64(1) << ((site - 1) & 63)
        if a == 2 # X
            @inbounds xwords[w] |= bit
        elseif a == 3 # Y
            @inbounds xwords[w] |= bit
            @inbounds zwords[w] |= bit
        elseif a == 4 # Z
            @inbounds zwords[w] |= bit
        end

        prev_cleared[site] = true
        if site == n
            c = vb[1]
            if abs(c) > atol
                length(terms) < max_terms || throw(ArgumentError(
                    "MPO contains more than max_terms=$max_terms Pauli terms; pass a larger max_terms or increase atol",
                ))
                push!(terms, QuKitCore.PauliString{nw}(n, Tuple(xwords), Tuple(zwords)))
                push!(coeffs, c)
            end
        else
            site += 1
            next_alpha[site] = 1
        end
    end

    return QuKitCore.PauliSum(n, terms, coeffs)
end

end
