function _density_bits(L, keep_sites)
    all(site -> 1 <= site <= L, keep_sites) || throw(ArgumentError("keep_sites outside 1:L"))
    allunique(keep_sites) || throw(ArgumentError("keep_sites must be unique"))
    traced = setdiff(1:L, keep_sites)
    return [L - site for site in keep_sites], [L - site for site in traced]
end

@inline function _density_index(word, bits)
    index = 0
    for bit in bits
        index = (index << 1) | Int((word >> bit) & 1)
    end
    return index + 1
end

"""
    reduced_density_matrix(psi, keep_sites; L)

Trace out all other sites from `psi * psi'`. For a full statevector, infer
`L` from its power-of-two length unless supplied. Site 1 is the most
significant bit. In the output, the first entry of `keep_sites` is the most
significant bit. The result has trace `sum(abs2, psi)`.
"""
function reduced_density_matrix(psi::AbstractVector, keep_sites::AbstractVector{<:Integer};
                                L::Integer=trailing_zeros(length(psi)))
    ispow2(length(psi)) && L == trailing_zeros(length(psi)) ||
        throw(DimensionMismatch("expected a statevector of length 2^L"))
    keep, traced = _density_bits(L, keep_sites)
    amplitudes = Matrix{eltype(psi)}(undef, 1 << length(keep), 1 << length(traced))
    for (i, value) in enumerate(psi)
        word = i - 1
        amplitudes[_density_index(word, keep), _density_index(word, traced)] = value
    end
    return amplitudes * amplitudes'
end

"""
    reduced_density_matrix(psi, sec::SpinSector, keep_sites)

Trace out the other sites directly from amplitudes in `sec.states` order.
Use the same site and output conventions as for a full statevector.
"""
function reduced_density_matrix(psi::AbstractVector, sec::SpinSector,
                                keep_sites::AbstractVector{<:Integer})
    length(psi) == length(sec) || throw(DimensionMismatch("sector dimension"))
    keep, traced = _density_bits(sec.L, keep_sites)
    T = typeof(zero(eltype(psi)) * conj(zero(eltype(psi))))
    rho = zeros(T, 1 << length(keep), 1 << length(keep))
    groups = Dict{Int,Vector{Tuple{Int,eltype(psi)}}}()
    for (word, value) in zip(sec.states, psi)
        iszero(value) && continue
        group = get!(() -> Tuple{Int,eltype(psi)}[], groups, _density_index(word, traced))
        push!(group, (_density_index(word, keep), value))
    end
    for group in values(groups)
        for (j, b) in group, (i, a) in group
            rho[i, j] += a * conj(b)
        end
    end
    return rho
end
