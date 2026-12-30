struct SymmetrySector
    spin::SpinSector{Vector{UInt64},Vector{Int}}
    z2::Int
    refl::Int
    representatives::Vector{UInt64}
    membership::Vector{Int32}
    orbit_sizes::Vector{UInt8}
end

Base.length(s::SymmetrySector) = length(s.representatives)

@inline function _spin_index(s::SpinSector, word)
    k = s.L ÷ 2
    mask = (UInt64(1) << k) - 1
    @inbounds return s.lowhalf[Int(word & mask)+1] + s.highhalf[Int(word >> k)+1]
end

"""
    symmetry_sector(L; z2=1, refl=1, max_states=50_000_000)

Construct the zero-magnetization basis with the given global spin-flip and
reflection eigenvalues (each ±1). Each orbit is represented by its smallest
big-endian bitstring. In the full spin sector, `membership[i]` is the signed
one-based orbit index (zero for excluded states). Divide each signed orbit
amplitude by `sqrt(orbit_sizes[abs(membership[i])])` to expand it.
"""
function symmetry_sector(L::Integer; z2::Integer=1, refl::Integer=1, max_states=50_000_000)
    L >= 2 && iseven(L) || throw(ArgumentError("expected an even L ≥ 2"))
    z2 in (-1, 1) && refl in (-1, 1) || throw(ArgumentError("parities must be ±1"))
    spin = spin_sector(L; max_states=min(max_states, typemax(Int32)))
    membership = zeros(Int32, length(spin))
    representatives = UInt64[]
    orbit_sizes = UInt8[]
    mask = (UInt64(1) << L) - 1
    for word in spin.states
        reflected = bitreverse(word) >> (64 - L)
        orbit = (word, word ⊻ mask, reflected, reflected ⊻ mask)
        word == minimum(orbit) || continue
        # Repeated members impose a stabilizer condition on the character.
        word == reflected && refl == -1 && continue
        word == orbit[4] && z2 * refl == -1 && continue
        push!(representatives, word)
        push!(orbit_sizes, word in (reflected, orbit[4]) ? 2 : 4)
        for (member, sign) in zip(orbit, (1, z2, refl, z2 * refl))
            membership[_spin_index(spin, member)] = sign * length(representatives)
        end
    end
    return SymmetrySector(spin, z2, refl, representatives, membership, orbit_sizes)
end

# ELL layout: neighboring GPU threads process neighboring rows. Each slot
# represents a bond action on the orbit representative, including repeated
# destinations if several bonds lead to the same orbit.
struct SymmetryMap{A,B,C}
    diagonal::A
    columns::B
    weights::C
end
Base.size(a::SymmetryMap) = (length(a.diagonal), length(a.diagonal))

function sector_map(h::XXZChain, s::SymmetrySector; device=:cpu, precision=Float64)
    h.L == s.spin.L || throw(DimensionMismatch("sector width"))
    precision in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64"))
    ext = _ed_backend(device)
    n, L = length(s), h.L
    diagonal = Vector{precision}(undef, n)
    columns = zeros(Int32, n, L-1)
    weights = zeros(precision, n, L-1)
    odd, even = precision(1-h.s), precision(h.s)
    xy, zz = precision(2exp(-h.delta)), precision(exp(h.delta))
    for (i, word) in enumerate(s.representatives)
        changed = word ⊻ (word >> 1)
        diag = zero(precision)
        for j in 1:L-1
            w = isodd(j) ? odd : even
            sh = L - 1 - j
            if isodd(changed >> sh)
                diag -= w
                dest = s.membership[_spin_index(s.spin, word ⊻ (UInt64(3) << sh))]
                iszero(dest) && continue
                col = abs(dest)
                columns[i, j] = col
                # Apply H at the representative and divide by its amplitude
                # in the normalized orbit ket.
                ratio = precision(s.orbit_sizes[i]) / precision(s.orbit_sizes[col])
                weights[i, j] = sign(dest) * (xy * w) * sqrt(ratio)
            else
                diag += w
            end
        end
        diagonal[i] = zz * diag
    end
    a = SymmetryMap(diagonal, columns, weights)
    return isnothing(ext) ? a : ext.upload(a)
end

@inline function _symmetry_row(i, v, diagonal, columns, weights)
    @inbounds value = diagonal[i] * v[i]
    @inbounds for j in axes(columns, 2)
        col = columns[i, j]
        iszero(col) || (value += weights[i, j] * v[col])
    end
    return value
end

function (a::SymmetryMap)(v::Vector)
    length(v) == length(a.diagonal) || throw(DimensionMismatch("sector dimension"))
    out = similar(v, promote_type(eltype(v), eltype(a.diagonal)))
    if length(v) >= 16384 && Threads.nthreads() > 1
        Threads.@threads for i in eachindex(v)
            out[i] = _symmetry_row(i, v, a.diagonal, a.columns, a.weights)
        end
    else
        for i in eachindex(v)
            out[i] = _symmetry_row(i, v, a.diagonal, a.columns, a.weights)
        end
    end
    return out
end
Base.:*(a::SymmetryMap, v::AbstractVector) = a(v)

"""Krylov low-energy Ritz pairs in a spin-flip and reflection parity sector."""
function low_energy(h::XXZChain, s::SymmetrySector; nev=1, device=:cpu, tol=1e-11,
                    maxiter=100, rng=Random.default_rng())
    1 <= nev <= length(s) || throw(ArgumentError("invalid eigenvalue count"))
    a = sector_map(h, s; device)
    nev == 1 && return _ed_ritz(a, s, a.diagonal; nev, tol, maxiter, rng)

    # A single Krylov start can miss multiplicities. Move each converged
    # eigenpair above the physical spectrum before starting the next solve.
    bond_norm = 2exp(-h.delta) + exp(h.delta)
    total_weight = (h.L ÷ 2) * abs(1-h.s) + (h.L ÷ 2 - 1) * abs(h.s)
    shift = 2 * max(1.0, total_weight * bond_norm)
    vectors = typeof(similar(a.diagonal, Float64))[]
    energies, residuals = Float64[], Float64[]
    function lifted(v)
        w = a(v)
        for q in vectors
            w .+= (shift * dot(q, v)) .* q
        end
        return w
    end
    for _ in 1:nev
        pair = _ed_ritz(lifted, s, a.diagonal; nev=1, tol, maxiter, rng)
        q = only(pair.vectors)
        w = a(q)
        energy = real(dot(q, w))
        push!(energies, energy)
        push!(residuals, norm(w .- energy .* q))
        push!(vectors, q)
    end
    order = sortperm(energies)
    return (; energies=energies[order], vectors=vectors[order], residuals=residuals[order], sector=s)
end
