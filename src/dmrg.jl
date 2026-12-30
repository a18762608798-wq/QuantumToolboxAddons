struct _DMRGCPU end
function _dmrg_gpu_backend end

_dmrg_upload(::_DMRGCPU, x) = x
_dmrg_sync(::_DMRGCPU) = nothing
_dmrg_zeros(::_DMRGCPU, T, dims...) = zeros(T, dims...)

function _dmrg_gemm(::_DMRGCPU, ta, tb, A, B)
    rows = size(A, ta == 'N' ? 1 : 2)
    cols = size(B, tb == 'N' ? 2 : 1)
    batch = size(A, 3)
    C = similar(A, rows, cols, batch)
    for k in 1:batch
        a = view(A, :, :, k)
        b = view(B, :, :, k)
        mul!(view(C, :, :, k), ta == 'N' ? a : transpose(a), tb == 'N' ? b : transpose(b))
    end
    return C
end

function _dmrg_eigh(::_DMRGCPU, A)
    for k in axes(A, 3)
        matrix = view(A, :, :, k)
        # Copy into LAPACK's workspace since its input and output may alias.
        matrix .= eigen!(Symmetric(copy(matrix), :L)).vectors
    end
    return A
end

function _dmrg_permute(A, order)
    return order == ntuple(identity, ndims(A)) ? A : permutedims(A, order)
end

# Group each tensor's axes into two matrix dimensions, retaining batch last.
function _dmrg_matrix(A, rows, cols)
    batch = ndims(A)
    m = prod(i -> size(A, i), rows; init=1)
    n = prod(i -> size(A, i), cols; init=1)
    if (cols..., rows..., batch) == ntuple(identity, batch)
        return 'T', reshape(A, n, m, size(A, batch))
    end
    return 'N', reshape(_dmrg_permute(A, (rows..., cols..., batch)), m, n, size(A, batch))
end

function _dmrg_contract(backend, A, B, axes_a, axes_b)
    free_a = filter(i -> i ∉ axes_a, ntuple(identity, ndims(A) - 1))
    free_b = filter(i -> i ∉ axes_b, ntuple(identity, ndims(B) - 1))
    ta, a = _dmrg_matrix(A, free_a, axes_a)
    tb, b = _dmrg_matrix(B, axes_b, free_b)
    shape = (map(i -> size(A, i), free_a)..., map(i -> size(B, i), free_b)..., size(A, ndims(A)))
    return reshape(_dmrg_gemm(backend, ta, tb, a, b), shape)
end

function _dmrg_mpo(backend, ::Type{T}, L, s_vals, delta, xbias, zpenalty) where {T}
    batch = length(s_vals)
    xy = exp(-delta)
    zz = exp(delta)
    return map(1:L) do site
        # Left/right virtual channels are 1 (no term yet), 2:4 (open bond),
        # and 5 (term completed). Physical indices are output, then input.
        D = !iszero(zpenalty) ? 7 : iszero(xbias) ? 5 : 6
        W = zeros(T, D, 2, 2, D, batch)
        for (k, s) in enumerate(s_vals)
            weight = isodd(site) ? 1 - s : s
            for p in 1:2
                W[1, p, p, 1, k] = W[5, p, p, 5, k] = one(T)
            end
            W[2, 2, 1, 5, k] = W[3, 1, 2, 5, k] = one(T)
            W[4, 1, 1, 5, k] = one(T)
            W[4, 2, 2, 5, k] = -one(T)
            if D >= 6
                a, b = site==1 ? 1 : 6, site==L ? 5 : 6
                W[a,1,2,b,k] = W[a,2,1,b,k] = site==1 ? -T(xbias) : one(T)
            end
            if D == 7
                # zpenalty * (sum Z)^2; the scalar L term is optional in
                # the optimizer, and omitted to reduce cancellation.
                for p in 1:2
                    z = p==1 ? one(T) : -one(T)
                    W[1,p,p,7,k] = 2T(zpenalty)*z
                    W[7,p,p,7,k] = one(T)
                    W[7,p,p,5,k] = z
                end
            end
            if site < L
                W[1, 1, 2, 2, k] = W[1, 2, 1, 3, k] = T(2 * xy * weight)
                W[1, 1, 1, 4, k] = T(zz * weight)
                W[1, 2, 2, 4, k] = -T(zz * weight)
            end
        end
        left = site == 1 ? (1:1) : (1:D)
        right = site == L ? (5:5) : (1:D)
        _dmrg_upload(backend, W[left, :, :, right, :])
    end
end

function _dmrg_bonds(L, chi)
    # Grow inward from the two ends, avoiding integer overflow in 2^L.
    bonds = ones(Int, L + 1)
    for i in 2:(L ÷ 2 + 1)
        bonds[i] = bonds[L + 2 - i] = bonds[i - 1] + min(bonds[i - 1], chi - bonds[i - 1])
    end
    return bonds
end

_dmrg_allocate_mps(T, bonds, batch) =
    [Array{T}(undef, bonds[i], 2, bonds[i+1], batch) for i in 1:length(bonds)-1]

function _dmrg_initial_mps(backend, rng, ::Type{T}, bonds, batch) where {T}
    mps = _dmrg_allocate_mps(T, bonds, batch)
    for k in 1:batch
        for i in length(mps):-1:2
            left, right = bonds[i], bonds[i + 1]
            # Independent random isometries give a right-canonical starting MPS.
            q = qr(randn(rng, T, 2 * right, left)).Q
            thin_q = q * Matrix{T}(I, 2 * right, left)
            mps[i][:, :, :, k] .= reshape(transpose(thin_q), left, 2, right)
        end
        center = randn(rng, T, 2 * bonds[2])
        mps[1][:, :, :, k] .= reshape(center / norm(center), 1, 2, bonds[2])
    end
    return [_dmrg_upload(backend, A) for A in mps]
end

# Product of singlets on the stronger bonds. On the even-bond side a
# second virtual index carries the unpaired end spin all the way to L.
# The inactive rows complete the right-isometry with coordinate vectors.
function _dmrg_dimers(backend,T,bonds,params)
    mps = _dmrg_allocate_mps(T,bonds,length(params))
    L = length(mps)
    for (k,s) in enumerate(params), i in 1:L
        outer = s>0.5 && L>2
        channels = outer && 1<i<L ? 2 : 1
        opening = outer ? i==1 || iseven(i) && i<L : isodd(i)
        A = reshape(view(mps[i],:,:,:,k),bonds[i],:)
        fill!(A,0)
        if opening
            for a in 1:channels
                A[a,2a-1] = inv(sqrt(T(2)))
                A[a,2(a+channels)] = -inv(sqrt(T(2)))
            end
            for j in channels+1:bonds[i]
                # First complete the symmetric partners, then unused columns.
                r = j-channels
                if r<=channels
                    A[j,2r-1] = A[j,2(r+channels)] = inv(sqrt(T(2)))
                else
                    A[j,r<=2channels ? 2(r-channels) : r<=3channels ? 2(r-channels)-1 : j] = 1
                end
            end
        else
            for a in 1:channels
                A[a,2a] = A[a+channels,2a-1] = 1
            end
            for j in 2channels+1:bonds[i]
                A[j,j] = 1
            end
        end
    end
    [_dmrg_upload(backend,A) for A in mps]
end

# Environments carry (bra bond, ket bond, MPO channel, batch).
function _dmrg_left(backend, env, A, W)
    x = _dmrg_contract(backend, A, env, (1,), (1,))             # p, b, c, w
    x = _dmrg_contract(backend, x, W, (4, 1), (1, 2))          # b, c, t, u
    x = _dmrg_contract(backend, x, A, (2, 3), (1, 2))          # b, u, d
    return permutedims(x, (1, 3, 2, 4))
end

function _dmrg_right(backend, env, A, W)
    return _dmrg_left(backend, env, permutedims(A, (3, 2, 1, 4)), permutedims(W, (4, 2, 3, 1, 5)))
end

function _dmrg_apply(backend, left, W12, right, theta)
    x = _dmrg_contract(backend, left, theta, (2,), (1,))       # a, w, s, t, d
    x = _dmrg_contract(backend, x, W12, (2, 3, 4), (1, 2, 3)) # a, d, p, q, u
    return _dmrg_contract(backend, x, right, (2, 5), (2, 3))   # a, p, q, b
end

# Overlap environments carry (current bond, fixed bond, batch). MPS
# tensors are real in both precision phases.
function _dmrg_overlap_left(backend, env, current, fixed)
    x = _dmrg_contract(backend, env, fixed, (2,), (1,))
    return _dmrg_contract(backend, current, x, (1, 2), (1, 2))
end

function _dmrg_overlap_right(backend, env, current, fixed)
    x = _dmrg_contract(backend, fixed, env, (3,), (2,))
    return _dmrg_contract(backend, current, x, (2, 3), (2, 3))
end

function _dmrg_overlap_vector(backend, left, right, first, second)
    pair = _dmrg_contract(backend, first, second, (3,), (1,))
    x = _dmrg_contract(backend, left, pair, (2,), (1,))
    v = _dmrg_contract(backend, x, right, (4,), (2,))
    return reshape(v, :, 1, size(v, 5))
end

function _dmrg_state_overlaps(backend, mps, fixed)
    edge = _dmrg_upload(backend, ones(eltype(first(mps)), 1, 1, size(first(mps), 4)))
    return map(fixed) do previous
        env = edge
        for i in eachindex(mps)
            env = _dmrg_overlap_left(backend, env, mps[i], previous[i])
        end
        Array(vec(env))
    end
end

_dmrg_norm(v) = sqrt.(sum(abs2, v; dims=1))

function _dmrg_lanczos(backend, left, W12, right, theta, krylov_dim, projectors, weight)
    T = eltype(theta)
    batch = size(theta, 5)
    dim = length(theta) ÷ batch
    kmax = min(krylov_dim, dim)
    Q = _dmrg_zeros(backend, T, dim, kmax, batch)
    alpha = _dmrg_zeros(backend, T, kmax, 1, batch)
    beta = similar(alpha)
    fill!(beta, zero(T))
    active = similar(alpha)
    v = reshape(theta, dim, 1, batch)
    q = v ./ _dmrg_norm(v)
    for j in 1:kmax
        Q[:, j:j, :] .= q
        w = reshape(_dmrg_apply(backend, left, W12, right, reshape(q, size(theta))), size(q))
        for v in projectors
            overlap = _dmrg_gemm(backend, 'T', 'N', v, q)
            w .+= weight .* overlap .* v
        end
        a = sum(q .* w; dims=1)
        alpha[j:j, :, :] .= a
        if j == 1
            active[j:j, :, :] .= one(T)
        else
            active[j:j, :, :] .= (view(beta, j-1:j-1, :, :) .> zero(T))
        end
        j == kmax && break

        # Reorthogonalize twice to keep a nearly vanishing residual from
        # reproducing earlier vectors after normalization, especially at s=0 or 1.
        # Unused columns stay zero, so all parameter points share this layout.
        wscale = _dmrg_norm(w)
        for _ in 1:2
            projection = _dmrg_gemm(backend, 'T', 'N', Q, w)
            w .-= _dmrg_gemm(backend, 'N', 'N', Q, projection)
        end
        b = _dmrg_norm(w)
        live = b .> (8eps(T)) .* max.(wscale, abs.(a))
        beta[j:j, :, :] .= ifelse.(live, b, zero(T))
        q = ifelse.(live, w ./ ifelse.(live, b, one(T)), zero(T))
    end

    # In a breakdown, place the padded block above the active Ritz spectrum,
    # including when the minimum of the active block is zero or positive.
    bound = maximum(abs, alpha; dims=1) .+ 2 .* maximum(abs, beta; dims=1)
    diagonal = ifelse.(active .> zero(T), alpha, bound .+ max.(one(T), bound))
    row = _dmrg_upload(backend, reshape(collect(1:kmax), kmax, 1))
    col = _dmrg_upload(backend, reshape(collect(1:kmax), 1, kmax))
    projected = ifelse.(row .== col, diagonal,
                         ifelse.(row .+ 1 .== col, beta,
                                 ifelse.(row .== col .+ 1, permutedims(beta, (2, 1, 3)), zero(T))))
    ritz = _dmrg_eigh(backend, projected)
    coeffs = copy(view(ritz, :, 1:1, :))
    return reshape(_dmrg_gemm(backend, 'N', 'N', Q, coeffs), size(theta))
end

function _dmrg_split(backend, theta, keep, to_right)
    left, _, _, right, batch = size(theta)
    A = reshape(theta, 2 * left, 2 * right, batch)
    # When the full basis on the isometric side is retained, the identity is
    # an exact factorization. Build its batch with a single broadcast.
    side = size(A, to_right ? 1 : 2)
    if side == keep
        identity = _dmrg_upload(backend, reshape(Matrix{eltype(A)}(I, side, side), side, side, 1))
        basis = similar(A, side, side, batch)
        basis .= identity
        X, Y = to_right ? (basis, A) : (A, basis)
    elseif to_right
        rho = _dmrg_gemm(backend, 'N', 'T', A, A)
        vectors = _dmrg_eigh(backend, rho)
        X = copy(view(vectors, :, side-keep+1:side, :))
        Y = _dmrg_gemm(backend, 'T', 'N', X, A)
    else
        rho = _dmrg_gemm(backend, 'T', 'N', A, A)
        vectors = _dmrg_eigh(backend, rho)
        V = copy(view(vectors, :, side-keep+1:side, :))
        X = _dmrg_gemm(backend, 'N', 'N', A, V)
        Y = permutedims(V, (2, 1, 3))
    end
    return reshape(X, left, 2, keep, batch), reshape(Y, keep, 2, right, batch)
end

function _dmrg_phase!(backend, mps, s_vals, delta, sweeps, krylov_dim, xbias, zpenalty,
                      fixed, ortho_weight)
    L = length(mps)
    T = eltype(first(mps))
    batch = length(s_vals)
    W = _dmrg_mpo(backend, T, L, s_vals, delta, xbias, zpenalty)
    # Contract the neighboring MPO tensors once per phase and pack their
    # indices as (incoming MPO, two inputs, two outputs, outgoing MPO, batch).
    pairs = [permutedims(_dmrg_contract(backend, W[i], W[i+1], (4,), (1,)),
                         (1, 3, 5, 2, 4, 6, 7)) for i in 1:L-1]
    left, right = similar(mps), similar(mps)
    edge = _dmrg_upload(backend, ones(T, 1, 1, 1, batch))
    left[1] = right[L] = edge
    for i in L:-1:3
        right[i-1] = _dmrg_right(backend, right[i], mps[i], W[i])
    end
    weight = T(ortho_weight)
    overlap_edge = isempty(fixed) ? nothing : reshape(edge, 1, 1, batch)
    overlaps = map(fixed) do previous
        left_overlap, right_overlap = Vector{typeof(overlap_edge)}(undef, L), Vector{typeof(overlap_edge)}(undef, L)
        left_overlap[1] = right_overlap[L] = overlap_edge
        for i in L:-1:3
            right_overlap[i-1] = _dmrg_overlap_right(backend, right_overlap[i], mps[i], previous[i])
        end
        (; left=left_overlap, right=right_overlap, previous)
    end
    for _ in 1:sweeps
        for to_right in (true, false)
            sites = to_right ? (1:L-1) : (L-1:-1:1)
            for i in sites
                theta = _dmrg_contract(backend, mps[i], mps[i+1], (3,), (1,))
                projectors = map(overlaps) do o
                    _dmrg_overlap_vector(backend, o.left[i], o.right[i+1], o.previous[i], o.previous[i+1])
                end
                theta = _dmrg_lanczos(backend, left[i], pairs[i], right[i+1], theta, krylov_dim, projectors, weight)
                mps[i], mps[i+1] = _dmrg_split(backend, theta, size(mps[i], 3), to_right)
                if to_right
                    left[i+1] = _dmrg_left(backend, left[i], mps[i], W[i])
                    for o in overlaps
                        o.left[i+1] = _dmrg_overlap_left(backend, o.left[i], mps[i], o.previous[i])
                    end
                else
                    right[i] = _dmrg_right(backend, right[i+1], mps[i+1], W[i+1])
                    for o in overlaps
                        o.right[i] = _dmrg_overlap_right(backend, o.right[i+1], mps[i+1], o.previous[i+1])
                    end
                end
            end
        end
    end

    # Terminal MPO channel on sites 2:L is the identity. Contract that
    # channel for the actual norm before returning the variational energy.
    overlap = _dmrg_right(backend, copy(view(right[1], :, :, 5:5, :)), mps[1],
                         copy(view(W[1], :, :, :, 1:1, :)))
    mps[1] ./= sqrt.(overlap)
    # Only the first tensor initiates the global X string. Remove it for
    # the physical energy; channel six never mixes with the other channels.
    if !iszero(zpenalty)
        W = _dmrg_mpo(backend, T, L, s_vals, delta, 0.0, 0.0)
        for i in L:-1:2
            right[i-1] = _dmrg_right(backend,right[i],mps[i],W[i])
        end
    elseif !iszero(xbias)
        fill!(view(W[1],:,:,:,6:6,:),zero(T))
    end
    return vec(_dmrg_right(backend, right[1], mps[1], W[1]))
end

# Refresh the right canonical form after FP32 -> FP64 conversion. The pair's
# rank already fits the stored bond, so no physical Schmidt weight is discarded.
function _dmrg_recanonicalize!(backend, mps)
    for i in length(mps)-1:-1:1
        theta = _dmrg_contract(backend, mps[i], mps[i+1], (3,), (1,))
        mps[i], mps[i+1] = _dmrg_split(backend, theta, size(mps[i], 3), false)
    end
    return mps
end

"""
    batched_dmrg(L, s_vals; delta=-2.0, chi=32, device=:cpu, sweeps_fp32=2,
                 sweeps_fp64=2, krylov_dim=8, seed=42, batch_size=nothing,
                 return_tensors=true, nstates=1, ortho_weight=20.0)

Approximate ground states of an open spin chain with bond interaction
`exp(-delta)*(XX + YY) + exp(delta)*ZZ`. Odd bonds have weight `1 - s`
and even bonds weight `s`. Each sweep visits all bonds in both directions.

Returns `(; energies, tensors, time_fp32, time_fp64)`. Energies are a host
`Vector{Float64}` in input order. The host site tensors use layout
`(left_bond, physical_spin, right_bond, parameter)` and have the type of the
last precision phase. Set `return_tensors=false` to skip their export.
Timings are seconds summed over chunks, including environment construction,
sweeps and final energy contraction. Load CUDA before requesting `:gpu`.

For `nstates > 1`, optimize successive states with a positive penalty
`ortho_weight` for overlap with each previously optimized state. Energies
have shape `(nstates, length(s_vals))` and exclude all penalties and biases.
`tensors[m]` holds state `m` in the same layout as the single-state result.
The additional field `overlaps[j,k,p]` is the absolute overlap between states
`j` and `k` at parameter index `p`.
"""
function batched_dmrg(L::Integer, s_vals; delta::Real=-2.0, chi::Integer=32,
                      device::Symbol=:cpu, sweeps_fp32::Integer=2, sweeps_fp64::Integer=2,
                      krylov_dim::Integer=8, seed::Integer=42, batch_size::Union{Nothing,Integer}=nothing,
                      return_tensors::Bool=true, xbias::Real=0.0, zpenalty::Real=0.0, initial::Symbol=:random,
                      nstates::Integer=1, ortho_weight::Real=20.0)
    L >= 2 || throw(ArgumentError("L must be at least 2"))
    nstates >= 1 && (L >= 8sizeof(Int)-1 || nstates <= 1 << L) ||
        throw(ArgumentError("invalid state count"))
    if nstates > 1
        weight = sweeps_fp32 > 0 ? Float32(ortho_weight) : Float64(ortho_weight)
        isfinite(weight) && weight > 0 || throw(ArgumentError("expected a finite positive overlap penalty"))
    end
    chi >= 1 || throw(ArgumentError("chi must be positive"))
    krylov_dim >= 2 || throw(ArgumentError("krylov_dim must be at least 2"))
    sweeps_fp32 >= 0 && sweeps_fp64 >= 0 && max(sweeps_fp32, sweeps_fp64) > 0 ||
        throw(ArgumentError("sweep counts must be nonnegative with at least one sweep"))
    isnothing(batch_size) || batch_size >= 1 || throw(ArgumentError("batch_size must be positive"))
    isfinite(zpenalty) && zpenalty>=0 || throw(ArgumentError("invalid Z penalty"))
    isfinite(xbias) || throw(ArgumentError("invalid X bias"))
    initial in (:random,:dimers) || throw(ArgumentError("unknown initial state"))
    if initial===:dimers
        iseven(L) && chi >= (L==2 ? 2 : 4) || throw(ArgumentError("dimer start needs even L and chi >= 4 (2 for L=2)"))
    end
    params = [Float64(s) for s in s_vals]
    all(isfinite, params) || throw(ArgumentError("s_vals must be finite"))
    delta64 = Float64(delta)
    isfinite(exp(delta64)) && isfinite(exp(-delta64)) ||
        throw(ArgumentError("delta must give finite interaction coefficients"))
    backend = if device === :cpu
        _DMRGCPU()
    elseif device === :gpu
        applicable(_dmrg_gpu_backend) || throw(ArgumentError("load CUDA before using device=:gpu"))
        _dmrg_gpu_backend()
    else
        throw(ArgumentError("device must be :cpu or :gpu"))
    end

    batch = length(params)
    chunk_size = isnothing(batch_size) ? max(1, batch) : min(batch_size, max(1, batch))
    energies = Matrix{Float64}(undef, nstates, batch)
    rng = MersenneTwister(seed)
    start_type = sweeps_fp32 > 0 ? Float32 : Float64
    final_type = sweeps_fp64 > 0 ? Float64 : Float32
    bonds = _dmrg_bonds(Int(L), Int(chi))
    tensors = return_tensors ? [_dmrg_allocate_mps(final_type, bonds, batch) for _ in 1:nstates] : nothing
    overlaps = nstates > 1 ? zeros(Float64, nstates, nstates, batch) : nothing
    time_fp32 = time_fp64 = 0.0
    for first_index in 1:chunk_size:batch
        indices = first_index:min(first_index + chunk_size - 1, batch)
        chunk = view(params, indices)
        fixed = ()
        for m in 1:nstates
            mps = m == 1 && initial === :dimers ? _dmrg_dimers(backend, start_type, bonds, chunk) :
                  _dmrg_initial_mps(backend, rng, start_type, bonds, length(chunk))
            weight = m == 1 ? 0.0 : ortho_weight
            _dmrg_sync(backend)
            if sweeps_fp32 > 0
                time_fp32 += @elapsed begin
                    fixed32 = final_type === Float64 ? map(state -> [Float32.(A) for A in state], fixed) : fixed
                    energy = _dmrg_phase!(backend, mps, chunk, delta64, sweeps_fp32, krylov_dim,
                                          xbias, zpenalty, fixed32, weight)
                    _dmrg_sync(backend)
                end
            end
            if sweeps_fp64 > 0
                time_fp64 += @elapsed begin
                    if start_type === Float32
                        mps = _dmrg_recanonicalize!(backend, [Float64.(A) for A in mps])
                    end
                    energy = _dmrg_phase!(backend, mps, chunk, delta64, sweeps_fp64, krylov_dim,
                                          xbias, zpenalty, fixed, weight)
                    _dmrg_sync(backend)
                end
            end
            energies[m, indices] .= Array(energy)
            if return_tensors
                for i in eachindex(mps)
                    tensors[m][i][:, :, :, indices] .= Array(mps[i])
                end
            end
            if nstates > 1
                for (k, overlap) in enumerate(_dmrg_state_overlaps(backend, mps, fixed))
                    overlaps[m, k, indices] .= abs.(overlap)
                    overlaps[k, m, indices] .= abs.(overlap)
                end
                overlaps[m, m, indices] .= 1
                if m < nstates
                    m == 1 ? (fixed = [mps]) : push!(fixed, mps)
                end
            end
        end
    end
    if nstates == 1
        return (; energies=vec(energies), tensors=isnothing(tensors) ? nothing : only(tensors), time_fp32, time_fp64)
    end
    return (; energies, tensors, time_fp32, time_fp64, overlaps)
end
