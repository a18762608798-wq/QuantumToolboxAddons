struct _DMRGCPU end

_dmrg_upload(::_DMRGCPU, x) = x
_dmrg_sync(::_DMRGCPU) = nothing
_dmrg_zeros(::_DMRGCPU, T, dims...) = zeros(T, dims...)
_dmrg_conj(A) = eltype(A) <: Real ? A : conj(A)

function _dmrg_gemm(::_DMRGCPU, ta, tb, A, B)
    rows = size(A, ta == 'N' ? 1 : 2)
    cols = size(B, tb == 'N' ? 2 : 1)
    batch = size(A, 3)
    C = similar(A, rows, cols, batch)
    for k in 1:batch
        a = view(A, :, :, k)
        b = view(B, :, :, k)
        oa = ta == 'N' ? a : (ta == 'C' ? adjoint(a) : transpose(a))
        ob = tb == 'N' ? b : (tb == 'C' ? adjoint(b) : transpose(b))
        mul!(view(C, :, :, k), oa, ob)
    end
    return C
end

function _dmrg_eigh(::_DMRGCPU, A)
    isreal_el = eltype(A) <: Real
    for k in axes(A, 3)
        matrix = view(A, :, :, k)
        # Copy into LAPACK's workspace since its input and output may alias.
        if isreal_el
            matrix .= eigen!(Symmetric(copy(matrix), :L)).vectors
        else
            matrix .= eigen!(Hermitian(copy(matrix), :L)).vectors
        end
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

# Compact batched MPO builder for the XXZChain convenience overload.
function _dmrg_mpo(backend, ::Type{T}, L, s_vals, delta, xbias, zpenalty) where {T}
    batch = length(s_vals)
    xy = exp(-delta)
    zz = exp(delta)
    return map(1:L) do site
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
                a, b = site == 1 ? 1 : 6, site == L ? 5 : 6
                W[a, 1, 2, b, k] = W[a, 2, 1, b, k] = site == 1 ? -T(xbias) : one(T)
            end
            if D == 7
                for p in 1:2
                    z = p == 1 ? one(T) : -one(T)
                    W[1, p, p, 7, k] = 2 * T(zpenalty) * z
                    W[7, p, p, 7, k] = one(T)
                    W[7, p, p, 5, k] = z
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

# Pack an arbitrary batch of DenseMPOs (possibly with different bond dimensions)
# into uniform padded rank-5 site tensors (Wl, d, d, Wr, batch) on `backend`.
function _pack_mpo_batch(backend, ::Type{T}, mpos::AbstractVector{<:DenseMPO}) where {T}
    batch = length(mpos)
    batch >= 1 || throw(ArgumentError("expected at least one DenseMPO"))
    L = length(mpos[1])
    sdims = site_dims(mpos[1])
    max_bdims = ones(Int, L + 1)
    for mpo in mpos
        length(mpo) == L || throw(DimensionMismatch("all MPOs in a batch must have the same length"))
        site_dims(mpo) == sdims || throw(DimensionMismatch("all MPOs in a batch must have the same site dimensions"))
        bd = bond_dims(mpo)
        for i in 1:(L + 1)
            bd[i] > max_bdims[i] && (max_bdims[i] = bd[i])
        end
    end
    return map(1:L) do i
        d = sdims[i]
        W = zeros(T, max_bdims[i], d, d, max_bdims[i + 1], batch)
        for (k, mpo) in enumerate(mpos)
            Wi = mpo[i]
            wl, _, _, wr = size(Wi)
            W[1:wl, :, :, 1:wr, k] .= Wi
        end
        _dmrg_upload(backend, W)
    end
end

function _dmrg_bonds(site_dims::AbstractVector{<:Integer}, chi::Integer)
    L = length(site_dims)
    left_cap = ones(Int, L + 1)
    right_cap = ones(Int, L + 1)
    for i in 1:L
        d = Int(site_dims[i])
        left_cap[i + 1] = left_cap[i] >= chi ? Int(chi) : min(Int(chi), left_cap[i] * d)
    end
    for i in L:-1:1
        d = Int(site_dims[i])
        right_cap[i] = right_cap[i + 1] >= chi ? Int(chi) : min(Int(chi), right_cap[i + 1] * d)
    end
    return [min(left_cap[i], right_cap[i]) for i in 1:(L + 1)]
end

function _dmrg_allocate_mps(T, bonds, site_dims, batch)
    return [Array{T}(undef, bonds[i], site_dims[i], bonds[i + 1], batch) for i in eachindex(site_dims)]
end

_dmrg_allocate_mps(T, bonds, batch) = _dmrg_allocate_mps(T, bonds, fill(2, length(bonds) - 1), batch)

function _dmrg_initial_mps(backend, rng, ::Type{T}, bonds, site_dims, batch) where {T}
    mps = _dmrg_allocate_mps(T, bonds, site_dims, batch)
    for k in 1:batch
        for i in length(mps):-1:2
            left, d, right = bonds[i], site_dims[i], bonds[i + 1]
            # Independent random isometries give a right-canonical starting MPS.
            q = qr(randn(rng, T, d * right, left)).Q
            thin_q = q * Matrix{T}(I, d * right, left)
            mps[i][:, :, :, k] .= reshape(adjoint(thin_q), left, d, right)
        end
        d1 = site_dims[1]
        center = randn(rng, T, d1 * bonds[2])
        mps[1][:, :, :, k] .= reshape(center / norm(center), 1, d1, bonds[2])
    end
    return [_dmrg_upload(backend, A) for A in mps]
end

_dmrg_initial_mps(backend, rng, ::Type{T}, bonds, batch) where {T} =
    _dmrg_initial_mps(backend, rng, T, bonds, fill(2, length(bonds) - 1), batch)

function _dmrg_initial_states(initial_mps, site_dims, batch, nstates, chi)
    if isnothing(initial_mps)
        return nothing, isnothing(chi) ? 32 : Int(chi), false
    end
    states = nstates == 1 ? [initial_mps] : initial_mps
    states isa AbstractVector && length(states) == nstates ||
        throw(ArgumentError("initial_mps must supply one MPS batch per candidate state"))
    max_bonds = ones(Int, length(site_dims) + 1)
    is_complex = false
    for state in states
        state isa AbstractVector && length(state) == length(site_dims) ||
            throw(DimensionMismatch("each initial MPS must supply one tensor per site"))
        previous = 1
        for (i, A) in enumerate(state)
            A isa AbstractArray{<:Union{Real,Complex},4} ||
                throw(ArgumentError("initial MPS tensor $i must have axes (left, physical, right, batch)"))
            left, physical, right, points = size(A)
            left == previous && right > 0 || throw(DimensionMismatch("invalid initial MPS bond at site $i"))
            physical == site_dims[i] || throw(DimensionMismatch("initial MPS physical dimension mismatch at site $i"))
            points == batch || throw(DimensionMismatch("initial MPS batch must have $batch points"))
            max_bonds[i + 1] = max(max_bonds[i + 1], right)
            previous = right
            is_complex |= eltype(A) <: Complex
        end
        previous == 1 || throw(DimensionMismatch("initial MPS must have open boundaries"))
    end
    target_chi = isnothing(chi) ? maximum(max_bonds) : Int(chi)
    all(max_bonds .<= _dmrg_bonds(site_dims, target_chi)) ||
        throw(ArgumentError("target bond dimensions cannot be smaller than the initial MPS bonds"))
    return states, target_chi, is_complex
end

function _dmrg_resume_mps(backend, ::Type{T}, bonds, site_dims, state, indices) where {T}
    mps = _dmrg_allocate_mps(T, bonds, site_dims, length(indices))
    for (i, source) in enumerate(state)
        A = mps[i]
        fill!(A, zero(T))
        block = view(A, 1:size(source, 1), :, 1:size(source, 3), :)
        block .= Array(view(source, :, :, :, indices))
        all(isfinite, block) || throw(ArgumentError("initial MPS tensor $i contains non-finite values"))
    end
    for k in eachindex(indices)
        # Zero padding preserves the state. Right-to-left QR completes the added
        # basis directions and absorbs each gauge factor into the previous site.
        for i in length(mps):-1:2
            left, physical, right, _ = size(mps[i])
            A = reshape(view(mps[i], :, :, :, k), left, physical * right)
            factor = qr(adjoint(A))
            A .= adjoint(factor.Q * Matrix{T}(I, physical * right, left))
            previous = reshape(view(mps[i - 1], :, :, :, k), :, left)
            previous .= previous * adjoint(factor.R)
        end
        center = view(mps[1], :, :, :, k)
        nrm = norm(center)
        isfinite(nrm) && nrm > 0 || throw(ArgumentError("invalid initial MPS norm at batch point $(indices[k])"))
        center ./= nrm
    end
    return [_dmrg_upload(backend, A) for A in mps]
end

function _dmrg_add_batch_axis(state)
    state isa AbstractVector || throw(ArgumentError("initial_mps must be a vector of site tensors"))
    return map(state) do A
        A isa AbstractArray{<:Union{Real,Complex},3} ||
            throw(ArgumentError("initial MPS tensors must have axes (left, physical, right)"))
        reshape(A, size(A)..., 1)
    end
end

# Product of singlets on the stronger bonds (XXZChain helper).
function _dmrg_dimers(backend, T, bonds, params)
    L = length(bonds) - 1
    iseven(L) || throw(ArgumentError("dimer initialization requires an even chain length"))
    mps = _dmrg_allocate_mps(T, bonds, length(params))
    for A in mps
        fill!(A, zero(T))
    end
    inv_sqrt2 = one(T) / sqrt(T(2))
    for (k, s) in enumerate(params)
        if s <= 0.5
            for i in 1:2:L
                mps[i][1, 1, 1, k] = inv_sqrt2
                mps[i][1, 2, 2, k] = -inv_sqrt2
                mps[i + 1][1, 2, 1, k] = one(T)
                mps[i + 1][2, 1, 1, k] = one(T)
            end
        else
            mps[1][1, 1, 1, k] = inv_sqrt2
            mps[1][1, 2, 2, k] = -inv_sqrt2
            for i in 2:2:(L - 2)
                for e in 1:2
                    mps[i][e, 1, 2e - 1, k] = inv_sqrt2
                    mps[i][e, 2, 2e, k] = -inv_sqrt2
                    mps[i + 1][2e - 1, 2, e, k] = one(T)
                    mps[i + 1][2e, 1, e, k] = one(T)
                end
            end
            mps[L][1, 2, 1, k] = one(T)
            mps[L][2, 1, 1, k] = one(T)
        end
    end
    return [_dmrg_upload(backend, A) for A in mps]
end

# Environments carry (bra bond, ket bond, MPO channel, batch).
function _dmrg_left(backend, env, A, W)
    bra = _dmrg_conj(A)
    x = _dmrg_contract(backend, bra, env, (1,), (1,))          # p_out, b_bra, a_ket, wl
    x = _dmrg_contract(backend, x, W, (4, 1), (1, 2))          # b_bra, a_ket, p_in, wr
    x = _dmrg_contract(backend, x, A, (2, 3), (1, 2))          # b_bra, wr, b_ket
    return permutedims(x, (1, 3, 2, 4))
end

function _dmrg_right(backend, env, A, W)
    return _dmrg_left(backend, env, permutedims(A, (3, 2, 1, 4)), permutedims(W, (4, 2, 3, 1, 5)))
end

function _dmrg_apply(backend, left, W12, right, theta)
    x = _dmrg_contract(backend, left, theta, (2,), (1,))       # a, w, s, t, d
    x = _dmrg_contract(backend, x, W12, (2, 3, 4), (1, 2, 3))  # a, d, p, q, u
    return _dmrg_contract(backend, x, right, (2, 5), (2, 3))   # a, p, q, b
end

# Overlap environments carry (current bra bond, fixed ket bond, batch).
function _dmrg_overlap_left(backend, env, current, fixed)
    x = _dmrg_contract(backend, env, fixed, (2,), (1,))
    return _dmrg_contract(backend, _dmrg_conj(current), x, (1, 2), (1, 2))
end

function _dmrg_overlap_right(backend, env, current, fixed)
    x = _dmrg_contract(backend, fixed, env, (3,), (2,))
    return _dmrg_contract(backend, _dmrg_conj(current), x, (2, 3), (2, 3))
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
    R = real(T)
    batch = size(theta, 5)
    dim = length(theta) ÷ batch
    kmax = min(krylov_dim, dim)
    Q = _dmrg_zeros(backend, T, dim, kmax, batch)
    alpha = _dmrg_zeros(backend, R, kmax, 1, batch)
    beta = similar(alpha)
    fill!(beta, zero(R))
    active = similar(alpha)
    v = reshape(theta, dim, 1, batch)
    q = v ./ _dmrg_norm(v)
    w_scalar = T(weight)
    for j in 1:kmax
        Q[:, j:j, :] .= q
        w = reshape(_dmrg_apply(backend, left, W12, right, reshape(q, size(theta))), size(q))
        for proj in projectors
            overlap = _dmrg_gemm(backend, 'C', 'N', proj, q)
            w .+= w_scalar .* overlap .* proj
        end
        a = real.(sum(conj.(q) .* w; dims=1))
        alpha[j:j, :, :] .= a
        if j == 1
            active[j:j, :, :] .= one(R)
        else
            active[j:j, :, :] .= (view(beta, j - 1:j - 1, :, :) .> zero(R))
        end
        j == kmax && break

        # Reorthogonalize twice to keep a nearly vanishing residual from
        # reproducing earlier vectors after normalization.
        wscale = _dmrg_norm(w)
        for _ in 1:2
            projection = _dmrg_gemm(backend, 'C', 'N', Q, w)
            w .-= _dmrg_gemm(backend, 'N', 'N', Q, projection)
        end
        b = _dmrg_norm(w)
        live = b .> (8 * eps(R)) .* max.(wscale, abs.(a))
        beta[j:j, :, :] .= ifelse.(live, b, zero(R))
        q = ifelse.(live, w ./ ifelse.(live, b, one(R)), zero(T))
    end

    # The Lanczos tridiagonal matrix is always real symmetric for Hermitian operators.
    bound = maximum(abs, alpha; dims=1) .+ 2 .* maximum(abs, beta; dims=1)
    diagonal = ifelse.(active .> zero(R), alpha, bound .+ max.(one(R), bound))
    row = _dmrg_upload(backend, reshape(collect(1:kmax), kmax, 1))
    col = _dmrg_upload(backend, reshape(collect(1:kmax), 1, kmax))
    projected = ifelse.(row .== col, diagonal,
                        ifelse.(row .+ 1 .== col, beta,
                                ifelse.(row .== col .+ 1, permutedims(beta, (2, 1, 3)), zero(R))))
    ritz = _dmrg_eigh(backend, projected)
    coeffs_r = copy(view(ritz, :, 1:1, :))
    coeffs = T === R ? coeffs_r : T.(coeffs_r)
    return reshape(_dmrg_gemm(backend, 'N', 'N', Q, coeffs), size(theta))
end

function _dmrg_split(backend, theta, keep, to_right, discarded=nothing)
    left, d1, d2, right, batch = size(theta)
    A = reshape(theta, d1 * left, d2 * right, batch)
    side = size(A, to_right ? 1 : 2)
    # Project onto the discarded subspace to measure its weight directly.
    # Subtracting the retained weight from the total loses small truncation errors.
    if side == keep
        identity = _dmrg_upload(backend, reshape(Matrix{eltype(A)}(I, side, side), side, side, 1))
        basis = similar(A, side, side, batch)
        basis .= identity
        X, Y = to_right ? (basis, A) : (A, basis)
    elseif to_right
        rho = _dmrg_gemm(backend, 'N', 'C', A, A)
        vectors = _dmrg_eigh(backend, rho)
        X = copy(view(vectors, :, side - keep + 1:side, :))
        Y = _dmrg_gemm(backend, 'C', 'N', X, A)
        if !isnothing(discarded)
            rejected = copy(view(vectors, :, 1:side - keep, :))
            lost = _dmrg_gemm(backend, 'C', 'N', rejected, A)
            discarded .= max.(discarded, sum(abs2, lost; dims=(1, 2)) ./ sum(abs2, A; dims=(1, 2)))
        end
    else
        rho = _dmrg_gemm(backend, 'C', 'N', A, A)
        vectors = _dmrg_eigh(backend, rho)
        V = copy(view(vectors, :, side - keep + 1:side, :))
        X = _dmrg_gemm(backend, 'N', 'N', A, V)
        Y = _dmrg_conj(permutedims(V, (2, 1, 3)))
        if !isnothing(discarded)
            rejected = copy(view(vectors, :, 1:side - keep, :))
            lost = _dmrg_gemm(backend, 'N', 'N', A, rejected)
            discarded .= max.(discarded, sum(abs2, lost; dims=(1, 2)) ./ sum(abs2, A; dims=(1, 2)))
        end
    end
    return reshape(X, left, d1, keep, batch), reshape(Y, keep, d2, right, batch)
end

function _dmrg_sweep_energy(backend, mps, W_opt, W_phys, right, edge)
    env = right[1]
    if W_phys !== W_opt
        env = edge
        for i in length(mps):-1:2
            env = _dmrg_right(backend, env, mps[i], W_phys[i])
        end
    end
    return real.(vec(_dmrg_right(backend, env, mps[1], W_phys[1])))
end

function _dmrg_phase_mpo!(backend, mps, W_opt, W_phys, sweeps, krylov_dim, fixed, ortho_weight,
                          history)
    L = length(mps)
    T = eltype(first(mps))
    batch = size(first(mps), 4)
    # Contract neighboring MPO tensors once per phase:
    # (incoming MPO, two inputs, two outputs, outgoing MPO, batch).
    pairs = [permutedims(_dmrg_contract(backend, W_opt[i], W_opt[i + 1], (4,), (1,)),
                         (1, 3, 5, 2, 4, 6, 7)) for i in 1:(L - 1)]
    left, right = similar(mps), similar(mps)
    edge = _dmrg_upload(backend, ones(T, 1, 1, 1, batch))
    left[1] = right[L] = edge
    for i in L:-1:3
        right[i - 1] = _dmrg_right(backend, right[i], mps[i], W_opt[i])
    end
    weight = real(T)(ortho_weight)
    overlap_edge = isempty(fixed) ? nothing : reshape(edge, 1, 1, batch)
    overlaps = map(fixed) do previous
        left_overlap = Vector{typeof(overlap_edge)}(undef, L)
        right_overlap = Vector{typeof(overlap_edge)}(undef, L)
        left_overlap[1] = right_overlap[L] = overlap_edge
        for i in L:-1:3
            right_overlap[i - 1] = _dmrg_overlap_right(backend, right_overlap[i], mps[i], previous[i])
        end
        (; left=left_overlap, right=right_overlap, previous)
    end
    recording = !isnothing(history)
    sweep_energies = recording ? _dmrg_zeros(backend, real(T), sweeps, batch) : nothing
    sweep_weights = recording ? _dmrg_zeros(backend, real(T), sweeps, batch) : nothing
    discarded = recording ? _dmrg_zeros(backend, real(T), 1, 1, batch) : nothing
    for sweep in 1:sweeps
        recording && fill!(discarded, 0)
        for to_right in (true, false)
            sites = to_right ? (1:(L - 1)) : ((L - 1):-1:1)
            for i in sites
                theta = _dmrg_contract(backend, mps[i], mps[i + 1], (3,), (1,))
                projectors = map(overlaps) do o
                    _dmrg_overlap_vector(backend, o.left[i], o.right[i + 1], o.previous[i], o.previous[i + 1])
                end
                theta = _dmrg_lanczos(backend, left[i], pairs[i], right[i + 1], theta, krylov_dim, projectors, weight)
                mps[i], mps[i + 1] = _dmrg_split(backend, theta, size(mps[i], 3), to_right, discarded)
                if to_right
                    left[i + 1] = _dmrg_left(backend, left[i], mps[i], W_opt[i])
                    for o in overlaps
                        o.left[i + 1] = _dmrg_overlap_left(backend, o.left[i], mps[i], o.previous[i])
                    end
                else
                    right[i] = _dmrg_right(backend, right[i + 1], mps[i + 1], W_opt[i + 1])
                    for o in overlaps
                        o.right[i] = _dmrg_overlap_right(backend, o.right[i + 1], mps[i + 1], o.previous[i + 1])
                    end
                end
            end
        end
        if recording
            sweep_weights[sweep, :] .= vec(discarded)
            if sweep < sweeps
                energy = _dmrg_sweep_energy(backend, mps, W_opt, W_phys, right, edge)
                norm_squared = vec(sum(abs2, mps[1]; dims=(1, 2, 3)))
                sweep_energies[sweep, :] .= energy ./ norm_squared
            end
        end
    end

    # Orthogonality center sits at site 1 after the left-moving sweep;
    # normalize directly without relying on any model-specific MPO channel.
    nrm = sqrt.(sum(abs2, mps[1]; dims=(1, 2, 3)))
    mps[1] ./= nrm
    energy = _dmrg_sweep_energy(backend, mps, W_opt, W_phys, right, edge)
    if recording
        sweep_energies[sweeps, :] .= energy
        history.energies .= Array(sweep_energies)
        history.weights .= Array(sweep_weights)
    end
    return energy
end

function _dmrg_phase!(backend, mps, s_vals, delta, sweeps, krylov_dim, xbias, zpenalty,
                      fixed, ortho_weight, history)
    L = length(mps)
    T = eltype(first(mps))
    W_opt = _dmrg_mpo(backend, T, L, s_vals, delta, xbias, zpenalty)
    W_phys = (iszero(xbias) && iszero(zpenalty)) ? W_opt :
             _dmrg_mpo(backend, T, L, s_vals, delta, 0.0, 0.0)
    return _dmrg_phase_mpo!(backend, mps, W_opt, W_phys, sweeps, krylov_dim, fixed, ortho_weight,
                            history)
end

# Refresh the right canonical form after FP32 -> FP64 conversion.
function _dmrg_recanonicalize!(backend, mps)
    for i in (length(mps) - 1):-1:1
        theta = _dmrg_contract(backend, mps[i], mps[i + 1], (3,), (1,))
        mps[i], mps[i + 1] = _dmrg_split(backend, theta, size(mps[i], 3), false)
    end
    return mps
end

function _dmrg_precision_types(is_complex::Bool, sweeps_fp32::Int, sweeps_fp64::Int)
    low_t = is_complex ? ComplexF32 : Float32
    high_t = is_complex ? ComplexF64 : Float64
    start_type = sweeps_fp32 > 0 ? low_t : high_t
    final_type = sweeps_fp64 > 0 ? high_t : low_t
    return low_t, high_t, start_type, final_type
end

function _validate_dmrg_args(L, chi, krylov_dim, sweeps_fp32, sweeps_fp64, batch_size, nstates, ortho_weight)
    L >= 2 || throw(ArgumentError("L must be at least 2"))
    nstates >= 1 || throw(ArgumentError("invalid state count"))
    if nstates > 1
        weight = Float32(ortho_weight)
        isfinite(weight) && weight > 0 || throw(ArgumentError("expected a finite positive overlap penalty"))
    end
    chi >= 1 || throw(ArgumentError("chi must be positive"))
    krylov_dim >= 2 || throw(ArgumentError("krylov_dim must be at least 2"))
    sweeps_fp32 >= 0 && sweeps_fp64 >= 0 && sweeps_fp32 + sweeps_fp64 > 0 ||
        throw(ArgumentError("expected at least one sweep"))
    isnothing(batch_size) || batch_size >= 1 || throw(ArgumentError("batch_size must be positive"))
    return nothing
end

function _resolve_dmrg_backend(device)
    ext = _cuda_backend(device, :DMRGCUDAExt)
    return isnothing(ext) ? _DMRGCPU() : ext.gpu_backend()
end

function _dmrg_diagnostics(sweeps_fp32, sweeps_fp64, nstates, batch)
    dims = (sweeps_fp32 + sweeps_fp64, nstates, batch)
    return (; sweep_energies=Array{Float64}(undef, dims),
            max_discarded_weights=Array{Float64}(undef, dims),
            sweep_precisions=vcat(fill(Float32, sweeps_fp32), fill(Float64, sweeps_fp64)))
end

function _dmrg_history(diagnostics, sweeps, state, points)
    isnothing(diagnostics) && return nothing
    return (; energies=view(diagnostics.sweep_energies, sweeps, state, points),
            weights=view(diagnostics.max_discarded_weights, sweeps, state, points))
end

"""
    batched_dmrg(mpos::AbstractVector{<:DenseMPO}; chi=nothing, device=:cpu,
                 sweeps_fp32=2, sweeps_fp64=2, krylov_dim=8, seed=42,
                 batch_size=nothing, return_tensors=true, return_diagnostics=false, nstates=1,
                 ortho_weight=20.0, penalty_mpos=nothing, initial_mps=nothing)

Model-agnostic batched two-site finite DMRG over an arbitrary batch of `DenseMPO`
Hamiltonians (real or complex, arbitrary local physical dimensions) on CPU or CUDA GPU.
The default and `device=:auto` use the CPU. Select `device=:gpu` to use CUDA.

If `penalty_mpos` is supplied (same length as `mpos`), sweeps minimize `mpos[k] + penalty_mpos[k]`
while final reported `energies` are always re-evaluated with the physical `mpos[k]`.
For `nstates > 1`, successive excited states are found via rank-one overlap penalties
`ortho_weight * |ψ_k⟩⟨ψ_k|`.

Pass a previous result's `tensors` as `initial_mps` to continue the sweeps. For one
candidate this is a vector of `(left, physical, right, batch)` site tensors. For
`nstates > 1` pass one such vector per candidate. The batch axis must match the
Hamiltonians in order, including when continuing only a subset of the points.
Omitting `chi` uses the largest input bond dimension for a restart, or 32 for a
fresh solve. A larger `chi` expands the MPS without truncating the input state.
The input tensors are copied, right-canonicalized and normalized on the host
before the sweeps. Use `sweeps_fp32=0` to continue directly in FP64.

Set `return_diagnostics=true` to add a `diagnostics` field with:

- `sweep_energies`: normalized physical energies at the end of each complete
  left-to-right and right-to-left sweep, excluding optimization penalties.
- `max_discarded_weights`: maximum relative squared singular-value weight
  discarded at any bond in either direction of each sweep.
- `sweep_precisions`: one `Float32` or `Float64` type per sweep, in execution order.

Both numerical histories are host `Array{Float64,3}`s indexed by
`(sweep, candidate state, batch point)`. They include both precision phases
and are available independently of `return_tensors`.
"""
function batched_dmrg(mpos::AbstractVector{<:DenseMPO}; chi::Union{Nothing,Integer}=nothing,
                      device=:cpu, sweeps_fp32::Integer=2, sweeps_fp64::Integer=2,
                      krylov_dim::Integer=8, seed::Integer=42,
                      batch_size::Union{Nothing,Integer}=nothing,
                      return_tensors::Bool=true, return_diagnostics::Bool=false, nstates::Integer=1,
                      ortho_weight::Real=20.0, initial_mps=nothing,
                      penalty_mpos::Union{Nothing,AbstractVector{<:DenseMPO}}=nothing)
    batch = length(mpos)
    batch >= 1 || throw(ArgumentError("expected at least one DenseMPO"))
    L = length(mpos[1])
    sdims = site_dims(mpos[1])
    for mpo in mpos
        length(mpo) == L || throw(DimensionMismatch("all MPOs in a batch must have the same length"))
        site_dims(mpo) == sdims || throw(DimensionMismatch("all MPOs in a batch must have the same site dimensions"))
    end
    opt_mpos = if isnothing(penalty_mpos)
        mpos
    else
        length(penalty_mpos) == batch ||
            throw(DimensionMismatch("penalty_mpos length $(length(penalty_mpos)) != mpos length $batch"))
        [mpos[k] + penalty_mpos[k] for k in 1:batch]
    end
    starts, chi, complex_start = _dmrg_initial_states(initial_mps, sdims, batch, nstates, chi)
    _validate_dmrg_args(L, chi, krylov_dim, sweeps_fp32, sweeps_fp64,
                        batch_size, nstates, ortho_weight)

    is_complex = complex_start || any(m -> eltype(m) <: Complex, mpos) || any(m -> eltype(m) <: Complex, opt_mpos)
    low_t, high_t, start_type, final_type = _dmrg_precision_types(is_complex, Int(sweeps_fp32), Int(sweeps_fp64))

    chunk_size = isnothing(batch_size) ? max(1, batch) : min(Int(batch_size), max(1, batch))
    bonds = _dmrg_bonds(sdims, Int(chi))
    backend = _resolve_dmrg_backend(device)
    energies = Matrix{Float64}(undef, nstates, batch)
    rng = MersenneTwister(seed)
    tensors = return_tensors ? [_dmrg_allocate_mps(final_type, bonds, sdims, batch) for _ in 1:nstates] : nothing
    overlaps = nstates > 1 ? zeros(Float64, nstates, nstates, batch) : nothing
    diagnostics = return_diagnostics ? _dmrg_diagnostics(sweeps_fp32, sweeps_fp64, nstates, batch) : nothing
    low_sweeps = 1:sweeps_fp32
    high_sweeps = (sweeps_fp32 + 1):(sweeps_fp32 + sweeps_fp64)
    time_fp32 = time_fp64 = 0.0

    for first_index in 1:chunk_size:batch
        indices = first_index:min(first_index + chunk_size - 1, batch)
        phys_chunk = view(mpos, indices)
        opt_chunk = view(opt_mpos, indices)
        same_mpo = isnothing(penalty_mpos)

        W_opt_low = sweeps_fp32 > 0 ? _pack_mpo_batch(backend, low_t, opt_chunk) : nothing
        W_phys_low = sweeps_fp32 > 0 ? (same_mpo ? W_opt_low : _pack_mpo_batch(backend, low_t, phys_chunk)) : nothing
        W_opt_high = sweeps_fp64 > 0 ? _pack_mpo_batch(backend, high_t, opt_chunk) : nothing
        W_phys_high = sweeps_fp64 > 0 ? (same_mpo ? W_opt_high : _pack_mpo_batch(backend, high_t, phys_chunk)) : nothing

        fixed = ()
        for m in 1:nstates
            mps = isnothing(starts) ? _dmrg_initial_mps(backend, rng, start_type, bonds, sdims, length(indices)) :
                  _dmrg_resume_mps(backend, start_type, bonds, sdims, starts[m], indices)
            weight = m == 1 ? 0.0 : Float64(ortho_weight)
            _dmrg_sync(backend)
            energy = nothing
            if sweeps_fp32 > 0
                time_fp32 += @elapsed begin
                    fixed_low = final_type === high_t ? map(state -> [low_t.(A) for A in state], fixed) : fixed
                    energy = _dmrg_phase_mpo!(backend, mps, W_opt_low, W_phys_low,
                                              Int(sweeps_fp32), Int(krylov_dim), fixed_low, weight,
                                              _dmrg_history(diagnostics, low_sweeps, m, indices))
                    _dmrg_sync(backend)
                end
            end
            if sweeps_fp64 > 0
                time_fp64 += @elapsed begin
                    if start_type === low_t
                        mps = _dmrg_recanonicalize!(backend, [high_t.(A) for A in mps])
                    end
                    energy = _dmrg_phase_mpo!(backend, mps, W_opt_high, W_phys_high,
                                              Int(sweeps_fp64), Int(krylov_dim), fixed, weight,
                                              _dmrg_history(diagnostics, high_sweeps, m, indices))
                    _dmrg_sync(backend)
                end
            end
            energies[m, indices] .= Float64.(Array(energy))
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
                overlaps[m, m, indices] .= 1.0
                if m < nstates
                    m == 1 ? (fixed = [mps]) : push!(fixed, mps)
                end
            end
        end
    end

    return _dmrg_batch_result(energies, tensors, time_fp32, time_fp64, overlaps, diagnostics)
end

function _dmrg_batch_result(energies, tensors, time_fp32, time_fp64, overlaps, diagnostics)
    result = if isnothing(overlaps)
        (; energies=vec(energies), tensors=isnothing(tensors) ? nothing : only(tensors), time_fp32, time_fp64)
    else
        (; energies, tensors, time_fp32, time_fp64, overlaps)
    end
    return isnothing(diagnostics) ? result : (; result..., diagnostics)
end

"""
    solve_dmrg(mpo::DenseMPO; chi=nothing, device=:cpu, sweeps_fp32=2, sweeps_fp64=2,
               krylov_dim=8, seed=42, return_tensors=true, return_diagnostics=false, nstates=1,
               ortho_weight=20.0, penalty_mpo=nothing, initial_mps=nothing)

Single-Hamiltonian convenience wrapper around `batched_dmrg` (does not collide with
`ITensorMPS.dmrg` when both packages are loaded).
Device selection follows [`batched_dmrg`](@ref) with a batch of one Hamiltonian.
For `nstates == 1`, returns `(; energy, tensors, time_fp32, time_fp64)` where `tensors[i]`
has shape `(left, phys, right)`. For `nstates > 1`, returns `(; energies, tensors, overlaps, time_fp32, time_fp64)`.
Pass `tensors` back as `initial_mps` in either case to continue the sweeps.
With `return_diagnostics=true`, the histories retain a batch dimension of length one.
"""
function solve_dmrg(mpo::DenseMPO; penalty_mpo::Union{Nothing,DenseMPO}=nothing,
                    nstates::Integer=1, return_tensors::Bool=true, initial_mps=nothing, kwargs...)
    pm = isnothing(penalty_mpo) ? nothing : [penalty_mpo]
    start = if isnothing(initial_mps)
        nothing
    elseif nstates == 1
        _dmrg_add_batch_axis(initial_mps)
    else
        initial_mps isa AbstractVector || throw(ArgumentError("initial_mps must be a vector of candidate states"))
        map(_dmrg_add_batch_axis, initial_mps)
    end
    res = batched_dmrg([mpo]; penalty_mpos=pm, nstates=nstates,
                       return_tensors=return_tensors, initial_mps=start, kwargs...)
    result = if nstates == 1
        ts = isnothing(res.tensors) ? nothing : [copy(view(A, :, :, :, 1)) for A in res.tensors]
        (; energy=res.energies[1], tensors=ts, time_fp32=res.time_fp32, time_fp64=res.time_fp64)
    else
        ts = isnothing(res.tensors) ? nothing :
             [[copy(view(A, :, :, :, 1)) for A in st] for st in res.tensors]
        (; energies=vec(res.energies), tensors=ts, overlaps=copy(view(res.overlaps, :, :, 1)),
         time_fp32=res.time_fp32, time_fp64=res.time_fp64)
    end
    return hasproperty(res, :diagnostics) ? (; result..., res.diagnostics) : result
end

"""Single-MPO convenience overload of `batched_dmrg` (delegates to `solve_dmrg`)."""
batched_dmrg(mpo::DenseMPO; kwargs...) = solve_dmrg(mpo; kwargs...)

"""
    batched_dmrg(L, s_vals; delta=-2.0, chi=nothing, device=:cpu, sweeps_fp32=2,
                 sweeps_fp64=2, krylov_dim=8, seed=42, batch_size=nothing,
                 return_tensors=true, return_diagnostics=false, xbias=0.0, zpenalty=0.0, initial=:random,
                 nstates=1, ortho_weight=20.0, initial_mps=nothing)

Convenience overload of `batched_dmrg` for the open-boundary alternating SSH-XXZ chain
`exp(-delta)*(XX + YY) + exp(delta)*ZZ` with odd bond weight `1 - s` and even weight `s`.
Device selection, optional diagnostics and `initial_mps` follow the `DenseMPO`
overload. When `initial_mps` is supplied it takes precedence over `initial`.
"""
function batched_dmrg(L::Integer, s_vals; delta::Real=-2.0, chi::Union{Nothing,Integer}=nothing,
                      device=:cpu, sweeps_fp32::Integer=2, sweeps_fp64::Integer=2,
                      krylov_dim::Integer=8, seed::Integer=42, batch_size::Union{Nothing,Integer}=nothing,
                      return_tensors::Bool=true, return_diagnostics::Bool=false,
                      xbias::Real=0.0, zpenalty::Real=0.0, initial::Symbol=:random,
                      nstates::Integer=1, ortho_weight::Real=20.0, initial_mps=nothing)
    (L >= 8 * sizeof(Int) - 1 || nstates <= 1 << L) || throw(ArgumentError("invalid state count"))
    params = collect(Float64, s_vals)
    batch = length(params)
    sdims = fill(2, max(0, Int(L)))
    starts, chi, complex_start = _dmrg_initial_states(initial_mps, sdims, batch, nstates, chi)
    _validate_dmrg_args(L, chi, krylov_dim, sweeps_fp32, sweeps_fp64,
                        batch_size, nstates, ortho_weight)
    zpenalty >= 0 || throw(ArgumentError("zpenalty must be nonnegative"))
    initial in (:random, :dimers) || throw(ArgumentError("initial must be :random or :dimers"))
    delta64 = Float64(delta)
    chunk_size = isnothing(batch_size) ? max(1, batch) : min(Int(batch_size), max(1, batch))
    energies = Matrix{Float64}(undef, nstates, batch)
    rng = MersenneTwister(seed)
    low_t, high_t, start_type, final_type = _dmrg_precision_types(complex_start, Int(sweeps_fp32), Int(sweeps_fp64))
    bonds = _dmrg_bonds(sdims, Int(chi))
    backend = _resolve_dmrg_backend(device)
    tensors = return_tensors ? [_dmrg_allocate_mps(final_type, bonds, batch) for _ in 1:nstates] : nothing
    overlaps = nstates > 1 ? zeros(Float64, nstates, nstates, batch) : nothing
    diagnostics = return_diagnostics ? _dmrg_diagnostics(sweeps_fp32, sweeps_fp64, nstates, batch) : nothing
    low_sweeps = 1:sweeps_fp32
    high_sweeps = (sweeps_fp32 + 1):(sweeps_fp32 + sweeps_fp64)
    time_fp32 = time_fp64 = 0.0
    for first_index in 1:chunk_size:batch
        indices = first_index:min(first_index + chunk_size - 1, batch)
        chunk = view(params, indices)
        fixed = ()
        for m in 1:nstates
            mps = if !isnothing(starts)
                _dmrg_resume_mps(backend, start_type, bonds, sdims, starts[m], indices)
            elseif m == 1 && initial === :dimers
                _dmrg_dimers(backend, start_type, bonds, chunk)
            else
                _dmrg_initial_mps(backend, rng, start_type, bonds, length(chunk))
            end
            weight = m == 1 ? 0.0 : Float64(ortho_weight)
            _dmrg_sync(backend)
            energy = nothing
            if sweeps_fp32 > 0
                time_fp32 += @elapsed begin
                    fixed32 = final_type === high_t ? map(state -> [low_t.(A) for A in state], fixed) : fixed
                    energy = _dmrg_phase!(backend, mps, chunk, delta64, Int(sweeps_fp32), Int(krylov_dim),
                                          xbias, zpenalty, fixed32, weight,
                                          _dmrg_history(diagnostics, low_sweeps, m, indices))
                    _dmrg_sync(backend)
                end
            end
            if sweeps_fp64 > 0
                time_fp64 += @elapsed begin
                    if start_type === low_t
                        mps = _dmrg_recanonicalize!(backend, [high_t.(A) for A in mps])
                    end
                    energy = _dmrg_phase!(backend, mps, chunk, delta64, Int(sweeps_fp64), Int(krylov_dim),
                                          xbias, zpenalty, fixed, weight,
                                          _dmrg_history(diagnostics, high_sweeps, m, indices))
                    _dmrg_sync(backend)
                end
            end
            energies[m, indices] .= Float64.(Array(energy))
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
                overlaps[m, m, indices] .= 1.0
                if m < nstates
                    m == 1 ? (fixed = [mps]) : push!(fixed, mps)
                end
            end
        end
    end
    return _dmrg_batch_result(energies, tensors, time_fp32, time_fp64, overlaps, diagnostics)
end
