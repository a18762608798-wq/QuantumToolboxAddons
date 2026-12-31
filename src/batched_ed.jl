# Model-agnostic batched dense eigensolver (`batched_eigen` & `batched_ed`)
# for high-throughput parameter sweeps of small/medium Hermitian matrices
# (CPU multi-threaded LAPACK + CUDA GPU `cuSOLVER.syevBatched!`).

function _batched_ed_eltype(::Type{T}, ::Type{P}) where {T<:Number,P<:AbstractFloat}
    P in (Float32, Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    return T <: Complex ? Complex{P} : P
end

function _batched_ed_gpu_chunk(N::Int, B::Int, ::Type{T}, batch_size) where {T}
    isnothing(batch_size) || return Int(min(batch_size, B))
    # Target ~128 MiB per GPU chunk so multiple work buffers fit comfortably in VRAM.
    bytes_per_mat = max(1, N * N * sizeof(T))
    return clamp(floor(Int, (128 * 1024 * 1024) / bytes_per_mat), 1, B)
end

function _batched_eigen_cpu(H_batch::Array{T,3}, k_nev::Int, vectors::Bool) where {T<:Number}
    N = size(H_batch, 1)
    B = size(H_batch, 3)
    R = real(T)
    vals = Matrix{R}(undef, k_nev, B)
    vecs = vectors ? Array{T,3}(undef, N, k_nev, B) : nothing
    isreal_t = T <: Real
    Threads.@threads :static for b in 1:B
        buf = copy(@view H_batch[:, :, b])
        A = isreal_t ? Symmetric(buf, :L) : Hermitian(buf, :L)
        if vectors
            F = eigen!(A)
            @inbounds vals[:, b] .= @view F.values[1:k_nev]
            @inbounds vecs[:, :, b] .= @view F.vectors[:, 1:k_nev]
        else
            w = eigvals!(A)
            @inbounds vals[:, b] .= @view w[1:k_nev]
        end
    end
    return (; values=vals, vectors=vecs)
end

"""
    batched_eigen(H_batch::AbstractArray{<:Number,3};
                  device=:cpu, precision=Float32, batch_size=nothing, vectors=true, nev=nothing)

Compute eigenvalues (and optionally eigenvectors) of a batch of `B` Hermitian /
real-symmetric `N × N` matrices stored as an `(N, N, B)` array, on CPU (threaded
LAPACK) or CUDA GPU (`cuSOLVER.syevBatched!` with automatic VRAM chunking).
The default and `device=:auto` use the CPU. Select `device=:gpu` to use CUDA.

The input is converted to the requested `precision` (`Float32` or `Float64`).
Complex input uses the corresponding complex type.

Only the lower triangle of each matrix is read. Set `nev` (`1 <= nev <= N`) to
return only the `nev` lowest eigenpairs per batch item, reducing host memory and
GPU→CPU transfer overhead. Set `vectors=false` to compute eigenvalues only.

Returns `(; values, vectors)` where `values` has shape `(nev, B)` (ascending) and
`vectors` has shape `(N, nev, B)` (or `nothing` when `vectors=false`).
"""
function batched_eigen(
    H_batch::AbstractArray{<:Number,3};
    device=:cpu,
    precision::Type{<:AbstractFloat}=Float32,
    batch_size::Union{Nothing,Integer}=nothing,
    vectors::Bool=true,
    nev::Union{Nothing,Integer}=nothing,
)
    N, N2, B = size(H_batch)
    N == N2 && N >= 1 || throw(DimensionMismatch("expected square matrices (N, N, B), got $(size(H_batch))"))
    B >= 1 || throw(ArgumentError("batch size must be >= 1, got $B"))
    k_nev = isnothing(nev) ? N : Int(nev)
    1 <= k_nev <= N || throw(ArgumentError("nev must satisfy 1 <= nev <= $N, got $k_nev"))
    isnothing(batch_size) || batch_size >= 1 || throw(ArgumentError("batch_size must be positive"))

    T = _batched_ed_eltype(eltype(H_batch), precision)
    ext = _ed_backend(device)
    if isnothing(ext)
        host = H_batch isa Array ? H_batch : Array(H_batch)
        host = convert(Array{T,3}, host)
        return _batched_eigen_cpu(host, k_nev, vectors)
    end
    chunk = _batched_ed_gpu_chunk(N, B, T, batch_size)
    return ext.batched_eigen_gpu(H_batch, T, chunk, k_nev, vectors)
end

"""
    batched_ed(basis_ops::AbstractVector{<:AbstractMatrix}, coeffs::AbstractMatrix{<:Number};
               device=:cpu, precision=Float32, batch_size=nothing, vectors=true, nev=nothing)

Model-agnostic high-throughput batched exact diagonalization for any parametric
family of Hermitian Hamiltonians expressed as a linear combination of `M` fixed
basis matrices:

```math
H^{(b)} = \\sum_{m=1}^{M} c_{m,b}\\, H_m, \\qquad b = 1, \\dots, B.
```

`basis_ops` is a vector of `M` square `N × N` matrices; `coeffs` has shape `(M, B)`.
Device and precision selection follow [`batched_eigen`](@ref). On CUDA, the `M` basis matrices
are uploaded once and each chunk of
Hamiltonians is assembled directly on the GPU via a single GEMM and diagonalized
with `cuSOLVER.syevBatched!`, transferring only the lowest `nev` eigenpairs back
to the host.

Returns `(; values, vectors)` with `values` of shape `(nev, B)` and `vectors`
of shape `(N, nev, B)` (or `nothing` when `vectors=false`).
"""
function batched_ed(
    basis_ops::AbstractVector{<:AbstractMatrix},
    coeffs::AbstractMatrix{<:Number};
    device=:cpu,
    precision::Type{<:AbstractFloat}=Float32,
    batch_size::Union{Nothing,Integer}=nothing,
    vectors::Bool=true,
    nev::Union{Nothing,Integer}=nothing,
)
    M = length(basis_ops)
    M >= 1 || throw(ArgumentError("expected at least one basis operator"))
    size(coeffs, 1) == M ||
        throw(DimensionMismatch("coeffs rows $(size(coeffs, 1)) != number of basis operators $M"))
    B = size(coeffs, 2)
    B >= 1 || throw(ArgumentError("expected at least one parameter point (size(coeffs, 2) >= 1)"))
    N, N2 = size(basis_ops[1])
    N == N2 && N >= 1 || throw(DimensionMismatch("basis operators must be square, got $(size(basis_ops[1]))"))
    for (m, op) in enumerate(basis_ops)
        size(op) == (N, N) ||
            throw(DimensionMismatch("basis operator $m size $(size(op)) != ($N, $N)"))
    end
    k_nev = isnothing(nev) ? N : Int(nev)
    1 <= k_nev <= N || throw(ArgumentError("nev must satisfy 1 <= nev <= $N, got $k_nev"))
    isnothing(batch_size) || batch_size >= 1 || throw(ArgumentError("batch_size must be positive"))

    raw_T = promote_type(mapreduce(eltype, promote_type, basis_ops), eltype(coeffs))
    T = _batched_ed_eltype(raw_T, precision)
    ext = _ed_backend(device)
    O_mat = Matrix{T}(undef, N * N, M)
    for m in 1:M
        O_mat[:, m] .= vec(Matrix{T}(basis_ops[m]))
    end
    C_mat = Matrix{T}(coeffs)

    if isnothing(ext)
        chunk = isnothing(batch_size) ? min(B, max(1, floor(Int, (256 * 1024 * 1024) / max(1, N * N * sizeof(T))))) : Int(min(batch_size, B))
        R = real(T)
        vals = Matrix{R}(undef, k_nev, B)
        vecs = vectors ? Array{T,3}(undef, N, k_nev, B) : nothing
        for first_idx in 1:chunk:B
            idx = first_idx:min(first_idx + chunk - 1, B)
            H_chunk = reshape(O_mat * (@view C_mat[:, idx]), N, N, length(idx))
            res = _batched_eigen_cpu(H_chunk, k_nev, vectors)
            vals[:, idx] .= res.values
            if vectors
                vecs[:, :, idx] .= res.vectors
            end
        end
        return (; values=vals, vectors=vecs)
    end

    chunk = _batched_ed_gpu_chunk(N, B, T, batch_size)
    return ext.batched_ed_gpu(O_mat, C_mat, N, chunk, k_nev, vectors)
end
