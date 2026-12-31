module EDCUDAExt
using CUDA
import QuantumToolboxAddons: SpinSector, SectorMap, SymmetryMap, _row_action, _symmetry_csr_row
is_functional() = CUDA.functional()

upload(s::SpinSector) = s.states isa CuVector ? s :
    SpinSector(s.L, s.down, CuArray(s.states), CuArray(s.lowhalf), CuArray(s.highhalf))

function _hv!(out, v, states, lo, hi, L, odd, even, xy, zz)
    i = Int(blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(v)
        @inbounds out[i] = _row_action(i, v, states, lo, hi, L, odd, even, xy, zz)
    end
    return
end

function (a::SectorMap)(v::CuVector)
    s = a.sector
    s.states isa CuVector || throw(ArgumentError("use a GPU sector_map for CuVector"))
    length(v) == length(s) || throw(DimensionMismatch("sector dimension"))
    out = similar(v, promote_type(eltype(v), typeof(a.xy)))
    @cuda threads=256 blocks=cld(length(v), 256) _hv!(out, v, s.states, s.lowhalf, s.highhalf, s.L, a.odd, a.even, a.xy, a.zz)
    return out
end

# Preserve the host-vector interface for a map explicitly placed on the GPU.
(a::SectorMap{<:SpinSector{<:CuVector}})(v::Vector) = Array(a(CuVector(v)))

upload(a::SymmetryMap) = a.rowptr isa CuVector ? a :
    SymmetryMap(CuArray(a.rowptr), CuArray(a.colval), CuArray(a.nzval))

function _symmetry_csr_hv!(out, v, rowptr, colval, nzval, n)
    i = Int(blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds out[i] = _symmetry_csr_row(i, v, rowptr, colval, nzval)
    end
    return
end

function (a::SymmetryMap)(v::CuVector)
    a.rowptr isa CuVector || throw(ArgumentError("use a GPU sector_map/project_operator for CuVector"))
    n = length(a.rowptr) - 1
    length(v) == n || throw(DimensionMismatch("sector dimension"))
    out = similar(v, promote_type(eltype(v), eltype(a.nzval)))
    isempty(v) && return out
    @cuda threads=256 blocks=cld(n, 256) _symmetry_csr_hv!(out, v, a.rowptr, a.colval, a.nzval, n)
    return out
end

(a::SymmetryMap{<:CuVector})(v::Vector) = Array(a(CuVector(v)))

function _syev_batched_chunk!(dH::CuArray{T,3}, k_nev::Int, vectors::Bool) where {T}
    if vectors
        dW, dV = CUDA.cuSOLVER.syevBatched!('V', 'L', dH; check=true)
        vals = Array(view(dW, 1:k_nev, :))
        vecs = Array(view(dV, :, 1:k_nev, :))
        return vals, vecs
    else
        dW = CUDA.cuSOLVER.syevBatched!('N', 'L', dH; check=true)
        return Array(view(dW, 1:k_nev, :)), nothing
    end
end

function batched_eigen_gpu(H_batch::AbstractArray{<:Number,3}, ::Type{T},
                           chunk::Int, k_nev::Int, vectors::Bool) where {T}
    N = size(H_batch, 1)
    B = size(H_batch, 3)
    R = real(T)
    vals = Matrix{R}(undef, k_nev, B)
    vecs = vectors ? Array{T,3}(undef, N, k_nev, B) : nothing
    for first_idx in 1:chunk:B
        idx = first_idx:min(first_idx + chunk - 1, B)
        sub = view(H_batch, :, :, idx)
        dH = if sub isa CuArray{T,3}
            copy(sub)
        elseif sub isa CuArray
            converted = CuArray{T,3}(undef, size(sub))
            converted .= sub
            converted
        else
            CuArray{T,3}(sub)
        end
        w, v = _syev_batched_chunk!(dH, k_nev, vectors)
        vals[:, idx] .= w
        if vectors
            vecs[:, :, idx] .= v
        end
    end
    return (; values=vals, vectors=vecs)
end

function batched_ed_gpu(O_mat::Matrix{T}, C_mat::Matrix{T}, N::Int,
                        chunk::Int, k_nev::Int, vectors::Bool) where {T}
    B = size(C_mat, 2)
    R = real(T)
    dO = CuMatrix{T}(O_mat)
    vals = Matrix{R}(undef, k_nev, B)
    vecs = vectors ? Array{T,3}(undef, N, k_nev, B) : nothing
    for first_idx in 1:chunk:B
        idx = first_idx:min(first_idx + chunk - 1, B)
        dC = CuMatrix{T}(view(C_mat, :, idx))
        dH = reshape(dO * dC, N, N, length(idx))
        w, v = _syev_batched_chunk!(dH, k_nev, vectors)
        vals[:, idx] .= w
        if vectors
            vecs[:, :, idx] .= v
        end
    end
    return (; values=vals, vectors=vecs)
end

end
