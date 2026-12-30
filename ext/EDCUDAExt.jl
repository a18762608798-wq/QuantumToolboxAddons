module EDCUDAExt
using CUDA
import QuantumToolboxAddons: SpinSector, SectorMap, SymmetryMap, _row_action, _symmetry_csr_row
upload(s::SpinSector) = SpinSector(s.L, s.down, CuArray(s.states), CuArray(s.lowhalf), CuArray(s.highhalf))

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

upload(a::SymmetryMap) = SymmetryMap(CuArray(a.rowptr), CuArray(a.colval), CuArray(a.nzval))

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

end
