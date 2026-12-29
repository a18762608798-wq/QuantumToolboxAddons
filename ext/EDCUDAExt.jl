module EDCUDAExt
using CUDA
import QuantumToolboxAddons: SpinSector, SectorMap, _row_action
upload(s) = SpinSector(s.L,s.down,CuArray(s.states),CuArray(s.lowhalf),CuArray(s.highhalf))
function _hv!(out,v,states,lo,hi,L,odd,even,xy,zz)
    i = Int(blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(v)
        @inbounds out[i] = _row_action(i,v,states,lo,hi,L,odd,even,xy,zz)
    end
    return
end
function (a::SectorMap)(v::CuVector)
    s = a.sector
    s.states isa CuVector || throw(ArgumentError("use a GPU sector_map for CuVector"))
    length(v)==length(s) || throw(DimensionMismatch("sector dimension"))
    out = similar(v,promote_type(eltype(v),typeof(a.xy)))
    @cuda threads=256 blocks=cld(length(v),256) _hv!(out,v,s.states,s.lowhalf,s.highhalf,s.L,a.odd,a.even,a.xy,a.zz)
    out
end
end
