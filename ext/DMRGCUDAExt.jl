module DMRGCUDAExt

using CUDA
using LinearAlgebra
import QuantumToolboxAddons: _dmrg_upload, _dmrg_sync,
                             _dmrg_zeros, _dmrg_gemm, _dmrg_eigh

struct _DMRGGPU end

is_functional() = CUDA.functional()
gpu_backend() = _DMRGGPU()

_dmrg_upload(::_DMRGGPU, x) = CuArray(x)
_dmrg_sync(::_DMRGGPU) = CUDA.synchronize()
_dmrg_zeros(::_DMRGGPU, T, dims...) = CUDA.zeros(T, dims...)
_dmrg_gemm(::_DMRGGPU, ta, tb, A, B) =
    CUDA.cuBLAS.gemm_strided_batched(ta, tb, A, B; compute_type=real(eltype(A)))

function _dmrg_eigh(::_DMRGGPU, A)
    _, vectors = CUDA.cuSOLVER.syevBatched!('V', 'L', A; check=true)
    return vectors
end

end
