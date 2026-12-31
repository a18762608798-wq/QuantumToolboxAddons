module DMRGCUDAExt

using CUDA
using LinearAlgebra
import QuantumToolboxAddons: _dmrg_gpu_backend, _dmrg_upload, _dmrg_sync,
                             _dmrg_zeros, _dmrg_gemm, _dmrg_eigh

struct _DMRGGPU end

function _dmrg_gpu_backend()
    CUDA.functional() || error("CUDA is loaded but no functional CUDA device is available")
    return _DMRGGPU()
end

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
