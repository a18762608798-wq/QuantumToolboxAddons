# QuantumToolboxAddons.jl

面向量子多体与变分求解的 Julia 扩展包，与 [`QuKit.jl`](../QuKit.jl)、`QuantumToolbox.jl` 和 `ITensors.jl` / `ITensorMPS.jl` 通过弱依赖 Package Extensions (`ext/`) 按需互通，核心包保持极轻依赖（仅 `KrylovKit`、`LinearAlgebra`、`Random`）。

## 核心功能

| 模块 | 导出接口 | 说明 |
| --- | --- | --- |
| 批量混合精度 DMRG | `batched_dmrg` | 跨参数批量双站点 DMRG，支持 `FP32` 预热 + `FP64` 精修、强键单重态初始化（`initial=:dimers`）及对称性偏置/惩罚（`xbias`、`zpenalty`）；GPU 路径使用 cuBLAS strided batched GEMM 与 cuSOLVER `syevBatched!` |
| 无矩阵精确对角化（ED） | `XXZChain`, `spin_sector`, `sector_map`, `low_energy` | 固定自旋守恒扇区的 Lin-table 无矩阵 $Hv$ 算符，支持 CPU 多线程与 CUDA 核函数 + KrylovKit 低能本征求解 |
| 解析基准 | `ising_ground_energy` | 开边界横场 Ising 链精确基态能量（Jordan-Wigner / 双对角奇异值分解） |
| 生态互转（弱依赖） | `pauli_sum`, `quantum_object`, `to_mpo`, `to_mps` | 在 `XXZChain` / `QuKitCore.PauliSum`、`QuantumToolbox.QuantumObject`、`ITensorMPS.MPO` / `MPS` 间无损互转 |

## 弱依赖扩展（`ext/`）

加载对应包后自动激活，不加载零安装与编译负担：

| 扩展 | 触发依赖 | 功能 |
| --- | --- | --- |
| `DMRGCUDAExt` | `CUDA` | `batched_dmrg(...; device=:gpu)` 批量 GPU 双站点 DMRG |
| `EDCUDAExt` | `CUDA` | `sector_map` / `low_energy(...; device=:gpu)` GPU 无矩阵 $Hv$ |
| `QuKitExt` | `QuKitCore` | `pauli_sum(::XXZChain)` |
| `QuantumToolboxExt` | `QuKitCore`, `QuantumToolbox` | `quantum_object(::PauliSum)` ↔ `pauli_sum(::QuantumObject)` |
| `ITensorsExt` | `ITensors`, `ITensorMPS` | `to_mps(tensors, sites)` |
| `PauliMPOExt` | `QuKitCore`, `ITensors`, `ITensorMPS` | `to_mpo(::PauliSum, sites)` ↔ `pauli_sum(::MPO)` |

## 快速开始

```julia
using QuantumToolboxAddons

# 1. 无矩阵精确对角化
h = XXZChain(12, 0.37; delta=-2.0)
ed = low_energy(h; nev=2)

# 2. 跨参数批量混合精度 DMRG（CPU）
dmrg = batched_dmrg(12, [0.2, 0.5, 0.8]; chi=32, sweeps_fp32=2, sweeps_fp64=2)

# 3. 启用 GPU（在 gpu/ 环境下加载 CUDA）
# using CUDA
# dmrg_gpu = batched_dmrg(32, range(0.01, 0.99; length=99);
#                         chi=96, device=:gpu, sweeps_fp32=4, sweeps_fp64=4,
#                         krylov_dim=10, batch_size=33, initial=:dimers,
#                         xbias=2.0, zpenalty=0.7)
```

## 测试与验证

```bash
export OPENBLAS_NUM_THREADS=1

# 核心 CPU 单元测试（DMRG + Matrix-Free ED + 解析基准）
julia --project=. -t 4 -e 'using Pkg; Pkg.test(; allow_reresolve=false)'

# CUDA 扩展测试（DMRG + Matrix-Free ED GPU）
julia --project=gpu -t 4 gpu/runtests.jl

# 跨生态互转测试（QuKitCore / QuantumToolbox / ITensorMPS）
julia --project=interop -t 4 interop/runtests.jl

# L=32 交替键 XXZ 99 点 GPU 基准
julia --project=gpu -t 4 benchmark/dmrg.jl gpu 32 96 99 4 4 10 33
```

详细说明见 [批量双站点 DMRG 文档](docs/dmrg.md) 与 [生态互转文档](docs/interop.md)。
