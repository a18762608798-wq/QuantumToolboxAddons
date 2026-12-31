# QuantumToolboxAddons.jl

面向量子多体与变分求解的 Julia 扩展包，与 [`QuKit.jl`](../QuKit.jl)、`QuantumToolbox.jl` 和 `ITensors.jl` / `ITensorMPS.jl` 通过弱依赖 Package Extensions (`ext/`) 按需互通，核心包保持极轻依赖（仅 `KrylovKit`、`LinearAlgebra`、`Random`）。

## 核心功能

| 模块 | 导出接口 | 说明 |
| --- | --- | --- |
| 批量混合精度 DMRG | `batched_dmrg`, `solve_dmrg`, `DenseMPO`, `pauli_mpo`, `add_mpo`, `scale_mpo`, `dense_matrix`, `mpo_expectation` | 模型无关的批量双站点基态与激发态 DMRG，原生支持任意实/复 `DenseMPO`、任意局部物理维数 $d$、`pauli_mpo` 无损压缩构造及 `QuKitCore.PauliSum` 直接求解；支持 `FP32`/`ComplexF32` 预热 + `FP64`/`ComplexF64` 精修、外部惩罚 MPO 与正交激发态；GPU 路径使用 cuBLAS strided batched GEMM 与 cuSOLVER `syevBatched!` |
| 精确对角化（ED） | `XXZChain`, `spin_sector`, `symmetry_sector`, `DiscreteSymmetry`, `spin_flip`, `spatial_reflection`, `translation`, `site_permutation`, `discrete_symmetry`, `project_operator`, `expand_state`, `project_state`, `sector_map`, `low_energy`, `batched_eigen`, `batched_ed` | 通用大矩阵 CSR 精确对角化（全 $2^L$ 空间、固定磁化 `SpinSector`、任意阿贝尔离散对称群 `SymmetrySector`），以及针对海量小/中矩阵参数扫描的批量稠密对角化 `batched_eigen` / `batched_ed`（GPU 端 GEMM 组装 + `cuSOLVER.syevBatched!`），实/复算符、CPU/CUDA GPU 全支持 |
| 约化密度矩阵 | `reduced_density_matrix` | 从全态矢量或固定磁化扇区直接对其余格点求偏迹 |
| 解析基准 | `ising_ground_energy` | 开边界横场 Ising 链精确基态能量（Jordan-Wigner / 双对角奇异值分解） |
| 生态互转（弱依赖） | `pauli_sum`, `quantum_object`, `to_mpo`, `to_mps` | 在 `XXZChain` / `QuKitCore.PauliSum`、`QuantumToolbox.QuantumObject`、`ITensorMPS.MPO` / `MPS` 间无损互转 |

## 弱依赖扩展（`ext/`）

加载对应包后自动激活，不加载零安装与编译负担：

| 扩展 | 触发依赖 | 功能 |
| --- | --- | --- |
| `DMRGCUDAExt` | `CUDA` | `batched_dmrg(...; device=:gpu)` 批量 GPU 双站点 DMRG |
| `EDCUDAExt` | `CUDA` | `sector_map` / `low_energy` GPU 无矩阵与 CSR $Hv$；`batched_eigen` / `batched_ed(...; device=:gpu)` 批量 GPU 稠密特征分解（`cuSOLVER.syevBatched!`） |
| `QuKitExt` | `QuKitCore` | `pauli_sum(::XXZChain)`；`to_mpo(::PauliSum)` 原生 `DenseMPO`；任意 `PauliSum` 的 `batched_dmrg`/`solve_dmrg` 与全空间/`SpinSector`/`SymmetrySector` `sector_map`/`low_energy`（CPU + GPU） |
| `QuantumToolboxExt` | `QuKitCore`, `QuantumToolbox` | `quantum_object(::PauliSum)` ↔ `pauli_sum(::QuantumObject)` |
| `ITensorsExt` | `ITensors`, `ITensorMPS` | `to_mps(tensors, sites)` |
| `PauliMPOExt` | `QuKitCore`, `ITensors`, `ITensorMPS` | `to_mpo(::PauliSum, sites)` ↔ `pauli_sum(::MPO)` |

## 快速开始

```julia
using QuantumToolboxAddons

# 1. 无矩阵精确对角化
h = XXZChain(12, 0.37; delta=-2.0)
ed = low_energy(h; nev=2)

# 通用阿贝尔离散对称性投影（可自由组合自旋翻转、反射、周期平移/动量或自定义置换）
sec = symmetry_sector(h.L; z2=1, refl=1)
projected = low_energy(h, sec; nev=2)
rho = reduced_density_matrix(expand_state(projected.vectors[1], sec), sec.spin, [1, 2])

# 也支持任意磁化扇区、复特征标（动量 k）及任意自定义哈密顿量投影：
# pbc_sec = symmetry_sector(spin_sector(8, 4), [translation(8; momentum=1), spin_flip(8; parity=-1)])
# op = project_operator(H_or_row_fn, pbc_sec; device=:gpu)
# res = low_energy(op, pbc_sec; nev=2)

# 2. 模型无关的通用 MPO / PauliSum DMRG 与 ED（支持实数、复数与任意局部维数）
mpos = [pauli_mpo(8, [("ZZIIIIII", -1.0), ("IZZIIIII", -1.0), ("XIIIIIII", -h)]) for h in (0.4, 1.0)]
res_gen = batched_dmrg(mpos; chi=32, device=:cpu, sweeps_fp32=2, sweeps_fp64=4)

# 加载 QuKitCore 后可直接传任意 PauliSum（自动识别实/复类型，CPU/GPU 通用）：
# using QuKitCore
# res_ps = batched_dmrg([H1, H2]; chi=32, device=:gpu, nstates=2, ortho_weight=20.0)
# ed_ps  = low_energy(H1; nev=2, device=:gpu)                       # 全空间（含非 U(1) 模型）
# ed_sec = low_energy(H1; down=4, symmetries=[spin_flip(8)], nev=2) # 任意对称扇区

# 3. 预设模型便捷入口（交替键 XXZ 链）
dmrg = batched_dmrg(12, [0.2, 0.5, 0.8]; chi=32, nstates=2, ortho_weight=20.0,
                    sweeps_fp32=2, sweeps_fp64=4, krylov_dim=24)
gaps = dmrg.energies[2, :] - dmrg.energies[1, :]

# 4. 启用 GPU（在 gpu/ 环境下加载 CUDA）
# using CUDA
# dmrg_gpu = batched_dmrg(32, range(0.01, 0.99; length=99);
#                         chi=96, device=:gpu, sweeps_fp32=4, sweeps_fp64=4,
#                         krylov_dim=10, batch_size=33, initial=:dimers,
#                         xbias=2.0, zpenalty=0.7)
```

格点 1 对应最高位。参考项目 `variational_qc` 的 Exp03 定义
$P=Z_{\rm tot}^2-\bar X-R$，其 $P=-2$ 扇区对应 `z2=1, refl=1`。
在 CUDA 环境中为 `low_energy(h, sec; device=:gpu)` 或 `sector_map(h, sec; device=:gpu)`
加载 `CUDA`。调用 `reduced_density_matrix(psi, keep_sites)` 可直接处理全态矢量，
输出按 `keep_sites` 的顺序排列，第一个保留格点为最高位。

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

在 RTX PRO 4000 Blackwell 上，双精度 `z2=refl=1` 扇区取 `s=0.53`、`delta=-2`。
下表为预热后三次测量的最短时间。每次 $Hv$ 测量取连续 100 次乘法的平均，
求解时间含构造算符、GPU 上传和求两个本征对。CPU 使用 4 个 Julia 线程。

| $L$ | 投影维数 | CPU / CUDA $Hv$ (µs) | CPU / CUDA 求解 (ms) |
| ---: | ---: | ---: | ---: |
| 16 | 3,299 | 25.1 / 5.7 | 9.9 / 118.7 |
| 18 | 12,283 | 251.7 / 8.6 | 90.1 / 151.5 |
| 20 | 46,508 | 385.2 / 185.7 | 200.3 / 175.1 |

三组 CPU 与 CUDA 的最大低能本征值差为 $2.6\times10^{-13}$。
同一 GPU 上，$L=24$、`chi=32` 的双态 DMRG 三点基准耗时 4.73 s，最大态间重叠
为 $6.11\times10^{-9}$。

详细说明见 [批量双站点 DMRG 文档](docs/dmrg.md) 与 [生态互转文档](docs/interop.md)。
