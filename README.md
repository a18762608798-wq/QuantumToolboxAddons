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
| `DMRGCUDAExt` | `CUDA` | `batched_dmrg` / `solve_dmrg` 批量 GPU 双站点 DMRG |
| `EDCUDAExt` | `CUDA` | `sector_map` / `project_operator` / `low_energy` GPU 无矩阵与 CSR $Hv$；`batched_eigen` / `batched_ed` 批量 GPU 稠密特征分解（`cuSOLVER.syevBatched!`） |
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
调用 `reduced_density_matrix(psi, keep_sites)` 可直接处理全态矢量，
输出按 `keep_sites` 的顺序排列，第一个保留格点为最高位。

## DMRG 收敛诊断

`batched_dmrg` 和 `solve_dmrg` 在 CPU 和 CUDA 上均支持 `return_diagnostics=true`。
开启后，返回值的 `diagnostics` 字段包含以下数据：

- `sweep_energies` 记录每次完整往返扫描后的归一化物理能量，排除优化时加入的惩罚项。
- `max_discarded_weights` 记录同一扫内两次扫描方向上所有截断的最大丢弃权重。单次权重是舍弃的奇异值平方和除以全部奇异值平方和。
- `sweep_precisions` 按扫描次序记录 `Float32` 或 `Float64`。

两个数值数组的轴顺序都是 `(扫次, 候选态, 参数点)`。单态求解和单点求解也保留对应的长度为 1 的轴。
诊断默认关闭，可与 `return_tensors=false` 一起使用。

## 从已有 MPS 继续 DMRG

把上一次求解返回的 `tensors` 传给 `initial_mps` 即可续算。省略 `chi` 时以输入的最大键维为上限，传入更大的 `chi` 则扩维后继续变分。输入 MPS 在进入第一轮扫描前保持原量子态，并在主机上完成右正交化和归一化。

```julia
first_pass = batched_dmrg(mpos; chi=16, return_diagnostics=true)
points = [2]  # 由调用方选出的待补算点
initial_mps = [view(A, :, :, :, points) for A in first_pass.tensors]
refined = batched_dmrg(mpos[points]; initial_mps, chi=32,
                       sweeps_fp32=0, sweeps_fp64=4, return_diagnostics=true)
```

`nstates > 1` 时，每个候选态都有一组张量，按相同的 `points` 分别切片，并在续算时传入相同的 `nstates`。单点的 `solve_dmrg` 可直接使用它返回的三维站点张量。CPU 和 CUDA 都支持续算，精度阶段仍由 `sweeps_fp32` 和 `sweeps_fp64` 指定。

## 设备选择

`sector_map`、`project_operator`、`low_energy`、`batched_eigen`、`batched_ed`、
`batched_dmrg` 和 `solve_dmrg`（含 QuKit 重载）默认使用 CPU。显式传入
`device=:auto` 或 `device=:cpu` 也使用 CPU，即使 CUDA 已加载且设备可用。
需要使用 GPU 时，先加载 `CUDA`，再显式传入 `device=:gpu`。显式选择 GPU 时，
扩展未加载或设备不可用会抛出 `ArgumentError`。无效的 `device` 值也会抛出该错误。

稀疏算符的 Ritz 向量位于求解设备，预构造的 `SymmetryMap` 会按 `low_energy` 的
`device` 设置在需要时迁移。对 GPU 算符连续做乘法时，传入 `CuVector` 可以让
结果留在设备上。传入主机 `Vector` 时仍得到主机结果。批量稠密 ED 和 DMRG 返回
主机结果。QuKit 的 `batched_ed` 在 CPU 上构造稠密基矩阵，再按外层设置选择
对角化设备。

`batched_eigen` 和 `batched_ed`（含 QuKit 重载）在 CPU 和 CUDA 上均默认使用
`precision=Float32`。需要双精度时，显式传入 `precision=Float64`。输入数据在
计算前按所选精度转换，复数输入使用相应的 `ComplexF32` 或 `ComplexF64`。

## 测试与验证

```bash
export OPENBLAS_NUM_THREADS=1

# 核心 CPU 单元测试（DMRG + Matrix-Free ED + 解析基准）
/usr/local/bin/julia --project=. -t 4 -e 'using Pkg; Pkg.test(; allow_reresolve=false)'

# CUDA 扩展测试（含 L=32 DMRG）
/usr/local/bin/julia --project=gpu -t 4 gpu/runtests.jl --long

# 跨生态互转测试（QuKitCore / QuantumToolbox / ITensorMPS）
/usr/local/bin/julia --project=interop -t 4 interop/runtests.jl

# 加载 CUDA 的跨生态互转测试
JULIA_LOAD_PATH="@:$PWD/gpu:@stdlib" /usr/local/bin/julia --project=interop -t 4 -e 'using CUDA; @assert CUDA.functional(true); CUDA.allowscalar(false); include("interop/runtests.jl")'

# CUDA 已加载但设备不可用时，验证 CPU 默认行为和显式 GPU 报错
CUDA_VISIBLE_DEVICES='' /usr/local/bin/julia --project=gpu -t 4 -e 'using CUDA, Test; @test !CUDA.functional(); include("test/device.jl")'
```

## 性能基准

```bash
# 比较稀疏 ED、批量稠密 ED 和 DMRG 的 CPU / CUDA 耗时
/usr/local/bin/julia --project=gpu -t 4 benchmark/device.jl

# L=32 交替键 XXZ 99 点 GPU 基准
/usr/local/bin/julia --project=gpu -t 4 benchmark/dmrg.jl gpu 32 96 99 4 4 10 33
```

脚本分别显式选择 CPU 和 GPU。以下实测数据仅供参考，项目应在目标机器上复测。库不会用表中数值选择设备。

基准设备为 AMD Ryzen Threadripper PRO 7965WX 与 NVIDIA RTX PRO 4000 Blackwell。
Julia 1.12.7 使用 4 个 Julia 线程和 1 个 BLAS 线程，CUDA.jl 6.6.0。表内为预热后
三次测量的最短墙钟时间，计入每次调用内的构造、数据传输和同步。稀疏 ED 求 1 个本征对，
DMRG 各执行 1 次单精度和双精度 sweep。

| 操作 | 规模 | CPU / CUDA（ms） |
| --- | --- | ---: |
| 无矩阵 ED | `N=12_870` | 57.43 / 65.46 |
| 无矩阵 ED | `N=48_620` | 113.30 / 84.38 |
| CSR ED | `N=46_508`，`nnz=508_654` | 75.51 / 96.65 |
| CSR ED | `N=176_870`，`nnz=2_117_194` | 352.10 / 182.10 |
| `batched_eigen`，实双精度本征对 | `N=16, B=8` → `B=128` | 0.104 / 0.273 → 1.042 / 0.511 |
| `batched_ed`，实双精度本征对 | `N=16, B=8` → `B=128` | 0.083 / 0.293 → 1.034 / 0.503 |
| `batched_eigen`，实双精度本征对 | `B=128, N=64` → `N=96` | 11.38 / 6.082 → 19.60 / 19.28 |
| `batched_ed`，实双精度本征值 | `B=128, N=64` → `N=96` | 6.140 / 4.391 → 10.72 / 13.42 |
| `batched_eigen`，实单精度本征对 | `N=16, B=32` | 0.178 / 0.116 |
| `batched_eigen`，复双精度本征对 | `N=32, B=128` | 3.642 / 2.365 |
| XXZ DMRG | `L=12, χ=8, B=8` → `B=32` | 20.91 / 65.88 → 104.00 / 65.62 |
| MPO DMRG | `L=12, χ=8, B=8` → `B=32` | 44.00 / 65.49 → 145.40 / 66.52 |
| XXZ DMRG | `L=16, χ=32, B=2` → `B=8` | 67.69 / 111.00 → 259.10 / 112.20 |
| MPO DMRG | `L=16, χ=32, B=8` | 479.40 / 121.30 |

详细说明见 [批量双站点 DMRG 文档](docs/dmrg.md) 与 [生态互转文档](docs/interop.md)。
