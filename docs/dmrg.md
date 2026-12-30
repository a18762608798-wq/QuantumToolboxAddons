# 批量双站点 DMRG

`batched_dmrg(L, s_vals)` 计算开边界自旋链在各个 `s` 下的变分基态。键 `j` 连接格点 `j` 与 `j+1`。奇键的权重为 `1-s`，偶键为 `s`，键上的算符为

```math
e^{-\delta}(X_j X_{j+1} + Y_j Y_{j+1}) + e^{\delta} Z_j Z_{j+1}.
```

这里使用 Pauli 矩阵，物理指标 1、2 分别对应计算基 `|0⟩`、`|1⟩`。

```julia
using QuantumToolboxAddons

s_vals = [0.1, 0.5, 0.9]
result = batched_dmrg(32, s_vals; delta=-2.0, chi=32, device=:cpu,
                      sweeps_fp32=2, sweeps_fp64=2, krylov_dim=8, seed=42)
```

CUDA 路径使用 CUDA.jl 6.6 所提供的 cuBLAS 和 cuSOLVER 封装，批量特征分解要求 cuSOLVER 11.7.1 或更高版本。加载 `CUDA` 后将 `device` 设为 `:gpu`。

```julia
using CUDA, QuantumToolboxAddons

result = batched_dmrg(32, s_vals; device=:gpu, chi=32, batch_size=16)
```

返回一个 NamedTuple，字段如下。

| 字段 | 格式 |
| --- | --- |
| `energies` | 主机上的 `Vector{Float64}`，与输入参数顺序一致。值是最终 MPS 的归一化能量期望值。 |
| `tensors` | 长度为 `L` 的主机张量向量。位点 `j` 的张量形状为 `(D[j], 2, D[j+1], length(s_vals))`。若 `return_tensors=false`，字段为 `nothing`。 |
| `time_fp32`、`time_fp64` | 两个精度阶段各自累计的秒数。未执行的阶段为零。 |

张量元素类型为最后执行阶段的浮点类型。设置 `A = result.tensors[j][:, :, :, k]` 可取出第 `k` 个参数在格点 `j` 的张量。边界键维数为 1，内部键维数由 `chi` 和两侧希尔伯特空间限制。最终正交中心在第一格点。

初始化支持随机右正交张量（`initial=:random`，默认）或强键单重态初态（`initial=:dimers`，适用于偶数链长 `L`）。优化过程中可选加入全局自旋翻转偏置 `xbias` 与总磁化惩罚 `zpenalty`（$\text{zpenalty} \cdot (\sum_i Z_i)^2$），用于打破准简并并加速向目标对称性扇区收敛；最终能量始终按原物理哈密顿量重新计算返回。每轮 sweep 从左到右再从右到左，对每对相邻格点用 Lanczos 求有效哈密顿量的最低 Ritz 向量，并对双站点约化密度矩阵作特征分解以截断。无截断且保留侧的维数等于键维数时，直接用单位阵作为等距张量。FP64 阶段会提升并重新规范化 FP32 阶段的结果。程序执行指定轮数，收敛精度随 `chi`、`krylov_dim` 和迭代轮数而变。

CUDA 路径沿 `s` 维用 strided batched GEMM 做环境收缩和 Lanczos 重正交，并对同一批参数的投影矩阵和约化密度矩阵做批量对称特征分解。每批的 MPS 和收缩中间量留在设备上。cuSOLVER 会读取批量分解状态。默认整批计算，可用 `batch_size` 分块以控制设备内存。阶段耗时包含 MPO 和环境的构建、扫描与能量计算，以及 FP64 提升后的重新规范化。它不含初始 MPS 的生成、结果回传和调用前的库加载。

## 激发态与能隙

```julia
result = batched_dmrg(12, [0.27, 0.53, 0.82]; device=:gpu, chi=64, nstates=2,
                      ortho_weight=20.0, zpenalty=2.0, sweeps_fp64=4, krylov_dim=24)
gaps = result.energies[2, :] - result.energies[1, :]
```

`nstates=1` 是默认值，返回格式如上。设置 `nstates>1` 时，`energies[m,p]` 是
第 `m` 个优化态在第 `p` 个参数上的物理能量，`tensors[m][j]` 是该态在格点
`j` 上的批量张量。设置 `return_tensors=false` 时 `tensors` 为 `nothing`。
`overlaps[j,k,p]` 是两态内积的绝对值，对角线为 1。阶段耗时对所有态累加。

后续态从独立的随机右正交 MPS 出发。在每个双站点更新中，算法将每个已优化态
投影到当前局部基底，施加权重为 `ortho_weight` 的秩一惩罚。CUDA 路径使用批量
GEMM 更新左右重叠环境和局部投影。最终能量使用物理哈密顿量重新计算，重叠矩阵
也从最终 MPS 收缩得到。惩罚权重需要足以将已求态抬升到目标态以上。能量精度
还取决于键维数和扫描收敛程度，可用 `overlaps` 检查正交性。上例通过
`zpenalty` 选择零磁化扇区，因此能隙对应同扇区的 ED 结果。

## 验证与实测基准

```shell
OPENBLAS_NUM_THREADS=1 julia --project=. -t 4 -e 'using Pkg; Pkg.test(; allow_reresolve=false)'
OPENBLAS_NUM_THREADS=1 julia --project=gpu -t 4 gpu/runtests.jl
OPENBLAS_NUM_THREADS=1 julia --project=gpu -t 4 benchmark/dmrg.jl gpu 32 96 99 4 4 10 33
```

基准脚本依次接受设备、链长、键维数上限、参数点数、FP32 轮数、FP64 轮数、Lanczos 维数和批大小。批大小填 0 时整批计算。脚本先做小批预热，然后输出总耗时、阶段耗时和每个参数的能量。

在 NVIDIA RTX PRO 4000 Blackwell（24 GB）上，针对 $L=32, \delta=-2.0$ 的 99 个均匀参数点 $s \in [0.01, 0.99]$（对照 `variational_qc` ITensor `chi=512` 基准）的 GPU 实测结果如下：

| 配置（`sweeps_fp32=4, sweeps_fp64=4`） | 总耗时 (s) | FP32 / FP64 (s) | 相对 ITensor `chi=512` 最大误差 | 中位误差 | $>10^{-10}$ 点数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chi=32`, `:random`, `batch_size=33` | 7.97 | 3.46 / 4.43 | $5.35\times 10^{-4}$ | $9.23\times 10^{-11}$ | 46 / 99 |
| `chi=64`, `:dimers`, `xbias=1.0`, `batch_size=33` | 23.17 | 4.43 / 18.72 | $3.79\times 10^{-7}$ | $6.89\times 10^{-11}$ | 34 / 99 |
| `chi=96`, `:dimers`, `xbias=2.0`, `zpenalty=0.7`, `batch_size=33` | 55.46 | 9.01 / 46.39 | **$9.75\times 10^{-11}$** | **$4.89\times 10^{-11}$** | **0 / 99** |

同一 GPU 上，双态基准使用 $L=24$、`s_vals=[0.27, 0.53, 0.82]`、`chi=32`、
`nstates=2`、`ortho_weight=20.0`、`zpenalty=2.0`、`krylov_dim=24` 和
`return_tensors=false`。以相同配置各做一轮 FP32 与 FP64 预热后，测得两轮 FP32
和四轮 FP64 的总耗时为 **4.73 s**（FP32 1.27 s，FP64 3.46 s）。
三个参数点的最大态间重叠为 $6.11\times10^{-9}$。
