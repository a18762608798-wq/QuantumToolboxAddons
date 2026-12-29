# 生态互转（Phase 5 Interop）

`QuantumToolboxAddons.jl` 通过 Julia Package Extensions 提供与 `QuKitCore`、`QuantumToolbox`、`ITensors`/`ITensorMPS` 的按需互转能力。主包不强制加载这些依赖，只有显式 `using` 对应弱依赖组合后，扩展才会自动激活。

## 扩展与函数映射

| 扩展模块 | 触发依赖 | 提供函数 |
|---|---|---|
| `QuantumToolboxExt` | `QuKitCore`, `QuantumToolbox` | `quantum_object(h; max_qubits=12)`、`pauli_sum(obj; atol=1e-12, max_qubits=8)` |
| `ITensorsExt` | `ITensors`, `ITensorMPS` | `to_mps(tensors, sites)` |
| `PauliMPOExt` | `QuKitCore`, `ITensors`, `ITensorMPS` | `to_mpo(h, sites; max_bond_dim=512)`、`pauli_sum(mpo; atol=1e-12, max_terms=100_000, max_nodes=2_000_000)` |

## 统一位序与相位约定

全链统一采用**物理正序（大端序 / Big-Endian）**：

- `QuKitCore.PauliString("XZ")` 中，最左字符 `'X'` 对应 qubit `1`（最高位），最右字符 `'Z'` 对应 qubit `n`（最低位）。
- `QuantumToolbox.QuantumObject` 中，`quantum_object(PauliString("XZ"))` 等于 `kron(X, Z)`（`tensor(sigmax(), sigmaz())`），左侧因子为 qubit `1`，右侧因子为 qubit `n`。
- `ITensorMPS.MPS` 中，`to_mps(tensors, sites)` 将按 qubit `1:n` 排列的 3D 张量向量 `(left, physical, right)` 依次挂到 `sites[1:n]`；在 Julia 列主序下，`vec(Array(contract(psi), reverse(sites)...))` 的最慢变化指标是 qubit `1`（最高位）、最快变化指标是 qubit `n`（最低位），与正序 `kron` 布局完全一致。
- `ITensorMPS.MPO` 中，`to_mpo(h, sites)` 将 qubit `1` 映射到 `sites[1]`，物理指标约定为 `(s_i', s_i)`（输出/bra 带撇，输入/ket 不带撇）。
- 泡利矩阵相位固定为 $I=\begin{pmatrix}1&0\\0&1\end{pmatrix}$、$X=\begin{pmatrix}0&1\\1&0\end{pmatrix}$、$Y=\begin{pmatrix}0&-i\\i&0\end{pmatrix}$、$Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}$。

## API 说明

### `quantum_object(h::PauliSum; max_qubits::Int=12)`

将 `PauliSum` 转换为 `QuantumToolbox.QuantumObject` 算符（`type = Operator()`）。

- 保留完整复数系数与 $Y$ 算符相位，输出元素类型为 `Complex{real(float(C))}`。
- 支持 `n = 0`（标量 `1×1` 算符，`dims=(1,)`）、`n = 1`（`dims=(2,)`）及零算符（空稀疏矩阵）。
- 按 `xmask` 分组，稀疏时直接构造 `SparseMatrixCSC` 避免重复三元组；当不同 `xmask` 数量达到 `2^(n-1)` 以上时直接填充稠密矩阵；同一 `xmask` 内含较多 `zmask` 项时使用原地快速 Walsh-Hadamard 变换（FWHT）。
- 当 `h.nqubits > max_qubits` 时抛出 `ArgumentError`，防止误触发 $2^n \times 2^n$ 指数内存爆炸。

### `pauli_sum(obj::QuantumObject; atol::Real=1e-12, max_qubits::Int=8)`

将量子比特算符 `QuantumObject` 分解为 `PauliSum`。

- 仅接受 `Operator` 类型、方阵、以及与量子比特兼容的维度（全 `2`、`(1,)` 或单个 $2^n$ 平面维度）；拒绝 ket/bra/superoperator 及非 qubit 混杂维度（如 `(2, 3)`、`(2, 4)`）。
- 采用逐 `xmask` 原地 FWHT 算法，工作内存仅 $O(2^n)$（无需同时分配 $4^n$ 系数数组）；对稀疏矩阵与 `Diagonal` 直接跳过全零切片。
- 丢弃 `abs(coeff) <= atol` 的项；当 `atol = 0` 时保留全部非零项。
- 逆转换在一般稠密算符上最多产生 $4^n$ 项，默认限制 `max_qubits = 8`；如需处理更大算符（例如稀疏 10-qubit 哈密顿量），请显式传入更大的 `max_qubits`。

### `to_mps(tensors, sites)`

将 `Vector`（或 `AbstractVector`）形式、按 qubit `1:n` 排列的 3D 张量 `(left, physical, right)` 转换为 `ITensorMPS.MPS`。

- 兼容 `Array` 与 `SubArray`/view（例如 `batched_dmrg` 返回张量的单参数切片）。
- 兼容 `"Qubit"`、`"S=1/2"` 与无标签普通 `Index(2)`（以及任意匹配维度的非 QN 指标）。
- 严格校验非空长度、站点数量匹配、非 QN 指标、物理维度匹配、开边界条件（首张量左键为 `1`、末张量右键为 `1`）及相邻键维一致。

### `to_mpo(h::PauliSum, sites; max_bond_dim::Int=512)`

将 `PauliSum` 精确转换为 `ITensorMPS.MPO`（无 SVD 截断误差）。

- 将每项系数置于其最后一个非恒等位点（全 `I` 项置于位点 `1`），通过多轮右向左与左向右的精确转移等价合并压缩键维。例如任意系数的横场 Ising 链键维 ≤ 3，XXZ 链键维 ≤ 5。
- 直接写入 `2×2` 泡利块，因此同时支持 `"Qubit"`、`"S=1/2"` 和无标签 `Index(2)`。
- 在分配稠密 MPO 张量前检查最大键维；若超过 `max_bond_dim` 则抛出 `ArgumentError`。
- 零算符返回键维全 `1` 的全零 MPO；支持 `n > 64` 的多字 `PauliString`。

### `pauli_sum(mpo::ITensorMPS.MPO; atol::Real=1e-12, max_terms::Int=100_000, max_nodes::Int=2_000_000)`

通过泡利转移矩阵的**分支定界迭代 DFS** 直接从 `MPO` 提取 `PauliSum`，**不显式收缩出 $2^n \times 2^n$ 稠密矩阵**。

- 在每位点将 `(l, r)` 的 $2\times 2$ 块投影到稀疏的 $(I, X, Y, Z)$ 转移列表。
- 预先从右向左计算精确的后缀上界 `suffix_bound[i][l]`，使得 $|v \cdot M_i[\alpha_i]\cdots M_n[\alpha_n]| \le \sum_l |v_l|\cdot B_i[l]$，在搜索过程中安全剪枝所有绝对值上界 `<= atol` 的分支（避免 `0 * Inf = NaN`）。
- 对 30–70 qubit 的局域哈密顿量（如 TFIM/XXZ）可在毫秒级精确还原全部泡利项；对高秩或全泡利乘积 MPO（如 $(I+X+Y+Z)^{\otimes 10}$），在达到 `max_terms` 或 `max_nodes` 时显式抛出 `ArgumentError`，避免内存爆炸。
- 校验物理指标个数（`2`）、维度（`2`）、非 QN 张量及明确的 bra/ket 撇号层级差异（`plev(s_out) > plev(s_in)`）。

## 测试运行

```bash
julia --project=interop interop/runtests.jl
```

测试脚本使用独立的 `kron` / 张量收缩参考实现校验：

- 右端低位位序、`Y` 与复数系数相位、零算符、`n = 0/1` 边界、`Diagonal`/稀疏/稠密路径、`Float32`/`ComplexF32` 类型保留；
- `to_mps` 对 `Array` 与 view 的精确转换及与 `batched_dmrg` 的联动验证；
- `to_mpo` / `pauli_sum(mpo)` 与 `ITensorMPS.OpSum` 的独立对照、30/20/70 比特压缩与还原、以及所有显式大小限制与错误校验；
- `QuKitCore` / `QuantumToolbox` / `ITensorMPS` 三方期望值一致。
