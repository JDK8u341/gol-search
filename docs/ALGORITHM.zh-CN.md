# `golx` 混合多规则搜索算法架构深度解析

[English](ALGORITHM.md) | **简体中文** · [返回 README](../README.zh-CN.md)

---

## 1. 架构理念：两层实用混合设计

现有的最先进生命游戏搜索工具通常各擅胜场，但往往在编译期写死为 `B3/S23`，或在切换规则时依赖繁琐的代码生成与重编译流程（如 `mkparams.py` / `recompile.sh`）：
- `apgmera`（`apgluxe`）以单汤分块方式演化（`avxlife` / `lifetree`），每次切换规则都需要重新编译；
- `ikpx2` 将前瞻搜索树的每个节点直接交给重量级 SAT 求解器（`kissat`/`cadical`），即使在大量局部约束极简的浅层节点上也承受高昂的 CNF 编码与求解器开销；
- `dr` / `drift` 依赖坐标列表或标量网格维护工作队列，且默认不将局部背景自动补全为可独立运行的有限静物。

`golx` 通过**两层混合架构**同时突破上述三大瓶颈：
1. **共享多规则编译与位切片代数层（`rules/`、`core/`、`solver/`）**：在**运行时一次性**将任意 `B/S`、Hensel INT 或 512 项 `MAP` 规则编译为硬件原生的 AVX-512 / AVX2 / 标量位切片电路、惰性 $O(3^9)$ 三态弧相容查表（`tri_ac`）以及素蕴含项 / Tseitin CNF 编码器；
2. **三大专用搜索引擎（`engines/`）**：针对随机汤普查（`soup_engine`）、飞船搜索（`ship_engine`）与局部反应/催化剂搜索（`react_engine`）分别构建专属核心数据结构与剪枝策略，而非用单一通用算法硬套所有问题。

---

## 2. 通用三层运行时规则编译器与三态约束代数

### 2.1 规范 512 位规则 IR 与对称性提取（`RuleSpec`）
- `parse_rule()` 统一解析 `B/S`（`B3/S23`、`23/3`）、覆盖全部 102 个各向同性类的完整 Hensel INT（支持 `-` 排除语法）、Golly 86 字符 `MAP...` 以及 128 字符十六进制原始 512 位真值表。
- 所有规则统一归一化为 `RuleSpec::lut[512]`，规范位序固定为：
  $$\text{idx} = (c \ll 8) \mid (\text{nw} \ll 7) \mid (n \ll 6) \mid (\text{ne} \ll 5) \mid (w \ll 4) \mid (e \ll 3) \mid (\text{sw} \ll 2) \mid (s \ll 1) \mid \text{se}$$
- 解析 Golly `MAP` 字符串（按行优先顺序 `(nw..w, c, e..se)` 索引）时，精确置换中心位与高四位，保证与 Golly 语义 100% 等价。
- 编译器直接扫描 512 项真值表提取精确 D8 对称标志（`is_totalistic`、`is_isotropic`、`rot90`、`rot180`、`flip_h`、`flip_v`、`flip_diag`、`flip_anti`），确保后续搜索与 `apgcode` 规范化仅使用规则真正保持的对称变换。

### 2.2 三层位切片 SIMD 内核合成器（`CompiledRule`）
- **Tier 0（`B3S23Fast`）**：手工调优的进位保留加法器（CSA）+ AVX-512 `vpternlogq`（`_mm512_ternarylogic_epi64`）/ AVX2 位切片电路，每 512 个细胞仅需约 16 条寄存器指令。
- **Tier 1（`TotalisticBS`）**：对 8 个邻居执行位切片 CSA 计数得到 `(s3, s2, s1, s0)`，再用极简 3-LUT 电路求值 `B(s)` 与 `S(s)`（约 18–22 条指令 / 512 细胞）。
- **Tier 2（`IntPatch` 与 `Robdd3Lut`）**：
  - *各向同性差分补丁模式（`IntPatch`）*：选取汉明距离最近的全同基础规则 `base_bs`，将 INT 规则合成为 `out = base_bs(c, s3..s0) ^ patch_circuit(c, n0..n7)`，在 INT 规则下依然保持接近 Tier 1 的极高吞吐量；
  - *通用 512-LUT ROBDD → 3-LUT 编译器（`Robdd3Lut`）*：对 9 元布尔函数构建多变量序下的约简有序二元决策图（ROBDD），将多路选择器与 $\le 3$ 支撑子树折叠为紧凑的 `TernaryLutOp { dst, a, b, c, imm8 }` 指令序列，并通过 **64 行批处理 `switch (op.imm8)` SIMD 执行器**求值（单次分支预测均摊到 $64 \times 8 = 512$ 个 `uint64_t` 行 = $32{,}768$ 个细胞，兼具极高性能与零 JIT 页权限风险）。
- 各指令集内核拆分为独立编译单元（`rule_kernels_avx512.cpp`、`rule_kernels_avx2.cpp`、`rule_kernels_scalar.cpp`），运行时通过 CPUID（`detect_cpu_features()`）安全分发。

### 2.3 惰性 `262K` $O(3^9)$ 三态弧相容表（`tri_ac`）与素蕴含项 / Tseitin CNF
- 每个三态细胞编码为 2 比特 `(may1, may0)`：`Known1=(1,0)`、`Known0=(0,1)`、`Unknown=(1,1)`、`Conflict=(0,0)`。
- `CompiledRule::tri_tables()` 通过 `std::call_once` 惰性初始化，确保 `soup`、`verify` 与 `rule-info` 等不需要三态约束的引擎零启动开销。
- 通过沿未知数数量 `0..9` 自底向上的**精确 $O(3^9 = 19{,}683)$ 三进制动态规划**，在 `< 3 ms` 内为全部 $3^9$ 种局部三态配置计算出：
  - `out_may1`、`out_may0`（精确弧相容输出界限），
  - `force_on_t1[9]`、`force_off_t1[9]`、`conflict_t1`（目标为 1 时的邻域强迫位与冲突标志），
  - `force_on_t0[9]`、`force_off_t0[9]`、`conflict_t0`（目标为 0 时的邻域强迫位与冲突标志），
  - `bg_force_on[9]`、`bg_force_off[9]`、`bg_inconsistent`（静物背景不变性约束 `out == center`），
  并散列映射到连续 `2 MiB`（`262,144` 项 `uint64_t`）查找表 `tri_ac`（索引为 `((may1_9 & 0x1FF) << 9) | (may0_9 & 0x1FF)`）。
- **素蕴含项爆炸防护**：`TriRuleTables` 同时预计算 CNF 素蕴含项；当总子句数超过 `160`（例如高密度异或类 `MAP` 规则）时，`use_tseitin_cnf()` 自动触发，将 `MiniCDCL` 切换为基于 `ROBDD -> 3-LUT` DAG 的 **Tseitin 辅助变量 CNF 编码**，彻底消除规则切换时的 SAT 编码膨胀。

---

## 3. 引擎一：`soup_engine`（L1 驻留批处理 SIMD 随机汤普查引擎）

1. **Stage A —— L1 驻留 8 路批处理 SIMD 演化（`64×64` 通道）**：
   - 采用 SoA 内存布局将 **8 个独立的 `64×64` 随机汤并排打包**进 `__m512i` 寄存器（每个演化平面仅占 `4 KiB`，完全驻留于单核 `32 KiB` L1d 缓存；AVX2 平台下为 4 路 `__m256i`）。
   - **动态通道压缩与即时补汤**：周期性在单次扫描中按通道检测 `(gen[t] ^ gen[t-2]) == 0` 与 2 格边界洁净标志。先稳定的通道立即送往 Stage C 提取灰烬并原地填充下一颗 `hashsoup` 种子，其余活跃通道不中断继续演化，彻底消除尾延迟浪费。
   - **严格健全性晋升**：触碰 2 格边界或超过 `stage_a_max_gen`（默认 `256`）仍未稳定的通道无缝移交 Stage B；为保证与 `apgmera` 及 `verify_results.py` 100% 一致，默认关闭激进滑翔机剥离（`allow_glider_peeling = false`）。
2. **Stage B —— `Tile24` / `FastSparseGrid48` / `SparseTileGrid` 稀疏活跃分块网格演化**：
   - 对长寿 Methuselah、高周期振荡器与逃逸飞船采用 AVX-512/AVX2 `Tile24`（内置传递性边界预唤醒 `rim_wm` 与滑翔机射线清理 `glider_ray`）及稀疏活跃块脏标记跳过机制，并复用同一套运行时编译的 AVX-512/AVX2 规则内核，使 INT 与 `MAP` 规则在 Stage B 同样保持全向量化高速演化。
3. **Stage C —— 精确 1 格 Moore 晕环分离与 `FastAshCache`**：
   - 按切比雪夫距离 $\le 2$ 通过 $O(1)$ 位板泛洪提取连通分量并拆分伪物体（Pseudo-Objects），随后仅在 `RuleSpec::sym` 允许的 D8 子群内计算规范 Wechsler `apgcode`，常见灰烬由线程局部有界 2 路组相联缓存 `FastAshCache` 在约 `5 ns` 内直接命中返回。

---

## 4. 引擎二：`ship_engine`（字并行三态前瞻 + 增量 `MiniCDCL` 混合飞船引擎）

1. **规则感知速度归一化与显式斜向/对角前驱映射**：
   - 仅当 `RuleSpec::sym` 真正允许对应 D8 变换时才将 `(dx, dy)/p` 规约到标准八分象限 `0 <= dx <= dy`；对于非各向同性 `MAP` 规则，引擎在内部旋转规则查找表并在输出时逆变换还原，严格保持真实方向。
   - 为正交、对角（如 `c/4d`）与任意斜飞船（如 `(2,1)c/6`）在剪切坐标系下预计算精确 9 邻域前驱偏移 `(dr_k, dc_k, prev_t)`，使字并行前瞻与 `tri_ac` 统一支持所有速度向量。
2. **第一级 —— 字并行 `TriStateLookahead` 与 Zobrist 前沿禁手缓存**：
   - 将宽度 `W <= 61`、周期 `P` 的每一行打包进 `uint64_t` `(may1, may0)` 平面，对 `B/S` 规则使用 L1 驻留 `BsAcTable`、对 INT/`MAP` 使用 `tri_ac` 执行字并行弧相容传播，结合可回退栈与无锁原子 2 路 **Zobrist 前沿禁手缓存**记忆死胡同前沿。
3. **第二级 —— 增量 `MiniCDCL` 升级与 Bandit 自适应路由**：
   - 当原生前瞻冲突次数超过 `native_conflict_budget` 时，将已传播的三态约束直接导入增量 `MiniCDCL`（自动选用素蕴含项或 Tseitin CNF）完成求解；
   - 按搜索深度分桶的 **Bandit 自适应开关**实时统计原生求解与 CDCL 耗时，自动将困难深度前沿直接路由至 `MiniCDCL`，而将绝大多数浅层简单节点保留在纳秒级字并行通道上，并配合自适应拓宽（`--width` → `--max-width`）与多线程任务窃取实现高扩展性。

---

## 5. 引擎三：`react_engine`（位切片差分波前漂移与 XOR 差分催化剂引擎）

1. **位切片差分波前核心（`64×64` 快速路径与 `128×128` 扩展路径）**：
   - 将三态背景 `(bg_may1, bg_may0)` 与各代差异掩码 `changed_hist[t]` 直接存储在行位图 `uint64_t[64]`（或 `Word128[128]`）中，彻底消除 `(row, col)` 坐标列表与堆分配。
   - 通过每活跃行 3 次移位或运算生成 `horizon[t]`，利用 `popcnt` 与 `tzcnt`/`lzcnt` 在每代约 10 条指令内完成扰动规模与包围盒剪枝。
2. **4 级零排序位掩码 MRV 分支与字并行 `RuleAccel` / `tri_ac` 一致性**：
   - 利用进位保留位运算对未知前沿细胞做 4 级 MRV 优先级划分（已知输出待定背景 → 仅剩 1 个未知邻居 → 按邻域变化数 `>=3, 2, 1, 0` 分级），全程零排序。
   - 结合精确字并行三值规则加速器 `RuleAccel`（支持 `TotalisticBS`、`IsotropicINT`、`CustomMAP`）、`tri_ac` 静物一致性传播、每工作线程 `256 KiB` L2 驻留 Zobrist 禁手缓存，以及可重放前缀的无锁工作窃取实现高速并行搜索。
3. **有限背景自动补全（`--complete 1`）与 XOR 差分催化剂搜索（`--mode catalyst`）**：
   - **背景补全**：利用 `MiniCDCL` 在带边距网格内将局部反应补全为有限可独立演化的完整静物背景，并通过 `SparseTileGrid` 独立验证后输出（`--complete 0` 用于与 `dr`/`drift` 做同等局部输出速率对比）；
   - **催化剂模式**：预计算活跃反应轨迹与晕环并集，按 `RuleSpec::sym` 生成所有合法催化剂朝向，利用掩码 XOR 差分 `(cur ^ cat_rows) & cat_halo` 实时追踪催化剂恢复与扰动消散，并支持在单催化剂修改波前上扩展双催化剂组合，最终全部在无界 `SparseTileGrid` 中验证通过。
