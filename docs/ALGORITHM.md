# `golx` Hybrid Multi-Rule Algorithmic Architecture
# `golx` 混合多规则搜索算法架构深度解析

> **Bilingual Technical Reference / 中英双语技术白皮书**

---

## 1. Architectural Philosophy: Two-Layer Practical Hybrid / 架构理念：两层实用混合设计

### English
Existing state-of-the-art Game of Life search tools each excel in a single problem class and are often hard-coded at compile time for `B3/S23` or require slow code-generation + recompilation (`mkparams.py` / `recompile.sh`) to switch rules:
- `apgmera` (`apgluxe`) uses 1-soup-at-a-time tile evolution (`avxlife` / `lifetree`) and recompiles per rule.
- `ikpx2` delegates every lookahead width node directly to heavyweight CDCL SAT solvers (`kissat`/`cadical`), paying SAT encoding and solver overhead even on easy rows.
- `dr` / `drift` maintain cell coordinate lists or scalar grids with explicit queues and do not complete partial backgrounds into finite valid still lifes.

`golx` resolves all three bottlenecks through a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compilation & Bit-Sliced Algebra Layer (`rules/`, `core/`, `solver/`)**: Compiles any `B/S`, Hensel INT, or 512-entry `MAP` rule **once at runtime** into hardware-native AVX-512 / AVX2 / scalar bit-sliced circuits, a lazy $O(3^9)$ tri-state arc-consistency table (`tri_ac`), and prime-implicant / Tseitin CNF encoders.
2. **Three Specialized Search Engines (`engines/`)**: Each engine exploits the exact mathematical structure of its domain (`soup_engine`, `ship_engine`, `react_engine`) rather than forcing all three problems into one generic solver.

### 中文
现有的最先进生命游戏搜索工具通常各擅胜场，但往往在编译期写死为 `B3/S23`，或在切换规则时依赖繁琐的代码生成与重编译流程（如 `mkparams.py` / `recompile.sh`）：
- `apgmera`（`apgluxe`）以单汤分块方式演化（`avxlife` / `lifetree`），每次切换规则都需要重新编译；
- `ikpx2` 将前瞻搜索树的每个节点直接交给重量级 SAT 求解器（`kissat`/`cadical`），即使在大量局部约束极简的浅层节点上也承受高昂的 CNF 编码与求解器开销；
- `dr` / `drift` 依赖坐标列表或标量网格维护工作队列，且默认不将局部背景自动补全为可独立运行的有限静物。

`golx` 通过**两层混合架构**同时突破上述三大瓶颈：
1. **共享多规则编译与位切片代数层（`rules/`、`core/`、`solver/`）**：在**运行时一次性**将任意 `B/S`、Hensel INT 或 512 项 `MAP` 规则编译为硬件原生的 AVX-512 / AVX2 / 标量位切片电路、惰性 $O(3^9)$ 三态弧相容查表（`tri_ac`）以及素蕴含项 / Tseitin CNF 编码器；
2. **三大专用搜索引擎（`engines/`）**：针对随机汤普查（`soup_engine`）、飞船搜索（`ship_engine`）与局部反应/催化剂搜索（`react_engine`）分别构建专属核心数据结构与剪枝策略，而非用单一通用算法硬套所有问题。

---

## 2. Universal 3-Tier Runtime Rule Compiler & Tri-State Algebra / 通用三层运行时规则编译器与三态约束代数

### 2.1 Canonical 512-Bit Rule IR & Symmetry Extraction (`RuleSpec`)
- **English**:
  - `parse_rule()` accepts `B/S` (`B3/S23`, `23/3`), full Hensel INT notation across all 102 isotropic classes (with `-` exclusion syntax), Golly 86-char `MAP...` strings, and 128-hex-char raw 512-bit LUTs.
  - Every rule normalizes into `RuleSpec::lut[512]` with canonical bit order:
    $$\text{idx} = (c \ll 8) \mid (\text{nw} \ll 7) \mid (n \ll 6) \mid (\text{ne} \ll 5) \mid (w \ll 4) \mid (e \ll 3) \mid (\text{sw} \ll 2) \mid (s \ll 1) \mid \text{se}$$
  - Golly `MAP` strings index bits in row-major order `(nw..w, c, e..se)`; `parse_rule()` permutes `map_idx <-> idx` by swapping bit 8 (`c`) with bits `[7..4]`.
  - Exact D8 symmetry flags (`is_totalistic`, `is_isotropic`, `rot90`, `rot180`, `flip_h`, `flip_v`, `flip_diag`, `flip_anti`) are computed directly over the 512-entry truth table so downstream engines only apply symmetries actually preserved by the rule.
- **中文**：
  - `parse_rule()` 统一解析 `B/S`（`B3/S23`、`23/3`）、覆盖全部 102 个各向同性类的完整 Hensel INT（支持 `-` 排除语法）、Golly 86 字符 `MAP...` 以及 128 字符十六进制原始 512 位真值表。
  - 所有规则统一归一化为 `RuleSpec::lut[512]`，位序固定为：`0=se, 1=s, 2=sw, 3=e, 4=w, 5=ne, 6=n, 7=nw, 8=c`。解析 `MAP` 时精确置换中心位与高四位，保证与 Golly 语义 100% 等价。
  - 编译器直接扫描 512 项真值表提取精确 D8 对称标志（`is_totalistic`、`is_isotropic`、`rot90`、`rot180`、`flip_h`、`flip_v`、`flip_diag`、`flip_anti`），确保后续搜索与 `apgcode` 规范化仅使用规则真正保持的对称变换。

### 2.2 3-Tier Bit-Sliced SIMD Kernel Synthesis (`CompiledRule`)
- **English**:
  - **Tier 0 (`B3S23Fast`)**: Hand-tuned carry-save adder (CSA) + AVX-512 `vpternlogq` (`_mm512_ternarylogic_epi64`) / AVX2 bit-sliced circuit (~16 register operations per 512 cells).
  - **Tier 1 (`TotalisticBS`)**: Bit-sliced 8-neighbor CSA population counter `(s3, s2, s1, s0)` followed by minimal SOP / 3-LUT evaluation of `B(s)` and `S(s)` (~18–22 register ops per 512 cells).
  - **Tier 2 (`IntPatch` & `Robdd3Lut`)**:
    - *Isotropic Patch Mode (`IntPatch`)*: Finds the Hamming-closest base totalistic `(birth_mask, surv_mask)` rule and synthesizes `out = base_bs(c, s3..s0) ^ patch_circuit(c, n0..n7)` using minimal 3-LUT ops.
    - *General 512-LUT ROBDD → 3-LUT Compiler (`Robdd3Lut`)*: Constructs a Reduced Ordered Binary Decision Diagram over the 9 neighborhood variables across candidate variable orderings, collapses MUX / sub-3-support subtrees into a compact DAG of `TernaryLutOp { dst, a, b, c, imm8 }`, and executes via a **64-row-batched `switch (op.imm8)` SIMD evaluator** (amortizing one indirect branch over $64 \times 8 = 512$ `uint64_t` rows = $32{,}768$ cells, with zero executable-page or ABI risks).
  - Separate `rule_kernels_avx512.cpp`, `rule_kernels_avx2.cpp`, and `rule_kernels_scalar.cpp` translation units are dispatched at runtime via CPUID (`detect_cpu_features()`).
- **中文**：
  - **Tier 0（`B3S23Fast`）**：手工调优的进位保留加法器（CSA）+ AVX-512 `vpternlogq`（`_mm512_ternarylogic_epi64`）/ AVX2 位切片电路，每 512 个细胞仅需约 16 条寄存器指令。
  - **Tier 1（`TotalisticBS`）**：对 8 个邻居执行位切片 CSA 计数得到 `(s3, s2, s1, s0)`，再用极简 3-LUT 电路求值 `B(s)` 与 `S(s)`（约 18–22 条指令 / 512 细胞）。
  - **Tier 2（`IntPatch` 与 `Robdd3Lut`）**：
    - *各向同性差分补丁模式（`IntPatch`）*：选取汉明距离最近的全同基础规则 `base_bs`，将 INT 规则合成为 `out = base_bs(c, s3..s0) ^ patch_circuit(c, n0..n7)`，在 INT 规则下依然保持接近 Tier 1 的极高吞吐量；
    - *通用 512-LUT ROBDD → 3-LUT 编译器（`Robdd3Lut`）*：对 9 元布尔函数构建多变量序下的约简有序二元决策图（ROBDD），将多路选择器与 $\le 3$ 支撑子树折叠为紧凑的 `TernaryLutOp { dst, a, b, c, imm8 }` 指令序列，并通过 **64 行批处理 `switch (op.imm8)` SIMD 执行器**求值（单次分支预测均摊到 $64 \times 8 = 512$ 个 `uint64_t` 行 = $32{,}768$ 个细胞，兼具极高性能与零 JIT 页权限风险）。
  - 各指令集内核拆分为独立编译单元（`*_avx512.cpp`、`*_avx2.cpp`、`*_scalar.cpp`），运行时通过 CPUID 安全分发。

### 2.3 Lazy `262K` $O(3^9)$ Tri-State Arc-Consistency Table (`tri_ac`) & Prime-Implicant / Tseitin CNF
- **English**:
  - Every tri-state cell is encoded as 2 bits `(may1, may0)`: `Known1=(1,0)`, `Known0=(0,1)`, `Unknown=(1,1)`, `Conflict=(0,0)`.
  - `CompiledRule::tri_tables()` uses `std::call_once` so `soup`, `verify`, and `rule-info` pay zero startup cost until tri-state constraint reasoning is needed.
  - Using an exact **$O(3^9 = 19{,}683)$ bottom-up ternary DP** over unknown count `0..9`, it computes for every 9-cell ternary neighborhood in `< 3 ms`:
    - `out_may1`, `out_may0` (exact arc-consistent output bounds),
    - `force_on_t1[9]`, `force_off_t1[9]`, `conflict_t1` (forced neighbor assignments when `target == 1`),
    - `force_on_t0[9]`, `force_off_t0[9]`, `conflict_t0` (forced neighbor assignments when `target == 0`),
    - `bg_force_on[9]`, `bg_force_off[9]`, `bg_inconsistent` (exact background still-life consistency `out == center`),
    and scatters the results into a `2 MiB` (`262,144`-entry `uint64_t`) table indexed by `((may1_9 & 0x1FF) << 9) | (may0_9 & 0x1FF)`.
  - **Prime-Implicant Explosion Guard**: `TriRuleTables` extracts minimal CNF prime-implicate clauses (`prime_implicants_0`, `prime_implicants_1`). If `prime_implicants_0.size() + prime_implicants_1.size() > 160` (e.g., dense parity/XOR-like `MAP` rules), `CellTransitionEncoder` automatically switches to **Tseitin CNF encoding over the `ROBDD -> 3-LUT` SSA DAG**, preventing exponential clause blowup in `MiniCDCL`.
- **中文**：
  - 每个三态细胞编码为 2 比特 `(may1, may0)`：`Known1=(1,0)`、`Known0=(0,1)`、`Unknown=(1,1)`、`Conflict=(0,0)`。
  - `CompiledRule::tri_tables()` 通过 `std::call_once` 惰性初始化，确保 `soup` 等不需要三态约束的引擎零启动开销。
  - 通过沿未知数数量 `0..9` 自底向上的**精确 $O(3^9 = 19{,}683)$ 三进制动态规划**，在 `< 3 ms` 内为全部 $3^9$ 种局部三态配置计算出：`out_may1/0`、目标为 1/0 时的邻域强迫位与冲突标志（`force_on/off_t1/t0`、`conflict_t1/t0`），以及静物背景不变性约束（`out == center` 对应的 `bg_force_on/off`、`bg_inconsistent`），并散列映射到连续 `2 MiB`（`262,144` 项 `uint64_t`）查找表 `tri_ac`。
  - **素蕴含项爆炸防护**：`TriRuleTables` 同时预计算 CNF 素蕴含项；当总子句数超过 `160`（例如高密度异或类 `MAP` 规则）时，`use_tseitin_cnf()` 自动触发，将 `MiniCDCL` 切换为基于 `ROBDD -> 3-LUT` DAG 的 **Tseitin 辅助变量 CNF 编码**，彻底消除规则切换时的 SAT 编码膨胀。

---

## 3. Engine 1: `soup_engine` (L1-Resident Batch-SIMD Soup Census) / 引擎一：L1 驻留批处理 SIMD 随机汤普查引擎

### English
1. **Stage A — L1-Resident 8-Way Batch-SIMD Evolution (`64×64` Lanes)**:
   - Packs **8 independent `64×64` soups side-by-side** in Structure-of-Arrays (SoA) `__m512i` registers (`64 × 8 × 8B = 4 KiB` per generation plane — completely resident inside a single core's `32 KiB` L1d cache; 4-way `__m256i` on AVX2).
   - **Dynamic Lane Compaction & Instant Refill**: Periodically checks per-lane `(gen[t] ^ gen[t-2]) == 0` and clean 2-cell border masks in a single SIMD pass. Stabilized lanes immediately flush to Stage C ash extraction and refill with fresh `hashsoup` seeds while active lanes continue uninterrupted.
   - **Sound Stage B Promotion**: Any lane touching the 2-cell border or remaining active past `stage_a_max_gen` (`256`) promotes to Stage B. Conservative glider peeling is off by default (`allow_glider_peeling = false`) to preserve 100% parity with `apgmera` and `verify_results.py`.
2. **Stage B — `FastSparseGrid48` / `SparseTileGrid` Active-Tile Evolution**:
   - Evolves long-lived methuselahs, high-period oscillators, and escaping spaceships using `48×48` / `32×32` active-tile dirty tracking and the exact same compiled AVX-512/AVX2 kernel (keeping INT and `MAP` rules vectorized).
3. **Stage C — Exact 1-Cell Moore Halo Separation & `FastAshCache`**:
   - Extracts connected components under Chebyshev distance $\le 2$ (1-cell Moore halo) plus pseudo-object splitting, canonicalizes each component over **only** the D8 subgroup permitted by `RuleSpec::sym`, and resolves common ash in `~5 ns` via a bounded 2-way set-associative `FastAshCache`.

### 中文
1. **Stage A —— L1 驻留 8 路批处理 SIMD 演化（`64×64` 通道）**：
   - 采用 SoA 内存布局将 **8 个独立的 `64×64` 随机汤并排打包**进 `__m512i` 寄存器（每个演化平面仅占 `4 KiB`，完全驻留于单核 `32 KiB` L1d 缓存；AVX2 平台下为 4 路 `__m256i`）。
   - **动态通道压缩与即时补汤**：周期性在单次扫描中按通道检测 `(gen[t] ^ gen[t-2]) == 0` 与 2 格边界洁净标志。先稳定的通道立即送往 Stage C 提取灰烬并原地填充下一颗 `hashsoup` 种子，其余活跃通道不中断继续演化，彻底消除尾延迟浪费。
   - **严格健全性晋升**：触碰 2 格边界或超过 `stage_a_max_gen`（默认 `256`）仍未稳定的通道无缝移交 Stage B；为保证与 `apgmera` 及 `verify_results.py` 100% 一致，默认关闭激进滑翔机剥离（`allow_glider_peeling = false`）。
2. **Stage B —— 稀疏活跃分块网格演化（`FastSparseGrid48` / `SparseTileGrid`）**：
   - 对长寿 Methuselah、高周期振荡器与逃逸飞船采用活跃块脏标记 + P2 静默块跳过机制，并复用同一套运行时编译的 AVX-512/AVX2 规则内核，使 INT 与 `MAP` 规则在 Stage B 同样保持全向量化高速演化。
3. **Stage C —— 精确 1 格 Moore 晕环分离与 `FastAshCache`**：
   - 按切比雪夫距离 $\le 2$ 提取连通分量并拆分伪物体（Pseudo-Objects），随后仅在 `RuleSpec::sym` 允许的 D8 子群内计算规范 Wechsler `apgcode`，常见灰烬由线程局部有界 2 路组相联缓存 `FastAshCache` 在约 `5 ns` 内直接命中返回。

---

## 4. Engine 2: `ship_engine` (Hybrid Word-Parallel Lookahead + Incremental `MiniCDCL`) / 引擎二：字并行三态前瞻 + 增量 `MiniCDCL` 混合飞船引擎

### English
1. **Rule-Aware Velocity Normalization & Explicit Sheared 3×3 Predecessor Mapping**:
   - Normalizes `(dx, dy)/p` into canonical octant `0 <= dx <= dy` **only** when `RuleSpec::sym` permits the corresponding D8 transform; asymmetric `MAP` rules preserve exact target orientation by transforming the internal search rule and inverse-transforming discovered ships.
   - Precomputes explicit `(dr_k, dc_k, prev_t)` predecessor offsets in sheared front-to-back coordinates for orthogonal, diagonal (`c/4d`), and oblique (`(2,1)c/6`) velocities so bit-parallel propagation works uniformly without assuming axis-aligned `±1` rows.
2. **Level 1 — Word-Parallel `TriStateLookahead` + Zobrist Frontier Nogood Cache**:
   - Packs `W <= 61` columns across `P` phases into `uint64_t` `(may1, may0)` planes.
   - Runs fast word-parallel `BsAcTable` propagation for `B/S` rules or `tri_ac` arc-consistency for `INT`/`MAP` rules, paired with trail-based undo and a lockless atomic 2-way **Zobrist Frontier Nogood Cache** memoizing dead-end partial frontiers.
3. **Level 2 — Incremental `MiniCDCL` Escalation & Bandit Adaptive Switch**:
   - Subproblems exceeding `native_conflict_budget` escalate seamlessly to `MiniCDCL` pre-seeded with propagated tri-state units (using `prime_implicants` or Tseitin CNF).
   - A per-depth-bucket **Bandit adaptive switch** compares native vs. CDCL solve times and routes harder deep frontiers directly to `MiniCDCL` while keeping easy shallow nodes on the zero-overhead word-parallel path.
   - Adaptive widening (`--width` → `--max-width`) and work-stealing priority queues parallelize search cleanly across threads.

### 中文
1. **规则感知速度归一化与显式斜向/对角前驱映射**：
   - 仅当 `RuleSpec::sym` 真正允许对应 D8 变换时才将 `(dx, dy)/p` 规约到标准八分象限 `0 <= dx <= dy`；对于非各向同性 `MAP` 规则，引擎在内部旋转规则查找表并在输出时逆变换还原，严格保持真实方向。
   - 为正交、对角（如 `c/4d`）与任意斜飞船（如 `(2,1)c/6`）在剪切坐标系下预计算精确 9 邻域前驱偏移 `(dr_k, dc_k, prev_t)`，使字并行前瞻与 `tri_ac` 统一支持所有速度向量。
2. **第一级 —— 字并行 `TriStateLookahead` 与 Zobrist 前沿禁手缓存**：
   - 将宽度 `W <= 61`、周期 `P` 的每一行打包进 `uint64_t` `(may1, may0)` 平面，对 `B/S` 规则使用 L1 驻留 `BsAcTable`、对 INT/`MAP` 使用 `tri_ac` 执行字并行弧相容传播，结合可回退栈与无锁原子 2 路 **Zobrist 前沿禁手缓存**记忆死胡同前沿。
3. **第二级 —— 增量 `MiniCDCL` 升级与 Bandit 自适应路由**：
   - 当原生前瞻冲突次数超过 `native_conflict_budget` 时，将已传播的三态约束直接导入增量 `MiniCDCL`（自动选用素蕴含项或 Tseitin CNF）完成求解；
   - 按搜索深度分桶的 **Bandit 自适应开关**实时统计原生求解与 CDCL 耗时，自动将困难深度前沿直接路由至 `MiniCDCL`，而将绝大多数浅层简单节点保留在纳秒级字并行通道上，并配合自适应拓宽与多线程任务窃取实现高扩展性。

---

## 5. Engine 3: `react_engine` (Bit-Sliced Differential Wavefront + XOR-Delta Catalyst) / 引擎三：位切片差分波前漂移与 XOR 差分催化剂引擎

### English
1. **Bit-Sliced Differential Wavefront (`64×64` Fast & `128×128` Extended Paths)**:
   - Stores tri-state background `(bg_may1, bg_may0)` and per-generation changed masks `changed_hist[t]` directly in `uint64_t[64]` (or `Word128[128]`) row bitboards — completely eliminating `(row, col)` coordinate queues.
   - `horizon[t]` is computed via 3 shift-OR operations per active row; `changed_count` (`popcnt`) and bounding box (`tzcnt`/`lzcnt`) prune oversized perturbations in ~10 CPU ops per generation.
2. **4-Tier Zero-Sort Bitmask MRV Branching & `tri_ac` Background Consistency**:
   - Ranks `frontier_unk` cells purely via carry-save bit-ops (`unresolved with known output` → `1 unknown neighbor` → changed-neighbor density `>=3`, `2`, `1`, `0`) without sorting any lists.
   - Uses `tri_ac` (`bg_force_on`, `bg_force_off`, `bg_inconsistent`) and rolling Zobrist nogoods (`256 KiB` L2-resident per worker) plus deterministic replay-prefix work stealing.
3. **Finite Background Completion (`--complete 1`) & XOR-Delta Catalyst Mode (`--mode catalyst`)**:
   - **Background Completion**: Encodes the partial reaction bounding box + margin into `MiniCDCL` to synthesize a finite, standalone still-life background, verified in `SparseTileGrid` before emission (`--complete 0` preserves fast partial emission for `dr`/`drift` parity).
   - **Catalyst Search**: Pre-simulates the active reaction trajectory, generates all valid catalyst orientations permitted by `RuleSpec::sym`, filters placements intersecting the active halo trajectory, tracks catalyst restoration and integrity via masked XOR-delta (`(cur ^ cat_rows) & cat_halo`), supports 2-catalyst chaining over the perturbed XOR-delta halo, and verifies every candidate end-to-end in `SparseTileGrid`.

### 中文
1. **位切片差分波前核心（`64×64` 快速路径与 `128×128` 扩展路径）**：
   - 将三态背景 `(bg_may1, bg_may0)` 与各代差异掩码 `changed_hist[t]` 直接存储在行位图 `uint64_t[64]`（或 `Word128[128]`）中，彻底消除 `(row, col)` 坐标列表与堆分配。
   - 通过每活跃行 3 次移位或运算生成 `horizon[t]`，利用 `popcnt` 与 `tzcnt`/`lzcnt` 在每代约 10 条指令内完成扰动规模与包围盒剪枝。
2. **4 级零排序位掩码 MRV 分支与 `tri_ac` 背景一致性**：
   - 利用进位保留位运算对未知前沿细胞做 4 级 MRV 优先级划分（已知输出待定背景 → 仅剩 1 个未知邻居 → 按邻域变化数 `>=3, 2, 1, 0` 分级），全程零排序。
   - 结合 `tri_ac` 静物一致性传播、每工作线程 `256 KiB` L2 驻留 Zobrist 禁手缓存，以及可重放前缀的无锁工作窃取实现高速并行搜索。
3. **有限背景自动补全（`--complete 1`）与 XOR 差分催化剂搜索（`--mode catalyst`）**：
   - **背景补全**：利用 `MiniCDCL` 在带边距网格内将局部反应补全为有限可独立演化的完整静物背景，并通过 `SparseTileGrid` 独立验证后输出（`--complete 0` 用于与 `dr`/`drift` 做同等局部输出速率对比）；
   - **催化剂模式**：预计算活跃反应轨迹与晕环并集，按 `RuleSpec::sym` 生成所有合法催化剂朝向，利用掩码 XOR 差分 `(cur ^ cat_rows) & cat_halo` 实时追踪催化剂恢复与扰动消散，并支持在单催化剂修改波前上扩展双催化剂组合，最终全部在无界 `SparseTileGrid` 中验证通过。
