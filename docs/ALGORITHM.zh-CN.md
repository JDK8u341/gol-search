# `golx` 混合多规则搜索与 CUDA GPU 算法架构深度解析

[English](ALGORITHM.md) | **简体中文** · [返回 README](../README.zh-CN.md)

---

## 1. 架构理念：两层实用混合设计

现有的最先进生命游戏搜索工具通常各擅胜场，但往往在编译期写死为 `B3/S23`，或在切换规则时依赖繁琐的代码生成与重编译流程（如 `mkparams.py` / `recompile.sh`）：
- `apgmera`（`apgluxe`）以单汤分块方式演化（`avxlife` / `lifetree`），每次切换规则都需要重新编译；
- `ikpx2` 将前瞻搜索树的每个节点直接交给重量级 SAT 求解器（`kissat`/`cadical`），即使在大量局部约束极简的浅层节点上也承受高昂的 CNF 编码与求解器开销；
- `dr` / `drift` 依赖坐标列表或标量网格维护工作队列，且默认不将局部背景自动补全为可独立运行的有限静物。

`golx` 通过**两层混合架构**突破上述瓶颈：
1. **共享多规则编译与位切片代数层（`rules/`、`core/`、`solver/`、`cuda/`）**：在**运行时一次性**将任意 `B/S`、Hensel INT、Golly `MAP` 或 128 位十六进制规则编译为硬件原生的 AVX-512 / AVX2 / 标量位切片电路、CUDA PTX `lop3.b32` 设备执行计划（`GpuRulePlan`）、惰性 $O(3^9)$ 三态弧相容查表（`tri_ac`）以及素蕴含项 / Tseitin CNF 编码器；
2. **四大专用搜索引擎（`engines/`）**：针对随机汤普查（`soup_engine`）、飞船搜索（`ship_engine`）、局部反应/催化剂搜索（`react_engine`）与滑翔机枪搜索（`gun_engine`）分别构建专属核心数据结构与剪枝策略，并在未启用 CUDA 或运行时无 GPU 时无缝回退至 CPU 执行。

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

## 3. 通用 CUDA GPU 多规则加速架构（`cuda/`）

### 3.1 `GpuRulePlan` 与纯 C++20 头文件边界
`include/golx/cuda/*.hpp`（`gpu_rule_plan.hpp`、`soup_cuda.hpp`、`catalyst_cuda.hpp`、`gun_cuda.hpp`）严格保持为**纯 C++20 头文件**（零 `<cuda_runtime.h>` 依赖），确保在 `-DGOLX_ENABLE_CUDA=ON` 与 `OFF` 下均可无缝编译；当禁用 CUDA 或运行时无可用 GPU 时，`is_cuda_available()` 返回 `false`，引擎自动回退至 CPU。

`build_gpu_rule_plan()`（`src/cuda/gpu_rule_plan.cpp`）将 `CompiledRule` 编译为 4 字节对齐的轻量设备计划 `GpuRulePlan`，支持全部五档执行路径（`GpuRuleTier`）：
- **`B3S23Fast`**：硬件 PTX `lop3.b32` 3:2 进位保留加法器（`eval_b3s23_word`），零共享内存寄存器开销；
- **`TotalisticBS`**：8 邻域 CSA 计数器 `(s3, s2, s1, s0)` + 无分支 8 位 `birth_mask`/`surv_mask` 多路选择（`eval_totalistic_word`）；
- **`IntPatch` 与 `Robdd3Lut`**：将 `CompiledRule::exec_ops()`（上限 `kMaxGpuOps = 256`、`kMaxGpuRegs = 32`，其中寄存器 `0..8` 对应 `se..nw, c`，`9..31` 为临时寄存器）编译为 `GpuLut3Op` 序列，通过按步幅编译期特化的 `__noinline__` 执行器（`eval_ops_word_dyn_t<128|256>`）求值，内置 `0xCA` MUX 快速路径与覆盖全部常见 ROBDD/INT 操作码的单周期硬件 `lop3.b32` 分发（任意罕见 `imm8` 走无分支 7 条 `lop3` 回退），并在 `lut[0] == 0` 时启用字级与行级全零跳过；
- **`Lut512Fallback`**：当 `exec_ops.size() > 256` 或 `exec_num_regs > 32` 时自动退化为基于 `plan.lut_words[16]`（512 位真值表）的零溢出查表。

### 3.2 CUDA 规则执行与共享内存布局（`gpu_kernels_common.cuh`）
- **32 位 SIMT 字并行步进**：GPU 内核统一按 32 位 `uint32_t` 字组织行数据（64 列使用 `uint2`、128 列使用 `uint4`、256 列使用双 `uint4`、512 列使用 16 字流式行），利用 `__funnelshift_r` / `__funnelshift_l` 处理跨字水平进位，并结合 warp 洗牌（`__shfl_up_sync` / `__shfl_down_sync`）完成相邻行交换。
- 对各向同性规则，编译器按正方形的 8 种对称变换，将 256 种邻居排列归为 51 类。每类分别存储中心为死或活的输出。CPU SIMD 和 CUDA 共用同一份位运算逻辑。编译阶段枚举 512 种输入，只有输出与规则真值表逐项一致才选用更短的计算路径。tLife 可在 Life 结果上修正少量邻域，部分半爆炸规则可按邻居数、相邻关系和奇偶性直接计算。
- 通用指令解释器按 `reg * Stride + tid` 访问共享内存，使同一 warp 读取同一寄存器时落到不同的 bank。寄存器溢出还取决于内核、编译器和 GPU 型号。
- **GPU 多块 FIPS 180-4 SHA-256 `hashsoup` 与 `splitmix64`**：`gpu_kernels_common.cuh` 完整实现支持任意长度前缀（含 `prefix.size() + digits >= 56` 多块填充）的设备端 SHA-256 `hashsoup`，并与 CPU 的 `C1`、`D2_*`、`C2_*`、`D4_*`、`D8_*`、`10x10`、`D2_x` 及 `C2_2`（`l_` 前缀）对齐细节逐比特等价；仅对极少数条带/膨胀对称性（`8x32`、`i*` 或超长前缀 `> 1024 B`）回退至主机端上传种子。

---

## 4. 引擎一：`soup_engine`（CPU SIMD 与双缓冲异步 GPU 混合管线）

### 4.1 CPU 批处理 SIMD 路径（`--backend cpu`）
1. **Stage A —— L1 驻留 8 路批处理 SIMD（`64×64`）**：采用 SoA 布局将 8 个独立 `64×64` 汤并排打包进 `__m512i`（每平面 `4 KiB`，全驻留于 `32 KiB` L1d；AVX2 下为 4 路 `__m256i`）。先稳定的通道即时刷新至 Stage C 并原地补汤。
2. **Stage B —— `FastSparseGrid24` / `FastSparseGrid48` / `SparseTileGrid`**：采用 AVX-512/AVX2 `Tile24`（`rim_wm` 预唤醒、`glider_ray` 清理）与活跃块脏标记跳过机制，确保 INT 与 `MAP` 规则在 Stage B 同样保持全向量化演化。
3. **Stage C —— Moore 晕环分离与 `FastAshCache`**：通过切比雪夫距离 $\le 2$ 位板泛洪分离连通分量并拆分伪物体，在 `RuleSpec::sym` 允许的 D8 子群内编码规范 `apgcode`，常见灰烬由 `FastAshCache` 在约 `5 ns` 内命中。

### 4.2 四级持久化工作窃取 GPU+CPU 混合管线（`--gpu` / `--backend gpu`）
1. **持久化锁页双缓冲上下文（`PipelineWorkspace`）**：每次搜索仅初始化一次双非阻塞 CUDA 流与 `cudaHostAlloc` 锁页缓冲区（快速规则每批 `16,384` 颗汤，`Robdd3Lut` 每批 `1,024` 颗），使批次 `k` 的 GPU 演化与批次 `k - 1` 的多线程 CPU 收尾完全异步重叠。
2. **Stage A（`64×64` 单 Warp 负责 1 汤，每块 4 Warp）**：
   - 严格先检查 2 格边界 `border` 再检查 `p2_eq`，并在 `p2_eq && !border && gen >= 4` 时执行 **`p1 == p3` 奇偶相位判别**（修复了 `--gpu-baseline` 原型遗漏奇相位检查的缺陷）；
   - 直接在共享内存中完成**精确 8 类常见灰烬 GPU 原位剥离**（方块、闪烁器、蜂巢、面包、小船、浴缸、帆船、池塘，经 `build_gpu_ash_strip_plan` 按当前规则合法性验证），被完全剥离或灭绝的空汤仅原子累加计数，实现 **0 字节 D2H 回传**。
3. **Stage B（`128×128`，128 线程/块）与 Stage B2（`256×256`，256 线程/块）—— Warp-Shuffle 全寄存器驻留**：
   - 将整张 `cur` 与 `p1` 网格常驻线程寄存器（每线程 1 行），通过 warp 内 `__shfl_up/down_sync` 与极小双缓冲 `s_halo`（`128 B` / `512 B`）交换上下行；将 `s_halo` 发布与乒乓 `atomicOr` 标志规约融合，使每 2 代的 `__syncthreads()` 同步屏障减半（由 4 次降至 2 次），并通过持久化工作窃取（`next_b` / `next_b2`）彻底消除长寿命玛士撒拉造成的尾波负载不均。
   - **确定性多飞船边缘剥离与无缝 CPU 移交**：每 8 代剥离经 `build_gpu_ship_peel_table` 规则校验的向外飞船（`<= 6×6`，单汤至多 `24` 艘），并每 4 代执行光速象限射线净空校验。`128×128` 触边溢出时携带已剥离飞船晋升至 `256×256`；若 `128×128` 发生射线冲突中止，则将精确未剥离的 Stage A 快照（`n_peeled = 0`）无损晋升至更宽敞的 `256×256`；`B3/S23` 移交 CPU 时将已干净剥离的滑翔机直接注入 `FastSparseGrid24`，零近似且免重演。
   - **32 槽 8 代步长 128 位网格哈希周期检测 + 最小人口相位寻优**：在 GPU 端直接捕获 `p > 2` 有限振荡器（覆盖 `p = 3, 4, 5, 6, 8, 10, 12, 14, 15, 16, 20, 24, 30, 32, ...`）并自动步进至单周期内人口最少的规范相位后移交。
4. **Stage B3（`512×512`，128 线程/块，`max_gen <= 2048`）与四级 GPU 灰烬周期筛查器（`64² → 128² → 256² → 512²`）**：
   - 当 `max_gen <= 2048` 时，触及 256 × 256 边界的汤可晋升到 512 × 512。未解决的任务仍会交给 CPU。去重后的灰烬由 GPU 分级筛查，CPU 负责其余的周期检测与编码。
   - 对能放进单个小位图的灰烬，CPU 最多保留前 12 代以识别短周期。遇到边界会从原始状态重新做无界模拟。坐标缓存只复用原有哈希的单项贡献。

<a id="qualified-soup-paths"></a>

### 4.3 V14、V15 已验证的可选优化路径

[基准报告](BENCHMARKS.zh-CN.md#qualified-t4)中的 Linux CUDA 性能配置组合多项独立优化，由实际编译的规则、来源类型、CPU 特性、管线拓扑与边界选择是否适用，原有路径全部保留。普通默认行为不变；配置脚本只填充已记录的共同环境变量，不覆盖显式值。

- **B3/S23 设备常驻稀疏续演**（`src/cuda/resident24/`、`GOLX_GPU_RESIDENT24`）：设备原地稀疏行使用版本化输入、保持原生队列顺序，四代光锥精确，两相位为当前偶相及前一奇相。边界脏标记、种群历史、首个应触发的剥离/射线/组件/终止事件及飞船轨迹均随已接受的检查点传递。真正 B256 提升的 producer-prefix 与原始 CPU64 两相位准入共享原有槽分配器，但来源不同。CPU 协助仅执行独立任务。丢回包、容量不足或不受支持时回退至最后权威状态，不重复已接受的工作。见 [传输及首事件测试](../tests/resident24_batch/README.zh-CN.md)、[双来源回放](../tests/resident24_joint/README.zh-CN.md)、[混合丢包/上限测试](../tests/resident24_mixed/README.zh-CN.md)。
- **规则限定优化**：终端编队必须通过完整 LUT 匹配、未来轨迹独立证书；中心轨道稀疏 CPU 路径和 16×16 CUDA 稀疏扩展针对完整匹配的 INT 规则，保留原八代观测及原生回退。V15 [相位查表](soup-phase-atlas.zh-CN.md)仅依据规则穷举有界掩码；通过完整归一化相位、编译 LUT 及规则对称性精确选择编码，不使用汤种子。[双队列 CLI 策略](SOUP_CLI_PREPROBE_TWO_QUEUES.zh-CN.md)仅在管线确实只有两个 producer stream 的拓扑上适用，并保持原计时范围。不强制其他命令的 CUDA 全局队列设置，也不覆盖用户配置。
- **三项正确性修正**（历史性能对照两侧相同）：灰烬缓存只有在实际独立周期及轨迹认证后才记录运动包络，不从整个对象 P2 稳定推导局部包络（[说明](ash-motion-envelope-correctness.zh-CN.md)）。两项有界证书分离分别针对一个静止 P3 核与独立静物伴随（[P3](P3_STATIONARY_COMPANIONS.zh-CN.md)），以及各静止组分真正周期是母对象的真因子、LCM 等于混合周期母对象且各相位独立并集精确一致的情形（[混合周期](JOINT_CLOCK_CENSUS.zh-CN.md)）。所有获准分离的组分每相位必须重现原图案，且各周期组分在原坐标处闭合。其他标签（包括普通 P2 复合对象）仍沿用原分类约定，并非通用伪对象分离器或全局调度确定性定理。

不对未获验证的路径声称速度提升。T4 在收集计时之前先验证真实完整原始输入与未见输入、两相位及原生首事件、拒绝/丢回包事务和显式开关覆盖；只编译或 CPU 模拟不等于实际 GPU 执行。

---

### 4.3 INT 飞船、反应及滑翔机枪搜索

- `ship` 在每个待处理行记录发生变化的列。正交和对角速度只重新检查可能受影响的邻域，斜向速度保留整行检查。直行且宽度不超过 60 时，额外的边界位可装进 64 位整数，可直接取连续三位。
- `react` 的 drifter 模式用三个三进制格子表示一段行，三行组合得到 19,683 种邻域。紧凑表由原有约束表生成，保存允许的输出以及待定背景中必须赋值的格子。测试穷举全部有效状态及无解边界。
- `gun` 逐批筛查，CPU 按来源索引汇总复核结果。间隔 16 代的第二次复核只有在轨迹完整匹配且全部待查周期都不满足必要条件时才可跳过。

## 5. 引擎二：`ship_engine`（字并行三态前瞻 + 增量 `MiniCDCL` + `P` 相位斜向续搜）

1. **规则感知速度归一化与显式剪切前驱映射**：仅当 `RuleSpec::sym` 允许对应 D8 变换时才规约 `(dx, dy)/p`，非各向同性 `MAP` 规则内部旋转规则表并在输出时逆变换；为正交、对角（`c/4d`）与斜飞船（`(2,1)c/6`）预计算剪切坐标系 9 邻域前驱偏移 `(dr_k, dc_k, prev_t)`。
2. **第一级 —— 字并行 `TriStateLookahead` 与 Zobrist 前沿禁手缓存**：将 `W <= 61` 列打包进 `uint64_t` `(may1, may0)` 平面，执行字并行 `BsAcTable` / `tri_ac` 弧相容传播，结合可回退栈与无锁 2 路 Zobrist 禁手缓存。
3. **第二级 —— 增量 `MiniCDCL` 升级、Bandit 路由与有界宽分支**：超限冲突节点升级至 `MiniCDCL`；按深度分桶的 Bandit 开关自适应选择原生前瞻或 CDCL；宽宽度搜索（`cur_width >= 12 && max_solutions > 0`）启用 `wide_mode` 有界分支（`max_children = 4`，最深优先）并设置 `wide_capped` 标记以防误报 `exhausted`。
4. **精确 `P` 相位斜向局部种子导入与最佳局部追踪（`seed_from_initial_partials`）**：
   - 在 `SparseTileGrid` 上对输入 RLE 精确前向演化 `P` 步取得全部 `0..P-1` 相位，统一以所有 `P` 个相位的最前端坐标定位 `y0` / `(sx0, sy0)`（彻底修复 `(2,1)c/6` 中 `t > 0` 相位超前于 `t = 0` 导致 `r = -1` 立即 `UNSAT` 的缺陷），并计算全相位 `[min_c_all .. max_c_all]` 居中偏移；
   - 针对未完成局部（如 `almost.rle`），定位最早相位失配行 `min_r_err` 与因果安全前沿深度 `causal_safe_depth`，回退选取可在 `TriStateLookahead` 中干净传播的最深前缀 `d`（并自动尝试保持规则不变的 D8 朝向）；
   - 实时记录 `best_partial_depth` 与 `best_partial_rle`（`--partial-out` / `--show-partials`），同时保持 `--json` 仅输出已完成飞船记录以兼容 `verify_results.py`。

---

## 6. 引擎三：`react_engine`（位切片差分波前漂移 + GPU 批处理催化剂）

1. **位切片差分波前核心（`64×64` 与 `128×128` 路径）**：用 `uint64_t[64]` / `Word128[128]` 位图直接存储三态背景与 `changed_hist[t]`，通过 3 次移位或与 `popcnt`/`tzcnt`/`lzcnt` 完成每代扩展与剪枝。
2. **4 级零排序位掩码 MRV 分支与 `RuleAccel` / `tri_ac`**：通过进位保留位运算对未知前沿分级，结合字并行 `RuleAccel`、`tri_ac`、`256 KiB` Zobrist 禁手缓存与可重放前缀工作窃取并行搜索。
3. **有限背景补全（`--complete 1`）与 GPU 批处理催化剂筛选（`--mode catalyst --gpu`）**：
   - `--complete 1` 将局部反应框编码进 `MiniCDCL` 合成独立静物背景并在 `SparseTileGrid` 验证；
   - 在 `--mode catalyst --gpu` 下，`catalyst_cuda.cu`（`catalyst_warp_kernel`）将 1-催化剂与 2-催化剂候选批次（`>= 64` 个候选）调度至 `64×64` 单 warp 负责 1 候选的 GPU 核，执行与 CPU 完全一致的 2 格边界、包围盒及掩码 XOR 差分 `(cur ^ cat_rows) & cat_halo` 恢复检测，并按严格递增候选索引返回结果交由主机 `SparseTileGrid` 复核，保证 **100% 确定性等价**。

---

## 7. 引擎四：`gun_engine`（CPU 与 GPU 滑翔机/飞船枪搜索与零误报校验）

### 7.1 候选生成（`--mode soup` 与 `--mode reaction`）
- **`--mode soup`**：在 `16×16`（或 `--size WxH`，`1 <= W, H <= 48`）区域生成 Catagolue `hashsoup` 或 `splitmix64` 伪随机汤（支持 `C1` 与 `D2_+1`、`D4_+1` 等对称群）。
- **`--mode reaction`**：需通过 `--input <file.rle>` 指定活跃核心。在 `64×64` 上预演化活跃轨迹（上限 `min(max(screen_gen, 64), 256)` 代）并计算晕环膨胀并集，按指定对称性（`C1`、`D2_+1`、`D2_+2`、`C2_1`、`C2_2`、`C2_4`）遍历摆放 `--catalysts` 库或内置**规则动态过滤目录**（先用 `step(pat, rule) == pat` 筛选当前规则下合法的常见小静物，再补充系统性 `1..4`-格微扰团簇）。

### 7.2 高召回三级 GPU / CPU 筛选管线（`gun_cuda.cu` + `gun_engine.cpp`）
- CPU（`screen_single_64x64_cpu`）在 `64×64` 上演化至 `screen_gen`（默认 `512`）进行筛选；GPU 筛选器（`gun_cuda.cu`）则运行**三级 `64² → 128² → 256²` 持久化管线**（`gun_stage_a_kernel`、`gun_stage_b_kernel`、`gun_stage_b2_256_kernel`），结合精确 128 位网格哈希周期检测与保守边缘飞船剥离/活性判定，在设备端**额外剔除 30x–55x 的非枪假阳性**（灭绝、`p <= 2` 与 `p > 2` 有限周期及有限爆炸稳定态），同时保证 **100% 召回率**与 CPU **完全一致的最终验证枪集合**。
- 筛出的候选直接交由多线程 CPU `extract_and_verify_gun` 精确提取验证，最终输出按 `(source_index, apgcode)` 确定性排序并按规范 `apgcode` 去重。

### 7.3 零误报 3 周期与向外多飞船无碰撞校验不变量
每条产出的枪记录（以及 `golx verify --gun` 与 `tests/verify_results.py --mode gun`）均严格强制执行以下数学校验：
1. **核心剥离与相位前移**：调用 `strip_outward_ships` 剥离向外逃逸飞船以分离核心 $C_0$；针对 L 形核心，在保持发射周期不变的前提下将起始相位前移 $P_g$ 的整数倍（至多 $4 P_g$），确保首批发射飞船离开 $C_0$ 包围盒。
2. **静止周期核心与最小周期性**：对全部 $k \in \{1, 2, 3\}$ 满足 $|G_t| > 0$（$1 \le t \le 3 P_g$）、$C_0 \subseteq G_{k P_g}$、$\text{dist}_{\infty}(C_0, G_{k P_g} \setminus C_0) > 2$，且不存在更小周期 $1 \le t < P_g$ 同时在 $t$ 与 $2t$ 满足核心与 2 格晕环复现条件。
3. **向外纯飞船流与两两多飞船防碰撞检查**：将 $S_1 = G_{P_g} \setminus C_0 \neq \emptyset$ 按 Moore 晕环（切比雪夫 $\le 2$）拆分为若干连通分量，**每个分量**均须为独立验证的纯周期飞船（$(dx_s, dy_s) \neq (0, 0)$）且沿前向射线完全越过 $C_0$ 包围盒；若单周期发射多艘飞船，任意两艘具有非零相对速度 $(dx_A P_B - dx_B P_A, dy_A P_B - dy_B P_A) \neq (0, 0)$ 的飞船必须沿分离轴保持 $> 3$ 格的前向净距，防止 $k \ge 4$ 时发生追尾碰撞。
4. **流可加性与 3 周期精确不交性**：独立演化发射流 $F^{P_g}(S_1)$ 与 $F^{2 P_g}(S_1)$ 不得侵入 $C_0$ 及其 2 格晕环，且严格满足 $(G_{2 P_g} \setminus C_0) \setminus F^{P_g}(S_1) == S_1$ 与 $G_{3 P_g} \setminus C_0 == F^{2 P_g}(S_1) \sqcup F^{P_g}(S_1) \sqcup S_1$。


### 7.4 已验证的可选筛选与验证加速

已验证配置结合精确的固定探测及宽域见证、自适应行处理、有界紧凑运动见证、飞行及混合飞行证明、反应检查点及流式拼接复用。依据规则、几何、已证明的重复或无碰撞条件选择路径；不在见证适用域内的候选进入原有验证流程。不改变最终三周期、向外分离的接受条件或候选穷尽条件。Linux 可选[串行 CLI 队列策略](GUN_CLI_SINGLE_QUEUE.zh-CN.md)仅适用已证明的单 stream 枪随机汤路径（不适用 B3/S23 fast 的重叠流水线、反应模式、进度输出、限时或显式环境覆盖命令）。该策略下冷启动驱动初始化计入记录中的引擎计时。参阅[原始计数、精确输出及实测加速](BENCHMARKS.zh-CN.md#qualified-t4)；历史物理测试不能证明对所有设备都加速。
