# `golx`（`gol_search`）——多规则高性能细胞自动机通用搜索套件（CPU SIMD + CUDA GPU）

[English](README.md) | **简体中文**

---

## 1. 项目概述

`golx` 是一套面向生命游戏社区的生产级 C++20 / CUDA 多规则细胞自动机通用搜索工具与基础库，原生支持康威生命游戏（`B3/S23`）、任意外全同（Outer-Totalistic `B.../S...`）规则、完整 Hensel **各向同性非全同（INT）**规则（覆盖邻域数 `0..8` 的全部 102 个各向同性轨道类）、Golly **512 项 3×3 Moore 邻域（`MAP`）**规则及 **128 位十六进制 LUT**——全部在**运行时即时编译，无需重新编译二进制程序**，同时支持 **CPU（AVX-512 / AVX2 / 标量）**与 **NVIDIA CUDA GPU（`-DGOLX_ENABLE_CUDA=ON`）**。

`golx` 采用**两层混合架构**：
1. **共享多规则编译、位切片代数与 CUDA 层（`rules/` + `core/` + `solver/` + `cuda/`）**：运行时三层 SIMD 内核合成器（`B3S23Fast`、`TotalisticBS`、`IntPatch` / `Robdd3Lut`）、通用 PTX `lop3.b32` 设备计划 `GpuRulePlan`（按步幅编译期特化的零溢出无 bank 冲突动态共享内存寄存器文件、Ada 架构 100 KiB 共享内存偏好配置与 `Lut512Fallback`）、惰性 `262K` 项 $O(3^9)$ 三态弧相容查表（`TriRuleTables::tri_ac`）、素蕴含项 / Tseitin-CNF 编码器、`BatchGrid8x64`、`SparseTileGrid` 与 `MiniCDCL`。
2. **四大专用混合搜索引擎（`engines/`）**：
   - **`golx soup`**（对标 `apgsearch`/`apgmera`）：L1 驻留 8 路 AVX-512 / 4 路 AVX2 批处理 SIMD 随机汤演化、`FastSparseGrid24`/`48`、精确 1 格 Moore 晕环分离、`FastAshCache`、Catagolue `hashsoup` 完全兼容，以及**四级（`64² → 128² → 256² → 512²`）持久化工作窃取 CUDA GPU+CPU 极限异步管线**（`--gpu`、`--backend gpu|auto`、`--gpu-baseline`），集成 warp-shuffle 全寄存器驻留 `128²`/`256²` 内核、确定性多飞船边缘剥离与 `FastSparseGrid24` 无缝移交、GPU 8 类常见灰烬剥离、128 位网格哈希周期检测及四级 GPU 灰烬周期/静物直通筛查器，完整支持 `B/S`、全部 102 类 `INT`、`MAP` 与 `128-hex` 规则并支持自动无感回退 CPU。
   - **`golx ship`**（对标 `ikpx2`）：字并行 `TriStateLookahead` 求解器，支持显式斜向/对角剪切 3×3 前驱坐标映射、精确 `P` 相位斜向局部续搜（`almost.rle` / Sir Robin 恢复）、无锁 Zobrist 前沿禁手缓存、自适应宽度扩展、增量 `MiniCDCL` 升级、Bandit 自适应路由以及最佳局部导出（`--partial-out`、`--show-partials`）。
   - **`golx react`**（对标 `dr`/`drift`）：位切片差分波前漂移引擎（`64×64` 与 `128×128`）、字并行三值规则加速器 `RuleAccel`、4 级零排序位掩码 MRV 分支、经典 `dr` / `drift.cfg` / RLE / LifeHistory 解析、`MiniCDCL` 有限静物背景补全（`--complete 1`），以及 **CPU + GPU 批处理 XOR 差分催化剂搜索**（`--mode catalyst --gpu`）。
   - **`golx gun`**：高性能 **CPU 与 CUDA GPU 周期滑翔机/飞船枪搜索引擎**，同时提供 `--mode soup`（`hashsoup` 或 `splitmix64`）与 `--mode reaction`（活跃核心 + 自定义催化剂库或规则过滤微扰目录），并配备**零误报 3 周期 + 向外多飞船校验器**（`golx verify --gun` 与 `tests/verify_results.py --mode gun`）。

---

## 2. 核心特性

| 能力 | 说明 |
| :--- | :--- |
| **运行时多规则 CPU + GPU 编译器** | 运行时解析 `B/S`、INT（全部 102 个 Hensel 类）、Golly `MAP...` 及 128 位十六进制 LUT，免重编译生成 AVX-512 / AVX2 / 标量与 CUDA PTX `lop3.b32`（`GpuRulePlan`）内核。 |
| **无感 CUDA 加速与 CPU 回退** | `--gpu` 与 `--backend <cpu|gpu|auto>` 加速 `soup`、`gun` 与 `react --mode catalyst`；支持 `-DGOLX_ENABLE_CUDA=OFF` 编译及运行时无 GPU 自动回退 CPU（`drifter` 与 `ship` 原生运行于 CPU）。 |
| **滑翔机枪搜索与严格防误报校验** | `golx gun`（`--mode soup` 与 `--mode reaction`）在 `B3/S23`、`INT`、`MAP` 与 `128-hex` 下发现经严格验证的周期枪；`golx verify --gun` 与 `tests/verify_results.py --mode gun` 强制验证 3 周期流可加性与向外多飞船无碰撞净空。 |
| **独立规则验证与严格双语文档** | 独立零依赖 Python 验证器（`tests/verify_results.py`）校验 `soup`、`ship`、`react`、`gun` 以及严格成对的中英文 `.md` 规范（`--check-repo`）。 |

---

## 3. 编译与构建说明

### 3.1 Linux / WSL2 Ubuntu 22.04

前置依赖：支持 C++20 的 `g++ >= 11`（或 `clang++ >= 14`）、`cmake >= 3.20`、`ninja`（或 `make`）、`python3 >= 3.10`、`git`，可选 NVIDIA CUDA Toolkit（`nvcc >= 12`）。

```bash
# 1. 在 Linux / WSL2 Ubuntu 22.04 中进入项目根目录
cd /path/to/gol_search

# 2. 配置并编译纯 CPU Release 二进制（build/golx）与测试程序
bash scripts/build.sh -DGOLX_ENABLE_CUDA=OFF

# 或启用 CUDA GPU 加速编译（默认架构 SM 75;80;86;89）：
bash scripts/build.sh -DGOLX_ENABLE_CUDA=ON

# 3. 运行 C++ 单元与集成测试（可用测试目标取决于构建配置）
ctest --test-dir build --output-on-failure

# 4. 运行独立 Python 验证器自检与仓库双语/洁净度检查
python3 tests/verify_results.py --self-test
python3 tests/verify_results.py --check-repo
```

### 3.2 Windows 原生构建（LLVM Clang + Ninja + 可选 CUDA）

`golx` 不依赖任何 Linux/POSIX 系统调用，可直接编译为 **Windows 原生 x64 可执行文件（`build_win\golx.exe`）**，在运行时自动启用完整 AVX-512 / AVX2 / BMI2 SIMD 分发与可选 NVIDIA CUDA GPU 加速。

> **Windows 推荐编译器**：建议使用 **LLVM Clang（`clang++`）**（`build.ps1` 会自动配合 VS Build Tools `vcvars64.bat`/`cl.exe` 为 `nvcc` 提供主机编译器）或 **MSYS2 / MinGW-w64（`g++` / `clang++`）**。

**一键 PowerShell 构建脚本（`scripts/build.ps1`）：**
```powershell
# 启用 CUDA 的 Windows 原生构建（已安装 NVIDIA CUDA Toolkit 时推荐）
.\scripts\build.ps1 -BuildDir build_win -ExtraCmakeArgs "-DGOLX_ENABLE_CUDA=ON"
ctest --test-dir build_win --output-on-failure

# 纯 CPU Windows 原生构建（零 CUDA 依赖）
.\scripts\build.ps1 -BuildDir build_win_cpu -ExtraCmakeArgs "-DGOLX_ENABLE_CUDA=OFF"
ctest --test-dir build_win_cpu --output-on-failure

.\build_win\golx.exe rule-info --rule B3/S23
```

---

## 4. 快速上手与命令行指南

*（在 Windows 原生环境下，将下方示例中的 `./build/golx` 替换为 `.\build_win\golx.exe` 即可。）*

### 4.1 `golx rule-info` 与 `golx bench` —— 规则检查与微基准测试

```bash
# 检查康威生命游戏、INT 规则（tlife）与 Golly MAP 规则
./build/golx rule-info --rule B3/S23
./build/golx rule-info --rule B3/S2-i34q
./build/golx rule-info --rule MAPARYXfhZofugWaH7oaIDogBZofuhogOiAaIDogIAAgAAWaH7oaIDogGiA6ICAAIAAaIDogIAAgACAAIAAAAAAAA

# 测试规则编译耗时、惰性 O(3^9) tri_ac 构建耗时与 BatchGrid8x64 吞吐量
./build/golx bench --rule B3/S23 --threads 1 --soups 8192 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256
```

### 4.2 `golx soup` —— 随机汤普查（CPU SIMD 与 CUDA GPU）

```bash
# CPU 多线程 B3/S23 C1 Catagolue hashsoup 普查
./build/golx soup --rule B3/S23 -n 100000 -s golx_demo_ --sym C1 --threads 8 --json soup_b3s23.json

# CUDA GPU 加速随机汤普查（支持 B3/S23、INT、MAP 与 128-hex；无 GPU 时自动回退 CPU）
./build/golx soup --rule B3/S2-i34q -n 50000 -s tlife_demo_ --sym C1 --gpu --threads 8 --json soup_tlife_gpu.json
./build/golx soup --rule B2e3-jnqr8/S234cijrty -n 2000 --max-gen 1000 --backend auto --threads 8 --json soup_semiexp.json

# 独立校验采样随机汤与所有 apgcode
python3 tests/verify_results.py --mode soup --input soup_tlife_gpu.json
```

主要参数：`--rule <R>`、`-n/--soups <N>`、`-s/--seed <str>`、`--sym <C1|D2_+1|D4_+1|...>`、`--max-gen <N>`（默认 `25000`）、`--stage-a-gen <N>`（默认 `256`）、`--threads <N>`、`--use-hashsoup <0|1>`、`--sample-count <K>`（默认 `100`）、`--gpu`、`--gpu-baseline`、`--backend <cpu|gpu|auto>`（默认 `cpu`）、`--json <path>`、`--out <path>`。

### 4.3 `golx ship` —— 飞船与斜飞船搜索

```bash
# 在 B3/S23 中搜索 c/3 正交偶对称飞船（Turtle）
./build/golx ship --rule B3/S23 -v c/3 --sym even -w 6 -x 8 --threads 4 --max-solutions 1 --json ship_c3.json

# 搜索 (2,1)c/6 骑士船，或从斜向局部 RLE 续搜并导出最深局部前沿
./build/golx ship --rule B3/S23 -v "(2,1)c/6" --sym c1 -w 6 -x 10 --threads 8 --max-time 30 \
  --show-partials --partial-out best_partial.rle --json ship_knight.json
./build/golx ship --rule B3/S23 -v "(-1,-2)c/6" --sym c1 -w 2 -x 30 --threads 4 almost.rle --partial-out resumed.rle

# 独立验证所有搜索到的飞船
python3 tests/verify_results.py --mode ship --input ship_c3.json
```

主要参数：`--rule <R>`、`-v/--velocity <c/3|c/4d|(2,1)c/6>`、`--sym <c1|even|odd|gutter|diag>`、`-w/--width <W>`、`-x/--max-width <Wmax>`、`-l/--lookahead <L>`、`-j/--jumpahead <J>`、`--native-budget <N>`、`--exhaustive-wide`（在宽度 `>= 12` 阶段禁用启发式分支上限）、`--max-solutions <K>`、`--max-time <sec>`、`--threads <N>`、`--seed <S>`、`--partial-out <path>`（保存最佳局部 RLE，若扩展名为 `*.json`/`*.jsonl` 则写入 JSON 元数据）、`--show-partials`、`--progress-stream`、`--json <path>`（严格仅输出已完成的 `"type":"ship"` 记录），以及可选位置参数 `[partial.rle ...]`。

*斜向局部续搜与扩展性说明*：`ship_engine` 已实现基于精确 `P` 相位 `SparseTileGrid` 前向模拟的斜向局部导入与续搜（在 `tests/test_engines.cpp` 中经 Sir Robin `p=6 (1,2) pop=293` 与 `almost.rle` 永久回归验证）。在窄/中宽度搜索（`c/3`、`c/4d`、`c/5` 及较窄 `(2,1)c/6` `w=6..9`）中 `golx ship` 相对 `ikpx2` 具备显著优势，而随着斜向 `(2,1)c/6` 宽度继续增加，加速幅度会因全局 SAT 耦合增强而收窄。

### 4.4 `golx react` —— 局部反应、振荡器与催化剂搜索

```bash
# 从 drift.cfg 运行微扰漂移搜索（开启 MiniCDCL 有限静物背景补全）
./build/golx react --rule B3/S23 --mode drifter --input baselines/drift/drift/examples/stillater.cfg \
  --complete 1 --max-outcomes 10 --threads 4 --json react_drifter.json

# 催化剂摆放搜索（支持 --gpu / --backend gpu|auto 启用 CUDA 批处理筛选）
./build/golx react --rule B3/S23 --mode catalyst --input glider.rle --catalysts catalysts.rle \
  --max-gen 64 --max-restore-gen 40 --max-outcomes 16 --gpu --threads 4 --json react_cat.json

# 独立校验产出结果
python3 tests/verify_results.py --mode react --strict-complete --input react_drifter.json
python3 tests/verify_results.py --mode react --catalyst --strict-complete --input react_cat.json
```

主要参数：`--rule <R>`、`--mode <drifter|catalyst>`、`--input <file|->`、`--classic`、`--catalysts <lib.rle>`、`--max-changed <C>`、`--max-size <WxH>`、`--max-gen <G>`、`--max-restore-gen <G>`、`--complete <0|1>`、`--drop-incomplete`、`--skip-stable`、`--skip-fizzle`、`--min-period <P>`、`--max-outcomes <K>`、`--max-time <sec>`、`--threads <N>`、`--seed <S>`、`--gpu`、`--backend <cpu|gpu|auto>`、`--json <path>`。

### 4.5 `golx gun` —— 周期滑翔机/飞船枪搜索（CPU & GPU）

```bash
# INT 规则 B3/S2-i34q D2_+1 对称随机汤模式滑翔机枪 GPU 搜索
./build/golx gun --rule B3/S2-i34q --mode soup --sym D2_+1 -n 32768 -s m5_int_gun_ \
  --screen-gen 512 --max-gen 2048 --max-solutions 0 --gpu --threads 8 --json guns_tlife.json

# 反应模式滑翔机枪搜索（输入残缺活跃核心，自动结合规则过滤催化剂库与微扰）
./build/golx gun --rule B3/S23 --mode reaction --input gosper_part.rle --sym C1 \
  --screen-gen 256 --max-gen 1024 --gpu --threads 8 --json guns_reaction.json

# 独立校验所有发现的滑翔机/飞船枪
python3 tests/verify_results.py --mode gun --input guns_tlife.json
```

主要参数：`--rule <R>`、`--mode <soup|reaction>`（默认 `soup`）、`-n/--soups <N>`（默认 `100000`）、`-s/--seed <str>`、`--sym <S>`（reaction 模式支持 `C1`、`D2_+1`、`D2_+2`、`C2_1`、`C2_2`、`C2_4`）、`--size <WxH>`（`1..48`，默认 `16x16`）、`--density <P>`（`1..99`，默认 `50`）、`--use-hashsoup <0|1>`（默认 `1`）、`--input <file.rle|->`（`--mode reaction` 必填）、`--catalysts <lib.rle>`、`--screen-gen <G>`（默认 `512`）、`--max-gen <G>`（默认 `4096`）、`--min-period <P>`（默认 `4`）、`--max-period <P>`（默认 `256`）、`--max-solutions <K>`（默认 `10`，`0` 表示穷举）、`--max-time <sec>`、`--threads <N>`、`--gpu`、`--backend <cpu|gpu|auto>`、`--json <path>`。

### 4.6 `golx verify` —— 独立模式与枪结构校验

```bash
# 校验飞船 RLE 的精确最小周期与位移
./build/golx verify --rule B3/S23 --rle glider.rle --period 4 --dx 1 --dy 1

# 校验周期滑翔机/飞船枪 RLE（自动识别 RLE 头部规则与周期）
./build/golx verify --gun gosper_gun.rle

# 从标准输入自动检测稳定化与周期
printf 'x = 3, y = 1, rule = B3/S23\n3o!\n' | ./build/golx verify --max-gen 128
```

### 4.7 机器可读流式协议（`--progress-stream` / `GOL_DESKTOP_PROGRESS=1`）

全部七个子命令（`soup`、`ship`、`react`、`gun`、`verify`、`rule-info`、`bench`）均支持 `--progress-stream`（及别名 `--stream-progress`），同时完全向后兼容 `GOL_DESKTOP_PROGRESS=1` 环境变量，便于 GUI 客户端或外部编排器实时消费。启用后，`golx` 在保持 `stdout` 正常输出的同时，通过互斥锁保护向 `stderr` 输出按行分隔的协议消息：

- `@lut <512 位 0/1 字符串>`：当前生效规则的标准 512 项真值表。
- `@golx <phase> <done> <nodes>`：按约 80 ms 节流并在阶段起止强制刷新的进度计数（阶段名包括 `soups`、`search`、`verify`、`rule`、`batches`、`sparse`）。
- `@record <json>`：`ship`、`react` 或 `gun` 每接受一条唯一且通过验证的解时立即实时输出的 JSON 记录（与 `--json` 字段格式一致）。

> 说明：在 `golx ship` 中传入 `--exhaustive-wide`（或在使用 `--progress-stream` / `GOL_DESKTOP_PROGRESS=1` 且 `--max-time 0` 进行无时间上限搜索时），会在宽度 `>= 12` 阶段关闭 `max_children = 4` 分支截断，确保穷尽分支直到达到 `--max-solutions`。

```bash
# 向 stderr 实时流式输出规则 LUT、进度计数器与 JSON 结果记录
./build/golx gun --rule B3/S2-i34q --mode soup --sym D2_+1 -n 8192 --gpu --progress-stream
GOL_DESKTOP_PROGRESS=1 ./build/golx rule-info --rule B3/S23
```

---

## 5. 测试、基准评测与技术文档

### T4 已验证的优化配置（最终独立设备验收）

独立的 `scripts/run_qualified_t4.sh` 显式启用 V15 已验证配置的全部特性；普通 CLI 与库调用的默认行为不变。在 Linux x86-64 CUDA 环境：

```bash
cmake -S . -B build-t4 -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGOLX_EXPERIMENTAL_RESIDENT24=ON
cmake --build build-t4 -j2
scripts/run_qualified_t4.sh ./build-t4/golx soup --backend gpu --rule B3/S23 --sym C1 -s gpubench_b3s23_ -n 100000 --max-gen 25000 --threads 2
```

脚本保留显式环境变量（包括 `0` 与空值）；引擎自身仍依据适用条件选择路径并正常回退。脚本不强制指定后端、不改 CUDA 连接设置。最终整合 V15 引擎及实际配置脚本已在新的 Colab T4 上独立重编译、实测。六项完整输出与同三项修正的历史对照完全一致。

| 项目 | 目标 | 此前 V14 | 此前 V15 | 最终全新 T4 |
| :--- | ---: | ---: | ---: | ---: |
| G1 B3/S23 Life C1，10 万随机汤 | 5× | 3.088× | 2.310× | 2.970× |
| G2 tLife C1，5 万随机汤 | 6× | 5.429× | **6.423×** | 5.830× |
| G3 半爆炸 INT，2,000 随机汤 | 10× | **10.999×** | **10.238×** | **11.298×** |
| G4 tLife 枪随机汤，32,768 候选 | 6× | **6.190×** | 5.914× | **6.177×** |
| G5 Life 枪随机汤，32,768 候选 | 15× | **16.290×** | **15.532×** | **15.573×** |
| G6 Life 枪反应，不完整 Gosper | 10× | **11.276×** | **13.336×** | **12.181×** |
| 几何平均 | 8× | 7.708× | 7.556× | 7.823× |

三次实测均在历史对照与候选中使用相同的三项正确性修正，通过各自记录中的正确性校验。最终全新测试的合格完整套件几何平均最高（7.823×），六项中四项达标：G1、G2 及 8× 几何平均尚未达标。不同轮次的单项最高纪录不构成某个合并版本的实测成绩。V15 在 V14 基础上增添精确相位查表，G2 独立配对中位数提升 1.0856×（9/9）。见 [T4 完整数据与复现](docs/BENCHMARKS.zh-CN.md#fresh-t4-acceptance)、[架构](docs/ALGORITHM.zh-CN.md#qualified-soup-paths)及[独立 CPU 对照](docs/BENCHMARKS.zh-CN.md#external-cpu-comparison)。不将未修正历史版本与此处数据混算。

1. **单元与集成测试**：执行 `ctest --test-dir build --output-on-failure`（Windows 原生为 `build_win`）运行所配置的规则、核心求解器、各引擎、CUDA/枪及补充正确性测试套件，全面覆盖 102 类 INT / `MAP` / `128-hex` 512 掩码 GPU/CPU 逐位等价性、`hashsoup` 一致性、`soup` / `catalyst` / `gun` 等价性、`almost.rle` / Sir Robin 斜向续搜及非 CUDA CPU 回退。
2. **独立外部验证**：`python3 tests/verify_results.py --self-test` 与 `--check-repo` 校验零 C++ 依赖验证器与严格中英文成对文档规范。 [新旧版本对照测试](docs/BENCHMARKS.zh-CN.md#revision-comparison)覆盖 CPU 和 CUDA 搜索，并核对输出与筛选计数。
3. **历史 RTX 4060 GPU 实测基准亮点（`python scripts/run_benchmarks.py --mode gpu-bench`）**：
   实测硬件为 **AMD Ryzen 7 8745H**（`T=8`，AVX-512）+ **NVIDIA GeForce RTX 4060 Laptop GPU**（`8188 MiB`，SM `8.9`，CUDA `12.8`），3 次计时取中位数且 100% 通过 `verify_results.py`：
   - **`golx soup`（`--gpu` vs. 8 线程 CPU 与 `--gpu-baseline`）**：
     - `B3/S23`（`100k`，`max_gen=25000`）：**`108,302.2 soups/s`**（`0.923s`，峰值 `117,090.3`）—— 相对 8 线程 CPU **`2.628x`**、相对 `--gpu-baseline` **`41.29x`**（同时修复旧版基线奇相位漏检缺陷）；
     - `B3/S2-i34q`（`50k`，`max_gen=25000`）：**`118,041.1 soups/s`**（`0.424s`，峰值 `118,873.4`）—— 相对 8 线程 CPU **`4.475x`**、相对 `--gpu-baseline` **`21.485x`**；
     - `B2e3-jnqr8/S234cijrty`（`2k`，`max_gen=1000`）：**`863.4 soups/s`**（`2.316s`，峰值 `870.9`）—— 相对 8 线程 CPU **`2.270x`**、相对 `--gpu-baseline` **`13.214x`**。
   - **`golx gun`（`--backend gpu` vs. 8 线程 `--backend cpu`，检出枪集合完全一致）**：
     - `B3/S2-i34q` `--mode soup`（`D2_+1`，`32,768` 汤，发现 **`47` 个验证枪**）：**`98,337.2 cands/s`**（`0.333s`，相对 8 线程 CPU **`13.623x`**）；
     - `B3/S23` `--mode soup`（`C1`，`32,768` 汤）：**`15,137.9 cands/s`**（`2.165s`，相对 8 线程 CPU **`5.565x`**）；
     - `B3/S23` `--mode reaction`（`C1`，Gosper 残缺组件，发现 **`6` 个验证 `p=30` 枪**）：**`36,574.5 cands/s`**（`1.035s`，相对 8 线程 CPU **`8.867x`**）。
4. **Gate-1 CPU 对等基准测试（`B1`–`B7`，提交 `aee53cb`）**：请参阅 [docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md) 获取同线程 CPU 对比详情（INT `soup` `7.09x`–`7.52x`、窄/中宽度 `ship` `28.33x`–`59.75x`、`react` `1.40x`–`10.65x`，以及客观的 `(2,1)c/6` 宽骑士船适用边界说明）。
5. **核心算法原理**：请参阅 [docs/ALGORITHM.zh-CN.md](docs/ALGORITHM.zh-CN.md) 了解通用多规则编译器、四大搜索引擎与 CUDA GPU 内核设计。

---

## 6. 开源协议

`golx`（`gol_search`）基于 **Apache License 2.0** 协议开源发布，完整授权条款请参阅仓库根目录下的 [LICENSE](LICENSE) 文件。
