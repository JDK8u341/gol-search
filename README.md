# `golx` (`gol_search`) — Multi-Rule High-Performance Cellular Automaton Search Suite
# `golx`（`gol_search`）——多规则高性能细胞自动机通用搜索套件

> **Bilingual Documentation / 中英双语文档**：This repository provides full parallel documentation in English and Simplified Chinese across all tracked Markdown files (`README.md`, `docs/ALGORITHM.md`, `docs/BENCHMARKS.md`).  
> 本仓库所有受 Git 管理的 Markdown 文档均提供完整的英文与简体中文双语说明。

---

## 1. Overview / 项目概述

### English
`golx` is a production-grade C++20 multi-rule cellular automaton search suite and library covering Conway's Game of Life (`B3/S23`), arbitrary outer-totalistic Life-like rules (`B.../S...`), full Hensel **Isotropic Non-Totalistic (INT)** rules (all 102 isotropic orbit classes across neighbor counts `0..8`), and arbitrary **512-entry 3×3 Moore (`MAP`)** rules compiled **at runtime without binary recompilation**.

Instead of relying on a single monolithic solver, `golx` adopts a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compiler & Bit-Sliced Algebra Layer (`rules/` + `core/` + `solver/`)**: Runtime 3-tier SIMD kernel synthesizer (`B3S23Fast`, `TotalisticBS`, `IntPatch` / `Robdd3Lut`), lazy `262K`-entry $O(3^9)$ tri-state arc-consistency LUT (`TriRuleTables::tri_ac`), prime-implicant / Tseitin-CNF encoder, L1-resident `BatchGrid8x64`, `SparseTileGrid`, and `MiniCDCL`.
2. **Three Specialized Search Engines (`engines/`)**:
   - **`golx soup`** (*`apgsearch`/`apgmera` class*): L1-resident 8-way AVX-512 / 4-way AVX2 batch-SIMD soup evolution with dynamic lane compaction/refill, `SparseTileGrid` Stage B promotion, exact 1-cell Moore halo separation, rule-symmetry-gated Wechsler `apgcode` encoding, `FastAshCache`, Catagolue `hashsoup` parity, and optional CUDA Stage A acceleration (`-DGOLX_ENABLE_CUDA=ON`).
   - **`golx ship`** (*`ikpx2` class*): Word-parallel `TriStateLookahead` solver with explicit sheared oblique/diagonal 3×3 predecessor mapping, rule-aware velocity normalization, lockless Zobrist frontier nogood cache, adaptive widening, incremental `MiniCDCL` escalation (with Tseitin CNF guard against prime-implicant explosion), and per-depth-bucket Bandit adaptive routing.
   - **`golx react`** (*`dr`/`drift` class*): Bit-sliced differential wavefront drifter (`64×64` & `128×128`), 4-tier zero-sort bitmask MRV branching, classic `dr` stdin / `drift.cfg` / RLE / LifeHistory parsing, `MiniCDCL` finite still-life background completion (`--complete 1`), and XOR-delta 1- & 2-catalyst search (`--mode catalyst`).

### 中文
`golx` 是一套面向生命游戏社区的生产级 C++20 多规则细胞自动机通用搜索工具与基础库，原生支持康威生命游戏（`B3/S23`）、任意外全同（Outer-Totalistic `B.../S...`）规则、完整 Hensel **各向同性非全同（INT）**规则（覆盖邻域数 `0..8` 的全部 102 个各向同性轨道类），以及任意 **512 项 3×3 Moore 邻域（`MAP`）**规则——全部在**运行时即时编译，无需重新编译二进制程序**。

`golx` 摒弃单一“大而全”的求解器思路，采用**两层混合架构**：
1. **共享多规则编译与位切片代数层（`rules/` + `core/` + `solver/`）**：运行时三层 SIMD 内核合成器（`B3S23Fast`、`TotalisticBS`、`IntPatch` / `Robdd3Lut`）、懒惰初始化的 `262K` 项 $O(3^9)$ 三态弧相容查表（`TriRuleTables::tri_ac`）、素蕴含项 / Tseitin-CNF 编码器、L1 驻留 `BatchGrid8x64`、稀疏分块网格 `SparseTileGrid` 与增量 SAT 求解器 `MiniCDCL`。
2. **三大专用混合搜索引擎（`engines/`）**：
   - **`golx soup`**（对标 `apgsearch`/`apgmera`）：L1 缓存驻留的 8 路 AVX-512 / 4 路 AVX2 批处理 SIMD 随机汤演化，支持动态通道压缩与即时补汤、`SparseTileGrid` Stage B 晋升、精确 1 格 Moore 晕环连通分离、受规则对称群门控的 Wechsler `apgcode` 编码、`FastAshCache` 缓存、Catagolue `hashsoup` 完全兼容，以及可选 CUDA Stage A 加速（`-DGOLX_ENABLE_CUDA=ON`）。
   - **`golx ship`**（对标 `ikpx2`）：字并行 `TriStateLookahead` 求解器，支持显式斜向/对角剪切 3×3 前驱坐标映射、规则感知速度归一化、无锁 Zobrist 前沿禁手缓存、自适应宽度扩展、增量 `MiniCDCL` 升级（内置防止素蕴含项爆炸的 Tseitin CNF 守卫）以及按深度分桶的 Bandit 自适应路由。
   - **`golx react`**（对标 `dr`/`drift`）：位切片差分波前漂移引擎（`64×64` 与 `128×128`）、4 级零排序位掩码 MRV 分支、兼容经典 `dr` 标准输入/`drift.cfg`/RLE/LifeHistory 语法、`MiniCDCL` 有限静物背景补全（`--complete 1`），以及基于 XOR 差分的单/双催化剂搜索（`--mode catalyst`）。

---

## 2. Key Features / 核心特性

| Capability / 能力 | English Summary | 中文说明 |
| :--- | :--- | :--- |
| **Runtime Multi-Rule Compiler** | Parses `B/S`, INT (with `-` exclusions), Golly `MAP...`, and 128-hex LUTs; compiles to AVX-512 / AVX2 / scalar kernels without recompilation. | 运行时解析 `B/S`、INT（含 `-` 排除语法）、Golly `MAP...` 及 128 位十六进制 LUT，免重编译生成 AVX-512 / AVX2 / 标量内核。 |
| **Cross-Compiler ISA Dispatch** | Separate `*_avx512.cpp`, `*_avx2.cpp`, `*_scalar.cpp` translation units selected at runtime via CPUID (`detect_cpu_features()`). | 分离的 `*_avx512.cpp`、`*_avx2.cpp`、`*_scalar.cpp` 编译单元，运行时通过 CPUID 自动调度，杜绝 `SIGILL`。 |
| **100% Rule Legality** | Independent zero-dependency Python oracle (`tests/verify_results.py`) + built-in `golx verify` subcommand cross-check every result. | 独立的零依赖 Python 验证器（`tests/verify_results.py`）与内置 `golx verify` 子命令逐项严格校验。 |
| **Unified CLI & JSON Schemas** | Six subcommands (`soup`, `ship`, `react`, `verify`, `rule-info`, `bench`) with machine-readable JSON / JSONL outputs. | 统一命令行工具包含 6 个子命令，支持标准 JSON / JSONL 输出以对接自动化评测与社区管线。 |

---

## 3. Build Instructions / 编译与构建说明

### 3.1 WSL2 Ubuntu 22.04 (Primary Target / 主目标环境)

#### English
Prerequisites: `g++ >= 11` (or `clang++ >= 14`) with C++20 support, `cmake >= 3.20`, `ninja` (or `make`), `python3 >= 3.10`, and `git`.

```bash
# 1. Enter repository inside WSL2 Ubuntu 22.04
cd /mnt/c/Users/VeryS/teamwork_projects/gol_search   # or your cloned path

# 2. Configure & build Release binary (build/golx) + tests
bash scripts/build.sh

# 3. Run C++ unit & integration tests
ctest --test-dir build --output-on-failure

# 4. Run independent Python verifier self-test & repo hygiene check
python3 tests/verify_results.py --self-test
python3 tests/verify_results.py --check-repo
```

Optional CUDA Stage A soup acceleration (requires NVIDIA CUDA Toolkit / `nvcc`):
```bash
bash scripts/build.sh -DGOLX_ENABLE_CUDA=ON
```

#### 中文
前置依赖：支持 C++20 的 `g++ >= 11`（或 `clang++ >= 14`）、`cmake >= 3.20`、`ninja`（或 `make`）、`python3 >= 3.10` 与 `git`。

```bash
# 1. 在 WSL2 Ubuntu 22.04 中进入项目根目录
cd /mnt/c/Users/VeryS/teamwork_projects/gol_search   # 或你的本地仓库路径

# 2. 配置并编译 Release 版本二进制文件（build/golx）与测试程序
bash scripts/build.sh

# 3. 运行 C++ 单元与集成测试
ctest --test-dir build --output-on-failure

# 4. 运行独立 Python 验证器自检与仓库双语/洁净度检查
python3 tests/verify_results.py --self-test
python3 tests/verify_results.py --check-repo
```

可选 CUDA Stage A 随机汤加速（需安装 NVIDIA CUDA Toolkit / `nvcc`）：
```bash
bash scripts/build.sh -DGOLX_ENABLE_CUDA=ON
```

### 3.2 Windows Native Build (LLVM Clang / MinGW-w64 / Windows 原生构建)

#### English
`golx` has zero POSIX/Linux OS dependencies and builds cleanly into a native Windows x64 binary (`build_win\golx.exe`) with full runtime AVX-512 / AVX2 / BMI2 SIMD dispatch.

> **Recommended Compilers on Windows**: Use **LLVM Clang (`clang++`)** or **MSYS2 / MinGW-w64 (`g++` or `clang++`)**.  
> The `soup_engine` AVX-512 / AVX2 `Tile24` hot paths use GCC/Clang per-function `__attribute__((target(...)))` multiversioning, so LLVM Clang or MinGW-w64 GCC is recommended over pure MSVC (`cl.exe`) to build cleanly with full SIMD performance.

**Option A — One-command PowerShell helper (auto-detects LLVM `clang++` + VS Build Tools / Ninja, or MinGW-w64 `g++`):**
```powershell
.\scripts\build.ps1
ctest --test-dir build_win --output-on-failure
.\build_win\golx.exe rule-info --rule B3/S23
```

**Option B — Manual LLVM Clang + Visual Studio Build Tools (PowerShell / x64 Native Tools Command Prompt):**
```powershell
# Inside "x64 Native Tools Command Prompt for VS 2022" (or after calling vcvars64.bat)
cmake -S . -B build_win -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build_win -j
ctest --test-dir build_win --output-on-failure
```

**Option C — MSYS2 UCRT64 / MINGW64 shell (`g++` or `clang++`):**
```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
cmake -S . -B build_win -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build_win -j
ctest --test-dir build_win --output-on-failure
```

#### 中文
`golx` 不依赖任何 Linux/POSIX 系统调用，可直接编译为 **Windows 原生 x64 可执行文件（`build_win\golx.exe`）**，并在运行时自动启用完整的 AVX-512 / AVX2 / BMI2 SIMD 加速。

> **Windows 推荐编译器**：请使用 **LLVM Clang（`clang++`）** 或 **MSYS2 / MinGW-w64（`g++` / `clang++`）**。  
> 由于 `soup_engine` 中的 AVX-512 / AVX2 `Tile24` 热路径使用了 GCC/Clang 的函数级 `__attribute__((target(...)))` 多版本指令集分发，建议使用 LLVM Clang 或 MinGW-w64 GCC（而非纯 MSVC `cl.exe`）进行原生编译，以零改动获得完整的高性能 SIMD 路径。

**方式一 —— 一键 PowerShell 脚本（自动检测本机 LLVM `clang++` + VS Build Tools/Ninja，或 MinGW-w64 `g++`）：**
```powershell
.\scripts\build.ps1
ctest --test-dir build_win --output-on-failure
.\build_win\golx.exe rule-info --rule B3/S23
```

**方式二 —— 手动使用 LLVM Clang + Visual Studio Build Tools（在 `x64 Native Tools Command Prompt` 或执行 `vcvars64.bat` 后）：**
```powershell
cmake -S . -B build_win -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build_win -j
ctest --test-dir build_win --output-on-failure
```

**方式三 —— MSYS2 UCRT64 / MINGW64 终端（使用 `g++` 或 `clang++`）：**
```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
cmake -S . -B build_win -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build_win -j
ctest --test-dir build_win --output-on-failure
```

---

## 4. Quick-Start & CLI Reference / 快速上手与命令行指南

### 4.1 `golx rule-info` & `golx bench` — Rule Inspection & Micro-Benchmarks / 规则检查与微基准测试

```bash
# Inspect Conway's Life, an INT rule (tlife), and a Golly MAP rule
./build/golx rule-info --rule B3/S23
./build/golx rule-info --rule B3/S2-i34q
./build/golx rule-info --rule MAPARYXfhZofugWaH7oaIDogBZofuhogOiAaIDogIAAgAAWaH7oaIDogGiA6ICAAIAAaIDogIAAgACAAIAAAAAAAA

# Benchmark rule compile time, lazy O(3^9) tri_ac build time, and BatchGrid8x64 throughput
./build/golx bench --rule B3/S23 --threads 1 --soups 8192 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256
```

- **English**: `rule-info` prints canonical name, `RuleKind`, exact D8 symmetry flags, selected `KernelTier`, `lut3_ops_count`, prime implicant counts (`use_tseitin_cnf`), and detected `CpuFeatures`. `bench` measures compilation latency, lazy `tri_tables()` initialization time, `BatchGrid8x64` Gcell-steps/s, and `SparseTileGrid` gens/s.
- **中文**：`rule-info` 输出规范规则名称、`RuleKind`、精确 D8 对称性标志、编译所得的 `KernelTier`、`lut3_ops` 指令数、素蕴含项数量及检测到的 CPU 指令集；`bench` 测量规则编译耗时、惰性 `tri_tables()` 构建时间、`BatchGrid8x64` 吞吐量（十亿格步/秒）及 `SparseTileGrid` 演化速率。

### 4.2 `golx soup` — Random Soup Census & Ash Statistics / 随机汤普查与灰烬统计

```bash
# B3/S23 C1 Catagolue hashsoup census (100,000 soups, 8 threads) with JSON output
./build/golx soup --rule B3/S23 -n 100000 -s golx_demo_ --sym C1 --threads 8 --json soup_b3s23.json

# INT rule (B3/S2-i34q / tlife) soup census
./build/golx soup --rule B3/S2-i34q -n 50000 -s tlife_demo_ --sym C1 --threads 8 --json soup_tlife.json

# Independently verify sampled soups & all apgcodes
python3 tests/verify_results.py --mode soup --input soup_b3s23.json
```

- **English**: Key flags: `--rule <R>`, `-n/--soups <N>`, `-s/--seed <str>`, `--sym <C1|D2_+1|D4_+1|...>`, `--max-gen <N>` (default `25000`), `--stage-a-gen <N>` (default `256`), `--threads <N>`, `--use-hashsoup <0|1>`, `--sample-count <K>` (default `100`), `--gpu`, `--json <path>`, `--out <path>`.
- **中文**：主要参数：`--rule <R>`、`-n/--soups <N>`、`-s/--seed <str>`、`--sym <C1|D2_+1|...>`、`--max-gen <N>`（默认 `25000`）、`--stage-a-gen <N>`（默认 `256`）、`--threads <N>`、`--use-hashsoup <0|1>`、`--sample-count <K>`（默认 `100`）、`--gpu`、`--json <path>`、`--out <path>`。

### 4.3 `golx ship` — Spaceship & Knightship Search / 飞船与斜飞船搜索

```bash
# Find c/3 orthogonal even-symmetric ship (Turtle) in B3/S23
./build/golx ship --rule B3/S23 -v c/3 --sym even -w 6 -x 8 --threads 4 --max-solutions 1 --json ship_c3.json

# Search (2,1)c/6 knightship or INT c/5d diagonal ship
./build/golx ship --rule B3/S23 -v "(2,1)c/6" --sym c1 -w 6 -x 10 --threads 8 --max-time 30 --json ship_knight.json
./build/golx ship --rule B3/S2-i34q -v c/5 --sym even -w 4 -x 8 --threads 4 --max-solutions 3 --json ship_tlife.json

# Independently verify all discovered spaceships
python3 tests/verify_results.py --mode ship --input ship_c3.json
```

- **English**: Key flags: `--rule <R>`, `-v/--velocity <c/3|c/4d|(2,1)c/6>`, `--sym <c1|even|odd|gutter|diag>`, `-w/--width <W>`, `-x/--max-width <Wmax>`, `-l/--lookahead <L>`, `-j/--jumpahead <J>`, `--native-budget <N>`, `--max-solutions <K>`, `--max-time <sec>`, `--threads <N>`, `--seed <S>`, `--json <path>`, plus optional positional `[partial.rle ...]`.
- **中文**：主要参数：`--rule <R>`、`-v/--velocity <c/3|c/4d|(2,1)c/6>`、`--sym <c1|even|odd|gutter|diag>`、`-w/--width <W>`、`-x/--max-width <Wmax>`、`-l/--lookahead <L>`、`-j/--jumpahead <J>`、`--native-budget <N>`、`--max-solutions <K>`、`--max-time <sec>`、`--threads <N>`、`--seed <S>`、`--json <path>`，并支持可选位置参数 `[partial.rle ...]` 导入已知飞船局部。

### 4.4 `golx react` — Drifter, Oscillator, & Catalyst Search / 局部反应、振荡器与催化剂搜索

```bash
# Drifter search from drift.cfg (with MiniCDCL background completion enabled)
./build/golx react --rule B3/S23 --mode drifter --input baselines/drift/drift/examples/stillater.cfg \
  --complete 1 --max-outcomes 10 --threads 4 --json react_drifter.json

# Classic Dean Hickerson 'dr' grammar from stdin
./build/golx react --classic --complete 0 --max-outcomes 10 --json react_classic.json < dr_input.txt

# Catalyst placement search (e.g. glider + eater library)
./build/golx react --rule B3/S23 --mode catalyst --input glider.rle --catalysts catalysts.rle \
  --max-gen 64 --max-restore-gen 40 --max-outcomes 16 --threads 4 --json react_cat.json

# Independently verify outcomes
python3 tests/verify_results.py --mode react --strict-complete --input react_drifter.json
python3 tests/verify_results.py --mode react --catalyst --strict-complete --input react_cat.json
```

- **English**: Use `--complete 0` for raw partial drifter parity against `dr`/`drift`, and `--complete 1` (default) for finite `MiniCDCL`-completed still-life backgrounds ready for standalone simulation in Golly or `verify_results.py`.
- **中文**：使用 `--complete 0` 可与 `dr`/`drift` 的局部输出进行对等速度对比；使用默认 `--complete 1` 则由 `MiniCDCL` 自动将局部背景补全为可直接在 Golly 或 `verify_results.py` 中独立运行的有限完整静物背景。

### 4.5 `golx verify` — Independent Pattern Verification / 独立模式校验

```bash
# Verify a spaceship RLE with exact minimal period and displacement
./build/golx verify --rule B3/S23 --rle glider.rle --period 4 --dx 1 --dy 1

# Auto-detect stabilization/periodicity from stdin
printf 'x = 3, y = 1, rule = B3/S23\n3o!\n' | ./build/golx verify --max-gen 128
```

---

## 5. Testing & Benchmark Reproduction / 测试与基准复现

### English
1. **Unit & Integration Tests**: `ctest --test-dir build --output-on-failure` verifies rule parsing/compilation across `B/S`, 102 Hensel INT classes, and random `MAP` rules, bit-exact AVX-512/AVX2/scalar equivalence, `MiniCDCL`, `apgcode`, and all three engines.
2. **Independent Oracle Verification**: `python3 tests/verify_results.py --self-test` tests the zero-C++-dependency Python verifier, and `--input <file.json>` validates actual `golx` outputs.
3. **Controlled Baseline Benchmarks (`B1`–`B7`, commit `aee53cb`)**: See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for setup (`scripts/setup_baselines.{ps1,sh}`) and verified equal-thread measurements on Colab Standard CPU VM (Broadwell AVX2, `T=1,2`) and local Ryzen 7 8745H (Zen 4 AVX-512, `T=1,8`): **`7.09x`–`7.52x`** on INT `soup` (`B2`), **`28.33x`–`59.75x`** on `ship` (`B3`–`B5`), **`1.52x`–`10.65x`** on `B3/S23` `react` (`B6`), **`1.40x`–`3.27x`** on INT `react` (`B7`), and **`1.189x`** (`20k T=8` AVX-512) / **`0.987x`** (`100k T=8` AVX-512) / **`0.824x`–`0.929x`** (`T=1` & Colab AVX2) on `B3/S23` `soup` (`B1`), with **100%** independent verification pass rate.
4. **Algorithmic Deep Dive**: See [docs/ALGORITHM.md](docs/ALGORITHM.md) for the mathematical and architectural design of all three engines and the universal multi-rule compiler.

### 中文
1. **单元与集成测试**：执行 `ctest --test-dir build --output-on-failure` 可验证 `B/S`、全部 102 类 Hensel INT 与随机 `MAP` 规则的解析编译、AVX-512/AVX2/标量逐比特一致性、`MiniCDCL`、`apgcode` 以及三大搜索引擎。
2. **独立外部验证**：`python3 tests/verify_results.py --self-test` 可运行零 C++ 共享代码的独立 Python 验证器自测；`--input <file.json>` 可对 `golx` 实际输出结果进行 100% 合法性检验。
3. **受控基线基准测试（`B1`–`B7`，提交 `aee53cb`）**：请参阅 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 获取基线拉取编译步骤与 Colab 标准 CPU 虚拟机（Broadwell AVX2，`T=1,2`）及本地 Ryzen 7 8745H（Zen 4 AVX-512，`T=1,8`）实测结果：INT 随机汤（`B2`）**`7.09x`–`7.52x`**、飞船搜索（`B3`–`B5`）**`28.33x`–`59.75x`**、`B3/S23` 局部反应（`B6`）**`1.52x`–`10.65x`**、INT 火花振荡器（`B7`）**`1.40x`–`3.27x`**；`B3/S23` 随机汤（`B1`）在 AVX-512 `T=8` 下达 **`1.189x`**（`20k`）/ **`0.987x`**（`100k`），单线程与 Colab AVX2 下为 **`0.824x`–`0.929x`**，全部输出通过率 **100%**。
4. **核心算法原理**：请参阅 [docs/ALGORITHM.md](docs/ALGORITHM.md) 了解通用多规则编译器与三大专用引擎的数学建模与数据结构设计。

---

## 6. License / 开源协议

### English
`golx` (`gol_search`) is released under the **Apache License, Version 2.0**. See the [LICENSE](LICENSE) file in the repository root for full terms and conditions.

### 中文
`golx`（`gol_search`）基于 **Apache License 2.0** 协议开源发布，完整授权条款请参阅仓库根目录下的 [LICENSE](LICENSE) 文件。

