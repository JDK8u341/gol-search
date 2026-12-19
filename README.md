# `golx` (`gol_search`) — Multi-Rule High-Performance Cellular Automaton Search Suite

[Windows desktop app](desktop/README.md) · Chinese UI, CPU only, built separately with .NET 9.

**English** | [简体中文](README.zh-CN.md)

---

## 1. Overview

`golx` is a production-grade C++20 multi-rule cellular automaton search suite and library covering Conway's Game of Life (`B3/S23`), arbitrary outer-totalistic Life-like rules (`B.../S...`), full Hensel **Isotropic Non-Totalistic (INT)** rules (all 102 isotropic orbit classes across neighbor counts `0..8`), and arbitrary **512-entry 3×3 Moore (`MAP`)** rules compiled **at runtime without binary recompilation**.

Instead of relying on a single monolithic solver, `golx` adopts a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compiler & Bit-Sliced Algebra Layer (`rules/` + `core/` + `solver/`)**: Runtime 3-tier SIMD kernel synthesizer (`B3S23Fast`, `TotalisticBS`, `IntPatch` / `Robdd3Lut`), lazy `262K`-entry $O(3^9)$ tri-state arc-consistency LUT (`TriRuleTables::tri_ac`), prime-implicant / Tseitin-CNF encoder, L1-resident `BatchGrid8x64`, `SparseTileGrid`, and `MiniCDCL`.
2. **Three Specialized Search Engines (`engines/`)**:
   - **`golx soup`** (*`apgsearch`/`apgmera` class*): L1-resident 8-way AVX-512 / 4-way AVX2 batch-SIMD soup evolution with dynamic lane compaction/refill, `Tile24` / `SparseTileGrid` Stage B promotion, exact 1-cell Moore halo separation, rule-symmetry-gated Wechsler `apgcode` encoding, `FastAshCache`, Catagolue `hashsoup` parity, and optional CUDA Stage A acceleration (`-DGOLX_ENABLE_CUDA=ON`).
   - **`golx ship`** (*`ikpx2` class*): Word-parallel `TriStateLookahead` solver with explicit sheared oblique/diagonal 3×3 predecessor mapping, rule-aware velocity normalization, lockless Zobrist frontier nogood cache, adaptive widening, incremental `MiniCDCL` escalation (with Tseitin CNF guard against prime-implicant explosion), and per-depth-bucket Bandit adaptive routing.
   - **`golx react`** (*`dr`/`drift` class*): Bit-sliced differential wavefront drifter (`64×64` & `128×128`), exact word-parallel ternary `RuleAccel`, 4-tier zero-sort bitmask MRV branching, classic `dr` stdin / `drift.cfg` / RLE / LifeHistory parsing, `MiniCDCL` finite still-life background completion (`--complete 1`), and XOR-delta 1- & 2-catalyst search (`--mode catalyst`).

---

## 2. Key Features

| Capability | Summary |
| :--- | :--- |
| **Runtime Multi-Rule Compiler** | Parses `B/S`, INT (with `-` exclusions), Golly `MAP...`, and 128-hex LUTs; compiles to AVX-512 / AVX2 / scalar kernels without recompilation. |
| **Cross-Compiler ISA Dispatch** | Separate `*_avx512.cpp`, `*_avx2.cpp`, `*_scalar.cpp` translation units selected at runtime via CPUID (`detect_cpu_features()`), avoiding `SIGILL`. |
| **100% Rule Legality** | Independent zero-dependency Python oracle (`tests/verify_results.py`) + built-in `golx verify` subcommand cross-check every result. |
| **Unified CLI & JSON Schemas** | Six subcommands (`soup`, `ship`, `react`, `verify`, `rule-info`, `bench`) with machine-readable JSON / JSONL outputs. |

---

## 3. Build Instructions

### 3.1 Linux / WSL2 Ubuntu 22.04

Prerequisites: `g++ >= 11` (or `clang++ >= 14`) with C++20 support, `cmake >= 3.20`, `ninja` (or `make`), `python3 >= 3.10`, and `git`.

```bash
# 1. Enter repository inside Linux / WSL2 Ubuntu 22.04
cd /path/to/gol_search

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

### 3.2 Windows Native Build (LLVM Clang / MinGW-w64)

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

---

## 4. Quick-Start & CLI Reference

*(On Windows native builds, replace `./build/golx` with `.\build_win\golx.exe`.)*

### 4.1 `golx rule-info` & `golx bench` — Rule Inspection & Micro-Benchmarks

```bash
# Inspect Conway's Life, an INT rule (tlife), and a Golly MAP rule
./build/golx rule-info --rule B3/S23
./build/golx rule-info --rule B3/S2-i34q
./build/golx rule-info --rule MAPARYXfhZofugWaH7oaIDogBZofuhogOiAaIDogIAAgAAWaH7oaIDogGiA6ICAAIAAaIDogIAAgACAAIAAAAAAAA

# Benchmark rule compile time, lazy O(3^9) tri_ac build time, and BatchGrid8x64 throughput
./build/golx bench --rule B3/S23 --threads 1 --soups 8192 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256
```

`rule-info` prints canonical name, `RuleKind`, exact D8 symmetry flags, selected `KernelTier`, `lut3_ops_count`, prime implicant counts (`use_tseitin_cnf`), and detected `CpuFeatures`. `bench` measures compilation latency, lazy `tri_tables()` initialization time, `BatchGrid8x64` Gcell-steps/s, and `SparseTileGrid` gens/s.

### 4.2 `golx soup` — Random Soup Census & Ash Statistics

```bash
# B3/S23 C1 Catagolue hashsoup census (100,000 soups, 8 threads) with JSON output
./build/golx soup --rule B3/S23 -n 100000 -s golx_demo_ --sym C1 --threads 8 --json soup_b3s23.json

# INT rule (B3/S2-i34q / tlife) soup census
./build/golx soup --rule B3/S2-i34q -n 50000 -s tlife_demo_ --sym C1 --threads 8 --json soup_tlife.json

# Independently verify sampled soups & all apgcodes
python3 tests/verify_results.py --mode soup --input soup_b3s23.json
```

Key flags: `--rule <R>`, `-n/--soups <N>`, `-s/--seed <str>`, `--sym <C1|D2_+1|D4_+1|...>`, `--max-gen <N>` (default `25000`), `--stage-a-gen <N>` (default `256`), `--threads <N>`, `--use-hashsoup <0|1>`, `--sample-count <K>` (default `100`), `--gpu`, `--json <path>`, `--out <path>`.

### 4.3 `golx ship` — Spaceship & Knightship Search

```bash
# Find c/3 orthogonal even-symmetric ship (Turtle) in B3/S23
./build/golx ship --rule B3/S23 -v c/3 --sym even -w 6 -x 8 --threads 4 --max-solutions 1 --json ship_c3.json

# Search (2,1)c/6 knightship or INT c/5 ship
./build/golx ship --rule B3/S23 -v "(2,1)c/6" --sym c1 -w 6 -x 10 --threads 8 --max-time 30 --json ship_knight.json
./build/golx ship --rule B3/S2-i34q -v c/5 --sym even -w 4 -x 8 --threads 4 --max-solutions 3 --json ship_tlife.json

# Independently verify all discovered spaceships
python3 tests/verify_results.py --mode ship --input ship_c3.json
```

Key flags: `--rule <R>`, `-v/--velocity <c/3|c/4d|(2,1)c/6>`, `--sym <c1|even|odd|gutter|diag>`, `-w/--width <W>`, `-x/--max-width <Wmax>`, `-l/--lookahead <L>`, `-j/--jumpahead <J>`, `--native-budget <N>`, `--max-solutions <K>`, `--max-time <sec>`, `--threads <N>`, `--seed <S>`, `--json <path>`, plus optional positional `[partial.rle ...]`.

### 4.4 `golx react` — Drifter, Oscillator, & Catalyst Search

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

Use `--complete 0` for raw partial drifter parity against `dr`/`drift`, and `--complete 1` (default) for finite `MiniCDCL`-completed still-life backgrounds ready for standalone simulation in Golly or `verify_results.py`.

### 4.5 `golx verify` — Independent Pattern Verification

```bash
# Verify a spaceship RLE with exact minimal period and displacement
./build/golx verify --rule B3/S23 --rle glider.rle --period 4 --dx 1 --dy 1

# Auto-detect stabilization/periodicity from stdin
printf 'x = 3, y = 1, rule = B3/S23\n3o!\n' | ./build/golx verify --max-gen 128
```

---

## 5. Testing, Benchmarks & Further Documentation

1. **Unit & Integration Tests**: `ctest --test-dir build --output-on-failure` (or `build_win` on Windows) verifies rule parsing/compilation across `B/S`, 102 Hensel INT classes, and random `MAP` rules, bit-exact AVX-512/AVX2/scalar equivalence, `MiniCDCL`, `apgcode`, and all three engines.
2. **Independent Oracle Verification**: `python3 tests/verify_results.py --self-test` tests the zero-C++-dependency Python verifier, and `--input <file.json>` validates actual `golx` outputs.
3. **Controlled Baseline Benchmarks (`B1`–`B7`, commit `aee53cb`)**: See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for setup (`scripts/setup_baselines.{ps1,sh}`) and verified equal-thread measurements on Colab Standard CPU VM (Broadwell AVX2, `T=1,2`) and local Ryzen 7 8745H (Zen 4 AVX-512, `T=1,8`):
   - **`7.09x`–`7.52x`** on INT `soup` (`B2` vs `apgluxe`),
   - **`28.33x`–`59.75x`** on `ship` (`B3`–`B5` vs `ikpx2`),
   - **`1.52x`–`10.65x`** on `B3/S23` `react` (`B6` vs `dr`/`drift`),
   - **`1.40x`–`3.27x`** on INT `react` (`B7` vs `drift`),
   - **`1.189x`** (`20k T=8` AVX-512) / **`0.987x`** (`100k T=8` AVX-512) / **`0.824x`–`0.929x`** (`T=1` & Colab AVX2) on `B3/S23` `soup` (`B1` vs `apgluxe`),
   - with **100%** independent verification pass rate.
4. **Algorithmic Deep Dive**: See [docs/ALGORITHM.md](docs/ALGORITHM.md) for the mathematical and architectural design of all three engines and the universal multi-rule compiler.

---

## 6. License

`golx` (`gol_search`) is released under the **Apache License, Version 2.0**. See the [LICENSE](LICENSE) file in the repository root for full terms and conditions.
