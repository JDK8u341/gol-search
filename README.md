# `golx` (`gol_search`) — Multi-Rule High-Performance Cellular Automaton Search Suite (CPU SIMD + CUDA GPU)

**English** | [简体中文](README.zh-CN.md)

---

## 1. Overview

`golx` is a production-grade C++20 / CUDA multi-rule cellular automaton search suite and library covering Conway's Game of Life (`B3/S23`), arbitrary outer-totalistic Life-like rules (`B.../S...`), full Hensel **Isotropic Non-Totalistic (INT)** rules (all 102 isotropic orbit classes across neighbor counts `0..8`), Golly **512-entry 3×3 Moore (`MAP`)** rules, and **128-hex LUTs** — compiled **at runtime without binary recompilation** on both **CPU (AVX-512 / AVX2 / scalar)** and **NVIDIA CUDA GPUs (`-DGOLX_ENABLE_CUDA=ON`)**.

Instead of relying on a single monolithic solver, `golx` adopts a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compiler, Bit-Sliced Algebra & CUDA Layer (`rules/` + `core/` + `solver/` + `cuda/`)**: Runtime 3-tier SIMD kernel synthesizer (`B3S23Fast`, `TotalisticBS`, `IntPatch` / `Robdd3Lut`), universal PTX `lop3.b32` `GpuRulePlan` (bank-conflict-aware dynamic shared-memory `s_regs` with compile-time stride specialization, 100 KiB SM shared-memory carveout on Ada Lovelace, and `Lut512Fallback`), lazy `262K`-entry $O(3^9)$ tri-state arc-consistency LUT (`TriRuleTables::tri_ac`), prime-implicant / Tseitin-CNF encoder, `BatchGrid8x64`, `SparseTileGrid`, and `MiniCDCL`.
2. **Four Specialized Search Engines (`engines/`)**:
   - **`golx soup`** (*`apgsearch`/`apgmera` class*): L1-resident 8-way AVX-512 / 4-way AVX2 batch-SIMD soup evolution with `FastSparseGrid24`/`48`, exact 1-cell Moore halo separation, `FastAshCache`, Catagolue `hashsoup` parity, and an **4-stage (`64² → 128² → 256² → 512²`) persistent work-stealing CUDA GPU+CPU pipeline** (`--gpu`, `--backend gpu|auto`, `--gpu-baseline`) featuring warp-shuffle register-resident `128²`/`256²` kernels, deterministic multi-ship rim peeling + seamless `FastSparseGrid24` handoff, GPU 8-shape ash stripping, 128-bit grid-hash periodicity detection, and a 4-stage GPU ash-period & still-life screener across `B/S`, all 102 `INT` classes, `MAP`, and `128-hex` rules with automatic CPU fallback.
   - **`golx ship`** (*`ikpx2` class*): Word-parallel `TriStateLookahead` solver with explicit sheared oblique/diagonal 3×3 predecessor mapping, exact `P`-phase oblique partial seeding (`almost.rle` / Sir Robin resume), lockless Zobrist frontier nogood cache, adaptive widening, incremental `MiniCDCL` escalation, Bandit adaptive routing, and best-partial export (`--partial-out`, `--show-partials`).
   - **`golx react`** (*`dr`/`drift` class*): Bit-sliced differential wavefront drifter (`64×64` & `128×128`), word-parallel ternary `RuleAccel`, 4-tier zero-sort bitmask MRV branching, classic `dr` stdin / `drift.cfg` / RLE / LifeHistory parsing, `MiniCDCL` finite background completion (`--complete 1`), and **CPU + GPU batch XOR-delta catalyst search** (`--mode catalyst --gpu`).
   - **`golx gun`**: High-performance **CPU & CUDA GPU periodic glider/spaceship gun search** across `--mode soup` (`hashsoup` or `splitmix64` PRNG) and `--mode reaction` (input active core + catalyst library or rule-filtered perturbation catalog), paired with a **zero-false-positive 3-cycle + outward multi-ship verifier** (`golx verify --gun` and `tests/verify_results.py --mode gun`).

---

## 2. Key Features

| Capability | Summary |
| :--- | :--- |
| **Runtime Multi-Rule CPU + GPU Compiler** | Parses `B/S`, INT (all 102 Hensel classes), Golly `MAP...`, and 128-hex LUTs; compiles to AVX-512 / AVX2 / scalar and CUDA PTX `lop3.b32` (`GpuRulePlan`) without recompilation. |
| **Seamless CUDA Acceleration & CPU Fallback** | `--gpu` and `--backend <cpu|gpu|auto>` accelerate `soup`, `gun`, and `react --mode catalyst`; builds cleanly with `-DGOLX_ENABLE_CUDA=OFF` and falls back cleanly to CPU when CUDA is absent at runtime (`drifter` and `ship` run natively on CPU). |
| **Glider Gun Search & Strict Verification** | `golx gun` (`--mode soup` & `--mode reaction`) discovers verified periodic guns on `B3/S23`, `INT`, `MAP`, and `128-hex` rules; `golx verify --gun` and `tests/verify_results.py --mode gun` enforce 3-cycle stream additivity and outward multi-ship clearance. |
| **Independent Rule Verification & Paired Bilingual Docs** | Independent zero-dependency Python oracle (`tests/verify_results.py`) verifies `soup`, `ship`, `react`, `gun`, and strict EN/ZH markdown pairing (`--check-repo`). |

---

## 3. Build Instructions

### 3.1 Linux / WSL2 Ubuntu 22.04

Prerequisites: `g++ >= 11` (or `clang++ >= 14`) with C++20 support, `cmake >= 3.20`, `ninja` (or `make`), `python3 >= 3.10`, `git`, and optionally NVIDIA CUDA Toolkit (`nvcc >= 12`).

```bash
# 1. Enter repository inside Linux / WSL2 Ubuntu 22.04
cd /path/to/gol_search

# 2. Configure & build Release CPU binary (build/golx) + tests
bash scripts/build.sh -DGOLX_ENABLE_CUDA=OFF

# Or build with CUDA GPU acceleration enabled (SM 75;80;86;89 by default):
bash scripts/build.sh -DGOLX_ENABLE_CUDA=ON

# 3. Run C++ unit & integration tests (available targets depend on build options)
ctest --test-dir build --output-on-failure

# 4. Run independent Python verifier self-test & repo hygiene check
python3 tests/verify_results.py --self-test
python3 tests/verify_results.py --check-repo
```

### 3.2 Windows Native Build (LLVM Clang + Ninja + Optional CUDA)

`golx` has zero POSIX/Linux OS dependencies and builds cleanly into a native Windows x64 binary (`build_win\golx.exe`) with full runtime AVX-512 / AVX2 / BMI2 SIMD dispatch and optional NVIDIA CUDA support.

> **Recommended Compilers on Windows**: Use **LLVM Clang (`clang++`)** (auto-paired with VS Build Tools `vcvars64.bat` / `cl.exe` for `nvcc` host compilation) or **MSYS2 / MinGW-w64 (`g++` or `clang++`)**.

**One-command PowerShell helper (`scripts/build.ps1`):**
```powershell
# CUDA-enabled native Windows build (recommended when NVIDIA CUDA Toolkit is installed)
.\scripts\build.ps1 -BuildDir build_win -ExtraCmakeArgs "-DGOLX_ENABLE_CUDA=ON"
ctest --test-dir build_win --output-on-failure

# CPU-only native Windows build (zero CUDA dependency)
.\scripts\build.ps1 -BuildDir build_win_cpu -ExtraCmakeArgs "-DGOLX_ENABLE_CUDA=OFF"
ctest --test-dir build_win_cpu --output-on-failure

.\build_win\golx.exe rule-info --rule B3/S23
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

### 4.2 `golx soup` — Random Soup Census (CPU SIMD & CUDA GPU)

```bash
# CPU multi-threaded B3/S23 C1 Catagolue hashsoup census
./build/golx soup --rule B3/S23 -n 100000 -s golx_demo_ --sym C1 --threads 8 --json soup_b3s23.json

# CUDA GPU-accelerated soup census across B3/S23, INT, MAP, or 128-hex (falls back to CPU if CUDA unavailable)
./build/golx soup --rule B3/S2-i34q -n 50000 -s tlife_demo_ --sym C1 --gpu --threads 8 --json soup_tlife_gpu.json
./build/golx soup --rule B2e3-jnqr8/S234cijrty -n 2000 --max-gen 1000 --backend auto --threads 8 --json soup_semiexp.json

# Independently verify sampled soups & all apgcodes
python3 tests/verify_results.py --mode soup --input soup_tlife_gpu.json
```

Key flags: `--rule <R>`, `-n/--soups <N>`, `-s/--seed <str>`, `--sym <C1|D2_+1|D4_+1|...>`, `--max-gen <N>` (default `25000`), `--stage-a-gen <N>` (default `256`), `--threads <N>`, `--use-hashsoup <0|1>`, `--sample-count <K>` (default `100`), `--gpu`, `--gpu-baseline`, `--backend <cpu|gpu|auto>` (default `cpu`), `--json <path>`, `--out <path>`.

### 4.3 `golx ship` — Spaceship & Knightship Search

```bash
# Find c/3 orthogonal even-symmetric ship (Turtle) in B3/S23
./build/golx ship --rule B3/S23 -v c/3 --sym even -w 6 -x 8 --threads 4 --max-solutions 1 --json ship_c3.json

# Search (2,1)c/6 knightship or resume an oblique partial RLE with best-partial export
./build/golx ship --rule B3/S23 -v "(2,1)c/6" --sym c1 -w 6 -x 10 --threads 8 --max-time 30 \
  --show-partials --partial-out best_partial.rle --json ship_knight.json
./build/golx ship --rule B3/S23 -v "(-1,-2)c/6" --sym c1 -w 2 -x 30 --threads 4 almost.rle --partial-out resumed.rle

# Independently verify all discovered spaceships
python3 tests/verify_results.py --mode ship --input ship_c3.json
```

Key flags: `--rule <R>`, `-v/--velocity <c/3|c/4d|(2,1)c/6>`, `--sym <c1|even|odd|gutter|diag>`, `-w/--width <W>`, `-x/--max-width <Wmax>`, `-l/--lookahead <L>`, `-j/--jumpahead <J>`, `--native-budget <N>`, `--exhaustive-wide` (disable heuristic branching caps in wide `>= 12` stages), `--max-solutions <K>`, `--max-time <sec>`, `--threads <N>`, `--seed <S>`, `--partial-out <path>` (writes RLE, or JSON metadata if `*.json`/`*.jsonl`), `--show-partials`, `--progress-stream`, `--json <path>` (strictly completed `"type":"ship"` records), plus positional `[partial.rle ...]`.

*Oblique Partial & Scaling Note*: `ship_engine` implements exact `P`-phase `SparseTileGrid` forward simulation for oblique partial seeding/resume (verified on both Sir Robin `p=6 (1,2) pop=293` and `almost.rle` in `tests/test_engines.cpp`). On narrow/medium searches (`c/3`, `c/4d`, `c/5`, and narrow `(2,1)c/6` `w=6..9`), `golx ship` achieves large speedups over `ikpx2`, while on wider oblique `(2,1)c/6` widths the speedup narrows as global SAT coupling grows.

### 4.4 `golx react` — Drifter, Oscillator, & Catalyst Search

```bash
# Drifter search from drift.cfg (with MiniCDCL background completion enabled)
./build/golx react --rule B3/S23 --mode drifter --input baselines/drift/drift/examples/stillater.cfg \
  --complete 1 --max-outcomes 10 --threads 4 --json react_drifter.json

# Catalyst placement search (CPU or CUDA GPU batch screening via --gpu / --backend gpu|auto)
./build/golx react --rule B3/S23 --mode catalyst --input glider.rle --catalysts catalysts.rle \
  --max-gen 64 --max-restore-gen 40 --max-outcomes 16 --gpu --threads 4 --json react_cat.json

# Independently verify outcomes
python3 tests/verify_results.py --mode react --strict-complete --input react_drifter.json
python3 tests/verify_results.py --mode react --catalyst --strict-complete --input react_cat.json
```

Key flags: `--rule <R>`, `--mode <drifter|catalyst>`, `--input <file|->`, `--classic`, `--catalysts <lib.rle>`, `--max-changed <C>`, `--max-size <WxH>`, `--max-gen <G>`, `--max-restore-gen <G>`, `--complete <0|1>`, `--drop-incomplete`, `--skip-stable`, `--skip-fizzle`, `--min-period <P>`, `--max-outcomes <K>`, `--max-time <sec>`, `--threads <N>`, `--seed <S>`, `--gpu`, `--backend <cpu|gpu|auto>`, `--json <path>`.

### 4.5 `golx gun` — Periodic Glider & Spaceship Gun Search (CPU & GPU)

```bash
# Soup-mode gun search on INT rule B3/S2-i34q with D2_+1 symmetry on GPU
./build/golx gun --rule B3/S2-i34q --mode soup --sym D2_+1 -n 32768 -s m5_int_gun_ \
  --screen-gen 512 --max-gen 2048 --max-solutions 0 --gpu --threads 8 --json guns_tlife.json

# Reaction-mode gun search from an incomplete active core (auto-filtered catalysts + perturbations)
./build/golx gun --rule B3/S23 --mode reaction --input gosper_part.rle --sym C1 \
  --screen-gen 256 --max-gen 1024 --gpu --threads 8 --json guns_reaction.json

# Independently verify all discovered glider/spaceship guns
python3 tests/verify_results.py --mode gun --input guns_tlife.json
```

Key flags: `--rule <R>`, `--mode <soup|reaction>` (default `soup`), `-n/--soups <N>` (default `100000`), `-s/--seed <str>`, `--sym <S>` (reaction mode supports `C1`, `D2_+1`, `D2_+2`, `C2_1`, `C2_2`, `C2_4`), `--size <WxH>` (`1..48`, default `16x16`), `--density <P>` (`1..99`, default `50`), `--use-hashsoup <0|1>` (default `1`), `--input <file.rle|->` (required for `--mode reaction`), `--catalysts <lib.rle>`, `--screen-gen <G>` (default `512`), `--max-gen <G>` (default `4096`), `--min-period <P>` (default `4`), `--max-period <P>` (default `256`), `--max-solutions <K>` (default `10`, `0` = exhaust), `--max-time <sec>`, `--threads <N>`, `--gpu`, `--backend <cpu|gpu|auto>`, `--json <path>`.

### 4.6 `golx verify` — Independent Pattern & Gun Verification

```bash
# Verify a spaceship RLE with exact minimal period and displacement
./build/golx verify --rule B3/S23 --rle glider.rle --period 4 --dx 1 --dy 1

# Verify a periodic glider/spaceship gun RLE (auto-detects RLE header rule and period)
./build/golx verify --gun gosper_gun.rle

# Auto-detect stabilization/periodicity from stdin
printf 'x = 3, y = 1, rule = B3/S23\n3o!\n' | ./build/golx verify --max-gen 128
```

### 4.7 Machine-Readable Streaming Protocol (`--progress-stream` / `GOL_DESKTOP_PROGRESS=1`)

All seven subcommands (`soup`, `ship`, `react`, `gun`, `verify`, `rule-info`, `bench`) support `--progress-stream` (and alias `--stream-progress`), as well as the `GOL_DESKTOP_PROGRESS=1` environment variable for backward compatibility with GUI/orchestrator front-ends. When enabled, `golx` emits thread-safe, newline-delimited status lines to `stderr` while keeping `stdout` clean:

- `@lut <512-bit string>`: Canonical 512-entry `0`/`1` rule lookup table for the active rule.
- `@golx <phase> <done> <nodes>`: Throttled (~80 ms) and end-of-phase progress counters (`soups`, `search`, `verify`, `rule`, `batches`, `sparse`).
- `@record <json>`: Real-time JSON record emitted immediately whenever `ship`, `react`, or `gun` accepts a unique verified solution (matching `--json` record schemas).

> Note: On `golx ship`, passing `--exhaustive-wide` (or running an untimed streaming search with `--progress-stream` / `GOL_DESKTOP_PROGRESS=1` and `--max-time 0`) disables the bounded `max_children = 4` branch cap at width `>= 12` so all branches up to the requested `--max-solutions` are explored.

```bash
# Stream rule LUT, progress counters, and live JSON records to stderr
./build/golx gun --rule B3/S2-i34q --mode soup --sym D2_+1 -n 8192 --gpu --progress-stream
GOL_DESKTOP_PROGRESS=1 ./build/golx rule-info --rule B3/S23
```

---

## 5. Testing, Benchmarks & Further Documentation

### Qualified T4 optimization profile (fresh final acceptance)

The standalone profile `scripts/run_qualified_t4.sh` opts into all features of the qualified V15 configuration; ordinary CLI and library defaults are unchanged. On Linux x86-64 with CUDA:

```bash
cmake -S . -B build-t4 -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGOLX_EXPERIMENTAL_RESIDENT24=ON
cmake --build build-t4 -j2
scripts/run_qualified_t4.sh ./build-t4/golx soup --backend gpu --rule B3/S23 --sym C1 -s gpubench_b3s23_ -n 100000 --max-gen 25000 --threads 2
```

The wrapper preserves explicit environment values (including `0` and empty values); eligibility checks and fallbacks remain in the engine. The wrapper does not force a backend or change CUDA connection settings. The integrated V15 engine and actual profile wrapper were rebuilt and independently measured on a fresh Colab T4. All six full outputs matched the corrected historical reference.

| Case | Target | Prior V14 | Prior V15 | Final fresh T4 |
| :--- | ---: | ---: | ---: | ---: |
| G1 B3/S23 Life C1, 100k random soups | 5× | 3.088× | 2.310× | 2.970× |
| G2 tLife C1, 50k random soups | 6× | 5.429× | **6.423×** | 5.830× |
| G3 semi-explosive INT, 2k random soups | 10× | **10.999×** | **10.238×** | **11.298×** |
| G4 tLife gun soup, 32,768 candidates | 6× | **6.190×** | 5.914× | **6.177×** |
| G5 Life gun soup, 32,768 candidates | 15× | **16.290×** | **15.532×** | **15.573×** |
| G6 Life gun reaction, partial Gosper input | 10× | **11.276×** | **13.336×** | **12.181×** |
| Geometric mean | 8× | 7.708× | 7.556× | 7.823× |

All three runs use the same three correctness corrections in the historical reference and pass their recorded correctness gates. The final fresh run has the best qualified full-suite geometric mean (7.823×), with 4/6 individual targets met: G1, G2 and the 8× geometric mean remain below target. The best per-case observations come from different runs, not a measured combined speed record. V15 includes V14 plus the exact phase atlas, whose G2-specific improvement was 1.0856× (paired median, 9/9). See [full T4 evidence and reproduction](docs/BENCHMARKS.md#fresh-t4-acceptance), [architecture](docs/ALGORITHM.md#qualified-soup-paths), and the [separate CPU comparison](docs/BENCHMARKS.md#external-cpu-comparison). No direct comparison to an uncorrected historical executable is claimed.

1. **Unit & Integration Tests**: `ctest --test-dir build --output-on-failure` (or `build_win` on Windows) runs all configured suites, including rules, core solver, engines, CUDA/gun and supplemental correctness tests, covering exhaustive 512-mask GPU-vs-CPU parity across all 102 INT classes / `MAP` / `128-hex`, `hashsoup` parity, `soup` / `catalyst` / `gun` parity, `almost.rle` / Sir Robin oblique resume, and non-CUDA CPU fallback.
2. **Independent Oracle Verification**: `python3 tests/verify_results.py --self-test` and `--check-repo` validate the zero-C++-dependency Python verifier and strict EN/ZH markdown pairing. [Revision comparison](docs/BENCHMARKS.md#revision-comparison) covers CPU and CUDA searches and checks outputs and screening counts.
3. **Historical RTX 4060 GPU Benchmark Highlights (`python scripts/run_benchmarks.py --mode gpu-bench`)**:
   Measured on **AMD Ryzen 7 8745H** (`T=8`, AVX-512) + **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB`, SM `8.9`, CUDA `12.8`) with 3-trial medians and 100% `verify_results.py` pass:
   - **`golx soup` (`--gpu` vs. 8-thread CPU & `--gpu-baseline`)**:
     - `B3/S23` (`100k`, `max_gen=25000`): **`108,302.2 soups/s`** (`0.923s`, peak `117,090.3`) — **`2.628x`** vs 8-thread CPU, **`41.29x`** vs `--gpu-baseline` (also fixing baseline's odd-phase bug);
     - `B3/S2-i34q` (`50k`, `max_gen=25000`): **`118,041.1 soups/s`** (`0.424s`, peak `118,873.4`) — **`4.475x`** vs 8-thread CPU, **`21.485x`** vs `--gpu-baseline`;
     - `B2e3-jnqr8/S234cijrty` (`2k`, `max_gen=1000`): **`863.4 soups/s`** (`2.316s`, peak `870.9`) — **`2.270x`** vs 8-thread CPU, **`13.214x`** vs `--gpu-baseline`.
   - **`golx gun` (`--backend gpu` vs. 8-thread `--backend cpu`, exact gun-set parity)**:
     - `B3/S2-i34q` `--mode soup` (`D2_+1`, `32,768` soups, **`47` verified guns**): **`98,337.2 cands/s`** (`0.333s`, **`13.623x`** vs 8-thread CPU);
     - `B3/S23` `--mode soup` (`C1`, `32,768` soups): **`15,137.9 cands/s`** (`2.165s`, **`5.565x`** vs 8-thread CPU);
     - `B3/S23` `--mode reaction` (`C1`, Gosper-component, **`6` verified `p=30` guns**): **`36,574.5 cands/s`** (`1.035s`, **`8.867x`** vs 8-thread CPU).
4. **Gate-1 CPU Parity Benchmarks (`B1`–`B7`, commit `aee53cb`)**: See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for controlled equal-thread CPU comparisons (`7.09x`–`7.52x` on INT `soup`, `28.33x`–`59.75x` on narrow/medium `ship`, `1.40x`–`10.65x` on `react`, plus honest `(2,1)c/6` wide-knightship scope).
5. **Algorithmic Deep Dive**: See [docs/ALGORITHM.md](docs/ALGORITHM.md) for the mathematical and architectural design of all four engines, the multi-rule compiler, and the CUDA GPU kernels.

---

## 6. License

`golx` (`gol_search`) is released under the **Apache License, Version 2.0**. See the [LICENSE](LICENSE) file in the repository root for full terms and conditions.
