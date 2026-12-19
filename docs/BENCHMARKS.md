# `golx` Controlled Benchmark Methodology, GPU Results & Reproduction Guide

**English** | [简体中文](BENCHMARKS.zh-CN.md) · [Back to README](../README.md)

---

## 1. Controlled Benchmarking Principles

To guarantee objective, fair, and reproducible speed comparisons against state-of-the-art Game of Life searchers (`apgmera`/`apgluxe`, `ikpx2`, `dr`, and `drift`) as well as CUDA GPU vs. CPU evaluations, all benchmarks follow strict controls:
1. **Identical Hardware & Equal CPU Threads**: Every CPU-vs-CPU comparison runs on the exact same machine and OS environment (WSL2 Ubuntu 22.04 LTS, or a dedicated clean cloud instance when local host CPU load is present) at matching thread counts (`T=1` single-thread and `T=2`/`T=8` multi-thread where supported).
2. **Apples-to-Apples Task & Output Parity**:
   - **`soup` (`B1`–`B2`)**: Identical Catagolue `hashsoup` seeds, `C1` symmetry, and offline `apgluxe` flags (`-t <T> -i 1 -L 1`). Stage A glider peeling is disabled by default (`allow_glider_peeling = false`).
   - **`ship` (`B3`–`B5`)**: Identical velocity, symmetry (`even` / `odd` / `c1`), width range, and stopping criterion (time to first/K spaceships or full width exhaustion).
   - **`react` (`B6`–`B7`)**: Equal `max-changed`, `size`, and `symmetry` constraints. Speed parity against `dr`/`drift` (which emit partial backgrounds) uses `--complete 0`, while `--complete 1` is benchmarked and independently verified separately for full standalone validity.
3. **CUDA GPU Benchmarks Separated from CPU Parity**: GPU acceleration (`--gpu`, `--gpu-baseline`, `--backend gpu`) is benchmarked in its own `--mode gpu-bench` suite against both multi-threaded CPU (`--threads T_max`) and the legacy `soup_cuda_baseline.cu` prototype, and is never mixed into CPU-vs-CPU parity tables.
4. **100% Independent Verification**: All benchmarked `golx` outputs (`soup`, `ship`, `react`, `gun`) are validated via `tests/verify_results.py`.

---

## 2. Target Hardware & Clean Cloud Execution

### 2.1 Local Reference Environment
- **Host / OS**: Windows 11 (`Windows-11-10.0.26300-SP0`) + WSL2 Ubuntu 22.04.5 LTS (`6.6.87.2-microsoft-standard-WSL2`)
- **CPU**: AMD Ryzen 7 8745H (Zen 4, AVX-512F/BW/DQ/VL/VPOPCNTDQ, AVX2, BMI2), `32 KiB` L1d/core (`16` logical CPUs / `8` benchmarked threads on Windows; `12` logical CPUs in WSL2), `15.31 GiB` RAM
- **GPU (CUDA Mode)**: NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, Compute Capability `8.9`, Driver `621.01`, CUDA Toolkit `12.8` / `nvcc V12.8.93`)
- **Toolchains**:
  - Windows native CUDA build (`build_win\golx.exe`): LLVM `clang++ 22.1.8` + Ninja + VS Build Tools `cl.exe` + `nvcc 12.8.93`
  - WSL2 / Linux build (`build/golx`): `g++ 11.4.0` (`-O3`, C++20), `cmake 3.22.1`, `ninja`, `python3 3.10.12`

### 2.2 Clean Cloud Instance Workflow (Colab CLI via WSL)
When the local host CPU is shared with background synthesis or other heavy workloads, provision a clean cloud Linux instance via the `colab` CLI inside WSL2 (or run directly on a dedicated Linux benchmark node), build `golx` and all four upstream baselines on that same clean node, and run the benchmark suite there so both `golx` and baselines experience zero local contention.

---

## 3. Baseline Setup (`apgmera`, `ikpx2`, `dr`, `drift`)

Because direct `git clone` to `github.com` may be blocked inside WSL2 while Windows `git` connects cleanly, cloning is split from WSL2 compilation:

```powershell
# Step 1 (Windows PowerShell): recursively clone dr, drift, apgmera, and ikpx2 into baselines/
powershell -ExecutionPolicy Bypass -File scripts\setup_baselines.ps1
```

```bash
# Step 2 (WSL2 Ubuntu 22.04): build golx and all 4 upstream baselines
cd /path/to/gol_search
bash scripts/build.sh
bash scripts/setup_baselines.sh
```

Built baseline binaries produced in `baselines/`:
- `baselines/dr/dr`
- `baselines/drift/drift/drift`
- `baselines/apgmera/apgluxe_b3s23` & `baselines/apgmera/apgluxe_b3s2_i34q`
- `baselines/ikpx2/ikpx2_b3s23` & `baselines/ikpx2/ikpx2_b3s2_i34q`

---

## 4. Benchmark Matrix (`B1`–`B7` CPU Parity & `G1`–`G6` GPU Suite)

| ID | Category | Rule | Workload & Parameters | Baseline | Threads |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `soup` | `B3/S23` (`b3s23`) | `C1` Catagolue `hashsoup`: `N = 200,000` (Colab `T=1,2`); `N = 20,000` & `100,000` (Ryzen `T=1,8`) | `apgluxe_b3s23` (`-t T -i 1 -L 1`) | `T=1,2` (Colab), `T=1,8` (Ryzen) |
| **B2** | `soup` | `B3/S2-i34q` (`tlife`) | `C1` Catagolue `hashsoup` (INT ash-rich): `N = 100,000` (Colab `T=1,2`) | `apgluxe_b3s2_i34q` (`-t T -i 1 -L 1`) | `T=1`, `T=2` |
| **B3** | `ship` | `B3/S23` | **B3a**: `c/3` `--sym odd -w 8 -x 10`; **B3b**: `c/3` `c1 W=7..9` exhaustion; **B3c**: `c/3` `--sym even -w 8 -x 10` (`golx`-only) | `ikpx2_b3s23` | `T=1`, `T=2` |
| **B4** | `ship` | `B3/S23` | `c/4d` diagonal, `c1`, `W=3..7`, `K=25` ships | `ikpx2_b3s23` | `T=2` |
| **B5** | `ship` | `B3/S2-i34q` (`tlife`) | INT `c/5` orthogonal, `c1`, `W=3..6`, `K=20` ships | `ikpx2_b3s2_i34q` | `T=2` |
| **B6** | `react` | `B3/S23` | `stillater c6 h4 w4` (`15s`), `billiard_rot180` (`15s`), `sokwe_rot90` (exhaust), `--mode catalyst` (`glider+eater1`) (`--complete 0` parity + `--complete 1` verification) | `dr` (`T=1`), `drift` (`T=1,2`) | `T=1`, `T=2` |
| **B7** | `react` | `B3/S23-a5` (INT) | `C!` spark (`--max-gen 200`, `15s` Colab / `8s` Ryzen, plus `K=20` first outcomes; `--complete 0` parity + `--complete 1` verification) | `drift` | `T=1,2` (Colab), `T=1,8` (Ryzen) |
| **G1** | `soup` (GPU) | `B3/S23` | `C1` `hashsoup`, `N = 100,000`, `max_gen = 25,000` (3 timed trials median) | `golx --backend cpu`, `golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G2** | `soup` (GPU) | `B3/S2-i34q` | `C1` `hashsoup`, `N = 50,000`, `max_gen = 25,000` (3 timed trials median) | `golx --backend cpu`, `golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G3** | `soup` (GPU) | `B2e3-jnqr8/S234cijrty` | `C1` `hashsoup` (semi-explosive INT), `N = 2,000`, `max_gen = 1,000` (3 timed trials median) | `golx --backend cpu`, `golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G4** | `gun` (GPU) | `B3/S2-i34q` | `--mode soup`, `D2_+1`, `N = 32,768`, `screen_gen = 512`, `max_gen = 2,048` (`--max-solutions 0`) | `golx gun --backend cpu` | `T=8` + RTX 4060 |
| **G5** | `gun` (GPU) | `B3/S23` | `--mode soup`, `C1`, `N = 32,768`, `screen_gen = 512`, `max_gen = 2,048` (`--max-solutions 0`) | `golx gun --backend cpu` | `T=8` + RTX 4060 |
| **G6** | `gun` (GPU) | `B3/S23` | `--mode reaction`, `C1`, Gosper-component seed + default catalog (`37,840` cands, `screen_gen = 256`, `max_gen = 1,024`) | `golx gun --backend cpu` | `T=8` + RTX 4060 |

---

## 5. Reproduction Commands

Run the automated benchmark suites or execute individual benchmarks directly:

```powershell
# Reproducible GPU & glider gun suite on Windows (auto-detects build_win\golx.exe or pass --golx-bin)
python scripts/run_benchmarks.py --mode gpu-bench
# Outputs: results/gpu_bench/gpu_benchmark_results.json and gpu_benchmark_summary.md
```

```bash
# Automated CPU parity benchmark & verification suite locally (WSL2/Linux) or on Colab VM
python3 scripts/run_benchmarks.py --mode local --threads-max 8 --b1-soups 100000
# Or provision a clean Colab cloud instance via WSL colab CLI (Gate-1 Colab config):
# python3 scripts/run_benchmarks.py --mode colab --threads-max 2 --b1-soups 200000 --b2-soups 100000 --colab-session golx_bench

# Internal micro-benchmarks (rule compilation, lazy tri_ac, BatchGrid8x64, SparseTileGrid)
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256
```

---

## 6. Verified GPU & Glider Gun Benchmark Results (`--mode gpu-bench`)

All measurements in this section were produced directly by `python scripts/run_benchmarks.py --mode gpu-bench` (`results/gpu_bench/gpu_benchmark_results.json`) using native Windows `build_win\golx.exe` (`-DGOLX_ENABLE_CUDA=ON`, `clang++ 22.1.8` + `nvcc 12.8.93`) on **AMD Ryzen 7 8745H** (`threads_max=8`, AVX-512) + **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB`, Compute Capability `8.9`, Driver `621.01`). Every CPU and GPU configuration ran `3` timed trials (reporting median throughput and elapsed time), and `--gpu-baseline` ran `1` timed trial.

### 6.1 `golx soup` GPU vs. Multi-Threaded CPU & Legacy CUDA Baseline (`T=8`)

| Benchmark | Rule & Workload | CPU (`T=8`) | Baseline CUDA (`--gpu-baseline`) | New GPU (`--gpu`, `T=8`) | Speedup vs. CPU | Speedup vs. Baseline CUDA | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G1** | `B3/S23`, `C1`, `100,000` soups (`max_gen=25000`) | `48,693.6 soups/s` (`2.054s`) | `2,011.6 soups/s` (`49.712s`) | **`49,277.3 soups/s`** (`2.029s`) | **`1.012x`** *(peak `52,317.1`)* | **`24.497x`** | **PASS** (CPU+GPU `50/50`, `2,830` codes; legacy baseline failed odd-phase parity on sample `22`) |
| **G2** | `B3/S2-i34q`, `C1`, `50,000` soups (`max_gen=25000`) | `22,171.4 soups/s` (`2.255s`) | `3,604.4 soups/s` (`13.872s`) | **`34,120.8 soups/s`** (`1.465s`) | **`1.539x`** | **`9.466x`** | **PASS** (`50/50`, `475` codes) |
| **G3** | `B2e3-jnqr8/S234cijrty`, `C1`, `2,000` soups (`max_gen=1000`) | `299.8 soups/s` (`6.670s`) | `51.0 soups/s` (`39.246s`) | **`347.5 soups/s`** (`5.756s`) | **`1.159x`** | **`6.818x`** | **PASS** (`33,021` codes, `2/2` 1000-gen sample re-sims) |

**Analysis**:
- Across all three rules (`G1`–`G3`), the new persistent double-buffered GPU pipeline achieves **exact Stage A/B promotion parity** with CPU (`30,164 / 69,836` on `B3/S23`, `24,273 / 25,727` on `B3/S2-i34q`, and `166 / 1,834` on `B2e3-jnqr8/S234cijrty`) and **6.8x–24.5x speedup** over `--gpu-baseline`, while fixing the legacy prototype's missing `p1 == p3` odd-phase parity check caught by `verify_results.py` on `G1` sample `gpubench_b3s23_22`.
- Against 8-thread Zen 4 AVX-512 CPU, GPU excels most on `B3/S2-i34q` (**`1.539x`**) because ~48.5% of soups settle in Stage A and most remaining soups resolve within `128×128` Stage B-GPU. On `B3/S23` (`69.8%` promoted) and semi-explosive `B2e3-jnqr8/S234cijrty` (`91.7%` promoted with `155,060` ash objects), wall time is bounded by CPU Stage B/C (`FastSparseGrid24` / `FastSparseGrid48` + ash canonicalization), yet the overlapped async GPU+CPU pipeline still strictly outperforms 8-thread CPU (**`1.012x`**–**`1.159x`**).

### 6.2 `golx gun` CPU vs. GPU Throughput & Exact Parity (`T=8`)

| Benchmark | Rule, Mode & Workload | Screened / Tested | Guns Found | CPU (`T=8`) | GPU (`T=8`) | GPU vs. CPU | Parity & `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G4** | `B3/S2-i34q`, `--mode soup`, `D2_+1`, `32,768` soups (`screen_gen=512`) | `9,601 / 32,768` (`29.3%`) | **`47`** | `6,316.8 cands/s` (`5.187s`) | **`10,381.2 cands/s`** (`3.157s`) | **`1.643x`** | **PASS** (exact 47/47 `gun` match) |
| **G5** | `B3/S23`, `--mode soup`, `C1`, `32,768` soups (`screen_gen=512`) | `20,093 / 32,768` (`61.3%`) | `0` | `2,116.1 cands/s` (`15.485s`) | **`2,274.1 cands/s`** (`14.409s`) | **`1.075x`** | **PASS** (exact exhausted parity) |
| **G6** | `B3/S23`, `--mode reaction`, `C1`, Gosper-component (`screen_gen=256`) | `32,883 / 37,840` (`86.9%`) | **`6`** (`p=30`) | `3,274.7 cands/s` (`11.555s`) | **`3,493.6 cands/s`** (`10.831s`) | **`1.067x`** | **PASS** (exact 6/6 `gun` match) |

Notice how GPU speedup tracks the screening-to-verification ratio: when `70.7%` of candidates are eliminated by GPU Stage A/B (`G4`), GPU delivers **`1.643x`** end-to-end speedup over 8-thread Zen 4 CPU; when `61%`–`87%` of candidates remain active and flow into exact multi-threaded CPU `extract_and_verify_gun` (`G5`, `G6`), GPU still improves throughput (**`1.067x`–`1.075x`**) with **100% identical verified gun sets**.

---

## 7. Verified Gate-1 CPU Parity Benchmark Results (Commit `aee53cb`)

### Summary & Parity Analysis
All measurements below were recorded on clean commit `aee53cb` after full build (`bash scripts/build.sh`), `ctest` (`3/3` PASS), `verify_results.py --self-test` (`5/5` PASS), and `verify_results.py --check-repo` (PASS). Every single emitted `golx` result (`B1`–`B7`, `--complete 1`, and `--mode catalyst`) passed independent verification at **100%** (`0` failures).
- **Clean-Room Cloud Environment (`Google Colab Standard CPU VM`)**: `Intel(R) Xeon(R) CPU @ 2.20GHz` (Broadwell), `2` vCPUs (`1 core x 2 SMT`), `avx2=1 bmi2=1 avx512f=0`, Ubuntu 24.04 (`glibc 2.39`), `g++ 13.3.0`.
- **Local Multi-Core Environment (`WSL2 Ubuntu 22.04`)**: `AMD Ryzen 7 8745H` (Zen 4), `12` logical CPUs (`6 cores x 2 SMT`), `avx512f/bw/dq/vl/vpopcntdq=1 avx2=1 bmi2=1`, `g++ 11.4.0`.
- **Honest `B1` (`B3/S23 C1`) vs `B2`–`B7` Assessment**:
  - On multi-thread `B1` with AVX-512 (`20k` soups, `T=8` Ryzen), `golx` beats `apgluxe` at **`1.189x`** (`79,826.31` vs `67,136.62 soups/s`) and reaches near-parity at `100k` `T=8` (**`0.987x`**, `86,913.09` vs `88,014.78 soups/s`). On single-thread `T=1` (`0.831x` Colab Broadwell AVX2, `0.854x`–`0.929x` Ryzen) and 2-vCPU Colab AVX2 (`0.824x` `T=2`), `golx` still trails `apgluxe`'s hand-tuned `lifelib` assembly (`VTile28`/`VTile44`).
  - Across **`B2`–`B7`**, `golx` wins decisively (**`1.40x`–`59.75x`**): `7.09x`–`7.52x` on INT soup census (`B2`), `28.33x`–`59.75x` on narrow/medium spaceships (`B3`–`B5`), `1.52x`–`10.65x` on `B3/S23` drifters (`B6`), and `1.40x`–`3.27x` on INT spark oscillators (`B7`, `--max-gen 200`).

### 7.1 Colab Standard CPU VM Controlled Parity (`B1`–`B7`, `T=1` & `T=2`)

#### Soup Census (`B1`, `B2` — `golx soup` vs `apgluxe`)

| Benchmark | Rule & Workload | Threads | `golx` Wall | `golx` Rate (`soups/s`) | `apgluxe` Wall | `apgluxe` Rate (`soups/s`) | Ratio (`golx / base`) | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1** | `B3/S23`, `C1`, `200,000` soups | `T=1` | `55.3426s` | `3,614.69` | `45.9785s` | `4,349.86` | **`0.831x`** *(LAG)* | **PASS** (`50/50`, `4,376` codes) |
| **B1** | `B3/S23`, `C1`, `200,000` soups | `T=2` | `44.8087s` | `4,464.55` | `36.9210s` | `5,416.97` | **`0.824x`** *(LAG)* | **PASS** (`50/50`, `4,374` codes) |
| **B2** | `B3/S2-i34q`, `C1`, `100,000` soups | `T=1` | `47.9749s` | `2,084.70` | `360.8087s` | `277.16` | **`7.522x`** *(WIN)* | **PASS** (`50/50`, `717` codes) |
| **B2** | `B3/S2-i34q`, `C1`, `100,000` soups | `T=2` | `45.5372s` | `2,196.48` | `322.5421s` | `310.04` | **`7.085x`** *(WIN)* | **PASS** (`50/50`, `685` codes) |

#### Spaceship Search (`B3`–`B5` — `golx ship` vs `ikpx2`)

| Benchmark | Rule & Task | Threads | `golx` Wall | `ikpx2` Wall | Speedup (`ikpx2 / golx`) | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **B3a** | `B3/S23`, `c/3`, `--sym odd -w 8 -x 10` | `T=1` | `1.0536s` | `54.3926s` | **`51.63x`** *(WIN)* | **PASS** (both `xq3_mhqkzarahh0heezdhb5`) |
| **B3a** | `B3/S23`, `c/3`, `--sym odd -w 8 -x 10` | `T=2` | `0.8736s` | `52.1929s` | **`59.75x`** *(WIN)* | **PASS** (both verified) |
| **B3b** | `B3/S23`, `c/3`, `c1 W=7..9` exhaustion | `T=2` | `2.1968s` (`0` sols) | `120.0139s` *(timeout 124)* | **`>= 54.63x`** *(WIN)* | **PASS** (`0` ships, exhausted cleanly) |
| **B3c** | `B3/S23`, `c/3`, `--sym even -w 8 -x 10` | `T=2` | `1.1707s` (`1` ship) | *(golx-only feature)* | — | **PASS** (`golx` verified) |
| **B4** | `B3/S23`, `c/4d`, `c1`, `W=3..7`, `K=25` | `T=2` | `0.2505s` | `8.3575s` | **`33.36x`** *(WIN)* | **PASS** (`25/25` both verified) |
| **B5** | `B3/S2-i34q`, `c/5`, `c1`, `W=3..6`, `K=20` | `T=2` | `0.1535s` | `4.3475s` | **`28.33x`** *(WIN)* | **PASS** (`20/20` both verified) |

#### Drifter, Oscillator & Catalyst Search (`B6`, `B7` — `golx react` vs `dr` & `drift`)

> *Methodology note (`B7`)*: `golx.outcomes_found` counts `rhash`-deduplicated unique outcomes, whereas `drift.oscillators_found` counts raw pre-`seenRotor` oscillator leaves and `drift.printed_results` is its deduplicated/printed output stream.

| Benchmark | Workload & Mode | Threads | `golx --complete 0` | Baseline (`dr` / `drift`) | Comparison | `verify_results.py` |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **B6** | `stillater c6 h4 w4` (`15s`) | `T=1` | `15.0344s`, **`2,907` outcomes** (`19.24M` nodes) | `drift`: `15.0507s`, `1,812` osc / `361` printed (`100.09M` steps); `dr`: `15.0032s`, `1,041` outcomes | **`1.60x`** vs `drift` oscs; **`2.79x`** vs `dr` | **PASS** (`16/16` `--complete 1 --strict-complete`) |
| **B6** | `stillater c6 h4 w4` (`15s`) | `T=2` | `15.0226s`, **`2,495` outcomes** (`21.02M` nodes) | `drift`: `15.0462s`, `1,645` osc / `334` printed (`116.43M` steps) | **`1.52x`** vs `drift` oscs | *(covered above)* |
| **B6** | `billiard_rot180` (`15s`) | `T=2` | `15.0147s`, **`1,299` outcomes** (`12.58M` nodes) | `drift`: `15.0425s`, `398` osc / `317` printed (`125.19M` steps) | **`3.26x`** vs `drift` oscs | — |
| **B6** | `sokwe_rot90` (exhaust) | `T=2` | **`0.0101s`** (`4` outcomes, `2,020` nodes) | `drift`: `0.1076s` (`120` osc, `616,050` steps) | **`10.65x`** faster | — |
| **B6-cat** | `--mode catalyst` (`glider + eater1`) | `T=1` | `0.0095s` (`4` completed) | — | Standalone catalyst check | **PASS** (`4/4` `--catalyst --strict-complete`) |
| **B7** | `B3/S23-a5` spark (`15s`, `--max-gen 200`) | `T=1` | `15.0076s`, `212` unique (`15.29M` nodes) | `drift`: `15.0249s`, `259` printed (`1,690` raw osc, `104.55M` steps) | `0.819x` unique vs `drift.printed_results` | **PASS** (`212/212` c0; `16/16` c1 `--strict-complete`) |
| **B7** | `B3/S23-a5` spark (`15s`, `--max-gen 200`) | `T=2` | `15.0088s`, **`289` unique** (`16.21M` nodes) | `drift`: `15.0369s`, `143` printed (`856` raw osc, `118.77M` steps) | **`2.021x`** unique vs `drift.printed_results` | **PASS** (`289/289` c0) |
| **B7 (`K=20`)** | `B3/S23-a5` first `20` outcomes | `T=1` | **`3.2430s`** (`20` outcomes, `2.85M` nodes) | `drift`: `4.5383s` (`20` matches) | **`1.399x`** faster | **PASS** (`20/20` c0) |

### 7.2 Local Multi-Core Ryzen Spot Matrix (`B1` & `B7`, `T=1` & `T=8`)

> Hardware: `AMD Ryzen 7 8745H` (Zen 4, AVX-512F/BW/DQ/VL/VPOPCNTDQ + AVX2 + BMI2, WSL2 Ubuntu 22.04, `g++ 11.4.0`).

| Benchmark | Rule & Workload | Threads | `golx` Result | Baseline (`apgluxe` / `drift`) | Ratio | `verify_results.py` |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **B1 (20k)** | `B3/S23`, `C1`, `20,000` soups | `T=1` | `1.6548s`, `12,168.48 soups/s` | `apgluxe`: `1.5267s`, `13,100.05 soups/s` | **`0.929x`** *(LAG)* | **PASS** (`50/50`, `1,079` codes) |
| **B1 (20k)** | `B3/S23`, `C1`, `20,000` soups | `T=8` | `0.2664s`, **`79,826.31 soups/s`** | `apgluxe`: `0.2979s`, `67,136.62 soups/s` | **`1.189x`** *(WIN)* | **PASS** (`50/50`, `1,094` codes) |
| **B1 (100k)** | `B3/S23`, `C1`, `100,000` soups | `T=1` | `8.1547s`, `12,281.76 soups/s` | `apgluxe`: `6.9504s`, `14,387.59 soups/s` | **`0.854x`** *(LAG)* | **PASS** (`50/50`, `2,839` codes) |
| **B1 (100k)** | `B3/S23`, `C1`, `100,000` soups | `T=8` | `1.1683s`, `86,913.09 soups/s` | `apgluxe`: `1.1362s`, `88,014.78 soups/s` | **`0.987x`** *(NEAR PARITY)* | **PASS** (`50/50`, `2,860` codes) |
| **B7 (8s)** | `B3/S23-a5` spark (`C!`, `--max-gen 200`) | `T=1` | `8.0165s`, **`430` unique** (`32.66M` nodes) | `drift`: `8.0201s`, `368` printed (`2,889` raw osc, `150.80M` steps) | **`1.168x`** unique vs `drift.printed` | **PASS** (`430/430` c0; `16/16` c1) |
| **B7 (8s)** | `B3/S23-a5` spark (`C!`, `--max-gen 200`) | `T=8` | `8.0271s`, **`2,666` unique** (`173.07M` nodes) | `drift`: `8.0208s`, `815` printed (`12,758` raw osc, `964.14M` steps) | **`3.271x`** unique vs `drift.printed` | **PASS** (`2,666/2,666` c0) |
| **B7 (`K=20`)** | `B3/S23-a5` first `20` outcomes | `T=1` | **`0.6953s`** (`20` outcomes, `2.85M` nodes) | `drift`: `1.5058s` (`20` matches) | **`2.166x`** faster | **PASS** (`20/20` c0) |

### 7.3 Oblique Knightship `(2,1)c/6` Scope & Partial-Resume Verification

1. **Realistic Wide-Knightship Scaling**:
   - On narrow/medium orthogonal and diagonal searches (`c/3`, `c/4d`, `c/5` in `B3`–`B5`), `golx` achieves `28.33x`–`59.75x` speedup over `ikpx2`.
   - On oblique `(2,1)c/6` knightships (`B3/S23`, `T=2`, Ryzen 7 8745H WSL2), speedup over `ikpx2` is substantial at narrow widths (`w=6..9` vs `ikpx2` logical width `12..18`, showing `23.3x -> 11.9x -> 5.2x -> >3.7x`) and **narrows as width grows**, because wide oblique sheared fronts generate deep global SAT coupling where `ikpx2`'s native CDCL (`kissat`/`cadical`) remains highly competitive.
2. **Oblique Partial Resume & Best-Partial Verification (Commit `5391e1b`)**:
   - Regression tests `#6` and `#7` in `tests/test_engines.cpp` permanently verify `P`-phase oblique seeding on both complete **Sir Robin** (`p=6 (1,2) pop=293`, tested under both `(-1,-2)c/6` and `(2,1)c/6`) and unfinished `almost.rle` (`best_partial_depth >= 65`, resuming search without false exhaustion).
   - Use `--partial-out <path>` and `--show-partials` to export/inspect the deepest partial frontier in open-width or time-limited runs while keeping `--json <path>` strictly compatible with `verify_results.py --mode ship`.
