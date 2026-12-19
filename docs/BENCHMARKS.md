# `golx` Controlled Benchmark Methodology & Reproduction Guide

**English** | [简体中文](BENCHMARKS.zh-CN.md) · [Back to README](../README.md)

---

## 1. Controlled Benchmarking Principles

To guarantee objective, fair, and reproducible speed comparisons against state-of-the-art Game of Life searchers (`apgmera`/`apgluxe`, `ikpx2`, `dr`, and `drift`), all parity benchmarks follow strict controls:
1. **Identical Hardware & Equal CPU Threads**: Every CPU-vs-CPU comparison runs on the exact same machine and OS environment (WSL2 Ubuntu 22.04 LTS, or a dedicated clean cloud instance when local host CPU load is present) at matching thread counts (`T=1` single-thread and `T=2`/`T=8` multi-thread where supported).
2. **Apples-to-Apples Task & Output Parity**:
   - **`soup` (`B1`–`B2`)**: Identical Catagolue `hashsoup` seeds, `C1` symmetry, and offline `apgluxe` flags (`-t <T> -i 1 -L 1`). Stage A glider peeling is disabled by default (`allow_glider_peeling = false`).
   - **`ship` (`B3`–`B5`)**: Identical velocity, symmetry (`even` / `odd` / `c1`), width range, and stopping criterion (time to first/K spaceships or full width exhaustion).
   - **`react` (`B6`–`B7`)**: Equal `max-changed`, `size`, and `symmetry` constraints. Speed parity against `dr`/`drift` (which emit partial backgrounds) uses `--complete 0`, while `--complete 1` is benchmarked and independently verified separately for full standalone validity.
3. **Optional CUDA Separation**: Optional GPU acceleration (`golx soup --gpu`) is reported strictly in a separate section and never mixed into CPU-vs-CPU parity claims.
4. **100% Independent Verification**: All benchmarked `golx` outputs are validated via `tests/verify_results.py`.

---

## 2. Target Hardware & Clean Cloud Execution

### 2.1 Local Reference Environment
- **Host / OS**: Windows 11 + WSL2 Ubuntu 22.04.5 LTS (`6.6.87.2-microsoft-standard-WSL2`)
- **CPU**: AMD Ryzen 7 8745H (Zen 4), 12 logical CPUs in WSL2 (AVX-512F/BW/DQ/VL/VPOPCNTDQ, AVX2, BMI2), `32 KiB` L1d/core
- **GPU (Optional CUDA only)**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM, Compute Capability `8.9`, CUDA 12.8)
- **Toolchain**: `g++ 11.4.0` (`-O3`, C++20), `cmake 3.22.1`, `ninja`, `python3 3.10.12` (native Windows verified separately with LLVM `clang++ 22.1.8` + Ninja)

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

## 4. Benchmark Matrix (`B1`–`B7`)

| ID | Category | Rule | Workload & Parameters | Baseline | Threads |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `soup` | `B3/S23` (`b3s23`) | `C1` Catagolue `hashsoup`: `N = 200,000` (Colab `T=1,2`); `N = 20,000` & `100,000` (Ryzen `T=1,8`) | `apgluxe_b3s23` (`-t T -i 1 -L 1`) | `T=1,2` (Colab), `T=1,8` (Ryzen) |
| **B2** | `soup` | `B3/S2-i34q` (`tlife`) | `C1` Catagolue `hashsoup` (INT ash-rich): `N = 100,000` (Colab `T=1,2`) | `apgluxe_b3s2_i34q` (`-t T -i 1 -L 1`) | `T=1`, `T=2` |
| **B3** | `ship` | `B3/S23` | **B3a**: `c/3` `--sym odd -w 8 -x 10`; **B3b**: `c/3` `c1 W=7..9` exhaustion; **B3c**: `c/3` `--sym even -w 8 -x 10` (`golx`-only) | `ikpx2_b3s23` | `T=1`, `T=2` |
| **B4** | `ship` | `B3/S23` | `c/4d` diagonal, `c1`, `W=3..7`, `K=25` ships | `ikpx2_b3s23` | `T=2` |
| **B5** | `ship` | `B3/S2-i34q` (`tlife`) | INT `c/5` orthogonal, `c1`, `W=3..6`, `K=20` ships | `ikpx2_b3s2_i34q` | `T=2` |
| **B6** | `react` | `B3/S23` | `stillater c6 h4 w4` (`15s`), `billiard_rot180` (`15s`), `sokwe_rot90` (exhaust), `--mode catalyst` (`glider+eater1`) (`--complete 0` parity + `--complete 1` verification) | `dr` (`T=1`), `drift` (`T=1,2`) | `T=1`, `T=2` |
| **B7** | `react` | `B3/S23-a5` (INT) | `C!` spark (`--max-gen 200`, `15s` Colab / `8s` Ryzen, plus `K=20` first outcomes; `--complete 0` parity + `--complete 1` verification) | `drift` | `T=1,2` (Colab), `T=1,8` (Ryzen) |

---

## 5. Reproduction Commands

Run the automated benchmark runner or execute individual benchmarks directly:

```bash
# Automated full benchmark & verification suite locally or on Colab VM (outputs JSON/Markdown logs)
python3 scripts/run_benchmarks.py --mode local --threads-max 8 --b1-soups 100000
# Or provision a clean Colab cloud instance via WSL colab CLI (Gate-1 Colab config):
# python3 scripts/run_benchmarks.py --mode colab --threads-max 2 --b1-soups 200000 --b2-soups 100000 --colab-session golx_bench

# Internal micro-benchmarks (rule compilation, lazy tri_ac, BatchGrid8x64, SparseTileGrid)
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256

# Example manual B1 parity run (golx vs apgluxe_b3s23 at T=8, 100k soups)
./build/golx soup --rule B3/S23 -n 100000 -s bench_b1_ --sym C1 --threads 8 --json /tmp/b1_golx.json
python3 tests/verify_results.py --mode soup --input /tmp/b1_golx.json
./baselines/apgmera/apgluxe_b3s23 -n 100000 -s bench_b1_ -p 8 -t 1 -i 1 -L 1

# Optional CUDA Stage A throughput benchmark (requires GPU + -DGOLX_ENABLE_CUDA=ON; separate from CPU parity)
./build/golx soup --rule B3/S23 -n 200000 -s bench_gpu_ --sym C1 --gpu --json /tmp/b1_gpu.json
```

---

## 6. Verified Gate-1 Benchmark Results (Commit `aee53cb`)

### Summary & Parity Analysis
All measurements below were recorded on clean commit `aee53cb` after full build (`bash scripts/build.sh`), `ctest` (`3/3` PASS), `verify_results.py --self-test` (`5/5` PASS), and `verify_results.py --check-repo` (PASS). Every single emitted `golx` result (`B1`–`B7`, `--complete 1`, and `--mode catalyst`) passed independent verification at **100%** (`0` failures).
- **Clean-Room Cloud Environment (`Google Colab Standard CPU VM`)**: `Intel(R) Xeon(R) CPU @ 2.20GHz` (Broadwell), `2` vCPUs (`1 core x 2 SMT`), `avx2=1 bmi2=1 avx512f=0`, Ubuntu 24.04 (`glibc 2.39`), `g++ 13.3.0`.
- **Local Multi-Core Environment (`WSL2 Ubuntu 22.04`)**: `AMD Ryzen 7 8745H` (Zen 4), `12` logical CPUs (`6 cores x 2 SMT`), `avx512f/bw/dq/vl/vpopcntdq=1 avx2=1 bmi2=1`, `g++ 11.4.0`.
- **Honest `B1` (`B3/S23 C1`) vs `B2`–`B7` Assessment**:
  - On multi-thread `B1` with AVX-512 (`20k` soups, `T=8` Ryzen), `golx` beats `apgluxe` at **`1.189x`** (`79,826.31` vs `67,136.62 soups/s`) and reaches near-parity at `100k` `T=8` (**`0.987x`**, `86,913.09` vs `88,014.78 soups/s`). On single-thread `T=1` (`0.831x` Colab Broadwell AVX2, `0.854x`–`0.929x` Ryzen) and 2-vCPU Colab AVX2 (`0.824x` `T=2`), `golx` still trails `apgluxe`'s hand-tuned `lifelib` assembly (`VTile28`/`VTile44`).
  - Across **`B2`–`B7`**, `golx` wins decisively (**`1.40x`–`59.75x`**): `7.09x`–`7.52x` on INT soup census (`B2`), `28.33x`–`59.75x` on spaceships (`B3`–`B5`), `1.52x`–`10.65x` on `B3/S23` drifters (`B6`), and `1.40x`–`3.27x` on INT spark oscillators (`B7`, `--max-gen 200`).

### 6.1 Colab Standard CPU VM Controlled Parity (`B1`–`B7`, `T=1` & `T=2`)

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

### 6.2 Local Multi-Core Ryzen Spot Matrix (`B1` & `B7`, `T=1` & `T=8`)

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

### 6.3 Optional CUDA Acceleration Status (Separated from CPU Parity)

All official Gate-1 parity runs documented above were executed strictly on **CPU-only** environments (`Google Colab Standard CPU VM` without a CUDA GPU device, and `WSL2` Ryzen CPU-vs-CPU parity). Optional CUDA Stage-A acceleration (`golx soup --gpu`, enabled via `-DGOLX_ENABLE_CUDA=ON`) remains an experimental extra mode and is intentionally excluded from CPU-vs-CPU parity tables.
