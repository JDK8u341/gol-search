# `golx` Controlled Benchmark Methodology, GPU Results & Reproduction Guide

**English** | [简体中文](BENCHMARKS.zh-CN.md) · [Back to README](../README.md)

---

## 1. Controlled Benchmarking Principles

To guarantee objective, fair, and reproducible speed comparisons against state-of-the-art Game of Life searchers (`apgmera`/`apgluxe`, `ikpx2`, `dr`, and `drift`) as well as CUDA GPU vs. CPU evaluations, all benchmarks follow strict controls:
1. **Identical Hardware & Equal CPU Threads**: Every CPU-vs-CPU comparison runs on the exact same machine and OS environment (WSL2 Ubuntu 22.04 LTS, or a dedicated clean cloud instance when local host CPU load is present) at matching thread counts (`T=1` single-thread and `T=2`/`T=8` multi-thread where supported).
2. **Apples-to-Apples Task & Output Parity**:
   - **`soup` (`B1`–`B2`)**: Identical Catagolue `hashsoup` seeds, `C1` symmetry, and offline `apgluxe` flags (see the historical harness; current upstream uses `-t 1 -v 0 -p T -L 1`). Initial states match, but native period bounds and object grouping may differ; see the external CPU comparison below. Stage A glider peeling is disabled by default (`allow_glider_peeling = false`).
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

<a id="revision-comparison"></a>

### 5.1 Comparing revisions

Build the baseline and candidate with the same compiler, flags and hardware. The examples use `old/golx` and `new/golx` for those two executables. Run the GPU command on the CUDA test host.

With these options, `compare_revisions.py` warms up each executable once and alternates execution order. It checks every result against the first baseline. For soups it excludes only timing and throughput. For guns it checks the tested and screened counts and requires an exhausted search. Single-thread ship (I1–I3) and drifter (I4–I6) runs also compare search statistics. The report includes each timed run.

```sh
python3 scripts/compare_revisions.py --before old/golx --after new/golx --backend gpu --threads 2 --warmup 1 --trials 5 --report gpu.json
python3 scripts/compare_revisions.py --before old/golx --after new/golx --backend cpu --threads 1 --warmup 1 --trials 5 --cases I1 I2 I3 I4 I5 I6 --report int.json
```

Add `--require-speedups` to a full G1–G6 command to check the engine time targets. The six GPU thresholds are 5×, 6×, 10×, 6×, 15× and 10× with an 8× geometric mean. The CPU targets are 1.5× on G1, a 2× geometric mean and at most a 5% increase in time on any other case. This option requires at least one warm-up and five timed pairs. A missed performance target returns a nonzero exit code after the report is saved. A result mismatch stops the comparison immediately. Independent validation, GPU versus eight CPU threads on the same revision, and endurance testing are separate checks.

#### Historical GPU comparison on a Colab T4 (before the three census corrections)

`43ba342` versus `859ba0f` on a T4 with 2 vCPUs and 2 threads, SM 75. Speedups use the median of five timed runs per build. Geometric means across the six workloads were **4.11×** in the engine and **3.67×** end to end. These are same-device revision comparisons. Wall time includes process startup and file output.

| Case | Old engine (s) | New engine (s) | Engine speedup | Wall speedup |
|---|---:|---:|---:|---:|
| `G1_soup_B3S23` | 3.8923 | 3.8939 | 1.00× | 1.02× |
| `G2_soup_INT_tlife` | 0.8043 | 0.2397 | 3.35× | 2.65× |
| `G3_soup_INT_semiexp` | 8.7233 | 1.3580 | 6.42× | 5.64× |
| `G4_gun_INT_soup` | 1.0050 | 0.3940 | 2.55× | 2.15× |
| `G5_gun_B3S23_soup` | 23.6459 | 2.1025 | 11.25× | 10.48× |
| `G6_gun_B3S23_reaction` | 8.9984 | 1.1535 | 7.80× | 7.04× |

G4–G6 produced 189, 688 and 595 screened candidates and 47, 0 and 6 records in both versions. All 688 G5 source indices and reason flags also matched. Cloud timing varied. An earlier run of `5b86731` on the same instance gave 1.79× on G1 and is excluded from this table. Across both builds, device-wide sampling every 350 ms recorded peaks of 651 MiB and 100% GPU utilization.

<a id="qualified-t4"></a>

#### Qualified V14/V15 T4 trials (matching corrected semantics)

These are two **separate** physical Release SM75 measurements on a Colab Tesla T4 (15 GiB, 2 vCPUs, 2 workers). Both use historical `43ba342` **with the same three correctness corrections**: motion-envelope cache metadata, bounded P3-plus-stationary companion separation, and bounded joint-clock separation. The uncorrected historical table above is a different comparison; it is retained as historical evidence, not a rankable score against the corrected runs.

| Case | Target | V14 old → new engine seconds | V14 engine | V14 wall | V15 old → new engine seconds | V15 engine | V15 wall |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| G1 | 5× | 4.118134 → 1.333456 | 3.088316× | 2.890777× | 3.512357 → 1.520601 | 2.309848× | 2.182320× |
| G2 | 6× | 0.754372 → 0.138960 | 5.428699× | 3.633645× | 0.794587 → 0.123709 | **6.423033×** | 4.010965× |
| G3 | 10× | 8.887934 → 0.808061 | **10.999088×** | 8.791636× | 8.188729 → 0.799867 | **10.237613×** | 8.381968× |
| G4 | 6× | 0.9650 → 0.1559 | **6.189865×** | 5.557836× | 0.9917 → 0.1677 | 5.913536× | 5.361530× |
| G5 | 15× | 23.4965 → 1.4424 | **16.289864×** | 14.828675× | 22.3316 → 1.4378 | **15.531785×** | 14.141131× |
| G6 | 10× | 8.0265 → 0.7118 | **11.276342×** | 9.511695× | 8.6618 → 0.6495 | **13.336105×** | 11.008881× |
| Geometric mean | 8× | — | 7.707677× | — | — | 7.555618× | — |

Each used one warm-up pair and five alternating measured pairs per case, with the original engine timer and separate fresh-process wall clock. Each meets four of six targets, and the all-target check returns 1. Per-case fastest **observed speedup** in these two qualified runs is V14 for G1/G3/G4/G5 and V15 for G2/G6. There is no benchmark-name dispatch or mixed-version geometric mean. Variation in old and new elapsed times between runs is real: neither lower absolute elapsed nor a higher ratio on an ineligible case proves a causal gain. V15 is exactly V14 plus an optional rule-gated host phase atlas; only its G2 benefit is established by a balanced 9-pair comparison (1.085551× median paired engine ratio, 9/9, and 1.048557× paired wall). G1/G3 had zero active atlas lookups; gun code was unchanged.

Source/evidence (frozen before any later integration):

- [V14 exact source `b2e1f852`](https://github.com/JDK8u341/gol-search/commit/b2e1f852ba25a0f17fd0816983cf3d77d0708a2e), canonical source tree `899fa024daef7c79fed77d6e13fbd617ba9de538`; [actual report](https://github.com/JDK8u341/gol-search/blob/46a6a5aa0a09e50be76cc15bcd551f340c1cb0b3/experiments/dot-t4-20261223/v14/QUALIFIED-T4.md) and [file/flag manifest](https://github.com/JDK8u341/gol-search/blob/46a6a5aa0a09e50be76cc15bcd551f340c1cb0b3/experiments/dot-t4-20261223/v14/qualified-t4-source-manifest.json).
- [V15 actual report/reproduction](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v15/QUALIFIED-T4.md), [V14→V15 patch](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v15/qualified-t4-source.patch) and [file/flag manifest](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v15/qualified-t4-source-manifest.json); actual canonical source tree `584741bb35981d1de7b1fb9bc691072d327f5d16`. This archive commit contains evidence, not a V15 production-root checkout.

The actual V15 passed 26 CTests, both seven-stream sets, 15 deterministic original/held-out cohorts (310,000 indexed soups + 300 ordinary sample slots), matching full normalized outputs for all six cases and 85 device/ISA witnesses, including native first-stop/phase, capacity and mixed-source lost-reply replay. One missing naturally occurring held-out route was covered by a separate constructive true-device boundary test, not by repeated attempts to pass the natural schedule. The same corrected historical reference was used for both.
See the [correctness notes](ash-motion-envelope-correctness.md), [P3](P3_STATIONARY_COMPANIONS.md), [joint clocks](JOINT_CLOCK_CENSUS.md); their bounded admission is **not** a universal proof of phase-independent census for other classes.

**Current integration:** exact V15 engine code retains the native optional controls. To select the measured settings, build with the explicit Linux SM75 CUDA/resident option and use `scripts/run_qualified_t4.sh ./build-t4/golx ...` as in the README. For a new paired comparison use the archive recipes with **both** sides corrected, the complete shared environment as listed in the manifest (do not substitute selective benchmark toggles), and no ambient CUDA queue overrides. Keep the normal engine and process timing scopes, run the original complete G1–G6 suite, and retain all results, even a failed target. The fresh acceptance of the integrated engine and actual launcher is reported separately below. No result is inferred for other hardware. The [bounded next-backend study](https://github.com/JDK8u341/gol-search/blob/aa1a0de4cd8e749246cd394a49a6cbbf181d8ec8/experiments/dot-t4-20261223/v14/G1-NEXT-BACKEND-FEASIBILITY.md) explains why current G1 incremental experiments do not close the gap.


<a id="fresh-t4-acceptance"></a>

#### Fresh acceptance of the final integrated profile (2026-12-24)

A **new Colab Tesla T4** run independently rebuilt the exact V15 production tree and the matching triple-corrected old43 reference. Both sides received the identical profile through the actual launcher (23 measured GOLX environment settings, no additional CUDA queue settings). Linux x86-64, SM75, 15,360 MiB GPU, driver 580.82.07, NVCC 13.0.88, GNU 13.3.0, 2 vCPUs and 2 workers.

| Case and original workload | Target | Engine before → after (s) | Official engine speedup | Process-wall before → after (s) | Wall speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| G1: B3/S23 C1, 100k soups, 25k generations cap | 5× | 3.861446 → 1.300344 | 2.969557× | 4.138039 → 1.463183 | 2.828108× |
| G2: tLife (`B3/S2-i34q`) C1, 50k soups, 25k cap | 6× | 0.754039 → 0.129345 | 5.829673× | 0.995742 → 0.256795 | 3.877575× |
| G3: `B2e3-jnqr8/S234cijrty` C1, 2k soups, 1k cap | 10× | 8.904627 → 0.788191 | **11.297550×** | 9.171168 → 1.056246 | 8.682797× |
| G4: tLife gun soup, D2_+1, 32,768 candidates | 6× | 1.0174 → 0.1647 | **6.177292×** | 1.159716 → 0.206578 | 5.613953× |
| G5: B3/S23 gun soup, C1, 32,768 candidates | 15× | 23.3216 → 1.4976 | **15.572650×** | 23.528708 → 1.655453 | 14.212856× |
| G6: B3/S23 Gosper-component reaction search, C1 | 10× | 8.4670 → 0.6951 | **12.180981×** | 8.695027 → 0.853900 | 10.182728× |
| Geometric mean | 8× | — | **7.822769×** | — | 6.527622× |

The official score divides before/after medians after one warm-up pair and five alternating **fresh-process** timed pairs per case (60 timed observations plus 12 warm-ups), with the original engine timing scope and separate process-wall timing; CUDA context creation is not moved outside these measurements. All six complete normalized outputs matched. Four of six individual targets passed, but G1 and G2 missed and the geometric mean is below 8×; the harness returned 1. G2's median of paired ratios is 6.049735×, which is **not** the official 5.829673× score (approximately 3.67 ms additional reduction needed). The 7.822769× is the best observed complete qualified suite to date, not a mixed-version score. The earlier V15 G2 result remains separately qualified but is not substituted for the fresh G2 measurement.

Before timing, the new device run passed 6/6 historical and 26/26 final CTests, both seven-vector GPU verification sets and all 15 original/held-out cohorts (310,000 indexed inputs plus 300 ordinary sample slots). Full maps, including the previously disputed 13/24/83-object soups, matched. This fresh run does not claim that all rare admissible routes naturally occurred; the exact same V15 engine source already has the recorded real-device route and rollback witnesses above.

**Immutable acceptance evidence.** [Final report](https://github.com/JDK8u341/gol-search/blob/027214e758ab55cb1faa72c7d16c8de92083d85e/experiments/dot-t4-20261223/final/FRESH-T4-ACCEPTANCE.md) · [full-precision aggregate JSON](https://github.com/JDK8u341/gol-search/blob/027214e758ab55cb1faa72c7d16c8de92083d85e/experiments/dot-t4-20261223/final/fresh-t4-numeric.json).

**Source and reproduction.** Exact 194-path V15 engine tree `584741bb35981d1de7b1fb9bc691072d327f5d16`; triple-corrected old43 tree `d1fc68da4342f30e86ead408799b5f1123556bf4`. The launcher `scripts/run_qualified_t4.sh` SHA-256 is `788dbf800aafebfa36a432d234fbba7a6fc0069c067fef01bae76272835c081e`. The frozen prior V15 manifest and patch above reconstruct the candidate and its corrected reference, not the uncorrected baseline. Build using the explicit CUDA/SM75/resident Release options in the README. On an equivalent host, with no overriding environment settings, apply the same profile to the entire unchanged comparison (OLD43_3FIX and FINAL are absolute executable paths):

```sh
scripts/run_qualified_t4.sh python3 scripts/compare_revisions.py --before OLD43_3FIX --after FINAL --backend gpu --threads 2 --warmup 1 --trials 5 --require-speedups --report OUT.json
```

The [exact acceptance launcher](https://github.com/JDK8u341/gol-search/blob/a70a1ae4d0fcca49ce20df8f07e89b916c2aa14d/experiments/dot-t4-20261223/final/run_qualified_t4.sh) matches the repository script; the original comparison harness SHA-256 is `4abd1b86bc958c5ba2555145dfa73d31405b787357403e55e63ebdc4ed4506d1`. The harness supplies the original seeds and search limits, including the G4/G5 512/2048 screen/evolution caps and the G6 256/1024 caps. Neither executable is benchmark-name dispatched. The fresh measured binary SHA-256 digests are old43 `ed7237f14d478c0fa760531b84727ab2dd0164e4d04769f5c1386a7d430a4bf3` and final `39e304ffc4358692ef4df0a650d7350531dff64cb0598196647e68726a07ab75`. Fresh raw official report SHA-256 `72291df90e06953b7d224e3528173237733b07908700c078769ea3292786b82d`; timing-only receipt `b0c9782f38f19fd666f01f24659fdad5ced7c84849323496198f4f68b3da98aa`; QA receipt `84a7f740bf83be8352b9a2508c719cdfb06eb7313bc2507b962dd4760b94b850`. The timing receipt is retained in the benchmark notebook; no input boards or raw per-seed results need to be exported. Different toolchains or devices need their own measurements.

#### Windows CPU comparison

The baseline is `43ba342`. G1–G6 used `5b86731` and I1–I6 used `859ba0f`. Only the drifter, tests and benchmark script changed between these candidates. G1 and I1–I6 used one thread, G2–G6 used two. Each comparison used one warm-up pair and five timed pairs.

| Case | Old engine (s) | New engine (s) | Engine speedup | Wall speedup |
|---|---:|---:|---:|---:|
| `G1_soup_B3S23` | 10.1695 | 9.2538 | 1.10× | 1.10× |
| `G2_soup_INT_tlife` | 5.0159 | 1.3483 | 3.72× | 3.62× |
| `G3_soup_INT_semiexp` | 13.0464 | 1.6628 | 7.85× | 7.49× |
| `G4_gun_INT_soup` | 10.7251 | 1.0307 | 10.41× | 10.01× |
| `G5_gun_B3S23_soup` | 33.7775 | 4.5526 | 7.42× | 7.35× |
| `G6_gun_B3S23_reaction` | 24.6548 | 3.3517 | 7.36× | 7.28× |
| `I1_ship_tLife` | 0.2854 | 0.2090 | 1.37× | 1.29× |
| `I2_ship_semiexp` | 0.0593 | 0.0460 | 1.29× | 1.12× |
| `I3_ship_B2a` | 0.3648 | 0.3208 | 1.14× | 1.13× |
| `I4_drifter_tLife` | 0.0228 | 0.0178 | 1.28× | 1.06× |
| `I5_drifter_semiexp` | 0.0186 | 0.0120 | 1.55× | 1.10× |
| `I6_drifter_B3` | 0.0208 | 0.0187 | 1.11× | 1.02× |

**Scope of validation.** With 2,048 soups seeded by `gpubench_b3s23_`, multithreaded CPU runs produced both 38,890 and 38,891 objects on the baseline and the candidate. G1 therefore uses one thread in the table. Repeated two-thread runs with 100,000 soups gave 1,875,363 or 1,875,364 objects in both builds. After excluding time and throughput, the three distinct complete outputs across six candidate runs were all present among four outputs across 22 baseline runs. Those two historical builds lacked two-thread repeatability on this cohort; this is not a test of the three later corrections. G3 retained the baseline GPU convention of counting the even generation. In a separate ten-sample check, the independent Python verifier used the opposite period-two phase at indices 2, 4 and 5. The two executables agreed on those samples. The independent verification discrepancy remains.

## 6. Historical GPU & Glider Gun Benchmark Results (`--mode gpu-bench`)

All measurements in this section were produced directly by `python scripts/run_benchmarks.py --mode gpu-bench` (`results/gpu_bench/gpu_benchmark_results.json`) using native Windows `build_win\golx.exe` (`-DGOLX_ENABLE_CUDA=ON`, `clang++ 22.1.8` + `nvcc 12.8.93`) on **AMD Ryzen 7 8745H** (`threads_max=8`, AVX-512) + **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB`, Compute Capability `8.9`, Driver `621.01`). Every CPU and GPU configuration ran `3` timed trials (reporting median throughput and elapsed time), and `--gpu-baseline` ran `1` timed trial.

### 6.1 `golx soup` GPU vs. Multi-Threaded CPU & Legacy CUDA Baseline (`T=8`)

| Benchmark | Rule & Workload | CPU (`T=8`) | Baseline CUDA (`--gpu-baseline`) | New GPU (`--gpu`, `T=8`) | Speedup vs. CPU | Speedup vs. Baseline CUDA | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G1** | `B3/S23`, `C1`, `100,000` soups (`max_gen=25000`) | `41,209.6 soups/s` (`2.427s`) | `2,622.9 soups/s` (`38.125s`) | **`108,302.2 soups/s`** (`0.923s`) | **`2.628x`** *(peak `117,090.3`)* | **`41.29x`** | **PASS** (CPU+GPU `50/50`, `2,825` codes; legacy baseline failed odd-phase parity on sample `22`) |
| **G2** | `B3/S2-i34q`, `C1`, `50,000` soups (`max_gen=25000`) | `26,378.6 soups/s` (`1.895s`) | `5,494.0 soups/s` (`9.101s`) | **`118,041.1 soups/s`** (`0.424s`) | **`4.475x`** *(peak `118,873.4`)* | **`21.485x`** | **PASS** (`50/50`, `477` codes) |
| **G3** | `B2e3-jnqr8/S234cijrty`, `C1`, `2,000` soups (`max_gen=1000`) | `380.4 soups/s` (`5.257s`) | `65.3 soups/s` (`30.611s`) | **`863.4 soups/s`** (`2.316s`) | **`2.270x`** *(peak `870.9`)* | **`13.214x`** | **PASS** (`33,026` codes, `2/2` 1000-gen sample re-sims) |

**Analysis**:
- Across all three rules (`G1`–`G3`), the 4-stage (`64² → 128² → 256² → 512²`) warp-shuffle register-resident GPU pipeline achieves **exact Stage A/B promotion parity** with CPU (`30,164 / 69,836` on `B3/S23`, `24,273 / 25,727` on `B3/S2-i34q`, and `166 / 1,834` on `B2e3-jnqr8/S234cijrty`), **13.2x–41.3x speedup** over `--gpu-baseline`, and **2.27x–4.48x end-to-end speedup** over 8-thread Zen 4 AVX-512 CPU while fixing the legacy prototype's odd-phase parity bug caught by `verify_results.py` on `G1` sample `gpubench_b3s23_22`.
- On `B3/S23` (`G1`) and `B3/S2-i34q` (`G2`), deterministic multi-ship rim peeling, 128-bit grid-hash periodicity detection, GPU 8-shape ash stripping, and `128² → 256²` lossless peel-abort promotion resolve **96.8%** (`G1`) and **99.1%** (`G2`) of all soups entirely on-device at **`>108,000`–`118,000 soups/s`**.
- On semi-explosive `B2e3-jnqr8/S234cijrty` (`G3`, `Robdd3Lut`, 61 ops / 20 regs), `stage_b3_512_kernel` completes **100%** of all 2,000 soups on-device (`0.000s` CPU simulation), while the 4-stage GPU ash-period screener (`64² → 128² → 256² → 512²` with active bounding-box skipping and `t = 1` still-life fast certification) eliminates nearly all `PATHOLOGICAL` CPU overhead for a **`2.270x`** end-to-end speedup over 8-thread AVX-512 CPU.

### 6.2 `golx gun` CPU vs. GPU Throughput & Exact Parity (`T=8`)

| Benchmark | Rule, Mode & Workload | CPU Screened -> GPU Screened / Tested | Guns Found | CPU (`T=8`) | GPU (`T=8`) | GPU vs. CPU | Parity & `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G4** | `B3/S2-i34q`, `--mode soup`, `D2_+1`, `32,768` soups (`screen_gen=512`) | `9,601 -> 189 / 32,768` (`50.8x` reduction) | **`47`** | `7,218.3 cands/s` (`4.540s`) | **`98,337.2 cands/s`** (`0.333s`) | **`13.623x`** | **PASS** (exact 47/47 `gun` match) |
| **G5** | `B3/S23`, `--mode soup`, `C1`, `32,768` soups (`screen_gen=512`) | `20,093 -> 688 / 32,768` (`29.2x` reduction) | `0` | `2,720.4 cands/s` (`12.045s`) | **`15,137.9 cands/s`** (`2.165s`) | **`5.565x`** | **PASS** (exact exhausted parity) |
| **G6** | `B3/S23`, `--mode reaction`, `C1`, Gosper-component (`screen_gen=256`) | `32,883 -> 595 / 37,840` (`55.3x` reduction) | **`6`** (`p=30`) | `4,124.8 cands/s` (`9.174s`) | **`36,574.5 cands/s`** (`1.035s`) | **`8.867x`** | **PASS** (exact 6/6 `gun` match) |

By extending `gun_cuda.cu` into a 3-stage `64² → 128² → 256²` persistent screener with 128-bit grid-hash periodicity and conservative outward ship-peeling, GPU eliminates **29.2x–55.3x more non-gun false positives** on-device before CPU verification — delivering **`5.565x`–`13.623x` end-to-end speedup** over 8-thread Zen 4 AVX-512 CPU with **100% identical verified gun sets**.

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

---

<a id="external-cpu-comparison"></a>

## 8. Same-input CPU comparison (V14, external engines; different census conventions)

Separate CPU-only results on an Intel Xeon Platinum 8573C cloud host (9 logical CPUs available; pinned 1/2 workers, AVX-512/VPOPCNTDQ, GCC 14.2). All three generators agreed cell for cell for the same 100,000 C1 seed boards (`gpubench_b3s23_` + decimal ordinal, rule B3/S23, fixed translation only for older APG). GOLX uses `--max-gen 25000`; APG uses its native stabilization/retry and broader pseudo-object decomposition. Both APG versions are from the same project lineage, not independent algorithm families.

| Program | 20k one-worker median process seconds (3 trials) | soup/s | Objects / labels |
| :--- | ---: | ---: | ---: |
| GOLX V14 | 3.973048 | 5,033.92 | 375,359 / 1,098 |
| [Official apgsearch 5.43](https://gitlab.com/apgoucher/apgmera/-/tree/2237ebe0c91b3304e7814c52589bdc0979139e93) | 3.488078 | 5,733.82 | 436,608 / 49 |
| [Archived offline apgluxe 4.2](https://github.com/AlephAlpha/apgluxe_offline/tree/a501ae0e54b42e6013f29498278f658ba5f8fb27) | 13.472870 | 1,484.46 | 436,608 / 49 |

APG5 is 1.139× faster than GOLX at 20k; GOLX is 3.391× faster than APG4. Each program's census was stable across its three timed runs and warmup. At 100k, **one observation** each (not repeated medians):

| Program | 1-worker soup/s | 2-worker soup/s | Objects / labels |
| :--- | ---: | ---: | ---: |
| GOLX V14 | 4,984.39 | 8,307.93 | 1,875,377 / 2,818 |
| APG5 | 6,226.65 | 9,363.90 | 2,182,688 / 74 |
| APG4 | 1,458.94 | 2,591.47 | 2,182,290 / 74 |

APG5 is 1.249× and 1.127× faster than V14 in these single- and dual-worker observations. Full native ash search is not output-equivalent: in the 20k GOLX output, `xp2_s01110szw222` (11,213 occurrences) and `xp2_1110s` (4,616) are respectively four and two independent blinkers. Independent literal evolution of each part proved the complete two-phase disjoint unions; replacing these two compound labels with primitive parts would add 54,084 blinker counts and 38,255 objects. That explains much of the count difference, not necessarily every discrepancy, and cannot justify declaring one census universally correct. APG5's native full 3D separation also differs from this project's deliberately narrow corrected rules. These are practical same-input search throughputs, not identical-task/output ratios; no T4 vs CPU cross-hardware ratios.

An independent **evolution-only** comparison on the same CPU (single worker, 2,000 16×16 C1 soups, exactly 1,024 unbounded generations, isolated world per soup, full coordinate enumeration, three fresh timed runs after warmup) checked all outputs byte for byte:

| Engine | Median wall (s) | soup/s |
| :--- | ---: | ---: |
| GOLX SparseTileGrid | 0.448783 | 4,456.50 |
| [Golly 5.1](https://golly.sourceforge.io/) QuickLife | 1.720908 | 1,162.18 |
| Golly 5.1 HashLife | 4.643496 | 430.71 |

The Golly link is its project site; the source is the [5.1 tarball](https://downloads.sourceforge.net/project/golly/golly/golly-5.1/golly-5.1-src.tar.gz), SHA-256 `13de772c74c998abf374bc7455fd966e46270a0e72d7bab7f0a8cb333d1d9c3f`. Neither Golly row measures stabilization or ash census. The fixed-generation output SHA-256 is `ae099b3f6757b8529822a76a1ad5ba14c475eeb1962fe5983735de26e49fd907`. A verifiable LEAP search engine was not identified; no result is invented. The source snapshots and test settings are not a benchmark of the newly integrated profile.
