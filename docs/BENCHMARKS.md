# `golx` Controlled Benchmark Methodology & Reproduction Guide
# `golx` 受控性能基准测试方法与复现指南

> **Bilingual Benchmark Documentation / 中英双语基准测试文档**

---

## 1. Controlled Benchmarking Principles / 受控基准测试原则

### English
To guarantee objective, fair, and reproducible speed comparisons against state-of-the-art Game of Life searchers (`apgmera`/`apgluxe`, `ikpx2`, `dr`, and `drift`), all parity benchmarks follow strict controls:
1. **Identical Hardware & Equal CPU Threads**: Every CPU-vs-CPU comparison runs on the exact same machine and OS environment (WSL2 Ubuntu 22.04 LTS, or a dedicated clean cloud instance when local host CPU synthesis load is present) at matching thread counts (`T=1` single-thread and `T=8` multi-thread where supported).
2. **Apples-to-Apples Task & Output Parity**:
   - **`soup` (`B1`–`B2`)**: Identical Catagolue `hashsoup` seeds, `C1` symmetry, and offline `apgluxe` flags (`-t <T> -i 1 -L 1`). Stage A glider peeling is disabled by default (`allow_glider_peeling = false`).
   - **`ship` (`B3`–`B5`)**: Identical velocity, symmetry (`even` / `c1`), width range, and stopping criterion (time to first spaceship or full width exhaustion).
   - **`react` (`B6`–`B7`)**: Equal `max-changed`, `size`, and `symmetry` constraints. Speed parity against `dr`/`drift` (which emit partial backgrounds) uses `--complete 0`, while `--complete 1` is benchmarked and independently verified separately for full standalone validity.
3. **Optional CUDA Separation**: Optional GPU acceleration (`golx soup --gpu`) is reported strictly in a separate table and never mixed into CPU-vs-CPU parity claims.
4. **100% Independent Verification**: All benchmarked `golx` outputs are validated via `tests/verify_results.py`.

### 中文
为确保与业界现有最先进搜索工具（`apgmera`/`apgluxe`、`ikpx2`、`dr`、`drift`）的速度对比客观、公正、可复现，所有对等基准测试均严格遵守以下控制准则：
1. **相同硬件与同等 CPU 线程数**：所有 CPU 对 CPU 对比均在同一台机器与同一操作系统环境（WSL2 Ubuntu 22.04 LTS，或在本机存在综合负载时于干净的云实例中运行）下执行，并严格匹配线程数（`T=1` 单线程与 `T=8` 多线程）。
2. **任务与输出语义对等**：
   - **`soup`（`B1`–`B2`）**：使用完全一致的 Catagolue `hashsoup` 种子前缀、`C1` 对称性与离线 `apgluxe` 参数（`-t <T> -i 1 -L 1`）；默认关闭激进滑翔机剥离。
   - **`ship`（`B3`–`B5`）**：使用一致的速度向量、对称性（`even` / `c1`）、搜索宽度区间与终止条件（找到首个飞船耗时或宽度空间穷举耗时）。
   - **`react`（`B6`–`B7`）**：使用一致的 `max-changed`、`size` 与对称性配置。与仅输出局部背景的 `dr`/`drift` 做纯搜索速率对比时使用 `--complete 0`；同时单独测试并验证 `--complete 1`（`MiniCDCL` 自动补全有限背景）的耗时与 100% 独立合法性。
3. **可选 CUDA 加速严格隔离**：可选 GPU 加速模式（`golx soup --gpu`）单独列示，不与 CPU 对 CPU 公平对比混为一谈。
4. **100% 独立校验**：所有基准测试产出的结果均通过 `tests/verify_results.py` 独立检验。

---

## 2. Target Hardware & Clean Cloud Execution / 基准硬件环境与云端执行说明

### 2.1 Local Reference Environment / 本地参考环境
- **Host / OS**: Windows 11 + WSL2 Ubuntu 22.04.5 LTS (`6.6.87.2-microsoft-standard-WSL2`)
- **CPU**: AMD Ryzen 7 8745H (Zen 4), 12 logical CPUs in WSL2 (AVX-512F/BW/DQ/VL/VPOPCNTDQ, AVX2, BMI2), `32 KiB` L1d/core
- **GPU (Optional CUDA only)**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM, Compute Capability `8.9`, CUDA 12.8)
- **Toolchain**: `g++ 11.4.0` (`-O3`, C++20), `cmake 3.22.1`, `ninja`, `python3 3.10.12`

### 2.2 Clean Cloud Instance Workflow (Colab CLI via WSL) / 干净云实例评测流程（WSL `colab` CLI）
- **English**: When the local host CPU is shared with background synthesis or other heavy workloads, provision a clean cloud Linux instance via the `colab` CLI inside WSL2 (or run directly on a dedicated Linux benchmark node), build `golx` and all four upstream baselines on that same clean node, and run the benchmark suite there so both `golx` and baselines experience zero local contention.
- **中文**：当本地主机 CPU 正处于综合等重负载或性能波动期时，建议在 WSL2 中通过 `colab` CLI 申请干净的云端实例（或直接在专用 Linux 节点上）同时构建 `golx` 与全部四大基线工具并运行对比测试，从而确保 `golx` 与所有基线处于完全无干扰的受控硬件环境中。

---

## 3. Baseline Setup (`apgmera`, `ikpx2`, `dr`, `drift`) / 上游基线拉取与编译

### English
Because direct `git clone` to `github.com` may be blocked inside WSL2 while Windows `git` connects cleanly, cloning is split from WSL2 compilation:

```powershell
# Step 1 (Windows PowerShell): recursively clone dr, drift, apgmera, and ikpx2 into baselines/
powershell -ExecutionPolicy Bypass -File scripts\setup_baselines.ps1
```

```bash
# Step 2 (WSL2 Ubuntu 22.04): build golx and all 4 upstream baselines
cd /mnt/c/Users/VeryS/teamwork_projects/gol_search
bash scripts/build.sh
bash scripts/setup_baselines.sh
```

Built baseline binaries produced in `baselines/`:
- `baselines/dr/dr`
- `baselines/drift/drift/drift`
- `baselines/apgmera/apgluxe_b3s23` & `baselines/apgmera/apgluxe_b3s2_i34q`
- `baselines/ikpx2/ikpx2_b3s23` & `baselines/ikpx2/ikpx2_b3s2_i34q`

### 中文
由于部分环境下 WSL2 内直接访问 `github.com` 可能受限而 Windows 侧 `git` 畅通，本项目将基线拉取与 WSL2 本地编译拆分为两步：

```powershell
# 第 1 步（Windows PowerShell）：递归克隆 dr、drift、apgmera 与 ikpx2 至 baselines/
powershell -ExecutionPolicy Bypass -File scripts\setup_baselines.ps1
```

```bash
# 第 2 步（WSL2 Ubuntu 22.04）：编译 golx 与全部 4 个上游基线可执行文件
cd /mnt/c/Users/VeryS/teamwork_projects/gol_search
bash scripts/build.sh
bash scripts/setup_baselines.sh
```

编译完成后将在 `baselines/` 生成对应基线二进制：`dr`、`drift`、`apgluxe_b3s23`、`apgluxe_b3s2_i34q`、`ikpx2_b3s23` 与 `ikpx2_b3s2_i34q`。

---

## 4. Benchmark Matrix (`B1`–`B7`) / 基准测试矩阵（`B1`–`B7`）

| ID | Category / 类别 | Rule / 规则 | Workload & Parameters / 任务与参数 | Baseline / 对比基线 | Threads / 线程 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `soup` | `B3/S23` (`b3s23`) | `N = 1,000,000` `C1` Catagolue soups (`hashsoup`) | `apgluxe_b3s23` (`-t T -i 1 -L 1`) | `T=1`, `T=8` |
| **B2** | `soup` | `B3/S2-i34q` (`tlife`) | `N = 500,000` `C1` Catagolue soups (INT ash-rich) | `apgluxe_b3s2_i34q` (`-t T -i 1 -L 1`) | `T=1`, `T=8` |
| **B3** | `ship` | `B3/S23` | `c/3` orthogonal (`--sym even` & `c1`), first ship (`Turtle`) + width `W=7..9` exhaustion | `ikpx2_b3s23` | `T=1`, `T=8` |
| **B4** | `ship` | `B3/S23` | `(2,1)c/6` oblique knightship / `c/4d` diagonal search (`K` solutions / exhaustion) | `ikpx2_b3s23` | `T=8` |
| **B5** | `ship` | `B3/S2-i34q` / `B3-y/S23` | INT spaceship search (time to first ship / width exhaustion) | `ikpx2_b3s2_i34q` | `T=8` |
| **B6** | `react` | `B3/S23` | `stillater` (`c6 h4 w4`), `billiard-rot180`, `sokwe-rot90` (`--complete 0` parity + `--complete 1` verification) | `dr` (`T=1`), `drift` (`T=1,8`) | `T=1`, `T=8` |
| **B7** | `react` | `B3/S23-a5` (INT) | `a5-spark-oscillators.cfg` (`--complete 0` parity + `--complete 1` verification) | `drift` | `T=1`, `T=8` |

---

## 5. Reproduction Commands / 复现运行命令

### English
Run the automated benchmark runner (once generated by the benchmark harness) or execute individual benchmarks directly:

```bash
# Automated full benchmark & verification suite locally or on Colab VM (outputs JSON/Markdown logs)
python3 scripts/run_benchmarks.py --mode local --threads-max 8
# Or provision a clean Colab cloud instance via WSL colab CLI:
# python3 scripts/run_benchmarks.py --mode colab --threads-max 8 --colab-session golx_bench

# Internal micro-benchmarks (rule compilation, lazy tri_ac, BatchGrid8x64, SparseTileGrid)
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256

# Example manual B1 parity run (golx vs apgluxe_b3s23 at T=8)
./build/golx soup --rule B3/S23 -n 1000000 -s bench_b1_ --sym C1 --threads 8 --json /tmp/b1_golx.json
python3 tests/verify_results.py --mode soup --input /tmp/b1_golx.json
./baselines/apgmera/apgluxe_b3s23 -n 1000000 -s bench_b1_ -p 8 -t 1 -i 1 -L 1

# Optional CUDA Stage A throughput benchmark (kept separate from CPU parity)
./build/golx soup --rule B3/S23 -n 1000000 -s bench_gpu_ --sym C1 --gpu --json /tmp/b1_gpu.json
```

### 中文
可直接运行自动化基准脚本或单独运行各项对照测试：

```bash
# 在本地或 Colab 云端虚拟机上运行完整自动化基准测试与独立结果验证
python3 scripts/run_benchmarks.py --mode local --threads-max 8
# 或通过 WSL colab CLI 申请干净云实例运行：
# python3 scripts/run_benchmarks.py --mode colab --threads-max 8 --colab-session golx_bench

# 运行内置微基准（规则编译、惰性 tri_ac 构建、BatchGrid8x64 与 SparseTileGrid 吞吐量）
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256

# 手动运行 B1 示例（T=8 下 golx 与 apgluxe_b3s23 对比并校验）
./build/golx soup --rule B3/S23 -n 1000000 -s bench_b1_ --sym C1 --threads 8 --json /tmp/b1_golx.json
python3 tests/verify_results.py --mode soup --input /tmp/b1_golx.json
./baselines/apgmera/apgluxe_b3s23 -n 1000000 -s bench_b1_ -p 8 -t 1 -i 1 -L 1

# 可选 CUDA Stage A 加速基准（与 CPU 对等对比严格分开记录）
./build/golx soup --rule B3/S23 -n 1000000 -s bench_gpu_ --sym C1 --gpu --json /tmp/b1_gpu.json
```

---

## 6. Benchmark Results Schema (Gate-1 Measured Results Placeholder) / 基准测试结果记录表（待 Gate-1 实测填充）

> **Note / 说明**: The table below defines the controlled reporting schema for Gate-1 verification on the clean benchmark host/cloud instance. Replace `TBD (Gate-1)` entries with verified measurements and attach raw logs generated by `scripts/run_benchmarks.py`.  
> 下表为 Gate-1 在干净测试节点上执行全量实测后的标准记录模板，待 `scripts/run_benchmarks.py` 完成采集并经 `tests/verify_results.py` 100% 校验后填入实测数据与日志路径。

### 6.1 CPU-vs-CPU Controlled Parity (`T=1` & `T=8`) / CPU 同线程受控对等对比

| Benchmark / 基准项 | Threads / 线程 | Baseline Tool / 基线工具 | Baseline Result / 基线成绩 | `golx` Result / `golx` 成绩 | Speedup / 加速比 | Verifier Pass Rate / 验证通过率 |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **B1 (`soup`, `B3/S23`, `1M`)** | `T=1` | `apgluxe_b3s23` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B1 (`soup`, `B3/S23`, `1M`)** | `T=8` | `apgluxe_b3s23` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B2 (`soup`, `B3/S2-i34q`, `500K`)** | `T=1` | `apgluxe_b3s2_i34q` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B2 (`soup`, `B3/S2-i34q`, `500K`)** | `T=8` | `apgluxe_b3s2_i34q` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B3 (`ship`, `B3/S23`, `c/3`)** | `T=1` | `ikpx2_b3s23` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B3 (`ship`, `B3/S23`, `c/3`)** | `T=8` | `ikpx2_b3s23` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B4 (`ship`, `B3/S23`, `(2,1)c/6`/`c/4d`)** | `T=8` | `ikpx2_b3s23` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B5 (`ship`, `B3/S2-i34q`)** | `T=8` | `ikpx2_b3s2_i34q` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` |
| **B6 (`react --complete 0`, `B3/S23`)** | `T=1` | `dr` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` (`--complete 1`) |
| **B6 (`react --complete 0`, `B3/S23`)** | `T=8` | `drift` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` (`--complete 1`) |
| **B7 (`react --complete 0`, `B3/S23-a5`)** | `T=1` / `T=8` | `drift` | `TBD (Gate-1)` | `TBD (Gate-1)` | `TBD` | `100%` (`--complete 1`) |

### 6.2 Optional CUDA Acceleration (Separated from CPU Parity) / 可选 CUDA GPU 加速（单独列示）

| Workload / 任务 | Rule / 规则 | Device / 设备 | Soups / 汤数量 | Throughput (`soups/s`) / 吞吐量 | Verifier Pass Rate / 验证通过率 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`golx soup --gpu`** | `B3/S23` | NVIDIA RTX 4060 Laptop GPU | `1,000,000` | `TBD (Gate-1)` | `100%` |
| **`golx soup --gpu`** | `B3/S2-i34q` | NVIDIA RTX 4060 Laptop GPU | `500,000` | `TBD (Gate-1)` | `100%` |
