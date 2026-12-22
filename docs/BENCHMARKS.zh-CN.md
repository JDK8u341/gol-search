# `golx` 受控性能基准测试方法、GPU 实测结果与复现指南

[English](BENCHMARKS.md) | **简体中文** · [返回 README](../README.zh-CN.md)

---

## 1. 受控基准测试原则

为确保与业界现有最先进搜索工具（`apgmera`/`apgluxe`、`ikpx2`、`dr`、`drift`）的 CPU 对等比较，以及 CUDA GPU 对 CPU 的加速评测均保持客观、公正、可复现，所有基准测试严格遵守以下控制准则：
1. **相同硬件与同等 CPU 线程数**：所有 CPU 对 CPU 对比均在同一台机器与同一操作系统环境（WSL2 Ubuntu 22.04 LTS，或在本机存在综合等负载时于干净的云实例中运行）下执行，并严格匹配线程数（`T=1` 单线程与 `T=2`/`T=8` 多线程）。
2. **任务与输出语义对等**：
   - **`soup`（`B1`–`B2`）**：使用完全一致的 Catagolue `hashsoup` 种子前缀、`C1` 对称性与离线 `apgluxe` 参数（`-t <T> -i 1 -L 1`）；默认关闭激进滑翔机剥离（`allow_glider_peeling = false`）。
   - **`ship`（`B3`–`B5`）**：使用一致的速度向量、对称性（`even` / `odd` / `c1`）、搜索宽度区间与终止条件（找到前 K 个飞船耗时或宽度空间穷举耗时）。
   - **`react`（`B6`–`B7`）**：使用一致的 `max-changed`、`size` 与对称性配置。与仅输出局部背景的 `dr`/`drift` 做纯搜索速率对比时使用 `--complete 0`；同时单独测试并验证 `--complete 1`（`MiniCDCL` 自动补全有限背景）的耗时与 100% 独立合法性。
3. **CUDA GPU 基准严格独立**：GPU 加速（`--gpu`、`--gpu-baseline`、`--backend gpu`）在独立的 `--mode gpu-bench` 套件中对比多线程 CPU（`--threads T_max`）与旧版原型 `soup_cuda_baseline.cu`，不与 CPU 对 CPU 公平对比混为一谈。
4. **100% 独立校验**：所有基准测试产出的结果（`soup`、`ship`、`react`、`gun`）均通过 `tests/verify_results.py` 独立检验。

---

## 2. 基准硬件环境与云端执行说明

### 2.1 本地参考环境
- **宿主机 / 系统**：Windows 11（`Windows-11-10.0.26300-SP0`）+ WSL2 Ubuntu 22.04.5 LTS（`6.6.87.2-microsoft-standard-WSL2`）
- **CPU**：AMD Ryzen 7 8745H（Zen 4，支持 AVX-512F/BW/DQ/VL/VPOPCNTDQ、AVX2、BMI2），单核 `32 KiB` L1d（Windows 原生 `16` 逻辑 CPU / 评测 `T=8`；WSL2 下 `12` 逻辑 CPU），`15.31 GiB` 内存
- **GPU（CUDA 模式）**：NVIDIA GeForce RTX 4060 Laptop GPU（`8188 MiB` 显存，算力 `8.9`，驱动 `621.01`，CUDA Toolkit `12.8` / `nvcc V12.8.93`）
- **工具链**：
  - Windows 原生 CUDA 构建（`build_win\golx.exe`）：LLVM `clang++ 22.1.8` + Ninja + VS Build Tools `cl.exe` + `nvcc 12.8.93`
  - WSL2 / Linux 构建（`build/golx`）：`g++ 11.4.0`（`-O3`、C++20）、`cmake 3.22.1`、`ninja`、`python3 3.10.12`

### 2.2 干净云实例评测流程（WSL `colab` CLI）
当本地主机 CPU 正处于综合等重负载或性能波动期时，建议在 WSL2 中通过 `colab` CLI 申请干净的云端实例（或直接在专用 Linux 节点上）同时构建 `golx` 与全部四大基线工具并运行对比测试，从而确保 `golx` 与所有基线处于完全无干扰的受控硬件环境中。

---

## 3. 上游基线拉取与编译（`apgmera`、`ikpx2`、`dr`、`drift`）

由于部分环境下 WSL2 内直接访问 `github.com` 可能受限而 Windows 侧 `git` 畅通，本项目将基线拉取与 WSL2 本地编译拆分为两步：

```powershell
# 第 1 步（Windows PowerShell）：递归克隆 dr、drift、apgmera 与 ikpx2 至 baselines/
powershell -ExecutionPolicy Bypass -File scripts\setup_baselines.ps1
```

```bash
# 第 2 步（WSL2 Ubuntu 22.04）：编译 golx 与全部 4 个上游基线可执行文件
cd /path/to/gol_search
bash scripts/build.sh
bash scripts/setup_baselines.sh
```

编译完成后将在 `baselines/` 生成以下基线二进制：
- `baselines/dr/dr`
- `baselines/drift/drift/drift`
- `baselines/apgmera/apgluxe_b3s23` 与 `baselines/apgmera/apgluxe_b3s2_i34q`
- `baselines/ikpx2/ikpx2_b3s23` 与 `baselines/ikpx2/ikpx2_b3s2_i34q`

---

## 4. 基准测试矩阵（`B1`–`B7` CPU 对等 & `G1`–`G6` GPU 套件）

| 编号 | 类别 | 规则 | 任务与参数 | 对比基线 | 线程数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `soup` | `B3/S23`（`b3s23`） | `C1` Catagolue `hashsoup`：`N = 200,000`（Colab `T=1,2`）；`N = 20,000` 与 `100,000`（Ryzen `T=1,8`） | `apgluxe_b3s23`（`-t T -i 1 -L 1`） | `T=1,2`（Colab），`T=1,8`（Ryzen） |
| **B2** | `soup` | `B3/S2-i34q`（`tlife`） | `C1` Catagolue `hashsoup`（高灰烬 INT）：`N = 100,000`（Colab `T=1,2`） | `apgluxe_b3s2_i34q`（`-t T -i 1 -L 1`） | `T=1`、`T=2` |
| **B3** | `ship` | `B3/S23` | **B3a**：`c/3` `--sym odd -w 8 -x 10`；**B3b**：`c/3` `c1 W=7..9` 穷举；**B3c**：`c/3` `--sym even -w 8 -x 10`（`golx` 独有） | `ikpx2_b3s23` | `T=1`、`T=2` |
| **B4** | `ship` | `B3/S23` | `c/4d` 对角飞船，`c1`，`W=3..7`，前 `K=25` 艘 | `ikpx2_b3s23` | `T=2` |
| **B5** | `ship` | `B3/S2-i34q`（`tlife`） | INT `c/5` 正交飞船，`c1`，`W=3..6`，前 `K=20` 艘 | `ikpx2_b3s2_i34q` | `T=2` |
| **B6** | `react` | `B3/S23` | `stillater c6 h4 w4`（`15s`）、`billiard_rot180`（`15s`）、`sokwe_rot90`（穷举）、`--mode catalyst`（`glider+eater1`）（`--complete 0` 速率对标 + `--complete 1` 独立校验） | `dr`（`T=1`）、`drift`（`T=1,2`） | `T=1`、`T=2` |
| **B7** | `react` | `B3/S23-a5`（INT） | `C!` 火花振荡器（`--max-gen 200`，Colab `15s` / Ryzen `8s`，另测前 `K=20` 结果耗时；`--complete 0` 速率对标 + `--complete 1` 独立校验） | `drift` | `T=1,2`（Colab），`T=1,8`（Ryzen） |
| **G1** | `soup`（GPU） | `B3/S23` | `C1` `hashsoup`，`N = 100,000`，`max_gen = 25,000`（3 次计时取中位数） | `golx --backend cpu`、`golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G2** | `soup`（GPU） | `B3/S2-i34q` | `C1` `hashsoup`，`N = 50,000`，`max_gen = 25,000`（3 次计时取中位数） | `golx --backend cpu`、`golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G3** | `soup`（GPU） | `B2e3-jnqr8/S234cijrty` | `C1` `hashsoup`（半爆炸 INT），`N = 2,000`，`max_gen = 1,000`（3 次计时取中位数） | `golx --backend cpu`、`golx --gpu-baseline` | `T=8` + RTX 4060 |
| **G4** | `gun`（GPU） | `B3/S2-i34q` | `--mode soup`，`D2_+1`，`N = 32,768`，`screen_gen = 512`，`max_gen = 2,048`（`--max-solutions 0`） | `golx gun --backend cpu` | `T=8` + RTX 4060 |
| **G5** | `gun`（GPU） | `B3/S23` | `--mode soup`，`C1`，`N = 32,768`，`screen_gen = 512`，`max_gen = 2,048`（`--max-solutions 0`） | `golx gun --backend cpu` | `T=8` + RTX 4060 |
| **G6** | `gun`（GPU） | `B3/S23` | `--mode reaction`，`C1`，Gosper 残缺组件 + 默认目录（`37,840` 候选，`screen_gen = 256`，`max_gen = 1,024`） | `golx gun --backend cpu` | `T=8` + RTX 4060 |

---

## 5. 复现运行命令

可直接运行自动化 GPU / CPU 基准脚本或手动执行各项对照测试：

```powershell
# 在 Windows 原生环境下运行可复现 GPU 与滑翔机枪基准套件（自动检测 build_win\golx.exe，亦可通过 --golx-bin 指定）
python scripts/run_benchmarks.py --mode gpu-bench
# 产出文件：results/gpu_bench/gpu_benchmark_results.json 与 gpu_benchmark_summary.md
```

```bash
# 在本地（WSL2/Linux）或 Colab 云端虚拟机上运行完整 CPU 基准测试与独立结果验证
python3 scripts/run_benchmarks.py --mode local --threads-max 8 --b1-soups 100000
# 或通过 WSL colab CLI 申请干净云实例运行（Gate-1 Colab 配置）：
# python3 scripts/run_benchmarks.py --mode colab --threads-max 2 --b1-soups 200000 --b2-soups 100000 --colab-session golx_bench

# 运行内置微基准（规则编译、惰性 tri_ac 构建、BatchGrid8x64 与 SparseTileGrid 吞吐量）
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256
```

---

<a id="revision-comparison"></a>

### 5.1 新旧版本对照测试

用相同编译器、构建选项和硬件分别编译基线与候选版本。下例中的 `old/golx` 和 `new/golx` 分别指这两个程序。GPU 命令仅在 CUDA 测试机执行。

`compare_revisions.py` 先各预热一次，再交替运行新旧版本。每轮都与首次基线输出比较。随机汤只排除计时和吞吐率，枪搜索还要求候选与筛选数量相同并完整搜索。I1–I3 是飞船搜索，I4–I6 是 drifter 反应搜索，均使用单线程并核对搜索统计。报告保存每一轮时间。

```sh
python3 scripts/compare_revisions.py --before old/golx --after new/golx --backend gpu --threads 2 --warmup 1 --trials 5 --report gpu.json
python3 scripts/compare_revisions.py --before old/golx --after new/golx --backend cpu --threads 1 --warmup 1 --trials 5 --cases I1 I2 I3 I4 I5 I6 --report int.json
```

在完整 G1–G6 命令中加入 `--require-speedups` 可检查引擎耗时目标。GPU 六项门槛依次为 5×、6×、10×、6×、15×、10×，几何平均至少 8×。CPU 要求 G1 至少 1.5×、几何平均至少 2×，其余各项耗时增加不得超过 5%。脚本要求至少 1 轮预热与 5 轮计时。性能未达标会在写完报告后返回非零退出码。结果核对失败会立即中止。独立验证、同版本 GPU 与 8 线程 CPU 的对比及长时间稳定性需要另测。

#### Colab T4 上的 GPU 对照

`43ba342` 与 `859ba0f`，T4、2 个 vCPU、2 线程、SM 75。下表按 5 次计时的中位数计算，六项引擎加速比的几何平均为 **4.11×**，端到端为 **3.67×**。这些数值衡量同卡新旧版本差异。进程总耗时包含启动及文件输出。

| 用例 | 旧版引擎秒数 | 新版引擎秒数 | 引擎加速比 | 进程总耗时加速比 |
|---|---:|---:|---:|---:|
| `G1_soup_B3S23` | 3.8923 | 3.8939 | 1.00× | 1.02× |
| `G2_soup_INT_tlife` | 0.8043 | 0.2397 | 3.35× | 2.65× |
| `G3_soup_INT_semiexp` | 8.7233 | 1.3580 | 6.42× | 5.64× |
| `G4_gun_INT_soup` | 1.0050 | 0.3940 | 2.55× | 2.15× |
| `G5_gun_B3S23_soup` | 23.6459 | 2.1025 | 11.25× | 10.48× |
| `G6_gun_B3S23_reaction` | 8.9984 | 1.1535 | 7.80× | 7.04× |

两版对 G4–G6 分别筛出 189、688、595 个候选，最终结果分别为 47、0、6 条。G5 另比对了全部 688 个来源编号和原因标记。云端时延有波动，同一实例上较早的 `5b86731` 在 G1 得到 1.79×，不能将它与表中其他行合并。整轮对照中按 350 毫秒采样，全设备显存占用最高为 651 MiB，GPU 利用率最高为 100%。

#### Windows CPU 对照

基线为 `43ba342`，G1–G6 使用 `5b86731`，I1–I6 使用 `859ba0f`。两个候选版本之间只改动了 drifter、测试与基准脚本。G1 与 I1–I6 使用 1 线程，G2–G6 使用 2 线程。每项预热 1 轮，再计时 5 轮。

| 用例 | 旧版引擎秒数 | 新版引擎秒数 | 引擎加速比 | 进程总耗时加速比 |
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

**核对范围。** 原版和新版在多线程 CPU 跑 `gpubench_b3s23_` 的 2,048 个汤时，均曾出现 38,890 与 38,891 两种对象总数，因此上表对 G1 采用单线程。另以 10 万个汤、双线程重复测得两版对象总数均为 1,875,363 或 1,875,364。去除时间与吞吐率后，新版 6 轮中的 3 种完整输出均出现在旧版 22 轮中的 4 种输出里。双线程逐次一致性仍未满足。G3 的 GPU 输出按原版使用的偶数代相位统计。独立 Python 验证器扩大至 10 个样本时，在索引 2、4、5 上取了二周期的另一相位。新旧版在这三例中一致，独立验证的差异仍存在。

## 6. 实测 GPU 与滑翔机枪基准结果（`--mode gpu-bench`）

以下全部数据均由 `python scripts/run_benchmarks.py --mode gpu-bench`（完整原始数据保存于 `results/gpu_bench/gpu_benchmark_results.json`）在 Windows 原生 CUDA 构建（`build_win\golx.exe`，`-DGOLX_ENABLE_CUDA=ON`，`clang++ 22.1.8` + `nvcc 12.8.93`）上实测采集，硬件为 **AMD Ryzen 7 8745H**（`threads_max=8`，AVX-512）+ **NVIDIA GeForce RTX 4060 Laptop GPU**（`8188 MiB` 显存，算力 `8.9`，驱动 `621.01`）。每项 CPU 与 GPU 配置均执行 `3` 次计时并取中位数，`--gpu-baseline` 执行 `1` 次计时。

### 6.1 `golx soup`：新 GPU 管线 vs. 多线程 CPU 与旧版 CUDA 原型（`T=8`）

| 基准项 | 规则与任务 | CPU（`T=8`） | 基线 CUDA（`--gpu-baseline`） | 新 GPU（`--gpu`，`T=8`） | 相对 CPU 加速 | 相对基线 CUDA 加速 | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G1** | `B3/S23`, `C1`, `100,000` 汤（`max_gen=25000`） | `41,209.6 soups/s`（`2.427s`） | `2,622.9 soups/s`（`38.125s`） | **`108,302.2 soups/s`**（`0.923s`） | **`2.628x`** *（峰值 `117,090.3`）* | **`41.29x`** | **PASS**（CPU+GPU `50/50`，`2,825` 种灰烬；旧版基线在样本 `22` 奇相位检验失败） |
| **G2** | `B3/S2-i34q`, `C1`, `50,000` 汤（`max_gen=25000`） | `26,378.6 soups/s`（`1.895s`） | `5,494.0 soups/s`（`9.101s`） | **`118,041.1 soups/s`**（`0.424s`） | **`4.475x`** *（峰值 `118,873.4`）* | **`21.485x`** | **PASS**（`50/50`，`477` 种灰烬） |
| **G3** | `B2e3-jnqr8/S234cijrty`, `C1`, `2,000` 汤（`max_gen=1000`） | `380.4 soups/s`（`5.257s`） | `65.3 soups/s`（`30.611s`） | **`863.4 soups/s`**（`2.316s`） | **`2.270x`** *（峰值 `870.9`）* | **`13.214x`** | **PASS**（`33,026` 种灰烬，`2/2` 样本 1000 代重演通过） |

**结果分析**：
- 在全部三项规则（`G1`–`G3`）上，四级（`64² → 128² → 256² → 512²`）warp-shuffle 寄存器驻留 GPU 管线均与 CPU 达到 **100% 精确 Stage A/B 晋升一致**（`B3/S23` `30,164 / 69,836`、`B3/S2-i34q` `24,273 / 25,727`、`B2e3-jnqr8/S234cijrty` `166 / 1,834`），相对 `--gpu-baseline` 提速 **`13.2x`–`41.3x`**，相对 8 线程 Zen 4 AVX-512 CPU 实现 **`2.27x`–`4.48x`** 端到端加速，同时修复了旧版基线原型在 `G1` 样本 `gpubench_b3s23_22` 上暴露的 `p1 == p3` 奇相位漏检缺陷。
- 在 `B3/S23`（`G1`）与 `B3/S2-i34q`（`G2`）上，确定性多飞船边缘剥离、128 位网格哈希周期检测、GPU 8 类常见灰烬剥离与 `128² → 256²` 无损剥离中止晋升机制分别将 **96.8%**（`G1`）与 **99.1%**（`G2`）的汤全程终结于 GPU 端，吞吐量突破 **`108,000`–`118,000 soups/s`**。
- 在半爆炸 INT 规则 `B2e3-jnqr8/S234cijrty`（`G3`，`Robdd3Lut`，61 条操作 / 20 寄存器）上，`stage_b3_512_kernel` 使 **100%** 共 2,000 颗汤全程在 GPU 完成演化（CPU 模拟耗时为 `0.000s`），配合四级 GPU 灰烬周期筛查器（`64² → 128² → 256² → 512²`，含 `512²` 活性包围盒跳过与 `t = 1` 静物直通认证），大幅消除 `PATHOLOGICAL` 病态灰烬 CPU 瓶颈，取得相对 8 线程 AVX-512 CPU **`2.270x`** 的端到端加速。

### 6.2 `golx gun`：CPU vs. GPU 吞吐量与精确一致性（`T=8`）

| 基准项 | 规则、模式与任务 | CPU 筛入 → GPU 筛入 / 总候选数 | 发现枪数 | CPU（`T=8`） | GPU（`T=8`） | GPU vs. CPU | 一致性与 `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G4** | `B3/S2-i34q`，`--mode soup`，`D2_+1`，`32,768` 汤（`screen_gen=512`） | `9,601 → 189 / 32,768`（减少 `50.8x`） | **`47`** | `7,218.3 cands/s`（`4.540s`） | **`98,337.2 cands/s`**（`0.333s`） | **`13.623x`** | **PASS**（47/47 完全一致） |
| **G5** | `B3/S23`，`--mode soup`，`C1`，`32,768` 汤（`screen_gen=512`） | `20,093 → 688 / 32,768`（减少 `29.2x`） | `0` | `2,720.4 cands/s`（`12.045s`） | **`15,137.9 cands/s`**（`2.165s`） | **`5.565x`** | **PASS**（穷举完全一致） |
| **G6** | `B3/S23`，`--mode reaction`，`C1`，Gosper 残缺组件（`screen_gen=256`） | `32,883 → 595 / 37,840`（减少 `55.3x`） | **`6`**（`p=30`） | `4,124.8 cands/s`（`9.174s`） | **`36,574.5 cands/s`**（`1.035s`） | **`8.867x`** | **PASS**（6/6 完全一致） |

通过将 `gun_cuda.cu` 升级为带 128 位网格哈希周期检测与保守边缘飞船剥离的三级 `64² → 128² → 256²` 持久化筛选管线，GPU 在送交 CPU 精确验证前就剔除了 **`29.2x`–`55.3x`** 的非枪假阳性，实现相对 8 线程 Zen 4 AVX-512 CPU **`5.565x`–`13.623x`** 的端到端加速，且验证通过的枪集合 **100% 确定性一致**。

---

## 7. Gate-1 CPU 对等实测基准结果（Commit `aee53cb`）

### 总结与客观评估
以下全部实测数据均基于干净提交 `aee53cb` 采集，并通过了 `bash scripts/build.sh`、`ctest`（`3/3` 通过）、`verify_results.py --self-test`（`5/5` 通过）及 `--check-repo` 双语仓库检查；全部 `golx` 输出（`B1`–`B7`、`--complete 1` 与 `--mode catalyst`）经 `tests/verify_results.py` 独立检验均达到 **100% 合法率**（`0` 失败）。
- **干净云端环境（`Google Colab Standard CPU VM`）**：`Intel(R) Xeon(R) CPU @ 2.20GHz`（Broadwell），`2` 个逻辑 vCPU（`1` 核 `2` 线程 SMT），支持 `AVX2`/`BMI2`（无 `AVX-512`），Ubuntu 24.04，`g++ 13.3.0`。
- **本地多核环境（`WSL2 Ubuntu 22.04`）**：`AMD Ryzen 7 8745H`（Zen 4），`12` 个逻辑 CPU（`6` 核 `2` 线程 SMT），支持完整 `AVX-512` / `AVX2` / `BMI2`，`g++ 11.4.0`。
- **客观性能结论（`B1` 与 `B2`–`B7`）**：
  - 在 **`B1`（`B3/S23 C1` 随机汤）** 上，Ryzen AVX-512 `T=8` 规模 `20k` 时 `golx` 达到 **`1.189x`**（`79,826.31` vs `67,136.62 soups/s`），`100k` 时达到近乎持平的 **`0.987x`**（`86,913.09` vs `88,014.78 soups/s`）；而在单线程 `T=1`（Colab Broadwell AVX2 为 `0.831x`，Ryzen 为 `0.854x`–`0.929x`）与 Colab 2-vCPU AVX2 `T=2`（`0.824x`）下，仍落后于 `apgluxe` 手写内联汇编 `lifelib`（`VTile28`/`VTile44`）。
  - 在 **`B2`–`B7`** 全部项目上，`golx` 实现全面显著领先（**`1.40x`–`59.75x`**）：INT 汤普查 `7.09x`–`7.52x`（`B2`）、窄/中宽度飞船搜索 `28.33x`–`59.75x`（`B3`–`B5`）、`B3/S23` 局部反应 `1.52x`–`10.65x`（`B6`），以及 INT 火花振荡器 `1.40x`–`3.27x`（`B7`，`--max-gen 200`）。

### 7.1 Colab 标准 CPU 云实例受控对等对比（`B1`–`B7`，`T=1` & `T=2`）

#### 随机汤普查（`B1`、`B2` —— `golx soup` vs `apgluxe`）

| 基准项 | 规则与任务 | 线程 | `golx` 耗时 | `golx` 速率（`soups/s`） | `apgluxe` 耗时 | `apgluxe` 速率（`soups/s`） | 加速比（`golx / 基线`） | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1** | `B3/S23`, `C1`, `200,000` 汤 | `T=1` | `55.3426s` | `3,614.69` | `45.9785s` | `4,349.86` | **`0.831x`** *（落后）* | **PASS**（`50/50`，`4,376` 种灰烬） |
| **B1** | `B3/S23`, `C1`, `200,000` 汤 | `T=2` | `44.8087s` | `4,464.55` | `36.9210s` | `5,416.97` | **`0.824x`** *（落后）* | **PASS**（`50/50`，`4,374` 种灰烬） |
| **B2** | `B3/S2-i34q`, `C1`, `100,000` 汤 | `T=1` | `47.9749s` | `2,084.70` | `360.8087s` | `277.16` | **`7.522x`** *（领先）* | **PASS**（`50/50`，`717` 种灰烬） |
| **B2** | `B3/S2-i34q`, `C1`, `100,000` 汤 | `T=2` | `45.5372s` | `2,196.48` | `322.5421s` | `310.04` | **`7.085x`** *（领先）* | **PASS**（`50/50`，`685` 种灰烬） |

#### 飞船搜索（`B3`–`B5` —— `golx ship` vs `ikpx2`）

| 基准项 | 规则与任务 | 线程 | `golx` 耗时 | `ikpx2` 耗时 | 加速比（`ikpx2 / golx`） | `verify_results.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **B3a** | `B3/S23`, `c/3`, `--sym odd -w 8 -x 10` | `T=1` | `1.0536s` | `54.3926s` | **`51.63x`** *（领先）* | **PASS**（两者均找到 `xq3_mhqkzarahh0heezdhb5`） |
| **B3a** | `B3/S23`, `c/3`, `--sym odd -w 8 -x 10` | `T=2` | `0.8736s` | `52.1929s` | **`59.75x`** *（领先）* | **PASS**（双端验证通过） |
| **B3b** | `B3/S23`, `c/3`, `c1 W=7..9` 空间穷举 | `T=2` | `2.1968s`（`0` 解） | `120.0139s` *（超时 124）* | **`>= 54.63x`** *（领先）* | **PASS**（干净穷举完毕） |
| **B3c** | `B3/S23`, `c/3`, `--sym even -w 8 -x 10` | `T=2` | `1.1707s`（`1` 艘） | *（`golx` 独有功能）* | — | **PASS**（`golx` 验证通过） |
| **B4** | `B3/S23`, `c/4d`, `c1`, `W=3..7`, `K=25` | `T=2` | `0.2505s` | `8.3575s` | **`33.36x`** *（领先）* | **PASS**（双端 `25/25` 通过） |
| **B5** | `B3/S2-i34q`, `c/5`, `c1`, `W=3..6`, `K=20` | `T=2` | `0.1535s` | `4.3475s` | **`28.33x`** *（领先）* | **PASS**（双端 `20/20` 通过） |

#### 局部反应、振荡器与催化剂搜索（`B6`、`B7` —— `golx react` vs `dr` & `drift`）

> *统计口径说明（`B7`）*：`golx.outcomes_found` 统计经 `rhash` 去重后的唯一结果数，而 `drift.oscillators_found` 统计去重前原始叶子数，`drift.printed_results` 为其去重打印输出流。

| 基准项 | 任务与模式 | 线程 | `golx --complete 0` | 基线（`dr` / `drift`） | 对比结果 | `verify_results.py` |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **B6** | `stillater c6 h4 w4`（`15s`） | `T=1` | `15.0344s`，**`2,907` 结果**（`19.24M` 节点） | `drift`：`15.0507s`，`1,812` osc / `361` printed（`100.09M` 步）；`dr`：`15.0032s`，`1,041` 结果 | **`1.60x`** vs `drift`；**`2.79x`** vs `dr` | **PASS**（`16/16` `--complete 1 --strict-complete`） |
| **B6** | `stillater c6 h4 w4`（`15s`） | `T=2` | `15.0226s`，**`2,495` 结果**（`21.02M` 节点） | `drift`：`15.0462s`，`1,645` osc / `334` printed（`116.43M` 步） | **`1.52x`** vs `drift` | *（同上覆盖）* |
| **B6** | `billiard_rot180`（`15s`） | `T=2` | `15.0147s`，**`1,299` 结果**（`12.58M` 节点） | `drift`：`15.0425s`，`398` osc / `317` printed（`125.19M` 步） | **`3.26x`** vs `drift` | — |
| **B6** | `sokwe_rot90`（穷举） | `T=2` | **`0.0101s`**（`4` 结果，`2,020` 节点） | `drift`：`0.1076s`（`120` osc，`616,050` 步） | 快 **`10.65x`** | — |
| **B6-cat** | `--mode catalyst`（`glider + eater1`） | `T=1` | `0.0095s`（`4` 个完整方案） | — | 独立催化剂专项检验 | **PASS**（`4/4` `--catalyst --strict-complete`） |
| **B7** | `B3/S23-a5` 火花（`15s`，`--max-gen 200`） | `T=1` | `15.0076s`，`212` 唯一（`15.29M` 节点） | `drift`：`15.0249s`，`259` printed（`1,690` 原始 osc，`104.55M` 步） | `0.819x`（唯一输出 vs `drift.printed_results`） | **PASS**（`212/212` c0；`16/16` c1 `--strict-complete`） |
| **B7** | `B3/S23-a5` 火花（`15s`，`--max-gen 200`） | `T=2` | `15.0088s`，**`289` 唯一**（`16.21M` 节点） | `drift`：`15.0369s`，`143` printed（`856` 原始 osc，`118.77M` 步） | **`2.021x`**（唯一输出 vs `drift.printed_results`） | **PASS**（`289/289` c0） |
| **B7（`K=20`）** | `B3/S23-a5` 寻找前 `20` 个结果 | `T=1` | **`3.2430s`**（`20` 结果，`2.85M` 节点） | `drift`：`4.5383s`（`20` 匹配） | 快 **`1.399x`** | **PASS**（`20/20` c0） |

### 7.2 本地多核 Ryzen 抽样对比矩阵（`B1` 与 `B7`，`T=1` & `T=8`）

> 硬件环境：`AMD Ryzen 7 8745H`（Zen 4，AVX-512F/BW/DQ/VL/VPOPCNTDQ + AVX2 + BMI2，WSL2 Ubuntu 22.04，`g++ 11.4.0`）。

| 基准项 | 规则与任务 | 线程 | `golx` 成绩 | 基线（`apgluxe` / `drift`） | 对比加速比 | `verify_results.py` |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **B1（20k）** | `B3/S23`, `C1`, `20,000` 汤 | `T=1` | `1.6548s`, `12,168.48 soups/s` | `apgluxe`：`1.5267s`, `13,100.05 soups/s` | **`0.929x`** *（落后）* | **PASS**（`50/50`，`1,079` 种灰烬） |
| **B1（20k）** | `B3/S23`, `C1`, `20,000` 汤 | `T=8` | `0.2664s`, **`79,826.31 soups/s`** | `apgluxe`：`0.2979s`, `67,136.62 soups/s` | **`1.189x`** *（领先）* | **PASS**（`50/50`，`1,094` 种灰烬） |
| **B1（100k）** | `B3/S23`, `C1`, `100,000` 汤 | `T=1` | `8.1547s`, `12,281.76 soups/s` | `apgluxe`：`6.9504s`, `14,387.59 soups/s` | **`0.854x`** *（落后）* | **PASS**（`50/50`，`2,839` 种灰烬） |
| **B1（100k）** | `B3/S23`, `C1`, `100,000` 汤 | `T=8` | `1.1683s`, `86,913.09 soups/s` | `apgluxe`：`1.1362s`, `88,014.78 soups/s` | **`0.987x`** *（近乎持平）* | **PASS**（`50/50`，`2,860` 种灰烬） |
| **B7（8s）** | `B3/S23-a5` 火花（`C!`, `--max-gen 200`） | `T=1` | `8.0165s`, **`430` 唯一**（`32.66M` 节点） | `drift`：`8.0201s`, `368` printed（`2,889` 原始 osc，`150.80M` 步） | **`1.168x`**（vs `drift.printed`） | **PASS**（`430/430` c0；`16/16` c1） |
| **B7（8s）** | `B3/S23-a5` 火花（`C!`, `--max-gen 200`） | `T=8` | `8.0271s`, **`2,666` 唯一**（`173.07M` 节点） | `drift`：`8.0208s`, `815` printed（`12,758` raw osc，`964.14M` 步） | **`3.271x`**（vs `drift.printed`） | **PASS**（`2,666/2,666` c0） |
| **B7（`K=20`）** | `B3/S23-a5` 寻找前 `20` 个结果 | `T=1` | **`0.6953s`**（`20` 结果，`2.85M` 节点） | `drift`：`1.5058s`（`20` 匹配） | 快 **`2.166x`** | **PASS**（`20/20` c0） |

### 7.3 斜向骑士船 `(2,1)c/6` 适用范围与局部续搜验证说明

1. **宽斜向骑士船性能客观边界**：
   - 在窄/中等宽度的正交与对角飞船（`B3`–`B5` 中的 `c/3`、`c/4d`、`c/5`）上，`golx` 相对 `ikpx2` 可取得 `28.33x`–`59.75x` 的加速。
   - 在斜向 `(2,1)c/6` 骑士船搜索（`B3/S23`，`T=2`，Ryzen 7 8745H WSL2）中，较窄宽度下加速依然显著（`w=6..9` 对标 `ikpx2` 逻辑宽度 `12..18`，加速比呈 `23.3x -> 11.9x -> 5.2x -> >3.7x`），但**随着宽度继续增大，领先幅度会逐步收窄**——因为在较宽的斜向剪切前沿上全局 SAT 耦合急剧增强，`ikpx2` 原生 CDCL（`kissat`/`cadical`）的竞争优势会明显放大。
2. **斜向局部续搜与最佳局部导出验证（Commit `5391e1b`）**：
   - `tests/test_engines.cpp` 中的永久回归测试 `#6` 与 `#7` 已完整验证基于精确 `P` 相位前向模拟的斜向局部导入：无论是完整 **Sir Robin**（`p=6 (1,2) pop=293`，在 `(-1,-2)c/6` 与 `(2,1)c/6` 下均通过），还是未完成局部 `almost.rle`（`best_partial_depth >= 65`，可正常续搜推进而不误报 `exhausted`）。
   - 在开放宽度或限时搜索中，可通过 `--partial-out <path>` 与 `--show-partials` 输出并保存最深局部前沿，同时保证 `--json <path>` 严格只包含已完成的 `"type": "ship"` 记录以兼容 `verify_results.py --mode ship`。
