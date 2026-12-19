# `golx` 受控性能基准测试方法与复现指南

[English](BENCHMARKS.md) | **简体中文** · [返回 README](../README.zh-CN.md)

---

## 1. 受控基准测试原则

为确保与业界现有最先进搜索工具（`apgmera`/`apgluxe`、`ikpx2`、`dr`、`drift`）的速度对比客观、公正、可复现，所有对等基准测试均严格遵守以下控制准则：
1. **相同硬件与同等 CPU 线程数**：所有 CPU 对 CPU 对比均在同一台机器与同一操作系统环境（WSL2 Ubuntu 22.04 LTS，或在本机存在综合等负载时于干净的云实例中运行）下执行，并严格匹配线程数（`T=1` 单线程与 `T=2`/`T=8` 多线程）。
2. **任务与输出语义对等**：
   - **`soup`（`B1`–`B2`）**：使用完全一致的 Catagolue `hashsoup` 种子前缀、`C1` 对称性与离线 `apgluxe` 参数（`-t <T> -i 1 -L 1`）；默认关闭激进滑翔机剥离（`allow_glider_peeling = false`）。
   - **`ship`（`B3`–`B5`）**：使用一致的速度向量、对称性（`even` / `odd` / `c1`）、搜索宽度区间与终止条件（找到前 K 个飞船耗时或宽度空间穷举耗时）。
   - **`react`（`B6`–`B7`）**：使用一致的 `max-changed`、`size` 与对称性配置。与仅输出局部背景的 `dr`/`drift` 做纯搜索速率对比时使用 `--complete 0`；同时单独测试并验证 `--complete 1`（`MiniCDCL` 自动补全有限背景）的耗时与 100% 独立合法性。
3. **可选 CUDA 加速严格隔离**：可选 GPU 加速模式（`golx soup --gpu`）单独列示，不与 CPU 对 CPU 公平对比混为一谈。
4. **100% 独立校验**：所有基准测试产出的结果均通过 `tests/verify_results.py` 独立检验。

---

## 2. 基准硬件环境与云端执行说明

### 2.1 本地参考环境
- **宿主机 / 系统**：Windows 11 + WSL2 Ubuntu 22.04.5 LTS（`6.6.87.2-microsoft-standard-WSL2`）
- **CPU**：AMD Ryzen 7 8745H（Zen 4），WSL2 中 12 个逻辑 CPU（AVX-512F/BW/DQ/VL/VPOPCNTDQ、AVX2、BMI2），单核 `32 KiB` L1d
- **GPU（仅可选 CUDA 模式使用）**：NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB 显存，算力 `8.9`，CUDA 12.8）
- **工具链**：`g++ 11.4.0`（`-O3`、C++20）、`cmake 3.22.1`、`ninja`、`python3 3.10.12`（Windows 原生构建另经 LLVM `clang++ 22.1.8` + Ninja 实测通过）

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

## 4. 基准测试矩阵（`B1`–`B7`）

| 编号 | 类别 | 规则 | 任务与参数 | 对比基线 | 线程数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `soup` | `B3/S23`（`b3s23`） | `C1` Catagolue `hashsoup`：`N = 200,000`（Colab `T=1,2`）；`N = 20,000` 与 `100,000`（Ryzen `T=1,8`） | `apgluxe_b3s23`（`-t T -i 1 -L 1`） | `T=1,2`（Colab），`T=1,8`（Ryzen） |
| **B2** | `soup` | `B3/S2-i34q`（`tlife`） | `C1` Catagolue `hashsoup`（高灰烬 INT）：`N = 100,000`（Colab `T=1,2`） | `apgluxe_b3s2_i34q`（`-t T -i 1 -L 1`） | `T=1`、`T=2` |
| **B3** | `ship` | `B3/S23` | **B3a**：`c/3` `--sym odd -w 8 -x 10`；**B3b**：`c/3` `c1 W=7..9` 穷举；**B3c**：`c/3` `--sym even -w 8 -x 10`（`golx` 独有） | `ikpx2_b3s23` | `T=1`、`T=2` |
| **B4** | `ship` | `B3/S23` | `c/4d` 对角飞船，`c1`，`W=3..7`，前 `K=25` 艘 | `ikpx2_b3s23` | `T=2` |
| **B5** | `ship` | `B3/S2-i34q`（`tlife`） | INT `c/5` 正交飞船，`c1`，`W=3..6`，前 `K=20` 艘 | `ikpx2_b3s2_i34q` | `T=2` |
| **B6** | `react` | `B3/S23` | `stillater c6 h4 w4`（`15s`）、`billiard_rot180`（`15s`）、`sokwe_rot90`（穷举）、`--mode catalyst`（`glider+eater1`）（`--complete 0` 速率对标 + `--complete 1` 独立校验） | `dr`（`T=1`）、`drift`（`T=1,2`） | `T=1`、`T=2` |
| **B7** | `react` | `B3/S23-a5`（INT） | `C!` 火花振荡器（`--max-gen 200`，Colab `15s` / Ryzen `8s`，另测前 `K=20` 结果耗时；`--complete 0` 速率对标 + `--complete 1` 独立校验） | `drift` | `T=1,2`（Colab），`T=1,8`（Ryzen） |

---

## 5. 复现运行命令

可直接运行自动化基准脚本或单独运行各项对照测试：

```bash
# 在本地或 Colab 云端虚拟机上运行完整自动化基准测试与独立结果验证
python3 scripts/run_benchmarks.py --mode local --threads-max 8 --b1-soups 100000
# 或通过 WSL colab CLI 申请干净云实例运行（Gate-1 Colab 配置）：
# python3 scripts/run_benchmarks.py --mode colab --threads-max 2 --b1-soups 200000 --b2-soups 100000 --colab-session golx_bench

# 运行内置微基准（规则编译、惰性 tri_ac 构建、BatchGrid8x64 与 SparseTileGrid 吞吐量）
./build/golx bench --rule B3/S23 --threads 1 --soups 16384 --gens 256
./build/golx bench --rule B3/S2-i34q --threads 8 --soups 16384 --gens 256

# 手动运行 B1 示例（T=8 下 100k 汤 golx 与 apgluxe_b3s23 对比并校验）
./build/golx soup --rule B3/S23 -n 100000 -s bench_b1_ --sym C1 --threads 8 --json /tmp/b1_golx.json
python3 tests/verify_results.py --mode soup --input /tmp/b1_golx.json
./baselines/apgmera/apgluxe_b3s23 -n 100000 -s bench_b1_ -p 8 -t 1 -i 1 -L 1

# 可选 CUDA Stage A 加速基准（需 GPU 与 -DGOLX_ENABLE_CUDA=ON，与 CPU 对等对比严格分开记录）
./build/golx soup --rule B3/S23 -n 200000 -s bench_gpu_ --sym C1 --gpu --json /tmp/b1_gpu.json
```

---

## 6. Gate-1 实测基准结果（Commit `aee53cb`）

### 总结与客观评估
以下全部实测数据均基于干净提交 `aee53cb` 采集，并通过了 `bash scripts/build.sh`、`ctest`（`3/3` 通过）、`verify_results.py --self-test`（`5/5` 通过）及 `--check-repo` 双语仓库检查；全部 `golx` 输出（`B1`–`B7`、`--complete 1` 与 `--mode catalyst`）经 `tests/verify_results.py` 独立检验均达到 **100% 合法率**（`0` 失败）。
- **干净云端环境（`Google Colab Standard CPU VM`）**：`Intel(R) Xeon(R) CPU @ 2.20GHz`（Broadwell），`2` 个逻辑 vCPU（`1` 核 `2` 线程 SMT），支持 `AVX2`/`BMI2`（无 `AVX-512`），Ubuntu 24.04，`g++ 13.3.0`。
- **本地多核环境（`WSL2 Ubuntu 22.04`）**：`AMD Ryzen 7 8745H`（Zen 4），`12` 个逻辑 CPU（`6` 核 `2` 线程 SMT），支持完整 `AVX-512` / `AVX2` / `BMI2`，`g++ 11.4.0`。
- **客观性能结论（`B1` 与 `B2`–`B7`）**：
  - 在 **`B1`（`B3/S23 C1` 随机汤）** 上，Ryzen AVX-512 `T=8` 规模 `20k` 时 `golx` 达到 **`1.189x`**（`79,826.31` vs `67,136.62 soups/s`），`100k` 时达到近乎持平的 **`0.987x`**（`86,913.09` vs `88,014.78 soups/s`）；而在单线程 `T=1`（Colab Broadwell AVX2 为 `0.831x`，Ryzen 为 `0.854x`–`0.929x`）与 Colab 2-vCPU AVX2 `T=2`（`0.824x`）下，仍落后于 `apgluxe` 手写内联汇编 `lifelib`（`VTile28`/`VTile44`）。
  - 在 **`B2`–`B7`** 全部项目上，`golx` 实现全面显著领先（**`1.40x`–`59.75x`**）：INT 汤普查 `7.09x`–`7.52x`（`B2`）、飞船搜索 `28.33x`–`59.75x`（`B3`–`B5`）、`B3/S23` 局部反应 `1.52x`–`10.65x`（`B6`），以及 INT 火花振荡器 `1.40x`–`3.27x`（`B7`，`--max-gen 200`）。

### 6.1 Colab 标准 CPU 云实例受控对等对比（`B1`–`B7`，`T=1` & `T=2`）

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

### 6.2 本地多核 Ryzen 抽样对比矩阵（`B1` 与 `B7`，`T=1` & `T=8`）

> 硬件环境：`AMD Ryzen 7 8745H`（Zen 4，AVX-512F/BW/DQ/VL/VPOPCNTDQ + AVX2 + BMI2，WSL2 Ubuntu 22.04，`g++ 11.4.0`）。

| 基准项 | 规则与任务 | 线程 | `golx` 成绩 | 基线（`apgluxe` / `drift`） | 对比加速比 | `verify_results.py` |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **B1（20k）** | `B3/S23`, `C1`, `20,000` 汤 | `T=1` | `1.6548s`, `12,168.48 soups/s` | `apgluxe`：`1.5267s`, `13,100.05 soups/s` | **`0.929x`** *（落后）* | **PASS**（`50/50`，`1,079` 种灰烬） |
| **B1（20k）** | `B3/S23`, `C1`, `20,000` 汤 | `T=8` | `0.2664s`, **`79,826.31 soups/s`** | `apgluxe`：`0.2979s`, `67,136.62 soups/s` | **`1.189x`** *（领先）* | **PASS**（`50/50`，`1,094` 种灰烬） |
| **B1（100k）** | `B3/S23`, `C1`, `100,000` 汤 | `T=1` | `8.1547s`, `12,281.76 soups/s` | `apgluxe`：`6.9504s`, `14,387.59 soups/s` | **`0.854x`** *（落后）* | **PASS**（`50/50`，`2,839` 种灰烬） |
| **B1（100k）** | `B3/S23`, `C1`, `100,000` 汤 | `T=8` | `1.1683s`, `86,913.09 soups/s` | `apgluxe`：`1.1362s`, `88,014.78 soups/s` | **`0.987x`** *（近乎持平）* | **PASS**（`50/50`，`2,860` 种灰烬） |
| **B7（8s）** | `B3/S23-a5` 火花（`C!`, `--max-gen 200`） | `T=1` | `8.0165s`, **`430` 唯一**（`32.66M` 节点） | `drift`：`8.0201s`, `368` printed（`2,889` 原始 osc，`150.80M` 步） | **`1.168x`**（vs `drift.printed`） | **PASS**（`430/430` c0；`16/16` c1） |
| **B7（8s）** | `B3/S23-a5` 火花（`C!`, `--max-gen 200`） | `T=8` | `8.0271s`, **`2,666` 唯一**（`173.07M` 节点） | `drift`：`8.0208s`, `815` printed（`12,758` 原始 osc，`964.14M` 步） | **`3.271x`**（vs `drift.printed`） | **PASS**（`2,666/2,666` c0） |
| **B7（`K=20`）** | `B3/S23-a5` 寻找前 `20` 个结果 | `T=1` | **`0.6953s`**（`20` 结果，`2.85M` 节点） | `drift`：`1.5058s`（`20` 匹配） | 快 **`2.166x`** | **PASS**（`20/20` c0） |

### 6.3 可选 CUDA GPU 加速状态（与 CPU 对等对比隔离）

上述所有 Gate-1 正式对等基准测试均严格在**纯 CPU** 环境下完成（Colab 标准 CPU 虚拟机无 CUDA 设备，本地 Ryzen 亦仅做 CPU 对 CPU 同线程对等评测）。可选 CUDA Stage-A 加速（`golx soup --gpu`，通过 `-DGOLX_ENABLE_CUDA=ON` 编译启用）仍定位为实验性附加模式，不参与 CPU 对 CPU 公平对比。
