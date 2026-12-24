# B3/S23 稀疏 resident continuation（实验，Linux x86-64 CUDA）

[English](README.md)

原范围仅 CPU 晋升的 256×256 handoff、现存 AVX512 配对稀疏 tile。种子、计时、分量阈值、相位历史、规则分类不变，其他输入保留原路径。普通 benchmark CMake 设置加 `-DGOLX_EXPERIMENTAL_RESIDENT24=ON`（默认关）。运行时 `GOLX_GPU_RESIDENT24=1` 使用 96 slot 或指定 8–192；未设/0 走原路。设备耗尽、运行时丢失、不支持宽度/规则/CPU 或短组均返回最后权威原生 checkpoint。可单独诊断 `GOLX_RESIDENT_STATS=1 GOLX_GPU_RESIDENT24=1`（实际 H2D/D2H、接受四代 wave、kernel/host driver 时间），正式测试不可只计 kernel 或预热 CUDA。每个原生 worker 拥有自己的池，搜索结束不保留设备状态。

每个四代边界精确重建有序队列、当前/前一相位、ghost halo、邻接 ID、人口历史、奇偶稳定及计时。限域只读 ray/peel 谓词仅跳过原本无修改的检查；原生 callback 是权威。部分 CUDA 组不提交；跨回调保持 host/device 状态，只发送 dirty 32-bit word。无固定坐标域假设；超出 per-soup 缓冲返回原生。

验证需匹配的预编译 golx_lib 和真实 B2 handoff（只作诊断）：

```sh
python tests/resident24_batch/check_batch.py TREE TREE/build OUT captured-handoff.gz --device nvcc
python tests/resident24_batch/check_batch.py TREE TREE/build OUT_CPU captured-handoff.gz --mock
c++ -O2 -std=c++17 -I src/cuda/resident24 tests/resident24_batch/test_wire.cpp -o /tmp/testwire && /tmp/testwire
```

必须另跑原完整 G1 成对比较及逐 soup 结果。此补丁无性能验收声明。

## 片上后续

有序队列、紧凑 tile 元数据和小坐标索引在整个多 wave 期间置于 block-local；当前/前一 tile 行仍在全局显存。halo 读取 barrier 后每 warp 更新自己的行，无中间全局复制。回 host guard 和 wire 格式不变。

```sh
python tests/resident24_batch/check_onchip.py CANDIDATE_TREE NATIVE_REF_TREE ORIGINAL_DIAGNOSTIC_TESTS_DIR OUT captured-handoff.gz nvcc
```

原诊断目录含独立 AVX/CUDA、405 合成+2 容量用例；每原生 wave 检查，不计分。

## 附加 host 工作（可选，默认关闭）

resident 已启用且 `GOLX_GPU_RESIDENT24_ASSIST=1` 时，同一原 worker 可在 GPU 计算接受组的同时处理独立原生 continuation。默认最多 35% 活任务（可整数指定 5–70%）；GPU prefix 与 CPU tail 不别名。CPU quantum 限 16 次原控制/转换，每次检查 ready event。不增加 worker、不改 horizon/计时。

```sh
python tests/resident24_batch/check_batch.py TREE TREE/build OUT captured-handoff.gz --device nvcc --assist
```

诊断丢弃已完成 GPU 组回复并注入 slot 拒绝，验证原生进度且无重复 soup。完整 G1 比较原生、resident、resident+assist；诊断 stats 分别显示 CPU/GPU 接受工作。

## 本地精确 glider 编辑（可选）

`GOLX_GPU_RESIDENT24_PEEL=1`：一次完整计划内 peel 不往返 host，保持首候选包围盒、有序交换删除、两相掩码、时钟重置和完整有序轨迹。terminal/歧义/分量到期不跳检查；缓冲可能溢出由 host 接管整个事件；完整组成功返回才接受轨迹。stats 单独看编辑计数。

`python tests/resident24_batch/check_native_peels.py TREE BUILD OUT HANDOFF.GZ`，另运行池故障回放及原完整 G1/G3。

## 版本化稀疏行平面（可选）

`GOLX_GPU_RESIDENT24_PLANES=1`：每 tile refresh halo 后直接演化，读邻居不可变旧版本，所有活跃 warp 完成后发布新版本。前一奇相由 tile 私有；不丢物理 halo/相位，交还时物化规范布局。与 device peel 独立；四代控制和主动队列顺序不变。

```sh
c++ -O2 -std=c++17 -I src/cuda/resident24 tests/resident24_batch/test_versions.cpp -o check_versions && ./check_versions
python tests/resident24_batch/check_onchip.py TREE REF_TREE tests/resident24_batch/native_reference OUT HANDOFF.GZ nvcc --planes
```

需常规故障池回放；REF_TREE 可为有匹配 build/ 或 build-cpu/ 的 TREE。

## 确定性并行 frontier 提交（可选）

`GOLX_GPU_RESIDENT24_ORDER=1` 选择版本化平面及并行元数据。每 wave 生成准确时序 proposal，wake 使用 pair 前人口，条件 wake 使用每提交前邻居人口。每目标取最小原 proposal rank，warp 按稳定顺序紧缩；若需创建缺失 tile，在任何推测元数据成为权威前，原序 device commit 接管。上述设备 oracle 加 `--order`，移植测试可编译 `-DGOLX_V4_ORDER`。

## Warp 过滤 frontier wake（独立选项）

`GOLX_GPU_RESIDENT24_WAKE=1` 同时检查 32 个有序源。一个源所需邻 tile 全已入队，wake 阶段结束前成员身份不可反转；仅其他源执行原有序 wake。遍历新增源，并按原顺序分配缺失 tile。不依赖规则提示、坐标、特定 soup 或基准限制。版本化平面及稳定提交可独立开关。片上 CUDA 差分加 `--wake`，便携协议测试加 `-DGOLX_V4_WAKE`。
