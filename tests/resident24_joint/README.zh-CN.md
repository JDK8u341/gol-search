# CPU64 / B256 producer 共存：仅验收

[English](README.md)

以不改的 corrected V6A `56d0150cce44cc727a0abcfe21a5131dd5bbab51` 为共同基础。不改计时命令、时钟、代数限制、工作大小、种子、SPARSE48/ADAPT，不是目标吞吐已达成的证据。

* `GOLX_GPU_R24_CPU64=1`：提交原 CPU64 handoff，加载原代数、两 64² 平面及空初始轨迹；不查询 producer。
* `GOLX_GPU_PRODUCER_PREFIX=1`：处理真实 CPU256 头，先加载两 256² 相位与已有轨迹，匹配验证的 prefix 只消费一次，再由原生 owner 运行到期 pre/post 动作。无、拒绝、丢失的 producer 结果不改原生来源。
* 两个开关可独立或共同启用，均需原 B3/S23 resident 后端。两来源共享 slot/fresh/refill/drain、原生协助与权威 rollback；后续 resident 丢包不应回滚已接受 producer prefix。

单独 producer 补丁 `c8d296d8667ec586a7a1a463f12bb4a8ee91893a`，CPU64 补丁 `c0b9bf14443510166edce5cd3fad44635263f142`，同 V6A 基础。20 个生产/单独验证路径的准确投影：

```sh
python3 tests/resident24_joint/verify_projection.py "$V6A" "$PRODUCER_TREE" "$CPU64_TREE" "$JOINT"
```

合并 host 仅在同一个 resident-job callback 进行来源特有初始化。验证器逐字节重建两套单独 host TU 及全部非共享路径；联合验证与发布代码分离。

## 专用设备，计时前

清洁 CMake Release CUDA ON、SM75、experimental resident；原测试必过。按两组上述独立套件重建原完整 G1 的 335 CPU64、38 CPU256 handoff，只限本环境内捕获；摘要和大小仅作 QA。运行首事件、两相、轨迹、容量/丢失检查，再用未改 V6A 编译独立参考：

```sh
python3 "$JOINT/tests/resident24_mixed/check_mixed.py" "$JOINT" "$V6A" "$JOINT_BUILD" "$OUT" "$RAW64" "$RAW256" --device "$(command -v nvcc)"
```

详见混合测试说明。验收需新编译/链接观察器；`--mock` 是模型、`--compile-only` 仅检查构建。覆盖七个原始逻辑索引桶、共享 slot 调度、四配置、两抽样模式及 producer/pool 拒绝/丢包。检查完整全局和逐 soup 输出、每源 wave 守恒、fresh 身份、交叉重用、不可变输入、独立首事件。另有完整 workload 来源计数脚本 `c081bfc08df5bf342f2871ea8832d7e416c215b4`，不得拿观察器计时。

独立正确性和回归通过后，使用原全 workload/原计时，平衡比较 pristine V6A 及同二进制的四配置，记录六原用例输出、engine/wall、各单开关及共同开启相对较强单开关。禁止相乘独立加速比或把初始化挪出计时。
