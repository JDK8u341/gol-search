# CPU64 原生 resident 准入（实验性，显式启用）

[English](README.md)

不跳过前段失败演化、不复制 B256 时钟、不虚构相位。取得原 `GPU_SOUP_PROMOTE_CPU_64` 紧凑记录，把完整当前/前一 64² 平面和原头信息代数传给原生 `load_64x64`，进入既有有序 resident 池。64/256 来源共享释放、补充及 slot 所有权；不支持的配置、小尾批、容量和丢失事务均走普通原生路径。`GOLX_GPU_R24_CPU64=1` 只有标准 B3/S23 resident V5 调度启用时才有效，默认关闭。计时构建无 CUDA kernel 变更。

## 设备验证

分别构建不可变 corrected V6A `56d0150cce44cc727a0abcfe21a5131dd5bbab51` 和仅应用 CPU64 补丁的版本：CMake Release、CUDA ON、架构 75、experimental resident ON。保持 V6A 设置（包括 SPARSE48/ADAPT），不得加入 producer 代码/开关。在同一 T4 VM：

```sh
python "$CAND/tests/resident24_cpu64/check_cpu64.py" "$CAND" "$V6A" "$V6A/build" "$OUT" --device "$(command -v nvcc)" --capture --expected-sha 6a523bbcedc77f8c0189e4025c735beb77eafa95615c3993bd606f76c6a068aa
```

捕获工具仅替换私有验证构建的参考 host worker，执行原十万个 G1 soup，与未改 V6A 比较全部标准化结果。在本次运行环境内保存实际原始 CPU64 头及两相，不跨环境转移原棋盘。335 个真实输入是 QA 条件而非针对种子的生产调度。摘要为排序后的小端 (soup_idx, stageA_generation, current64[64], preceding64[64]) 记录（不含头）。

首动作验证使用真实 AVX guard 顺序和首个真实动作完整状态；设备只读观察器在未改 device post/peel 前复制两相、主动队列顺序、邻接/标志、本地时钟及历史。分前一实际 wave 和最终 wave，要求无更早的 device 事件、物理动作前相等、正常原生后续动作及两相轨迹全部相等。真实 limit/check/ray/peel/force/history 不变。完整池回放检查每个 soup 普查、碎片化/协助、真实容量、第一协助调用丢包及接受两次后丢包、混合 worker 和 slot 重用。必须有设备正向工作证据；非性能结论。模拟可用本地同格式的 `--input`。

仅通过上述验证后方可计时：清洁无仪器 Release，正常 CPU/CUDA 测试及原始精确输出，九轮平衡 OFF/ON 和 pristine V6A G1/G3 成对比较、原六项护栏，保留原计时和进程 wall 时间。不以诊断性能采用代码。

独立完整 workload 混合池计数诊断见实验提交 `c081bfc08df5bf342f2871ea8832d7e416c215b4` 的 `experiments/dot-t4-20261223/v7/check-cpu64-fullwork.py`（SHA256 `2c564976f43e90f5e06caf8ee226e96db7a4db3cf7eb2bffd3c209de762d985e`）。参数为候选、未改 corrected 参考、参考 build 和空输出目录。335 个任务/235,670 wave 仅为 QA 预期。
