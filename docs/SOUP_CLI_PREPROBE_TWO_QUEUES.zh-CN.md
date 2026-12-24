# 汤 CLI 双流预检查策略（可选实验）

[English](SOUP_CLI_PREPROBE_TWO_QUEUES.md)

`GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES=1` 仅在编译派发元数据证明两条非阻塞 producer 槽是唯一可能活动的流时，让独立的 Linux CUDA `golx soup` 请求两个设备连接。不强制一条连接、不启动守护进程、不借用上下文、不按规则名或基准名选择，也不写入用户环境。显式的 `CUDA_DEVICE_MAX_CONNECTIONS` 或 `CUDA_DEVICE_MAX_COPY_CONNECTIONS`（即使空值）优先。

普通 producer 可同时从一个槽复制 payload 并在另一个槽启动工作。延迟灰烬回调、设备常驻或 producer 辅助 worker 可能另有流。单个小批次和拓扑不明的方案保持普通设置。若 CPU 编译后方可认定不适用，仍可能交换两个原本未计时的准备步骤，但不改变队列设置，此路径也须回归检查。证明与实际消费者共用批大小、延迟筛选判据、常驻能力及 producer 槽数；主机 INT patch 的两种可能硬件 lowering 结果均须符合。采样、种子、结果和机器速度不参与选择。

| 事件 | 普通 | 适用的可选模式 |
| :--- | :--- | :--- |
| CPU 解析与主机规则编译 | CLI probe 后、引擎前 | CLI probe 前、引擎前 |
| CLI 可用性检查及警告 | 引擎前 | 同一调用、仍在引擎前 |
| 引擎计时开始、正常可用性检查、GPU 规则/灰烬/飞船计划、上下文、派发、回调、回退及计时结束 | 不变 | 不变 |

原先在任何引擎计时内的操作均不移出。首次调用前无额外可用性检查、预热或驱动查询，也不提前建立设备计划。命令级条件检查、进程环境设置及恢复计入**进程墙钟时间**，不计为内核工作；库嵌入不修改设置。解析或编译失败仍保持原显式 GPU 回退警告和异常顺序。进度模式、CPU、GPU-baseline 和覆盖配置保留原有顺序与策略。

不同于早期 `GOLX_SOUP_CLI_TWO_QUEUES`（将原未计时 CLI probe 另计入引擎），此处不实现该开关。观测插桩边界或仅驱动微基准不能证明加速，应比较完整新进程、两个计时口径、精确输出，且不设置外部队列变量，并保护其他拓扑。

示例：`GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES=1 golx soup --backend gpu --rule B36/S23 -n 40000 --max-gen 3000`。驱动可能忽略连接限制，不是通用设置或加速保证。

## 本地结构验证

在 CTest 之外，以下临时 GNU/Linux 见证以相同 CPU 支持库编译真实 CLI/引擎对照，注入故障及有界延迟，核对完整输出与因果调用/计时顺序。独立 checkout `486dfd722bbdbdf7015b06a5ce8368b339902d7a` 为参考，无需 GPU、不计分：

```sh
python3 scripts/check-soup-cli-preprobe.py /path/to/pristine-486 . /path/to/candidate-cpu-release-build
```

[整套 T4 实测](BENCHMARKS.zh-CN.md#qualified-t4)。
