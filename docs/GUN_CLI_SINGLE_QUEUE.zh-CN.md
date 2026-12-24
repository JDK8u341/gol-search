# 枪 CLI 的单流 CUDA 初始化策略（Linux，可选实验）

[English](GUN_CLI_SINGLE_QUEUE.md)

`GOLX_GUN_CLI_SINGLE_QUEUE=1` 仅作用于独立、CUDA 启用的枪随机汤命令，且编译规则必须使用串行 GPU 筛选与检查点、随后进行 CPU 验证。不适用反应模式、B3S23Fast（重叠设备批次及可能的 GPU 验证流）、CPU、进度流、限时搜索或显式设置的 `CUDA_DEVICE_MAX_CONNECTIONS`（包括空值）。公共库调用不选择该策略。

[NVIDIA CUDA 环境变量参考](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#env-vars) 将该变量描述为主机至设备计算/复制工作队列数。符合条件的单流命令仅在本进程请求一个队列，并在原引擎计时器结束前或异常退出时恢复原来的未设置状态；其他 CUDA 设置与用户覆盖均不变。

原 CLI 预检查只提供显式 GPU 不可用时的回退警告；现在同样警告来自原有的引擎可用性检查，**首次驱动初始化及其墙钟时间新增纳入不变的引擎计时范围**。上下文、每次分配、设备工作、主机验证、策略清理均留在计时中；不是预热或持久 CUDA 服务，每次试验均为新进程。

物理验证必须核对原计数、结果记录、七组完整筛选/种子向量及原测试；以同一二进制关闭开关及原参考对照进行交替完整 G4 测试，并保护 G5/G6。引擎耗时与进程墙钟都需比较。单凭源码或 CPU 测试不构成速度结论。见 [整套 T4 实测](BENCHMARKS.zh-CN.md#qualified-t4)。
