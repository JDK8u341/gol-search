# B256 producer continuation：正确性关卡（非基准）

[English](README.md)

`GOLX_GPU_PRODUCER_PREFIX=1` 使原 B3/S23 稀疏原生 resident owner 可消费 sibling CUDA stream 的 B256 晋升结果。原输入、计时、停止规则不变；有限工作上限保证公平。丢失、容量不足、失败或无效回复由普通 CPU/池路径恢复。仅编译并不会启用此路径。

## 真实 Colab T4 关卡

在本次运行环境内，使用正式 G1 原命令和既有 resident24_batch 捕获流程重建 38 个真实 B256 handoff。不可传送 fixture 或用 CPU 测试冒充设备测试。由 fresh corrected V5 Linux CUDA SM75 CMake Release 构建执行：

```sh
python3 candidate/tests/resident24_forward/check.py candidate matching-build scratch/forward scratch/handoff.gz nvcc
```

第一个程序对比每次实际完成的设备包与独立原生 AVX 四代演化。检查准确首事件、pre/post 所有权、代数、奇偶及旧 ghost、主动队列和双向邻接、原未改 ring slot 与追加两相轨迹；覆盖 cap 1/2/256/1024，两种 glider 允许模式，原生独占 peel handoff，64 个平移两相 fixture 和初始/波后 tail。38 个真实 handoff 的 1024 轮预期为 8,864 个四代 wave、38 次真实首事件、15 个越过 256、112 条新轨迹；实际逐行校验，并保证源头、两相和原 ships 不变。

第二程序使用生产 host adapter、真实 CUDA pool、两个 CPU worker，抽样开关分别回放：无 companion、正常、收到实际结果后丢弃、物理输出容量限制导致实际接受及拒绝。所有原普查及样本字节须等于无 companion。独立 `none` 关闭 resident；`--compile-only` 仅证明链接，`--cpu` 仅计算本地 AVX 预期。可选本地传输校验不是 GPU 证据：

```sh
python3 candidate/tests/resident24_forward/check_cpu_transport.py candidate cpu-build/libgolx_lib.a scratch/cpu-transport scratch/handoff.gz
```

真实正确性通过后，移除 GOLX_RESIDENT_STATS 和 QA 变量，普通冷进程全端到端 engine/wall 对比同二进制 off 和不可变 V5，保证备用种子、完整输出。另以 `GOLX_RESIDENT_STATS=1` 的非计时运行验证 host 实际接受及 producer、wire、B128/B256/B512 重叠/争用。孤立 prefix 时长并非加速比。
