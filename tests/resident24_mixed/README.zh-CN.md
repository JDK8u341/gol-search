# CPU64 + B256 混合来源回放（不计分）

[English](README.md)

resident transport 接收两个经认证来源。CPU64 起点是原 unpeeled Stage A 64×64 奇偶两相、原生代数；B256 起点是两 256² 相位及自己的轨迹账，且只有它允许消费 producer checkpoint。单独测试不能发现旧 slot、来源错配的头或已获取随后丢包的 wave 重复计账。

同一次运行环境内按独立 resident24_cpu64（G1 335 条）和 resident24_forward（真实 B256 抽样晋升 38 条）重建原十万输入的真实子集。不可转移输入，不是新吞吐 workload，无诊断时间可作为优化结果。

```sh
python3 tests/resident24_mixed/check_mixed.py COMBINED_ROOT IMMUTABLE_V6A COMBINED_ROOT/build QADIR CPU64.bin CPU256.bin --device nvcc
```

`--mock` 用匹配 CPU Release 模拟事务，`--compile-only` 只证明链接，验收从新可写 QADIR 开始。测试独立编译未改 V6A worker 和匹配 loader ABI；联合 worker 附加仅测试的观察器，计数和故障注入均不参与生产/计时。

普通抽样和全 soup 抽样必须逐字符等于完整原生参考，包含物体数量、样本身份、运行摘要。七个原始逻辑索引桶的四个独立开关组合，还覆盖两个 worker、跨源 slot 回收、碎片化/逆序、producer 和普通 resident 的拒绝或收到结果后丢弃。必须有一个真实丢弃的 resident 组同时包含 CPU64 任务和另一个已接受 producer checkpoint 的 B256 任务。四代步进计数由未改原生 worker 的真实 AVX 更新只读观察，各来源及全 373 个 soup 均单独守恒。真实 producer 读验证原行地址、代数、视图本地索引、轨迹计数，CPU64 绝不能计为 producer。跨 callback 逐字节检查两 host 平面、视图头和轨迹；设备模式还在 VM 内独立验证不可变输入，并以仅测试的故障包装器检查真实池。

缺失正向证据即失败，即便最终输出碰巧一致。两独立首事件/last-odd/queue/ledger 套件和 corrected V6A 完整发布基准仍是必需护栏。性能测量与这些诊断分开。
