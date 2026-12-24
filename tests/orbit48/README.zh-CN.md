# 实验性精确中心轨道八代稀疏 CPU 锥

[English](README.md)

使用 `GOLX_EXPERIMENTAL_OR48=1` 启用，默认行为不变。仅 AVX512F/BW/DQ/VL 主机及全 512 情形验证为 Life 加中心细胞 2i、4q 翻转的规则计划可使用；无需 VPOPCNTDQ。前级、tile 成员和顺序、奇偶两个平面、变化方向掩码、种群历史及控制检查日程不变。

第一代需要一行 halo，从输入八行压缩至第八代零行。由初始联合非空行带的 k 步传播上界还能进一步缩小锥。奇偶相位分别对照原生参考：相对于该参考的变化 OR 等于同奇偶性连续状态变化的 OR。对完整规则 LUT（出生和存活）独立检查 2i/4q 修正。原生 C++ 测试可逐输出行、掩码校验两个旧相位模式。

* `python tests/orbit48/check.py BUILD /tmp/or48-cones`：512 个邻域、280 个合成 tile 批次（1…8）以及两条原 CPU diff 路径；时间仅为锥本身。
* `python tests/orbit48/handoff.py TREE BUILD OUT SAMPLE.gz`：独立 T4 生成的 G2 64/128/256/512 原阶段视图，逐 soup 和全局普查；原版/启用交替，1/2 工作者，VPOPCNT 可开关。SAMPLE 是外部自愿验证数据，并非内置材料；不测 CUDA 时间。
* 完整测试须在 Colab 新进程使用原参数及正常启动时间对比标准版和开启版；完整结果未支持采用时保持禁用。
