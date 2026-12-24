# 精确终态舰队（可选 GPU 实验）

[English](README.md)

对于原 Stage A 晋升，一个 warp 尝试将完整的 64² 棋盘划分为经验证的余烬及飞船模式。只有同时满足以下条件才能把计数提交至原 Stage B 桶：每个活细胞都归属匹配的、孤立的半径 2 连通分量；分量在每个相位保持半径 2 连通；每对分量在未来所有代均存在分离轴。拒绝时不提交任何内容，抽样索引始终走原路径。周期、位移和相位支撑集由完整规则 LUT 重新推导，不利用起始种子建立目录。

设周期为 p、位移 dx，相位 k 左边界为 l[k]，则 min(p*l[k]-k*dx) 约束任意时刻相对线性轨迹的左边界；相反极值约束右边界。整数交叉乘法检测要求分离轴间隙严格大于 2 且相对速度不使间隙闭合，保证半径 1 演化独立以及未来半径 2 普查分区不变。

设置 `GOLX_GPU_SOUP_FLEET=1` 启用，默认关闭；仅对由全 512 个条目验证的原有 GPU 规则类别派发。不修改计时或预热 CUDA。

独立 CPU 晋升/普查验证（不测 GPU 性能）：

```sh
c++ -O3 -std=c++20 -Iinclude tests/fleet/reference.cpp BUILD/libgolx_lib.a -o /tmp/fleet-ref
/tmp/fleet-ref 50000 gpubench_tlife_ B3/S2-i34q > /tmp/predictions
BUILD/golx soup --backend cpu --rule B3/S2-i34q -s gpubench_tlife_ -n 50000 --sample-count 50000 --threads 2 --json /tmp/all.json
python tests/fleet/check.py /tmp/predictions /tmp/all.json
```

独立标量 CPU Stage A 的 50,000 个种子中，25,727 个晋升一致，8,695 个满足证书，全部逐种子 APG/计数等于原完整 CPU 普查。另一组 10,000 种子（4,974 晋升、1,627 认证）逐索引计数亦一致。真实 Colab T4 完整普查和成对计时仍是独立验收条件。
