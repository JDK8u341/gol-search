# 汤主机分类器的可选精确小相位查表

[English](soup-phase-atlas.md)

`GOLX_GPU_SOUP_PHASE_ATLAS=1` 为 GPU 汤搜索启用主机查表。不修改 CUDA 启动、计时器、种子生成、演化、阶段计数、分类器回退或枪引擎。

静态表是完整 B3/S2-i34q 局部规则的性质。生成器穷举面积至多十格的各矩形上触及声明边缘且半径二连通的所有不同二值掩码，对每个归一化孤立图形演化至多 160 代，拒绝空相或超过 48 宽/高的相位。回到原归一化图形证明绝对或平移周期；对符合 12×12 的各保留相位使用原编码器处理全体精确活格，不要求单一对象。无汤种子、出现频率、参考普查、采样序号或运行时任务参与生成。得到 1,942 个起点、28 个新轨道、378 个不同相位和 10 个规范编码，不读取私有/外部输入。

运行时完整 512 位规则、规范对称群及规则类型须匹配。形状索引定位 bucket，再逐行核对完整归一化掩码、尺寸，并拒绝非法坐标、重复格及多状态输入。未命中使用原编码器。静态表不读取外部文件，不使用进程级预热缓存；映射、首次使用及每 worker 惰性 ID intern 均在正常引擎调用内。

从仓库根目录重生成（按构建调整库路径）：

```sh
c++ -O2 -std=c++20 -Iinclude scripts/generate_soup_phase_atlas.cpp build/libgolx_lib.a -pthread -o /tmp/gen-soup-phase
/tmp/gen-soup-phase > src/engines/soup_phase_atlas_data.inc
cmake -S . -B build
cmake --build build --target test_soup_phase_atlas
ctest --test-dir build -R test_soup_phase_atlas --output-on-failure
```

自检重跑穷举构造、对每个精确相位的所有 D8 变换在 1,024 与 4,096 两个搜索限制下与原编码器核对，并检查每个单比特规则差异、不匹配的对称性及类型、模拟形状索引冲突与非法/未知输入。实际 [T4 对照](BENCHMARKS.zh-CN.md#qualified-t4)与单元测试严格区分。
