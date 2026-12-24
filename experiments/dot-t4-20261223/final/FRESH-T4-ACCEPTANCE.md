# Final fresh Colab T4 acceptance / 最终版本新卡验收

**Correctness PASS; throughput gate exit 1 (not all performance targets achieved).** On a single freshly allocated Tesla T4, the immutable V15 production source plus the separate opt-in launcher reached **7.822769036051749× engine geometric mean** (target 8×) and **6.527622295382379× whole-process wall geometric mean**. G3–G6 meet their engine thresholds. G1 and G2 do not. This is the best measured complete-suite geometric mean, not a combination of individual maxima.

**正确性检查通过；速度门槛返回 1，未全部达标。** 新分配的一张 T4 上，V15 单一生产源码和独立启动脚本的完整六项实测几何平均 **7.822769× / 8×**，G3–G6 达标，G1/G2 未达标。墙钟几何平均 6.527622×。不拼接不同版本或最快单次结果。

## Measured result / 实测结果

One warmup pair and five fresh alternating measured pairs for **every** original workload (60 measured subprocesses, 12 unscored warmup subprocesses, two threads), exact normalized output in every observation. Ratio is the ratio of before/after medians; median of paired ratios is diagnostic only. Both sides carry the same three correctness fixes; this is not the unmodified historical baseline.

| Case | Before engine s | After engine s | Engine ratio | Before wall s | After wall s | Wall ratio | Target | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| G1 | 3.861446 | 1.300344 | 2.969557× | 4.138039 | 1.463183 | 2.828108× | 5× | MISS / 未达标 |
| G2 | 0.754039 | 0.129345 | 5.829673× | 0.995742 | 0.256795 | 3.877575× | 6× | MISS / 未达标 |
| G3 | 8.904627 | 0.788191 | 11.297550× | 9.171168 | 1.056246 | 8.682797× | 10× | PASS / 达标 |
| G4 | 1.017400 | 0.164700 | 6.177292× | 1.159716 | 0.206578 | 5.613953× | 6× | PASS / 达标 |
| G5 | 23.321600 | 1.497600 | 15.572650× | 23.528708 | 1.655453 | 14.212856× | 15× | PASS / 达标 |
| G6 | 8.467000 | 0.695100 | 12.180981× | 8.695027 | 0.853900 | 10.182728× | 10× | PASS / 达标 |

G2 needs another approximately 3.672 ms relative to this particular baseline. Its median paired engine ratio was 6.049735×, **not** the scoring definition, so it remains a miss. The independently qualified [previous V15 attempt](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v15/QUALIFIED-T4.md) recorded a separate G2 pass of 6.423033× and complete-suite 7.555618×. [V14](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v14/QUALIFIED-T4.md) recorded 7.707677×. Timing varies between sessions and even within one allocation. No additional trials were run to obtain favorable ratios.

本次 G2 仅差约 3.672 ms，也不能用成对比值中位数代替原始门槛。前次 V15 的 G2 达到过 6.423033×，但为另一独立试验；不混用分母、时间或测试样本。

## Correctness and hardware / 正确性与硬件

- Fresh physical Colab Tesla T4, 15360 MiB, driver 580.82.07, CUDA 13.0.88, GNU C++ 13.3.0, two host vCPUs, SM75 Release. Reference build uses the same three repairs; candidate enables resident24 in the build. No user PC used.
- Corrected old43 **6/6 CTests** and candidate **26/26 CTests** passed on the real device using the launcher.
- All seven complete original GPU reason/ordered seed stream hashes and all seven explicit one-time CUDA user-override correctness controls matched the historical reference vectors; the override is not used for scoring.
- All **15** original/default/held-out cohorts matched the corrected reference, including **310,000 fully indexed** soups and 300 default sample slots. Known rare outcomes 13, 24 and 83 objects again matched expected census/map checks. Previous source-identical V15 qualification contains the independent real deterministic device-boundary/native path tests; this fresh result does **not** assert that every rare natural width route was newly observed.
- Six actual ordinary formal cases completed and their normalized outputs matched. The threshold checker returned **1**, not a correctness failure.
- The one dedicated GPU runtime was disconnected/deleted after the result; reconnect was offered and the target was absent from active sessions. The complete timing-only receipt was visibly saved; no further allocations, raw boards, per-seed arrays, or other runtime data were published.

新卡实际通过 6/6 基线 + 26/26 候选 CTest、7+7 完整 GPU 向量、15 个原始及独立前缀队列，31 万全索引和 300 普通抽样记录完全一致。之前的 V15 源码相同并有真实设备边界与稀有原生路径验证；本轮仅声明新卡完整结果等价，不声称随机重现了所有宽度路径。已经核实释放专用 T4。

## Immutable sources and protocol / 源码与复现

| Identifier / 标识 | Value |
|---|---|
| Historical old43 commit | `43ba3424e6068da274bbb5109c30456d09a62c42` |
| Corrected old43 canonical tree (73 paths) | `d1fc68da4342f30e86ead408799b5f1123556bf4` |
| Fresh reference actual ELF SHA-256 | `ed7237f14d478c0fa760531b84727ab2dd0164e4d04769f5c1386a7d430a4bf3` |
| Exact candidate canonical tree (194 paths) | `584741bb35981d1de7b1fb9bc691072d327f5d16` |
| Fresh candidate actual ELF SHA-256 | `39e304ffc4358692ef4df0a650d7350531dff64cb0598196647e68726a07ab75` |
| Opt-in launcher SHA-256 | `788dbf800aafebfa36a432d234fbba7a6fc0069c067fef01bae76272835c081e` |
| Unchanged benchmark SHA-256 | `4abd1b86bc958c5ba2555145dfa73d31405b787357403e55e63ebdc4ed4506d1` |

Sources are reconstructed exactly by the [verified V15 archive recipe](https://github.com/JDK8u341/gol-search/blob/382ac4818af0ecc262bf9e30182244be208c02d1/experiments/dot-t4-20261223/v15/QUALIFIED-T4.md). The separate [standalone launcher at immutable pin](https://github.com/JDK8u341/gol-search/blob/a70a1ae4d0fcca49ce20df8f07e89b916c2aa14d/experiments/dot-t4-20261223/final/run_qualified_t4.sh) installs the 23 exact previously measured project flag values **only when unset**, preserving explicit user settings. Use it for the whole comparison so both fresh child processes receive identical project settings. No external CUDA queue/copy/lazy-loading override is imposed during scoring.

```sh
scripts/run_qualified_t4.sh python3 scripts/compare_revisions.py \
  --before /path/to/corrected-old43-build/golx \
  --after /path/to/final-build/golx \
  --backend gpu --threads 2 --warmup 1 --trials 5 --require-speedups \
  --report comparison.json
```

Compile both releases independently with CUDA enabled, CMake Release and `-DCMAKE_CUDA_ARCHITECTURES=75`; add `-DGOLX_EXPERIMENTAL_RESIDENT24=ON` to the candidate. The exact shared 23 flags, source hashes, numerical precision, and paired diagnostics are in the [sanitized numerical receipt](https://github.com/JDK8u341/gol-search/blob/59d963e9111c8002e37dd699131b3b2d36cd59f7/experiments/dot-t4-20261223/final/fresh-t4-numeric.json).

### Fresh durable receipt digests / 原始记录校验摘要

| Evidence | SHA-256 |
|---|---|
| Official benchmark numerical report | `72291df90e06953b7d224e3528173237733b07908700c078769ea3292786b82d` |
| Complete saved timing-only receipt | `b0c9782f38f19fd666f01f24659fdad5ced7c84849323496198f4f68b3da98aa` |
| Fresh device QA numerical receipt | `84a7f740bf83be8352b9a2508c719cdfb06eb7313bc2507b962dd4760b94b850` |

Only sanitized aggregate numerical evidence is versioned here. The complete timing-only receipt was preserved in the saved notebook before release; no private notebook URL, raw per-source records, arrays, or VM-specific files are included. This report is added to the temporary experiment branch only; it does not itself modify main or alter any production source.
