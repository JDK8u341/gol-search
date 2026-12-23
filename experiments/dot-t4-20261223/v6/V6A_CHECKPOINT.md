# V6A experimental checkpoint (not a target pass)

Exact scored source [56d0150c](https://github.com/JDK8u341/gol-search/commit/56d0150cce44cc727a0abcfe21a5131dd5bbab51). Same physical T4 allocation; original historical base 43ba342. Full original cold engine timing, one warmup, five paired runs, every normalized result and seven supplementary complete streams equal. 21/21 CTests, 195 native gate tests and 296 actual first events passed.

| Case | Speedup | Target |
|---|---:|---:|
| G1 | 2.701210 | 5 |
| G2 | 4.122736 | 6 |
| G3 | 12.054302 | 10 |
| G4 | 5.468697 | 6 |
| G5 | 16.562325 | 15 |
| G6 | 10.468381 | 10 |
| Geometric mean | 7.09243059 | 8 |

Gate return code 1; **not all targets reached**. Fresh V5 same allocation geometric mean 6.52153278; prior V5 on a separate timed block 7.22156, which cannot be used as an independent causal control. V6A direct V5→candidate paired G2 1.089814, G4 1.049962; G1 median 1.292949 but paired 1.027931, not attributed to code. Additional G5 guard median 1.002166, paired 1.047427 (7/9), wall 1.002724. G3 direct paired .974366. No source from rejected candidates included. Further candidates and full verification ongoing.

See [numeric data](v6a-vs-old43-numeric.json), [source manifest](v6a-local-source.json), [reproduction](reproduce-v6a.md). No raw private fixture data is included. Original branch unchanged.