# G4 standalone queue: experimental T4 checkpoint

**G4 passed; the full gate did not (exit code 1).** [Scored source, `486dfd72`](https://github.com/JDK8u341/gol-search/commit/486dfd722bbdbdf7015b06a5ce8368b339902d7a) is [V6A](https://github.com/JDK8u341/gol-search/commit/56d0150cce44cc727a0abcfe21a5131dd5bbab51) plus the gun CLI's opt-in single-stream initialization. No change was merged to the original branch.

| Case | Old engine (s) | New engine (s) | Engine × | Process wall × | Engine target |
|---|---:|---:|---:|---:|---:|
| G1 | 5.59616 | 1.72585 | 3.24255 | 3.052 | 5 |
| G2 | 0.78965 | 0.19480 | 4.05359 | 2.976 | 6 |
| G3 | 9.37265 | 0.83842 | 11.17893 | 8.502 | 10 |
| G4 | 1.10320 | 0.16850 | **6.54718** | **5.427** | 6 |
| G5 | 24.02320 | 1.55090 | 15.48985 | 14.199 | 15 |
| G6 | 8.11620 | 0.72180 | 11.24439 | 9.467 | 10 |

Historical reference: [`43ba3424`](https://github.com/JDK8u341/gol-search/commit/43ba3424e6068da274bbb5109c30456d09a62c42). Entries are ratios of medians, old/new, not ratios selected from the fastest runs. Engine geometric mean **7.42495737×** (target 8×); G1 and G2 remain below their individual targets.

## What changed and what the controls show

Only the standalone gun soup CLI with an actually serialized screen/checkpoint path can install `CUDA_DEVICE_MAX_CONNECTIONS=1`. The candidate did so **inside** the original engine timer; explicit-GPU cold device discovery previously performed by the CLI is now charged to that timer. The current process restores an initially absent setting; an explicit user value, including an empty one, is never overridden. This is context initialization, not faster GPU kernels. The public library never opts in. Ineligible B3 gun soup can identify the rule before its ordinary out-of-timer preflight; it does not install the setting. The separate `soup` subcommand never enters this gun path.

- **G4, nine alternating pairs each:** same binary OFF→ON engine 1.09170× (median per-pair ratio 1.11923×, 8/9 faster), wall 1.55950×. Pristine V6A→ON engine 1.13465× (paired 1.13242×, 8/9), wall 1.57145×. Wall ratios are ratios of medians.
- **G4 sensitivity:** the five historical timed pairs give a median paired engine ratio of 6.2339× (wall 5.4906×). Leaving any one matched pair out gives 5.6533–6.7940× by the ratio-of-medians method. The full declared suite cleared 6×; not every subset did.
- **Other paths:** Against immutable V6A (engine ratio of medians / median paired ratio / wall ratio of medians), G5 was 0.98809 / 0.99921 / 0.99445 and G6 0.98376 / 0.99620 / 0.98713 (4/9 engine wins each). G3's independent nine pairs gave 0.99294 / 1.00981 / 0.93945 (5/9), after a five-pair 0.94646 / 0.98210 / 0.90299. These do not establish a speedup in ineligible cases; in particular, the G3 wall-time ratio was below 1. G1 direct nine pairs gave 0.97030 / 0.96423 / 0.97210 (3/9); G2 direct five gave 0.96542 / 0.96194 / 0.98184 (1/5).
- The unchanged historical G1 baseline itself moved from 3.62721 s in a separate five-run block on the same T4 to 5.5962 s here. A gun-only setting cannot explain a causal G1 soup improvement. Do not multiply ratios between blocks.

## Protocol and verification

Colab Tesla T4, two host vCPUs, CUDA 13.0.88. Release CMake builds used `-DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`; the candidate additionally used `-DGOLX_EXPERIMENTAL_RESIDENT24=ON`; build parallelism 2. Both binaries received exactly this project profile (no explicit zero-valued flags):

```sh
export GOLX_EXPERIMENTAL_OR48=1 GOLX_GPU_FIXED_PROBE=1 GOLX_GPU_FIXED_WIDE=1 GOLX_GPU_PARK_WAITS=1
export GOLX_GPU_RESIDENT24=192 GOLX_GPU_RESIDENT24_ASSIST=1 GOLX_GPU_RESIDENT24_PEEL=1 GOLX_GPU_RESIDENT24_REFILL=1 GOLX_GPU_RESIDENT24_WAKE=1
export GOLX_GPU_SOUP_FLEET=1 GOLX_GPU_SOUP_SPARSE48=1 GOLX_GUN_ADAPTIVE_ROWS=1 GOLX_GUN_CLI_SINGLE_QUEUE=1
export GOLX_GUN_COMPACT_MOTION=1 GOLX_GUN_FLIGHT=1 GOLX_GUN_FLIGHT_MIXED=1 GOLX_GUN_REACTION_CP_MEMO=1 GOLX_GUN_STREAM_SPLICE=1 GOLX_GUN_WIDE_WITNESS=1
python scripts/compare_revisions.py --before "$OLD/build/golx" --after "$CAND/build/golx" \
  --backend gpu --threads 2 --warmup 1 --trials 5 --require-speedups --report results.json
```

The external variables `CUDA_DEVICE_MAX_CONNECTIONS`, `CUDA_FORCE_PRELOAD_LIBRARIES`, `CUDA_MODULE_LOADING` and `CUDA_MODULE_DATA_LOADING` were all absent. No `--quick`: each case used one unscored old/new warm-up, then five pairs (AB, BA, AB, BA, AB); every entry was a fresh subprocess, 60 measured runs total. Process wall includes launch, driver work and teardown. The [original versioned inputs and seeds](https://github.com/JDK8u341/gol-search/blob/486dfd722bbdbdf7015b06a5ce8368b339902d7a/scripts/run_benchmarks.py) were unchanged. G4 specifically used `gun --rule B3/S2-i34q --mode soup --sym D2_+1 --screen-gen 512 --max-gen 2048 --max-solutions 0 -n 32768 -s m5_int_gun_ --backend gpu --threads 2 --json <tmp>`.

All warm-ups and measured cases reported GPU/two threads and matched the original initial warm-up's normalized output. Soup normalization removes elapsed time/rate only; gun searches require identical complete records and tested/screened counts, finished exhaustively. The scored binary passed 22/22 CTests. The separate complete gun reason/ordered-seed vectors matched 7/7 with normal settings and 7/7 with a common one-queue setting for **correctness only**. No external preset was imposed in the scored trials.

| Identifier | SHA-256 |
|---|---|
| 16-file canonical source manifest, locally reconstructed and matched to the T4 | `4acc238aba9ce06c7109d9800d66a31bb4b3dfdf8b65b25cd9c04a96c651113b` |
| Actual measured release executable | `88717c9b8c1bc0bad5200071fe348bc44128e7dc47483be39b1ee479d1afd0fc` |
| Original timing/verification report retained in the same Colab notebook | `6102a543c2828bd490dc3eba1fd50d3918419cd7b3af4b3386086155587669fa` |

Aggregate report only; no raw inputs, captured vectors or private trial archive are published here.
