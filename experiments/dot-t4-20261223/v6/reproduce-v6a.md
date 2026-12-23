# Reproduce the V6A experiment on a Tesla T4

This note describes the exact experimental **Sparse48 + AdaptiveRows** configuration; it is not a statement that the throughput targets were attained. `$OLD` is a separate checkout at `43ba3424e6068da274bbb5109c30456d09a62c42`; `$REF` is `89c64b01b3d4cec53833cc234fb339935a978024`; `$CAND` is the same base with the two SHA-pinned patches from `v6a-local-source.json` applied in order (or its byte-matching source checkpoint). No post-peel-cycle or HALF12 changes in V6A. Profiles and hardware instrumentation must use a separate build; do not use them to score.

Run on the same otherwise unused Linux x86-64 T4 allocation with two host threads per process. The physical experiment used driver 580.82.07 and CUDA 13.0.88, not any warm persistent daemon/context. Keep the ordinary inherited CUDA settings the same for all binaries; do not preset CUDA_DEVICE_MAX_CONNECTIONS for only one side.

```sh
cmake -S "$OLD" -B "$OLD/build" -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
for tree in "$REF" "$CAND"; do
  cmake -S "$tree" -B "$tree/build" -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGOLX_EXPERIMENTAL_RESIDENT24=ON
done
for tree in "$OLD" "$REF" "$CAND"; do cmake --build "$tree/build" --parallel 2; done
```

Apply these options **uniformly to the comparison process** (the old version ignores options it does not implement):

```sh
export GOLX_EXPERIMENTAL_OR48=1
export GOLX_GPU_FIXED_PROBE=1
export GOLX_GPU_FIXED_WIDE=1
export GOLX_GPU_PARK_WAITS=1
export GOLX_GPU_RESIDENT24=192
export GOLX_GPU_RESIDENT24_ASSIST=1
export GOLX_GPU_RESIDENT24_PEEL=1
export GOLX_GPU_RESIDENT24_REFILL=1
export GOLX_GPU_RESIDENT24_WAKE=1
export GOLX_GPU_SOUP_FLEET=1
export GOLX_GPU_SOUP_SPARSE48=1
export GOLX_GUN_ADAPTIVE_ROWS=1
export GOLX_GUN_COMPACT_MOTION=1
export GOLX_GUN_FLIGHT=1
export GOLX_GUN_FLIGHT_MIXED=1
export GOLX_GUN_REACTION_CP_MEMO=1
export GOLX_GUN_STREAM_SPLICE=1
export GOLX_GUN_WIDE_WITNESS=1
ctest --test-dir "$CAND/build" --output-on-failure -j1
sh "$CAND/scripts/check-sparse48.sh" "$CAND/build"
python "$CAND/scripts/check-sparse48-native.py" "$CAND/build"
"$CAND/build/test_gun_adaptive_rows"
python "$REF/scripts/compare_revisions.py" --before "$OLD/build/golx" --after "$CAND/build/golx" --backend gpu --threads 2 --warmup 1 --trials 5 --require-speedups --report v6a-formal.json
```

Do not use `--quick`. Original suite launches a new CLI process for every before/after and verifies normalized output for every measured run and warm-up; its scored `elapsed` is the original engine scope, and process wall is also recorded. Passing requires all six thresholds **and** geometric mean ≥8. Report the actual return code. The supplementary seven state/reason/seed vectors are compared in place; do not transfer these underlying records. Candidate-vs-pristine attribution additionally alternates `REF` with its 16 original options and `CAND` with the two new options. Do not multiply isolated gains to estimate the formal score.
