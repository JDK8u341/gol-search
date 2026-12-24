# B256 producer continuation: correctness gates (not benchmarks)

`GOLX_GPU_PRODUCER_PREFIX=1` opts the original sparse native B3/S23 resident owner into consuming B256 promotions from a sibling CUDA stream. It does not change the original input, timer or stopping rules. A work cap permits fairness; the immediate ordinary CPU/pooled path recovers from a missing, over-capacity, failed or invalid reply. The direct path is never implied just by compiling this source.

## Physical Colab T4 gate

Regenerate the 38 real B256 handoffs from the unchanged G1 invocation *inside the test runtime* using the previously qualified `resident24_batch` capture. Do not transfer the fixture or treat a CPU run as a device run. From a fresh corrected V5 CMake Release build with Linux CUDA SM75, invoke:

```sh
python3 candidate/tests/resident24_forward/check.py candidate matching-build scratch/forward scratch/handoff.gz nvcc
```

The first executable compares each actual completed device packet with independent native AVX four-generation evaluation. Comparison includes exact first event, original pre/post ownership, generation, even/odd and stale ghosts, ordered active list and reciprocal links, original untouched ring slots and appended two-phase tracks. It tests caps 1/2/256/1024 plus both glider allowance modes, native-only peel handoff, 64 shifted two-phase fixtures and initial/after-wave tail conditions. On the 38 original handoffs the expected 1024-round result is 8,864 four-generation waves, 38 genuine first events, 15 crossing 256, and 112 newly appended tracks. Actual counts are printed and real per-row correctness is checked. The source is immutable (headers, both planes, original ships).

The second executable uses the production host adapter and actual CUDA pool with two CPU workers and samples on/off. For each setting it replays: no companion, normal, drop after acquiring a physical reply, and physically bounded output causing both genuine successful acceptance and refusal. All original census and sample bytes must match the no-companion control. The independent input `none` disables resident compute entirely. Hardcoded expected counts appear only in test code. `--compile-only` checks linking, not hardware; `--cpu` computes the original AVX expectations only.

An optional local transport cross-check prepares these same wire packets with the native AVX oracle and then runs the actual production host consumer, both sample modes and faults. It is not GPU evidence:

```sh
python3 candidate/tests/resident24_forward/check_cpu_transport.py candidate cpu-build/libgolx_lib.a scratch/cpu-transport scratch/handoff.gz
```

Only after physical correctness qualifies: remove `GOLX_RESIDENT_STATS` and QA variables and compare full cold end-to-end engine and wall on an uninstrumented release against same-binary off and immutable V5; preserve alternate seeds and complete outputs. In a separate unscored run, enable `GOLX_RESIDENT_STATS=1` to establish positive *host* acceptance and use device tracing to measure actual producer, ordinary wire and B128/B256/B512 overlap/contention; isolated prefix duration is not a speedup.
