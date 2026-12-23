# CPU64 / B256 producer coexistence: acceptance only

This is a joint experiment against the unchanged corrected V6A source at `56d0150cce44cc727a0abcfe21a5131dd5bbab51`. It contains no change to the scoring command, clock, generation limit, work sizes, search seeds, or the existing SPARSE48 and ADAPT selections. It is not evidence that a throughput target has been reached.

- `GOLX_GPU_R24_CPU64=1`: queue the original CPU64 handoff, loading its original generation, both 64² cell planes and its empty initial track ledger. No producer packet is consulted for this origin.
- `GOLX_GPU_PRODUCER_PREFIX=1`: the existing producer companion may offer a prefix for a genuine CPU256 header. Its two 256² phases and previous tracks are loaded first. The matching validated prefix is then consumed exactly once; the original native owner runs its due pre/post action. An absent, refused or lost producer packet leaves the native source intact.
- Both off, either alone, and both on are valid. Both opt-ins still require the native B3/S23 resident backend. Both origins use the same existing slot allocator, fresh-slot rule, order, refill/drain policy, native assistance and authoritative rollback. A failed later resident call must not roll back an already accepted producer prefix.

The standalone producer patch lives at `c8d296d8667ec586a7a1a463f12bb4a8ee91893a` and the standalone CPU64 patch at `c0b9bf14443510166edce5cd3fad44635263f142`. Each is relative to the same corrected V6A source. To verify the exact 20-path production/standalone-test union offline:

```sh
python3 tests/resident24_joint/verify_projection.py "$V6A" "$PRODUCER_TREE" "$CPU64_TREE" "$JOINT"
```

The merged host's only intersection is the source-specific initialization in a single resident-job callback. The verifier reconstructs both complete standalone host translation units byte for byte, as well as checking every nonshared source path. Joint-only tests are separate from release code.

## On the dedicated machine, before timing

Build the complete uninstrumented Release CMake targets (CUDA enabled, SM75, experimental resident backend) and run the original tests. Keep all input captures within the current runtime. Generate the original 335 CPU64/38 CPU256 handoffs using the existing unmodified full G1 capture procedures in the two standalone suites. The authentic source digests and sizes are QA checks only, never production dispatch keys. Run the standalone native first-event, both-phase, track, capacity and lost-reply checks described in `tests/resident24_cpu64/README.md` and `tests/resident24_forward/README.md`.

Then run the added mixed-source oracle with the matching joint build; a pristine V6A source tree is required to build the independent native comparator:

```sh
python3 "$JOINT/tests/resident24_mixed/check_mixed.py" "$JOINT" "$V6A" "$JOINT_BUILD" "$OUT" "$RAW64" "$RAW256" --device "$(command -v nvcc)"
```

For the full shared-view matrix and its per-soup reference, see `tests/resident24_mixed/README.md`. Always build and link a fresh observer for acceptance. The separate portable model takes `--mock`, and `--compile-only` is only a build check. The mixed oracle uses the original seven index bins plus different valid shared-slot schedules, four feature-flag combinations, two sample modes, and producer/pool refusal and reply loss. Check complete aggregate and per-soup output, exact wave conservation for each source, fresh-slot identity, dual-source reuse, immutable input and the first-event standalone oracles. Do not take performance numbers from any observer. For actual activation on the full original mixed workload, use the separate source-only origin accounting script at `c081bfc08df5bf342f2871ea8832d7e416c215b4` as an unscored run, and compare it to pristine V6A.

Only if independent correctness and regression guards permit scoring: use untouched full end-to-end workloads and timer, compare pristine V6A plus the four flag configurations of the same clean joint binary in balanced order, record both engine and process wall, all six original cases and output streams. Report each single-feature comparison and both-on versus the better single; do not multiply separate speedups or move initialization outside the timer.
