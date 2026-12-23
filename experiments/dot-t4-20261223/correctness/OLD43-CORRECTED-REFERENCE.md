# Draft: corrected old43 reference, separate from historical throughput

Use the **unchanged** [historical reference](https://github.com/JDK8u341/gol-search/commit/43ba3424e6068da274bbb5109c30456d09a62c42) for historical performance comparisons. For a separate *corrected-vs-corrected* experiment, apply the existing [cache-motion correctness patch](https://github.com/JDK8u341/gol-search/blob/aa1520bec6db0bbf234d86b23fa87eb32ebba329/experiments/dot-t4-20261223/correctness/e031-ash-motion-envelope-draft.patch) verbatim to old43. It applies cleanly; there is no second implementation or tuning change. Do not compare a corrected candidate with an uncorrected baseline and call it parity.

All 59 original tracked file blobs matched the pinned Git tree. Only `src/engines/soup_engine.cpp` changes among them; four ancillary documentation/test files are added. The two production sites stop fabricating per-component motion proofs from a whole-board P2 certificate. Actual detected periodicity, displacement and swept bounds are still cached.

| Check | Identifier |
|---|---|
| Correctness patch, SHA-256 | `1f088574683dbd652eb95704af0b5acda3ae3624fb25f4ae93f7f3e4ba3ad335` |
| Pristine soup engine, SHA-256 | `50ae70ce4586d347d3201fdf070b1cc18d46cb14a73e7ccb5b5c1729e95edd04` |
| Corrected soup engine, SHA-256 | `e8c27ba03ef0c8b01844f635dbd494424a3a0e2a655a464b2954fb473c5450ed` |
| Corrected soup engine, Git blob | `88c345971bb7ed43c282ca7d91bfc8b37694621d` |

## Reproduce the native regression

In a separate checkout of old43, using the patch file linked above:

```sh
git apply --check --whitespace=error-all /path/to/e031-ash-motion-envelope-draft.patch
git apply /path/to/e031-ash-motion-envelope-draft.patch
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=OFF
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
python3 scripts/check-ash-motion-native.py build-cpu --procedural
```

For the original negative control, apply only the test/document files to a second untouched checkout (`git apply --exclude=src/engines/soup_engine.cpp /path/to/patch`) and run the same commands. Both CPU releases passed the original 4/4 CTests. The additional native/literal check **failed before and passed after**. A genuine two-step contact produced 15 live cells vs. 14 in independent superposition. After priming via an actual stable board, the original native gate nevertheless accepted separation (period 2, zero bounds). The correction found the valid period 1 and bounds (0,4,0,4), refused contact, and still accepted the far control in both cache states.

## Full CPU validation, not a T4 performance result

The diagnostic regenerated public benchmark seeds, preserved ordinary native sampling decisions, and separately recorded each seed's emitted labels, including empty records, under two fixed 2-worker G1 chunk assignments. Each reconstructed global census also matched the native global census. Only final record differences are counted here; this does not certify every unobserved internal stopping event.

- G1, 100,000 seeds: original schedules yielded different records for **71162**, despite identical aggregate object totals. Corrected schedules produced byte-identical full outputs. Relative to each corresponding original schedule, only **837 and 71162** changed on A; only **837** on B. The total changed from 1,875,364 to 1,875,363; Stage A completions (30,164) and promotions (69,836) were unchanged.
- The traced native stop changed **268→300** for seed 837, and **312→524** for seed 71162 on A. Independently evolving the entire unbounded board one generation at a time reproduced both original transient censuses and corrected censuses at their respective stop generations; the corrected censuses still matched at generations 1,024 and 2,048.
- G2 (50,000) and G3 (2,000): no final per-seed or aggregate differences between original and corrected old43 on these assignments. Across the two G1 assignments plus G2/G3, every original/corrected old43 indexed census also matched its corresponding independently run e031 control. This was CPU validation; it is not a hardware oracle for historically different GPU and CPU outputs.

SHA-256 of diagnostic serialization (header, sorted aggregate counts, then all indexed sorted records including empty ones):

- G1 (both assignments): 100,000 seeds, 1,875,363 objects, `7f35da6a5a475250583c53a5e55509060ea3eb9be61f65955ab68335018e900a`.
- G2: 50,000 seeds, 206,097 objects, `7724dbdc7ee35f6bb31e2c9516936b4810a099b34521b457908585d8f354137c`.
- G3: 2,000 seeds, 155,068 objects, `e9f9681fbc61d32760ae7dd7b876e2d5d6d8ff07b363d7cf7be42253db16081a`.

No original branch was modified. No runtime speedup or threshold crossing is asserted by this draft. A labeled corrected six-case comparison still needs both sides rebuilt and run on the same T4 with the original cold timing and full output controls.
