# T4 optimization checkpoint — V5 (23 December 2026)

**Experimental: not a passing release.** The original branch is unchanged.
The exact measured implementation is commit [89c64b01](https://github.com/JDK8u341/gol-search/commit/89c64b01b3d4cec53833cc234fb339935a978024). The source manifest verifies all 39 changed source/test paths against the actual Colab build. Historical comparator: `43ba3424e6068da274bbb5109c30456d09a62c42`.

## Original benchmark

Tesla T4 (15,360 MiB), CUDA 13.0, driver 580.82.07, two vCPUs/two workers. Unmodified full G1–G6 workloads, fresh processes, one warm-up pair and five alternating scored pairs per case, inherited/default CUDA loading configuration on both sides. This is a ratio of medians, not a collection of best runs.

| Case | Historical median (s) | V5 median (s) | Engine speedup | Goal | Gate |
|---|---:|---:|---:|---:|---|
| G1 | 5.413851 | 1.684145 | 3.2146× | 5× | miss |
| G2 | 0.792755 | 0.203835 | 3.8892× | 6× | miss |
| G3 | 9.424552 | 0.824212 | 11.4346× | 10× | pass |
| G4 | 1.0574 | 0.2071 | 5.1057× | 6× | miss |
| G5 | 24.2343 | 1.5399 | 15.7376× | 15× | pass |
| G6 | 8.4605 | 0.6852 | 12.3475× | 10× | pass |

Engine geometric mean **7.221555933×** (goal 8×); external wall geometric mean 5.886480927×. The original `--require-speedups` gate returned exit code **1**.

All normalized benchmark outputs were equal; seven complete functional reason/seed vectors were byte-identical, all 20 CTests passed on the T4, and a separate seed with 1,000 indexed samples per G1/G2/G3 matched. The legacy public fixed-core probe tri-state contract remains unchanged, including its boundary fallback status. The private absence proof passed 181 actual GPU differential inputs, including a real possible emitter that must not be rejected.

## Reproduction and audit

- [Formal 60-run timing-only report, flags, gate, correctness and binary hashes](fixed-wide-vs-old43-formal.json).
- [Actual source SHA256 manifest](joint-v5p2-fixed-source.json).
- [Direct same-allocation V3-to-V5 and extended G4 controls](fixed-wide-long-guards-and-pristine-v3.json).
- [WIDE qualification and direct paired reports](fixed-wide-qualification-and-direct.json).
- [G2 empirical feasibility and transactional classification report (patch)](v5-g2-final-report.patch).
- [Separate optional CUDA launch configuration controls](cuda-external-runtime-controls.json), not an official source score.

Build on SM75 with Release, CUDA enabled and the experimental resident24 option enabled for V5 (`-DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGOLX_EXPERIMENTAL_RESIDENT24=ON`). Use the exact 16 GOLX opt-in flags in the formal JSON for the V5 invocation. Do not enable rejected experiments. Run the original compare script on the two release executables: `python scripts/compare_revisions.py --before <historical-executable> --after <candidate-executable> --backend gpu --threads 2 --warmup 1 --trials 5 --require-speedups --report <file>`. Do not move device initialization outside the original timing boundary or prewarm the timed processes.

The direct V3→V5 comparison gave engine ratios G1–G6 **1.39455, 1.05121, 1.03030, 0.97677, 1.11622, 1.03560**. This measures the change on the same allocation more directly than comparing historical score blocks with drifting baseline medians. G4's initial cross-source 5-pair guard was below 0.95, but the 9-pair repeat was 0.98391 (no consistent >5% regression observed; no G4 gain claimed). Preserve both runs.

## Remaining obstacles

- G1: on this V5 draw the historical 5× budget is 1.082770 s, compared with 1.684145 s. Resident sparse continuation and dense B256 evolution remain substantial costs. Measured positive work reduction does not guarantee throughput: exact dense RECT and narrow B256 paths failed throughput admission. In the latter's actual unscored per-kernel attribution, seven corresponding B256 launches totaled 380.389 ms before, 438.614 ms after (six of seven slower). The existing reference result is preferred.
- G2: default cold historical 6× budget 0.132126 s vs 0.203835 s. Separate matched deployment experiments show context startup and real compute costs, not a mathematical impossibility. The broader preflight/terminal-only variants did not deliver the necessary improvement. On-card fixed CENTER64, despite exact outputs, failed throughput. The transactional terminal prototype matched 5,308 indexed cases; 14 need whole-board rollback (partial component commits change semantics). Further work would need a more comprehensive, exact resident continuation/state handoff architecture, not merely new terminal encoding.
- G4: target budget 0.176233 s vs 0.2071 s. Independently tuned CUDA launch settings can improve short invocations but penalize longer workloads; do not combine mismatched environments into source results. Reflection and other weak candidates were not promoted.
- G5/G6: retain validated mixed motion and separate internal wide absence proof. The C256 awake-group variant was literal-state exact but slower for G5, so it is disabled. No benchmark-specific branch or shortened workload was used.

These are empirical limits of the experiments, not a proof that the targets are impossible. The best fully scored implementation is kept even though the requested overall gate remains unmet. No edits to the original branch.
