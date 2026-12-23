# V14 on Colab T4: correctness qualified, throughput target incomplete

The scored program is the production CLI. It has **one binary and one environment for all six workloads**. The comparison is the historical `43ba342` baseline **with the same three correctness corrections**, not an unmodified historical comparison. Four individual engine targets pass. The original speed check exits **1**: G1 and G2 miss, and the engine geometric mean is **7.707677175× / 8×**.

| Case | Corrected old43, s | V14, s | Engine | End-to-end wall | Engine target | Result |
|---|---:|---:|---:|---:|---:|---|
| G1 | 4.118134 | 1.333456 | 3.088316× | 2.890777× | 5× | MISS |
| G2 | 0.754372 | 0.138960 | 5.428699× | 3.633645× | 6× | MISS |
| G3 | 8.887934 | 0.808061 | 10.999088× | 8.791636× | 10× | PASS |
| G4 | 0.9650 | 0.1559 | 6.189865× | 5.557836× | 6× | PASS |
| G5 | 23.4965 | 1.4424 | 16.289864× | 14.828675× | 15× | PASS |
| G6 | 8.0265 | 0.7118 | 11.276342× | 9.511695× | 10× | PASS |

G1 would need **0.823627 s**, another **509.829 ms** below the observed V14 median; G2 would need **0.125729 s**, another **13.231 ms**. Wall speedups are shown separately, not substituted for the engine target.

## What was compared

| Source | Non-experiment files | Canonical Git tree |
|---|---:|---|
| Old43 + three corrections | 73 | `d1fc68da4342f30e86ead408799b5f1123556bf4` |
| V6A + three corrections (independent control) | 157 | `4e282af925241e8b145a61573147b755068cb371` |
| Unified V14 | 188 | `899fa024daef7c79fed77d6e13fbd617ba9de538` |

V14 includes the tested B-stage producer prefix, direct CPU64 resident admission, G4 queue policy and G2 CLI preprobe. It does **not** include the optional later atlas or a diagnostic profiler. All references include the same ash-motion-envelope bookkeeping correction, bounded stationary P3 companion split, and independently proven stationary mixed-period decomposition. Those corrections change some census labels; earlier uncorrected or two-correction scores are not interchangeable with this record.

The [source manifest](qualified-t4-source-manifest.json) enumerates **all 188 paths, modes, Git blobs and SHA-256s**, exact historical and control reconstruction, observed Colab ELF hashes, runtime flags and receipt hashes. The material source commit only changed 48 non-experiment paths relative to `9e02ceb7`. `experiments/` is an archive, not part of the measured source identity.

## Correctness and independent controls

* On the same physical T4, old43/control/V14 passed **6 / 23 / 25 CTests**. The two optimized builds passed all **seven exact bit-stream comparisons** each. The ordinary six outputs, plus **307,000 fully indexed soups across nine original and held-out cases**, agreed across all three programs, including per-soup object multiplicities and non-timing metadata.
* All **48** projections from *authentic prior GPU* maps matched the separately implemented sparse-rule certifier. All **18** real source/width/trajectory cases passed, including the two alternate handoff widths for each intermittent example. Exact outcomes were 13 objects for original ordinal 46417, and 24 / 83 for the two held-out examples. These are correctness regressions, not benchmark-specific fast paths.
* The 335 native CPU64 + 38 B256 mixed-origin replay passed all **22 configurations**, including refused capacity, lost replies and a group containing a CPU64 continuation beside a previously committed B256 prefix. Per-origin work, earliest events, actual two phases, prior ledger and complete per-soup results were retained.
* Nine balanced pairs against **corrected V6A**, a different denominator from the table: paired engine ratios for G1–G6 were **1.182898 / 1.355375 / 1.029487 / 1.126251 / 1.016665 / 1.014480**. The full direct wall ratios are in the manifest. No per-case winner selection was used.

## Reproduce the formal six-case comparison

Use a fresh Linux CUDA environment on a Tesla T4 with two benchmark CPU threads. Run from the V14 checkpoint root. This builds separate immutable-source trees. Occupancy, host load and toolchain may change absolute timings or executable hashes between machines.

```bash
root="$PWD"
tmp=$(mktemp -d)
before="$tmp/old43"
git worktree add --detach "$before" 43ba3424e6068da274bbb5109c30456d09a62c42
for patch in \
  correctness/e031-ash-motion-envelope-draft.patch \
  v13/narrow-p3-census-correctness-DRAFT.patch \
  v14/joint-clock-census-correctness-DRAFT.patch
do
  git -C "$before" apply --check "$root/experiments/dot-t4-20261223/$patch" &&
    git -C "$before" apply "$root/experiments/dot-t4-20261223/$patch" || exit 2
done
cmake -S "$before" -B "$tmp/before-build" -DCMAKE_BUILD_TYPE=Release \
  -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake -S "$root" -B "$tmp/after-build" -DCMAKE_BUILD_TYPE=Release \
  -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGOLX_EXPERIMENTAL_RESIDENT24=ON
cmake --build "$tmp/before-build" -j2 && cmake --build "$tmp/after-build" -j2
python3 - "$tmp" <<'PYBENCH'
import json, os, pathlib, subprocess, sys
m = json.loads(pathlib.Path(
    "experiments/dot-t4-20261223/v14/qualified-t4-source-manifest.json"
).read_text())
p = pathlib.Path(sys.argv[1])
env = {k: v for k, v in os.environ.items() if not k.startswith("GOLX_")}
env.update(m["protocol"]["shared_golx_environment"])  # identical for both executables
run = subprocess.run([sys.executable, "scripts/compare_revisions.py",
    "--before", str(p / "before-build/golx"), "--after", str(p / "after-build/golx"),
    "--backend", "gpu", "--threads", "2", "--warmup", "1", "--trials", "5",
    "--require-speedups", "--report", str(p / "comparison.json")], env=env)
print("Report:", p / "comparison.json")
raise SystemExit(run.returncode)
PYBENCH
```

The unmodified harness (SHA-256 `4abd1b86bc958c5ba2555145dfa73d31405b787357403e55e63ebdc4ed4506d1`) starts a fresh CLI process each time, runs one untimed pair and five alternating measured pairs per workload (**72 processes**), verifies each normalized result and compares engine medians. The official numerical report SHA-256 is `23b4d159361120f3aba447d119377722ae9fa8c526d2863453c6214c2e3e6cfe`. Wall-clock includes process startup. No raw boards, fixture dumps or private runtime data are published here.
