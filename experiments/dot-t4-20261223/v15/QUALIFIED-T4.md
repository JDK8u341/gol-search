# V15 (optional phase atlas): G2 engine target achieved, full target incomplete

This is the one fully qualified **V15 candidate** on the original Colab Tesla T4, not a per-case selection of V14 and V15. Historical comparisons use **old43 with the same three correctness corrections as V15**. The original source branch is unchanged. [V14](../v14/QUALIFIED-T4.md) remains the best complete-suite record (7.707677175×); branch-root production code remains V14. This source-only archive reproduces the separate V15 trial.

| Case | corrected old43 engine, s | V15 engine, s | engine ratios | wall ratios | target | result |
|---|---:|---:|---:|---:|---:|---|
| G1 | 3.512357 | 1.520601 | 2.309848× | 2.182320× | 5× | MISS |
| G2 | 0.794587 | 0.123709 | 6.423033× | 4.010965× | 6× | PASS |
| G3 | 8.188729 | 0.799867 | 10.237613× | 8.381968× | 10× | PASS |
| G4 | 0.991700 | 0.167700 | 5.913536× | 5.361530× | 6× | MISS |
| G5 | 22.331600 | 1.437800 | 15.531785× | 14.141131× | 15× | PASS |
| G6 | 8.661800 | 0.649500 | 13.336105× | 11.008881× | 10× | PASS |

**G2 achieved 6.423033× / 6×** (0.794587 → 0.123709 engine seconds). The whole-CLI wall result was 0.988536 → 0.246458 seconds, 4.010965×. All six measured outputs matched. G1, G4 and overall geometric mean still miss: **7.555617740933581× / 8× overall, four passes, speed check exit 1**. Absolute timings can drift even in the same allocation; V15's direct effects are measured separately below, never substituted into the historical table.

## What changed and what was physically observed

* Exactly one general optional optimization from the [prior frozen patch](../v6/g2-phase-atlas.patch), applied verbatim to [immutable V14](https://github.com/JDK8u341/gol-search/commit/b2e1f852ba25a0f17fd0816983cf3d77d0708a2e). It is a generated exact small-phase identifier atlas for the fully matched compiled rule, including all relevant canonical transformations. It is not a seed catalogue. Exact dimensions and phase mask select candidates, everything unrecognized uses the existing classifier. IDs still go through the same verified native census semantics; the three correctness corrections, phase detection, GPU kernels and timer scopes are unchanged. All 85 physical device function/size/ISA identities matched. The fixed flag for all six cases is GOLX_GPU_SOUP_PHASE_ATLAS=1.
* Canonical measured V15 non-experiment source tree 584741bb35981d1de7b1fb9bc691072d327f5d16; 194 files, all path/mode/blob/SHA256 entries in the [manifest](qualified-t4-source-manifest.json). 187 existing paths unchanged, one host TU modified, six new source/docs/test paths; no removed source. Actual T4 Release SM75 ELF SHA-256 8e1ead2f1366ecf7035bab7337dd7f76dc2d69b8f6c39271576ffa2399633850. The source is exactly reproducible from immutable V14 and the [byte-identical archived delta](qualified-t4-source.patch).
* The clean physical three-arm G2 comparison, nine balanced pairs: V14 0.157896 → V15 ON 0.142891 s (ratio of medians 1.105010×, median of paired ratios **1.085551×**, 9/9); V15 OFF → ON same-ELF paired 1.086040×, 9/9; whole-process paired V14→ON 1.048557× (7/9), OFF→ON 1.045175× (9/9). V14→V15 OFF paired .971351× is retained. Other paired direct engine guards G1/G3/G4/G5/G6 1.018107/1.065974/.987179/.981490/.985699, within the predeclared 5% guard; wall guards 1.014211/1.101766/.986381/.983569/.986692. G3 has strictly zero atlas lookups, so its incidental speed differences are not an atlas speedup claim. Prior V6A adverse G3 controls are not erased.
* The separate unscored physical atlas observer found G2 ON **292 exact hits of 1964 lookup attempts**, 1672 native misses, all 10 catalogue IDs, two real reducers, exactly 206092 objects; G2 OFF 0 hits over 1941 classifier calls. G1/G3 ON/OFF perform no lookups. The observed Release ELF used for scored runs was unchanged. The observer [source](v14-phase-atlas-activation.py) is in the archive, not in the scored executable.

## Correctness qualification

All 26 CTests, seven complete original vectors plus seven explicit override vectors, all 15 deterministic input cohorts (310000 fully indexed soups +300 ordinary default sample slots; original and genuinely unseen prefixes), 47 prior-GPU independent sparse-rule projections, all six ordinary normalized outputs, and all 85 device function/size/ISA witnesses passed.

One intermittent heldout B128 route (ordinal94684) did not occur naturally in V15's prespecified 18 complete stochastic trials; the other route and all 18 complete maps were exact. No further stochastic retries were allowed. The separate [constructive proof](check-physical-tier-replay.py) obtained six authentic paired phase snapshots in four deterministic calls to the actual GPU producer and exercised the correct native first-stop/phase/peel/census behavior under V14, V15 OFF and V15 ON (18/18). That is a real device boundary plus native route proof, **not** a claim the missing natural occupancy branch was seen. No timing samples were collected until this gate passed.

## Reproduce

From a repository checkout containing this archive, build separate fixed-source worktrees. Both historical and candidate receive exactly the same correction semantics; the old43 baseline is deliberately not the unmodified old43 executable. The original uncorrected publication cannot be compared as the same target table. Reruns may yield different absolute time and binary hashes.

    root="$PWD"
    tmp=$(mktemp -d)
    archive="$root/experiments/dot-t4-20261223"
    git worktree add --detach "$tmp/before" 43ba3424e6068da274bbb5109c30456d09a62c42
    git worktree add --detach "$tmp/after" b2e1f852ba25a0f17fd0816983cf3d77d0708a2e
    for patch in correctness/e031-ash-motion-envelope-draft.patch v13/narrow-p3-census-correctness-DRAFT.patch v14/joint-clock-census-correctness-DRAFT.patch
    do
      git -C "$tmp/before" apply --check "$archive/$patch" &&
      git -C "$tmp/before" apply "$archive/$patch" || exit 2
    done
    git -C "$tmp/after" apply --check "$archive/v15/qualified-t4-source.patch" &&
    git -C "$tmp/after" apply "$archive/v15/qualified-t4-source.patch" || exit 2
    cmake -S "$tmp/before" -B "$tmp/before-build" -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
    cmake -S "$tmp/after" -B "$tmp/after-build" -DCMAKE_BUILD_TYPE=Release -DGOLX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGOLX_EXPERIMENTAL_RESIDENT24=ON
    cmake --build "$tmp/before-build" -j2 && cmake --build "$tmp/after-build" -j2 || exit 2
    python3 - "$tmp" <<'PYBENCH'
    import json, os, pathlib, subprocess, sys
    p = pathlib.Path(sys.argv[1])
    m = json.loads(pathlib.Path("experiments/dot-t4-20261223/v15/qualified-t4-source-manifest.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GOLX_")}
    # Use an environment with no ambient CUDA device/copy queue or lazy-loading override.
    env.update(m["protocol"]["shared_golx_environment"])
    run = subprocess.run([sys.executable, str(p / "after/scripts/compare_revisions.py"),
        "--before", str(p / "before-build/golx"), "--after", str(p / "after-build/golx"),
        "--backend", "gpu", "--threads", "2", "--warmup", "1", "--trials", "5",
        "--require-speedups", "--report", str(p / "comparison.json")], env=env)
    print("Report:", p / "comparison.json")
    raise SystemExit(run.returncode)
    PYBENCH

One warmup pair and five alternating measured pairs per case, all fresh processes, same original benchmark script and timers, no external CUDA presets. Official timing receipt SHA-256 202266ea7a4f5989647e015044771e0200b602bac5f6e3c96bf3dd052a1be85f (numerical), summary SHA-256 7218b450f64c8906509efe9e248a1e2cae656c15cf284f092ef2cab81bc33d88. The saved original notebook receipt was verified after the original T4 allocation was disconnected and deleted. Only source and aggregate measurements are published; no private raw board snapshots, per-seed records, or live VM archive.
