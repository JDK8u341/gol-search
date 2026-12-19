# `golx` Hybrid Multi-Rule Algorithmic Architecture

**English** | [简体中文](ALGORITHM.zh-CN.md) · [Back to README](../README.md)

---

## 1. Architectural Philosophy: Two-Layer Practical Hybrid

Existing state-of-the-art Game of Life search tools each excel in a single problem class and are often hard-coded at compile time for `B3/S23` or require slow code-generation + recompilation (`mkparams.py` / `recompile.sh`) to switch rules:
- `apgmera` (`apgluxe`) uses 1-soup-at-a-time tile evolution (`avxlife` / `lifetree`) and recompiles per rule.
- `ikpx2` delegates every lookahead width node directly to heavyweight CDCL SAT solvers (`kissat`/`cadical`), paying SAT encoding and solver overhead even on easy rows.
- `dr` / `drift` maintain cell coordinate lists or scalar grids with explicit queues and do not complete partial backgrounds into finite valid still lifes.

`golx` resolves all three bottlenecks through a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compilation & Bit-Sliced Algebra Layer (`rules/`, `core/`, `solver/`)**: Compiles any `B/S`, Hensel INT, or 512-entry `MAP` rule **once at runtime** into hardware-native AVX-512 / AVX2 / scalar bit-sliced circuits, a lazy $O(3^9)$ tri-state arc-consistency table (`tri_ac`), and prime-implicant / Tseitin CNF encoders.
2. **Three Specialized Search Engines (`engines/`)**: Each engine exploits the exact mathematical structure of its domain (`soup_engine`, `ship_engine`, `react_engine`) rather than forcing all three problems into one generic solver.

---

## 2. Universal 3-Tier Runtime Rule Compiler & Tri-State Algebra

### 2.1 Canonical 512-Bit Rule IR & Symmetry Extraction (`RuleSpec`)
- `parse_rule()` accepts `B/S` (`B3/S23`, `23/3`), full Hensel INT notation across all 102 isotropic classes (with `-` exclusion syntax), Golly 86-char `MAP...` strings, and 128-hex-char raw 512-bit LUTs.
- Every rule normalizes into `RuleSpec::lut[512]` with canonical bit order:
  $$\text{idx} = (c \ll 8) \mid (\text{nw} \ll 7) \mid (n \ll 6) \mid (\text{ne} \ll 5) \mid (w \ll 4) \mid (e \ll 3) \mid (\text{sw} \ll 2) \mid (s \ll 1) \mid \text{se}$$
- Golly `MAP` strings index bits in row-major order `(nw..w, c, e..se)`; `parse_rule()` permutes `map_idx <-> idx` by swapping bit 8 (`c`) with bits `[7..4]`.
- Exact D8 symmetry flags (`is_totalistic`, `is_isotropic`, `rot90`, `rot180`, `flip_h`, `flip_v`, `flip_diag`, `flip_anti`) are computed directly over the 512-entry truth table so downstream engines only apply symmetries actually preserved by the rule.

### 2.2 3-Tier Bit-Sliced SIMD Kernel Synthesis (`CompiledRule`)
- **Tier 0 (`B3S23Fast`)**: Hand-tuned carry-save adder (CSA) + AVX-512 `vpternlogq` (`_mm512_ternarylogic_epi64`) / AVX2 bit-sliced circuit (~16 register operations per 512 cells).
- **Tier 1 (`TotalisticBS`)**: Bit-sliced 8-neighbor CSA population counter `(s3, s2, s1, s0)` followed by minimal SOP / 3-LUT evaluation of `B(s)` and `S(s)` (~18–22 register ops per 512 cells).
- **Tier 2 (`IntPatch` & `Robdd3Lut`)**:
  - *Isotropic Patch Mode (`IntPatch`)*: Finds the Hamming-closest base totalistic `(birth_mask, surv_mask)` rule and synthesizes `out = base_bs(c, s3..s0) ^ patch_circuit(c, n0..n7)` using minimal 3-LUT ops.
  - *General 512-LUT ROBDD → 3-LUT Compiler (`Robdd3Lut`)*: Constructs a Reduced Ordered Binary Decision Diagram over the 9 neighborhood variables across candidate variable orderings, collapses MUX / sub-3-support subtrees into a compact DAG of `TernaryLutOp { dst, a, b, c, imm8 }`, and executes via a **64-row-batched `switch (op.imm8)` SIMD evaluator** (amortizing one indirect branch over $64 \times 8 = 512$ `uint64_t` rows = $32{,}768$ cells, with zero executable-page or ABI risks).
- Separate `rule_kernels_avx512.cpp`, `rule_kernels_avx2.cpp`, and `rule_kernels_scalar.cpp` translation units are dispatched at runtime via CPUID (`detect_cpu_features()`).

### 2.3 Lazy `262K` $O(3^9)$ Tri-State Arc-Consistency Table (`tri_ac`) & Prime-Implicant / Tseitin CNF
- Every tri-state cell is encoded as 2 bits `(may1, may0)`: `Known1=(1,0)`, `Known0=(0,1)`, `Unknown=(1,1)`, `Conflict=(0,0)`.
- `CompiledRule::tri_tables()` uses `std::call_once` so `soup`, `verify`, and `rule-info` pay zero startup cost until tri-state constraint reasoning is needed.
- Using an exact **$O(3^9 = 19{,}683)$ bottom-up ternary DP** over unknown count `0..9`, it computes for every 9-cell ternary neighborhood in `< 3 ms`:
  - `out_may1`, `out_may0` (exact arc-consistent output bounds),
  - `force_on_t1[9]`, `force_off_t1[9]`, `conflict_t1` (forced neighbor assignments when `target == 1`),
  - `force_on_t0[9]`, `force_off_t0[9]`, `conflict_t0` (forced neighbor assignments when `target == 0`),
  - `bg_force_on[9]`, `bg_force_off[9]`, `bg_inconsistent` (exact background still-life consistency `out == center`),
  and scatters the results into a `2 MiB` (`262,144`-entry `uint64_t`) table indexed by `((may1_9 & 0x1FF) << 9) | (may0_9 & 0x1FF)`.
- **Prime-Implicant Explosion Guard**: `TriRuleTables` extracts minimal CNF prime-implicate clauses (`prime_implicants_0`, `prime_implicants_1`). If `prime_implicants_0.size() + prime_implicants_1.size() > 160` (e.g., dense parity/XOR-like `MAP` rules), `CellTransitionEncoder` automatically switches to **Tseitin CNF encoding over the `ROBDD -> 3-LUT` SSA DAG**, preventing exponential clause blowup in `MiniCDCL`.

---

## 3. Engine 1: `soup_engine` (L1-Resident Batch-SIMD Soup Census)

1. **Stage A — L1-Resident 8-Way Batch-SIMD Evolution (`64×64` Lanes)**:
   - Packs **8 independent `64×64` soups side-by-side** in Structure-of-Arrays (SoA) `__m512i` registers (`64 × 8 × 8B = 4 KiB` per generation plane — completely resident inside a single core's `32 KiB` L1d cache; 4-way `__m256i` on AVX2).
   - **Dynamic Lane Compaction & Instant Refill**: Periodically checks per-lane `(gen[t] ^ gen[t-2]) == 0` and clean 2-cell border masks in a single SIMD pass. Stabilized lanes immediately flush to Stage C ash extraction and refill with fresh `hashsoup` seeds while active lanes continue uninterrupted.
   - **Sound Stage B Promotion**: Any lane touching the 2-cell border or remaining active past `stage_a_max_gen` (`256`) promotes to Stage B. Conservative glider peeling is off by default (`allow_glider_peeling = false`) to preserve 100% parity with `apgmera` and `verify_results.py`.
2. **Stage B — `Tile24` / `FastSparseGrid48` / `SparseTileGrid` Active-Tile Evolution**:
   - Evolves long-lived methuselahs, high-period oscillators, and escaping spaceships using AVX-512/AVX2 `Tile24` (with `rim_wm` transitive pre-wake and `glider_ray` clearance) and `SparseTileGrid` active-tile dirty tracking, reusing the exact same compiled AVX-512/AVX2 kernel so INT and `MAP` rules remain vectorized.
3. **Stage C — Exact 1-Cell Moore Halo Separation & `FastAshCache`**:
   - Extracts connected components under Chebyshev distance $\le 2$ (1-cell Moore halo) with $O(1)$ bitboard flood-fill plus pseudo-object splitting, canonicalizes each component over **only** the D8 subgroup permitted by `RuleSpec::sym`, and resolves common ash in `~5 ns` via a bounded 2-way set-associative `FastAshCache`.

---

## 4. Engine 2: `ship_engine` (Hybrid Word-Parallel Lookahead + Incremental `MiniCDCL`)

1. **Rule-Aware Velocity Normalization & Explicit Sheared 3×3 Predecessor Mapping**:
   - Normalizes `(dx, dy)/p` into canonical octant `0 <= dx <= dy` **only** when `RuleSpec::sym` permits the corresponding D8 transform; asymmetric `MAP` rules preserve exact target orientation by transforming the internal search rule and inverse-transforming discovered ships.
   - Precomputes explicit `(dr_k, dc_k, prev_t)` predecessor offsets in sheared front-to-back coordinates for orthogonal, diagonal (`c/4d`), and oblique (`(2,1)c/6`) velocities so bit-parallel propagation works uniformly without assuming axis-aligned `±1` rows.
2. **Level 1 — Word-Parallel `TriStateLookahead` + Zobrist Frontier Nogood Cache**:
   - Packs `W <= 61` columns across `P` phases into `uint64_t` `(may1, may0)` planes.
   - Runs fast word-parallel `BsAcTable` propagation for `B/S` rules or `tri_ac` arc-consistency for `INT`/`MAP` rules, paired with trail-based undo and a lockless atomic 2-way **Zobrist Frontier Nogood Cache** memoizing dead-end partial frontiers.
3. **Level 2 — Incremental `MiniCDCL` Escalation & Bandit Adaptive Switch**:
   - Subproblems exceeding `native_conflict_budget` escalate seamlessly to `MiniCDCL` pre-seeded with propagated tri-state units (using `prime_implicants` or Tseitin CNF).
   - A per-depth-bucket **Bandit adaptive switch** compares native vs. CDCL solve times and routes harder deep frontiers directly to `MiniCDCL` while keeping easy shallow nodes on the zero-overhead word-parallel path.
   - Adaptive widening (`--width` → `--max-width`) and work-stealing priority queues parallelize search cleanly across threads.

---

## 5. Engine 3: `react_engine` (Bit-Sliced Differential Wavefront + XOR-Delta Catalyst)

1. **Bit-Sliced Differential Wavefront (`64×64` Fast & `128×128` Extended Paths)**:
   - Stores tri-state background `(bg_may1, bg_may0)` and per-generation changed masks `changed_hist[t]` directly in `uint64_t[64]` (or `Word128[128]`) row bitboards — completely eliminating `(row, col)` coordinate queues.
   - `horizon[t]` is computed via 3 shift-OR operations per active row; `changed_count` (`popcnt`) and bounding box (`tzcnt`/`lzcnt`) prune oversized perturbations in ~10 CPU ops per generation.
2. **4-Tier Zero-Sort Bitmask MRV Branching & Word-Parallel `RuleAccel` / `tri_ac` Consistency**:
   - Ranks `frontier_unk` cells purely via carry-save bit-ops (`unresolved with known output` → `1 unknown neighbor` → changed-neighbor density `>=3`, `2`, `1`, `0`) without sorting any lists.
   - Uses exact word-parallel ternary `RuleAccel` (`TotalisticBS`, `IsotropicINT`, `CustomMAP`), `tri_ac` (`bg_force_on`, `bg_force_off`, `bg_inconsistent`), rolling Zobrist nogoods (`256 KiB` L2-resident per worker), and deterministic replay-prefix work stealing.
3. **Finite Background Completion (`--complete 1`) & XOR-Delta Catalyst Mode (`--mode catalyst`)**:
   - **Background Completion**: Encodes the partial reaction bounding box + margin into `MiniCDCL` to synthesize a finite, standalone still-life background, verified in `SparseTileGrid` before emission (`--complete 0` preserves fast partial emission for `dr`/`drift` parity).
   - **Catalyst Search**: Pre-simulates the active reaction trajectory, generates all valid catalyst orientations permitted by `RuleSpec::sym`, filters placements intersecting the active halo trajectory, tracks catalyst restoration and integrity via masked XOR-delta (`(cur ^ cat_rows) & cat_halo`), supports 2-catalyst chaining over the perturbed XOR-delta halo, and verifies every candidate end-to-end in `SparseTileGrid`.
