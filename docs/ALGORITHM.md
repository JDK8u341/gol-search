# `golx` Hybrid Multi-Rule Algorithmic & CUDA GPU Architecture

**English** | [简体中文](ALGORITHM.zh-CN.md) · [Back to README](../README.md)

---

## 1. Architectural Philosophy: Two-Layer Practical Hybrid

Existing state-of-the-art Game of Life search tools each excel in a single problem class and are often hard-coded at compile time for `B3/S23` or require slow code-generation + recompilation (`mkparams.py` / `recompile.sh`) to switch rules:
- `apgmera` (`apgluxe`) uses 1-soup-at-a-time tile evolution (`avxlife` / `lifetree`) and recompiles per rule.
- `ikpx2` delegates every lookahead width node directly to heavyweight CDCL SAT solvers (`kissat`/`cadical`), paying SAT encoding and solver overhead even on easy rows.
- `dr` / `drift` maintain cell coordinate lists or scalar grids with explicit queues and do not complete partial backgrounds into finite valid still lifes.

`golx` resolves these bottlenecks through a **two-layer hybrid architecture**:
1. **Shared Multi-Rule Compilation & Bit-Sliced Algebra Layer (`rules/` + `core/` + `solver/` + `cuda/`)**: Compiles any `B/S`, Hensel INT, or 512-entry `MAP` / 128-hex rule **once at runtime** into hardware-native AVX-512 / AVX2 / scalar bit-sliced circuits, CUDA PTX `lop3.b32` device plans (`GpuRulePlan`), a lazy $O(3^9)$ tri-state arc-consistency table (`tri_ac`), and prime-implicant / Tseitin CNF encoders.
2. **Four Specialized Search Engines (`engines/`)**: Each engine exploits the exact mathematical structure of its domain (`soup_engine`, `ship_engine`, `react_engine`, `gun_engine`) rather than forcing all problems into one generic solver, with seamless CPU fallback when CUDA is disabled or unavailable at runtime.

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

## 3. Universal CUDA GPU Multi-Rule Architecture (`cuda/`)

### 3.1 `GpuRulePlan` & Pure-C++ Header Boundary
All headers in `include/golx/cuda/*.hpp` (`gpu_rule_plan.hpp`, `soup_cuda.hpp`, `catalyst_cuda.hpp`, `gun_cuda.hpp`) are strictly pure C++20 with zero `<cuda_runtime.h>` includes, so engines and tests compile identically under both `-DGOLX_ENABLE_CUDA=ON` and `-DGOLX_ENABLE_CUDA=OFF` (returning `is_cuda_available() == false` when disabled or when no runtime GPU is present).

`build_gpu_rule_plan()` (`src/cuda/gpu_rule_plan.cpp`) translates `CompiledRule` into a compact, 4-byte-aligned device struct `GpuRulePlan` covering all rule tiers (`GpuRuleTier`):
- **`B3S23Fast`**: Hardware PTX `lop3.b32` 3:2 carry-save adder (`eval_b3s23_word`), zero shared-memory register file needed.
- **`TotalisticBS`**: 8-neighbor CSA `(s3, s2, s1, s0)` + branchless 8-bit `birth_mask`/`surv_mask` `lop3` mux (`eval_totalistic_word`), zero shared-memory register file needed.
- **`IntPatch` & `Robdd3Lut`**: Compiles `CompiledRule::exec_ops()` (up to `kMaxGpuOps = 256`, `kMaxGpuRegs = 32` where `0..8` hold `se..nw, c` and `9..31` hold temporaries) into `GpuLut3Op` sequences executed via uniform `eval_lop3_switch(op.imm8, a, b, c)` -> PTX `lop3.b32`.
- **`Lut512Fallback`**: Activated automatically if `exec_ops.size() > 256` or `exec_num_regs > 32`, evaluating directly from `plan.lut_words[16]` (512-bit truth table) with zero local-memory spill.

### 3.2 Zero-Spill, Bank-Conflict-Free Device Execution (`gpu_kernels_common.cuh`)
- **32-Bit SIMT Word Steppers**: All device grids operate on 32-bit `uint32_t` words (`uint2` per 64-cell row, `uint4` per 128-cell row) using `__funnelshift_r` / `__funnelshift_l` horizontal boundary carries and warp shuffles (`__shfl_up_sync` / `__shfl_down_sync`) in `64×64` kernels.
- **Bank-Conflict-Free Shared-Memory Register File (`s_regs[32][128]`)**: Runtime-indexed thread-local arrays (`uint32_t regs[32]`) force `nvcc` to spill to off-chip local memory. Instead, `golx` fixes block size at **4 warps = 128 threads/block** and allocates:
  ```cpp
  __shared__ uint32_t s_regs[GpuRulePlan::kMaxGpuRegs][128]; // 16,384 bytes (16 KiB)
  ```
  Thread `tid = threadIdx.x` accesses `s_regs[reg][tid]`, hitting 32 distinct banks per warp (**0 bank conflicts**, **0 local-memory spills**). In `128×128` Stage B kernels, row halo exchange adds `s_plane[130][4]` (`2,080 B`), keeping static shared memory at `~18.0 KiB <= 32 KiB`.
- **GPU Multi-Block SHA-256 `hashsoup` & `splitmix64`**: `gpu_kernels_common.cuh` implements full multi-block FIPS 180-4 SHA-256 (`sha256_hashsoup_msg_dev`, handling arbitrary `prefix.size() + digits >= 56` byte boundaries) plus exact symmetry centering (`C1`, `D2_*`, `C2_*`, `D4_*`, `D8_*`, `10x10`, `D2_x`, `C2_2` `l_` prefix handling), falling back to host `hashsoup` upload only for exotic strip/inflated symmetries (`8x32`, `i*`, or prefix `> 1024` bytes).

---

## 4. Engine 1: `soup_engine` (Hybrid CPU SIMD & Double-Buffered GPU Pipeline)

### 4.1 CPU Batch-SIMD Path (`--backend cpu`)
1. **Stage A — L1-Resident 8-Way Batch-SIMD (`64×64`)**: Packs **8 independent `64×64` soups side-by-side** in SoA `__m512i` registers (`4 KiB` per plane, resident in `32 KiB` L1d; 4-way `__m256i` on AVX2). Stabilized lanes (`(gen[t] ^ gen[t-2]) == 0` with clean 2-cell border) flush immediately to Stage C ash extraction and refill dynamically with new `hashsoup` seeds.
2. **Stage B — `FastSparseGrid24` / `FastSparseGrid48` / `SparseTileGrid`**: Evolves active or border-touching soups using AVX-512/AVX2 `Tile24` (`rim_wm` pre-wake and `glider_ray` clearance) and sparse dirty-tile tracking while keeping INT and `MAP` rules vectorized.
3. **Stage C — Moore Halo Separation & `FastAshCache`**: Extracts Chebyshev `<= 2` components (with pseudo-object splitting), canonicalizes over only the D8 subgroup permitted by `RuleSpec::sym`, and resolves common ash in `~5 ns` via thread-local 2-way set-associative `FastAshCache`.

### 4.2 Persistent Double-Buffered GPU+CPU Pipeline (`--gpu` / `--backend gpu`)
1. **Persistent Pinned Workspace (`PipelineWorkspace`)**: Allocates 2 non-blocking CUDA streams and pinned host buffers (`cudaHostAlloc`) once per search (`16,384` soups/batch), eliminating per-batch `cudaMalloc`/`cudaMemcpy` overhead (compared to the legacy `--gpu-baseline` prototype in `soup_cuda_baseline.cu`).
2. **GPU Seed Gen + Stage A (`64×64` Warp-Per-Soup, 4 Warps/Block)**:
   - Checks `border` (2-cell outer margin) before `p2_eq`, matching CPU precedence identically.
   - Evaluates the `p1 == p3` **odd-phase parity tie-break** when `p2_eq && !border && gen >= 4` (fixing a correctness gap present in `--gpu-baseline`).
   - Empty soups (`empty_ok`) increment GPU atomic counter `empty_stage_a` with **0 bytes copied D2H** (unless `soup_idx < sample_count`).
3. **GPU Stage B (`128×128` Block-Per-Soup, 128 Threads/Block)**:
   - Directly continues soups promoted from Stage A (or starting at `gen = 0` when `eff_stage_a_max < 2`) up to `min(max_gen, eff_stage_a_max + 768)`, checking `border_128`, `p2_eq`, `pop_hist` periodicity every 64 gens, and exact single-step final parity when `max_gen` is odd.
   - Compacts active row spans `[min_y .. max_y]` (`uint4` rows) and streams remaining non-empty/border soups asynchronously to `cfg.threads` CPU Stage B/C workers (`load_128x128` + `extract_ash_128x128`) overlapped with stream `s ^ 1`.

---

## 5. Engine 2: `ship_engine` (Word-Parallel Lookahead + Incremental `MiniCDCL` + `P`-Phase Oblique Resume)

1. **Rule-Aware Velocity Normalization & Explicit Sheared 3×3 Predecessor Mapping**:
   - Normalizes `(dx, dy)/p` into `0 <= dx <= dy` **only** when `RuleSpec::sym` permits the corresponding D8 transform; asymmetric `MAP` rules preserve exact orientation by transforming the internal search rule and inverse-transforming discovered ships.
   - Precomputes explicit `(dr_k, dc_k, prev_t)` predecessor offsets in sheared front-to-back coordinates for orthogonal, diagonal (`c/4d`), and oblique (`(2,1)c/6`) velocities.
2. **Level 1 — Word-Parallel `TriStateLookahead` + Zobrist Frontier Nogood Cache**:
   - Packs `W <= 61` columns across `P` phases into `uint64_t` `(may1, may0)` planes, executing word-parallel `BsAcTable` (`B/S`) or `tri_ac` (`INT`/`MAP`) propagation with trail-based undo and a lockless 2-way **Zobrist Frontier Nogood Cache**.
3. **Level 2 — Incremental `MiniCDCL` Escalation, Bandit Adaptive Switch & Bounded Wide Branching**:
   - Subproblems exceeding `native_conflict_budget` escalate to `MiniCDCL` (with prime-implicant / Tseitin CNF encoding). A per-depth-bucket **Bandit adaptive switch** routes hard deep frontiers to `MiniCDCL` while keeping easy shallow rows on the bit-parallel path.
   - For wide searches (`cur_width >= 12 && max_solutions > 0`), `wide_mode` caps branching (`max_children = 4`, deepest-first priority) while tracking `wide_capped` so `exhausted` is never falsely reported.
4. **Exact `P`-Phase Oblique Partial Seeding & Best-Partial Tracking (`seed_from_initial_partials`)**:
   - Forward-simulates input partial RLEs for `P` steps on `SparseTileGrid` to obtain exact live cells across all `P` phases (`0..P-1`), anchors `y0` / `(sx0, sy0)` across **all** `P` phases simultaneously (preventing `r = -1` front-phase conflicts on `(2,1)c/6` when phase `t > 0` leads phase `0`), and computes `[min_c_all .. max_c_all]` centering.
   - For unfinished partials (such as `almost.rle`), identifies the earliest phase-`P` mismatch row `min_r_err` and causal-safe trailing horizon `causal_safe_depth`, selecting the deepest prefix `d` that propagates cleanly in `TriStateLookahead` (with rule-preserving D8 auto-orientation fallback).
   - Tracks `best_partial_depth` and `best_partial_rle` (`--partial-out` / `--show-partials`) during long or time-limited runs without mixing incomplete patterns into completed `--json` ship arrays.

---

## 6. Engine 3: `react_engine` (Bit-Sliced Differential Wavefront + GPU Batch Catalyst)

1. **Bit-Sliced Differential Wavefront (`64×64` Fast & `128×128` Extended Paths)**:
   - Stores tri-state background `(bg_may1, bg_may0)` and changed masks `changed_hist[t]` directly in `uint64_t[64]` / `Word128[128]` row bitboards, computing `horizon[t]` via 3 shift-OR ops/row and pruning via `popcnt` and `tzcnt`/`lzcnt`.
2. **4-Tier Zero-Sort Bitmask MRV Branching & `RuleAccel` / `tri_ac`**:
   - Ranks `frontier_unk` via carry-save bit-ops without sorting lists, using word-parallel `RuleAccel`, `tri_ac`, `256 KiB` rolling Zobrist nogoods, and deterministic replay-prefix work stealing.
3. **Finite Background Completion (`--complete 1`) & GPU Batch Catalyst Screening (`--mode catalyst --gpu`)**:
   - `--complete 1` encodes the reaction bbox + margin into `MiniCDCL` to synthesize standalone finite still-life backgrounds verified in `SparseTileGrid`.
   - In `--mode catalyst --gpu`, `catalyst_cuda.cu` (`catalyst_warp_kernel`) batches 1- and 2-catalyst placements (`>= 64` candidates) onto `64×64` warp-per-candidate CUDA screening using identical 2-cell border, bounding-box, and masked XOR-delta (`(cur ^ cat_rows) & cat_halo`) restoration rules, returning flags in ascending candidate-index order so host `SparseTileGrid` verification produces **100% deterministic parity** with CPU.

---

## 7. Engine 4: `gun_engine` (CPU & GPU Glider/Spaceship Gun Search & Verification)

### 7.1 Candidate Generation (`--mode soup` & `--mode reaction`)
- **`--mode soup`**: Generates `16×16` (or `--size WxH`, `1 <= W, H <= 48`) Catagolue `hashsoup` seeds or `splitmix64` PRNG soups across `C1` and symmetric groups (`D2_+1`, `D4_+1`, etc.).
- **`--mode reaction`**: Requires `--input <file.rle>`. Simulates the active pattern up to `min(max(screen_gen, 64), 256)` generations on `64×64`, dilates its trajectory halo, and generates symmetry-constrained placements from either `--catalysts <lib.rle>` or a built-in **rule-filtered catalog** (standard small still-lifes filtered dynamically via `step(pat, rule) == pat` under the active rule + systematic `1..4`-cell cluster perturbations).

### 7.2 High-Recall CPU & GPU Screening (`gun_cuda.cu` + `gun_engine.cpp`)
- Both CPU (`screen_single_64x64_cpu`) and GPU (`gun_stage_a_kernel` `64×64` + `gun_stage_b_kernel` `128×128`) screen candidates up to `screen_gen` (`512` default) and **only discard** candidates proven dead (`pop == 0`) or bounded `p2_stable` inside the grid (`p2_eq && !border`).
- Any candidate remaining active at `screen_gen` or touching the `128×128` border is forwarded to multi-threaded CPU `extract_and_verify_gun`, guaranteeing **100% recall** and exact deterministic parity between `--backend cpu` and `--backend gpu`.
- Verified results are sorted deterministically by `(source_index, apgcode)` and deduplicated by canonical `apgcode`.

### 7.3 Zero-False-Positive 3-Cycle & Outward Multi-Ship Verification Invariant
Every emitted gun (and every `golx verify --gun` / `tests/verify_results.py --mode gun` check) enforces the exact mathematical specification:
1. **Core Isolation & Phase Adjustment**: Strips outward-escaping ships (`strip_outward_ships`) to isolate candidate core $C_0$, advancing phase by multiples of $P_g$ (up to $4 P_g$) for L-shaped cores so emitted ships clear $C_0$'s bounding box.
2. **Stationary Periodic Core & Minimality**: For all $k \in \{1, 2, 3\}$: $|G_t| > 0$ ($1 \le t \le 3 P_g$), $C_0 \subseteq G_{k P_g}$, $\text{dist}_{\infty}(C_0, G_{k P_g} \setminus C_0) > 2$, and no smaller $1 \le t < P_g$ satisfies core+halo recurrence at both $t$ and $2t$.
3. **Outward Pure Spaceships & Pairwise Multi-Ship Separation**: Every Moore-halo ($\le 2$ Chebyshev) component of $S_1 = G_{P_g} \setminus C_0 \neq \emptyset$ must be an independently verified pure periodic spaceship ($(dx_s, dy_s) \neq (0, 0)$) clearing $C_0$'s bounding box along a forward ray, and any pair $(A, B)$ with non-zero relative velocity $(dx_A P_B - dx_B P_A, dy_A P_B - dy_B P_A) \neq (0, 0)$ must maintain $> 3$-cell forward separation so later streams never collide.
4. **Stream Additivity & 3-Cycle Exactness**: $F^{P_g}(S_1)$ and $F^{2 P_g}(S_1)$ stay disjoint from $C_0$ and its 2-cell halo, $(G_{2 P_g} \setminus C_0) \setminus F^{P_g}(S_1) == S_1$, and $G_{3 P_g} \setminus C_0 == F^{2 P_g}(S_1) \sqcup F^{P_g}(S_1) \sqcup S_1$.
