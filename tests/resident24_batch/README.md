# Sparse resident B3/S23 continuation (experimental, Linux x86-64 CUDA)
Only touches the CPU-promoted 256×256 handoff whose existing semantics use
AVX512-paired sparse tiles. No changes to seed construction, timing, component
thresholds, phase history or rule classification. Other inputs use existing paths.
Build with existing normal benchmark CMake options plus
`-DGOLX_EXPERIMENTAL_RESIDENT24=ON`; it is off by default. At runtime add
`GOLX_GPU_RESIDENT24=1` for 96 independent slots or specify a slot count 8–192.
A missing/zero environment variable uses the original route. Device exhaustion,
runtime loss, unsupported widths/rules/CPU, or a short group fall back to the
last authoritative native checkpoint. Optional separate diagnostic run:
`GOLX_RESIDENT_STATS=1 GOLX_GPU_RESIDENT24=1` reports physical API H2D/D2H,
accepted 4-generation waves and stream kernel/host driver elapsed. Do not time
only that kernel (or force the CUDA context warm) for the official benchmark.
Each native worker owns its own pool. No device results or slots outlive that search.

The sparse CTA is exact at every four-generation boundary and reconstructs
ordered queues, primary and previous planes, ghost halos, directed neighbor
IDs, population history, odd/even stability and timers. Scope-limited
read-only ray/peel predicates only bypass a native check when the original
would perform no mutation; accepted native callbacks remain authoritative.
No mutation is accepted from a partial CUDA group. The host and device retain
state across callbacks and only ship dirty 32-bit words. There is no fixed
coordinate-domain assumption; exceeding the per-soup buffer goes native.

Validation harness (requires a prebuilt matching `golx_lib` and saved real B2
handoffs; these are diagnostics, not benchmark substitutions):
```
python tests/resident24_batch/check_batch.py TREE TREE/build OUT captured-handoff.gz --device nvcc
python tests/resident24_batch/check_batch.py TREE TREE/build OUT_CPU captured-handoff.gz --mock
c++ -O2 -std=c++17 -I src/cuda/resident24 tests/resident24_batch/test_wire.cpp -o /tmp/testwire && /tmp/testwire
```
Always run the original full G1 paired case as well, comparing all per-soup
samples and outcomes. There is no performance acceptance claim in this patch.

## On-chip follow-up
The experimental core now stages its ordered queue, compact tile metadata,
and small coordinate index in block-local memory for an entire multi-wave
span. Current/previous tile rows remain device-resident global; after the halo
read barrier, each warp can update its own rows without an intermediate
global copy. The return-to-host gates and the wire format are unchanged.
Validate this separate compute path before the pooled and full benchmark:
```
python tests/resident24_batch/check_onchip.py CANDIDATE_TREE NATIVE_REF_TREE ORIGINAL_DIAGNOSTIC_TESTS_DIR OUT captured-handoff.gz nvcc
```
The original diagnostic directory contains the independent AVX-vs-CUDA and
405 synthetic plus two capacity cases. This command judges the new device
transition at every native wave; it is not a timing benchmark.

## Additive host work (experimental, off by default)
With the resident experiment enabled, `GOLX_GPU_RESIDENT24_ASSIST=1` lets the
**same existing** worker advance independent native continuations while the
device computes its accepted sparse group. The default offers 35% of the live
jobs as possible CPU work; an integer percentage (5–70) can be supplied.
The submitted GPU prefix and CPU-only tail never alias. Each CPU quantum is
bounded to 16 original native control/transition iterations, and the worker
checks the ready event between quanta. No extra CPU worker, change of horizon,
or excluded timing is involved. Complete output/failure guard:
```
python tests/resident24_batch/check_batch.py TREE TREE/build OUT captured-handoff.gz --device nvcc --assist
```
The diagnostic wrapper additionally discards a completed device group reply
and injects a per-slot result refusal, checking that independent native
progress survives without duplicating any soup. Compare full unchanged G1
with native baseline, resident alone, and resident plus assist. Separately
`GOLX_RESIDENT_STATS=1` reports accepted CPU work as well as GPU work.

## Local exact glider edits (optional)
With resident24 enabled, `GOLX_GPU_RESIDENT24_PEEL=1` lets a resident soup
commit a complete scheduled peel without a host round trip. It preserves the
first-candidate bounding-box convention, ordered swap-removal, both phase
masks, timer reset and the full ordered track list. No check is skipped in a
terminal/ambiguous or component-due round; if the fixed buffer could overflow,
the host processes the entire event untouched. Track additions are accepted
only after successful whole-group return. Use `GOLX_RESIDENT_STATS=1` separately
from timings to see actual device edit counts. Source-only native differential:
`python tests/resident24_batch/check_native_peels.py TREE BUILD OUT HANDOFF.GZ`.
Run the pooled replay with fault cases, full untouched G1 and G3 before using.

## Versioned sparse row planes (optional)
`GOLX_GPU_RESIDENT24_PLANES=1` selects the kernel that refreshes each tile's halo
and evolves it immediately, reading each neighbor's immutable old row version.
A version change is published only after every active warp finishes. The preceding
odd phase is private to the tile. No physical halo or phase is discarded; every
cached word is materialized in the canonical layout before returning control.
This option is independent of enabling device-side peel. It does not change the
original four-generation controls or active-queue order.

Portable shuffled-order differential:
`c++ -O2 -std=c++17 -I src/cuda/resident24 tests/resident24_batch/test_versions.cpp -o check_versions && ./check_versions`.
Mandatory hardware guards include the regular fault-injecting pooled replay and
`python tests/resident24_batch/check_onchip.py TREE REF_TREE tests/resident24_batch/native_reference OUT HANDOFF.GZ nvcc --planes`.
REF_TREE may be TREE with a normal matching build in build/ or build-cpu/.

## Deterministic parallel frontier commit (optional)
`GOLX_GPU_RESIDENT24_ORDER=1` selects versioned planes and a parallel sparse
metadata backend. Each wave stages exact chronological proposals in scratch,
with the original before-pair population for computing the wake mask and the
before-each-commit neighbor population for conditional wakes. Each destination
takes the least original proposal rank, and a warp compacts winning marks in
that stable order. If any absent tile must be created the unchanged native-order
device commit runs instead, before any speculative metadata is authoritative.
Use the same native device oracle as above with `--order`; the portable shuffled
test also accepts compile-time `-DGOLX_V4_ORDER`.

## Warp-filtered frontier wake (independent option)
`GOLX_GPU_RESIDENT24_WAKE=1` examines 32 ordered frontier sources together.
If all required neighboring tiles of a source are already queued, their queue
membership cannot revert before this wake stage ends. Only other sources must
execute the original ordered wake logic. Newly appended sources are visited;
missing tiles are still allocated in the same order. No assumption is made
about rule hints, coordinates, particular soups or benchmark limits. Works
with or without the versioned-plane and stable-commit options. Add `--wake` to
the on-chip CUDA differential or `-DGOLX_V4_WAKE` to the portable protocol test.
