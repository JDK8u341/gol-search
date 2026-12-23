# Draft correctness fix: cache a shape label without inventing a motion envelope

This is a correctness-only patch against `e031d0f` on `codex/gpu-throughput`.
It does not change a benchmark denominator or belong in a throughput comparison
that requires the historical output. It also applies to the V6A experimental
tree. The optional lazy APG cache storage is a different patch.

A stable or period-two *whole board* at extraction time allows classifying its
small components immediately. It does not give the isolated period, drift or
complete swept bounding box of each piece. The old writer cached those facts
anyway with period 2, no drift, and four zero offsets. A later independent-motion
test then treated a nontrivial object as occupying only its top-left cell.
Whichever path first visited that shape on a worker could change a later soup's
stopping generation and its census.

The fix stores only an APG label from this path. Genuine period detection still
caches the true motion and bounds, and a previously established motion proof is
retained. The deferred merge likewise does not publish motion it did not prove.
Benchmarks requiring historical parity should keep the old baseline unchanged.

## Reproducing

Build the project CPU-only and run the supplemental native check:

```sh
cmake -S . -B build-cpu -DGOLX_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target golx_lib
python3 scripts/check-ash-motion-native.py build-cpu --procedural
```

To see the historical failure without changing engine code, start from a separate
clean `e031d0f` checkout, apply *only* this patch's test and documentation files
(`git apply --exclude=src/engines/soup_engine.cpp <patch>`), and repeat those
commands. The final check is expected to return nonzero.

The minimal case is a nine-cell stationary longboat and a five-cell southeast
glider. Full unbounded cellular evolution gives 15 cells at generation 2, not
the 14 in their isolated superposition. The original cold check correctly
refuses separation. Classifying the same longboat in an earlier P2-stable board
makes the original gate accept; the fixed gate refuses in both cases. A second
control moves the glider well clear: both modes must accept. The optional case
generates an original 16×16 soup, evolves it from scratch, and primes the cache
with a component derived independently from that evolution. No saved private
boards, candidate seed table, or timing shortcuts are used by the program.

## Observed original behavior

The same native hot/cold false positive was reproduced by compiling independently
at [the untouched original](https://github.com/JDK8u341/gol-search/commit/e031d0f23114fcdbef3be4c3688f6b23d2ba2c39)
and [the historic reference](https://github.com/JDK8u341/gol-search/commit/43ba3424e6068da274bbb5109c30456d09a62c42).
The minimal glider-interaction test passes on [the parent](https://github.com/JDK8u341/gol-search/commit/8a9c4a54cd745712b78affcadf8b9f103fa35e92)
and fails on its [immediate child](https://github.com/JDK8u341/gol-search/commit/853016a04b0386fff25bada2f47286f44fbc2bd0).
The child started consuming the cached phase offsets, while the older terminal
writer still supplied zeros. The parent passed this witness; that does not
establish its correctness for every other moving or oscillating component.

In the two-worker CPU fallback of both `e031d0f` and V6A, the exact same two
captured schedules of the original G1 100,000 soups had equal
total objects but different records for **71162**. Both schedules rejected the
generation-260 gate. At 312 the bad zero-envelope fact for a 3×7 component made
one schedule stop, while the other continued to 524 after determining its
actual period 1 and full bounds. Independent literal simulation at 524, 1,024,
and 2,048 confirms the later census: 2 gliders rather than the transient 3,
4 blocks rather than 3, and a different still life. For **837**, native
prematurely stopped at 268; the correction continued to 300. Literal
simulation confirms a single oscillator in place of a transient glider and
still life.

On these two complete captured G1 schedules the fix changed only soups 837 and
71162 on schedule A, only 837 on B, and the corrected complete **per-soup**
results became identical. Totals on these schedules changed from 1,875,364 to
1,875,363 with unchanged stage routing (30,164 Stage A; 69,836 promoted). All
four original CPU CTests passed with the fix. G2's 50,000 and G3's 2,000 regenerated
per-soup outputs were unchanged. These are CPU correctness checks, not GPU
throughput results or a general claim that all nondeterminism is eliminated.
