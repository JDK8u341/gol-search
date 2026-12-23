# One combination of independent stationary clocks, or one object?

A soup can reach Stage C at different legitimate generations. Two independent
oscillators can lie within the extraction radius (Chebyshev distance 2) in
one phase and outside it in another. Encoding the first observation as a
single stationary object and the second as two objects makes the census
depend on which bounded GPU tier filled first, even when all evolved cells,
the CPU first-stop gate and the spaceship ledger are right.

This patch adds a **bounded, conservative census convention** for a stationary
object whose period is the least common multiple of strictly shorter actor
periods. It preserves the earlier stationary period-three-plus-still correction
and the ash-motion envelope correction. Apply *the same three corrections* to
both benchmark sides; this is not bit-compatible with the historical census.

## What is proved at first interning of a code

1. Only stationary oscillator spellings with primitive period at most 64 and
   at least two distinct prime divisors qualify. No prime power is the least
   common multiple of its own proper divisors. The vacuum must be quiescent.
   Decode at most 512 characters, 60 by 60 cells initially and at most 512 live
   cells. The exact unshifted whole board must return for the first time at the
   stated period and stay strictly inside a 64 by 64 frame. In a radius-one
   rule that prevents any birth from being lost outside the frame.
2. A cheap *necessary* test can reject an orbit before finding its islands.
   Every live space-time bit belonging to an anchored actor of proper period
   d repeats at every shift by P/q for some prime q dividing P/d. Intersect
   occupied masks at those shifts, then take their union over primes. A missed
   live bit disproves the hypothesis; complete coverage does **not** prove it.
3. Extract the same radius-two islands in **every** whole phase. At least one
   phase must be joined and another separated, with at most 32 islands. In a
   phase with the largest number, hypothesize each entire island as one actor.
   Evolve every actor independently for the entire period. At each tick each
   must be nonempty, pairwise disjoint, and their union must equal the literal
   whole board. In **every** separated whole phase their full coordinate masks,
   not just their count or encodings, must equal the native islands up to
   permutation. An alternative partial grouping or fragmented actor is a
   rejection. Consequently a success represents the same complete trajectories
   from any separated start: one cannot select a favorable phase or partition.
4. Each actor must return at its original absolute coordinates. Its first return
   must strictly divide the parent period; the LCM of *all* actual first returns
   must equal the parent period. Encode under the exact rule and its allowed
   symmetry subgroup. Recursively intern child codes, counting multiplicity,
   including any previously proved period-three-plus-still companions. Every
   joint-clock recursion has decreasing period. The earlier P3 correction is
   separately bounded on its own smaller independent pieces.

Both reference and candidate use their public scalar exact 64-row transition
for these checks, including the historical CPU revision that lacks the newer
single-board SIMD interface. There is no precomputed catalogue, seed dispatch,
benchmark-specific mask, warm run, cutoff or GPU kernel change.

## Limits and examples

An over-budget pattern, nonstationary orbit, partial phase partition, active
interaction or otherwise unproved hypothesis keeps its original code. This is
**not** a replacement for a general pseudo-oscillator taxonomy. In particular,
ordinary still lifes, P2, other prime powers and objects without this particular
mixed-clock proof keep their existing conventions. Unrelated legacy grouping
can still differ between odd and even observational phases: do not infer a
universal whole-world phase-invariance theorem.

Two public C1 Life holdout soups illustrate the problem. In the generator
with prefix `gpubench_b3s23_v12_all_indices_unseen_`, soup 94684 reached
the native owner at width 128, generation 540, or width 256, generation 796;
the first native finish was 572 or 828. A blinker and a period-three pulsar
were counted together in one phase. Both now predict 24 complete objects.
For soup 78710, the distinct period-two actor has 12 cells rather than 3.
Width 128 at generation 398 and width 256 at generation 730 led to first
finishes at 2510 and 2506. The independent count at both actual even exits is
83. Its unrelated odd-phase P2 convention is deliberately not changed.

The unit test also contains a true Hensel-rule six-cycle in which both apparent
actors return at 2 and 3 and their supports remain disjoint; at two intermediate
ticks their union nevertheless disagrees with the whole by one cell. It must
remain a single oscillator. Another test refuses an otherwise independent triple
whose native extraction sometimes groups two of its three actors together.

## Local checks

Build normally and run CTest. The `test_joint_clock` target verifies the coupled
and ambiguous negatives, three genuine independent clocks, all legal D8 phase
presentations, bounds, and both procedural Life examples by literal evolution.
For end-to-end native owner checks after a CPU build:

```
python3 scripts/check-joint-clock-native.py build
python3 scripts/check-periodic-parts-native.py build
python3 scripts/check-ash-motion-native.py build --procedural
```

The new helper regenerates both full phases at all four public handoffs, checks
the original first finish and peeled ledger unchanged, and independently pins the
**complete** public per-soup multiplicity maps, not only total counts. These
native tests do not establish a CUDA speed result. A GPU comparison must also
check genuine capacity-admission paths, all indexed original and held-out maps
against their corresponding corrected references, and the existing rollback,
queue and per-seed tests, before any timing claim.
