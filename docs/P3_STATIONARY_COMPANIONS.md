# Narrow census correction: a stationary period-three oscillator with still companions

This is a **census change**, not a change to the automaton, simulation clock or performance target. It implements one bounded part of the pseudo-object separation described in [ALGORITHM.md](ALGORITHM.md). It does **not** globally split secondary objects of every period or claim that other periods have a schedule-independent census.

## Why the same soup could have two answers

A compact GPU tier may have room to promote a soup, or may instead hand its exact current and previous phases to the native solver. Those are both valid routes. Native stability checks may consequently finish on different phases of the same settled period-three orbit. The stage-C radius-two component graph can connect an oscillator to a nearby still life in one phase and disconnect them in the other two.

A public procedural example is the zero-based soup 46417 with seed prefix `gpubench_b3s23_`, rule B3/S23, symmetry C1. A 128-square handoff at generation 368 reached its first native finish at 432; a 256-square handoff at 624 reached it at 656. Both peeled two gliders. The historical radius-two census returned 12 or 13 objects respectively. The pulsar and block return to their own original patterns, remain disjoint, and reproduce every cell in all three phases when evolved separately. Both routes should therefore count the block and pulsar individually: 13 objects including five blocks. No code, seed, shape name or workload selector is used to identify this case in production.

## What is allowed to change

Only a **previously unseen stationary `xp3_` census ID** is eligible. Starting with its canonical APG spelling, decode a position with a blank border, evolve the supplied rule, require a literal minimal three-tick return, and re-encode the parent under the rule's actual symmetry group. In every phase, radius-two islands are only proposals; they never suffice to accept a split.

For an accepted partition:

1. At the initial phase, the parts are nonempty and pairwise disjoint and their union is the parent.
2. At **each** of the three ticks, evolve **each** part independently. Their disjoint union must equal the entire original phase point for point.
3. On the third tick, every individual part must return to its initial **position and cells**. A transient that is absorbed by another part does not qualify.
4. Use certified child APGs and recursively flatten evidenced proper child partitions before counting cores. There must be **exactly one** resulting stationary P3 core and at least one constituent of period one. One or multiple genuinely independent static companions qualify; two independently resolved oscillators do not. A possible disconnected static *remainder of this proof* is split only if each proposed island itself remains fixed and reproduces the precise whole. An ordinary stand-alone `xs` ID is never rewritten or globally memoized as a compound.

Canonical input, ordering and budgets are fixed independent of worker, timing or extraction route. Recursion terminates: with nonempty independent children and a quiescent vacuum, maximum population over a full common orbit strictly decreases for each proper child. For bounded storage, require a canonical spelling at most 512 characters, initial extent at most 60 by 60, no occupied border across the three 64-by-64 planes, at most 512 live cells, and at most 32 proposal islands. Try the complete candidate partition at each phase before single-island vs remainder cuts (at most 99 candidate tests per node). Birth in vacuum, movement, other periods, unsupported geometry, bounded misses or absence of proof retain the original label. This is a sound certificate **when admitted**, not a complete classifier for every possible arrangement. Counters for ordinary, sampled and bulk observations credit only the certified leaves; the original ID remains available to preexisting motion and stop logic.

## Independent controls

`test_p3_stationary_companions` checks pointwise literal evolution, translating and changing phase/orientation, multiple still companions, opaque multi-core cases and exclusions including P2. It includes a genuine negative under B2e3-jnq8/S2-k34cijrty: the joined P3, its candidate P3 actor, and its candidate static companion all return after three ticks. Yet on the second intermediate phase the independent union differs in **one** cell. The whole stays one object. This rules out using endpoint-only closure as a shortcut.

With a CPU-only CMake build, run:

```sh
ctest --test-dir BUILD --output-on-failure
python3 scripts/check-periodic-parts-native.py BUILD
```

The second command instruments only a disposable test translation unit. It regenerates the example from the public seed with independent unbounded sparse Life. It checks authentic 64/128/256/512 native handoff geometries, untouched first finish generations 432/432/656/1168, the complete per-object histogram and sample count for each, as well as both cache-interning orders and weighted bulk counters. No captured board or runtime-only switch is needed.

Performance comparisons must apply this same correction (and the earlier motion-envelope correction, if used) to **both** reference and candidate. Separately label the old, first-corrected and second-corrected data; do not present the changed counts as bit-identical to the historical taxonomy.
