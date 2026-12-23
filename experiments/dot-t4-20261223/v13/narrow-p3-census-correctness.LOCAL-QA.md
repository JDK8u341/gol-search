# Draft: local qualification of the second census correction

**Status: correctness draft only.** No physical T4 run or performance score for this second correction is asserted here. Apply the same patch to both sides of any future comparison. No changes to the workload, cutoff, benchmark, CUDA code or timer.

## Reproduction and scope

The prior motion-envelope correction (aa1520be) remains in place. On that first-corrected source, both the V6A baseline and V12 independently produced two complete 100,000-index G1 censuses. They differed at exactly one public procedural ordinal. Physical ticket observations on the same T4, corroborated by native replay, established that both original promotion-capacity routes were legitimate. For the 128-square handoff at generation 368, the first native finish at 432 joined the oscillator and block (12 objects). The 256-square handoff at generation 624 finished at 656 with them apart (13). In unbounded literal Life the two parts recreate every cell, without overlap, in all three phases; both independently close. Thus both histories should count 13. The earlier physical route ledger's aggregate SHA256 is b3b67bcdee9810ff7246860a097b9342d8b45d13d06f3fe2a736d8dcfc58b790.

The common source patch addresses stationary period-three labels with exactly one proved P3 actor and at least one proved still companion. Coupled objects or unproved cuts keep their old label. Ordinary still labels, moving objects and other periods are not redefined. This is deliberately bounded, not a general theorem about all periods or all possible P3 interactions. A preliminary all-period taxonomy was studied but is **not in this patch**. See the added source documentation for bounds and fallback.

## Correctness gates on the cloud CPU

All nine original/default, fully indexed and unseen cases were compared on each of three fresh executables (historical old43, V6A and V12, with both corrections). All 27 complete aggregate and sample maps matched an independently frozen sparse-rule and decomposition oracle; V6A and V12 output normalization also kept non-timing fields intact. The table shows **CPU** counts; it is not a promise that an old or differently configured GPU executable returns the CPU count.

| Cohort, every soup indexed | Input soups | Prior CPU objects | New CPU objects | Changed soups | New full per-index SHA256 |
|---|---:|---:|---:|---:|---|
| G1 | 100,000 | 1,875,363 | 1,875,374 | 10 | da76eb7eebab13d94e800e347b5b59d189fa4ad631f657523261cc578eb57fd4 |
| G2 | 50,000 | 206,097 | 206,097 | 0 | 8781f18d54585bcae24b951bc92fafde05daedec97cb887985202127689194a8 |
| G3 | 2,000 | 155,068 | 155,078 | 9 | 682c242167bae45fda4f5bd3f1b0ac1d74526ab7928d298ec5a7c66fe068e8a7 |
| Unseen G1 | 1,000 | 17,859 | 17,859 | 0 | b00b0bd777b4f16aab866e01a514716c7d977486a379dcfc9af6f20788879d2d |
| Unseen G2 | 1,000 | 4,060 | 4,060 | 0 | 90e4e7a292b5fad92b1951fe2378e23d3d9378734158dc50fa53b2be6d837211 |
| Unseen G3 | 1,000 | 79,005 | 79,006 | 1 | d9dc9335195392f647cd4af7d6f03fd1d69c9e0b34518d5abea8ec1a1c0344be |

- At the original 100-sample settings, G1/G2/G3 each had the same final aggregate as its fully indexed case; the number of changed *sampled* soups was 0/0/1 respectively. All six original normalized CPU output checks passed between V6A and V12. These concurrent validation runs are not performance comparisons.
- Independent physics examined 678 phase starts across 226 observed P3 labels and 705 occurrences of components in their native radius-two partitions, including the unseen set. Identical bounded output was recovered from every observed extraction phase. Multiple still companions, opposite interning order, sample aggregation and weighted batch counts are separately exercised.
- A decisive interacting P3 control under B2e3-jnq8/S2-k34cijrty closes at tick 3 as a whole, and its proposed P3 + still children each close independently. Yet their union is wrong by **one cell at tick 2**. Production correctly refuses the split across all three phases and all eight allowed orientations.
- A procedural, capture-free native replay covered the authentic 64/128/256/512-square handoffs. They finish at the historical generations 432/432/656/1168. In all four, both gliders are peeled, five blocks counted and the entire seven-key census totals 13.
- CPU CTests: old43 5/5, V6A 22/22, V12 24/24 (existing tests unchanged). Separate original motion-envelope regression still passes. V12 CPU transport retained the full original 335-job first-event oracle (333 handled internally, two host gates, 1,644 waves) and clean/refused/lost/recycled checks; 38 B256 original handoffs retained complete normalized output including lost and capacity controls. Joint transport: all 22 fault/sampling schedules on 373 inputs and four pure-native references matched each per-soup wave count and census. One forced acquired/discarded group contained seven CPU64 and one already prefixed B256. These are CPU/mock transport checks, not a replacement for physical CUDA gates.
- The final SM75 CUDA Release build compiles and its 24 local CTests pass. Its six CUDA translation units contain 85 named SM75 kernel instruction sections totaling 5,199,872 bytes, byte-identical to V12 before this host-only correction. Whole linked ELFs and some fatbin wrapper metadata are not asserted equal.
- Isolated cold proof cost over the corresponding CPU label sets was about 0.44/0.001/5.46 ms (G1/G2/G3, one fresh worker; 11 passes). These are per-set classifier costs, not end-to-end scores.

## Source integrity and physical gate

Exactly one existing host implementation is edited, plus five new source/test/doc files. The 39,408-byte adjacent patch is SHA256 f170ebe41c0c82ff42e0b8427efab7060d4a48f9fb19e3c5a3a28692effc6625. It applies and reverses verbatim, with byte-for-byte projection on independently assembled old43+aa, V6A+aa, joint V9 and V12. Canonical post-patch nonexperimental Git trees for the three cold CPU engines were 9a84fade3969c6efc04478e22719bf3910e93c4c (68 files), 2448ba999cd736c2211f9b97b3c788f98835a89e (152), and beac743ebf1ee125af8efc5b8a1782af11e8dfd9 (183). The adjacent manifest binds source-file bytes on each input; no captured fixture, raw census, executable or benchmark output is distributed in this archive.

Before scoring, build all compared sources with both identical corrections. Require actual T4 128/256 capacity routes to give identical 13-object per-soup results; compare original/default and fully indexed complete outputs, including all 100,000 G1 labels and unseen cohorts. Keep the original 335/38/373 physical first-event, two-phase, committed-prefix loss and fault gates, all CTests and all seven screen/seed checks. Check positive G1/G2/G4 route activation. Stop and retain the first source discrepancy if anything differs. Only after this evidence compare the original cold six and direct guards; never score the old and newly split taxonomies as the same computation.
