# Experimental exact centre-orbit eight-generation sparse CPU cone

Enable with `GOLX_EXPERIMENTAL_OR48=1`; the default is unchanged. Only AVX512F/BW/DQ/VL hosts and rule plans certified over all 512 cases to match Life with centre-only 2i and 4q flips can use this path. No VPOPCNTDQ is needed. The preceding stage, tile membership and ordering, both parity planes, all changed-direction masks, population history, and control check schedule are unchanged.

The first generation requires one row of halo, shrinking from eight at input to zero after generation eight. A k-step propagation bound from the joint nonempty input row band can narrow the cone further. Both parities are compared against their supplied native references: OR of changes to that reference equals OR of changes between successive states of the same parity. The 2i/4q correction is independently checked against the full rule LUT, including birth and survival. The native C++ sample can validate each output row/mask and both old phase modes.

* `python tests/orbit48/check.py BUILD /tmp/or48-cones`: direct 512 neighbourhood checks and 280 synthetic tile batches across counts 1..8, and both original CPU diff paths. Timing is for these cones only.
* `python tests/orbit48/handoff.py TREE BUILD OUT SAMPLE.gz`: independent T4-produced G2 64/128/256/512 stage views, per-soup and aggregate census, alternating original/enabled, one/two workers with/without the VPOPCNT path. SAMPLE is an external opt-in validation artifact, not built-in data. Does not time CUDA.
* Full production tests must compare otherwise identical baseline/enabled executions in fresh Colab processes, with original benchmark arguments and normal startup time. Keep disabled unless the full result supports adoption.
