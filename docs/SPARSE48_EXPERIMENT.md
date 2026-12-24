# Experimental device-resident sparse continuation

`GOLX_GPU_SOUP_SPARSE48=1` is opt-in. The rule dispatcher first verifies the full 512-entry supported non-totalistic rule. The extension consumes ordinary unpeeled 64-, 128- and 256-wide **nonterminal** CPU promotions. Original sampled records, already-peeled packets, higher-period terminal extraction, count limits and the cold engine timer are not replaced.

A thread block holds moving, signed-coordinate 16×16 tiles from a single soup. A warp expands one tile to its exact 32×32 eight-generation light cone; the saved phases are `g+8` and `g+7`. A job stops at the first native eight-generation event, comparing **all four** even and odd phases with the incoming pair. Its output contains the exact generation, reason, all live coordinates, and the native 48×48 active-tile bit for each cell. A period-triggered event is an invitation for the original host test, not proof of stability. Only successful native classification is committed. The original pre-advance packet remains available if the sparse arena, coordinate range, checkpoint size, or verification fails. No record is discarded by the bounds.

`GOLX_SOUP_SPARSE48_STATS=1` logs attempted and accepted checkpoints per worker. The fixed-size speculative packets, their allocations, every launch and transfer are inside the original timed search. Current device resources for SM75 on the 12.8 compiler: 52 registers and 38,048 bytes shared per block, no spills. This is an experiment, not a measured end-to-end speedup.

## Independent checks

With an existing Linux CUDA CMake build and its usual release options:

```sh
sh scripts/check-sparse48.sh build
python3 scripts/check-sparse48-native.py build
```

The first program directly runs the production device kernel against an independent point-set truth-table stepper on synthetic crops, 16-/48-cell seams, an oscillator of period 160, elapsed-limit cases, escapes and refused work. The second relinks an **unscored** native host receiver. It still executes every original CPU continuation and compares the first exact checkpoint against the GPU receipt, including every cell and activity bit. It requires at least 250 checked original-seed receipts and zero mismatches/unvisited receipts. The extra native computation exists only in the verification binary, never in the speed measurement. Both checks require an actual CUDA GPU; building them without a GPU is not an execution pass.
