# Optional exact small-phase lookup in the soup host classifier

Set `GOLX_GPU_SOUP_PHASE_ATLAS=1` to enable this optional host lookup for
GPU soup searches. It does not modify CUDA startup, timers, the seed generator,
simulation, stage counters, classifier fallback, or the gun engines.

The frozen atlas is a property of the complete B3/S2-i34q local rule.
The generator enumerates every distinct, radius-two-connected binary mask
occupying the declared edges of every rectangle of area at most ten. It follows
each normalized isolated shape for at most 160 steps, refusing an empty phase
or a phase wider/taller than 48. A return to the original normalized shape
certifies the absolute or translated cycle. For each retained phase fitting
12 by 12 the ordinary encoder runs on the full literal phase, not necessarily
a single persistent object. No soup seed, object frequency, reference census,
sample index, or runtime workload selects a mask. This produces 1,942 starts,
28 new orbits, 378 distinct phases and 10 canonical codes. Generation does not
read any private or external input.

At runtime the complete 512-bit rule, canonical symmetries and rule kind must
match. A shape key finds a bucket; the lookup compares complete normalized
rows and dimensions and refuses invalid cell coordinates, duplicate cells,
or multistate input. A miss runs the unchanged native encoder. The static table
has no external file, process cache, or warmup. Its mapping/first use and
per-worker lazy ID interning are included in the normal engine invocation.

To regenerate from the repository root (adjust the library path for the build):

```sh
c++ -O2 -std=c++20 -Iinclude scripts/generate_soup_phase_atlas.cpp build/libgolx_lib.a -pthread -o /tmp/gen-soup-phase
/tmp/gen-soup-phase > src/engines/soup_phase_atlas_data.inc
cmake -S . -B build
cmake --build build --target test_soup_phase_atlas
ctest --test-dir build -R test_soup_phase_atlas --output-on-failure
```

The self-test reruns the exhaustive construction and checks every D8 transform
of every literal phase against the native encoder at both search limits
(1,024 and 4,096). It also tests every one-bit rule mismatch, nonmatching
symmetry and kind, simulated shape-index collisions and invalid/unknown input.
