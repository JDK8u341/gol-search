# Exact terminal fleets (optional GPU experiment)

On original Stage-A promotions, one warp tries to partition the complete 64²
board into validated ash and ship motifs. It publishes counts to the original
Stage-B bucket only if (1) every live cell belongs to a matched, isolated
radius-two component, (2) the component stays radius-two connected in every
phase, and (3) every component pair has a separating axis for all future
generations. Nothing is published on rejection, and sample indices always take
the original route. Period, drift and phase support are rederived from the
complete active LUT; no starting seed is used to build the catalogue.

For period p, drift dx and left bound l[k] at phase k, min(p*l[k]-k*dx)
bounds the left edge relative to its linear trajectory, for all time. The
opposite extremum similarly bounds the right edge. The integer, cross-multiplied
pair test requires a strict gap >2 and non-closing relative velocity along a
separating axis. This ensures both independent radius-one updates and the
invariance of the radius-two census partition even at later phases.

Set GOLX_GPU_SOUP_FLEET=1 to enable; the default is off. The dispatch is
restricted to the existing GPU rule class verified from all 512 entries.
The filter owns no timing logic and does not warm CUDA.

To reproduce the independent CPU promotion/census check (does not time a GPU):

    c++ -O3 -std=c++20 -Iinclude tests/fleet/reference.cpp BUILD/libgolx_lib.a -o /tmp/fleet-ref
    /tmp/fleet-ref 50000 gpubench_tlife_ B3/S2-i34q > /tmp/predictions
    BUILD/golx soup --backend cpu --rule B3/S2-i34q -s gpubench_tlife_ -n 50000 --sample-count 50000 --threads 2 --json /tmp/all.json
    python tests/fleet/check.py /tmp/predictions /tmp/all.json

Independent scalar CPU Stage A agrees on 25,727/50,000 promotions. Of these,
8,695 match the certificate. Every one of those per-seed APG/counts equals
the original full CPU census. A different 10,000-seed sweep also checks out:
4,974 promotions, 1,627 certified, all per-index counts equal. Actual Colab T4
full census and paired timing are separate acceptance requirements.
