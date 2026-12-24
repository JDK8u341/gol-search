# Opt-in startup for the two-stream soup CLI (experimental)

`GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES=1` asks a standalone CUDA-enabled Linux `golx soup` process to use two device connections **only when its compiled dispatch metadata proves that the two nonblocking producer slots are its only possible active streams**. It never forces one connection, starts a daemon, borrows a context, chooses rules by name, or stores any user's environment. An existing `CUDA_DEVICE_MAX_CONNECTIONS` **or** `CUDA_DEVICE_MAX_COPY_CONNECTIONS`, including an empty value, wins.

The ordinary producer can issue a payload copy from one slot while launching work on the other. A deferred-ash callback has its own stream, and resident or producer-assisted workers can submit additional work. Small single-batch jobs and any ambiguous plan keep their ordinary connection settings. A GPU request whose ineligibility only becomes known after CPU compilation still swaps the two untimed preparation steps, but its queue configuration is untouched; these paths must be included in regression controls. The proof shares the dispatch batch size, deferred-screen predicate, resident capability and actual count of producer slots with their respective consumers; in particular, both possible hardware-lowering outcomes of a host INT patch must be eligible. Sampling, seeds, results and machine speed are not inputs to the policy.

## Timing and effects

The original command performs **two distinct CUDA availability calls** on the ordinary GPU path: first in the CLI before the engine starts (for backend selection and warning), then normally inside the timed engine. Resolving the CPU rule and compiling its host plan also belonged to the original untimed CLI setup. Only in the opt-in, non-progress preparation path do those two existing CPU operations precede that same original CLI call so its connection setting can be selected in time:

| Event | Standard | Eligible opt-in |
| --- | --- | --- |
| CPU parse and host rule compile | before engine, after CLI probe | before engine, before CLI probe |
| CLI availability/warning | before engine | before engine, same call |
| Engine start clock; usual engine availability; GPU rule/ash/ship plan, context, dispatch, callbacks, fallback, engine stop clock | unchanged | unchanged |

No operation previously inside either engine clock is moved outside; there is no extra availability, warmup or driver query before the first call, and no early device-plan construction. New command-only policy bookkeeping (checking the host tier, setting the process environment, and restoring it after the public search or during unwinding) is included in **whole-process wall time**, not reported as kernel work. Embedding the library does not change its settings. A failed parse or CPU compilation still produces the original explicit-GPU fallback warning before its original exception is reported. Progress mode retains the original warning/LUT/event order. CPU, GPU-baseline, progress and override configurations retain their original ordering and policy.

This is distinct from the earlier `GOLX_SOUP_CLI_TWO_QUEUES` experiment, which **additionally charged the old untimed CLI probe inside the engine**. This branch does not implement that flag. No speed estimate from either that instrumented boundary or a driver-only microbenchmark is evidence that this version is faster. Compare pristine and candidate cold CLI processes, both engine and process times, same exact inputs/outputs, no externally set queue variables, and guard other supported topologies before any claim or deployment.

Example: `GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES=1 golx soup --backend gpu --rule B36/S23 -n 40000 --max-gen 3000`. A driver can ignore a connection cap; this is not a universal setting or a promise of speed.

## Local structural QA

Alongside CTest, the following disposable GNU/Linux witness compiles the **real** reference/candidate CLI and engine against the same CPU support archive, injects failures and bounded delays, and verifies both complete command outputs and causal call/timer order. Use a separate checkout of reference `486dfd722bbdbdf7015b06a5ce8368b339902d7a`; this does not require a GPU and is not a benchmark.

```sh
python3 scripts/check-soup-cli-preprobe.py /path/to/pristine-486 . /path/to/candidate-cpu-release-build
```
