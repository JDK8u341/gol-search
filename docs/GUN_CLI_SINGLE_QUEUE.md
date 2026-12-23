# Experimental single-stream CUDA initialization for the gun CLI (Linux)
The opt-in `GOLX_GUN_CLI_SINGLE_QUEUE=1` applies only to a standalone CUDA-enabled
gun soup command whose compiled rule uses the serialized GPU screen and
checkpoint followed by CPU verification. It does not apply to reaction mode,
B3S23Fast (overlapping device batches and possible GPU verifier streams), CPU
mode, progress streaming, time-limited searches, or an explicit
`CUDA_DEVICE_MAX_CONNECTIONS` (including an empty value). No command or shell
profile is installed. The public library call never selects the policy.

NVIDIA's [CUDA environment-variable reference](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#env-vars)
describes this value as the number of host-to-device compute/copy work queues.
A qualifying single-stream command requests one queue in the current process
only. It restores the prior absence before the original engine clock ends or
on exception. Other CUDA settings, and all user overrides, are untouched.

The original CLI preflight only provided the explicit-GPU fallback warning.
Here the same warning is issued from the existing engine availability check:
**the first driver initialization and its wall time are newly included inside
the unchanged engine timer**. The context, every allocation, all devices'
work, host verification, and policy cleanup stay inside as before. This is
not warmup or a persistent CUDA service; each trial is a fresh process.

Hardware qualification requires original counts, records, seven complete
screen/seed vectors, existing tests, G5/G6 guards and alternating full G4
processes against both pristine code and the same binary with the opt-in off.
Compare process wall *as well as* reported engine elapsed. No benchmark gain
is claimed by this source or its CPU-only tests.
