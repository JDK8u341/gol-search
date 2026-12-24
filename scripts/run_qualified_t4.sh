#!/bin/sh
# Opt-in profile matching the qualified V15 Colab T4 suite.
# Apply only missing GOLX_* settings; preserve explicit empty/zero/custom overrides.
# Existing capability gates, backend choice, build options and user CUDA_* settings
# remain authoritative. No device queries/prewarm, no benchmark-specific dispatch.
if [ "$#" -eq 0 ]; then
    printf "%s\n" "Usage: $0 <golx-binary> [golx arguments...]" >&2
    exit 2
fi

: "${GOLX_EXPERIMENTAL_OR48=1}"
export GOLX_EXPERIMENTAL_OR48
: "${GOLX_GPU_FIXED_PROBE=1}"
export GOLX_GPU_FIXED_PROBE
: "${GOLX_GPU_FIXED_WIDE=1}"
export GOLX_GPU_FIXED_WIDE
: "${GOLX_GPU_PARK_WAITS=1}"
export GOLX_GPU_PARK_WAITS
: "${GOLX_GPU_PRODUCER_PREFIX=1}"
export GOLX_GPU_PRODUCER_PREFIX
: "${GOLX_GPU_R24_CPU64=1}"
export GOLX_GPU_R24_CPU64
: "${GOLX_GPU_RESIDENT24=192}"
export GOLX_GPU_RESIDENT24
: "${GOLX_GPU_RESIDENT24_ASSIST=1}"
export GOLX_GPU_RESIDENT24_ASSIST
: "${GOLX_GPU_RESIDENT24_PEEL=1}"
export GOLX_GPU_RESIDENT24_PEEL
: "${GOLX_GPU_RESIDENT24_REFILL=1}"
export GOLX_GPU_RESIDENT24_REFILL
: "${GOLX_GPU_RESIDENT24_WAKE=1}"
export GOLX_GPU_RESIDENT24_WAKE
: "${GOLX_GPU_SOUP_FLEET=1}"
export GOLX_GPU_SOUP_FLEET
: "${GOLX_GPU_SOUP_PHASE_ATLAS=1}"
export GOLX_GPU_SOUP_PHASE_ATLAS
: "${GOLX_GPU_SOUP_SPARSE48=1}"
export GOLX_GPU_SOUP_SPARSE48
: "${GOLX_GUN_ADAPTIVE_ROWS=1}"
export GOLX_GUN_ADAPTIVE_ROWS
: "${GOLX_GUN_CLI_SINGLE_QUEUE=1}"
export GOLX_GUN_CLI_SINGLE_QUEUE
: "${GOLX_GUN_COMPACT_MOTION=1}"
export GOLX_GUN_COMPACT_MOTION
: "${GOLX_GUN_FLIGHT=1}"
export GOLX_GUN_FLIGHT
: "${GOLX_GUN_FLIGHT_MIXED=1}"
export GOLX_GUN_FLIGHT_MIXED
: "${GOLX_GUN_REACTION_CP_MEMO=1}"
export GOLX_GUN_REACTION_CP_MEMO
: "${GOLX_GUN_STREAM_SPLICE=1}"
export GOLX_GUN_STREAM_SPLICE
: "${GOLX_GUN_WIDE_WITNESS=1}"
export GOLX_GUN_WIDE_WITNESS
: "${GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES=1}"
export GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES

exec "$@"
