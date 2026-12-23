#!/usr/bin/env sh
# Offline CUDA test on bounded synthetic unbounded-coordinate continuations.
# Usage: sh scripts/check-sparse48.sh /path/to/existing/cuda-cmake-build
set -eu
root=$(CDPATH='' cd "$(dirname -- "$0")/.." && pwd)
build=$(CDPATH='' cd "${1:-$root/build}" && pwd)
nvcc=${NVCC:-nvcc}
"$nvcc" -std=c++17 -O3 -arch=sm_75 -DGOLX_HAS_CUDA=1 -I"$root/include" -I"$root/src/cuda" "$root/tests/sparse48/check.cu" "$build/libgolx_lib.a" -Xcompiler=-pthread -o "$build/check-sparse48"
"$build/check-sparse48"
