#!/usr/bin/env bash
set -euo pipefail

# Run every GEMM kernel variant sequentially and capture stdout to disk so
# improvements can be compared later without rerunning the executable.

# where to save per-kernel outputs
OUTDIR=results
mkdir -p "$OUTDIR"

# list of kernel IDs to run
for k in {0..5}; do
  echo ">>> running kernel $k"
  ./build/gemm "$k" 2>&1 | tee "${OUTDIR}/kernel_${k}.log"
done
