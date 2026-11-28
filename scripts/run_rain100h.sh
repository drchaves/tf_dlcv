#!/usr/bin/env bash
# Reproduce the 9-variant ablation suite on Rain100H (Heavy Rain)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

PY="${PYTHON_BIN:-python}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PY}" -u run_experiments.py \
  --data-root datasets/Rain100H \
  --subset-size 640 \
  --epochs 20 \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --lambdas 0.05 0.10 \
  --amp

"${PY}" -u plot_results.py
