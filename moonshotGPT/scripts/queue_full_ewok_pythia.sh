#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$REPO_DIR"
output_dir="${OUTPUT_DIR:-$REPO_DIR/runs/evaluation/full_ewok_pythia_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$output_dir"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" \
  scripts/evaluate_full_ewok_pythia.py \
  --output-dir "$output_dir" \
  --batch-size 2 >> "$output_dir/queue.log" 2>&1
