#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

NANOCHAT_REPO="${NANOCHAT_REPO:?Set NANOCHAT_REPO to a checkout containing nanochat.dataset}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/nanochat}"
DATA_DIR="${DATA_DIR:-$NANOCHAT_BASE_DIR/base_data_climbmix}"
TARGET_TRAIN_SHARDS=${TARGET_TRAIN_SHARDS:-366}
DOWNLOAD_WORKERS=${DOWNLOAD_WORKERS:-8}
CLIMBMIX_DOWNLOAD_LOG=${CLIMBMIX_DOWNLOAD_LOG:-$REPO_DIR/runs/data_prep/climbmix_download_20b/download.log}

mkdir -p "$(dirname "$CLIMBMIX_DOWNLOAD_LOG")"

cd "$NANOCHAT_REPO"
{
  echo "[$(date --iso-8601=seconds)] Resuming ClimbMix source download"
  echo "target_train_shards=$TARGET_TRAIN_SHARDS"
  echo "download_workers=$DOWNLOAD_WORKERS"
  echo "data_dir=$DATA_DIR"
  "$PYTHON_BIN" -m nanochat.dataset \
    --num-files "$TARGET_TRAIN_SHARDS" \
    --num-workers "$DOWNLOAD_WORKERS"
  train_shards=$(find "$DATA_DIR" -maxdepth 1 -type f -name 'shard_*.parquet' ! -name 'shard_06542.parquet' | wc -l)
  echo "[$(date --iso-8601=seconds)] Download finished"
  echo "train_shards_present=$train_shards"
  du -sh "$DATA_DIR"
} 2>&1 | tee -a "$CLIMBMIX_DOWNLOAD_LOG"
