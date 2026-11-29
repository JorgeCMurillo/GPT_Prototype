#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SOURCE_DIR="${SOURCE_DIR:-${NANOCHAT_BASE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/nanochat}/base_data_climbmix}"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/data/processed/climbmix_gpt2_20b.incomplete}"
FINAL_DIR="${FINAL_DIR:-$REPO_DIR/data/processed/climbmix_gpt2_20b}"
RUN_DIR=${RUN_DIR:-$REPO_DIR/runs/data_prep/climbmix_tokenize_20b_$(date +%Y%m%d_%H%M%S)}
LOG_FILE="$RUN_DIR/tokenization.log"

TRAIN_SHARDS=160
TRAIN_SHARD_TOKENS=125001729
VAL_SHARDS=1
VAL_SHARD_TOKENS=10000000
TRAIN_STEPS=40690

mkdir -p "$RUN_DIR"

if [[ -e "$FINAL_DIR" ]]; then
  echo "ERROR: final artifact already exists: $FINAL_DIR" | tee -a "$LOG_FILE"
  exit 1
fi
if [[ -e "$BUILD_DIR" ]]; then
  echo "ERROR: incomplete artifact already exists: $BUILD_DIR" | tee -a "$LOG_FILE"
  exit 1
fi

train_source_shards=$(find "$SOURCE_DIR" -maxdepth 1 -type f -name 'shard_*.parquet' ! -name 'shard_06542.parquet' | wc -l)
if (( train_source_shards < 366 )); then
  echo "ERROR: expected at least 366 training source shards, found $train_source_shards" | tee -a "$LOG_FILE"
  exit 1
fi

{
  echo "[$(date --iso-8601=seconds)] Starting ClimbMix GPT-2 20B tokenization"
  echo "source_dir=$SOURCE_DIR"
  echo "build_dir=$BUILD_DIR"
  echo "final_dir=$FINAL_DIR"
  echo "train_source_shards=$train_source_shards"
  echo "train_output_shards=$TRAIN_SHARDS"
  echo "train_shard_tokens=$TRAIN_SHARD_TOKENS"
  echo "train_tokens=$((TRAIN_SHARDS * TRAIN_SHARD_TOKENS))"
  echo "validation_tokens=$((VAL_SHARDS * VAL_SHARD_TOKENS))"

  cd "$REPO_DIR"
  env \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=true \
    RAYON_NUM_THREADS=16 \
    "$PYTHON_BIN" scripts/prepare_climbmix_gpt2_stream.py \
      --data-dir "$SOURCE_DIR" \
      --out-dir "$BUILD_DIR" \
      --tokenizer gpt2 \
      --batch-docs 2048 \
      --train-shards "$TRAIN_SHARDS" \
      --train-shard-tokens "$TRAIN_SHARD_TOKENS" \
      --val-shards "$VAL_SHARDS" \
      --val-shard-tokens "$VAL_SHARD_TOKENS" \
      --write-queue-shards 1

  env \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    "$PYTHON_BIN" scripts/validate_climbmix_gpt2_stream.py \
      --data-dir "$BUILD_DIR" \
      --train-shards "$TRAIN_SHARDS" \
      --train-shard-tokens "$TRAIN_SHARD_TOKENS" \
      --val-shards "$VAL_SHARDS" \
      --val-shard-tokens "$VAL_SHARD_TOKENS" \
      --world-size 8 \
      --micro-batch-size 2 \
      --seq-len 1024 \
      --grad-accum-steps 30 \
      --train-steps "$TRAIN_STEPS" \
      --tokenizer gpt2

  mv "$BUILD_DIR" "$FINAL_DIR"
  echo "[$(date --iso-8601=seconds)] Tokenization and validation finished"
  echo "artifact=$FINAL_DIR"
} 2>&1 | tee -a "$LOG_FILE"
