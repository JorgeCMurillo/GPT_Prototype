#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON="$PYTHON_BIN"
DATASET_ID=HuggingFaceFW/fineweb
DATASET_CONFIG=sample-10BT
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/data/processed/fineweb_raw_10B.incomplete}"
FINAL_DIR="${FINAL_DIR:-$REPO_DIR/data/processed/fineweb_raw_10B}"
RUN_DIR=${RUN_DIR:-$REPO_DIR/runs/data_prep/fineweb_raw_10B_$(date +%Y%m%d_%H%M%S)}
LOG_FILE="$RUN_DIR/download_and_tokenize.log"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date --iso-8601=seconds)] Preparing official raw FineWeb sample-10BT"
echo "artifact_name=fineweb_raw_10B"
echo "repository=$REPO_DIR"
echo "build_dir=$BUILD_DIR"
echo "final_dir=$FINAL_DIR"
echo "dataset=$DATASET_ID"
echo "dataset_config=$DATASET_CONFIG"
echo "tokenizer=gpt2"

if [[ -e "$FINAL_DIR" ]]; then
  echo "ERROR: final output already exists: $FINAL_DIR" >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"

resume_args=()
if [[ ! -f "$BUILD_DIR/meta.json" ]]; then
  latest_state=""
  if [[ -d "$BUILD_DIR/.resume_state" ]]; then
    latest_state=$(find "$BUILD_DIR/.resume_state" -maxdepth 1 -type f -name 'state_*.json' -printf '%f\n' | sort | tail -n 1)
  fi
  if [[ -n "$latest_state" ]]; then
    resume_shard=${latest_state#state_}
    resume_shard=${resume_shard%.json}
    resume_shard=$((10#$resume_shard))
    resume_args=(--resume_from_shard "$resume_shard")
    echo "Resuming from completed shard $resume_shard"
  fi

  cd "$REPO_DIR"
  "$PYTHON" fineweb.py \
    --dataset "$DATASET_ID" \
    --config "$DATASET_CONFIG" \
    --split train \
    --text_field text \
    --tokenizer gpt2 \
    --out_dir "$BUILD_DIR" \
    --batch_docs 256 \
    --shard_tokens 100000000 \
    --val_shards 1 \
    --prefetch_batches 4 \
    --write_queue_shards 1 \
    "${resume_args[@]}"
fi

"$PYTHON" -c '
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
meta = json.loads((root / "meta.json").read_text())

assert meta["dataset"] == "HuggingFaceFW/fineweb", meta["dataset"]
assert meta["config"] == "sample-10BT", meta["config"]
assert meta["split"] == "train", meta["split"]
assert meta["text_field"] == "text", meta["text_field"]
assert meta["tokenizer"] == "gpt2", meta["tokenizer"]
assert meta["use_fast"] is True
assert meta["dtype"] == "uint16", meta["dtype"]
assert meta["bos_token_id"] == 50256
assert meta["eos_token_id"] == 50256
assert meta["shard_tokens"] == 100_000_000
assert meta["val_shards"] == 1

tokens = int(meta["tokens_written_total"])
assert 9_000_000_000 <= tokens <= 11_000_000_000, tokens

val_shards = sorted(root.glob("val_*.bin"))
train_shards = sorted(root.glob("train_*.bin"))
all_shards = val_shards + train_shards
assert [p.name for p in val_shards] == ["val_000000.bin"]
assert len(train_shards) >= 90, len(train_shards)
assert len(all_shards) == int(meta["num_shards_total"])
assert sum(p.stat().st_size for p in all_shards) == tokens * 2
assert all(p.stat().st_size == 200_000_000 for p in all_shards[:-1])
assert 0 < all_shards[-1].stat().st_size <= 200_000_000
assert not list(root.glob("*.tmp"))
assert not list(root.glob("*.partial"))

print(f"validated_source={meta['"'"'dataset'"'"']}:{meta['"'"'config'"'"']}")
print(f"validated_tokens={tokens:,}")
print(f"validated_documents={meta['"'"'docs_processed'"'"']:,}")
print(f"validated_shards={len(all_shards):,}")
' "$BUILD_DIR"

mv "$BUILD_DIR" "$FINAL_DIR"
echo "[$(date --iso-8601=seconds)] SUCCESS: raw FineWeb sample-10BT is ready at $FINAL_DIR"
