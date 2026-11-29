#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON="$PYTHON_BIN"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/data/processed/fineweb_edu_10B.incomplete}"
FINAL_DIR="${FINAL_DIR:-$REPO_DIR/data/processed/fineweb_edu_10B}"
RUN_DIR=${RUN_DIR:-$REPO_DIR/runs/data_prep/finewebedu_sample10bt_$(date +%Y%m%d_%H%M%S)}
LOG_FILE="$RUN_DIR/download_and_tokenize.log"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date --iso-8601=seconds)] Preparing official FineWeb-Edu sample-10BT"
echo "repository=$REPO_DIR"
echo "build_dir=$BUILD_DIR"
echo "final_dir=$FINAL_DIR"
echo "dataset=HuggingFaceFW/fineweb-edu"
echo "dataset_config=sample-10BT"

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
    --dataset HuggingFaceFW/fineweb-edu \
    --config sample-10BT \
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
assert meta["dataset"] == "HuggingFaceFW/fineweb-edu"
assert meta["config"] == "sample-10BT"
assert meta["tokenizer"] == "gpt2"
assert meta["dtype"] == "uint16"
assert meta["val_shards"] == 1
assert (root / "val_000000.bin").stat().st_size == 200_000_000
assert len(list(root.glob("train_*.bin"))) >= 1
assert not list(root.glob("*.tmp"))
assert not list(root.glob("*.partial"))
print(f"validated_tokens={meta['"'"'tokens_written_total'"'"']:,}")
print(f"validated_documents={meta['"'"'docs_processed'"'"']:,}")
' "$BUILD_DIR"

mv "$BUILD_DIR" "$FINAL_DIR"
echo "[$(date --iso-8601=seconds)] SUCCESS: official FineWeb-Edu sample-10BT is ready at $FINAL_DIR"
