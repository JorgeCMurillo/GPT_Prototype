#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/processed/climbmix_gpt2_10b}"
CORE_BUNDLE="${CORE_BUNDLE:-$REPO_DIR/eval_bundle}"
STAMP=$(date +%Y%m%d_%H%M%S)
RUN_ROOT="$REPO_DIR/runs/research/bos_aligned_proto/qwen3_climbmix_10b_production_$STAMP"
RUNS_DIR="$RUN_ROOT/runs"
LOGS_DIR="$RUN_ROOT/logs"
MIN_FREE_MB=20000
MAX_UTILIZATION=${MAX_UTILIZATION:-20}

mkdir -p "$RUNS_DIR" "$LOGS_DIR"
cd "$REPO_DIR"

log() {
  echo "[$(date --iso-8601=seconds)] $*"
}

log "Production run root: $RUN_ROOT"
log "Validating the completed 10B-token ClimbMix stream."
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$PYTHON_BIN" scripts/validate_climbmix_gpt2_stream.py \
    --data-dir "$DATA_DIR" \
    --train-shards 80 \
    --train-shard-tokens 125001729 \
    --val-shards 1 \
    --val-shard-tokens 10000000 \
    --world-size 8 \
    --micro-batch-size 4 \
    --seq-len 1024 \
    --grad-accum-steps 15 \
    --train-steps 20345 \
  2>&1 | tee "$LOGS_DIR/artifact_validation.log"

available_kb=$(df -Pk "$RUN_ROOT" | awk 'NR == 2 {print $4}')
if [[ -z "$available_kb" ]] || (( available_kb < 30 * 1024 * 1024 )); then
  log "ERROR: fewer than 30 GiB are available for training artifacts and checkpoints."
  exit 1
fi

log "Artifact validation passed. Waiting for three safe checks on all eight GPUs."
ready_streak=0
while (( ready_streak < 3 )); do
  mapfile -t gpu_rows < <(
    nvidia-smi \
      --query-gpu=index,memory.free,utilization.gpu \
      --format=csv,noheader,nounits
  )
  ready=1
  if (( ${#gpu_rows[@]} != 8 )); then
    ready=0
  else
    for row in "${gpu_rows[@]}"; do
      IFS=',' read -r gpu_index free_mb utilization <<< "$row"
      gpu_index=${gpu_index// /}
      free_mb=${free_mb// /}
      utilization=${utilization// /}
      if (( gpu_index < 0 || gpu_index > 7 || free_mb < MIN_FREE_MB || utilization > MAX_UTILIZATION )); then
        ready=0
      fi
    done
  fi

  if (( ready == 1 )); then
    ready_streak=$((ready_streak + 1))
    log "GPU readiness check $ready_streak/3 passed."
    if (( ready_streak < 3 )); then
      sleep 10
    fi
  else
    ready_streak=0
    log "GPUs are busy or below ${MIN_FREE_MB} MiB free; checking again in 60 seconds."
    printf '%s\n' "${gpu_rows[@]}"
    sleep 60
  fi
done

MAIN_PORT=$(
  "$PYTHON_BIN" -c \
    "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
)

log "GPU gate passed. Launching the fresh 20,345-step production run."
env \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false \
  CORE_DISTRIBUTED=1 \
  EWOK_VARIANT=fast \
  OMP_NUM_THREADS=1 \
  "$PYTHON_BIN" -m accelerate.commands.launch launch \
    --multi_gpu \
    --num_processes 8 \
    --num_machines 1 \
    --main_process_port "$MAIN_PORT" \
    --mixed_precision no \
    --dynamo_backend no \
    research/bos_aligned_proto/training/trainer.py \
    --loader_kind stream \
    --data_dir "$DATA_DIR" \
    --tokenizer_name_or_path gpt2 \
    --experiments_dir "$RUNS_DIR" \
    --seed 42 \
    --mixed_precision bf16 \
    --micro_batch_size 4 \
    --total_batch_tokens 491520 \
    --seq_len 1024 \
    --vocab_size 0 \
    --model_arch qwen3 \
    --n_embd 1024 \
    --n_head 16 \
    --n_layer 24 \
    --qwen_intermediate_size 3152 \
    --qwen_num_key_value_heads 8 \
    --qwen_head_dim 64 \
    --qwen_tie_word_embeddings \
    --rope_theta 1000000 \
    --use_liger_kernel \
    --num_workers 0 \
    --learning_rate 0.0006 \
    --warmup_iters 700 \
    --learning_rate_decay_frac 0.0 \
    --optimizer muon_pe \
    --weight_decay 0.1 \
    --beta1 0.9 \
    --beta2 0.95 \
    --muon_lr 0.02 \
    --muon_momentum 0.95 \
    --muon_weight_decay 0.1 \
    --muon_ns_steps 5 \
    --muon_nesterov \
    --muon_split_qkv \
    --muon_batch_updates \
    --grad_clip 1.0 \
    --max_train_steps 20345 \
    --eval_every 200 \
    --hellaswag_every 0 \
    --core_every 1000 \
    --core_max_per_task 500 \
    --core_bundle_dir "$CORE_BUNDLE" \
    --core_local_files_only \
    --ewok_every 1000 \
    --ewok_batch_size 4 \
    --ewok_reductions mean \
    --save_every 4000 \
    --exposure_every 0 \
    --profile_optimizer_steps \
  2>&1 | tee "$LOGS_DIR/train.log"

log "SUCCESS: the 20,345-step ClimbMix production run and final evaluations completed."
log "Run root: $RUN_ROOT"
