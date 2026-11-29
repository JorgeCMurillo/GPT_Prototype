#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/processed/climbmix_gpt2_20b}"
TOKENIZER_SESSION=${TOKENIZER_SESSION:-climbmix_tokenize_20b}
CORE_BUNDLE="${CORE_BUNDLE:-$REPO_DIR/eval_bundle}"
STAMP=$(date +%Y%m%d_%H%M%S)
RUN_ROOT="$REPO_DIR/runs/research/bos_aligned_proto/qwen3_gpt2large_climbmix_20b_ws8_mbs2_production_$STAMP"
RUNS_DIR="$RUN_ROOT/runs"
LOGS_DIR="$RUN_ROOT/logs"

WORLD_SIZE=8
MICRO_BATCH_SIZE=2
SEQ_LEN=1024
GRAD_ACCUM_STEPS=30
TOTAL_BATCH_TOKENS=491520
# The accepted source-exhausted artifact has a partial final shard on rank 7.
# 40,588 steps consume every rank's local stream once without cycling.
MAX_TRAIN_STEPS=40588
MIN_FREE_MB=${MIN_FREE_MB:-30000}
MAX_UTILIZATION=${MAX_UTILIZATION:-20}
MIN_DISK_GIB=${MIN_DISK_GIB:-100}

mkdir -p "$RUNS_DIR" "$LOGS_DIR"
cd "$REPO_DIR"

log() {
  echo "[$(date --iso-8601=seconds)] $*"
}

{
  log "Queued GPT-2-Large-equivalent Qwen3 ClimbMix 20B production run."
  log "Run root: $RUN_ROOT"
  log "Waiting for validated token artifact: $DATA_DIR/meta.json"

  while [[ ! -f "$DATA_DIR/meta.json" ]]; do
    if ! tmux has-session -t "$TOKENIZER_SESSION" 2>/dev/null; then
      log "ERROR: tokenizer session ended without producing the final artifact."
      exit 1
    fi
    log "Tokenizer is still running; checking again in 60 seconds."
    sleep 60
  done

  log "Final token artifact is present. Running the full artifact validator."
  env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    "$PYTHON_BIN" \
    scripts/validate_climbmix_gpt2_stream.py \
      --data-dir "$DATA_DIR" \
      --train-shards 160 \
      --train-shard-tokens 125001729 \
      --val-shards 1 \
      --val-shard-tokens 10000000 \
      --world-size "$WORLD_SIZE" \
      --micro-batch-size "$MICRO_BATCH_SIZE" \
      --seq-len "$SEQ_LEN" \
      --grad-accum-steps "$GRAD_ACCUM_STEPS" \
      --train-steps "$MAX_TRAIN_STEPS" \
      --tokenizer gpt2 \
      --allow-partial-final-train-shard

  available_kb=$(df -Pk "$RUN_ROOT" | awk 'NR == 2 {print $4}')
  required_kb=$((MIN_DISK_GIB * 1024 * 1024))
  if [[ -z "$available_kb" ]] || (( available_kb < required_kb )); then
    log "ERROR: fewer than $MIN_DISK_GIB GiB are available for checkpoints and logs."
    exit 1
  fi
  log "Disk preflight passed: $((available_kb / 1024 / 1024)) GiB available."

  cat > "$RUN_ROOT/run_plan.txt" <<EOF
created_at=$(date --iso-8601=seconds)
physical_gpus=0,1,2,3,4,5,6,7
world_size=$WORLD_SIZE
micro_batch_size=$MICRO_BATCH_SIZE
seq_len=$SEQ_LEN
grad_accum_steps=$GRAD_ACCUM_STEPS
effective_batch_tokens=$TOTAL_BATCH_TOKENS
max_train_steps=$MAX_TRAIN_STEPS
train_tokens_consumed=$((MAX_TRAIN_STEPS * TOTAL_BATCH_TOKENS))
accepted_train_tokens=19993983594
source_exhaustion_shortfall_tokens=6293046
model_arch=qwen3
parameter_count=778114048
n_embd=1280
n_head=20
n_layer=36
qwen_intermediate_size=4096
qwen_num_key_value_heads=5
qwen_head_dim=64
eval_every=200
final_validation=true
core_every=1000
core_max_per_task=500
ewok_variant=fast
ewok_every=1000
ewok_batch_size=2
ewok_reductions=mean
hellaswag_every=0
save_every=4000
save_final_checkpoint=true
checkpoint_retention=all
EOF

  log "Artifact validation passed. Waiting for three safe GPU checks."
  ready_streak=0
  while (( ready_streak < 3 )); do
    mapfile -t gpu_rows < <(
      nvidia-smi \
        --query-gpu=index,memory.free,utilization.gpu \
        --format=csv,noheader,nounits
    )
    ready=1
    if (( ${#gpu_rows[@]} != WORLD_SIZE )); then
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
      log "At least one GPU is busy or below ${MIN_FREE_MB} MiB free; checking again in 60 seconds."
      printf '%s\n' "${gpu_rows[@]}"
      sleep 60
    fi
  done

  MAIN_PORT=$(
    "$PYTHON_BIN" -c \
      "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
  )

  log "GPU gate passed. Launching $MAX_TRAIN_STEPS optimizer steps on all eight GPUs."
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
      --num_processes "$WORLD_SIZE" \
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
      --micro_batch_size "$MICRO_BATCH_SIZE" \
      --total_batch_tokens "$TOTAL_BATCH_TOKENS" \
      --seq_len "$SEQ_LEN" \
      --vocab_size 0 \
      --model_arch qwen3 \
      --n_embd 1280 \
      --n_head 20 \
      --n_layer 36 \
      --qwen_intermediate_size 4096 \
      --qwen_num_key_value_heads 5 \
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
      --max_train_steps "$MAX_TRAIN_STEPS" \
      --eval_every 200 \
      --hellaswag_every 0 \
      --core_every 1000 \
      --core_max_per_task 500 \
      --core_bundle_dir "$CORE_BUNDLE" \
      --core_local_files_only \
      --ewok_every 1000 \
      --ewok_batch_size 2 \
      --ewok_reductions mean \
      --save_every 4000 \
      --exposure_every 0 \
      --profile_optimizer_steps

  log "SUCCESS: ClimbMix 20B training and final evaluations completed."
  log "Run root: $RUN_ROOT"
} 2>&1 | tee -a "$LOGS_DIR/queue_and_train.log"
