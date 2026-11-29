#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/processed/climbmix_gpt2_10b}"
CORE_BUNDLE="${CORE_BUNDLE:-$REPO_DIR/eval_bundle}"
PHYSICAL_GPUS=${PHYSICAL_GPUS:-4,5,6,7}
WORLD_SIZE=${WORLD_SIZE:-4}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-3}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-40}
TOTAL_BATCH_TOKENS=${TOTAL_BATCH_TOKENS:-491520}
STAMP=$(date +%Y%m%d_%H%M%S)
SMOKE_LABEL=${SMOKE_LABEL:-qwen3_gpt2large_climbmix_ws${WORLD_SIZE}_mbs${MICRO_BATCH_SIZE}_smoke_resume}
SMOKE_ROOT="$REPO_DIR/runs/research/bos_aligned_proto/${SMOKE_LABEL}_$STAMP"
RUNS_DIR="$SMOKE_ROOT/runs"
LOGS_DIR="$SMOKE_ROOT/logs"
MIN_FREE_MB=${MIN_FREE_MB:-30000}
MAX_UTILIZATION=${MAX_UTILIZATION:-10}
READINESS_CHECKS=${READINESS_CHECKS:-3}

mkdir -p "$RUNS_DIR" "$LOGS_DIR"
cd "$REPO_DIR"

log() {
  echo "[$(date --iso-8601=seconds)] $*"
}

log "Qwen3 GPT-2-Large-equivalent smoke root: $SMOKE_ROOT"
log "Physical GPUs: $PHYSICAL_GPUS"
log "World size: $WORLD_SIZE; microbatch: $MICRO_BATCH_SIZE; grad accumulation: $GRAD_ACCUM_STEPS"

if [[ ! -f "$DATA_DIR/meta.json" ]]; then
  log "ERROR: missing tokenized ClimbMix artifact: $DATA_DIR/meta.json"
  exit 1
fi

log "Validating the ClimbMix stream for the requested batch geometry."
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$PYTHON_BIN" scripts/validate_climbmix_gpt2_stream.py \
    --data-dir "$DATA_DIR" \
    --train-shards 80 \
    --train-shard-tokens 125001729 \
    --val-shards 1 \
    --val-shard-tokens 10000000 \
    --world-size "$WORLD_SIZE" \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --seq-len 1024 \
    --grad-accum-steps "$GRAD_ACCUM_STEPS" \
    --train-steps 6 \
  2>&1 | tee "$LOGS_DIR/artifact_validation.log"

log "Waiting for $READINESS_CHECKS safe reading(s) from physical GPUs $PHYSICAL_GPUS."
ready_streak=0
IFS=',' read -ra requested_gpu_indices <<< "$PHYSICAL_GPUS"
while (( ready_streak < READINESS_CHECKS )); do
  mapfile -t gpu_rows < <(
    nvidia-smi \
      --query-gpu=index,memory.free,utilization.gpu \
      --format=csv,noheader,nounits
  )
  ready=1
  selected=0
  for requested_gpu in "${requested_gpu_indices[@]}"; do
    requested_gpu=${requested_gpu// /}
    found=0
    for row in "${gpu_rows[@]}"; do
      IFS=',' read -r gpu_index free_mb utilization <<< "$row"
      gpu_index=${gpu_index// /}
      free_mb=${free_mb// /}
      utilization=${utilization// /}
      if (( gpu_index == requested_gpu )); then
        found=1
        selected=$((selected + 1))
        if (( free_mb < MIN_FREE_MB || utilization > MAX_UTILIZATION )); then
          ready=0
        fi
        break
      fi
    done
    if (( found == 0 )); then
      ready=0
    fi
  done
  if (( selected != WORLD_SIZE )); then
    ready=0
  fi

  if (( ready == 1 )); then
    ready_streak=$((ready_streak + 1))
    log "GPU $PHYSICAL_GPUS readiness check $ready_streak/$READINESS_CHECKS passed."
    if (( ready_streak < READINESS_CHECKS )); then
      sleep 10
    fi
  else
    ready_streak=0
    log "At least one requested GPU is busy or below ${MIN_FREE_MB} MiB free; retrying in 60 seconds."
    printf '%s\n' "${gpu_rows[@]}"
    sleep 60
  fi
done

cat > "$SMOKE_ROOT/smoke_config.txt" <<EOF
created_at=$(date --iso-8601=seconds)
physical_gpus=$PHYSICAL_GPUS
world_size=$WORLD_SIZE
micro_batch_size=$MICRO_BATCH_SIZE
grad_accum_steps=$GRAD_ACCUM_STEPS
total_batch_tokens=$TOTAL_BATCH_TOKENS
model_arch=qwen3
expected_parameter_count=778114048
n_embd=1280
n_head=20
n_layer=36
qwen_intermediate_size=4096
qwen_num_key_value_heads=5
qwen_head_dim=64
EOF

COMMON_ARGS=(
  research/bos_aligned_proto/training/trainer.py
  --loader_kind stream
  --data_dir "$DATA_DIR"
  --tokenizer_name_or_path gpt2
  --experiments_dir "$RUNS_DIR"
  --seed 42
  --mixed_precision bf16
  --micro_batch_size "$MICRO_BATCH_SIZE"
  --total_batch_tokens "$TOTAL_BATCH_TOKENS"
  --seq_len 1024
  --vocab_size 0
  --model_arch qwen3
  --n_embd 1280
  --n_head 20
  --n_layer 36
  --qwen_intermediate_size 4096
  --qwen_num_key_value_heads 5
  --qwen_head_dim 64
  --qwen_tie_word_embeddings
  --rope_theta 1000000
  --use_liger_kernel
  --num_workers 0
  --learning_rate 0.0006
  --warmup_iters 700
  --learning_rate_decay_frac 0.0
  --optimizer muon_pe
  --weight_decay 0.1
  --beta1 0.9
  --beta2 0.95
  --muon_lr 0.02
  --muon_momentum 0.95
  --muon_weight_decay 0.1
  --muon_ns_steps 5
  --muon_nesterov
  --muon_split_qkv
  --muon_batch_updates
  --grad_clip 1.0
  --hellaswag_every 0
  --save_every 0
  --exposure_every 0
  --profile_optimizer_steps
)

free_port() {
  "$PYTHON_BIN" -c \
    "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
}

log "Starting five optimizer steps on physical GPUs $PHYSICAL_GPUS."
MAIN_PORT=$(free_port)
env \
  CUDA_VISIBLE_DEVICES="$PHYSICAL_GPUS" \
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
    "${COMMON_ARGS[@]}" \
    --max_train_steps 5 \
    --eval_every 5 \
    --core_every 0 \
    --ewok_every 0 \
    --skip_final_ewok \
    --debug_trace_data \
    --debug_trace_steps 2 \
  2>&1 | tee "$LOGS_DIR/initial_five_steps.log"

mapfile -t run_dirs < <(find "$RUNS_DIR" -mindepth 1 -maxdepth 1 -type d -print)
if (( ${#run_dirs[@]} != 1 )); then
  log "ERROR: expected exactly one trainer run directory, found ${#run_dirs[@]}"
  printf '%s\n' "${run_dirs[@]}"
  exit 1
fi
RUN_DIR=${run_dirs[0]}
STEP5_CKPT="$RUN_DIR/ckpt_final_step0000005"
for required_file in config.json model.safetensors optimizer.pt trainer_state.json tokenizer.json; do
  if [[ ! -s "$STEP5_CKPT/$required_file" ]]; then
    log "ERROR: step-five checkpoint is missing $required_file"
    exit 1
  fi
done

log "Five-step checkpoint is complete. Resuming for optimizer step six."
MAIN_PORT=$(free_port)
env \
  CUDA_VISIBLE_DEVICES="$PHYSICAL_GPUS" \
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
    "${COMMON_ARGS[@]}" \
    --max_train_steps 6 \
    --resume_from_run "$RUN_DIR" \
    --eval_every 1 \
    --core_every 1000 \
    --core_max_per_task 500 \
    --core_bundle_dir "$CORE_BUNDLE" \
    --core_local_files_only \
    --ewok_every 1000 \
    --ewok_batch_size "$MICRO_BATCH_SIZE" \
    --ewok_reductions mean \
  2>&1 | tee "$LOGS_DIR/resume_step_six.log"

log "Validating traces, numerics, evaluations, memory metrics, and resumed checkpoint state."
"$PYTHON_BIN" scripts/validate_qwen3_climbmix_smoke.py \
    --run-dir "$RUN_DIR" \
    --world-size "$WORLD_SIZE" \
    --trace-steps 2 \
    --grad-accum-steps "$GRAD_ACCUM_STEPS" \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --resume-step 6 \
  2>&1 | tee "$LOGS_DIR/smoke_validation.log"

log "SUCCESS: GPT-2-Large-equivalent Qwen3 smoke and checkpoint resume passed on GPUs $PHYSICAL_GPUS."
log "Run directory: $RUN_DIR"
