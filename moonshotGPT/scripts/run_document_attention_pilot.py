"""Prepare, run, and summarize the matched ClimbMix document-attention pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODES = {"unmasked": "flash_varlen", "document_isolated": "flash_varlen_document"}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    result = []
    if not Path(path).exists():
        return result
    for line in Path(path).read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A live writer may have an incomplete final line.
    return result


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def training_args(plan, label):
    root = Path(plan["pilot_dir"])
    return [
        "--loader_kind", "stream", "--data_dir", plan["data_dir"],
        "--tokenizer_name_or_path", "gpt2", "--experiments_dir", str(root / "arms" / label / "runs"),
        "--seed", "42", "--mixed_precision", "bf16", "--micro_batch_size", "2",
        "--total_batch_tokens", "491520", "--seq_len", "1024", "--model_arch", "qwen3",
        "--n_embd", "1280", "--n_head", "20", "--n_layer", "36",
        "--qwen_intermediate_size", "4096", "--qwen_num_key_value_heads", "5", "--qwen_head_dim", "64",
        "--qwen_tie_word_embeddings", "--rope_theta", "1000000", "--use_liger_kernel",
        "--attention_mode", MODES[label], "--num_workers", "0", "--learning_rate", "0.0006",
        "--warmup_iters", "700", "--learning_rate_decay_frac", "0.0", "--optimizer", "muon_pe",
        "--weight_decay", "0.1", "--beta1", "0.9", "--beta2", "0.95", "--muon_lr", "0.02",
        "--muon_momentum", "0.95", "--muon_weight_decay", "0.1", "--muon_ns_steps", "5",
        "--muon_nesterov", "--muon_split_qkv", "--muon_batch_updates", "--grad_clip", "1.0",
        "--max_train_steps", str(plan["steps"]), "--eval_every", "200", "--hellaswag_every", "0",
        "--core_every", "0", "--core_bundle_dir", plan["core_bundle"], "--core_local_files_only",
        "--ewok_every", "1000", "--ewok_batch_size", "4", "--ewok_reductions", "mean",
        "--skip_final_ewok", "--save_every", "500", "--exposure_every", "0",
        "--profile_optimizer_steps", "--debug_trace_data", "--debug_trace_steps", "2",
    ]


def prepare(args):
    require(args.steps >= 1000, "The pilot must include at least 1,000 steps")
    require(len(args.gpus) == len(set(args.gpus)) and len(args.gpus) > 0, "Invalid GPU selection")
    require(491520 % (len(args.gpus) * 2 * 1024) == 0, "GPU count does not divide the fixed global batch")
    pilot = args.output_dir.resolve()
    pilot.mkdir(parents=True, exist_ok=False)
    source = pilot / "source"
    source.mkdir()
    files = subprocess.check_output([
        "rg", "--files", "-g", "*.py", "-g", "!runs/**", "-g", "!data/**", "-g", "!external_models/**",
    ], cwd=ROOT, text=True).splitlines()
    hashes = {}
    for relative in files:
        original, target = ROOT / relative, source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    for name in ["data", "eval_bundle", "ewok_fast_jsonl.zip", "ewok_full_jsonl", "ewok_full_jsonl.zip"]:
        original = ROOT / name
        if original.exists():
            (source / name).symlink_to(original, target_is_directory=original.is_dir())
    write(pilot / "source_sha256.json", hashes)
    full_ewok = ROOT / "ewok_full_jsonl"
    require(full_ewok.is_dir(), "Full EWoK input directory is missing")
    plan = {
        "created_utc": now(), "pilot_dir": str(pilot), "source_dir": str(source),
        "physical_gpus": args.gpus, "world_size": len(args.gpus),
        "steps": args.steps, "tokens_per_step": 491520, "tokens_per_arm": args.steps * 491520,
        "grad_accum_steps": 491520 // (len(args.gpus) * 2 * 1024),
        "micro_batch_size": 2, "sequence_length": 1024, "seed": 42, "parameters": 778114048,
        "modes": MODES, "data_dir": str(ROOT / "data/processed/climbmix_gpt2_10b"),
        "core_bundle": str(ROOT / "eval_bundle"), "ewok_fast": str(ROOT / "ewok_fast_jsonl.zip"),
        "ewok_full": str(full_ewok), "validation_sequences": 1024, "validation_seed": 12345,
        "core_max_per_task": 500, "evaluation_precision": "FP32 benchmarks; BF16 autocast with FP32 weights for validation",
        "training_order": list(MODES), "scheduler": "700-step linear warmup, then cosine to zero at the agreed pilot budget",
    }
    sys.path.insert(0, str(source))
    from research.bos_aligned_proto.training.config import parse_args

    configs = {label: asdict(parse_args(training_args(plan, label))) for label in MODES}
    differences = {key for key in configs["unmasked"] if configs["unmasked"][key] != configs["document_isolated"][key]}
    require(differences == {"attention_mode", "experiments_dir"}, f"Unmatched configurations: {differences}")
    write(pilot / "matched_train_configs.json", configs)
    for label in MODES:
        (pilot / "arms" / label).mkdir(parents=True)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc_per_node", str(len(args.gpus)),
                   str(source / "research/bos_aligned_proto/training/trainer.py"), *training_args(plan, label)]
        write(pilot / "arms" / label / "command.json", command)
    write(pilot / "plan.json", plan)
    write(pilot / "status.json", {"phase": "prepared", "updated_utc": now()})
    print(json.dumps(plan, indent=2), flush=True)


def check_gpus(gpus):
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits",
    ], text=True)
    rows = {int(a): (int(b), int(c)) for a, b, c in (line.split(",") for line in raw.splitlines())}
    for gpu in gpus:
        free, utilization = rows[gpu]
        require(free >= 29000 and utilization <= 10,
                f"Requested GPU {gpu} is busy ({free} MiB free, {utilization}% utilization)")


def run_logged(plan, stage, command, env, training_label=None):
    pilot = Path(plan["pilot_dir"])
    log = pilot / "logs" / f"{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    status = {"phase": stage, "updated_utc": now(), "started_utc": now(), "log": str(log)}
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=plan["source_dir"], env=env,
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        status["child_pid"] = process.pid
        write(pilot / "status.json", status)
        print(f"START {stage} pid={process.pid} log={log}", flush=True)
        try:
            while process.poll() is None:
                status["updated_utc"] = now()
                if training_label:
                    paths = list((pilot / "arms" / training_label).glob("runs/*/scalars.jsonl"))
                    if paths:
                        steps = [row for row in jsonl(paths[0]) if row.get("type") == "scalars"]
                        for row in steps:
                            for key in ["train_loss_opt_step_mean", "grad_norm_l2_preclip", "param_norm_l2"]:
                                require(math.isfinite(float(row[key])), f"Nonfinite {key} at step {row['step']}")
                        if steps:
                            status["step"] = steps[-1]["step"]
                            status["train_loss"] = steps[-1]["train_loss_opt_step_mean"]
                            status["median_step_seconds"] = statistics.median(row["step_wall_ms"] / 1000 for row in steps[-20:])
                            status["arm_remaining_seconds_estimate"] = (plan["steps"] - status["step"]) * status["median_step_seconds"]
                write(pilot / "status.json", status)
                time.sleep(10)
            require(process.returncode == 0, f"Stage {stage} failed with exit {process.returncode}; see {log}")
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    print(f"DONE {stage}", flush=True)


def trace_signature(run):
    rows = []
    for path in sorted((run / "debug_data_traces/from_step0000000").glob("data_trace_rank*.jsonl")):
        rows.extend((row["rank"], row["micro_step"], row["batch_position"], row["sha1"]) for row in jsonl(path))
    return sorted(rows)


def run(args):
    pilot = args.pilot_dir.resolve()
    plan = read(pilot / "plan.json")
    require(read(pilot / "status.json")["phase"] == "prepared", "This pilot has already been started")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, plan["physical_gpus"])),
           "PYTHONPATH": plan["source_dir"], "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1",
           "CORE_DISTRIBUTED": "1", "EWOK_VARIANT": "fast", "EWOK_FAST_SRC": plan["ewok_fast"],
           "EWOK_FULL_SRC": plan["ewok_full"], "NVIDIA_TF32_OVERRIDE": "0"}
    source = Path(plan["source_dir"])
    completed = {}
    try:
        run_logged(plan, "data_validation", [sys.executable, str(source / "scripts/validate_climbmix_gpt2_stream.py"),
                   "--data-dir", plan["data_dir"], "--world-size", str(plan["world_size"]),
                   "--micro-batch-size", "2", "--seq-len", "1024", "--grad-accum-steps", str(plan["grad_accum_steps"]),
                   "--train-steps", str(plan["steps"])], env)
        reference_trace = None
        for label, mode in MODES.items():
            check_gpus(plan["physical_gpus"])
            command = read(pilot / "arms" / label / "command.json")
            run_logged(plan, f"train_{label}", command, env, training_label=label)
            runs = list((pilot / "arms" / label / "runs").iterdir())
            require(len(runs) == 1, f"Expected one trainer run for {label}")
            run_dir = runs[0]
            checkpoint = run_dir / f"ckpt_final_step{plan['steps']:07d}"
            state = read(checkpoint / "trainer_state.json")
            require(state["opt_step"] == plan["steps"] and state["attention_mode"] == mode, "Final checkpoint mismatch")
            require(state["world_size"] == plan["world_size"], "World size changed")
            require(state["tokens_seen_local_total"] * plan["world_size"] == plan["tokens_per_arm"], "Wrong token budget")
            trace = trace_signature(run_dir)
            require(len(trace) == 2 * plan["grad_accum_steps"] * 2 * plan["world_size"], "Incomplete data audit")
            if reference_trace is None:
                reference_trace = trace
            require(trace == reference_trace, "The two training arms received different tokens/order")
            completed[label] = {"checkpoint": str(checkpoint), "run_dir": str(run_dir), "training_finished_utc": now()}
            write(pilot / "completed_training.json", completed)
        evaluation_env = {**env, "CUDA_VISIBLE_DEVICES": str(plan["physical_gpus"][0]),
                          "CORE_DISTRIBUTED": "0", "EWOK_VARIANT": "full", "OMP_NUM_THREADS": "4"}
        comparison = {"models": {label: {"metadata": value} for label, value in completed.items()}}
        write(pilot / "checkpoint_comparison.json", comparison)
        for label, result in completed.items():
            run_logged(plan, f"validation_{label}", [sys.executable, str(source / "scripts/run_document_attention_pilot.py"),
                       "validate", "--checkpoint", result["checkpoint"], "--data-dir", plan["data_dir"],
                       "--output-dir", str(pilot / "evaluation" / label / "validation"),
                       "--sequences", str(plan["validation_sequences"]), "--seed", str(plan["validation_seed"])], evaluation_env)
            run_logged(plan, f"core_{label}", [sys.executable, "-m", "research.bos_aligned_proto.analysis.run_checkpoint_evals",
                       result["checkpoint"], "--tasks", "core", "--output-dir", str(pilot / "evaluation" / label / "core"),
                       "--device", "cuda", "--dtype", "float32", "--local-files-only", "--core-max-per-task", "500",
                       "--core-bundle-dir", plan["core_bundle"], "--core-local-files-only", "--fail-fast"], evaluation_env)
        run_logged(plan, "full_ewok", [sys.executable, str(source / "scripts/evaluate_full_ewok_778m.py"),
                   "--comparison", str(pilot / "checkpoint_comparison.json"), "--output-dir", str(pilot / "evaluation/full_ewok"),
                   "--batch-size", "8"], evaluation_env)
        summarize(pilot)
        write(pilot / "status.json", {"phase": "complete", "updated_utc": now(), "report": str(pilot / "report.txt")})
        print(f"COMPLETE {pilot / 'report.txt'}", flush=True)
    except BaseException as error:
        last_status = read(pilot / "status.json")
        write(pilot / "status.json", {**last_status, "phase": "failed", "failed_stage": last_status.get("phase"),
                                     "updated_utc": now(), "error": str(error), "traceback": traceback.format_exc()})
        raise


def validate(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(ROOT))
    from training_utils.document_attention import attention_forward_kwargs, configure_attention
    from research.bos_aligned_proto.training.liger import apply_liger_kernel_if_requested

    require(torch.cuda.is_available(), "CUDA is required for pilot validation")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    shards = sorted(args.data_dir.glob("val_*.bin"))
    arrays = [np.memmap(path, dtype=np.uint16, mode="r") for path in shards]
    counts = np.array([(len(a) - 1) // 1024 for a in arrays])
    require(len(arrays) > 0 and int(counts.sum()) >= args.sequences > 0, "Insufficient validation blocks")
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]
    indices = np.sort(np.random.default_rng(args.seed).choice(int(counts.sum()), args.sequences, replace=False))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    losses = np.zeros((args.sequences, 2), dtype=np.float64)
    non_bos_losses = np.zeros_like(losses)
    non_bos_counts = np.zeros(args.sequences, dtype=np.int64)
    # Match the training norm/RoPE kernels as well as its FP32-weight/BF16
    # autocast convention. Unpatched Qwen3 RMSNorm can promote queries to FP32.
    apply_liger_kernel_if_requested(use_liger_kernel=True, model_arch="qwen3")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
    ).cuda().eval()
    configure_attention(model, "flash_varlen")
    for first in range(0, args.sequences, args.batch_size):
        blocks = []
        for index in indices[first:first + args.batch_size]:
            shard = int(np.searchsorted(ends, index, side="right"))
            offset = int(index - starts[shard]) * 1024
            blocks.append(np.asarray(arrays[shard][offset:offset + 1025], dtype=np.int64))
        tokens = torch.from_numpy(np.stack(blocks))
        cpu_ids = tokens[:, :-1]
        ids, labels = cpu_ids.cuda(), tokens[:, 1:].cuda()
        selected = labels.ne(50256)
        non_bos_counts[first:first + len(blocks)] = selected.sum(-1).cpu().numpy()
        for view, mode in enumerate(["flash_varlen", "flash_varlen_document"]):
            forward = attention_forward_kwargs(cpu_ids, attention_mode=mode, bos_token_id=50256, device="cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, use_cache=False, **forward).logits
            token_losses = torch.stack([F.cross_entropy(x.float(), y, reduction="none") for x, y in zip(logits, labels)])
            require(torch.isfinite(token_losses).all().item(), "Nonfinite validation loss")
            losses[first:first + len(blocks), view] = token_losses.double().sum(-1).cpu().numpy()
            non_bos_losses[first:first + len(blocks), view] = (token_losses * selected).double().sum(-1).cpu().numpy()
            del logits, token_losses
        if first == 0 or (first + len(blocks)) % 128 == 0 or first + len(blocks) == args.sequences:
            print(f"Validation {first + len(blocks)}/{args.sequences} sequences", flush=True)
    np.savez_compressed(output / "sequence_losses.npz", block_indices=indices, loss_sums=losses,
                        non_bos_loss_sums=non_bos_losses, non_bos_counts=non_bos_counts)
    values = losses.sum(0) / (args.sequences * 1024)
    summary = {"checkpoint": str(args.checkpoint), "sequences": args.sequences, "tokens_per_view": args.sequences * 1024,
               "seed": args.seed, "precision": "FP32 weights, BF16 autocast, Liger kernels, FP32 cross entropy",
               "source_shards": [str(p) for p in shards], "attention_views": ["ordinary_causal", "document_isolated"],
               "mean_loss_nats": values.tolist(), "perplexity": np.exp(values).tolist(),
               "non_bos_target_mean_loss_nats": (non_bos_losses.sum(0) / non_bos_counts.sum()).tolist(),
               "sampling": "uniform nonoverlapping stream blocks without replacement; identical indices for both models"}
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def summarize(pilot):
    import numpy as np

    plan = read(pilot / "plan.json")
    models = {}
    loss_arrays = []
    indices = None
    for label in MODES:
        base = pilot / "evaluation" / label
        validation = read(base / "validation/summary.json")
        arrays = np.load(base / "validation/sequence_losses.npz")
        if indices is None:
            indices = arrays["block_indices"]
        require(np.array_equal(indices, arrays["block_indices"]), "Validation sample changed between arms")
        loss_arrays.append(arrays["loss_sums"] / 1024)
        ewok = read(pilot / "evaluation/full_ewok" / label / "metrics.json")
        core = read(base / "core/core.json")
        models[label] = {"validation": validation, "core_metric": core["core_metric"],
                         "core_task_results": core["results"],
                         "ewok_context_sensitivity": sum(ewok["ewok_context_sensitivity_by_domain"]["average"]) / 2,
                         "ewok_completion_choice": sum(ewok["completion_choice_by_domain"]["average"]) / 2,
                         "ewok_spatial_context_sensitivity": sum(ewok["ewok_context_sensitivity_by_domain"]["spatial-relations"]) / 2}
    difference = loss_arrays[1] - loss_arrays[0]
    draws = np.random.default_rng(42).integers(0, len(difference), size=(2000, len(difference)))
    bootstrap = difference[draws].mean(1)
    result = {"models": models, "training_tokens_per_arm": plan["tokens_per_arm"],
              "masked_minus_unmasked_validation_loss_nats": difference.mean(0).tolist(),
              "paired_sequence_bootstrap_95pct_interval": np.quantile(bootstrap, [.025, .975], axis=0).tolist(),
              "interpretation": "Negative loss differences favor document isolation. Single training seed; pilot evidence only."}
    write(pilot / "comparison.json", result)
    lines = ["ClimbMix Qwen3 778M: document-isolation pilot", "",
             f"Matched seed 42; {plan['steps']:,} steps and {plan['tokens_per_arm']:,} tokens per arm.",
             "Same initialization, data order, global batch, optimizer and schedule; document attention is the intervention.", "",
             f"{'Metric':40s} {'Unmasked':>14s} {'Isolated':>14s}"]
    a, b = models.values()
    for metric, x, y in [
        ("Ordinary causal validation loss (nats)", a["validation"]["mean_loss_nats"][0], b["validation"]["mean_loss_nats"][0]),
        ("Document-isolated validation loss (nats)", a["validation"]["mean_loss_nats"][1], b["validation"]["mean_loss_nats"][1]),
        ("CORE centered aggregate", a["core_metric"], b["core_metric"]),
        ("Full EWoK context sensitivity", a["ewok_context_sensitivity"], b["ewok_context_sensitivity"]),
        ("Full EWoK completion choice", a["ewok_completion_choice"], b["ewok_completion_choice"]),
        ("EWoK spatial context sensitivity", a["ewok_spatial_context_sensitivity"], b["ewok_spatial_context_sensitivity"]),
    ]:
        lines.append(f"{metric:40s} {x:14.6f} {y:14.6f}")
    lines += ["", "Validation: 1,024 sampled 1,024-token blocks, identical for both models; both attention views.",
              "Full EWoK: 4,374 items; FP32 mean continuation likelihood; both scoring conventions.",
              "CORE: up to 500 examples per task; FP32 evaluation; per-task results saved.",
              "Single-seed pilot: training-seed variability is not measured.",
              "Paired sequence bootstrap intervals for validation are in comparison.json."]
    (pilot / "report.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 6, 7])
    prep.add_argument("--steps", type=int, default=2000)
    worker = sub.add_parser("run")
    worker.add_argument("--pilot-dir", type=Path, required=True)
    val = sub.add_parser("validate")
    val.add_argument("--checkpoint", type=Path, required=True)
    val.add_argument("--data-dir", type=Path, required=True)
    val.add_argument("--output-dir", type=Path, required=True)
    val.add_argument("--sequences", type=int, default=1024)
    val.add_argument("--batch-size", type=int, default=2)
    val.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "run":
        run(args)
    else:
        validate(args)


if __name__ == "__main__":
    main()
