#!/usr/bin/env python3
"""Prepare or run two parameter-matched Qwen3 shapes on the baseline 20B stream.

Preparation is the default and does not initialize CUDA or launch training.
Use --smoke-only for the five-step/resume checks, or --run for both checks
followed by the two production runs, sequentially on eight GPUs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
BASELINE_ROOT = REPO / "runs/research/bos_aligned_proto/qwen3_gpt2large_finewebedu_20b_ws8_mbs2_production_20260823_004518"
BASELINE_ROOT = Path(os.environ.get("MOONSHOT_BASELINE_ROOT", BASELINE_ROOT)).expanduser().resolve()
TRAINER = REPO / "research/bos_aligned_proto/training/trainer.py"
WORLD_SIZE = 8
BASELINE_PARAMETERS = 778_114_048
STEPS = 40_690
BATCH_TOKENS = 491_520
VARIANTS = {
    "wider": {"n_layer": 25, "n_embd": 1536, "n_head": 24,
              "qwen_intermediate_size": 4800, "qwen_num_key_value_heads": 6,
              "parameters": 777_692_288},
    "deeper": {"n_layer": 57, "n_embd": 1024, "n_head": 16,
               "qwen_intermediate_size": 3296, "qwen_num_key_value_heads": 4,
               "parameters": 778_153_088},
}
ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false", "CORE_DISTRIBUTED": "1",
    "EWOK_VARIANT": "fast", "OMP_NUM_THREADS": "1",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_arg(args: list[str], flag: str, value) -> list[str]:
    result = args.copy()
    if flag in result:
        result[result.index(flag) + 1] = str(value)
    else:
        result.extend((flag, str(value)))
    return result


def unique_run(root: Path) -> Path:
    found = list((root / "runs").glob("*/run_config.json"))
    require(len(found) == 1, f"Expected one trainer run in {root}; found {len(found)}")
    return found[0].parent


def source_hashes() -> dict[str, str]:
    files = {REPO / "shard_loader.py", REPO / "attention_compat.py", REPO / "runtime_memory.py",
             Path(__file__).resolve(), REPO / "scripts/validate_finewebedu_gpt2_stream.py",
             REPO / "scripts/validate_qwen3_stream_smoke.py"}
    for directory in ("training_utils", "evaluation", "research/bos_aligned_proto/training",
                      "research/bos_aligned_proto/evaluation", "research/bos_aligned_proto/pipeline"):
        files.update((REPO / directory).rglob("*.py"))
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(files)}


def artifact_inventory(data_dir: Path) -> dict:
    return {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in sorted(data_dir.glob("*.bin"))}


def check_frozen_inputs(manifest: dict) -> None:
    require(source_hashes() == manifest["code_sha256"], "Source changed during this experiment")
    require({name: importlib.metadata.version(name) for name in manifest["packages"]} == manifest["packages"],
            "Training packages changed during this experiment")
    data_dir = Path(manifest["baseline_config"]["data_dir"])
    require(artifact_inventory(data_dir) == manifest["data_inventory"] and
            sha256(data_dir / "meta.json") == manifest["data_meta_sha256"],
            "Data changed during this experiment")
    require(sha256(Path(manifest["baseline_run_config"])) == manifest["baseline_run_config_sha256"],
            "Baseline configuration changed during this experiment")
    bundle = Path(manifest["baseline_config"]["core_bundle_dir"])
    require(sha256(bundle / "core.yaml") == manifest["core_yaml_sha256"],
            "CORE task configuration changed during this experiment")


def commands(base_args: list[str], root: Path, name: str) -> dict[str, list[str]]:
    production = base_args.copy()
    for key, value in VARIANTS[name].items():
        if key != "parameters":
            production = set_arg(production, "--" + key, value)
    production = set_arg(production, "--experiments_dir", root / name / "production/runs")
    production = set_arg(production, "--attention_mode", "sdpa")
    production = set_arg(production, "--nextlat_weight", 0.0)
    smoke = set_arg(production, "--experiments_dir", root / name / "smoke/runs")
    for flag, value in (("--max_train_steps", 5), ("--eval_every", 5),
                        ("--core_every", 0), ("--ewok_every", 0), ("--save_every", 0),
                        ("--debug_trace_steps", 2)):
        smoke = set_arg(smoke, flag, value)
    smoke.extend(("--skip_final_ewok", "--debug_trace_data"))
    # Resume from step five, exercising the normal CORE/EWoK final evaluations.
    resume = set_arg(production, "--experiments_dir", root / name / "smoke/runs")
    for flag, value in (("--max_train_steps", 6), ("--eval_every", 1), ("--save_every", 0)):
        resume = set_arg(resume, flag, value)
    return {"production": production, "smoke": smoke, "smoke_resume": resume}


def environment() -> dict[str, str]:
    return {**os.environ, **ENVIRONMENT}


def prepare(root: Path) -> dict:
    # Import only the config/model helpers, never the training entrypoint.
    sys.path.insert(0, str(REPO))
    import torch
    from transformers import AutoModelForCausalLM
    from research.bos_aligned_proto.training.config import parse_args
    from training_utils.model_config import build_causal_lm_config

    baseline_path = unique_run(BASELINE_ROOT) / "run_config.json"
    baseline = read_json(baseline_path)
    base_config = asdict(parse_args(baseline["args"]))
    for key, value in baseline["config"].items():
        require(base_config[key] == value, f"Baseline CLI/default drift in {key}")
    require(base_config["max_train_steps"] == STEPS and base_config["total_batch_tokens"] == BATCH_TOKENS,
            "Baseline token budget changed")
    require(base_config["micro_batch_size"] == 2 and base_config["seq_len"] == 1024,
            "Baseline batch geometry changed")
    require(base_config["model_arch"] == "qwen3" and base_config["optimizer"] == "muon_pe",
            "Expected the Qwen3 Muon baseline")
    require(not base_config["init_from_ckpt"] and not base_config["resume_from_run"],
            "These are from-scratch experiments")
    require(base_config["attention_mode"] == "sdpa" and base_config["nextlat_weight"] == 0,
            "Expected standard SDPA and no auxiliary objective")
    data_dir = Path(base_config["data_dir"])
    bundle = Path(base_config["core_bundle_dir"])
    require((bundle / "core.yaml").is_file(), f"CORE bundle missing: {bundle}")
    root.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    inventory = artifact_inventory(data_dir)
    existing = read_json(root / "manifest.json") if (root / "manifest.json").exists() else None
    if existing:
        require(existing["code_sha256"] == hashes,
                "Source changed after preparation; prepare a new --root to preserve this experiment")
        require(existing["data_inventory"] == inventory and
                existing["data_meta_sha256"] == sha256(data_dir / "meta.json"),
                "The prepared data changed")
    else:
        require(not any(root.iterdir()), f"Refusing to prepare in a nonempty directory: {root}")
    free_gib = shutil.disk_usage(root).free / 1024**3
    # The baseline uses ~6.5 GB per model+optimizer checkpoint. Keep all 11
    # production checkpoints per model and the two smoke checkpoints per shape.
    if not existing:
        require(free_gib >= 180, f"Need 180 GiB free for both runs and smokes; available {free_gib:.1f}")

    validator = [str(PYTHON), str(REPO / "scripts/validate_finewebedu_gpt2_stream.py"),
                 "--data-dir", str(data_dir), "--world-size", "8", "--micro-batch-size", "2",
                 "--seq-len", "1024", "--grad-accum-steps", "30",
                 "--train-steps", str(STEPS), "--tokenizer", "gpt2"]
    result = subprocess.run(validator, cwd=REPO, env=environment(), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f"Data validation failed:\n{result.stdout}")
    print(result.stdout, end="", flush=True)

    models = {}
    for name in ("baseline", *VARIANTS):
        args = baseline["args"] if name == "baseline" else commands(baseline["args"], root, name)["production"]
        cfg = asdict(parse_args(args))
        if name != "baseline":
            changes = {key for key in base_config if cfg[key] != base_config[key]}
            require(changes == {"experiments_dir", *[k for k in VARIANTS[name] if k != "parameters"]},
                    f"Unintended recipe differences for {name}: {changes}")
        config = build_causal_lm_config(
            model_arch="qwen3", vocab_size=50257, bos_token_id=50256,
            eos_token_id=50256, pad_token_id=None, seq_len=cfg["seq_len"],
            n_embd=cfg["n_embd"], n_head=cfg["n_head"], n_layer=cfg["n_layer"],
            qwen_intermediate_size=cfg["qwen_intermediate_size"],
            qwen_num_key_value_heads=cfg["qwen_num_key_value_heads"],
            qwen_head_dim=cfg["qwen_head_dim"], qwen_tie_word_embeddings=True,
            rope_theta=cfg["rope_theta"],
        )
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        count = sum(p.numel() for p in model.parameters())
        expected = BASELINE_PARAMETERS if name == "baseline" else VARIANTS[name]["parameters"]
        require(count == expected and abs(count / BASELINE_PARAMETERS - 1) < 0.001,
                f"Unexpected parameter budget for {name}: {count}")
        # Configs contain integer-keyed maps (id2label). Normalize their JSON
        # representation so a saved plan compares equal on the next invocation.
        models[name] = {"parameters": count, "config": json.loads(model.config.to_json_string(use_diff=False))}
        del model
        print(f"{name}: {count:,} parameters", flush=True)

    packages = {name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "accelerate", "liger-kernel", "triton")}
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(), "root": str(root),
        "baseline_run_config": str(baseline_path), "baseline_run_config_sha256": sha256(baseline_path),
        "baseline_config": baseline["config"], "environment": ENVIRONMENT, "packages": packages,
        "world_size": WORLD_SIZE, "grad_accum_steps": 30, "steps": STEPS,
        "tokens_per_step": BATCH_TOKENS, "tokens_per_model": STEPS * BATCH_TOKENS,
        "minimum_free_gib_at_prepare": 180, "code_sha256": hashes,
        "data_meta_sha256": sha256(data_dir / "meta.json"), "data_inventory": inventory,
        "core_yaml_sha256": sha256(bundle / "core.yaml"), "models": models,
        "commands": {name: commands(baseline["args"], root, name) for name in VARIANTS},
        "execution_order": ["wider smoke+resume", "deeper smoke+resume", "wider production", "deeper production"],
    }
    if existing:
        for key in manifest.keys() - {"created_at"}:
            require(existing[key] == manifest[key], f"Prepared plan changed in {key}; use a new --root")
        return existing
    write_json(root / "manifest.json", manifest)
    (root / "data_validation.log").write_text(result.stdout)
    write_json(root / "baseline_run_config.json", baseline)
    for name in VARIANTS:
        write_json(root / name / "model_config.json", models[name]["config"])
        write_json(root / name / "trainer_args.json", manifest["commands"][name])
    launcher = [str(PYTHON), str(Path(__file__).resolve()), "--root", str(root)]
    for filename, mode in (("launch.sh", "--run"), ("smoke.sh", "--smoke-only")):
        path = root / filename
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\nexec " + shlex.join([*launcher, mode]) + "\n")
        path.chmod(0o755)
    (root / "README.txt").write_text(
        "Qwen3 778M FineWeb-Edu depth/width comparison\n\n"
        "Prepared only. No GPU training is started by preparation.\n"
        "wider: 25 layers, hidden 1536, FFN 4800, 24 Q / 6 KV heads; 777,692,288 parameters.\n"
        "deeper: 57 layers, hidden 1024, FFN 3296, 16 Q / 4 KV heads; 778,153,088 parameters.\n"
        "Both: head_dim 64; tied GPT-2 embeddings; seed 42; BF16 + Liger; standard SDPA.\n"
        "Same original 20B/100M train/validation streams, microbatch 2 per GPU, 8 GPUs,\n"
        "30 accumulation steps, 491,520 tokens/update, 40,690 updates, 19,999,948,800 tokens/model.\n"
        "Muon LR 0.02; auxiliary AdamW LR 0.0006; 700 warmup steps; cosine decay to zero.\n"
        "Validation every 200 steps; CORE and fast EWoK every 1000; checkpoints every 4000 + final.\n\n"
        "Run smoke.sh for smoke checks only, or launch.sh to check both and then train both.\n"
        "launch.sh uses all eight GPUs sequentially; it does not submit both jobs concurrently.\n"
        "Each smoke does 5 updates, saves, resumes to update 6, and validates numerics,\n"
        "data traces, CORE/EWoK, checkpoint geometry, and parameter counts. Production starts fresh.\n"
        "The queue waits for 3 healthy GPU readings (>=30,000 MiB free, <=20% utilization).\n"
        "Logs: wider|deeper/smoke/logs/ and wider|deeper/production/logs/train.log.\n"
        "Progress and completion receipts: status.json, wider|deeper/smoke|production/complete.json.\n"
        "Completed phases are reused. Interrupted phases stop the queue and are not overwritten.\n"
        "Recovery: use trainer_args.json production arguments with --resume_from_run pointing\n"
        "to the interrupted trainer run; preserve its architecture, batch and 40,690-step schedule.\n"
        "Changes to source, packages, baseline settings, or data after preparation stop launch.\n"
        "The old baseline's evaluations can be rerun with current evaluation code for comparison.\n"
        "GPU runtime, memory, and numerical checks remain pending until smoke.sh or launch.sh runs.\n"
    )
    return manifest


def check_checkpoint(root: Path, step: int, name: str) -> Path:
    checkpoint = unique_run(root) / f"ckpt_final_step{step:07d}"
    for filename in ("config.json", "model.safetensors", "optimizer.pt", "trainer_state.json", "tokenizer.json"):
        p = checkpoint / filename
        require(p.is_file() and p.stat().st_size > 0, f"Incomplete checkpoint: {p}")
    state = read_json(checkpoint / "trainer_state.json")
    require(state["opt_step"] == step and state["world_size"] == WORLD_SIZE and
            state["grad_accum_steps"] == 30 and state["micro_batch_size"] == 2 and
            state["seq_len"] == 1024 and state["micro_steps_seen"] == step * 30,
            f"Wrong checkpoint step/geometry: {checkpoint}")
    config = read_json(checkpoint / "config.json")
    fields = {"n_layer": "num_hidden_layers", "n_embd": "hidden_size", "n_head": "num_attention_heads",
              "qwen_intermediate_size": "intermediate_size", "qwen_num_key_value_heads": "num_key_value_heads"}
    require(all(config[field] == VARIANTS[name][key] for key, field in fields.items()),
            f"Wrong saved architecture: {checkpoint}")
    with (checkpoint / "model.safetensors").open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    count = sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__")
    require(count == VARIANTS[name]["parameters"], f"Wrong saved parameter count: {count}")
    return checkpoint


def wait_for_gpus() -> None:
    streak = 0
    while streak < 3:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        rows = [tuple(int(x.strip()) for x in line.split(",")) for line in output.splitlines() if line.strip()]
        ready = len(rows) == WORLD_SIZE and all(index == i and free >= 30_000 and util <= 20
                                                for i, (index, free, util) in enumerate(rows))
        streak = streak + 1 if ready else 0
        print(f"GPU readiness {streak}/3: {rows}", flush=True)
        if streak < 3:
            time.sleep(10 if ready else 60)


def launch(args: list[str], log: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    command = [str(PYTHON), "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "8",
               "--num_machines", "1", "--main_process_port", str(port), "--mixed_precision", "no",
               "--dynamo_backend", "no", str(TRAINER), *args]
    print(shlex.join(command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as handle:
        subprocess.run(command, cwd=REPO, env=environment(), stdout=handle,
                       stderr=subprocess.STDOUT, check=True)


def run_phase(root: Path, manifest: dict, name: str, phase: str) -> None:
    phase_root = root / name / phase
    complete = phase_root / "complete.json"
    final_step = 6 if phase == "smoke" else STEPS
    check_frozen_inputs(manifest)
    if complete.is_file():
        check_checkpoint(phase_root, final_step, name)
        print(f"Reusing completed {name} {phase}", flush=True)
        return
    require(not phase_root.exists() or not any(phase_root.iterdir()),
            f"Interrupted or existing phase: {phase_root}. Refusing to overwrite; see README.txt for recovery.")
    phase_root.mkdir(parents=True, exist_ok=True)
    write_json(root / "status.json", {"variant": name, "phase": phase, "state": "waiting_for_gpus"})
    wait_for_gpus()
    # The queue may wait days. Recheck after waiting, before consuming GPUs.
    check_frozen_inputs(manifest)
    require(shutil.disk_usage(root).free / 1024**3 >= 90, "Need 90 GiB free before starting this phase")
    write_json(root / "status.json", {"variant": name, "phase": phase, "state": "running"})
    args = manifest["commands"][name][phase]
    launch(args, phase_root / "logs" / ("initial_five_steps.log" if phase == "smoke" else "train.log"))
    if phase == "smoke":
        check_checkpoint(phase_root, 5, name)
        check_frozen_inputs(manifest)
        resume = set_arg(manifest["commands"][name]["smoke_resume"], "--resume_from_run", unique_run(phase_root))
        launch(resume, phase_root / "logs/resume_step_six.log")
        command = [str(PYTHON), str(REPO / "scripts/validate_qwen3_stream_smoke.py"),
                   "--run-dir", str(unique_run(phase_root)), "--world-size", "8", "--trace-steps", "2",
                   "--grad-accum-steps", "30", "--micro-batch-size", "2", "--resume-step", "6"]
        with (phase_root / "logs/smoke_validation.log").open("x") as handle:
            subprocess.run(command, cwd=REPO, env=environment(), stdout=handle,
                           stderr=subprocess.STDOUT, check=True)
    checkpoint = check_checkpoint(phase_root, final_step, name)
    write_json(complete, {"completed_at": datetime.now().astimezone().isoformat(),
                          "checkpoint": str(checkpoint), "step": final_step})
    print(f"Completed {name} {phase}: {checkpoint}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "runs/research/bos_aligned_proto" /
                        ("qwen3_778m_finewebedu20b_shape_sweep_" + datetime.now().strftime("%Y%m%d")))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Validate and write the plan; default, no training")
    mode.add_argument("--smoke-only", action="store_true", help="Check both shapes on eight GPUs, including resume")
    mode.add_argument("--run", action="store_true", help="Check both shapes, then train wider and deeper sequentially")
    options = parser.parse_args()
    root = options.root.expanduser().resolve()
    manifest = prepare(root)
    print(f"Prepared: {root}\nTraining tokens per model: {STEPS * BATCH_TOKENS:,}", flush=True)
    if not (options.run or options.smoke_only):
        return
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name in VARIANTS:
                run_phase(root, manifest, name, "smoke")
            if options.run:
                for name in VARIANTS:
                    run_phase(root, manifest, name, "production")
            write_json(root / "status.json", {"state": "complete" if options.run else "smokes_complete"})
        except BaseException as exc:
            status_path = root / "status.json"
            status = read_json(status_path) if status_path.exists() else {}
            write_json(status_path, {**status, "state": "failed", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
