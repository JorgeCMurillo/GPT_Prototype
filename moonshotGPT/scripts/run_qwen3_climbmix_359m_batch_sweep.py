#!/usr/bin/env python3
"""Run token-matched 2x-global-batch ClimbMix 10B comparisons, sequentially."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
BASELINE_ROOT = REPO / "runs/research/bos_aligned_proto/qwen3_climbmix_10b_production_20260817_130657"
HALF_LR_ROOT = REPO / "runs/research/bos_aligned_proto/qwen3_climbmix_359m_muon_lr_sweep_20260928/muon_lr_0.01"
SWEEP_ROOT = REPO / "runs/research/bos_aligned_proto/qwen3_climbmix_359m_batch_sweep_20261002"
BASELINE_ROOT = Path(os.environ.get("MOONSHOT_BASELINE_ROOT", BASELINE_ROOT)).expanduser().resolve()
HALF_LR_ROOT = Path(os.environ.get("MOONSHOT_HALF_LR_ROOT", HALF_LR_ROOT)).expanduser().resolve()
SWEEP_ROOT = Path(os.environ.get("MOONSHOT_SWEEP_ROOT", SWEEP_ROOT)).expanduser().resolve()
PYTHON = Path(sys.executable)
TRAINER = REPO / "research/bos_aligned_proto/training/trainer.py"
CONFIG = REPO / "research/bos_aligned_proto/training/config.py"
RATES = (0.02, 0.01)  # Larger batch at the baseline LR first.
OLD_TOKENS_PER_STEP = 491_520
NEW_TOKENS_PER_STEP = 983_040
NEW_STEPS = 10_172  # 9,999,482,880 tokens; 491,520 below the original run.
MATCHED_NEW_STEPS = (500, 2500, 5000, 7500, 9000, 10000, 10100)


def run_dir(root: Path) -> Path:
    found = list((root / "runs").glob("*/run_config.json"))
    if len(found) != 1:
        raise RuntimeError(f"Expected one run_config.json in {root}, found {len(found)}")
    return found[0].parent


def replace_arg(args: list[str], flag: str, value: str) -> list[str]:
    out = args.copy()
    index = out.index(flag)
    out[index + 1] = value
    return out


def training_args(base_args: list[str], rate: float, root: Path) -> list[str]:
    args = base_args.copy()
    changes = {
        "--experiments_dir": str(root / "runs"),
        "--total_batch_tokens": str(NEW_TOKENS_PER_STEP),
        "--max_train_steps": str(NEW_STEPS),
        "--warmup_iters": "350",
        "--eval_every": "100",
        "--core_every": "500",
        "--ewok_every": "500",
        "--save_every": "2000",
        "--muon_lr": f"{rate:.2f}",
    }
    for flag, value in changes.items():
        args = replace_arg(args, flag, value)
    return args


def val_curve(root: Path) -> dict[int, float]:
    try:
        path = run_dir(root) / "scalars.jsonl"
    except RuntimeError:
        return {}
    if not path.exists():
        return {}
    curve = {}
    for line in path.open():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == "val_loss":
            curve[int(row["step"])] = float(row["val_loss"])
    return curve


def write_report() -> None:
    roots = {
        "old_0.02": BASELINE_ROOT,
        "old_0.01": HALF_LR_ROOT,
        "new_0.02": SWEEP_ROOT / "batch_2x_muon_lr_0.02",
        "new_0.01": SWEEP_ROOT / "batch_2x_muon_lr_0.01",
    }
    curves = {name: val_curve(root) for name, root in roots.items()}
    lines = [
        "# Qwen3 359M ClimbMix 10B: effective-batch comparison", "",
        "The original 491,520-token batch is compared with a 983,040-token batch",
        "at Muon learning rates 0.02 and 0.01. AdamW LR stays 0.0006. All",
        "runs use the same seed, model, ClimbMix token stream, sequence length,",
        "eight GPUs, and per-GPU microbatch. The larger batch doubles gradient",
        "accumulation from 15 to 30. The new 10,172-step runs process",
        "9,999,482,880 tokens, 491,520 fewer than the original 20,345-step runs.",
        "Warmup, validation, CORE, EWoK, and checkpoint intervals are halved",
        "in optimizer steps to align them by token count.", "",
        "| Global batch | Muon LR | Last validation step | Last loss | Best loss |",
        "|---:|---:|---:|---:|---:|",
    ]
    for name, label, rate in (
        ("old_0.02", "491,520", "0.02"),
        ("old_0.01", "491,520", "0.01"),
        ("new_0.02", "983,040", "0.02"),
        ("new_0.01", "983,040", "0.01"),
    ):
        curve = curves[name]
        if curve:
            step = max(curve)
            lines.append(f"| {label} | {rate} | {step:,} | {curve[step]:.6f} | {min(curve.values()):.6f} |")
        else:
            lines.append(f"| {label} | {rate} | pending | pending | pending |")
    lines += ["", "Validation loss at approximately matched tokens:", "",
              "| Tokens | Original 0.02 | Original 0.01 | 2x batch 0.02 | 2x batch 0.01 |",
              "|---:|---:|---:|---:|---:|"]
    for new_step in MATCHED_NEW_STEPS:
        old_step = 2 * new_step
        values = [
            curves["old_0.02"].get(old_step), curves["old_0.01"].get(old_step),
            curves["new_0.02"].get(new_step), curves["new_0.01"].get(new_step),
        ]
        cells = [f"{value:.6f}" if value is not None else "—" for value in values]
        lines.append(f"| {old_step * OLD_TOKENS_PER_STEP:,} | {' | '.join(cells)} |")
    lines.append("")
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    (SWEEP_ROOT / "report.md").write_text("\n".join(lines))


def wait_for_gpus() -> None:
    ready_streak = 0
    while ready_streak < 3:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        rows = [tuple(int(part.strip()) for part in line.split(",")) for line in output.splitlines()]
        ready = len(rows) == 8 and all(
            index == expected and free >= 20_000 and utilization <= 20
            for expected, (index, free, utilization) in enumerate(rows)
        )
        ready_streak = ready_streak + 1 if ready else 0
        print(f"GPU readiness: {ready_streak}/3", flush=True)
        if ready_streak < 3:
            time.sleep(10 if ready else 60)


def find_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
    baseline_path = run_dir(BASELINE_ROOT) / "run_config.json"
    baseline = json.loads(baseline_path.read_text())
    config = baseline["config"]
    if config["muon_lr"] != 0.02 or config["total_batch_tokens"] != OLD_TOKENS_PER_STEP or config["max_train_steps"] != 20345:
        raise RuntimeError("The baseline does not match the planned sweep")
    if NEW_TOKENS_PER_STEP != 2 * OLD_TOKENS_PER_STEP or NEW_STEPS != math.floor(20345 / 2):
        raise RuntimeError("New token budget does not match the baseline")
    if not TRAINER.is_file() or not CONFIG.is_file() or not PYTHON.is_file():
        raise RuntimeError("Trainer or Python environment is missing")
    base_args = baseline["args"]
    if options.dry_run:
        for rate in RATES:
            root = SWEEP_ROOT / f"batch_2x_muon_lr_{rate:.2f}"
            print(json.dumps({"rate": rate, "args": training_args(base_args, rate, root)}))
        return
    write_report()
    if options.summary_only:
        return
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (TRAINER, CONFIG)}
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "baseline_run_config": str(baseline_path),
        "original_half_lr_run": str(run_dir(HALF_LR_ROOT)),
        "baseline_args": base_args,
        "new_effective_batch_tokens": NEW_TOKENS_PER_STEP,
        "new_steps": NEW_STEPS,
        "new_muon_lrs": RATES,
        "code_sha256": hashes,
    }
    (SWEEP_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "CORE_DISTRIBUTED": "1",
        "EWOK_VARIANT": "fast", "OMP_NUM_THREADS": "1",
    })
    for rate in RATES:
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
            raise RuntimeError("Training code changed during the sweep")
        root = SWEEP_ROOT / f"batch_2x_muon_lr_{rate:.2f}"
        logs = root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        if list((root / "runs").glob("*/run_config.json")):
            raise RuntimeError(f"Refusing to overwrite an existing run in {root}")
        args = training_args(base_args, rate, root)
        wait_for_gpus()
        command = [str(PYTHON), "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "8",
                   "--num_machines", "1", "--main_process_port", str(find_port()),
                   "--mixed_precision", "no", "--dynamo_backend", "no",
                   str(TRAINER), *args]
        print(f"Starting 2x batch Muon LR {rate:.2f}: {' '.join(command)}", flush=True)
        with (logs / "train.log").open("w") as log:
            result = subprocess.run(command, cwd=REPO, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        write_report()
        if result.returncode:
            raise SystemExit(f"2x batch Muon LR {rate:.2f} failed with code {result.returncode}; see {logs / 'train.log'}")
        print(f"Finished 2x batch Muon LR {rate:.2f}", flush=True)
    print(f"Sweep complete: {SWEEP_ROOT / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
