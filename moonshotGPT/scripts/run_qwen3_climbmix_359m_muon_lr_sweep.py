#!/usr/bin/env python3
"""Repeat the 359M/10B ClimbMix run at two new Muon learning rates.

The recorded baseline command is reused verbatim apart from --muon_lr and
--experiments_dir. Runs are sequential so each receives the same eight GPUs.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
BASELINE_ROOT = REPO / (
    "runs/research/bos_aligned_proto/"
    "qwen3_climbmix_10b_production_20260817_130657"
)
BASELINE_ROOT = Path(os.environ.get("MOONSHOT_BASELINE_ROOT", BASELINE_ROOT)).expanduser().resolve()
RATES = (0.01, 0.04)
STEPS_TO_COMPARE = (1000, 5000, 10000, 15000, 18000, 20000, 20200)
PYTHON = Path(sys.executable)
TRAINER = REPO / "research/bos_aligned_proto/training/trainer.py"
CONFIG = REPO / "research/bos_aligned_proto/training/config.py"


def run_dir(root: Path) -> Path:
    found = list((root / "runs").glob("*/run_config.json"))
    if len(found) != 1:
        raise RuntimeError(f"Expected one run_config.json in {root}, found {len(found)}")
    return found[0].parent


def baseline_config() -> dict:
    return json.loads((run_dir(BASELINE_ROOT) / "run_config.json").read_text())


def replace_arg(args: list[str], flag: str, value: str) -> list[str]:
    out = args.copy()
    index = out.index(flag)
    out[index + 1] = value
    return out


def find_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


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


def val_curve(root: Path) -> dict[int, float]:
    try:
        scalars = run_dir(root) / "scalars.jsonl"
    except RuntimeError:
        return {}
    if not scalars.exists():
        return {}
    values = {}
    with scalars.open() as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A writer may still be appending its current line.
            if row.get("type") == "val_loss":
                values[int(row["step"])] = float(row["val_loss"])
    return values


def write_report(sweep_root: Path) -> None:
    roots = [("0.02 (existing)", BASELINE_ROOT)] + [
        (f"{rate:.2f}", sweep_root / f"muon_lr_{rate:.2f}") for rate in RATES
    ]
    lines = [
        "# Qwen3 359M ClimbMix 10B: Muon learning-rate sweep",
        "",
        "The baseline uses Muon LR 0.02. New runs reuse its recorded trainer CLI arguments,",
        "changing only `--muon_lr` and `--experiments_dir`. AdamW LR remains 0.0006.",
        "All runs use seed 42, the same 10B ClimbMix shards, and 491,520 tokens per step.",
        "The current trainer has NextLat additions, disabled at their default weight 0.",
        "",
        "| Muon LR | Last measured step | Last validation loss | Best validation loss |",
        "|---:|---:|---:|---:|",
    ]
    curves = {}
    for label, root in roots:
        curve = val_curve(root)
        curves[label] = curve
        if curve:
            last_step = max(curve)
            lines.append(f"| {label} | {last_step:,} | {curve[last_step]:.6f} | {min(curve.values()):.6f} |")
        else:
            lines.append(f"| {label} | pending | pending | pending |")
    lines.extend(["", "Validation loss at matched steps:", "", "| Step | 0.01 | 0.02 baseline | 0.04 |", "|---:|---:|---:|---:|"])
    for step in STEPS_TO_COMPARE:
        cells = [f"{curves[label][step]:.6f}" if step in curves[label] else "—"
                 for label in ("0.01", "0.02 (existing)", "0.04")]
        lines.append(f"| {step:,} | {' | '.join(cells)} |")
    lines.extend(["", "The 20,200-step comparison is the last common baseline evaluation.",
                  "The baseline has no separate validation record at step 20,345.", ""])
    (sweep_root / "report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
    sweep_root = options.sweep_root.expanduser().resolve()
    baseline = baseline_config()
    base_args = baseline["args"]
    if baseline["config"]["muon_lr"] != 0.02 or baseline["config"]["max_train_steps"] != 20345:
        raise RuntimeError("Baseline rate or training horizon differs from the planned comparison")
    if not TRAINER.is_file() or not PYTHON.is_file():
        raise RuntimeError("Trainer or Python environment is unavailable")
    if options.dry_run:
        for rate in RATES:
            args = replace_arg(base_args, "--muon_lr", str(rate))
            args = replace_arg(args, "--experiments_dir", str(sweep_root / f"muon_lr_{rate:.2f}" / "runs"))
            print(f"rate={rate:.2f} args={json.dumps(args)}")
        return
    sweep_root.mkdir(parents=True, exist_ok=True)
    write_report(sweep_root)
    if options.summary_only:
        return
    code_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (TRAINER, CONFIG)}
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "baseline_run_config": str(run_dir(BASELINE_ROOT) / "run_config.json"),
        "baseline_args": base_args,
        "new_muon_lrs": RATES,
        "code_sha256": code_hashes,
    }
    (sweep_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "CORE_DISTRIBUTED": "1",
        "EWOK_VARIANT": "fast", "OMP_NUM_THREADS": "1",
    })
    for rate in RATES:
        for path, digest in code_hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Training code changed during sweep: {path}")
        root = sweep_root / f"muon_lr_{rate:.2f}"
        logs = root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        if list((root / "runs").glob("*/run_config.json")):
            raise RuntimeError(f"Refusing to overwrite existing run in {root}")
        args = replace_arg(base_args, "--muon_lr", str(rate))
        args = replace_arg(args, "--experiments_dir", str(root / "runs"))
        wait_for_gpus()
        command = [str(PYTHON), "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "8",
                   "--num_machines", "1", "--main_process_port", str(find_port()),
                   "--mixed_precision", "no", "--dynamo_backend", "no",
                   "research/bos_aligned_proto/training/trainer.py", *args]
        print(f"Starting Muon LR {rate:.2f}: {' '.join(command)}", flush=True)
        with (logs / "train.log").open("w") as log:
            result = subprocess.run(command, cwd=REPO, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        write_report(sweep_root)
        if result.returncode:
            raise SystemExit(f"Muon LR {rate:.2f} failed with code {result.returncode}; see {logs / 'train.log'}")
        print(f"Finished Muon LR {rate:.2f}", flush=True)
    print(f"Sweep complete: {sweep_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
