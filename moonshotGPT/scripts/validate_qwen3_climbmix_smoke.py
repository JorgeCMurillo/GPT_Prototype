#!/usr/bin/env python3
"""Validate the 8-GPU ClimbMix smoke run and its resume checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--trace-steps", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=15)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--resume-step", type=int, default=6)
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    require(run_dir.is_dir(), f"run directory missing: {run_dir}")

    checkpoint = run_dir / f"ckpt_final_step{args.resume_step:07d}"
    required_checkpoint_files = {
        "config.json",
        "model.safetensors",
        "optimizer.pt",
        "trainer_state.json",
        "tokenizer.json",
    }
    missing = sorted(name for name in required_checkpoint_files if not (checkpoint / name).is_file())
    require(not missing, f"resumed checkpoint is incomplete: {missing}")
    state = load_json(checkpoint / "trainer_state.json")
    require(int(state.get("opt_step", -1)) == args.resume_step, "resumed checkpoint step mismatch")
    require(
        int(state.get("micro_steps_seen", -1)) == args.resume_step * args.grad_accum_steps,
        "resumed checkpoint micro-step count mismatch",
    )
    require(int(state.get("world_size", -1)) == args.world_size, "checkpoint world size mismatch")

    resume_history = run_dir / "resume_history.jsonl"
    require(resume_history.is_file(), "resume history was not written")
    resume_records = [json.loads(line) for line in resume_history.read_text().splitlines() if line.strip()]
    require(resume_records, "resume history is empty")
    require(int(resume_records[-1].get("resume_step_hint", -1)) == 5, "did not resume from step five")

    scalar_path = run_dir / "scalars.jsonl"
    require(scalar_path.is_file(), "scalar log missing")
    scalars = [json.loads(line) for line in scalar_path.read_text().splitlines() if line.strip()]
    by_step = {int(record["step"]): record for record in scalars if record.get("type") == "scalars"}
    require(set(range(1, args.resume_step + 1)).issubset(by_step), "scalar steps 1..resume-step are incomplete")
    finite_keys = (
        "train_loss_raw_last",
        "train_loss_opt_step_mean",
        "grad_norm_l2_preclip",
        "param_norm_l2",
        "lr_after_step",
    )
    for step in range(1, args.resume_step + 1):
        record = by_step[step]
        for key in finite_keys:
            value = record.get(key)
            require(value is not None and math.isfinite(float(value)), f"non-finite {key} at step {step}: {value}")

    trace_root = run_dir / "debug_data_traces" / "from_step0000000"
    trace_paths = sorted(trace_root.glob("data_trace_rank*.jsonl"))
    require(len(trace_paths) == args.world_size, f"expected {args.world_size} rank traces, found {len(trace_paths)}")
    expected_records_per_rank = args.trace_steps * args.grad_accum_steps * args.micro_batch_size
    windows_by_shard: dict[int, list[tuple[int, int, int]]] = {}
    total_trace_records = 0
    for path in trace_paths:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        require(
            len(records) == expected_records_per_rank,
            f"unexpected record count in {path.name}: {len(records)}",
        )
        total_trace_records += len(records)
        for record in records:
            rank = int(record["rank"])
            shard = int(record["shard_idx"])
            require(shard % args.world_size == rank, f"rank {rank} received shard {shard}")
            # Adjacent input windows share one boundary token. Target ranges do not.
            target_start = int(record["local_start_offset"]) + 1
            target_end = int(record["local_end_offset"])
            windows_by_shard.setdefault(shard, []).append((target_start, target_end, rank))

    for shard, windows in windows_by_shard.items():
        windows.sort()
        for previous, current in zip(windows, windows[1:]):
            require(
                current[0] >= previous[1],
                f"overlapping target windows in shard {shard}: {previous} vs {current}",
            )

    metrics_path = run_dir / "step_metrics.json"
    require(metrics_path.is_file(), "CORE/EWoK step metrics missing")
    metrics = load_json(metrics_path)
    final_core = [m for m in metrics if int(m.get("step", -1)) == args.resume_step and "core" in m]
    final_ewok = [m for m in metrics if int(m.get("step", -1)) == args.resume_step and "eval_official" in m]
    require(final_core, "final CORE result missing at resumed step")
    require(final_ewok, "final EWoK result missing at resumed step")

    peak_memory = max(
        float(record.get("cuda_max_memory_allocated_mb") or 0.0) for record in by_step.values()
    )
    require(peak_memory > 0.0, "peak CUDA memory was not recorded")

    print("Qwen3 ClimbMix smoke/resume validation passed")
    print(f"  run_dir: {run_dir}")
    print(f"  resumed_checkpoint: {checkpoint}")
    print(f"  trace_records: {total_trace_records:,}")
    print(f"  distinct_trace_shards: {len(windows_by_shard)}")
    print(f"  peak_cuda_memory_allocated_mb: {peak_memory:,.1f}")
    print(f"  final_core_score: {final_core[-1]['core'].get('core_metric')}")
    print(f"  final_ewok_official: {final_ewok[-1].get('eval_official')}")


if __name__ == "__main__":
    main()
