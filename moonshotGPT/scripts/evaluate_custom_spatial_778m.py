#!/usr/bin/env python3
"""Evaluate a local causal-LM checkpoint on the custom synthetic spatial set."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.bos_aligned_proto.spatial_synth.synthetic_spatial_eval import (
    evaluate_synthetic_spatial,
    generate_synthetic_spatial_eval_items,
)


def _jsonl_bytes(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--n-per-tier", type=int, default=300)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()
    if args.n_per_tier <= 0 or args.batch_size <= 0:
        parser.error("--n-per-tier and --batch-size must be positive")
    if not args.prepare_only and (args.checkpoint is None or not args.name):
        parser.error("--checkpoint and --name are required for evaluation")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    items = generate_synthetic_spatial_eval_items(
        n_per_tier=args.n_per_tier, seed=args.seed, template_preset="v4"
    )
    dataset_bytes = _jsonl_bytes(item.to_row() for item in items)
    dataset_path = output_dir / "dataset.jsonl"
    if dataset_path.exists():
        if dataset_path.read_bytes() != dataset_bytes:
            raise RuntimeError(f"Existing dataset differs from the requested seed/count: {dataset_path}")
    elif args.prepare_only:
        dataset_path.write_bytes(dataset_bytes)
    else:
        raise FileNotFoundError(f"Prepare the dataset first: {dataset_path}")
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    print(f"dataset={dataset_path} items={len(items)} sha256={dataset_sha256}", flush=True)
    if args.prepare_only:
        return

    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Model weights not found: {checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 778M evaluation")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=dtype, local_files_only=True
    ).to("cuda")
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"model={args.name} parameters={params:,} device={torch.cuda.get_device_name(0)}", flush=True)
    summary, records = evaluate_synthetic_spatial(
        model=model,
        tokenizer=tokenizer,
        items=items,
        batch_size=args.batch_size,
        score_reduction="mean",
    )
    run_dir = output_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "items.jsonl").write_bytes(_jsonl_bytes(records))
    payload = {
        "name": args.name,
        "checkpoint": str(checkpoint),
        "parameters": params,
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "n_per_tier": args.n_per_tier,
        "seed": args.seed,
        "template_preset": "v4",
        "score_reduction": "mean",
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "seconds": time.monotonic() - start,
        "summary": summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"model={args.name} overall={summary['overall']} seconds={payload['seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
