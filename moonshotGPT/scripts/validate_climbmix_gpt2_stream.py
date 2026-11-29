#!/usr/bin/env python3
"""Validate the GPT-2 token stream used by the ClimbMix production runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train-shards", type=int, default=80)
    parser.add_argument("--train-shard-tokens", type=int, default=125_001_729)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--val-shard-tokens", type=int, default=10_000_000)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--grad-accum-steps", type=int, default=15)
    parser.add_argument("--train-steps", type=int, default=20_345)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument(
        "--allow-partial-final-train-shard",
        action="store_true",
        help=(
            "Accept a shorter final training shard while requiring every earlier "
            "training shard to have --train-shard-tokens tokens."
        ),
    )
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    require(data_dir.is_dir(), f"data directory not found: {data_dir}")

    meta_path = data_dir / "meta.json"
    require(meta_path.is_file(), f"completion marker missing: {meta_path}")
    with meta_path.open() as handle:
        meta = json.load(handle)

    train_paths = sorted(data_dir.glob("train_*.bin"))
    val_paths = sorted(data_dir.glob("val_*.bin"))
    expected_train_names = [f"train_{i:06d}.bin" for i in range(args.train_shards)]
    expected_val_names = [f"val_{i:06d}.bin" for i in range(args.val_shards)]
    require([p.name for p in train_paths] == expected_train_names, "training shard names/count mismatch")
    require([p.name for p in val_paths] == expected_val_names, "validation shard names/count mismatch")

    train_bytes = 2 * args.train_shard_tokens
    val_bytes = 2 * args.val_shard_tokens
    if args.allow_partial_final_train_shard:
        bad_train_sizes = [
            (p.name, p.stat().st_size)
            for p in train_paths[:-1]
            if p.stat().st_size != train_bytes
        ]
        final_train_bytes = train_paths[-1].stat().st_size
        require(
            0 < final_train_bytes <= train_bytes and final_train_bytes % 2 == 0,
            f"invalid partial final training shard size: {final_train_bytes}",
        )
    else:
        bad_train_sizes = [
            (p.name, p.stat().st_size)
            for p in train_paths
            if p.stat().st_size != train_bytes
        ]
    bad_val_sizes = [(p.name, p.stat().st_size) for p in val_paths if p.stat().st_size != val_bytes]
    require(not bad_train_sizes, f"training shard size mismatch: {bad_train_sizes[:4]}")
    require(not bad_val_sizes, f"validation shard size mismatch: {bad_val_sizes[:4]}")

    actual_train_shard_tokens = [p.stat().st_size // 2 for p in train_paths]
    expected_train_tokens = sum(actual_train_shard_tokens)
    expected_val_tokens = args.val_shards * args.val_shard_tokens
    require(meta.get("dtype") == "uint16", f"unexpected dtype: {meta.get('dtype')!r}")
    require(meta.get("tokenizer") == args.tokenizer, f"unexpected tokenizer: {meta.get('tokenizer')!r}")
    require(int(meta.get("vocab_size", -1)) == 50_257, "expected GPT-2 vocabulary size 50,257")
    require(int(meta.get("bos_token_id", -1)) == 50_256, "expected GPT-2 EOT/BOS id 50,256")
    require(int(meta["train"]["tokens_written"]) == expected_train_tokens, "meta train token count mismatch")
    require(int(meta["val"]["tokens_written"]) == expected_val_tokens, "meta validation token count mismatch")
    require(
        int(meta["tokens_written_total"]) == expected_train_tokens + expected_val_tokens,
        "meta total token count mismatch",
    )
    require(
        "shard_06542.parquet" not in set(meta["train"].get("source_files_read", [])),
        "pinned validation parquet leaked into training sources",
    )
    require(
        meta["val"].get("source_files_read") == ["shard_06542.parquet"],
        "validation source is not the pinned shard",
    )

    temporary_files = sorted(data_dir.glob("*.tmp")) + sorted(data_dir.glob("*.partial"))
    require(not temporary_files, f"temporary output files remain: {temporary_files}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, local_files_only=True)
    sampled_max = -1
    for path in train_paths + val_paths:
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
        n = len(tokens)
        sample_width = min(4096, n)
        starts = sorted({0, max(0, n // 2 - sample_width // 2), max(0, n - sample_width)})
        for start in starts:
            sample = np.asarray(tokens[start : start + sample_width], dtype=np.int64)
            sampled_max = max(sampled_max, int(sample.max(initial=-1)))
            require(int(sample.max(initial=-1)) < tokenizer.vocab_size, f"out-of-vocabulary id sampled in {path}")

    first_train = np.memmap(train_paths[0], dtype=np.uint16, mode="r")
    first_val = np.memmap(val_paths[0], dtype=np.uint16, mode="r")
    require(int(first_train[0]) == tokenizer.eos_token_id, "training stream does not begin with BOS/EOT")
    require(int(first_val[0]) == tokenizer.eos_token_id, "validation stream does not begin with BOS/EOT")
    decoded = tokenizer.decode(np.asarray(first_train[1:257], dtype=np.int64).tolist())
    require(bool(decoded.strip()), "decoded training sample is empty")

    stride = args.micro_batch_size * args.seq_len
    blocks_per_shard = [(tokens - 1) // stride for tokens in actual_train_shard_tokens]
    required_microbatches = args.train_steps * args.grad_accum_steps
    rank_capacities = []
    for rank in range(args.world_size):
        rank_capacities.append(
            sum(
                blocks
                for shard_idx, blocks in enumerate(blocks_per_shard)
                if shard_idx % args.world_size == rank
            )
        )
    require(
        min(rank_capacities) >= required_microbatches + 1,
        "at least one rank cannot finish the run without cycling the stream",
    )

    actual_tokens = args.train_steps * args.world_size * args.micro_batch_size * args.seq_len * args.grad_accum_steps
    print("ClimbMix GPT-2 stream validation passed")
    print(f"  data_dir: {data_dir}")
    print(f"  train_tokens_prepared: {expected_train_tokens:,}")
    print(f"  train_tokens_consumed: {actual_tokens:,}")
    print(f"  validation_tokens: {expected_val_tokens:,}")
    print(f"  blocks_per_shard_min: {min(blocks_per_shard):,}")
    print(f"  blocks_per_shard_max: {max(blocks_per_shard):,}")
    print(f"  rank_microbatch_capacities: {rank_capacities}")
    print(f"  required_microbatches_per_rank: {required_microbatches:,}")
    print(f"  sampled_max_token_id: {sampled_max:,}")
    print(f"  decoded_sample: {decoded[:300]!r}")


if __name__ == "__main__":
    main()
