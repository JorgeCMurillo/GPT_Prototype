#!/usr/bin/env python3
"""Validate the fixed 20B/100M FineWeb-Edu GPT-2 stream artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train-shards", type=int, default=200)
    parser.add_argument("--train-start-index", type=int, default=1)
    parser.add_argument("--train-shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--val-start-index", type=int, default=0)
    parser.add_argument("--val-shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--grad-accum-steps", type=int, default=30)
    parser.add_argument("--train-steps", type=int, default=40_690)
    parser.add_argument("--tokenizer", default="gpt2")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    require(data_dir.is_dir(), f"data directory not found: {data_dir}")

    meta_path = data_dir / "meta.json"
    require(meta_path.is_file(), f"completion metadata missing: {meta_path}")
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)

    train_paths = [
        data_dir / f"train_{index:06d}.bin"
        for index in range(args.train_start_index, args.train_start_index + args.train_shards)
    ]
    val_paths = [
        data_dir / f"val_{index:06d}.bin"
        for index in range(args.val_start_index, args.val_start_index + args.val_shards)
    ]
    actual_train = sorted(data_dir.glob("train_*.bin"))
    actual_val = sorted(data_dir.glob("val_*.bin"))
    require(actual_train == train_paths, "training shard names/count mismatch")
    require(actual_val == val_paths, "validation shard names/count mismatch")

    expected_train_bytes = 2 * args.train_shard_tokens
    expected_val_bytes = 2 * args.val_shard_tokens
    bad_train = [(path.name, path.stat().st_size) for path in train_paths if path.stat().st_size != expected_train_bytes]
    bad_val = [(path.name, path.stat().st_size) for path in val_paths if path.stat().st_size != expected_val_bytes]
    require(not bad_train, f"training shard size mismatch: {bad_train[:4]}")
    require(not bad_val, f"validation shard size mismatch: {bad_val[:4]}")

    train_tokens = args.train_shards * args.train_shard_tokens
    val_tokens = args.val_shards * args.val_shard_tokens
    require(meta.get("dataset") == "HuggingFaceFW/fineweb-edu", "unexpected dataset in metadata")
    require(meta.get("config") == "sample-100BT", "unexpected dataset config in metadata")
    require(meta.get("dtype") == "uint16", "unexpected token dtype in metadata")
    require(meta.get("tokenizer") == args.tokenizer, "unexpected tokenizer in metadata")
    require(int(meta.get("vocab_size", -1)) == 50_257, "expected GPT-2 vocabulary size 50,257")
    require(int(meta.get("bos_token_id", -1)) == 50_256, "expected GPT-2 BOS/EOT token 50,256")
    require(int(meta.get("tokens_written_total", -1)) == train_tokens + val_tokens, "metadata total token count mismatch")
    require(int(meta.get("train", {}).get("tokens_written", -1)) == train_tokens, "metadata train token count mismatch")
    require(int(meta.get("val", {}).get("tokens_written", -1)) == val_tokens, "metadata validation token count mismatch")
    require(meta.get("completion", {}).get("status") == "validated_shards_metadata_restored", "metadata completion status mismatch")

    temporary_files = sorted(data_dir.glob("*.tmp")) + sorted(data_dir.glob("*.partial"))
    require(not temporary_files, f"temporary output files remain: {temporary_files[:4]}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, local_files_only=True)
    sampled_min = 2**16
    sampled_max = -1
    for path in val_paths + train_paths:
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
        width = min(4096, len(tokens))
        starts = sorted({0, max(0, len(tokens) // 2 - width // 2), max(0, len(tokens) - width)})
        for start in starts:
            sample = np.asarray(tokens[start : start + width], dtype=np.int64)
            sampled_min = min(sampled_min, int(sample.min(initial=2**16)))
            sampled_max = max(sampled_max, int(sample.max(initial=-1)))
            require(int(sample.min(initial=0)) >= 0, f"negative token id sampled in {path}")
            require(int(sample.max(initial=-1)) < tokenizer.vocab_size, f"out-of-vocabulary id sampled in {path}")

    first_val = np.memmap(val_paths[0], dtype=np.uint16, mode="r")
    require(int(first_val[0]) == tokenizer.eos_token_id, "validation stream does not begin with GPT-2 BOS/EOT")
    decoded = tokenizer.decode(np.asarray(first_val[1:257], dtype=np.int64).tolist())
    require(bool(decoded.strip()), "decoded validation sample is empty")

    stride = args.micro_batch_size * args.seq_len
    block_tokens = stride + 1
    blocks_per_shard = 1 + (args.train_shard_tokens - block_tokens) // stride
    rank_capacities = [
        sum(
            blocks_per_shard
            for shard_position in range(args.train_shards)
            if shard_position % args.world_size == rank
        )
        for rank in range(args.world_size)
    ]
    required_microbatches = args.train_steps * args.grad_accum_steps
    require(
        min(rank_capacities) >= required_microbatches,
        "at least one rank cannot complete the requested trained microbatches before replay",
    )
    tokens_consumed = (
        args.train_steps
        * args.world_size
        * args.micro_batch_size
        * args.seq_len
        * args.grad_accum_steps
    )
    require(tokens_consumed <= train_tokens, "requested training token count exceeds artifact")

    print("FineWeb-Edu GPT-2 stream validation passed")
    print(f"  data_dir: {data_dir}")
    print(f"  train_tokens_prepared: {train_tokens:,}")
    print(f"  train_tokens_consumed: {tokens_consumed:,}")
    print(f"  validation_tokens: {val_tokens:,}")
    print(f"  blocks_per_shard: {blocks_per_shard:,}")
    print(f"  rank_microbatch_capacities: {rank_capacities}")
    print(f"  required_microbatches_per_rank: {required_microbatches:,}")
    print(f"  sampled_token_range: [{sampled_min:,}, {sampled_max:,}]")
    print(f"  decoded_validation_sample: {decoded[:300]!r}")


if __name__ == "__main__":
    main()
