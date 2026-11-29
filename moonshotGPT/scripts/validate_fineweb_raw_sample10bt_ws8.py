#!/usr/bin/env python3
"""Validate the balanced raw FineWeb sample-10BT training artifact."""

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
    parser.add_argument("--val-tokens", type=int, default=100_000_000)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--grad-accum-steps", type=int, default=15)
    parser.add_argument("--train-steps", type=int, default=20_345)
    parser.add_argument("--tokenizer", default="gpt2")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    require(data_dir.is_dir(), f"data directory not found: {data_dir}")
    with (data_dir / "meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)

    train_paths = sorted(data_dir.glob("train_*.bin"))
    val_paths = sorted(data_dir.glob("val_*.bin"))
    require(
        [path.name for path in train_paths]
        == [f"train_{index:06d}.bin" for index in range(args.train_shards)],
        "training shard names/count mismatch",
    )
    require([path.name for path in val_paths] == ["val_000000.bin"], "validation shard mismatch")
    require(not list(data_dir.glob("*.tmp")), "temporary output files remain")
    require(not list(data_dir.glob("*.partial")), "partial output files remain")

    require(all(path.stat().st_size % 2 == 0 for path in train_paths + val_paths), "odd shard byte size")
    train_counts = [path.stat().st_size // 2 for path in train_paths]
    val_tokens = val_paths[0].stat().st_size // 2
    require(meta.get("dataset") == "HuggingFaceFW/fineweb", "unexpected dataset")
    require(meta.get("config") == "sample-10BT", "unexpected dataset config")
    require(meta.get("dtype") == "uint16", "unexpected token dtype")
    require(meta.get("tokenizer") == args.tokenizer, "unexpected tokenizer")
    require(int(meta.get("vocab_size", -1)) == 50_257, "unexpected vocabulary size")
    require(int(meta.get("bos_token_id", -1)) == 50_256, "unexpected BOS/EOT token")
    require(int(meta["train"]["tokens_written"]) == sum(train_counts), "training token metadata mismatch")
    require(int(meta["val"]["tokens_written"]) == val_tokens == args.val_tokens, "validation token mismatch")
    require(int(meta["tokens_written_total"]) == sum(train_counts) + val_tokens, "total token metadata mismatch")
    require(meta.get("repack", {}).get("token_stream_preserved") is True, "stream preservation is not recorded")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, local_files_only=True)
    sampled_max = -1
    for path in train_paths + val_paths:
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
        width = min(4096, len(tokens))
        starts = sorted({0, max(0, len(tokens) // 2 - width // 2), max(0, len(tokens) - width)})
        for start in starts:
            sample = np.asarray(tokens[start : start + width], dtype=np.int64)
            sampled_max = max(sampled_max, int(sample.max(initial=-1)))
            require(int(sample.max(initial=-1)) < tokenizer.vocab_size, f"out-of-vocabulary token in {path}")

    first_val = np.memmap(val_paths[0], dtype=np.uint16, mode="r")
    first_train = np.memmap(train_paths[0], dtype=np.uint16, mode="r")
    require(
        bool(np.any(first_train[:4096] == tokenizer.eos_token_id)),
        "no BOS/EOT document boundary found in the initial training sample",
    )
    # The source writer fills fixed-size shards from one continuous document
    # stream. Since shard zero is validation, the training stream begins at the
    # exact next token, which can legitimately be in the middle of a document.
    require(int(first_val[0]) == tokenizer.eos_token_id, "validation stream does not begin with BOS/EOT")
    decoded = tokenizer.decode(np.asarray(first_val[1:257], dtype=np.int64).tolist())
    require(bool(decoded.strip()), "decoded validation sample is empty")

    stride = args.micro_batch_size * args.seq_len
    blocks = [(tokens - 1) // stride for tokens in train_counts]
    capacities = [
        sum(blocks[index] for index in range(rank, len(blocks), args.world_size))
        for rank in range(args.world_size)
    ]
    required_microbatches = args.train_steps * args.grad_accum_steps
    require(min(capacities) >= required_microbatches + 1, "a rank would replay before training completes")
    consumed = args.train_steps * args.world_size * stride * args.grad_accum_steps
    require(consumed <= sum(train_counts), "requested training tokens exceed the artifact")

    print("Raw FineWeb sample-10BT balanced stream validation passed")
    print(f"  data_dir: {data_dir}")
    print(f"  training_tokens_prepared: {sum(train_counts):,}")
    print(f"  training_tokens_consumed: {consumed:,}")
    print(f"  unused_training_tail: {sum(train_counts) - consumed:,}")
    print(f"  validation_tokens: {val_tokens:,}")
    print(f"  train_shard_tokens: [{min(train_counts):,}, {max(train_counts):,}]")
    print(f"  rank_microbatch_capacities: {capacities}")
    print(f"  required_microbatches_per_rank: {required_microbatches:,}")
    print(f"  sampled_max_token_id: {sampled_max:,}")
    print(f"  decoded_validation_sample: {decoded[:300]!r}")


if __name__ == "__main__":
    main()
