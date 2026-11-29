#!/usr/bin/env python3
"""Finalize a source-exhausted ClimbMix stream with one partial final shard."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-data-dir", type=Path, required=True)
    parser.add_argument("--train-shards", type=int, required=True)
    parser.add_argument("--train-shard-tokens", type=int, required=True)
    parser.add_argument("--val-shards", type=int, required=True)
    parser.add_argument("--val-shard-tokens", type=int, required=True)
    parser.add_argument("--val-source-file", default="shard_06542.parquet")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def token_count(path: Path) -> int:
    size = path.stat().st_size
    require(size > 0 and size % 2 == 0, f"invalid uint16 shard size: {path} ({size})")
    return size // 2


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    source_data_dir = args.source_data_dir.expanduser().resolve()
    require(data_dir.is_dir(), f"data directory not found: {data_dir}")
    require(source_data_dir.is_dir(), f"source directory not found: {source_data_dir}")

    meta_path = data_dir / "meta.json"
    require(not meta_path.exists(), f"refusing to replace existing metadata: {meta_path}")

    train_paths = sorted(data_dir.glob("train_*.bin"))
    val_paths = sorted(data_dir.glob("val_*.bin"))
    expected_train_names = [f"train_{i:06d}.bin" for i in range(args.train_shards)]
    expected_val_names = [f"val_{i:06d}.bin" for i in range(args.val_shards)]
    require([path.name for path in train_paths] == expected_train_names, "training shard names/count mismatch")
    require([path.name for path in val_paths] == expected_val_names, "validation shard names/count mismatch")

    train_tokens_by_shard = [token_count(path) for path in train_paths]
    val_tokens_by_shard = [token_count(path) for path in val_paths]
    require(
        all(tokens == args.train_shard_tokens for tokens in train_tokens_by_shard[:-1]),
        "a non-final training shard is not full",
    )
    require(
        0 < train_tokens_by_shard[-1] < args.train_shard_tokens,
        "the final training shard is not partial",
    )
    require(
        all(tokens == args.val_shard_tokens for tokens in val_tokens_by_shard),
        "validation shard size mismatch",
    )

    target_train_tokens = args.train_shards * args.train_shard_tokens
    actual_train_tokens = sum(train_tokens_by_shard)
    source_paths = sorted(source_data_dir.glob("shard_*.parquet"))
    train_source_names = [
        path.name for path in source_paths if path.name != args.val_source_file
    ]
    require(train_source_names, "no training source Parquet files found")
    require(
        (source_data_dir / args.val_source_file).is_file(),
        f"validation source file not found: {args.val_source_file}",
    )

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "nanochat/ClimbMix",
        "source_data_dir": str(source_data_dir),
        "tokenizer": "gpt2",
        "use_fast": True,
        "vocab_size": 50_257,
        "dtype": "uint16",
        "bos_token_id": 50_256,
        "eos_token_id": 50_256,
        "bos_is_eos": True,
        "doc_format": "[BOS] + gpt2_bpe(text)",
        "train": {
            "split": "train",
            "num_shards": args.train_shards,
            "shard_tokens": args.train_shard_tokens,
            "tokens_written": actual_train_tokens,
            "source_files_read": train_source_names,
            "partial_final_shard": True,
            "final_shard_tokens": train_tokens_by_shard[-1],
            "target_tokens": target_train_tokens,
            "source_exhaustion_shortfall_tokens": target_train_tokens - actual_train_tokens,
        },
        "val": {
            "split": "val",
            "num_shards": args.val_shards,
            "shard_tokens": args.val_shard_tokens,
            "tokens_written": sum(val_tokens_by_shard),
            "source_files_read": [args.val_source_file],
        },
        "tokens_written_total": actual_train_tokens + sum(val_tokens_by_shard),
        "recovery": {
            "kind": "accepted_source_exhaustion",
            "original_target_train_tokens": target_train_tokens,
            "accepted_train_tokens": actual_train_tokens,
            "shortfall_tokens": target_train_tokens - actual_train_tokens,
        },
        "notes": (
            "The source corpus ended slightly before the nominal 20B target. All complete "
            "training shards and the partial final shard were retained. The production step "
            "count must be capped so no distributed rank cycles its local stream. The validation "
            "split comes only from nanochat's pinned shard_06542.parquet, which is excluded from "
            "the training inputs."
        ),
    }

    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(meta_path)
    print(json.dumps(meta["recovery"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
