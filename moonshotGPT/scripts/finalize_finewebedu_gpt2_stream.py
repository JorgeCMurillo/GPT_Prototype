#!/usr/bin/env python3
"""Restore completion metadata for an already-written FineWeb-Edu token stream.

This script is intentionally offline and metadata-only. It verifies the shard
layout and the final resume record before atomically creating ``meta.json``. It
never reads from Hugging Face and never modifies any ``.bin`` shard.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--config", default="sample-100BT")
    parser.add_argument("--dataset-revision", default=DEFAULT_REVISION)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--train-shards", type=int, default=200)
    parser.add_argument("--train-start-index", type=int, default=1)
    parser.add_argument("--train-shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--val-start-index", type=int, default=0)
    parser.add_argument("--val-shard-tokens", type=int, default=100_000_000)
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    require(data_dir.is_dir(), f"data directory not found: {data_dir}")

    meta_path = data_dir / "meta.json"
    require(not meta_path.exists(), f"refusing to overwrite existing metadata: {meta_path}")

    train_names = [
        f"train_{index:06d}.bin"
        for index in range(args.train_start_index, args.train_start_index + args.train_shards)
    ]
    val_names = [
        f"val_{index:06d}.bin"
        for index in range(args.val_start_index, args.val_start_index + args.val_shards)
    ]
    expected_names = set(train_names + val_names)
    actual_names = {path.name for path in data_dir.glob("*.bin")}
    require(actual_names == expected_names, "token shard names/count do not match the requested layout")

    train_bytes = 2 * args.train_shard_tokens
    val_bytes = 2 * args.val_shard_tokens
    bad_train = [name for name in train_names if (data_dir / name).stat().st_size != train_bytes]
    bad_val = [name for name in val_names if (data_dir / name).stat().st_size != val_bytes]
    require(not bad_train, f"training shard size mismatch: {bad_train[:4]}")
    require(not bad_val, f"validation shard size mismatch: {bad_val[:4]}")

    temporary_files = sorted(data_dir.glob("*.tmp")) + sorted(data_dir.glob("*.partial"))
    require(not temporary_files, f"temporary shard files remain: {temporary_files[:4]}")

    total_shards = args.train_shards + args.val_shards
    resume_path = data_dir / ".resume_state" / f"state_{total_shards:06d}.json"
    require(resume_path.is_file(), f"final resume state not found: {resume_path}")
    resume = load_json(resume_path)
    expected_resume_fields = {
        "next_shard_idx": total_shards,
        "dataset": args.dataset,
        "config": args.config,
        "split": "train",
        "text_field": "text",
        "tokenizer": args.tokenizer,
        "shard_tokens": args.train_shard_tokens,
        "val_shards": args.val_shards,
    }
    for key, expected in expected_resume_fields.items():
        require(resume.get(key) == expected, f"resume state {key!r} mismatch: {resume.get(key)!r}")

    train_tokens = args.train_shards * args.train_shard_tokens
    val_tokens = args.val_shards * args.val_shard_tokens
    finalized_utc = datetime.now(timezone.utc).isoformat()
    payload = {
        "created_utc": resume.get("created_utc"),
        "finalized_utc": finalized_utc,
        "dataset": args.dataset,
        "config": args.config,
        "dataset_revision": args.dataset_revision,
        "split": "train",
        "text_field": "text",
        "tokenizer": args.tokenizer,
        "use_fast": True,
        "vocab_size": 50_257,
        "dtype": "uint16",
        "bos_token_id": 50_256,
        "eos_token_id": 50_256,
        "bos_is_eos": True,
        "doc_format": "[BOS] + gpt2_bpe(text)",
        "shard_tokens": args.train_shard_tokens,
        "max_shards": total_shards,
        "val_shards": args.val_shards,
        "num_shards_total": total_shards,
        "tokens_written_total": train_tokens + val_tokens,
        "docs_processed": int(resume["docs_consumed"]),
        "train": {
            "num_shards": args.train_shards,
            "start_index": args.train_start_index,
            "shard_tokens": args.train_shard_tokens,
            "tokens_written": train_tokens,
        },
        "val": {
            "num_shards": args.val_shards,
            "start_index": args.val_start_index,
            "shard_tokens": args.val_shard_tokens,
            "tokens_written": val_tokens,
        },
        "completion": {
            "status": "validated_shards_metadata_restored",
            "method": "restored_from_final_resume_state",
            "resume_state": str(resume_path),
            "pending_source_tokens_after_cap": int(resume.get("pending_tokens_count", 0)),
        },
        "notes": (
            "Raw .bin shards contain 1D uint16 GPT-2 token streams with one BOS/EOT token "
            "prepended per source document. The artifact contains 20B training tokens and "
            "100M validation tokens. Metadata restoration did not modify shard bytes or "
            "access the network."
        ),
    }
    atomic_write_json(meta_path, payload)

    print("FineWeb-Edu metadata restoration complete")
    print(f"  data_dir: {data_dir}")
    print(f"  metadata: {meta_path}")
    print(f"  train_tokens: {train_tokens:,}")
    print(f"  validation_tokens: {val_tokens:,}")
    print(f"  source_documents_consumed: {int(resume['docs_consumed']):,}")


if __name__ == "__main__":
    main()
