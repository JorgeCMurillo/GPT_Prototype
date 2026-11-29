#!/usr/bin/env python3
"""Build a small GPT-2-tokenized ClimbMix stream artifact for moonshotGPT.

The nanochat downloader stores ClimbMix as text Parquet files. The moonshotGPT
stream loader expects raw uint16 token shards, with one GPT-2 EOT/BOS token at
the start of every document. This script bridges those formats while keeping
nanochat's pinned validation shard separate from the training files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fineweb import (  # noqa: E402
    TokenShardSink,
    atomic_write_bytes,
    build_shard_writer,
    document_tokens_to_uint16,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert nanochat ClimbMix text Parquet files to raw GPT-2 uint16 streams."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--train-pattern", default="shard_*.parquet")
    parser.add_argument("--val-file", default="shard_06542.parquet")
    parser.add_argument("--batch-docs", type=int, default=256)
    parser.add_argument("--train-shards", type=int, default=4)
    parser.add_argument("--train-shard-tokens", type=int, default=30_000_000)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--val-shard-tokens", type=int, default=10_000_000)
    parser.add_argument("--write-queue-shards", type=int, default=1)
    return parser


def validate_args(args: argparse.Namespace) -> tuple[list[Path], Path]:
    if args.batch_docs <= 0:
        raise ValueError("--batch-docs must be positive")
    for name in ("train_shards", "train_shard_tokens", "val_shards", "val_shard_tokens"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.write_queue_shards < 0:
        raise ValueError("--write-queue-shards must be non-negative")

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"ClimbMix data directory does not exist: {data_dir}")

    val_path = data_dir / args.val_file
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation Parquet file does not exist: {val_path}")

    train_paths = sorted(data_dir.glob(args.train_pattern))
    train_paths = [path for path in train_paths if path.resolve() != val_path.resolve()]
    if not train_paths:
        raise FileNotFoundError(
            f"No training Parquet files matched {args.train_pattern!r} under {data_dir}"
        )

    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists():
        existing = list(out_dir.glob("train_*.bin")) + list(out_dir.glob("val_*.bin"))
        if existing or (out_dir / "meta.json").exists():
            raise FileExistsError(
                f"Refusing to overwrite an existing token artifact: {out_dir}"
            )
    return train_paths, val_path


def iter_text_batches(
    paths: Iterable[Path], *, text_field: str, batch_docs: int
) -> Iterable[tuple[Path, list[str]]]:
    for path in paths:
        parquet = pq.ParquetFile(path)
        if text_field not in parquet.schema.names:
            raise KeyError(f"Missing text field {text_field!r} in {path}")
        for record_batch in parquet.iter_batches(
            batch_size=batch_docs,
            columns=[text_field],
            use_threads=True,
        ):
            texts = record_batch.column(0).to_pylist()
            if any(not isinstance(text, str) for text in texts):
                raise TypeError(f"Non-string value found in {text_field!r} in {path}")
            yield path, texts


def write_split(
    *,
    split: str,
    paths: list[Path],
    out_dir: Path,
    tokenizer,
    bos_token_id: int,
    text_field: str,
    batch_docs: int,
    shard_tokens: int,
    num_shards: int,
    write_queue_shards: int,
) -> dict:
    writer = build_shard_writer(write_queue_shards)
    target_tokens = int(shard_tokens) * int(num_shards)
    progress = tqdm(total=target_tokens, unit="tok", desc=f"{split}", dynamic_ncols=True)
    sink = TokenShardSink(
        out_dir=str(out_dir),
        shard_tokens=int(shard_tokens),
        max_shards=int(num_shards),
        val_shards=(int(num_shards) if split == "val" else 0),
        writer=writer,
        on_tokens_written=progress.update,
    )

    docs_read = 0
    source_files_read: list[str] = []
    start = time.time()
    error: BaseException | None = None
    try:
        for source_path, texts in iter_text_batches(
            paths,
            text_field=text_field,
            batch_docs=batch_docs,
        ):
            source_name = source_path.name
            if not source_files_read or source_files_read[-1] != source_name:
                source_files_read.append(source_name)
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            for token_ids in encoded:
                docs_read += 1
                tokens = document_tokens_to_uint16(token_ids, bos_token_id)
                sink.append_raw_tokens(tokens, docs_consumed=docs_read)
                if sink.num_shards_total >= num_shards:
                    break
            if sink.num_shards_total >= num_shards:
                break
        sink.finalize()
        if sink.total_tokens_written != target_tokens:
            raise RuntimeError(
                f"Source exhausted before {split} target: "
                f"wrote {sink.total_tokens_written:,} of {target_tokens:,} tokens"
            )
    except BaseException as exc:
        error = exc
        raise
    finally:
        progress.close()
        try:
            writer.close()
        except BaseException:
            if error is None:
                raise

    elapsed = time.time() - start
    return {
        "split": split,
        "num_shards": int(num_shards),
        "shard_tokens": int(shard_tokens),
        "tokens_written": int(sink.total_tokens_written),
        "docs_read": int(docs_read),
        "source_files_read": source_files_read,
        "elapsed_seconds": float(elapsed),
        "throughput_tokens_per_sec": float(target_tokens / max(elapsed, 1e-9)),
    }


def main() -> None:
    args = build_parser().parse_args()
    train_paths, val_path = validate_args(args)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise RuntimeError(f"Tokenizer {args.tokenizer!r} has no EOS token")
    bos_token_id = int(tokenizer.eos_token_id)
    if tokenizer.vocab_size >= 2**16:
        raise ValueError("Tokenizer vocabulary does not fit in uint16")

    val_result = write_split(
        split="val",
        paths=[val_path],
        out_dir=out_dir,
        tokenizer=tokenizer,
        bos_token_id=bos_token_id,
        text_field=args.text_field,
        batch_docs=args.batch_docs,
        shard_tokens=args.val_shard_tokens,
        num_shards=args.val_shards,
        write_queue_shards=args.write_queue_shards,
    )
    train_result = write_split(
        split="train",
        paths=train_paths,
        out_dir=out_dir,
        tokenizer=tokenizer,
        bos_token_id=bos_token_id,
        text_field=args.text_field,
        batch_docs=args.batch_docs,
        shard_tokens=args.train_shard_tokens,
        num_shards=args.train_shards,
        write_queue_shards=args.write_queue_shards,
    )

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "nanochat/ClimbMix",
        "source_data_dir": str(args.data_dir.expanduser().resolve()),
        "tokenizer": args.tokenizer,
        "use_fast": True,
        "vocab_size": int(tokenizer.vocab_size),
        "dtype": "uint16",
        "bos_token_id": bos_token_id,
        "eos_token_id": bos_token_id,
        "bos_is_eos": True,
        "doc_format": "[BOS] + gpt2_bpe(text)",
        "train": train_result,
        "val": val_result,
        "tokens_written_total": int(
            train_result["tokens_written"] + val_result["tokens_written"]
        ),
        "notes": (
            "The validation split comes only from nanochat's pinned shard_06542.parquet; "
            "that file is explicitly excluded from the training inputs. The final source "
            "document may be truncated at the requested token budget."
        ),
    }
    atomic_write_bytes(
        str(out_dir / "meta.json"),
        json.dumps(meta, indent=2, sort_keys=True).encode("utf-8"),
    )
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
