#!/usr/bin/env python3
"""Repack raw FineWeb sample-10BT for balanced eight-GPU stream training.

The source artifact has 103 training shards, including a short final shard.
The streaming loader assigns whole shards round-robin across ranks, so the
source layout would make rank 7 replay data before a 10B-token run completes.
This utility preserves the exact concatenated token stream while repartitioning
it into 80 near-equal shards (10 shards per rank at world size 8).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-shards", type=int, default=80)
    parser.add_argument("--chunk-bytes", type=int, default=16 * 1024 * 1024)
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


def concatenated_sha256(paths: list[Path], chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_bytes):
                digest.update(chunk)
    return digest.hexdigest()


def copy_repartitioned(
    source_paths: list[Path],
    output_dir: Path,
    target_token_counts: list[int],
    chunk_bytes: int,
) -> list[Path]:
    source_index = 0
    source_handle = source_paths[0].open("rb")
    source_remaining = source_paths[0].stat().st_size
    outputs: list[Path] = []

    try:
        for shard_index, target_tokens in enumerate(target_token_counts):
            output_path = output_dir / f"train_{shard_index:06d}.bin"
            temporary = output_path.with_name(output_path.name + ".tmp")
            bytes_remaining = 2 * target_tokens
            with temporary.open("wb") as output_handle:
                while bytes_remaining:
                    if source_remaining == 0:
                        source_handle.close()
                        source_index += 1
                        require(source_index < len(source_paths), "source stream ended early")
                        source_handle = source_paths[source_index].open("rb")
                        source_remaining = source_paths[source_index].stat().st_size

                    take = min(bytes_remaining, source_remaining, chunk_bytes)
                    chunk = source_handle.read(take)
                    require(len(chunk) == take, f"short read from {source_paths[source_index]}")
                    output_handle.write(chunk)
                    bytes_remaining -= take
                    source_remaining -= take

                output_handle.flush()
                os.fsync(output_handle.fileno())
            os.replace(temporary, output_path)
            outputs.append(output_path)
            print(f"wrote {output_path.name}: {target_tokens:,} tokens", flush=True)
    finally:
        source_handle.close()

    require(source_index == len(source_paths) - 1, "not all source shards were consumed")
    require(source_remaining == 0, "source stream has unconsumed bytes")
    return outputs


def validate_existing(output_dir: Path, source_dir: Path, train_shards: int) -> bool:
    meta_path = output_dir / "meta.json"
    if not meta_path.is_file():
        return False
    meta = load_json(meta_path)
    expected_names = [f"train_{index:06d}.bin" for index in range(train_shards)]
    observed_names = [path.name for path in sorted(output_dir.glob("train_*.bin"))]
    require(observed_names == expected_names, "existing repacked shard names/count mismatch")
    require(meta.get("dataset") == "HuggingFaceFW/fineweb", "existing dataset mismatch")
    require(meta.get("config") == "sample-10BT", "existing dataset config mismatch")
    require(Path(meta["repack"]["source_dir"]).resolve() == source_dir, "existing source path mismatch")
    return True


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    build_dir = output_dir.with_name(output_dir.name + ".incomplete")

    require(args.train_shards > 0, "--train-shards must be positive")
    require(args.chunk_bytes > 0, "--chunk-bytes must be positive")
    require(source_dir.is_dir(), f"source directory not found: {source_dir}")
    if output_dir.exists():
        require(validate_existing(output_dir, source_dir, args.train_shards), "output exists but is incomplete")
        print(f"Validated existing balanced artifact: {output_dir}")
        return
    require(not build_dir.exists(), f"incomplete build already exists: {build_dir}")

    source_meta = load_json(source_dir / "meta.json")
    require(source_meta.get("dataset") == "HuggingFaceFW/fineweb", "unexpected source dataset")
    require(source_meta.get("config") == "sample-10BT", "expected official sample-10BT source")
    require(source_meta.get("dtype") == "uint16", "expected uint16 source tokens")
    require(source_meta.get("tokenizer") == "gpt2", "expected GPT-2 tokenization")

    source_train = sorted(source_dir.glob("train_*.bin"))
    source_val = sorted(source_dir.glob("val_*.bin"))
    require(source_train, "source training shards are missing")
    require(len(source_val) == 1, "expected one source validation shard")
    require(all(path.stat().st_size % 2 == 0 for path in source_train + source_val), "odd-sized uint16 shard")

    train_tokens = sum(path.stat().st_size // 2 for path in source_train)
    val_tokens = source_val[0].stat().st_size // 2
    require(
        int(source_meta.get("tokens_written_total", -1)) == train_tokens + val_tokens,
        "source metadata token total mismatch",
    )
    base_tokens, remainder = divmod(train_tokens, args.train_shards)
    target_counts = [base_tokens + (1 if index < remainder else 0) for index in range(args.train_shards)]
    require(sum(target_counts) == train_tokens, "target partition does not preserve token count")

    build_dir.mkdir(parents=True)
    output_train = copy_repartitioned(
        source_paths=source_train,
        output_dir=build_dir,
        target_token_counts=target_counts,
        chunk_bytes=args.chunk_bytes,
    )
    os.link(source_val[0], build_dir / "val_000000.bin")

    print("Computing end-to-end stream digests", flush=True)
    source_digest = concatenated_sha256(source_train, args.chunk_bytes)
    output_digest = concatenated_sha256(output_train, args.chunk_bytes)
    require(source_digest == output_digest, "repacked training stream digest mismatch")

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "HuggingFaceFW/fineweb",
        "config": "sample-10BT",
        "dtype": "uint16",
        "tokenizer": "gpt2",
        "vocab_size": 50_257,
        "bos_token_id": 50_256,
        "eos_token_id": 50_256,
        "bos_is_eos": True,
        "doc_format": "[BOS] + gpt2_bpe(text)",
        "tokens_written_total": train_tokens + val_tokens,
        "train": {
            "num_shards": args.train_shards,
            "start_index": 0,
            "tokens_written": train_tokens,
            "shard_tokens_min": min(target_counts),
            "shard_tokens_max": max(target_counts),
            "concatenated_sha256": output_digest,
        },
        "val": {
            "num_shards": 1,
            "start_index": 0,
            "tokens_written": val_tokens,
            "source_file": str(source_val[0]),
            "storage": "hardlink",
        },
        "repack": {
            "source_dir": str(source_dir),
            "source_train_shards": len(source_train),
            "target_train_shards": args.train_shards,
            "token_stream_preserved": True,
        },
        "notes": (
            "The raw FineWeb sample-10BT token stream was repartitioned without changing token order "
            "so eight distributed ranks receive equal shard and block capacities."
        ),
    }
    atomic_write_json(build_dir / "meta.json", payload)
    os.replace(build_dir, output_dir)
    print(f"Raw FineWeb sample-10BT balanced artifact ready: {output_dir}")
    print(f"  training tokens: {train_tokens:,}")
    print(f"  validation tokens: {val_tokens:,}")
    print(f"  train stream sha256: {output_digest}")


if __name__ == "__main__":
    main()
