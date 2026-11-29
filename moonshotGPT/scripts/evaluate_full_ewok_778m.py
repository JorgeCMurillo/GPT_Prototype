#!/usr/bin/env python3
"""Evaluate local causal checkpoints on full EWoK-core-1.0."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["EWOK_VARIANT"] = "full"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import ewok


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def summarize_pairs(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for record in records:
        if record["domain"] != "spatial-relations":
            continue
        source = ewok.ewok_df.iloc[record["row_index"]]
        pair = " / ".join(sorted((str(source["ConceptA"]).lower(), str(source["ConceptB"]).lower())))
        groups[pair].append(record)
    result = {}
    for pair, rows in sorted(groups.items()):
        result[pair] = {
            "n": len(rows),
            "context_sensitivity": sum(
                (int(row["ewok_context_sensitivity_correct_official"])
                 + int(row["ewok_context_sensitivity_correct_symmetric"])) / 2
                for row in rows
            ) / len(rows),
            "completion_choice": sum(
                (int(row["correct_official"]) + int(row["correct_symmetric"])) / 2
                for row in rows
            ) / len(rows),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    models = comparison["models"]
    names = args.models or list(models)
    if len(ewok.ewok_df) != 4374 or ewok.ewok_df["Domain"].nunique() != 11:
        raise RuntimeError("Expected full EWoK-core-1.0 with 4,374 items")
    for name in names:
        if name not in models:
            parser.error(f"Unknown model {name!r}")
        checkpoint = Path(models[name]["metadata"]["checkpoint"])
        if not ((checkpoint / "model.safetensors").is_file()
                or (checkpoint / "model.safetensors.index.json").is_file()):
            raise FileNotFoundError(f"No safetensors weights in {checkpoint}")
        print(f"{name}: {checkpoint}", flush=True)
    if args.dry_run:
        print(f"dataset={ewok.SRC} items={len(ewok.ewok_df)}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        checkpoint = Path(models[name]["metadata"]["checkpoint"])
        out = args.output_dir / name
        output_file = out / "metrics.json"
        if output_file.exists():
            existing = json.loads(output_file.read_text(encoding="utf-8"))
            if existing["checkpoint"] != str(checkpoint) or existing["n_items"] != 4374:
                raise RuntimeError(f"Existing result does not match request: {output_file}")
            print(f"{name}: reusing completed evaluation", flush=True)
            continue
        print(f"{name}: loading float32 checkpoint", flush=True)
        start = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.float32, local_files_only=True
        ).to("cuda")
        model.eval()
        with torch.inference_mode():
            metrics, records = ewok.evaluate(
                model, tokenizer, batch_size=args.batch_size,
                return_per_item=True, score_reduction="mean",
                return_all_methods=True, show_progress=True,
            )
        del model, tokenizer
        torch.cuda.empty_cache()
        if len(records) != 4374:
            raise RuntimeError(f"Expected 4,374 scored rows, got {len(records)}")
        context = metrics[ewok.EWOK_CONTEXT_SENSITIVITY]["domain_scores_full"]
        choice = metrics[ewok.BABYLM_COMPLETION_CHOICE]["domain_scores_full"]
        summary = {
            "name": name,
            "model_id": models[name]["metadata"].get("model_id"),
            "revision": models[name]["metadata"].get("revision"),
            "checkpoint": str(checkpoint),
            "dataset": str(ewok.SRC),
            "n_items": len(records),
            "dtype": "float32",
            "score_reduction": "mean",
            "batch_size": args.batch_size,
            "elapsed_seconds": time.monotonic() - start,
            "ewok_context_sensitivity_by_domain": context,
            "completion_choice_by_domain": choice,
            "spatial_by_concept_pair": summarize_pairs(records),
        }
        write_jsonl(out / "items.jsonl", records)
        write_json(output_file, summary)
        print(f"{name}: spatial context={sum(context['spatial-relations']) / 2:.4f} "
              f"overall context={sum(context['average']) / 2:.4f} "
              f"seconds={summary['elapsed_seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
