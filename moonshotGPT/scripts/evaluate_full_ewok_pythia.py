#!/usr/bin/env python3
"""Queue full EWoK-core-1.0 scoring for Pythia 410M and 1B."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["EWOK_VARIANT"] = "full"

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import ewok
from scripts.evaluate_full_ewok_778m import summarize_pairs


MODELS = (
    ("pythia_410m", "EleutherAI/pythia-410m"),
    ("pythia_1b", "EleutherAI/pythia-1b"),
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if len(ewok.ewok_df) != 4374 or ewok.ewok_df["Domain"].nunique() != 11:
        raise RuntimeError("Expected full EWoK-core-1.0 with 4,374 items")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this queue")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    queue_path = output / "queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else {
        "dataset": str(ewok.SRC),
        "n_items": len(ewok.ewok_df),
        "models": {name: {"model_id": model_id, "status": "pending"} for name, model_id in MODELS},
    }
    write_json(queue_path, queue)

    for name, model_id in MODELS:
        out = output / name
        metrics_file = out / "metrics.json"
        if metrics_file.exists():
            prior = json.loads(metrics_file.read_text(encoding="utf-8"))
            if prior.get("model_id") != model_id or prior.get("n_items") != 4374:
                raise RuntimeError(f"Existing result mismatch: {metrics_file}")
            queue["models"][name]["status"] = "complete"
            queue["models"][name]["revision"] = prior["revision"]
            write_json(queue_path, queue)
            print(f"{name}: reusing complete evaluation", flush=True)
            continue
        try:
            queue["models"][name]["status"] = "downloading"
            write_json(queue_path, queue)
            print(f"{name}: resolving pinned model revision", flush=True)
            revision = HfApi().model_info(model_id, revision="main").sha
            queue["models"][name]["revision"] = revision
            write_json(queue_path, queue)
            checkpoint = Path(snapshot_download(
                repo_id=model_id,
                revision=revision,
                allow_patterns=(
                    "config.json", "model.safetensors", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                ),
            ))
            if not (checkpoint / "model.safetensors").is_file():
                raise FileNotFoundError(checkpoint / "model.safetensors")
            print(f"{name}: downloaded revision {revision} to {checkpoint}", flush=True)

            queue["models"][name]["status"] = "evaluating"
            write_json(queue_path, queue)
            start = time.monotonic()
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint, dtype=torch.float32, local_files_only=True, use_safetensors=True
            ).to("cuda")
            model.eval()
            parameters = sum(p.numel() for p in model.parameters())
            with torch.inference_mode():
                metrics, records = ewok.evaluate(
                    model, tokenizer,
                    batch_size=args.batch_size, return_per_item=True,
                    score_reduction="mean", return_all_methods=True,
                    show_progress=True,
                )
            del model, tokenizer
            torch.cuda.empty_cache()
            if len(records) != 4374:
                raise RuntimeError(f"Expected 4,374 scored rows, got {len(records)}")
            context = metrics[ewok.EWOK_CONTEXT_SENSITIVITY]["domain_scores_full"]
            choice = metrics[ewok.BABYLM_COMPLETION_CHOICE]["domain_scores_full"]
            summary = {
                "name": name,
                "model_id": model_id,
                "revision": revision,
                "checkpoint": str(checkpoint),
                "parameters": parameters,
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
            write_json(metrics_file, summary)
            queue["models"][name]["status"] = "complete"
            write_json(queue_path, queue)
            print(f"{name}: spatial={sum(context['spatial-relations']) / 2:.4f} "
                  f"overall={sum(context['average']) / 2:.4f} "
                  f"seconds={summary['elapsed_seconds']:.1f}", flush=True)
        except Exception as exc:
            queue["models"][name]["status"] = "error"
            queue["models"][name]["error"] = f"{type(exc).__name__}: {exc}"
            write_json(queue_path, queue)
            traceback.print_exc()
            raise

    results = {
        name: json.loads((output / name / "metrics.json").read_text(encoding="utf-8"))
        for name, _ in MODELS
    }
    lines = [
        "# Full EWoK-core-1.0: Pythia controls",
        "",
        "Both pretrained Pythia checkpoints were evaluated on 4,374 EWoK-core-1.0 items in float32. Scores average the two context-sensitivity decisions for each item; the overall score averages the 11 domains.",
        "",
        "| Model | EWoK overall | Spatial, item-weighted | Spatial, pair-balanced |",
        "|---|---:|---:|---:|",
    ]
    for name, _ in MODELS:
        result = results[name]
        context = result["ewok_context_sensitivity_by_domain"]
        pair_balanced = sum(x["context_sensitivity"] for x in result["spatial_by_concept_pair"].values()) / 6
        lines.append(
            f"| {result['model_id']} | {sum(context['average']) / 2:.1%} | "
            f"{sum(context['spatial-relations']) / 2:.1%} | {pair_balanced:.1%} |"
        )
    lines += [
        "",
        "| Spatial concept pair | Items | Pythia 410M | Pythia 1B |",
        "|---|---:|---:|---:|",
    ]
    for pair in results[MODELS[0][0]]["spatial_by_concept_pair"]:
        row_410m = results[MODELS[0][0]]["spatial_by_concept_pair"][pair]
        row_1b = results[MODELS[1][0]]["spatial_by_concept_pair"][pair]
        lines.append(
            f"| {pair} | {row_410m['n']} | {row_410m['context_sensitivity']:.1%} | "
            f"{row_1b['context_sensitivity']:.1%} |"
        )
    lines += ["", "Per-item scores and pinned model revisions are saved in each model directory."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed both full EWoK evaluations: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
