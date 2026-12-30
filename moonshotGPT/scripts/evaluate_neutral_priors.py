#!/usr/bin/env python3
"""Evaluate a local causal LM on cross-suite C0 neutral-context and/or BOS-only target priors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation import precision

from diagnostics.neutral_context_prior_probe import report


def _score_sequences(model, tokenizer, keys: list[tuple[str, str]], device: str, batch_size: int) -> dict[tuple[str, str], dict]:
    import torch
    import evaluation.ewok as shared

    scores: dict[tuple[str, str], dict] = {}
    with torch.inference_mode():
        for start in range(0, len(keys), 64):
            batch = keys[start : start + 64]
            values = shared.per_token_conditional_log_likelihood(
                model,
                tokenizer,
                [c for c, _ in batch],
                [t for _, t in batch],
                device=device,
                batch_size=batch_size,
            )
            if len(values) != len(batch):
                raise ValueError("Unexpected number of target likelihoods")
            for key, value in zip(batch, values):
                arr = value.detach().float().cpu()
                if len(arr) == 0 or not torch.isfinite(arr).all():
                    raise ValueError(f"Invalid likelihood array for {key!r}")
                scores[key] = {
                    "mean": float(arr.mean()),
                    "sum": float(arr.sum()),
                    "count": int(len(arr)),
                }
    return scores


def _write_scores_jsonl(path: Path, scores: dict[tuple[str, str], dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for (ctx, tgt), vals in scores.items():
            fh.write(json.dumps({"context": ctx, "target": tgt, **vals}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-id")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--probes", type=Path, default=report.DEFAULT_PROBES)
    parser.add_argument("--mode", choices=("neutral_c0", "bos_only", "both"), default="both")
    parser.add_argument("--suite", nargs="+", help="Optional subset of suites to evaluate")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.batch_size <= 0 or not args.model.is_dir():
        parser.error("Provide a local model directory and a positive batch size")
    if args.out_dir.exists():
        parser.error("Output directory already exists; choose a fresh run directory")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import evaluation.ewok as shared

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run with GPU access or pass --device cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    probes, probes_sha = report.load_probes(args.probes)
    if args.suite:
        keep = set(args.suite)
        probes = [r for r in probes if r["suite"] in keep]
        if not probes:
            raise ValueError(f"No probes matched suites {sorted(keep)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    bos_id = shared.resolve_bos_token_id(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=precision.weight_dtype(args),
        attn_implementation="eager",
    ).to(args.device).eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    args.out_dir.mkdir(parents=True, exist_ok=False)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id or str(args.model),
        "model_path": str(args.model.resolve()),
        "probes_path": str(args.probes),
        "probes_sha256": probes_sha,
        "pairs": len(probes),
        "mode": args.mode,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        **precision.metadata(args),
        "attention": "eager",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "bos_token_id": bos_id,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    modes = ("neutral_c0", "bos_only") if args.mode == "both" else (args.mode,)
    for mode in modes:
        keys = list(dict.fromkeys(
            ("" if mode == "bos_only" else r["Context0"], r[k])
            for r in probes
            for k in ("canonical_target1", "canonical_target2")
        ))
        print(f"Scoring {mode}: {len(keys):,} unique (context, target) sequences...", flush=True)
        scores = _score_sequences(model, tokenizer, keys, args.device, args.batch_size)
        score_path = args.out_dir / f"{mode}_scores.jsonl"
        _write_scores_jsonl(score_path, scores)
        res = report.score_priors(probes, scores, mode=mode)
        report.write_report(
            res,
            args.out_dir / f"{mode}_report",
            provenance={
                "model_id": meta["model_id"],
                "probes_sha256": probes_sha,
                "scores_sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
            },
        )
        print(args.out_dir / f"{mode}_report" / "report.md", flush=True)


if __name__ == "__main__":
    main()
