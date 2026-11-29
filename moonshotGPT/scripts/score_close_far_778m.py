#!/usr/bin/env python3
"""Score two exact standalone sentences with the four 778M checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.ewok import per_token_log_likelihood


SENTENCES = ("The object is close.", "The object is far.")
MODELS = (
    ("ClimbMix 10B", "climbmix_10b_fp32"),
    ("ClimbMix 20B", "climbmix_20b_fp32"),
    ("FineWeb-Edu 10B", "finewebedu_10b_fp32"),
    ("FineWeb-Edu 20B", "finewebedu_20b_fp32"),
)


def score_model(checkpoint: Path) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True
    ).to("cuda")
    model.eval()
    token_ids = [tokenizer.encode(sentence, add_special_tokens=False) for sentence in SENTENCES]
    shared_prefix_tokens = 0
    for a, b in zip(*token_ids):
        if a != b:
            break
        shared_prefix_tokens += 1
    with torch.inference_mode():
        logps, masks = per_token_log_likelihood(model, tokenizer, SENTENCES)
    lengths = [int(mask.sum().item()) for mask in masks]
    assert lengths == list(map(len, token_ids))
    scores = []
    for sentence, ids, row, length in zip(SENTENCES, token_ids, logps, lengths):
        values = [float(v) for v in row[:length].tolist()]
        scores.append({
            "sentence": sentence,
            "token_ids": ids,
            "tokens": tokenizer.convert_ids_to_tokens(ids),
            "token_log_likelihoods": values,
            "sum_log_likelihood": sum(values),
            "mean_log_likelihood": sum(values) / length,
            "suffix_log_likelihood": sum(values[shared_prefix_tokens:]),
        })
    prefix1 = scores[0]["token_log_likelihoods"][:shared_prefix_tokens]
    prefix2 = scores[1]["token_log_likelihoods"][:shared_prefix_tokens]
    if any(abs(a - b) > 1e-5 for a, b in zip(prefix1, prefix2)):
        raise RuntimeError("The two sentences did not receive identical shared-prefix scores")
    delta = scores[0]["sum_log_likelihood"] - scores[1]["sum_log_likelihood"]
    result = {
        "checkpoint": str(checkpoint),
        "parameters": sum(p.numel() for p in model.parameters()),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_appended": False,
        "shared_prefix_tokens": shared_prefix_tokens,
        "sentences": scores,
        "close_minus_far_log_likelihood": delta,
        "close_to_far_probability_ratio": math.exp(delta),
    }
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True,
                        help="Directory containing the prior four spatial evaluation summaries")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the 778M checkpoints")
    root = args.eval_dir.resolve()
    output = {"sentences": SENTENCES, "dtype": "float32", "models": {}}
    for label, key in MODELS:
        source = json.loads((root / key / "summary.json").read_text(encoding="utf-8"))
        result = score_model(Path(source["checkpoint"]))
        output["models"][key] = {"label": label, **result}
        print(label, result["close_minus_far_log_likelihood"], flush=True)
    (root / "close_far_scores.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    lines = [
        '# “The object is close.” vs “The object is far.”',
        '',
        'Standalone sentence log likelihoods in float32. Each sentence is scored exactly as written with a beginning-of-sequence token prepended and no end-of-sequence token appended. The difference is `log P(close sentence) − log P(far sentence)`; positive values favor “close.”',
        '',
        '| Model | Close log likelihood | Far log likelihood | Difference | P(close) / P(far) |',
        '|---|---:|---:|---:|---:|',
    ]
    for _, key in MODELS:
        result = output["models"][key]
        close, far = result["sentences"]
        lines.append(f"| {result['label']} | {close['sum_log_likelihood']:.4f} | {far['sum_log_likelihood']:.4f} | {result['close_minus_far_log_likelihood']:+.4f} | {result['close_to_far_probability_ratio']:.3f}× |")
    lines += [
        '',
        'Mean log likelihood per token (both sentences contain five tokens):',
        '',
        '| Model | Close mean | Far mean | Difference |',
        '|---|---:|---:|---:|',
    ]
    for _, key in MODELS:
        result = output["models"][key]
        close, far = result["sentences"]
        delta = close["mean_log_likelihood"] - far["mean_log_likelihood"]
        lines.append(f"| {result['label']} | {close['mean_log_likelihood']:.4f} | {far['mean_log_likelihood']:.4f} | {delta:+.4f} |")
    lines += [
        '',
        'The sentences share three initial tokens. Their remaining tokens are the adjective and period. The two contributions to the full-sentence difference are:',
        '',
        '| Model | Adjective only | Period after adjective |',
        '|---|---:|---:|',
    ]
    for _, key in MODELS:
        result = output["models"][key]
        close, far = result["sentences"]
        i = result["shared_prefix_tokens"]
        adjective_delta = close["token_log_likelihoods"][i] - far["token_log_likelihoods"][i]
        period_delta = close["token_log_likelihoods"][i + 1] - far["token_log_likelihoods"][i + 1]
        lines.append(f"| {result['label']} | {adjective_delta:+.4f} | {period_delta:+.4f} |")
    lines += [
        '',
        'Positive values favor “close.” Per-token values and token IDs are in `close_far_scores.json`.',
    ]
    (root / "close_far_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((root / "close_far_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
