#!/usr/bin/env python3
"""Summarize the four float32 custom spatial evaluations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MODELS = (
    ("ClimbMix 10B", "climbmix_10b_fp32"),
    ("ClimbMix 20B", "climbmix_20b_fp32"),
    ("FineWeb-Edu 10B", "finewebedu_10b_fp32"),
    ("FineWeb-Edu 20B", "finewebedu_20b_fp32"),
)
CONCEPTS = ("left/right", "front/behind", "north/south", "east/west", "above/below", "close/far")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    dataset = read_jsonl(root / "dataset.jsonl")
    summaries = {}
    records = {}
    for _, key in MODELS:
        summaries[key] = json.loads((root / key / "summary.json").read_text(encoding="utf-8"))
        records[key] = read_jsonl(root / key / "items.jsonl")
        assert len(records[key]) == len(dataset)
        assert all(row["item_id"] == i for i, row in enumerate(records[key]))
    assert len({summaries[key]["dataset_sha256"] for _, key in MODELS}) == 1

    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, row in enumerate(dataset):
        pair = tuple(row[k] for k in ("Context1", "Target1", "Context2", "Target2"))
        groups[pair].append(i)
    unique_groups = list(groups.values())
    group_n = np.array([len(indices) for indices in unique_groups], dtype=np.float64)
    group_scores = {}
    for _, key in MODELS:
        scores = np.array([row["correct_combined"] for row in records[key]], dtype=np.float64)
        group_scores[key] = np.array([scores[indices].sum() for indices in unique_groups])

    # Resample exact duplicate prompt pairs together and pair models by item.
    rng = np.random.default_rng(42)
    boot = {key: np.empty(5000) for _, key in MODELS}
    for start in range(0, 5000, 250):
        idx = rng.integers(0, len(unique_groups), size=(250, len(unique_groups)))
        denom = group_n[idx].sum(axis=1)
        for _, key in MODELS:
            boot[key][start:start + 250] = group_scores[key][idx].sum(axis=1) / denom

    def ci(values: np.ndarray) -> tuple[float, float]:
        return tuple(float(v) for v in np.quantile(values, (0.025, 0.975)))

    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    comparison = {
        "dataset_sha256": summaries[MODELS[0][1]]["dataset_sha256"],
        "n_items": len(dataset),
        "n_unique_prompt_pairs": len(unique_groups),
        "metric": "Mean of the two mirrored completion-choice accuracies per item",
        "score_reduction": "mean conditional token log probability",
        "precision": "float32",
        "bootstrap": "5000 paired resamples of unique prompt-pair clusters, seed 42",
        "models": {},
        "paired_differences": {},
    }
    for label, key in MODELS:
        summary = summaries[key]["summary"]
        comparison["models"][key] = {
            "label": label,
            "checkpoint": summaries[key]["checkpoint"],
            "overall": summary["overall"],
            "overall_95pct_cluster_bootstrap_ci": ci(boot[key]),
            "by_tier": summary["by_tier"],
            "by_concept": summary["by_concept"],
        }
    for a, b, title in (
        ("climbmix_20b_fp32", "climbmix_10b_fp32", "ClimbMix 20B minus 10B"),
        ("finewebedu_20b_fp32", "finewebedu_10b_fp32", "FineWeb-Edu 20B minus 10B"),
        ("climbmix_20b_fp32", "finewebedu_20b_fp32", "ClimbMix 20B minus FineWeb-Edu 20B"),
    ):
        delta = summaries[a]["summary"]["overall"]["acc_combined"] - summaries[b]["summary"]["overall"]["acc_combined"]
        comparison["paired_differences"][title] = {
            "difference": delta,
            "95pct_cluster_bootstrap_ci": ci(boot[a] - boot[b]),
        }
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Custom spatial relations evaluation: 778M models",
        "",
        "Four final checkpoints were scored on the same 900 generated spatial items (300 per tier; six concepts). Each item has two mirrored contexts and two candidate completions. Accuracy averages the two completion-choice decisions. Chance is 50%. Scores use mean conditional token log probability in float32. Dataset seed: 100000; template preset: `v4`.",
        "",
        "| Model | Overall | 95% prompt bootstrap CI | In format | Paraphrase | Composition |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in MODELS:
        s = summaries[key]["summary"]
        low, high = ci(boot[key])
        lines.append(f"| {label} | {pct(s['overall']['acc_combined'])} | {pct(low)}–{pct(high)} | {pct(s['by_tier']['in_format']['acc_combined'])} | {pct(s['by_tier']['paraphrase']['acc_combined'])} | {pct(s['by_tier']['composition']['acc_combined'])} |")
    lines += [
        "",
        "| Model | Left/right | Front/behind | North/south | East/west | Above/below | Close/far |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in MODELS:
        s = summaries[key]["summary"]["by_concept"]
        lines.append("| " + label + " | " + " | ".join(pct(s[c]["acc_combined"]) for c in CONCEPTS) + " |")
    lines += ["", "Paired differences (percentage points; identical prompts):", ""]
    for title, item in comparison["paired_differences"].items():
        low, high = item["95pct_cluster_bootstrap_ci"]
        lines.append(f"- {title}: {100 * item['difference']:+.1f} points (95% CI {100 * low:+.1f} to {100 * high:+.1f}).")
    lines += [
        "",
        f"Dataset SHA-256: `{comparison['dataset_sha256']}`. There are {len(unique_groups)} distinct prompt pairs among 900 items. Confidence intervals resample identical prompt pairs as clusters; shared templates still limit generalization.",
        "",
        "All four overall scores are close to 50%. These figures describe this generated benchmark, whose short repeated templates and occasional ambiguous contexts limit claims about broader spatial reasoning.",
        "",
        "The `*_fp32/items.jsonl` files contain all four candidate scores and both directional decisions. The `*_fp32/summary.json` files contain model metadata and tier/concept summaries. Earlier bfloat16 runs are retained; float32 is reported because bfloat16 produced rounding ties.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((root / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
