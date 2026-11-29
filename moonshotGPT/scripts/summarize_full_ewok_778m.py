#!/usr/bin/env python3
"""Summarize full EWoK results against the matched custom spatial evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


NAMES = {
    "climbmix_10b": "ClimbMix 10B",
    "climbmix_20b": "ClimbMix 20B",
    "finewebedu_10b": "FineWeb-Edu 10B",
    "finewebedu_20b": "FineWeb-Edu 20B",
}


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def avg(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()

    results = {
        name: json.loads((args.output_dir / name / "metrics.json").read_text(encoding="utf-8"))
        for name in NAMES
    }
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    for name, result in results.items():
        if result["n_items"] != 4374 or result["dtype"] != "float32":
            raise RuntimeError(f"Unexpected evaluation settings for {name}")
        if result["checkpoint"] != comparison["models"][name]["metadata"]["checkpoint"]:
            raise RuntimeError(f"Checkpoint mismatch for {name}")
        if sum(pair["n"] for pair in result["spatial_by_concept_pair"].values()) != 245:
            raise RuntimeError(f"Incomplete spatial results for {name}")

    lines = [
        "# Full EWoK-core-1.0: four 778M checkpoints",
        "",
        "All four checkpoints used for the updated custom spatial benchmark were scored on the same 4,374-item full EWoK test split, including 245 spatial items. The model weights and scoring use float32; the target score is mean conditional token log likelihood. The primary EWoK figures below average the two context-sensitivity decisions per item: each target must prefer its matching context. For these checkpoints, a token-count audit found that every target has the same token count under both contexts, so mean and summed target scores make identical context-sensitivity decisions.",
        "",
        "| Model | EWoK 11-domain macro | EWoK spatial, item-weighted | EWoK spatial, pair-balanced | Custom spatial, C0-adjusted six-category macro |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        result = results[name]
        context = result["ewok_context_sensitivity_by_domain"]
        pair_balanced = avg([row["context_sensitivity"] for row in result["spatial_by_concept_pair"].values()])
        custom = comparison["models"][name]["overall"]["neutral_adjusted_primary_six_category_macro"]
        lines.append(f"| {label} | {pct(avg(context['average']))} | {pct(avg(context['spatial-relations']))} | {pct(pair_balanced)} | {pct(custom)} |")

    pairs = list(results[next(iter(NAMES))]["spatial_by_concept_pair"])
    lines += [
        "",
        "## Full EWoK spatial relations by concept pair",
        "",
        "| Concept pair | Items | ClimbMix 10B | ClimbMix 20B | FineWeb-Edu 10B | FineWeb-Edu 20B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        n = results[next(iter(NAMES))]["spatial_by_concept_pair"][pair]["n"]
        values = [pct(results[name]["spatial_by_concept_pair"][pair]["context_sensitivity"]) for name in NAMES]
        lines.append(f"| {pair} | {n} | " + " | ".join(values) + " |")

    domains = sorted(k for k in results[next(iter(NAMES))]["ewok_context_sensitivity_by_domain"] if k != "average")
    lines += [
        "",
        "## Full EWoK by domain",
        "",
        "| Domain | ClimbMix 10B | ClimbMix 20B | FineWeb-Edu 10B | FineWeb-Edu 20B |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain in domains:
        values = [pct(avg(results[name]["ewok_context_sensitivity_by_domain"][domain])) for name in NAMES]
        lines.append(f"| {domain} | " + " | ".join(values) + " |")

    lines += [
        "",
        "The custom score uses target choice relative to an unlabeled neutral context; EWoK uses matching-versus-mismatching contexts for each fixed target. Their absolute percentages therefore measure different tasks. The custom six-category macro excludes its front/behind supplement and includes closer/farther, whereas EWoK includes front/behind and has no closer/farther pair. EWoK item weighting gives above/below 105 of 245 spatial items. Only four related checkpoints are available here, so cross-benchmark association is descriptive rather than an estimate of predictive validity.",
        "",
        "Per-model `items.jsonl` and `metrics.json` files contain the underlying EWoK scores and summaries. No EWoK item text is reproduced in this report.",
    ]
    report = args.output_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
