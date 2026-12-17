#!/usr/bin/env python3
"""Legacy v2 completion-choice report; ../report.py defaults to context sensitivity."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

try:
    from . import generate_extended as dataset
    from . import report as original_report
except ImportError:
    import generate_extended as dataset
    import report as original_report


def pair_weights(rows):
    dataset.validate(rows)
    # A sparse negation item is an extra wording of an existing evidence
    # variant, not a new equally weighted scene or an extra contrast block.
    directions, subtypes, cases, variants, templates = (defaultdict(set) for _ in range(5))
    for row in rows:
        contrast, direction, branch, subtype, case, variant = (row[k] for k in (
            "contrast_id", "comparison_direction", "branch", "subtype", "case_id", "base_pair_id"))
        directions[contrast].add(direction)
        subtypes[contrast, direction, branch].add(subtype)
        cases[contrast, direction, branch, subtype].add(case)
        variants[contrast, direction, case].add(variant)
        templates[variant].add(row["target_template_id"])
    weights = {}
    for row in rows:
        contrast, direction, branch, subtype, case, variant = (row[k] for k in (
            "contrast_id", "comparison_direction", "branch", "subtype", "case_id", "base_pair_id"))
        weights[row["pair_id"]] = (0.25 / len(directions[contrast]) * 0.5
            / len(subtypes[contrast, direction, branch]) / len(cases[contrast, direction, branch, subtype])
            / len(variants[contrast, direction, case]) / len(templates[variant]))
    if not math.isclose(math.fsum(weights.values()), 1):
        raise ValueError("Extended weights do not sum to one")
    return weights


def score(predictions, rows=None):
    rows = dataset.build() if rows is None else rows
    summary, items = original_report.score(predictions, rows, weight_function=pair_weights)
    for row, item in zip(rows, items):
        item.update({k: row[k] for k in ("contrast_id", "comparison_direction", "polarity_id", "target_entity_order")})
    summary.update(version=dataset.VERSION, contrast_weights={c: 0.25 for c in dataset.CONTRASTS},
                   pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                   negation_pairs=sum(r["polarity_id"] == "negated" for r in rows),
                   negation_weight=math.fsum(item["weight"] for item in items if item["polarity_id"] == "negated"),
                   aggregation="equal contrasts; equal directions within contrast; equal branches, subtypes, cases, evidence variants; average available target templates within variant")
    return summary, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=dataset.OUT / "pairs.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pair_bytes, prediction_bytes = args.pairs.read_bytes(), args.predictions.read_bytes()
    rows = [json.loads(line) for line in pair_bytes.decode().splitlines() if line.strip()]
    predictions = [json.loads(line) for line in prediction_bytes.decode().splitlines() if line.strip()]
    summary, items = score(predictions, rows)
    summary.update(pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
                   predictions_sha256=hashlib.sha256(prediction_bytes).hexdigest(),
                   report_source_sha256={name: hashlib.sha256((dataset.ROOT / name).read_bytes()).hexdigest()
                                         for name in ("report.py", "report_extended.py")})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "input_pairs.jsonl").write_bytes(pair_bytes)
    (args.output_dir / "input_predictions.jsonl").write_bytes(prediction_bytes)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    dataset.original.write_jsonl(args.output_dir / "item_scores.jsonl", items)
    text = ("# Static cardinality comparison v2\n\n"
            f"**Balanced accuracy: {summary['accuracy']:.2%}**\n\n"
            "The four contrast blocks receive equal weight. Within each block, numeric and structural evidence "
            "receive 50% each. Unequal directions are balanced. Sparse negation is averaged with other target "
            "wordings within its matched evidence variant. Ties count as incorrect.\n\n"
            f"{len(rows)} paired rows, including {summary['negation_pairs']} negation probes.\n\n"
            f"{summary['uncertainty_note']}\n")
    (args.output_dir / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
