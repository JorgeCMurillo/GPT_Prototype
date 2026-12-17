#!/usr/bin/env python3
"""Legacy completion-choice report; ../report.py defaults to context sensitivity."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

try:
    from .generate import OUT, build, validate
except ImportError:
    from generate import OUT, build, validate


def pair_weights(rows):
    """Equal branches -> subtypes -> cases -> variants -> target templates."""
    validate(rows)
    subtypes, cases, variants, templates = (defaultdict(set) for _ in range(4))
    for row in rows:
        branch, subtype, case, variant = (row[k] for k in ("branch", "subtype", "case_id", "base_pair_id"))
        subtypes[branch].add(subtype)
        cases[branch, subtype].add(case)
        variants[case].add(variant)
        templates[variant].add(row["target_template_id"])
    weights = {}
    for row in rows:
        branch, subtype, case, variant = (row[k] for k in ("branch", "subtype", "case_id", "base_pair_id"))
        weights[row["pair_id"]] = (0.5 / len(subtypes[branch]) / len(cases[branch, subtype])
                                    / len(variants[case]) / len(templates[variant]))
    if not math.isclose(math.fsum(weights.values()), 1.0):
        raise ValueError("Benchmark weights do not sum to one")
    return weights


def score(predictions, rows=None, *, weight_function=pair_weights):
    predictions = list(predictions)
    rows = build() if rows is None else rows
    weights = weight_function(rows)
    by_id = {}
    for prediction in predictions:
        pid = prediction["pair_id"]
        if pid in by_id:
            raise ValueError(f"Duplicate prediction: {pid}")
        for i in (1, 2):
            value = prediction.get(f"prediction_context{i}")
            if value not in ("Target1", "Target2", "tie"):
                raise ValueError(f"Invalid or missing prediction for {pid}, context {i}")
        by_id[pid] = prediction
    if set(by_id) != set(weights):
        raise ValueError(f"Predictions must cover exactly all pairs: {len(set(weights) - set(by_id))} missing, "
                         f"{len(set(by_id) - set(weights))} unexpected")
    items = []
    for row in rows:
        prediction = by_id[row["pair_id"]]
        correct = [prediction[f"prediction_context{i}"] == row[f"correct_target_for_context{i}"] for i in (1, 2)]
        items.append(dict(
            pair_id=row["pair_id"], case_id=row["case_id"], branch=row["branch"],
            subtype=row["subtype"], target_template_id=row["target_template_id"],
            prediction_context1=prediction["prediction_context1"],
            prediction_context2=prediction["prediction_context2"],
            correct_context1=correct[0], correct_context2=correct[1],
            pair_accuracy=sum(correct) / 2, weight=weights[row["pair_id"]],
        ))
    summary = dict(
        subcategory="static_cardinality_comparison",
        scoring_method="completion_choice",
        accuracy=math.fsum(item["weight"] * item["pair_accuracy"] for item in items),
        paired_rows=len(items), context_records=2 * len(items),
        ties=sum(prediction[f"prediction_context{i}"] == "tie" for prediction in predictions for i in (1, 2)),
        ties_count_as_incorrect=True,
        branch_weights={"explicit_cardinality": 0.5, "structural_cardinality": 0.5},
        aggregation="equal templates within variant; equal variants within case; equal cases within subtype; equal subtypes within branch; equal branches",
        uncertainty_note="Descriptive score on authored cases; repeated variants are not independent samples. No confidence interval is defined.",
    )
    return summary, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path,
                        help="JSONL: pair_id, prediction_context1, prediction_context2; labels Target1/Target2/tie")
    parser.add_argument("--pairs", type=Path, default=OUT / "pairs.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    # Read once so persisted provenance is exactly the data that was scored.
    pair_bytes, prediction_bytes = args.pairs.read_bytes(), args.predictions.read_bytes()
    rows = [json.loads(line) for line in pair_bytes.decode("utf-8").splitlines() if line.strip()]
    predictions = [json.loads(line) for line in prediction_bytes.decode("utf-8").splitlines() if line.strip()]
    summary, items = score(predictions, rows)
    summary.update(
        pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
        predictions_sha256=hashlib.sha256(prediction_bytes).hexdigest(),
        report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "input_pairs.jsonl").write_bytes(pair_bytes)
    (args.output_dir / "input_predictions.jsonl").write_bytes(prediction_bytes)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "item_scores.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    report = ("# Static cardinality comparison\n\n"
              f"**Balanced accuracy: {summary['accuracy']:.2%}**\n\n"
              "Numeric and structural evidence each receive 50% weight. Target wording templates "
              "are averaged equally within matched variants. Ties count as incorrect.\n\n"
              f"{summary['paired_rows']} paired rows; {summary['context_records']} context records.\n\n"
              f"{summary['uncertainty_note']}\n")
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
