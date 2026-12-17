#!/usr/bin/env python3
"""Legacy completion-choice report; ../report.py defaults to context sensitivity."""
import argparse
import hashlib
import json
import math
from pathlib import Path

try:
    from . import generate as dataset
except ImportError:
    import generate as dataset


def pair_weights(rows):
    dataset.validate(rows)
    weights = {}
    for row in rows:
        directions = 2 if row["contrast_id"] == "equal_unequal" else 1
        weights[row["pair_id"]] = 0.25 / directions / 6 / 2 / 2
    if not math.isclose(math.fsum(weights.values()), 1):
        raise ValueError("Weights do not sum to one")
    return weights


def score(predictions, rows=None):
    rows = dataset.build() if rows is None else rows
    weights = pair_weights(rows)
    lookup = {}
    for prediction in predictions:
        pid = prediction["pair_id"]
        if pid in lookup:
            raise ValueError(f"Duplicate prediction: {pid}")
        if any(prediction.get(f"prediction_context{i}") not in ("Target1", "Target2", "tie") for i in (1, 2)):
            raise ValueError("Predictions must be Target1, Target2, or tie")
        lookup[pid] = prediction
    if set(lookup) != set(weights):
        raise ValueError("Predictions must cover exactly all 120 pairs")
    items = []
    ties = 0
    for row in rows:
        prediction = lookup[row["pair_id"]]
        correct = [prediction[f"prediction_context{i}"] == row[f"correct_target_for_context{i}"] for i in (1, 2)]
        ties += sum(prediction[f"prediction_context{i}"] == "tie" for i in (1, 2))
        items.append(dict(pair_id=row["pair_id"], family_id=row["family_id"], contrast_id=row["contrast_id"],
                          comparison_direction=row["comparison_direction"], target_entity_order=row["target_entity_order"],
                          target_template_id=row["target_template_id"], pair_accuracy=sum(correct) / 2,
                          closure_template_id=row["closure_template_id"],
                          correct_context1=correct[0], correct_context2=correct[1],
                          prediction_context1=prediction["prediction_context1"], prediction_context2=prediction["prediction_context2"],
                          weight=weights[row["pair_id"]]))
    summary = dict(subcategory="numeric_state_updates", scoring_method="completion_choice", paired_rows=len(rows), context_records=2 * len(rows),
                   accuracy=math.fsum(item["weight"] * item["pair_accuracy"] for item in items), ties=ties,
                   ties_count_as_incorrect=True, contrast_weights={c: 0.25 for c in dataset.CONTRASTS},
                   family_weights={f["family_id"]: 1 / 6 for f in dataset.FAMILIES},
                   aggregation="equal contrasts; equal unequal-directions; equal operation types; equal perspectives; equal target wordings",
                   uncertainty_note="Descriptive score on 18 authored contexts with repeated target variants; no confidence interval is defined.")
    return summary, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--pairs", type=Path, default=dataset.OUT / "pairs.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    pair_bytes, prediction_bytes = args.pairs.read_bytes(), args.predictions.read_bytes()
    rows = [json.loads(line) for line in pair_bytes.decode().splitlines() if line.strip()]
    predictions = [json.loads(line) for line in prediction_bytes.decode().splitlines() if line.strip()]
    summary, items = score(predictions, rows)
    summary.update(pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
                   predictions_sha256=hashlib.sha256(prediction_bytes).hexdigest(),
                   report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "input_pairs.jsonl").write_bytes(pair_bytes)
    (args.output_dir / "input_predictions.jsonl").write_bytes(prediction_bytes)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    dataset.write_jsonl(args.output_dir / "item_scores.jsonl", items)
    text = ("# Numeric state updates\n\n"
            f"**Balanced accuracy: {summary['accuracy']:.2%}**\n\n"
            "Equal contrast blocks and operation types; equal/unequal balances both unequal directions. "
            "Target perspectives and wording templates are averaged equally. Ties count as incorrect.\n\n"
            f"{summary['uncertainty_note']}\n")
    (args.output_dir / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
