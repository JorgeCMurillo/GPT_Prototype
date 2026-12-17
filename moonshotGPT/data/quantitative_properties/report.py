#!/usr/bin/env python3
"""Report custom quantitative abilities; context sensitivity is the default."""
import argparse
import hashlib
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.quantitative_properties import event_pairs

DEFAULT_SCORING_METHOD = "ewok_context_sensitivity"
SCORING_METHODS = (DEFAULT_SCORING_METHOD, "completion_choice")
SCORE_FIELDS = ("S11_logp_T1_given_C1", "S12_logp_T2_given_C1",
                "S21_logp_T1_given_C2", "S22_logp_T2_given_C2")
DATASETS = {
    "static_cardinality": "static_cardinality.generate_extended",
    "additive_updates": "state_updates.generate",
    "multiplicative_updates": "state_updates.multiplicative.generate",
    "cardinality_invariance": "cardinality_invariance.generate",
    "arithmetic_boundary_properties": "arithmetic_boundary_properties.generate",
    "additive_number_variants": "state_updates.number_variants.generate",
    "comparison_chains": "comparison_chains.generate",
    "comparison_chain_determinacy": "comparison_chains.generate",
}
DEFAULT_SUBCATEGORIES = tuple(name for name in DATASETS if name != "additive_number_variants")
CHAIN_BLOCKS = {"comparison_chains": "determined_comparison", "comparison_chain_determinacy": "determinacy"}
CONTROL_SUBCATEGORIES = frozenset({"additive_updates", "multiplicative_updates", "cardinality_invariance",
                                  "arithmetic_boundary_properties", "additive_number_variants"})


def hierarchical_weights(rows, fields):
    """Give each child equal weight within its parent at every design level."""
    children = defaultdict(set)
    for row in rows:
        key = tuple(row[field] for field in fields)
        for depth, value in enumerate(key):
            children[key[:depth]].add(value)
    weights = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        weights[row["pair_id"]] = math.prod(1 / len(children[key[:d]]) for d in range(len(key)))
    if not math.isclose(math.fsum(weights.values()), 1):
        raise ValueError("Design levels must identify every pair and weights must sum to one")
    return weights


def load_dataset(name, pairs_path=None, *, include_event_pairs=False):
    if include_event_pairs and name in event_pairs.SPECS:
        base, weights, _ = load_dataset(name)
        new = event_pairs.build(name, base[0]["subcategory"])
        rows = [event_pairs.tag_original(r) for r in base] + new
        # Revalidate saved exports against both generators, including gold and wording.
        if pairs_path is not None:
            raw = Path(pairs_path).read_bytes()
            if read_records(raw) != rows:
                raise ValueError(f"Expanded pairs differ from the generated design for {name}")
        else:
            raw = encode_records(rows)
        fields = ("family_id", "actor", "contrast_id", "comparison_direction", "target_entity_order")
        if name == event_pairs.ARITHMETIC:
            # Old family IDs already group by operation and actor. Zero input
            # has one feasible design, so it retains its full quarter.
            weights = hierarchical_weights(rows, ("property_id", "design", *fields, "target_template_id"))
        else:
            event_weights = hierarchical_weights(new, fields)
            weights = {key: w / 2 for key, w in (weights | event_weights).items()}
        return rows, weights, raw

    dataset = importlib.import_module("data.quantitative_properties." + DATASETS[name])
    filename = dataset.BLOCK_FILES[CHAIN_BLOCKS[name]] if name in CHAIN_BLOCKS else "pairs.jsonl"
    path = Path(pairs_path) if pairs_path is not None else dataset.OUT / filename
    pair_bytes = path.read_bytes()
    rows = read_records(pair_bytes)
    if name in CHAIN_BLOCKS:
        block = CHAIN_BLOCKS[name]
        dataset.validate(rows, block=block)
        fields = (("contrast_id", "route_id", "comparison_direction", "basic_design_id", "name_rotation_id", "premise_order_id")
                  if block == "determined_comparison" else
                  ("basic_design_id", "name_rotation_id", "premise_order_id"))
        weights = hierarchical_weights(rows, fields)
    elif name == "cardinality_invariance":
        dataset.validate_pairs(rows)
        fields = ("contrast_id", "comparison_direction", "setting_id", "transformation_type",
                  "target_entity_order", "target_template_id")
        weights = hierarchical_weights(rows, fields)
    elif name == "multiplicative_updates":
        dataset.validate(rows)
        fields = ("contrast_id", "comparison_direction", "operation", "actor",
                  "target_entity_order", "target_template_id")
        weights = hierarchical_weights(rows, fields)
    elif name == "arithmetic_boundary_properties":
        dataset.validate(rows)
        fields = ("property_id", "operation", "actor", "contrast_id", "comparison_direction",
                  "target_entity_order", "target_template_id")
        weights = hierarchical_weights(rows, fields)
    elif name == "additive_number_variants":
        dataset.validate(rows)
        fields = ("event_amount", "quantity_offset", "contrast_id", "comparison_direction", "family_id",
                  "target_entity_order", "target_template_id")
        weights = hierarchical_weights(rows, fields)
    else:
        module = "static_cardinality.report_extended" if name == "static_cardinality" else "state_updates.report"
        weights = importlib.import_module("data.quantitative_properties." + module).pair_weights(rows)
    return rows, weights, pair_bytes


def read_records(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def score(records, rows, weights, *, scoring_method=DEFAULT_SCORING_METHOD, score_reduction="mean"):
    """Score all four likelihoods, holding targets fixed by default (no T/F labels)."""
    if scoring_method not in SCORING_METHODS or score_reduction not in ("mean", "sum"):
        raise ValueError("Unknown scoring method or likelihood reduction")
    expected = {row["pair_id"] for row in rows}
    if (len(expected) != len(rows) or set(weights) != expected
            or any(not math.isfinite(w) or w <= 0 for w in weights.values())
            or not math.isclose(math.fsum(weights.values()), 1)):
        raise ValueError("Expected unique pairs and positive, complete weights summing to one")
    lookup = {}
    for record in records:
        pid = record["pair_id"]
        if pid in lookup:
            raise ValueError(f"Duplicate likelihood record: {pid}")
        for field in SCORE_FIELDS:
            value = record.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite likelihood for {pid}: {field}")
        if record.get("score_reduction", score_reduction) != score_reduction:
            raise ValueError("Likelihood reductions must match the declared score_reduction")
        lookup[pid] = record
    if set(lookup) != expected:
        raise ValueError(f"Likelihood records must cover exactly all pairs: {len(expected - set(lookup))} missing, "
                         f"{len(set(lookup) - expected)} unexpected")
    items = []
    for row in rows:
        if [row[f"correct_target_for_context{i}"] for i in (1, 2)] != ["Target1", "Target2"]:
            raise ValueError("Expected C1/T1 and C2/T2 gold alignment")
        record = lookup[row["pair_id"]]
        s11, s12, s21, s22 = (record[field] for field in SCORE_FIELDS)
        margins = (s11 - s21, s22 - s12) if scoring_method == DEFAULT_SCORING_METHOD else (s11 - s12, s22 - s21)
        item = {key: row[key] for key in ("pair_id", "contrast_id", "comparison_direction", "target_entity_order",
                                         "target_template_id", "family_id", "operation", "actor", "branch", "design",
                                         "setting_id", "transformation_type", "property_id", "event_amount",
                                         "quantity_offset", "variant_id", "matched_pair_id", "block", "route_id",
                                         "basic_design_id", "name_rotation_id", "premise_order_id",
                                         "query_subject_name", "query_object_name") if key in row}
        item.update({field: record[field] for field in SCORE_FIELDS})
        item.update(weight=weights[row["pair_id"]], margin1=margins[0], margin2=margins[1],
                    correct1=margins[0] > 0, correct2=margins[1] > 0,
                    pair_accuracy=sum(m > 0 for m in margins) / 2,
                    ties=sum(m == 0 for m in margins))
        items.append(item)
    accuracy = math.fsum(item["weight"] * item["pair_accuracy"] for item in items)
    summary = dict(scoring_method=scoring_method, score_reduction=score_reduction,
                   judgment_axis="target" if scoring_method == DEFAULT_SCORING_METHOD else "context",
                   accuracy=accuracy, paired_rows=len(rows), judgments=2 * len(rows),
                   accuracy_direction1=math.fsum(item["weight"] * item["correct1"] for item in items),
                   accuracy_direction2=math.fsum(item["weight"] * item["correct2"] for item in items),
                   both_directions_correct_accuracy=math.fsum(item["weight"] * (item["correct1"] and item["correct2"]) for item in items),
                   ties=sum(item["ties"] for item in items), ties_count_as_incorrect=True,
                   aggregation="balanced design weights; average correctness of both directional judgments per pair",
                   uncertainty_note="Descriptive results on authored, reused contexts; no independent-sample confidence interval is defined.")
    breakdowns = {}
    for field in ("contrast_id", "family_id", "operation", "actor", "branch", "design", "setting_id",
                  "transformation_type", "target_entity_order", "target_template_id", "property_id",
                  "event_amount", "quantity_offset", "variant_id", "route_id", "basic_design_id",
                  "name_rotation_id", "premise_order_id"):
        groups = defaultdict(list)
        for item in items:
            if field in item and item[field] is not None:
                groups[item[field]].append(item)
        if groups:
            breakdowns[field] = {key: dict(accuracy=math.fsum(i["weight"] * i["pair_accuracy"] for i in group)
                                         / math.fsum(i["weight"] for i in group), paired_rows=len(group),
                                         weight=math.fsum(i["weight"] for i in group),
                                         both_directions_correct_accuracy=math.fsum(i["weight"] * (i["correct1"] and i["correct2"]) for i in group)
                                         / math.fsum(i["weight"] for i in group))
                                 for key, group in sorted(groups.items())}
    if "design" in breakdowns and {"zero_multiply_two", "zero_divide_two"} <= breakdowns.get("operation", {}).keys():
        summary["zero_input_check"] = event_pairs.zero_input_check(items)
    summary["breakdowns"] = breakdowns
    return summary, items


def control_design(name, rows, weights):
    if name not in CONTROL_SUBCATEGORIES:
        raise ValueError(f"No matched control supplement is implemented for {name}")
    if name == "cardinality_invariance":
        from data.quantitative_properties.cardinality_invariance.generate import build_baseline_pairs
        controls = build_baseline_pairs(rows)
        source_to_control = {row["pair_id"]: row["baseline_pair_id"] for row in rows}
    else:
        from data.quantitative_properties.state_updates.final_count_controls import build
        controls, _ = build(rows)
        if any("design" in row for row in rows):
            sources = {r["pair_id"]: r for r in rows}
            for control in controls:
                source = sources[control["source_pair_id"]]
                for field in ("design", "property_id"):
                    if field in source:
                        control[field] = source[field]
                for i in (1, 2):
                    control[f"Context{i}"] = control[f"Context{i}"].replace("Alex has 1 coins", "Alex has 1 coin")
        source_to_control = {row["source_pair_id"]: row["pair_id"] for row in controls}
        if name == "additive_number_variants":
            sources = {row["pair_id"]: row for row in rows}
            for control in controls:
                source = sources[control["source_pair_id"]]
                for field in ("event_amount", "quantity_offset", "variant_id", "matched_pair_id"):
                    control[field] = source[field]
    control_weights = defaultdict(float)
    for pid, control_id in source_to_control.items():
        control_weights[control_id] += weights[pid]
    return controls, dict(control_weights), source_to_control


def matched_outcomes(items, control_items, source_to_control):
    controls = {row["pair_id"]: row for row in control_items}
    outcomes = {key: 0.0 for key in ("both_correct", "control_only_correct", "core_only_correct", "neither_correct")}
    matches = []
    for item in items:
        control = controls[source_to_control[item["pair_id"]]]
        match = dict(pair_id=item["pair_id"], control_pair_id=control["pair_id"], weight=item["weight"])
        for i in (1, 2):
            core_ok, control_ok = item[f"correct{i}"], control[f"correct{i}"]
            key = ("both_correct" if core_ok and control_ok else "control_only_correct" if control_ok else
                   "core_only_correct" if core_ok else "neither_correct")
            outcomes[key] += item["weight"] / 2
            match[f"outcome{i}"] = key
        matches.append(match)
    return outcomes, matches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subcategory", choices=tuple(DATASETS), required=True)
    parser.add_argument("--scores", type=Path, required=True, help="JSONL containing pair_id and all four S11/S12/S21/S22 likelihood fields")
    parser.add_argument("--include-event-pairs", action="store_true",
                        help="Use the expanded design for arithmetic and state updates")
    parser.add_argument("--pairs", type=Path, help="Override the current generated pairs for this subcategory")
    parser.add_argument("--scoring-method", choices=SCORING_METHODS, default=DEFAULT_SCORING_METHOD)
    parser.add_argument("--score-reduction", choices=("mean", "sum"), default="mean")
    parser.add_argument("--control-scores", type=Path, help="Optional matched control likelihoods; controls never enter core accuracy")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, weights, pair_bytes = load_dataset(args.subcategory, args.pairs, include_event_pairs=args.include_event_pairs)
    score_bytes = args.scores.read_bytes()
    options = dict(scoring_method=args.scoring_method, score_reduction=args.score_reduction)
    summary, items = score(read_records(score_bytes), rows, weights, **options)
    summary.update(subcategory=args.subcategory, controls_evaluated=args.control_scores is not None,
                   pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
                   scores_sha256=hashlib.sha256(score_bytes).hexdigest(),
                   report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    extras = {}
    if args.control_scores is not None:
        controls, control_weights, mapping = control_design(args.subcategory, rows, weights)
        control_bytes = args.control_scores.read_bytes()
        control_summary, control_items = score(read_records(control_bytes), controls, control_weights, **options)
        outcomes, matches = matched_outcomes(items, control_items, mapping)
        summary["controls"] = dict(accuracy=control_summary["accuracy"], paired_rows=len(controls),
                                   breakdowns=control_summary["breakdowns"],
                                   core_minus_control_accuracy=summary["accuracy"] - control_summary["accuracy"],
                                   matched_outcomes=outcomes, control_scores_sha256=hashlib.sha256(control_bytes).hexdigest(),
                                   weighting="same source-item weights; shared baseline weights accumulate across matched items")
        extras = {"input_control_scores.jsonl": control_bytes, "input_control_pairs.jsonl": encode_records(controls),
                  "control_item_scores.jsonl": encode_records(control_items), "matched_items.jsonl": encode_records(matches)}
    text = (f"# {args.subcategory}\n\n"
            f"**Balanced {args.scoring_method} accuracy: {summary['accuracy']:.2%}**\n\n"
            f"Both directional judgments receive equal weight; ties are incorrect. Likelihood reduction: {args.score_reduction}.\n\n"
            f"Direction 1: {summary['accuracy_direction1']:.2%}; direction 2: {summary['accuracy_direction2']:.2%}.\n\n"
            f"Both directions correct: {summary['both_directions_correct_accuracy']:.2%}.\n\n")
    if "design" in summary["breakdowns"]:
        text += "### Expanded category score\n\n"
        for field in ("design", "property_id"):
            for label, stats in summary["breakdowns"].get(field, {}).items():
                text += f"- {label} scored {stats['accuracy']:.2%} over {stats['paired_rows']} pairs ({stats['weight']:.1%} weight).\n"
        if "zero_input_check" in summary:
            check = summary["zero_input_check"]
            text += (f"\nBoth operations on zero passed both directions in {check['all_four_correct']} "
                     f"of {check['matched_groups']} matched groups. This check carries no extra weight.\n")
        text += "\n"
    if "controls" in summary:
        text += (f"Matched control accuracy: {summary['controls']['accuracy']:.2%}. "
                 "Controls are reported separately and do not enter the core score.\n\n")
    else:
        text += "Optional controls were not evaluated.\n\n"
    text += summary["uncertainty_note"] + "\n"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    outputs = {"input_pairs.jsonl": pair_bytes, "input_scores.jsonl": score_bytes,
               "item_scores.jsonl": encode_records(items),
               "summary.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode(),
               "report.md": text.encode(), **extras}
    for filename, data in outputs.items():
        (args.output_dir / filename).write_bytes(data)
    print(text)


def encode_records(rows):
    return "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode("utf-8")


if __name__ == "__main__":
    main()
