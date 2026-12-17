#!/usr/bin/env python3
"""Identity and zero properties: 42 contexts, 124 paired comparisons."""
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.state_updates import generate as additive

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.1"
PROPERTIES = ("identity", "multiply_zero", "zero_input", "self_division")
OPERATIONS = {
    "add_zero": dict(property_id="identity", kind="add", operand=0,
                     text="{name} receives zero coins from a bank."),
    "subtract_zero": dict(property_id="identity", kind="subtract", operand=0,
                          text="{name} gives a banker zero coins."),
    "multiply_one": dict(property_id="identity", kind="multiply", operand=1,
                         text="A bank multiplies {name}'s coin count by one."),
    "divide_one": dict(property_id="identity", kind="divide", operand=1,
                       text="A bank divides {name}'s coin count by one."),
    "multiply_zero": dict(property_id="multiply_zero", kind="multiply", operand=0,
                          text="A bank multiplies {name}'s coin count by zero."),
    "zero_multiply_two": dict(property_id="zero_input", kind="multiply", operand=2,
                              text="A bank multiplies {name}'s coin count by two."),
    "zero_divide_two": dict(property_id="zero_input", kind="divide", operand=2,
                            text="A bank divides {name}'s coin count by two."),
    "divide_self": dict(property_id="self_division", kind="divide", operand="self",
                        text="A bank divides {name}'s coin count by six."),
}


def arithmetic_gold(initial, operation, actor):
    if set(initial) != {"A", "B"} or any(type(n) is not int or n < 0 for n in initial.values()):
        raise ValueError("Expected two nonnegative integer inventories")
    if operation not in OPERATIONS or actor not in additive.NAMES:
        raise ValueError("Unknown arithmetic operation or actor")
    definition = OPERATIONS[operation]
    n = initial[actor]
    if definition["property_id"] == "zero_input" and n != 0:
        raise ValueError("Zero-input properties require a zero starting count")
    operand = n if definition["operand"] == "self" else definition["operand"]
    kind = definition["kind"]
    if kind == "add":
        result = n + operand
    elif kind == "subtract":
        result = n - operand
    elif kind == "multiply":
        result = n * operand
    else:
        if operand == 0:
            raise ValueError("Division by zero is undefined and excluded")
        if n % operand:
            raise ValueError("Division must leave an exact whole-object count")
        result = n // operand
    if result < 0:
        raise ValueError("Negative inventories are excluded")
    final = dict(initial)
    final[actor] = result
    start_gap, end_gap = initial["A"] - initial["B"], final["A"] - final["B"]
    start, end = additive.relation(start_gap), additive.relation(end_gap)
    transition = ("preserves_equality" if start_gap == end_gap == 0 else
                  "reaches_equality" if end_gap == 0 else "leaves_equality" if start_gap == 0 else
                  "preserves_order" if start == end else "crosses_order")
    return dict(basis="exact_arithmetic_property", property_id=definition["property_id"],
                operation=operation, actor=actor, arithmetic_kind=kind, operand=operand,
                initial=dict(initial), final=final, initial_gap=start_gap, final_gap=end_gap,
                initial_relation=start, relation_A_to_B=end, transition=transition,
                actor_count_preserved=n == result)


def contexts():
    rows = []
    for operation, actor in itertools.product(OPERATIONS, additive.NAMES):
        definition = OPERATIONS[operation]
        property_id = definition["property_id"]
        if property_id == "identity":
            inventories = ((n, 6) for n in (4, 6, 8))
        elif property_id == "multiply_zero":
            inventories = ((8, n) for n in (0, 6))
        elif property_id == "zero_input":
            inventories = ((0, n) for n in (0, 6))
        else:
            inventories = ((6, n) for n in (0, 1, 2))
        other = "B" if actor == "A" else "A"
        family_id = f"arithmetic__{operation}__{actor}"
        action = definition["text"].format(name=additive.NAMES[actor])
        for actor_count, other_count in inventories:
            initial = {actor: actor_count, other: other_count}
            gold = arithmetic_gold(initial, operation, actor)
            text = (f"Alex has {initial['A']} coins; Sam has {initial['B']}. "
                    + action + " No other changes occur.")
            rows.append(dict(context_id=family_id + "__" + gold["relation_A_to_B"],
                             family_id=family_id, property_id=property_id, operation=operation, actor=actor,
                             context=text, context_words=len(text.split()), event_text=action,
                             expected_relation=gold["relation_A_to_B"], gold=gold,
                             review_status="pending_user_review"))
    return rows


def build():
    lookup = {(c["family_id"], c["expected_relation"]): c for c in contexts()}
    families = {c["family_id"]: c for c in contexts()}
    rows = []
    for family_id, family in families.items():
        for comparison, order in itertools.product(additive.COMPARISONS, additive.ORDERS):
            contrast, direction, first, second = comparison
            # Zero families have only two possible outcomes, so omit unsupported comparisons.
            if (family_id, first) not in lookup or (family_id, second) not in lookup:
                continue
            labels = (first, "unequal" if contrast == "equal_unequal" else second)
            row = dict(version=VERSION, pair_id="__".join((family_id, contrast, direction, order)),
                       Domain="custom-quantitative-properties", subcategory="arithmetic_boundary_properties",
                       property_id=family["property_id"], family_id=family_id,
                       operation=family["operation"], actor=family["actor"],
                       contrast_id=contrast, comparison_direction=direction,
                       target_entity_order=order, target_template_id="plain", polarity_id="affirmative",
                       ConceptA=additive.subject_relation(labels[0], order),
                       ConceptB=additive.subject_relation(labels[1], order),
                       TargetDiff="concept swap", review_status="pending_user_review")
            for j, label in enumerate(labels, 1):
                row[f"Target{j}"] = additive.target(label, order, "plain")
                row[f"target{j}_relation"] = additive.subject_relation(label, order)
            for i, label in enumerate((first, second), 1):
                context = lookup[family_id, label]
                row[f"Context{i}"] = context["context"]
                row[f"context{i}_id"] = context["context_id"]
                row[f"context{i}_words"] = context["context_words"]
                row[f"gold{i}"] = deepcopy(context["gold"])
                truth = [additive.predicate_holds(row[f"target{j}_relation"], label, order) for j in (1, 2)]
                if sum(truth) != 1:
                    raise ValueError("Exactly one target must be true")
                row[f"correct_target_for_context{i}"] = f"Target{truth.index(True) + 1}"
            rows.append(row)
    return rows


def validate(rows):
    expected = {r["pair_id"]: r for r in build()}
    if len(rows) != 124 or len({r["pair_id"] for r in rows}) != 124:
        raise ValueError("Expected 124 unique property pairs")
    core = contexts()
    if len(core) != 42 or len({c["context"] for c in core}) != 42:
        raise ValueError("Expected 42 distinct property contexts")
    for context in core:
        gold = context["gold"]
        if arithmetic_gold(gold["initial"], gold["operation"], gold["actor"]) != gold:
            raise ValueError("Incorrect arithmetic property gold")
    for row in rows:
        if row != expected.get(row["pair_id"]):
            raise ValueError("Pair differs from the property design or its valid outcomes")
        for i in (1, 2):
            if not 1 <= len(row[f"Context{i}"].split()) <= 20 or not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Context or target exceeds the 20-word limit")
            if row[f"correct_target_for_context{i}"] != f"Target{i}":
                raise ValueError("Expected C1/T1 and C2/T2 alignment")


def generate(out=OUT):
    rows, core = build(), contexts()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    additive.write_jsonl(out / "contexts.jsonl", core)
    additive.write_jsonl(out / "pairs.jsonl", rows)
    flat = [{k: v for k, v in row.items() if k not in ("gold1", "gold2")} for row in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes = [dict(probe_id=row["pair_id"] + f"__C{i}", pair_id=row["pair_id"],
                   context_id=row[f"context{i}_id"], property_id=row["property_id"],
                   family_id=row["family_id"], operation=row["operation"], actor=row["actor"],
                   context=row[f"Context{i}"], targets=[row["Target1"], row["Target2"]],
                   correct_target_index=i - 1, target_entity_order=row["target_entity_order"], gold=row[f"gold{i}"])
              for row in rows for i in (1, 2)]
    additive.write_jsonl(out / "probes.jsonl", probes)
    controls = additive.final_count_controls.write(out, rows)
    overview = ["# Arithmetic identity and zero properties: all 42 contexts", "",
                "124 paired rows; 248 probes. Both affected people and both target perspectives are covered.",
                "Identity: +0, -0, ×1, ÷1. Zero: ×0, 0×2, 0÷2. Positive self-division: n÷n=1.",
                "Zero families include only feasible equal/unequal directions; division by zero is excluded.",
                "All counts stay nonnegative integers. One wording family; at most 20 words per context/target.",
                "Default context-sensitivity reporting: data/quantitative_properties/report.py --subcategory arithmetic_boundary_properties.",
                "Optional final-count controls are separate; see final_count_review.md.",
                "Draft awaiting human wording review and model evaluation.", ""]
    for property_id in PROPERTIES:
        overview += [f"## {property_id}", ""]
        for context in (c for c in core if c["property_id"] == property_id):
            gold = context["gold"]
            overview += [f"### {context['context_id']}", "", context["context"], "",
                         f"Alex/Sam: {gold['initial']['A']}/{gold['initial']['B']} → "
                         f"{gold['final']['A']}/{gold['final']['B']}; relation: {gold['relation_A_to_B']}.", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    review = ["# Arithmetic boundary properties: all 124 paired rows", "", "Draft awaiting wording review.", ""]
    for row in rows:
        review += [f"## {row['pair_id']}", "", f"**T1:** {row['Target1']}", "", f"**T2:** {row['Target2']}", ""]
        for i in (1, 2):
            review += [f"**C{i} (correct Target{i}):** {row[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(row[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("contexts.jsonl", "pairs.jsonl", "pairs.csv", "probes.jsonl", "overview.md", "review.md") + additive.final_count_controls.FILES
    manifest = dict(version=VERSION, subcategory="arithmetic_boundary_properties", status="draft_awaiting_human_review", evaluated=False,
                    unique_contexts=len(core), paired_rows=len(rows), context_records=len(probes),
                    property_weights={p: 0.25 for p in PROPERTIES},
                    contexts_by_property=dict(Counter(c["property_id"] for c in core)),
                    pairs_by_property=dict(Counter(r["property_id"] for r in rows)),
                    pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    operation_types=len(OPERATIONS), affected_people=list(additive.NAMES),
                    target_templates=["plain"], target_entity_orders=list(additive.ORDERS),
                    context_word_limit=20, max_context_words=max(c["context_words"] for c in core),
                    division_by_zero_included=False, exact_integer_division=True,
                    aggregate_score_defined=True, default_scoring_method="ewok_context_sensitivity", aggregate_reporter="../report.py",
                    aggregation="equal properties; equal operations within property; equal actors; equal available contrast blocks; equal unequal directions; equal target perspectives",
                    final_count_controls=controls,
                    source_sha256={"generate.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   "../state_updates/generate.py": hashlib.sha256(Path(additive.__file__).read_bytes()).hexdigest(),
                                   "../state_updates/final_count_controls.py": hashlib.sha256(Path(additive.final_count_controls.__file__).read_bytes()).hexdigest()},
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation="passed: 42-context design, 124 pairs, exact arithmetic, feasible outcomes, target perspectives, 20-word limit and matched final-count controls",
                    uncertainty_note="Authored contexts and repeated comparisons are not independent samples; no confidence interval is defined.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest = generate()
    print(json.dumps({k: manifest[k] for k in ("unique_contexts", "paired_rows", "context_records", "pairs_by_property", "pairs_by_contrast")}, indent=2))
