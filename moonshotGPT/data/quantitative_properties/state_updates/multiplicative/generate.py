#!/usr/bin/env python3
"""Small multiplicative update draft: four factors, two actors, exact counts."""
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.state_updates import generate as additive

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.1"
OPERATIONS = {
    "double": dict(numerator=2, denominator=1, text="A bank doubles {name}'s coin count.", closure="no_other_changes"),
    "triple": dict(numerator=3, denominator=1, text="A bank triples {name}'s coin count.", closure="nothing_else_changes"),
    "halve": dict(numerator=1, denominator=2, text="A bank takes half of {name}'s coins.", closure="nothing_else_changes"),
    "reduce_to_third": dict(numerator=1, denominator=3, text="A bank takes two thirds of {name}'s coins.", closure="no_other_changes"),
}
FAMILIES = (
    dict(family_id="target_double", operation="double", actor="A", initial_A=(3, 4, 5), initial_B=8),
    dict(family_id="reference_double", operation="double", actor="B", initial_A=(7, 8, 9), initial_B=4),
    dict(family_id="target_triple", operation="triple", actor="A", initial_A=(2, 3, 4), initial_B=9),
    dict(family_id="reference_triple", operation="triple", actor="B", initial_A=(8, 9, 10), initial_B=3),
    dict(family_id="target_halve", operation="halve", actor="A", initial_A=(10, 12, 14), initial_B=6),
    dict(family_id="reference_halve", operation="halve", actor="B", initial_A=(5, 6, 7), initial_B=12),
    dict(family_id="target_reduce_to_third", operation="reduce_to_third", actor="A", initial_A=(15, 18, 21), initial_B=6),
    dict(family_id="reference_reduce_to_third", operation="reduce_to_third", actor="B", initial_A=(5, 6, 7), initial_B=18),
)


def scale_gold(initial, operation, actor):
    if set(initial) != {"A", "B"} or any(type(n) is not int or n < 0 for n in initial.values()):
        raise ValueError("Expected two nonnegative integer inventories")
    if operation not in OPERATIONS or actor not in additive.NAMES:
        raise ValueError("Unknown scaling operation or actor")
    definition = OPERATIONS[operation]
    numerator, denominator = definition["numerator"], definition["denominator"]
    scaled = initial[actor] * numerator
    if scaled % denominator:
        raise ValueError("Division must produce an exact whole-object count")
    final = dict(initial)
    final[actor] = scaled // denominator
    initial_gap, final_gap = initial["A"] - initial["B"], final["A"] - final["B"]
    start, end = additive.relation(initial_gap), additive.relation(final_gap)
    transition = ("reaches_equality" if final_gap == 0 else "leaves_equality" if initial_gap == 0 else
                  "crosses_order" if start != end else "preserves_order")
    return dict(basis="multiplicative_state_update", initial=dict(initial), final=final,
                operation=operation, actor=actor, scale_numerator=numerator, scale_denominator=denominator,
                external_coin_change=final[actor] - initial[actor], initial_gap=initial_gap, final_gap=final_gap,
                initial_relation=start, relation_A_to_B=end, transition=transition)


def contexts():
    rows = []
    for family in FAMILIES:
        definition = OPERATIONS[family["operation"]]
        action = definition["text"].format(name=additive.NAMES[family["actor"]])
        closure_id = definition["closure"]
        for a in family["initial_A"]:
            initial = {"A": a, "B": family["initial_B"]}
            gold = scale_gold(initial, family["operation"], family["actor"])
            text = f"Alex has {a} coins; Sam has {family['initial_B']}. {action} {additive.CLOSURES[closure_id]}"
            rows.append(dict(context_id=family["family_id"] + "__" + gold["relation_A_to_B"],
                             family_id=family["family_id"], operation=family["operation"], actor=family["actor"],
                             closure_template_id=closure_id, event_text=action, context=text,
                             context_words=len(text.split()), expected_relation=gold["relation_A_to_B"],
                             gold=gold, review_status="pending_user_review"))
    return rows


def build():
    lookup = {(c["family_id"], c["expected_relation"]): c for c in contexts()}
    rows = []
    for family, comparison, order in itertools.product(FAMILIES, additive.COMPARISONS, additive.ORDERS):
        contrast, direction, first, second = comparison
        pid = "__".join((family["family_id"], contrast, direction, order))
        labels = (first, "unequal" if contrast == "equal_unequal" else second)
        row = dict(version=VERSION, pair_id=pid, family_id=family["family_id"],
                   Domain="custom-quantitative-properties", subcategory="multiplicative_state_updates",
                   operation=family["operation"], actor=family["actor"], contrast_id=contrast,
                   comparison_direction=direction, target_entity_order=order, target_template_id="plain",
                   ConceptA=additive.subject_relation(labels[0], order), ConceptB=additive.subject_relation(labels[1], order),
                   TargetDiff="concept swap", review_status="pending_user_review")
        for j, label in enumerate(labels, 1):
            row[f"Target{j}"] = additive.target(label, order, "plain")
            row[f"target{j}_relation"] = additive.subject_relation(label, order)
        for i, label in enumerate((first, second), 1):
            context = lookup[family["family_id"], label]
            row[f"Context{i}"] = context["context"]
            row[f"context{i}_id"] = context["context_id"]
            row[f"gold{i}"] = deepcopy(context["gold"])
            truth = [additive.predicate_holds(row[f"target{j}_relation"], label, order) for j in (1, 2)]
            if sum(truth) != 1:
                raise ValueError("Ambiguous target choices")
            row[f"correct_target_for_context{i}"] = f"Target{truth.index(True) + 1}"
        rows.append(row)
    return rows


def validate(rows):
    expected = {r["pair_id"]: r for r in build()}
    if len(rows) != 80 or len({r["pair_id"] for r in rows}) != 80:
        raise ValueError("Expected 80 unique multiplicative pairs")
    for row in rows:
        if row["pair_id"] not in expected or row != expected[row["pair_id"]]:
            raise ValueError("Pair differs from the authored scaling design")
        for i in (1, 2):
            g = row[f"gold{i}"]
            if scale_gold(g["initial"], g["operation"], g["actor"]) != g:
                raise ValueError("Incorrect multiplicative arithmetic")
            if not 1 <= len(row[f"Context{i}"].split()) <= 20 or not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Context or target exceeds 20 words")
            truth = [additive.predicate_holds(row[f"target{j}_relation"], g["relation_A_to_B"], row["target_entity_order"]) for j in (1, 2)]
            if sum(truth) != 1 or row[f"correct_target_for_context{i}"] != f"Target{truth.index(True) + 1}":
                raise ValueError("Target gold disagrees with final counts")
    for family in FAMILIES:
        group = [c for c in contexts() if c["family_id"] == family["family_id"]]
        if {c["expected_relation"] for c in group} != {"more", "equal", "fewer"}:
            raise ValueError("Every scaling operation must cover all three outcomes")
        if {c["gold"]["transition"] for c in group} != {"crosses_order", "reaches_equality", "preserves_order"}:
            raise ValueError("Every operation must cover crossing, equality and non-crossing")
        if len({c["gold"]["initial_relation"] for c in group}) != 1 or len({c["event_text"] for c in group}) != 1:
            raise ValueError("Initial order and event wording must stay fixed within a family")


def generate(out=OUT):
    rows = build()
    validate(rows)
    core = contexts()
    out.mkdir(parents=True, exist_ok=True)
    additive.write_jsonl(out / "contexts.jsonl", core)
    additive.write_jsonl(out / "pairs.jsonl", rows)
    flat = [{k: v for k, v in row.items() if k not in ("gold1", "gold2")} for row in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes = [dict(probe_id=row["pair_id"] + f"__C{i}", pair_id=row["pair_id"], context_id=row[f"context{i}_id"],
                   context=row[f"Context{i}"], targets=[row["Target1"], row["Target2"]],
                   correct_target_index=i - 1, target_entity_order=row["target_entity_order"], gold=row[f"gold{i}"])
              for row in rows for i in (1, 2)]
    additive.write_jsonl(out / "probes.jsonl", probes)
    control_manifest = additive.final_count_controls.write(out, rows)
    overview = ["# Multiplicative state updates: 24 underlying contexts", "",
                "Four scale changes × two actors × three final outcomes. All division results are exact whole numbers.",
                "Eight families support 80 paired rows with five comparisons and two target perspectives, using plain targets.",
                "One scaling event occurs; the bank is external to both compared people. No model evaluation has run.", ""]
    for family in FAMILIES:
        overview += [f"## {family['family_id']}", ""]
        for context in (c for c in core if c["family_id"] == family["family_id"]):
            g = context["gold"]
            overview += [f"**{context['expected_relation']} ({g['transition']}; {context['context_words']} words)**", "",
                         context["context"], "",
                         f"Check Alex/Sam: {g['initial']['A']}/{g['initial']['B']} → {g['final']['A']}/{g['final']['B']}.", ""]
    overview += ["## Matched final-count controls", "",
                 "An additional 80 control pairs (160 probes) state the computed final counts directly.",
                 "They reuse 13 distinct count-only contexts, with identical target choices, perspective and correct answers.",
                 "Controls are exported separately and do not increase the core size. Join on source_pair_id.",
                 "Inspect [each update alongside its control](final_count_review.md).", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    review = ["# Multiplicative state updates: all 80 paired rows", "", "Draft for review; plain targets and both perspectives.", ""]
    for row in rows:
        review += [f"## {row['pair_id']}", "", f"**T1:** {row['Target1']}", "", f"**T2:** {row['Target2']}", ""]
        for i in (1, 2):
            review += [f"**C{i} (correct Target{i}):** {row[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(row[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("contexts.jsonl", "pairs.jsonl", "pairs.csv", "probes.jsonl", "overview.md", "review.md") + additive.final_count_controls.FILES
    manifest = dict(version=VERSION, status="draft_awaiting_human_review", evaluated=False,
                    subcategory="multiplicative_state_updates", unique_contexts=len(core), paired_rows=len(rows),
                    context_records=len(probes), operation_types=8, scale_changes=list(OPERATIONS),
                    contexts_by_operation=dict(Counter(c["operation"] for c in core)),
                    pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    target_templates=["plain"], target_entity_orders=list(additive.ORDERS),
                    context_word_limit=20, max_context_words=max(c["context_words"] for c in core),
                    exact_integer_division=True, aggregate_score_defined=True,
                    default_scoring_method="ewok_context_sensitivity", aggregate_reporter="../../report.py",
                    final_count_controls=control_manifest,
                    source_sha256={"multiplicative/generate.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   "generate.py": hashlib.sha256(Path(additive.__file__).read_bytes()).hexdigest(),
                                   "final_count_controls.py": hashlib.sha256(Path(additive.final_count_controls.__file__).read_bytes()).hexdigest()},
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation="passed: exact rational scaling, unchanged nonactor, fixed initial ordering, all three final relations, perspective, 20-word limit, matched final-count controls")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate()
    print(json.dumps({k: m[k] for k in ("unique_contexts", "paired_rows", "context_records", "pairs_by_contrast", "max_context_words")}, indent=2))
