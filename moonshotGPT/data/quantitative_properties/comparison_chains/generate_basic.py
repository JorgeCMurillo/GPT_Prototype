#!/usr/bin/env python3
"""Construct only the 19 basic comparison-chain designs for wording review."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.1-basic"
NAMES = {"A": "Alex", "B": "Sam", "C": "Lee"}
RELATIONS = ("lt", "eq", "gt")
SYMBOLS = {"lt": "<", "eq": "=", "gt": ">", "ne": "≠"}
PATTERNS = {
    "strict_greater": ("gt", "gt"),
    "strict_less": ("lt", "lt"),
    "equal_first_greater": ("eq", "gt"),
    "equal_first_less": ("eq", "lt"),
    "equal_second_greater": ("gt", "eq"),
    "equal_second_less": ("lt", "eq"),
    "all_equal": ("eq", "eq"),
    "undetermined_above_middle": ("gt", "lt"),
    "undetermined_below_middle": ("lt", "gt"),
}
ROUTES = {
    "strict": ("strict_greater", "strict_less"),
    "equal_first": ("equal_first_greater", "equal_first_less"),
    "equal_second": ("equal_second_greater", "equal_second_less"),
}
DETERMINACY_DESIGNS = (
    ("strict", "strict_greater", "undetermined_above_middle", "greater"),
    ("equal_first", "equal_first_greater", "undetermined_below_middle", "greater"),
    ("equal_second", "equal_second_less", "undetermined_below_middle", "less"),
    ("all_equal", "all_equal", "undetermined_above_middle", "equal"),
)
TARGETS = {
    "greater_less": ("Alex has more coins than Lee.", "Alex has fewer coins than Lee."),
    "equal_greater": ("Alex's coin count is equal to Lee's.", "Alex's coin count is greater than Lee's."),
    "equal_less": ("Alex's coin count is equal to Lee's.", "Alex's coin count is less than Lee's."),
    "equal_unequal": ("Alex and Lee have equal numbers of coins.", "Alex and Lee have unequal numbers of coins."),
    "determined_undetermined": ("These facts tell us how Alex's and Lee's counts compare.",
                               "These facts don't tell us how Alex's and Lee's counts compare."),
}


def relation(a, b):
    return "gt" if a > b else "lt" if a < b else "eq"


def possibilities(premises):
    """Ranks 0/1/2 represent every possible relative ordering/tie of 3 counts."""
    consistent = []
    for counts in itertools.product(range(3), repeat=3):
        values = dict(zip(NAMES, counts))
        if all(relation(values[p["subject"]], values[p["object"]]) == p["relation"] for p in premises):
            consistent.append(values)
    if not consistent:
        raise ValueError("Inconsistent chain premises")
    return [r for r in RELATIONS if any(relation(v["A"], v["C"]) == r for v in consistent)]


def render_premise(premise):
    subject, other = (NAMES[premise[k]] for k in ("subject", "object"))
    if premise["relation"] == "eq":
        return f"{subject} and {other} have equal numbers of coins."
    # Keep 'more' as the comparative word in both strict directions.
    if premise["relation"] == "lt":
        subject, other = other, subject
    return f"{subject} has more coins than {other}."


def contexts():
    rows = []
    for pattern, (first, second) in PATTERNS.items():
        premises = [dict(subject="A", relation=first, object="B"),
                    dict(subject="B", relation=second, object="C")]
        possible = possibilities(premises)
        text = " ".join(render_premise(p) for p in premises)
        rows.append(dict(context_id="chain_basic__" + pattern, pattern_id=pattern,
                         context=text, context_words=len(text.split()), premises=premises,
                         premise_symbols=f"A {SYMBOLS[first]} B; B {SYMBOLS[second]} C",
                         gold=dict(basis="all_consistent_relative_orderings", query_subject="A", query_object="C",
                                   possible_relations=possible, determined=len(possible) == 1)))
    return rows


def target_holds(predicate, possible):
    if predicate == "determined":
        return len(possible) == 1
    if predicate == "undetermined":
        return len(possible) > 1
    return all(r != "eq" for r in possible) if predicate == "ne" else all(r == predicate for r in possible)


def build():
    lookup = {c["pattern_id"]: c for c in contexts()}
    rows = []

    def add(contrast, route, first, second, labels, direction):
        pair_id = "chain_basic__" + "__".join((contrast, route, direction))
        row = dict(version=VERSION, pair_id=pair_id, design_id=pair_id,
                   Domain="custom-quantitative-properties", subcategory="comparison_chains_basic",
                   block="determinacy" if contrast == "determined_undetermined" else "determined_comparison",
                   contrast_id=contrast, route_id=route, comparison_direction=direction,
                   target_entity_order="A_C", target_template_id="basic_minimal",
                   Target1=TARGETS[contrast][0], Target2=TARGETS[contrast][1],
                   target1_predicate=labels[0], target2_predicate=labels[1], review_status="pending_user_review")
        for i, pattern in enumerate((first, second), 1):
            context = lookup[pattern]
            row[f"Context{i}"] = context["context"]
            row[f"context{i}_id"] = context["context_id"]
            row[f"pattern{i}_id"] = pattern
            row[f"premises{i}"] = deepcopy(context["premises"])
            row[f"gold{i}"] = deepcopy(context["gold"])
            truth = [target_holds(p, context["gold"]["possible_relations"]) for p in labels]
            if truth != ([True, False] if i == 1 else [False, True]):
                raise ValueError("Expected exactly one supported target, with C1/T1 and C2/T2 alignment")
            row[f"correct_target_for_context{i}"] = f"Target{i}"
        rows.append(row)

    for route, (greater, less) in ROUTES.items():
        add("greater_less", route, greater, less, ("gt", "lt"), "both")
    for route, (greater, less) in ROUTES.items():
        add("equal_greater", route, "all_equal", greater, ("eq", "gt"), "greater")
    for route, (greater, less) in ROUTES.items():
        add("equal_less", route, "all_equal", less, ("eq", "lt"), "less")
    for route, (greater, less) in ROUTES.items():
        add("equal_unequal", route, "all_equal", greater, ("eq", "ne"), "greater")
        add("equal_unequal", route, "all_equal", less, ("eq", "ne"), "less")
    for route, determined, undetermined, direction in DETERMINACY_DESIGNS:
        add("determined_undetermined", route, determined, undetermined,
            ("determined", "undetermined"), direction)
    return rows


def validate(rows):
    expected = {r["pair_id"]: r for r in build()}
    if len(rows) != 19 or len({r["pair_id"] for r in rows}) != 19:
        raise ValueError("Expected exactly 19 unique basic paired designs")
    for row in rows:
        if row != expected.get(row["pair_id"]):
            raise ValueError("Basic design differs from its premises, minimal targets or gold")
        for i in (1, 2):
            if not 1 <= len(row[f"Context{i}"].split()) <= 20 or not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Context or target exceeds the 20-word limit")
            if possibilities(row[f"premises{i}"]) != row[f"gold{i}"]["possible_relations"]:
                raise ValueError("Endpoint gold differs from the premise constraints")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def generate(out=OUT):
    rows, core = build(), contexts()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pairs.jsonl", rows)
    write_jsonl(out / "contexts.jsonl", core)
    csv_rows = [{key: value for key, value in row.items() if key not in ("premises1", "premises2", "gold1", "gold2")} for row in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    review = ["# Comparison chains: the 19 basic paired designs", "",
              "Draft for review: 15 determined-comparison pairs and four determinacy pairs, using nine distinct contexts.",
              "A = Alex; B = Sam; C = Lee. Count coins throughout; no quantities change.",
              "Each pair uses the same two targets for both contexts. C1 supports T1; C2 supports T2.",
              "No surface expansion, aggregate scorer, controls or model evaluation are included in this draft.", "",
              "## All nine underlying premise patterns", "",
              "| Pattern | Premises | Possible Alex–Lee relations |", "| --- | --- | --- |"]
    for c in core:
        possibilities_text = ", ".join(SYMBOLS[r] for r in c["gold"]["possible_relations"])
        review.append(f"| {c['pattern_id']} | {c['premise_symbols']} | {possibilities_text} |")
    previous_block = None
    for number, row in enumerate(rows, 1):
        if row["block"] != previous_block:
            review += ["", "## " + row["block"].replace("_", " ").capitalize(), ""]
            previous_block = row["block"]
        review += [f"### {number}. {row['contrast_id']} / {row['route_id']} / {row['comparison_direction']}", "",
                   f"ID: `{row['pair_id']}`", "",
                   f"**Context 1:** {row['Context1']}", "", f"**Context 2:** {row['Context2']}", "",
                   f"**Target 1:** {row['Target1']}", "", f"**Target 2:** {row['Target2']}", ""]
        for i in (1, 2):
            g = row[f"gold{i}"]
            description = (f"Alex {SYMBOLS[g['possible_relations'][0]]} Lee" if g["determined"] else
                           "Alex can have fewer, equal or more coins than Lee; the premises do not fix the comparison")
            review += [f"C{i}: {description}; supports Target{i}.", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("pairs.jsonl", "contexts.jsonl", "pairs.csv", "review.md")
    manifest = dict(version=VERSION, status="basic_designs_awaiting_wording_review", paired_rows=len(rows),
                    unique_contexts=len(core), pair_context_records=2 * len(rows),
                    designs_by_block=dict(Counter(r["block"] for r in rows)),
                    designs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    determined_patterns=7, undetermined_patterns=2, premise_count=2, entities=NAMES,
                    context_word_limit=20, max_context_words=max(c["context_words"] for c in core),
                    max_target_words=max(len(r[f"Target{i}"].split()) for r in rows for i in (1, 2)),
                    validation="passed: all 27 rank assignments cover every ordering/tie of three counts; paired target entailment; exact 19-design coverage; 20-word limit",
                    surface_expansion_implemented=False, aggregate_scoring_implemented=False, evaluated=False,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
