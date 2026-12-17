#!/usr/bin/env python3
"""Compact numeric state-update core: 18 contexts, 120 paired rows; no inference."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

try:
    from . import final_count_controls
except ImportError:
    import final_count_controls

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.3"
ORDERS = ("A_B", "B_A")
TEMPLATES = ("plain", "explicit_number")
NAMES = {"A": "Alex", "B": "Sam"}
CLOSURES = {
    "no_other_changes": "No other changes occur.",
    "nothing_else_changes": "Nothing else changes.",
    "neither_count_otherwise": "Neither count changes otherwise.",
}
CONTRASTS = ("greater_less", "equal_greater", "equal_unequal", "equal_less")
COMPARISONS = (
    ("greater_less", "both", "more", "fewer"),
    ("equal_greater", "more", "equal", "more"),
    ("equal_unequal", "more", "equal", "more"),
    ("equal_unequal", "fewer", "equal", "fewer"),
    ("equal_less", "fewer", "equal", "fewer"),
)
FAMILIES = (
    dict(family_id="target_gain", initial_A=(5, 6, 7), initial_B=8, closure_template_id="no_other_changes",
         event=dict(kind="external_gain", actor="A", amount=2)),
    dict(family_id="target_loss", initial_A=(7, 8, 9), initial_B=6, closure_template_id="nothing_else_changes",
         event=dict(kind="external_loss", actor="A", amount=2)),
    dict(family_id="reference_gain", initial_A=(7, 8, 9), initial_B=6, closure_template_id="neither_count_otherwise",
         event=dict(kind="external_gain", actor="B", amount=2)),
    dict(family_id="reference_loss", initial_A=(5, 6, 7), initial_B=8, closure_template_id="no_other_changes",
         event=dict(kind="external_loss", actor="B", amount=2)),
    dict(family_id="reference_to_target", initial_A=(3, 4, 5), initial_B=8, closure_template_id="nothing_else_changes",
         event=dict(kind="transfer", giver="B", receiver="A", amount=2)),
    dict(family_id="target_to_reference", initial_A=(7, 8, 9), initial_B=4, closure_template_id="neither_count_otherwise",
         event=dict(kind="transfer", giver="A", receiver="B", amount=2)),
)


def relation(gap):
    return "more" if gap > 0 else "fewer" if gap < 0 else "equal"


def update_gold(initial, event):
    """Apply one exhaustive event; external exchange and transfer are distinct."""
    if set(initial) != {"A", "B"} or any(type(n) is not int or n < 0 for n in initial.values()):
        raise ValueError("Expected two nonnegative integer inventories")
    amount = event["amount"]
    if type(amount) is not int or amount <= 0:
        raise ValueError("Event amount must be a positive integer")
    final = dict(initial)
    kind = event["kind"]
    if kind in ("external_gain", "external_loss"):
        actor = event["actor"]
        if actor not in NAMES:
            raise ValueError("Unknown actor")
        final[actor] += amount if kind == "external_gain" else -amount
    elif kind == "transfer":
        giver, receiver = event["giver"], event["receiver"]
        if giver not in NAMES or receiver not in NAMES or giver == receiver:
            raise ValueError("Transfer needs two distinct participants")
        final[giver] -= amount
        final[receiver] += amount
    else:
        raise ValueError("Unknown event kind")
    if any(n < 0 for n in final.values()):
        raise ValueError("Cannot give away more objects than are available")
    initial_gap, final_gap = initial["A"] - initial["B"], final["A"] - final["B"]
    initial_relation, final_relation = relation(initial_gap), relation(final_gap)
    transition = ("reaches_equality" if final_gap == 0 else
                  "leaves_equality" if initial_gap == 0 else
                  "crosses_order" if initial_relation != final_relation else "preserves_order")
    return dict(basis="exact_state_update", initial=dict(initial), event=deepcopy(event),
                final=final, initial_gap=initial_gap, final_gap=final_gap,
                initial_relation=initial_relation, relation_A_to_B=final_relation, transition=transition)


def render_context(initial, event, closure_template_id):
    text = f"Alex has {initial['A']} coins; Sam has {initial['B']}. "
    if event["kind"] == "external_gain":
        text += f"{NAMES[event['actor']]} receives {event['amount']} coins from a bank. "
    elif event["kind"] == "external_loss":
        text += f"{NAMES[event['actor']]} gives a banker {event['amount']} coins. "
    else:
        text += f"{NAMES[event['giver']]} gives {NAMES[event['receiver']]} {event['amount']} coins. "
    return text + CLOSURES[closure_template_id]


def contexts():
    rows = []
    for family in FAMILIES:
        for initial_A in family["initial_A"]:
            initial = {"A": initial_A, "B": family["initial_B"]}
            gold = update_gold(initial, family["event"])
            closure_id = family["closure_template_id"]
            text = render_context(initial, family["event"], closure_id)
            rows.append(dict(context_id=family["family_id"] + "__" + gold["relation_A_to_B"],
                             family_id=family["family_id"], closure_template_id=closure_id,
                             context=text, context_words=len(text.split()), gold=gold))
    return rows


def subject_relation(canonical, order):
    if order not in ORDERS:
        raise ValueError("Unknown target perspective")
    if order == "A_B" or canonical in ("equal", "unequal"):
        return canonical
    return "fewer" if canonical == "more" else "more"


def target(canonical, order, template):
    if template not in TEMPLATES:
        raise ValueError("Unknown wording template")
    first, second = (NAMES[k] for k in order.split("_"))
    label = subject_relation(canonical, order)
    if template == "explicit_number" and label in ("equal", "unequal"):
        return f"{first} and {second} have {label} numbers of coins."
    if label in ("more", "fewer"):
        quantifier = label if template == "plain" else "a greater number of" if label == "more" else "a smaller number of"
        return f"{first} has {quantifier} coins than {second}."
    quantifier, connective = ("the same number of", "as") if label == "equal" else ("a different number of", "from")
    return f"{first} has {quantifier} coins {connective} {second}."


def predicate_holds(label, canonical, order):
    actual = subject_relation(canonical, order)
    return actual != "equal" if label == "unequal" else actual == label


def build():
    lookup = {(c["family_id"], c["gold"]["relation_A_to_B"]): c for c in contexts()}
    rows = []
    for family, comparison, order, template in itertools.product(FAMILIES, COMPARISONS, ORDERS, TEMPLATES):
        contrast, direction, first, second = comparison
        labels = (first, "unequal" if contrast == "equal_unequal" else second)
        base = "__".join((family["family_id"], contrast, direction, order))
        row = dict(version=VERSION, pair_id=base + "__" + template, base_pair_id=base,
                   Domain="custom-quantitative-properties", subcategory="numeric_state_updates",
                   branch="explicit_cardinality", family_id=family["family_id"], case_id=family["family_id"],
                   scene_cluster_id=family["family_id"], subtype=family["family_id"],
                   contrast_id=contrast, comparison_direction=direction, event_kind=family["event"]["kind"],
                   event_amount=family["event"]["amount"], event_count=1,
                   number_form="digits", quantity_offset=0, context_entity_order="A_B",
                   target_entity_order=order, target_template_id=template, polarity_id="affirmative",
                   closure_template_id=family["closure_template_id"],
                   review_status="pending_user_review", ConceptA=subject_relation(labels[0], order),
                   ConceptB=subject_relation(labels[1], order), TargetDiff="concept swap")
        for j, label in enumerate(labels, 1):
            row[f"Target{j}"] = target(label, order, template)
            row[f"target{j}_relation"] = subject_relation(label, order)
        for i, label in enumerate((first, second), 1):
            context = lookup[family["family_id"], label]
            row[f"Context{i}"] = context["context"]
            row[f"context{i}_id"] = context["context_id"]
            row[f"context{i}_words"] = context["context_words"]
            row[f"gold{i}"] = deepcopy(context["gold"])
            truth = [predicate_holds(row[f"target{j}_relation"], label, order) for j in (1, 2)]
            if sum(truth) != 1:
                raise ValueError("Ambiguous targets")
            row[f"correct_target_for_context{i}"] = f"Target{truth.index(True) + 1}"
        rows.append(row)
    return rows


def validate(rows):
    expected = {r["pair_id"]: r for r in build()}
    if len(rows) != 120 or len({r["pair_id"] for r in rows}) != 120:
        raise ValueError("Expected 120 unique core pairs")
    for row in rows:
        if row["pair_id"] not in expected or row != expected[row["pair_id"]]:
            raise ValueError("Pair differs from the compact design")
        for i in (1, 2):
            gold = row[f"gold{i}"]
            if update_gold(gold["initial"], gold["event"]) != gold:
                raise ValueError("Incorrect event arithmetic")
            if not 1 <= len(row[f"Context{i}"].split()) <= 20:
                raise ValueError("Context exceeds 20 words")
            if not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Target exceeds 20 words")
            truth = [predicate_holds(row[f"target{j}_relation"], gold["relation_A_to_B"], row["target_entity_order"]) for j in (1, 2)]
            if sum(truth) != 1 or row[f"correct_target_for_context{i}"] != f"Target{truth.index(True) + 1}":
                raise ValueError("Gold disagrees with final comparison")
    for family in FAMILIES:
        group = [c for c in contexts() if c["family_id"] == family["family_id"]]
        if {c["gold"]["relation_A_to_B"] for c in group} != {"more", "equal", "fewer"}:
            raise ValueError("Each operation must cover all final relations")
        if {c["gold"]["transition"] for c in group} != {"crosses_order", "preserves_order", "reaches_equality"}:
            raise ValueError("Each operation must cover crossing, no crossing and equality")
        if len({c["gold"]["initial_relation"] for c in group}) != 1:
            raise ValueError("Starting comparison must stay fixed within each operation")
    closure_outcomes = Counter((c["closure_template_id"], c["gold"]["relation_A_to_B"]) for c in contexts())
    if closure_outcomes != {(closure, outcome): 2 for closure in CLOSURES for outcome in ("more", "equal", "fewer")}:
        raise ValueError("Closure wordings must be balanced across final outcomes")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def generate(out=OUT):
    rows = build()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pairs.jsonl", rows)
    write_jsonl(out / "contexts.jsonl", contexts())
    flat = [{k: v for k, v in r.items() if k not in ("gold1", "gold2")} for r in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes = []
    for row in rows:
        for i in (1, 2):
            probes.append(dict(probe_id=row["pair_id"] + f"__C{i}", pair_id=row["pair_id"],
                               context_id=row[f"context{i}_id"], family_id=row["family_id"],
                               contrast_id=row["contrast_id"], target_template_id=row["target_template_id"],
                               closure_template_id=row["closure_template_id"],
                               target_entity_order=row["target_entity_order"], context=row[f"Context{i}"],
                               targets=[row["Target1"], row["Target2"]], correct_target_index=i - 1,
                               gold=row[f"gold{i}"]))
    write_jsonl(out / "probes.jsonl", probes)
    control_manifest = final_count_controls.write(out, rows)
    overview = ["# Numeric state updates: all 18 underlying contexts", "",
                "Draft core: 120 paired rows, 240 context records, 18 distinct context texts.",
                "Each operation changes two coins, with no other changes. Canonical A is Alex; B is Sam.",
                "Within each operation, only Alex's starting count varies. Each context has at most 20 words.",
                "Three closure phrasings are distributed across operations; each stays fixed within its three-outcome set.",
                "Each operation covers staying on the same side, reaching equality and crossing the reference.", ""]
    for family in FAMILIES:
        overview += [f"## {family['family_id']}", ""]
        for context in (c for c in contexts() if c["family_id"] == family["family_id"]):
            g = context["gold"]
            overview += [f"**{g['relation_A_to_B']} ({g['transition']}; {context['context_words']} words)**", "",
                         context["context"], "",
                         f"Initial Alex/Sam: {g['initial']['A']}/{g['initial']['B']}; final: {g['final']['A']}/{g['final']['B']}.", ""]
    overview += ["## Target and pair construction", "",
                 "Each three-outcome set supports greater/less, equal/greater, equal/less, and equal/unequal in both unequal directions.",
                 "Each of those five pairs has both target perspectives and both target wordings: 6 × 5 × 2 × 2 = 120.", "",
                 "Examples: Alex has more/fewer coins than Sam; Alex has a greater/smaller number of coins than Sam;",
                 "Alex has the same/a different number of coins as/from Sam; Alex and Sam have equal/unequal numbers of coins.", ""]
    overview += ["## Matched final-count controls", "",
                 "An additional 120 control pairs (240 probes) state the computed final counts directly.",
                 "They reuse six distinct count-only contexts, with identical target choices, perspective and correct answers.",
                 "Controls are exported separately and do not enter the core score. Join on source_pair_id.",
                 "Inspect [each update alongside its control](final_count_review.md).", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    review = ["# Numeric state updates: all 120 paired rows", "", "Draft awaiting language review; no model evaluation has run.", ""]
    for row in rows:
        review += [f"## {row['pair_id']}", "", f"**T1:** {row['Target1']}", "", f"**T2:** {row['Target2']}", ""]
        for i in (1, 2):
            review += [f"**C{i} ({row[f'context{i}_words']} words; Target{i}):** {row[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(row[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("pairs.jsonl", "pairs.csv", "contexts.jsonl", "probes.jsonl", "overview.md", "review.md") + final_count_controls.FILES
    manifest = dict(version=VERSION, status="draft_awaiting_human_review", evaluated=False,
                    subcategory="numeric_state_updates", paired_rows=len(rows), context_records=len(probes),
                    unique_contexts=len(contexts()), operation_types=len(FAMILIES),
                    pairs_by_family=dict(Counter(r["family_id"] for r in rows)),
                    pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    closure_templates=CLOSURES,
                    pairs_by_closure=dict(Counter(r["closure_template_id"] for r in rows)),
                    contexts_by_closure=dict(Counter(c["closure_template_id"] for c in contexts())),
                    contrast_weights={c: 0.25 for c in CONTRASTS},
                    event_amount=2, event_count=1, context_word_limit=20,
                    max_context_words=max(c["context_words"] for c in contexts()),
                    controls=dict(number_form="digits", context_entity_order="A_B", quantity_offset=0,
                                  target_entity_orders=list(ORDERS), target_templates=list(TEMPLATES), negation_pairs=0),
                    aggregation="equal contrasts; equal unequal-directions; equal operation types; equal perspectives; equal target wordings",
                    final_count_controls=control_manifest,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    final_count_controls_source_sha256=hashlib.sha256(Path(final_count_controls.__file__).read_bytes()).hexdigest(),
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation="passed: full 120-row design, arithmetic, feasible inventories, fixed event within family, all final relations and transitions, perspective, 20-word limit, matched final-count controls",
                    uncertainty_note="18 authored context texts; repeated contrasts and target variants are not independent samples. No confidence interval is defined.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate()
    print(json.dumps({k: m[k] for k in ("paired_rows", "context_records", "unique_contexts", "pairs_by_contrast", "max_context_words")}, indent=2))
