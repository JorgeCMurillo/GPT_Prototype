#!/usr/bin/env python3
"""Matched additive generalization: amounts 2/3 crossed with frozen count offsets."""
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
from data.quantitative_properties.state_updates import generate as core

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.1"
AMOUNTS = (2, 3)
OFFSET_SELECTION = json.loads((ROOT / "offset_selection.json").read_text())
RANDOM_OFFSET = OFFSET_SELECTION["selected_offset"]
if (type(RANDOM_OFFSET) is not int or RANDOM_OFFSET not in range(3, 20)
        or RANDOM_OFFSET == 8 or RANDOM_OFFSET not in OFFSET_SELECTION["candidates"]):
    raise ValueError("Selected offset must be a new integer between 3 and 19")
OFFSETS = (0, 8, RANDOM_OFFSET)


def variant_id(amount, offset):
    return f"amount{amount}__offset{offset}"


def starting_counts(final, event):
    """Invert the event, preserving the exact endpoint across event magnitudes."""
    initial = dict(final)
    amount = event["amount"]
    if event["kind"] == "external_gain":
        initial[event["actor"]] -= amount
    elif event["kind"] == "external_loss":
        initial[event["actor"]] += amount
    elif event["kind"] == "transfer":
        initial[event["giver"]] += amount
        initial[event["receiver"]] -= amount
    else:
        raise ValueError("Unknown event kind")
    if any(n < 0 for n in initial.values()):
        raise ValueError("Matched endpoint requires a negative starting inventory")
    return initial


def contexts():
    rows = []
    for amount, offset in itertools.product(AMOUNTS, OFFSETS):
        vid = variant_id(amount, offset)
        for baseline in core.contexts():
            event = dict(baseline["gold"]["event"], amount=amount)
            final = {k: n + offset for k, n in baseline["gold"]["final"].items()}
            initial = starting_counts(final, event)
            gold = core.update_gold(initial, event)
            if gold["final"] != final or gold["relation_A_to_B"] != baseline["gold"]["relation_A_to_B"]:
                raise ValueError("Variant failed to preserve its matched final relation")
            closure = baseline["closure_template_id"]
            text = core.render_context(initial, event, closure)
            rows.append(dict(context_id="additive_numbers__" + vid + "__" + baseline["context_id"],
                             baseline_context_id=baseline["context_id"], family_id=baseline["family_id"],
                             variant_id=vid, event_amount=amount, quantity_offset=offset,
                             closure_template_id=closure, context=text, context_words=len(text.split()), gold=gold))
    return rows


def build():
    lookup = {(c["variant_id"], c["baseline_context_id"]): c for c in contexts()}
    rows = []
    for amount, offset in itertools.product(AMOUNTS, OFFSETS):
        vid = variant_id(amount, offset)
        for baseline in core.build():
            row = deepcopy(baseline)
            row.update(version=VERSION, subcategory="additive_number_variants",
                       pair_id="additive_numbers__" + vid + "__" + baseline["pair_id"],
                       base_pair_id="additive_numbers__" + vid + "__" + baseline["base_pair_id"],
                       baseline_pair_id=baseline["pair_id"], matched_pair_id=baseline["pair_id"],
                       variant_id=vid, event_amount=amount, quantity_offset=offset)
            for i in (1, 2):
                context = lookup[vid, baseline[f"context{i}_id"]]
                row[f"baseline_context{i}_id"] = baseline[f"context{i}_id"]
                row[f"context{i}_id"] = context["context_id"]
                row[f"Context{i}"] = context["context"]
                row[f"context{i}_words"] = context["context_words"]
                row[f"gold{i}"] = deepcopy(context["gold"])
            rows.append(row)
    return rows


def matches(rows):
    baseline = {r["matched_pair_id"]: r for r in rows if r["event_amount"] == 2 and r["quantity_offset"] == 0}
    return [dict(baseline_pair_id=baseline[r["matched_pair_id"]]["pair_id"],
                 variant_pair_id=r["pair_id"], matched_pair_id=r["matched_pair_id"],
                 variant_id=r["variant_id"], event_amount=r["event_amount"], quantity_offset=r["quantity_offset"])
            for r in rows if r["event_amount"] != 2 or r["quantity_offset"] != 0]


def validate(rows):
    expected = {r["pair_id"]: r for r in build()}
    expected_count = len(AMOUNTS) * len(OFFSETS) * len(core.build())
    if len(rows) != expected_count or len({r["pair_id"] for r in rows}) != expected_count:
        raise ValueError(f"Expected {expected_count} unique number-variant pairs")
    for row in rows:
        if row != expected.get(row["pair_id"]):
            raise ValueError("Pair differs from its matched event, quantity offset or target choices")
        for i in (1, 2):
            gold = row[f"gold{i}"]
            if core.update_gold(gold["initial"], gold["event"]) != gold:
                raise ValueError("Invalid variant arithmetic")
            if not 1 <= len(row[f"Context{i}"].split()) <= 20 or not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Context or target exceeds the 20-word limit")
            actual = gold["relation_A_to_B"]
            truth = [core.predicate_holds(row[f"target{j}_relation"], actual, row["target_entity_order"]) for j in (1, 2)]
            if sum(truth) != 1 or not truth[i - 1]:
                raise ValueError("Variant changed its target truth conditions")
    grouped = {}
    for c in contexts():
        grouped.setdefault((c["variant_id"], c["family_id"]), []).append(c["gold"])
    for group in grouped.values():
        if ({g["relation_A_to_B"] for g in group} != {"more", "equal", "fewer"}
                or {g["transition"] for g in group} != {"preserves_order", "reaches_equality", "crosses_order"}
                or len({g["initial_relation"] for g in group}) != 1):
            raise ValueError("Each fixed event must cover preserved order, equality and reversal")


def generate(out=OUT):
    rows, contexts_rows = build(), contexts()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    core.write_jsonl(out / "pairs.jsonl", rows)
    core.write_jsonl(out / "contexts.jsonl", contexts_rows)
    core.write_jsonl(out / "variant_matches.jsonl", matches(rows))
    flat = [{k: v for k, v in r.items() if k not in ("gold1", "gold2")} for r in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes = [dict(probe_id=r["pair_id"] + f"__C{i}", pair_id=r["pair_id"], context_id=r[f"context{i}_id"],
                   baseline_context_id=r[f"baseline_context{i}_id"], baseline_pair_id=r["baseline_pair_id"],
                   variant_id=r["variant_id"], event_amount=r["event_amount"], quantity_offset=r["quantity_offset"],
                   context=r[f"Context{i}"], targets=[r["Target1"], r["Target2"]],
                   correct_target_index=i - 1, gold=r[f"gold{i}"])
              for r in rows for i in (1, 2)]
    core.write_jsonl(out / "probes.jsonl", probes)
    controls = core.final_count_controls.write(out, rows)
    overview = [f"# Additive number variants: {len(contexts_rows)} contexts, {len(rows)} paired rows", "",
                f"Amounts 2 and 3 crossed with common count offsets {', '.join(map(str, OFFSETS))}.",
                f"The added offset {RANDOM_OFFSET} was drawn uniformly from 3–19 excluding the existing offset 8, then frozen.",
                "Each condition has 18 contexts and 120 pairs, with identical targets and final relations.",
                "The amount-2/offset-0 condition reproduces the original core text and arithmetic.",
                "Increasing event magnitude changes starting inventories while holding final counts fixed.",
                "Adding an offset shifts both starting and final counts by that amount.",
                "All six operation families, both target perspectives and both wordings are covered.",
                "Optional final-count controls are separate; human wording review is pending.", ""]
    for amount, offset in itertools.product(AMOUNTS, OFFSETS):
        vid = variant_id(amount, offset)
        overview += [f"## {vid}", ""]
        for c in (c for c in contexts_rows if c["variant_id"] == vid):
            g = c["gold"]
            overview += [f"### {c['family_id']} / {g['relation_A_to_B']}", "", c["context"], "",
                         f"Alex/Sam: {g['initial']['A']}/{g['initial']['B']} → {g['final']['A']}/{g['final']['B']}", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    review = [f"# Additive number variants: all {len(rows)} pairs", "", "Matched comparisons; wording review pending.", ""]
    for r in rows:
        review += [f"## {r['pair_id']}", "", f"**T1:** {r['Target1']}", "", f"**T2:** {r['Target2']}", ""]
        for i in (1, 2):
            review += [f"**C{i} (correct Target{i}):** {r[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(r[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("pairs.jsonl", "pairs.csv", "contexts.jsonl", "probes.jsonl", "variant_matches.jsonl", "overview.md", "review.md") + core.final_count_controls.FILES
    manifest = dict(version=VERSION, subcategory="additive_number_variants", paired_rows=len(rows),
                    context_records=len(probes), unique_contexts=len(contexts_rows), matched_core_pairs=120,
                    additional_pairs=len(rows) - len(core.build()), variant_matches=len(matches(rows)),
                    event_amounts=list(AMOUNTS), quantity_offsets=list(OFFSETS),
                    offset_selection=OFFSET_SELECTION,
                    pairs_by_variant=dict(Counter(r["variant_id"] for r in rows)),
                    final_count_controls=controls, aggregate_score_defined=True,
                    default_scoring_method="ewok_context_sensitivity", aggregate_reporter="../../report.py",
                    aggregation="equal amounts and offsets; equal contrasts, unequal directions, operation families, perspectives and wordings",
                    max_context_words=max(c["context_words"] for c in contexts_rows), context_word_limit=20,
                    status="generated_awaiting_human_review", evaluated=False,
                    source_sha256={"generate.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   "offset_selection.json": hashlib.sha256((ROOT / 'offset_selection.json').read_bytes()).hexdigest(),
                                   "../generate.py": hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                                   "../final_count_controls.py": hashlib.sha256(Path(core.final_count_controls.__file__).read_bytes()).hexdigest()},
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation=f"passed: full {len(AMOUNTS)}×{len(OFFSETS)} design; matched endpoints and target choices; exact event arithmetic; feasible inventories; ordering transitions; 20-word limit",
                    uncertainty_note="Matched variants reuse authored structures and are not independent samples; no confidence interval is defined.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate()
    print(json.dumps({k: m[k] for k in ("paired_rows", "unique_contexts", "additional_pairs", "pairs_by_variant")}, indent=2))
