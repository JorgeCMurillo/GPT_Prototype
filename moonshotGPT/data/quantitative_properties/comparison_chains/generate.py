#!/usr/bin/env python3
"""Expand 19 chain designs into 114 pairs using name rotations and premise order."""
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

try:
    from . import generate_basic as basic
except ImportError:
    import generate_basic as basic

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated_expanded"
VERSION = "0.1-expanded"
NAME_ROTATIONS = {
    "rotation0": {"A": "Alex", "B": "Sam", "C": "Lee"},
    "rotation1": {"A": "Sam", "B": "Lee", "C": "Alex"},
    "rotation2": {"A": "Lee", "B": "Alex", "C": "Sam"},
}
PREMISE_ORDERS = {"AB_BC": (0, 1), "BC_AB": (1, 0)}
BLOCK_FILES = {"determined_comparison": "comparison_pairs.jsonl", "determinacy": "determinacy_pairs.jsonl"}
NAME_PATTERN = re.compile(r"\b(?:Alex|Sam|Lee)\b")


def rotate_names(text, names):
    replacements = {original: names[role] for role, original in basic.NAMES.items()}
    return NAME_PATTERN.sub(lambda match: replacements[match.group()], text)


def contexts():
    result = []
    for context, (rotation, names), (order_id, indices) in itertools.product(
            basic.contexts(), NAME_ROTATIONS.items(), PREMISE_ORDERS.items()):
        premises = [deepcopy(context["premises"][i]) for i in indices]
        text = " ".join(rotate_names(basic.render_premise(p), names) for p in premises)
        result.append(dict(context_id="chain__" + "__".join((context["pattern_id"], rotation, order_id)),
                           basic_context_id=context["context_id"], pattern_id=context["pattern_id"],
                           name_rotation_id=rotation, names_by_role=dict(names), premise_order_id=order_id,
                           query_subject_name=names["A"], query_object_name=names["C"],
                           context=text, context_words=len(text.split()), premises=premises,
                           gold=deepcopy(context["gold"])))
    return result


def build():
    lookup = {(c["basic_context_id"], c["name_rotation_id"], c["premise_order_id"]): c for c in contexts()}
    rows = []
    for source, (rotation, names), order_id in itertools.product(
            basic.build(), NAME_ROTATIONS.items(), PREMISE_ORDERS):
        row = deepcopy(source)
        row.update(version=VERSION, subcategory="comparison_chains",
                   pair_id=source["pair_id"] + "__" + rotation + "__" + order_id,
                   basic_design_id=source["design_id"], name_rotation_id=rotation,
                   names_by_role=dict(names), premise_order_id=order_id,
                   query_subject_name=names["A"], query_object_name=names["C"])
        for i in (1, 2):
            row[f"Target{i}"] = rotate_names(source[f"Target{i}"], names)
            context = lookup[source[f"context{i}_id"], rotation, order_id]
            row[f"basic_context{i}_id"] = source[f"context{i}_id"]
            row[f"context{i}_id"] = context["context_id"]
            row[f"Context{i}"] = context["context"]
            row[f"premises{i}"] = deepcopy(context["premises"])
            row[f"gold{i}"] = deepcopy(context["gold"])
        rows.append(row)
    return rows


def validate(rows, block=None):
    if block is not None and block not in BLOCK_FILES:
        raise ValueError("Unknown comparison-chain block")
    expected = {r["pair_id"]: r for r in build() if block is None or r["block"] == block}
    if len(rows) != len(expected) or len({r["pair_id"] for r in rows}) != len(expected):
        raise ValueError(f"Expected exactly {len(expected)} unique expanded chain pairs")
    for row in rows:
        if row != expected.get(row["pair_id"]):
            raise ValueError("Expansion differs from the basic design, name mapping, premise order or fixed conclusion wording")
        for i in (1, 2):
            gold = row[f"gold{i}"]
            possible = basic.possibilities(row[f"premises{i}"])
            if possible != gold["possible_relations"]:
                raise ValueError("Name/order expansion changed the logical possibilities")
            truth = [basic.target_holds(row[f"target{j}_predicate"], possible) for j in (1, 2)]
            if truth != ([True, False] if i == 1 else [False, True]):
                raise ValueError("Expanded targets violate C1/T1, C2/T2 alignment")
            if not 1 <= len(row[f"Context{i}"].split()) <= 20 or not 1 <= len(row[f"Target{i}"].split()) <= 20:
                raise ValueError("Context or conclusion exceeds 20 words")


def generate(out=OUT):
    rows, core = build(), contexts()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    basic.write_jsonl(out / "pairs.jsonl", rows)
    basic.write_jsonl(out / "contexts.jsonl", core)
    for block, filename in BLOCK_FILES.items():
        basic.write_jsonl(out / filename, [r for r in rows if r["block"] == block])
    flat = [{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()
             if k not in ("gold1", "gold2", "premises1", "premises2")} for r in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes = [dict(probe_id=r["pair_id"] + f"__C{i}", pair_id=r["pair_id"], basic_design_id=r["basic_design_id"],
                   block=r["block"], contrast_id=r["contrast_id"], route_id=r["route_id"],
                   name_rotation_id=r["name_rotation_id"], premise_order_id=r["premise_order_id"],
                   names_by_role=r["names_by_role"], context_id=r[f"context{i}_id"], context=r[f"Context{i}"],
                   targets=[r["Target1"], r["Target2"]], correct_target_index=i - 1, gold=r[f"gold{i}"])
              for r in rows for i in (1, 2)]
    basic.write_jsonl(out / "probes.jsonl", probes)
    review = ["# Comparison chains: 114 expanded pairs", "",
              "19 basic designs × 3 name-role rotations × 2 premise orders. Conclusion templates are fixed.",
              "90 determined-comparison pairs and 24 determinacy pairs are scored separately.",
              "There are 54 distinct context texts; repeated presentations are not independent reasoning cases.",
              "Role A and role C are the queried endpoints; role B is the middle collection.", "",
              "| Rotation | A | B | C |", "| --- | --- | --- | --- |"]
    for rotation, names in NAME_ROTATIONS.items():
        review.append(f"| {rotation} | {names['A']} | {names['B']} | {names['C']} |")
    previous = None
    for row in rows:
        if row["basic_design_id"] != previous:
            review += ["", f"## {row['basic_design_id']}", ""]
            previous = row["basic_design_id"]
        review += [f"### {row['name_rotation_id']} / {row['premise_order_id']}", "",
                   f"**Context 1:** {row['Context1']}", "", f"**Context 2:** {row['Context2']}", "",
                   f"**Target 1:** {row['Target1']}", "", f"**Target 2:** {row['Target2']}", "",
                   "C1 supports T1; C2 supports T2. Endpoint possibilities: "
                   + json.dumps(row["gold1"]["possible_relations"]) + " / "
                   + json.dumps(row["gold2"]["possible_relations"]) + ".", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("pairs.jsonl", "contexts.jsonl", *BLOCK_FILES.values(), "pairs.csv", "probes.jsonl", "review.md")
    manifest = dict(version=VERSION, status="expanded_awaiting_wording_review", basic_designs=19,
                    paired_rows=len(rows), individual_probes=len(probes), unique_contexts=len(core),
                    variants_per_design=6, name_rotations=NAME_ROTATIONS, premise_orders=PREMISE_ORDERS,
                    pairs_by_block=dict(Counter(r["block"] for r in rows)),
                    pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    context_word_limit=20, max_context_words=max(c["context_words"] for c in core),
                    max_target_words=max(len(r[f"Target{i}"].split()) for r in rows for i in (1, 2)),
                    conclusion_wording="basic templates preserved; only entity names substituted",
                    default_scoring_method="ewok_context_sensitivity", aggregate_scoring_implemented=True,
                    comparison_score="equal contrast groups; equal routes and unequal directions; average all six variants per basic design",
                    determinacy_score="separate headline; equal four basic designs; average all six variants per design",
                    report_subcategories={"comparison_chains": "comparison_pairs.jsonl", "comparison_chain_determinacy": "determinacy_pairs.jsonl"},
                    controls_implemented=False, evaluated=False,
                    source_sha256={"generate.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   "generate_basic.py": hashlib.sha256(Path(basic.__file__).read_bytes()).hexdigest()},
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation="passed: exact 19×3×2 design; fixed minimal conclusions; logical possibility sets; C1/T1 and C2/T2 alignment; 20-word limit",
                    uncertainty_note="Six presentations of each of 19 basic designs; no independent-sample confidence interval is defined.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = generate()
    print(json.dumps({k: result[k] for k in ("paired_rows", "individual_probes", "unique_contexts", "pairs_by_block", "pairs_by_contrast")}, indent=2))
