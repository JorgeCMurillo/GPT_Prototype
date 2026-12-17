#!/usr/bin/env python3
"""Generate static finite-cardinality comparisons. Standard library only."""
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "1.0"
MAX_WORDS = 20
OFFSETS = (0, 3, 7)
NUMBER_FORMS = ("digits", "number_words")
ORDERS = ("A_B", "B_A")
TARGET_TEMPLATES = ("more_fewer", "greater_smaller_number")
NUMBER_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)

NUMERIC_CASES = (
    dict(case_id="coins_small_gap", subtype="small_cardinality_gap",
         names={"A": "Alex", "B": "Sam"}, object="coins", high=8, low=6),
    dict(case_id="stickers_large_gap", subtype="large_cardinality_gap",
         names={"A": "Maya", "B": "Leo"}, object="stickers", high=12, low=3),
    dict(case_id="shells_empty_set", subtype="empty_set_boundary",
         names={"A": "Nora", "B": "Omar"}, object="shells", high=4, low=0),
)

# Each text states an exhaustive injective match and a nonempty remainder.
# Dictionary keys describe the canonical comparison of A to B, not target order.
MATCHING_CASES = (
    dict(case_id="jars_lids", nouns={"A": "jars", "B": "lids"}, contexts={
        "fewer": "Each jar is paired with a different lid; some lids remain unpaired.",
        "more": "Each lid is paired with a different jar; some jars remain unpaired.",
    }),
    dict(case_id="guests_chairs", nouns={"A": "guests", "B": "chairs"}, contexts={
        "fewer": "Every guest has a separate chair; some chairs are unoccupied.",
        "more": "Every chair seats a different guest; some guests have no chair.",
    }),
    dict(case_id="coats_hooks", nouns={"A": "coats", "B": "hooks"}, contexts={
        "fewer": "Each coat hangs from a different hook; some hooks remain unused.",
        "more": "Each hook holds a different coat; some coats remain unhooked.",
    }),
    dict(case_id="envelopes_stamps", nouns={"A": "envelopes", "B": "stamps"}, contexts={
        "fewer": "Envelopes each bear one distinct stamp, leaving some stamps unused.",
        "more": "Stamps each mark a distinct envelope, with some envelopes unstamped.",
    }),
)

OCCUPANCY_CASES = (
    dict(case_id="cartons_marbles", container="carton", object="marbles",
         capacity="Cartons {first} and {second} have equally many slots.",
         occupancy="All marbles occupy slots, one per slot; only {partial} has empty slots."),
    dict(case_id="trays_pencils", container="tray", object="pencils",
         capacity="Trays {first} and {second} have equal slot counts.",
         occupancy="All pencils sit one per slot: {full} is full, {partial} has gaps."),
    dict(case_id="sheets_cards", container="sheet", object="cards",
         capacity="Sheets {first} and {second} have matching slot counts.",
         occupancy="Cards sit one per slot, with {full} full and {partial} partly filled."),
    dict(case_id="parking_rows_cars", container="row", object="cars",
         capacity="Rows {first} and {second} have equally many spaces.",
         occupancy="All cars park one per space; only {partial} has empty spaces."),
)


def word_count(text):
    """Whitespace-delimited words; no tokenizer or model dependence."""
    return len(text.split())


def opposite(entity):
    if entity not in ("A", "B"):
        raise ValueError("Expected entity A or B")
    return "B" if entity == "A" else "A"


def derive_gold(evidence):
    """Derive A's relation to B from exact counts or sufficient constraints.

    Structural evidence describes finite sets; it never supplies hidden counts.
    Text-to-constraint correspondence is authored and still needs human review.
    """
    basis = evidence["basis"]
    if basis == "explicit_cardinality":
        counts = evidence["cardinalities"]
        if set(counts) != {"A", "B"} or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("Cardinalities must be nonnegative integers for A and B")
        if counts["A"] == counts["B"]:
            raise ValueError("Equality is outside this binary subcategory")
        return "more" if counts["A"] > counts["B"] else "fewer"
    if basis == "injective_matching":
        exhausted = evidence["exhausted_collection"]
        remainder = evidence["remainder_collection"]
        if (opposite(exhausted) != remainder or
                evidence["distinct_matches"] is not True or
                evidence["every_exhausted_element_matched"] is not True or
                evidence["nonempty_unmatched_remainder"] is not True):
            raise ValueError("A strict inequality requires an exhaustive injection and remainder")
        return "more" if remainder == "A" else "fewer"
    if basis == "equal_capacity_occupancy":
        full, partial = evidence["full_collection"], evidence["partial_collection"]
        if (opposite(full) != partial or
                evidence["equal_slot_counts"] is not True or
                evidence["all_objects_slotted"] is not True or
                type(evidence["objects_per_occupied_slot"]) is not int or
                evidence["objects_per_occupied_slot"] != 1 or
                evidence["full_collection_has_no_empty_slots"] is not True or
                evidence["partial_collection_has_empty_slots"] is not True):
            raise ValueError("Occupancy comparison requires equal capacity and unequal filling")
        return "more" if full == "A" else "fewer"
    raise ValueError(f"Unknown evidence basis: {basis}")


def numeric_contexts(case, form, offset, order):
    high = case["high"] + offset
    low = 0 if case["low"] == 0 else case["low"] + offset
    result = {}
    for label, counts in (("more", {"A": high, "B": low}),
                          ("fewer", {"A": low, "B": high})):
        clauses = []
        for entity in order.split("_"):
            number = str(counts[entity]) if form == "digits" else NUMBER_WORDS[counts[entity]]
            clauses.append(f"{case['names'][entity]} has {number} {case['object']}.")
        result[label] = dict(text=" ".join(clauses),
                             evidence=dict(basis="explicit_cardinality", cardinalities=counts))
    return result


def matching_contexts(case):
    return {label: dict(text=text, evidence=dict(
        basis="injective_matching", exhausted_collection="B" if label == "more" else "A",
        remainder_collection="A" if label == "more" else "B", distinct_matches=True,
        every_exhausted_element_matched=True, nonempty_unmatched_remainder=True,
    )) for label, text in case["contexts"].items()}


def occupancy_contexts(case, order):
    first, second = order.split("_")
    result = {}
    for label in ("more", "fewer"):
        full, partial = (("A", "B") if label == "more" else ("B", "A"))
        text = case["capacity"].format(first=first, second=second) + " " + case["occupancy"].format(full=full, partial=partial)
        result[label] = dict(text=text, evidence=dict(
            basis="equal_capacity_occupancy", full_collection=full, partial_collection=partial,
            equal_slot_counts=True, all_objects_slotted=True, objects_per_occupied_slot=1,
            full_collection_has_no_empty_slots=True, partial_collection_has_empty_slots=True,
        ))
    return result


def targets(case, basis, order, template):
    subject, reference = order.split("_")
    labels = ("more", "fewer") if template == "more_fewer" else ("a greater number of", "a smaller number of")
    if template not in TARGET_TEMPLATES:
        raise ValueError("Unknown target template")
    if basis == "explicit_cardinality":
        return [f"{case['names'][subject]} has {label} {case['object']} than {case['names'][reference]}." for label in labels]
    if basis == "injective_matching":
        prefix = "There are" if template == "more_fewer" else "There is"
        return [f"{prefix} {label} {case['nouns'][subject]} than {case['nouns'][reference]}." for label in labels]
    return [f"{case['container'].capitalize()} {subject} holds {label} {case['object']} than {case['container']} {reference}." for label in labels]


def base_metadata(case, basis, form="not_applicable", offset=None, context_order="not_applicable"):
    return dict(
        version=VERSION, Domain="custom-quantitative-properties",
        subcategory="static_cardinality_comparison",
        branch="explicit_cardinality" if basis == "explicit_cardinality" else "structural_cardinality",
        subtype=case["subtype"] if basis == "explicit_cardinality" else basis,
        evidence_type="numeric" if basis == "explicit_cardinality" else "nonnumeric",
        evidence_basis=basis, case_id=case["case_id"], scene_cluster_id=case["case_id"],
        number_form=form, quantity_offset=offset, context_entity_order=context_order,
        quantity_rule=("shift_nonzero_only" if case.get("low") == 0 else "shift_both")
                      if basis == "explicit_cardinality" else "not_applicable",
        state_updates=0, review_status="pending_user_review",
        ConceptA="more", ConceptB="fewer", TargetDiff="concept swap",
    )


def make_pair(case, metadata, contexts, target_order, template):
    base_id = "__".join((case["case_id"], metadata["number_form"],
                         f"offset_{metadata['quantity_offset']}" if metadata["quantity_offset"] is not None else "no_offset",
                         f"context_{metadata['context_entity_order']}"))
    row = dict(metadata, base_pair_id=base_id + "__target_" + target_order,
               pair_id=base_id + "__target_" + target_order + "__" + template,
               target_entity_order=target_order, target_template_id=template,
               target1_relation="more", target2_relation="fewer")
    row["Target1"], row["Target2"] = targets(case, metadata["evidence_basis"], target_order, template)
    # Align with the EWoK C1T1/C2T2 convention without adding an option-order factor.
    canonical_labels = ("more", "fewer") if target_order == "A_B" else ("fewer", "more")
    for i, label in enumerate(canonical_labels, 1):
        context = contexts[label]
        row[f"Context{i}"] = context["text"]
        row[f"context{i}_id"] = base_id + "__A_" + label
        row[f"context{i}_words"] = word_count(context["text"])
        row[f"gold{i}"] = dict(context["evidence"], relation_A_to_B=derive_gold(context["evidence"]))
        row[f"correct_target_for_context{i}"] = f"Target{i}"
    return row


def build():
    rows = []
    for case in NUMERIC_CASES:
        for form, offset, context_order, target_order, template in itertools.product(
                NUMBER_FORMS, OFFSETS, ORDERS, ORDERS, TARGET_TEMPLATES):
            rows.append(make_pair(case, base_metadata(case, "explicit_cardinality", form, offset, context_order),
                                  numeric_contexts(case, form, offset, context_order), target_order, template))
    for case in MATCHING_CASES:
        for target_order, template in itertools.product(ORDERS, TARGET_TEMPLATES):
            rows.append(make_pair(case, base_metadata(case, "injective_matching"),
                                  matching_contexts(case), target_order, template))
    for case in OCCUPANCY_CASES:
        for context_order, target_order, template in itertools.product(ORDERS, ORDERS, TARGET_TEMPLATES):
            rows.append(make_pair(case, base_metadata(case, "equal_capacity_occupancy", context_order=context_order),
                                  occupancy_contexts(case, context_order), target_order, template))
    return rows


def design_key(row):
    return tuple(row[field] for field in (
        "case_id", "number_form", "quantity_offset", "context_entity_order",
        "target_entity_order", "target_template_id"))


def expected_design():
    keys = set()
    for case in NUMERIC_CASES:
        keys.update((case["case_id"], *variant) for variant in itertools.product(
            NUMBER_FORMS, OFFSETS, ORDERS, ORDERS, TARGET_TEMPLATES))
    for case in MATCHING_CASES:
        keys.update((case["case_id"], "not_applicable", None, "not_applicable", *variant)
                    for variant in itertools.product(ORDERS, TARGET_TEMPLATES))
    for case in OCCUPANCY_CASES:
        keys.update((case["case_id"], "not_applicable", None, *variant)
                    for variant in itertools.product(ORDERS, ORDERS, TARGET_TEMPLATES))
    return keys


def validate(rows):
    if len(rows) != 192 or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Expected 192 uniquely identified pairs")
    if len({design_key(r) for r in rows}) != len(rows) or {design_key(r) for r in rows} != expected_design():
        raise ValueError("Incomplete or duplicate factorial design")
    cases = {c["case_id"]: c for c in NUMERIC_CASES + MATCHING_CASES + OCCUPANCY_CASES}
    context_lookup, context_gold = {}, {}
    for row in rows:
        case = cases[row["case_id"]]
        basis = row["evidence_basis"]
        metadata = base_metadata(case, basis, row["number_form"], row["quantity_offset"], row["context_entity_order"])
        if any(row[k] != value for k, value in metadata.items()):
            raise ValueError("Metadata disagrees with the authored case")
        expected_targets = targets(case, basis, row["target_entity_order"], row["target_template_id"])
        if [row["Target1"], row["Target2"]] != expected_targets:
            raise ValueError("Target does not match its template")
        if word_count(row["Target1"]) != word_count(row["Target2"]):
            raise ValueError("Contrasting targets must have equal word counts")
        if basis == "explicit_cardinality":
            contexts = numeric_contexts(case, row["number_form"], row["quantity_offset"], row["context_entity_order"])
        elif basis == "injective_matching":
            contexts = matching_contexts(case)
        else:
            contexts = occupancy_contexts(case, row["context_entity_order"])
        expected_row = make_pair(case, metadata, contexts, row["target_entity_order"], row["target_template_id"])
        if row != expected_row:
            raise ValueError("Pair text, ID or gold differs from its authored constraints")
        for i in (1, 2):
            text, gold = row[f"Context{i}"], row[f"gold{i}"]
            if not 1 <= word_count(text) <= MAX_WORDS or row[f"context{i}_words"] != word_count(text):
                raise ValueError("Context exceeds the 20-word limit or has an incorrect count")
            if not 1 <= word_count(row[f"Target{i}"]) <= MAX_WORDS:
                raise ValueError("Target exceeds the 20-word limit")
            label = derive_gold(gold)
            if label != gold["relation_A_to_B"]:
                raise ValueError("Stored gold disagrees with the constraints")
            subject_label = label if row["target_entity_order"] == "A_B" else ("fewer" if label == "more" else "more")
            expected = "Target1" if subject_label == "more" else "Target2"
            if row[f"correct_target_for_context{i}"] != expected:
                raise ValueError("Gold does not account for target entity reversal")
            cid = row[f"context{i}_id"]
            if cid in context_lookup and context_lookup[cid] != text:
                raise ValueError("A reused context ID has inconsistent text")
            signature = json.dumps(gold, sort_keys=True)
            if text in context_gold and context_gold[text] != signature:
                raise ValueError("Identical contexts cannot have conflicting evidence")
            context_lookup[cid], context_gold[text] = text, signature
        if row["Context1"] == row["Context2"]:
            raise ValueError("Opposite outcomes require different contexts")
    if len(context_lookup) != 96 or len(set(context_lookup.values())) != 96:
        raise ValueError("Expected 96 distinct contexts, reused across target variants")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def generate(out=OUT):
    rows = build()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pairs.jsonl", rows)
    flat = [{k: v for k, v in row.items() if k not in ("gold1", "gold2")} for row in rows]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    probes, unique_contexts = [], {}
    for row in rows:
        for i in (1, 2):
            cid = row[f"context{i}_id"]
            probe = {k: row[k] for k in (
                "pair_id", "base_pair_id", "subcategory", "branch", "subtype", "case_id",
                "scene_cluster_id", "number_form", "quantity_offset", "quantity_rule",
                "context_entity_order", "target_entity_order", "target_template_id", "review_status")}
            probe.update(probe_id=row["pair_id"] + f"__C{i}", context_id=cid,
                         context=row[f"Context{i}"], context_words=row[f"context{i}_words"],
                         targets=[row["Target1"], row["Target2"]], correct_target_index=i - 1,
                         gold=row[f"gold{i}"])
            probes.append(probe)
            unique_contexts[cid] = dict(context_id=cid, case_id=row["case_id"], branch=row["branch"],
                                       subtype=row["subtype"], context=probe["context"],
                                       context_words=probe["context_words"], gold=probe["gold"])
    write_jsonl(out / "probes.jsonl", probes)
    write_jsonl(out / "contexts.jsonl", list(unique_contexts.values()))
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    overview = [
        "# Static cardinality comparison: representative cases", "",
        "All 11 authored cases are shown below. See review.md for all 192 paired rows.",
        "All contexts have at most 20 whitespace-delimited words. Not yet evaluated or human-approved.", "",
    ]
    for case_id, variants in by_case.items():
        row = variants[0]
        alternate = next(r for r in variants if r["base_pair_id"] == row["base_pair_id"]
                         and r["target_template_id"] != row["target_template_id"])
        overview += [f"## {case_id}", "", f"{row['branch']} / {row['subtype']}; {len(variants)} paired variants.", "",
                     f"Targets: **{row['Target1']}** / **{row['Target2']}**", "",
                     f"Alternative wording: **{alternate['Target1']}** / **{alternate['Target2']}**", ""]
        for i in (1, 2):
            overview += [f"- C{i} ({row[f'context{i}_words']} words): {row[f'Context{i}']} → Target{i}"]
        overview += [""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    review = ["# Static cardinality comparison: complete review", "",
              "192 paired rows, 384 context records, 96 distinct contexts, 11 authored cases.",
              "Contexts are reused across target templates and entity reversals; variants are not independent cases.",
              "Gold is checked from structured constraints; natural-language entailment still requires human review.", ""]
    for row in rows:
        review += [f"## {row['pair_id']}", "", f"**Branch/subtype:** {row['branch']} / {row['subtype']}", "",
                   f"**Target1:** {row['Target1']}", "", f"**Target2:** {row['Target2']}", ""]
        for i in (1, 2):
            review += [f"**Context{i} ({row[f'context{i}_words']} words; correct Target{i}):** {row[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(row[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("pairs.jsonl", "pairs.csv", "probes.jsonl", "contexts.jsonl", "overview.md", "review.md")
    manifest = dict(
        version=VERSION, subcategory="static_cardinality_comparison",
        status="generated_awaiting_human_review", evaluated=False, paired_rows=len(rows),
        base_pairs=len({r["base_pair_id"] for r in rows}), context_records=len(probes),
        unique_contexts=len(unique_contexts), authored_cases=len(by_case),
        paired_rows_by_branch=dict(Counter(r["branch"] for r in rows)),
        paired_rows_by_subtype=dict(Counter(r["subtype"] for r in rows)),
        paired_rows_by_template=dict(Counter(r["target_template_id"] for r in rows)),
        max_context_words=max(p["context_words"] for p in probes), context_word_limit=MAX_WORDS,
        word_count_rule="whitespace-delimited", quantity_offsets=list(OFFSETS),
        empty_set_variants=[[4, 0], [7, 0], [11, 0]], target_templates=list(TARGET_TEMPLATES),
        branch_weights={"explicit_cardinality": 0.5, "structural_cardinality": 0.5},
        structural_subtype_weights={"injective_matching": 0.5, "equal_capacity_occupancy": 0.5},
        aggregation="equal templates within variant; equal variants within case; equal cases within subtype; equal subtypes within branch; equal branches",
        gold_convention="Context1 supports Target1; Context2 supports Target2; gold relations are canonical A versus B",
        validation="passed: full factorial design, unique IDs, 20-word limit, structured gold, target reversal, context reuse",
        uncertainty_note="Authored cases and variants are not independent random samples; no confidence interval is defined.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest = generate()
    print(json.dumps({k: manifest[k] for k in (
        "paired_rows", "base_pairs", "context_records", "unique_contexts", "authored_cases",
        "paired_rows_by_branch", "max_context_words", "status")}, indent=2))
