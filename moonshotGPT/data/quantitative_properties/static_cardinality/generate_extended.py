#!/usr/bin/env python3
"""Static cardinality v2: equality contrasts and sparse target-negation probes."""
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

try:
    from . import generate as original
except ImportError:
    import generate as original

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated_extended"
VERSION = "2.0"
CONTRASTS = ("greater_less", "equal_greater", "equal_unequal", "equal_less")
EQUALITY_MATCHING = {
    "jars_lids": "Jars and lids are paired one to one, with nothing unpaired on either side.",
    "guests_chairs": "Every guest occupies a separate chair, and every chair seats a guest.",
    "coats_hooks": "Coats hang one per hook. Every coat is hanging, and every hook holds a coat.",
    "envelopes_stamps": "Each envelope bears one distinct stamp; every stamp is on an envelope.",
}
EQUALITY_OCCUPANCY = {
    "cartons_marbles": "All marbles occupy slots, one per slot. Both cartons are full.",
    "trays_pencils": "All pencils sit one per slot. Both trays are full.",
    "sheets_cards": "Cards sit one per slot, and both sheets are full.",
    "parking_rows_cars": "All cars park one per space; both rows are full.",
}
# Four selected cases, each tested from both perspectives. The two numeric
# cases and the two structural cases each cover both negation placements.
NEGATION_CASES = {
    "coins_small_gap": (0, "more"),
    "shells_empty_set": (1, "fewer"),
    "jars_lids": (0, "more"),
    "cartons_marbles": (1, "fewer"),
}
CASES = {c["case_id"]: c for c in original.NUMERIC_CASES + original.MATCHING_CASES + original.OCCUPANCY_CASES}


def relation(evidence):
    """Return the canonical A-versus-B relation, including equality."""
    basis = evidence["basis"]
    if basis == "explicit_cardinality":
        counts = evidence["cardinalities"]
        if set(counts) != {"A", "B"} or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("Expected nonnegative integer cardinalities")
        return "equal" if counts["A"] == counts["B"] else original.derive_gold(evidence)
    if basis == "bijective_matching":
        if any(evidence.get(k) is not True for k in (
                "distinct_matches", "every_A_element_matched", "every_B_element_matched", "no_unmatched_elements")):
            raise ValueError("Equality requires a complete bijection")
        return "equal"
    if basis == "equal_capacity_full_occupancy":
        if (any(evidence.get(k) is not True for k in (
                "equal_slot_counts", "all_objects_slotted", "both_collections_full")) or
                type(evidence.get("objects_per_occupied_slot")) is not int or
                evidence["objects_per_occupied_slot"] != 1):
            raise ValueError("Occupancy equality requires equal capacities, one per slot, and both full")
        return "equal"
    return original.derive_gold(evidence)


def predicate_holds(predicate, canonical_relation, order):
    """Negation preserves equality: not-more is <=, not-fewer is >=."""
    sign = {"fewer": -1, "equal": 0, "more": 1}[canonical_relation]
    if order == "B_A":
        sign = -sign
    elif order != "A_B":
        raise ValueError("Unknown target entity order")
    truth = {"gt": sign > 0, "lt": sign < 0, "eq": sign == 0,
             "ne": sign != 0, "le": sign <= 0, "ge": sign >= 0}
    return truth[predicate]


def target(case, basis, order, phrase):
    """Render a predicate; 'same' and 'equal' are synonymous target variants."""
    first, second = order.split("_")
    equality = {
        "same": ("eq", "the same number of", "as"),
        "different": ("ne", "a different number of", "from"),
        "equal": ("eq", "an equal number of", "as"),
        "unequal": ("ne", "an unequal number of", "to"),
        "not_same": ("ne", "the same number of", "as"),
        "not_different": ("eq", "a different number of", "from"),
    }
    comparative = {
        "more": ("gt", "more"), "fewer": ("lt", "fewer"),
        "greater": ("gt", "a greater number of"), "smaller": ("lt", "a smaller number of"),
        "not_more": ("le", "more"), "not_fewer": ("ge", "fewer"),
    }
    negated = phrase.startswith("not_")
    if phrase in comparative:
        predicate, quantifier = comparative[phrase]
        connective = "than"
    else:
        predicate, quantifier, connective = equality[phrase]
    if basis == "injective_matching":
        a, b = case["nouns"][first], case["nouns"][second]
        if phrase in ("equal", "unequal", "same", "different", "not_same", "not_different"):
            adjective = {"same": "equal", "different": "unequal", "not_same": "equal",
                         "not_different": "unequal"}.get(phrase, phrase)
            text = f"The numbers of {a} and {b} are {'not ' if negated else ''}{adjective}."
        else:
            prefix = "There are" if phrase in ("more", "fewer", "not_more", "not_fewer") else "There is"
            text = f"{prefix} {'not ' if negated else ''}{quantifier} {a} than {b}."
        # Preserve genuinely different same/equal wording on cross-object cases.
        if phrase in ("same", "not_same"):
            text = f"There {'is not' if negated else 'is'} the same number of {a} as {b}."
        if phrase in ("different", "not_different"):
            text = f"The number of {a} {'is not' if negated else 'is'} different from the number of {b}."
        return text, predicate
    if basis == "explicit_cardinality":
        a, b = case["names"][first], case["names"][second]
        verb, negative = "has", "does not have"
    else:
        a = f"{case['container'].capitalize()} {first}"
        b = f"{case['container']} {second}"
        verb, negative = "holds", "does not hold"
    if phrase in ("equal", "unequal"):
        text = f"{a} and {b} {'have' if basis == 'explicit_cardinality' else 'hold'} {phrase} numbers of {case['object']}."
    else:
        text = f"{a} {negative if negated else verb} {quantifier} {case['object']} {connective} {b}."
    return text, predicate


def equality_context(row, unequal):
    """Match B's count, changing only A's count in the numerical case."""
    case, basis = CASES[row["case_id"]], row["evidence_basis"]
    if basis == "explicit_cardinality":
        n = unequal["gold"]["cardinalities"]["B"]
        clauses = []
        for entity in row["context_entity_order"].split("_"):
            number = str(n) if row["number_form"] == "digits" else original.NUMBER_WORDS[n]
            clauses.append(f"{case['names'][entity]} has {number} {case['object']}.")
        text = " ".join(clauses)
        evidence = dict(basis=basis, cardinalities={"A": n, "B": n})
    elif basis == "injective_matching":
        text = EQUALITY_MATCHING[row["case_id"]]
        evidence = dict(basis="bijective_matching", distinct_matches=True, every_A_element_matched=True,
                        every_B_element_matched=True, no_unmatched_elements=True)
    else:
        first, second = row["context_entity_order"].split("_")
        text = case["capacity"].format(first=first, second=second) + " " + EQUALITY_OCCUPANCY[row["case_id"]]
        evidence = dict(basis="equal_capacity_full_occupancy", equal_slot_counts=True,
                        all_objects_slotted=True, objects_per_occupied_slot=1, both_collections_full=True)
    return dict(text=text, gold=dict(evidence, relation_A_to_B=relation(evidence)),
                context_id="equal__" + row["case_id"] + "__" + hashlib.sha256(text.encode()).hexdigest()[:16])


def assign_targets(row, phrases):
    case = CASES[row["case_id"]]
    for i, phrase in enumerate(phrases, 1):
        row[f"Target{i}"], row[f"target{i}_predicate"] = target(
            case, row["evidence_basis"], row["target_entity_order"], phrase)
        row[f"target{i}_phrase_id"] = phrase
        row[f"target{i}_negated"] = phrase.startswith("not_")
        row[f"target{i}_relation"] = row[f"target{i}_predicate"]
    for i in (1, 2):
        gold = row[f"gold{i}"]
        truth = [predicate_holds(row[f"target{j}_predicate"], relation(gold), row["target_entity_order"]) for j in (1, 2)]
        if sum(truth) != 1:
            raise ValueError(f"Target choices are not exclusive on this context: {row['pair_id']}")
        row[f"correct_target_for_context{i}"] = f"Target{truth.index(True) + 1}"


def ordinary_rows():
    rows = []
    for old in original.build():
        row = deepcopy(old)
        row.update(benchmark_version=VERSION, contrast_id="greater_less", comparison_direction="both", polarity_id="affirmative")
        phrases = ("more", "fewer") if row["target_template_id"] == "more_fewer" else ("greater", "smaller")
        for i, phrase in enumerate(phrases, 1):
            row[f"target{i}_predicate"] = "gt" if i == 1 else "lt"
            row[f"target{i}_phrase_id"] = phrase
            row[f"target{i}_negated"] = False
        rows.append(row)
        if old["target_template_id"] != "more_fewer":
            continue
        unequal_contexts = {old[f"gold{i}"]["relation_A_to_B"]: dict(
            text=old[f"Context{i}"], gold=old[f"gold{i}"], context_id=old[f"context{i}_id"])
            for i in (1, 2)}
        for contrast in CONTRASTS[1:]:
            directions = ("more", "fewer") if contrast == "equal_unequal" else (("more",) if contrast == "equal_greater" else ("fewer",))
            for direction in directions:
                unequal = unequal_contexts[direction]
                equal = equality_context(old, unequal)
                subject_direction = direction if old["target_entity_order"] == "A_B" else ("fewer" if direction == "more" else "more")
                for wording in (0, 1):
                    new = deepcopy(old)
                    base_id = "__".join((contrast, direction, old["base_pair_id"]))
                    template = ("same_different", "equal_unequal")[wording] if contrast == "equal_unequal" else ("same_comparative", "equal_comparative")[wording]
                    new.update(benchmark_version=VERSION, contrast_id=contrast, comparison_direction=direction,
                               polarity_id="affirmative", base_pair_id=base_id, pair_id=base_id + "__" + template,
                               target_template_id=template, ConceptA="equal", ConceptB="unequal" if contrast == "equal_unequal" else subject_direction)
                    for i, context in enumerate((equal, unequal), 1):
                        new[f"Context{i}"] = context["text"]
                        new[f"context{i}_id"] = context["context_id"]
                        new[f"context{i}_words"] = original.word_count(context["text"])
                        new[f"gold{i}"] = deepcopy(context["gold"])
                    first = "same" if wording == 0 else "equal"
                    second = ("different" if wording == 0 else "unequal") if contrast == "equal_unequal" else (
                        subject_direction if wording == 0 else "greater" if subject_direction == "more" else "smaller")
                    assign_targets(new, (first, second))
                    rows.append(new)
    return rows


def selected_for_negation(row):
    if row["case_id"] not in NEGATION_CASES or row["polarity_id"] != "affirmative":
        return False
    if row["target_template_id"] not in ("more_fewer", "same_comparative", "same_different"):
        return False
    _, direction = NEGATION_CASES[row["case_id"]]
    if row["contrast_id"] == "equal_unequal" and row["comparison_direction"] != direction:
        return False
    if row["branch"] == "explicit_cardinality":
        return row["quantity_offset"] == 0 and row["number_form"] == (
            "digits" if row["case_id"] == "coins_small_gap" else "number_words") and row["context_entity_order"] == (
                "A_B" if row["case_id"] == "coins_small_gap" else "B_A")
    return row["context_entity_order"] in ("not_applicable", "A_B")


def build():
    rows = ordinary_rows()
    negatives = []
    for row in rows:
        if not selected_for_negation(row):
            continue
        mode, _ = NEGATION_CASES[row["case_id"]]
        if row["contrast_id"] == "greater_less":
            phrases = ("not_fewer", "fewer") if mode == 0 else ("more", "not_more")
        elif row["contrast_id"] == "equal_unequal":
            phrases = ("not_different", "different") if mode == 0 else ("same", "not_same")
        else:
            strict = row["target2_phrase_id"]
            phrases = ("not_" + strict, strict) if mode == 0 else ("same", "not_same")
        negative = deepcopy(row)
        template = "negation_first" if mode == 0 else "negation_second"
        negative.update(polarity_id="negated", target_template_id=template, pair_id=row["base_pair_id"] + "__" + template)
        assign_targets(negative, phrases)
        negatives.append(negative)
    return rows + negatives


def validate(rows):
    expected = {row["pair_id"]: row for row in build()}
    if len(rows) != len(expected) or len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("Missing, duplicate or unexpected extended pairs")
    contexts, texts = {}, {}
    for row in rows:
        if row["pair_id"] not in expected or row != expected[row["pair_id"]]:
            raise ValueError("Extended pair differs from its authored design")
        for i in (1, 2):
            text, gold, cid = row[f"Context{i}"], row[f"gold{i}"], row[f"context{i}_id"]
            if not 1 <= original.word_count(text) <= original.MAX_WORDS:
                raise ValueError("Context exceeds the 20-word limit")
            if not 1 <= original.word_count(row[f"Target{i}"]) <= original.MAX_WORDS:
                raise ValueError("Target exceeds the 20-word limit")
            if relation(gold) != gold["relation_A_to_B"]:
                raise ValueError("Gold disagrees with the constraints")
            correct = [predicate_holds(row[f"target{j}_predicate"], relation(gold), row["target_entity_order"]) for j in (1, 2)]
            if sum(correct) != 1 or row[f"correct_target_for_context{i}"] != f"Target{correct.index(True) + 1}":
                raise ValueError("Incorrect or ambiguous target truth conditions")
            signature = json.dumps(gold, sort_keys=True)
            if cid in contexts and contexts[cid] != (text, signature):
                raise ValueError("Reused context ID has inconsistent evidence")
            if text in texts and texts[text] != cid:
                raise ValueError("Identical text must reuse its context ID")
            contexts[cid], texts[text] = (text, signature), cid
    negatives = [row for row in rows if row["polarity_id"] == "negated"]
    if Counter(r["contrast_id"] for r in negatives) != {contrast: 8 for contrast in CONTRASTS}:
        raise ValueError("Expected eight sparse negation pairs per contrast")


def generate(out=OUT):
    rows = build()
    validate(rows)
    out.mkdir(parents=True, exist_ok=True)
    original.write_jsonl(out / "pairs.jsonl", rows)
    fields = sorted({k for row in rows for k in row if k not in ("gold1", "gold2")})
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in rows)
    contexts, probes = {}, []
    for row in rows:
        for i in (1, 2):
            cid = row[f"context{i}_id"]
            contexts[cid] = dict(context_id=cid, case_id=row["case_id"], context=row[f"Context{i}"], gold=row[f"gold{i}"])
            probes.append(dict(probe_id=row["pair_id"] + f"__C{i}", pair_id=row["pair_id"], context_id=cid,
                               contrast_id=row["contrast_id"], comparison_direction=row["comparison_direction"],
                               branch=row["branch"], subtype=row["subtype"], case_id=row["case_id"],
                               target_template_id=row["target_template_id"], polarity_id=row["polarity_id"],
                               target_entity_order=row["target_entity_order"], context=row[f"Context{i}"],
                               context_words=row[f"context{i}_words"], targets=[row["Target1"], row["Target2"]],
                               correct_target_index=int(row[f"correct_target_for_context{i}"][-1]) - 1,
                               gold=row[f"gold{i}"]))
    original.write_jsonl(out / "contexts.jsonl", list(contexts.values()))
    original.write_jsonl(out / "probes.jsonl", probes)
    overview = ["# Static cardinality v2: equality and sparse negation", "",
                "Affirmative comparisons are fully crossed; eight additional negation pairs appear in each contrast block.",
                "Context text stays within 20 words. The original v1 release remains in generated/.", ""]
    review = ["# Static cardinality v2: complete review", "",
              f"{len(rows)} pairs; {len(probes)} context records; {len(contexts)} distinct contexts.",
              "All gold labels are programmatically checked; natural-language entailment still requires review.", ""]
    for contrast in CONTRASTS:
        overview += [f"## {contrast}", ""]
        for basis, case_id in (("Numeric", "coins_small_gap"), ("Matching", "jars_lids"), ("Occupancy", "cartons_marbles")):
            row = next(r for r in rows if r["contrast_id"] == contrast and r["case_id"] == case_id and r["polarity_id"] == "affirmative")
            overview += [f"**{basis}:**", "", f"- C1: {row['Context1']}", f"- C2: {row['Context2']}",
                         f"- T1: {row['Target1']}", f"- T2: {row['Target2']}", ""]
        overview += ["**Sparse negation examples:**", ""]
        for template in ("negation_first", "negation_second"):
            row = next(r for r in rows if r["contrast_id"] == contrast and r["target_template_id"] == template)
            overview += [f"- {row['Target1']} / {row['Target2']}"]
        overview += [""]
    for row in rows:
        review += [f"## {row['pair_id']}", "", f"{row['contrast_id']} / {row['branch']} / {row['polarity_id']}", "",
                   f"**T1:** {row['Target1']} (`{row['target1_predicate']}`)", "",
                   f"**T2:** {row['Target2']} (`{row['target2_predicate']}`)", ""]
        for i in (1, 2):
            review += [f"**C{i} ({row[f'context{i}_words']} words; {row[f'correct_target_for_context{i}']}):** {row[f'Context{i}']}", "",
                       "Gold: `" + json.dumps(row[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    negative = [r for r in rows if r["polarity_id"] == "negated"]
    files = ("pairs.jsonl", "pairs.csv", "probes.jsonl", "contexts.jsonl", "overview.md", "review.md")
    manifest = dict(version=VERSION, status="generated_awaiting_human_review", evaluated=False,
                    subcategory="static_cardinality_comparison", paired_rows=len(rows), context_records=len(probes),
                    unique_contexts=len(contexts), pairs_by_contrast=dict(Counter(r["contrast_id"] for r in rows)),
                    negation_pairs=len(negative), negation_pairs_by_contrast=dict(Counter(r["contrast_id"] for r in negative)),
                    negation_selection="coins/digits/offset0/context A_B; shells/words/offset0/context B_A; jars; cartons/context A_B; both target perspectives",
                    context_word_limit=20, max_context_words=max(original.word_count(p["context"]) for p in probes),
                    equality_numeric_rule="hold canonical B fixed and match A to B; equal_unequal covers both greater and less directions",
                    contrast_weights={contrast: 0.25 for contrast in CONTRASTS},
                    branch_weights={"explicit_cardinality": 0.5, "structural_cardinality": 0.5},
                    aggregation="equal contrasts; equal directions within contrast; equal branches, subtypes, cases, evidence variants; average available target templates within variant",
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("generate.py", "generate_extended.py")},
                    file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
                    validation="passed: design, gold, negation truth conditions, target perspective, context reuse, 20-word limit",
                    uncertainty_note="Variants and reused contexts are not independent situations; no confidence interval is defined.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest = generate()
    print(json.dumps({k: manifest[k] for k in ("paired_rows", "context_records", "unique_contexts", "pairs_by_contrast", "negation_pairs_by_contrast", "max_context_words")}, indent=2))
