"""Matched explicit-count controls shared by additive and multiplicative updates."""
import csv
import json
from copy import deepcopy


FILES = ("final_count_pairs.jsonl", "final_count_pairs.csv", "final_count_contexts.jsonl",
         "final_count_probes.jsonl", "final_count_review.md")


def build(source_rows):
    """Keep one control per update pair; share identical count-only contexts."""
    pairs, contexts = [], {}
    metadata = ("version", "Domain", "family_id", "contrast_id", "comparison_direction",
                "target_entity_order", "target_template_id", "ConceptA", "ConceptB", "TargetDiff",
                "Target1", "Target2", "target1_relation", "target2_relation", "review_status")
    for source in source_rows:
        row = {key: source[key] for key in metadata}
        row.update(pair_id=source["subcategory"] + "__final_count__" + source["pair_id"],
                   subcategory="final_count_control", evidence_condition="final_count_control",
                   ability_id="explicit_cardinality_comparison", source_pair_id=source["pair_id"],
                   source_subcategory=source["subcategory"])
        for i in (1, 2):
            counts = deepcopy(source[f"gold{i}"]["final"])
            if set(counts) != {"A", "B"} or any(type(n) is not int or n < 0 for n in counts.values()):
                raise ValueError("Final-count controls require nonnegative integer inventories")
            a, b = counts["A"], counts["B"]
            canonical = "more" if a > b else "fewer" if a < b else "equal"
            context_id = f"final_count__A{a}__B{b}"
            text = f"Alex has {a} coins; Sam has {b}."
            gold = dict(basis="explicit_cardinality", cardinalities=counts, relation_A_to_B=canonical)
            context = dict(context_id=context_id, context=text, context_words=len(text.split()), gold=gold)
            contexts[context_id] = context
            row[f"Context{i}"] = text
            row[f"context{i}_id"] = context_id
            row[f"context{i}_words"] = context["context_words"]
            row[f"source_context{i}_id"] = source[f"context{i}_id"]
            row[f"gold{i}"] = deepcopy(gold)
            actual = canonical
            if row["target_entity_order"] == "B_A" and actual != "equal":
                actual = "fewer" if actual == "more" else "more"
            truth = [actual != "equal" if row[f"target{j}_relation"] == "unequal"
                     else actual == row[f"target{j}_relation"] for j in (1, 2)]
            if sum(truth) != 1:
                raise ValueError("Final-count choices must have exactly one true answer")
            correct = f"Target{truth.index(True) + 1}"
            if correct != source[f"correct_target_for_context{i}"]:
                raise ValueError("Final-count control disagrees with update gold")
            row[f"correct_target_for_context{i}"] = correct
        pairs.append(row)
    if len({r["pair_id"] for r in pairs}) != len(pairs):
        raise ValueError("Each update pair must have exactly one final-count control")
    return pairs, list(contexts.values())


def validate(pairs, source_rows):
    expected, _ = build(source_rows)
    lookup = {row["pair_id"]: row for row in expected}
    if len(pairs) != len(expected) or len({r["pair_id"] for r in pairs}) != len(pairs):
        raise ValueError("Expected one unique final-count control per update pair")
    for row in pairs:
        if row != lookup.get(row["pair_id"]):
            raise ValueError("Control differs from its matched update or explicit final counts")


def write(out, source_rows):
    pairs, contexts = build(source_rows)
    validate(pairs, source_rows)
    probes = [dict(probe_id=row["pair_id"] + f"__C{i}", pair_id=row["pair_id"],
                   source_pair_id=row["source_pair_id"], source_probe_id=row["source_pair_id"] + f"__C{i}",
                   source_context_id=row[f"source_context{i}_id"], source_subcategory=row["source_subcategory"],
                   evidence_condition="final_count_control", ability_id=row["ability_id"],
                   family_id=row["family_id"], contrast_id=row["contrast_id"],
                   target_entity_order=row["target_entity_order"], target_template_id=row["target_template_id"],
                   context_id=row[f"context{i}_id"], context=row[f"Context{i}"],
                   targets=[row["Target1"], row["Target2"]],
                   correct_target_index=int(row[f"correct_target_for_context{i}"][-1]) - 1,
                   gold=row[f"gold{i}"])
              for row in pairs for i in (1, 2)]
    for name, records in ((FILES[0], pairs), (FILES[2], contexts), (FILES[3], probes)):
        (out / name).write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    flat = [{k: v for k, v in row.items() if k not in ("gold1", "gold2")} for row in pairs]
    with (out / FILES[1]).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    review = ["# Matched final-count controls", "",
              f"{len(pairs)} control pairs; {len(probes)} probes; {len(contexts)} distinct count-only contexts.",
              "Each control states the update's final counts directly, with the same answer choices and gold.",
              "Controls are separate diagnostics and do not increase the update test's score or core size.",
              "Repeated count-only contexts are shared; control pairs retain one-to-one update links.", ""]
    for source, row in zip(source_rows, pairs):
        review += [f"## {row['pair_id']}", "", f"Update pair: `{row['source_pair_id']}`", "",
                   f"**T1:** {row['Target1']}", "", f"**T2:** {row['Target2']}", ""]
        for i in (1, 2):
            review += [f"**Update C{i}:** {source[f'Context{i}']}", "",
                       f"**Final-count C{i} (correct {row[f'correct_target_for_context{i}']}):** {row[f'Context{i}']}", ""]
    (out / FILES[4]).write_text("\n".join(review) + "\n", encoding="utf-8")
    return dict(paired_rows=len(pairs), context_records=len(probes), unique_contexts=len(contexts),
                evidence_condition="final_count_control", matched_to="source_pair_id and source_context1_id/source_context2_id",
                included_in_core_score=False, files=list(FILES))
