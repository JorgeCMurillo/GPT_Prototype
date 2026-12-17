#!/usr/bin/env python3
"""Cardinality invariance: 48 contexts, plain binary targets, both perspectives."""
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
VERSION = "0.2"
MAX_WORDS = 20
OWNERS = {"A": "Alex", "B": "Sam"}
COUNTS = {"more": {"A": 8, "B": 6}, "equal": {"A": 6, "B": 6}, "fewer": {"A": 6, "B": 8}}
TRANSFORMATIONS = ("rearrangement", "reorientation", "translation", "regrouping")
ORDERS = ("A_B", "B_A")
COMPARISONS = (
    ("greater_less", "both", "more", "fewer"),
    ("equal_greater", "more", "equal", "more"),
    ("equal_unequal", "more", "equal", "more"),
    ("equal_unequal", "fewer", "equal", "fewer"),
    ("equal_less", "fewer", "equal", "fewer"),
)
SETTINGS = (
    dict(setting_id="loose_objects", counted_unit="buttons", collection_type="possessions", actions={
        "rearrangement": "{owner} spreads their buttons across the table.",
        "reorientation": "{owner} turns each of their buttons over.",
        "translation": "{owner} moves their buttons to another table.",
        "regrouping": "{owner} separates their buttons into small piles.",
    }),
    dict(setting_id="arranged_pieces", counted_unit="tiles", collection_type="possessions", actions={
        "rearrangement": "{owner} rearranges their tiles into a circle.",
        "reorientation": "{owner} rotates their tile arrangement a quarter turn.",
        "translation": "{owner} slides their whole tile arrangement across the board.",
        "regrouping": "{owner} divides their tiles among several rows.",
    }),
    dict(setting_id="natural_collections", counted_unit="pebbles", collection_type="possessions", actions={
        "rearrangement": "{owner} lines up their scattered pebbles.",
        "reorientation": "{owner} turns each of their pebbles over.",
        "translation": "{owner} carries their pebbles to another spot.",
        "regrouping": "{owner} gathers their pebbles into several clusters.",
    }),
    dict(setting_id="groups_of_people", counted_unit="players", collection_type="team_membership", actions={
        "rearrangement": "{owner}'s players change from a line to a circle.",
        "reorientation": "{owner}'s players turn to face the opposite direction.",
        "translation": "{owner}'s team walks together to another field.",
        "regrouping": "{owner}'s players split into several smaller groups.",
    }),
)


def relation(counts):
    if set(counts) != {"A", "B"} or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Expected nonnegative integer cardinalities for A and B")
    return "more" if counts["A"] > counts["B"] else "fewer" if counts["A"] < counts["B"] else "equal"


def invariance_gold(initial, transformation):
    """Structured invariant: all counted individuals retain collection membership.

    This validates the specified constraints, not natural-language semantics.
    The authored action must still be reviewed for expressing those constraints.
    """
    before = relation(initial)
    if transformation["transformation_type"] not in TRANSFORMATIONS:
        raise ValueError("Unknown cardinality-preserving transformation")
    if transformation["affected_collection"] not in OWNERS:
        raise ValueError("Unknown collection")
    if transformation["membership_preserved"] is not True:
        raise ValueError("Counted individuals must retain collection membership")
    for field in ("objects_added", "objects_removed", "objects_split", "objects_merged"):
        if type(transformation[field]) is not int or transformation[field] != 0:
            raise ValueError("A count-preserving transformation cannot add, remove, split, or merge counted individuals")
    final = dict(initial)
    return dict(basis="cardinality_invariance", initial=dict(initial), transformation=deepcopy(transformation),
                final=final, initial_relation=before, relation_A_to_B=relation(final))


def baseline_text(setting, counts):
    if setting["collection_type"] == "team_membership":
        return f"Alex's team has {counts['A']} players; Sam's has {counts['B']}."
    return f"Alex has {counts['A']} {setting['counted_unit']}; Sam has {counts['B']}."


def baselines():
    return [dict(baseline_id=setting["setting_id"] + "__" + label, setting_id=setting["setting_id"],
                 counted_unit=setting["counted_unit"], context=baseline_text(setting, counts),
                 cardinalities=dict(counts), expected_relation=relation(counts))
            for setting in SETTINGS for label, counts in COUNTS.items()]


def build():
    rows = []
    for setting_index, setting in enumerate(SETTINGS):
        for transformation_index, kind in enumerate(TRANSFORMATIONS):
            # Latin-style allocation: 2 A and 2 B per setting; 2 A and 2 B per
            # transformation. The affected owner stays fixed across outcomes.
            affected = "A" if (setting_index + transformation_index) % 2 == 0 else "B"
            action = setting["actions"][kind].format(owner=OWNERS[affected])
            transformation = dict(transformation_type=kind, affected_collection=affected,
                                  membership_preserved=True, objects_added=0, objects_removed=0,
                                  objects_split=0, objects_merged=0)
            for label, counts in COUNTS.items():
                baseline = baseline_text(setting, counts)
                text = baseline + " " + action
                scene = setting["setting_id"] + "__" + kind
                rows.append(dict(
                    version=VERSION, context_id=scene + "__" + label, scene_id=scene,
                    subcategory="cardinality_invariance", setting_id=setting["setting_id"],
                    counted_unit=setting["counted_unit"], collection_type=setting["collection_type"],
                    transformation_type=kind, affected_collection=affected, transformation_text=action,
                    number_form="digits", context_entity_order="A_B", quantity_offset=0,
                    baseline_id=setting["setting_id"] + "__" + label, baseline_context=baseline,
                    context=text, context_words=len(text.split()), expected_relation=label,
                    gold=invariance_gold(counts, transformation), review_status="pending_user_review",
                ))
    return rows


def validate(rows):
    expected = {r["context_id"]: r for r in build()}
    if len(rows) != 48 or len({r["context_id"] for r in rows}) != 48:
        raise ValueError("Expected 48 uniquely identified core contexts")
    if len({r["context"] for r in rows}) != 48:
        raise ValueError("Core contexts must have distinct texts")
    lookup = {b["baseline_id"]: b for b in baselines()}
    scenes = defaultdict(list)
    for row in rows:
        if row["context_id"] not in expected or row != expected[row["context_id"]]:
            raise ValueError("Context differs from its authored setting, transformation, or counts")
        if not 1 <= len(row["context"].split()) <= MAX_WORDS or row["context_words"] != len(row["context"].split()):
            raise ValueError("Context exceeds the 20-word limit or has an incorrect word count")
        gold = row["gold"]
        if invariance_gold(gold["initial"], gold["transformation"]) != gold:
            raise ValueError("Stored gold violates the invariance constraints")
        baseline = lookup[row["baseline_id"]]
        if row["baseline_context"] != baseline["context"] or gold["initial"] != baseline["cardinalities"]:
            raise ValueError("Baseline does not match the transformed context")
        if not (row["expected_relation"] == gold["initial_relation"] == gold["relation_A_to_B"] == baseline["expected_relation"]):
            raise ValueError("A transformation must preserve the baseline relation")
        scenes[row["scene_id"]].append(row)
    if len(scenes) != 16:
        raise ValueError("Expected 16 setting/transformation combinations")
    for group in scenes.values():
        if {r["expected_relation"] for r in group} != {"more", "equal", "fewer"}:
            raise ValueError("Every transformation must cover all three relations")
        if len({(r["transformation_text"], r["affected_collection"]) for r in group}) != 1:
            raise ValueError("The action and affected owner must stay fixed across outcomes")
    for field, values in (("setting_id", [s["setting_id"] for s in SETTINGS]), ("transformation_type", TRANSFORMATIONS)):
        for value in values:
            owners = Counter(r["affected_collection"] for r in rows if r[field] == value)
            if owners != {"A": 6, "B": 6}:
                raise ValueError("Affected collections must be balanced within each setting and transformation")


def subject_relation(canonical, order):
    if canonical not in ("more", "fewer", "equal", "unequal") or order not in ORDERS:
        raise ValueError("Unknown relation or target perspective")
    if order == "A_B" or canonical in ("equal", "unequal"):
        return canonical
    return "fewer" if canonical == "more" else "more"


def target(setting, canonical, order):
    first, second = (OWNERS[k] for k in order.split("_"))
    label = subject_relation(canonical, order)
    if setting["collection_type"] == "team_membership":
        first, second = first + "'s team", second + "'s team"
    unit = setting["counted_unit"]
    if label in ("more", "fewer"):
        return f"{first} has {label} {unit} than {second}."
    quantifier, connective = ("the same number of", "as") if label == "equal" else ("a different number of", "from")
    return f"{first} has {quantifier} {unit} {connective} {second}."


def predicate_holds(label, canonical, order):
    actual = subject_relation(canonical, order)
    return actual != "equal" if label == "unequal" else actual == label


def build_pairs(core=None):
    core = build() if core is None else core
    validate(core)
    lookup = {(r["setting_id"], r["transformation_type"], r["expected_relation"]): r for r in core}
    pairs = []
    for setting, kind, comparison, order in itertools.product(SETTINGS, TRANSFORMATIONS, COMPARISONS, ORDERS):
        contrast, direction, first, second = comparison
        scene = setting["setting_id"] + "__" + kind
        suffix = "__".join((contrast, direction, order))
        baseline_pair_id = setting["setting_id"] + "__baseline__" + suffix
        pair_id = scene + "__" + suffix
        labels = (first, "unequal" if contrast == "equal_unequal" else second)
        pair = dict(version=VERSION, pair_id=pair_id, base_pair_id=pair_id,
                    Domain="custom-quantitative-properties", subcategory="cardinality_invariance",
                    scene_id=scene, setting_id=setting["setting_id"], transformation_type=kind,
                    counted_unit=setting["counted_unit"], collection_type=setting["collection_type"],
                    contrast_id=contrast, comparison_direction=direction, target_entity_order=order,
                    target_template_id="plain", polarity_id="affirmative", baseline_pair_id=baseline_pair_id,
                    ConceptA=subject_relation(labels[0], order), ConceptB=subject_relation(labels[1], order),
                    TargetDiff="concept swap", review_status="pending_user_review")
        for j, label in enumerate(labels, 1):
            pair[f"Target{j}"] = target(setting, label, order)
            pair[f"target{j}_relation"] = subject_relation(label, order)
        for i, label in enumerate((first, second), 1):
            context = lookup[setting["setting_id"], kind, label]
            pair[f"Context{i}"] = context["context"]
            pair[f"context{i}_id"] = context["context_id"]
            pair[f"context{i}_words"] = context["context_words"]
            pair[f"baseline_context{i}"] = context["baseline_context"]
            pair[f"baseline_context{i}_id"] = context["baseline_id"]
            pair[f"gold{i}"] = deepcopy(context["gold"])
            pair["affected_collection"] = context["affected_collection"]
            truth = [predicate_holds(pair[f"target{j}_relation"], label, order) for j in (1, 2)]
            if sum(truth) != 1:
                raise ValueError("Answer choices must have exactly one true statement")
            pair[f"correct_target_for_context{i}"] = f"Target{truth.index(True) + 1}"
        pairs.append(pair)
    return pairs


def build_baseline_pairs(pairs):
    result = {}
    for pair in pairs:
        pid = pair["baseline_pair_id"]
        row = {k: pair[k] for k in ("version", "Domain", "subcategory", "setting_id", "counted_unit",
               "collection_type", "contrast_id", "comparison_direction", "target_entity_order", "target_template_id",
               "polarity_id", "ConceptA", "ConceptB", "TargetDiff", "Target1", "Target2",
               "target1_relation", "target2_relation", "review_status")}
        row.update(pair_id=pid, evidence_condition="initial_count_baseline")
        for i in (1, 2):
            row[f"Context{i}"] = pair[f"baseline_context{i}"]
            row[f"context{i}_id"] = pair[f"baseline_context{i}_id"]
            row[f"gold{i}"] = dict(basis="explicit_cardinality", cardinalities=deepcopy(pair[f"gold{i}"]["initial"]),
                                    relation_A_to_B=pair[f"gold{i}"]["initial_relation"])
            row[f"correct_target_for_context{i}"] = pair[f"correct_target_for_context{i}"]
        if pid in result and result[pid] != row:
            raise ValueError("A shared baseline pair must have identical evidence, choices and gold")
        result[pid] = row
    return list(result.values())


def validate_pairs(pairs, core=None):
    core = build() if core is None else core
    expected = {r["pair_id"]: r for r in build_pairs(core)}
    if len(pairs) != 160 or len({p["pair_id"] for p in pairs}) != 160:
        raise ValueError("Expected 160 uniquely identified paired rows")
    context_lookup = {r["context_id"]: r for r in core}
    perspectives = defaultdict(dict)
    for pair in pairs:
        if pair["pair_id"] not in expected or pair != expected[pair["pair_id"]]:
            raise ValueError("Pair differs from its authored contexts, perspective or target wording")
        for i in (1, 2):
            if not 1 <= len(pair[f"Target{i}"].split()) <= MAX_WORDS:
                raise ValueError("Target exceeds the 20-word limit")
            context = context_lookup[pair[f"context{i}_id"]]
            if pair[f"Context{i}"] != context["context"] or pair[f"gold{i}"] != context["gold"]:
                raise ValueError("Paired evidence differs from its core context")
            for condition in ("initial", "final"):
                canonical = relation(context["gold"][condition])
                truth = [predicate_holds(pair[f"target{j}_relation"], canonical, pair["target_entity_order"]) for j in (1, 2)]
                if sum(truth) != 1 or pair[f"correct_target_for_context{i}"] != f"Target{truth.index(True) + 1}":
                    raise ValueError("Target truth differs from baseline or transformed cardinalities")
        key = (pair["scene_id"], pair["contrast_id"], pair["comparison_direction"])
        perspectives[key][pair["target_entity_order"]] = pair
    for group in perspectives.values():
        if set(group) != set(ORDERS):
            raise ValueError("Every comparison needs both target perspectives")
        a, b = group["A_B"], group["B_A"]
        for i in (1, 2):
            if a[f"context{i}_id"] != b[f"context{i}_id"] or a[f"Context{i}"] != b[f"Context{i}"]:
                raise ValueError("Reversing the target perspective must retain identical context positions")
    if len(build_baseline_pairs(pairs)) != 40:
        raise ValueError("Expected 40 shared baseline pairs")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def generate(out=OUT):
    rows = build()
    validate(rows)
    baseline_rows = baselines()
    pairs = build_pairs(rows)
    validate_pairs(pairs, rows)
    baseline_pairs = build_baseline_pairs(pairs)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "contexts.jsonl", rows)
    write_jsonl(out / "baselines.jsonl", baseline_rows)
    write_jsonl(out / "pairs.jsonl", pairs)
    write_jsonl(out / "baseline_pairs.jsonl", baseline_pairs)
    probes = []
    for pair in pairs:
        for i in (1, 2):
            probes.append(dict(probe_id=pair["pair_id"] + f"__C{i}", pair_id=pair["pair_id"],
                               context_id=pair[f"context{i}_id"], baseline_pair_id=pair["baseline_pair_id"],
                               baseline_context_id=pair[f"baseline_context{i}_id"],
                               context=pair[f"Context{i}"], baseline_context=pair[f"baseline_context{i}"],
                               targets=[pair["Target1"], pair["Target2"]], correct_target_index=i - 1,
                               target_entity_order=pair["target_entity_order"], target_template_id="plain",
                               setting_id=pair["setting_id"], transformation_type=pair["transformation_type"],
                               contrast_id=pair["contrast_id"], comparison_direction=pair["comparison_direction"],
                               gold=pair[f"gold{i}"]))
    write_jsonl(out / "probes.jsonl", probes)
    flat_pairs = [{k: v for k, v in pair.items() if k not in ("gold1", "gold2")} for pair in pairs]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_pairs[0]))
        writer.writeheader()
        writer.writerows(flat_pairs)
    flat = []
    for row in rows:
        record = {k: v for k, v in row.items() if k != "gold"}
        record.update(initial_A=row["gold"]["initial"]["A"], initial_B=row["gold"]["initial"]["B"],
                      final_A=row["gold"]["final"]["A"], final_B=row["gold"]["final"]["B"])
        flat.append(record)
    with (out / "contexts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    overview = [
        "# Cardinality invariance: all 48 core contexts", "",
        "Draft for wording review. Four settings × four transformations × three relations = 48 contexts.",
        "Canonical A is Alex's collection or team; B is Sam's. More/equal/fewer always compares A with B.",
        "Count individual buttons, tiles, pebbles, or players. Rows, piles, clusters, and smaller groups are arrangements.",
        "Each action preserves individual objects or team membership. No universal temporal cue or closure sentence is added.",
        "Twelve shared baseline texts describe the initial counts without the transformation.",
        "160 paired rows add one target wording family and both perspectives; see targets.md and paired_review.md.",
        "Context-sensitivity aggregate reporting is available through ../../report.py; no model evaluation has run.", "",
    ]
    for setting, kind in itertools.product(SETTINGS, TRANSFORMATIONS):
        group = [r for r in rows if r["setting_id"] == setting["setting_id"] and r["transformation_type"] == kind]
        overview += [f"## {setting['setting_id']} / {kind}", "",
                     f"Counted unit: **{setting['counted_unit']}**. Affected collection: **{OWNERS[group[0]['affected_collection']]}**.", ""]
        for row in group:
            gold = row["gold"]
            overview += [f"**{row['expected_relation']} ({row['context_words']} words)**", "", row["context"], "",
                         f"Check: A/B = {gold['initial']['A']}/{gold['initial']['B']} before and after. Baseline: `{row['baseline_id']}`.", ""]
    (out / "overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    target_notes = ["# Cardinality invariance: targets and reversed perspectives", "",
                    "The same 48 contexts support 160 paired rows: 16 scenes × five comparisons × two perspectives.",
                    "One plain wording family is used. Targets concern the individual objects or team members.", ""]
    for setting in SETTINGS:
        target_notes += [f"## {setting['setting_id']}", "",
                         "| Canonical A versus B | Alex-first target | Sam-first target |",
                         "| --- | --- | --- |"]
        for label in ("more", "equal", "fewer", "unequal"):
            target_notes.append(f"| {label} | {target(setting, label, 'A_B')} | {target(setting, label, 'B_A')} |")
        target_notes += [""]
    target_notes += ["## Example paired comparison", "", "**Context1:** " + pairs[0]["Context1"], "",
                     "**Context2:** " + pairs[0]["Context2"], "",
                     "| Perspective | Target1 | Target2 | Correct C1 / C2 |", "| --- | --- | --- | --- |"]
    for pair in pairs[:2]:
        target_notes.append(f"| {pair['target_entity_order']} | {pair['Target1']} | {pair['Target2']} | Target1 / Target2 |")
    target_notes += ["", "Reversal swaps greater and less while retaining equality and inequality. Context texts, positions and gold counts stay fixed.",
                     "Matched baseline pairs use exactly the same two targets, allowing later comparison before and after the transformation.", ""]
    (out / "targets.md").write_text("\n".join(target_notes) + "\n", encoding="utf-8")
    review = ["# Cardinality invariance: all 160 paired rows", "",
              "48 underlying contexts are reused across five comparisons and two target perspectives. No extra synonymous target template is crossed.", ""]
    for pair in pairs:
        review += [f"## {pair['pair_id']}", "", f"**Target1:** {pair['Target1']}", "", f"**Target2:** {pair['Target2']}", ""]
        for i in (1, 2):
            review += [f"**Context{i} (correct Target{i}):** {pair[f'Context{i}']}", "",
                       f"Baseline: {pair[f'baseline_context{i}']}", "",
                       "Gold: `" + json.dumps(pair[f"gold{i}"], sort_keys=True) + "`", ""]
    (out / "paired_review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    files = ("contexts.jsonl", "baselines.jsonl", "contexts.csv", "overview.md", "pairs.jsonl", "pairs.csv",
             "baseline_pairs.jsonl", "probes.jsonl", "targets.md", "paired_review.md")
    manifest = dict(
        version=VERSION, subcategory="cardinality_invariance", status="contexts_and_targets_awaiting_human_review", evaluated=False,
        core_contexts=len(rows), unique_context_texts=len({r["context"] for r in rows}),
        baseline_contexts=len(baseline_rows), setting_transformation_combinations=16,
        contexts_by_setting=dict(Counter(r["setting_id"] for r in rows)),
        contexts_by_transformation=dict(Counter(r["transformation_type"] for r in rows)),
        contexts_by_relation=dict(Counter(r["expected_relation"] for r in rows)),
        contexts_by_affected_collection=dict(Counter(r["affected_collection"] for r in rows)),
        context_word_limit=MAX_WORDS, max_context_words=max(r["context_words"] for r in rows),
        paired_target_expansion=True, paired_rows=len(pairs), paired_context_records=len(probes),
        baseline_paired_rows=len(baseline_pairs), aggregate_score_defined=True,
        default_scoring_method="ewok_context_sensitivity", aggregate_reporter="../report.py",
        pairs_by_contrast=dict(Counter(p["contrast_id"] for p in pairs)),
        pairs_by_perspective=dict(Counter(p["target_entity_order"] for p in pairs)),
        target_templates=["plain"], target_entity_orders=list(ORDERS),
        max_target_words=max(len(p[f"Target{i}"].split()) for p in pairs for i in (1, 2)),
        counting_scope="same individual objects or same team members; arrangement groups are not counted units",
        validation="passed: 48-cell context design, 160 paired rows, target perspective and truth, shared baseline targets, 20-word limit, cardinality invariance",
        semantic_review_note="Structured invariance constraints are authored assumptions; validation does not prove natural-language entailment.",
        uncertainty_note="Settings and transformations are authored development cases, not independent random samples.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        file_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest = generate()
    print(json.dumps({k: manifest[k] for k in (
        "core_contexts", "baseline_contexts", "paired_rows", "baseline_paired_rows", "pairs_by_contrast", "pairs_by_perspective", "max_context_words", "max_target_words")}, indent=2))
