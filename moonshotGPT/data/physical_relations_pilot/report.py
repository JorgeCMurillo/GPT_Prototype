#!/usr/bin/env python3
"""Hierarchical scoring and diagnostic slices for custom physical relations.

Context sensitivity (`ewok_context_sensitivity`) is the default scoring method:
each fixed target is compared across Context1 vs. Context2 using all four
conditional target log-likelihoods (`S11`, `S12`, `S21`, `S22`).

Hierarchy (equal weight to each child within its parent at every level):
  pair (`pair_id`) -> scenario (`scenario_group_id`) -> principle (`family`)
  -> domain (`category`) -> overall
Size inserts an equal-weight skill (`skill_id`) level between scenario and family.
Size v0.5 also balances contrast designs within each scene, before paired variants.
"""
import argparse
import hashlib
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_SCORING_METHOD = "ewok_context_sensitivity"
SCORING_METHODS = (DEFAULT_SCORING_METHOD, "completion_choice")
SCORE_FIELDS = (
    "S11_logp_T1_given_C1",
    "S12_logp_T2_given_C1",
    "S21_logp_T1_given_C2",
    "S22_logp_T2_given_C2",
)
HIERARCHY_FIELDS = ("category", "family", "scenario_group_id", "pair_id")
SKILL_HIERARCHY_FIELDS = ("category", "family", "skill_id", "scenario_group_id", "pair_id")
CONTRAST_HIERARCHY_FIELDS = ("category", "family", "skill_id", "scenario_group_id", "contrast_design_id", "pair_id")
SUBSCENARIO_HIERARCHY_FIELDS = (
    "category", "family", "skill_id", "subscenario_id",
    "scenario_group_id", "contrast_design_id", "pair_id",
)
ANNOTATION_FIELDS = ("reasoning_type", "inference_status", "cue_design")
CONTROL_FIELDS = (
    "context_voice", "target_voice", "reference_edge", "width_comparative",
    "clause_order", "target_clause_order", "time_order", "tile_count_basis",
    "height_comparative", "wall_comparative", "ladle_count_basis",
    "pour_target_form", "cue_alignment", "synonym_predicate",
    "fit_target_form", "successful_entity_position", "varying_dimension_owner",
    "target_success_position", "mention_order_match", "mention_order_cell",
    "target_form", "target_synonym", "target_polarity", "tense",
)
DIAGNOSTIC_SLICE_FIELDS = (
    "action_order",
    "jar_target_polarity", "rim_comparative", "lid_target_form", "cube_comparative",
    "contrast_design_id",
    *ANNOTATION_FIELDS,
    *CONTROL_FIELDS,
    "ContextDiff",
    "TargetDiff",
    "context_manipulation",
    "inference_direction",
    "evidence_type",
    "context_entity_order",
    "target_entity_order",
    "target_template_id",
)
ITEM_META_FIELDS = (
    "order_release", "order_source_id", "order_edit",
    "action_order",
    "jar_target_polarity", "rim_comparative", "lid_target_form", "cube_comparative", "matched_pair_ids",
    "contrast_design_id",
    "source_pair_id",
    *ANNOTATION_FIELDS,
    *CONTROL_FIELDS,
    "matched_pair_id",
    "annotation_note",
    "pair_id",
    "category",
    "family",
    "skill_id",
    "subscenario_id",
    "scenario_group_id",
    "rule",
    "ContextDiff",
    "TargetDiff",
    "context_manipulation",
    "inference_direction",
    "evidence_type",
    "context_entity_order",
    "target_entity_order",
    "target_template_id",
    "polarity_id",
    "context1_words",
    "context2_words",
    "target1_words",
    "target2_words",
)
DATASETS = {
    "fit": "fit.generate",
    "size": "size.generate",
    "support_and_coupling": "support_and_coupling.generate",
}


# Order diagnostics reuse core items and are only scored by explicit request.
EVALUATION_DATASETS = {**DATASETS, "fit_mention_order": "fit.mention_order"}


def read_records(data):
    if isinstance(data, bytes):
        text = data.decode("utf-8")
    else:
        text = data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def encode_records(records):
    return ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)).encode("utf-8")


def hierarchy_fields(rows):
    if any("subscenario_id" in row for row in rows):
        return SUBSCENARIO_HIERARCHY_FIELDS
    if any("contrast_design_id" in row for row in rows):
        return CONTRAST_HIERARCHY_FIELDS
    return SKILL_HIERARCHY_FIELDS if any("skill_id" in row for row in rows) else HIERARCHY_FIELDS


def _hierarchy_key(row, fields):
    # Missing optional levels collapse cleanly to a single implicit child,
    # preserving exact weights when scoring fit and size releases together.
    return tuple(
        row.get(field, row["family"]) if field == "skill_id"
        else row.get(field, row["scenario_group_id"]) if field == "subscenario_id"
        else row.get(field, "unspecified") if field == "contrast_design_id"
        else row[field]
        for field in fields
    )


def hierarchical_weights(rows, fields=None):
    """Give each child equal weight within its parent at every design level."""
    if not rows:
        raise ValueError("Cannot compute hierarchical weights for empty rows")
    if fields is None:
        fields = hierarchy_fields(rows)
    children = defaultdict(set)
    seen_keys = set()
    for row in rows:
        key = _hierarchy_key(row, fields)
        if key in seen_keys:
            raise ValueError(f"Duplicate hierarchy key: {key}")
        seen_keys.add(key)
        for depth, value in enumerate(key):
            children[key[:depth]].add(value)
    weights = {}
    for row in rows:
        key = _hierarchy_key(row, fields)
        weights[row["pair_id"]] = math.prod(1.0 / len(children[key[:d]]) for d in range(len(key)))
    if not math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Design levels must identify every pair and weights must sum to one")
    return weights


def load_dataset(category="all", pairs_path=None, *, balanced=True):
    """Load the balanced evaluation. Explicit snapshots keep their original rows."""
    from evaluation.mention_order import load
    return load("physical_relations", category, pairs_path, balanced, load_base_dataset, hierarchical_weights)


def load_base_dataset(category, pairs_path=None):
    if category == "all":
        if pairs_path is not None:
            raise ValueError("--pairs cannot be combined with --category all")
        all_rows = []
        raw_chunks = []
        for name in sorted(DATASETS):
            rows, _, pair_bytes = load_base_dataset(name)
            all_rows.extend(rows)
            raw_chunks.append(pair_bytes)
        weights = hierarchical_weights(all_rows)
        return all_rows, weights, b"".join(raw_chunks)

    if category not in EVALUATION_DATASETS:
        raise ValueError(f"Unknown category: {category!r}")
    dataset = importlib.import_module("data.physical_relations_pilot." + EVALUATION_DATASETS[category])
    path = Path(pairs_path) if pairs_path is not None else dataset.OUT / "pairs.jsonl"
    pair_bytes = path.read_bytes()
    rows = read_records(pair_bytes)
    dataset.validate(rows)
    weights = hierarchical_weights(rows)
    return rows, weights, pair_bytes


def _weighted_metrics(group):
    total_w = math.fsum(item["weight"] for item in group)
    if total_w <= 0:
        raise ValueError("Expected positive group weight")
    return dict(
        accuracy=math.fsum(item["weight"] * item["pair_accuracy"] for item in group) / total_w,
        accuracy_direction1=math.fsum(item["weight"] * item["correct1"] for item in group) / total_w,
        accuracy_direction2=math.fsum(item["weight"] * item["correct2"] for item in group) / total_w,
        both_directions_correct_accuracy=(
            math.fsum(item["weight"] * item["both_directions_correct"] for item in group) / total_w
        ),
        mean_margin=math.fsum(item["weight"] * item["mean_margin"] for item in group) / total_w,
        unweighted_accuracy=math.fsum(item["pair_accuracy"] for item in group) / len(group),
        unweighted_both_directions_correct_accuracy=(
            math.fsum(item["both_directions_correct"] for item in group) / len(group)
        ),
        paired_rows=len(group),
        weight_share=total_w,
    )


def score(
    records,
    rows,
    weights=None,
    *,
    scoring_method=DEFAULT_SCORING_METHOD,
    score_reduction="mean",
):
    """Score all four likelihoods with the dataset hierarchy and diagnostic slices."""
    if scoring_method not in SCORING_METHODS or score_reduction not in ("mean", "sum"):
        raise ValueError("Unknown scoring method or likelihood reduction")
    if weights is None:
        weights = hierarchical_weights(rows)

    expected = {row["pair_id"] for row in rows}
    if (
        len(expected) != len(rows)
        or set(weights) != expected
        or any(not math.isfinite(w) or w <= 0 for w in weights.values())
        or not math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError("Expected unique pairs and positive, complete weights summing to one")

    lookup = {}
    for record in records:
        pid = record["pair_id"]
        if pid in lookup:
            raise ValueError(f"Duplicate likelihood record: {pid}")
        for field in SCORE_FIELDS:
            value = record.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite likelihood for {pid}: {field}")
        if record.get("score_reduction", score_reduction) != score_reduction:
            raise ValueError("Likelihood reductions must match the declared score_reduction")
        lookup[pid] = record

    if set(lookup) != expected:
        raise ValueError(
            f"Likelihood records must cover exactly all pairs: "
            f"{len(expected - set(lookup))} missing, {len(set(lookup) - expected)} unexpected"
        )

    # Level 1: Pair scores
    items = []
    for row in rows:
        if [row[f"correct_target_for_context{i}"] for i in (1, 2)] != ["Target1", "Target2"]:
            raise ValueError(f"Expected C1/T1 and C2/T2 gold alignment for {row['pair_id']}")
        record = lookup[row["pair_id"]]
        s11, s12, s21, s22 = (record[field] for field in SCORE_FIELDS)
        if scoring_method == DEFAULT_SCORING_METHOD:
            margins = (s11 - s21, s22 - s12)
        else:
            margins = (s11 - s12, s22 - s21)
        correct1 = margins[0] > 0
        correct2 = margins[1] > 0
        item = {key: row[key] for key in ITEM_META_FIELDS if key in row}
        item.update({field: record[field] for field in SCORE_FIELDS})
        item.update(
            weight=weights[row["pair_id"]],
            margin1=margins[0],
            margin2=margins[1],
            mean_margin=(margins[0] + margins[1]) / 2.0,
            correct1=correct1,
            correct2=correct2,
            both_directions_correct=bool(correct1 and correct2),
            pair_accuracy=(int(correct1) + int(correct2)) / 2.0,
            ties=int(margins[0] == 0) + int(margins[1] == 0),
        )
        items.append(item)

    # Level 2: Scenario aggregation + cross-variant consistency
    scenario_groups = defaultdict(list)
    for item in items:
        scenario_groups[(item["category"], item["family"], item["scenario_group_id"])].append(item)

    scenarios = {}
    for (category, family, scenario_id), group in sorted(scenario_groups.items()):
        metrics = _weighted_metrics(group)
        variant_accs = [i["pair_accuracy"] for i in group]
        scenarios[scenario_id] = dict(
            category=category,
            family=family,
            scenario_group_id=scenario_id,
            **metrics,
            all_variants_both_correct=all(i["both_directions_correct"] for i in group),
            min_variant_accuracy=min(variant_accs),
            max_variant_accuracy=max(variant_accs),
            variant_accuracy_spread=max(variant_accs) - min(variant_accs),
            variant_pair_ids=[i["pair_id"] for i in group],
        )
        skill_ids = {i.get("skill_id") for i in group}
        if len(skill_ids) != 1:
            raise ValueError(f"Scenario {scenario_id} spans multiple skills")
        if group[0].get("skill_id") is not None:
            scenarios[scenario_id]["skill_id"] = group[0]["skill_id"]
        subscenario_ids = {i.get("subscenario_id") for i in group}
        if len(subscenario_ids) != 1:
            raise ValueError(f"Scenario {scenario_id} spans multiple subscenarios")
        if group[0].get("subscenario_id") is not None:
            scenarios[scenario_id]["subscenario_id"] = group[0]["subscenario_id"]

    subscenarios = {}
    subscenario_groups = defaultdict(list)
    for item in items:
        if "subscenario_id" in item:
            subscenario_groups[(item["category"], item["family"], item["skill_id"], item["subscenario_id"])].append(item)
    for (category, family, skill_id, subscenario_id), group in sorted(subscenario_groups.items()):
        sc_list = [s for s in scenarios.values()
                   if (s["category"], s["family"], s.get("skill_id"), s.get("subscenario_id"))
                   == (category, family, skill_id, subscenario_id)]
        sub_metrics = _weighted_metrics(group)
        subscenarios[subscenario_id] = dict(
            category=category, family=family, skill_id=skill_id, subscenario_id=subscenario_id,
            scenario_count=len(sc_list), **sub_metrics,
            scenario_consistency_rate=math.fsum(
                s["weight_share"] * s["all_variants_both_correct"] for s in sc_list
            ) / sub_metrics["weight_share"],
            scenarios=[s["scenario_group_id"] for s in sc_list],
        )

    skills = {}
    skill_groups = defaultdict(list)
    for item in items:
        if "skill_id" in item:
            skill_groups[(item["category"], item["family"], item["skill_id"])].append(item)
    for (category, family, skill_id), group in sorted(skill_groups.items()):
        sc_list = [s for s in scenarios.values()
                   if (s["category"], s["family"], s.get("skill_id")) == (category, family, skill_id)]
        skill_metrics = _weighted_metrics(group)
        skills[skill_id] = dict(
            category=category, family=family, skill_id=skill_id,
            scenario_count=len(sc_list), **skill_metrics,
            scenario_consistency_rate=math.fsum(
                s["weight_share"] * s["all_variants_both_correct"] for s in sc_list
            ) / skill_metrics["weight_share"],
            scenarios=[s["scenario_group_id"] for s in sc_list],
        )
        sub_list = [sub for sub in subscenarios.values()
                    if (sub["category"], sub["family"], sub["skill_id"]) == (category, family, skill_id)]
        if sub_list:
            skills[skill_id]["subscenario_count"] = len(sub_list)
            skills[skill_id]["subscenarios"] = [sub["subscenario_id"] for sub in sub_list]

    # Physical principle: macro-average across skills where present, then scenes.
    family_groups = defaultdict(list)
    family_scenarios = defaultdict(list)
    for item in items:
        family_groups[(item["category"], item["family"])].append(item)
    for sc in scenarios.values():
        family_scenarios[(sc["category"], sc["family"])].append(sc)

    families = {}
    for (category, family), group in sorted(family_groups.items()):
        metrics = _weighted_metrics(group)
        sc_list = family_scenarios[(category, family)]
        families[family] = dict(
            category=category,
            family=family,
            scenario_count=len(sc_list),
            **metrics,
            scenario_consistency_rate=math.fsum(
                s["weight_share"] * s["all_variants_both_correct"] for s in sc_list
            ) / metrics["weight_share"],
            mean_variant_accuracy_spread=math.fsum(
                s["weight_share"] * s["variant_accuracy_spread"] for s in sc_list
            ) / metrics["weight_share"],
            scenarios=[s["scenario_group_id"] for s in sc_list],
        )

    # Level 4: Category (`category`) macro-average across principles
    category_groups = defaultdict(list)
    category_families = defaultdict(list)
    category_scenarios = defaultdict(list)
    for item in items:
        category_groups[item["category"]].append(item)
    for fam in families.values():
        category_families[fam["category"]].append(fam)
    for sc in scenarios.values():
        category_scenarios[sc["category"]].append(sc)

    categories = {}
    for category, group in sorted(category_groups.items()):
        metrics = _weighted_metrics(group)
        fam_list = category_families[category]
        sc_list = category_scenarios[category]
        categories[category] = dict(
            category=category,
            family_count=len(fam_list),
            scenario_count=len(sc_list),
            **metrics,
            family_mean_scenario_consistency_rate=(
                math.fsum(f["scenario_consistency_rate"] for f in fam_list) / len(fam_list)
            ),
            raw_scenario_consistency_rate=sum(s["all_variants_both_correct"] for s in sc_list) / len(sc_list),
            mean_variant_accuracy_spread=(
                math.fsum(f["mean_variant_accuracy_spread"] for f in fam_list) / len(fam_list)
            ),
            families=[f["family"] for f in fam_list],
        )

    # Orthogonal diagnostic slices
    diagnostic_slices = {}
    for field in DIAGNOSTIC_SLICE_FIELDS:
        groups = defaultdict(list)
        for item in items:
            if field in item and item[field] is not None:
                groups[str(item[field])].append(item)
        if groups:
            diagnostic_slices[field] = {
                key: dict(
                    **_weighted_metrics(group),
                    scenario_count=len({i["scenario_group_id"] for i in group}),
                    family_count=len({i["family"] for i in group}),
                )
                for key, group in sorted(groups.items())
            }

    overall_metrics = _weighted_metrics(items)
    cat_list = list(categories.values())
    summary = dict(
        scoring_method=scoring_method,
        score_reduction=score_reduction,
        judgment_axis="target" if scoring_method == DEFAULT_SCORING_METHOD else "context",
        hierarchy_levels=list(hierarchy_fields(rows)),
        **overall_metrics,
        judgments=2 * len(rows),
        category_count=len(categories),
        family_count=len(families),
        scenario_count=len(scenarios),
        scenario_consistency_rate=(
            math.fsum(c["family_mean_scenario_consistency_rate"] for c in cat_list) / len(cat_list)
        ),
        raw_scenario_consistency_rate=sum(s["all_variants_both_correct"] for s in scenarios.values()) / len(scenarios),
        ties=sum(item["ties"] for item in items),
        ties_count_as_incorrect=True,
        aggregation=(
            "hierarchical macro-average (equal weight per child at every level: "
            + " -> ".join(reversed(hierarchy_fields(rows))) + ")"
        ),
        uncertainty_note=(
            "Descriptive results on authored, structured minimal pairs; "
            "no independent-sample confidence interval is defined."
        ),
        hierarchy=dict(
            categories=categories,
            families=families,
            scenarios=scenarios,
        ),
        diagnostic_slices=diagnostic_slices,
    )
    if skills:
        summary["skill_count"] = len(skills)
        summary["hierarchy"]["skills"] = skills
    if subscenarios:
        summary["subscenario_count"] = len(subscenarios)
        summary["hierarchy"]["subscenarios"] = subscenarios
    return summary, items


def render_markdown(summary, title="Physical relations report"):
    has_skills = "skills" in summary["hierarchy"]
    has_subscenarios = "subscenarios" in summary["hierarchy"]
    lines = [
        f"# {title}",
        "",
        f"**Hierarchical {summary['scoring_method']} accuracy: {summary['accuracy']:.2%}** "
        f"(unweighted: {summary['unweighted_accuracy']:.2%})",
        "",
        f"- Judgment axis: fixed `{summary['judgment_axis']}` | likelihood reduction: `{summary['score_reduction']}` | ties: {summary['ties']} (counted incorrect)",
        f"- Direction 1: {summary['accuracy_direction1']:.2%} | Direction 2: {summary['accuracy_direction2']:.2%} | Both directions correct: {summary['both_directions_correct_accuracy']:.2%}",
        f"- Hierarchical scenario consistency (all variants both-dir correct): {summary['scenario_consistency_rate']:.2%} "
        f"(raw across {summary['scenario_count']} scenarios: {summary['raw_scenario_consistency_rate']:.2%})",
        f"- Coverage: {summary['category_count']} categories, {summary['family_count']} principles (`family`), "
        f"{summary['scenario_count']} scenarios, {summary['paired_rows']} minimal pairs",
        "",
        "## Principles (`family`)" if has_skills else "## Level 3 — Principles (`family`)",
        "",
        "| Category | Principle (`family`) | Scenarios | Pairs | Accuracy | Both-dir | All-variants consistent | Mean spread | Mean margin |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in summary["hierarchy"]["families"].values():
        lines.append(
            f"| `{fam['category']}` | `{fam['family']}` | {fam['scenario_count']} | {fam['paired_rows']} "
            f"| {fam['accuracy']:.2%} | {fam['both_directions_correct_accuracy']:.2%} "
            f"| {fam['scenario_consistency_rate']:.2%} | {fam['mean_variant_accuracy_spread']:.2f} "
            f"| {fam['mean_margin']:+.3f} |"
        )

    if has_skills:
        lines += [
            "", "## Skills (`skill_id`)", "",
            "Equal weight per skill within each family; scenes and paired variants share their skill's weight.",
            "", "| Family | Skill | Scenes | Pairs | Weight share | Accuracy | Both-dir |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for skill in summary["hierarchy"]["skills"].values():
            lines.append(
                f"| `{skill['family']}` | `{skill['skill_id']}` | {skill['scenario_count']} | {skill['paired_rows']} "
                f"| {skill['weight_share']:.2%} | {skill['accuracy']:.2%} "
                f"| {skill['both_directions_correct_accuracy']:.2%} |"
            )

    if has_subscenarios:
        lines += [
            "", "## Sub-scenarios (`subscenario_id`)", "",
            "Equal weight per sub-scenario within each skill; everyday scenes and wording variants share their sub-scenario's weight.",
            "", "| Family | Skill | Sub-scenario | Scenes | Pairs | Weight share | Accuracy | Both-dir |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for sub in summary["hierarchy"]["subscenarios"].values():
            lines.append(
                f"| `{sub['family']}` | `{sub['skill_id']}` | `{sub['subscenario_id']}` | {sub['scenario_count']} | {sub['paired_rows']} "
                f"| {sub['weight_share']:.2%} | {sub['accuracy']:.2%} "
                f"| {sub['both_directions_correct_accuracy']:.2%} |"
            )

    lines += [
        "",
        "## Scenes (`scenario_group_id`)" if has_skills else "## Level 2 — Scenarios (`scenario_group_id`)",
        "",
        "| Principle (`family`) " + ("| Skill " if has_skills else "")
        + ("| Sub-scenario " if has_subscenarios else "")
        + "| Scenario | Pairs | Accuracy | Both-dir | All-variants pass | Spread (max-min) | Mean margin |",
        "| --- " + ("| --- " if has_skills else "")
        + ("| --- " if has_subscenarios else "")
        + "| --- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for sc in summary["hierarchy"]["scenarios"].values():
        pass_flag = "yes" if sc["all_variants_both_correct"] else "no"
        lines.append(
            f"| `{sc['family']}` " + (f"| `{sc.get('skill_id', '—')}` " if has_skills else "")
            + (f"| `{sc.get('subscenario_id', '—')}` " if has_subscenarios else "")
            + f"| `{sc['scenario_group_id']}` | {sc['paired_rows']} "
            f"| {sc['accuracy']:.2%} | {sc['both_directions_correct_accuracy']:.2%} "
            f"| {pass_flag} | {sc['variant_accuracy_spread']:.2f} | {sc['mean_margin']:+.3f} |"
        )

    lines += ["", "## Orthogonal Diagnostic Slices", ""]
    if "inference_status" in summary["diagnostic_slices"]:
        lines += [
            "The reasoning, inference and cue labels are provisional pair-level annotations. "
            "Each slice uses the original weights normalized within the group. "
            "All pairs retain their authored answers, including those flagged as underdetermined.",
            "",
        ]
    if "context_voice" in summary["diagnostic_slices"]:
        lines += [
            "Wording comparisons include only matched active/passive variants sharing identical targets and gold evidence.",
            "",
        ]
    if "varying_dimension_owner" in summary["diagnostic_slices"]:
        lines += [
            "The dimension comparison varies either the object or the opening on the same axis. "
            "It excludes rotations with fixed dimensions.",
            "",
        ]
    if "successful_entity_position" in summary["diagnostic_slices"]:
        lines += [
            "Successful entity position compares matched contexts with fixed targets. "
            "F29d/F29e also switch between wider and narrower.",
            "",
        ]
    for field, groups in summary["diagnostic_slices"].items():
        lines += [
            f"### `{field}`",
            "",
            "| Value | Scenarios | Pairs | Weighted acc | Unweighted acc | Both-dir (weighted) | Mean margin |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for value, stats in groups.items():
            lines.append(
                f"| `{value}` | {stats['scenario_count']} | {stats['paired_rows']} "
                f"| {stats['accuracy']:.2%} | {stats['unweighted_accuracy']:.2%} "
                f"| {stats['both_directions_correct_accuracy']:.2%} | {stats['mean_margin']:+.3f} |"
            )
        lines.append("")

    lines.append(summary["uncertainty_note"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=tuple(EVALUATION_DATASETS) + ("all",), default="fit")
    parser.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="JSONL containing pair_id and all four S11/S12/S21/S22 likelihood fields",
    )
    parser.add_argument("--pairs", type=Path, help="Override the generated pairs.jsonl for a single category")
    parser.add_argument("--scoring-method", choices=SCORING_METHODS, default=DEFAULT_SCORING_METHOD)
    parser.add_argument("--score-reduction", choices=("mean", "sum"), default="mean")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    rows, weights, pair_bytes = load_dataset(args.category, args.pairs)
    score_bytes = args.scores.read_bytes()
    summary, items = score(
        read_records(score_bytes),
        rows,
        weights,
        scoring_method=args.scoring_method,
        score_reduction=args.score_reduction,
    )
    summary.update(
        target_category=args.category,
        pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
        scores_sha256=hashlib.sha256(score_bytes).hexdigest(),
        report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    title = f"Physical relations: {args.category}"
    markdown = render_markdown(summary, title=title)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "input_pairs.jsonl": pair_bytes,
        "input_scores.jsonl": score_bytes,
        "item_scores.jsonl": encode_records(items),
        "summary.json": (json.dumps(summary, indent=2) + "\n").encode("utf-8"),
        "report.md": markdown.encode("utf-8"),
    }
    for filename, content in outputs.items():
        (args.output_dir / filename).write_bytes(content)
    print(f"Wrote hierarchical physical-relations report to {args.output_dir} (accuracy={summary['accuracy']:.2%}).")


if __name__ == "__main__":
    main()
