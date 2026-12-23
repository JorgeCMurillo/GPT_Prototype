#!/usr/bin/env python3
"""Hierarchical scoring and dataset loader for custom social interactions."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.physical_relations_pilot import report as rel_report
from data.social_interactions_pilot import controls, generate

DEFAULT_SCORING_METHOD = rel_report.DEFAULT_SCORING_METHOD
SCORING_METHODS = rel_report.SCORING_METHODS
SCORE_FIELDS = rel_report.SCORE_FIELDS
FAMILIES = generate.FAMILIES
DATASETS = ("all", *FAMILIES)

SOCIAL_INT_SLICE_FIELDS = (
    "regularity_id",
    "queried_property",
    "inference_strength",
    "judgment_basis",
    "antecedent_type",
    "agent_count",
    "valence_alignment",
    "setting",
    "tier",
    "control",
    "review_grade",
    "review_status",
)
SOCIAL_INT_ITEM_FIELDS = (
    *SOCIAL_INT_SLICE_FIELDS,
    "cross_direction_pair_id",
)


def release_dir(category: str = "all") -> Path:
    if category == "all":
        return generate.OUT
    if category in FAMILIES:
        return generate.ROOT / category / "generated"
    raise ValueError(f"Unknown social_interactions category: {category!r}")


def load_dataset(category: str = "all", pairs_path: Path | None = None):
    """Load and validate a compiled social-interactions release and its weights."""
    out_dir = release_dir(category)
    path = Path(pairs_path) if pairs_path is not None else out_dir / "pairs.jsonl"
    pair_bytes = path.read_bytes()
    rows = rel_report.read_records(pair_bytes)
    weights = generate.validate(rows)
    if pairs_path is None:
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["pairs_sha256"] != hashlib.sha256(pair_bytes).hexdigest() or manifest["pairs"] != len(rows):
            raise ValueError(f"{category}: pairs.jsonl does not match manifest.json")
    return rows, weights, pair_bytes


def hierarchical_weights(rows: list[dict]) -> dict[str, float]:
    return rel_report.hierarchical_weights(rows, generate.HIERARCHY_LEVELS)


def matched_control_diagnostics(rows: list[dict], decisions: dict[str, tuple[int, int]]) -> dict:
    """Count how often a correct parent survives its matched controls."""
    by_type = {}
    failures = []
    for row in rows:
        ctrl = row.get("control")
        if not ctrl:
            continue
        parent_id = row["parent_pair_id"]
        p_ok = decisions[parent_id] == (1, 1)
        c_ok = decisions[row["pair_id"]] == (1, 1)
        bucket = by_type.setdefault(
            ctrl,
            {"links": 0, "parent_correct": 0, "both_correct": 0, "control_wrong": 0},
        )
        bucket["links"] += 1
        if p_ok:
            bucket["parent_correct"] += 1
            if c_ok:
                bucket["both_correct"] += 1
            else:
                bucket["control_wrong"] += 1
                failures.append(
                    {
                        "parent": parent_id,
                        "pair_id": row["pair_id"],
                        "control": ctrl,
                        "status": "control_wrong",
                    }
                )
    return {"matched_links": by_type, "failures": failures, "grids": controls.grid_results(rows, decisions)}


def direction_comparison(rows: list[dict], items: list[dict]) -> dict:
    """Compare forward vs reverse_diagnostic performance on matched regularities."""
    by_reg_dir: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row, item in zip(rows, items):
        reg_id = row.get("regularity_id")
        if reg_id:
            by_reg_dir[reg_id][row["inference_direction"]].append(item)

    matched_regs = sorted(
        reg_id
        for reg_id, dirs in by_reg_dir.items()
        if "forward" in dirs and "reverse_diagnostic" in dirs
    )
    if not matched_regs:
        return {"matched_regularity_count": 0, "matched_regularities": [], "by_direction": {}}

    by_direction = {}
    for direction in ("forward", "reverse_diagnostic"):
        group = [item for reg_id in matched_regs for item in by_reg_dir[reg_id][direction]]
        metrics = rel_report._weighted_metrics(group)
        metrics["both_directions_correct_rate"] = metrics["both_directions_correct_accuracy"]
        metrics["regularity_count"] = len(matched_regs)
        by_direction[direction] = metrics

    return {
        "matched_regularity_count": len(matched_regs),
        "matched_regularities": matched_regs,
        "by_direction": by_direction,
    }


def substantive_skills_summary(rows: list[dict], items: list[dict]) -> dict:
    """Average over substantive skills alone with families equally weighted (excluding dissociation blocks)."""
    sub_rows = [r for r in rows if r["skill_id"] not in generate.DISSOCIATION_SKILLS]
    if not sub_rows:
        return {}
    sub_weights = hierarchical_weights(sub_rows)
    by_id = {item["pair_id"]: item for item in items}
    reweighted = [
        dict(by_id[r["pair_id"]], weight=sub_weights[r["pair_id"]])
        for r in sub_rows
    ]
    metrics = rel_report._weighted_metrics(reweighted)
    metrics["both_directions_correct_rate"] = metrics["both_directions_correct_accuracy"]
    metrics["family_count"] = len({r["family"] for r in sub_rows})
    metrics["skill_count"] = len({r["skill_id"] for r in sub_rows})
    return metrics


def score(
    records,
    rows,
    weights=None,
    *,
    scoring_method=DEFAULT_SCORING_METHOD,
    score_reduction="mean",
):
    if weights is None:
        weights = hierarchical_weights(rows)
    summary, items = rel_report.score(
        records,
        rows,
        weights=weights,
        scoring_method=scoring_method,
        score_reduction=score_reduction,
    )
    by_id = {r["pair_id"]: r for r in rows}
    for item in items:
        row = by_id[item["pair_id"]]
        for field in SOCIAL_INT_ITEM_FIELDS:
            if field in row:
                item[field] = row[field]

    for field in SOCIAL_INT_SLICE_FIELDS:
        groups = defaultdict(list)
        for item in items:
            row = by_id[item["pair_id"]]
            if field in row:
                val = row[field]
                key = str(val) if val not in (None, "") else "unreviewed"
                groups[key].append(item)
        if groups:
            summary["diagnostic_slices"][field] = {
                key: dict(
                    **rel_report._weighted_metrics(group),
                    scenario_count=len({i["scenario_group_id"] for i in group}),
                    family_count=len({i["family"] for i in group}),
                )
                for key, group in sorted(groups.items())
            }

    total_w = math.fsum(item["weight"] for item in items)
    summary["both_directions_correct_rate"] = (
        math.fsum(item["weight"] * item["both_directions_correct"] for item in items) / total_w
    )
    summary["substantive_skills_only"] = substantive_skills_summary(rows, items)
    summary["direction_comparison"] = direction_comparison(rows, items)

    decisions = {
        item["pair_id"]: tuple((v > 0) - (v < 0) for v in (item["margin1"], item["margin2"]))
        for item in items
    }
    summary["control_checks"] = matched_control_diagnostics(rows, decisions)
    return summary, items


def score_both_axes(
    records,
    rows,
    weights=None,
    *,
    score_reduction="mean",
) -> dict:
    """Return scored summaries and items for both ewok_context_sensitivity and completion_choice."""
    if weights is None:
        weights = hierarchical_weights(rows)
    return {
        method: score(records, rows, weights, scoring_method=method, score_reduction=score_reduction)
        for method in SCORING_METHODS
    }
