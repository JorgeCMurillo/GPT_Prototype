#!/usr/bin/env python3
"""Hierarchical scoring and dataset loader for custom material properties."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.material_properties_pilot import controls, generate
from data.physical_relations_pilot import report as rel_report

DEFAULT_SCORING_METHOD = rel_report.DEFAULT_SCORING_METHOD
SCORING_METHODS = rel_report.SCORING_METHODS
SCORE_FIELDS = rel_report.SCORE_FIELDS
FAMILIES = generate.FAMILIES
DATASETS = ("all", *FAMILIES)


def release_dir(category: str = "all") -> Path:
    if category == "all":
        return generate.OUT
    if category in FAMILIES:
        return generate.ROOT / category / "generated"
    raise ValueError(f"Unknown material_properties category: {category!r}")


def load_dataset(category="all", pairs_path=None, *, balanced=True):
    """Load the balanced evaluation. Explicit snapshots keep their original rows."""
    from evaluation.mention_order import load
    return load("material_properties", category, pairs_path, balanced, load_base_dataset, hierarchical_weights)


def load_base_dataset(category: str = "all", pairs_path: Path | None = None):
    """Load and validate a compiled material-properties release and its weights."""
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
    for field in ("matter_class", "material_evidence", "setting", "tier", "review_grade", "review_status"):
        groups = defaultdict(list)
        for item in items:
            row = by_id[item["pair_id"]]
            if field in row:
                item[field] = row[field]
                groups[row[field] or "unreviewed"].append(item)
        if groups:
            summary["diagnostic_slices"][field] = {
                key: dict(
                    **rel_report._weighted_metrics(group),
                    scenario_count=len({i["scenario_group_id"] for i in group}),
                    family_count=len({i["family"] for i in group}),
                )
                for key, group in groups.items()
            }
    decisions = {
        item["pair_id"]: tuple((v > 0) - (v < 0) for v in (item["margin1"], item["margin2"]))
        for item in items
    }
    summary["control_checks"] = matched_control_diagnostics(rows, decisions)
    return summary, items
