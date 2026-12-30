"""Use the release validator for relations and read only authored draft pairs for interactions."""
import hashlib
import json
from pathlib import Path
import re

from data.physical_relations_pilot import report as benchmark
from data.physical_relations_pilot.benchmark_audit.__main__ import load as release
from .thermal_order import reverse_clauses
from data.physical_interactions_pilot.controls import GRID_FIELDS, grids

DATA = Path(__file__).resolve().parents[2] / "data"
TEXT = ("Context1", "Context2", "Target1", "Target2")


def draft(blob, family):
    text = blob.decode()
    rows = []
    skill = None
    for section in re.split(r"(?=^## Skill \d+:|^### [A-Z]+\d+)", text, flags=re.M):
        heading = section.splitlines()[0]
        if heading.startswith("## Skill "):
            skill = heading.split("`")[1]
        if not heading.startswith("### "):
            continue
        pid = heading.split()[1]
        sub, scene, design, direction, *tags = re.findall(r"`([^`]+)`", heading)
        meta = dict(tag.split("=", 1) for tag in tags)
        fields = re.findall(r"^- \*\*([CT][12]):\*\* (.+)$", section, re.M)
        if not skill or [k for k, v in fields] != ["C1", "C2", "T1", "T2"]:
            raise ValueError(f"Malformed draft pair {pid}")
        rows.append(dict(category=family, family=family, skill_id=skill, subscenario_id=sub,
                         scenario_group_id=scene, contrast_design_id=design,
                         inference_direction=direction, pair_id=pid, control=meta.get("control", ""),
                         target_clause_order=meta.get("target_clause_order", ""),
                         cue_alignment=meta.get("cue_alignment", ""), matched=meta.get("matched", ""),
                         **{k:meta[k] for k in GRID_FIELDS if k in meta},
                         tier=meta.get("tier", ""), correct_target_for_context1="Target1",
                         correct_target_for_context2="Target2", **dict(zip(TEXT, (v.strip() for _,v in fields)))))
    declared = int(re.search(r"\((\d+) pairs", text.splitlines()[0])[1])
    if not rows or len(rows) != declared or len(rows) != text.count("**C1:**"):
        raise ValueError(f"{family}: parsed {len(rows)}, header says {declared}")
    index = {r["pair_id"]:r for r in rows}
    expected = {r["pair_id"] for r in rows if r["target_clause_order"] == "original"}
    for row in rows:
        linked = [index[x] for x in row["matched"].split(",") if x]
        if row["control"] == "target_clause_order":
            # The exact same context may itself be a passive or synonym control.
            if len(linked) != 1 or linked[0]["pair_id"] not in expected:
                raise ValueError(f"Invalid or duplicate clause match for {row['pair_id']}")
            parent = linked[0]
            fixed = ("skill_id", "subscenario_id", "scenario_group_id", "contrast_design_id",
                     "inference_direction", "Context1", "Context2")
            if (row["target_clause_order"] != "reversed"
                    or any(row[k] != parent[k] for k in fixed)
                    or any(row[k] != reverse_clauses(parent[k]) for k in ("Target1", "Target2"))):
                raise ValueError(f"Invalid clause reversal for {row['pair_id']}")
            row["parent"] = parent["pair_id"]
            expected.remove(row["parent"])
        elif row["control"]:
            parents = [r for r in linked if not r["control"] and
                       r["scenario_group_id"] == row["scenario_group_id"]]
            if len(parents) != 1:
                raise ValueError(f"Ambiguous parent for {row['pair_id']}")
            row["parent"] = parents[0]["pair_id"]
    if expected:
        raise ValueError(f"Missing target clause reversals for {sorted(expected)}")
    grids(rows)
    return rows


def load_drafts(selected=None):
    datasets, inputs = {}, {}
    paths = sorted((DATA/"physical_interactions_pilot").glob("*/*_draft.md"))
    if selected is not None:
        paths = [path for path in paths if path.parent.name == selected]
        if not paths:
            raise ValueError(f"Unknown interaction family {selected!r}")
    if not paths:
        raise ValueError("No interaction drafts found")
    for path in paths:
        family = path.parent.name
        if family in datasets:
            raise ValueError(f"Multiple drafts for {family}")
        blob = path.read_bytes()
        datasets[family] = draft(blob, family)
        inputs[family] = dict(path=str(path.relative_to(DATA)), sha256=hashlib.sha256(blob).hexdigest(),
                              pairs=len(datasets[family]), status="draft")
    return datasets, inputs


def load_all():
    datasets, inputs = {}, {}
    for name in benchmark.DATASETS:
        datasets[name], inputs[name] = release(name)
    name = "fit_mention_order"
    rows, _, blob = benchmark.load_dataset(name)
    meta = json.loads((DATA/"physical_relations_pilot/fit/mention_order/manifest.json").read_text())
    if hashlib.sha256(blob).hexdigest() != meta["pairs_sha256"] or len(rows) != meta["pairs"]:
        raise ValueError("Stale fit order diagnostic")
    datasets[name], inputs[name] = rows, meta
    drafts, draft_inputs = load_drafts()
    if datasets.keys() & drafts.keys():
        raise ValueError("Interaction family duplicates a physical relations category")
    datasets.update(drafts)
    inputs.update(draft_inputs)
    for name, rows in datasets.items():
        weights = benchmark.hierarchical_weights(rows)
        for row in rows:
            c,d,t,u = (row[k] for k in TEXT)
            if not all((c,d,t,u)) or c == d or t == u or {
                    row["correct_target_for_context1"], row["correct_target_for_context2"]
            } != {"Target1", "Target2"}:
                raise ValueError(row["pair_id"])
            row["weight"] = weights[row["pair_id"]]
    return datasets, inputs
