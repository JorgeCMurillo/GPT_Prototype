"""Strict 2x2 cue-alignment comparison grid checks for social properties."""
from collections import Counter, defaultdict
from itertools import product
import re

from data.social_properties_pilot import catalog

GRID_FIELDS = ("grid", "row_factor", "column_factor")
SUPPORTED_COLUMN_SETS = (
    frozenset({"correct_first", "correct_second"}),
    frozenset({"active", "passive"}),
    frozenset({"base_order", "reordered"}),
    frozenset({"base_framing", "alt_framing"}),
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def first_label(row: dict, j: str, *, allow_repeats: bool = False) -> bool:
    """Return True if Context{j} mentions Target{j}'s distinguishing label token first."""
    a, b = _words(row["Target" + j]), _words(row["Target" + ("2" if j == "1" else "1")])
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or len(diff) != 1:
        raise ValueError(f"{row['pair_id']}: expected targets differing by exactly one label token")
    x, y = diff[0]
    context = _words(row["Context" + j])
    if x not in context or y not in context:
        raise ValueError(f"{row['pair_id']}: missing distinguishing label in Context{j}")
    if not allow_repeats and (context.count(x) != 1 or context.count(y) != 1):
        raise ValueError(f"{row['pair_id']}: expected each distinguishing label once in Context{j}")
    return context.index(x) < context.index(y)


def validate_order_pairs(rows: list[dict]) -> None:
    """Require one opposite-order counterpart per two-person wording, including variants."""
    sources = {r["pair_id"]: r for r in rows
               if r["agent_count"] == 2 and r.get("control") != "mention_order"}
    for row in rows:
        if row.get("control") != "mention_order":
            continue
        pid = row["pair_id"]
        source_id = row.get("order_source_id", row["parent_pair_id"])
        source = sources.pop(source_id, None)
        if source is None or row["agent_count"] != 2:
            raise ValueError(f"{pid}: invalid or repeated order source {source_id}")
        if source.get("parent_pair_id", source_id) != row["parent_pair_id"]:
            raise ValueError(f"{pid}: order source belongs to a different parent")
        for field in ("family", "skill_id", "subscenario_id", "scenario_group_id",
                      "contrast_design_id", "inference_direction", "regularity_id"):
            if source[field] != row[field]:
                raise ValueError(f"{pid}: order source differs in {field}")
        if row["Context1"] == source["Context2"] or row["Context2"] == source["Context1"]:
            raise ValueError(f"{pid}: swapped answers instead of reversing mention order")
        for j in ("1", "2"):
            # IH08g introduces the two climbers before describing their actions.
            if first_label(source, j, allow_repeats=True) == first_label(row, j, allow_repeats=True):
                raise ValueError(f"{pid}: mention order did not reverse in Context{j}")
    if sources:
        raise ValueError(f"Missing mention-order controls for {sorted(sources)}")


def grids(rows: list[dict]) -> dict[str, list[dict]]:
    """Validate 2x2 cue_alignment x {mention_order | context_voice | clause_order | framing} grids."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if any(r.get(k) for k in GRID_FIELDS):
            if not all(r.get(k) for k in GRID_FIELDS):
                raise ValueError(f"{r['pair_id']}: incomplete grid metadata")
            groups[r["grid"]].append(r)

    for name, group in groups.items():
        row_vals = {r["row_factor"] for r in group}
        col_vals = frozenset(r["column_factor"] for r in group)
        if row_vals != {"aligned", "conflicting"}:
            raise ValueError(f"{name}: expected row_factor in {{aligned, conflicting}}")
        if col_vals not in SUPPORTED_COLUMN_SETS:
            raise ValueError(f"{name}: unsupported column_factor set {set(col_vals)!r}")

        cells = {(r["row_factor"], r["column_factor"]): r for r in group}
        if len(group) != 4 or set(cells) != set(product(row_vals, col_vals)):
            raise ValueError(f"{name}: expected all four cells of 2x2 grid exactly once")
        if len({(r["family"], r["subscenario_id"]) for r in group}) != 1:
            raise ValueError(f"{name}: grid members differ in family or subscenario_id")

        family = group[0]["family"]
        if col_vals == frozenset({"active", "passive"}) and family in catalog.STATIVE_FAMILIES:
            raise ValueError(f"{name}: passive-voice grids are disallowed on stative family {family!r}")

        targets = {(r["Target1"], r["Target2"]) for r in group}
        if len(targets) != 1:
            raise ValueError(f"{name}: targets must stay fixed across all four cells")

        for (a, _), r in cells.items():
            if r.get("cue_alignment") != a:
                raise ValueError(f"{r['pair_id']}: cue_alignment does not match row_factor {a!r}")

        if col_vals == frozenset({"correct_first", "correct_second"}):
            for (a, b), r in cells.items():
                expected_first = b == "correct_first"
                for j in ("1", "2"):
                    if first_label(r, j) != expected_first:
                        raise ValueError(f"{r['pair_id']}: incorrect mention order in Context{j}")
            for a in ("aligned", "conflicting"):
                first_row = cells[a, "correct_first"]
                second_row = cells[a, "correct_second"]
                for j in ("1", "2"):
                    if Counter(_words(first_row["Context" + j])) != Counter(_words(second_row["Context" + j])):
                        raise ValueError(f"{name}: mention order changed context words in {a} Context{j}")
        elif col_vals == frozenset({"base_order", "reordered"}):
            for a in ("aligned", "conflicting"):
                base_row = cells[a, "base_order"]
                reordered_row = cells[a, "reordered"]
                for j in ("1", "2"):
                    if Counter(_words(base_row["Context" + j])) != Counter(_words(reordered_row["Context" + j])):
                        raise ValueError(f"{name}: clause order changed context words in {a} Context{j}")
                if (
                    base_row["Context1"] == reordered_row["Context1"]
                    and base_row["Context2"] == reordered_row["Context2"]
                ):
                    raise ValueError(f"{name}: clause order cells have identical surface text in {a}")
        elif col_vals == frozenset({"base_framing", "alt_framing"}):
            for a in ("aligned", "conflicting"):
                base_row = cells[a, "base_framing"]
                alt_row = cells[a, "alt_framing"]
                if (
                    base_row["Context1"] == alt_row["Context1"]
                    and base_row["Context2"] == alt_row["Context2"]
                ):
                    raise ValueError(f"{name}: framing cells have identical surface text in {a}")

    return dict(groups)


def grid_results(rows: list[dict], decisions: dict[str, tuple[int, int]]) -> dict[str, dict]:
    """Summarize per-grid strict pass/fail results (all 8 directional judgments required; ties fail)."""
    results = {}
    for name, group in grids(rows).items():
        cells = [
            {
                "pair_id": r["pair_id"],
                "row": r["row_factor"],
                "column": r["column_factor"],
                "decisions": decisions[r["pair_id"]],
                "passed": decisions[r["pair_id"]] == (1, 1),
            }
            for r in group
        ]
        values = [v for c in cells for v in c["decisions"]]
        results[name] = {
            "cells": cells,
            "correct": values.count(1),
            "wrong": values.count(-1),
            "undecided": values.count(0),
            "all_passed": values.count(1) == 8,
        }
    return results
