"""Strict 2x2 cue-alignment comparison grid checks for social interactions."""
from collections import Counter, defaultdict
from itertools import product
import re

from data.social_interactions_pilot import catalog

GRID_FIELDS = ("grid", "row_factor", "column_factor")
SUPPORTED_COLUMN_SETS = (
    frozenset({"correct_first", "correct_second"}),
    frozenset({"active", "passive"}),
    frozenset({"base_order", "reordered"}),
    frozenset({"base_framing", "alt_framing"}),
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def first_label(row: dict, j: str) -> bool:
    """Return True if Context{j} mentions Target{j}'s distinguishing label token first."""
    a, b = _words(row["Target" + j]), _words(row["Target" + ("2" if j == "1" else "1")])
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or len(diff) != 1:
        raise ValueError(f"{row['pair_id']}: expected targets differing by exactly one label token")
    x, y = diff[0]
    context = _words(row["Context" + j])
    if context.count(x) != 1 or context.count(y) != 1:
        raise ValueError(f"{row['pair_id']}: expected each distinguishing label once in Context{j}")
    return context.index(x) < context.index(y)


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
