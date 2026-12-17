"""Physical dynamics crosses two linked core pairs with mention order."""
from collections import defaultdict
from itertools import product
import re

GRID_FIELDS = ("grid", "row_factor", "column_factor")
HEIGHTS = ("implicit", "explicit_absolute", "explicit_comparative")


def first_label(row, j):
    """Does context j name its correct target's distinguishing token first?"""
    def words(field):
        return re.findall("[a-z]+", row[field].lower())

    a, b = words("Target"+j), words("Target"+("2" if j == "1" else "1"))
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or len(diff) != 1:
        raise ValueError(f"{row['pair_id']}: expected one label swap")
    x, y = diff[0]
    context = words("Context"+j)
    if context.count(x) != 1 or context.count(y) != 1:
        raise ValueError(f"{row['pair_id']}: expected each label once")
    return context.index(x) < context.index(y)


def grids(rows):
    groups = defaultdict(list)
    for r in rows:
        if any(k in r for k in GRID_FIELDS):
            if not all(r.get(k) for k in GRID_FIELDS):
                raise ValueError(f"{r['pair_id']}: incomplete grid metadata")
            groups[r["grid"]].append(r)
    for name, group in groups.items():
        height = name.startswith("GS20_")
        factors = (("impact_speed", "arrival_time"), ("higher_first", "lower_first")) if height else (
            ("aligned", "conflicting"), ("correct_first", "correct_second"))
        cells = {(r["row_factor"], r["column_factor"]): r for r in group}
        if len(group) != 4 or set(cells) != set(product(*factors)):
            raise ValueError(f"{name}: expected all four cells exactly once")
        if len({(r["family"], r["subscenario_id"]) for r in group}) != 1:
            raise ValueError(f"{name}: mixed sub-scenarios")
        for (a, b), r in cells.items():
            if height:
                if r.get("height_wording") not in HEIGHTS or name != "GS20_"+r["height_wording"]:
                    raise ValueError(f"{name}: inconsistent height wording")
                other = cells["arrival_time" if a == "impact_speed" else "impact_speed", b]
                if any(r["Context"+j] != other["Context"+j] for j in "12"):
                    raise ValueError(f"{name}: both outcomes must use the same scene")
                expected = (a == "impact_speed") == (b == "higher_first")
            else:
                if a != r.get("cue_alignment"):
                    raise ValueError(f"{name}: incorrect cue alignment")
                expected = b == "correct_first"
            reference = cells[a if height else "aligned", factors[1][0]]
            if any(r["Target"+j] != reference["Target"+j] for j in "12"):
                raise ValueError(f"{name}: inconsistent targets")
            if any(first_label(r, j) != expected for j in "12"):
                raise ValueError(f"{r['pair_id']}: incorrect mention order")
        if height:
            for a in factors[0]:
                left, right = (cells[a, b] for b in factors[1])
                for j in "12":
                    key = "Context"+j
                    if sorted(re.findall("[a-z]+", left[key].lower())) != sorted(re.findall("[a-z]+", right[key].lower())):
                        raise ValueError(f"{name}: mention order changed context words")
    return dict(groups)


def grid_results(rows, decisions):
    results = {}
    for name, group in grids(rows).items():
        cells = [dict(pair_id=r["pair_id"], row=r["row_factor"], column=r["column_factor"],
                      decisions=decisions[r["pair_id"]]) for r in group]
        values = [v for c in cells for v in c["decisions"]]
        results[name] = dict(cells=cells, correct=values.count(1), wrong=values.count(-1),
                             undecided=values.count(0), all_passed=values.count(1) == 8)
    return results
