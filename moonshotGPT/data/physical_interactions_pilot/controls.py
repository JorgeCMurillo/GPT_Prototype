"""Checks shared by the compiled release, the optional audit and model scoring."""
from collections import Counter, defaultdict
from itertools import product
import re

GRID_FIELDS = ("grid", "row_factor", "column_factor")


def _words(text):
    return re.findall("[a-z]+", text.lower())


def _check_cue_grid(name, group, columns):
    """Check the two linked core scenes and their respective order or voice controls."""
    voice = columns == {"active", "passive"}
    if not voice and columns != {"correct_first", "correct_second"}:
        raise ValueError(f"{name}: invalid cue grid columns")
    cores = {r["row_factor"]: r for r in group if not r.get("control")}
    if len(cores) != 2 or sum(bool(r.get("control")) for r in group) != 2:
        raise ValueError(f"{name}: expected two core pairs and two controls")
    targets = {(r["Target1"], r["Target2"]) for r in group}
    if len(targets) != 1:
        raise ValueError(f"{name}: cue grid targets must stay fixed")
    t1, t2 = map(_words, targets.pop())
    labels = [list(set(a) - set(b)) for a, b in ((t1,t2), (t2,t1))]
    if any(len(label) != 1 for label in labels):
        raise ValueError(f"{name}: expected one distinct label per target")
    orders = defaultdict(set)
    for r in group:
        pid, axis, col = r["pair_id"], r["row_factor"], r["column_factor"]
        core = cores[axis]
        other = next(p for k, p in cores.items() if k != axis)
        if r.get("cue_alignment") != axis or core.get("matched") != other["pair_id"]:
            raise ValueError(f"{pid}: cue alignment or reciprocal match differs")
        if r.get("control"):
            if ((r.get("parent_pair_id") or r.get("parent")) != core["pair_id"]
                    or r["scenario_group_id"] != core["scenario_group_id"]
                    or r["control"] != ("context_voice" if voice else "mention_order")):
                raise ValueError(f"{pid}: expected a same-scene control of {core['pair_id']}")
        for j in (1, 2):
            field = f"Context{j}"
            words = _words(r[field])
            if any(words.count(label[0]) != 1 for label in labels):
                raise ValueError(f"{pid}: expected one mention of each label")
            first = words.index(labels[j-1][0]) < words.index(labels[2-j][0])
            orders[axis, j].add(first)
            if voice:
                if (col == "passive") != bool(r.get("control")):
                    raise ValueError(f"{pid}: inconsistent voice column")
            elif (first != (col == "correct_first") or Counter(words) != Counter(_words(core[field]))):
                raise ValueError(f"{pid}: invalid mention-order reversal")
    if any(len(order) != 2 for order in orders.values()):
        raise ValueError(f"{name}: both mention orders required in each cue condition")


def grids(rows):
    """Validate single-scene comparisons and matched cue comparisons across scenes."""
    groups = defaultdict(list)
    for row in rows:
        if any(row.get(k) for k in GRID_FIELDS):
            if not all(row.get(k) for k in GRID_FIELDS):
                raise ValueError(f"{row['pair_id']}: incomplete grid tags")
            groups[row["grid"]].append(row)
    for name, group in groups.items():
        factors = [(r["row_factor"], r["column_factor"]) for r in group]
        a, b = map(set, zip(*factors))
        if len(a) != 2 or len(b) != 2 or Counter(factors) != Counter(product(a,b)):
            raise ValueError(f"{name}: expected one item per cell of a 2x2 grid")
        for key in ("family", "skill_id", "subscenario_id", "contrast_design_id"):
            if len({r[key] for r in group}) != 1:
                raise ValueError(f"{name}: grid members differ in {key}")
        if a == {"aligned", "conflicting"}:
            _check_cue_grid(name, group, b)
            continue
        if len({r["scenario_group_id"] for r in group}) != 1:
            raise ValueError(f"{name}: grid members differ in scenario_group_id")
        ids = {r["pair_id"] for r in group}
        parents = [r.get("parent_pair_id") or r.get("parent") for r in group if r.get("control")]
        if len(parents) != 3 or not set(parents) <= ids:
            raise ValueError(f"{name}: expected a core pair and three linked controls")
    return dict(groups)


def diagnostics(rows, decisions):
    """Decisions are signed margins per pair. Ties and missing predictions never pass."""
    links = defaultdict(Counter)
    failures = []
    for row in rows:
        parent = row.get("parent_pair_id") or row.get("parent")
        if not parent:
            continue
        counts = links[row["control"]]
        counts["links"] += 1
        before = decisions[parent]
        after = decisions[row["pair_id"]]
        if before == (1, 1):
            counts["parent_passed"] += 1
            if after == (1, 1):
                counts["both_passed"] += 1
            else:
                status = "control_wrong" if -1 in after else "control_undecided"
                counts[status] += 1
                failures.append(dict(parent=parent, pair_id=row["pair_id"], skill=row["skill_id"],
                                     control=row["control"], decisions=after, status=status))
    results = {}
    for name, group in grids(rows).items():
        cells = []
        for r in group:
            pair = decisions[r["pair_id"]]
            cells.append(dict(pair_id=r["pair_id"], row=r["row_factor"], column=r["column_factor"],
                              decisions=pair, passed=pair == (1, 1)))
        results[name] = dict(cells=cells, all_passed=all(x["passed"] for x in cells),
                             correct=sum(d == 1 for x in cells for d in x["decisions"]),
                             wrong=sum(d == -1 for x in cells for d in x["decisions"]),
                             undecided=sum(d in (0, None) for x in cells for d in x["decisions"]))
    return dict(grids=results, matched_links=dict(links), failures=failures)
