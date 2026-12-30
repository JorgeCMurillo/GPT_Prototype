"""Check parsing, direction symmetry, grouping and known successes and failures."""
import pytest
from diagnostics.physical_heuristic_audit import sources
from diagnostics.physical_heuristic_audit.thermal_order import reverse_clauses
from diagnostics.physical_heuristic_audit.rules import base, matrices
from diagnostics.physical_heuristic_audit.__main__ import components, match_stats, predict, summarize


@pytest.fixture(scope="module")
def data():
    return sources.load_all()[0]


def matrix(row, flip_c=False, flip_t=False):
    c = (row["Context1"], row["Context2"])
    t = (row["Target1"], row["Target2"])
    return matrices(c[::-1] if flip_c else c, t[::-1] if flip_t else t,
                    {s:[] for s in c+t}, "control" in row)


def test_draft_boundaries(data):
    for rows in data.values():
        assert sum(r["weight"] for r in rows) == pytest.approx(1)
        assert len({r["pair_id"] for r in rows}) == len(rows)
    pairs = {r["pair_id"]:r for r in data["collisions_and_reciprocity"]}
    assert pairs["CR16i"]["parent"] == "CR16h"
    assert pairs["CR16h"]["weight"] == pairs["CR16i"]["weight"]
    with pytest.raises(ValueError):
        sources.draft(b"# Test (1 pairs)\n## Skill 1: `test`\n", "test")


def test_all_rules_are_permutation_equivariant(data):
    for rows in data.values():
        for r in rows:
            raw = matrix(r)
            for c,t,order in ((True,False,(2,3,0,1)),(False,True,(1,0,3,2))):
                other = matrix(r,c,t)
                for rule,values in raw.items():
                    assert other[rule] == [values[i] for i in order], (r["pair_id"],rule)


def test_physical_shortcuts(data):
    pairs = {r["pair_id"]:r for rows in data.values() for r in rows}
    for axis in base.AXES:
        for rule,pid,expected in [
                ("first_mention","FR01e",1), ("first_mention","FR01f",-1),
                ("light_fast","CR16d",1), ("small_fast","AF14b",-1),
                ("entity_order","F01f",1), ("entity_order","F01h",-1),
                ("temperature_order","TH02a",1)]:
            assert base.decisions(matrix(pairs[pid])[rule], axis) == (expected,expected)
        # Keep the physics fixed and reverse both outcomes.
        original = pairs["TH02a"]
        reordered = dict(original, **{k:reverse_clauses(original[k]) for k in ("Target1","Target2")})
        assert base.decisions(matrix(reordered)["temperature_order"], axis) == (-1,-1)


def test_no_matched_or_context_leakage(data):
    rows = data["friction"]
    groups = components(rows)
    lookup = {r["pair_id"]:g for r,g in zip(rows,groups)}
    assert lookup["FR14a"] == lookup["FR14f"]
    raw = [matrix(r) for r in rows]
    preds,folds,models = predict(rows,raw,"context_sensitivity",groups,42)
    assert len(models["full"]) == len(models["generic"]) == 5
    seen = {}
    for r,g,f in zip(rows,groups,folds):
        for key in (g,r["Context1"],r["Context2"],r["scenario_group_id"]):
            assert seen.setdefault(key,f) == f
    order = [m for m in match_stats(rows,preds) if m["rule"]=="first_mention"
             and m["control"] in ("mention_order","clause_order")]
    assert sum(m["links"] for m in order) == 14
    assert sum(m["all_correct"] for m in order) == 0


def test_hierarchy_and_half_credit():
    rows = [dict(weight=w, scenario_group_id=s) for w,s in ((.25,"a"),(.25,"a"),(.5,"b"))]
    result = summarize(rows,[(1,1),(0,None),(-1,-1)])
    assert result["weighted_coverage"] == .75
    assert result["weighted_half"] == .375
    assert result["half_credit"] == .5


def test_target_clause_controls(data):
    from diagnostics.physical_heuristic_audit.thermal_order import check
    rows = data["thermal_interactions"]
    by_id = {r["pair_id"]:r for r in rows}
    controls = [r for r in rows if r["control"]=="target_clause_order"]
    originals = [r for r in rows if r["control"]!="target_clause_order"]
    links = {r["pair_id"]:r["parent"] for r in controls}
    assert {f"TH02{b}":f"TH02{a}" for a,b in zip("abcdfh","jklmno")}.items() <= links.items()
    groups = {r["pair_id"]:g for r,g in zip(rows,components(rows))}
    old_weights = sources.benchmark.hierarchical_weights(originals)
    for r in controls:
        parent = by_id[r["parent"]]
        assert r["weight"] == parent["weight"]
        assert groups[r["pair_id"]] == groups[parent["pair_id"]]
        for k in ("Context1","Context2"):
            assert r[k] == parent[k]
        for k in ("Target1","Target2"):
            assert r[k] == reverse_clauses(parent[k])
            assert len(r[k].split()) <= 12
        scene = r["scenario_group_id"]
        before = sum(old_weights[s["pair_id"]] for s in originals if s["scenario_group_id"]==scene)
        after = sum(s["weight"] for s in rows if s["scenario_group_id"]==scene)
        assert before == pytest.approx(after)
    checks = list(check(rows))
    assert len(checks) == 2*len(controls)
    for item in checks:
        assert links[item["control_id"]] == item["pair_id"]
        if item["pair_id"] in {f"TH02{x}" for x in "abcdfh"}:
            for axis in base.AXES:
                assert item[axis] == ((1,1) if item["condition"]=="authored" else (-1,-1))


def test_solidity_and_passage_design(data):
    from collections import Counter
    rows = [r for r in data["collisions_and_reciprocity"] if r["skill_id"] == "solidity_and_passage"]
    assert len(rows) == 43
    assert sum(bool(r["control"]) for r in rows) == 23
    assert len({r["scenario_group_id"] for r in rows}) == 17
    assert len({tuple(r[k] for k in sources.TEXT) for r in rows}) == len(rows)
    assert sum(r["weight"] for r in rows) == pytest.approx(1/6)
    assert len({r["subscenario_id"] for r in rows}) == 5
    for sub in {r["subscenario_id"] for r in rows}:
        assert sum(r["weight"] for r in rows if r["subscenario_id"] == sub) == pytest.approx(1/30)
    index = {r["pair_id"]:r for r in rows}
    group = dict(zip(index, components(rows)))
    for r in rows:
        for prefix, cap in (("Context",20),("Target",12)):
            a,b = (r[prefix+i] for i in "12")
            assert max(len(a.split()), len(b.split())) <= cap
            assert abs(len(a.split()) - len(b.split())) <= 2
            assert not any(c.isdigit() for c in a+b)
        if "variable_swap" in r["contrast_design_id"]:
            assert Counter(base.words(r["Context1"])) == Counter(base.words(r["Context2"]))
        if r["control"]:
            src = index[r["parent"]]
            assert group[r["pair_id"]] == group[r["parent"]]
            assert src["weight"] == r["weight"]
            if r["control"].startswith("target_"):
                assert all(r[k] == src[k] for k in ("Context1","Context2"))
            elif r["control"] != "tense":
                assert all(r[k] == src[k] for k in ("Target1","Target2"))
    for pid in ("CR23a", "CR23b", "CR23e", "CR23f"):
        r = index[pid]
        for j in "12":
            target = r["Target"+j].split()[1]
            c = r["Context"+j].lower()
            medium = "clear air" if r["cue_alignment"]=="aligned" else "dense fog"
            assert f"{target} ball faces {medium}" in c
    for axis in base.AXES:
        for pid,correct in (("CR19c",1),("CR19e",-1),("CR19f",-1),("CR19g",1)):
            assert base.decisions(matrix(index[pid])["first_mention"],axis) == (correct,correct)


def test_people_animals_and_objects_in_passage(data):
    rows = data["collisions_and_reciprocity"]
    index = {r["pair_id"]: r for r in rows}
    for suffix, expected in zip("hijk", (1, -1, -1, 1)):
        row = index["CR19" + suffix]
        for j, (traveler, verb, blocked) in enumerate(
                [("girl", "walks", "dog"), ("dog", "trots", "girl")], 1):
            context = row[f"Context{j}"].lower()
            target = row[row[f"correct_target_for_context{j}"]].lower()
            assert f"{traveler} {verb} toward an open gate" in context
            assert f"{traveler} can go through" in target
            assert f"{blocked} is blocked" in target
        for axis in base.AXES:
            assert base.decisions(matrix(row)["first_mention"], axis) == (expected, expected)

    # Swap the two locations while keeping both the shadow and its source in the scene.
    for suffix, noun in zip("ijklmn", ["man", "dog", "box"] * 2):
        row = index["CR23" + suffix]
        for j in (1, 2):
            context = row[f"Context{j}"].lower()
            target = row[row[f"correct_target_for_context{j}"]].lower()
            clauses = context.split(". ")[1:]
            assert ("shadow" in clauses[0]) == bool(row["control"])
            shadow, solid = sorted(clauses, key=lambda c: "shadow" not in c)
            assert noun in solid
            assert ("directly ahead" in solid) == (j == 1)
            assert ("directly ahead" in shadow) == (j == 2)
            assert (f"bumps into the {noun}" if j == 1 else f"passes the {noun} without touching") in target


def test_cue_discovery_requires_distinct_training_groups():
    from diagnostics.physical_heuristic_audit.learned_cues import predict as cues
    # Arbitrary vocabulary excludes any reliance on the physics lists.
    def pair(noun):
        return dict(Context1=f"amber {noun}", Context2=f"violet {noun}",
                    Target1="goes north", Target2="goes south",
                    correct_target_for_context1="Target1", correct_target_for_context2="Target2")
    rows = [pair(noun) for noun in ("pot","vase","bowl")]
    values, _ = cues(rows, ["A","A","B"], [0,0,1])
    assert values[2] == [0,0,0,0]
    with pytest.raises(ValueError, match="split across folds"):
        cues(rows, ["A","A","B"], [0,1,1])
    def held_out(test):
        return cues(rows[:2]+[test], ["A","B","C"], [0,1,2])[0][2]
    row = rows[-1]
    values = held_out(row)
    assert all(base.decisions(values,axis) == (1,1) for axis in base.AXES)
    reversed_key = dict(row,correct_target_for_context1="Target2",correct_target_for_context2="Target1")
    assert held_out(reversed_key) == values
    assert held_out(dict(reversed_key,Target1=row["Target2"],Target2=row["Target1"])) == [
        values[i] for i in (1,0,3,2)]
    # Contradictory repeated wordings inside group A erase its vote.
    contradictory = dict(rows[0],Target1=row["Target2"],Target2=row["Target1"])
    scores,_ = cues([rows[0],rows[0],contradictory,*rows[1:]], ["A","A","A","B","C"], [0,0,0,1,2])
    assert scores[-1] == [0,0,0,0]


def test_release_and_audit_agree_on_all_control_cells(data):
    from data.physical_interactions_pilot import report
    from data.physical_interactions_pilot.controls import GRID_FIELDS, grids
    release, weights, _ = report.load_base_dataset()
    index = {r["pair_id"]:r for r in release}
    for family in report.FAMILIES:
        rows = data[family]
        components_by_id = dict(zip((r["pair_id"] for r in rows), components(rows)))
        for r in rows:
            compiled = index[r["pair_id"]]
            for key in (*sources.TEXT,*GRID_FIELDS):
                assert r.get(key)==compiled.get(key)
            assert r["weight"]/len(report.FAMILIES) == pytest.approx(weights[r["pair_id"]])
            if r["control"]:
                assert r["parent"] == compiled["parent_pair_id"]
                assert components_by_id[r["pair_id"]] == components_by_id[r["parent"]]
        for group in grids(rows).values():
            assert len({components_by_id[r["pair_id"]] for r in group}) == 1
