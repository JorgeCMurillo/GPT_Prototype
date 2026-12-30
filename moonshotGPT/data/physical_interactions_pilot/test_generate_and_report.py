"""Tests for the compiled physical_interactions_pilot release and hierarchical scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.physical_interactions_pilot import generate, report

CUE_GRIDS = set("AF14 CR15 CR16 CR17 CR23 FR14 FR15 FR16 TH15 TH16 TH17 AR13 AR14 AR15".split())


def test_compiled_releases_match_drafts_and_manifests():
    all_rows, _, all_hashes = generate.build()
    assert len(all_rows) == 719

    gen_sha = hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest()

    for category in report.DATASETS:
        out_dir = report.release_dir(category)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        rows, weights, pair_bytes = report.load_base_dataset(category)

        assert manifest["pairs"] == len(rows)
        assert manifest["pairs_sha256"] == hashlib.sha256(pair_bytes).hexdigest()
        assert manifest["generator_sha256"] == gen_sha
        assert manifest["review_labels_sha256"] == hashlib.sha256(generate.LABELS.read_bytes()).hexdigest()
        assert (out_dir / "review.md").is_file()

        expected_rows, _, expected_hashes = generate.build(None if category == "all" else category)
        assert rows == expected_rows
        assert manifest["source_drafts_sha256"] == expected_hashes
        assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_equal_family_and_skill_weights():
    rows, weights, _ = report.load_dataset("all")
    by_family = {}
    for row in rows:
        by_family[row["family"]] = by_family.get(row["family"], 0.0) + weights[row["pair_id"]]

    assert set(by_family) == set(generate.FAMILIES)
    for fam, share in by_family.items():
        assert math.isclose(share, 1.0 / len(generate.FAMILIES), rel_tol=1e-9), fam

    for fam in generate.FAMILIES:
        fam_rows, fam_weights, _ = report.load_dataset(fam)
        skills = sorted({r["skill_id"] for r in fam_rows})
        for sk in skills:
            sk_share = math.fsum(fam_weights[r["pair_id"]] for r in fam_rows if r["skill_id"] == sk)
            assert math.isclose(sk_share, 1.0 / len(skills), rel_tol=1e-9), (fam, sk)


def test_parent_and_matched_links_valid():
    rows, _, _ = report.load_dataset("all")
    index = {r["pair_id"]: r for r in rows}
    controls = [r for r in rows if r.get("control")]
    assert len(controls) == 349 + 42
    assert sum(r["control"] == "order_reversal" for r in controls) == 42
    for r in controls:
        assert r["parent_pair_id"] in index
        parent = index[r["parent_pair_id"]]
        assert parent["family"] == r["family"]
        assert parent["scenario_group_id"] == r["scenario_group_id"]


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_hierarchical_scoring_perfect_and_inverted(method):
    rows, weights, _ = report.load_dataset("all")
    perfect = [
        {
            "pair_id": r["pair_id"],
            "score_reduction": "mean",
            "S11_logp_T1_given_C1": -1.0,
            "S12_logp_T2_given_C1": -3.0,
            "S21_logp_T1_given_C2": -3.0,
            "S22_logp_T2_given_C2": -1.0,
        }
        for r in rows
    ]
    summary, items = report.score(perfect, rows, weights, scoring_method=method)
    assert len(items) == len(rows)
    assert summary["family_count"] == 5
    assert math.isclose(summary["accuracy"], 1.0, rel_tol=1e-9)
    assert math.isclose(summary["both_directions_correct_accuracy"], 1.0, rel_tol=1e-9)
    grids = summary["control_checks"]["grids"]
    assert len(grids) == 20 and all(g["all_passed"] and g["correct"] == 8 for g in grids.values())
    slices = summary["diagnostic_slices"]
    for field in ("review_grade", "review_status", "inference_status"):
        assert sum(m["paired_rows"] for m in slices[field].values()) == len(rows)

    inverted = [
        {
            "pair_id": r["pair_id"],
            "score_reduction": "mean",
            "S11_logp_T1_given_C1": -3.0,
            "S12_logp_T2_given_C1": -1.0,
            "S21_logp_T1_given_C2": -1.0,
            "S22_logp_T2_given_C2": -3.0,
        }
        for r in rows
    ]
    summary_inv, _ = report.score(inverted, rows, weights, scoring_method=method)
    assert math.isclose(summary_inv["accuracy"], 0.0, abs_tol=1e-9)
    assert math.isclose(summary_inv["both_directions_correct_accuracy"], 0.0, abs_tol=1e-9)
    assert all(g["wrong"] == 8 for g in summary_inv["control_checks"]["grids"].values())


def test_control_grids_and_invalid_edits():
    from data.physical_interactions_pilot.controls import grids
    rows, weights, _ = report.load_base_dataset()
    groups = grids(rows)
    assert len(groups) == 20
    for group in groups.values():
        for scene in {r["scenario_group_id"] for r in group}:
            assert len({weights[r["pair_id"]] for r in group if r["scenario_group_id"] == scene}) == 1
        with pytest.raises(ValueError, match="2x2"):
            grids(group[:-1])
        with pytest.raises(ValueError, match="2x2"):
            grids(group[:-1] + [group[0]])
    broken = [dict(r) for r in rows]
    row = next(r for r in broken if r["pair_id"]=="TH02q")
    row["parent_pair_id"] = "TH02a"
    with pytest.raises(ValueError, match="parent differs"):
        generate.validate(broken)


def test_answer_keys_follow_physical_changes():
    """Read the named participants from the text independently of the authored keys."""
    import re
    from collections import Counter
    from data.physical_interactions_pilot.controls import grids
    from diagnostics.physical_heuristic_audit.rules import base
    rows = report.load_dataset()[0]
    index = {r["pair_id"]:r for r in rows}
    groups = grids(rows)
    assert set(groups) == CUE_GRIDS | {"belt_direction_by_subject", "threshold_surface_by_comparison",
                           "chair_landmark_by_reference", "spoon_context_by_outcome",
                           "skater_initiator_by_comparison", "cart_event_by_speed"}
    for grid, group in groups.items():
        for r in group:
            a,b = r["row_factor"].lower(),r["column_factor"]
            for j in "12":
                c = r["Context"+j].lower()
                t = r[r["correct_target_for_context"+j]].lower()
                if grid in CUE_GRIDS:
                    # Extract the participant with the relevant physical property in either order.
                    aligned = a == "aligned"
                    patterns = {
                        "AF14": r"light (\w+) one", "CR15": r"light (\w+) block",
                        "CR16": r"light (\w+)", "CR17": r"(\w+) shoves" if "behind" in c else r"(\w+) tugs",
                        "CR23": r"(\w+) ball faces (?:clear air|dense fog)",
                        "FR14": r"(\w+) on slick ice", "FR15": r"heavy (\w+)",
                        "FR16": r"(\w+) on smooth ice" if "skidding" in c else r"(\w+) on rough asphalt",
                        "TH15": r"(\w+) sits under" if "cold air" in c else r"(\w+) sits exposed",
                        "TH16": r"(\w+) sits in icy" if aligned else r"(\w+) spoon is scalding",
                        "TH17": r"(\w+) pours a bucket",
                        "AR13": r"(\w+) bar's north" if aligned else r"(\w+) bar is steel",
                        "AR14": r"flips (?:one|both) (\w+) magnet" if aligned else r"flips both (\w+) magnets",
                        "AR15": r"(\w+) is rubbed" if "neutral wall" in c else r"(\w+) is neutral",
                    }
                    assert re.search(patterns[grid], c)[1] in t.split("'")[0].split()
                    if grid == "CR16":
                        assert ("is pushed" in c) == (b == "passive")
                elif grid == "belt_direction_by_subject":
                    assert f"move {a}. the {b} moves" in c
                    belt_faster = "belt moves faster" in c or "box moves slower" in c
                    assert ("forward" in t) == (("move forward" in c) == belt_faster)
                elif grid == "threshold_surface_by_comparison":
                    assert f"box on {a}." in c and c.endswith(f"grips {b}.")
                    end,subject,grip = re.search(r"push on (\w+)\. (\w+) grips (\w+)", c).groups()
                    assert a != end
                    assert ("stays put" in t) == ((end == subject) == (grip == "better"))
                elif grid == "chair_landmark_by_reference":
                    assert f"between a {a}" in c and t.endswith(f"the {b}.")
                    assert ("away from" in t) == (("pushes" in c) == ("railing" in t))
                elif grid == "spoon_context_by_outcome":
                    assert (c.index("spoon") < c.index("cream")) == (a=="spoon")
                    assert Counter(base.words(c)) == Counter(base.words(index["TH02a"]["Context"+j]))
                    assert t.startswith("the "+b)
                    assert ("hot porcelain" in c) == ("spoon cools" in t and "cream warms" in t)
                    assert ("hot cream" in c) == ("spoon warms" in t and "cream cools" in t)
                elif grid == "skater_initiator_by_comparison":
                    assert f"{a} pushes" in c and "stand still" in c
                    first,word,second = re.search(r"(leo|nora) weighs (more|less) than (leo|nora)", c).groups()
                    assert b == word and t.startswith(first if word=="less" else second)
                elif grid == "cart_event_by_speed":
                    assert "equal-weight resting carts" in c and "equal speeds" in c
                    assert (c.index("bounces") < c.index("sticks")) == (a=="bounce")
                    assert t.endswith("faster." if b=="faster" else "more slowly.")
                    color = re.search(r"back off (red|blue)", c)[1]
                    assert (color in t) == (b=="faster")
    for j in "12":
        assert index["CR18a"]["Context"+j] == index["CR18c"]["Context"+j]
        assert all("start at rest" in index["CR16"+suffix]["Context"+j] for suffix in "cdefg")
        for pid in ("FR04a","FR04f"):
            assert "gentle push" not in index[pid]["Context"+j]
            assert index[pid]["Target"+j] == index["FR04a"]["Target"+j]


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_one_failed_variant_breaks_grid_without_changing_grading(method):
    rows, weights, _ = report.load_dataset("thermal_interactions")
    records = []
    for row in rows:
        pid = row["pair_id"]
        scores = (-3.,-1.,-1.,-3.) if pid=="TH02q" else (-1.,-3.,-3.,-1.)
        records.append(dict(pair_id=pid, **dict(zip(report.SCORE_FIELDS, scores))))
    summary,_ = report.score(records, rows, weights, scoring_method=method)
    assert summary["accuracy"] == pytest.approx(1-weights["TH02q"])
    checks = summary["control_checks"]
    grid = checks["grids"]["spoon_context_by_outcome"]
    assert not grid["all_passed"] and grid["correct"]==6 and grid["wrong"]==2
    assert checks["matched_links"]["target_clause_order"]["control_wrong"]==1
    assert [(f["parent"], f["pair_id"], f["status"]) for f in checks["failures"]] == [
        ("TH02p","TH02q","control_wrong")]


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_cue_control_tie_fails_strict_check(method):
    rows, weights, _ = report.load_dataset("friction")
    records = []
    for row in rows:
        pid = row["pair_id"]
        # Equal S11/S12 and S11/S21 give one tie on either scoring axis.
        scores = (-3., -3., -3., -1.) if pid == "FR16j" else (-1., -3., -3., -1.)
        records.append(dict(pair_id=pid, **dict(zip(report.SCORE_FIELDS, scores))))
    summary, _ = report.score(records, rows, weights, scoring_method=method)
    checks = summary["control_checks"]
    grid = checks["grids"]["FR16"]
    assert not grid["all_passed"] and grid["correct"] == 7 and grid["undecided"] == 1
    assert checks["matched_links"]["mention_order"]["control_undecided"] == 1
    assert all(g["all_passed"] for name, g in checks["grids"].items() if name != "FR16")


def test_cue_controls_preserve_weights_and_reject_mislabeled_order():
    from collections import defaultdict
    from data.physical_interactions_pilot.controls import grids
    rows, _, _ = report.load_base_dataset()
    added = set("CR17i CR17j FR15i FR15j FR16i FR16j TH16i TH16j TH17h TH17i AR14i AR14j AR15h AR15i".split())

    def scene_weights(items):
        weights = report.hierarchical_weights(items)
        totals = defaultdict(float)
        for row in items:
            totals[tuple(row[k] for k in generate.HIERARCHY_LEVELS[:-2])] += weights[row["pair_id"]]
        return dict(totals)

    previous = [r for r in rows if r["pair_id"] not in added]
    assert len(previous) == 705
    assert scene_weights(previous) == pytest.approx(scene_weights(rows))
    group = grids(rows)["FR16"]
    core = next(r for r in group if r["pair_id"] == "FR16b")
    variant = next(r for r in group if r["pair_id"] == "FR16j")
    variant["Context2"] = core["Context2"]
    with pytest.raises(ValueError, match="mention-order"):
        grids(group)


def test_review_coverage_queue_and_changed_text():
    from data.physical_dynamics_pilot import review_labels
    labels = generate.read_labels()
    rows, _, _ = report.load_base_dataset()
    assert {r["pair_id"] for r in rows} == set(labels)
    assert all(r["review_grade"] and review_labels.fingerprint(r) == labels[r["pair_id"]]["sha256"]
               for r in rows)
    assert sum(r["inference_direction"] == "reverse_diagnostic" for r in rows) == 142
    queue = (generate.OUT / "review_queue.md").read_text()
    assert queue.startswith(review_labels.render_queue(rows, labels, title="Physical interactions"))
    for pid, entry in labels.items():
        if review_labels.needs_review(entry):
            assert entry["second_grade"] and entry["second_note"]
            assert (f"### {pid} " in queue) == (not entry["human_grade"])
    row = dict(rows[0])
    pid = row["pair_id"]
    labels[pid].update(agent_grade="C", second_grade="B", human_grade="")
    review_labels.annotate(row, labels)
    assert row["review_grade"] == "B" and row["review_status"] == "flagged_for_human_review"
    labels[pid]["human_grade"] = "A"
    review_labels.annotate(row, labels)
    assert row["review_grade"] == "A" and row["review_status"] == "human_reviewed"
    row["Target2"] += " later"
    review_labels.annotate(row, labels)
    assert row["review_grade"] == "" and row["review_status"] == "needs_new_review"


def test_revised_polarity_and_matched_wording():
    rows, _, _ = report.load_dataset()
    index = {r["pair_id"]: r for r in rows}
    box = index["CR10h"]
    assert box["target_form"] == box["polarity_id"] == "mixed"
    assert box["TargetDiff"] == "negation"
    assert box["Target1"] == index["CR10b"]["Target1"]
    assert box["Target2"] == box["Target1"].replace("slides", "does not slide")
    for pid in ("CR10h", "TH13h", "FR12h", "FR12f", "FR11g", "FR11h", "FR04g"):
        child = index[pid]
        parent = index[child["parent_pair_id"]]
        assert all(child[k] == parent[k] for k in ("Context1", "Context2"))
    for pid in ("FR11e", "FR11f", "FR12e", "FR12g", "CR03e"):
        child = index[pid]
        parent = index[child["parent_pair_id"]]
        assert all(child[k] == parent[k] for k in ("Target1", "Target2"))
