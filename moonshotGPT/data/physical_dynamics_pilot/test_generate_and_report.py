"""Tests for the compiled physical_dynamics_pilot release and hierarchical scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.physical_dynamics_pilot import controls, generate, report, review_labels


def test_compiled_releases_match_drafts_and_manifests():
    all_rows, _, all_hashes = generate.build()
    assert len(all_rows) == 1096
    assert sum(not r.get("control") for r in all_rows) == 666

    gen_sha = hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest()

    for category in report.DATASETS:
        out_dir = report.release_dir(category)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        rows, weights, pair_bytes = report.load_base_dataset(category)

        assert manifest["pairs"] == len(rows)
        assert manifest["pairs_sha256"] == hashlib.sha256(pair_bytes).hexdigest()
        assert manifest["generator_sha256"] == gen_sha
        assert manifest["review_labels_sha256"] == hashlib.sha256(review_labels.LABELS.read_bytes()).hexdigest()
        assert (out_dir / "review.md").is_file()

        expected_rows, _, expected_hashes = generate.build(None if category == "all" else category)
        assert rows == expected_rows
        assert manifest["source_drafts_sha256"] == expected_hashes
        assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_equal_family_skill_and_subscenario_weights():
    all_rows, all_weights, _ = report.load_dataset("all")
    for fam in generate.FAMILIES:
        fam_share = math.fsum(all_weights[r["pair_id"]] for r in all_rows if r["family"] == fam)
        assert math.isclose(fam_share, 1.0 / len(generate.FAMILIES), rel_tol=1e-9), fam
        rows, weights, _ = report.load_dataset(fam)
        skills = sorted({r["skill_id"] for r in rows})
        assert len(skills) == 5
        for sk in skills:
            sk_rows = [r for r in rows if r["skill_id"] == sk]
            sk_share = math.fsum(weights[r["pair_id"]] for r in sk_rows)
            assert math.isclose(sk_share, 1.0 / len(skills), rel_tol=1e-9), (fam, sk)
            subs = sorted({r["subscenario_id"] for r in sk_rows})
            assert len(subs) == (5 if sk == "rolling_geometry_and_wheel_motion" else 4)
            for sub in subs:
                sub_share = math.fsum(weights[r["pair_id"]] for r in sk_rows if r["subscenario_id"] == sub)
                assert math.isclose(sub_share, sk_share / len(subs), rel_tol=1e-9), (fam, sk, sub)


def test_symmetric_controls_and_parent_links():
    for fam in generate.FAMILIES:
        rows, _, _ = report.load_base_dataset(fam)
        index = {r["pair_id"]: r for r in rows}
        controls = [r for r in rows if r.get("control")]
        base = [r for r in controls if not r.get("supplement")]
        assert len(base) == 65, fam
        assert all(r.get("grid") and r["skill_id"].endswith("_dissociation")
                   for r in controls if r.get("supplement") and r["supplement"] != "rolling")
        for sk in sorted({r["skill_id"] for r in rows}):
            sk_ctrls = [r for r in base if r["skill_id"] == sk]
            assert len(sk_ctrls) == 13, (fam, sk)
        for r in controls:
            assert r["parent_pair_id"] in index
            parent = index[r["parent_pair_id"]]
            assert parent["family"] == r["family"]
            assert parent["scenario_group_id"] == r["scenario_group_id"]
            assert parent["contrast_design_id"] == r["contrast_design_id"]


def test_rolling_cues_and_legacy_release():
    old, _, _ = report.load_dataset(pairs_path=generate.ROOT / "archive/v0_2/pairs.jsonl")
    v03, _, _ = report.load_dataset(pairs_path=generate.ROOT / "archive/v0_3/pairs.jsonl")
    assert [r for r in v03 if r["subscenario_id"] != "rolling_vs_sliding"] == [
        dict(r, version="physical_dynamics_v0_3") for r in old
    ]
    rows, weights, _ = report.load_dataset()
    new = {r["pair_id"]: r for r in rows if r["subscenario_id"] == "rolling_vs_sliding"}
    assert set(new) == {"RP21" + letter for letter in "abcdefghijklm"}
    assert {r["pair_id"]: r["parent_pair_id"] for r in rows if r.get("supplement") == "rolling"} == {
        "RP21i": "RP21g", "RP21k": "RP21b", "RP21l": "RP21e", "RP21m": "RP21g",
    }
    for scene in {r["scenario_group_id"] for r in new.values()}:
        share = sum(weights[i] for i, r in new.items() if r["scenario_group_id"] == scene)
        assert math.isclose(share, 1 / 6 / 5 / 5 / 4)
    assert new["RP21g"]["Target1"] == new["RP21h"]["Target2"]
    assert new["RP21g"]["Target2"] == new["RP21h"]["Target1"]
    assert new["RP21g"]["Context1"] == new["RP21i"]["Context1"]
    assert "full turn" in new["RP21i"]["Context2"]


def test_drag_wording_preserves_keys_and_balances_both_labels():
    from data.physical_relations_pilot.benchmark_audit import heuristic_solvability as cues

    old, old_weights, _ = report.load_base_dataset(pairs_path=generate.ROOT / "archive/v0_3/pairs.jsonl")
    rows, weights, _ = report.load_base_dataset()
    assert weights == old_weights
    changes = set()
    last_clause = {"FD17": [], "FD20": []}
    for before, row in zip(old, rows, strict=True):
        if row.get("grid") not in {"FD17", "FD20"}:
            assert row == dict(before, version=generate.VERSION)
            continue
        changes.add(row["pair_id"])
        for key in before.keys() - {"version", "Context1", "Context2", "context1_words", "context2_words", "review_note"}:
            assert row[key] == before[key]
        contexts = (row["Context1"], row["Context2"])
        targets = (row["Target1"], row["Target2"])
        for j, context in enumerate(contexts):
            assert context != before[f"Context{j+1}"]
            correct, other = targets[j].split()[1], targets[1-j].split()[1]
            if row["grid"] == "FD17":
                assert f"{correct} block is bare" in context
                assert f"{other} block is under an open canopy" in context
            else:
                assert f"{correct} board travels broadside" in context
                assert f"{other} board travels edgewise" in context
        matrices = cues.scores(contexts, targets, {c: [] for c in contexts})
        assert len(set(matrices["bigram_overlap"])) == 1
        last_clause[row["grid"]].append(matrices["final_clause"])
    assert changes == {"FD17a", "FD17b", "FD17g", "FD17h", "FD20a", "FD20b", "FD20j", "FD20k"}
    for matrices in last_clause.values():
        for axis in cues.AXES:
            decisions = [d for matrix in matrices for d in cues.decisions(matrix, axis)]
            assert decisions.count(1) == decisions.count(-1)


def test_cue_alignment_mention_order_grid():
    for fam, grid_ids in (
        ("gravity_and_slopes", ("GS17a", "GS17b", "GS17e", "GS17f")),
        ("buoyancy_and_density", ("BD17a", "BD17b", "BD17e", "BD17f")),
        ("fluid_drag_and_lift", ("FD17a", "FD17b", "FD17g", "FD17h")),
        ("elasticity_and_restoring_motion", ("ER17a", "ER17b", "ER17g", "ER17h")),
        ("rotation_rolling_and_pivots", ("RP17a", "RP17b", "RP17g", "RP17h")),
        ("kinematics_and_inertial_frames", ("KI17a", "KI17b", "KI17g", "KI17h")),
    ):
        rows, weights, _ = report.load_dataset(fam)
        index = {r["pair_id"]: r for r in rows}
        assert len({(index[pid]["Target1"], index[pid]["Target2"]) for pid in grid_ids}) == 1
        assert len({weights[pid] for pid in grid_ids}) == 1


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
    assert math.isclose(summary["accuracy"], 1.0, rel_tol=1e-9)
    assert math.isclose(summary["both_directions_correct_accuracy"], 1.0, rel_tol=1e-9)
    assert summary["control_checks"]["failures"] == []
    grids = summary["control_checks"]["grids"]
    assert len(grids) == 22 and all(g["all_passed"] for g in grids.values())
    assert set(summary["diagnostic_slices"]["height_wording"]) == set(controls.HEIGHTS)
    assert "review_grade" in summary["diagnostic_slices"]
    assert "tier" in summary["diagnostic_slices"]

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


def test_grids_balance_both_directions_and_require_all_eight():
    rows, _, _ = report.load_dataset()
    groups = controls.grids(rows)
    assert set(groups) == {"GS17", "GS18", "GS19", "BD17", "BD18", "FD17", "FD20",
                           "ER17", "ER18", "ER19", "ER20", "RP17", "RP18", "RP19", "RP20",
                           "KI17", "KI18", "KI19", "KI20",
                           *("GS20_"+s for s in controls.HEIGHTS)}
    assert all(r.get("grid") for r in rows if r.get("matched") and not r.get("control"))
    for name, group in groups.items():
        # Choosing whichever color comes first should solve exactly half of every grid.
        decisions = {r["pair_id"]: tuple(1 if controls.first_label(r, j) else -1 for j in "12")
                     for r in group}
        assert controls.grid_results(group, decisions)[name]["correct"] == 4
        decisions = {r["pair_id"]: (1, 1) for r in group}
        decisions[group[0]["pair_id"]] = (1, 0)
        result = controls.grid_results(group, decisions)[name]
        assert not result["all_passed"] and result["undecided"] == 1 and result["correct"] == 7
        with pytest.raises(ValueError, match="four cells"):
            controls.grids(group[:-1])
        # Both orders must use the same words for each question.
        for factor in {r["row_factor"] for r in group}:
            a, b = [r for r in group if r["row_factor"] == factor]
            for j in "12":
                assert generate._word_bag(a["Context"+j]) == generate._word_bag(b["Context"+j])


def test_pebbles_physical_keys():
    rows, weights, _ = report.load_dataset("gravity_and_slopes")
    pebbles = [r for r in rows if r.get("height_wording")]
    assert len(pebbles) == 12
    assert len({weights[r["pair_id"]] for r in pebbles}) == 1
    for r in pebbles:
        for j in "12":
            c, t = r["Context"+j], r["Target"+j]
            if r["height_wording"] == "implicit":
                high = "navy" if "navy from a balcony" in c else "maroon"
                assert high+" from a balcony" in c
            elif r["height_wording"] == "explicit_absolute":
                high = "navy" if "navy from a high shelf" in c else "maroon"
                assert high+" from a high shelf" in c and "low shelf" in c
            else:
                high = "navy" if "navy pebble starts higher" in c else "maroon"
                assert high+" pebble starts higher" in c
            low = "maroon" if high == "navy" else "navy"
            if r["row_factor"] == "arrival_time":
                assert t == f"The {low} pebble reaches the ground first."
            else:
                assert t == f"The {high} pebble hits moving faster."


def test_review_queue_tracks_text_and_preserves_human_decisions():
    rows, _, _ = report.load_base_dataset()
    labels = review_labels.read_labels()
    assert set(labels) == {r["pair_id"] for r in rows}
    queue = review_labels.render_queue(rows, labels)
    assert queue == (generate.OUT / "review_queue.md").read_text(encoding="utf-8")
    for row in rows:
        entry = labels[row["pair_id"]]
        assert entry["sha256"] == review_labels.fingerprint(row)
        if review_labels.needs_review(entry):
            assert entry["second_grade"] and entry["second_note"]
            assert (f"### {row['pair_id']} " in queue) == (not entry["human_grade"])
    row = dict(rows[0])
    entry = labels[row["pair_id"]]
    entry.update(agent_grade="C", second_grade="B", human_grade="")
    review_labels.annotate(row, labels)
    assert row["review_status"] == "flagged_for_human_review"
    entry["human_grade"] = "A"
    review_labels.annotate(row, labels)
    assert row["review_status"] == "human_reviewed" and row["review_grade"] == "A"
    row["Context1"] += " A new detail."
    review_labels.annotate(row, labels)
    assert row["review_status"] == "needs_new_review" and row["inference_status"] == "unreviewed"
