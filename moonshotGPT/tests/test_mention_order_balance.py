"""Checks for the active evaluation, separate from frozen generator fixtures."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
import re

import pytest

from evaluation.mention_order import DOMAINS, RELEASE, first_mention, scene, verify
from data.physical_relations_pilot import report as shared

EXPECTED = {
    "agent_properties": (128, 355, 148),
    "social_relations": (425, 1126, 430),
    "physical_interactions": (42, 295, 116),
    "physical_relations": (31, 186, 73),
    "physical_dynamics": (127, 550, 260),
    "material_properties": (7, 194, 96),
    "material_dynamics": (2, 190, 98),
}


def scene_mass(rows, weights):
    mass = Counter()
    for r in rows:
        mass[scene(r)] += weights[r["pair_id"]]
    return dict(mass)


@pytest.mark.parametrize("domain", DOMAINS)
def test_active_evaluation(domain, tmp_path):
    report = import_module(f"data.{domain}_pilot.report")
    base, old_weights, _ = report.load_dataset("all", balanced=False)
    rows, weights, blob = report.load_dataset("all")
    assert shared.read_records(blob) == rows
    for old, new in zip(base, rows):
        expected = dict(old, order_release=RELEASE)
        if domain == "agent_properties" and old["pair_id"] in {
            "EA08j", "EA09b", "EA09g", "EA09j", "EA10b", "EA10d", "EA10j", "EA12e",
        }:
            # The new draft supplies all story wording. Keep the earlier
            # direct expressions for the eight rows containing this idiom.
            for k in ("Context1", "Context2", "Target1", "Target2"):
                if "breathed easier" in old[k]:
                    assert any(new[k] == old[k].replace("breathed easier", phrase)
                               for phrase in ("felt relieved", "felt reassured", "finally relaxed"))
                    expected[k] = new[k]
            expected["review_note"] = new["review_note"]
            expected["wording_revision"] = "relief_v4"
        assert new == expected
    assert len(rows) == len(weights) == len({r["pair_id"] for r in rows})
    assert scene_mass(rows, weights) == pytest.approx(scene_mass(base, old_weights))
    assert sum(weights.values()) == pytest.approx(1)
    index = {r["pair_id"]: r for r in rows[:len(base)]}
    for row in rows[len(base):]:
        parent = index[row["order_source_id"]]
        assert row["review_status"] == "needs_new_review"
        assert row["control"] == "order_reversal"
        assert scene(row) == scene(parent)
        for k in ("Target1", "Target2", "correct_target_for_context1", "correct_target_for_context2"):
            assert row[k] == parent[k]
        assert first_mention(row) == tuple(1 - x for x in first_mention(parent))
    # Independently scan the two candidate labels in reading order.
    totals = defaultdict(Counter)
    eligible = 0
    for r in rows:
        if r["TargetDiff"] != "variable swap":
            continue
        a, b = (re.findall("[a-z0-9]+", r[k].lower()) for k in ("Target1", "Target2"))
        x, y = next((x, y) for x, y in zip(a, b) if x != y)
        labels = {x: "Target1", y: "Target2"}
        seen = [[s for s in re.findall("[a-z0-9]+", r["Context" + j].lower()) if s in labels] for j in "12"]
        if any(set(s) != set(labels) for s in seen):
            continue
        eligible += 1
        for j, seq in zip("12", seen):
            hit = labels[seq[0]] == r["correct_target_for_context" + j]
            counts = totals[scene(r)]
            counts["raw"] += 1 if hit else -1
            counts["weighted"] += weights[r["pair_id"]] * (1 if hit else -1)
    assert (len(rows) - len(base), eligible, len(totals)) == EXPECTED[domain]
    assert all(c["raw"] == 0 and abs(c["weighted"]) < 1e-12 for c in totals.values())
    with pytest.raises(ValueError, match="Unbalanced"):
        verify(rows[:-1], weights)
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(blob)
    assert report.load_dataset("all", path) == (rows, weights, blob)
    path.write_bytes(blob.replace(b"order_reversal", b"bad_edit", 1))
    with pytest.raises(ValueError, match="balanced snapshot"):
        report.load_dataset("all", path)
    records = [dict(pair_id=r["pair_id"], score_reduction="mean",
                    **dict(zip(shared.SCORE_FIELDS, (-1, -3, -3, -1)))) for r in rows]
    for method in shared.SCORING_METHODS:
        summary, items = report.score(records, rows, weights, scoring_method=method)
        assert summary["accuracy"] == pytest.approx(1)
        assert len(items) == len(rows)
    subsets = {}
    for category in report.DATASETS:
        if category == "all":
            continue
        subset, local_weights, _ = report.load_dataset(category)
        assert sum(local_weights.values()) == pytest.approx(1)
        subsets.update({r["pair_id"]: r for r in subset})
    assert subsets == {r["pair_id"]: r for r in rows}


@pytest.mark.parametrize("category", shared.EVALUATION_DATASETS)
def test_standalone_inputs(category, tmp_path):
    from scripts.evaluate_physical_relations import verified_input
    rows, weights, blob, manifest, _, sources = verified_input(category)
    metadata = json.loads(manifest)
    assert sha256(blob).hexdigest() == metadata["pairs_sha256"]
    assert len(rows) == metadata["pairs"]
    for name, content in sources.items():
        assert sha256(content).hexdigest() == metadata["source_hashes"][name]
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(blob)
    assert shared.load_dataset(category, path) == (rows, weights, blob)


def test_role_direction():
    from data.social_relations_pilot import report
    rows, _, _ = report.load_dataset("exchange_and_obligation")
    pairs = {r["pair_id"]: r for r in rows}
    assert "Mia borrowed camp permit cash from Zara" in pairs["EX01g"]["Context1"]
    item = pairs["EX01g_order"]
    assert "Zara lent Mia" in item["Context1"]
    assert "Mia must pay Zara back" in item["Target1"]
    assert "Mia lent Zara" in item["Context2"]
    assert "Zara must pay Mia back" in item["Target2"]


def test_relief_endings_are_varied_and_matched():
    from data.agent_properties_pilot import report
    rows, _, _ = report.load_dataset("emotion_and_appraisal")
    revised = [r for r in rows if r["pair_id"].startswith(("EA08", "EA12"))]
    assert len(revised) == 42
    # The safe outcome may appear at the beginning or end of the story.
    outcomes = defaultdict(set)
    for row in revised:
        for j in "12":
            context = row["Context" + j]
            assert len(context.split()) == row["context" + j + "_words"] <= 20
            assert "Then it" not in context
            first, last = context.split(". ", 1)
            name = row["Target1"].split()[0]
            outcome = last if name in first.split() else first
            assert all(row["Target" + t].split()[0] not in outcome.split() for t in "12")
            outcomes[scene(row)].add(outcome.replace("grey clouds", "clouds"))
    assert all(len(values) == 1 for values in outcomes.values())
    assert len(set.union(*outcomes.values())) == 15


def test_direct_relief_and_synonyms():
    from data.agent_properties_pilot import report
    rows, _, _ = report.load_dataset("emotion_and_appraisal")
    index = {r["pair_id"]: r for r in rows}
    for row in rows:
        for k in ("Context1", "Context2", "Target1", "Target2"):
            assert "breathed easier" not in row[k]
            assert len(row[k].split()) == row[k.lower() + "_words"]
    for a, b in (("EA08b", "EA08j"), ("EA12e", "EA12k")):
        for suffix in ("", "_order"):
            left, right = index[a + suffix], index[b + suffix]
            for j in "12":
                assert left["Context" + j] == right["Context" + j]
                assert left["Target" + j] != right["Target" + j]
    assert index["EA10d"]["Context1"] != index["EA10k"]["Context1"]
    assert index["EA10d"]["Context2"] == index["EA10k"]["Context2"]
    assert index["EA08c"]["Target1"] == "Ravi felt relieved."
    assert index["EA08j"]["Target1"] == "Nora finally relaxed."


def test_controls_are_owned_by_the_domain():
    from evaluation.mention_order import DATA, control_path

    for domain in DOMAINS:
        assert control_path(domain) == DATA / f"{domain}_pilot" / "order_controls.csv"
        assert control_path(domain).is_file()
    # Social Properties already compiles its own reversals into the base release.
    with pytest.raises(ValueError):
        control_path("social_properties")


def test_revised_agent_controls_keep_the_source_story():
    from data.agent_properties_pilot import report
    from evaluation.mention_order import words

    rows, _, _ = report.load_dataset("emotion_and_appraisal")
    index = {r["pair_id"]: r for r in rows}
    for pid in ("EA04d", "EA04g", "EA04k", "EA10f", "EA12i", "EA12j"):
        for field in ("Context1", "Context2"):
            assert Counter(words(index[pid][field])) == Counter(words(index[pid + "_order"][field]))
