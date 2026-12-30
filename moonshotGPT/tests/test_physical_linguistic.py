"""Checks for the scene-based language audit, independent of the spaCy model."""
import csv
import json
from types import SimpleNamespace

import pytest

from diagnostics.physical_heuristic_audit import linguistic as audit


def row(pid, scene, skill="heat", context="The hot soup cools", target="It gets cold", control=""):
    return dict(pair_id=pid, scenario_group_id=scene, skill_id=skill, control=control,
                Context1=context, Context2=context.replace("hot", "warm"),
                Target1=target, Target2=target.replace("cold", "warm"))


def docs_for(rows):
    docs = {}
    for r in rows:
        for key in ("Context1", "Context2", "Target1", "Target2"):
            s = r[key]
            docs[s] = [SimpleNamespace(lower_=word.lower(), pos_=tag, is_space=False, is_punct=False)
                       for word, tag in zip(s.split(), ("DET", "ADJ", "NOUN", "VERB", "ADV", "ADV"))]
    return docs


def test_controls_excluded_and_scene_sampling_is_invariant():
    rows = [row("a", "one"), row("b", "two", context="The hot tea cools")]
    docs = docs_for(rows)
    base, forms = audit.analyze({"thermal": rows}, docs, repeats=10)
    control = row("c", "one", context="Missing from parser", control="synonym_predicate")
    expanded = rows + [control, row("d", "one")]
    after, more_forms = audit.analyze({"thermal": expanded}, docs, repeats=10)
    assert forms == more_forms
    for a, b in zip(base, after, strict=True):
        assert a["scenes"] == b["sampled_scenes"] == 2
        assert a["core_pairs"] == 2 and b["core_pairs"] == 3
        for metric in ("distinct_1", "distinct_2", "pos_3", "pos_full"):
            assert a[metric] == b[metric]
        assert a["pos_full"] == 0.5
    assert {r["field"] for r in forms} == {"Context", "Target"}
    assert all(r["scenes"] == 2 and r["ids"] == "a b" for r in forms)


def test_exact_ratios_and_repeated_phrases():
    rows = [row("a", "one"), row("b", "two")]
    for r in rows:
        r["Context2"] = r["Context1"]
    scores, forms = audit.analyze({"thermal": rows}, docs_for(rows), skill="heat", repeats=3)
    context, target = scores
    assert context["field"] == "Context" and target["field"] == "Target"
    assert all(context[k] == .5 for k in ("distinct_1", "distinct_2", "pos_3", "pos_full"))
    phrases = [r for r in forms if r["kind"] == "phrase"]
    assert len(phrases) == 1
    assert phrases[0]["form"] == "the hot soup cools"
    assert phrases[0]["ids"] == "a b"


def test_partial_skill_and_empty_pattern_table(tmp_path):
    rows = [row("a", "one"), row("b", "two", skill="other")]
    drafts = {"thermal": rows}
    docs = docs_for(rows[:1])
    out = tmp_path / "run"
    args = out, drafts, {"thermal": {"sha256": "example"}}, docs, "mock", "1"
    audit.write_report(*args, skill="heat", repeats=2)
    with (out / "diversity.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 2
    assert all(r["sampled_scenes"] == "1" and r["skill_id"] == "heat" for r in scores)
    assert len((out / "repetitions.csv").read_text().splitlines()) == 1
    assert "No repeated" in (out / "report.md").read_text()
    assert json.loads((out / "manifest.json").read_text())["skill"] == "heat"
    with pytest.raises(FileExistsError):
        audit.write_report(*args, skill="heat", repeats=2)
    with pytest.raises(ValueError, match="No core items"):
        audit.analyze(drafts, docs, skill="missing")
