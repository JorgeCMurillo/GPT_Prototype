"""Regression tests for the cross-suite C0 neutral-context and BOS answer-prior probe."""
import hashlib
import json
from pathlib import Path

import pytest

from diagnostics.neutral_context_prior_probe import generate, report


def test_published_snapshot_matches_manifest_and_sources():
    manifest = json.loads((generate.OUT / "manifest.json").read_text(encoding="utf-8"))
    probes, probes_sha = report.load_probes(generate.OUT / "neutral_probes.jsonl.gz")

    assert manifest["version"] == generate.VERSION
    assert manifest["total_pairs"] == len(probes)
    assert manifest["suites_count"] == len(generate.SUITES)
    assert manifest["neutral_probes_sha256"] == probes_sha
    assert manifest["bos_targets_sha256"] == hashlib.sha256(
        (generate.OUT / "bos_targets.jsonl").read_bytes()
    ).hexdigest()

    seen_suites = {r["suite"] for r in probes}
    assert seen_suites == {s[0] for s in generate.SUITES}
    assert len({r["probe_id"] for r in probes}) == len(probes)

    for row in probes:
        assert row["correct_target_for_context0"] is None
        assert row["Context0"].strip()
        assert row["neutralization_rule"] in ("shared_setup_sentence", "generic_neutral_frame")
        ordered = sorted((row["Target1"], row["Target2"]), key=lambda s: (s.casefold(), s))
        assert [row["canonical_target1"], row["canonical_target2"]] == ordered
        assert {row["canonical_gold_for_context1"], row["canonical_gold_for_context2"]} == {1, 2}


def test_derive_neutral_context_rules():
    c0, rule = generate.derive_neutral_context(
        "Both rectangular boards have equal length. The red board is wider.",
        "Both rectangular boards have equal length. The red board is narrower.",
    )
    assert rule == "shared_setup_sentence"
    assert c0 == "Both rectangular boards have equal length."

    c0_single, rule_single = generate.derive_neutral_context(
        "Maya is outgoing at lunch.",
        "Maya is introverted at lunch.",
    )
    assert rule_single == "generic_neutral_frame"
    assert c0_single == generate.GENERIC_NEUTRAL_CONTEXT

    # Unresolved pronoun in shared prefix falls back to generic frame.
    c0_pron, rule_pron = generate.derive_neutral_context(
        "Friends invite her cycling on her free Sunday. Maya is outgoing.",
        "Friends invite her cycling on her free Sunday. Maya is introverted.",
        targets=("Maya joins the group ride.", "Maya rides alone instead."),
    )
    assert rule_pron == "generic_neutral_frame"
    assert c0_pron == generate.GENERIC_NEUTRAL_CONTEXT

    # Determinacy suite never uses a partial premise (which would entail "don't tell us").
    c0_det, rule_det = generate.derive_neutral_context(
        "Alex has more coins than Sam. Sam has more coins than Lee.",
        "Alex has more coins than Sam. Lee has more coins than Sam.",
        suite="quantitative_comparison_chain_determinacy",
    )
    assert rule_det == "generic_neutral_frame"
    assert c0_det == generate.GENERIC_NEUTRAL_CONTEXT


def test_reporter_scores_canonical_gaps_and_writes_outputs(tmp_path):
    probes = [
        {
            "probe_id": "demo__p1",
            "suite": "demo_suite",
            "domain": "demo",
            "family": "fam_a",
            "neutralization_rule": "shared_setup_sentence",
            "Context0": "Two cubes rest on a beam.",
            "canonical_pair_id": "cp1",
            "canonical_target1": "Gold drops.",
            "canonical_target2": "Silver drops.",
            "canonical_gold_for_context1": 1,
            "canonical_gold_for_context2": 2,
        },
        {
            "probe_id": "demo__p2",
            "suite": "demo_suite",
            "domain": "demo",
            "family": "fam_a",
            "neutralization_rule": "generic_neutral_frame",
            "Context0": generate.GENERIC_NEUTRAL_CONTEXT,
            "canonical_pair_id": "cp2",
            "canonical_target1": "Alpha rises.",
            "canonical_target2": "Beta rises.",
            "canonical_gold_for_context1": 2,
            "canonical_gold_for_context2": 1,
        },
    ]
    seq_scores = {
        ("Two cubes rest on a beam.", "Gold drops."): {"mean": -2.0, "sum": -6.0, "count": 3},
        ("Two cubes rest on a beam.", "Silver drops."): {"mean": -3.0, "sum": -9.0, "count": 3},
        (generate.GENERIC_NEUTRAL_CONTEXT, "Alpha rises."): {"mean": -4.0, "sum": -12.0, "count": 3},
        (generate.GENERIC_NEUTRAL_CONTEXT, "Beta rises."): {"mean": -3.0, "sum": -9.0, "count": 3},
    }
    res = report.score_priors(probes, seq_scores, mode="neutral_c0")
    overall = res["overall"]["mean"]
    # Gaps are +1.0 and -1.0 -> signed mean is 0.0, but mean_abs_gap is 1.0!
    assert overall["mean_gap_t1_minus_t2"] == pytest.approx(0.0)
    assert overall["mean_abs_gap"] == pytest.approx(1.0)
    assert overall["t1_win_rate"] == pytest.approx(0.5)
    assert overall["t2_win_rate"] == pytest.approx(0.5)
    assert overall["c1_gold_prior_alignment"] == pytest.approx(1.0)
    assert overall["prior_only_pair_accuracy"] == pytest.approx(0.5)

    out_dir = tmp_path / "prior_report"
    report.write_report(res, out_dir)
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "suite_priors.csv").is_file()
    assert (out_dir / "pair_priors.csv").is_file()
