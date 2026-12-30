"""Unit tests for the social_properties_pilot catalog, compiler, validator, controls, and scorer."""
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.social_properties_pilot import catalog, controls, generate, report

SAMPLE_DRAFT = """# Social engagement sample draft — v0.1 (14 pairs: 7 core + 7 matched controls; 2 grids)

## Skill 1: `sociability_and_solitude` (6 pairs)

*Plain definition: Tests voluntary preference for company versus quiet solitude.*

### Sub-scenario 1.1: `invitations_and_hosting` (5 pairs)
*Plain goal: Joining planned social outings tracks sociability while declining for solo plans tracks solitude.*
*Explicit conditions: Open voluntary invite, no shyness or exclusion.*
*Required background: Outgoing people seek company while introverted people favor quiet alone time.*
*Strongest alternative: Shyness or lack of invitation.*
*Expected invariant: Clause order, tense, and irrelevant details preserve judgments.*

### SE01a (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_group_cycling` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE03a` | `setting=sport_recreation`)
- **C1:** Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Maya is introverted. Friends invite her cycling on her free Sunday.
- **T1:** Maya joins the group ride.
- **T2:** Maya rides alone instead.
- **Notes:** 11w / 11w; 5w / 4w. Baseline invitation contrast.

### SE01b (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=SE01a`)
- **C1:** Friends invite her cycling on her free Sunday. Maya is outgoing.
- **C2:** Friends invite her cycling on her free Sunday. Maya is introverted.
- **T1:** Maya joins the group ride.
- **T2:** Maya rides alone instead.
- **Notes:** 11w / 11w; 5w / 4w. Clause-order control.

### SE01c (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE01a`)
- **C1:** Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Maya is introverted. Friends invite her cycling on her free Sunday.
- **T1:** Maya rides with the group.
- **T2:** Maya heads out solo instead.
- **Notes:** 11w / 11w; 5w / 5w. Target-synonym control.

### SE01d (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SE01a`)
- **C1:** Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Maya is introverted. Friends invite her cycling on her free Sunday.
- **T1:** Maya does not ride alone.
- **T2:** Maya does not join the group.
- **Notes:** 11w / 11w; 5w / 6w. Negated-target control with zero negation in contexts.

### SE01e (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=SE01a`)
- **C1:** Wearing a blue cap, Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Wearing a blue cap, Maya is introverted. Friends invite her cycling on her free Sunday.
- **T1:** Maya joins the group ride.
- **T2:** Maya rides alone instead.
- **Notes:** 15w / 15w; 5w / 4w. Irrelevant detail control.

### Sub-scenario 1.2: `reverse_sociability_diagnosis` (1 pair)
*Plain goal: Habitual voluntary group participation diagnoses sociability.*

### SE03a (`reverse_sociability_diagnosis` | `eli_sunday_cycling_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_group_cycling` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE01a` | `setting=sport_recreation`)
- **C1:** On free Sundays, Eli usually joins friends for a lively group ride.
- **C2:** On free Sundays, Eli usually skips friends for a quiet solo ride.
- **T1:** Eli is sociable.
- **T2:** Eli is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Reverse sociability diagnosis.

## Skill 2: `engagement_cue_dissociation` (8 pairs)

*Plain definition: Tests cue dissociation via strict 2x2 grids.*

### Sub-scenario 2.1: `sociability_vs_social_boldness` (4 pairs)
*Plain goal: Evenings hosting friends tracks sociability regardless of comfort before crowds.*

### SE10a (`sociability_vs_social_boldness` | `nora_grid_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SE10b` | `grid=SE10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=se_soc_vs_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Nora speaks smoothly before large crowds. She usually spends free evenings hosting friends.
- **C2:** Nora freezes up before large crowds. She usually spends free evenings reading alone.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 13w / 13w; 3w / 3w. Aligned, crowds first.

### SE10b (`sociability_vs_social_boldness` | `nora_grid_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SE10a` | `grid=SE10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=se_soc_vs_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Nora freezes up before large crowds. She usually spends free evenings hosting friends.
- **C2:** Nora speaks smoothly before large crowds. She usually spends free evenings reading alone.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 13w / 13w; 3w / 3w. Conflicting, crowds first.

### SE10c (`sociability_vs_social_boldness` | `nora_grid_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=SE10a` | `grid=SE10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora usually spends free evenings hosting friends. She speaks smoothly before large crowds.
- **C2:** Nora usually spends free evenings reading alone. She freezes up before large crowds.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 13w / 13w; 3w / 3w. Aligned, evenings first.

### SE10d (`sociability_vs_social_boldness` | `nora_grid_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=SE10b` | `grid=SE10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Nora usually spends free evenings hosting friends. She freezes up before large crowds.
- **C2:** Nora usually spends free evenings reading alone. She speaks smoothly before large crowds.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 13w / 13w; 3w / 3w. Conflicting, evenings first.

### Sub-scenario 2.2: `formal_authority_vs_assertiveness` (4 pairs)
*Plain goal: Voicing objections off duty tracks assertiveness regardless of job rank.*

### SE11a (`formal_authority_vs_assertiveness` | `leo_ben_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SE11b` | `grid=SE11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=se_rank_vs_assert` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Director Leo voices strong objections off duty, while intern Ben yields quietly.
- **C2:** Director Ben voices strong objections off duty, while intern Leo yields quietly.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Aligned, correct first.

### SE11b (`formal_authority_vs_assertiveness` | `leo_ben_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SE11a` | `grid=SE11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=se_rank_vs_assert` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Intern Leo voices strong objections off duty, while director Ben yields quietly.
- **C2:** Intern Ben voices strong objections off duty, while director Leo yields quietly.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting, correct first.

### SE11c (`formal_authority_vs_assertiveness` | `leo_ben_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=SE11a` | `grid=SE11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Intern Ben yields quietly, while director Leo voices strong objections off duty.
- **C2:** Intern Leo yields quietly, while director Ben voices strong objections off duty.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Aligned, correct second.

### SE11d (`formal_authority_vs_assertiveness` | `leo_ben_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=SE11b` | `grid=SE11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Director Ben yields quietly, while intern Leo voices strong objections off duty.
- **C2:** Director Leo yields quietly, while intern Ben voices strong objections off duty.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting, correct second.
"""


def test_catalog_invariants_and_leak_checks():
    catalog.validate_catalog()
    assert len(catalog.PLANNED_FAMILIES) == 4
    assert catalog.STATIVE_FAMILIES == frozenset()
    assert len(catalog.AGENT_NAMES) == 20
    assert len(catalog.ROLE_NOUNS) == 12

    detected = catalog.detect_agents("Maya meets the baker while Leo watches.")
    assert detected == ["Maya", "baker", "Leo"]

    # Reverse diagnostic hard error when queried trait leaks verbatim
    hard_err, soft_warn = catalog.check_predicate_leaks({
        "pair_id": "SE99a",
        "family": "social_engagement_and_assertiveness",
        "queried_property": "sociability",
        "inference_direction": "reverse_diagnostic",
        "Context1": "Maya is sociable at parties.",
        "Context2": "Maya is solitary at home.",
        "Target1": "Maya is sociable.",
        "Target2": "Maya is solitary.",
    })
    assert len(hard_err) == 1 and "sociable" in hard_err[0]
    assert soft_warn == []

    # Reverse diagnostic hard error on morphological negation
    hard_err_neg, _ = catalog.check_predicate_leaks({
        "pair_id": "SE99b",
        "family": "social_engagement_and_assertiveness",
        "queried_property": "assertiveness",
        "inference_direction": "reverse_diagnostic",
        "Context1": "Ali stays assertive in meetings.",
        "Context2": "Ali stays unassertive in meetings.",
        "Target1": "Ali is assertive.",
        "Target2": "Ali is deferential.",
    })
    assert len(hard_err_neg) == 1

    # Forward soft warning when target repeats trait synonym verbatim
    hard_err_fwd, soft_warn_fwd = catalog.check_predicate_leaks({
        "pair_id": "SE99c",
        "family": "social_engagement_and_assertiveness",
        "queried_property": "social_behavior",
        "inference_direction": "forward",
        "Context1": "Maya is outgoing at the club.",
        "Context2": "Maya is reserved at the club.",
        "Target1": "Maya acts sociable.",
        "Target2": "Maya stays solitary.",
    })
    assert hard_err_fwd == []
    assert len(soft_warn_fwd) >= 1


def test_parse_validate_weights_and_grids():
    rows, sk_desc, sub_meta = generate.parse_draft_text(
        "social_engagement_and_assertiveness", SAMPLE_DRAFT, labels={}
    )
    assert len(rows) == 14
    assert set(sk_desc) == {"sociability_and_solitude", "engagement_cue_dissociation"}
    assert sub_meta["invitations_and_hosting"]["expected_invariant"].startswith("Clause order")

    weights = generate.validate(rows)
    assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9)

    s1 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "sociability_and_solitude")
    s2 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "engagement_cue_dissociation")
    assert math.isclose(s1, 0.5, rel_tol=1e-9)
    assert math.isclose(s2, 0.5, rel_tol=1e-9)

    # Matched controls share parent scene budget without altering sibling sub-scenarios.
    scene_sum_with_controls = math.fsum(
        weights[r["pair_id"]] for r in rows if r["scenario_group_id"] == "maya_sunday_cycling"
    )
    rev_weight_with_controls = weights["SE03a"]
    assert math.isclose(scene_sum_with_controls, 0.25, rel_tol=1e-9)
    assert math.isclose(rev_weight_with_controls, 0.25, rel_tol=1e-9)

    no_ctrl_rows = [
        dict(r) for r in rows if r["pair_id"] not in {"SE01b", "SE01c", "SE01d", "SE01e"}
    ]
    w_no_ctrl = generate.validate(no_ctrl_rows)
    assert math.isclose(w_no_ctrl["SE01a"], scene_sum_with_controls, rel_tol=1e-9)
    assert math.isclose(w_no_ctrl["SE03a"], rev_weight_with_controls, rel_tol=1e-9)

    all_grids = controls.grids(rows)
    assert set(all_grids) == {"SE10", "SE11"}
    first_decisions = {
        r["pair_id"]: tuple(1 if controls.first_label(r, j) else -1 for j in ("1", "2"))
        for r in all_grids["SE11"]
    }
    res = controls.grid_results(all_grids["SE11"], first_decisions)["SE11"]
    assert res["correct"] == 4 and res["wrong"] == 4 and not res["all_passed"]


def test_validator_rejects_constraint_violations():
    rows, _, _ = generate.parse_draft_text(
        "social_engagement_and_assertiveness", SAMPLE_DRAFT, labels={}
    )

    # Digit rejection
    bad = [dict(r) for r in rows]
    bad[0]["Context2"] = "Maya is introverted. Friends invite her cycling on 2 Sundays."
    bad[0]["context2_words"] = len(bad[0]["Context2"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 4w. Bad."
    with pytest.raises(ValueError, match="digit"):
        generate.validate(bad)

    # Forbidden words
    for word in ("alike", "north"):
        bad = [dict(r) for r in rows]
        bad[0]["Context1"] = f"Maya is outgoing. Friends invite her {word} cycling on Sunday."
        bad[0]["context1_words"] = len(bad[0]["Context1"].split())
        bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 4w. Bad."
        with pytest.raises(ValueError, match="forbidden word"):
            generate.validate(bad)

    # Context length cap > 20 and word diff > 2
    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = (
        "Maya is very outgoing and friendly today and several close friends invite her "
        "to go cycling on her free sunny Sunday."
    )
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 4w. Bad."
    with pytest.raises(ValueError, match="length cap"):
        generate.validate(bad)

    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Maya is outgoing. Three close neighborhood friends invite her cycling on her free Sunday."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 4w. Bad."
    with pytest.raises(ValueError, match="length cap"):
        generate.validate(bad)

    # Missing metadata
    bad = [dict(r) for r in rows]
    del bad[0]["queried_property"]
    with pytest.raises(ValueError, match="queried_property"):
        generate.validate(bad)

    # Broken role_swap word bag
    bad = [dict(r) for r in rows]
    idx = next(i for i, r in enumerate(bad) if r["pair_id"] == "SE11a")
    bad[idx]["Context2"] = "Director Ben voices strong objections off duty, while intern Ben yields quietly."
    with pytest.raises(ValueError, match="word-bag"):
        generate.validate(bad)

    # Negated target paired with negation in context
    bad = [dict(r) for r in rows]
    ctx_neg = "Maya is outgoing without doubt. Friends invite her cycling Sunday."
    for i in (0, 1, 2, 3):
        bad[i]["Context1"] = ctx_neg
        bad[i]["context1_words"] = len(ctx_neg.split())
        bad[i]["review_note"] = (
            f"{bad[i]['context1_words']}w / {bad[i]['context2_words']}w; "
            f"{bad[i]['target1_words']}w / {bad[i]['target2_words']}w. Bad."
        )
    with pytest.raises(ValueError, match="negated target"):
        generate.validate(bad)

    # Passive voice allowed when targets stay fixed and contexts change, rejected if targets change
    good = [dict(r) for r in rows]
    good[1]["control"] = "context_voice"
    good[1]["context_voice"] = "passive"
    good[1]["Context1"] = "Outgoing Maya is invited cycling by friends on her free Sunday."
    good[1]["Context2"] = "Introverted Maya is invited cycling by friends on her free Sunday."
    good[1]["context1_words"] = len(good[1]["Context1"].split())
    good[1]["context2_words"] = len(good[1]["Context2"].split())
    good[1]["review_note"] = f"{good[1]['context1_words']}w / {good[1]['context2_words']}w; 5w / 4w. Good."
    generate.validate(good)

    bad = [dict(r) for r in good]
    bad[1]["Target1"] = "Maya rides in the group."
    bad[1]["target1_words"] = len(bad[1]["Target1"].split())
    bad[1]["review_note"] = f"{bad[1]['context1_words']}w / {bad[1]['context2_words']}w; {bad[1]['target1_words']}w / 4w. Bad."
    with pytest.raises(ValueError, match="targets identical"):
        generate.validate(bad)

    # Broken clause_order grid word bag
    bad = [dict(r) for r in rows]
    idx_10c = next(i for i, r in enumerate(bad) if r["pair_id"] == "SE10c")
    bad[idx_10c]["Context1"] = "Nora usually spends free nights hosting friends. She speaks smoothly before large crowds."
    with pytest.raises(ValueError, match="word bag differs|changed context words"):
        generate.validate(bad)

    # Broken mention_order grid label diff (>1 token)
    bad = [dict(r) for r in rows]
    for r in bad:
        if r.get("grid") == "SE11":
            r["Target1"] = "Young Leo is assertive."
            r["Target2"] = "Older Ben is assertive."
            r["target1_words"] = len(r["Target1"].split())
            r["target2_words"] = len(r["Target2"].split())
            r["review_note"] = (
                f"{r['context1_words']}w / {r['context2_words']}w; "
                f"{r['target1_words']}w / {r['target2_words']}w. Bad."
            )
    with pytest.raises(ValueError, match="one label token"):
        generate.validate(bad)


def test_scoring_both_axes_and_ties_fail():
    rows, _, _ = generate.parse_draft_text(
        "social_engagement_and_assertiveness", SAMPLE_DRAFT, labels={}
    )
    weights = generate.validate(rows)

    def make_records(mode: str):
        recs = []
        for r in rows:
            if mode == "perfect":
                s11, s12, s21, s22 = -1.0, -2.0, -2.0, -1.0
            elif mode == "tie":
                s11, s12, s21, s22 = -1.0, -1.0, -1.0, -1.0
            else:
                # Passes completion_choice (s11 > s12, s22 > s21) -> 1.0, while ewok_context_sensitivity fails first judgment (s11 < s21) -> 0.5
                s11, s12, s21, s22 = -1.0, -1.5, -0.8, -0.6
            recs.append({
                "pair_id": r["pair_id"],
                "score_reduction": "mean",
                "S11_logp_T1_given_C1": s11,
                "S12_logp_T2_given_C1": s12,
                "S21_logp_T1_given_C2": s21,
                "S22_logp_T2_given_C2": s22,
            })
        return recs

    perfect = report.score_both_axes(make_records("perfect"), rows, weights)
    for axis in report.SCORING_METHODS:
        summary, _ = perfect[axis]
        assert math.isclose(summary["accuracy"], 1.0, rel_tol=1e-9)
        assert all(g["all_passed"] for g in summary["control_checks"]["grids"].values())

    tied = report.score_both_axes(make_records("tie"), rows, weights)
    for axis in report.SCORING_METHODS:
        summary, _ = tied[axis]
        assert summary["accuracy"] == 0.0
        assert all(not g["all_passed"] and g["undecided"] == 8 for g in summary["control_checks"]["grids"].values())

    split = report.score_both_axes(make_records("split"), rows, weights)
    assert math.isclose(split["completion_choice"][0]["accuracy"], 1.0, rel_tol=1e-9)
    assert math.isclose(split["ewok_context_sensitivity"][0]["accuracy"], 0.5, rel_tol=1e-9)
    assert all(g["all_passed"] for g in split["completion_choice"][0]["control_checks"]["grids"].values())
    assert all(not g["all_passed"] for g in split["ewok_context_sensitivity"][0]["control_checks"]["grids"].values())


def test_compiled_release_integrity():
    rows, weights, _ = report.load_dataset("all")
    fams = generate.active_families()
    assert fams == catalog.PLANNED_FAMILIES
    assert len(rows) == 647
    assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9)

    manifest = json.loads((generate.OUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["predicate_leak_warnings"] == []
    assert manifest["core_pairs"] == 384
    assert manifest["control_pairs"] == 263
    assert manifest["controls"]["mention_order"] == 82
    assert manifest["two_person_pairs"] == 164
    assert manifest["controls"]["context_voice"] == 16
    assert manifest["grids"] == 8
    assert manifest["skills"] == 16
    assert set(manifest["settings"]) == catalog.SETTINGS
    for sk, info in manifest["skill_summary"].items():
        assert math.isclose(info["weight_share"], 1.0 / 16.0, rel_tol=1e-6), f"{sk}: {info['weight_share']}"

    for fam in fams:
        fam_rows, fam_weights, _ = report.load_dataset(fam)
        expected_count = dict(zip(fams, [159, 162, 165, 161]))[fam]
        assert len(fam_rows) == expected_count
        assert sum(1 for r in fam_rows if not r.get("control")) == 96
        assert sum(1 for r in fam_rows if r.get("control")) == expected_count - 96
        assert math.isclose(math.fsum(fam_weights.values()), 1.0, rel_tol=1e-9)
        fam_manifest = json.loads((report.release_dir(fam) / "manifest.json").read_text(encoding="utf-8"))
        assert fam_manifest["predicate_leak_warnings"] == []
        assert fam_manifest["controls"]["context_voice"] == 4
        assert fam_manifest["grids"] == 2
        assert set(fam_manifest["settings"]) == catalog.SETTINGS
        for sk, info in fam_manifest["skill_summary"].items():
            assert math.isclose(info["weight_share"], 0.25, rel_tol=1e-6), f"{fam}/{sk}: {info['weight_share']}"


def test_counterbalance_by_scene_and_wording():
    rows, weights, _ = report.load_dataset()
    assert generate.build()[0] == rows
    originals = [r for fam in generate.FAMILIES for r in generate.parse_family_draft(fam)[0]]
    original_weights = report.hierarchical_weights(originals)
    assert len(originals) == 592
    for subset, expected in [(rows, 164), (report.balanced_core(rows), 126)]:
        new_weights = generate.validate(subset)
        assert len(subset) == (647 if subset is rows else 455)
        two = [r for r in subset if r["agent_count"] == 2]
        assert len(two) == expected
        by_id = {r["pair_id"]: r for r in two}
        for rev in two:
            if rev.get("control") != "mention_order":
                continue
            source = by_id[rev["order_source_id"]]
            assert new_weights[rev["pair_id"]] == new_weights[source["pair_id"]]
            for j in ("1", "2"):
                first = controls.first_label(source, j, allow_repeats=True)
                assert controls.first_label(rev, j, allow_repeats=True) != first
        for scene in {r["scenario_group_id"] for r in two}:
            current = [r for r in two if r["scenario_group_id"] == scene]
            old = [r for r in originals if r["scenario_group_id"] == scene]
            assert math.isclose(math.fsum(new_weights[r["pair_id"]] for r in current),
                                math.fsum(original_weights[r["pair_id"]] for r in old))
    assert all(weights[r["pair_id"]] == original_weights[r["pair_id"]]
               for r in rows if r["agent_count"] == 1)


def test_order_validation_and_matched_diagnostics():
    rows, _, _ = report.load_dataset()
    rev = next(r for r in rows if r.get("order_source_id") == "WP11l")
    assert rev["parent_pair_id"] == "WP11f"
    decisions = {r["pair_id"]: (1, 1) for r in rows}
    decisions["WP11l"] = (-1, -1)
    checks = report.matched_control_diagnostics(rows, decisions)
    assert checks["matched_links"]["mention_order"]["parent_correct"] == 81
    with pytest.raises(ValueError, match="Missing mention-order"):
        generate.validate([r for r in rows if r is not rev])
    src = next(r for r in rows if r["pair_id"] == "WP11l")
    rev["Context1"], rev["Context2"] = src["Context2"], src["Context1"]
    with pytest.raises(ValueError, match="swapped answers"):
        generate.validate(rows)
    rev["Context2"] = src["Context2"]
    rev["Context1"] = src["Context1"].replace(".", "!")
    with pytest.raises(ValueError, match="did not reverse"):
        generate.validate(rows)
