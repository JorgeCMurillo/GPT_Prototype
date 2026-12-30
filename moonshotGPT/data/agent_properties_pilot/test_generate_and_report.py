"""Unit tests for the agent_properties_pilot catalog, compiler, validator, controls, and scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.agent_properties_pilot import catalog, controls, generate, report
from data.physical_dynamics_pilot import review_labels

SAMPLE_DRAFT = """# Perception sample draft — v0.1 (10 pairs: 5 core + 5 matched controls; 1 grid)

## Skill 1: `visual_access_and_obstruction` (6 pairs)

*Plain definition: Tests line-of-sight barriers and constrained reverse visual-access diagnosis.*

### Sub-scenario 1.1: `line_of_sight_barrier` (5 pairs)
*Plain goal: Opening an opaque door allows line of sight to a lit object while shutting it blocks sight.*
*Explicit conditions: Lit object, facing awake agent, solid opaque door.*
*Required background: Solid doors block light along the line of sight.*
*Strongest alternative: Agent might not notice the clock even with the door open.*
*Expected invariant: Auditory earplugs do not alter visual access.*

### PC01a (`line_of_sight_barrier` | `hall_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC02a` | `setting=household`)
- **C1:** Nora faces a lit clock while Leo holds the hall door open.
- **C2:** Nora faces a lit clock while Leo holds the hall door shut.
- **T1:** Nora can see the clock.
- **T2:** Nora cannot see the clock.
- **Notes:** 12w / 12w; 5w / 5w. Baseline line-of-sight contrast.

### PC01b (`line_of_sight_barrier` | `hall_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PC01a`)
- **C1:** Nora faces a lit clock while the hall door is held open by Leo.
- **C2:** Nora faces a lit clock while the hall door is held shut by Leo.
- **T1:** Nora can see the clock.
- **T2:** Nora cannot see the clock.
- **Notes:** 14w / 14w; 5w / 5w. Passive-voice control.

### PC01c (`line_of_sight_barrier` | `hall_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC01a`)
- **C1:** Nora faces a lit clock while Leo holds the hall door open.
- **C2:** Nora faces a lit clock while Leo holds the hall door shut.
- **T1:** The clock is visible to Nora.
- **T2:** The clock is hidden from Nora.
- **Notes:** 12w / 12w; 6w / 6w. Target-synonym control.

### PC01d (`line_of_sight_barrier` | `hall_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC01a`)
- **C1:** Nora faces a lit clock while Leo holds the hall door open.
- **C2:** Nora faces a lit clock while Leo holds the hall door shut.
- **T1:** The clock is not hidden from Nora.
- **T2:** The clock is not visible to Nora.
- **Notes:** 12w / 12w; 7w / 7w. Negated-target control with zero negation in contexts.

### PC01e (`line_of_sight_barrier` | `hall_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `matched=PC01a`)
- **C1:** Wearing foam earplugs, Nora faces a lit clock while Leo holds the hall door open.
- **C2:** Wearing foam earplugs, Nora faces a lit clock while Leo holds the hall door shut.
- **T1:** Nora can see the clock.
- **T2:** Nora cannot see the clock.
- **Notes:** 15w / 15w; 5w / 5w. Irrelevant auditory barrier control.

### Sub-scenario 1.2: `reverse_visual_access` (1 pair)
*Plain goal: Accurately naming a distant object without testimony diagnoses an unobstructed line of sight.*

### PC02a (`reverse_visual_access` | `hall_door_reverse_diagnosis` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC01a` | `setting=household`)
- **C1:** Facing the doorway alone, Nora accurately names the clock across the hall.
- **C2:** Facing the doorway alone, Nora cannot tell what sits across the hall.
- **T1:** The hall door stands open.
- **T2:** The hall door stands shut.
- **Notes:** 12w / 12w; 5w / 5w. Reverse visual-access diagnosis.

## Skill 2: `perception_cue_dissociation` (4 pairs)

*Plain definition: Tests whether unobstructed line of sight overrides competing proximity cues.*

### Sub-scenario 2.1: `proximity_vs_line_of_sight` (4 pairs)
*Plain goal: An unblocked farther object is visible while a nearer blocked object is not.*

### PC03a (`proximity_vs_line_of_sight` | `yard_sign_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=PC03b` | `grid=PC03` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya faces the yard: the near red sign is unblocked and the farther blue sign is behind a wall.
- **C2:** Maya faces the yard: the near blue sign is unblocked and the farther red sign is behind a wall.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Aligned cue, correct entity first.

### PC03b (`proximity_vs_line_of_sight` | `yard_sign_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=PC03a` | `grid=PC03` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya faces the yard: the farther red sign is unblocked and the near blue sign is behind a wall.
- **C2:** Maya faces the yard: the farther blue sign is unblocked and the near red sign is behind a wall.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting cue, correct entity first.

### PC03c (`proximity_vs_line_of_sight` | `yard_sign_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=PC03a` | `grid=PC03` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Maya faces the yard: the farther blue sign is behind a wall and the near red sign is unblocked.
- **C2:** Maya faces the yard: the farther red sign is behind a wall and the near blue sign is unblocked.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Aligned cue, correct entity second.

### PC03d (`proximity_vs_line_of_sight` | `yard_sign_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=PC03b` | `grid=PC03` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Maya faces the yard: the near blue sign is behind a wall and the farther red sign is unblocked.
- **C2:** Maya faces the yard: the near red sign is behind a wall and the farther blue sign is unblocked.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting cue, correct entity second.
"""

STATIVE_SAMPLE_DRAFT = """# Emotion and appraisal sample draft — v0.1 (6 pairs: 3 core + 3 matched controls; 1 grid)

## Skill 1: `goal_outcome_and_blocked_progress` (2 pairs)

*Plain definition: Tests how explicit goal satisfaction versus failure governs emotion.*

### Sub-scenario 1.1: `weather_goal_outcome` (2 pairs)
*Plain goal: Meeting an explicit goal makes an agent glad while missing it causes disappointment.*

### EA01a (`weather_goal_outcome` | `ben_rain_vs_sun_goal` | `goal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=emo_goal_outcome` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Ben hoped for rain, and steady rain falls all morning.
- **C2:** Ben hoped for sun, and steady rain falls all morning.
- **T1:** Ben feels glad.
- **T2:** Ben feels disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Baseline goal-outcome emotion.

### EA01b (`weather_goal_outcome` | `ben_rain_vs_sun_goal` | `goal_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reversed` | `matched=EA01a`)
- **C1:** Steady rain falls all morning, and Ben hoped for rain.
- **C2:** Steady rain falls all morning, and Ben hoped for sun.
- **T1:** Ben feels glad.
- **T2:** Ben feels disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Clause-order control.

## Skill 2: `emotion_cue_dissociation` (4 pairs)

*Plain definition: Tests whether an agent's explicit goal overrides conventional weather valence.*

### Sub-scenario 2.1: `goal_vs_weather_valence` (4 pairs)
*Plain goal: Happiness tracks the agent's stated goal rather than sunny vs rainy weather.*

### EA02a (`goal_vs_weather_valence` | `kate_picnic_aligned` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=EA02b` | `grid=EA02` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=emo_goal_vs_valence` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=aligned` | `setting=outdoor_nature`)
- **C1:** Kate hoped for a dry hike, and dry sun arrives.
- **C2:** Kate hoped for a dry hike, and heavy rain arrives.
- **T1:** Kate feels glad.
- **T2:** Kate feels disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Aligned cue, base clause order.

### EA02b (`goal_vs_weather_valence` | `kate_puddles_conflicting` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=EA02a` | `grid=EA02` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=emo_goal_vs_valence` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Kate hoped for muddy puddles, and heavy rain arrives.
- **C2:** Kate hoped for muddy puddles, and dry sun arrives.
- **T1:** Kate feels glad.
- **T2:** Kate feels disappointed.
- **Notes:** 9w / 9w; 3w / 3w. Conflicting cue, base clause order.

### EA02c (`goal_vs_weather_valence` | `kate_picnic_aligned` | `outcome_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reversed` | `cue_alignment=aligned` | `matched=EA02a` | `grid=EA02` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Dry sun arrives, and Kate hoped for a dry hike.
- **C2:** Heavy rain arrives, and Kate hoped for a dry hike.
- **T1:** Kate feels glad.
- **T2:** Kate feels disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Aligned cue, reordered clauses.

### EA02d (`goal_vs_weather_valence` | `kate_puddles_conflicting` | `outcome_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reversed` | `cue_alignment=conflicting` | `matched=EA02b` | `grid=EA02` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Heavy rain arrives, and Kate hoped for muddy puddles.
- **C2:** Dry sun arrives, and Kate hoped for muddy puddles.
- **T1:** Kate feels glad.
- **T2:** Kate feels disappointed.
- **Notes:** 9w / 9w; 3w / 3w. Conflicting cue, reordered clauses.
"""


def test_catalog_invariants_and_leak_checks():
    catalog.validate_catalog()
    assert len(catalog.PLANNED_FAMILIES) == 6
    assert catalog.STATIVE_FAMILIES == frozenset({"needs_and_preferences", "emotion_and_appraisal"})
    assert len(catalog.AGENT_NAMES) == 20
    assert len(catalog.ROLE_NOUNS) == 12

    detected = catalog.detect_agents("Maya meets the baker while Leo watches.")
    assert detected == ["Maya", "baker", "Leo"]

    hard_err, soft_warn = catalog.check_predicate_leaks({
        "pair_id": "GA99a",
        "family": "goal_directed_action",
        "queried_property": "intention",
        "inference_direction": "reverse_diagnostic",
        "Context1": "Ali kicked the ball on purpose.",
        "Context2": "Ali kicked the ball by accident.",
        "Target1": "Ali intended to kick it.",
        "Target2": "Ali did not intend to kick it.",
    })
    assert len(hard_err) == 1 and "on purpose" in hard_err[0]
    assert soft_warn == []

    hard_err2, _ = catalog.check_predicate_leaks({
        "pair_id": "NP99a",
        "family": "needs_and_preferences",
        "queried_property": "preference",
        "inference_direction": "forward",
        "Context1": "Sam likes apples.",
        "Context2": "Sam dislikes apples.",
        "Target1": "Sam is fond of apples.",
        "Target2": "Sam avoids apples.",
    })
    assert len(hard_err2) == 1 and "fond of" in hard_err2[0]


def test_parse_validate_weights_and_grids():
    rows, sk_desc, sub_meta = generate.parse_draft_text("perception", SAMPLE_DRAFT, labels={})
    assert len(rows) == 10
    assert set(sk_desc) == {"visual_access_and_obstruction", "perception_cue_dissociation"}
    assert sub_meta["line_of_sight_barrier"]["expected_invariant"] == "Auditory earplugs do not alter visual access."

    weights = generate.validate(rows)
    assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9)

    s1 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "visual_access_and_obstruction")
    s2 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "perception_cue_dissociation")
    assert math.isclose(s1, 0.5, rel_tol=1e-9)
    assert math.isclose(s2, 0.5, rel_tol=1e-9)

    # Matched controls share parent scene budget without changing other scenes' weights.
    scene_sum_with_controls = math.fsum(weights[r["pair_id"]] for r in rows if r["scenario_group_id"] == "hall_door_open_vs_shut")
    rev_weight_with_controls = weights["PC02a"]
    assert math.isclose(scene_sum_with_controls, 0.25, rel_tol=1e-9)
    assert math.isclose(rev_weight_with_controls, 0.25, rel_tol=1e-9)

    core_plus_grid = [r for r in rows if not r.get("control") or r.get("grid")]
    # Also test removing non-grid controls from scene 1 leaves scene 1 and PC02a weights identical.
    no_ctrl_rows = [
        dict(r) for r in rows if r["pair_id"] in {"PC01a", "PC02a", "PC03a", "PC03b", "PC03c", "PC03d"}
    ]
    w_no_ctrl = generate.validate(no_ctrl_rows)
    assert math.isclose(w_no_ctrl["PC01a"], scene_sum_with_controls, rel_tol=1e-9)
    assert math.isclose(w_no_ctrl["PC02a"], rev_weight_with_controls, rel_tol=1e-9)
    assert len(core_plus_grid) == 6

    grid_rows = controls.grids(rows)["PC03"]
    first_decisions = {
        r["pair_id"]: tuple(1 if controls.first_label(r, j) else -1 for j in ("1", "2"))
        for r in grid_rows
    }
    res = controls.grid_results(grid_rows, first_decisions)["PC03"]
    assert res["correct"] == 4 and res["wrong"] == 4 and not res["all_passed"]

    inv = catalog.agent_inventory(rows, core_only=True)
    assert inv["pair_count"] == 4
    assert inv["agent_names"]["Nora"] == 2
    assert inv["agent_names"]["Maya"] == 2

    # Stative family clause_order control + clause_order 2x2 grid
    stative_rows, _, _ = generate.parse_draft_text("emotion_and_appraisal", STATIVE_SAMPLE_DRAFT, labels={})
    stative_weights = generate.validate(stative_rows)
    assert math.isclose(math.fsum(stative_weights.values()), 1.0, rel_tol=1e-9)
    assert "EA02" in controls.grids(stative_rows)


def test_validator_rejects_constraint_violations():
    rows, _, _ = generate.parse_draft_text("perception", SAMPLE_DRAFT, labels={})

    # Digit rejection
    bad = [dict(r) for r in rows]
    bad[0]["Context2"] = "Nora faces 2 lit clocks while Leo holds the hall door shut."
    bad[0]["context2_words"] = len(bad[0]["Context2"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    with pytest.raises(ValueError, match="digit"):
        generate.validate(bad)

    # Forbidden word ("alike" and "north")
    for word in ("alike", "north"):
        bad = [dict(r) for r in rows]
        bad[0]["Context1"] = f"Nora faces a {word} clock while Leo holds the hall door open."
        bad[0]["context1_words"] = len(bad[0]["Context1"].split())
        bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
        with pytest.raises(ValueError, match="forbidden word"):
            generate.validate(bad)

    # Context length cap > 20 and word-diff > 2
    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Nora faces a very bright lit wall clock across the long quiet room while Leo holds the hall door open."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    with pytest.raises(ValueError, match="length cap"):
        generate.validate(bad)

    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Nora faces a lit clock while Leo carefully and quietly holds the hall door open."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    with pytest.raises(ValueError, match="length cap"):
        generate.validate(bad)

    # Missing agent-properties metadata
    bad = [dict(r) for r in rows]
    del bad[0]["queried_property"]
    with pytest.raises(ValueError, match="queried_property"):
        generate.validate(bad)

    # Broken role_swap word bag
    bad = [dict(r) for r in rows]
    idx_pc03a = next(i for i, r in enumerate(bad) if r["pair_id"] == "PC03a")
    bad[idx_pc03a]["Context2"] = "Maya faces the yard: the near blue sign is unblocked and the farther blue sign is behind a wall."
    with pytest.raises(ValueError, match="word-bag"):
        generate.validate(bad)

    # Negated target paired with negation in context
    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Nora faces a lit clock without shadows while Leo holds the hall door open."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    bad[2]["Context1"] = bad[0]["Context1"]
    bad[2]["context1_words"] = bad[0]["context1_words"]
    bad[2]["review_note"] = f"{bad[2]['context1_words']}w / {bad[2]['context2_words']}w; 6w / 6w. Bad."
    bad[3]["Context1"] = bad[0]["Context1"]
    bad[3]["context1_words"] = bad[0]["context1_words"]
    bad[3]["review_note"] = f"{bad[3]['context1_words']}w / {bad[3]['context2_words']}w; 7w / 7w. Bad."
    with pytest.raises(ValueError, match="negated target"):
        generate.validate(bad)

    # Passive-voice restriction on stative families (needs_and_preferences, emotion_and_appraisal)
    stative_rows, _, _ = generate.parse_draft_text("emotion_and_appraisal", STATIVE_SAMPLE_DRAFT, labels={})
    for fam in ("emotion_and_appraisal", "needs_and_preferences"):
        bad_stat = [dict(r, family=fam) for r in stative_rows[:2]]
        bad_stat[1]["control"] = "context_voice"
        bad_stat[1]["context_voice"] = "passive"
        bad_stat[1]["Context1"] = "Rain was hoped for by Ben, and rain falls now."
        bad_stat[1]["Context2"] = "Sun was hoped for by Ben, and rain falls now."
        bad_stat[1]["context1_words"] = len(bad_stat[1]["Context1"].split())
        bad_stat[1]["context2_words"] = len(bad_stat[1]["Context2"].split())
        bad_stat[1]["review_note"] = f"{bad_stat[1]['context1_words']}w / {bad_stat[1]['context2_words']}w; 3w / 3w. Bad."
        with pytest.raises(ValueError, match="stative family"):
            generate.validate(bad_stat)

    # mention_order grid invariant: targets differing by >1 token
    bad = [dict(r) for r in rows]
    for r in bad:
        if r.get("grid") == "PC03":
            r["Target1"] = "Maya sees the bright red sign."
            r["Target2"] = "Maya sees the dark blue sign."
            r["target1_words"] = len(r["Target1"].split())
            r["target2_words"] = len(r["Target2"].split())
            r["review_note"] = f"{r['context1_words']}w / {r['context2_words']}w; {r['target1_words']}w / {r['target2_words']}w. Bad."
    with pytest.raises(ValueError, match="one label token"):
        generate.validate(bad)

    # mention_order grid invariant: word-bag mismatch between correct_first and correct_second
    bad = [dict(r) for r in rows]
    idx_pc03c = next(i for i, r in enumerate(bad) if r["pair_id"] == "PC03c")
    bad[idx_pc03c]["Context1"] = "Maya faces the yard: the farther blue sign is behind a fence and the near red sign is unblocked."
    bad[idx_pc03c]["Context2"] = "Maya faces the yard: the farther red sign is behind a fence and the near blue sign is unblocked."
    with pytest.raises(ValueError, match="word bag differs|changed context words"):
        generate.validate(bad)
    with pytest.raises(ValueError, match="changed context words"):
        controls.grids(bad)

    # Broken cross_direction_pair_id regularity mismatch
    bad = [dict(r) for r in rows]
    idx_pc02a = next(i for i, r in enumerate(bad) if r["pair_id"] == "PC02a")
    bad[idx_pc02a]["regularity_id"] = "other_reg"
    with pytest.raises(ValueError, match="regularity_id mismatch"):
        generate.validate(bad)


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_scoring_both_axes_ties_and_direction_comparison(method):
    rows, _, _ = generate.parse_draft_text("perception", SAMPLE_DRAFT, labels={})
    weights = generate.validate(rows)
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
    assert math.isclose(summary["both_directions_correct_rate"], 1.0, rel_tol=1e-9)
    assert summary["control_checks"]["failures"] == []
    assert summary["control_checks"]["grids"]["PC03"]["all_passed"]
    assert "visual_access" in summary["diagnostic_slices"]["queried_property"]
    assert "entailed" in summary["diagnostic_slices"]["inference_strength"]
    assert "1" in summary["diagnostic_slices"]["agent_count"]

    dir_cmp = summary["direction_comparison"]
    assert dir_cmp["matched_regularity_count"] == 1
    assert dir_cmp["matched_regularities"] == ["perc_los_opaque_barrier"]
    assert math.isclose(dir_cmp["by_direction"]["forward"]["accuracy"], 1.0, rel_tol=1e-9)
    assert math.isclose(dir_cmp["by_direction"]["reverse_diagnostic"]["accuracy"], 1.0, rel_tol=1e-9)

    # Deliberate tie on PC03d fails both scoring accuracy and strict 8-of-8 grid pass,
    # and deliberate failure on control PC01b is recorded in control_checks.failures.
    perturbed = [dict(rec) for rec in perfect]
    for rec in perturbed:
        if rec["pair_id"] == "PC03d":
            rec["S21_logp_T1_given_C2"] = -1.0
            rec["S22_logp_T2_given_C2"] = -1.0
        if rec["pair_id"] == "PC01b":
            rec["S11_logp_T1_given_C1"] = -3.0
            rec["S12_logp_T2_given_C1"] = -1.0
            rec["S21_logp_T1_given_C2"] = -1.0
            rec["S22_logp_T2_given_C2"] = -3.0

    bad_summary, _ = report.score(perturbed, rows, weights, scoring_method=method)
    assert bad_summary["ties"] == 1
    assert not bad_summary["control_checks"]["grids"]["PC03"]["all_passed"]
    assert bad_summary["control_checks"]["grids"]["PC03"]["undecided"] == 1
    assert any(f["pair_id"] == "PC01b" for f in bad_summary["control_checks"]["failures"])


def test_review_queue_invalidation_on_text_change():
    rows, _, _ = generate.parse_draft_text("perception", SAMPLE_DRAFT, labels={})
    row = dict(rows[0])
    labels = {
        row["pair_id"]: {
            "pair_id": row["pair_id"],
            "human_grade": "A",
            "human_note": "",
            "agent_grade": "A",
            "second_grade": "",
            "key_match": "yes",
            "Context1": row["Context1"],
            "Target1": row["Target1"],
            "Context2": row["Context2"],
            "Target2": row["Target2"],
            "reason": "",
            "second_note": "",
            "sha256": review_labels.fingerprint(row),
        }
    }
    review_labels.annotate(row, labels)
    assert row["review_status"] == "human_reviewed" and row["review_grade"] == "A"
    row["Context1"] += " Extra."
    review_labels.annotate(row, labels)
    assert row["review_status"] == "needs_new_review" and row["inference_status"] == "unreviewed"


def test_active_compiled_releases_match_drafts_and_manifests():
    fams = generate.active_families()
    if not fams:
        assert generate.declared_pair_count("perception") == 0
        return

    gen_sha = hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest()
    for category in ("all", *fams):
        out_dir = report.release_dir(category)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        rows, weights, pair_bytes = report.load_base_dataset(category)
        assert manifest["pairs"] == len(rows)
        assert manifest["pairs_sha256"] == hashlib.sha256(pair_bytes).hexdigest()
        assert manifest["generator_sha256"] == gen_sha
        expected_rows, _, _, expected_hashes = generate.build(None if category == "all" else category)
        assert rows == expected_rows
        assert manifest["source_drafts_sha256"] == expected_hashes
        assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
