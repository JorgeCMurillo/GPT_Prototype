"""Unit tests for the social_interactions_pilot catalog, compiler, validator, controls, and scorer."""
import json
import math
import re
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.social_interactions_pilot import catalog, controls, generate, report

SAMPLE_DRAFT = """# Threats and incentives sample draft — v0.1 (10 pairs: 5 core + 5 matched controls; 1 grid)

## Skill 1: `threatening_and_warning` (6 pairs)

*Plain definition: Distinguishes speaker-imposed threats from warnings about independent hazards.*

### Sub-scenario 1.1: `speaker_vs_external_source` (5 pairs)
*Plain goal: Same possible loss, vary whether the speaker or an outside hazard causes it.*
*Explicit conditions: Strictly two named people; inanimate outside hazard.*
*Required background: Self-imposed harm is a threat; outside danger is a warning.*
*Strongest alternative: Mapping any negative outcome word directly to threat.*
*Expected invariant: Tense, target paraphrases, irrelevant details, and role swaps preserve judgments.*

### TI01a (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_wall_mirror` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03a` | `setting=street_transit`)
- **C1:** Maya tells Leo, "If you park by that wall, falling bricks will smash the mirror."
- **C2:** Maya tells Leo, "If you park by that wall, I will smash the mirror."
- **T1:** Maya is warning Leo about a falling-brick danger.
- **T2:** Maya threatens to smash Leo's mirror.
- **Notes:** 15w / 14w; 8w / 6w. Baseline warning vs threat contrast.

### TI01b (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI01a`)
- **C1:** Maya told Leo, "If you parked by that wall, falling bricks would smash the mirror."
- **C2:** Maya told Leo, "If you parked by that wall, I would smash the mirror."
- **T1:** Maya warned Leo about a falling-brick danger.
- **T2:** Maya threatened to smash Leo's mirror.
- **Notes:** 15w / 14w; 7w / 6w. Past-tense control.

### TI01c (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI01a`)
- **C1:** Holding keys, Maya tells Leo, "If you park by that wall, falling bricks will smash the mirror."
- **C2:** Holding keys, Maya tells Leo, "If you park by that wall, I will smash the mirror."
- **T1:** Maya is warning Leo about a falling-brick danger.
- **T2:** Maya threatens to smash Leo's mirror.
- **Notes:** 17w / 16w; 8w / 6w. Irrelevant detail control.

### TI01d (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI01a`)
- **C1:** Maya tells Leo, "If you park by that wall, falling bricks will smash the mirror."
- **C2:** Maya tells Leo, "If you park by that wall, I will smash the mirror."
- **T1:** Maya alerts Leo to a brick hazard.
- **T2:** Maya issues a threat to Leo's mirror.
- **Notes:** 15w / 14w; 7w / 7w. Target-synonym control.

### TI01e (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=TI01a`)
- **C1:** Leo tells Maya, "If you park by that wall, falling bricks will smash the mirror."
- **C2:** Leo tells Maya, "If you park by that wall, I will smash the mirror."
- **T1:** Leo is warning Maya about a falling-brick danger.
- **T2:** Leo threatens to smash Maya's mirror.
- **Notes:** 15w / 14w; 8w / 6w. Role-swap control preserving exact word bags.

### Sub-scenario 1.2: `threat_vs_warning_reverse` (1 pair)
*Plain goal: Recover harm source from whether the speaker warned or threatened.*

### TI03a (`threat_vs_warning_reverse` | `maya_leo_wall_mirror_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_src_wall_mirror` | `queried_property=harm_source_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI01a` | `setting=street_transit`)
- **C1:** Parking beside the wall risked a smashed mirror, and Maya warned Leo about that risk.
- **C2:** Parking beside the wall risked a smashed mirror, and Maya threatened Leo with that harm.
- **T1:** Maya said falling bricks would smash the mirror.
- **T2:** Maya said Maya would smash the mirror.
- **Notes:** 15w / 15w; 8w / 7w. Reverse source recovery.

## Skill 2: `threat_cue_dissociation` (4 pairs)

*Plain definition: Dissociates causal source from conversational tone via a strict 2x2 grid.*

### Sub-scenario 2.1: `threat_vs_manner_tone` (4 pairs)
*Plain goal: Causal source overrides friendly vs harsh tone, invariant to clause order.*

### TI10a (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TI10b` | `grid=TI10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ti_tone_vs_banner_threat` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=shop_cafe`)
- **C1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a harsh voice.
- **C2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a friendly voice.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Aligned, content first.

### TI10b (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TI10a` | `grid=TI10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ti_tone_vs_banner_threat` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a friendly voice.
- **C2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a harsh voice.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Conflicting, content first.

### TI10c (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | `source_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=TI10a` | `grid=TI10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora speaks in a harsh voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.
- **C2:** Nora speaks in a friendly voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Aligned, tone first.

### TI10d (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | `source_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=TI10b` | `grid=TI10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Nora speaks in a friendly voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.
- **C2:** Nora speaks in a harsh voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Conflicting, tone first.
"""


def test_catalog_invariants_and_leak_checks():
    catalog.validate_catalog()
    assert len(catalog.PLANNED_FAMILIES) == 4
    assert len(catalog.AGENT_NAMES) == 20
    assert catalog.detect_agents("Maya informs Leo while Maya speaks.") == ["Maya", "Leo"]

    hard_err, _ = catalog.check_predicate_leaks({
        "pair_id": "TI99a",
        "family": "threats_and_incentives",
        "inference_direction": "forward",
        "Context1": "Maya threatens Leo over the gate.",
        "Context2": "Maya warns Leo about the gate.",
        "Target1": "Maya is threatening Leo.",
        "Target2": "Maya is warning Leo.",
    })
    assert len(hard_err) == 1


def test_parse_validate_and_score_sample():
    rows, _, sub_meta = generate.parse_draft_text("threats_and_incentives", SAMPLE_DRAFT, labels={})
    assert len(rows) == 10
    weights = generate.validate(rows)
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)
    assert len(controls.grids(rows)) == 1
    assert "speaker_vs_external_source" in sub_meta

    records = [
        {
            "pair_id": r["pair_id"],
            "S11_logp_T1_given_C1": -1.0,
            "S12_logp_T2_given_C1": -3.0,
            "S21_logp_T1_given_C2": -3.0,
            "S22_logp_T2_given_C2": -1.0,
        }
        for r in rows
    ]
    both = report.score_both_axes(records, rows, weights)
    for _, (summary, items) in both.items():
        assert len(items) == 10
        assert math.isclose(summary["both_directions_correct_rate"], 1.0)
        assert math.isclose(summary["substantive_skills_only"]["both_directions_correct_rate"], 1.0)
        assert summary["direction_comparison"]["matched_regularity_count"] == 1
        assert summary["control_checks"]["grids"]["TI10"]["all_passed"] is True


def test_compiled_release_integrity():
    fams = generate.active_families()
    if not fams:
        pytest.skip("No social_interactions families compiled yet")
    assert set(fams) == set(catalog.PLANNED_FAMILIES)
    for fam in fams:
        rows, weights, _ = report.load_dataset(fam)
        assert len(rows) > 0
        assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)
        manifest = json.loads((generate.ROOT / fam / "generated" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["predicate_leak_warnings"] == []
    rows_all, weights_all, _ = report.load_dataset("all")
    assert len(rows_all) == 481
    assert len(controls.grids(rows_all)) == 9
    assert math.isclose(sum(weights_all.values()), 1.0, rel_tol=1e-9)

    perfect = [
        {
            "pair_id": r["pair_id"],
            "S11_logp_T1_given_C1": -1.0,
            "S12_logp_T2_given_C1": -3.0,
            "S21_logp_T1_given_C2": -3.0,
            "S22_logp_T2_given_C2": -1.0,
        }
        for r in rows_all
    ]
    both = report.score_both_axes(perfect, rows_all, weights_all)
    for _, (summary, items) in both.items():
        assert len(items) == len(rows_all)
        assert math.isclose(summary["both_directions_correct_rate"], 1.0)
        assert math.isclose(summary["substantive_skills_only"]["both_directions_correct_rate"], 1.0)
        assert summary["direction_comparison"]["matched_regularity_count"] == 80
        assert all(g["all_passed"] for g in summary["control_checks"]["grids"].values())


def test_role_swaps_exchange_only_participant_names():
    rows, _, _ = report.load_dataset("all")
    core = {r["pair_id"]: r for r in rows if not r.get("control")}
    for family in catalog.PLANNED_FAMILIES:
        swaps = [r for r in rows if r["family"] == family and r.get("control") == "role_swap"]
        assert len(swaps) == 2
        assert len({r["parent_pair_id"] for r in swaps}) == 2
        for row in swaps:
            parent = core[row["parent_pair_id"]]
            first, second = parent["agents_detected"]
            exchange = {first: second, second: first}
            for field in ("Context1", "Context2", "Target1", "Target2"):
                expected = re.sub(r"\b\w+\b", lambda m: exchange.get(m[0], m[0]), parent[field])
                assert row[field] == expected, (row["pair_id"], field)
