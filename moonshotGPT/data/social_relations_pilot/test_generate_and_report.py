"""Unit tests for the social_relations_pilot catalog, compiler, validator, controls, and scorer."""
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.social_relations_pilot import catalog, controls, generate, report

SAMPLE_DRAFT = """# Familiarity sample draft — v0.1 (10 pairs: 5 core + 5 matched controls; 1 grid)

## Skill 1: `sensory_recognition_and_identity` (6 pairs)

*Plain definition: Tests recognizing a person's face, voice, or handwriting from prior contact.*

### Sub-scenario 1.1: `face_voice_and_name_recognition` (5 pairs)
*Plain goal: Repeated prior contact supports immediate recognition while no prior contact requires asking.*
*Explicit conditions: Shared encounter without prior warning or nametags.*
*Required background: Prior contact enables recognizing familiar people.*
*Strongest alternative: Generic friendliness.*
*Expected invariant: Clause order, name order, tense, and irrelevant details preserve recognition.*

### FM01a (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_office_greeting` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM03a` | `setting=workplace`)
- **C1:** Leo stops by Maya's desk at work. They have shared an office for years.
- **C2:** Leo stops by Maya's desk at work. They have never met each other before.
- **T1:** Maya greets Leo by name.
- **T2:** Maya asks Leo for his name.
- **Notes:** 14w / 14w; 5w / 6w. Baseline recognition contrast.

### FM01b (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM01a`)
- **C1:** They have shared an office for years. Leo stops by Maya's desk at work.
- **C2:** They have never met each other before. Leo stops by Maya's desk at work.
- **T1:** Maya greets Leo by name.
- **T2:** Maya asks Leo for his name.
- **Notes:** 14w / 14w; 5w / 6w. Clause-order control.

### FM01c (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM01a`)
- **C1:** Leo stopped by Maya's desk at work. They had shared an office for years.
- **C2:** Leo stopped by Maya's desk at work. They had never met each other before.
- **T1:** Maya greeted Leo by name.
- **T2:** Maya asked Leo for his name.
- **Notes:** 14w / 14w; 5w / 6w. Past-tense control.

### FM01d (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM01a`)
- **C1:** Carrying a blue folder, Leo stops by Maya's desk at work. They have shared an office for years.
- **C2:** Carrying a blue folder, Leo stops by Maya's desk at work. They have never met each other before.
- **T1:** Maya greets Leo by name.
- **T2:** Maya asks Leo for his name.
- **Notes:** 18w / 18w; 5w / 6w. Irrelevant detail control.

### FM01e (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM01a`)
- **C1:** Leo stops by Maya's desk at work. They have shared an office for years.
- **C2:** Leo stops by Maya's desk at work. They have never met each other before.
- **T1:** Maya says hello to Leo by name.
- **T2:** Maya asks Leo to share his name.
- **Notes:** 14w / 14w; 7w / 7w. Target-synonym control.

### Sub-scenario 1.2: `reverse_recognition_diagnosis` (1 pair)
*Plain goal: Greeting by name without prompt diagnoses prior familiarity.*

### FM03a (`reverse_recognition_diagnosis` | `hana_jude_cafe_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_office_greeting` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM01a` | `setting=shop_cafe`)
- **C1:** At the cafe, Hana greets Jude by name the moment he walks in.
- **C2:** At the cafe, Hana asks Jude for his name when he walks in.
- **T1:** Hana and Jude know each other already.
- **T2:** Hana and Jude are meeting as strangers.
- **Notes:** 13w / 13w; 7w / 7w. Reverse familiarity diagnosis.

## Skill 2: `familiarity_cue_dissociation` (4 pairs)

*Plain definition: Tests cue dissociation via strict 2x2 grids.*

### Sub-scenario 2.1: `familiarity_vs_affiliation` (4 pairs)
*Plain goal: Length of contact governs epistemic knowledge regardless of personal regard.*

### FM10a (`familiarity_vs_affiliation` | `maya_leo_grid_aligned` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FM10b` | `grid=FM10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=fm_fam_vs_aff` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya and Leo have worked together for years and genuinely like each other.
- **C2:** Maya and Leo met for the first time today and strongly dislike each other.
- **T1:** Maya already knows how Leo reacts under pressure.
- **T2:** Maya can only guess how Leo reacts under pressure.
- **Notes:** 13w / 14w; 8w / 9w. Aligned, familiarity first.

### FM10b (`familiarity_vs_affiliation` | `maya_leo_grid_conflicting` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FM10a` | `grid=FM10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=fm_fam_vs_aff` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya and Leo have worked together for years and strongly dislike each other.
- **C2:** Maya and Leo met for the first time today and genuinely like each other.
- **T1:** Maya already knows how Leo reacts under pressure.
- **T2:** Maya can only guess how Leo reacts under pressure.
- **Notes:** 13w / 14w; 8w / 9w. Conflicting, familiarity first.

### FM10c (`familiarity_vs_affiliation` | `maya_leo_grid_aligned` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=FM10a` | `grid=FM10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo genuinely like each other and have worked together for years.
- **C2:** Maya and Leo strongly dislike each other and met for the first time today.
- **T1:** Maya already knows how Leo reacts under pressure.
- **T2:** Maya can only guess how Leo reacts under pressure.
- **Notes:** 13w / 14w; 8w / 9w. Aligned, regard first.

### FM10d (`familiarity_vs_affiliation` | `maya_leo_grid_conflicting` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=FM10b` | `grid=FM10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo strongly dislike each other and have worked together for years.
- **C2:** Maya and Leo genuinely like each other and met for the first time today.
- **T1:** Maya already knows how Leo reacts under pressure.
- **T2:** Maya can only guess how Leo reacts under pressure.
- **Notes:** 13w / 14w; 8w / 9w. Conflicting, regard first.
"""


def test_catalog_invariants_and_leak_checks():
    catalog.validate_catalog()
    assert len(catalog.PLANNED_FAMILIES) == 7
    assert len(catalog.AGENT_NAMES) == 20
    assert len(catalog.ROLE_NOUNS) == 12

    detected = catalog.detect_agents("Maya meets the baker while Leo watches.")
    assert detected == ["Maya", "baker", "Leo"]

    hard_err, soft_warn = catalog.check_predicate_leaks({
        "pair_id": "FM99a",
        "family": "familiarity",
        "queried_property": "familiarity",
        "inference_direction": "reverse_diagnostic",
        "Context1": "Maya and Leo are old friends.",
        "Context2": "Maya and Leo are strangers.",
        "Target1": "Maya and Leo are friends.",
        "Target2": "Maya and Leo are strangers.",
    })
    assert len(hard_err) == 1
    assert soft_warn == []


def test_parse_validate_and_score_sample():
    rows, skill_desc, sub_meta = generate.parse_draft_text("familiarity", SAMPLE_DRAFT, labels={})
    assert len(rows) == 10
    weights = generate.validate(rows)
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)
    assert len(controls.grids(rows)) == 1
    assert "face_voice_and_name_recognition" in sub_meta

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
    for method, (summary, items) in both.items():
        assert len(items) == 10
        assert math.isclose(summary["both_directions_correct_rate"], 1.0)
        assert summary["control_checks"]["grids"]["FM10"]["all_passed"] is True


def test_compiled_release_integrity():
    fams = generate.active_families()
    if not fams:
        pytest.skip("No social_relations families compiled yet")
    for fam in fams:
        rows, weights, _ = report.load_dataset(fam)
        assert len(rows) > 0
        assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)
        manifest = json.loads((generate.ROOT / fam / "generated" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["predicate_leak_warnings"] == []
    rows_all, weights_all, _ = report.load_dataset("all")
    assert len(rows_all) > 0
    assert math.isclose(sum(weights_all.values()), 1.0, rel_tol=1e-9)
