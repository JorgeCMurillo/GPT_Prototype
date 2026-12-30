"""Unit tests for the material_dynamics_pilot catalog, compiler, validator, controls, and scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.material_dynamics_pilot import controls, generate, report, substances
from data.physical_dynamics_pilot import review_labels


SAMPLE_DRAFT = """# Flow, pouring, and clogging sample draft — v0.1 (8 pairs: 4 core + 4 matched controls)

## Skill 1: `liquid_viscosity_and_flow_rate` (4 pairs)

*Plain definition: Tests pouring, dripping, and draining speed across liquids of different viscosity.*

### Sub-scenario 1.1: `pouring_from_tilted_vessels` (2 pairs)
*Plain goal: Runny liquid pours out quickly while thick viscous liquid streams out slowly.*

### FP01a (`pouring_from_tilted_vessels` | `pitcher_water_vs_honey_pour` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya tilts a glass pitcher filled with water over an empty bowl.
- **C2:** Maya tilts a glass pitcher filled with honey over an empty bowl.
- **T1:** The liquid streams out quickly.
- **T2:** The liquid creeps out slowly.
- **Notes:** 12w / 12w; 5w / 5w. Baseline runny vs viscous pour.

### FP01b (`pouring_from_tilted_vessels` | `pitcher_water_vs_honey_pour` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FP01a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya tilted a glass pitcher filled with water over an empty bowl.
- **C2:** Maya tilted a glass pitcher filled with honey over an empty bowl.
- **T1:** The liquid streamed out quickly.
- **T2:** The liquid crept out slowly.
- **Notes:** 12w / 12w; 5w / 5w. Past-tense matched control of FP01a.

### Sub-scenario 1.2: `draining_and_dripping_binding` (2 pairs)
*Plain goal: Thin liquid drains rapidly through a funnel while thick syrup drains slowly.*

### FP02a (`draining_and_dripping_binding` | `funnels_water_vs_honey_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two jars, the left funnel holds water and the right funnel holds honey.
- **C2:** Over two jars, the right funnel holds water and the left funnel holds honey.
- **T1:** The left funnel empties first.
- **T2:** The right funnel empties first.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag role swap.

### FP02b (`draining_and_dripping_binding` | `funnels_water_vs_honey_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP02a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two jars, the right funnel holds honey and the left funnel holds water.
- **C2:** Over two jars, the left funnel holds honey and the right funnel holds water.
- **T1:** The left funnel empties first.
- **T2:** The right funnel empties first.
- **Notes:** 14w / 14w; 5w / 5w. Strict mention-order twin of FP02a.

## Skill 2: `flow_and_clogging_dissociation` (4 pairs)

*Plain definition: Tests fluid flow physics against conflicting surface cues.*

### Sub-scenario 2.1: `spout_width_vs_viscosity` (4 pairs)
*Plain goal: Flow speed follows liquid viscosity rather than cup width.*

### FP03a (`spout_width_vs_viscosity` | `cup_width_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FP03b` | `grid=FP03` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the wide left cup holds black coffee and the narrow right cup holds corn syrup.
- **C2:** Tilted equally, the wide right cup holds black coffee and the narrow left cup holds corn syrup.
- **T1:** The left cup drains faster.
- **T2:** The right cup drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Aligned cue, correct entity first.

### FP03b (`spout_width_vs_viscosity` | `cup_width_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FP03a` | `grid=FP03` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the narrow left cup holds black coffee and the wide right cup holds corn syrup.
- **C2:** Tilted equally, the narrow right cup holds black coffee and the wide left cup holds corn syrup.
- **T1:** The left cup drains faster.
- **T2:** The right cup drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Conflicting cue, correct entity first.

### FP03c (`spout_width_vs_viscosity` | `cup_width_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=FP03a` | `grid=FP03` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the narrow right cup holds corn syrup and the wide left cup holds black coffee.
- **C2:** Tilted equally, the narrow left cup holds corn syrup and the wide right cup holds black coffee.
- **T1:** The left cup drains faster.
- **T2:** The right cup drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Aligned cue, correct entity second.

### FP03d (`spout_width_vs_viscosity` | `cup_width_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=FP03b` | `grid=FP03` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the wide right cup holds corn syrup and the narrow left cup holds black coffee.
- **C2:** Tilted equally, the wide left cup holds corn syrup and the narrow right cup holds black coffee.
- **T1:** The left cup drains faster.
- **T2:** The right cup drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Conflicting cue, correct entity second.
"""


def test_substance_catalog_invariants_and_detection():
    substances.validate_catalog()
    assert len(substances.SUBSTANCE_SUBCATEGORIES) == 23
    assert len(substances.ALL_SUBSTANCES) == 177
    for subcat, items in substances.SUBSTANCE_SUBCATEGORIES.items():
        assert len(items) >= substances.MIN_PER_SUBCATEGORY, subcat
    assert "black coffee" in substances.ALL_SUBSTANCES
    assert "corn syrup" in substances.ALL_SUBSTANCES
    assert "brown sugar" in substances.ALL_SUBSTANCES
    assert "olive oil" in substances.ALL_SUBSTANCES
    assert "chocolate" in substances.ALL_SUBSTANCES
    assert "candle wax" in substances.ALL_SUBSTANCES
    assert "white glue" in substances.ALL_SUBSTANCES
    assert "play dough" in substances.ALL_SUBSTANCES
    assert "mud" in substances.ALL_SUBSTANCES
    assert "caulk" in substances.ALL_SUBSTANCES
    assert "stainless steel" in substances.ALL_SUBSTANCES
    assert "cast iron" in substances.ALL_SUBSTANCES
    assert "epoxy" in substances.ALL_SUBSTANCES
    assert "porcelain" in substances.ALL_SUBSTANCES
    assert "gasoline" in substances.ALL_SUBSTANCES
    assert "lamp oil" in substances.ALL_SUBSTANCES
    assert "acetone" in substances.ALL_SUBSTANCES
    assert "mineral spirits" in substances.ALL_SUBSTANCES

    found = substances.detect_substances(
        "She pours gasoline, lamp oil, acetone, and mineral spirits past stainless steel, cast iron, pine wood, porcelain, fiberglass, epoxy, black coffee, muddy water, olive oil, brown sugar, mineral oil, paint thinner, chocolate, candle wax, white glue, play dough, mud, caulk, and a paper towel."
    )
    assert found == [
        "gasoline", "lamp oil", "acetone", "mineral spirits",
        "stainless steel", "cast iron", "pine wood", "porcelain", "fiberglass", "epoxy",
        "black coffee", "muddy water", "olive oil", "brown sugar", "mineral oil", "paint thinner",
        "chocolate", "candle wax", "white glue", "play dough", "mud", "caulk", "paper towel"
    ]


def test_parse_validate_weights_and_grids():
    rows, sk_desc, _ = generate.parse_draft_text("flow_pouring_and_clogging", SAMPLE_DRAFT, labels={})
    assert len(rows) == 8
    assert set(sk_desc) == {"liquid_viscosity_and_flow_rate", "flow_and_clogging_dissociation"}
    weights = generate.validate(rows)
    assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9)

    s1 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "liquid_viscosity_and_flow_rate")
    s2 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "flow_and_clogging_dissociation")
    assert math.isclose(s1, 0.5, rel_tol=1e-9)
    assert math.isclose(s2, 0.5, rel_tol=1e-9)
    assert math.isclose(weights["FP01a"] + weights["FP01b"], 0.25, rel_tol=1e-9)
    assert math.isclose(weights["FP02a"] + weights["FP02b"], 0.25, rel_tol=1e-9)

    grid_rows = controls.grids(rows)["FP03"]
    first_decisions = {
        r["pair_id"]: tuple(1 if controls.first_label(r, j) else -1 for j in ("1", "2"))
        for r in grid_rows
    }
    res = controls.grid_results(grid_rows, first_decisions)["FP03"]
    assert res["correct"] == 4 and res["wrong"] == 4 and not res["all_passed"]

    props = generate.prop_inventory(rows, core_only=True)
    assert props["props"]["pitcher"] == 1
    assert props["props"]["bowl"] == 1
    assert props["props"]["funnel"] == 1
    assert props["props"]["cup"] == 2
    assert "water" not in props["props"] and "glass" not in props["props"]
    assert props["actors"]["maya"] == 1
    assert props["context_openers"]["tilted"] == 2


def test_validator_rejects_constraint_violations():
    rows, _, _ = generate.parse_draft_text("flow_pouring_and_clogging", SAMPLE_DRAFT, labels={})

    # Digit rejection
    bad = [dict(r) for r in rows]
    bad[0]["Context2"] = "Maya tilts 2 glass pitchers filled with honey over an empty bowl."
    bad[0]["context2_words"] = len(bad[0]["Context2"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    with pytest.raises(ValueError, match="digit"):
        generate.validate(bad)

    # Forbidden word ("identical")
    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Maya tilts an identical glass pitcher filled with water over an empty bowl."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 5w / 5w. Bad."
    with pytest.raises(ValueError, match="forbidden word"):
        generate.validate(bad)

    # Missing matter_class
    bad = [dict(r) for r in rows]
    del bad[0]["matter_class"]
    with pytest.raises(ValueError, match="matter_class"):
        generate.validate(bad)

    # Broken role_swap word bag
    bad = [dict(r) for r in rows]
    bad[2]["Context2"] = "Over two jars, the right funnel holds water and the middle funnel holds honey."
    with pytest.raises(ValueError, match="word-bag"):
        generate.validate(bad)

    # Negated target paired with negation in context
    bad = [dict(r) for r in rows]
    parent = dict(bad[0])
    parent["Context1"] = "Maya tilts a glass pitcher without water over an empty bowl."
    parent["context1_words"] = len(parent["Context1"].split())
    parent["review_note"] = f"{parent['context1_words']}w / {parent['context2_words']}w; 5w / 5w. Bad."
    neg_ctrl = dict(bad[1])
    neg_ctrl["control"] = "target_form"
    neg_ctrl["target_form"] = "negated"
    neg_ctrl["Context1"] = parent["Context1"]
    neg_ctrl["Context2"] = parent["Context2"]
    neg_ctrl["context1_words"] = parent["context1_words"]
    neg_ctrl["context2_words"] = parent["context2_words"]
    neg_ctrl["review_note"] = parent["review_note"]
    bad[0] = parent
    bad[1] = neg_ctrl
    with pytest.raises(ValueError, match="negated target"):
        generate.validate(bad)


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_hierarchical_scoring_and_diagnostic_slices(method):
    rows, _, _ = generate.parse_draft_text("flow_pouring_and_clogging", SAMPLE_DRAFT, labels={})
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
    assert summary["control_checks"]["failures"] == []
    assert summary["control_checks"]["grids"]["FP03"]["all_passed"]
    assert "liquid" in summary["diagnostic_slices"]["matter_class"]
    assert "named_substance" in summary["diagnostic_slices"]["material_evidence"]
    assert "household" in summary["diagnostic_slices"]["setting"]


def test_review_queue_invalidation_on_text_change():
    rows, _, _ = generate.parse_draft_text("flow_pouring_and_clogging", SAMPLE_DRAFT, labels={})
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
        assert generate.declared_pair_count("flow_pouring_and_clogging") == 0
        return

    gen_sha = hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest()
    for category in ("all", *fams):
        out_dir = report.release_dir(category)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        rows, weights, pair_bytes = report.load_base_dataset(category)
        assert manifest["pairs"] == len(rows)
        assert manifest["pairs_sha256"] == hashlib.sha256(pair_bytes).hexdigest()
        assert manifest["generator_sha256"] == gen_sha
        expected_rows, _, expected_hashes = generate.build(None if category == "all" else category)
        assert rows == expected_rows
        assert manifest["source_drafts_sha256"] == expected_hashes
        assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
