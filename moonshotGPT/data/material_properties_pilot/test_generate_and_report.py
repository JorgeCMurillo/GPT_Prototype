"""Unit tests for the material_properties_pilot catalog, compiler, validator, controls, and scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.material_properties_pilot import controls, generate, report, substances
from data.physical_dynamics_pilot import review_labels


SAMPLE_DRAFT = """# States of matter sample draft — v0.1 (8 pairs: 5 core + 3 matched controls)

## Skill 1: `shape_and_volume_retention` (4 pairs)

*Plain definition: Tests shape and volume retention across states of matter.*

### Sub-scenario 1.1: `liquid_vs_gas_expansion` (2 pairs)
*Plain goal: Liquid pools at the bottom while gas expands throughout a closed container.*

### SM01a (`liquid_vs_gas_expansion` | `glass_box_water_vs_gas` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya releases a small splash of water inside a closed glass box.
- **C2:** Maya releases a small puff of perfume vapor inside a closed glass box.
- **T1:** It stays pooled on the floor.
- **T2:** It spreads to fill every corner.
- **Notes:** 12w / 13w; 6w / 6w. Baseline liquid pooling vs gas expansion.

### SM01b (`liquid_vs_gas_expansion` | `glass_box_water_vs_gas` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM01a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya released a small splash of water inside a closed glass box.
- **C2:** Maya released a small puff of perfume vapor inside a closed glass box.
- **T1:** It stayed pooled on the floor.
- **T2:** It spread to fill every corner.
- **Notes:** 12w / 13w; 6w / 6w. Past-tense matched control of SM01a.

### Sub-scenario 1.2: `compressibility_binding` (2 pairs)
*Plain goal: Sealed gas compresses while sealed liquid resists compression.*

### SM02a (`compressibility_binding` | `syringes_air_vs_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** With both tips plugged, the red syringe holds air and the blue syringe holds water.
- **C2:** With both tips plugged, the blue syringe holds air and the red syringe holds water.
- **T1:** The red plunger presses inward farther.
- **T2:** The blue plunger presses inward farther.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag role swap.

### SM02b (`compressibility_binding` | `syringes_air_vs_water_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** With both tips plugged, the blue syringe holds water and the red syringe holds air.
- **C2:** With both tips plugged, the red syringe holds water and the blue syringe holds air.
- **T1:** The red plunger presses inward farther.
- **T2:** The blue plunger presses inward farther.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of SM02a.

## Skill 2: `states_of_matter_dissociation` (4 pairs)

*Plain definition: Tests state-of-matter behavior against conflicting surface cues.*

### Sub-scenario 2.1: `size_vs_compressibility` (4 pairs)
*Plain goal: Compressibility follows gas vs liquid rather than syringe size.*

### SM03a (`size_vs_compressibility` | `syringe_size_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SM03b` | `grid=SM03` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sealed shut, the large red syringe holds air and the small blue syringe holds water.
- **C2:** Sealed shut, the large blue syringe holds air and the small red syringe holds water.
- **T1:** The red plunger compresses inward.
- **T2:** The blue plunger compresses inward.
- **Notes:** 15w / 15w; 5w / 5w. Aligned cue, correct entity first.

### SM03b (`size_vs_compressibility` | `syringe_size_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SM03a` | `grid=SM03` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sealed shut, the small red syringe holds air and the large blue syringe holds water.
- **C2:** Sealed shut, the small blue syringe holds air and the large red syringe holds water.
- **T1:** The red plunger compresses inward.
- **T2:** The blue plunger compresses inward.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting cue, correct entity first.

### SM03c (`size_vs_compressibility` | `syringe_size_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=SM03a` | `grid=SM03` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sealed shut, the small blue syringe holds water and the large red syringe holds air.
- **C2:** Sealed shut, the small red syringe holds water and the large blue syringe holds air.
- **T1:** The red plunger compresses inward.
- **T2:** The blue plunger compresses inward.
- **Notes:** 15w / 15w; 5w / 5w. Aligned cue, correct entity second.

### SM03d (`size_vs_compressibility` | `syringe_size_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=SM03b` | `grid=SM03` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sealed shut, the large blue syringe holds water and the small red syringe holds air.
- **C2:** Sealed shut, the large red syringe holds water and the small blue syringe holds air.
- **T1:** The red plunger compresses inward.
- **T2:** The blue plunger compresses inward.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting cue, correct entity second.
"""


def test_substance_catalog_invariants_and_detection():
    substances.validate_catalog()
    assert len(substances.SUBSTANCE_SUBCATEGORIES) == 14
    assert len(substances.ALL_SUBSTANCES) == 111
    for subcat, items in substances.SUBSTANCE_SUBCATEGORIES.items():
        assert len(items) >= substances.MIN_PER_SUBCATEGORY, subcat
    assert "carbon dioxide" in substances.ALL_SUBSTANCES
    assert "helium" in substances.ALL_SUBSTANCES

    # Longest-match prefers multi-word canonical entries over shorter roots.
    found = substances.detect_substances(
        "She wipes muddy water off chalk dust using a paper towel and a cotton ball."
    )
    assert found == ["muddy water", "chalk dust", "paper towel", "cotton ball"]


def test_parse_validate_weights_and_grids():
    rows, sk_desc, _ = generate.parse_draft_text("states_of_matter_and_compressibility", SAMPLE_DRAFT, labels={})
    assert len(rows) == 8
    assert set(sk_desc) == {"shape_and_volume_retention", "states_of_matter_dissociation"}
    weights = generate.validate(rows)
    assert math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9)

    # Equal skill weights (1/2 each) and equal sub-scenarios within Skill 1 (1/4 each).
    s1 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "shape_and_volume_retention")
    s2 = math.fsum(weights[r["pair_id"]] for r in rows if r["skill_id"] == "states_of_matter_dissociation")
    assert math.isclose(s1, 0.5, rel_tol=1e-9)
    assert math.isclose(s2, 0.5, rel_tol=1e-9)
    assert math.isclose(weights["SM01a"] + weights["SM01b"], 0.25, rel_tol=1e-9)
    assert math.isclose(weights["SM02a"] + weights["SM02b"], 0.25, rel_tol=1e-9)

    # First-mention heuristic gets exactly 4 of 8 judgments on the 2x2 grid.
    grid_rows = controls.grids(rows)["SM03"]
    first_decisions = {
        r["pair_id"]: tuple(1 if controls.first_label(r, j) else -1 for j in ("1", "2"))
        for r in grid_rows
    }
    res = controls.grid_results(grid_rows, first_decisions)["SM03"]
    assert res["correct"] == 4 and res["wrong"] == 4 and not res["all_passed"]

    # Recurring prop, actor, and opener tracker excludes canonical substances.
    props = generate.prop_inventory(rows, core_only=True)
    assert props["props"]["box"] == 1
    assert props["props"]["syringe"] == 3
    assert "water" not in props["props"] and "perfume" not in props["props"]
    assert props["actors"]["maya"] == 1
    assert props["context_openers"]["sealed"] == 2


def test_validator_rejects_constraint_violations():
    rows, _, _ = generate.parse_draft_text("states_of_matter_and_compressibility", SAMPLE_DRAFT, labels={})

    # Digit rejection (e.g., CO2 instead of carbon dioxide)
    bad = [dict(r) for r in rows]
    bad[0]["Context2"] = "Maya releases a small puff of CO2 inside a closed glass box."
    bad[0]["context2_words"] = len(bad[0]["Context2"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 6w / 6w. Bad."
    with pytest.raises(ValueError, match="digit"):
        generate.validate(bad)

    # Forbidden word ("identical")
    bad = [dict(r) for r in rows]
    bad[0]["Context1"] = "Maya releases a small splash of water inside an identical box."
    bad[0]["context1_words"] = len(bad[0]["Context1"].split())
    bad[0]["review_note"] = f"{bad[0]['context1_words']}w / {bad[0]['context2_words']}w; 6w / 6w. Bad."
    with pytest.raises(ValueError, match="forbidden word"):
        generate.validate(bad)

    # Missing matter_class
    bad = [dict(r) for r in rows]
    del bad[0]["matter_class"]
    with pytest.raises(ValueError, match="matter_class"):
        generate.validate(bad)

    # Broken role_swap word bag
    bad = [dict(r) for r in rows]
    bad[2]["Context2"] = "With both tips plugged, the blue syringe holds air and the green syringe holds water."
    with pytest.raises(ValueError, match="word-bag"):
        generate.validate(bad)


@pytest.mark.parametrize("method", report.SCORING_METHODS)
def test_hierarchical_scoring_and_diagnostic_slices(method):
    rows, _, _ = generate.parse_draft_text("states_of_matter_and_compressibility", SAMPLE_DRAFT, labels={})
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
    assert summary["control_checks"]["grids"]["SM03"]["all_passed"]
    assert "cross_class" in summary["diagnostic_slices"]["matter_class"]
    assert "named_substance" in summary["diagnostic_slices"]["material_evidence"]
    assert "household" in summary["diagnostic_slices"]["setting"]


def test_review_queue_invalidation_on_text_change():
    rows, _, _ = generate.parse_draft_text("states_of_matter_and_compressibility", SAMPLE_DRAFT, labels={})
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
        # Scaffolded state before pairs are authored: verify header parses cleanly.
        assert generate.declared_pair_count("states_of_matter_and_compressibility") == 0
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
