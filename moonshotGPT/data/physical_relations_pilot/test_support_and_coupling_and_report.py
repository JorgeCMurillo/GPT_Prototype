"""Tests for the support_and_coupling generator, physical rules, controls, and hierarchical reporting."""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from data.physical_relations_pilot import report
from data.physical_relations_pilot.support_and_coupling import generate
from data.physical_relations_pilot.test_fit_and_report import make_scores


class SupportAndCouplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.weights, cls.pair_bytes = report.load_base_dataset("support_and_coupling")
        cls.by_id = {r["pair_id"]: r for r in cls.rows}

    def test_generated_artifacts_hashes_and_counts_are_in_sync(self):
        built = generate.build()
        self.assertEqual(built, self.rows)
        self.assertEqual(len(self.rows), 253)
        self.assertEqual(len({r["family"] for r in self.rows}), 4)
        self.assertEqual(len({r["skill_id"] for r in self.rows}), 13)
        self.assertEqual(len({r["subscenario_id"] for r in self.rows}), 40)
        self.assertEqual(len({r["scenario_group_id"] for r in self.rows}), 97)

        manifest = json.loads((generate.OUT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], generate.VERSION)
        self.assertEqual(manifest["pairs"], 253)
        self.assertEqual(manifest["subscenarios"], 40)
        self.assertEqual(manifest["scenarios"], 97)
        self.assertEqual(manifest["pairs_sha256"], hashlib.sha256(self.pair_bytes).hexdigest())
        self.assertEqual(
            manifest["generator_sha256"],
            hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest(),
        )
        self.assertEqual(generate.render_review(self.rows), (generate.OUT / "review.md").read_text(encoding="utf-8"))

        inv = manifest["lexicon_inventory"]
        self.assertGreaterEqual(inv["unique_agents_total"], 10)
        self.assertGreaterEqual(inv["unique_entities_total"], 180)
        self.assertEqual(set(inv["by_family"]), set(generate.VALID_FAMILIES))
        self.assertTrue(all(r["inference_status"] == "entailed" for r in self.rows))

    def test_surface_swaps_negations_and_entity_tracking(self):
        self.assertEqual(sum(r["ContextDiff"] == "variable swap" for r in self.rows), 126)
        self.assertEqual(sum(r["ContextDiff"] == "negation" for r in self.rows), 16)
        self.assertEqual(sum(r["TargetDiff"] == "variable swap" for r in self.rows), 104)
        self.assertEqual(sum(r["target_template_id"] == "exact_target_swap" for r in self.rows), 52)
        self.assertEqual(sum(r["target_template_id"] == "entity_selection" for r in self.rows), 52)
        self.assertEqual(sum(r["target_template_id"] == "negated_outcome" for r in self.rows), 16)

        for row in self.rows:
            self.assertLessEqual(max(row["context1_words"], row["context2_words"]), 20)
            self.assertLessEqual(abs(row["context1_words"] - row["context2_words"]), 2)
            self.assertLessEqual(max(row["target1_words"], row["target2_words"]), 12)
            self.assertLessEqual(abs(row["target1_words"] - row["target2_words"]), 2)
            self.assertIsInstance(row["gold1"]["evidence"].get("entities"), dict)
            self.assertTrue(row["gold1"]["evidence"]["entities"])
            self.assertEqual(row["gold1"]["evidence"]["entities"], row["gold2"]["evidence"]["entities"])
            if row["ContextDiff"] == "variable swap":
                self.assertEqual(
                    generate.normalized_word_bag(row["Context1"]),
                    generate.normalized_word_bag(row["Context2"]),
                    row["pair_id"],
                )
            if row["target_template_id"] == "exact_target_swap":
                self.assertEqual(
                    generate.normalized_word_bag(row["Target1"]),
                    generate.normalized_word_bag(row["Target2"]),
                    row["pair_id"],
                )

    def test_support_and_attachment_wording(self):
        previous = report.read_records((generate.ROOT / "archive/v0_2/pairs.jsonl").read_bytes())
        self.assertEqual(report.hierarchical_weights(previous), self.weights)
        v03 = report.read_records((generate.ROOT / "archive/v0_3/pairs.jsonl").read_bytes())
        by_id = {r["pair_id"]: r for r in v03}
        changed = set()
        for old in previous:
            pid = old["pair_id"]
            current = by_id[pid]
            if any(old[f"Context{j}"] != current[f"Context{j}"] for j in (1, 2)):
                changed.add(pid)
            for key in old.keys() - {"version", "Context1", "Context2", "context1_words",
                                     "context2_words", "review_note"}:
                self.assertEqual(current[key], old[key], (pid, key))
        self.assertEqual(changed, {"G06f", "A01b", "A01g"})
        for field in ("Context1", "Context2"):
            base = by_id["G06a"][field]
            self.assertEqual(by_id["G06f"][field],
                             base.replace("removes the red box", "pulls the red box clear"))
            active = by_id["A01b"][field]
            self.assertIn("taped together" if field == "Context1" else "merely touching", active)
            self.assertEqual(by_id["A01g"][field],
                             active.replace("Sam drags the poster away", "The poster is dragged away by Sam"))

    def test_brick_and_tabletop_wording(self):
        previous = report.read_records((generate.ROOT / "archive/v0_3/pairs.jsonl").read_bytes())
        self.assertEqual(report.hierarchical_weights(previous), self.weights)
        v04 = report.read_records((generate.ROOT / "archive/v0_4/pairs.jsonl").read_bytes())
        by_id = {r["pair_id"]: r for r in v04}
        bricks = {"G06a", "G06d", "G06f"}
        tabletops = {"B06a", "B06c", "B06e", "B06f"}
        for old in previous:
            pid = old["pair_id"]
            row = by_id[pid]
            allowed = {"version"}
            if pid in bricks | tabletops:
                allowed.update(("Context1", "Context2", "context1_words", "context2_words",
                                "review_note", "annotation_note", "gold1", "gold2"))
                for key in ("gold1", "gold2"):
                    self.assertEqual(row[key]["correct_target"], old[key]["correct_target"])
            if pid in bricks:
                for field, support, side in (("Context1", "box", "step"), ("Context2", "step", "box")):
                    base = by_id["G06a"][field]
                    self.assertIn(f"on the {support}, touching the side of the {side}", base)
                    if pid == "G06f":
                        base = base.replace("removes the box", "pulls the box clear")
                    self.assertEqual(row[field], base)
            if pid in tabletops:
                allowed.update(("Target1", "Target2"))
                self.assertIn("tabletop rests freely on a narrow center post", row["Context1"])
                self.assertIn("at the center", row["Context1"])
                self.assertEqual(row["Context1"].replace("at the center", "at the edge"), row["Context2"])
                for key in ("Target1", "Target2"):
                    self.assertIn("tabletop", row[key])
            for key in old.keys() - allowed:
                self.assertEqual(row[key], old[key], (pid, key))

    def test_tile_and_tray_wording(self):
        previous = report.read_records((generate.ROOT / "archive/v0_4/pairs.jsonl").read_bytes())
        self.assertEqual(report.hierarchical_weights(previous), self.weights)
        tiles = {"A01a", "A01d", "A01h"}
        trays = {"G02a", "G02b", "G02c", "G02d", "G02e"}
        for old in previous:
            pid = old["pair_id"]
            row = self.by_id[pid]
            allowed = {"version"}
            if pid in tiles | trays:
                allowed.update(("Context1", "Context2", "context1_words", "context2_words",
                                "review_note", "annotation_note"))
            if pid in tiles:
                for field in ("Context1", "Context2"):
                    base = self.by_id["A01a"][field]
                    self.assertTrue(base.startswith("On a table, "))
                    self.assertIn("firmly glued" if field == "Context1" else "merely touch", base)
                    self.assertEqual(row[field], base.replace("glued", "bonded") if pid == "A01d" else base)
            if pid in trays:
                for j in ("1", "2"):
                    self.assertIn("smooth, flat trays", row["Context" + j])
                    self.assertNotIn("rim", row["Context" + j])
                    key = "gold" + j
                    allowed.add(key)
                    expected = copy.deepcopy(old[key])
                    expected["evidence"]["flat_trays"] = True
                    self.assertEqual(row[key], expected)
            if pid in {"A01h", "G02a"}:
                allowed.update(("Target2", "target2_words"))
                self.assertEqual(row["Target2"], "The blue tile stays on the table." if pid == "A01h"
                                 else "The brass tray stays in place.")
            for key in old.keys() - allowed:
                self.assertEqual(row[key], old[key], (pid, key))
        for first, second in (("G02a", "G02d"), ("G02b", "G02e")):
            for field in ("Context1", "Context2"):
                self.assertEqual(self.by_id[first][field], self.by_id[second][field])

    def test_reversals_preserve_facts_and_scene_weights(self):
        archive = generate.ROOT / "archive/v0_1/pairs.jsonl"
        previous = report.read_records(archive.read_bytes())
        before = report.hierarchical_weights(previous)
        originals = {r["pair_id"]: r for r in previous}
        selected = {pid for pid,r in originals.items() if " while " in r["Target1"] and " while " in r["Target2"]}
        self.assertEqual(selected, set(generate.CLAUSE_SOURCES))
        self.assertEqual(len({originals[pid]["scenario_group_id"] for pid in selected}), 13)
        v02 = report.read_records((generate.ROOT / "archive/v0_2/pairs.jsonl").read_bytes())
        after_reversals = {row["pair_id"]: row for row in v02}
        for pid, old in originals.items():
            for k in ("Context1", "Context2", "Target1", "Target2", "gold1", "gold2"):
                self.assertEqual(after_reversals[pid][k], old[k])
        for pid in selected:
            orig, rev = self.by_id[pid], self.by_id[pid+"_rev"]
            self.assertEqual(rev["source_pair_id"], pid)
            self.assertIn(rev["pair_id"], orig["matched_pair_ids"])
            self.assertEqual(self.weights[pid], self.weights[rev["pair_id"]])
            for k in ("Context1","Context2","gold1","gold2","scenario_group_id","contrast_design_id"):
                self.assertEqual(orig[k], rev[k])
            for key in ("Target1", "Target2"):
                self.assertEqual(orig[key], generate.reverse_outcomes(rev[key]))
                self.assertEqual(generate.normalized_word_bag(orig[key]), generate.normalized_word_bag(rev[key]))
        self.assertEqual(self.by_id["B04a_rev"]["Target1"], "Cora's end rises while Eli's end tilts down.")
        for scene in generate.SCENES:
            self.assertAlmostEqual(
                sum(before[r["pair_id"]] for r in previous if r["scenario_group_id"] == scene),
                sum(self.weights[r["pair_id"]] for r in self.rows if r["scenario_group_id"] == scene))
        bad = dict(self.by_id["B07a_rev"], Target1=self.by_id["B07a"]["Target1"])
        with self.assertRaisesRegex(ValueError, "clause order"):
            generate.validate([self.by_id["B07a"], bad])

    def test_validator_rejects_constraint_and_metadata_violations(self):
        bad_cases = [
            ("context_word_cap", dict(self.rows[0], Context1="word " * 21, context1_words=21)),
            ("bare_loose", dict(self.rows[0], Context1="Sam sets a loose red book on the blue book, then lifts it.", context1_words=12)),
            ("digits", dict(self.rows[0], Context1="Sam sets 2 red books on the blue book, then lifts the blue book.", context1_words=13)),
            ("context_varswap_bag", dict(self.by_id["G01a"], Context2="Sam sets a green book on the red book, then lifts the blue book level.", context2_words=15)),
            ("exact_target_swap_bag", dict(self.by_id["G01c"], Target2="The yellow book rested on the blue book.", target2_words=8)),
            ("bad_skill", dict(self.rows[0], skill_id="nonexistent_skill")),
            ("bad_scene", dict(self.rows[0], scenario_group_id="wrong_scene")),
            ("bad_design", dict(self.rows[0], contrast_design_id="wrong_design")),
            ("bad_annotation", dict(self.rows[0], cue_design="competing_contact")),
        ]
        for label, mutated in bad_cases:
            rows = copy.deepcopy(self.rows)
            idx = next(i for i, r in enumerate(rows) if r["pair_id"] == mutated["pair_id"])
            rows[idx] = mutated
            with self.subTest(case=label), self.assertRaises(ValueError):
                generate.validate(rows)

    def test_physical_rules_enforce_causal_laws_and_ignore_dissociated_cues(self):
        ent = {"entities": {"target_object": "test"}}
        # 1. Gravity support: distractor weight does not flip drop outcome.
        for sup_w, dist_w in (("heavy", "light"), ("light", "heavy")):
            self.assertTrue(generate.supports_first("support_geometry_release", dict(
                unattached=True, support_type="underneath_contact", support_removed=True,
                supporter_weight=sup_w, distractor_weight=dist_w, queried_outcome="drops", **ent,
            )))
            self.assertFalse(generate.supports_first("support_geometry_release", dict(
                unattached=True, support_type="underneath_contact", support_removed=False,
                supporter_weight=sup_w, distractor_weight=dist_w, queried_outcome="drops", **ent,
            )))

        # 2. Attachment: proximity does not override bar linkage.
        for linked_p, unlinked_p in (("near", "far"), ("far", "near")):
            self.assertTrue(generate.supports_first("attached_motion_coupling", dict(
                driver_moved=True, attached_objects=["tan wagon"], touching_only_objects=["olive wagon"],
                linked_proximity=linked_p, unlinked_proximity=unlinked_p,
                queried_object="tan wagon", queried_outcome="moves", **ent,
            )))

        # 3. Stability: cube size does not override weight on centered seesaw; material weight does not override overhang.
        for size_rel in ("greater", "less", "equal"):
            self.assertTrue(generate.supports_first("seesaw_torque_balance", dict(
                centered_fulcrum=True, left_entity="gold", right_entity="silver",
                left_mass_rel="greater", left_dist_rel="equal", left_size_rel=size_rel,
                queried_side="left", queried_outcome="drops", **ent,
            )))
        for mat_w in ("heavy", "light"):
            self.assertTrue(generate.supports_first("overhang_stability", dict(
                mass_profile="uniform", portion_on_support="past_edge",
                material_weight=mat_w, queried_outcome="falls", **ent,
            )))
        # Conflicting torque (heavier but closer) is undetermined and must assert.
        with self.assertRaises(AssertionError):
            generate.supports_first("seesaw_torque_balance", dict(
                centered_fulcrum=True, left_entity="a", right_entity="b",
                left_mass_rel="greater", left_dist_rel="less",
                queried_side="left", queried_outcome="drops", **ent,
            ))

        # 4. Containment: depth does not override lid sealing; bin size does not override solid bottom.
        for depth in ("deep", "shallow"):
            self.assertTrue(generate.supports_first("inversion_retention_rule", dict(
                unattached=True, held_upside_down=True, lid_sealed=True,
                container_depth=depth, queried_outcome="stays", **ent,
            )))
            self.assertFalse(generate.supports_first("inversion_retention_rule", dict(
                unattached=True, held_upside_down=True, lid_sealed=False,
                container_depth=depth, queried_outcome="stays", **ent,
            )))
        for size_lbl in ("big", "small"):
            self.assertTrue(generate.supports_first("enclosure_transport_rule", dict(
                unattached=True, container_lifted=True, content_location="inside",
                bottom_solid=True, container_size=size_lbl, queried_outcome="moves", **ent,
            )))
            self.assertFalse(generate.supports_first("enclosure_transport_rule", dict(
                unattached=True, container_lifted=True, content_location="inside",
                bottom_solid=False, container_size=size_lbl, queried_outcome="moves", **ent,
            )))

    def test_hierarchical_weights_equalize_families_skills_and_subscenarios(self):
        # Each of the 4 families gets exactly 1/4 of the total score.
        for fam in generate.VALID_FAMILIES:
            records = make_scores(self.rows, lambda r, f=fam: (-1, -2, -2, -1) if r["family"] == f else (-2, -1, -1, -2))
            summary, _ = report.score(records, self.rows, self.weights)
            self.assertAlmostEqual(summary["accuracy"], 1 / 4)
            self.assertAlmostEqual(summary["hierarchy"]["families"][fam]["weight_share"], 1 / 4)

        # Each skill gets 1/4 / n_skills_in_family (1/12 for 3-skill families, 1/16 for stability_and_balance).
        for skill_id, (fam, _) in generate.SKILLS.items():
            n_skills = sum(1 for _, (f, _) in generate.SKILLS.items() if f == fam)
            expected = 1 / 4 / n_skills
            skill_rows = [r for r in self.rows if r["skill_id"] == skill_id]
            self.assertAlmostEqual(math.fsum(self.weights[r["pair_id"]] for r in skill_rows), expected)

            # Equal sub-scenario share inside each skill.
            subs = {r["subscenario_id"] for r in skill_rows}
            for sub in subs:
                sub_rows = [r for r in skill_rows if r["subscenario_id"] == sub]
                self.assertAlmostEqual(math.fsum(self.weights[r["pair_id"]] for r in sub_rows), expected / len(subs))

        # Adding extra wording controls or extra scenes inside a sub-scenario leaves sub-scenario/skill weights invariant.
        extra_variant = dict(self.by_id["C01a"], pair_id="C01z_extra_wording")
        extra_scene = dict(self.by_id["C01a"], pair_id="C01y_extra_scene", scenario_group_id="extra_basket_scene")
        expanded = self.rows + [extra_variant, extra_scene]
        exp_weights = report.hierarchical_weights(expanded)
        sub_share = math.fsum(
            exp_weights[r["pair_id"]] for r in expanded if r["subscenario_id"] == "inside_vs_outside_transport"
        )
        self.assertAlmostEqual(sub_share, 1 / 4 / 3 / 3)

    def test_matched_wording_and_cue_slices_are_exact_one_to_one(self):
        expected_counts = {
            "context_voice": ("active", "passive", 16),
            "target_form": ("affirmative", "negated", 16),
            "synonym_predicate": ("base", "synonym", 16),
            "target_synonym": ("base", "synonym", 17),
            "target_polarity": ("primary", "converse", 18),
            "clause_order": ("primary_first", "distractor_first", 14),
            "target_clause_order": ("original", "reversed", 19),
            "cue_alignment": ("aligned", "conflicting", 11),
            "tense": ("present", "past", 10),
            "action_order": ("attached_first", "unattached_first", 1),
        }
        for method in report.SCORING_METHODS:
            for field, (v0, v1, count) in expected_counts.items():
                records = make_scores(
                    self.rows,
                    lambda r, f=field, target=v1: (-1, -2, -2, -1) if r.get(f) == target else (-2, -1, -1, -2),
                )
                summary, _ = report.score(records, self.rows, self.weights, scoring_method=method)
                groups = summary["diagnostic_slices"][field]
                self.assertEqual(set(groups), {v0, v1}, (method, field))
                self.assertEqual(groups[v0]["paired_rows"], count, (method, field))
                self.assertEqual(groups[v1]["paired_rows"], count, (method, field))
                self.assertAlmostEqual(groups[v0]["accuracy"], 0.0)
                self.assertAlmostEqual(groups[v1]["accuracy"], 1.0)

        # Cue alignment scenes split aligned vs. conflicting into equal-weight contrast designs.
        for scene in (
            "vase_heavy_light_support",
            "scooter_wagon_near_far_link",
            "seesaw_size_weight_cubes",
            "shelf_heavy_light_bar",
            "jar_depth_vs_lid_invert",
            "bin_size_vs_bottom_lift",
        ):
            sc_rows = [r for r in self.rows if r["scenario_group_id"] == scene]
            designs = {r["contrast_design_id"] for r in sc_rows}
            self.assertTrue(any(d.endswith("__aligned") for d in designs), scene)
            self.assertTrue(any(d.endswith("__conflicting") for d in designs), scene)

    def test_cli_report_under_both_scoring_methods_and_all_categories(self):
        # Strong Target1 prior with correct context sensitivity: 100% context sensitivity, 50% completion choice.
        records = make_scores(self.rows, lambda r: (-1, -10, -2, -9))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = root / "scores.jsonl"
            scores.write_bytes(report.encode_records(records))
            for method, expected in (("ewok_context_sensitivity", 1.0), ("completion_choice", 0.5)):
                out = root / method
                report.main([
                    "--category", "support_and_coupling", "--pairs", str(generate.OUT / "pairs.jsonl"),
                    "--scores", str(scores),
                    "--scoring-method", method,
                    "--output-dir", str(out),
                ])
                summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(summary["accuracy"], expected)
                self.assertEqual(summary["family_count"], 4)
                self.assertEqual(summary["skill_count"], 13)
                self.assertEqual(summary["subscenario_count"], 40)
                self.assertEqual(summary["scenario_count"], 97)
                md = (out / "report.md").read_text(encoding="utf-8")
                self.assertIn("## Skills (`skill_id`)", md)
                self.assertIn("## Sub-scenarios (`subscenario_id`)", md)
                for slice_name in ("context_voice", "target_form", "synonym_predicate", "target_synonym", "target_polarity", "clause_order", "target_clause_order", "cue_alignment", "tense"):
                    self.assertIn(f"### `{slice_name}`", md)

        # Verify equal 1/3 category weighting under --category all.
        all_rows, all_weights, _ = report.load_base_dataset("all")
        self.assertEqual(len(report.DATASETS), 3)
        for row in self.rows:
            self.assertAlmostEqual(all_weights[row["pair_id"]], self.weights[row["pair_id"]] / 3)
        all_records = make_scores(
            all_rows,
            lambda r: (-1, -2, -2, -1) if r["category"] == "support_and_coupling" else (-2, -1, -1, -2),
        )
        all_summary, _ = report.score(all_records, all_rows, all_weights)
        self.assertAlmostEqual(all_summary["accuracy"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
