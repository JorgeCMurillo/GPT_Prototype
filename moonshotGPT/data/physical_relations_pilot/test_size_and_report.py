"""Check skill balancing, robustness to expansion, and size report integration."""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from data.physical_relations_pilot import report
from data.physical_relations_pilot.size import generate
from data.physical_relations_pilot.test_fit_and_report import make_scores


NEW_PAIRS = {
    "S02i": "S02e", "S02j": "S02h",
    "S05f": "S05a", "S05g": "S05e",
    "S06j": "S06a", "S06k": "S06g",
    "S07e": "S07a", "S07f": "S07b",
    "S08f": "S08d", "S08g": "S08e",
}
CONTRAST_PAIRS = {
    "S01f": "S01d", "S02k": "S02a", "S03e": "S03a", "S04f": "S04b",
    "S05h": "S05c", "S06l": "S06a", "S07g": "S07c", "S08h": "S08c",
}
TARGET_PAIRS = {pair_id: source for pair_id, (source, _) in generate.TARGET_SWAP_ADDITIONS.items()}
VOICE_ADDITIONS = {
    "S07h", "S07i", "S08k", "S08l", "S08m", "S08n", "S08o", "S08p",
    "S05m", "S05n", "S05o", "S05p", "S05q",
}
WORDING_REVISIONS = {"S06e", "S06h", "S07d", "S08a", "S08b", "S08o", "S08p"}
PREVIOUS_RELEASE = generate.ROOT / "archive" / "v0_6_target_voice"


def previous_rows():
    return report.read_records((PREVIOUS_RELEASE / "pairs.jsonl").read_bytes())


class SizeScoringTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.weights, _ = report.load_base_dataset("size")

    def test_generated_artifacts_and_item_content_are_preserved(self):
        self.assertEqual(self.rows, generate.build())
        self.assertEqual(len(self.rows), 181)
        fields = ("pair_id", "Context1", "Context2", "Target1", "Target2", "gold1", "gold2")
        original = [r for r in previous_rows() if r["pair_id"] not in
                    NEW_PAIRS.keys() | CONTRAST_PAIRS.keys() | TARGET_PAIRS.keys() | VOICE_ADDITIONS]
        self.assertEqual(len(original), 45)
        content = json.dumps([{k: r[k] for k in fields} for r in original], sort_keys=True).encode()
        # Fingerprint from the 0.1 release, excluding scoring metadata.
        self.assertEqual(hashlib.sha256(content).hexdigest(),
                         "df00c352724643249c08020fe191fea31896f6f5c9f3b42c1ea7701fe28bb320")
        manifest = json.loads((generate.OUT / "manifest.json").read_text())
        self.assertEqual(manifest["subscenarios"], 54)
        self.assertEqual(manifest["scenarios"], 78)
        self.assertEqual(manifest["hierarchy_levels"], list(report.SUBSCENARIO_HIERARCHY_FIELDS))
        self.assertEqual(hashlib.sha256((generate.OUT / "pairs.jsonl").read_bytes()).hexdigest(),
                         manifest["pairs_sha256"])
        self.assertEqual(hashlib.sha256(Path(generate.__file__).read_bytes()).hexdigest(),
                         manifest["generator_sha256"])
        self.assertEqual((generate.OUT / "review.md").read_text(), generate.render_review(self.rows))

    def test_matched_variants_keep_targets_and_scene_weights(self):
        by_id = {r["pair_id"]: r for r in self.rows}
        old = [r for r in self.rows if r["pair_id"] not in NEW_PAIRS]
        old_weights = report.hierarchical_weights(old)
        for scene in generate.SCENES:
            self.assertAlmostEqual(
                sum(old_weights[r["pair_id"]] for r in old if r["scenario_group_id"] == scene),
                sum(self.weights[r["pair_id"]] for r in self.rows if r["scenario_group_id"] == scene),
            )
        for new, original in NEW_PAIRS.items():
            a, b = by_id[original], by_id[new]
            self.assertEqual((a["matched_pair_id"], b["matched_pair_id"]), (new, original))
            for field in ("Target1", "Target2", "scenario_group_id", "skill_id"):
                self.assertEqual(a[field], b[field])
            for field in ("Context1", "Context2"):
                self.assertNotEqual(a[field], b[field])
            if not new.startswith("S08"):
                self.assertEqual((a["gold1"], a["gold2"]), (b["gold1"], b["gold2"]))

    def test_new_contrasts_preserve_scene_and_skill_shares(self):
        by_id = {r["pair_id"]: r for r in self.rows}
        baseline = [r for r in self.rows if r["pair_id"] not in CONTRAST_PAIRS]
        old_weights = report.hierarchical_weights(baseline)
        for scene in generate.SCENES:
            self.assertAlmostEqual(
                math.fsum(old_weights[r["pair_id"]] for r in baseline if r["scenario_group_id"] == scene),
                math.fsum(self.weights[r["pair_id"]] for r in self.rows if r["scenario_group_id"] == scene),
            )
        for pair_id, source in CONTRAST_PAIRS.items():
            row = by_id[pair_id]
            self.assertEqual(row["source_pair_id"], source)
            self.assertEqual(row["scenario_group_id"], by_id[source]["scenario_group_id"])
            self.assertEqual(row["skill_id"], by_id[source]["skill_id"])
        self.assertEqual(sum(r["ContextDiff"] == "variable swap" for r in self.rows), 93)
        self.assertEqual(sum(r["TargetDiff"] == "variable swap" for r in self.rows), 43)

    def test_target_voice_expansion_preserves_all_63_previous_items(self):
        old = [r for r in previous_rows() if r["pair_id"] not in TARGET_PAIRS.keys() | VOICE_ADDITIONS]
        self.assertEqual(len(old), 63)
        fields = ("pair_id", "Context1", "Context2", "Target1", "Target2", "gold1", "gold2")
        payload = json.dumps([{k: r[k] for k in fields} for r in old], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "1f8796ebb9a1149191fe5d5ad62ca1f1f4b8dba9c717ecdccf15f4d75574fe1f")

    def test_area_wording_revisions_preserve_gold_weights_and_other_items(self):
        old = previous_rows()
        revised = report.read_records((generate.ROOT / "archive/v0_7_area_wording/pairs.jsonl").read_bytes())
        revised_weights = report.hierarchical_weights(revised)
        generate.validate(revised)
        by_id = {r["pair_id"]: r for r in old}
        generate.validate(old)  # Archived inputs remain usable for rescoring.
        old_weights = report.hierarchical_weights(old)
        wording_fields = ("Context1", "Context2", "Target1", "Target2")
        changed = set()
        for row in revised:
            before = by_id[row["pair_id"]]
            if any(row[k] != before[k] for k in wording_fields):
                changed.add(row["pair_id"])
            for key in ("gold1", "gold2", "correct_target_for_context1", "correct_target_for_context2",
                        "skill_id", "scenario_group_id", "contrast_design_id"):
                self.assertEqual(row[key], before[key], (row["pair_id"], key))
            self.assertEqual(revised_weights[row["pair_id"]], old_weights[row["pair_id"]])
        self.assertEqual(changed, WORDING_REVISIONS)
        self.assertEqual({r["pair_id"] for r in revised
                          if any(r[k] != by_id[r["pair_id"]][k] for k in ("Target1", "Target2"))}, {"S07d"})
        self.assertTrue(all(r["inference_status"] == "entailed" for r in revised))
        manifest = json.loads((PREVIOUS_RELEASE / "manifest.json").read_text())
        self.assertEqual(hashlib.sha256((PREVIOUS_RELEASE / "pairs.jsonl").read_bytes()).hexdigest(),
                         manifest["pairs_sha256"])
        self.assertEqual(hashlib.sha256((PREVIOUS_RELEASE / "input_generator.py").read_bytes()).hexdigest(),
                         manifest["generator_sha256"])

    def test_area_controls_and_overlap(self):
        previous = report.read_records((generate.ROOT / "archive/v0_7_area_wording/pairs.jsonl").read_bytes())
        v08 = report.read_records((generate.ROOT / "archive/v0_8_area_controls/pairs.jsonl").read_bytes())
        v08_pairs = {r["pair_id"]: r for r in v08}
        pairs = {r["pair_id"]: r for r in self.rows}
        self.assertEqual(set(v08_pairs) - {r["pair_id"] for r in previous},
                         {"S07j", "S08q", "S08r", "S08s", "S08t", "S08u"})
        for row in previous:
            for key in row.keys() - {"version"}:
                self.assertEqual(pairs[row["pair_id"]][key], row[key])
        for original, new in (("S07g", "S07j"), ("S08h", "S08q"), ("S11e", "S11f"), ("S11k", "S11p")):
            a, b = pairs[original], pairs[new]
            for key in ("gold1", "gold2", "Target1", "Target2", "contrast_design_id"):
                self.assertEqual(a[key], b[key])
            for key in ("Context1", "Context2"):
                self.assertNotEqual(a[key], b[key])
                self.assertEqual(generate.normalized_word_bag(a[key]), generate.normalized_word_bag(b[key]))
        for pid, direction in (("S08r", "increases"), ("S08s", "increases"),
                               ("S08t", "decreases"), ("S08u", "increases")):
            self.assertIn("stays the same", pairs[pid]["Target1"])
            self.assertIn(direction, pairs[pid]["Target2"])
        for pid in ("S08t", "S08u"):
            r = pairs[pid]
            self.assertEqual(r["Context1"].replace("total paper area", "desk area covered"), r["Context2"])
            self.assertAlmostEqual(self.weights[pid], 1 / 12 / 4 / 2)
        records = make_scores(self.rows, lambda r: (-1, -2, -2, -1)
                              if r.get("action_order") == "reducing_first" else (-2, -1, -1, -2))
        summary, _ = report.score(records, self.rows)
        order = summary["diagnostic_slices"]["action_order"]
        self.assertEqual(order["reducing_first"]["accuracy"], 1)
        self.assertEqual(order["preserving_first"]["accuracy"], 0)

    def test_revised_constraints_are_explicit_in_both_voice_forms(self):
        pairs = {r["pair_id"]: r for r in self.rows}
        for pid in ("S06e", "S06h"):
            for key in ("Context1", "Context2"):
                self.assertIn("same thickness of paint", pairs[pid][key])
        for key in ("Context1", "Context2", "Target1", "Target2"):
            self.assertIn("inside bottom", pairs["S07d"][key])
        for pid in ("S08a", "S08b", "S08o", "S08p"):
            for key in ("Context1", "Context2"):
                self.assertIn("square tiles", pairs[pid][key])
                self.assertIn("flat", pairs[pid][key])
                self.assertIn("overlap", pairs[pid][key])
        for pid in ("S08b", "S08p"):
            a, b = pairs[pid]["Context1"], pairs[pid]["Context2"]
            self.assertEqual(a.replace("covered area", "overall length"), b)
            self.assertIn("rearrange", a)
        self.assertIn("rearranged by Maya", pairs["S08p"]["Context1"])

    def test_nine_target_swaps_keep_contexts_and_gold_evidence(self):
        pairs = {r["pair_id"]: r for r in self.rows}
        self.assertEqual(len(TARGET_PAIRS), 9)
        for pid, source in TARGET_PAIRS.items():
            row, original = pairs[pid], pairs[source]
            self.assertEqual(row["TargetDiff"], "variable swap")
            for key in ("Context1", "Context2", "gold1", "gold2", "skill_id", "scenario_group_id"):
                self.assertEqual(row[key], original[key], (pid, key))
            self.assertEqual(generate.normalized_word_bag(row["Target1"]),
                             generate.normalized_word_bag(row["Target2"]))

    def test_new_voice_pairs_hold_gold_and_the_other_text_side_fixed(self):
        pairs = {r["pair_id"]: r for r in self.rows}
        for active, passive in (
            ("S05i", "S05j"), ("S07c", "S07h"), ("S07g", "S07i"),
            ("S08k", "S08l"), ("S08m", "S08n"), ("S08a", "S08o"),
            ("S08b", "S08p"), ("S05d", "S05m"), ("S05n", "S05o"), ("S05p", "S05q"),
        ):
            a, b = pairs[active], pairs[passive]
            field = "target_voice" if active in ("S05n", "S05p") else "context_voice"
            self.assertEqual((a[field], b[field]), ("active", "passive"))
            self.assertEqual((a["matched_pair_id"], b["matched_pair_id"]), (passive, active))
            for key in ("gold1", "gold2", "scenario_group_id", "contrast_design_id"):
                self.assertEqual(a[key], b[key], (active, passive, key))
            fixed_side = "Context" if field == "target_voice" else "Target"
            for index in (1, 2):
                self.assertEqual(a[f"{fixed_side}{index}"], b[f"{fixed_side}{index}"])

    def test_design_weights_do_not_follow_wording_counts(self):
        # Four comparative-target rug renderings and one entity-swap rendering
        # get half the rug scene's weight per design, not 4/5 versus 1/5.
        records = make_scores(self.rows, lambda r:
            (-1, -2, -2, -1) if r["pair_id"] == "S06l" else (-2, -1, -1, -2))
        summary, _ = report.score(records, self.rows)
        rug = summary["hierarchy"]["scenarios"]["rug_width_area"]
        self.assertAlmostEqual(rug["accuracy"], 1 / 2)
        self.assertAlmostEqual(summary["accuracy"], 1 / 12 / 6 / 2)
        duplicate = dict(next(r for r in self.rows if r["pair_id"] == "S06a"), pair_id="extra_rug_wording")
        expanded = self.rows + [duplicate]
        expanded_records = records + make_scores([duplicate], lambda r: (-2, -1, -1, -2))
        expanded_summary, _ = report.score(expanded_records, expanded)
        self.assertAlmostEqual(expanded_summary["accuracy"], summary["accuracy"])

    def test_action_assignments_use_the_preserving_object(self):
        for quantity, preserving, reducing in (
            ("length", "rotate", "remove_tip"),
            ("top_area", "thin", "narrow"),
            ("paper_area", "keep_both_halves", "discard_half"),
        ):
            for first, second, expected in ((preserving, reducing, True), (reducing, preserving, False)):
                evidence = dict(initial_equal=True, quantity=quantity,
                                subject_operation=first, other_operation=second)
                self.assertEqual(generate.supports_first("assigned_action_quantity_gt", evidence), expected)
            with self.assertRaises(AssertionError):
                generate.supports_first("assigned_action_quantity_gt", dict(
                    initial_equal=False, quantity=quantity,
                    subject_operation=preserving, other_operation=reducing))

    def test_towel_voice_swaps_grammatical_subject_and_preserves_covering(self):
        by_id = {r["pair_id"]: r for r in self.rows}
        for original, new in (("S05a", "S05f"), ("S05e", "S05g")):
            active, passive = by_id[original], by_id[new]
            self.assertEqual(active["context_voice"], "active")
            self.assertEqual(passive["context_voice"], "passive")
            for field, outer, inner in (("Context1", "red", "blue"), ("Context2", "blue", "red")):
                self.assertIn(f"the {outer} towel completely covers the {inner} towel", active[field])
                self.assertIn(f"the {inner} towel is completely covered by the {outer} towel", passive[field])
            with self.assertRaises(ValueError):
                generate.validate([dict(passive, context_voice="active")])

    def test_remaining_tiles_reverse_area_order(self):
        by_id = {r["pair_id"]: r for r in self.rows}
        for pid, subject in (("S08f", "Ana"), ("S08g", "Ben")):
            row = by_id[pid]
            for index, fewer in ((1, "Ben"), (2, "Ana")):
                self.assertIn(f"{fewer} has fewer left", row[f"Context{index}"])
                self.assertIn("larger" if subject == fewer else "smaller", row[f"Target{index}"])
                evidence = row[f"gold{index}"]["evidence"]
                self.assertEqual(evidence["subject_remaining_vs_other"], "less" if subject == fewer else "greater")

    def test_wording_slices_use_only_matched_pairs(self):
        expected_counts = {
            "context_voice": 15, "target_voice": 4, "reference_edge": 2,
            "width_comparative": 2, "clause_order": 4, "time_order": 5, "tile_count_basis": 2,
            "height_comparative": 1, "wall_comparative": 1, "ladle_count_basis": 1,
            "pour_target_form": 1, "cue_alignment": 2, "synonym_predicate": 8,
        }
        improved_values = {
            "context_voice": "passive", "target_voice": "passive",
            "reference_edge": "right", "width_comparative": "narrower",
            "clause_order": "comparison_first", "time_order": "later_first", "tile_count_basis": "remaining",
            "height_comparative": "shorter", "wall_comparative": "thinner",
            "ladle_count_basis": "remaining", "pour_target_form": "stays_overflows",
            "cue_alignment": "conflicting", "synonym_predicate": "synonym",
        }
        for method in report.SCORING_METHODS:
            for field in generate.CONTROL_FIELDS:
                improved = improved_values[field]
                records = make_scores(self.rows, lambda r:
                    (-1, -2, -2, -1) if r.get(field) == improved else (-2, -1, -1, -2))
                summary, items = report.score(records, self.rows, scoring_method=method)
                groups = summary["diagnostic_slices"][field]
                self.assertEqual(len(groups), 2)
                self.assertEqual({g["paired_rows"] for g in groups.values()}, {expected_counts[field]})
                self.assertEqual({g["accuracy"] for g in groups.values()}, {0, 1})
                self.assertEqual(sum("matched_pair_id" in i or "matched_pair_ids" in i for i in items), 93)

    def test_success_on_one_skill_is_one_twelfth_regardless_of_pair_count(self):
        for skill_id in generate.SKILLS:
            with self.subTest(skill=skill_id):
                records = make_scores(self.rows, lambda r:
                    (-1, -2, -2, -1) if r["skill_id"] == skill_id else (-2, -1, -1, -2))
                summary, _ = report.score(records, self.rows)
                self.assertAlmostEqual(summary["accuracy"], 1 / 12)
                self.assertAlmostEqual(summary["both_directions_correct_accuracy"], 1 / 12)
                self.assertAlmostEqual(summary["scenario_consistency_rate"], 1 / 12)
                self.assertAlmostEqual(summary["hierarchy"]["skills"][skill_id]["weight_share"], 1 / 12)
                for family in summary["hierarchy"]["families"].values():
                    self.assertAlmostEqual(family["weight_share"], 1 / 3)

    def test_extra_scenes_and_variants_do_not_increase_skill_weight(self):
        base = next(r for r in self.rows if r["pair_id"] == "S02b")
        variant = dict(base, pair_id="new_subject_variant")
        extra_scenes = [dict(base, pair_id=f"new_scene_{i}",
                             subscenario_id=f"new_scene_{i}", scenario_group_id=f"new_scene_{i}")
                        for i in range(5)]
        for additions in ([variant], extra_scenes, [variant] + extra_scenes):
            rows = self.rows + additions
            records = make_scores(rows, lambda r:
                (-1, -2, -2, -1) if r["skill_id"] == "alignment" else (-2, -1, -1, -2))
            summary, items = report.score(records, rows)
            self.assertAlmostEqual(summary["accuracy"], 1 / 12)
            self.assertAlmostEqual(summary["hierarchy"]["skills"]["alignment"]["weight_share"], 1 / 12)
            # The other skills retain their original total shares.
            for skill in summary["hierarchy"]["skills"].values():
                self.assertAlmostEqual(skill["weight_share"], 1 / 12)
            pencil_items = [i for i in items if i["scenario_group_id"] == "pencil_endpoints"]
            scene_count = 10 if extra_scenes[0] in additions else 5
            self.assertAlmostEqual(math.fsum(i["weight"] for i in pencil_items), 1 / 12 / scene_count)
            self.assertEqual(len({i["weight"] for i in pencil_items}), 1)

    def test_one_successful_scene_uses_its_skill_share(self):
        records = make_scores(self.rows, lambda r:
            (-1, -2, -2, -1) if r["scenario_group_id"] == "pencil_endpoints" else (-2, -1, -1, -2))
        summary, _ = report.score(records, self.rows)
        self.assertAlmostEqual(summary["accuracy"], 1 / 12 / 5)
        self.assertAlmostEqual(summary["scenario_consistency_rate"], 1 / 12 / 5)
        self.assertAlmostEqual(summary["hierarchy"]["skills"]["alignment"]["accuracy"], 1 / 5)
        self.assertAlmostEqual(summary["hierarchy"]["families"]["1d_extent"]["accuracy"], 1 / 4 / 5)

    def test_size_change_against_fixed_reference(self):
        original = report.read_records((generate.ROOT / "archive/v0_10_cider/pairs.jsonl").read_bytes())
        generate.validate(original)
        self.assertEqual(self.rows[:160], [dict(r, version=generate.VERSION) for r in original])
        new = {r["pair_id"]: r for r in self.rows if r["subscenario_id"] == "size_change_against_fixed_reference"}
        self.assertEqual(set(new), {"S03f", "S03g", "S03h", "S03i", "S03j"})
        for field in ("gold1", "gold2", "Target1", "Target2"):
            self.assertEqual(new["S03f"][field], new["S03g"][field])
        self.assertEqual([new[i]["time_order"] for i in ("S03f", "S03g")],
                         ["earlier_first", "later_first"])
        for pid in ("S03h", "S03i"):
            self.assertEqual(new[pid]["inference_status"], "plausible")
        for scene in {r["scenario_group_id"] for r in new.values()}:
            share = sum(self.weights[i] for i, r in new.items() if r["scenario_group_id"] == scene)
            self.assertAlmostEqual(share, 1 / 12 / 7 / 3)
        with self.assertRaises(AssertionError):
            generate.supports_first("diameter_increased_from_fit", dict(fit_before=True, fit_now=True))
        with self.assertRaises(AssertionError):
            generate.supports_first("longer_from_hem", dict(before="knees", now="knees"))

    def test_one_step_size_changes_and_controls(self):
        archived = generate.ROOT / "archive/v0_11_size_change/pairs.jsonl"
        old = report.read_records(archived.read_bytes())
        generate.validate(old)
        self.assertEqual(self.rows[:len(old)], [dict(r, version=generate.VERSION) for r in old])
        for pid, weight in report.hierarchical_weights(old).items():
            row = next(r for r in old if r["pair_id"] == pid)
            scale = 5 / 7 if row["skill_id"] == "length_invariance" else 1
            self.assertAlmostEqual(self.weights[pid], weight * scale)
        new = {r["pair_id"]: r for r in self.rows[len(old):]}
        for sub, letters, field, values in (
            ("temporal_size_comparison", "klmnopqr", "time_order", ("earlier_first", "later_first")),
            ("addition_and_removal", "stuvwxyz", "synonym_predicate", ("base", "synonym")),
        ):
            rows = [r for r in new.values() if r["subscenario_id"] == sub]
            self.assertEqual({r["pair_id"] for r in rows}, {"S03" + x for x in letters})
            self.assertEqual(len({r["scenario_group_id"] for r in rows}), 4)
            self.assertEqual(sum("increased" in r["rule"] for r in rows), 4)
            for r in rows:
                self.assertAlmostEqual(self.weights[r["pair_id"]], 1 / 12 / 7 / 4 / 2)
                other = new[r["matched_pair_id"]]
                self.assertEqual(other["matched_pair_id"], r["pair_id"])
                self.assertEqual({r[field], other[field]}, set(values))
                for key in ("Target1", "Target2", "gold1", "gold2", "scenario_group_id", "contrast_design_id"):
                    self.assertEqual(r[key], other[key])
                for j in "12":
                    c, t = r["Context" + j], r["Target" + j]
                    self.assertNotEqual(c, other["Context" + j])
                    if field == "time_order":
                        e = r["gold" + j]["evidence"]
                        first, last = (e["before"], e["now"]) if r[field] == "earlier_first" else (e["now"], e["before"])
                        self.assertLess(c.index(first), c.index(last))
                        self.assertEqual(generate.normalized_word_bag(c), generate.normalized_word_bag(r["Context1"]))
                        self.assertEqual(e["now"] == e["larger"], t.endswith(("grew.", "longer.", "taller.", "wider.")))
                    else:
                        self.assertEqual(t.endswith("bigger."), r["gold" + j]["evidence"]["action"] == "add")
        with self.assertRaises(AssertionError):
            generate.supports_first("extent_increased_over_time",
                                    dict(before="short", now="short", smaller="short", larger="long"))
        with self.assertRaises(AssertionError):
            generate.supports_first("extent_increased_by_action", dict(action="move", material="air"))

    def test_cider_revision_preserves_matching_and_weights(self):
        previous = report.read_records((generate.ROOT / "archive/v0_9_volume/pairs.jsonl").read_bytes())
        generate.validate(previous)
        self.assertEqual(report.hierarchical_weights(previous), report.hierarchical_weights(
            self.rows[:160]))
        current = {r["pair_id"]: r for r in self.rows}
        for old in previous:
            pid = old["pair_id"]
            new = current[pid]
            if pid in {"S12l", "S12m"}:
                for field in ("gold1", "gold2", "contrast_design_id", "target_entity_order",
                              "correct_target_for_context1", "correct_target_for_context2"):
                    self.assertEqual(new[field], old[field])
                for j in "12":
                    self.assertEqual(new["Context" + j], current["S12l"]["Context" + j])
                    self.assertEqual(new["Target" + j], old["Target" + j].replace("holds", "now contains"))
            else:
                self.assertEqual(new, dict(old, version=generate.VERSION), pid)
        self.assertIn("pitcher with one cup", current["S12l"]["Context1"])
        self.assertIn("pitcher with two cups", current["S12l"]["Context2"])

    def test_volume_preserves_all_91_v08_items_and_uses_subscenario_weights(self):
        v08 = report.read_records((generate.ROOT / "archive/v0_8_area_controls/pairs.jsonl").read_bytes())
        generate.validate(v08)
        self.assertEqual(len(v08), 91)
        by_id = {r["pair_id"]: r for r in self.rows}
        for row in v08:
            cur = by_id[row["pair_id"]]
            for key in row.keys() - {"version"}:
                self.assertEqual(cur[key], row[key], (row["pair_id"], key))
            self.assertEqual(cur["subscenario_id"], row["scenario_group_id"])
        # Inside dimension_volume, prism_dimensions (4 scenes) and similar_3d_shapes (3 scenes)
        # each receive 1/3 of the skill (1/36 of size).
        for sub_id, expected_share in (
            ("prism_dimensions", 1 / 12 / 3),
            ("cylinder_dimensions", 1 / 12 / 3),
            ("similar_3d_shapes", 1 / 12 / 3),
            ("pour_transfer", 1 / 12 / 3),
            ("depth_compensation", 1 / 12 / 3),
            ("unit_filling", 1 / 12 / 3),
            ("liquid_pour_conservation", 1 / 12 / 4),
            ("wall_thickness_capacity", 1 / 12 / 5),
            ("weight_vs_displacement", 1 / 12 / 5),
            ("fullness_vs_liquid_volume", 1 / 12 / 5),
        ):
            sub_rows = [r for r in self.rows if r["subscenario_id"] == sub_id]
            self.assertAlmostEqual(math.fsum(self.weights[r["pair_id"]] for r in sub_rows), expected_share)
        # Adding another everyday scene inside prism_dimensions leaves its 1/36 share unchanged.
        extra = dict(by_id["S09c"], pair_id="extra_prism_scene", scenario_group_id="extra_prism_scene")
        expanded = self.rows + [extra]
        exp_weights = report.hierarchical_weights(expanded)
        prism_total = math.fsum(exp_weights[r["pair_id"]] for r in expanded if r["subscenario_id"] == "prism_dimensions")
        self.assertAlmostEqual(prism_total, 1 / 12 / 3)

    def test_volume_gold_rules_enforce_monotonicity_and_dissociation(self):
        with self.assertRaises(AssertionError):
            generate.supports_first("prism_volume_gt", dict(length_rel="greater", width_rel="less", height_rel="equal"))
        with self.assertRaises(AssertionError):
            generate.supports_first("cylinder_volume_gt", dict(diameter_rel="greater", height_rel="less"))
        # Weight does not flip submerged displacement; container height does not flip oil volume.
        self.assertTrue(generate.supports_first("submerged_displacement_gt", dict(
            fully_submerged=True, solid=True, shape="sphere",
            diameter_subject_vs_other="greater", weight_subject_vs_other="less",
        )))
        self.assertTrue(generate.supports_first("upright_container_liquid_eq", dict(
            inside_width_rel="equal", liquid_depth_rel="equal", container_height_rel="greater",
        )))
        self.assertTrue(generate.supports_first("fill_fraction_liquid_eq", dict(
            identical_units=True, started_empty=True, subject_units_vs_other="equal",
            subject_fullness="partly_full", other_fullness="completely_full",
        )))
        pairs = {r["pair_id"]: r for r in self.rows}
        self.assertEqual(pairs["S09a"]["matched_pair_ids"], ["S09e", "S09f"])
        self.assertEqual((pairs["S12i"]["cue_alignment"], pairs["S12j"]["cue_alignment"]), ("aligned", "conflicting"))
        self.assertEqual((pairs["S12p"]["cue_alignment"], pairs["S12q"]["cue_alignment"]), ("aligned", "conflicting"))
        self.assertEqual(pairs["S12j"]["contrast_design_id"], pairs["S12n"]["contrast_design_id"])
        for active, passive in (("S09m", "S09p"), ("S12j", "S12n")):
            self.assertEqual((pairs[active]["target_voice"], pairs[passive]["target_voice"]), ("active", "passive"))
            for key in ("Context1", "Context2", "gold1", "gold2", "scenario_group_id", "contrast_design_id"):
                self.assertEqual(pairs[active][key], pairs[passive][key])
        for base, syn in (("S09h", "S09q"), ("S10g", "S10o"), ("S11l", "S11o"), ("S12a", "S12o")):
            self.assertEqual((pairs[base]["synonym_predicate"], pairs[syn]["synonym_predicate"]), ("base", "synonym"))
            for key in ("gold1", "gold2", "scenario_group_id", "contrast_design_id"):
                self.assertEqual(pairs[base][key], pairs[syn][key])
        self.assertEqual(sum(r["ContextDiff"] == "negation" for r in self.rows if r["family"] == "volume"), 6)
        self.assertEqual({r["pair_id"] for r in self.rows if r["inference_status"] != "entailed"},
                         {"S03h", "S03i", "S03u", "S03v", "S03w", "S03x", "S03y", "S03z"})

    def test_invalid_skill_and_scene_assignments_are_rejected(self):
        for field, value in (("skill_id", "unknown"), ("skill_id", "covering_area"),
                             ("scenario_group_id", "pencil_endpoints"),
                             ("scene_cluster_id", "different_scene"),
                             ("contrast_design_id", "wrong_design")):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                generate.validate(rows)

    def test_mixed_report_preserves_fit_design_weights(self):
        rows, weights, _ = report.load_base_dataset("all")
        fit_rows, fit_weights, _ = report.load_base_dataset("fit")
        n_cats = len(report.DATASETS)
        for row in fit_rows:
            self.assertAlmostEqual(weights[row["pair_id"]], fit_weights[row["pair_id"]] / n_cats)
        for row in self.rows:
            self.assertAlmostEqual(weights[row["pair_id"]], self.weights[row["pair_id"]] / n_cats)
        records = make_scores(rows, lambda r:
            (-1, -2, -2, -1) if r["category"] == "size" else (-2, -1, -1, -2))
        summary, _ = report.score(records, rows, weights)
        self.assertAlmostEqual(summary["accuracy"], 1 / n_cats)
        self.assertEqual(summary["skill_count"], 25)
        self.assertEqual(summary["subscenario_count"], 94)

    def test_cli_reports_skills_under_both_scoring_methods(self):
        # A strong Target1 prior with correct fixed-target context preferences.
        records = make_scores(self.rows, lambda r: (-1, -10, -2, -9))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = root / "scores.jsonl"
            scores.write_bytes(report.encode_records(records))
            for method, expected in (("ewok_context_sensitivity", 1.0), ("completion_choice", 0.5)):
                out = root / method
                report.main(["--category", "size", "--pairs", str(generate.OUT / "pairs.jsonl"), "--scores", str(scores),
                             "--scoring-method", method, "--output-dir", str(out)])
                summary = json.loads((out / "summary.json").read_text())
                self.assertAlmostEqual(summary["accuracy"], expected)
                self.assertEqual(summary["skill_count"], 12)
                self.assertEqual(summary["subscenario_count"], 54)
                self.assertEqual(summary["scenario_count"], 78)
                report_md = (out / "report.md").read_text()
                self.assertIn("## Skills (`skill_id`)", report_md)
                self.assertIn("## Sub-scenarios (`subscenario_id`)", report_md)
                items = report.read_records((out / "item_scores.jsonl").read_bytes())
                self.assertTrue(all("skill_id" in i and "subscenario_id" in i for i in items))
                self.assertEqual(sum(i.get("context_voice") == "passive" for i in items), 15)
                self.assertEqual(sum(i.get("target_voice") == "passive" for i in items), 4)
                self.assertEqual(sum(i.get("synonym_predicate") == "synonym" for i in items), 8)
                self.assertIn("### `context_voice`", report_md)
                self.assertIn("### `cue_alignment`", report_md)
                self.assertIn("### `synonym_predicate`", report_md)


if __name__ == "__main__":
    unittest.main()
