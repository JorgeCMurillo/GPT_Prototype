#!/usr/bin/env python3
"""Unit tests for the fit minimal-pair generator and hierarchical physical-relations reporter."""
import copy
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.physical_relations_pilot import report
from data.physical_relations_pilot.fit import generate as fit_gen


V020_REVISED_IDS = frozenset({
    "F02d", "F03c", "F07c", "F07d", "F08c", "F09c",
    "F10b", "F10c", "F11b", "F11c", "F12b", "F12c",
    "F16d", "F21b", "F21c", "F22b", "F25c",
})


def v020_rows():
    return report.read_records((fit_gen.ROOT / "archive/v0_20_entailment/pairs.jsonl").read_bytes())


def make_scores(rows, rule_fn):
    """Build synthetic 4-likelihood records from rule_fn(row) -> (s11, s12, s21, s22)."""
    records = []
    for row in rows:
        s11, s12, s21, s22 = rule_fn(row)
        records.append(
            dict(
                pair_id=row["pair_id"],
                S11_logp_T1_given_C1=s11,
                S12_logp_T2_given_C1=s12,
                S21_logp_T1_given_C2=s21,
                S22_logp_T2_given_C2=s22,
                score_reduction="mean",
            )
        )
    return records


class FitGeneratorTests(unittest.TestCase):
    def test_fit_dataset_invariants_and_generated_sync(self):
        rows = fit_gen.build()
        self.assertEqual(len(rows), 144)
        self.assertEqual(len({r["family"] for r in rows}), 5)
        self.assertEqual(len({r["scenario_group_id"] for r in rows}), 25)

        # Scenarios have 3-9 variants. Every family retains diagnostic coverage.
        per_scenario = {}
        negation_families = set()
        reverse_counts = {}
        for row in rows:
            per_scenario.setdefault(row["scenario_group_id"], []).append(row)
            if row["ContextDiff"] == "negation":
                negation_families.add(row["family"])
            if row["inference_direction"] == "reverse_diagnostic":
                reverse_counts[row["family"]] = reverse_counts.get(row["family"], 0) + 1
        for scenario_id, variants in per_scenario.items():
            self.assertIn(len(variants), range(3, 10), scenario_id)
        self.assertEqual(negation_families, set(fit_gen.VALID_FAMILIES))
        self.assertTrue(all(reverse_counts.get(f, 0) >= 1 for f in fit_gen.VALID_FAMILIES))
        self.assertEqual(sum(r["TargetDiff"] == "variable swap" for r in rows), 12)

        # Coverage now includes all six clearance scenes and two orientation scenes.
        swap_scenes = {}
        for row in rows:
            if row["ContextDiff"] == "variable swap":
                swap_scenes.setdefault(row["family"], set()).add(row["scenario_group_id"])
        self.assertEqual(len(swap_scenes["1d_clearance"]), 6)
        self.assertEqual(swap_scenes["orientation_clearance"], {"pole_doorway", "book_shelf"})

        # All contrast & inference types are represented
        self.assertIn("variable swap", {r["ContextDiff"] for r in rows})
        self.assertIn("antonym", {r["ContextDiff"] for r in rows})
        self.assertIn("negation", {r["ContextDiff"] for r in rows})
        self.assertIn("variable swap", {r["TargetDiff"] for r in rows})
        self.assertIn("reverse_diagnostic", {r["inference_direction"] for r in rows})
        self.assertIn("number", {r["ContextDiff"] for r in rows})
        self.assertIn("dimension_change", {r["context_manipulation"] for r in rows})

        # Generated JSONL matches build()
        disk_rows = report.read_records((fit_gen.OUT / "pairs.jsonl").read_bytes())
        self.assertEqual(disk_rows, rows)

    def test_containment_wording_controls(self):
        rows = fit_gen.build()
        pairs = {r["pair_id"]: r for r in rows}
        for a, b, fixed in (("F21e", "F21f", "Context"), ("F27b", "F27g", "Context"),
                            ("F27b", "F27f", "Target"), ("F28b", "F28e", "Target")):
            self.assertIn(a, pairs[b]["matched_pair_ids"])
            self.assertIn(b, pairs[a]["matched_pair_ids"])
            for key in (fixed + "1", fixed + "2", "scenario_group_id"):
                self.assertEqual(pairs[a][key], pairs[b][key])
            if a != "F21e":
                for key in ("gold1", "gold2"):
                    self.assertEqual(pairs[a][key], pairs[b][key])
        for pid, first, second in (("F21e", "red", "blue"), ("F21f", "blue", "red")):
            row = pairs[pid]
            self.assertEqual(row["Target1"].replace(first, second), row["Target2"])
            with self.assertRaises(ValueError):
                fit_gen.validate([dict(row, Target2=row["Target2"].replace("jar", "bottle"))])
        scores = make_scores(rows, lambda r: (-1, -2, -2, -1) if r["pair_id"] == "F27b" else (-2, -1, -1, -2))
        for method in report.SCORING_METHODS:
            summary, items = report.score(scores, rows, scoring_method=method)
            for field, values in fit_gen.CONTAINMENT_CONTROLS.items():
                groups = summary["diagnostic_slices"][field]
                self.assertEqual(set(groups), set(values.values()))
                for pid, label in values.items():
                    self.assertEqual(groups[label]["paired_rows"], 1)
                    self.assertEqual(groups[label]["accuracy"], float(pid == "F27b"))
            base = next(item for item in items if item["pair_id"] == "F27b")
            self.assertCountEqual(base["matched_pair_ids"], ["F27f", "F27g"])

    def test_rectangular_passage_requires_both_axes_and_preserves_orientation(self):
        # A generous axis cannot compensate for a blocked axis. Equality is
        # insufficient because targets explicitly require contact-free passage.
        for sides, expected in (
            ([80, 190], True),
            ([100, 190], False),
            ([80, 210], False),
            ([100, 210], False),
            ([90, 190], False),
            ([80, 200], False),
        ):
            with self.subTest(sides=sides):
                evidence = dict(opening_cm=[90, 200], object_cm=sides, horizontal_side=0)
                self.assertEqual(fit_gen.supports_first("rectangular_clearance", evidence), expected)

        # Do not search for a rescuing rotation when the current orientation fails.
        evidence = dict(opening_cm=[90, 200], object_cm=[80, 190], horizontal_side=1)
        self.assertFalse(fit_gen.supports_first("rectangular_clearance", evidence))

        rows = {r["pair_id"]: r for r in fit_gen.build()}
        for pid in ("F08f", "F10f"):
            row = rows[pid]
            first, second = row["gold1"]["evidence"], row["gold2"]["evidence"]
            self.assertEqual(first["opening_cm"], second["opening_cm"])
            self.assertEqual(first["object_cm"], second["object_cm"])
            self.assertNotEqual(first["horizontal_side"], second["horizontal_side"])
        for pid, blocked_axis in (("F08d", 1), ("F08e", 0), ("F10d", 0), ("F10e", 1)):
            blocked = rows[pid]["gold2"]["evidence"]
            other_axis = 1 - blocked_axis
            self.assertGreater(blocked["object_cm"][blocked_axis], blocked["opening_cm"][blocked_axis])
            self.assertLess(blocked["object_cm"][other_axis], blocked["opening_cm"][other_axis])

    def test_opening_controls_preserve_v018_and_balance_numerals(self):
        old = report.read_records((fit_gen.ROOT / "archive/v0_18_mention_order/pairs.jsonl").read_bytes())
        fit_gen.validate(old)
        self.assertEqual(len(old), 140)
        pairs = {r["pair_id"]: r for r in v020_rows()}
        for row in old:
            if row["pair_id"] in V020_REVISED_IDS:
                continue
            for key, value in row.items():
                if key != "version":
                    self.assertEqual(pairs[row["pair_id"]][key], value, (row["pair_id"], key))

        for original, new in fit_gen.DIMENSION_PAIRS:
            a, b = pairs[original], pairs[new]
            self.assertEqual((a["matched_pair_ids"], b["matched_pair_ids"]), ([new], [original]))
            self.assertEqual((a["varying_dimension_owner"], b["varying_dimension_owner"]),
                             ("object", "opening"))
            for field in ("Target1", "Target2", "scenario_group_id", "rule"):
                self.assertEqual(a[field], b[field])
            self.assertEqual(b["gold1"]["evidence"]["object_cm"], b["gold2"]["evidence"]["object_cm"])
            for i in (1, 2):
                # The same numbers recur with the opposite answer when the opening varies.
                self.assertEqual(fit_gen.normalized_word_bag(a[f"Context{3-i}"]),
                                 fit_gen.normalized_word_bag(b[f"Context{i}"]))
                margins = []
                for row in (a, b):
                    evidence = row[f"gold{i}"]["evidence"]
                    opening, obj = evidence["opening_cm"], evidence["object_cm"]
                    self.assertEqual(list(map(int, re.findall(r"\d+", row[f"Context{i}"]))), opening + obj)
                    margins.append([o - s for o, s in zip(opening, obj)])
                self.assertEqual(*margins)

        def smaller_wins(row):
            c1, c2 = (row[f"Context{i}"].split() for i in (1, 2))
            (x, y), = [(int(x), int(y)) for x, y in zip(c1, c2) if x != y]
            return (-1, -2, -2, -1) if x < y else (-2, -1, -1, -2)

        rows = [r for r in pairs.values() if "varying_dimension_owner" in r]
        self.assertEqual(len(rows), 8)
        for method in report.SCORING_METHODS:
            summary, _ = report.score(make_scores(rows, smaller_wins), rows, scoring_method=method)
            groups = summary["diagnostic_slices"]["varying_dimension_owner"]
            self.assertEqual(groups["object"]["accuracy"], 1)
            self.assertEqual(groups["opening"]["accuracy"], 0)
            self.assertAlmostEqual(summary["accuracy"], 0.5)

    def test_archived_examples_preserve_source_and_stay_out_of_active_scoring(self):
        import hashlib
        import runpy

        archive = fit_gen.ROOT / "archive" / "nonrigid_v0_2"
        payload = (archive / "pairs.jsonl").read_bytes()
        archived = report.read_records(payload)
        manifest = json.loads((archive / "manifest.json").read_text())
        definitions = runpy.run_path(str(archive / "cases.py"))["CASES"]
        self.assertEqual(len(archived), 15)
        self.assertEqual(hashlib.sha256(payload).hexdigest(), manifest["pairs_sha256"])
        self.assertEqual(hashlib.sha256((archive / "cases.py").read_bytes()).hexdigest(), manifest["cases_sha256"])
        self.assertEqual({r["scenario_group_id"] for r in archived}, set(manifest["scenario_reasons"]))
        by_id = {r["pair_id"]: r for r in archived}
        self.assertEqual(set(by_id), set(manifest["pair_ids"]))
        self.assertEqual({c["pair_id"] for c in definitions}, set(by_id))
        for case in definitions:
            row = by_id[case["pair_id"]]
            self.assertEqual(case["contexts"], [row["Context1"], row["Context2"]])
            self.assertEqual(case["targets"], [row["Target1"], row["Target2"]])
            self.assertEqual(case["evidence"], [row["gold1"]["evidence"], row["gold2"]["evidence"]])
        active, _, _ = report.load_dataset("fit")
        self.assertTrue(set(by_id).isdisjoint(r["pair_id"] for r in active))
        self.assertTrue(set(manifest["scenario_reasons"]).isdisjoint(r["scenario_group_id"] for r in active))
        # The 89 original v0.2 pairs remain split between active and archived;
        # containment additions, sleeve wording variants, and v0.11 synonym variants have fresh IDs.
        new_ids = {f"F{scenario}{variant}" for scenario in (27, 28) for variant in "abcd"}
        new_ids.update({"F14e", "F14f"})
        new_ids.update({"F01e", "F05d", "F07e", "F12d", "F13e", "F16e", "F21d", "F22d", "F25d", "F27e"})
        new_ids.update({"F13f", "F24d", "F25e", "F26d", "F26e", "F29a", "F29b", "F29c"})
        new_ids.update({"F03d", "F04d", "F07f", "F11d"})
        new_ids.update({"F08d", "F08e", "F08f", "F10d", "F10e", "F10f"})
        new_ids.update({"F21e", "F21f", "F27f", "F27g", "F28e"})
        new_ids.update({"F01h", "F07i", "F11f", "F29e", "F26i"})
        new_ids.update({"F08g", "F08h", "F10g", "F10h"})
        new_ids.update({
            "F01f", "F07g", "F11e", "F29d", "F26f",
            "F22e", "F22f", "F24e", "F24f", "F27h",
            "F16f", "F16g", "F26g", "F26h",
            "F01g", "F05e", "F07h", "F17e",
        })
        self.assertTrue(new_ids.issubset(r["pair_id"] for r in active))
        original_active = [r for r in active if r["pair_id"] not in new_ids]
        self.assertEqual(len(original_active) + len(archived), 89)

    def test_v017_linguistic_controls_and_v016_preservation(self):
        v016 = report.read_records((fit_gen.ROOT / "archive/v0_16_containment_controls/pairs.jsonl").read_bytes())
        fit_gen.validate(v016)
        self.assertEqual(len(v016), 117)
        rows = v020_rows()
        pairs = {r["pair_id"]: r for r in rows}
        for row in v016:
            if row["pair_id"] in V020_REVISED_IDS:
                continue
            cur = pairs[row["pair_id"]]
            for key in ("Context1", "Context2", "Target1", "Target2", "gold1", "gold2",
                        "family", "scenario_group_id", "rule"):
                self.assertEqual(cur[key], row[key], (row["pair_id"], key))
        # All 5 families now have TargetDiff == variable swap coverage.
        self.assertEqual({r["family"] for r in rows if r["TargetDiff"] == "variable swap"},
                         set(fit_gen.VALID_FAMILIES))
        for active, passive in (("F22e", "F22f"), ("F24e", "F24f"), ("F27d", "F27h")):
            self.assertEqual((pairs[active]["context_voice"], pairs[passive]["context_voice"]), ("active", "passive"))
            for key in ("Target1", "Target2", "gold1", "gold2", "scenario_group_id"):
                self.assertEqual(pairs[active][key], pairs[passive][key])
        for active, passive in (("F16a", "F16f"), ("F16b", "F16g"), ("F26g", "F26h")):
            self.assertEqual((pairs[active]["target_voice"], pairs[passive]["target_voice"]), ("active", "passive"))
            for key in ("Context1", "Context2", "gold1", "gold2", "scenario_group_id"):
                self.assertEqual(pairs[active][key], pairs[passive][key])
        for base, outcome in (("F01a", "F01g"), ("F05a", "F05e"), ("F07f", "F07h"), ("F17a", "F17e")):
            self.assertEqual((pairs[base]["fit_target_form"], pairs[outcome]["fit_target_form"]),
                             ("can_cannot", "outcome"))
            for key in ("Context1", "Context2", "gold1", "gold2", "scenario_group_id"):
                self.assertEqual(pairs[base][key], pairs[outcome][key])
            self.assertNotIn("cannot", pairs[outcome]["Target2"].lower())

    def test_v018_mention_order_and_v017_preservation(self):
        old = report.read_records((fit_gen.ROOT / "archive/v0_17_linguistic_controls/pairs.jsonl").read_bytes())
        fit_gen.validate(old)
        self.assertEqual(len(old), 135)
        pairs = {r["pair_id"]: r for r in v020_rows()}
        for row in old:
            if row["pair_id"] in V020_REVISED_IDS:
                continue
            for key, value in row.items():
                if key != "version":
                    self.assertEqual(pairs[row["pair_id"]][key], value, (row["pair_id"], key))

        for first, second in fit_gen.MENTION_ORDER_PAIRS:
            a, b = pairs[first], pairs[second]
            self.assertEqual((a["matched_pair_ids"], b["matched_pair_ids"]), ([second], [first]))
            self.assertEqual((a["successful_entity_position"], b["successful_entity_position"]),
                             ("first", "second"))
            for key in ("Target1", "Target2", "gold1", "gold2", "scenario_group_id", "rule"):
                self.assertEqual(a[key], b[key], (second, key))
            for i in (1, 2):
                original, reversed_order = a[f"Context{i}"], b[f"Context{i}"]
                # The washer uses a converse comparative. All other changes are permutations.
                self.assertEqual(fit_gen.normalized_word_bag(original.replace("wider", "narrower")),
                                 fit_gen.normalized_word_bag(reversed_order), second)
                names = r"\b(?:A|B|red|blue)\b"
                winner, loser = re.findall(names, a[f"Target{i}"])
                self.assertEqual(re.findall(names, original), [winner, loser])
                self.assertEqual(re.findall(names, reversed_order), [loser, winner])

    def test_v020_underdetermined_wording_revisions_and_v019_preservation(self):
        v019 = report.read_records((fit_gen.ROOT / "archive/v0_19_opening_controls/pairs.jsonl").read_bytes())
        fit_gen.validate(v019)
        self.assertEqual(len(v019), 144)
        v019_by_id = {r["pair_id"]: r for r in v019}
        self.assertEqual({r["pair_id"] for r in v019 if r["inference_status"] == "underdetermined"}, V020_REVISED_IDS)

        rows = v020_rows()
        pairs = {r["pair_id"]: r for r in rows}
        self.assertEqual(sum(r["inference_status"] == "underdetermined" for r in rows), 0)
        for pid, old_row in v019_by_id.items():
            cur = pairs[pid]
            if pid not in V020_REVISED_IDS:
                for key, value in old_row.items():
                    if key != "version":
                        self.assertEqual(cur[key], value, (pid, key))
            else:
                self.assertIn(cur["inference_status"], ("entailed", "plausible"), pid)
                self.assertNotEqual(
                    (cur["Context1"], cur["Context2"], cur["Target1"], cur["Target2"]),
                    (old_row["Context1"], old_row["Context2"], old_row["Target1"], old_row["Target2"]),
                    pid,
                )
        for pid, phrase in (("F02d", "no higher than"), ("F03c", "no thinner than"), ("F16d", "no wider than")):
            self.assertIn(phrase, f"{pairs[pid]['Target1']} {pairs[pid]['Target2']}")
        self.assertIn("one more marble", pairs["F21c"]["Context1"])
        self.assertIn("blocks the full width", pairs["F25c"]["Target2"])

    def test_v021_passage_wording_and_v020_preservation(self):
        old = v020_rows()
        fit_gen.validate(old)
        current = report.read_records((fit_gen.ROOT / "archive/v0_21_passage/pairs.jsonl").read_bytes())
        self.assertEqual(report.hierarchical_weights(old), report.hierarchical_weights(current))
        pairs = {r["pair_id"]: r for r in current}
        for previous in old:
            pid = previous["pair_id"]
            row = pairs[pid]
            allowed = {"version"}
            if pid in ("F05d", "F05e"):
                allowed.update(("Target2", "target2_words", "review_note"))
                self.assertNotEqual(row["Target2"], previous["Target2"])
                self.assertNotRegex(row["Target2"], r"stuck|wedg")
            elif pid in ("F26b", "F26e"):
                allowed.update(("Context1", "Context2", "Target1", "Target2", "review_note",
                                "context1_words", "context2_words", "target1_words", "target2_words"))
                for j in "12":
                    self.assertIn("spans the middle", row["Context" + j])
                    self.assertIn("full length", row["Target" + j])
                self.assertEqual(row["Target1"].replace("can roll", "cannot roll"), row["Target2"])
            for key in previous.keys() - allowed:
                self.assertEqual(row[key], previous[key], (pid, key))
        self.assertEqual(pairs["F05a"]["Context1"], pairs["F05e"]["Context1"])
        self.assertEqual(pairs["F05a"]["Context2"], pairs["F05e"]["Context2"])
        self.assertNotIn("cannot", pairs["F05e"]["Target2"])

    def test_v022_lid_wording_and_v021_preservation(self):
        previous = report.read_records((fit_gen.ROOT / "archive/v0_21_passage/pairs.jsonl").read_bytes())
        current = report.read_records((fit_gen.ROOT / "archive/v0_22_lid/pairs.jsonl").read_bytes())
        self.assertEqual(report.hierarchical_weights(previous), report.hierarchical_weights(current))
        pairs = {r["pair_id"]: r for r in current}
        for old in previous:
            pid = old["pair_id"]
            row = pairs[pid]
            expected = dict(old, version="0.22-rigid-fit-lid-wording-pilot")
            if pid == "F16c":
                expected.update(Target1="The lid rests on the pot's rim.", target1_words=7,
                                Target2="The lid slips inside the pot.", target2_words=6)
            self.assertEqual(row, expected, pid)

    def test_v023_hallway_wording_and_v022_preservation(self):
        previous = report.read_records((fit_gen.ROOT / "archive/v0_22_lid/pairs.jsonl").read_bytes())
        current = fit_gen.build()
        self.assertEqual(report.hierarchical_weights(previous), report.hierarchical_weights(current))
        pairs = {r["pair_id"]: r for r in current}
        for old in previous:
            pid = old["pair_id"]
            row = pairs[pid]
            allowed = {"version"}
            if pid == "F10c":
                allowed.update(("Context1", "Context2", "review_note", "annotation_note"))
                setup = "The tabletop is too wide for the hallway when flat but fits on edge. "
                self.assertEqual(row["Context1"], setup + "Sam carries it straight through.")
                self.assertEqual(row["Context2"], setup + "Both sides catch at the entrance.")
            for key in old.keys() - allowed:
                self.assertEqual(row[key], old[key], (pid, key))

    def test_first_mention_shortcut_is_balanced(self):
        rows = [r for r in fit_gen.build() if "successful_entity_position" in r]
        self.assertEqual(len(rows), 10)

        def first_mention(row):
            # Score by matching the first entity in each context and target, ignoring physics.
            def first(field):
                return re.search(r"\b(?:A|B|red|blue)\b", row[field]).group()
            return tuple(-1 if first(f"Context{c}") == first(f"Target{t}") else -2
                         for c in (1, 2) for t in (1, 2))

        for method in report.SCORING_METHODS:
            summary, _ = report.score(make_scores(rows, first_mention), rows, scoring_method=method)
            groups = summary["diagnostic_slices"]["successful_entity_position"]
            self.assertEqual(groups["first"]["accuracy"], 1)
            self.assertEqual(groups["second"]["accuracy"], 0)
            self.assertAlmostEqual(summary["accuracy"], 0.5)

    def test_validator_rejects_word_cap_and_variable_swap_violations(self):
        rows = fit_gen.build()

        bad_len = copy.deepcopy(rows)
        bad_len[0]["Context1"] = " ".join(["word"] * 21)
        bad_len[0]["context1_words"] = 21
        with self.assertRaises(ValueError):
            fit_gen.validate(bad_len)

        bad_swap = copy.deepcopy(rows)
        swap_row = next(r for r in bad_swap if r["ContextDiff"] == "variable swap")
        swap_row["Context2"] = "The top of the truck sits much higher than the bridge."
        swap_row["context2_words"] = fit_gen.word_count(swap_row["Context2"])
        with self.assertRaises(ValueError):
            fit_gen.validate(bad_swap)


class HierarchicalReportTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.weights, _ = report.load_dataset("fit")

    def test_hierarchical_weights_equalize_families_not_raw_pair_counts(self):
        # 5 families -> each family sums to 1/5 = 0.2 regardless of whether it has 5 or 2 scenarios
        family_weight = {}
        for row in self.rows:
            family_weight[row["family"]] = family_weight.get(row["family"], 0.0) + self.weights[row["pair_id"]]
        self.assertEqual(len(family_weight), 5)
        for fam, w in family_weight.items():
            self.assertAlmostEqual(w, 0.2, places=9, msg=fam)

        # Mock model: perfect ONLY on 1d_clearance (29/144 raw pairs, 1/5 families)
        recs = make_scores(
            self.rows,
            lambda r: (-1.0, -2.0, -2.0, -1.0) if r["family"] == "1d_clearance" else (-2.0, -1.0, -1.0, -2.0),
        )
        summary, _ = report.score(recs, self.rows, self.weights)
        self.assertAlmostEqual(summary["accuracy"], 0.2, places=9)
        self.assertAlmostEqual(summary["unweighted_accuracy"], 29 / 144, places=9)
        # Bridge and stroller scenarios have equal weight despite different variant counts.
        self.assertAlmostEqual(
            summary["hierarchy"]["scenarios"]["bridge_truck"]["weight_share"],
            summary["hierarchy"]["scenarios"]["stroller_posts"]["weight_share"],
            places=9,
        )
        self.assertAlmostEqual(summary["hierarchy"]["families"]["1d_clearance"]["accuracy"], 1.0, places=9)
        self.assertAlmostEqual(summary["hierarchy"]["families"]["fitting_around"]["accuracy"], 0.0, places=9)

        # Extra sleeve variants share the scenario's 1/25 weight (5 fitting_around scenarios).
        sleeve = summary["hierarchy"]["scenarios"]["sleeve_pipes"]
        self.assertEqual(sleeve["paired_rows"], 6)
        self.assertAlmostEqual(sleeve["weight_share"], 1 / 25, places=9)
        for variant in "abcdef":
            self.assertAlmostEqual(self.weights[f"F14{variant}"], 1 / 150, places=9)

        # Numeric additions share the existing orientation scenario weights.
        for scenario_id in ("bookshelf_doorway", "tabletop_hallway"):
            scenario = summary["hierarchy"]["scenarios"][scenario_id]
            self.assertEqual(scenario["paired_rows"], 8)
            self.assertAlmostEqual(scenario["weight_share"], 1 / 30, places=9)

        # Each of three containment scenarios receives one third of its family.
        containment_ids = {"jar_marbles", "box_block_stack", "box_cube_space"}
        expected_containment_counts = {"jar_marbles": 6, "box_block_stack": 8, "box_cube_space": 5}
        self.assertEqual(set(summary["hierarchy"]["families"]["containment_capacity"]["scenarios"]), containment_ids)
        for scenario_id in containment_ids:
            scenario = summary["hierarchy"]["scenarios"][scenario_id]
            self.assertEqual(scenario["paired_rows"], expected_containment_counts[scenario_id])
            self.assertAlmostEqual(scenario["weight_share"], 1 / 15, places=9)
        jar_only = make_scores(
            self.rows,
            lambda r: (-1.0, -2.0, -2.0, -1.0) if r["scenario_group_id"] == "jar_marbles" else (-2.0, -1.0, -1.0, -2.0),
        )
        jar_summary, _ = report.score(jar_only, self.rows, self.weights)
        self.assertAlmostEqual(jar_summary["accuracy"], 1 / 15, places=9)
        self.assertAlmostEqual(jar_summary["hierarchy"]["families"]["containment_capacity"]["accuracy"], 1 / 3, places=9)

    def test_scenario_consistency_and_spread_catch_polarity_shortcuts(self):
        # On bridge_truck (8 variants): fail F01b & F01c, pass the remaining 6; pass all others
        recs = make_scores(
            self.rows,
            lambda r: (-2.0, -1.0, -1.0, -2.0) if r["pair_id"] in ("F01b", "F01c") else (-1.0, -2.0, -2.0, -1.0),
        )
        summary, _ = report.score(recs, self.rows, self.weights)
        bridge = summary["hierarchy"]["scenarios"]["bridge_truck"]
        self.assertAlmostEqual(bridge["accuracy"], 6 / 8, places=9)
        self.assertFalse(bridge["all_variants_both_correct"])
        self.assertAlmostEqual(bridge["variant_accuracy_spread"], 1.0, places=9)

        # 5 of 6 scenarios in 1d_clearance are all-variants consistent
        fam = summary["hierarchy"]["families"]["1d_clearance"]
        self.assertAlmostEqual(fam["scenario_consistency_rate"], 5 / 6, places=9)

    def test_diagnostic_slices_isolate_variable_swap_and_reverse_inference(self):
        # Fail ONLY variable swap contexts and reverse_diagnostic pairs
        def scorer(r):
            if r["ContextDiff"] == "variable swap" or r["inference_direction"] == "reverse_diagnostic":
                return (-2.0, -1.0, -1.0, -2.0)
            return (-1.0, -2.0, -2.0, -1.0)

        summary, _ = report.score(make_scores(self.rows, scorer), self.rows, self.weights)
        ctx_slice = summary["diagnostic_slices"]["ContextDiff"]
        tgt_slice = summary["diagnostic_slices"]["TargetDiff"]
        dir_slice = summary["diagnostic_slices"]["inference_direction"]
        self.assertAlmostEqual(ctx_slice["variable swap"]["accuracy"], 0.0, places=9)
        self.assertAlmostEqual(tgt_slice["variable swap"]["accuracy"], 0.0, places=9)
        self.assertAlmostEqual(dir_slice["reverse_diagnostic"]["accuracy"], 0.0, places=9)
        # Exact expectations follow the mock failures and design weights;
        # adding variants can change these slice averages without changing correctness.
        negation_rows = [r for r in self.rows if r["ContextDiff"] == "negation"]
        expected_negation = math.fsum(
            self.weights[r["pair_id"]] for r in negation_rows if r["inference_direction"] == "forward"
        ) / math.fsum(self.weights[r["pair_id"]] for r in negation_rows)
        self.assertAlmostEqual(ctx_slice["negation"]["accuracy"], expected_negation, places=9)
        forward_rows = [r for r in self.rows if r["inference_direction"] == "forward"]
        expected_forward = math.fsum(
            self.weights[r["pair_id"]] for r in forward_rows if r["ContextDiff"] != "variable swap"
        ) / math.fsum(self.weights[r["pair_id"]] for r in forward_rows)
        self.assertAlmostEqual(dir_slice["forward"]["accuracy"], expected_forward, places=9)

    def test_context_sensitivity_controls_for_target_prior_and_ties_are_incorrect(self):
        # Strong Target1 prior (-1 vs -10), but Target1 is higher in C1 (-1 > -2) and Target2 is higher in C2 (-9 > -10)
        # -> ewok_context_sensitivity gets 100%, completion_choice gets 50% (always picks Target1)
        recs = make_scores(self.rows, lambda r: (-1.0, -10.0, -2.0, -9.0))
        cs_summary, _ = report.score(recs, self.rows, self.weights, scoring_method="ewok_context_sensitivity")
        cc_summary, _ = report.score(recs, self.rows, self.weights, scoring_method="completion_choice")
        self.assertAlmostEqual(cs_summary["accuracy"], 1.0, places=9)
        self.assertAlmostEqual(cc_summary["accuracy"], 0.5, places=9)

        # Exact ties must count as incorrect
        tie_recs = make_scores(self.rows, lambda r: (-1.0, -1.0, -1.0, -1.0))
        tie_summary, _ = report.score(tie_recs, self.rows, self.weights)
        self.assertAlmostEqual(tie_summary["accuracy"], 0.0, places=9)
        self.assertEqual(tie_summary["ties"], 2 * len(self.rows))

    def test_cli_end_to_end_outputs(self):
        recs = make_scores(self.rows, lambda r: (-1.0, -2.0, -2.0, -1.0))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scores_path = tmp_path / "scores.jsonl"
            scores_path.write_bytes(report.encode_records(recs))
            out_dir = tmp_path / "report_out"
            report.main(["--category", "fit", "--scores", str(scores_path), "--output-dir", str(out_dir)])
            for name in ("summary.json", "report.md", "item_scores.jsonl", "input_pairs.jsonl", "input_scores.jsonl"):
                self.assertTrue((out_dir / name).is_file(), name)
            loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(math.isclose(loaded["accuracy"], 1.0))
            md = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("## Level 3 — Principles (`family`)", md)
            self.assertIn("## Orthogonal Diagnostic Slices", md)
            self.assertIn("`variable swap`", md)


if __name__ == "__main__":
    unittest.main()
