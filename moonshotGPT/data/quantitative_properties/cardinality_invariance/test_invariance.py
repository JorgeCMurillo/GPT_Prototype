"""Check core coverage, counting scope, preserved cardinalities, and baseline links."""
import copy
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.cardinality_invariance import generate as dataset


class CardinalityInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def test_complete_48_context_grid_and_word_limit(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 48)
        self.assertEqual(len({r["context_id"] for r in self.rows}), 48)
        self.assertEqual(len({r["context"] for r in self.rows}), 48)
        self.assertEqual(len({r["scene_id"] for r in self.rows}), 16)
        self.assertEqual(Counter(r["expected_relation"] for r in self.rows), {"more": 16, "equal": 16, "fewer": 16})
        self.assertEqual(set(Counter(r["setting_id"] for r in self.rows).values()), {12})
        self.assertEqual(set(Counter(r["transformation_type"] for r in self.rows).values()), {12})
        for row in self.rows:
            self.assertLessEqual(len(row["context"].split()), 20)
            self.assertEqual(row["context_words"], len(row["context"].split()))

    def test_counts_units_and_comparison_preserved(self):
        self.assertEqual({r["counted_unit"] for r in self.rows}, {"buttons", "tiles", "pebbles", "players"})
        for row in self.rows:
            g = row["gold"]
            self.assertEqual(g["initial"], g["final"])
            expected = "more" if g["final"]["A"] > g["final"]["B"] else "fewer" if g["final"]["A"] < g["final"]["B"] else "equal"
            self.assertEqual(expected, row["expected_relation"])
            self.assertEqual(g["initial_relation"], g["relation_A_to_B"])

    def test_matched_baselines_share_same_initial_facts(self):
        baselines = {b["baseline_id"]: b for b in dataset.baselines()}
        self.assertEqual(len(baselines), 12)
        self.assertEqual(set(Counter(r["baseline_id"] for r in self.rows).values()), {4})
        for row in self.rows:
            baseline = baselines[row["baseline_id"]]
            self.assertEqual(row["baseline_context"], baseline["context"])
            self.assertTrue(row["context"].startswith(baseline["context"] + " "))
            self.assertEqual(row["gold"]["initial"], baseline["cardinalities"])
            self.assertEqual(row["expected_relation"], baseline["expected_relation"])

    def test_identical_action_across_outcomes_and_balanced_owner(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["scene_id"]].append(row)
        for group in groups.values():
            self.assertEqual({r["expected_relation"] for r in group}, {"more", "equal", "fewer"})
            self.assertEqual(len({r["transformation_text"] for r in group}), 1)
            self.assertEqual(len({r["affected_collection"] for r in group}), 1)
        for field in ("setting_id", "transformation_type"):
            for value in {r[field] for r in self.rows}:
                self.assertEqual(Counter(r["affected_collection"] for r in self.rows if r[field] == value), {"A": 6, "B": 6})

    def test_quantity_changes_are_not_valid_invariance_operations(self):
        t = self.rows[0]["gold"]["transformation"]
        for field in ("objects_added", "objects_removed", "objects_split", "objects_merged"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                dataset.invariance_gold({"A": 8, "B": 6}, dict(t, **{field: 1}))
        with self.assertRaises(ValueError):
            dataset.invariance_gold({"A": 8, "B": 6}, dict(t, membership_preserved=False))
        with self.assertRaises(ValueError):
            dataset.invariance_gold({"A": -1, "B": 6}, t)
        with self.assertRaises(ValueError):
            dataset.invariance_gold({"A": 8, "B": 6}, dict(t, transformation_type="transfer"))

    def test_missing_duplicate_corrupt_and_overlong_contexts_rejected(self):
        mutations = (
            lambda rows: rows.pop(),
            lambda rows: rows.__setitem__(0, copy.deepcopy(rows[1])),
            lambda rows: rows[0]["gold"]["final"].__setitem__("A", 7),
            lambda rows: rows[0].__setitem__("context", "word " * 21),
            lambda rows: rows[0].__setitem__("expected_relation", "fewer"),
        )
        for mutate in mutations:
            rows = copy.deepcopy(self.rows)
            mutate(rows)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                dataset.validate(rows)

    def test_paired_coverage_and_target_truth_from_actual_counts(self):
        pairs = dataset.build_pairs(self.rows)
        dataset.validate_pairs(pairs, self.rows)
        self.assertEqual(len(pairs), 160)
        self.assertEqual(Counter(p["contrast_id"] for p in pairs),
                         {"greater_less": 32, "equal_greater": 32, "equal_unequal": 64, "equal_less": 32})
        self.assertEqual(Counter(p["target_entity_order"] for p in pairs), {"A_B": 80, "B_A": 80})
        for pair in pairs:
            subject, reference = pair["target_entity_order"].split("_")
            for i in (1, 2):
                final = pair[f"gold{i}"]["final"]
                a, b = final[subject], final[reference]
                truth = {"more": a > b, "fewer": a < b, "equal": a == b, "unequal": a != b}
                self.assertEqual(sum(truth[pair[f"target{j}_relation"]] for j in (1, 2)), 1)
                self.assertTrue(truth[pair[f"target{i}_relation"]])
                self.assertEqual(pair[f"correct_target_for_context{i}"], f"Target{i}")
                self.assertLessEqual(len(pair[f"Target{i}"].split()), 20)

    def test_reversed_targets_keep_contexts_fixed(self):
        groups = defaultdict(dict)
        for pair in dataset.build_pairs(self.rows):
            key = (pair["scene_id"], pair["contrast_id"], pair["comparison_direction"])
            groups[key][pair["target_entity_order"]] = pair
        for group in groups.values():
            self.assertEqual(set(group), {"A_B", "B_A"})
            a, b = group["A_B"], group["B_A"]
            for i in (1, 2):
                self.assertEqual(a[f"Context{i}"], b[f"Context{i}"])
                self.assertEqual(a[f"context{i}_id"], b[f"context{i}_id"])
                self.assertEqual(a[f"gold{i}"], b[f"gold{i}"])
                original = a[f"target{i}_relation"]
                expected = {"more": "fewer", "fewer": "more", "equal": "equal", "unequal": "unequal"}[original]
                self.assertEqual(b[f"target{i}_relation"], expected)
        setting = dataset.SETTINGS[0]
        self.assertEqual(dataset.target(setting, "more", "A_B"), "Alex has more buttons than Sam.")
        self.assertEqual(dataset.target(setting, "more", "B_A"), "Sam has fewer buttons than Alex.")
        team = dataset.SETTINGS[3]
        self.assertEqual(dataset.target(team, "fewer", "B_A"), "Sam's team has more players than Alex's team.")

    def test_baseline_pairs_reuse_identical_answer_choices(self):
        pairs = dataset.build_pairs(self.rows)
        baselines = {p["pair_id"]: p for p in dataset.build_baseline_pairs(pairs)}
        self.assertEqual(len(baselines), 40)
        self.assertEqual(set(Counter(p["baseline_pair_id"] for p in pairs).values()), {4})
        for pair in pairs:
            baseline = baselines[pair["baseline_pair_id"]]
            for i in (1, 2):
                self.assertEqual(pair[f"Target{i}"], baseline[f"Target{i}"])
                self.assertEqual(pair[f"baseline_context{i}"], baseline[f"Context{i}"])
                self.assertEqual(pair[f"gold{i}"]["final"], baseline[f"gold{i}"]["cardinalities"])
                self.assertEqual(pair[f"correct_target_for_context{i}"], baseline[f"correct_target_for_context{i}"])

    def test_modified_targets_or_missing_perspectives_rejected(self):
        pairs = dataset.build_pairs(self.rows)
        with self.assertRaises(ValueError):
            dataset.validate_pairs(pairs[:-1], self.rows)
        corrupt = copy.deepcopy(pairs)
        corrupt[1]["Target1"] = "Sam has more buttons than Alex."
        with self.assertRaises(ValueError):
            dataset.validate_pairs(corrupt, self.rows)
        corrupt = copy.deepcopy(pairs)
        corrupt[0]["correct_target_for_context1"] = "Target2"
        with self.assertRaises(ValueError):
            dataset.validate_pairs(corrupt, self.rows)

    def test_exports_reproducible_with_paired_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            manifest = dataset.generate(out)
            self.assertEqual(manifest["core_contexts"], 48)
            self.assertEqual(manifest["baseline_contexts"], 12)
            self.assertTrue(manifest["paired_target_expansion"])
            self.assertEqual(manifest["paired_rows"], 160)
            self.assertEqual(manifest["baseline_paired_rows"], 40)
            self.assertTrue(manifest["aggregate_score_defined"])
            self.assertEqual(manifest["default_scoring_method"], "ewok_context_sensitivity")
            self.assertEqual(len((out / "pairs.jsonl").read_text().splitlines()), 160)
            self.assertEqual(len((out / "probes.jsonl").read_text().splitlines()), 320)
            for name, digest in manifest["file_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            with (out / "contexts.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 48)
            self.assertEqual(len((out / "contexts.jsonl").read_text().splitlines()), 48)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
