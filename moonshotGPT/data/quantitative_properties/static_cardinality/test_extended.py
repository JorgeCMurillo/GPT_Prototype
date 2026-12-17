"""Equality semantics, controlled perspective reversals, sparse coverage, and weights."""
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

try:
    from . import generate_extended as dataset
    from . import report_extended as report
except ImportError:
    import generate_extended as dataset
    import report_extended as report


class ExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def predictions(self, correct=lambda row: True):
        return [dict(pair_id=r["pair_id"], prediction_context1="Target1" if correct(r) else "Target2",
                     prediction_context2="Target2" if correct(r) else "Target1") for r in self.rows]

    def test_design_word_limits_and_sparse_coverage(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 992)
        negatives = [r for r in self.rows if r["polarity_id"] == "negated"]
        self.assertEqual(len(negatives), 32)
        for contrast in dataset.CONTRASTS:
            selected = [r for r in negatives if r["contrast_id"] == contrast]
            self.assertEqual(len(selected), 8)
            self.assertEqual(Counter(r["branch"] for r in selected), {"explicit_cardinality": 4, "structural_cardinality": 4})
            self.assertEqual(Counter(r["target_entity_order"] for r in selected), {"A_B": 4, "B_A": 4})
            self.assertEqual(Counter(r["target_template_id"] for r in selected), {"negation_first": 4, "negation_second": 4})
        for row in self.rows:
            for i in (1, 2):
                self.assertLessEqual(len(row[f"Context{i}"].split()), 20)
                self.assertLessEqual(len(row[f"Target{i}"].split()), 20)
                self.assertEqual(row[f"correct_target_for_context{i}"], f"Target{i}")

    def test_original_affirmative_release_is_preserved(self):
        old = {r["pair_id"]: r for r in dataset.original.build()}
        subset = [r for r in self.rows if r["contrast_id"] == "greater_less" and r["polarity_id"] == "affirmative"]
        self.assertEqual(len(subset), 192)
        for row in subset:
            self.assertEqual(old[row["pair_id"]], {k: row[k] for k in old[row["pair_id"]]})

    def test_equality_anchors_and_direction_coverage(self):
        equality_values = set()
        directions = Counter()
        for row in self.rows:
            if row["contrast_id"] == "greater_less":
                continue
            self.assertEqual(dataset.relation(row["gold1"]), "equal")
            self.assertEqual(dataset.relation(row["gold2"]), row["comparison_direction"])
            if row["contrast_id"] == "equal_unequal" and row["polarity_id"] == "affirmative":
                directions[row["comparison_direction"]] += 1
            if row["branch"] == "explicit_cardinality":
                equal = row["gold1"]["cardinalities"]
                unequal = row["gold2"]["cardinalities"]
                self.assertEqual(equal["A"], equal["B"])
                self.assertEqual(equal["B"], unequal["B"])
                equality_values.add(equal["A"])
        self.assertIn(0, equality_values)
        self.assertIn(19, equality_values)
        self.assertEqual(directions, {"more": 192, "fewer": 192})

    def test_equality_structural_constraints_required(self):
        for basis, field in (("bijective_matching", "no_unmatched_elements"),
                             ("equal_capacity_full_occupancy", "both_collections_full")):
            evidence = next(r["gold1"] for r in self.rows if r["gold1"]["basis"] == basis)
            self.assertEqual(dataset.relation(evidence), "equal")
            with self.assertRaises(ValueError):
                dataset.relation(dict(evidence, **{field: False}))

    def test_negation_truth_tables_include_equality(self):
        for order in ("A_B", "B_A"):
            for canonical in ("more", "equal", "fewer"):
                for predicate, opposite in (("gt", "le"), ("lt", "ge"), ("eq", "ne")):
                    self.assertNotEqual(dataset.predicate_holds(predicate, canonical, order),
                                        dataset.predicate_holds(opposite, canonical, order))
            self.assertTrue(dataset.predicate_holds("le", "equal", order))
            self.assertTrue(dataset.predicate_holds("ge", "equal", order))
            self.assertFalse(dataset.predicate_holds("lt", "equal", order))
            self.assertFalse(dataset.predicate_holds("gt", "equal", order))

    def test_perspective_reversal_reuses_same_evidence(self):
        groups = defaultdict(dict)
        for row in self.rows:
            if row["contrast_id"] == "greater_less":
                continue
            key = (row["contrast_id"], row["comparison_direction"], row["case_id"], row["number_form"],
                   row["quantity_offset"], row["context_entity_order"], row["target_template_id"])
            groups[key][row["target_entity_order"]] = row
        for group in groups.values():
            self.assertEqual(set(group), {"A_B", "B_A"})
            a, b = group["A_B"], group["B_A"]
            for i in (1, 2):
                self.assertEqual(a[f"Context{i}"], b[f"Context{i}"])
                self.assertEqual(a[f"context{i}_id"], b[f"context{i}_id"])
                self.assertEqual(a[f"gold{i}"], b[f"gold{i}"])

    def test_balancing_and_sparse_rows_do_not_overweight_selected_scenes(self):
        weights = report.pair_weights(self.rows)
        self.assertAlmostEqual(math.fsum(weights.values()), 1)
        for contrast in dataset.CONTRASTS:
            selected = [r for r in self.rows if r["contrast_id"] == contrast]
            self.assertAlmostEqual(math.fsum(weights[r["pair_id"]] for r in selected), 0.25)
            for branch in ("explicit_cardinality", "structural_cardinality"):
                self.assertAlmostEqual(math.fsum(weights[r["pair_id"]] for r in selected if r["branch"] == branch), 0.125)
            for case, expected in (("coins_small_gap", 1 / 24), ("jars_lids", 1 / 64), ("cartons_marbles", 1 / 64)):
                self.assertAlmostEqual(math.fsum(weights[r["pair_id"]] for r in selected if r["case_id"] == case), expected)
        for direction in ("more", "fewer"):
            self.assertAlmostEqual(math.fsum(weights[r["pair_id"]] for r in self.rows
                if r["contrast_id"] == "equal_unequal" and r["comparison_direction"] == direction), 0.125)

    def test_perfect_constant_ties_and_branch_only_scores(self):
        self.assertAlmostEqual(report.score(self.predictions())[0]["accuracy"], 1)
        self.assertAlmostEqual(report.score(self.predictions(lambda r: False))[0]["accuracy"], 0)
        self.assertAlmostEqual(report.score(self.predictions(lambda r: r["branch"] == "explicit_cardinality"))[0]["accuracy"], 0.5)
        for label, expected in (("Target1", 0.5), ("Target2", 0.5), ("tie", 0)):
            predictions = [dict(pair_id=r["pair_id"], prediction_context1=label, prediction_context2=label) for r in self.rows]
            self.assertAlmostEqual(report.score(predictions)[0]["accuracy"], expected)

    def test_corrupt_semantics_missing_predictions_and_duplicate_ids_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["target2_predicate"] = "eq"
        with self.assertRaises(ValueError):
            dataset.validate(rows)
        with self.assertRaises(ValueError):
            report.score(self.predictions()[:-1])
        predictions = self.predictions()
        predictions.append(predictions[0])
        with self.assertRaises(ValueError):
            report.score(predictions)

    def test_generation_hashes_and_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = dataset.generate(root / "generated")
            self.assertEqual(manifest["paired_rows"], 992)
            self.assertEqual(manifest["unique_contexts"], 172)
            for name, digest in manifest["file_sha256"].items():
                self.assertEqual(hashlib.sha256((root / "generated" / name).read_bytes()).hexdigest(), digest)
            path = root / "predictions.jsonl"
            path.write_text("".join(json.dumps(p) + "\n" for p in self.predictions(lambda r: r["contrast_id"] == "equal_unequal")))
            command = [sys.executable, str(dataset.ROOT / "report_extended.py"), "--pairs", str(root / "generated/pairs.jsonl"),
                       "--predictions", str(path), "--output-dir", str(root / "results")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("25.00%", result.stdout)
            summary = json.loads((root / "results/summary.json").read_text())
            self.assertEqual(summary["accuracy"], 0.25)
            self.assertEqual(summary["negation_pairs"], 32)
            self.assertLess(summary["negation_weight"], 0.1)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
