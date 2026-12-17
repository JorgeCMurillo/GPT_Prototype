"""Semantic, design, aggregation, and CLI checks; no model or GPU required."""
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
    from . import generate as dataset
    from . import report
except ImportError:
    import generate as dataset
    import report


class GoldTests(unittest.TestCase):
    def test_numeric_comparison_and_invalid_counts(self):
        for a, b, expected in ((8, 6, "more"), (3, 12, "fewer"), (0, 4, "fewer"), (11, 0, "more")):
            self.assertEqual(dataset.derive_gold(dict(basis="explicit_cardinality", cardinalities={"A": a, "B": b})), expected)
        for counts in ({"A": -1, "B": 3}, {"A": 2, "B": 2}, {"A": True, "B": 3}, {"A": 2.0, "B": 3}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                dataset.derive_gold(dict(basis="explicit_cardinality", cardinalities=counts))

    def test_matching_gold_agrees_with_all_small_finite_models(self):
        contexts = dataset.matching_contexts(dataset.MATCHING_CASES[0])
        for context in contexts.values():
            evidence = context["evidence"]
            for a in range(7):
                for b in range(7):
                    sizes = {"A": a, "B": b}
                    # An exhaustive injection with a nonempty remainder is feasible
                    # exactly when the codomain is strictly larger.
                    if sizes[evidence["exhausted_collection"]] < sizes[evidence["remainder_collection"]]:
                        expected = "more" if a > b else "fewer"
                        self.assertEqual(dataset.derive_gold(evidence), expected)
            for field in ("distinct_matches", "every_exhausted_element_matched", "nonempty_unmatched_remainder"):
                invalid = dict(evidence, **{field: False})
                with self.subTest(field=field), self.assertRaises(ValueError):
                    dataset.derive_gold(invalid)
            with self.assertRaises(ValueError):
                dataset.derive_gold(dict(evidence, remainder_collection=evidence["exhausted_collection"]))

    def test_occupancy_gold_agrees_with_all_small_finite_models(self):
        contexts = dataset.occupancy_contexts(dataset.OCCUPANCY_CASES[0], "A_B")
        for context in contexts.values():
            evidence = context["evidence"]
            for capacity in range(1, 7):
                for occupied in range(capacity):
                    sizes = {evidence["full_collection"]: capacity, evidence["partial_collection"]: occupied}
                    self.assertEqual(dataset.derive_gold(evidence), "more" if sizes["A"] > sizes["B"] else "fewer")
            for field in ("equal_slot_counts", "all_objects_slotted", "full_collection_has_no_empty_slots",
                          "partial_collection_has_empty_slots"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    dataset.derive_gold(dict(evidence, **{field: False}))
            for occupancy in (0, 2, True):
                with self.subTest(occupancy=occupancy), self.assertRaises(ValueError):
                    dataset.derive_gold(dict(evidence, objects_per_occupied_slot=occupancy))


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def test_counts_full_factorials_and_word_limit(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 192)
        self.assertEqual(Counter(r["branch"] for r in self.rows),
                         {"explicit_cardinality": 144, "structural_cardinality": 48})
        self.assertEqual(Counter(r["target_template_id"] for r in self.rows),
                         {"more_fewer": 96, "greater_smaller_number": 96})
        by_case = defaultdict(list)
        for row in self.rows:
            by_case[row["case_id"]].append(row)
            for i in (1, 2):
                self.assertLessEqual(len(row[f"Context{i}"].split()), 20)
                self.assertEqual(row[f"context{i}_words"], len(row[f"Context{i}"].split()))
                self.assertEqual(row[f"correct_target_for_context{i}"], f"Target{i}")
                # Contexts supply evidence rather than the requested inequality.
                self.assertTrue(set(row[f"Context{i}"].lower().split()).isdisjoint({"more", "fewer", "greater", "smaller"}))
            self.assertEqual(row["state_updates"], 0)
        self.assertEqual(len(by_case), 11)
        for variants in by_case.values():
            row = variants[0]
            self.assertEqual(len(variants), 48 if row["branch"] == "explicit_cardinality"
                             else 4 if row["subtype"] == "injective_matching" else 8)

    def test_offsets_preserve_gap_or_empty_set(self):
        for row in self.rows:
            if row["branch"] != "explicit_cardinality":
                continue
            offset = row["quantity_offset"]
            for i in (1, 2):
                counts = row[f"gold{i}"]["cardinalities"]
                ordered = sorted(counts.values())
                if row["subtype"] == "empty_set_boundary":
                    self.assertEqual(ordered, [0, 4 + offset])
                elif row["subtype"] == "small_cardinality_gap":
                    self.assertEqual(ordered, [6 + offset, 8 + offset])
                else:
                    self.assertEqual(ordered, [3 + offset, 12 + offset])

    def test_template_pairing_and_entity_reversal(self):
        by_base = defaultdict(list)
        for row in self.rows:
            by_base[row["base_pair_id"]].append(row)
        self.assertEqual(len(by_base), 96)
        for siblings in by_base.values():
            self.assertEqual(len(siblings), 2)
            self.assertNotEqual(siblings[0]["Target1"], siblings[1]["Target1"])
            for i in (1, 2):
                self.assertEqual(siblings[0][f"Context{i}"], siblings[1][f"Context{i}"])
                self.assertEqual(siblings[0][f"context{i}_id"], siblings[1][f"context{i}_id"])
        for row in self.rows:
            for i in (1, 2):
                canonical = row[f"gold{i}"]["relation_A_to_B"]
                subject_more = canonical == "more" if row["target_entity_order"] == "A_B" else canonical == "fewer"
                self.assertEqual(subject_more, i == 1)

    def test_validator_rejects_corrupt_or_incomplete_data(self):
        mutations = (
            lambda rows: rows.pop(),
            lambda rows: rows.__setitem__(0, copy.deepcopy(rows[1])),
            lambda rows: rows[0].__setitem__("Context1", "word " * 21),
            lambda rows: rows[0].__setitem__("correct_target_for_context1", "Target2"),
            lambda rows: rows[0]["gold1"]["cardinalities"].__setitem__("A", 0),
            lambda rows: rows[0].__setitem__("target_template_id", "unknown"),
        )
        for mutate in mutations:
            rows = copy.deepcopy(self.rows)
            mutate(rows)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                dataset.validate(rows)

    def test_exports_reproducible_and_hashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            manifest = dataset.generate(out)
            self.assertEqual(manifest["unique_contexts"], 96)
            self.assertEqual(manifest["context_records"], 384)
            for name, digest in manifest["file_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.iterdir()})
            probes = [json.loads(line) for line in (out / "probes.jsonl").read_text().splitlines()]
            self.assertEqual(len({p["probe_id"] for p in probes}), 384)
            self.assertEqual(len({p["context_id"] for p in probes}), 96)


class AggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def predictions(self, correct=lambda row: True):
        return [dict(pair_id=row["pair_id"],
                     prediction_context1="Target1" if correct(row) else "Target2",
                     prediction_context2="Target2" if correct(row) else "Target1") for row in self.rows]

    def test_perfect_wrong_constant_and_tied_predictions(self):
        self.assertEqual(report.score(self.predictions())[0]["accuracy"], 1.0)
        self.assertEqual(report.score(self.predictions(lambda row: False))[0]["accuracy"], 0.0)
        for label, expected in (("Target1", 0.5), ("Target2", 0.5), ("tie", 0.0)):
            predictions = [dict(pair_id=row["pair_id"], prediction_context1=label, prediction_context2=label) for row in self.rows]
            summary, _ = report.score(predictions)
            self.assertEqual(summary["accuracy"], expected)
            self.assertEqual(summary["ties"], 384 if label == "tie" else 0)

    def test_equal_branches_despite_unequal_row_counts(self):
        for branch in ("explicit_cardinality", "structural_cardinality"):
            summary, _ = report.score(self.predictions(lambda row: row["branch"] == branch))
            self.assertAlmostEqual(summary["accuracy"], 0.5)

    def test_subtype_case_and_template_weights(self):
        expectations = (
            (lambda row: row["case_id"] == "coins_small_gap", 1 / 6),
            (lambda row: row["subtype"] == "injective_matching", 1 / 4),
            (lambda row: row["subtype"] == "equal_capacity_occupancy", 1 / 4),
            (lambda row: row["case_id"] == "jars_lids", 1 / 16),
            (lambda row: row["case_id"] == "cartons_marbles", 1 / 16),
            (lambda row: row["target_template_id"] == "more_fewer", 1 / 2),
            (lambda row: row["branch"] == "explicit_cardinality" and row["number_form"] == "digits", 1 / 4),
        )
        for predicate, expected in expectations:
            with self.subTest(expected=expected):
                self.assertAlmostEqual(report.score(self.predictions(predicate))[0]["accuracy"], expected)
        self.assertTrue(math.isclose(sum(report.pair_weights(self.rows).values()), 1))

    def test_missing_duplicate_unknown_and_invalid_predictions_rejected(self):
        mutations = (
            lambda p: p.pop(),
            lambda p: p.append(copy.deepcopy(p[0])),
            lambda p: p[0].__setitem__("pair_id", "unknown"),
            lambda p: p[0].__setitem__("prediction_context1", "more"),
            lambda p: p[0].pop("prediction_context2"),
        )
        for mutate in mutations:
            predictions = self.predictions()
            mutate(predictions)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                report.score(predictions)

    def test_report_cli_with_synthetic_predictions_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset.generate(root / "generated")
            path = root / "predictions.jsonl"
            # Synthetic branch-only correctness must yield 50%, rather than 75%.
            path.write_text("".join(json.dumps(p) + "\n" for p in self.predictions(lambda row: row["branch"] == "explicit_cardinality")))
            command = [sys.executable, str(dataset.ROOT / "report.py"), "--pairs", str(root / "generated/pairs.jsonl"),
                       "--predictions", str(path), "--output-dir", str(root / "results")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("50.00%", result.stdout)
            summary = json.loads((root / "results/summary.json").read_text())
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual((root / "results/input_predictions.jsonl").read_bytes(), path.read_bytes())
            self.assertEqual(summary["predictions_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
