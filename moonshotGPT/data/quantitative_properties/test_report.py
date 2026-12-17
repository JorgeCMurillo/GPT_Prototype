"""Check scoring axes, balanced ability weights and optional matched controls."""
import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties import report


def records(rows, correct=lambda row: True):
    return [dict(pair_id=row["pair_id"], score_reduction="mean",
                 **dict(zip(report.SCORE_FIELDS, (0, -2, -2, 0) if correct(row) else (-2, 0, 0, -2))))
            for row in rows]


class QuantitativeReportTests(unittest.TestCase):
    def test_default_compares_same_target_across_contexts(self):
        rows, _, _ = report.load_dataset("multiplicative_updates")
        rows = rows[:1]
        weights = {rows[0]["pair_id"]: 1}
        # Both targets prefer the correct context, but C1 prefers the wrong target.
        likelihoods = [dict(pair_id=rows[0]["pair_id"], **dict(zip(report.SCORE_FIELDS, (-8, -1, -9, 0))))]
        summary, _ = report.score(likelihoods, rows, weights)
        self.assertEqual(summary["scoring_method"], "ewok_context_sensitivity")
        self.assertEqual(summary["judgment_axis"], "target")
        self.assertEqual(summary["accuracy"], 1)
        completion, _ = report.score(likelihoods, rows, weights, scoring_method="completion_choice")
        self.assertEqual(completion["accuracy"], 0.5)
        self.assertEqual(completion["judgment_axis"], "context")

    def test_average_directional_correctness_and_ties(self):
        rows, _, _ = report.load_dataset("multiplicative_updates")
        rows, weights = rows[:1], {rows[0]["pair_id"]: 1}
        # A huge first margin must not hide a wrong second direction.
        data = [dict(pair_id=rows[0]["pair_id"], **dict(zip(report.SCORE_FIELDS, (0, 0, -100, -1))))]
        summary, _ = report.score(data, rows, weights)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["accuracy_direction1"], 1)
        self.assertEqual(summary["accuracy_direction2"], 0)
        for field in report.SCORE_FIELDS:
            data[0][field] = -1
        summary, _ = report.score(data, rows, weights)
        self.assertEqual(summary["accuracy"], 0)
        self.assertEqual(summary["ties"], 2)

    def test_balanced_coverage_for_all_abilities(self):
        for name in report.DATASETS:
            with self.subTest(subcategory=name):
                rows, weights, _ = report.load_dataset(name)
                self.assertAlmostEqual(math.fsum(weights.values()), 1)
                contrast_weights = ({"greater_less": 0.125, "equal_greater": 0.25, "equal_unequal": 0.375, "equal_less": 0.25}
                                    if name == "arithmetic_boundary_properties" else
                                    {"determined_undetermined": 1.0} if name == "comparison_chain_determinacy" else
                                    {c: 0.25 for c in ("greater_less", "equal_greater", "equal_unequal", "equal_less")})
                for contrast in contrast_weights:
                    self.assertAlmostEqual(sum(weights[r["pair_id"]] for r in rows if r["contrast_id"] == contrast), contrast_weights[contrast])
                selected = "determined_undetermined" if name == "comparison_chain_determinacy" else "equal_unequal"
                summary, _ = report.score(records(rows, lambda r: r["contrast_id"] == selected), rows, weights)
                self.assertAlmostEqual(summary["accuracy"], contrast_weights[selected])
                self.assertEqual(report.score(records(rows), rows, weights)[0]["accuracy"], 1)
                self.assertEqual(report.score(records(rows, lambda r: False), rows, weights)[0]["accuracy"], 0)
                field = {"multiplicative_updates": "operation", "cardinality_invariance": "transformation_type"}.get(name)
                if field:
                    for value in {r[field] for r in rows}:
                        self.assertAlmostEqual(sum(weights[r["pair_id"]] for r in rows if r[field] == value), 0.25)

    def test_invalid_likelihoods_and_record_coverage_rejected(self):
        rows, weights, _ = report.load_dataset("additive_updates")
        valid = records(rows)
        for candidate in (valid[:-1], valid + valid[:1], valid + [dict(valid[0], pair_id="unknown")]):
            with self.assertRaises(ValueError):
                report.score(candidate, rows, weights)
        for value in (None, True, "-1.0", float("nan"), float("inf")):
            candidate = copy.deepcopy(valid)
            candidate[0][report.SCORE_FIELDS[0]] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                report.score(candidate, rows, weights)
        candidate = copy.deepcopy(valid)
        candidate[0]["score_reduction"] = "sum"
        with self.assertRaises(ValueError):
            report.score(candidate, rows, weights)
        with self.assertRaises(ValueError):
            report.score([dict(pair_id=r["pair_id"], prediction_context1="Target1", prediction_context2="Target2")
                          for r in rows], rows, weights)

    def test_control_weights_and_matched_outcomes(self):
        for name, expected_count in (("additive_updates", 120), ("multiplicative_updates", 80),
                                     ("cardinality_invariance", 40), ("arithmetic_boundary_properties", 124),
                                     ("additive_number_variants", 720)):
            with self.subTest(subcategory=name):
                rows, weights, _ = report.load_dataset(name)
                controls, control_weights, mapping = report.control_design(name, rows, weights)
                self.assertEqual(len(controls), expected_count)
                self.assertAlmostEqual(sum(control_weights.values()), 1)
                _, core_items = report.score(records(rows), rows, weights)
                summary, control_items = report.score(records(controls, lambda r: False), controls, control_weights)
                self.assertEqual(summary["accuracy"], 0)
                outcomes, matches = report.matched_outcomes(core_items, control_items, mapping)
                self.assertEqual(len(matches), len(rows))
                self.assertAlmostEqual(outcomes["core_only_correct"], 1)
                self.assertAlmostEqual(sum(outcomes.values()), 1)
                _, core_items = report.score(records(rows, lambda r: False), rows, weights)
                _, control_items = report.score(records(controls), controls, control_weights)
                outcomes, _ = report.matched_outcomes(core_items, control_items, mapping)
                self.assertAlmostEqual(outcomes["control_only_correct"], 1)

    def test_cli_defaults_optional_controls_and_no_overwrite(self):
        script = Path(report.__file__)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in report.DATASETS:
                rows, weights, _ = report.load_dataset(name)
                scores_path = root / (name + ".jsonl")
                scores_path.write_bytes(report.encode_records(records(rows)))
                cmd = [sys.executable, str(script), "--subcategory", name, "--scores", str(scores_path),
                       "--output-dir", str(root / name)]
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                saved = json.loads((root / name / "summary.json").read_text())
                self.assertEqual(saved["scoring_method"], report.DEFAULT_SCORING_METHOD)
                self.assertEqual(saved["accuracy"], 1)
                self.assertFalse(saved["controls_evaluated"])
                self.assertFalse((root / name / "control_item_scores.jsonl").exists())
                self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
                if name in report.CONTROL_SUBCATEGORIES:
                    controls, _, _ = report.control_design(name, rows, weights)
                    control_path = root / (name + "_controls.jsonl")
                    control_path.write_bytes(report.encode_records(records(controls, lambda r: False)))
                    cmd[-1] += "_controls"
                    result = subprocess.run(cmd + ["--control-scores", str(control_path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    saved = json.loads((root / (name + "_controls") / "summary.json").read_text())
                    self.assertEqual(saved["accuracy"], 1)
                    self.assertEqual(saved["controls"]["accuracy"], 0)
                    self.assertAlmostEqual(saved["controls"]["matched_outcomes"]["core_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
