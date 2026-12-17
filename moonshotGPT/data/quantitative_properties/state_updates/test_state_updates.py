"""Verify event execution, controlled reversals, compact design, and balanced scores."""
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

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.state_updates import generate as dataset
from data.quantitative_properties.state_updates import report


class StateUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def predictions(self, correct=lambda row: True):
        return [dict(pair_id=r["pair_id"], prediction_context1="Target1" if correct(r) else "Target2",
                     prediction_context2="Target2" if correct(r) else "Target1") for r in self.rows]

    def test_design_counts_and_word_limits(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 120)
        self.assertEqual(Counter(r["contrast_id"] for r in self.rows),
                         {"greater_less": 24, "equal_greater": 24, "equal_unequal": 48, "equal_less": 24})
        self.assertEqual(set(Counter(r["family_id"] for r in self.rows).values()), {20})
        self.assertEqual(len({r[f"context{i}_id"] for r in self.rows for i in (1, 2)}), 18)
        self.assertEqual(len({r[f"Context{i}"] for r in self.rows for i in (1, 2)}), 18)
        for row in self.rows:
            for i in (1, 2):
                self.assertLessEqual(len(row[f"Context{i}"].split()), 20)
                self.assertLessEqual(len(row[f"Target{i}"].split()), 20)
                self.assertEqual(row[f"correct_target_for_context{i}"], f"Target{i}")

    def test_events_fixed_while_final_relation_changes(self):
        for family in dataset.FAMILIES:
            group = [c for c in dataset.contexts() if c["family_id"] == family["family_id"]]
            self.assertEqual({c["gold"]["relation_A_to_B"] for c in group}, {"more", "equal", "fewer"})
            self.assertEqual(len({json.dumps(c["gold"]["event"], sort_keys=True) for c in group}), 1)
            self.assertEqual(len({c["gold"]["initial"]["B"] for c in group}), 1)
            self.assertEqual(len({c["gold"]["initial_relation"] for c in group}), 1)
            self.assertEqual({c["gold"]["transition"] for c in group},
                             {"preserves_order", "reaches_equality", "crosses_order"})
            self.assertEqual(len({c["context"].split(". ", 1)[1] for c in group}), 1)

    def test_arithmetic_conservation_and_gap_changes(self):
        expected_gap_change = dict(target_gain=2, target_loss=-2, reference_gain=-2,
                                   reference_loss=2, reference_to_target=4, target_to_reference=-4)
        for context in dataset.contexts():
            g = context["gold"]
            self.assertEqual(g["final_gap"] - g["initial_gap"], expected_gap_change[context["family_id"]])
            self.assertTrue(all(n >= 0 for n in g["final"].values()))
            total_change = sum(g["final"].values()) - sum(g["initial"].values())
            expected = {"external_gain": 2, "external_loss": -2, "transfer": 0}[g["event"]["kind"]]
            self.assertEqual(total_change, expected)
        g = dataset.update_gold({"A": 4, "B": 8}, dict(kind="transfer", giver="B", receiver="A", amount=3))
        self.assertEqual(g["final"], {"A": 7, "B": 5})

    def test_impossible_events_rejected(self):
        for initial, event in (
            ({"A": -1, "B": 2}, dict(kind="external_gain", actor="A", amount=2)),
            ({"A": 1, "B": 2}, dict(kind="external_loss", actor="A", amount=2)),
            ({"A": 1, "B": 2}, dict(kind="transfer", giver="A", receiver="B", amount=2)),
            ({"A": 3, "B": 2}, dict(kind="transfer", giver="A", receiver="A", amount=1)),
            ({"A": 3, "B": 2}, dict(kind="external_gain", actor="A", amount=True)),
        ):
            with self.subTest(event=event), self.assertRaises(ValueError):
                dataset.update_gold(initial, event)

    def test_controlled_target_perspectives_and_wordings(self):
        groups = defaultdict(dict)
        for r in self.rows:
            key = (r["family_id"], r["contrast_id"], r["comparison_direction"], r["target_template_id"])
            groups[key][r["target_entity_order"]] = r
        for group in groups.values():
            a, b = group["A_B"], group["B_A"]
            for i in (1, 2):
                self.assertEqual(a[f"Context{i}"], b[f"Context{i}"])
                self.assertEqual(a[f"gold{i}"], b[f"gold{i}"])
                self.assertEqual(a[f"context{i}_id"], b[f"context{i}_id"])
                if a[f"target{i}_relation"] in ("more", "fewer"):
                    self.assertNotEqual(a[f"target{i}_relation"], b[f"target{i}_relation"])
                else:
                    self.assertEqual(a[f"target{i}_relation"], b[f"target{i}_relation"])
        variants = Counter(r["base_pair_id"] for r in self.rows)
        self.assertEqual(len(variants), 60)
        self.assertEqual(set(variants.values()), {2})

    def test_independent_weights_and_extreme_scores(self):
        weights = report.pair_weights(self.rows)
        self.assertAlmostEqual(math.fsum(weights.values()), 1)
        for contrast in dataset.CONTRASTS:
            self.assertAlmostEqual(sum(weights[r["pair_id"]] for r in self.rows if r["contrast_id"] == contrast), 0.25)
        for family in dataset.FAMILIES:
            self.assertAlmostEqual(sum(weights[r["pair_id"]] for r in self.rows if r["family_id"] == family["family_id"]), 1 / 6)
        self.assertEqual(report.score(self.predictions())[0]["accuracy"], 1)
        self.assertEqual(report.score(self.predictions(lambda r: False))[0]["accuracy"], 0)
        self.assertEqual(report.score(self.predictions(lambda r: r["contrast_id"] == "equal_unequal"))[0]["accuracy"], 0.25)
        for label, expected in (("Target1", 0.5), ("Target2", 0.5), ("tie", 0)):
            predictions = [dict(pair_id=r["pair_id"], prediction_context1=label, prediction_context2=label) for r in self.rows]
            self.assertEqual(report.score(predictions)[0]["accuracy"], expected)

    def test_corrupt_data_and_predictions_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["gold1"]["final"]["A"] += 1
        with self.assertRaises(ValueError):
            dataset.validate(rows)
        with self.assertRaises(ValueError):
            dataset.validate(self.rows[:-1])
        with self.assertRaises(ValueError):
            report.score(self.predictions()[:-1])
        with self.assertRaises(ValueError):
            report.score(self.predictions() + self.predictions()[:1])

    def test_saved_artifacts_reproducible_and_report_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            m = dataset.generate(root / "generated")
            first = {p.name: p.read_bytes() for p in (root / "generated").iterdir()}
            dataset.generate(root / "generated")
            self.assertEqual(first, {p.name: p.read_bytes() for p in (root / "generated").iterdir()})
            for name, digest in m["file_sha256"].items():
                self.assertEqual(hashlib.sha256((root / "generated" / name).read_bytes()).hexdigest(), digest)
            predictions = root / "predictions.jsonl"
            dataset.write_jsonl(predictions, self.predictions(lambda r: r["contrast_id"] == "equal_unequal"))
            cmd = [sys.executable, str(dataset.ROOT / "report.py"), "--predictions", str(predictions),
                   "--pairs", str(root / "generated/pairs.jsonl"), "--output-dir", str(root / "report")]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("25.00%", result.stdout)
            self.assertEqual(json.loads((root / "report/summary.json").read_text())["accuracy"], 0.25)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
