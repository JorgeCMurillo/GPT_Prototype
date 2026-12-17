"""Check rational scaling, whole objects, outcome coverage and target perspectives."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.state_updates.multiplicative import generate as dataset


class MultiplicativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def test_four_scaling_operations_and_unchanged_other_person(self):
        for operation, initial, expected in (("double", 4, 8), ("triple", 3, 9),
                                             ("halve", 12, 6), ("reduce_to_third", 18, 6)):
            for actor in ("A", "B"):
                other = "B" if actor == "A" else "A"
                counts = {actor: initial, other: 7}
                gold = dataset.scale_gold(counts, operation, actor)
                self.assertEqual(gold["final"][actor], expected)
                self.assertEqual(gold["final"][other], 7)
                self.assertEqual(gold["external_coin_change"], expected - initial)

    def test_exact_division_and_valid_counts_required(self):
        for counts, operation, actor in (({"A": 7, "B": 8}, "halve", "A"),
                                          ({"A": 8, "B": 8}, "reduce_to_third", "A"),
                                          ({"A": -3, "B": 8}, "double", "A"),
                                          ({"A": True, "B": 8}, "double", "A"),
                                          ({"A": 3, "B": 8}, "quadruple", "A"),
                                          ({"A": 3, "B": 8}, "double", "C")):
            with self.subTest(counts=counts, operation=operation), self.assertRaises(ValueError):
                dataset.scale_gold(counts, operation, actor)

    def test_core_size_and_word_limits(self):
        dataset.validate(self.rows)
        core = dataset.contexts()
        self.assertEqual(len(core), 24)
        self.assertEqual(len({c["context"] for c in core}), 24)
        self.assertEqual(Counter(c["operation"] for c in core), {"double": 6, "triple": 6, "halve": 6, "reduce_to_third": 6})
        self.assertEqual(len(self.rows), 80)
        self.assertEqual(Counter(r["contrast_id"] for r in self.rows),
                         {"greater_less": 16, "equal_greater": 16, "equal_unequal": 32, "equal_less": 16})
        for row in self.rows:
            for i in (1, 2):
                self.assertLessEqual(len(row[f"Context{i}"].split()), 20)
                self.assertLessEqual(len(row[f"Target{i}"].split()), 20)
                self.assertEqual(row[f"correct_target_for_context{i}"], f"Target{i}")

    def test_fixed_events_and_initial_order_cover_all_transitions(self):
        for family in dataset.FAMILIES:
            group = [c for c in dataset.contexts() if c["family_id"] == family["family_id"]]
            self.assertEqual({c["expected_relation"] for c in group}, {"more", "equal", "fewer"})
            self.assertEqual({c["gold"]["transition"] for c in group}, {"crosses_order", "reaches_equality", "preserves_order"})
            self.assertEqual(len({c["gold"]["initial_relation"] for c in group}), 1)
            self.assertEqual(len({c["event_text"] for c in group}), 1)

    def test_targets_reversed_with_identical_contexts(self):
        groups = defaultdict(dict)
        for row in self.rows:
            groups[row["family_id"], row["contrast_id"], row["comparison_direction"]][row["target_entity_order"]] = row
            subject, reference = row["target_entity_order"].split("_")
            for i in (1, 2):
                g = row[f"gold{i}"]
                a, b = g["final"][subject], g["final"][reference]
                truth = {"more": a > b, "fewer": a < b, "equal": a == b, "unequal": a != b}
                self.assertTrue(truth[row[f"target{i}_relation"]])
                self.assertEqual(sum(truth[row[f"target{j}_relation"]] for j in (1, 2)), 1)
        for group in groups.values():
            self.assertEqual(set(group), {"A_B", "B_A"})
            for i in (1, 2):
                self.assertEqual(group["A_B"][f"Context{i}"], group["B_A"][f"Context{i}"])
                self.assertEqual(group["A_B"][f"gold{i}"], group["B_A"][f"gold{i}"])

    def test_corrupt_or_missing_rows_rejected(self):
        with self.assertRaises(ValueError):
            dataset.validate(self.rows[:-1])
        rows = copy.deepcopy(self.rows)
        rows[0]["gold1"]["final"]["A"] += 1
        with self.assertRaises(ValueError):
            dataset.validate(rows)

    def test_generated_exports_hashed_and_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            m = dataset.generate(out)
            self.assertEqual(m["paired_rows"], 80)
            self.assertEqual(m["unique_contexts"], 24)
            self.assertTrue(m["aggregate_score_defined"])
            self.assertEqual(m["default_scoring_method"], "ewok_context_sensitivity")
            self.assertEqual(len((out / "probes.jsonl").read_text().splitlines()), 160)
            for name, digest in m["file_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
