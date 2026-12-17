"""Regression tests for the integrated, fixed-inventory design."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data.quantitative_properties import event_pairs, report
from data.quantitative_properties.test_report import records


class EventPairsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: report.load_dataset(name, include_event_pairs=True)
                    for name in event_pairs.SPECS}

    def test_meaning_and_balance(self):
        for name, n in ((event_pairs.ARITHMETIC, 244), ("additive_updates", 200),
                        ("multiplicative_updates", 140)):
            rows, weights, _ = self.data[name]
            self.assertEqual(len(rows), n)
            self.assertEqual(len(weights), n)
            self.assertEqual(len({tuple(row[k] for k in ("Context1", "Context2", "Target1", "Target2"))
                                  for row in rows}), n)
            by_event = defaultdict(set)
            contrasts = defaultdict(Counter)
            for r in rows:
                if r["design"] != "vary_event":
                    continue
                self.assertEqual(r["gold1"]["initial"], r["gold2"]["initial"])
                self.assertEqual(r["Context1"].split(". ")[0], r["Context2"].split(". ")[0])
                self.assertNotEqual(r["operation1"], r["operation2"])
                if name == event_pairs.ARITHMETIC:
                    self.assertEqual(sum(a != b for a, b in zip(r["Context1"].split(),
                                                               r["Context2"].split(), strict=True)), 1)
                contrasts[r["family_id"]][r["contrast_id"]] += weights[r["pair_id"]]
                for i in (1, 2):
                    counts = r[f"gold{i}"]["final"]
                    a, b = (counts[k] for k in r["target_entity_order"].split("_"))
                    self.assertTrue(all(type(x) is int and x >= 0 for x in (a, b)))
                    truths = {"more": a > b, "fewer": a < b, "equal": a == b, "unequal": a != b}
                    for j in (1, 2):
                        self.assertEqual(truths[r[f"target{j}_relation"]], i == j)
                    by_event[r["family_id"], r["actor"], r[f"operation{i}"]].add(a == b)
            self.assertTrue(all(results == {True, False} for results in by_event.values()))
            for counter in contrasts.values():
                self.assertEqual(set(counter), set(event_pairs.add.CONTRASTS))
                for weight in counter.values():
                    self.assertAlmostEqual(weight, sum(counter.values()) / 4)

    def test_headlines_and_controls(self):
        for name, (rows, weights, _) in self.data.items():
            controls, cw, mapping = report.control_design(name, rows, weights)
            self.assertEqual(len(controls), len(rows))
            for r in rows + controls:
                for field in ("Context1", "Context2", "Target1", "Target2"):
                    self.assertNotIn(" 1 coins", r[field])
                    self.assertLessEqual(len(r[field].split()), 20)
            for pid in weights:
                self.assertEqual(cw[mapping[pid]], weights[pid])
            for method in report.SCORING_METHODS:
                for pairs, w in ((rows, weights), (controls, cw)):
                    scores = records(pairs, lambda r: r["design"] == "vary_event")
                    result, _ = report.score(scores, pairs, w, scoring_method=method)
                    self.assertAlmostEqual(result["accuracy"], .375 if name == event_pairs.ARITHMETIC else .5)
                    self.assertEqual(result["breakdowns"]["design"]["vary_start"]["accuracy"], 0)
                    self.assertEqual(result["breakdowns"]["design"]["vary_event"]["accuracy"], 1)

    def test_zero_consistency_and_property_weights(self):
        rows, weights, _ = self.data[event_pairs.ARITHMETIC]
        perfect, _ = report.score(records(rows), rows, weights)
        self.assertEqual(perfect["zero_input_check"], dict(matched_groups=8, all_four_correct=8, accuracy=1))
        for prop in event_pairs.boundary.PROPERTIES:
            result, _ = report.score(records(rows, lambda r: r["property_id"] == prop), rows, weights)
            self.assertAlmostEqual(result["accuracy"], .25)
        scores = records(rows, lambda r: r.get("operation") != "zero_divide_two")
        partial, _ = report.score(scores, rows, weights)
        self.assertAlmostEqual(partial["accuracy"], .875)
        self.assertEqual(partial["zero_input_check"]["accuracy"], 0)
        self.assertEqual(partial["breakdowns"]["property_id"]["zero_input"]["accuracy"], .5)

    def test_round_trip(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "pairs.jsonl"
            for name, (rows, weights, raw) in self.data.items():
                p.write_bytes(raw)
                self.assertEqual(report.load_dataset(name, p, include_event_pairs=True), (rows, weights, raw))
                p.write_bytes(report.encode_records(rows[:-1]))
                with self.assertRaisesRegex(ValueError, "Expanded pairs differ"):
                    report.load_dataset(name, p, include_event_pairs=True)
                original, _, _ = report.load_dataset(name)
                self.assertFalse(any("design" in r for r in original))
