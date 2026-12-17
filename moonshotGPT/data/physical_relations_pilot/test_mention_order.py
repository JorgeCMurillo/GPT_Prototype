"""Check the fit diagnostic independently of model predictions."""
import unittest
from itertools import product

from data.physical_relations_pilot import report
from data.physical_relations_pilot.fit import mention_order as order


class MentionOrderTests(unittest.TestCase):
    def test_crossing_and_core_exclusion(self):
        rows, weights, _ = report.load_dataset("fit_mention_order")
        self.assertEqual(len(rows), 40)
        self.assertEqual(sum("source_pair_id" in r for r in rows), 8)
        self.assertEqual(set(weights.values()), {0.025})
        core, _, _ = report.load_dataset("all")
        self.assertFalse(set(weights).intersection(r["pair_id"] for r in core))
        for scene in order.SCENES:
            grid = {(r["successful_entity_position"], r["target_success_position"]): r
                    for r in rows if r["scenario_group_id"] == scene}
            self.assertEqual(set(grid), set(product(order.POSITIONS, repeat=2)))
            for cp, tp in grid:
                for i in (1, 2):
                    self.assertEqual(grid[cp,tp][f"Context{i}"], grid[cp,"first"][f"Context{i}"])
                    self.assertEqual(grid[cp,tp][f"Target{i}"], grid["first",tp][f"Target{i}"])
                    self.assertEqual(grid[cp,tp][f"gold{i}"], grid["first","first"][f"gold{i}"])

    def test_order_matching_does_not_predict_success(self):
        rows, w, _ = report.load_dataset("fit_mention_order")
        records = []
        for r in rows:
            match = r["successful_entity_position"] == r["target_success_position"]
            values = (0, -1, -1, 0) if match else (-1, 0, 0, -1)
            records.append(dict(pair_id=r["pair_id"], **dict(zip(report.SCORE_FIELDS, values))))
        for method in report.SCORING_METHODS:
            summary, _ = report.score(records, rows, w, scoring_method=method)
            slices = summary["diagnostic_slices"]
            self.assertEqual(slices["mention_order_match"]["same"]["accuracy"], 1)
            self.assertEqual(slices["mention_order_match"]["reversed"]["accuracy"], 0)
            for pos in order.POSITIONS:
                self.assertEqual(slices["successful_entity_position"][pos]["accuracy"], 0.5)
