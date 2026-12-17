"""Checks for temporal pilot validity, periodic wrap-around, and anti-shortcut invariants."""
import unittest

from data.temporal_relations_pilot.generate import (
    DAYS_OF_WEEK,
    MONTHS,
    build,
    duration_gold,
    graph_gold,
    interval_boundary_graph_gold,
    overlap_gold,
    point_schedule_gold,
    target_sentence,
    validate,
)


class TemporalGoldTests(unittest.TestCase):
    def test_periodic_midnight_wrap_and_anchor_requirement(self):
        res = point_schedule_gold(
            {"A": 23 * 60, "B": 1 * 60}, [], span_anchor=22 * 60, cycle_len=1440
        )
        self.assertEqual(res["relation"], "before")
        self.assertEqual(res["final"], {"A": 60, "B": 180})
        with self.assertRaises(ValueError):
            point_schedule_gold({"A": 23 * 60, "B": 1 * 60}, [], span_anchor=None, cycle_len=1440)

    def test_periodic_frame_flips_order_for_same_months(self):
        feb, nov = MONTHS.index("February"), MONTHS.index("November")
        linear = point_schedule_gold(
            {"A": feb, "B": nov}, [], span_anchor=MONTHS.index("January"), cycle_len=12
        )
        winter = point_schedule_gold(
            {"A": feb, "B": nov}, [], span_anchor=MONTHS.index("October"), cycle_len=12
        )
        self.assertEqual(linear["relation"], "before")
        self.assertEqual(winter["relation"], "after")

    def test_week_wrap_orders_saturday_before_monday(self):
        sat, mon = DAYS_OF_WEEK.index("Saturday"), DAYS_OF_WEEK.index("Monday")
        res = point_schedule_gold(
            {"A": sat, "B": mon}, [], span_anchor=DAYS_OF_WEEK.index("Friday"), cycle_len=7
        )
        self.assertEqual(res["relation"], "before")

    def test_delay_without_crossing_preserves_order(self):
        before_case = point_schedule_gold(
            {"A": 9 * 60, "B": 13 * 60}, [{"op": "shift", "event": "A", "delta": 120}]
        )
        after_case = point_schedule_gold(
            {"A": 13 * 60, "B": 11 * 60}, [{"op": "shift", "event": "A", "delta": 120}]
        )
        self.assertEqual(before_case["relation"], "before")
        self.assertEqual(before_case["transition"], "narrows_preserves_order")
        self.assertEqual(after_case["relation"], "after")
        self.assertEqual(after_case["transition"], "widens_preserves_order")

    def test_equal_shift_preserves_gap(self):
        res = point_schedule_gold(
            {"A": 9 * 60, "B": 11 * 60},
            [{"op": "shift", "event": "A", "delta": 120}, {"op": "shift", "event": "B", "delta": 120}],
        )
        self.assertEqual(res["relation"], "before")
        self.assertEqual(res["transition"], "same_gap")

    def test_duration_shift_window_invariance_and_invalid_duration(self):
        res = duration_gold(
            {"A": (540, 630), "B": (840, 900)},
            [{"op": "shift_window", "event": "A", "delta": 120}],
        )
        self.assertEqual(res["relation"], "longer")
        self.assertEqual(res["final_durations"], {"A": 90, "B": 60})
        self.assertEqual(res["transition"], "same_gap")
        with self.assertRaises(ValueError):
            duration_gold({"A": 30, "B": 60}, [{"op": "shorten", "event": "A", "delta": 30}])

    def test_overlap_linear_cyclic_and_boundary_rejection(self):
        self.assertEqual(overlap_gold(14 * 60, 16 * 60, 15 * 60)["relation"], "during")
        self.assertEqual(overlap_gold(14 * 60, 16 * 60, 16 * 60 + 30)["relation"], "after")
        self.assertEqual(overlap_gold(14 * 60, 16 * 60, 13 * 60 + 30)["relation"], "before")
        midnight = overlap_gold(22 * 60, 2 * 60, 30, span_anchor=21 * 60, cycle_len=1440)
        self.assertEqual(midnight["relation"], "during")
        with self.assertRaises(ValueError):
            overlap_gold(14 * 60, 16 * 60, 14 * 60)

    def test_graphs_require_entailment_and_consistency(self):
        self.assertEqual(graph_gold([("A", "C"), ("C", "B")], "before", "after")["relation"], "before")
        with self.assertRaises(ValueError):
            graph_gold([("A", "C"), ("B", "C")], "before", "after")
        with self.assertRaises(ValueError):
            graph_gold([("A", "C"), ("C", "A")], "before", "after")
        self.assertEqual(
            interval_boundary_graph_gold([("S_start", "P"), ("P", "S_end")])["relation"], "during"
        )
        with self.assertRaises(ValueError):
            interval_boundary_graph_gold([("S_start", "P"), ("S_start", "S_end")])

    def test_authored_pilot_structure_and_anti_shortcuts(self):
        scenes, boundaries = build()
        validate(scenes, boundaries)
        self.assertEqual(len(scenes), 30)
        self.assertEqual(len(boundaries), 3)
        by_id = {s["scenario_id"]: s for s in scenes}

        # All 3 core categories represented.
        categories = {s["category"] for s in scenes}
        self.assertEqual(categories, {"chronology_order", "duration_timescale", "interval_overlap"})

        # Every binary pair has single-word contrasting targets of equal word count.
        for s in scenes:
            t1 = target_sentence(s, s["concepts"][0]).split()
            t2 = target_sentence(s, s["concepts"][1]).split()
            self.assertEqual(len(t1), len(t2), f"Unequal word count in {s['scenario_id']}")
            diffs = [i for i, (w1, w2) in enumerate(zip(t1, t2)) if w1 != w2]
            self.assertEqual(len(diffs), 1, f"Expected single-word diff in {s['scenario_id']}")

        # Indirect order cues must not leak 'before' or 'after' into contexts.
        for sid in ("order_indirect_already_present", "order_indirect_footprints"):
            for c in by_id[sid]["contexts"]:
                low = c["text"].lower()
                self.assertNotIn("before", low)
                self.assertNotIn("after", low)

        # Anti-echoing inversion must oppose context connective and target label.
        inv = by_id["order_nonnumeric_inversion"]["contexts"]
        self.assertIn("after", inv[0]["text"].lower())
        self.assertEqual(inv[0]["gold"]["relation"], "before")
        self.assertIn("before", inv[1]["text"].lower())
        self.assertEqual(inv[1]["gold"]["relation"], "after")

        # Non-numeric before-only overlap must not leak 'during' or 'after'.
        for c in by_id["overlap_nonnumeric_before_only"]["contexts"]:
            low = c["text"].lower()
            self.assertNotIn("during", low)
            self.assertNotIn("after", low)

        # Clause-sequence swap overlap must have exact same word multiset in C1 and C2.
        seq = by_id["overlap_nonnumeric_event_sequence"]["contexts"]
        words = lambda txt: sorted(w.strip(".,") for w in txt.split())
        self.assertEqual(words(seq[0]["text"]), words(seq[1]["text"]))

        # Boundary sets reference valid pair IDs and cover 3 distinct relations.
        pair_ids = set(by_id)
        for b in boundaries:
            self.assertEqual(len(b["contexts"]), 3)
            self.assertTrue(set(b["related_pair_ids"]) <= pair_ids)


if __name__ == "__main__":
    unittest.main()
