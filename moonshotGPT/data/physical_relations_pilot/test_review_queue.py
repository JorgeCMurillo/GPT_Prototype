"""Review decisions are advisory. They must stay tied to the exact reviewed text."""
from unittest import TestCase
from data.physical_relations_pilot import report, review_queue
from data.physical_dynamics_pilot import review_labels as reviews


class ReviewQueueTests(TestCase):
    def test_coverage_and_saved_queue(self):
        rows, _, original = report.load_base_dataset("all")
        labels = review_queue.read_labels()
        self.assertEqual(len(rows), len(labels))
        self.assertEqual({r["pair_id"] for r in rows}, set(labels))
        queue = review_queue.render_queue(rows, labels)
        self.assertEqual(queue, review_queue.QUEUE.read_text(encoding="utf-8"))
        self.assertEqual(report.encode_records(rows), report.encode_records(report.read_records(original)))
        for r in rows:
            pid = r["pair_id"]
            entry = labels[pid]
            self.assertEqual(reviews.fingerprint(r), entry["sha256"], pid)
            self.assertEqual(entry["scenario_group_id"], r["scenario_group_id"])
            self.assertEqual(entry["category"], r["category"])
            self.assertEqual(f"**{pid} · " in queue,
                             reviews.needs_review(entry) and not entry["human_grade"], pid)

    def test_second_opinion_and_changed_text(self):
        rows, _, _ = report.load_base_dataset("all")
        row = rows[0]
        pid = row["pair_id"]
        entry = review_queue.read_labels()[pid]
        entry.update(agent_grade="C", second_grade="B", human_grade="", reason="Previous concern",
                     suggestion="Old suggestion", second_note="Ordinary assumption")
        labels = {pid: entry}
        queue = review_queue.render_queue([row], labels)
        self.assertIn("C → B", queue)
        self.assertIn("**1 pair in 1 scene** awaits a decision.", queue)
        self.assertNotIn("1 pairs", queue)
        entry["human_grade"] = "B"
        self.assertNotIn(pid, review_queue.render_queue([row], labels))
        revised = dict(row, Context2=row["Context2"] + " Later.")
        queue = review_queue.render_queue([revised], labels)
        self.assertIn("New review needed", queue)
        self.assertNotIn("Previous concern", queue)
        self.assertNotIn("Old suggestion", queue)
