"""Diagnostic labels must be reviewable without changing any judgments."""
import json
import unittest
from collections import Counter

from data.physical_relations_pilot import report
from data.physical_relations_pilot.fit import generate as fit
from data.physical_relations_pilot.size import generate as size
from data.physical_relations_pilot.support_and_coupling import generate as support_and_coupling
from data.physical_relations_pilot.test_fit_and_report import make_scores


class AnnotationTests(unittest.TestCase):
    def test_coverage_and_exports(self):
        expected = {
            "reasoning_type": {"semantic_equivalence", "relational_inference", "physical_relation",
                               "geometric_reasoning", "conservation", "property_dissociation"},
            "inference_status": {"entailed", "plausible", "underdetermined"},
            "cue_design": {"none", "crossed_dimensions", "irrelevant_dimension", "query_switch",
                           "orientation_override", "one_axis_blocked"},
        }
        for generator in (fit, size, support_and_coupling):
            rows, _, _ = report.load_base_dataset(generator.CATEGORY)
            manifest = json.loads((generator.OUT / "manifest.json").read_text())
            self.assertEqual(set(generator.ANNOTATIONS), {r["pair_id"] for r in rows})
            self.assertTrue(all(r["annotation_note"].strip() for r in rows))
            for key, labels in expected.items():
                counts = Counter(row[key] for row in rows)
                self.assertLessEqual(set(counts), labels)
                self.assertEqual(manifest["diagnostic_counts"][key], counts)
            self.assertEqual(generator.render_review(rows), (generator.OUT / "review.md").read_text())
            for key in (*expected, "annotation_note"):
                with self.subTest(category=generator.CATEGORY, field=key), self.assertRaises(ValueError):
                    generator.validate([dict(rows[0], **{key: "wrong"})])

    def test_cue_examples_and_ambiguous_inference(self):
        rows, _, _ = report.load_dataset("all")
        pairs = {r["pair_id"]: r for r in rows}
        self.assertEqual(pairs["F21c"]["inference_status"], "plausible")
        self.assertEqual(sum(r["inference_status"] == "underdetermined" for r in rows), 0)
        self.assertEqual(pairs["F28c"]["reasoning_type"], "semantic_equivalence")
        self.assertEqual(pairs["S07c"]["cue_design"], "irrelevant_dimension")
        self.assertEqual(pairs["S08b"]["cue_design"], "query_switch")
        blocked = {r["pair_id"] for r in rows if r["cue_design"] == "one_axis_blocked"}
        self.assertEqual(blocked, {"F08d", "F08e", "F08g", "F08h", "F10d", "F10e", "F10g", "F10h"})

    def test_diagnostics_do_not_change_scores(self):
        rows, _, _ = report.load_dataset("all")
        fields = (*report.ANNOTATION_FIELDS, "annotation_note")
        plain = [{k: v for k, v in row.items() if k not in fields} for row in rows]
        records = make_scores(rows, lambda r: (-1, -2, -2, -1)
                              if r["inference_status"] == "entailed" else (-2, -1, -1, -2))
        for method in report.SCORING_METHODS:
            summary, items = report.score(records, rows, scoring_method=method)
            baseline, base_items = report.score(records, plain, scoring_method=method)
            self.assertEqual([{k: v for k, v in item.items() if k not in fields} for item in items],
                             base_items)
            self.assertTrue(all(item["annotation_note"] for item in items))
            slices = summary["diagnostic_slices"]
            self.assertEqual(slices["inference_status"]["entailed"]["accuracy"], 1)
            self.assertEqual(slices["inference_status"]["plausible"]["accuracy"], 0)
            md = report.render_markdown(summary)
            for key in report.ANNOTATION_FIELDS:
                self.assertIn(f"### `{key}`", md)
                self.assertAlmostEqual(sum(g["weight_share"] for g in slices.pop(key).values()), 1)
            self.assertEqual(summary, baseline)


if __name__ == "__main__":
    unittest.main()
