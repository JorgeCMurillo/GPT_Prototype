"""Invariants for shortcut preferences, scene sampling, and held-out estimates."""
from collections import Counter
import unittest

import numpy as np

from data.physical_relations_pilot import report
from data.physical_relations_pilot.benchmark_audit import learned
from data.physical_relations_pilot.benchmark_audit.heuristic_solvability import (
    AXES, RULES, decisions, scores,
)
from data.physical_relations_pilot.benchmark_audit.lexical_diversity import diversity, templates
from data.physical_relations_pilot.benchmark_audit.metrics import metrics
from data.physical_relations_pilot.benchmark_audit.topical_diversity import overlap, topic_labels


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, _, _ = report.load_dataset("all")
        cls.by_id = {r["pair_id"]: r for r in cls.rows}
        # Text rules do not need a parser. Empty docs disable all syntax rules here.
        cls.docs = {r[key]: [] for r in cls.rows for key in ("Context1", "Context2", "Target1", "Target2")}

    def matrix(self, pair):
        r = self.by_id[pair]
        return scores((r["Context1"], r["Context2"]), (r["Target1"], r["Target2"]), self.docs)

    def test_symmetric_option_handling(self):
        for r in self.rows:
            c = (r["Context1"], r["Context2"])
            t = (r["Target1"], r["Target2"])
            original = scores(c, t, self.docs)
            for contexts, targets, permutation in ((c[::-1], t, (2,3,0,1)), (c, t[::-1], (1,0,3,2))):
                flipped = scores(contexts, targets, self.docs)
                for name, values in original.items():
                    self.assertEqual(flipped[name], [values[i] for i in permutation], (r["pair_id"], name))

    def test_matched_shortcuts_and_abstentions(self):
        for axis in AXES:
            for rule, passes, fails in (("entity_order", "F01f", "F01h"),
                                        ("smaller_number", "F08d", "F08g"),
                                        ("first_mention", "A12a", "A12d")):
                self.assertEqual(decisions(self.matrix(passes)[rule], axis), (1, 1))
                self.assertEqual(decisions(self.matrix(fails)[rule], axis), (-1, -1))
            self.assertEqual(decisions(self.matrix("F08d")["entity_order"], axis), (None, None))
            self.assertEqual(decisions(self.matrix("F01f")["unigram_overlap"], axis), (0, 0))
        self.assertEqual(decisions([5, 6, 1, 2], "context_sensitivity"), (1, -1))
        self.assertEqual(decisions([5, 6, 1, 2], "completion_choice"), (-1, 1))

    def test_scene_balance_and_ties(self):
        rows = [{"scenario_group_id": s} for s in "aaabc"]
        rng = np.random.default_rng(3)
        stats = metrics(rows, [(1,1), (1,0), (1,1), (-1,-1), (None,None)], 100, rng)
        self.assertEqual(stats["correct"], 5)
        self.assertEqual(stats["ties"], 1)
        self.assertEqual(stats["unavailable"], 2)
        self.assertAlmostEqual(stats["accuracy"], 5/7)
        self.assertAlmostEqual(stats["inverse_accuracy"], 2/7)
        self.assertAlmostEqual(stats["half_credit"], .65)
        self.assertEqual(stats["scene_accuracy"], .5)
        self.assertEqual(stats["both_accuracy"], 2/3)
        empty = metrics(rows, [(0, None)] * 5, 100, rng)
        self.assertIsNone(empty["accuracy"])
        self.assertIsNone(empty["scene_accuracy"])
        self.assertEqual(empty["half_credit"], .5)

    def test_no_feature_signal_or_scene_leakage(self):
        rows = [{"scenario_group_id": name} for name in "aabbcdefgh"]
        for val in (0, 1):
            features = [{name: (val, val) for name in RULES} for _ in rows]
            folds, splits = learned.predict(rows, features, 42)
            self.assertEqual(folds[0], folds[1])
            self.assertEqual(Counter(s for fold in splits for s in fold["held_out"]),
                             Counter("abcdefgh"))
            for d in features:
                for model in ("logistic", "tree"):
                    self.assertEqual(d[model], (val, val))

    def test_scene_topics_and_distinct_neighbors(self):
        labels = topic_labels()
        scenes = {r["scenario_group_id"] for r in self.rows}
        self.assertFalse(scenes - labels.keys())
        base = dict(category="fit", family="same", verbs=["slide"], nouns=["cube", "box"],
                    mechanisms=["clearance"], topic="storage")
        a = dict(base, scene="a")
        b = dict(base, scene="b", nouns=["cube"])
        self.assertFalse(list(overlap([a, a])))
        result, = overlap([a, b])
        self.assertEqual(result["nouns_jaccard"], .5)
        self.assertEqual(result["shared_nouns"], ["cube"])

    def test_duplicate_variants_do_not_weight_sampling(self):
        from types import SimpleNamespace
        docs = {w: [SimpleNamespace(lower_=x, pos_="NOUN", is_punct=False, is_space=False)
                    for x in w.split()] for w in ("a b c", "c b a", "d e f", "f e d")}
        rows = [dict(scenario_group_id="one", Context1="a b c", Context2="c b a", target_template_id="A"),
                dict(scenario_group_id="two", Context1="d e f", Context2="f e d", target_template_id="B")]
        result = diversity(rows, docs, "Context", 25, 5, 42)
        self.assertEqual(result["distinct_1"], 1)
        self.assertEqual(result["pos_3"], .5)
        self.assertEqual(result, diversity(rows + [rows[0]], docs, "Context", 25, 5, 42))
        self.assertEqual(templates(rows + [rows[0]])["entropy_bits"], 1)


if __name__ == "__main__":
    unittest.main()
