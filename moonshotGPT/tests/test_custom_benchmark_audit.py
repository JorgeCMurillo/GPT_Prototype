"""Regression checks for the custom benchmark audit adapters and scoring."""
from collections import Counter
import unittest

from diagnostics.custom_benchmark_audit import ablation
from diagnostics.custom_benchmark_audit.sources import load, adapt
from diagnostics.custom_benchmark_audit.rules import base, domain_scores, initial_count, judge, matrices, split_groups
from data.physical_relations_pilot.benchmark_audit import learned


class CustomAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.meta, cls.files = load()

    def test_current_releases_and_supplements(self):
        counts = Counter()
        for name, rows in self.data.items():
            m = self.meta[name]
            counts[m["suite"],m["role"]] += len(rows)
            self.assertTrue(all(r["category"] == name and r["scenario_group_id"] for r in rows))
            self.assertTrue(all("Context0" not in r and "gold1" not in r for r in rows))
        self.assertEqual(counts["quantitative_properties","core"], 1590)
        self.assertEqual(counts["spatial","core"], 16380)
        self.assertEqual(counts["spatial","supplement"], 250)
        self.assertEqual(counts["spatial_everyday_scenes","candidate"], 35)
        self.assertEqual({suite for suite, role in counts if role == "pilot"}, {"temporal_relations_pilot"})
        self.assertEqual(counts["temporal_relations_pilot","pilot"], 30)
        self.assertEqual(sum(s["reversed_keys"] for s in self.meta.values()),116)
        self.assertEqual(len(self.data["additive_number_variants"]),720)

    def test_boundary_projections(self):
        rows = self.data["temporal_relations_pilot_boundaries"]
        self.assertEqual(len(rows), 9)
        groups = Counter(r["pair_id"].rsplit("__",1)[0] for r in rows)
        self.assertEqual(set(groups.values()), {3})
        for r in rows:
            self.assertNotEqual(r["Target1"], r["Target2"])
            self.assertEqual(r["key1"], "Target1")

    def test_unknown_suite_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown audit suite"):
            load(["unknown"])

    def test_reverse_alignment_in_both_axes(self):
        for axis in base.AXES:
            self.assertEqual(judge([0,3,2,1],axis,"Target2"), (1,1))
            self.assertEqual(judge([0,3,2,1],axis,"Target1"), (-1,-1))
            self.assertEqual(judge([None]*4,axis,"Target2"), (None,None))
        self.assertEqual(judge([2,2,4,0],"completion_choice","Target2"), (0,1))
        r = dict(Context1="x",Context2="y",Target1="a",Target2="b",
                 correct_target_for_context1="Target1",correct_target_for_context2="Target1")
        with self.assertRaises(ValueError):
            adapt(r,"cat","a","b","c","d","e","id")

    def test_shared_context_components_and_fold_separation(self):
        self.assertEqual(len(set(split_groups(self.data["comparison_chains"]))),1)
        self.assertEqual(len(set(split_groups(self.data["closer_farther"]))),2)
        for rows in self.data.values():
            mapping = {}
            for r,g in zip(rows,split_groups(rows)):
                for k in ("Context1","Context2","scenario_group_id"):
                    self.assertEqual(mapping.setdefault(r[k],g),g)
        rows = self.data["additive_updates_final_count"]
        values = [{"probe": (0,0)} for _ in rows]
        folds,models = learned.predict(rows,values,42,features=["probe"],split_groups=split_groups(rows))
        self.assertEqual(len(models),2)
        self.assertTrue(all(d["tree"] == (0,0) and d["logistic"] == (0,0) for d in values))
        for f in set(folds):
            test = {r[k] for i,r in enumerate(rows) if folds[i]==f for k in ("Context1","Context2")}
            train = {r[k] for i,r in enumerate(rows) if folds[i]!=f for k in ("Context1","Context2")}
            self.assertFalse(test & train)

    def test_ablation_ignores_domain_features_and_checks_folds(self):
        axis = "completion_choice"
        rows = self.data["additive_updates"]
        folds,_ = learned.predict(rows,[{"bias":(0,0)} for _ in rows],42,
                                  features=["bias"],split_groups=split_groups(rows))
        ledger = []
        for row,fold in zip(rows,folds):
            values = {f"{axis}.{name}.{i}":"0" for name in ablation.GENERIC for i in (1,2)}
            values[f"{axis}.initial_counts.1"] = "1"
            ledger.append(dict(row,fold=str(fold),**values))
        results,_ = ablation.compare(ledger,axis,42)
        self.assertTrue(all(d["tree"] == d["logistic"] == (0,0) for d in results))
        ledger[0]["fold"] = "-1"
        with self.assertRaises(ValueError):
            ablation.compare(ledger,axis,42)

    def test_text_only_rules_are_order_equivariant(self):
        for name,rows in self.data.items():
            domain = self.meta[name]["suite"].split("_")[0]
            for r in rows[::max(1,len(rows)//12)]:
                c,t = [(r[x+"1"],r[x+"2"]) for x in ("Context","Target")]
                docs = {text:[] for text in (*c,*t)}
                original = matrices(r,docs,domain)
                for field,swap in (("Context",(2,3,0,1)), ("Target",(1,0,3,2))):
                    alt = dict(r)
                    alt[field+"1"],alt[field+"2"] = r[field+"2"],r[field+"1"]
                    scores = matrices(alt,docs,domain)
                    for k,v in original.items():
                        self.assertEqual(scores[k], [v[i] for i in swap], (r["pair_id"],k))

    def test_domain_rules_are_intentionally_incomplete(self):
        context = "Alex has five coins. Sam has 7 coins. Alex receives 4 coins."
        self.assertEqual(initial_count(context,base.words("Sam has more coins than Alex.")),1)
        self.assertEqual(initial_count(context,base.words("Alex has more coins than Sam.")),0)
        self.assertIsNone(initial_count(context,base.words("These counts are known.")))
        for domain,c,t,rule in [
            ("temporal",("The quiz was delayed.","It was moved earlier."),("It is after.","It is before."),"schedule_cue"),
            ("spatial",("Sam moves toward it.","Sam moves away."),("It is closer.","It is farther."),"motion_cue")]:
            self.assertEqual(domain_scores(c,t,domain)[rule],[1,0,0,1])


if __name__ == "__main__":
    unittest.main()
