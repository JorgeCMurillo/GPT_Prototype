"""Verify matched offsets, event magnitudes, original items and scoring weights."""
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
from data.quantitative_properties.state_updates import generate as core
from data.quantitative_properties.state_updates.number_variants import generate as dataset
from data.quantitative_properties import report


class NumberVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()
        cls.baseline = {r['pair_id']: r for r in core.build()}

    def test_design_and_original_core_reproduced(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 720)
        self.assertEqual(len(dataset.contexts()), 108)
        self.assertEqual(len({c['context'] for c in dataset.contexts()}), 108)
        self.assertEqual(dataset.OFFSETS, (0, 8, 11))
        self.assertEqual(dataset.OFFSET_SELECTION['candidates'], [n for n in range(3, 20) if n != 8])
        self.assertEqual(dataset.OFFSET_SELECTION['selected_offset'], 11)
        self.assertEqual(set(Counter(r['variant_id'] for r in self.rows).values()), {120})
        for row in self.rows:
            base = self.baseline[row['baseline_pair_id']]
            for field in ('Target1', 'Target2', 'target_entity_order', 'target_template_id', 'family_id'):
                self.assertEqual(row[field], base[field])
            if row['event_amount'] == 2 and row['quantity_offset'] == 0:
                for i in (1, 2):
                    self.assertEqual(row[f'Context{i}'], base[f'Context{i}'])
                    self.assertEqual(row[f'gold{i}'], base[f'gold{i}'])

    def test_independent_forward_arithmetic_and_preserved_endpoints(self):
        for row in self.rows:
            base = self.baseline[row['baseline_pair_id']]
            for i in (1, 2):
                gold = row[f'gold{i}']
                counts, event = dict(gold['initial']), gold['event']
                amount = row['event_amount']
                self.assertEqual(event['amount'], amount)
                if event['kind'] == 'external_gain':
                    counts[event['actor']] += amount
                elif event['kind'] == 'external_loss':
                    counts[event['actor']] -= amount
                else:
                    counts[event['giver']] -= amount
                    counts[event['receiver']] += amount
                    self.assertEqual(sum(counts.values()), sum(gold['initial'].values()))
                self.assertEqual(counts, gold['final'])
                self.assertTrue(all(n >= 0 for n in gold['initial'].values()))
                self.assertTrue(all(n >= 0 for n in counts.values()))
                for person in ('A', 'B'):
                    self.assertEqual(counts[person], base[f'gold{i}']['final'][person] + row['quantity_offset'])
                self.assertEqual(gold['relation_A_to_B'], base[f'gold{i}']['relation_A_to_B'])
                subject, other = row['target_entity_order'].split('_')
                a, b = counts[subject], counts[other]
                truth = dict(more=a > b, fewer=a < b, equal=a == b, unequal=a != b)
                self.assertEqual([truth[row[f'target{j}_relation']] for j in (1, 2)],
                                 [True, False] if i == 1 else [False, True])

    def test_offsets_shift_both_initial_counts_and_magnitude_keeps_endpoints(self):
        lookup = {(r['matched_pair_id'], r['event_amount'], r['quantity_offset']): r for r in self.rows}
        for base in self.baseline:
            for amount in (2, 3):
                for offset in (8, 11):
                    small, large = lookup[base, amount, 0], lookup[base, amount, offset]
                    for i in (1, 2):
                        self.assertEqual(small[f'gold{i}']['event'], large[f'gold{i}']['event'])
                        for state in ('initial', 'final'):
                            for person in ('A', 'B'):
                                self.assertEqual(large[f'gold{i}'][state][person] - small[f'gold{i}'][state][person], offset)
            for offset in (0, 8, 11):
                two, three = lookup[base, 2, offset], lookup[base, 3, offset]
                for i in (1, 2):
                    self.assertEqual(two[f'gold{i}']['final'], three[f'gold{i}']['final'])
                    self.assertNotEqual(two[f'gold{i}']['initial'], three[f'gold{i}']['initial'])

    def test_events_fixed_and_all_transitions_available(self):
        groups = defaultdict(list)
        for c in dataset.contexts():
            groups[c['variant_id'], c['family_id']].append(c)
            self.assertLessEqual(len(c['context'].split()), 20)
        self.assertEqual(len(groups), 36)
        for group in groups.values():
            self.assertEqual({c['gold']['relation_A_to_B'] for c in group}, {'more', 'equal', 'fewer'})
            self.assertEqual({c['gold']['transition'] for c in group}, {'preserves_order', 'crosses_order', 'reaches_equality'})
            self.assertEqual(len({json.dumps(c['gold']['event'], sort_keys=True) for c in group}), 1)
            self.assertEqual(len({c['gold']['initial_relation'] for c in group}), 1)

    def test_balanced_weights_and_variant_breakdowns(self):
        fields = ('event_amount', 'quantity_offset', 'contrast_id', 'comparison_direction', 'family_id',
                  'target_entity_order', 'target_template_id')
        weights = report.hierarchical_weights(self.rows, fields)
        for variant in {r['variant_id'] for r in self.rows}:
            self.assertAlmostEqual(sum(weights[r['pair_id']] for r in self.rows if r['variant_id'] == variant), 1 / 6)
        for amount in (2, 3):
            self.assertAlmostEqual(sum(weights[r['pair_id']] for r in self.rows if r['event_amount'] == amount), 0.5)
        for offset in (0, 8, 11):
            self.assertAlmostEqual(sum(weights[r['pair_id']] for r in self.rows if r['quantity_offset'] == offset), 1 / 3)
        records = [dict(pair_id=r['pair_id'], **dict(zip(report.SCORE_FIELDS,
                   (0, -2, -2, 0) if r['variant_id'] == 'amount3__offset8' else (-2, 0, 0, -2)))) for r in self.rows]
        summary, _ = report.score(records, self.rows, weights)
        self.assertAlmostEqual(summary['accuracy'], 1 / 6)
        self.assertEqual(summary['breakdowns']['variant_id']['amount3__offset8']['accuracy'], 1)

    def test_matches_controls_hashes_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = dataset.generate(out)
            self.assertEqual(manifest['final_count_controls']['paired_rows'], 720)
            self.assertEqual(manifest['final_count_controls']['unique_contexts'], 18)
            self.assertEqual(manifest['offset_selection'], dataset.OFFSET_SELECTION)
            links = report.read_records((out/'variant_matches.jsonl').read_bytes())
            self.assertEqual(len(links), 600)
            lookup = {r['pair_id']: r for r in self.rows}
            for link in links:
                base, variant = lookup[link['baseline_pair_id']], lookup[link['variant_pair_id']]
                self.assertEqual(base['variant_id'], 'amount2__offset0')
                self.assertEqual(base['matched_pair_id'], variant['matched_pair_id'])
            for name, digest in manifest['file_sha256'].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
        candidate = copy.deepcopy(self.rows)
        candidate[0]['event_amount'] = 3
        with self.assertRaises(ValueError):
            dataset.validate(candidate)
        with self.assertRaises(ValueError):
            dataset.validate(self.rows[:-1])


if __name__ == '__main__':
    unittest.main()
