"""Check final-count controls against independent arithmetic and matched targets."""
import copy
import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.state_updates import final_count_controls as controls
from data.quantitative_properties.state_updates import generate as additive
from data.quantitative_properties.state_updates.multiplicative import generate as multiplicative


class FinalCountControlTests(unittest.TestCase):
    def test_controls_match_independently_computed_final_counts_and_choices(self):
        for dataset, expected_size, expected_contexts in ((additive, 120, 6), (multiplicative, 80, 13)):
            with self.subTest(dataset=dataset.__name__):
                sources = dataset.build()
                pairs, contexts = controls.build(sources)
                self.assertEqual(len(pairs), expected_size)
                self.assertEqual(len(contexts), expected_contexts)
                self.assertEqual(len({p['pair_id'] for p in pairs}), expected_size)
                self.assertFalse({p['pair_id'] for p in pairs} & {p['pair_id'] for p in sources})
                source_lookup = {r['pair_id']: r for r in sources}
                context_lookup = {c['context_id']: c for c in contexts}
                for pair in pairs:
                    source = source_lookup[pair['source_pair_id']]
                    self.assertEqual(pair['source_subcategory'], source['subcategory'])
                    for key in ('Target1', 'Target2', 'target_entity_order', 'target_template_id'):
                        self.assertEqual(pair[key], source[key])
                    for i in (1, 2):
                        gold = source[f'gold{i}']
                        expected = dict(gold['initial'])
                        if dataset is additive:
                            event = gold['event']
                            if event['kind'] == 'transfer':
                                expected[event['giver']] -= event['amount']
                                expected[event['receiver']] += event['amount']
                            else:
                                expected[event['actor']] += event['amount'] * (1 if event['kind'] == 'external_gain' else -1)
                        else:
                            factors = {'double': (2, 1), 'triple': (3, 1), 'halve': (1, 2), 'reduce_to_third': (1, 3)}
                            numerator, denominator = factors[gold['operation']]
                            expected[gold['actor']] = expected[gold['actor']] * numerator // denominator
                        match = re.fullmatch(r'Alex has (\d+) coins; Sam has (\d+)\.', pair[f'Context{i}'])
                        self.assertIsNotNone(match)
                        self.assertEqual(tuple(map(int, match.groups())), (expected['A'], expected['B']))
                        self.assertEqual(pair[f'gold{i}']['cardinalities'], expected)
                        self.assertNotIn('event', pair[f'gold{i}'])
                        self.assertEqual(pair[f'source_context{i}_id'], source[f'context{i}_id'])
                        self.assertEqual(pair[f'Context{i}'], context_lookup[pair[f'context{i}_id']]['context'])
                        subject, other = pair['target_entity_order'].split('_')
                        a, b = expected[subject], expected[other]
                        truth = {'more': a > b, 'fewer': a < b, 'equal': a == b, 'unequal': a != b}
                        correct = [truth[pair[f'target{j}_relation']] for j in (1, 2)]
                        self.assertEqual(sum(correct), 1)
                        self.assertEqual(pair[f'correct_target_for_context{i}'], f'Target{correct.index(True) + 1}')
                        self.assertEqual(pair[f'correct_target_for_context{i}'], source[f'correct_target_for_context{i}'])
                        self.assertLessEqual(len(pair[f'Context{i}'].split()), 20)

    def test_missing_duplicate_and_corrupt_matches_rejected(self):
        source = multiplicative.build()
        pairs, _ = controls.build(source)
        for candidate in (pairs[:-1], pairs[:-1] + pairs[:1]):
            with self.assertRaises(ValueError):
                controls.validate(candidate, source)
        for key, value in (('Context1', 'Alex has 100 coins; Sam has 1.'),
                           ('Target1', 'Alex has fewer coins than Sam.'),
                           ('source_pair_id', 'wrong-source'), ('correct_target_for_context1', 'Target2')):
            candidate = copy.deepcopy(pairs)
            candidate[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                controls.validate(candidate, source)
        broken_source = copy.deepcopy(source)
        broken_source[0]['gold1']['final']['A'] = 0
        with self.assertRaises(ValueError):
            controls.build(broken_source)

    def test_exports_link_each_probe_and_keep_controls_separate(self):
        for dataset, expected_size in ((additive, 120), (multiplicative, 80)):
            with self.subTest(dataset=dataset.__name__), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                manifest = dataset.generate(out)
                self.assertEqual(manifest['paired_rows'], expected_size)
                self.assertEqual(manifest['context_records'], 2 * expected_size)
                self.assertEqual(manifest['final_count_controls']['paired_rows'], expected_size)
                self.assertFalse(manifest['final_count_controls']['included_in_core_score'])
                pairs = [json.loads(line) for line in (out / 'final_count_pairs.jsonl').read_text().splitlines()]
                sources = [json.loads(line) for line in (out / 'pairs.jsonl').read_text().splitlines()]
                controls.validate(pairs, sources)
                lookup = {p['pair_id']: p for p in pairs}
                probes = [json.loads(line) for line in (out / 'final_count_probes.jsonl').read_text().splitlines()]
                self.assertEqual(len(probes), 2 * expected_size)
                for probe in probes:
                    pair = lookup[probe['pair_id']]
                    i = int(probe['source_probe_id'][-1])
                    self.assertEqual(probe['source_probe_id'], pair['source_pair_id'] + f'__C{i}')
                    self.assertEqual(probe['context'], pair[f'Context{i}'])
                    self.assertEqual(probe['targets'], [pair['Target1'], pair['Target2']])
                    self.assertEqual(probe['correct_target_index'], i - 1)
                with (out / 'final_count_pairs.csv').open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), expected_size)
                for filename in controls.FILES:
                    self.assertIn(filename, manifest['file_sha256'])


if __name__ == '__main__':
    unittest.main()
