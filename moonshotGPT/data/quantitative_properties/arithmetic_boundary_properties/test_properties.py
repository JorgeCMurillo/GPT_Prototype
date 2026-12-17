"""Check arithmetic identities, feasible zero cases, perspectives and weights."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.arithmetic_boundary_properties import generate as dataset
from data.quantitative_properties import report


class ArithmeticPropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.contexts = dataset.build(), dataset.contexts()

    def test_design_counts_and_word_limits(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.contexts), 42)
        self.assertEqual(len({c['context'] for c in self.contexts}), 42)
        self.assertEqual(len({c['context_id'] for c in self.contexts}), 42)
        self.assertEqual(len(self.rows), 124)
        self.assertEqual(Counter(c['property_id'] for c in self.contexts),
                         dict(identity=24, multiply_zero=4, zero_input=8, self_division=6))
        self.assertEqual(Counter(r['property_id'] for r in self.rows),
                         dict(identity=80, multiply_zero=8, zero_input=16, self_division=20))
        self.assertEqual(Counter(r['contrast_id'] for r in self.rows),
                         dict(greater_less=20, equal_greater=26, equal_unequal=52, equal_less=26))
        self.assertEqual(Counter(c['actor'] for c in self.contexts), dict(A=21, B=21))
        self.assertEqual(Counter(r['actor'] for r in self.rows), dict(A=62, B=62))
        self.assertEqual(Counter(r['target_entity_order'] for r in self.rows), dict(A_B=62, B_A=62))
        for c in self.contexts:
            self.assertLessEqual(len(c['context'].split()), 20)
        for row in self.rows:
            for i in (1, 2):
                self.assertLessEqual(len(row[f'Target{i}'].split()), 20)

    def test_gold_against_independent_arithmetic(self):
        operations = {'add_zero': lambda n: n + 0, 'subtract_zero': lambda n: n - 0,
                      'multiply_one': lambda n: n * 1, 'divide_one': lambda n: Fraction(n, 1),
                      'multiply_zero': lambda n: n * 0, 'zero_multiply_two': lambda n: n * 2,
                      'zero_divide_two': lambda n: Fraction(n, 2), 'divide_self': lambda n: Fraction(n, n)}
        for context in self.contexts:
            g = context['gold']
            actor, other = g['actor'], 'B' if g['actor'] == 'A' else 'A'
            result = operations[g['operation']](g['initial'][actor])
            self.assertEqual(result, int(result))
            self.assertEqual(g['final'][actor], result)
            self.assertEqual(g['final'][other], g['initial'][other])
            self.assertEqual(g['actor_count_preserved'], g['initial'][actor] == result)
            if context['property_id'] == 'identity':
                self.assertEqual(g['initial'], g['final'])
            elif context['property_id'] in ('multiply_zero', 'zero_input'):
                self.assertEqual(g['final'][actor], 0)
            else:
                self.assertEqual(g['final'][actor], 1)
                self.assertEqual(g['operand'], g['initial'][actor])

    def test_only_feasible_outcomes_and_actor_swaps(self):
        groups = defaultdict(list)
        for context in self.contexts:
            groups[context['operation'], context['actor']].append(context)
        for (operation, actor), group in groups.items():
            outcomes = {c['expected_relation'] for c in group}
            if group[0]['property_id'] in ('multiply_zero', 'zero_input'):
                self.assertEqual(outcomes, {'equal', 'fewer' if actor == 'A' else 'more'})
                self.assertEqual({c['gold']['final']['B' if actor == 'A' else 'A'] for c in group}, {0, 6})
            else:
                self.assertEqual(outcomes, {'more', 'equal', 'fewer'})
            swapped = groups[operation, 'B' if actor == 'A' else 'A']
            self.assertEqual({(c['gold']['initial']['A'], c['gold']['initial']['B'],
                               c['gold']['final']['A'], c['gold']['final']['B']) for c in group},
                             {(c['gold']['initial']['B'], c['gold']['initial']['A'],
                               c['gold']['final']['B'], c['gold']['final']['A']) for c in swapped})

    def test_target_truth_and_reversed_perspectives(self):
        perspectives = defaultdict(dict)
        for row in self.rows:
            key = (row['family_id'], row['contrast_id'], row['comparison_direction'])
            perspectives[key][row['target_entity_order']] = row
            subject, other = row['target_entity_order'].split('_')
            for i in (1, 2):
                counts = row[f'gold{i}']['final']
                a, b = counts[subject], counts[other]
                truth = {'more': a > b, 'fewer': a < b, 'equal': a == b, 'unequal': a != b}
                correct = [truth[row[f'target{j}_relation']] for j in (1, 2)]
                self.assertEqual(correct, [True, False] if i == 1 else [False, True])
                self.assertEqual(row[f'correct_target_for_context{i}'], f'Target{i}')
        for group in perspectives.values():
            self.assertEqual(set(group), {'A_B', 'B_A'})
            for i in (1, 2):
                self.assertEqual(group['A_B'][f'Context{i}'], group['B_A'][f'Context{i}'])
                self.assertEqual(group['A_B'][f'gold{i}'], group['B_A'][f'gold{i}'])

    def test_property_weights_not_raw_row_counts(self):
        fields = ('property_id', 'operation', 'actor', 'contrast_id', 'comparison_direction',
                  'target_entity_order', 'target_template_id')
        weights = report.hierarchical_weights(self.rows, fields)
        for property_id in dataset.PROPERTIES:
            self.assertAlmostEqual(sum(weights[r['pair_id']] for r in self.rows if r['property_id'] == property_id), 0.25)
            records = [dict(pair_id=r['pair_id'], **dict(zip(report.SCORE_FIELDS,
                       (0, -2, -2, 0) if r['property_id'] == property_id else (-2, 0, 0, -2)))) for r in self.rows]
            summary, _ = report.score(records, self.rows, weights)
            self.assertAlmostEqual(summary['accuracy'], 0.25)
            self.assertEqual(summary['breakdowns']['property_id'][property_id]['accuracy'], 1)
        for operation, definition in dataset.OPERATIONS.items():
            expected = 0.0625 if definition['property_id'] == 'identity' else 0.125 if definition['property_id'] == 'zero_input' else 0.25
            self.assertAlmostEqual(sum(weights[r['pair_id']] for r in self.rows if r['operation'] == operation), expected)

    def test_undefined_and_corrupt_cases_rejected(self):
        for initial, operation, actor in (({'A': 0, 'B': 6}, 'divide_self', 'A'),
                                          ({'A': 6, 'B': 0}, 'divide_self', 'B'),
                                          ({'A': 2, 'B': 6}, 'zero_divide_two', 'A'),
                                          ({'A': True, 'B': 6}, 'add_zero', 'A'),
                                          ({'A': -1, 'B': 6}, 'multiply_zero', 'A')):
            with self.subTest(operation=operation, actor=actor), self.assertRaises(ValueError):
                dataset.arithmetic_gold(initial, operation, actor)
        for rows in (self.rows[:-1], self.rows[:-1] + self.rows[:1]):
            with self.assertRaises(ValueError):
                dataset.validate(rows)
        rows = copy.deepcopy(self.rows)
        rows[0]['gold1']['final']['A'] += 1
        with self.assertRaises(ValueError):
            dataset.validate(rows)

    def test_exports_controls_hashes_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            manifest = dataset.generate(out)
            self.assertEqual(manifest['paired_rows'], 124)
            self.assertEqual(manifest['context_records'], 248)
            self.assertEqual(manifest['final_count_controls']['paired_rows'], 124)
            self.assertFalse(manifest['final_count_controls']['included_in_core_score'])
            self.assertFalse(manifest['division_by_zero_included'])
            controls = [json.loads(line) for line in (out / 'final_count_pairs.jsonl').read_text().splitlines()]
            lookup = {r['pair_id']: r for r in self.rows}
            for control in controls:
                source = lookup[control['source_pair_id']]
                self.assertEqual([control['Target1'], control['Target2']], [source['Target1'], source['Target2']])
                for i in (1, 2):
                    self.assertEqual(control[f'gold{i}']['cardinalities'], source[f'gold{i}']['final'])
                    self.assertEqual(control[f'correct_target_for_context{i}'], source[f'correct_target_for_context{i}'])
            for name, digest in manifest['file_sha256'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(first, {p.name: p.read_bytes() for p in out.iterdir()})


if __name__ == '__main__':
    unittest.main()
