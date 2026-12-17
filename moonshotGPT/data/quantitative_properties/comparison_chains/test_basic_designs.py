"""Verify the basic chain designs, ambiguity witnesses and minimal conclusions."""
import copy
import hashlib
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.comparison_chains import generate_basic as dataset


def word_edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


class BasicChainTests(unittest.TestCase):
    def test_complete_basic_coverage(self):
        rows, contexts = dataset.build(), dataset.contexts()
        dataset.validate(rows)
        self.assertEqual(len(rows), 19)
        self.assertEqual(len({c['context'] for c in contexts}), 9)
        self.assertEqual(Counter(r['contrast_id'] for r in rows),
                         dict(greater_less=3, equal_greater=3, equal_less=3, equal_unequal=6, determined_undetermined=4))
        self.assertEqual({r[f'context{i}_id'] for r in rows for i in (1, 2)}, {c['context_id'] for c in contexts})
        self.assertEqual(sum(c['gold']['determined'] for c in contexts), 7)

    def test_gold_against_hand_derived_composition_table(self):
        expected = {
            ('gt', 'gt'): {'gt'}, ('gt', 'eq'): {'gt'}, ('gt', 'lt'): {'lt', 'eq', 'gt'},
            ('eq', 'gt'): {'gt'}, ('eq', 'eq'): {'eq'}, ('eq', 'lt'): {'lt'},
            ('lt', 'gt'): {'lt', 'eq', 'gt'}, ('lt', 'eq'): {'lt'}, ('lt', 'lt'): {'lt'},
        }
        for c in dataset.contexts():
            key = tuple(p['relation'] for p in c['premises'])
            self.assertEqual(set(c['gold']['possible_relations']), expected[key])
            if c['gold']['determined']:
                # Neither premise alone establishes the queried endpoint comparison.
                for remaining in c['premises']:
                    self.assertEqual(set(dataset.possibilities([remaining])), {'lt', 'eq', 'gt'})

    def test_ambiguity_has_explicit_counterexamples(self):
        examples = {
            'undetermined_above_middle': ((2, 0, 1), (1, 0, 1), (1, 0, 2)),
            'undetermined_below_middle': ((1, 2, 0), (1, 2, 1), (0, 2, 1)),
        }
        lookup = {c['pattern_id']: c for c in dataset.contexts()}
        for pattern, witnesses in examples.items():
            outcomes = set()
            for a, b, c in witnesses:
                if pattern == 'undetermined_above_middle':
                    self.assertTrue(a > b and c > b)
                else:
                    self.assertTrue(a < b and c < b)
                outcomes.add('gt' if a > c else 'lt' if a < c else 'eq')
            self.assertEqual(outcomes, set(lookup[pattern]['gold']['possible_relations']))

    def test_targets_are_minimal_short_and_aligned(self):
        self.assertEqual(dataset.TARGETS['determined_undetermined'],
                         ("These facts tell us how Alex's and Lee's counts compare.",
                          "These facts don't tell us how Alex's and Lee's counts compare."))
        for row in dataset.build():
            self.assertLessEqual(word_edit_distance(row['Target1'].split(), row['Target2'].split()), 2)
            for i in (1, 2):
                self.assertLessEqual(len(row[f'Context{i}'].split()), 20)
                self.assertLessEqual(len(row[f'Target{i}'].split()), 20)
                self.assertEqual(row[f'correct_target_for_context{i}'], f'Target{i}')
                possible = row[f'gold{i}']['possible_relations']
                for j in (1, 2):
                    predicate = row[f'target{j}_predicate']
                    expected = (len(possible) == 1 if predicate == 'determined' else
                                len(possible) > 1 if predicate == 'undetermined' else
                                all(r != 'eq' for r in possible) if predicate == 'ne' else
                                all(r == predicate for r in possible))
                    self.assertEqual(expected, i == j)

    def test_determinacy_covers_four_patterns_and_reuses_two_ambiguous_contexts(self):
        rows = [r for r in dataset.build() if r['block'] == 'determinacy']
        expected = {
            'strict': ('strict_greater', 'undetermined_above_middle', ['gt']),
            'equal_first': ('equal_first_greater', 'undetermined_below_middle', ['gt']),
            'equal_second': ('equal_second_less', 'undetermined_below_middle', ['lt']),
            'all_equal': ('all_equal', 'undetermined_above_middle', ['eq']),
        }
        self.assertEqual({r['route_id'] for r in rows}, set(expected))
        self.assertEqual(len({r['context1_id'] for r in rows}), 4)
        self.assertEqual(Counter(r['pattern2_id'] for r in rows),
                         {'undetermined_above_middle': 2, 'undetermined_below_middle': 2})
        for row in rows:
            known, unknown, conclusion = expected[row['route_id']]
            self.assertEqual((row['pattern1_id'], row['pattern2_id']), (known, unknown))
            self.assertEqual(row['gold1']['possible_relations'], conclusion)
            self.assertEqual(len(row['gold1']['possible_relations']), 1)
            self.assertEqual(len(row['gold2']['possible_relations']), 3)
            self.assertEqual((row['Target1'], row['Target2']), dataset.TARGETS['determined_undetermined'])
            # Preserve individual premises where the agreed logical patterns allow it.
            if row['route_id'] in ('strict', 'equal_second'):
                self.assertEqual(row['premises1'][0], row['premises2'][0])
            elif row['route_id'] == 'equal_first':
                self.assertEqual(row['premises1'][1], row['premises2'][1])
            else:
                self.assertTrue(all(a != b for a, b in zip(row['premises1'], row['premises2'])))
            if row['route_id'] == 'strict':
                self.assertEqual(row['Context1'].split().count('more'), 2)
                self.assertEqual(row['Context2'].split().count('more'), 2)

    def test_exports_reproducible_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = dataset.generate(out)
            self.assertEqual(manifest['paired_rows'], 19)
            self.assertEqual(manifest['designs_by_block'], {'determined_comparison': 15, 'determinacy': 4})
            self.assertFalse(manifest['surface_expansion_implemented'])
            self.assertFalse(manifest['aggregate_scoring_implemented'])
            for name, digest in manifest['file_sha256'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
        rows = dataset.build()
        for invalid in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                dataset.validate(invalid)
        invalid = copy.deepcopy(rows)
        invalid[0]['gold1']['possible_relations'] = ['eq']
        with self.assertRaises(ValueError):
            dataset.validate(invalid)


if __name__ == '__main__':
    unittest.main()
