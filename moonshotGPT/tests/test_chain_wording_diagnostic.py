"""Check matched equality rewording and the proposed shortcut baselines."""
import itertools
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.quantitative_properties import report
from scripts import evaluate_chain_wording as diagnostic


class ChainWordingTests(unittest.TestCase):
    def test_matched_targets_gold_and_strict_contexts_unchanged(self):
        for name in diagnostic.SUBCATEGORIES:
            rows, _, _ = report.load_dataset(name)
            for style in diagnostic.STYLES:
                variants = diagnostic.wording_rows(rows, style)
                for source, variant in zip(rows, variants):
                    self.assertEqual(source['pair_id'], variant['pair_id'])
                    for i in (1, 2):
                        self.assertEqual(source[f'Target{i}'], variant[f'Target{i}'])
                        self.assertEqual(source[f'gold{i}'], variant[f'gold{i}'])
                        self.assertLessEqual(len(variant[f'Context{i}'].split()), 20)
                        if all(p['relation'] != 'eq' for p in source[f'premises{i}']):
                            self.assertEqual(source[f'Context{i}'], variant[f'Context{i}'])
                            self.assertEqual(source[f'context{i}_id'], variant[f'context{i}_id'])
                        elif style != 'equal_numbers':
                            self.assertNotIn(' equal ', variant[f'Context{i}'])
                if style == 'equal_numbers':
                    self.assertEqual(variants, rows)

    def test_reworded_english_preserves_all_possible_named_comparisons(self):
        source = report.load_dataset('comparison_chain_determinacy')[0]
        for style in diagnostic.STYLES:
            for row in diagnostic.wording_rows(source, style):
                for i in (1, 2):
                    parsed = []
                    for sentence in re.findall(r'[^.]+\.', row[f'Context{i}']):
                        sentence = sentence.strip()
                        greater = re.fullmatch(r'(Alex|Sam|Lee) has more coins than (Alex|Sam|Lee)\.', sentence)
                        equality = (re.fullmatch(r'(Alex|Sam|Lee) and (Alex|Sam|Lee) have equal numbers of coins\.', sentence)
                                    or re.fullmatch(r'(Alex|Sam|Lee) has the same number of coins as (Alex|Sam|Lee)\.', sentence)
                                    or re.fullmatch(r'(Alex|Sam|Lee) has as many coins as (Alex|Sam|Lee)\.', sentence))
                        self.assertTrue(greater or equality, sentence)
                        parsed.append((*(greater or equality).groups(), greater is not None))
                    outcomes = set()
                    for counts in itertools.product(range(3), repeat=3):
                        v = dict(zip(('Alex', 'Sam', 'Lee'), counts))
                        if all((v[a] > v[b] if is_greater else v[a] == v[b]) for a, b, is_greater in parsed):
                            a, c = v[row['query_subject_name']], v[row['query_object_name']]
                            outcomes.add('gt' if a > c else 'lt' if a < c else 'eq')
                    self.assertEqual(outcomes, set(row[f'gold{i}']['possible_relations']))

    def test_shortcut_baseline_is_strong_but_misses_strict_determined_case(self):
        rows, weights, _ = report.load_dataset('comparison_chain_determinacy')
        records = [dict(pair_id=r['pair_id'], **dict(zip(report.SCORE_FIELDS, (0, -2, -2, 0)))) for r in rows]
        for style in diagnostic.STYLES:
            variants = diagnostic.wording_rows(rows, style)
            _, _, result = diagnostic.completion_diagnostics(records, variants, weights)
            self.assertAlmostEqual(result['heuristic_completion_accuracy']['equality_relation_cue'], 0.875)
            self.assertAlmostEqual(result['heuristic_completion_accuracy']['literal_equal_cue'],
                                   0.875 if style == 'equal_numbers' else 0.5)


if __name__ == '__main__':
    unittest.main()
