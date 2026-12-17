"""Verify actual-language entailment, name binding, premise order and balanced scores."""
import copy
import hashlib
import itertools
import json
import re
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data.quantitative_properties.comparison_chains import generate as dataset
from data.quantitative_properties.comparison_chains import generate_basic as basic
from data.quantitative_properties import report


class ChainExpansionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dataset.build()

    def test_exact_six_variants_per_basic_design_and_role_balance(self):
        dataset.validate(self.rows)
        self.assertEqual(len(self.rows), 114)
        self.assertEqual(len({r['pair_id'] for r in self.rows}), 114)
        self.assertEqual(len(dataset.contexts()), 54)
        self.assertEqual(len({c['context'] for c in dataset.contexts()}), 54)
        self.assertEqual(Counter(r['block'] for r in self.rows), {'determined_comparison': 90, 'determinacy': 24})
        groups = defaultdict(set)
        for row in self.rows:
            groups[row['basic_design_id']].add((row['name_rotation_id'], row['premise_order_id']))
        self.assertEqual(len(groups), 19)
        expected = set(itertools.product(('rotation0', 'rotation1', 'rotation2'), ('AB_BC', 'BC_AB')))
        self.assertTrue(all(g == expected for g in groups.values()))
        for role in ('A', 'B', 'C'):
            self.assertEqual(Counter(r['names_by_role'][role] for r in self.rows), {'Alex': 38, 'Sam': 38, 'Lee': 38})

    def test_parse_english_and_check_endpoint_relations_in_actual_named_roles(self):
        # Independent of generator role metadata: parse the emitted English and
        # enumerate count assignments for the literal names used in the sentences.
        for context in dataset.contexts():
            parsed = []
            for sentence in re.findall(r'[^.]+\.', context['context']):
                text = sentence.strip()
                greater = re.fullmatch(r'(Alex|Sam|Lee) has more coins than (Alex|Sam|Lee)\.', text)
                equal = re.fullmatch(r'(Alex|Sam|Lee) and (Alex|Sam|Lee) have equal numbers of coins\.', text)
                self.assertTrue(greater or equal, text)
                parsed.append((*(greater or equal).groups(), greater is not None))
            self.assertEqual(len(parsed), 2)
            possible = set()
            for counts in itertools.product(range(3), repeat=3):
                values = dict(zip(('Alex', 'Sam', 'Lee'), counts))
                if all((values[a] > values[b] if is_greater else values[a] == values[b]) for a, b, is_greater in parsed):
                    a, c = values[context['query_subject_name']], values[context['query_object_name']]
                    possible.add('gt' if a > c else 'lt' if a < c else 'eq')
            self.assertEqual(possible, set(context['gold']['possible_relations']))

    def test_conclusion_templates_fixed_and_basic_variant_preserved(self):
        sources = {r['design_id']: r for r in basic.build()}
        original_roles = {name: role for role, name in basic.NAMES.items()}
        pattern = re.compile(r'\b(?:Alex|Sam|Lee)\b')
        for row in self.rows:
            source = sources[row['basic_design_id']]
            actual_roles = {name: role for role, name in row['names_by_role'].items()}
            for i in (1, 2):
                normalized = pattern.sub(lambda m: actual_roles[m.group()], row[f'Target{i}'])
                original = pattern.sub(lambda m: original_roles[m.group()], source[f'Target{i}'])
                self.assertEqual(normalized, original)
                self.assertIn(row['query_subject_name'], row[f'Target{i}'])
                self.assertIn(row['query_object_name'], row[f'Target{i}'])
                self.assertNotIn(row['names_by_role']['B'], row[f'Target{i}'])
                self.assertLessEqual(len(row[f'Context{i}'].split()), 20)
                self.assertLessEqual(len(row[f'Target{i}'].split()), 20)
                self.assertEqual(row[f'gold{i}'], source[f'gold{i}'])
                if row['name_rotation_id'] == 'rotation0' and row['premise_order_id'] == 'AB_BC':
                    self.assertEqual(row[f'Context{i}'], source[f'Context{i}'])
                    self.assertEqual(row[f'Target{i}'], source[f'Target{i}'])

    def test_premise_reversal_keeps_the_same_facts_and_targets(self):
        groups = defaultdict(dict)
        for row in self.rows:
            groups[row['basic_design_id'], row['name_rotation_id']][row['premise_order_id']] = row
        for group in groups.values():
            forward, reverse = group['AB_BC'], group['BC_AB']
            for i in (1, 2):
                first = [s.strip() for s in re.findall(r'[^.]+\.', forward[f'Context{i}'])]
                second = [s.strip() for s in re.findall(r'[^.]+\.', reverse[f'Context{i}'])]
                self.assertEqual(first[::-1], second)
                self.assertEqual(forward[f'premises{i}'][::-1], reverse[f'premises{i}'])
                self.assertEqual(forward[f'Target{i}'], reverse[f'Target{i}'])
                self.assertEqual(forward[f'gold{i}'], reverse[f'gold{i}'])

    def test_two_separate_balanced_scores_and_variant_averaging(self):
        for name, count in (('comparison_chains', 90), ('comparison_chain_determinacy', 24)):
            rows, weights, _ = report.load_dataset(name)
            self.assertEqual(len(rows), count)
            groups = defaultdict(float)
            for row in rows:
                groups[row['basic_design_id']] += weights[row['pair_id']]
            if name == 'comparison_chains':
                for contrast in ('greater_less', 'equal_greater', 'equal_less', 'equal_unequal'):
                    self.assertAlmostEqual(sum(weights[r['pair_id']] for r in rows if r['contrast_id'] == contrast), 0.25)
                for row in rows:
                    self.assertAlmostEqual(groups[row['basic_design_id']], 1 / 24 if row['contrast_id'] == 'equal_unequal' else 1 / 12)
            else:
                self.assertTrue(all(abs(weight - 0.25) < 1e-12 for weight in groups.values()))
            records = [dict(pair_id=r['pair_id'], **dict(zip(report.SCORE_FIELDS,
                       (-8, -1, -9, 0) if r['name_rotation_id'] == 'rotation0' else (-2, 0, 0, -2)))) for r in rows]
            summary, _ = report.score(records, rows, weights)
            self.assertAlmostEqual(summary['accuracy'], 1 / 3)
            self.assertAlmostEqual(summary['both_directions_correct_accuracy'], 1 / 3)
            self.assertIn('basic_design_id', summary['breakdowns'])
            with self.assertRaises(ValueError):
                report.control_design(name, rows, weights)

    def test_exports_probes_hashes_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            manifest = dataset.generate(out)
            self.assertEqual(manifest['paired_rows'], 114)
            self.assertEqual(manifest['individual_probes'], 228)
            self.assertEqual(len((out / 'comparison_pairs.jsonl').read_text().splitlines()), 90)
            self.assertEqual(len((out / 'determinacy_pairs.jsonl').read_text().splitlines()), 24)
            probes = [json.loads(l) for l in (out / 'probes.jsonl').read_text().splitlines()]
            lookup = {r['pair_id']: r for r in self.rows}
            for probe in probes:
                row = lookup[probe['pair_id']]
                i = int(probe['probe_id'][-1])
                self.assertEqual(probe['context'], row[f'Context{i}'])
                self.assertEqual(probe['targets'], [row['Target1'], row['Target2']])
                self.assertEqual(probe['correct_target_index'], i - 1)
            for name, digest in manifest['file_sha256'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            dataset.generate(out)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_missing_variants_wrong_names_and_mixed_scoring_blocks_rejected(self):
        with self.assertRaises(ValueError):
            dataset.validate(self.rows[:-1])
        broken = copy.deepcopy(self.rows)
        broken[0]['Target1'] = 'Sam has more coins than Lee.'
        with self.assertRaises(ValueError):
            dataset.validate(broken)
        broken = copy.deepcopy(self.rows)
        broken[0]['names_by_role']['B'] = 'Alex'
        with self.assertRaises(ValueError):
            dataset.validate(broken)
        with self.assertRaises(ValueError):
            dataset.validate(self.rows, block='determinacy')


if __name__ == '__main__':
    unittest.main()
