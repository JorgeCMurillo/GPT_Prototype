import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/analyze_spatial_answer_priors.py'
spec = importlib.util.spec_from_file_location('spatial_priors', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_labels_and_sigmoid():
    assert module.relation('In front of B is A.') == 'front'
    assert module.relation('Maya is now at the same distance from the cone as before.') == 'unchanged'
    assert module.relation('Marker B is south of marker A.') == 'south'
    assert module.sigmoid(0) == .5
    assert module.sigmoid(1000) == 1 and module.sigmoid(-1000) == 0
    with pytest.raises(ValueError): module.relation('A is somewhere.')


def test_pair_priors_weights_and_gold_balance():
    rows = [dict(category='x', contrast='x', target1='A is north of B.', target2='A is south of B.',
                 weight=.5, gold=i, mean_choice=i, sum_choice=i) for i in (1, 2)]
    priors = {'A is north of B.': {'mean_log_likelihood': -2, 'sum_log_likelihood': -10, 'token_count': 5},
              'A is south of B.': {'mean_log_likelihood': -3, 'sum_log_likelihood': -15, 'token_count': 5}}
    enriched = module.enrich(rows, priors)
    result = module.describe(enriched, 'mean')
    assert result['gap_t1_minus_t2'] == 1
    assert result['t1_win_rate'] == 1 and result['prior_only_accuracy'] == .5
    assert result['context_choice_agreement'] == .5
    assert result['relation_win_rates'] == {'north': 1, 'south': 0}
    assert result['normalized_t1_share'] == pytest.approx(module.sigmoid(1))
    pairs = module.pair_table(enriched, priors)
    assert len(pairs) == 1 and pairs[0]['judgment_uses'] == 2
    assert pairs[0]['weight_within_category'] == 1
    priors['A is south of B.']['mean_log_likelihood'] = -2
    tied = module.describe(module.enrich(rows, priors), 'mean')
    assert tied['tie_rate'] == 1 and tied['prior_only_accuracy'] == 0


def test_supplement_weights():
    def row(family, fmt, case):
        return dict(event_family=family, evidence_format=fmt, case_id=case, probe_id=case,
                    Context1='c1', Context2='c2', Target1='a', Target2='b',
                    correct_target_for_context1='Target2', correct_target_for_context2='Target1',
                    **{f'{m}_S{c}{t}': -t for m in ('mean', 'sum') for c in (1, 2) for t in (1, 2)})
    rows = [row('f', 'numeric', 'a')] * 3 + [row('f', 'named', 'b')]
    result = module.supplement_rows(rows, 'supplement')
    assert sum(r['weight'] for r in result) == pytest.approx(1)
    assert sum(r['weight'] for r in result if r['case'] == 'b') == pytest.approx(.5)
    assert [r['gold'] for r in result[:2]] == [2, 1]


def test_canonical_sign_gold_and_choice_remapping():
    row = dict(target1='A is south of B.', target2='A is north of B.', gold=1,
               mean_choice=1, sum_choice=0, length1=6, length2=5, length_difference=1)
    canonical = module.canonicalize_comparison(row)
    assert canonical['target1'] == row['target2'] and canonical['target_order_swapped']
    assert canonical['gold'] == 2 and canonical['mean_choice'] == 2 and canonical['sum_choice'] == 0
    assert canonical['original_gold'] == 1 and canonical['original_target1'] == row['target1']
    assert canonical['length_difference'] == -1
    assert module.canonicalize_comparison(canonical) == canonical
    inverse = dict(row, target1=row['target2'], target2=row['target1'], gold=2, mean_choice=2)
    assert module.canonicalize_comparison(inverse)['canonical_pair_id'] == canonical['canonical_pair_id']
    priors = {row['target1']: {'mean_log_likelihood': -2, 'sum_log_likelihood': -12},
              row['target2']: {'mean_log_likelihood': -3, 'sum_log_likelihood': -15}}
    a, b = module.enrich([row, canonical], priors)
    assert a['sum_prior_gap'] == -b['sum_prior_gap']
    assert a['mean_prior_context_agree'] == b['mean_prior_context_agree']
    assert a['mean_prior_correct'] == b['mean_prior_correct']
