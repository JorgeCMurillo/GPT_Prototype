#!/usr/bin/env python3
"""Canonical alphabetical T1/T2 answer-prior reports from saved inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from analyze_spatial_answer_priors import canonicalize_comparison, describe, enrich, pair_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.input_dir, args.output_dir
    meta = json.loads((source / 'summary.json').read_text())
    priors = {}
    for line in (source / 'answer_priors.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['text'] in priors: raise ValueError('Duplicate cached answer')
        assert r['token_count'] == len(r['token_log_probs']) == len(r['token_ids']) > 0
        assert all(math.isfinite(v) for v in r['token_log_probs'])
        assert math.fsum(r['token_log_probs']) == r['sum_log_likelihood']
        assert r['sum_log_likelihood'] / r['token_count'] == r['mean_log_likelihood']
        priors[r['text']] = r
    original = [json.loads(l) for l in (source / 'comparison_priors.jsonl').read_text().splitlines()]
    rows = enrich([canonicalize_comparison(r) for r in original], priors)
    for before, after in zip(original, rows):
        for method in ('mean', 'sum'):
            factor = -1 if after['target_order_swapped'] and not before.get('canonical_target_order') else 1
            assert after[method + '_prior_gap'] == factor * before[method + '_prior_gap']
            assert after[method + '_prior_correct'] == before[method + '_prior_correct']
            assert after[method + '_prior_context_agree'] == before[method + '_prior_context_agree']
            assert (after[method + '_choice'] == after['gold']) == (before[method + '_choice'] == before['gold'])
        after['b'] = after['sum_prior_gap']
        after['b_mean'] = after['mean_prior_gap']
    scopes = {cat: [r for r in rows if r['category'] == cat] for cat in sorted({r['category'] for r in rows})}
    main_categories = {s['category'] for s in meta['sources']['sources']}
    main_rows = [r for r in rows if r['category'] in main_categories]
    assert math.isclose(sum(r['weight'] for r in main_rows), 1)
    scopes['overall_six_categories'] = main_rows
    result = {**meta, 'canonical_target_order': 'case-insensitive alphabetical order of the full exact strings; exact spelling breaks ties',
              'b_definition': 'log P(T1 | BOS) - log P(T2 | BOS), summed token log likelihood, nats',
              'b_mean_definition': 'mean token log P(T1 | BOS) - mean token log P(T2 | BOS), nats/token',
              'input_directory': str(source.resolve()),
              'input_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                              for name in ('summary.json', 'answer_priors.jsonl', 'comparison_priors.jsonl')},
              'reordered_judgments': sum(r['target_order_swapped'] for r in rows),
              'results': {name: {method: {'balanced': describe(rs, method), 'pooled': describe(rs, method, False)}
                                for method in ('mean', 'sum')} for name, rs in scopes.items()},
              'validation': 'Saved token priors validated; swapping flips only the signed prior gap and candidate labels, preserving gold correctness, prior/context agreement, weights and semantic preferences. No new inference.'}
    pairs = pair_table(rows, priors)
    for r in pairs:
        r['canonical_pair_id'] = hashlib.sha256(json.dumps([r['Target1'], r['Target2']]).encode()).hexdigest()
        r['b'], r['b_mean'] = r['sum_prior_gap'], r['mean_prior_gap']
    out.mkdir(parents=True, exist_ok=False)
    (out / 'answer_priors.jsonl').write_bytes((source / 'answer_priors.jsonl').read_bytes())
    (out / 'canonicalizer.py').write_bytes(Path(__file__).read_bytes())
    (out / 'prior_helpers.py').write_bytes(Path(canonicalize_comparison.__code__.co_filename).read_bytes())
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'comparison_priors.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with (out / 'target_pair_priors.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(pairs)
    lines = ['# Alphabetically ordered default answer priors', '', result['convention'], '',
             'T1 is the alphabetically earlier full string (case-insensitive; exact spelling breaks ties). The same unordered answer pair always gets the same canonical pair ID and sign. Original targets, gold and decisions remain in the judgment audit.', '',
             '`b = log P(T1 | BOS) - log P(T2 | BOS)` uses summed log likelihood, in nats. `b_mean` is the separate mean-token score difference, in nats/token. Positive values favor canonical T1.', '',
             '| Scope | Average b (sum) | Average b_mean | T1 wins (sum) | T1 wins (mean) |',
             '|---|---:|---:|---:|---:|']
    for name, methods in result['results'].items():
        a, b = methods['sum']['balanced'], methods['mean']['balanced']
        lines.append(f"| {name} | {a['gap_t1_minus_t2']:+.4f} | {b['gap_t1_minus_t2']:+.4f} | {a['t1_win_rate']:.2%} | {b['t1_win_rate']:.2%} |")
    lines += ['', '## Interpretation', '',
        '- These averages preserve the original benchmark weights. They are averages of pairwise log ratios, not log ratios of averaged probabilities. The CSV also provides every canonical pair separately.',
        '- Alphabetization fixes arbitrary sign flips for the same exact pair. It does not make T1 the same spatial direction in every category, or equate differently worded but semantically equivalent sentences.',
        '- Positive and negative preferences across genuinely different pairs may still cancel. A direction-anchored analysis would be a separate convention.',
        '- Canonicalization does not change inference, scores, semantic preferences, accuracy, or benchmark labels stored in the original datasets. Candidate labels here are analysis labels, not labels shown to the model.',
        '- Compact front/behind and minimal cardinal movement are separate supplements, excluded from the six-category average. No contexts or answer strings were edited.',
        '- Normalized score shares are not calibrated choice probabilities. Repeated contexts are not independent prior samples, so no binomial CI is attached.', '',
        'Every pair and both prior scores: [target_pair_priors.csv](target_pair_priors.csv). Per-judgment original/canonical mappings: comparison_priors.jsonl.', '', result['validation']]
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__': main()
