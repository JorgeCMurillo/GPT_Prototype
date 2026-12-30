#!/usr/bin/env python3
"""BOS-only answer priors for the selected custom spatial benchmark."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import precision
from data.spatial_relations.length_diagnostic import load_comparisons


def relation(text):
    text = text.lower()
    if 'same distance' in text: return 'unchanged'
    if 'in front of' in text: return 'front'
    words = re.findall(r'\b(?:above|below|left|right|north|south|east|west|close|far|closer|farther|behind)\b', text)
    if len(words) != 1: raise ValueError(f'Cannot identify answer relation: {text}')
    return words[0]


def sigmoid(value):
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def canonicalize_comparison(row):
    """Alphabetize exact strings, retaining original labels and remapping decisions."""
    r = dict(row)
    targets = [r['target1'], r['target2']]
    ordered = sorted(targets, key=lambda s: (s.casefold(), s))
    if targets[0] == targets[1]: raise ValueError('Identical answer alternatives')
    if r.get('canonical_target_order'):
        if targets != ordered: raise ValueError('Invalid canonical order')
        return r
    swapped = targets != ordered
    r.update(original_target1=targets[0], original_target2=targets[1],
             original_gold=r['gold'], canonical_target_order=True,
             target_order_swapped=swapped, target1=ordered[0], target2=ordered[1],
             canonical_pair_id=hashlib.sha256(json.dumps(ordered).encode()).hexdigest())
    for field in ('gold', 'mean_choice', 'sum_choice'):
        value = row[field]
        if value not in (0, 1, 2) or field == 'gold' and value == 0:
            raise ValueError(f'Invalid {field}: {value}')
        r['original_' + field] = value
        r[field] = 3 - value if swapped and value else value
    if swapped and 'length1' in r:
        r['length1'], r['length2'] = row['length2'], row['length1']
        r['length_difference'] = r['length1'] - r['length2']
    # The remaining *_margin fields are gold-signed, so their signs do not change.
    return r


def supplement_rows(rows, category):
    """Match the new evaluator: family -> evidence -> case -> variants."""
    children, counts = defaultdict(set), Counter()
    for r in rows:
        p = (r['event_family'], r['evidence_format'], r['case_id'])
        counts[p] += 1
        for i, child in enumerate(p): children[p[:i]].add(child)
    result = []
    for r in rows:
        p = (r['event_family'], r['evidence_format'], r['case_id'])
        weight = 1 / (counts[p] * math.prod(len(children[p[:i]]) for i in range(len(p))))
        for i in (1, 2):
            item = {'category': category, 'family': r['event_family'], 'case': r['case_id'],
                    'evidence': r['evidence_format'], 'cell': [], 'pair_id': r['probe_id'],
                    'context_index': i, 'weight': weight / 2, 'contrast': category,
                    'target1': r['Target1'], 'target2': r['Target2'],
                    'gold': int(r[f'correct_target_for_context{i}'][-1])}
            for method in ('mean', 'sum'):
                a, b = (r[f'{method}_S{i}{t}'] for t in (1, 2))
                item[method + '_choice'] = 0 if a == b else 1 if a > b else 2
            result.append(item)
    if not math.isclose(sum(r['weight'] for r in result), 1): raise ValueError('Invalid supplementary weights')
    return result


def enrich(rows, priors):
    result = []
    for row in rows:
        r = dict(row)
        r['target1_relation'], r['target2_relation'] = (relation(r[k]) for k in ('target1', 'target2'))
        for method in ('mean', 'sum'):
            a, b = (priors[r[k]][method + '_log_likelihood'] for k in ('target1', 'target2'))
            delta = a - b
            choice = 0 if delta == 0 else 1 if delta > 0 else 2
            r.update({method + '_prior1': a, method + '_prior2': b,
                      method + '_prior_gap': delta, method + '_prior_choice': choice,
                      method + '_normalized_t1_share': sigmoid(delta),
                      method + '_prior_correct': choice == r['gold'],
                      method + '_prior_context_agree': choice != 0 and choice == r[method + '_choice']})
        result.append(r)
    return result


def describe(rows, method, weighted=True):
    total = sum(r['weight'] if weighted else 1 for r in rows)
    def avg(fn): return sum((r['weight'] if weighted else 1) * fn(r) for r in rows) / total
    winners = sorted({r[k] for r in rows for k in ('target1_relation', 'target2_relation')})
    return {
        'judgments': len(rows), 'unique_target_pairs': len({(r['target1'], r['target2']) for r in rows}),
        'prior1': avg(lambda r: r[method + '_prior1']),
        'prior2': avg(lambda r: r[method + '_prior2']),
        'gap_t1_minus_t2': avg(lambda r: r[method + '_prior_gap']),
        't1_win_rate': avg(lambda r: r[method + '_prior_choice'] == 1),
        't2_win_rate': avg(lambda r: r[method + '_prior_choice'] == 2),
        'tie_rate': avg(lambda r: r[method + '_prior_choice'] == 0),
        'normalized_t1_share': avg(lambda r: r[method + '_normalized_t1_share']),
        'prior_only_accuracy': avg(lambda r: r[method + '_prior_correct']),
        'context_choice_agreement': avg(lambda r: r[method + '_prior_context_agree']),
        'relation_win_rates': {word: avg(lambda r: r[method + '_prior_choice'] != 0 and
             r[f"target{r[method + '_prior_choice']}_relation"] == word) for word in winners},
    }


def pair_table(rows, priors):
    groups = defaultdict(list)
    for row in rows: groups[row['category'], row['contrast'], row['target1'], row['target2']].append(row)
    result = []
    totals = Counter()
    for r in rows: totals[r['category']] += r['weight']
    for (category, contrast, t1, t2), rs in sorted(groups.items()):
        row = {'category': category, 'contrast': contrast, 'Target1': t1, 'Target2': t2,
               'judgment_uses': len(rs), 'weight_within_category': sum(r['weight'] for r in rs) / totals[category],
               'tokens1': priors[t1]['token_count'], 'tokens2': priors[t2]['token_count']}
        for method in ('mean', 'sum'):
            for suffix in ('prior1', 'prior2', 'prior_gap', 'prior_choice', 'normalized_t1_share'):
                row[method + '_' + suffix] = rs[0][method + '_' + suffix]
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/spatial_relations/qwen3_step19500_shortened_v2.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=12)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    for spec in manifest["sources"]:
        for path in spec["metadata_paths"]:
            precision.require_matching_precision(args, json.loads((ROOT / path).read_text()))
    comparisons, provenance = load_comparisons(manifest, ROOT)
    model_path = provenance['model']
    extras = []
    extra_sources = {}
    for name, rel in (
        ('minimal', 'cardinal_situation_probe/qwen3_359m_step19500_minimal_v1'),
        ('front_behind', 'front_behind_situation_probe/qwen3_359m_step19500_v2_0'),
    ):
        directory = ROOT / 'runs/research/bos_aligned_proto' / rel
        metadata = json.loads((directory / 'summary.json').read_text())
        precision.require_matching_precision(args, metadata)
        assert metadata['model'] == model_path and metadata['score_reduction'] == 'mean'
        source = directory / 'item_scores.jsonl'
        rows = [json.loads(l) for l in source.read_text().splitlines()]
        extra_sources[name] = {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
        rows = [r for r in rows if r['probe_family'] == 'event']
        if name == 'minimal':
            rows = [r for r in rows if r['persistence_cue'] != 'explicit']
            for axis in ('north_south', 'east_west'):
                extras += supplement_rows([r for r in rows if r['axis'] == axis], 'minimal_' + axis)
        else: extras += supplement_rows(rows, name)
    texts = sorted({r[k] for r in comparisons + extras for k in ('target1', 'target2')})
    print(f'{len(comparisons)} benchmark judgments; {len(texts)} unique answers including supplementary blocks.', flush=True)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluation.ewok import per_token_unconditional_log_likelihood, resolve_bos_token_id
    assert torch.cuda.is_available()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / 'input_manifest.json').write_bytes(args.manifest.read_bytes())
    (out / 'evaluator.py').write_bytes(Path(__file__).read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=precision.weight_dtype(args), attn_implementation='eager').to('cuda').eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    priors = {}
    with torch.inference_mode(), (out / 'answer_priors.jsonl').open('w') as stream:
        for start in range(0, len(texts), 96):
            batch = texts[start:start + 96]
            scores = per_token_unconditional_log_likelihood(model, tokenizer, batch, device='cuda', batch_size=args.batch_size)
            assert len(scores) == len(batch)
            for text, score in zip(batch, scores):
                values = score.detach().float().cpu().tolist()
                ids = tokenizer.encode(text, add_special_tokens=False)
                assert values and len(values) == len(ids) and all(math.isfinite(v) for v in values)
                row = {'text': text, 'token_ids': ids, 'tokens': tokenizer.convert_ids_to_tokens(ids),
                       'token_count': len(ids), 'token_log_probs': values,
                       'mean_log_likelihood': math.fsum(values) / len(values),
                       'sum_log_likelihood': math.fsum(values)}
                priors[text] = row
                stream.write(json.dumps(row) + '\n')
            stream.flush(); print(f'Scored {len(priors)}/{len(texts)} answer priors', flush=True)
    # Check saved token scores rather than relying only on in-memory reductions.
    persisted = {r['text']: r for r in map(json.loads, (out / 'answer_priors.jsonl').read_text().splitlines())}
    assert persisted == priors
    for r in persisted.values():
        assert math.fsum(r['token_log_probs']) == r['sum_log_likelihood']
        assert r['sum_log_likelihood'] / r['token_count'] == r['mean_log_likelihood']
    main_rows, extra_rows = enrich(comparisons, priors), enrich(extras, priors)
    all_rows = main_rows + extra_rows
    (out / 'comparison_priors.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in all_rows))
    pairs = pair_table(all_rows, priors)
    with (out / 'target_pair_priors.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(pairs)
    scopes = {cat: [r for r in all_rows if r['category'] == cat] for cat in sorted({r['category'] for r in all_rows})}
    scopes['overall_six_categories'] = main_rows
    result = {'model': model_path, **precision.metadata(args), 'attention': 'eager',
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'bos_token_id': resolve_bos_token_id(tokenizer), 'unique_answers': len(priors),
              'convention': 'P(target as written | evaluator BOS), no scenario, no added leading space, no EOS; full answer, not bare relation word',
              'main_weighting': 'same category/family/case/evidence/wording weights as shortened six-category benchmark',
              'supplement_weighting': 'each separately normalized: family/evidence/case/variants; minimal movement excludes explicit persistence and controls',
              'sources': provenance, 'supplement_sources': extra_sources,
              'results': {name: {method: {'balanced': describe(rs, method), 'pooled': describe(rs, method, False)}
                                for method in ('mean', 'sum')} for name, rs in scopes.items()},
              'validation': 'All unique target token arrays and reductions persisted and reconstructed; benchmark selections, weights and contextual decisions validated.'}
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Default answer priors: custom spatial benchmark', '', result['convention'], '',
             'Primary score: mean token log likelihood. Positive gap favors T1. Higher (less negative) scores are preferred.', '',
             '| Scope | Mean prior T1 | Mean prior T2 | Gap (nats/token) | T1 wins | T2 wins | Prior/context choice agreement |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, methods in result['results'].items():
        r = methods['mean']['balanced']
        lines.append(f"| {name} | {r['prior1']:.4f} | {r['prior2']:.4f} | {r['gap_t1_minus_t2']:+.4f} | {r['t1_win_rate']:.2%} | {r['t2_win_rate']:.2%} | {r['context_choice_agreement']:.2%} |")
    lines += ['', '## Preferred relation words (full-sentence mean priors)', '', '| Scope | Weighted winner shares |', '|---|---|']
    for name, methods in result['results'].items():
        if name == 'overall_six_categories': continue
        words = methods['mean']['balanced']['relation_win_rates']
        lines.append('| ' + name + ' | ' + '; '.join(f'{w}: {v:.2%}' for w, v in words.items()) + ' |')
    lines += ['', '## Interpretation', '',
        '- The six-category overall excludes front/behind and both minimal-axis supplements. Supplements retain their own denominators.',
        '- T1/T2 are candidate slots, not globally fixed relation words. Entity-order inversions can change the word in T1. The winner-word table describes surface answer words, not an order-independent world relation.',
        '- A prior-only baseline cannot distinguish opposing matched contexts. It can have strong answer preferences while scoring 50% on direction-balanced pairs.',
        '- Every exact ordered answer pair is listed in target_pair_priors.csv, with both scores, mean and sum gaps, token counts, preference and category weight. Every unique sentence has token-level scores in answer_priors.jsonl.',
        '- Sigmoid(mean-gap), saved as normalized_t1_share, is a normalized geometric-mean score share, NOT a calibrated probability of choosing T1. Sigmoid(sum-gap) is the relative sequence-likelihood share between the two scored strings. Neither is the percentage of pairs won.',
        '- Mean and sum reductions are both saved; the report above uses mean to match the benchmark. Leading-space and neutral-prefix conventions may change priors; these are BOS-only full answers, not bridge-conditioned answers or bare direction words.',
        '- These are deterministic summaries for this checkpoint and fixed answer inventory, not an estimate over unseen tasks; no binomial confidence interval is assigned to repeated answer forms.',
        '- Context/prior agreement is descriptive, not proof the model ignores context. This report does not apply PMI or change benchmark scores.', '', result['validation']]
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__': main()
