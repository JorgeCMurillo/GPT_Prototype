#!/usr/bin/env python3
"""Compare the four completed 778M checkpoints on the same full COMPS set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-results', type=Path, required=True)
    args = parser.parse_args()
    old = ROOT/'runs/evaluation/comps_entity_qwen3_20b_bos_20261024'
    entries = [
        ('ClimbMix 10B', args.new_results/'climbmix_10b'),
        ('ClimbMix 20B', old/'climbmix_20b'),
        ('FineWeb-Edu 9.85B', args.new_results/'finewebedu_10b'),
        ('FineWeb-Edu 20B', old/'finewebedu_20b'),
    ]
    results = []
    reference_hashes = None
    comparisons = []
    for label, folder in entries:
        metadata = json.loads((folder/'metadata.json').read_text())
        metrics = json.loads((folder/'comps_metrics.json').read_text())
        assert metadata['parameters'] == 778114048
        assert metadata['prepend_bos'] and metadata['bos_token_id'] == 50256
        assert metadata['dtype'] == 'float32' and not metadata['allow_tf32']
        assert metrics['items'] == 91028 and metrics['all_inputs_bos_verified']
        assert metrics['reference_max_absolute_error'] < 1e-4
        if reference_hashes is None:
            reference_hashes = metrics['data_sha256']
        assert metrics['data_sha256'] == reference_hashes
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
                   for p, h in reference_hashes.items())
        for reduction in ['sum', 'mean']:
            assert sum(1 for _ in (folder/f'comps_{reduction}_items.jsonl').open()) == 91028
        rows = [r for r in metrics['summary_rows'] if r['score_reduction'] == 'sum']
        overall = next(r for r in rows if r['group_scope'] == 'overall')
        micro = next(r for r in rows if r['group_scope'] == 'overall_micro')
        subtasks = {r['group_name']: r for r in rows if r['group_scope'] == 'subtask'}
        assert overall['ties'] == 0
        record = {'model': label, 'training_tokens': metadata['training_tokens'],
                  'macro_accuracy': overall['score'], 'micro_accuracy': micro['score'],
                  **{k: subtasks[k]['score'] for k in
                     ['base', 'wugs', 'wugs_dist_before', 'wugs_dist_in_between']},
                  'pairs': metrics['items'], 'checkpoint': metadata['checkpoint'],
                  'source_results': str(folder.resolve())}
        comparisons.append(record)
        results.append({'comparison': record, 'metadata': metadata, 'metrics': metrics})
    out = args.new_results
    with (out/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    (out/'comparison.json').write_text(json.dumps({'models': results}, indent=2)+'\n')
    lines = ['COMPS: all four custom-pretrained Qwen3 778M checkpoints', '',
             'All models have 778,114,048 parameters and use the checkpoint-local GPT-2 tokenizer.',
             '91,028 COMPS pairs; BOS 50256 prepended; float32 inference; TF32 disabled.',
             'The same property continuation is scored after the acceptable and unacceptable prefixes.',
             'Primary scoring is summed continuation-token log likelihood; mean diagnostics also saved.',
             'Overall macro accuracy gives equal weight to the four subtasks; chance is 50%.',
             'No exact ties were observed. All four input dataset hashes match.',
             'The two 20B results reuse completed evaluations from 2026-10-24; the 10B results are new.',
             '', f"{'Model':<24} {'Overall':>9} {'Base':>9} {'Wugs':>9} {'Dist before':>13} {'Dist between':>14}"]
    for r in comparisons:
        lines.append(f"{r['model']:<24} " + ' '.join(f'{100*r[k]:>8.2f}%' for k in
                    ['macro_accuracy','base','wugs','wugs_dist_before','wugs_dist_in_between']))
    lines += ['', 'Base: concept-property knowledge without invented category labels.',
              'Wugs: property inheritance through an invented category label.',
              'Distractor before: distractor definition precedes the relevant definition.',
              'Distractor between: distractor definition intervenes between the relevant definition and query.',
              '', 'Subtask sizes: base 49,340; each other subtask 13,896.']
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(11, 5.5), layout='constrained')
    x = np.arange(4)
    keys = ['base','wugs','wugs_dist_before','wugs_dist_in_between']
    colors = ['#568fae','#235571','#e5b268','#b97519']
    for i, r in enumerate(comparisons):
        bars = ax.bar(x+(i-1.5)*0.19, [100*r[k] for k in keys], 0.19,
                      color=colors[i], label=r['model'])
        ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=3)
    ax.axhline(50, color='gray', linestyle='--', linewidth=1, label='Chance')
    ax.set_xticks(x, ['Base','Wugs','Distractor before','Distractor in between'])
    ax.set_ylim(0, 105)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('COMPS: four Qwen3 778M models · identical data and BOS convention')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5,-0.12), ncol=3, fontsize=9)
    fig.savefig(out/'comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
