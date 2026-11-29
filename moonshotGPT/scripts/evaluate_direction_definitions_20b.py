#!/usr/bin/env python3
"""Evaluate existing directional definition pairs on the two final 20B models."""

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_comps_entity_20b import checkpoint_for, score_batch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('SPATIAL_PROBE_DATA', ROOT / 'data')).expanduser()
TASKS = ['above_below_definition_probe', 'cardinal_definition_probe']


def summarize(rows):
    return {
        'pairs': len(rows), 'judgments': 2*len(rows),
        'accuracy': statistics.mean(r['accuracy'] for r in rows),
        'both_correct': statistics.mean(r['both_correct'] for r in rows),
        'context1_accuracy': statistics.mean(r['correct_context1'] for r in rows),
        'context2_accuracy': statistics.mean(r['correct_context2'] for r in rows),
        'first_target_choice_share': statistics.mean(r['first_target_choice_share'] for r in rows),
        'ties': sum(r['ties'] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--source-dir', type=Path, default=SOURCE,
                        help='Directory containing the generated direction probe datasets.')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    probes = []
    hashes = {}
    for task in TASKS:
        source = args.source_dir/task/'generated/probes.jsonl'
        raw = source.read_bytes()
        hashes[task] = hashlib.sha256(raw).hexdigest()
        (out/f'{task}_input.jsonl').write_bytes(raw)
        subset = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert len(subset) == 80
        probes.extend({'dataset': task, **row} for row in subset)
    assert len({(r['dataset'], r['probe_id']) for r in probes}) == len(probes)
    keys = list(dict.fromkeys((r[f'Context{c}'],r[f'Target{t}'])
                             for r in probes for c in (1,2) for t in (1,2)))
    comparisons = []
    for name in ['climbmix_20b', 'finewebedu_20b']:
        start = time.monotonic()
        checkpoint = checkpoint_for(name)
        target = out/name
        target.mkdir()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
        bos = tokenizer.bos_token_id
        assert bos == 50256
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32,
            attn_implementation='eager',
        ).eval()
        assert next(model.parameters()).device.type == 'cpu'
        assert model.config.bos_token_id == bos
        encoded = []
        for context, continuation in keys:
            prefix = tokenizer.encode(context, add_special_tokens=False)
            joint = tokenizer.encode(context+' '+continuation, add_special_tokens=False)
            assert joint[:len(prefix)] == prefix and len(joint) > len(prefix)
            # With BOS at index 0, output at len(prefix) predicts the first target.
            encoded.append(((bos, *joint), len(prefix), len(joint)))
        checks = [encoded[i] for i in [0,len(encoded)//3,len(encoded)//2,len(encoded)-1]]
        fast = score_batch(model, checks, bos, 'cpu')
        reference = score_batch(model, checks, bos, 'cpu', reference=True)
        error = max(abs(a-b) for a,b in zip(fast,reference))
        assert error < 1e-4, error
        print(f'{name}: {len(probes)} paired probes, {len(keys)} unique sequences; '
              f'BOS verified; reference error={error:.3g}', flush=True)
        scores = {}
        order = sorted(range(len(encoded)), key=lambda i:len(encoded[i][0]))
        last = time.monotonic()
        with (target/'sequence_scores.jsonl').open('w') as f:
            for offset in range(0,len(order),16):
                indices = order[offset:offset+16]
                values = score_batch(model,[encoded[i] for i in indices],bos,'cpu')
                for index, value in zip(indices,values):
                    tokens, begin, end = encoded[index]
                    count = end-begin
                    scores[keys[index]] = value/count
                    f.write(json.dumps({'context':keys[index][0], 'target':keys[index][1],
                                        'sum_logprob':value, 'target_token_count':count,
                                        'mean_logprob':value/count,'input_ids':tokens,
                                        'score_start':begin,'score_end':end})+'\n')
                f.flush()
                if time.monotonic()-last >= 20:
                    print(f'{name}: {len(scores)}/{len(keys)} sequences, '
                          f'{time.monotonic()-start:.0f}s',flush=True)
                    last=time.monotonic()
        rows=[]
        for p in probes:
            row=dict(p)
            correct=[]
            first=[]
            ties=0
            for c in (1,2):
                for t in (1,2):
                    row[f'S{c}{t}']=scores[p[f'Context{c}'],p[f'Target{t}']]
                a,b=row[f'S{c}1'],row[f'S{c}2']
                prediction='tie' if a==b else 'Target1' if a>b else 'Target2'
                hit=prediction==p[f'correct_target_for_context{c}']
                row[f'prediction_context{c}']=prediction
                row[f'correct_context{c}']=hit
                correct.append(hit)
                first.append(prediction=='Target1')
                ties+=a==b
            row.update(accuracy=sum(correct)/2,both_correct=all(correct),
                       first_target_choice_share=sum(first)/2,ties=ties)
            rows.append(row)
        (target/'item_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        grouped=[]
        for dataset in TASKS:
            selected=[r for r in rows if r['dataset']==dataset]
            factors_list = ([('probe_family','direction'),('probe_family','direction','phrase_pair_id'),
                             ('probe_family','direction','design_block','context_entity_order')]
                            if dataset.startswith('above') else
                            [('axis','probe_family'),('axis','probe_family','mapping_direction')])
            for factors in factors_list:
                groups={}
                for row in selected:
                    groups.setdefault(tuple(row[k] for k in factors),[]).append(row)
                for key, subset in groups.items():
                    grouped.append({'dataset':dataset,'grouping':'+'.join(factors),
                                    'group':'|'.join(key),**summarize(subset)})
        defs=[r for r in rows if r['dataset']==TASKS[0] and r['probe_family']=='literal_definition']
        forward=summarize([r for r in defs if r['direction']=='word_to_definition'])
        reverse=summarize([r for r in defs if r['direction']=='definition_to_word'])
        headline={'above_below_word_to_definition':forward['accuracy'],
                  'above_below_definition_to_word':reverse['accuracy'],
                  'above_below_direction_balanced':(forward['accuracy']+reverse['accuracy'])/2}
        for axis in ['north_south','east_west']:
            for family in ['direction_definition','opposite_direction','relative_map_position']:
                selected=[r for r in rows if r['dataset']==TASKS[1]
                          and r['axis']==axis and r['probe_family']==family]
                headline[axis+'_'+family]=summarize(selected)['accuracy']
        result={
            'model':name,'checkpoint':str(checkpoint),'datasets_sha256':hashes,
            'bos_token_id':bos,'tokenizer_path':str(checkpoint),'prepend_bos':True,
            'dtype':'float32','device':'cpu','torch':torch.__version__,
            'transformers':transformers.__version__,'score_reduction':'mean',
            'ties_incorrect':True,'reference_max_absolute_error':error,
            'pairs':len(rows),'unique_sequences':len(keys),'headline':headline,
            'groups':grouped,'elapsed_seconds':time.monotonic()-start,
        }
        (target/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        with (target/'grouped_scores.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(grouped[0]))
            writer.writeheader();writer.writerows(grouped)
        comparisons.append({'model':name,**headline})
        print(json.dumps({'model':name,'headline':headline,'seconds':result['elapsed_seconds']}),flush=True)
        del model
        gc.collect()
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]))
        writer.writeheader();writer.writerows(comparisons)
    (out/'comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')


if __name__=='__main__':
    main()
