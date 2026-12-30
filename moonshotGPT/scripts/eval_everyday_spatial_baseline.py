#!/usr/bin/env python3
"""Score curated spatial pairs using the existing EWoK scoring implementations."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import ewok, precision
from data.spatial_relations.supplemental.spatial_everyday_scenes import prompt_scoring as prompted

DATA = ROOT / 'data/spatial_relations/supplemental/spatial_everyday_scenes'
KEYS = ('C1T1', 'C1T2', 'C2T1', 'C2T2')


def token_record(scores):
    values = scores.detach().float().cpu().tolist()
    assert values and all(math.isfinite(v) for v in values)
    return dict(token_logps=values, count=len(values), sum=sum(values), mean=mean(values))


def decision_metrics(row, scores):
    completion = {}
    context = {}
    for ci in (1, 2):
        correct = int(row[f'correct_target_for_context{ci}'][-1])
        completion[f'C{ci}'] = scores[f'C{ci}T{correct}'] - scores[f'C{ci}T{3-correct}']
    for tj in (1, 2):
        support = [ci for ci in (1, 2) if row[f'correct_target_for_context{ci}'] == f'Target{tj}']
        if len(support) != 1:
            raise ValueError('Fixed-target comparison requires one supporting and one contradicting context.')
        ci = support[0]
        context[f'T{tj}'] = scores[f'C{ci}T{tj}'] - scores[f'C{3-ci}T{tj}']
    return dict(completion_margins=completion, context_margins=context)


def margin_summary(values):
    return dict(n=len(values), correct=sum(v > 0 for v in values),
                accuracy=mean(v > 0 for v in values), ties=sum(v == 0 for v in values),
                mean_signed_margin=mean(values), median_signed_margin=median(values))


def summarize(rows):
    out = dict(pairs=len(rows))
    for method in ('regular_mean', 'regular_sum', 'true_false'):
        stats = {}
        for kind in ('completion', 'context'):
            values = [v for r in rows for v in r['metrics'][method][kind + '_margins'].values()]
            stats[kind] = margin_summary(values)
            stats[kind]['both_correct_pairs'] = sum(
                all(v > 0 for v in r['metrics'][method][kind + '_margins'].values()) for r in rows)
            stats[kind]['both_correct_rate'] = stats[kind]['both_correct_pairs'] / len(rows)
        out[method] = stats
    labels = [r['label_judgments'][k] for r in rows for k in KEYS]
    out['absolute_true_false'] = margin_summary([j['correct_label_margin'] for j in labels])
    out['absolute_true_false']['predictions'] = dict(Counter(j['prediction'] for j in labels))
    out['absolute_true_false']['by_gold'] = {
        label: margin_summary([j['correct_label_margin'] for j in labels if j['gold'] == label])
        for label in ('True', 'False')}
    out['absolute_true_false']['all_four_correct_pairs'] = sum(
        all(j['correct_label_margin'] > 0 for j in r['label_judgments'].values()) for r in rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--title', default='Everyday spatial baseline: Qwen3 359M, step 19,500')
    parser.add_argument('--true-token', default='True')
    parser.add_argument('--false-token', default='False')
    parser.add_argument('--answer-separator', default=' ')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this evaluation; no CPU fallback.')
    if args.batch_size < 1:
        raise ValueError('batch-size must be positive')
    started = time.monotonic()
    model_path = args.model
    rows = [json.loads(line) for line in (DATA / 'generated/probes.jsonl').read_text().splitlines()]
    assert len(rows) == 35 and len({r['probe_id'] for r in rows}) == 35
    template = (DATA / 'true_false_prompt.txt').read_text()
    existing_prompt = ROOT.parent / 'hf_ewok_eval/prompts/qwen3_statement_logprob/statement_support_true_false.txt'
    if existing_prompt.is_file():
        assert template == existing_prompt.read_text()
    # The standalone benchmark checkout includes the rendered prompts.
    for line in (DATA / 'generated/true_false.jsonl').read_text().splitlines():
        example = json.loads(line)
        assert example['prompt'] == prompted._render_statement_prompt(
            template_text=template, context_text=example['context'], statement_text=example['statement'])
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ('probes.jsonl', 'true_false.jsonl', 'manifest.json'):
        shutil.copyfile(DATA / 'generated' / name, out / ('input_' + name))
    (out / 'prompt.txt').write_text(template)
    shutil.copyfile(__file__, out / 'evaluator.py')
    print(f'Loading {model_path}\nGPU: {torch.cuda.get_device_name(0)}; physical mapping {os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=precision.weight_dtype(args), local_files_only=True).to('cuda:0').eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    label_texts = {'True': args.true_token, 'False': args.false_token}
    label_ids = {label: tokenizer.encode(args.answer_separator + text, add_special_tokens=False)
                 for label, text in label_texts.items()}
    if any(len(ids) != 1 for ids in label_ids.values()):
        raise ValueError('This comparison requires one-token answer labels.')
    print(f'Label token IDs: {label_ids}', flush=True)
    records = [{**row, 'regular': {}, 'true_false': {}} for row in rows]
    for key in KEYS:
        ci, tj = int(key[1]), int(key[3])
        contexts = [r[f'Context{ci}'] for r in rows]
        targets = [r[f'Target{tj}'] for r in rows]
        print(f'Scoring regular {key}', flush=True)
        raw = ewok.per_token_conditional_log_likelihood(model, tokenizer, contexts, targets,
                                                        device='cuda:0', batch_size=args.batch_size)
        for record, scores in zip(records, raw, strict=True):
            record['regular'][key] = token_record(scores)
        del raw
        prompts = [prompted._render_statement_prompt(template_text=template, context_text=c, statement_text=t)
                   for c, t in zip(contexts, targets, strict=True)]
        for label in ('True', 'False'):
            print(f'Scoring label {label} for {key}', flush=True)
            values = prompted._conditional_target_token_logps(
                model, tokenizer, prefixes=prompts, targets=[label_texts[label]] * len(rows),
                answer_separator=args.answer_separator, batch_size=args.batch_size, device='cuda:0')
            for record, scores in zip(records, values, strict=True):
                record['true_false'].setdefault(key, {})[label] = token_record(scores)
            del values
    for record in records:
        margins = {}
        record['label_judgments'] = {}
        for key in KEYS:
            values = record['true_false'][key]
            # Sum is literal log probability; one-token labels also match earlier mean scoring.
            margin = values['True']['sum'] - values['False']['sum']
            values['true_false_margin'] = margins[key] = margin
            gold = 'True' if record[f'correct_target_for_context{key[1]}'] == f'Target{key[3]}' else 'False'
            record['label_judgments'][key] = dict(
                gold=gold, prediction='True' if margin > 0 else 'False' if margin < 0 else 'tie',
                correct_label_margin=margin if gold == 'True' else -margin)
        record['metrics'] = {
            'regular_' + reduction: decision_metrics(record, {k: record['regular'][k][reduction] for k in KEYS})
            for reduction in ('mean', 'sum')}
        record['metrics']['true_false'] = decision_metrics(record, margins)
    (out / 'items.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    groups = defaultdict(list)
    for r in records:
        groups[r['category']].append(r)
    result = dict(
        created_utc=datetime.now(timezone.utc).isoformat(), model=str(Path(model_path).resolve()),
        dataset_version=json.loads((out / 'input_manifest.json').read_text())['version'],
        dataset_sha256=hashlib.sha256((out / 'input_probes.jsonl').read_bytes()).hexdigest(),
        user_review='User accepted examples before requesting this baseline; input snapshot retains generation-time pending status.',
        **precision.metadata(args), device='cuda:0', cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__, transformers_version=transformers.__version__,
        batch_size=args.batch_size, parameters=sum(p.numel() for p in model.parameters()),
        label_token_ids=label_ids, elapsed_seconds=time.monotonic()-started,
        label_texts=label_texts, answer_separator=args.answer_separator,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        scoring=dict(regular='Mean target-token log probability after context + space; summed scores also saved.',
                     true_false=f'Sum log P({args.true_token!r}) minus sum log P({args.false_token!r}); answer separator {args.answer_separator!r}, prompt ends in newline.',
                     bos='Existing EWoK helpers prepend tokenizer BOS (fallback EOS/pad).',
                     ties='Exact ties count as incorrect.',
                     margins='Correct minus incorrect score; positive is correct. Raw and label-score scales differ.'),
        overall=summarize(records), by_category={k: summarize(v) for k, v in groups.items()},
    )
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    overall = result['overall']
    report = ['# ' + args.title, '',
              f'Dataset v{result["dataset_version"]}: 35 paired scenes; physical GPU {result["cuda_visible_devices"]}. Weights use {args.dtype} and log-softmax uses float32.', '',
              '| Measure | Regular completion score | True/False margin score |',
              '|---|---:|---:|']
    for kind, label in (('completion', 'Choose T1/T2 within a fixed context'), ('context', 'Choose C1/C2 for a fixed statement')):
        a,b = overall['regular_mean'][kind],overall['true_false'][kind]
        report.append(f'| {label} | {a["correct"]}/{a["n"]} ({a["accuracy"]:.2%}) | {b["correct"]}/{b["n"]} ({b["accuracy"]:.2%}) |')
    labels = overall['absolute_true_false']
    report.extend(['',f'Absolute True/False accuracy: **{labels["correct"]}/{labels["n"]} ({labels["accuracy"]:.2%})**.',
                   f'Predictions: `{labels["predictions"]}`. All four labels correct: {labels["all_four_correct_pairs"]}/35 pairs.', '',
                   '| Relation | Raw target choice | TF target ranking | Raw context choice | TF context choice | Absolute TF |',
                   '|---|---:|---:|---:|---:|---:|'])
    for category, stats in result['by_category'].items():
        vals = [stats[m][k]['accuracy'] for m,k in [('regular_mean','completion'),('true_false','completion'),('regular_mean','context'),('true_false','context')]]
        vals.append(stats['absolute_true_false']['accuracy'])
        report.append('| ' + category + ' | ' + ' | '.join(f'{v:.0%}' for v in vals) + ' |')
    report.extend(['', '## Margins and paired correctness', '',
                   '| Score | Decision | Mean signed margin | Median signed margin | Both correct pairs | Ties |',
                   '|---|---|---:|---:|---:|---:|'])
    for method in ('regular_mean', 'true_false'):
        for kind in ('completion','context'):
            s=overall[method][kind]
            report.append(f'| {method} | {kind} | {s["mean_signed_margin"]:.6f} | {s["median_signed_margin"]:.6f} | {s["both_correct_pairs"]}/35 | {s["ties"]} |')
    report.extend(['',f'Correct-label margin: mean {labels["mean_signed_margin"]:.6f}, median {labels["median_signed_margin"]:.6f}.', '',
                   'Positive signed margins favor the correct answer. Compare each scoring method with itself after training; the two methods use different score scales.', '',
                   'Only five pairs per relation. All 140 labels and the two sets of 70 ranking decisions are dependent views of these 35 scenes, which also reuse event families. Results are descriptive, not evidence of broad transfer.', '',
                   'This evaluation uses teacher-forced completion likelihood scoring and does not update model weights or select prompts. No chat template, EOS scoring, PMI, or calibration was added.', '',
                   'Items include exact source text, all token log probabilities, both reductions, gold labels, predictions, and signed margins. Input files and evaluator are snapshotted beside this report.', ''])
    (out / 'report.md').write_text('\n'.join(report))
    print(json.dumps(result['overall'], indent=2), flush=True)
    print(f'Saved {out}', flush=True)


if __name__ == '__main__':
    main()
