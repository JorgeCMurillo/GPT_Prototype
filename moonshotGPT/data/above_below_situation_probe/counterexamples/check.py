"""Verify every rendered key, then score the original and both diagnostic blocks."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from data.above_below_situation_probe.counterexamples import build
from data.spatial_benchmark import report

LEVELS = dict(zip('bottom lower middle upper top'.split(), range(1, 6)))
RULES = ('designated target', 'answer subject', 'sole mover or subject', 'compare both')
SPEC_PATH = HERE.parents[1] / 'spatial_benchmark/qwen3_step19500_shortened_v2.json'


def parse(context, noun):
    clause = re.search(r'The ' + re.escape(noun) + r' [^.]*', context)[0]
    words = re.findall(r'\b(?:[1-5]|bottom|lower|middle|upper|top)\b', clause)
    positions = [int(word) if word.isdigit() else LEVELS[word] for word in words]
    assert len(positions) == (2 if ' moves from ' in clause else 1)
    return [positions[0], positions[-1]]


def predict(context, choices, rule, designated=None, cutoff=4):
    subject, other = re.fullmatch(r'The (\w+) is (?:above|below) the (\w+)\.', choices[0]).groups()
    assert set(choices) == {f'The {subject} is {word} the {other}.' for word in ('above', 'below')}
    if rule == 'compare both':
        higher = parse(context, subject)[1] > parse(context, other)[1]
    else:
        selected = subject
        if rule == 'designated target':
            selected = designated
        if rule == 'sole mover or subject':
            movers = re.findall(r'The (\w+) moves from ', context)
            if len(movers) == 1:
                selected = movers[0]
        higher = (parse(context, selected)[1] >= cutoff) == (selected == subject)
    return f"The {subject} is {'above' if higher else 'below'} the {other}."


def check_row(row):
    choices = [row['Target1'], row['Target2']]
    for i, side in enumerate(('above', 'below'), start=1):
        context = row[f'Context{i}']
        for role in ('target', 'reference'):
            path = parse(context, row[f'{role}_object'])
            assert path == [row[f'{role}_{point}_{side}'] for point in ('start', 'end')]
        assert predict(context, choices, 'compare both') == row[row[f'correct_target_for_context{i}']]


def evaluate(rows, rule, spec, cutoff=4):
    scored = []
    for row in rows:
        choices = [row['Target1'], row['Target2']]
        designated = row['target_object'] if rule == 'designated target' else None
        ok = []
        for i in (1, 2):
            context = row[f'Context{i}']
            pred = predict(context, choices, rule, designated, cutoff)
            assert pred == predict(context, choices[::-1], rule, designated, cutoff)
            ok.append(pred == row[row[f'correct_target_for_context{i}']])
        scored.append(dict(row, binary_accuracy=sum(ok)/2, both_correct=all(ok)))
    # Only the original v1.3 block has 2,304 pairs. All weighting fields are unchanged.
    normalized = report.normalize(scored, dict(spec, expected_pairs=len(rows)))
    summary = report.summarize(normalized, n_bootstrap=100)['categories']['above_below']
    def estimates(s):
        return {k: round(s[k]['estimate'], 8) for k in ('accuracy', 'both_correct')}
    return dict(**estimates(summary), families={k: estimates(v) for k, v in summary['families'].items()})


def run():
    config = json.loads(build.CONFIG.read_text())
    cases = build.read_cases(config)
    spec = next(s for s in json.loads(SPEC_PATH.read_text())['sources'] if s['category'] == 'above_below')
    manifest = json.loads((build.OUT/'manifest.json').read_text())
    assert manifest['cases_sha256'] == build.digest(build.CASES)
    assert manifest['components_sha256'] == build.digest(build.CONFIG)
    results = {}
    for block in ('original', *build.BLOCKS):
        if block == 'original':
            rows = [r for r in report.read_rows(build.PARENT/'generated/probes.jsonl') if r['probe_family']=='applied']
            assert len(rows) == spec['expected_pairs']
        else:
            file = build.OUT / f'{block}.jsonl'
            assert build.digest(file) == manifest['blocks'][block]['sha256']
            rows = report.read_rows(file)
            selected = [c for c in cases if c['block'] == block]
            assert rows == list(build.render(selected, config))
            assert Counter(r['case_id'] for r in rows) == {c['id']: 192 for c in selected}
        for row in rows:
            check_row(row)
        results[block] = {}
        for rule in RULES:
            result = evaluate(rows, rule, spec)
            results[block][rule] = result
            print(f"{block:14} {rule:24} {result['accuracy']:7.2%} {result['both_correct']:7.2%}")
            if rule == 'compare both':
                assert result['both_correct'] == 1
            elif block == 'same_band' or (block == 'fixed_target' and rule == 'designated target'):
                assert all(v == {'accuracy': .5, 'both_correct': 0} for v in result['families'].values())
        # Check how much a change of threshold alone could recover.
        results[block]['cutoff_sweep'] = {
            str(t): evaluate(rows, 'sole mover or subject', spec, t)['accuracy']
            for t in (2, 3, 4, 5)
        }
        print('    mover/subject cutoff sweep:', results[block]['cutoff_sweep'])
    return results


if __name__ == '__main__':
    results = run()
    (build.OUT/'shortcut_scores.json').write_text(json.dumps(results, indent=2)+'\n')
