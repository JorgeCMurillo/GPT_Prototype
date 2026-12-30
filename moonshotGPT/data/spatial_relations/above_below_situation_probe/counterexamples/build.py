"""Build two diagnostic splits using the original above/below language templates."""
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT.parents[2]))
from data.spatial_relations.above_below_situation_probe import generate as original

CONFIG = PARENT / 'components.json'
CASES = HERE / 'cases.csv'
OUT = HERE / 'generated'
BLOCKS = ('fixed_target', 'same_band')
FAMILIES = {'static_placement', 'target_crosses', 'reference_crosses',
            'target_moves_without_crossing', 'both_move'}
VERSION = '1.3-counterexamples-v1'


def path(text):
    levels = [int(s) for s in text.split('>')]
    assert len(levels) == 1 or (len(levels) == 2 and levels[0] != levels[1])
    return [levels[0], levels[-1]]


def read_cases(config):
    cases = []
    with CASES.open() as source:
        for raw in csv.DictReader(source):
            case = dict(id=raw['case_id'], block=raw['block'], event_family=raw['event_family'],
                        event_subtype=raw['event_subtype'])
            for side in ('above', 'below'):
                case[side] = {role: path(raw[f'{side}_{role}']) for role in ('target', 'reference')}
            original.validate_case(case)
            a, b = case['above'], case['below']
            if case['block'] == 'fixed_target':
                assert a['target'][1] == b['target'][1]
                if case['event_family'] != 'target_crosses':
                    assert a['target'] == b['target']
            else:
                assert case['block'] == 'same_band'
                assert len({p[1] >= 4 for side in (a, b) for p in side.values()}) == 1
            cases.append(case)
    all_cases = config['cases'] + cases
    assert len({c['id'] for c in all_cases}) == len(all_cases)
    assert len({tuple(tuple(c[s][r]) for s in ('above', 'below') for r in ('target', 'reference'))
                for c in all_cases}) == len(all_cases)
    for block in BLOCKS:
        assert {c['event_family'] for c in cases if c['block'] == block} == FAMILIES
    return cases


def render(cases, config):
    axes = [config[k] for k in ('object_pairs', 'evidence_types', 'length_bands',
                                 'context_entity_orders', 'target_entity_orders')]
    for case, *variant in product(cases, *axes):
        row = original.make_row(case, *variant)
        row.update(probe_version=VERSION, diagnostic_block=case['block'])
        yield row


def review(cases, config):
    lines = ['# Above and below on five steps', '',
             'Steps 1 through 5 go up. Each pair uses the same two answer choices.',
             'The ball is the target object. The cone is the reference.', '']
    for block, heading in zip(BLOCKS, ('Same final level for the ball', 'Both objects on the same side of the cutoff')):
        lines += [f'## {heading}', '']
        for case in cases:
            if case['block'] != block:
                continue
            r = original.make_row(case, config['object_pairs'][0], 'numbered_steps', 'compact',
                                  'target_first', 'target_first')
            lines += [f"### {case['event_family'].replace('_', ' ').capitalize()} · `{case['id']}`",
                      '', '| Scene | Correct answer |', '|---|---|']
            for i in (1, 2):
                lines.append(f"| {r[f'Context{i}']} | {r[f'Target{i}']} |")
            lines.append('')
    return '\n'.join(lines)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(out=OUT):
    config = json.loads(CONFIG.read_text())
    assert config['version'] == '1.3'
    cases = read_cases(config)
    out.mkdir(exist_ok=True, parents=True)
    (out / 'review.md').write_text(review(cases, config))
    manifest = dict(version=VERSION, cases_sha256=digest(CASES), components_sha256=digest(CONFIG),
                    blocks={})
    for block in BLOCKS:
        selected = [c for c in cases if c['block'] == block]
        rows = list(render(selected, config))
        assert len(rows) == len({r['probe_id'] for r in rows}) == len(selected) * 192
        file = out / f'{block}.jsonl'
        file.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        manifest['blocks'][block] = dict(physical_pairs=len(selected), rendered_pairs=len(rows),
                                         judgments=2 * len(rows), sha256=digest(file),
                                         cases_by_family=dict(Counter(c['event_family'] for c in selected)))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
