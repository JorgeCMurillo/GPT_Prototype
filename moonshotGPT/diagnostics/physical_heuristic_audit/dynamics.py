"""Reproduce the Physical Dynamics v0.3 and v0.4 shortcut checks and comparison."""
import argparse
import csv
import json
import re
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
from threadpoolctl import threadpool_limits
import sklearn, spacy
from data.physical_dynamics_pilot import report, controls
from diagnostics.physical_heuristic_audit.__main__ import (
    base, learned, learned_cues, syntactic_diversity, components, summarize,
    judge, match_stats, write_csv, save_json)


def audit(out, release):
    """Score one frozen release. Keep all variants of a scene in the same fold."""
    pairs = release / "pairs.jsonl"
    rows, weights, blob = report.load_dataset(pairs_path=pairs)
    expected = json.loads((release / "manifest.json").read_text())
    if sha256(blob).hexdigest() != expected["pairs_sha256"] or len(rows) != expected["pairs"]:
        raise ValueError(f"Release does not match its manifest: {pairs}")
    if expected["version"] != "physical_" + out.name:
        raise ValueError(f"Expected physical_{out.name}, got {expected['version']}")
    out.mkdir(parents=True)
    seed = 42
    generic = tuple(k for k in base.RULES if k != 'smaller_number')
    for r in rows:
        r.update(weight=weights[r['pair_id']], parent=r.get('parent_pair_id',''))
    manifest = dict(version=rows[0]['version'],sha256=sha256(blob).hexdigest(),pairs=len(rows),
                    seed=seed,spacy=spacy.__version__,sklearn=sklearn.__version__,features=generic,
                    groups={})
    predictions = {axis:{} for axis in base.AXES}
    models = {}
    records = {}
    with threadpool_limits(limits=1):
        docs, manifest['en_core_web_sm'] = syntactic_diversity.parse(rows,'en_core_web_sm')
        for family in report.FAMILIES:
            subset = [r for r in rows if r['family']==family]
            print(family,len(subset),flush=True)
            groups = components(subset)
            manifest['groups'][family]=len(set(groups))
            matrices = [base.scores((r['Context1'],r['Context2']),(r['Target1'],r['Target2']),docs) for r in subset]
            models[family]={}
            for axis in base.AXES:
                pred = [{k:judge(m[k],axis,r['correct_target_for_context1']) for k in generic}
                        for r,m in zip(subset,matrices)]
                folds, models[family][axis] = learned.predict(subset,pred,seed,features=generic,split_groups=groups)
                if 'learned_cues' not in models[family]:
                    cue_scores,models[family]['learned_cues']=learned_cues.predict(subset,groups,folds)
                    cue_folds = folds
                assert folds==cue_folds
                for r,p,m,f,g in zip(subset,pred,cue_scores,folds,groups):
                    pid=r['pair_id']
                    p['learned_cues']=judge(m,axis,r['correct_target_for_context1'])
                    predictions[axis][pid]=p
                    rec=records.setdefault(pid,dict(pair_id=pid,family=family,skill=r['skill_id'],subscenario=r['subscenario_id'],
                        scene=r['scenario_group_id'],control=r.get('control',''),weight=r['weight'],fold=f,group=g,
                        **{key:r[key] for key in ['Context1','Context2','Target1','Target2']}))
                    for k,vals in p.items():
                        for j,v in enumerate(vals,1):
                            rec[f'{axis}.{k}.{j}']=v
    write_csv(out/'decisions.csv', list(records.values()))
    save_json(out/'manifest.json',manifest)
    save_json(out/'models.json',models)
    slices=defaultdict(list)
    for r in rows:
        slices['all','all'].append(r)
        for field in ('family','skill_id','subscenario_id','inference_direction','control','cue_alignment'):
            if r.get(field):
                slices[field,r[field]].append(r)
        slices['block','control' if r.get('control') else 'core'].append(r)
        if r.get('grid'):
            slices['block','grids'].append(r)
    stats=[]
    matched=[]
    grids={}
    for axis,preds in predictions.items():
        assert len(preds)==len(rows)
        matched.extend(dict(axis=axis,**v) for v in match_stats(rows,[preds[r['pair_id']] for r in rows]))
        grids[axis]={}
        for key in next(iter(preds.values())):
            pred={pid:p[key] for pid,p in preds.items()}
            grids[axis][key]=controls.grid_results(rows,pred)
            for (level,name),sub in slices.items():
                stats.append(dict(axis=axis,rule=key,level=level,group=name,
                                  **summarize(sub,[pred[r['pair_id']] for r in sub])))
    write_csv(out/'heuristics.csv',stats)
    write_csv(out/'matched.csv',matched)
    save_json(out/'grids.json',grids)


def write_report(root):
    """Check the original findings before appending release-specific notes."""
    previous_release = root.name == "dynamics_v0_3"
    meta=json.loads((root/'manifest.json').read_text())
    grids=json.loads((root/'grids.json').read_text())
    rows=list(csv.DictReader((root/'decisions.csv').open()))
    stats=list(csv.DictReader((root/'heuristics.csv').open()))
    axes=['completion_choice','context_sensitivity']
    results={(r['axis'],r['group'],r['rule']):r for r in stats if r['level'] in ('all','family','subscenario_id')}
    for axis in axes:
        assert all(g["correct"]==4 and g["wrong"]==4 for g in grids[axis]["first_mention"].values())
        if previous_release:
            assert grids[axis]["bigram_overlap"]["FD17"]["all_passed"]
            for cell in grids[axis]['bigram_overlap']['FD17']['cells']:
                row=next(r for r in rows if r["pair_id"]==cell["pair_id"])
                for edit in (False,True):
                    texts=[row[k] for k in ('Context1','Context2','Target1','Target2')]
                    if edit:
                        texts=[re.sub(r'(pink|tan) has',r'\1 block has',v.replace("Two blocks drop off a tower.", "Two blocks fall together.")) for v in texts]
                        assert max(len(v.split()) for v in texts)<=20
                    mat=base.scores(texts[:2],texts[2:],{v:[] for v in texts})['bigram_overlap']
                    assert base.decisions(mat,axis)==((0,0) if edit else (1,1))
        else:
            for grid in ("FD17","FD20"):
                assert grids[axis]["bigram_overlap"][grid]["undecided"] == 8
                assert grids[axis]["logistic"][grid]["correct"] == 4
                assert all(not rule[grid]["all_passed"] for rule in grids[axis].values())
    for fam in meta["groups"]:
        folds={}
        for r in rows:
            if r["family"]==fam:
                for field in ('Context1','Context2','scene','group'):
                    assert folds.setdefault(r[field],r['fold'])==r['fold']
    def pct(x):
        return f"{100*float(x):.1f}%"
    if previous_release:
        lines=['# Physical Dynamics shortcut audit · v0.3','',
               'The 1,096 pairs cover six families and 661 scene groups. This audit checks what text cues can solve. No language model was evaluated and the benchmark files are unchanged.','',
               '## Findings','',
               '- The first-mention rule answers four of eight decisions correctly in every one of the 22 grids. This balance holds on both scoring axes.',
               '- **FD17** has a wording shortcut. The bare block is called “tan block” or “pink block” while the canopy block loses the noun after its color. The shared color and noun identify the answer in all eight decisions, even when mention order and weight change. Shortening the shared opening to “Two blocks fall together.” and adding “block” after the canopy color in memory makes all eight bigram comparisons tie on both axes. This checks only that shortcut.',
               '- **FD20** also merits review. Logistic regression on generic cues solves all eight grid decisions on both axes. The depth-three tree does so on completion choice. Check the subject and clause patterns when order reverses.',
               '- Learned associations perform best in elasticity and restoring motion. An association can encode some of the intended knowledge. Inspect the items before attributing a model score to a shortcut.',
               '- The 13 rolling and sliding pairs form just four scene groups. Limited coverage makes these estimates exploratory.','']
    else:
        lines=['# Physical Dynamics shortcut audit · v0.4','',
               'The 1,096 pairs cover six families and 661 scene groups. This audit checks what text cues can solve. This audit uses the compiled v0.4 release. No language model was evaluated.','',
               '## Findings','',
               '- The first-mention rule answers four of eight decisions correctly in every one of the 22 grids. This balance holds on both scoring axes.',
               '- **FD17** now names both colored blocks and gives each the same verb. Naming both blocks alone neutralized bigram overlap in a trial, but the logistic model still got eight of eight. With both changes it gets four.',
               '- **FD20** already tied on bigram overlap. In v0.3 the nearer verb rule picked the wrong answer eight times in eight, so inverting it solved the whole grid. Using parallel wording for the two boards breaks that pattern.',
               '- These results describe the revised benchmark on the same probes that motivated the edits. They cannot establish that every shortcut is gone. No checkpoint inference was run.', '',
               '## Before and after', '',
               'Counts are correct / wrong / tied out of eight per grid. The old results come from [v0.3](../dynamics_v0_3/report.md).', '',
               '| Grid | Method | Rule | v0.3 | v0.4 |','|---|---|---|---|---|']
        previous=json.loads((root.parent/'dynamics_v0_3/grids.json').read_text())
        for grid in ("FD17","FD20"):
            for axis in axes:
                for rule in ("bigram_overlap","nearest_verb","final_clause","logistic","tree"):
                    values=[" / ".join(str(d[axis][rule][grid][k]) for k in ("correct","wrong","undecided")) for d in (previous,grids)]
                    lines.append("| "+" | ".join([grid,axis,rule,*values])+" |")
        lines.append("")
    lines+=['## Methods','',
           'Scores follow the release weights. Each cell gives accuracy / coverage. Ties and abstentions earn half credit and count outside coverage. Coverage is the fraction of weighted decisions with a preference. Completion choice selects a target for each context. Context sensitivity selects a context for each target. The neutral score is 50%.','',
           'Fits use five grouped folds within each family, seed 42. Linked scenes, shared contexts and variants stay in one fold. The generic logistic regression and depth-three tree use the 12 fixed rules listed below and mirrored option orders. Learned cues use words and adjacent word pairs with net votes from at least two training groups. No Dynamics-specific dictionary was used.','',
           '## All pairs','',
           '| Rule | Completion choice | Context sensitivity | Strict grids passed (choice / sensitivity) |','|---|---:|---:|---:|']
    def cell(axis,name,rule):
        r=results[axis,name,rule]
        return pct(r['weighted_half'])+' / '+pct(r['weighted_coverage'])
    for rule in meta['features']+['logistic','tree','learned_cues']:
        strict=[str(sum(g["all_passed"] for g in grids[a][rule].values())) for a in axes]
        lines.append('| '+' | '.join([rule]+[cell(a,'all',rule) for a in axes]+[' / '.join(strict)])+' |')
    lines+=['','A strict pass requires all eight decisions to be correct in the same grid. Each axis has 22 grids.','','## Learned word associations','','| Family or subset | Completion choice | Context sensitivity |','|---|---:|---:|']
    for name in [*meta['groups'],'rolling_vs_sliding']:
        lines.append('| '+' | '.join([name]+[cell(a,name,'learned_cues') for a in axes])+' |')
    lines+=['','## Files','','[All slices](heuristics.csv) · [Decisions](decisions.csv) · [Controls](matched.csv) · [Grids](grids.json) · [Model fits](models.json) · [Release hash and versions](manifest.json)','',
            'Run `python -m diagnostics.physical_heuristic_audit.dynamics --output-dir NEW_DIRECTORY` from moonshotGPT.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    source = report.release_dir()
    for version, release in (("v0_3", source.parent / "archive/v0_3"), ("v0_4", source)):
        target = output / f"dynamics_{version}"
        audit(target, release)
        write_report(target)


if __name__ == "__main__":
    main()
