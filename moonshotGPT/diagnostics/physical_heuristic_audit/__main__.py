"""Run the text-only audit for Physical Relations and current Physical Interactions drafts."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import platform

import numpy as np
import sklearn
import spacy
from threadpoolctl import threadpool_limits

from diagnostics.custom_benchmark_audit.rules import judge, split_groups
from data.physical_relations_pilot.benchmark_audit import learned, syntactic_diversity
from data.physical_relations_pilot.benchmark_audit.__main__ import write_csv, save_json
from data.physical_relations_pilot.benchmark_audit.metrics import metrics
from data.physical_interactions_pilot.controls import diagnostics, GRID_FIELDS
from . import linguistic, learned_cues
from .rules import base, matrices
from .sources import load_all, TEXT, DATA


def components(rows):
    # Join matched scenes even where the alignment manipulation changes both contexts.
    by_id = {r["pair_id"]: r for r in rows}
    augmented = rows.copy()
    for r in rows:
        links = r.get("matched_pair_ids", []) or []
        if r.get("matched"):
            links = r["matched"].split(",")
        elif r.get("matched_pair_id"):
            links = [*links, r["matched_pair_id"]]
        for pid in links:
            if pid in by_id:
                augmented.append(dict(scenario_group_id=r["scenario_group_id"],
                                      Context1=r["Context1"], Context2=by_id[pid]["Context1"]))
    return split_groups(augmented)[:len(rows)]


def slices(rows):
    yield "all", "all", list(range(len(rows)))
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        for key in ("family", "skill_id", "subscenario_id", "scenario_group_id", "control",
                    "tier", "inference_direction", "cue_alignment", "mention_order_match",
                    "mention_order_cell", "contrast_design_id", "cue_design", "target_clause_order"):
            if r.get(key):
                groups[key,r[key]].append(i)
        if "control" in r and "tier" in r:
            block = "control" if r["control"] else "core"
            groups["block",block].append(i)
            if "variable_swap" in r["contrast_design_id"]:
                groups["variable_swap",block].append(i)
                groups["variable_swap","all"].append(i)
    for (level,label),ix in groups.items():
        yield level,label,ix


def summarize(rows, pred):
    result = metrics(rows, pred, 0, None)
    weights = [r["weight"] for r in rows]
    denom = 2*sum(weights)
    for key,values in (("weighted_correct", (1,)), ("weighted_coverage", (-1,1))):
        result[key] = sum(w * sum(d in values for d in p) for w,p in zip(weights,pred))/denom
    result["weighted_half"] = result["weighted_correct"] + .5*(1-result["weighted_coverage"])
    result.pop("low")
    result.pop("high")
    return result


def match_stats(rows, predictions):
    lookup = {r["pair_id"]: p for r,p in zip(rows,predictions)}
    for control in sorted({r["control"] for r in rows if r.get("control")}):
        linked = [(lookup[r["parent"]],p) for r,p in zip(rows,predictions) if r.get("control")==control]
        for rule in predictions[0]:
            links = [(a[rule],b[rule]) for a,b in linked]
            yield dict(control=control,rule=rule,links=len(links),
                       parent_both=sum(a==(1,1) for a,b in links),
                       control_both=sum(b==(1,1) for a,b in links),
                       all_decided=sum(all(x in (-1,1) for x in a+b) for a,b in links),
                       all_correct=sum(a==b==(1,1) for a,b in links))


def predict(rows, raw, axis, groups, seed):
    preds = [{k:judge(v,axis,r["correct_target_for_context1"]) for k,v in scores.items()}
             for r,scores in zip(rows,raw)]
    generic = [k for k in base.RULES if k != "smaller_number"]
    full = [k for k in preds[0] if k not in ("verb_in_sentence", "temperature_order")]
    folds, models = [None]*len(rows), {}
    if len(set(groups)) >= 2:
        for label, features in (("generic",generic), ("full",full)):
            ids, models[label] = learned.predict(rows,preds,seed,features=features,split_groups=groups)
            if label == "full" and folds != ids:
                raise ValueError("Different ablation folds")
            folds = ids
            for p in preds:
                for model in ("logistic","tree"):
                    p[label+"_"+model] = p.pop(model)
    return preds,folds,models


def run(out, seed=42):
    if out.exists():
        raise FileExistsError(out)
    datasets, inputs = load_all()
    all_rows = [r for rows in datasets.values() for r in rows]
    print(f"Parsing {len(all_rows)} pairs",flush=True)
    model = "en_core_web_sm"
    docs, version = syntactic_diversity.parse(all_rows,model)
    out.mkdir(parents=True)
    (out/"pairs").mkdir()
    drafts = {name: rows for name, rows in datasets.items() if inputs[name].get("status") == "draft"}
    linguistic.write_report(out/"linguistic", drafts, inputs, docs, model, version, seed=seed)
    stats, matched, models = [], [], {}
    controls = {}
    for name,rows in datasets.items():
        print(name,len(rows),flush=True)
        interaction = inputs[name].get("status") == "draft"
        if not interaction:
            for row in rows:
                if row.get("target_clause_order") == "reversed":
                    row.update(control="target_clause_order", parent=row["source_pair_id"])
        raw = [matrices((r["Context1"],r["Context2"]),(r["Target1"],r["Target2"]),docs,interaction)
               for r in rows]
        groups = components(rows)
        inputs[name]["split_groups"] = len(set(groups))
        models[name] = {}
        fields = (*GRID_FIELDS,"pair_id","family","skill_id","subscenario_id","scenario_group_id","contrast_design_id",
                  "control","parent","matched","cue_alignment","target_clause_order","weight","correct_target_for_context1",
                  "correct_target_for_context2",*TEXT)
        records = [dict({k:r.get(k,"") for k in fields},component=g) for r,g in zip(rows,groups)]
        cue_scores = None
        for axis in base.AXES:
            preds, folds, models[name][axis] = predict(rows,raw,axis,groups,seed)
            if interaction:
                if cue_scores is None:
                    cue_scores, models[name]["learned_cues"] = learned_cues.predict(rows,groups,folds)
                    cue_folds = folds
                if cue_folds != folds:
                    raise ValueError("Cue folds differ between scoring axes")
                for row,p,values in zip(rows,preds,cue_scores):
                    p["learned_cues"] = judge(values,axis,row["correct_target_for_context1"])
                controls.setdefault(name,{})[axis] = {
                    rule: diagnostics(rows, {r["pair_id"]:p[rule] for r,p in zip(rows,preds)})
                    for rule in ("full_logistic","generic_logistic","learned_cues")
                }
            for item,p,fold in zip(records,preds,folds):
                item["fold"] = fold
                for rule,values in p.items():
                    for j,v in enumerate(values,1):
                        item[f"{axis}.{rule}.{j}"] = v
            for level,label,ix in slices(rows):
                subset = [rows[i] for i in ix]
                for rule in preds[0]:
                    result = summarize(subset,[preds[i][rule] for i in ix])
                    stats.append(dict(dataset=name,axis=axis,level=level,group=label,rule=rule,**result))
            matched.extend(dict(dataset=name,axis=axis,**v) for v in match_stats(rows,preds))
        write_csv(out/"pairs"/(name+".csv"),records)
    write_csv(out/"heuristics.csv",stats)
    write_csv(out/"matched.csv",matched)
    save_json(out/"models.json",models)
    save_json(out/"control_checks.json",controls)
    code = [*Path(__file__).parent.glob("*.py"), *Path(learned.__file__).parent.glob("*.py"),
            Path(__file__).resolve().parents[1]/"custom_benchmark_audit/rules.py", DATA/"physical_interactions_pilot/controls.py", DATA/"physical_relations_pilot/report.py"]
    save_json(out/"manifest.json",dict(inputs=inputs,seed=seed,python=platform.python_version(),
              sklearn=sklearn.__version__,numpy=np.__version__,spacy=spacy.__version__,model=model,
              model_version=version, code={str(p.relative_to(DATA.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in sorted(code)}))
    from .report import write_report
    write_report(out,inputs,stats,matched,controls)
    print(out/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output_dir,args.seed)
