"""Refit identical grouped folds using only generic text rules from the pair ledgers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data.physical_relations_pilot.benchmark_audit import learned
from data.physical_relations_pilot.benchmark_audit.__main__ import save_json, write_csv
from data.physical_relations_pilot.benchmark_audit.metrics import groups, metrics
from data.physical_relations_pilot.benchmark_audit.report import pct
from .rules import base, split_groups

GENERIC = tuple(k for k in base.RULES if k != "smaller_number")


def read_prediction(r,axis,name):
    return tuple(int(x) if x else None for x in (r[f"{axis}.{name}.1"],r[f"{axis}.{name}.2"]))


def compare(rows, axis, seed):
    prefs = [{k: read_prediction(r,axis,k) for k in GENERIC} for r in rows]
    folds, models = learned.predict(rows,prefs,seed,features=GENERIC,split_groups=split_groups(rows))
    if folds != [int(r["fold"]) for r in rows]:
        raise ValueError("Ablation folds differ from the original audit")
    return prefs,models


def run(root):
    manifest = json.loads((root/"manifest.json").read_text())
    out = root / "ablation"
    out.mkdir()
    summaries, models, inputs = [], {}, {}
    rng = np.random.default_rng(manifest["seed"])
    lines = ["# Contribution of domain-specific rules", "",
             "The same classifiers and held-out folds are fitted twice. Generic uses only shared text features. "
             "Full adds the domain cues, including initial counts, raw numbers and relation words. "
             "Scores below give ties and unavailable answers half credit and weight each judgment equally. "
             "A score of 50% can mean all ties. See [coverage and both axes](metrics.csv).",
             "", "| Completion choice | Generic logistic | Full logistic | Generic tree | Full tree |",
             "|---|---:|---:|---:|---:|"]
    for name,meta in manifest["datasets"].items():
        if not meta["folds"]:
            lines.append(f"| {name} | — | — | — | — |")
            continue
        path = root/"pairs"/(name+".csv")
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        models[name] = {}
        compact = [dict(pair_id=r["pair_id"], fold=r["fold"]) for r in rows]
        for axis in base.AXES:
            prefs,models[name][axis] = compare(rows,axis,manifest["seed"])
            overview = []
            for model in ("logistic","tree"):
                for i,pref in enumerate(prefs):
                    for j,value in enumerate(pref[model],1):
                        compact[i][f"{axis}.{model}.{j}"] = value
                for feature_set,pred in (("generic",[p[model] for p in prefs]),
                                         ("full",[read_prediction(r,axis,model) for r in rows])):
                    for level,group,ix in groups(rows):
                        if level == "scene":
                            continue
                        stats = metrics([rows[i] for i in ix],[pred[i] for i in ix],manifest["bootstraps"],rng)
                        summaries.append(dict(category=name,level=level,group=group,axis=axis,
                                              model=model,features=feature_set,**stats))
                        if level == "category":
                            overview.append(pct(stats["half_credit"]))
            if axis == "completion_choice":
                lines.append(f"| {name} | " + " | ".join(overview) + " |")
        write_csv(out/(name+".csv"),compact)
    lines += ["","The dash marks a set with no valid context-disjoint split. "
              "Generic includes the pre-existing comparative and adjective lexicons. "
              "It tests both vocabulary and syntax. A difference between columns can "
              "reflect legitimate task information. These estimates are descriptive.", "",
              "[Full audit](../report.md) · [Generic models](models.json) · [Inputs](manifest.json)", ""]
    save_json(out/"models.json",models)
    save_json(out/"manifest.json",dict(features=GENERIC,seed=manifest["seed"],inputs=inputs,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              learned_sha256=hashlib.sha256(Path(learned.__file__).read_bytes()).hexdigest()))
    write_csv(out/"metrics.csv",summaries)
    (out/"report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir",type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().audit_dir)
