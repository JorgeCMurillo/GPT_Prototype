"""Run scene-aware audits for the active custom quantitative, temporal and spatial releases."""
import argparse
import hashlib
from pathlib import Path
import platform

import numpy as np
import sklearn
import spacy
from threadpoolctl import threadpool_limits

from data.physical_relations_pilot.benchmark_audit import (
    learned, lexical_diversity as lex, syntactic_diversity as syntax, topical_diversity as topics,
)
from data.physical_relations_pilot.benchmark_audit.__main__ import save_json, write_csv
from data.physical_relations_pilot.benchmark_audit.metrics import groups, metrics
from .rules import base, judge, matrices, split_groups
from .sources import load, SUITES
from .report import write_reports


def collect(rows, docs, domain, args, rng):
    category = rows[0]["category"]
    scenes = topics.inventory(rows, docs)
    labels = {r["scenario_group_id"]:r["topic"] for r in rows}
    for s in scenes:
        s["topic"] = labels[s["scene"]]
        s["mechanisms"] = sorted({r["family"] for r in rows if r["scenario_group_id"] == s["scene"]})
    indices = list(groups(rows))
    diversity, patterns = [], {}
    for level, label, ix in indices:
        if level not in ("category", "family", "skill"):
            continue
        subset = [rows[i] for i in ix]
        key = f"{category}/{level}/{label}"
        patterns[key] = dict(target_templates=lex.templates(subset))
        for field in ("Context","Target"):
            stats = lex.diversity(subset, docs, field, args.sample, args.repeats, args.seed)
            diversity.append(dict(category=category, level=level, group=label, **stats))
            patterns[key][field] = syntax.patterns(lex.scene_texts(subset, field), docs)

    raw = [matrices(row, docs, domain) for row in rows]
    components = split_groups(rows)
    summaries, models, panel = [], {}, {}
    for axis in base.AXES:
        preds = [{rule:judge(values, axis, row["key1"]) for rule,values in values4.items()}
                 for row,values4 in zip(rows,raw)]
        features = [name for name in preds[0] if name != "verb_in_sentence"]
        folds = [None] * len(rows)
        if len(set(components)) > 1:
            folds, models[axis] = learned.predict(rows, preds, args.seed, features=features,
                                                  split_groups=components)
        else:
            models[axis] = {"skipped":"All designs are connected through shared contexts."}
        for level,label,ix in indices:
            subset = [rows[i] for i in ix]
            for rule in preds[0]:
                stats = metrics(subset, [preds[i][rule] for i in ix], args.bootstraps, rng)
                summaries.append(dict(category=category, level=level, group=label, axis=axis, rule=rule, **stats))
        panel[axis] = preds
    records = []
    for i,r in enumerate(rows):
        item = dict(r, fold=folds[i], component=components[i])
        for axis,preds in panel.items():
            for name,values in preds[i].items():
                for j,value in enumerate(values,1):
                    item[f"{axis}.{name}.{j}"] = value
        records.append(item)
    return scenes, diversity, patterns, summaries, models, records


def flat(records):
    for row in records:
        yield {k:" | ".join(v) if isinstance(v,list) else v for k,v in row.items()}


def run(args, parsed=None):
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already exists at {out}")
    data, meta, sources = load(SUITES if args.suite == "all" else [args.suite])
    rows = [r for batch in data.values() for r in batch]
    print(f"Analyzing {len(rows)} paired rows in {len(data)} separate sets", flush=True)
    docs,version = parsed if parsed is not None else syntax.parse(rows, args.model)
    out.mkdir(parents=True)
    (out / "pairs").mkdir()
    scenes, scores, diversity, models, patterns = [], [], [], {}, {}
    for name,dataset in data.items():
        print(name, len(dataset), flush=True)
        domain = meta[name]["suite"].split("_")[0]
        local, draws, pos, stats, fitted, results = collect(
            dataset, docs, domain, args, np.random.default_rng(args.seed))
        meta[name]["components"] = len({r["component"] for r in results})
        meta[name]["folds"] = len({r["fold"] for r in results if r["fold"] is not None})
        scenes.extend(local)
        scores.extend(stats)
        diversity.extend(draws)
        models[name] = fitted
        patterns.update(pos)
        write_csv(out / "pairs" / (name+".csv"), results)
    folders = (Path(__file__).parent, Path(learned.__file__).parent)
    manifest = dict(inputs=sources, datasets=meta, seed=args.seed, bootstraps=args.bootstraps,
                    repeats=args.repeats, sample=args.sample, model=args.model, model_version=version,
                    python=platform.python_version(), numpy=np.__version__, spacy=spacy.__version__,
                    sklearn=sklearn.__version__,
                    code_hashes={f"{folder.name}/{f.name}":hashlib.sha256(f.read_bytes()).hexdigest()
                                 for folder in folders for f in sorted(folder.glob("*.py"))})
    save_json(out/"manifest.json", manifest)
    save_json(out/"models.json", models)
    save_json(out/"patterns.json", patterns)
    write_csv(out/"diversity.csv", diversity)
    write_csv(out/"heuristics.csv", scores)
    write_csv(out/"scenes.csv", flat(scenes))
    write_csv(out/"overlap.csv", flat(topics.overlap(scenes)))
    write_reports(out, meta, scores, diversity, scenes)
    print(out / "report.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["all", *SUITES], default="all")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--sample", type=int, default=25)
    p.add_argument("--repeats", type=int, default=500)
    p.add_argument("--bootstraps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="en_core_web_sm")
    args = p.parse_args()
    if min(args.sample, args.repeats, args.bootstraps) < 1 or args.seed < 0:
        p.error("Use positive sample counts and a nonnegative seed")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
