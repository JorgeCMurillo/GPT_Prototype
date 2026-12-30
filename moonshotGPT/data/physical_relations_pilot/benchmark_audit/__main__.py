"""Run from the repository root with python -m data.physical_relations_pilot.benchmark_audit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
import spacy
from threadpoolctl import threadpool_limits

from .. import report as benchmark
from . import learned, lexical_diversity, syntactic_diversity, topical_diversity
from .heuristic_solvability import AXES, decisions, scores
from .metrics import groups, metrics
from .report import write_report


def write_csv(path, records):
    it = iter(records)
    first = next(it)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load(category):
    rows, _, raw = benchmark.load_base_dataset(category)
    base = Path(__file__).resolve().parents[1] / category / "generated"
    manifest = json.loads((base / "manifest.json").read_text())
    sha = hashlib.sha256(raw).hexdigest()
    if sha != manifest["pairs_sha256"] or len(rows) != manifest["pairs"]:
        raise ValueError(f"Mismatched benchmark manifest for {category}")
    return rows, dict(sha256=sha, version=manifest["version"], pairs=len(rows),
                      scenes=len({r["scenario_group_id"] for r in rows}))


def run(args):
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already exists at {out}")
    categories = list(benchmark.DATASETS) if args.category == "all" else [args.category]
    data, inputs = {}, {}
    for category in categories:
        data[category], inputs[category] = load(category)
    rows = [row for dataset in data.values() for row in dataset]
    print(f"Parsing {len(rows)} pairs", flush=True)
    docs, model_version = syntactic_diversity.parse(rows, args.model)
    rng = np.random.default_rng(args.seed)
    summary, diversity, scenes, items, models, details = [], [], [], [], {}, {}
    for category, dataset in data.items():
        print(f"Auditing {category}", flush=True)
        scenes.extend(topical_diversity.inventory(dataset, docs))
        raw = [scores((r["Context1"], r["Context2"]), (r["Target1"], r["Target2"]), docs)
               for r in dataset]
        models[category] = {}
        for axis in AXES:
            preds = [{k: decisions(v, axis) for k, v in scores4.items()} for scores4 in raw]
            folds, models[category][axis] = learned.predict(dataset, preds, args.seed)
            for r, pred, fold in zip(dataset, preds, folds):
                meta = {k: r.get(k, "") for k in ("category", "family", "skill_id", "scenario_group_id",
                        "pair_id", "Context1", "Context2", "Target1", "Target2")}
                for name, (one, two) in pred.items():
                    items.append(dict(**meta, axis=axis, rule=name, held_out_fold=fold, d1=one, d2=two))
            for level, label, ix in groups(dataset):
                subset = [dataset[i] for i in ix]
                for rule in preds[0]:
                    stats = metrics(subset, [preds[i][rule] for i in ix], args.bootstraps, rng)
                    summary.append(dict(category=category, level=level, group=label, axis=axis, rule=rule, **stats))
        for level, label, ix in groups(dataset):
            if level in ("scene", "control"):
                continue
            subset = [dataset[i] for i in ix]
            key = "/".join((category, level, label))
            details[key] = dict(target_templates=lexical_diversity.templates(subset))
            for field in ("Context", "Target"):
                stats = lexical_diversity.diversity(subset, docs, field, args.sample, args.repeats, args.seed)
                diversity.append(dict(category=category, level=level, group=label, **stats))
                pools = lexical_diversity.scene_texts(subset, field)
                details[key][field] = syntactic_diversity.patterns(pools, docs)
    out.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parent
    manifest = dict(inputs=inputs, python=platform.python_version(), numpy=np.__version__,
                    sklearn=sklearn.__version__, spacy=spacy.__version__, model=args.model,
                    model_version=model_version, seed=args.seed, bootstraps=args.bootstraps,
                    repeats=args.repeats, sample=args.sample,
                    code_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(package.iterdir()) if p.suffix in (".py", ".txt")})
    save_json(out / "manifest.json", manifest)
    save_json(out / "models.json", models)
    save_json(out / "patterns.json", details)
    save_json(out / "scenes.json", scenes)
    write_csv(out / "heuristics.csv", summary)
    write_csv(out / "pairs.csv", items)
    write_csv(out / "diversity.csv", diversity)
    neighbors = list(topical_diversity.overlap(scenes))
    def flat(records):
        for row in records:
            yield {key: " | ".join(v) if isinstance(v, list) else v for key, v in row.items()}
    write_csv(out / "overlap.csv", flat(neighbors))
    write_csv(out / "scenes.csv", flat(scenes))
    write_report(out, manifest, summary, diversity, scenes, neighbors, items)
    print(out / "report.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--category", default="all", choices=["all", *benchmark.DATASETS])
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="en_core_web_sm")
    p.add_argument("--sample", type=int, default=25)
    p.add_argument("--repeats", type=int, default=500)
    p.add_argument("--bootstraps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.sample, args.repeats, args.bootstraps) < 1 or args.seed < 0:
        p.error("Use positive sample counts and a nonnegative seed")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
