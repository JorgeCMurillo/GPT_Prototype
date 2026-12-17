"""Measure wording and sentence structure across Physical Interactions scenes."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from data.physical_relations_pilot.benchmark_audit import (
    lexical_diversity as lex, syntactic_diversity as syntax,
)
from . import sources
from .report import pct


def core_rows(rows, skill=None):
    return [r for r in rows if not r.get("control") and (skill is None or r["skill_id"] == skill)]


def repeated_forms(rows, docs, side):
    """Count once per scene, retaining one witness per scene for each pattern."""
    forms = defaultdict(dict)
    for row in rows:
        for i in ("1", "2"):
            text = row[side + i]
            tokens = [t for t in docs[text] if not t.is_punct and not t.is_space]
            words = tuple(t.lower_ for t in tokens)
            witness = (row["pair_id"], text)
            scene = row["scenario_group_id"]
            pos = tuple(t.pos_ for t in tokens)
            if pos:
                forms["POS", pos].setdefault(scene, witness)
            for length in range(4, 9):
                for phrase in lex.ngrams(words, length):
                    forms["phrase", phrase].setdefault(scene, witness)

    # Prefer the longest phrase when its subphrases occur in exactly the same scenes.
    covered = defaultdict(set)
    for (kind, key), hits in sorted(forms.items(), key=lambda x: (-len(x[1]), -len(x[0][1]), x[0])):
        if len(hits) < 2:
            break
        if kind == "phrase":
            shorter = covered[frozenset(hits)]
            if key in shorter:
                continue
            for length in range(4, len(key)):
                shorter.update(lex.ngrams(key, length))
        yield dict(kind=kind, form=" ".join(key), scenes=len(hits),
                   ids=" ".join(pid for pid, _ in hits.values()),
                   examples=" | ".join(f"{pid} {text}" for pid, text in list(hits.values())[:3]))


def analyze(drafts, docs, *, skill=None, sample=25, repeats=500, seed=42):
    scores, patterns = [], []
    for family, rows in drafts.items():
        core = core_rows(rows, skill)
        if not core:
            continue
        groups = defaultdict(list)
        for row in core:
            groups[row["skill_id"]].append(row)
        if skill is None:
            groups[""] = core
        for name, group in sorted(groups.items()):
            for side in ("Context", "Target"):
                meta = dict(family=family, skill_id=name, field=side)
                result = lex.diversity(group, docs, side, sample, repeats, seed)
                scores.append(dict(meta, core_pairs=len(group), **result))
                patterns.extend(dict(meta, **x) for x in repeated_forms(group, docs, side))
    if not scores:
        raise ValueError(f"No core items for skill {skill!r} in the selected drafts")
    return scores, patterns


def markdown(scores, patterns, repeats):
    lines = ["# Physical Interactions linguistic diversity", "",
             "[Scores](diversity.csv) · [Repeated wording and IDs](repetitions.csv) · [Inputs](manifest.json)", "",
             f"Each ratio averages {repeats} draws of one distinct text per sampled scene. "
             "Controls are excluded. Compare groups with similar draw sizes and lengths. "
             "A single scene cannot establish diversity across scenes.", "",
             "POS means part of speech. Full POS counts distinct whole tag sequences. "
             "Use the examples to decide whether repetition helps control the comparison.", ""]
    for title, by_skill in (("Families", False), ("Skills", True)):
        subset = [r for r in scores if bool(r["skill_id"]) == by_skill]
        if not subset:
            continue
        lines += ["## " + title, "",
                  "| Group | Side | Scenes drawn / available | Mean words | Distinct words | Distinct bigrams | POS trigrams | Full POS |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in subset:
            label = row["skill_id"] or row["family"]
            ratios = " | ".join(pct(row[k]) for k in ("distinct_1", "distinct_2", "pos_3", "pos_full"))
            lines.append(f"| {label} | {row['field']} | {row['sampled_scenes']} / {row['scenes']} | "
                         f"{row['mean_tokens']:.1f} | {ratios} |")
        lines.append("")
    lines += ["## Examples to review", "",
              "Both alternatives are scanned. Each pattern counts once per scene. "
              "The CSV includes all groups and example IDs. Phrase lengths range from four to eight words.", ""]
    show_families = any(not s["skill_id"] for s in scores)
    shown = set()
    for r in patterns:
        if r["skill_id"] and show_families:
            continue
        key = (r["family"], r["skill_id"], r["field"], r["kind"])
        if key in shown:
            continue
        shown.add(key)
        label = r["skill_id"] or r["family"]
        lines += [f"**{label} · {r['field']} · {r['kind']}**  `{r['form']}` occurs in {r['scenes']} scenes.", ""]
        lines += ["- " + x for x in r["examples"].split(" | ")] + [""]
    if not shown:
        lines.append("No repeated phrases or full POS patterns across scenes in this selection.")
    return "\n".join(lines) + "\n"


def write_report(out, drafts, inputs, docs, model, version, *, skill=None, sample=25, repeats=500, seed=42):
    scores, patterns = analyze(drafts, docs, skill=skill, sample=sample, repeats=repeats, seed=seed)
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows, fields in (
        ("diversity.csv", scores, list(scores[0])),
        ("repetitions.csv", patterns, ("family", "skill_id", "field", "kind", "form", "scenes", "ids", "examples")),
    ):
        with (out / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    files = (Path(__file__), Path(sources.__file__), Path(lex.__file__), Path(syntax.__file__))
    manifest = dict(inputs={name: inputs[name] for name in drafts}, skill=skill, model=model,
                    model_version=version, sample=sample, repeats=repeats, seed=seed,
                    code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out/"report.md").write_text(markdown(scores, patterns, repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--family", help="Interaction family directory name")
    parser.add_argument("--skill", help="Exact skill ID within the selected family")
    parser.add_argument("--sample", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a fresh output directory")
    if min(args.sample, args.repeats) < 1:
        parser.error("Sample size and repeats must be positive")
    if args.skill and not args.family:
        parser.error("--skill requires --family")
    try:
        drafts, inputs = sources.load_drafts(args.family)
    except ValueError as exc:
        parser.error(str(exc))
    selected = [r for rows in drafts.values() for r in core_rows(rows, args.skill)]
    if not selected:
        parser.error("No core items for this selection. Available skills: " +
                     ", ".join(sorted({r["skill_id"] for rows in drafts.values() for r in core_rows(rows)})))
    model = "en_core_web_sm"
    docs, version = syntax.parse(selected, model)
    write_report(args.output_dir, drafts, inputs, docs, model, version, skill=args.skill,
                 sample=args.sample, repeats=args.repeats, seed=args.seed)
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
