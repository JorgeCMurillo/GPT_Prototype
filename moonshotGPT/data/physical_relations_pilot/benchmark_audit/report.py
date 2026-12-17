"""Produce the audit overview and review tables."""
from collections import Counter
from .topical_diversity import common_terms


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def write_report(out, manifest, summary, diversity, scenes, neighbors, items):
    sources = manifest["inputs"]
    lines = ["# Physical relations benchmark audit", "",
             f"{sum(v['pairs'] for v in sources.values())} minimal pairs across {len(scenes)} scenes. "
             "These are text-only shortcut tests. No language model was evaluated.", "",
             "## Surface diversity", "",
             f"Means over {manifest['repeats']} draws of one unique text per sampled scene. "
             "Each ratio divides distinct sequences by all sequences in that draw. "
             "Longer texts offer more chances to repeat words. Compare columns at similar lengths.", "",
             "| Category | Text | Scenes per draw | Words | Unigrams | Bigrams | POS trigrams | Full POS patterns |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for d in diversity:
        if d["level"] == "category":
            parts = " | ".join(pct(d[k]) for k in ("distinct_1","distinct_2","pos_3","pos_full"))
            lines.append(f"| {d['category']} | {d['field']} | {d['sampled_scenes']} | {d['mean_tokens']:.1f} | {parts} |")
    lines += ["", "## Topics across scenes", "",
              "Topic tags are provisional. Each scene contributes once. Nouns and verbs come from the contexts. "
              "Shared words identify scenes worth reviewing together, including different questions about similar objects.", "",
              "| Category | Frequent nouns by scene count | Frequent verbs by scene count |", "|---|---|---|"]
    for cat in sources:
        group = [s for s in scenes if s["category"] == cat]
        cols = [", ".join(f"{k} ({n})" for k, n in common_terms(group, f)[:5]) for f in ("nouns", "verbs")]
        lines.append(f"| {cat} | {cols[0]} | {cols[1]} |")
    lines += ["", "| Provisional topic | " + " | ".join(sources) + " |", "|---|" + "---:|"*len(sources)]
    topics = Counter(s["topic"] for s in scenes)
    for topic, _ in topics.most_common():
        counts = [sum(s["topic"] == topic and s["category"] == c for s in scenes) for c in sources]
        lines.append(f"| {topic} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "### Shared objects across physical families", "",
              "Examples ranked by noun Jaccard similarity with at least two nouns in common.", "",
              "| Scene A | Scene B | Shared nouns | Jaccard |","|---|---|---|---:|"]
    related = [r for r in neighbors if not r["same_family"] and len(r["shared_nouns"]) >= 2]
    for r in sorted(related, key=lambda r: -r["nouns_jaccard"])[:8]:
        lines.append(f"| {r['scene_a']} | {r['scene_b']} | {', '.join(r['shared_nouns'])} | {pct(r['nouns_jaccard'])} |")
    lines += ["", "## Shortcut tests", "",
              "Each pair supplies two decisions per axis. Completion choice holds a context fixed. "
              "Context sensitivity holds a target fixed. Coverage counts decisive comparisons. "
              "Accuracy excludes ties and unavailable decisions. Both counts pairs with two correct decisions "
              "out of those with two decisive comparisons. The last column gives every tie or abstention half credit.", "",
              "Scene accuracy averages decisive accuracy equally across covered scenes. Intervals resample those "
              "scenes with replacement at the 2.5th and 97.5th percentiles. Sparse slices and repeated comparisons "
              "warrant caution. The learned rows use five held-out scene folds per category. Intervals condition "
              "on the fitted predictions.", ""]
    for cat, source in sources.items():
        review(out, cat, summary, items)
        lines += [f"### {cat}", "", f"{source['version']} · {source['pairs']} pairs · {source['scenes']} scenes · "
                  f"[Inspect pair IDs by rule](review_{cat}.md)", ""]
        for axis in ("completion_choice","context_sensitivity"):
            lines += ["#### " + axis.replace("_", " ").title(), "",
                      "| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for s in summary:
                if s["level"] != "category" or s["category"] != cat or s["axis"] != axis:
                    continue
                ci = "" if s["low"] is None else f" ({pct(s['low'])}–{pct(s['high'])})"
                lines.append(f"| {s['rule']} | {s['correct']+s['wrong']} | {pct(s['coverage'])} | "
                             f"{pct(s['accuracy'])} | {pct(s['inverse_accuracy'])} | "
                             f"{s['both_correct']}/{s['fully_decided_pairs']} | {s['decided_scenes']} | "
                             f"{pct(s['scene_accuracy'])}{ci} | {pct(s['half_credit'])} |")
            lines.append("")
    controls = [s for s in summary if s["level"] == "control" and s["axis"] == "completion_choice"
                and ((s["rule"] == "smaller_number" and s["group"].startswith("varying_dimension_owner="))
                     or (s["rule"] == "entity_order" and s["group"].startswith("successful_entity_position=")))]
    if controls:
        lines += ["## Matched fit controls", "",
                  "Completion choice on the predeclared matched subsets. Rotations are excluded from the dimension test.", "",
                  "| Rule | Condition | Decisions | Accuracy |", "|---|---|---:|---:|"]
        for s in controls:
            lines.append(f"| {s['rule']} | {s['group']} | {s['correct']+s['wrong']} | {pct(s['accuracy'])} |")
        lines.append("")
    lines += ["## Review files", "",
              "- [Results by category, family, skill and scene](heuristics.csv) and [pair decisions with original text](pairs.csv). "
              "In d1 and d2, 1 means correct, −1 wrong, 0 tied and blank unavailable.",
              "- [Diversity](diversity.csv) and [POS patterns and template entropy](patterns.json).",
              "- [Scene inventory](scenes.csv) and [all cross-scene overlaps](overlap.csv).",
              "- [Fold assignments, coefficients and trees](models.json) and [run settings and hashes](manifest.json).", ""]
    (out / "report.md").write_text("\n".join(lines))


def review(out, category, summary, items):
    """Render compact pair lists so recurring successes and failures are easy to inspect."""
    lines = [f"# Shortcut review for {category}", "",
             "These tables include only pairs with at least one decisive judgment. "
             "A mixed result means one direction was correct and one was wrong. "
             "Partial results have one tie or unavailable judgment.", ""]
    for axis in ("completion_choice", "context_sensitivity"):
        lines += ["## " + axis.replace("_", " ").title(), "",
                  "| Rule | Both correct | Both wrong | Mixed | Partial |","|---|---:|---:|---:|---:|"]
        sections = []
        for s in summary:
            if s["category"] != category or s["axis"] != axis or s["level"] != "category":
                continue
            name = s["rule"]
            groups = {"Both correct": [], "Both wrong": [], "Mixed": [], "Partial": []}
            for r in items:
                if r["category"] != category or r["axis"] != axis or r["rule"] != name:
                    continue
                decisions = [p for p in (r["d1"], r["d2"]) if p]
                if not decisions:
                    continue
                if len(decisions) == 1:
                    bucket = "Partial"
                elif sum(decisions) == 0:
                    bucket = "Mixed"
                else:
                    bucket = "Both correct" if decisions[0] > 0 else "Both wrong"
                groups[bucket].append(r["pair_id"])
            lines.append("| " + name + " | " + " | ".join(str(len(g)) for g in groups.values()) + " |")
            if any(groups.values()):
                sections += ["### " + name, ""]
                for label, ids in groups.items():
                    if ids:
                        sections += [f"**{label}**  " + ", ".join(ids), ""]
        lines += ["", *sections]
    (out / f"review_{category}.md").write_text("\n".join(lines))
