"""Compact summaries with direct links to direction-level records."""
from collections import Counter
from data.physical_relations_pilot.benchmark_audit.report import pct
from data.physical_relations_pilot.benchmark_audit.topical_diversity import common_terms


def write_reports(out, meta, scores, diversity, scenes):
    index = ["# Custom benchmark diversity and artifact audit", "",
             "All estimates use text only. Each set was evaluated separately. "
             "Core, pilot, candidate, control and supplemental rows can overlap. Do not pool them.", "",
             "**How to read the table**  Logistic regression and the depth-three tree use held-out scenes. "
             "The percentage gives accuracy among decisive completion choices. The fraction in parentheses "
             "counts decided judgments out of all judgments. The last column assigns half credit to ties and "
             "abstentions for logistic regression. Click a set for the full results on both axes.", ""]
    for suite in dict.fromkeys(s["suite"] for s in meta.values()):
        index += ["## " + suite.replace("_", " ").title(), "",
                  "| Set | Role | Pairs | Scenes | Folds | Logistic | Tree | Half credit |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, m in meta.items():
            if m["suite"] != suite:
                continue
            selected = [s for s in scores if s["category"]==name and s["level"]=="category"]
            choice = {s["rule"]:s for s in selected if s["axis"]=="completion_choice"}
            def cell(rule):
                if rule not in choice:
                    return "—"
                r = choice[rule]
                return f"{pct(r['accuracy'])} ({r['correct'] + r['wrong']}/{2*r['pairs']})"
            adjusted = pct(choice.get("logistic", {}).get("half_credit"))
            index.append(f"| [{name}]({name}.md) | {m['role']} | {m['pairs']:,} | {m['scenes']} | "
                         f"{m['folds']} | {cell('logistic')} | {cell('tree')} | {adjusted} |")
            write_set(out,name,m,selected,diversity,[s for s in scenes if s["category"]==name])
        index.append("")
    index += ["## Interpretation and data", "",
              "A scene is a source-defined situation or design, including all its wording and number variants. "
              "Matching context texts connect scenes into indivisible cross-validation groups. "
              "Zero folds means only one group remained. Small numbers of groups limit generalization.", "",
              "Boundary diagnostics show the three binary contrasts within each three-way set. "
              "They do not estimate three-way choice accuracy. No model checkpoint or benchmark score was used.", "",
              "- [All rules and slices](heuristics.csv) · [Surface diversity](diversity.csv) · [POS patterns](patterns.json)",
              "- [Scene inventory](scenes.csv) · [Shared terms across scenes](overlap.csv)",
              "- [Folds, coefficients and trees](models.json) · [Versions and hashes](manifest.json)", ""]
    (out/"report.md").write_text("\n".join(index))


def write_set(out,name,m,selected,diversity,local):
    lines = ["# "+name.replace("_", " ").title(), "",
             f"[All sets](report.md) · [Pair texts, original keys and predictions](pairs/{name}.csv)", "",
             f"{m['pairs']:,} pairs across {m['scenes']} scene groups. "
             f"{m['reversed_keys']} pairs assign Target2 to Context1. "
             f"There are {m['components']} distinct split groups after joining scenes with reused contexts.", ""]
    if not m["folds"]:
        lines += ["All scenes connect through shared contexts. Learned predictions are omitted.", ""]
    elif m["folds"] < 5:
        lines += [f"Only {m['folds']} folds were possible. Interpret learned estimates as exploratory.", ""]
    if "boundary" in m["role"]:
        lines += ["These are pairwise projections of three-way boundary sets. Each set contributes three comparisons.", ""]
    lines += ["## Diversity", "",
              "A draw uses one distinct text per sampled scene. The ratios are means over draws. "
              "Compare similar lengths and scene counts.", "",
              "| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in diversity:
        if d["level"]=="category" and d["category"]==name:
            ratios = " | ".join(pct(d[k]) for k in ("distinct_1","distinct_2","pos_3","pos_full"))
            lines.append(f"| {d['field']} | {d['unique_texts']} | {d['sampled_scenes']} | {d['mean_tokens']:.1f} | {ratios} |")
    lines += ["", "Most frequent tags and lemmas by number of scene groups", ""]
    for field in ("topic","nouns","verbs"):
        terms = Counter(s["topic"] for s in local).most_common(10) if field=="topic" else common_terms(local,field)
        lines.append("- **" + field.title() + "**  " + (", ".join(f"{w} ({n})" for w,n in terms) or "None"))
    lines += ["", "## Shortcut tests", "",
              "Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs "
              "among fully decided pairs. Scene accuracy gives each covered scene equal weight. "
              "The intervals resample covered scenes with predictions fixed. Shared contexts, "
              "thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.", ""]
    for axis in ("completion_choice","context_sensitivity"):
        lines += ["### " + axis.replace("_"," ").title(), "",
                  "| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in selected:
            if s["axis"] != axis:
                continue
            ci = "" if s["low"] is None else f" ({pct(s['low'])}–{pct(s['high'])})"
            lines.append(f"| {s['rule']} | {s['correct']}/{s['correct']+s['wrong']} | {pct(s['coverage'])} | "
                         f"{s['ties']} | {s['unavailable']} | {pct(s['accuracy'])} | {pct(s['inverse_accuracy'])} | "
                         f"{s['both_correct']}/{s['fully_decided_pairs']} | {s['decided_scenes']} | "
                         f"{pct(s['scene_accuracy'])}{ci} | {pct(s['half_credit'])} |")
        lines.append("")
    (out/(name+".md")).write_text("\n".join(lines))
