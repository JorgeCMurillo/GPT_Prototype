"""Human-readable summary and every fixed rule on each dataset."""
import csv

from .rules import base


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def write_report(out, inputs, stats, matched, controls=None):
    totals = {(r["dataset"],r["axis"],r["rule"]):r for r in stats if r["level"]=="all"}
    lines = ["# Physical benchmark shortcut audit", "",
             "Each row uses a separate dataset. The fit order check reuses fit scenes and stays separate. "
             "Interaction results describe the current drafts. No language model was evaluated.", "",
             "[Physical Interactions linguistic diversity](linguistic/report.md) · "
             "[Methods](../../../../diagnostics/physical_heuristic_audit/README.md) · [All slices](heuristics.csv) · "
             "[Matched controls](matched.csv) · [Source hashes](manifest.json) · [Held-out models](models.json)", "",
             "## How much can a combination of cues solve?", "",
             "The logistic regression and depth-three tree use identical held-out groups. Generic uses shared "
             "text rules. Full adds physical word lists. A physical cue may express part of the intended skill. "
             "The scores give half credit for ties and abstentions and follow the hierarchy within each dataset. "
             "Coverage is the weighted share of decisions made by the full logistic model. "
             "The last column counts unweighted pairs answered correctly in both directions by that model.", ""]
    for axis in reversed(base.AXES):
        lines += [f"### {axis.replace('_',' ').capitalize()}", "",
                  "| Dataset | Groups | Generic logistic | Full logistic | Generic tree | Full tree | Coverage | Both / all |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,source in inputs.items():
            full = totals.get((name,axis,"full_logistic"))
            if full is None:
                continue
            values = " | ".join(pct(totals[name,axis,k]["weighted_half"])
                                for k in ("generic_logistic","full_logistic","generic_tree","full_tree"))
            lines.append(f"| [{name}](#{name}) | {source['split_groups']} | {values} | "
                         f"{pct(full['weighted_coverage'])} | {full['both_correct']}/{full['pairs']} |")
        lines.append("")
    if controls:
        with (out / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("family","axis","rule","skill","parent","pair_id",
                                                        "control","status","decisions"))
            writer.writeheader()
            for family, axes in controls.items():
                for axis, rules in axes.items():
                    for rule, result in rules.items():
                        for link in result["failures"]:
                            writer.writerow(dict(family=family,axis=axis,rule=rule,**link))
        lines += ["## Can repeated words predict answers in unseen scenes?", "",
                  "This baseline learns word and bigram associations from other groups in the same family. "
                  "It uses no supplied physics vocabulary. A net vote of two training groups is required. "
                  "Scores count ties at half credit. Coverage excludes ties.", "",
                  "| Family | Context sensitivity | Coverage | Completion choice | Coverage |",
                  "|---|---:|---:|---:|---:|"]
        for name in controls:
            cells = [pct(totals[name,axis,"learned_cues"][key])
                     for axis in reversed(base.AXES) for key in ("weighted_half","weighted_coverage")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "## Do predictions survive all four variants?", "",
                  "Each grid contains eight decisions. The full logistic model must answer both directions "
                  "in all four pairs to pass. [Per-cell results and matched links](control_checks.json) "
                  "include the generic and learned word baselines as well. The [review queue](review_queue.csv) "
                  "lists each case where both parent decisions were correct and a control failed or tied.", "",
                  "| Grid | Axis | Correct | Wrong | Undecided | Pass |","|---|---|---:|---:|---:|---|"]
        for axes in controls.values():
            for axis,rules in axes.items():
                for grid,result in rules["full_logistic"]["grids"].items():
                    lines.append(f"| {grid} | {axis} | {result['correct']} | {result['wrong']} | "
                                 f"{result['undecided']} | {'yes' if result['all_passed'] else 'no'} |")
        lines.append("")
    order = [r for r in matched if r["control"] == "target_clause_order"
             and r["rule"] in ("full_logistic", "temperature_order" if r["dataset"]=="thermal_interactions" else "entity_order")]
    if order:
        lines += ["## Does the answer survive reversing the target clauses?", "",
                  "Each column counts links. Original and reversed each require two correct decisions. "
                  "Consistent requires all four. The same scene can have several wordings.", "",
                  "| Dataset | Axis | Rule | Original | Reversed | Consistent |",
                  "|---|---|---|---:|---:|---:|"]
        for row in order:
            values = " | ".join(f"{row[key]}/{row['links']}"
                                for key in ("parent_both","control_both","all_correct"))
            lines.append(f"| {row['dataset']} | {row['axis']} | {row['rule']} | {values} |")
        lines.append("")
    lines += ["## Can first mention survive a wording change?", "",
              "These counts use context sensitivity. Each success requires both directions of a pair. "
              "The final columns link each mention or clause order control to its own parent. "
              "Surviving requires all four judgments correct. Links may reuse a parent.", "",
              "| Variable swaps | Core | Controls | Combined | Order links decided / all | Survived / all |",
              "|---|---:|---:|---:|---:|---:|"]
    for name,source in inputs.items():
        if source.get("status") != "draft":
            continue
        first = {r["group"]:r for r in stats if r["dataset"]==name and r["level"]=="variable_swap"
                 and r["axis"]=="context_sensitivity" and r["rule"]=="first_mention"}
        counts = " | ".join(f"{first[k]['both_correct']}/{first[k]['pairs']}" if k in first else "—"
                            for k in ("core","control","all"))
        links = [r for r in matched if r["dataset"]==name and r["axis"]=="context_sensitivity"
                 and r["rule"]=="first_mention" and r["control"] in ("mention_order","clause_order")]
        n = sum(r["links"] for r in links)
        lines.append(f"| {name} | {counts} | {sum(r['all_decided'] for r in links)}/{n} | "
                     f"{sum(r['all_correct'] for r in links)}/{n} |")
    lines += ["", "## Rule details", "",
              "Raw counts give each pair equal weight. Coverage divides decisions by twice the pair count. "
              "Accuracy excludes ties and abstentions. Half gives each undecided judgment 0.5. "
              "Weighted half also balances the design hierarchy. Both counts pairs correct twice over all pairs. "
              "A dash means a rule made no decisions. CC chooses a target, CS chooses a context.", ""]
    for name in inputs:
        lines += [f"## {name}", "", f"[Prompts and predictions](pairs/{name}.csv)", "",
                  "| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for rule in sorted({k for n,a,k in totals if n==name}):
            for axis,short in (("context_sensitivity","CS"),("completion_choice","CC")):
                r = totals[name,axis,rule]
                lines.append(f"| {rule} | {short} | {r['correct']}/{r['correct']+r['wrong']} | "
                             f"{pct(r['coverage'])} | {pct(r['accuracy'])} | {pct(r['half_credit'])} | "
                             f"{pct(r['weighted_half'])} | {r['both_correct']}/{r['pairs']} |")
        lines.append("")
    (out/"report.md").write_text("\n".join(lines)+"\n")
