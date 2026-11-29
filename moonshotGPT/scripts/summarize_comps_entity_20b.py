#!/usr/bin/env python3
"""Summarize the completed BOS-enabled COMPS/entity-tracking comparison."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    names = {"climbmix_20b": "ClimbMix", "finewebedu_20b": "FineWeb-Edu"}
    models = {name: json.loads((args.output_dir/name/"metrics.json").read_text())
              for name in names}
    flat = []
    for name, result in models.items():
        assert result["metadata"]["prepend_bos"]
        assert result["metadata"]["bos_token_id"] == 50256
        assert result["metadata"]["smoke_max_items_per_task"] is None
        assert result["tasks"]["comps"]["items"] == 91028
        assert result["tasks"]["entity_tracking"]["items"] == 6780
        for task, task_result in result["tasks"].items():
            assert task_result["all_inputs_bos_verified"]
            for row in task_result["summary_rows"]:
                flat.append({"model": name, "task": task, **row})
    for task in ("comps", "entity_tracking"):
        assert (models["climbmix_20b"]["tasks"][task]["data_sha256"] ==
                models["finewebedu_20b"]["tasks"][task]["data_sha256"])
    columns = list(dict.fromkeys(key for row in flat for key in row))
    with (args.output_dir/"comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)

    def score(name, task, scope="overall", group="all", reduction="sum"):
        return next(row["score"] for row in models[name]["tasks"][task]["summary_rows"]
                    if row["group_scope"] == scope and row["group_name"] == group
                    and row["score_reduction"] == reduction)

    lines = ["Final 20B-token Qwen3 checkpoints: COMPS and entity tracking",
             "", "Both models have 778,114,048 parameters.",
             "Checkpoint-local GPT-2 tokenizer, explicit BOS <|endoftext|> (50256).",
             "BOS is input context and is excluded from the continuation score.",
             "Float32 inference; TF32 disabled; temperature 1; no chat template.",
             "Primary ranking: summed conditional continuation-token log probability.",
             "Ties count as incorrect; all primary-score tie counts are recorded below.",
             "COMPS: 91,028 pairs; equal-weight macro average over the four subtasks.",
             "Entity tracking: 6,780 five-choice examples after excluding 2,703 examples",
             "with 'nothing' among the options, matching the local BabyLM decoder.",
             "Entity tracking average: equal-weight mean over operation counts within",
             "each family, then equal-weight mean over the three families.",
             "Nominal chance: COMPS 50%; entity tracking 20%.", ""]
    lines.append(f"{'Benchmark / subset':<35} {'ClimbMix':>12} {'FineWeb-Edu':>12} {'Difference':>12}")
    comparisons = []
    for task, scope, group, label in [
        ("comps", "overall", "all", "COMPS overall"),
        *[("comps", "subtask", group, "  " + group) for group in
          ["base", "wugs", "wugs_dist_before", "wugs_dist_in_between"]],
        ("entity_tracking", "overall", "all", "Entity tracking overall"),
        *[("entity_tracking", "family", group, "  " + group) for group in
          ["regular", "ambiref", "move_contents"]],
    ]:
        a, b = (score(name, task, scope, group) for name in names)
        lines.append(f"{label:<35} {100*a:>11.2f}% {100*b:>11.2f}% {100*(b-a):>+11.2f}")
        comparisons.append({"task": task, "scope": scope, "group": group,
                            "climbmix": a, "finewebedu": b,
                            "finewebedu_minus_climbmix_pp": 100*(b-a)})
    lines += ["", "Difference is FineWeb-Edu minus ClimbMix, in percentage points.",
              "Mean-normalized diagnostics, micro averages, margins, ties, and operation",
              "breakdowns are preserved in comparison.csv and per-model output files."]
    for name, result in models.items():
        lines += ["", f"{names[name]}: {result['metadata']['training_tokens']:,} training tokens",
                  f"Checkpoint: {result['metadata']['checkpoint']}"]
        for task in ("comps", "entity_tracking"):
            task_result = result["tasks"][task]
            overall = next(row for row in task_result["summary_rows"]
                           if row["group_scope"] == "overall" and row["score_reduction"] == "sum")
            lines.append(f"{task}: primary ties={overall['ties']}; "
                         f"max full-forward reference error={task_result['reference_max_absolute_error']:.3g}")
    report = "\n".join(lines) + "\n"
    (args.output_dir/"report.txt").write_text(report)
    (args.output_dir/"comparison.json").write_text(json.dumps(
        {"models": models, "comparisons": comparisons}, indent=2) + "\n")
    print(report)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, task, scope, groups, labels, chance, title in [
        (axes[0], "comps", "subtask", ["base", "wugs", "wugs_dist_before", "wugs_dist_in_between"],
         ["Base", "Wugs", "Distractor\nbefore", "Distractor\nin between"], 50, "COMPS"),
        (axes[1], "entity_tracking", "family", ["regular", "ambiref", "move_contents"],
         ["Regular", "Ambiguous\nreference", "Move\ncontents"], 20, "Entity tracking"),
    ]:
        x = np.arange(len(groups))
        for i, (name, label) in enumerate(names.items()):
            values = [100*score(name, task, scope, group) for group in groups]
            bars = ax.bar(x + (i-0.5)*0.36, values, 0.36, label=label,
                          color=["#31688e", "#d78e34"][i])
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.axhline(chance, color="gray", linestyle="--", linewidth=1, label="Chance")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Qwen3 778M · approximately 20B training tokens · explicit BOS", fontsize=12)
    fig.savefig(args.output_dir/"comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
