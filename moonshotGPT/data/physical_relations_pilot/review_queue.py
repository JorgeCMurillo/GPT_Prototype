"""Render the advisory review of active Physical Relations pairs without editing releases."""
from collections import Counter, defaultdict
from pathlib import Path

from data.physical_dynamics_pilot import review_labels as reviews
from data.physical_relations_pilot import report

ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "review_labels.csv"
QUEUE = ROOT / "generated" / "review_queue.md"
CATEGORIES = {"fit": "Fit", "size": "Size", "support_and_coupling": "Support and coupling"}


def read_labels(path=LABELS):
    labels = reviews.read_labels(path)
    for pid, entry in labels.items():
        if reviews.needs_review(entry) or entry["second_grade"]:
            if not (entry["second_grade"] and entry["second_note"].strip()
                    and entry["second_key_match"] in ("yes", "no")
                    and entry["first_reviewer"] and entry["second_reviewer"]
                    and entry["first_reviewer"] != entry["second_reviewer"]):
                raise ValueError(f"{pid} requires an independent second review")
    return labels


def render_queue(rows, labels):
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for original in rows:
        row = dict(original)
        reviews.annotate(row, labels)
        counts[row["category"]][row["review_grade"]] += 1
        if row["review_status"] in ("needs_new_review", "flagged_for_human_review"):
            groups[row["category"], row["scenario_group_id"]].append(row)

    def priority(row):
        if not row["review_grade"]:
            return 0
        entry = labels[row["pair_id"]]
        if "D" in (entry["agent_grade"], entry["second_grade"]) or "no" in (
                entry["key_match"], entry["second_key_match"]):
            return 1
        return 2 if row["review_grade"] == "C" else 3

    titles = ("New or changed wording", "D or key disagreement",
              "Still ambiguous", "Accepted on second review")
    groups_by_priority = defaultdict(list)
    for key, group in groups.items():
        groups_by_priority[min(map(priority, group))].append(key)
    def count_label(count, noun):
        return f"{count} {noun}" + ("" if count == 1 else "s")

    pending = sum(map(len, groups.values()))
    lines = [
        "# Physical Relations review queue", "",
        f"**{count_label(pending, 'pair')} in {count_label(len(groups), 'scene')}** "
        f"{'awaits' if pending == 1 else 'await'} a decision. "
        "Variants of a scene appear together. The first flag remains visible even when the second reviewer accepts the pair.", "",
        "A means strongly supported, B means an ordinary expectation, C means a plausible alternative "
        "and D means a possible error. A key disagreement records the reviewer's choice. The outcomes below follow the original key.", "",
        "Enter decisions in `human_grade` and comments in `human_note` in [review_labels.csv](../review_labels.csv). "
        "Run `python -m data.physical_relations_pilot.review_queue` from the repository root to refresh this page.", "",
        "The table covers the active benchmark. A human grade takes precedence over the second review, then the first. "
        "These grades leave the benchmark annotations and scoring unchanged.", "",
        "| Category | A | B | C | D | Unreviewed | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, c in [(CATEGORIES[k], counts[k]) for k in CATEGORIES] + [
            ("All", sum(counts.values(), Counter()))]:
        lines.append(f"| {name} | " + " | ".join(str(c[k]) for k in ("A", "B", "C", "D", ""))
                     + f" | {sum(c.values())} |")
    for level, keys in sorted(groups_by_priority.items()):
        lines.extend(["", f"## {titles[level]} · {count_label(sum(len(groups[k]) for k in keys), 'pair')}", ""])
        for category, scene in sorted(keys):
            group = sorted(groups[category, scene], key=lambda r: r["pair_id"])
            ids = ", ".join(r["pair_id"] for r in group)
            lines.extend([f"### {CATEGORIES[category]} · {scene.replace('_', ' ')} · {ids}", ""])
            suggestions = dict.fromkeys(labels[r["pair_id"]]["suggestion"] for r in group if r["review_grade"])
            for suggestion in filter(None, suggestions):
                lines.extend([f"**Suggested edit**  \n{suggestion}", ""])
            for row in group:
                pid = row["pair_id"]
                if not row["review_grade"]:
                    lines.extend([f"**{pid} · New review needed**", ""])
                else:
                    e = labels[pid]
                    grades = f"{e['agent_grade']} → {e['second_grade']}"
                    if e["key_match"] == "no":
                        grades += " · first reviewer disagreed with the key"
                    if e["second_key_match"] == "no":
                        grades += " · second reviewer disagreed with the key"
                    lines.extend([f"**{pid} · {grades}**", "", f"- First review — {e['reason']}",
                                  f"- Second review — {e['second_note']}", ""])
                for j in "12":
                    target = row["correct_target_for_context" + j]
                    lines.extend([f"{j}. {row['Context' + j]}  ", f"   **{row[target]}**"])
                lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    active, _, _ = report.load_base_dataset("all")
    QUEUE.write_text(render_queue(active, read_labels()), encoding="utf-8")
