"""Advisory pair reviews. A text change invalidates all previous judgments."""
import csv
import hashlib
from itertools import groupby
from pathlib import Path

LABELS = Path(__file__).with_name("review_labels.csv")
STATUSES = {
    "A": "entailed",
    "B": "everyday_default",
    "C": "ambiguous",
    "D": "problematic",
    "": "unreviewed",
}
TEXT = ("Context1", "Context2", "Target1", "Target2")


def fingerprint(row):
    return hashlib.sha256("\n".join(row[k] for k in TEXT).encode()).hexdigest()


def read_labels(path=LABELS):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            pid = entry["pair_id"]
            if pid in labels:
                raise ValueError(f"Duplicate review for {pid}")
            if entry["sha256"] != fingerprint(entry):
                raise ValueError(f"{pid}: review text differs from the reviewed snapshot")
            for field in ("agent_grade", "second_grade", "human_grade"):
                if entry[field] not in STATUSES:
                    raise ValueError(f"{pid}: unexpected {field}")
            if not entry["agent_grade"] or entry["key_match"] not in ("yes", "no"):
                raise ValueError(f"{pid}: missing first review")
            if needs_review(entry) and not entry["reason"]:
                raise ValueError(f"{pid}: missing review reason")
            labels[pid] = entry
    return labels


def needs_review(entry):
    return (entry["agent_grade"] in ("C", "D") or entry["second_grade"] in ("C", "D")
            or entry["key_match"] == "no" or entry.get("second_key_match") == "no")


def annotate(row, labels):
    entry = labels.get(row["pair_id"])
    if not entry or entry["sha256"] != fingerprint(row):
        row.update(review_grade="", inference_status="unreviewed", review_status="needs_new_review")
        return
    grade = entry["human_grade"] or entry["second_grade"] or entry["agent_grade"]
    status = "human_reviewed" if entry["human_grade"] else (
        "flagged_for_human_review" if needs_review(entry) else "pending_human_review"
    )
    row.update(review_grade=grade, inference_status=STATUSES[grade], review_status=status)


def render_queue(rows, labels, title="Physical dynamics"):
    """Keep all flagged variants together. A second opinion never hides an initial flag."""
    flagged = [r for r in rows if r["review_status"] in ("flagged_for_human_review", "needs_new_review")]
    scenes = [list(group) for _, group in groupby(
        sorted(flagged, key=lambda r: (r["scenario_group_id"], r["pair_id"])),
        key=lambda r: r["scenario_group_id"],
    )]
    def priority(group):
        grades = [labels[r["pair_id"]][field] for r in group if r["review_grade"]
                  for field in ("agent_grade", "second_grade")]
        return ("D" not in grades, not any(r["review_grade"] == "C" for r in group),
                group[0]["pair_id"])

    lines = [
        f"# {title} review queue", "",
        f"**{len(flagged)} pairs in {len(scenes)} scenes** await a decision. "
        "Scenes with a D rating come first. Matched variants stay together.", "",
        "A means strongly supported, B means an ordinary expectation, C means an everyday alternative "
        "could change the answer, and D means the item or key may need repair.", "",
        "Each context appears beside its keyed outcome. Check both mappings. "
        "Enter your decision in `human_grade` and any comments in `human_note` in "
        "[review_labels.csv](../review_labels.csv). Recompile to refresh this list. "
        "A human grade records a decision without changing the wording, key or weight.", "",
    ]
    for group in sorted(scenes, key=priority):
        heading = group[0]["subscenario_id"].replace("_", " ").capitalize()
        lines += [f"## {heading} · {', '.join(r['pair_id'] for r in group)}", ""]
        for row in group:
            pid = row["pair_id"]
            entry = labels.get(pid)
            lines += [f"### {pid} · {row.get('control', 'core').replace('_', ' ')}", ""]
            if not row["review_grade"]:
                lines += ["**New or changed text.** Please review both mappings.", ""]
            else:
                grades = entry["agent_grade"]
                if entry["second_grade"]:
                    grades += f" → {entry['second_grade']} on second review"
                if entry["key_match"] == "no":
                    grades += " · first reviewer disagreed with the key"
                if entry.get("second_key_match") == "no":
                    grades += " · second reviewer disagreed with the key"
                lines += [f"**{grades}**  ", entry["reason"], ""]
                if entry["second_note"]:
                    lines += [entry["second_note"], ""]
            for j in "12":
                lines += [f"{j}. {row['Context'+j]}  ", f"   **{row['Target'+j]}**"]
            lines += [""]
    return "\n".join(lines)
