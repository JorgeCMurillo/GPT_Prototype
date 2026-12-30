"""Habituality-adverb shortcut and balance audit for disposition and agent benchmarks.

Audits whether temporal-habituality cues (e.g., "usually", "always", "whenever",
"every evening") or situational-pressure cues ("assigned", "required", "on duty")
act as exploitable surface shortcuts within pairs or across strict 2x2 grids.

All 4-score compatibility rules see only the raw texts (Context1, Context2,
Target1, Target2), never IDs, metadata, or answer keys, and are permutation-
equivariant under swapping contexts or targets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re

from data.physical_relations_pilot.benchmark_audit import heuristic_solvability as base

DATA = Path(__file__).resolve().parents[2] / "data"

SUITE_PATHS = {
    "social_properties": DATA / "social_properties_pilot/generated/pairs.jsonl",
    "social_relations": DATA / "social_relations_pilot/generated/pairs.jsonl",
    "agent_properties": DATA / "agent_properties_pilot/generated/pairs.jsonl",
}

# Temporal frequency / habituality adverbs (excluding bare "every", which can be a
# universal quantifier like "every answer"; temporal "every <period>" is matched below).
HABITUALITY_ADVERBS = frozenset({
    "usually", "always", "often", "routinely", "regularly", "habitually",
    "consistently", "frequently", "typically", "constantly", "repeatedly",
    "normally", "generally", "whenever", "rarely", "seldom",
})

TEMPORAL_PERIODS = (
    "day|days|morning|mornings|evening|evenings|night|nights|week|weeks|"
    "weekend|weekends|month|months|year|years|summer|winter|spring|fall|autumn|"
    "monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    "mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays|"
    "time|lunch|dinner|breakfast|break|shift|meeting|session|practice|visit|class|game"
)

TEMPORAL_HABITUALITY_PATTERNS = (
    re.compile(rf"\bevery\s+(?:{TEMPORAL_PERIODS})\b", re.I),
    re.compile(r"\bmost\s+(?:days|mornings|evenings|nights|weekends|weeks|months|years)\b", re.I),
    re.compile(r"\bon\s+free\s+(?:days|mornings|evenings|nights|weekends|sundays|saturdays)\b", re.I),
    re.compile(r"\bfor\s+(?:years|months|decades)\b", re.I),
    re.compile(r"\btime\s+after\s+time\b", re.I),
)

# Single-episode or situational-pressure cues (Mischel / Correspondent Inference discounting).
EPISODIC_PRESSURE_WORDS = frozenset({
    "once", "today", "tonight", "yesterday", "assigned", "required",
    "ordered", "mandated", "forced", "obligated", "instructed", "paid",
})

EPISODIC_PRESSURE_PATTERNS = (
    re.compile(r"\bon\s+duty\b", re.I),
    re.compile(r"\bfor\s+the\s+first\s+time\b", re.I),
    re.compile(r"\bthis\s+(?:morning|afternoon|evening|week|once)\b", re.I),
    re.compile(r"\bone\s+time\b", re.I),
    re.compile(r"\bby\s+rule\b", re.I),
)

RULES = (
    "habituality_presence",
    "habituality_label_proximity",
    "habituality_vs_pressure",
)


def extract_habituality_cues(text: str) -> list[str]:
    """Return all temporal-habituality cue spans found in text (lowercased, order preserved)."""
    hits: list[tuple[int, str]] = []
    lower = text.lower()
    for m in re.finditer(r"\b[a-z]+\b", lower):
        if m.group(0) in HABITUALITY_ADVERBS:
            hits.append((m.start(), m.group(0)))
    for pat in TEMPORAL_HABITUALITY_PATTERNS:
        for m in pat.finditer(lower):
            hits.append((m.start(), m.group(0)))
    hits.sort(key=lambda pair: pair[0])
    return [cue for _, cue in hits]


def extract_pressure_cues(text: str) -> list[str]:
    """Return single-episode or situational-pressure cues found in text."""
    hits: list[tuple[int, str]] = []
    lower = text.lower()
    for m in re.finditer(r"\b[a-z]+\b", lower):
        if m.group(0) in EPISODIC_PRESSURE_WORDS:
            hits.append((m.start(), m.group(0)))
    for pat in EPISODIC_PRESSURE_PATTERNS:
        for m in pat.finditer(lower):
            hits.append((m.start(), m.group(0)))
    hits.sort(key=lambda pair: pair[0])
    return [cue for _, cue in hits]


def _cue_token_positions(text: str) -> list[int]:
    """Return word-index positions of temporal-habituality cues in base.words(text)."""
    tokens = base.words(text)
    positions = {i for i, w in enumerate(tokens) if w in HABITUALITY_ADVERBS}
    # Map multi-word temporal pattern character spans back to word indices.
    lower = text.lower()
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"[a-z0-9]+", lower)]
    for pat in TEMPORAL_HABITUALITY_PATTERNS:
        for m in pat.finditer(lower):
            for idx, (ws, we) in enumerate(word_spans):
                if ws >= m.start() and we <= m.end():
                    positions.add(idx)
    return sorted(positions)


def _target_affirmative_sign(target_tokens: list[str]) -> int:
    """+1 for affirmative target, -1 for explicitly negated target."""
    return -1 if base.NEG.intersection(target_tokens) else 1


def matrices(contexts: tuple[str, str], targets: tuple[str, str]) -> dict[str, list[int | None]]:
    """Compute 4-cell compatibility scores (C1T1, C1T2, C2T1, C2T2) for habituality rules."""
    cs = [base.words(s) for s in contexts]
    ts = [base.words(s) for s in targets]
    c_hab_counts = [len(extract_habituality_cues(c)) for c in contexts]
    c_pres_counts = [len(extract_pressure_cues(c)) for c in contexts]
    c_hab_pos = [_cue_token_positions(c) for c in contexts]
    t_signs = [_target_affirmative_sign(t) for t in ts]

    labels = base.changed(*ts)
    bound = bool(labels) and all(set(labels) <= set(c) for c in cs)

    result: dict[str, list[int | None]] = {rule: [] for rule in RULES}
    for i, j in product((0, 1), repeat=2):
        # 1. habituality_presence: mirrors negation_match — habitual context aligns with
        # affirmative target, non-habitual context aligns with negated target.
        result["habituality_presence"].append(int(bool(c_hab_counts[i]) == (t_signs[j] > 0)))

        # 2. habituality_label_proximity: for 2-label contrasts, nearer habituality cue wins.
        if bound and c_hab_pos[i]:
            label_pos = cs[i].index(labels[j])
            gap = min(abs(p - label_pos) for p in c_hab_pos[i])
            result["habituality_label_proximity"].append(-gap)
        else:
            result["habituality_label_proximity"].append(None)

        # 3. habituality_vs_pressure: habituality minus episodic/situational-pressure cues.
        balance = c_hab_counts[i] - c_pres_counts[i]
        result["habituality_vs_pressure"].append(balance * t_signs[j])

    return result


def judge(values: list[int | None], axis: str, key1: str = "Target1") -> tuple[int | None, int | None]:
    raw = base.decisions(values, axis)
    if key1 == "Target1":
        return raw
    if key1 == "Target2":
        return tuple(None if p is None else -p for p in raw)
    raise ValueError(f"Unexpected key1: {key1!r}")


def _summarize_rule(preds: list[tuple[int | None, int | None]]) -> dict[str, float | int | None]:
    total = len(preds) * 2
    decided = correct = wrong = ties = unavailable = both_correct = 0
    for a, b in preds:
        if a == 1 and b == 1:
            both_correct += 1
        for v in (a, b):
            if v is None:
                unavailable += 1
            elif v == 0:
                ties += 1
            elif v == 1:
                decided += 1
                correct += 1
            elif v == -1:
                decided += 1
                wrong += 1
    half_credit = (correct + 0.5 * (ties + unavailable)) / total if total else 0.0
    return {
        "judgments": total,
        "decided": decided,
        "correct": correct,
        "wrong": wrong,
        "ties": ties,
        "unavailable": unavailable,
        "coverage": decided / total if total else 0.0,
        "decisive_accuracy": (correct / decided) if decided else None,
        "half_credit": half_credit,
        "both_correct_rate": both_correct / len(preds) if preds else 0.0,
    }


def audit_rows(rows: list[dict], suite_name: str) -> dict:
    """Run corpus-level habituality balance and shortcut audit on benchmark rows."""
    balance = Counter()
    by_direction: dict[str, Counter] = defaultdict(Counter)
    by_family: dict[str, Counter] = defaultdict(Counter)
    cue_vocab = Counter()
    pressure_vocab = Counter()
    asymmetric: list[dict] = []

    raw_matrices = []
    for row in rows:
        c1, c2 = row["Context1"], row["Context2"]
        t1, t2 = row["Target1"], row["Target2"]
        h1 = extract_habituality_cues(c1)
        h2 = extract_habituality_cues(c2)
        p1 = extract_pressure_cues(c1)
        p2 = extract_pressure_cues(c2)
        for w in h1 + h2:
            cue_vocab[w] += 1
        for w in p1 + p2:
            pressure_vocab[w] += 1

        if h1 and h2:
            bucket = "both_habitual"
        elif h1:
            bucket = "c1_only_habitual"
        elif h2:
            bucket = "c2_only_habitual"
        else:
            bucket = "neither_habitual"

        direction = row.get("inference_direction", "unspecified")
        family = row.get("family", row.get("category", suite_name))
        balance[bucket] += 1
        by_direction[direction][bucket] += 1
        by_family[family][bucket] += 1

        if bucket in ("c1_only_habitual", "c2_only_habitual"):
            asymmetric.append({
                "suite": suite_name,
                "pair_id": row["pair_id"],
                "family": family,
                "skill_id": row.get("skill_id", ""),
                "inference_direction": direction,
                "tier": row.get("tier", ""),
                "grid": row.get("grid", ""),
                "bucket": bucket,
                "c1_cues": "; ".join(h1),
                "c2_cues": "; ".join(h2),
                "Context1": c1,
                "Context2": c2,
                "Target1": t1,
                "Target2": t2,
            })

        raw_matrices.append(matrices((c1, c2), (t1, t2)))

    # Evaluate shortcut metrics and strict 2x2 grid passes on both axes.
    grids_by_id: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        gid = row.get("grid")
        if gid:
            grids_by_id[gid].append(idx)

    axis_results: dict[str, dict] = {}
    for axis in base.AXES:
        axis_results[axis] = {}
        for rule in RULES:
            preds = [
                judge(m[rule], axis, row.get("correct_target_for_context1", "Target1"))
                for row, m in zip(rows, raw_matrices)
            ]
            stats = _summarize_rule(preds)
            passed_grids = []
            for gid, idxs in sorted(grids_by_id.items()):
                if len(idxs) == 4 and all(preds[i] == (1, 1) for i in idxs):
                    passed_grids.append(gid)
            stats["grids_total"] = len(grids_by_id)
            stats["grids_passed"] = len(passed_grids)
            stats["passed_grid_ids"] = passed_grids
            axis_results[axis][rule] = stats

    return {
        "suite": suite_name,
        "total_pairs": len(rows),
        "balance": dict(balance),
        "by_direction": {k: dict(v) for k, v in sorted(by_direction.items())},
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        "top_habituality_cues": cue_vocab.most_common(20),
        "top_pressure_cues": pressure_vocab.most_common(20),
        "asymmetric_count": len(asymmetric),
        "asymmetric_pairs": asymmetric,
        "rules": axis_results,
    }


def load_suite_rows(suite: str) -> tuple[list[dict], str]:
    if suite not in SUITE_PATHS:
        raise ValueError(f"Unknown suite {suite!r}; choose from {sorted(SUITE_PATHS)}")
    path = SUITE_PATHS[suite]
    blob = path.read_bytes()
    rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
    return rows, hashlib.sha256(blob).hexdigest()


def format_markdown(results: list[dict]) -> str:
    lines = ["# Habituality-Adverb Shortcut & Balance Audit", ""]
    for res in results:
        b = res["balance"]
        lines.append(f"## {res['suite']} ({res['total_pairs']} pairs)")
        lines.append("")
        lines.append(
            f"- **Habituality balance:** both={b.get('both_habitual', 0)}, "
            f"C1-only={b.get('c1_only_habitual', 0)}, "
            f"C2-only={b.get('c2_only_habitual', 0)}, "
            f"neither={b.get('neither_habitual', 0)} "
            f"(asymmetric={res['asymmetric_count']})"
        )
        if res["by_direction"]:
            dir_parts = []
            for d, counts in res["by_direction"].items():
                any_hab = (
                    counts.get("both_habitual", 0)
                    + counts.get("c1_only_habitual", 0)
                    + counts.get("c2_only_habitual", 0)
                )
                tot = sum(counts.values())
                dir_parts.append(f"`{d}`: {any_hab}/{tot} ({100*any_hab/tot:.1f}%)")
            lines.append("- **Prevalence by direction:** " + " · ".join(dir_parts))
        lines.append("")
        lines.append("| Axis | Rule | Coverage | Decisive acc | Half-credit | Strict grids passed |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for axis, rmap in res["rules"].items():
            for rule, st in rmap.items():
                dec = "—" if st["decisive_accuracy"] is None else f"{100*st['decisive_accuracy']:.1f}%"
                lines.append(
                    f"| `{axis}` | `{rule}` | {100*st['coverage']:.1f}% | {dec} | "
                    f"{100*st['half_credit']:.1f}% | {st['grids_passed']}/{st['grids_total']} |"
                )
        lines.append("")
        if res["asymmetric_pairs"]:
            lines.append("### Asymmetric temporal-habituality pairs")
            lines.append("")
            lines.append("| Pair | Direction | C1 cues | C2 cues |")
            lines.append("|---|---|---|---|")
            for item in res["asymmetric_pairs"][:25]:
                lines.append(
                    f"| `{item['pair_id']}` | `{item['inference_direction']}` | "
                    f"{item['c1_cues'] or '—'} | {item['c2_cues'] or '—'} |"
                )
            if len(res["asymmetric_pairs"]) > 25:
                lines.append(f"| ... | ({len(res['asymmetric_pairs']) - 25} more in CSV) | | |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        nargs="+",
        choices=["all", *sorted(SUITE_PATHS)],
        default=["social_properties"],
    )
    p.add_argument("--output-dir", type=Path, help="Optional fresh directory to save report/CSV/JSON")
    args = p.parse_args()

    selected = sorted(SUITE_PATHS) if "all" in args.suite else list(dict.fromkeys(args.suite))
    results = []
    source_hashes = {}
    for suite in selected:
        rows, digest = load_suite_rows(suite)
        source_hashes[suite] = digest
        results.append(audit_rows(rows, suite))

    md = format_markdown(results)
    if args.output_dir is None:
        print(md)
        return

    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already exists at {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "report.md").write_text(md + "\n", encoding="utf-8")

    summary = {
        "source_sha256": source_hashes,
        "suites": [{k: v for k, v in r.items() if k != "asymmetric_pairs"} for r in results],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    all_asym = [item for r in results for item in r["asymmetric_pairs"]]
    fieldnames = [
        "suite", "pair_id", "family", "skill_id", "inference_direction", "tier",
        "grid", "bucket", "c1_cues", "c2_cues", "Context1", "Context2", "Target1", "Target2",
    ]
    with (args.output_dir / "asymmetric_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_asym)
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
