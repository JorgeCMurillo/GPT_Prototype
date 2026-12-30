"""Reusable action-verb inventory and confound detector for minimal-pair benchmarks.

Works on any list of EWoK-style pair dicts (`Context1`, `Context2`, `Target1`, `Target2`)
or from the CLI on any `.jsonl` release or Markdown draft.

Example CLI usage:
    ~/miniconda3/envs/babylm/bin/python -m diagnostics.physical_heuristic_audit.action_verbs \
        data/physical_dynamics_pilot/buoyancy_and_density/generated/pairs.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

_NLP = None

# Verbs that are typically state/copula/light-auxiliary rather than physical action verbs
DEFAULT_IGNORE_VERBS = frozenset({"be", "have", "do", "make", "get", "seem", "become"})

# Context manipulations where differing context verbs between C1 and C2 are intentional
INTENTIONAL_VERB_MANIPULATIONS = frozenset({
    "action_swap",
    "stage_swap",
    "state_swap",
    "temperature_swap",
    "outcome_swap",
    "outcome_flip",
    "load_swap",
    "shape_swap",
    "speed_swap",
    "role_swap",
    "force_presence",
})


def load_nlp(model: str = "en_core_web_sm"):
    """Lazily load and cache a spaCy pipeline for POS/lemma extraction."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load(model, disable=["ner"])
    return _NLP


def extract_verbs(text: str, nlp=None, *, ignore: frozenset[str] = DEFAULT_IGNORE_VERBS) -> list[str]:
    """Return lemmatized VERB tokens in order of appearance, excluding light/copula verbs."""
    nlp = nlp or load_nlp()
    doc = nlp(text)
    return [
        tok.lemma_.lower()
        for tok in doc
        if tok.pos_ == "VERB" and tok.lemma_.lower() not in ignore
    ]


def action_verb_inventory(
    rows: list[dict],
    nlp=None,
    *,
    core_only: bool = True,
    field: str = "Context",
    ignore: frozenset[str] = DEFAULT_IGNORE_VERBS,
) -> dict[str, int]:
    """Count distinct scenes/pairs using each action verb lemma (once per pair across C1/C2)."""
    nlp = nlp or load_nlp()
    selected = [r for r in rows if not (core_only and r.get("control"))]
    texts = list({r[f"{field}{i}"] for r in selected for i in ("1", "2")})
    docs = dict(zip(texts, nlp.pipe(texts)))

    counts: Counter[str] = Counter()
    for row in selected:
        verbs = set()
        for i in ("1", "2"):
            for tok in docs[row[f"{field}{i}"]]:
                if tok.pos_ == "VERB":
                    lemma = tok.lemma_.lower()
                    if lemma not in ignore:
                        verbs.add(lemma)
        for v in verbs:
            counts[v] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def find_unintended_verb_mismatches(
    rows: list[dict],
    nlp=None,
    *,
    core_only: bool = True,
    ignore: frozenset[str] = DEFAULT_IGNORE_VERBS,
    skip_manipulations: frozenset[str] = INTENTIONAL_VERB_MANIPULATIONS,
) -> list[dict]:
    """Flag forward pairs where C1 and C2 change action verbs despite a non-action manipulation."""
    nlp = nlp or load_nlp()
    selected = [r for r in rows if not (core_only and r.get("control"))]
    texts = list({r[f"Context{i}"] for r in selected for i in ("1", "2")})
    docs = dict(zip(texts, nlp.pipe(texts)))

    flagged = []
    for row in selected:
        if row.get("inference_direction") == "reverse_diagnostic":
            continue
        design = row.get("contrast_design_id", "")
        manip = row.get("context_manipulation") or (design.split("__")[0] if "__" in design else design)
        if manip in skip_manipulations or "variable_swap" in design or "role_swap" in design:
            continue
        v1 = [t.lemma_.lower() for t in docs[row["Context1"]] if t.pos_ == "VERB" and t.lemma_.lower() not in ignore]
        v2 = [t.lemma_.lower() for t in docs[row["Context2"]] if t.pos_ == "VERB" and t.lemma_.lower() not in ignore]
        if v1 != v2:
            flagged.append({
                "pair_id": row.get("pair_id", ""),
                "contrast_design_id": design,
                "context1_verbs": v1,
                "context2_verbs": v2,
                "Context1": row["Context1"],
                "Context2": row["Context2"],
            })
    return flagged


def _load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".md":
        text = path.read_text(encoding="utf-8")
        rows = []
        for sec in re.split(r"(?=^### [A-Z]{2}\d+[a-z] )", text, flags=re.M):
            h = sec.splitlines()[0] if sec.strip() else ""
            if not re.match(r"^### [A-Z]{2}\d+[a-z] ", h):
                continue
            pid = h.split()[1]
            tokens = re.findall(r"`([^`]+)`", h)
            pos = [t for t in tokens if "=" not in t]
            meta = dict(t.split("=", 1) for t in tokens if "=" in t)
            fields = dict(re.findall(r"^- \*\*([CT][12]):\*\* (.+)$", sec, re.M))
            if len(pos) == 4 and set(("C1", "C2", "T1", "T2")) <= set(fields):
                rows.append({
                    "pair_id": pid,
                    "subscenario_id": pos[0],
                    "scenario_group_id": pos[1],
                    "contrast_design_id": pos[2],
                    "inference_direction": pos[3],
                    "control": meta.get("control"),
                    "Context1": fields["C1"].strip(),
                    "Context2": fields["C2"].strip(),
                    "Target1": fields["T1"].strip(),
                    "Target2": fields["T2"].strip(),
                })
        return rows
    raise ValueError(f"Unsupported input format: {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inspect action verb inventory and unintended verb mismatches.")
    ap.add_argument("input_path", type=Path, help="Path to pairs.jsonl or a family *_draft.md file")
    ap.add_argument("--include-controls", action="store_true", help="Include matched linguistic controls")
    ap.add_argument("--top", type=int, default=20, help="Show top N action verbs")
    args = ap.parse_args(argv)

    rows = _load_rows(args.input_path)
    nlp = load_nlp()
    inv = action_verb_inventory(rows, nlp, core_only=not args.include_controls)
    mismatches = find_unintended_verb_mismatches(rows, nlp, core_only=not args.include_controls)

    print(f"File: {args.input_path} ({len(rows)} total rows; core_only={not args.include_controls})")
    print(f"Distinct context action verbs: {len(inv)}")
    print("Top action verbs:")
    for verb, count in list(inv.items())[: args.top]:
        print(f"  {verb:16s} {count}")
    print(f"\nPotential unintended verb mismatches ({len(mismatches)}):")
    for m in mismatches:
        print(f"  {m['pair_id']} [{m['contrast_design_id']}]: {m['context1_verbs']} vs {m['context2_verbs']}")


if __name__ == "__main__":
    main()
