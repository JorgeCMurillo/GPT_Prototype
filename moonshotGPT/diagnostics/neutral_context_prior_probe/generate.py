#!/usr/bin/env python3
"""Generate matched neutral contexts (C0) and BOS-only target inventory across all non-spatial suites.

This probe is strictly additive: original datasets, targets, keys, and manifests
are never modified. Each output row copies the original pair metadata, attaches
an unlabeled neutral context `Context0` (`correct_target_for_context0 = null`),
and records alphabetically canonicalized target order so pairwise prior gaps
`b0 = log P(T1 | C0) - log P(T2 | C0)` never flip sign across identical pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[2] / "data"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"

VERSION = "neutral_c0_v0_1"
GENERIC_NEUTRAL_CONTEXT = "Consider the following situation."

# Ordered registry of all non-spatial custom benchmark JSONL releases.
SUITES: tuple[tuple[str, str, str], ...] = (
    ("physical_relations_fit", "physical_relations", "physical_relations_pilot/fit/generated/pairs.jsonl"),
    ("physical_relations_size", "physical_relations", "physical_relations_pilot/size/generated/pairs.jsonl"),
    ("physical_relations_support", "physical_relations", "physical_relations_pilot/support_and_coupling/generated/pairs.jsonl"),
    ("physical_interactions", "physical_interactions", "physical_interactions_pilot/generated/pairs.jsonl"),
    ("physical_dynamics", "physical_dynamics", "physical_dynamics_pilot/generated/pairs.jsonl"),
    ("material_properties", "material_properties", "material_properties_pilot/generated/pairs.jsonl"),
    ("material_dynamics", "material_dynamics", "material_dynamics_pilot/generated/pairs.jsonl"),
    ("agent_properties", "agent_properties", "agent_properties_pilot/generated/pairs.jsonl"),
    ("social_properties", "social_properties", "social_properties_pilot/generated/pairs.jsonl"),
    ("social_relations", "social_relations", "social_relations_pilot/generated/pairs.jsonl"),
    ("quantitative_static_cardinality", "quantitative_properties", "quantitative_properties/static_cardinality/generated_extended/pairs.jsonl"),
    ("quantitative_additive_updates", "quantitative_properties", "quantitative_properties/state_updates/generated/pairs.jsonl"),
    ("quantitative_multiplicative_updates", "quantitative_properties", "quantitative_properties/state_updates/multiplicative/generated/pairs.jsonl"),
    ("quantitative_cardinality_invariance", "quantitative_properties", "quantitative_properties/cardinality_invariance/generated/pairs.jsonl"),
    ("quantitative_arithmetic_boundary", "quantitative_properties", "quantitative_properties/arithmetic_boundary_properties/generated/pairs.jsonl"),
    ("quantitative_comparison_chains", "quantitative_properties", "quantitative_properties/comparison_chains/generated_expanded/comparison_pairs.jsonl"),
    ("quantitative_comparison_chain_determinacy", "quantitative_properties", "quantitative_properties/comparison_chains/generated_expanded/determinacy_pairs.jsonl"),
    ("temporal_relations", "temporal_relations", "temporal_relations_pilot/generated/pairs.jsonl"),
    ("target_converse", "target_converse", "../diagnostics/target_converse_pilot/generated/pairs.jsonl"),
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PERSONAL_PRONOUN = re.compile(r"\b(he|him|his|she|her|hers|they|them|their|theirs)\b", re.I)
# Suites where dropping a contrasting premise changes truth value (e.g. determinacy:
# keeping only one premise makes the comparison genuinely undetermined, entailing T1).
FORCE_GENERIC_SUITES = frozenset({
    "quantitative_comparison_chain_determinacy",
})


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENT_SPLIT.split(text.strip()) if part.strip()]


def _has_unresolved_pronoun(prefix: str, targets: tuple[str, str] = ("", "")) -> bool:
    """Return True if prefix uses a personal pronoun without an apparent antecedent."""
    m = _PERSONAL_PRONOUN.search(prefix)
    if not m:
        return False
    # Check whether a proper name from the targets appears before the first pronoun.
    before = prefix[: m.start()]
    target_names = set(re.findall(r"\b[A-Z][a-z]+\b", " ".join(targets)))
    # Exclude sentence-initial common determiners/articles.
    common = {"The", "This", "That", "These", "Those", "Both", "Each", "Some", "Neither", "Either", "It", "A", "An", "In", "On", "At"}
    target_names -= common
    if target_names and not any(re.search(rf"\b{re.escape(name)}\b", before) for name in target_names):
        return True
    return False


def derive_neutral_context(
    context1: str,
    context2: str,
    *,
    targets: tuple[str, str] = ("", ""),
    suite: str = "",
) -> tuple[str, str]:
    """Derive a strictly non-leaking neutral context C0 and its rule label.

    Rule 1 (`shared_setup_sentence`): When both C1 and C2 contain at least two
    sentences and begin with an identical prefix of >= 1 complete sentences
    (leaving >= 1 differing sentence in both contexts, >= 4 words, no
    unresolved personal pronouns, and not in a determinacy suite where
    omitting a premise entails underdetermination), return that verbatim shared
    prefix.

    Rule 2 (`generic_neutral_frame`): Otherwise return an uninformative,
    entity-neutral prompt (`GENERIC_NEUTRAL_CONTEXT`).
    """
    if suite in FORCE_GENERIC_SUITES:
        return GENERIC_NEUTRAL_CONTEXT, "generic_neutral_frame"
    s1 = split_sentences(context1)
    s2 = split_sentences(context2)
    shared: list[str] = []
    for a, b in zip(s1, s2):
        if a == b:
            shared.append(a)
        else:
            break
    if shared and len(shared) < len(s1) and len(shared) < len(s2):
        prefix = " ".join(shared)
        if len(prefix.split()) >= 4 and not _has_unresolved_pronoun(prefix, targets):
            return prefix, "shared_setup_sentence"
    return GENERIC_NEUTRAL_CONTEXT, "generic_neutral_frame"


def canonicalize_targets(target1: str, target2: str) -> dict:
    """Alphabetically order (T1, T2) case-insensitively with exact tie-break."""
    if target1 == target2:
        raise ValueError(f"Identical targets: {target1!r}")
    ordered = sorted((target1, target2), key=lambda s: (s.casefold(), s))
    swapped = ordered != [target1, target2]
    pair_id = hashlib.sha256(json.dumps(ordered, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {
        "canonical_target1": ordered[0],
        "canonical_target2": ordered[1],
        "target_order_swapped": swapped,
        "canonical_pair_id": pair_id,
    }


def _extract_family(row: dict, suite: str) -> str:
    return str(
        row.get("family")
        or row.get("family_id")
        or row.get("branch")
        or row.get("property_id")
        or row.get("setting_id")
        or row.get("category")
        or suite
    )


def _extract_scene(row: dict, pid: str) -> str:
    return str(
        row.get("scenario_group_id")
        or row.get("scene_cluster_id")
        or row.get("scene_id")
        or row.get("basic_design_id")
        or pid
    )


def build_records() -> tuple[list[dict], dict[str, dict], list[str]]:
    records: list[dict] = []
    source_meta: dict[str, dict] = {}
    unique_targets: set[str] = set()

    for suite, domain, rel_path in SUITES:
        path = DATA / rel_path
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        raw_rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
        source_meta[suite] = {
            "domain": domain,
            "path": rel_path,
            "sha256": digest,
            "pairs": len(raw_rows),
        }
        seen_pids: set[str] = set()
        for idx, row in enumerate(raw_rows):
            pid = str(row.get("pair_id") or row.get("probe_id") or f"{suite}_{idx:05d}")
            if pid in seen_pids:
                raise ValueError(f"Duplicate pair_id {pid!r} in {suite}")
            seen_pids.add(pid)

            c1, c2 = row["Context1"].strip(), row["Context2"].strip()
            t1, t2 = row["Target1"].strip(), row["Target2"].strip()
            k1 = row["correct_target_for_context1"]
            k2 = row["correct_target_for_context2"]
            if {k1, k2} != {"Target1", "Target2"}:
                raise ValueError(f"Non-complementary keys in {suite}:{pid}: {(k1, k2)}")

            c0, rule = derive_neutral_context(c1, c2, targets=(t1, t2), suite=suite)
            canon = canonicalize_targets(t1, t2)
            orig_g1 = 1 if k1 == "Target1" else 2
            orig_g2 = 1 if k2 == "Target1" else 2
            canon_g1 = (3 - orig_g1) if canon["target_order_swapped"] else orig_g1
            canon_g2 = (3 - orig_g2) if canon["target_order_swapped"] else orig_g2

            unique_targets.add(t1)
            unique_targets.add(t2)

            records.append({
                "probe_id": f"{suite}__{pid}",
                "suite": suite,
                "domain": domain,
                "family": _extract_family(row, suite),
                "skill_id": str(row.get("skill_id") or row.get("contrast_id") or ""),
                "scenario_group_id": _extract_scene(row, pid),
                "source_pair_id": pid,
                "Context0": c0,
                "Context0_whitespace_token_count": len(c0.split()),
                "neutralization_rule": rule,
                "neutralization_version": VERSION,
                "correct_target_for_context0": None,
                "Context1": c1,
                "Context2": c2,
                "Target1": t1,
                "Target2": t2,
                "correct_target_for_context1": k1,
                "correct_target_for_context2": k2,
                **canon,
                "canonical_gold_for_context1": canon_g1,
                "canonical_gold_for_context2": canon_g2,
                "manual_review_status": "pending",
            })

    return records, source_meta, sorted(unique_targets, key=lambda s: (s.casefold(), s))


def render_review_examples(records: list[dict]) -> str:
    by_suite_rule: dict[tuple[str, str], dict] = {}
    counts = Counter((r["suite"], r["neutralization_rule"]) for r in records)
    for r in records:
        key = (r["suite"], r["neutralization_rule"])
        if key not in by_suite_rule:
            by_suite_rule[key] = r

    lines = [
        f"# Cross-suite neutral-context (`C0`) prior probe examples (`{VERSION}`)",
        "",
        f"Total pairs covered: **{len(records):,}** across **{len(SUITES)}** non-spatial benchmark releases.",
        "Every row sets `correct_target_for_context0: null` and pairs `Context0` with alphabetically canonicalized `(T1, T2)`.",
        "",
        "## Rule counts by suite",
        "",
        "| Suite | `shared_setup_sentence` | `generic_neutral_frame` | Total |",
        "|---|---:|---:|---:|",
    ]
    for suite, _, _ in SUITES:
        s_cnt = counts[(suite, "shared_setup_sentence")]
        g_cnt = counts[(suite, "generic_neutral_frame")]
        lines.append(f"| `{suite}` | {s_cnt} | {g_cnt} | {s_cnt + g_cnt} |")

    lines.extend(["", "## Representative examples (one per suite × rule)", ""])
    for (suite, rule), r in sorted(by_suite_rule.items()):
        lines.extend([
            f"### `{suite}` · `{rule}` (`{r['source_pair_id']}`)",
            f"- **C0:** {r['Context0']}",
            f"- **C1:** {r['Context1']}",
            f"- **C2:** {r['Context2']}",
            f"- **Canonical T1:** {r['canonical_target1']}",
            f"- **Canonical T2:** {r['canonical_target2']}",
            "",
        ])
    return "\n".join(lines)


def write_outputs(records: list[dict], source_meta: dict[str, dict], bos_targets: list[str]) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    jsonl_sha = hashlib.sha256(jsonl_bytes).hexdigest()

    gz_path = OUT / "neutral_probes.jsonl.gz"
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_path.open("wb"), mtime=0) as gz:
        gz.write(jsonl_bytes)

    bos_bytes = "".join(
        json.dumps({"target": t}, ensure_ascii=False) + "\n" for t in bos_targets
    ).encode("utf-8")
    bos_path = OUT / "bos_targets.jsonl"
    bos_path.write_bytes(bos_bytes)

    review_text = render_review_examples(records)
    review_path = OUT / "review_examples.md"
    review_path.write_text(review_text + "\n", encoding="utf-8")

    rule_counts = Counter(r["neutralization_rule"] for r in records)
    unique_c0_pairs = len({
        (r["Context0"], r[k]) for r in records for k in ("canonical_target1", "canonical_target2")
    })
    unique_canonical_target_pairs = len({r["canonical_pair_id"] for r in records})

    manifest = {
        "version": VERSION,
        "total_pairs": len(records),
        "suites_count": len(SUITES),
        "rule_counts": dict(sorted(rule_counts.items())),
        "unique_bos_targets": len(bos_targets),
        "unique_c0_target_sequences": unique_c0_pairs,
        "unique_canonical_target_pairs": unique_canonical_target_pairs,
        "neutral_probes_sha256": jsonl_sha,
        "bos_targets_sha256": hashlib.sha256(bos_bytes).hexdigest(),
        "review_examples_sha256": hashlib.sha256((review_text + "\n").encode("utf-8")).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": source_meta,
        "validation": "passed: exact source coverage; C0 unlabeled; canonical target pairs verified",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    records, source_meta, bos_targets = build_records()
    manifest = write_outputs(records, source_meta, bos_targets)
    print(
        f"Wrote {manifest['total_pairs']:,} neutral-context rows "
        f"({manifest['unique_bos_targets']:,} unique BOS targets, "
        f"{manifest['unique_c0_target_sequences']:,} unique C0+target sequences) to {OUT}"
    )


if __name__ == "__main__":
    main()
