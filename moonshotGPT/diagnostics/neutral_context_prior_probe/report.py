"""Score and summarize cross-suite C0 neutral-context and BOS-only answer priors.

Consumes saved per-(context, target) log-likelihood records (`mean` and `sum`
log-likelihoods) without running model inference, and computes canonicalized
pairwise prior gaps:
    b0_sum  = log P(canonical_T1 | C0) - log P(canonical_T2 | C0)
    b0_mean = mean_logp(canonical_T1 | C0) - mean_logp(canonical_T2 | C0)

For BOS-only priors, pass context="" in the scores JSONL and use `--mode bos_only`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PROBES = ROOT / "generated/neutral_probes.jsonl.gz"
DEFAULT_MANIFEST = ROOT / "generated/manifest.json"


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value)) if value >= 0 else math.exp(value) / (1.0 + math.exp(value))


def load_probes(path: Path = DEFAULT_PROBES) -> tuple[list[dict], str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            blob = stream.read()
    else:
        blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
    return rows, digest


def load_sequence_scores(path: Path) -> dict[tuple[str, str], dict]:
    """Load JSONL records with {context, target, mean, sum, count}."""
    lookup: dict[tuple[str, str], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["context"], r["target"])
        for field in ("mean", "sum"):
            val = r[field]
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Nonfinite {field} likelihood for {key!r}")
        if key in lookup:
            raise ValueError(f"Duplicate score entry for {key!r}")
        lookup[key] = {
            "mean": float(r["mean"]),
            "sum": float(r["sum"]),
            "count": int(r["count"]),
        }
    return lookup


def score_priors(
    probes: list[dict],
    seq_scores: dict[tuple[str, str], dict],
    *,
    mode: str = "neutral_c0",
) -> dict:
    """Compute canonicalized prior gaps across suites and families."""
    if mode not in ("neutral_c0", "bos_only"):
        raise ValueError(f"Unsupported mode {mode!r}")

    enriched: list[dict] = []
    for row in probes:
        ctx = "" if mode == "bos_only" else row["Context0"]
        t1 = row["canonical_target1"]
        t2 = row["canonical_target2"]
        if (ctx, t1) not in seq_scores or (ctx, t2) not in seq_scores:
            raise KeyError(f"Missing likelihood for ({ctx!r}, {t1!r}/{t2!r}) in {row['probe_id']}")
        s1 = seq_scores[(ctx, t1)]
        s2 = seq_scores[(ctx, t2)]

        item = {
            "probe_id": row["probe_id"],
            "suite": row["suite"],
            "domain": row["domain"],
            "family": row["family"],
            "neutralization_rule": "bos_only" if mode == "bos_only" else row["neutralization_rule"],
            "canonical_pair_id": row["canonical_pair_id"],
            "canonical_target1": t1,
            "canonical_target2": t2,
            "tokens1": s1["count"],
            "tokens2": s2["count"],
            "token_diff": s1["count"] - s2["count"],
            "canonical_gold_for_context1": row["canonical_gold_for_context1"],
            "canonical_gold_for_context2": row["canonical_gold_for_context2"],
        }
        for reduction in ("mean", "sum"):
            v1, v2 = s1[reduction], s2[reduction]
            gap = v1 - v2
            choice = 0 if gap == 0 else (1 if gap > 0 else 2)
            # Against the original pair (C1->g1, C2->g2), a context-blind prior picks the same
            # target on both contexts, so pair accuracy is 0.5 whenever choice != 0 (0.0 on tie),
            # unless we inspect per-context directional bias (choice == g1).
            item[f"{reduction}_prior1"] = v1
            item[f"{reduction}_prior2"] = v2
            item[f"{reduction}_gap_t1_minus_t2"] = gap
            item[f"{reduction}_abs_gap"] = abs(gap)
            item[f"{reduction}_choice"] = choice
            item[f"{reduction}_normalized_t1_share"] = sigmoid(gap)
            item[f"{reduction}_matches_c1_gold"] = int(choice != 0 and choice == row["canonical_gold_for_context1"])
            item[f"{reduction}_matches_c2_gold"] = int(choice != 0 and choice == row["canonical_gold_for_context2"])
        enriched.append(item)

    def _agg(rows: list[dict], reduction: str) -> dict:
        n = len(rows)
        t1_wins = sum(r[f"{reduction}_choice"] == 1 for r in rows)
        t2_wins = sum(r[f"{reduction}_choice"] == 2 for r in rows)
        ties = sum(r[f"{reduction}_choice"] == 0 for r in rows)
        c1_hits = sum(r[f"{reduction}_matches_c1_gold"] for r in rows)
        c2_hits = sum(r[f"{reduction}_matches_c2_gold"] for r in rows)
        return {
            "pairs": n,
            "unique_canonical_target_pairs": len({r["canonical_pair_id"] for r in rows}),
            "mean_prior1": sum(r[f"{reduction}_prior1"] for r in rows) / n,
            "mean_prior2": sum(r[f"{reduction}_prior2"] for r in rows) / n,
            "mean_gap_t1_minus_t2": sum(r[f"{reduction}_gap_t1_minus_t2"] for r in rows) / n,
            "mean_abs_gap": sum(r[f"{reduction}_abs_gap"] for r in rows) / n,
            "t1_win_rate": t1_wins / n,
            "t2_win_rate": t2_wins / n,
            "tie_rate": ties / n,
            "mean_normalized_t1_share": sum(r[f"{reduction}_normalized_t1_share"] for r in rows) / n,
            "prior_only_pair_accuracy": (c1_hits + c2_hits) / (2 * n),
            "c1_gold_prior_alignment": c1_hits / n,
            "c2_gold_prior_alignment": c2_hits / n,
        }

    by_suite: dict[str, list[dict]] = defaultdict(list)
    by_family: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in enriched:
        by_suite[item["suite"]].append(item)
        by_family[(item["suite"], item["family"])].append(item)

    suite_summary = {
        suite: {red: _agg(rs, red) for red in ("mean", "sum")}
        for suite, rs in sorted(by_suite.items())
    }
    family_summary = {
        f"{suite}/{fam}": {red: _agg(rs, red) for red in ("mean", "sum")}
        for (suite, fam), rs in sorted(by_family.items())
    }
    overall = {red: _agg(enriched, red) for red in ("mean", "sum")} if enriched else {}

    return {
        "mode": mode,
        "overall": overall,
        "by_suite": suite_summary,
        "by_family": family_summary,
        "pairs": enriched,
    }


def write_report(result: dict, out_dir: Path, *, provenance: dict | None = None) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already exists at {out_dir}")
    out_dir.mkdir(parents=True)

    summary = {
        "mode": result["mode"],
        "provenance": provenance or {},
        "overall": result["overall"],
        "by_suite": result["by_suite"],
        "by_family": result["by_family"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Suite-level CSV
    suite_rows = []
    for suite, reds in result["by_suite"].items():
        row = {"suite": suite}
        for red, stats in reds.items():
            for k, v in stats.items():
                row[f"{red}_{k}"] = v
        suite_rows.append(row)
    if suite_rows:
        with (out_dir / "suite_priors.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(suite_rows[0].keys()))
            w.writeheader()
            w.writerows(suite_rows)

    # Per-pair CSV
    if result["pairs"]:
        with (out_dir / "pair_priors.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(result["pairs"][0].keys()))
            w.writeheader()
            w.writerows(result["pairs"])

    # Markdown report
    lines = [
        f"# Cross-suite answer-prior report (`{result['mode']}`)",
        "",
        "Canonical T1 is alphabetically earlier than canonical T2 (`b0 = log P(T1 | C0) - log P(T2 | C0)`).",
        "Report `mean_abs_gap` alongside signed `mean_gap` so opposing preferences do not cancel.",
        "",
        "| Suite | Pairs | Mean `b0` (nats/tok) | Mean `|b0|` (nats/tok) | T1 win % | Tie % | C1-gold align % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, reds in result["by_suite"].items():
        m = reds["mean"]
        lines.append(
            f"| `{suite}` | {m['pairs']} | {m['mean_gap_t1_minus_t2']:+.4f} | "
            f"{m['mean_abs_gap']:.4f} | {100*m['t1_win_rate']:.1f}% | "
            f"{100*m['tie_rate']:.1f}% | {100*m['c1_gold_prior_alignment']:.1f}% |"
        )
    if result["overall"]:
        m = result["overall"]["mean"]
        lines.append(
            f"| **Overall** | **{m['pairs']}** | **{m['mean_gap_t1_minus_t2']:+.4f}** | "
            f"**{m['mean_abs_gap']:.4f}** | **{100*m['t1_win_rate']:.1f}%** | "
            f"**{100*m['tie_rate']:.1f}%** | **{100*m['c1_gold_prior_alignment']:.1f}%** |"
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", required=True, type=Path, help="JSONL of {context, target, mean, sum, count}")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p.add_argument("--mode", choices=("neutral_c0", "bos_only"), default="neutral_c0")
    p.add_argument("--suite", nargs="+", help="Optional subset of suites to score")
    args = p.parse_args()

    probes, probes_sha = load_probes(args.probes)
    if args.suite:
        keep = set(args.suite)
        probes = [r for r in probes if r["suite"] in keep]
        if not probes:
            raise ValueError(f"No probes matched suites {sorted(keep)}")
    seq_scores = load_sequence_scores(args.scores)
    res = score_priors(probes, seq_scores, mode=args.mode)
    write_report(
        res,
        args.output_dir,
        provenance={
            "probes_path": str(args.probes),
            "probes_sha256": probes_sha,
            "scores_path": str(args.scores),
            "scores_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        },
    )
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
