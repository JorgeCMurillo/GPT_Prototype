#!/usr/bin/env python3
"""Summarize full EWoK completion choice for the eight trained Qwen3 checkpoints."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.ewok_data import load_ewok_df

NEW = ROOT / "runs/evaluation/full_ewok_qwen3_359m_20261002"
EXISTING = ROOT / "runs/evaluation/full_ewok_778m_20260928"
OUTPUT = ROOT / "runs/evaluation/full_ewok_qwen3_completion_20261002"
MODELS = (
    ("359M ClimbMix 10B", NEW / "climbmix_10b"),
    ("359M ClimbMix 10B, Muon LR .01", NEW / "climbmix_10b_muon_lr_0.01"),
    ("359M ClimbMix 10B, Muon LR .04", NEW / "climbmix_10b_muon_lr_0.04"),
    ("359M FineWeb raw 10B", NEW / "fineweb_raw_10b"),
    ("778M ClimbMix 10B", EXISTING / "climbmix_10b"),
    ("778M ClimbMix 20B", EXISTING / "climbmix_20b"),
    ("778M FineWeb-Edu sample 10B", EXISTING / "finewebedu_10b"),
    ("778M FineWeb-Edu 20B", EXISTING / "finewebedu_20b"),
)
SCORE_KEYS = (
    "S11_logp_T1_given_C1",
    "S12_logp_T2_given_C1",
    "S22_logp_T2_given_C2",
    "S21_logp_T1_given_C2",
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def scored_lengths(df, tokenizer) -> np.ndarray:
    lengths = []
    for row in df.itertuples(index=False):
        pairs = (
            (row.Context1, row.Target1),
            (row.Context1, row.Target2),
            (row.Context2, row.Target2),
            (row.Context2, row.Target1),
        )
        lengths.append([
            len(tokenizer.encode(context + " " + target, add_special_tokens=False))
            - len(tokenizer.encode(context, add_special_tokens=False))
            for context, target in pairs
        ])
    result = np.asarray(lengths, dtype=np.int64)
    if (result <= 0).any():
        raise ValueError("Encountered an empty scored target")
    return result


def score_summary(scores: np.ndarray, domains: np.ndarray) -> tuple[dict, dict]:
    s11, s12, s22, s21 = scores.T
    official = s11 > s12
    symmetric = s22 > s21
    context_official = s11 > s21
    context_symmetric = s22 > s12
    per_domain = {}
    for domain in sorted(set(domains)):
        mask = domains == domain
        acc1 = float(official[mask].mean())
        acc2 = float(symmetric[mask].mean())
        per_domain[domain] = {
            "n": int(mask.sum()),
            "official": acc1,
            "symmetric": acc2,
            "balanced": (acc1 + acc2) / 2,
        }
    official_macro = float(np.mean([d["official"] for d in per_domain.values()]))
    symmetric_macro = float(np.mean([d["symmetric"] for d in per_domain.values()]))
    summary = {
        "macro_official": official_macro,
        "macro_symmetric": symmetric_macro,
        "macro_balanced": (official_macro + symmetric_macro) / 2,
        "item_official": float(official.mean()),
        "item_symmetric": float(symmetric.mean()),
        "item_balanced": float((official.mean() + symmetric.mean()) / 2),
        "by_domain": per_domain,
    }
    decisions = {
        "official": official,
        "symmetric": symmetric,
        "context_official": context_official,
        "context_symmetric": context_symmetric,
        "combined": (s11 - s12 + s22 - s21) > 0,
    }
    return summary, decisions


def main() -> None:
    df, dataset_path = load_ewok_df("full")
    if len(df) != 4374 or df["Domain"].nunique() != 11:
        raise ValueError("Expected 4,374 full EWoK items across 11 domains")
    first_metrics = json.loads((MODELS[0][1] / "metrics.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(first_metrics["checkpoint"], local_files_only=True)
    reference_tokenizer_hash = hashlib.sha256(
        (Path(first_metrics["checkpoint"]) / "tokenizer.json").read_bytes()
    ).hexdigest()
    lengths = scored_lengths(df, tokenizer)
    if not (np.array_equal(lengths[:, 0], lengths[:, 3]) and np.array_equal(lengths[:, 1], lengths[:, 2])):
        raise ValueError("Fixed-target token counts differ across contexts")
    domains = df["Domain"].astype(str).to_numpy()
    unequal = lengths[:, 0] != lengths[:, 1]
    target1_shorter = lengths[:, 0] < lengths[:, 1]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = []

    for name, source_dir in MODELS:
        metrics = json.loads((source_dir / "metrics.json").read_text(encoding="utf-8"))
        if metrics["score_reduction"] != "mean" or metrics["n_items"] != len(df):
            raise ValueError(f"Incompatible evaluation: {source_dir}")
        tokenizer_hash = hashlib.sha256(
            (Path(metrics["checkpoint"]) / "tokenizer.json").read_bytes()
        ).hexdigest()
        if tokenizer_hash != reference_tokenizer_hash:
            raise ValueError(f"Tokenizer differs from the reference checkpoint: {name}")
        rows = sorted(read_jsonl(source_dir / "items.jsonl"), key=lambda row: row["row_index"])
        if len(rows) != len(df) or any(row["row_index"] != i or row["domain"] != domains[i]
                                       for i, row in enumerate(rows)):
            raise ValueError(f"Item order or domain mismatch: {source_dir}")
        if any(row["score_reduction"] != "mean" for row in rows):
            raise ValueError(f"Expected mean per-item scores: {source_dir}")
        mean_scores = np.asarray([[row[key] for key in SCORE_KEYS] for row in rows], dtype=np.float64)
        sum_scores = mean_scores * lengths
        mean_summary, mean_decisions = score_summary(mean_scores, domains)
        sum_summary, sum_decisions = score_summary(sum_scores, domains)

        # The saved per-domain values provide an independent alignment check. Existing
        # files have an incorrect completion "average" tuple, so compare domains only.
        for domain, scored in mean_summary["by_domain"].items():
            saved = metrics["completion_choice_by_domain"][domain]
            if not np.allclose(saved, [scored["official"], scored["symmetric"]], atol=1e-12):
                raise ValueError(f"Saved completion metric mismatch: {name}, {domain}")

        if (mean_scores[:, 0] == mean_scores[:, 1]).any() or (mean_scores[:, 2] == mean_scores[:, 3]).any():
            raise ValueError(f"Completion tie in mean scores: {name}")
        if (sum_scores[:, 0] == sum_scores[:, 1]).any() or (sum_scores[:, 2] == sum_scores[:, 3]).any():
            raise ValueError(f"Completion tie in sum scores: {name}")

        def shorter_fraction(decisions: dict) -> float:
            shorter_c1 = np.where(target1_shorter, decisions["official"], ~decisions["official"])
            shorter_c2 = np.where(target1_shorter, ~decisions["symmetric"], decisions["symmetric"])
            return float((shorter_c1[unequal].mean() + shorter_c2[unequal].mean()) / 2)

        completion_flips = int(np.count_nonzero(mean_decisions["official"] != sum_decisions["official"])
                               + np.count_nonzero(mean_decisions["symmetric"] != sum_decisions["symmetric"]))
        context_flips = int(np.count_nonzero(mean_decisions["context_official"] != sum_decisions["context_official"])
                            + np.count_nonzero(mean_decisions["context_symmetric"] != sum_decisions["context_symmetric"]))
        combined_flips = int(np.count_nonzero(mean_decisions["combined"] != sum_decisions["combined"]))
        derived_rows = []
        for i in range(len(df)):
            derived_rows.append({
                "row_index": i,
                "domain": domains[i],
                "target1_tokens": int(lengths[i, 0]),
                "target2_tokens": int(lengths[i, 1]),
                "sum_S11_logp_T1_given_C1": float(sum_scores[i, 0]),
                "sum_S12_logp_T2_given_C1": float(sum_scores[i, 1]),
                "sum_S22_logp_T2_given_C2": float(sum_scores[i, 2]),
                "sum_S21_logp_T1_given_C2": float(sum_scores[i, 3]),
                "mean_correct_official": bool(mean_decisions["official"][i]),
                "mean_correct_symmetric": bool(mean_decisions["symmetric"][i]),
                "sum_correct_official": bool(sum_decisions["official"][i]),
                "sum_correct_symmetric": bool(sum_decisions["symmetric"][i]),
            })
        key = source_dir.name
        if "359M" in name:
            key = "359m_" + key
        else:
            key = "778m_" + key
        write_jsonl(OUTPUT / f"{key}_completion_items.jsonl", derived_rows)
        results.append({
            "name": name,
            "checkpoint": metrics["checkpoint"],
            "source_items": str(source_dir / "items.jsonl"),
            "derived_items": str(OUTPUT / f"{key}_completion_items.jsonl"),
            "mean": mean_summary,
            "sum": sum_summary,
            "shorter_preference_mean": shorter_fraction(mean_decisions),
            "shorter_preference_sum": shorter_fraction(sum_decisions),
            "completion_decision_flips": completion_flips,
            "context_decision_flips": context_flips,
            "combined_decision_flips": combined_flips,
        })
        print(f"{name}: mean={mean_summary['macro_balanced']:.4f} "
              f"sum={sum_summary['macro_balanced']:.4f} flips={completion_flips}", flush=True)

    payload = {
        "dataset": str(dataset_path),
        "n_items": len(df),
        "n_domains": len(set(domains)),
        "n_unequal_target_lengths": int(unequal.sum()),
        "n_target1_shorter": int(target1_shorter.sum()),
        "n_target2_shorter": int((lengths[:, 1] < lengths[:, 0]).sum()),
        "tokenizer_sha256": reference_tokenizer_hash,
        "method": "Full EWoK BabyLM completion choice; sum reconstructed as saved mean times exact scored token count",
        "models": results,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pct = lambda x: f"{100*x:.1f}%"
    lines = [
        "# Full EWoK completion choice: trained Qwen3 checkpoints",
        "",
        "All eight completed checkpoints were evaluated on the same 4,374-item, 11-domain EWoK test set.",
        "The four 359M checkpoints were newly scored in float32; the four 778M checkpoints reuse saved float32 full-set item scores.",
        "Each forward pass produced mean conditional token log likelihood. Sum scores were reconstructed as mean × the exact number of scored tokens.",
        "Completion choice compares Target1 with Target2 under Context1 (official) and Target2 with Target1 under Context2 (symmetric).",
        "The macro balanced score averages the official and symmetric accuracies within each domain, then averages the 11 domains.",
        "",
        "| Model | Mean official | Mean symmetric | Mean balanced | Sum official | Sum symmetric | Sum balanced |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        m, s = result["mean"], result["sum"]
        lines.append(f"| {result['name']} | {pct(m['macro_official'])} | {pct(m['macro_symmetric'])} | "
                     f"{pct(m['macro_balanced'])} | {pct(s['macro_official'])} | "
                     f"{pct(s['macro_symmetric'])} | {pct(s['macro_balanced'])} |")
    lines += [
        "",
        f"Target token counts differ on {int(unequal.sum()):,} of {len(df):,} items. "
        f"Target1 is shorter on {int(target1_shorter.sum()):,}; Target2 is shorter on "
        f"{int((lengths[:, 1] < lengths[:, 0]).sum()):,}.",
        "",
        "| Model | Shorter chosen: mean | Shorter chosen: sum | Completion decisions changed | Context decisions changed |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(f"| {result['name']} | {pct(result['shorter_preference_mean'])} | "
                     f"{pct(result['shorter_preference_sum'])} | "
                     f"{result['completion_decision_flips']:,} / {2*len(df):,} | "
                     f"{result['context_decision_flips']:,} / {2*len(df):,} |")
    lines += [
        "",
        "The official EWoK context-sensitivity decisions are identical under sum and mean because each fixed target has the same scored token count under both contexts. The combined-margin diagnostic can change because it weights the two targets differently.",
        "The pre-existing `completion_choice_by_domain.average` in the saved mean metrics repeats the official score in its symmetric slot. All completion macro values above were recalculated from the per-item scores; the evaluator has been corrected for future runs.",
        "Mean's observed preference for longer targets is an association on these items; target content and length vary together. The shift toward shorter targets when changing only the reduction is attributable to the sum rule.",
        "",
        "Detailed per-model metrics are in `summary.json`. Derived completion decisions are in the adjacent `*_completion_items.jsonl` files; original four-score records remain in the source item files.",
    ]
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
