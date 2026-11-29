#!/usr/bin/env python3
"""Compare recorded 778M shape-sweep metrics with the original FineWeb-Edu run."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics


REPO = Path(__file__).resolve().parents[1]


def load(path: Path):
    return json.loads(path.read_text())


def summarize_ewok(record: dict) -> dict:
    result = {}
    for name, key in (("completion_choice", "eval_full"),
                      ("context_sensitivity", "eval_context_sensitivity_full")):
        by_domain = {domain: statistics.mean(values) for domain, values in record[key].items()
                     if domain != "average"}
        assert len(by_domain) == 11
        # Recompute the macro: historical saved `average` pairs sometimes
        # duplicate the official orientation instead of averaging both views.
        result[name] = {"macro": statistics.mean(by_domain.values()), "by_domain": by_domain}
    result["items_per_domain"] = {domain: data["n"]
                                  for domain, data in record["eval_margin_stats"].items()
                                  if domain != "average"}
    assert len(result["items_per_domain"]) == 11
    assert all(n == 100 for n in result["items_per_domain"].values())
    return result


def read_run(path: Path, completion: Path | None) -> dict:
    config = load(path / "run_config.json")
    validation = {}
    recent_steps = deque(maxlen=1000)
    last_step = None
    with (path / "scalars.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("type") == "val_loss":
                validation[record["step"]] = record["val_loss"]
            elif record.get("type") == "scalars":
                last_step = record
                recent_steps.append(record)
    benchmarks = {}
    for record in load(path / "step_metrics.json"):
        row = benchmarks.setdefault(record["step"], {})
        if "core" in record:
            core = record["core"]
            assert core["num_tasks"] == 22 and core["max_per_task"] == 500
            row["core"] = {"aggregate": core["core_metric"], "tasks": core["results"]}
        if "eval_official" in record:
            row["ewok_fast"] = summarize_ewok(record)
    assert last_step is not None
    latest_validation = max(validation)
    start = datetime.fromisoformat(config["created_at"])
    if completion and completion.exists():
        finish = datetime.fromisoformat(load(completion)["completed_at"])
        start = start.replace(tzinfo=finish.tzinfo)
        complete = True
    elif config["config"]["max_train_steps"] == last_step["step"]:
        # Original run predates queue receipts; use the last benchmark timestamp.
        finish = max(datetime.fromisoformat(r["timestamp"])
                     for r in load(path / "step_metrics.json"))
        complete = True
    else:
        finish = datetime.fromisoformat(last_step["timestamp"])
        complete = False
    return {
        "run_dir": str(path), "config": config["config"], "complete": complete,
        "last_training_step": last_step["step"], "training_tokens": last_step["tokens_seen_global_approx"],
        "last_validation_step": latest_validation,
        "last_validation_loss": validation[latest_validation],
        "last_validation_perplexity": math.exp(validation[latest_validation]),
        "wall_hours": (finish - start).total_seconds() / 3600,
        "recent_median_step_seconds": statistics.median(r["step_wall_ms"] for r in recent_steps) / 1000,
        "validation_curve": [{"step": step, "tokens": step * 491520, "loss": loss}
                             for step, loss in sorted(validation.items())],
        "benchmarks": benchmarks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "runs/research/bos_aligned_proto/"
                        "qwen3_778m_finewebedu20b_shape_sweep_20261125")
    options = parser.parse_args()
    root = options.root.resolve()
    manifest = load(root / "manifest.json")
    paths = {"original": Path(manifest["baseline_run_config"]).parent}
    paths.update({name: next((root / name / "production/runs").glob("*/run_config.json")).parent
                  for name in ("wider", "deeper")})
    results = {name: read_run(path, root / name / "production/complete.json")
               for name, path in paths.items()}
    reference = results["original"]["config"]
    changed_fields = {"experiments_dir", "n_layer", "n_embd", "n_head",
                      "qwen_intermediate_size", "qwen_num_key_value_heads"}
    for name in ("wider", "deeper"):
        actual = results[name]["config"]
        differences = {k: [reference[k], actual[k]] for k in reference
                       if reference[k] != actual[k] and k not in changed_fields}
        assert not differences, differences
    shared_benchmark_steps = set.intersection(*(set(r["benchmarks"]) for r in results.values()))
    latest_shared = max(step for step in shared_benchmark_steps
                        if all("core" in r["benchmarks"][step] and "ewok_fast" in r["benchmarks"][step]
                               for r in results.values()))
    shared_validation = set.intersection(*({r["step"] for r in m["validation_curve"]}
                                           for m in results.values()))
    latest_shared_validation = max(shared_validation)
    comparison = {
        "method": "Recorded training-time evaluations; equal token batch and 20B cosine schedule; one seed per shape.",
        "ewok_method": "Fast subset, 100 items per domain; mean token log likelihood; average both orientations, then macro across domains.",
        "core_method": "22-task centered CORE aggregate, maximum 500 examples/task; aggregate is not raw accuracy.",
        "latest_shared_benchmark_step": latest_shared,
        "latest_shared_validation_step": latest_shared_validation,
        "runs": results,
    }
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    (output / "performance_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/qwen_shape_mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    colors = {"original": "#335caa", "wider": "#dc7528", "deeper": "#29936b"}
    labels = {"original": "Original: 36 × 1280", "wider": "Wider: 25 × 1536",
              "deeper": "Deeper: 57 × 1024 (interrupted)"}
    for name, result in results.items():
        curve = [r for r in result["validation_curve"] if r["tokens"] >= 0.5e9]
        axes[0].plot([r["tokens"] / 1e9 for r in curve], [r["loss"] for r in curve],
                     color=colors[name], label=labels[name], linewidth=1.8)
        core = sorted((s * 491520 / 1e9, b["core"]["aggregate"])
                      for s, b in result["benchmarks"].items() if "core" in b)
        axes[1].plot([r[0] for r in core], [r[1] for r in core], color=colors[name], linewidth=1.6)
    axes[0].set(title="Held-out validation loss (lower is better)", ylabel="Cross entropy, nats/token")
    axes[1].set(title="CORE aggregate (higher is better)", ylabel="Centered 22-task score")
    for ax in axes:
        ax.set_xlabel("Training tokens (billions)")
        ax.set_xlim(0, 20.1)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Qwen3 ~778M: FineWeb-Edu shape comparison · seed 42", fontsize=12)
    fig.savefig(output / "learning_curves.png", dpi=180)
    fig.savefig(output / "learning_curves.pdf")
    plt.close(fig)
    print("Saved", output / "performance_comparison.json", flush=True)
    print("Saved", output / "learning_curves.png", flush=True)
    for name, result in results.items():
        step = max(result["benchmarks"])
        print(name, {"complete": result["complete"], "tokens_B": result["training_tokens"] / 1e9,
                     "validation_loss": result["last_validation_loss"], "wall_hours": result["wall_hours"],
                     "latest_benchmark_step": step, "CORE": result["benchmarks"][step]["core"]["aggregate"]}, flush=True)


if __name__ == "__main__":
    main()
