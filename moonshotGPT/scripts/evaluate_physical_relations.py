#!/usr/bin/env python3
"""Evaluate a local causal LM on the custom physical-relations pairs."""
import argparse
import hashlib
import importlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation import precision

from data.physical_relations_pilot import report


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def likelihood_records(rows, scores):
    combinations = ((1, 1), (1, 2), (2, 1), (2, 2))
    return [
        dict(
            pair_id=row["pair_id"],
            score_reduction="mean",
            **{
                field: scores[row[f"Context{c}"], row[f"Target{t}"]]["mean"]
                for (c, t), field in zip(combinations, report.SCORE_FIELDS)
            },
        )
        for row in rows
    ]


def verified_input(category):
    """Verify the frozen release before applying the counterbalancing edits."""
    rows, weights, pair_bytes = report.load_base_dataset(category)
    generate = importlib.import_module("data.physical_relations_pilot." + report.EVALUATION_DATASETS[category])
    manifest_bytes = (generate.OUT / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    pair_hash = hashlib.sha256(pair_bytes).hexdigest()
    generator_bytes = Path(generate.__file__).read_bytes()
    if manifest["pairs_sha256"] != pair_hash or manifest["pairs"] != len(rows):
        raise ValueError("Benchmark pairs do not match their manifest")
    if manifest["generator_sha256"] != hashlib.sha256(generator_bytes).hexdigest():
        raise ValueError("Benchmark generator does not match its manifest")

    if category == "fit_mention_order":
        return rows, weights, pair_bytes, manifest_bytes, generator_bytes, {}
    from evaluation import mention_order
    sources = {
        "source_manifest.json": manifest_bytes,
        "source_pairs.jsonl": pair_bytes,
        "mention_order.py": Path(mention_order.__file__).read_bytes(),
        "physical_relations.csv": mention_order.control_path("physical_relations").read_bytes(),
    }
    rows, weights, pair_bytes = mention_order.expand(
        "physical_relations", (rows, weights, pair_bytes),
        report.hierarchical_weights, full=False,
    )
    active = dict(version=manifest["version"] + "+" + mention_order.RELEASE,
                  pairs=len(rows), pairs_sha256=hashlib.sha256(pair_bytes).hexdigest(),
                  source_hashes={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()})
    return rows, weights, pair_bytes, (json.dumps(active, indent=2) + "\n").encode(), generator_bytes, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--category", choices=tuple(report.EVALUATION_DATASETS), default="fit")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size <= 0 or not args.model.is_dir():
        parser.error("Provide a local model directory and a positive batch size")
    if args.out_dir.exists():
        parser.error("Output directory already exists; choose a new run directory")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import evaluation.ewok as shared

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run with GPU access or specify --device cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rows, weights, pair_bytes, manifest_bytes, generator_bytes, sources = verified_input(args.category)
    manifest = json.loads(manifest_bytes)
    pair_hash = hashlib.sha256(pair_bytes).hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    bos_id = shared.resolve_bos_token_id(tokenizer)
    keys = list(dict.fromkeys(
        (row[f"Context{c}"], row[f"Target{t}"])
        for row in rows for c in (1, 2) for t in (1, 2)
    ))
    boundaries = {}
    for context, target in keys:
        prefix = tokenizer.encode(context, add_special_tokens=False)
        joint = tokenizer.encode(context + " " + target, add_special_tokens=False)
        if joint[:len(prefix)] != prefix or len(joint) <= len(prefix):
            raise ValueError("Context/target boundary changes under token concatenation")
        boundaries[context, target] = (prefix, joint)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    snapshots = {
        **sources,
        "input_pairs.jsonl": pair_bytes,
        "input_manifest.json": manifest_bytes,
        "input_generator.py": generator_bytes,
        "evaluator.py": Path(__file__).read_bytes(),
        "benchmark_reporter.py": Path(report.__file__).read_bytes(),
        "precision.py": Path(precision.__file__).read_bytes(),
        "shared_likelihood_evaluator.py": Path(shared.__file__).read_bytes(),
    }
    for name, payload in snapshots.items():
        (out / name).write_bytes(payload)
    tokenizer_files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt", "special_tokens_map.json", "model.safetensors"):
        path = args.model / name
        if path.is_file():
            tokenizer_files[name] = dict(resolved_path=str(path.resolve()), bytes=path.stat().st_size)
            if name != "model.safetensors":
                tokenizer_files[name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = dict(
        status="running", model_id=args.model_id or str(args.model),
        model_path=str(args.model.resolve()), revision=args.revision,
        created_utc=datetime.now(timezone.utc).isoformat(), category=args.category,
        benchmark_version=manifest["version"], pairs=len(rows),
        pair_sha256=pair_hash, unique_sequences=len(keys),
        device=args.device, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        **precision.metadata(args), attention="eager", tf32=False, batch_size=args.batch_size,
        torch=torch.__version__, transformers=transformers.__version__,
        tokenizer_class=type(tokenizer).__name__, bos_token_id=bos_id,
        scoring_method=report.DEFAULT_SCORING_METHOD, score_reduction="mean",
        likelihood_convention="BOS + context + space + target; full target tokens; no PMI or chat template",
        checkpoint_files=tokenizer_files,
        source_sha256={name: hashlib.sha256(data).hexdigest() for name, data in snapshots.items()},
    )
    write_json(out / "run_metadata.json", metadata)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False,
        torch_dtype=precision.weight_dtype(args), attn_implementation="eager"
    ).to(args.device).eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
    model.config.to_json_file(out / "model_config.json")
    write_json(out / "run_metadata.json", metadata)
    print(f"Loaded {metadata['parameter_count']:,} parameters; scoring {len(rows)} pairs / {len(keys)} sequences", flush=True)

    scores = {}
    with torch.inference_mode(), (out / "token_scores.jsonl").open("w") as stream:
        for start in range(0, len(keys), 64):
            batch = keys[start:start + 64]
            values = shared.per_token_conditional_log_likelihood(
                model, tokenizer, [c for c, t in batch], [t for c, t in batch],
                device=args.device, batch_size=args.batch_size
            )
            if len(values) != len(batch):
                raise ValueError("Unexpected number of target likelihoods")
            for key, value in zip(batch, values):
                value = value.detach().float().cpu()
                prefix, joint = boundaries[key]
                if len(value) != len(joint) - len(prefix) or not torch.isfinite(value).all():
                    raise ValueError("Target token count mismatch or nonfinite likelihood")
                scores[key] = dict(mean=float(value.mean()), sum=float(value.sum()), count=len(value))
                stream.write(json.dumps(dict(context=key[0], target=key[1], token_log_probs=value.tolist())) + "\n")
            stream.flush()
            print(f"Scored {len(scores)}/{len(keys)} sequences", flush=True)

    recovered = {}
    for line in (out / "token_scores.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = item["context"], item["target"]
        if key in recovered:
            raise ValueError("Duplicate saved sequence")
        value = torch.tensor(item["token_log_probs"], dtype=torch.float32)
        recovered[key] = dict(mean=float(value.mean()), sum=float(value.sum()), count=len(value))
    if recovered != scores or set(recovered) != set(keys):
        raise ValueError("Persisted token likelihoods failed reconstruction")

    # Independently check the BOS, target slicing, and padding conventions.
    direct_keys = list(dict.fromkeys((keys[0], max(keys, key=lambda k: len(boundaries[k][1])),
                                     min(keys, key=lambda k: len(boundaries[k][1])))))
    with torch.inference_mode():
        for key in direct_keys:
            prefix, joint = boundaries[key]
            ids = torch.tensor([[bos_id] + joint], device=args.device)
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            token_logits = logits[0, len(prefix):len(joint), :].float()
            target_ids = ids[0, len(prefix) + 1:]
            direct = token_logits.log_softmax(-1).gather(-1, target_ids[:, None]).squeeze(-1).cpu()
            if not math.isclose(float(direct.mean()), recovered[key]["mean"], rel_tol=0, abs_tol=1e-4):
                raise ValueError("Direct target likelihood disagrees with shared batched evaluator")

    records = likelihood_records(rows, recovered)
    likelihood_path = out / f"{args.category}_likelihoods.jsonl"
    likelihood_path.write_bytes(report.encode_records(records))
    summaries = {}
    for method in report.SCORING_METHODS:
        directory = "context_sensitivity" if method == report.DEFAULT_SCORING_METHOD else method
        report.main([
            "--category", args.category, "--pairs", str(out / "input_pairs.jsonl"),
            "--scores", str(likelihood_path), "--scoring-method", method,
            "--output-dir", str(out / directory),
        ])
        saved = json.loads((out / directory / "summary.json").read_text())
        independent, _ = report.score(records, rows, weights, scoring_method=method)
        if not math.isclose(saved["accuracy"], independent["accuracy"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Saved aggregate failed reconstruction")
        summaries[method] = saved
    metadata.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run_metadata.json", metadata)
    result = dict(**metadata, results=summaries,
                  validation="Token counts and persisted reductions verified; direct single-sequence likelihood checks and aggregate reconstruction passed")
    write_json(out / "summary.json", result)
    primary = summaries[report.DEFAULT_SCORING_METHOD]
    lines = [f"# Physical relations: {metadata['model_id']}", "",
             f"Benchmark `{manifest['version']}`: {len(rows)} pairs, {primary['scenario_count']} scenarios.", "",
             "Primary: fixed-target context sensitivity, mean full-target conditional log likelihood; ties incorrect.",
             "Equal weight per child: " + " -> ".join(primary["hierarchy_levels"]) + ".", "",
             f"**Overall: {primary['accuracy']:.2%}**; both target directions correct: {primary['both_directions_correct_accuracy']:.2%}.", "",
             "| Family | Pairs | Context sensitivity | Both directions correct |",
             "| --- | ---: | ---: | ---: |"]
    for name, family in primary["hierarchy"]["families"].items():
        lines.append(f"| {name} | {family['paired_rows']} | {family['accuracy']:.2%} | {family['both_directions_correct_accuracy']:.2%} |")
    if "skills" in primary["hierarchy"]:
        lines += ["", "| Family | Skill | Scenes | Weight share | Context sensitivity | Both directions correct |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for name, skill in primary["hierarchy"]["skills"].items():
            lines.append(
                f"| {skill['family']} | {name} | {skill['scenario_count']} | {skill['weight_share']:.2%} "
                f"| {skill['accuracy']:.2%} | {skill['both_directions_correct_accuracy']:.2%} |"
            )
    if "mention_order_cell" in primary["diagnostic_slices"]:
        slices = primary["diagnostic_slices"]
        lines += ["", "## Mention order", "",
                  "Each cell covers the same ten scenes. Positions refer to the entity that succeeds.", "",
                  "| Context | Target first | Target second | Across targets |",
                  "|---|---:|---:|---:|"]
        for cp in ("first", "second"):
            cells = [slices["mention_order_cell"][f"context_{cp}_target_{tp}"]["accuracy"]
                     for tp in ("first", "second")]
            cells.append(slices["successful_entity_position"][cp]["accuracy"])
            lines.append(f"| {cp.title()} | " + " | ".join(f"{x:.2%}" for x in cells) + " |")
        match = slices["mention_order_match"]
        lines += ["", f"Accuracy was {match['same']['accuracy']:.2%} when entity order matched "
                  f"and {match['reversed']['accuracy']:.2%} when it reversed.", "",
                  "These diagnostic pairs are excluded from the main physical score."]
    lines += ["", f"Secondary completion-choice accuracy: {summaries['completion_choice']['accuracy']:.2%}.", "",
              primary["uncertainty_note"], "", result["validation"], ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
