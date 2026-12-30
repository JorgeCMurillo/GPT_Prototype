#!/usr/bin/env python3
"""Run a local causal LM on the custom quantitative-property datasets."""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation import aggregation, precision
from data.quantitative_properties import report


def likelihood_records(rows, scores):
    records = []
    for row in rows:
        record = dict(pair_id=row["pair_id"], score_reduction="mean")
        for c, t, field in ((1, 1, report.SCORE_FIELDS[0]), (1, 2, report.SCORE_FIELDS[1]),
                            (2, 1, report.SCORE_FIELDS[2]), (2, 2, report.SCORE_FIELDS[3])):
            record[field] = scores[row[f"Context{c}"], row[f"Target{t}"]]["mean"]
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument("--model", required=True, help="Downloaded model directory")
    parser.add_argument("--model-id", help="Original Hugging Face repository ID for provenance")
    parser.add_argument("--revision", help="Downloaded repository commit for provenance")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--subcategories", nargs="+", choices=tuple(report.DATASETS), default=list(report.DEFAULT_SUBCATEGORIES))
    parser.add_argument("--include-event-pairs", action="store_true",
                        help="Integrate fixed-inventory event contrasts into arithmetic and state updates")
    parser.add_argument("--include-controls", action="store_true", help="Optional controls; disabled by default")
    parser.add_argument("--reuse-run", type=Path, help="Reuse exact sequence likelihoods from a completed run of the same checkpoint")
    args = parser.parse_args()
    if args.batch_size <= 0 or len(set(args.subcategories)) != len(args.subcategories):
        parser.error("Batch size must be positive and subcategories must be unique")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluation.ewok import per_token_conditional_log_likelihood, resolve_bos_token_id

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run with GPU access or explicitly choose --device cpu")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    datasets, weights, source_bytes, controls = {}, {}, {}, {}
    for name in args.subcategories:
        rows, row_weights, pair_bytes = report.load_dataset(name, include_event_pairs=args.include_event_pairs)
        datasets[name], weights[name], source_bytes[name] = rows, row_weights, pair_bytes
        if args.include_controls and name in report.CONTROL_SUBCATEGORIES:
            controls[name] = report.control_design(name, rows, row_weights)[0]
    all_rows = [row for group in list(datasets.values()) + list(controls.values()) for row in group]
    keys = list(dict.fromkeys((row[f"Context{c}"], row[f"Target{t}"])
                             for row in all_rows for c in (1, 2) for t in (1, 2)))
    cached_tokens = {}
    if args.reuse_run is not None:
        previous = json.loads((args.reuse_run / "run_metadata.json").read_text())
        precision.require_matching_precision(args, previous)
        if (Path(previous["model_path"]).resolve() != Path(args.model).resolve()
                or previous["revision"] != args.revision
                or previous["attention"] != "eager" or previous["tf32"]):
            raise ValueError("Reused scores must come from the same checkpoint and numerical settings")
        for name, data in source_bytes.items():
            if name in previous["pair_sha256"] and previous["pair_sha256"][name] != hashlib.sha256(data).hexdigest():
                saved_pairs = (args.reuse_run / f"{name}_pairs.jsonl").read_bytes()
                if hashlib.sha256(saved_pairs).hexdigest() != previous["pair_sha256"][name]:
                    raise ValueError(f"Source run's benchmark provenance failed: {name}")
                new_rows = {r["pair_id"]: r for r in report.read_records(data)}
                saved_rows = report.read_records(saved_pairs)
                if args.include_event_pairs and name in report.event_pairs.SPECS:
                    # Reuse below still requires exact context and target text.
                    saved_rows = [r if "design" in r else report.event_pairs.tag_original(r)
                                  for r in saved_rows]
                if any(new_rows.get(r["pair_id"]) != r for r in saved_rows):
                    raise ValueError(f"Existing benchmark items changed since the source run: {name}")
        required_keys = set(keys)
        for line in (args.reuse_run / "token_scores.jsonl").read_text().splitlines():
            item = json.loads(line)
            key = (item["context"], item["target"])
            if key not in required_keys:
                continue
            if key in cached_tokens:
                raise ValueError("Duplicate sequence in reused run")
            values = torch.tensor(item["token_log_probs"], dtype=torch.float32)
            if not values.numel() or not torch.isfinite(values).all():
                raise ValueError("Invalid token likelihoods in reused run")
            cached_tokens[key] = item
    missing_keys = [key for key in keys if key not in cached_tokens]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    # The existing evaluator slices targets at the tokenized context boundary.
    # Verify that boundary independently for every exact input before scoring.
    for context, target in keys:
        prefix = tokenizer.encode(context, add_special_tokens=False)
        joint = tokenizer.encode(context + " " + target, add_special_tokens=False)
        if joint[:len(prefix)] != prefix or len(joint) <= len(prefix):
            raise ValueError("Context/target token boundary changed under concatenation")
    bos_id = resolve_bos_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=precision.weight_dtype(args), attn_implementation="eager")
    model.to(args.device).eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(model_id=args.model_id or args.model, model_path=str(Path(args.model).resolve()),
                    revision=args.revision, created_utc=datetime.now(timezone.utc).isoformat(),
                    include_event_pairs=args.include_event_pairs,
                    subcategories=args.subcategories, include_controls=args.include_controls,
                    device=args.device, **precision.metadata(args), attention="eager", tf32=False,
                    torch=torch.__version__, transformers=transformers.__version__,
                    tokenizer_class=type(tokenizer).__name__, bos_token_id=bos_id,
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    scoring_method=report.DEFAULT_SCORING_METHOD, score_reduction="mean",
                    likelihood_convention="BOS + context + space + target; score full target tokens; no PMI",
                    batch_size=args.batch_size, unique_sequences=len(keys),
                    reused_sequences=len(cached_tokens), newly_scored_sequences=len(missing_keys),
                    reuse_run=str(args.reuse_run.resolve()) if args.reuse_run is not None else None,
                    pairs_by_subcategory={name: len(rows) for name, rows in datasets.items()},
                    pair_sha256={name: hashlib.sha256(data).hexdigest() for name, data in source_bytes.items()})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.reuse_run is not None:
        (out / "reused_run_metadata.json").write_bytes((args.reuse_run / "run_metadata.json").read_bytes())
    (out / "evaluator.py").write_bytes(Path(__file__).read_bytes())
    (out / "benchmark_reporter.py").write_bytes(Path(report.__file__).read_bytes())
    if args.include_event_pairs:
        (out / "event_pairs.py").write_bytes(Path(report.event_pairs.__file__).read_bytes())
    import evaluation.ewok as shared_likelihood
    (out / "aggregation.py").write_bytes(Path(aggregation.__file__).read_bytes())
    (out / "precision.py").write_bytes(Path(precision.__file__).read_bytes())
    (out / "shared_likelihood_evaluator.py").write_bytes(Path(shared_likelihood.__file__).read_bytes())
    model.config.to_json_file(out / "model_config.json")
    for name, data in source_bytes.items():
        (out / f"{name}_pairs.jsonl").write_bytes(data)
    scores = {}
    print(f"Loaded {metadata['parameter_count']:,} parameters on {args.device}; "
          f"reusing {len(cached_tokens)} and scoring {len(missing_keys)} unique sequences", flush=True)
    with torch.inference_mode(), (out / "token_scores.jsonl").open("w") as stream:
        for key, item in cached_tokens.items():
            values = torch.tensor(item["token_log_probs"], dtype=torch.float32)
            scores[key] = dict(mean=float(values.mean()), sum=float(values.sum()), count=len(values))
            stream.write(json.dumps(item) + "\n")
        for start in range(0, len(missing_keys), 128):
            batch = missing_keys[start:start + 128]
            values = per_token_conditional_log_likelihood(model, tokenizer,
                [c for c, t in batch], [t for c, t in batch], device=args.device, batch_size=args.batch_size)
            if len(values) != len(batch):
                raise ValueError("Unexpected number of conditional likelihoods")
            for (context, target), value in zip(batch, values):
                value = value.detach().float().cpu()
                if not value.numel() or not torch.isfinite(value).all():
                    raise ValueError("Empty or nonfinite conditional likelihood")
                scores[context, target] = dict(mean=float(value.mean()), sum=float(value.sum()), count=len(value))
                stream.write(json.dumps(dict(context=context, target=target, token_log_probs=value.tolist())) + "\n")
            stream.flush()
            print(f"Scored {len(scores)}/{len(keys)} sequences", flush=True)
    # Reconstruct reductions from the persisted token-level audit before reporting.
    recovered = {}
    for line in (out / "token_scores.jsonl").read_text().splitlines():
        item = json.loads(line)
        values = torch.tensor(item["token_log_probs"], dtype=torch.float32)
        key = (item["context"], item["target"])
        if key in recovered:
            raise ValueError("Duplicate persisted sequence")
        recovered[key] = dict(mean=float(values.mean()), sum=float(values.sum()), count=len(values))
    if recovered != scores or set(recovered) != set(keys):
        raise ValueError("Persisted token-level likelihoods failed reconstruction")
    # Check the shared scorer against a direct single-sequence calculation.
    context, target = keys[0]
    prefix = tokenizer.encode(context, add_special_tokens=False)
    joint = tokenizer.encode(context + " " + target, add_special_tokens=False)
    ids = torch.tensor([[bos_id] + joint], device=args.device)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        token_logits = logits[0, len(prefix):len(joint), :].float()
        target_ids = ids[0, len(prefix) + 1:]
        direct = token_logits.log_softmax(-1).gather(-1, target_ids[:, None]).squeeze(-1)
    if not math.isclose(float(direct.mean()), recovered[context, target]["mean"], rel_tol=0, abs_tol=1e-4):
        raise ValueError("Direct target-token likelihood disagrees with the batched shared evaluator")
    summaries = {}
    for name, rows in datasets.items():
        likelihood_path = out / f"{name}_likelihoods.jsonl"
        likelihood_path.write_bytes(report.encode_records(likelihood_records(rows, recovered)))
        command = ["--subcategory", name, "--scores", str(likelihood_path),
                   "--pairs", str(out / f"{name}_pairs.jsonl"), "--output-dir", str(out / name)]
        if args.include_event_pairs:
            command.append("--include-event-pairs")
        if name in controls:
            control_path = out / f"{name}_control_likelihoods.jsonl"
            control_path.write_bytes(report.encode_records(likelihood_records(controls[name], recovered)))
            command += ["--control-scores", str(control_path)]
        report.main(command)
        summary = json.loads((out / name / "summary.json").read_text())
        independent, _ = report.score(likelihood_records(rows, recovered), rows, weights[name])
        if not math.isclose(summary["accuracy"], independent["accuracy"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Saved aggregate score failed reconstruction")
        summaries[name] = summary
    result = dict(**metadata, results=summaries, validation="all token reductions and aggregate scores reconstructed; direct target-token likelihood sanity check passed")
    if set(report.DEFAULT_SUBCATEGORIES) <= summaries.keys():
        result["quantitative_properties"] = {
            "accuracy": aggregation.quantitative_score({k: v["accuracy"] for k, v in summaries.items()}),
            "paired_rows": sum(summaries[k]["paired_rows"] for k in report.DEFAULT_SUBCATEGORIES),
            "aggregation": "Equal weight per ability. Chain comparison and determinacy split one ability equally.",
        }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    text = [f"# Quantitative properties: {metadata['model_id']}", "",
            "Context sensitivity; mean full-target conditional log likelihood; both target directions averaged; ties incorrect.",
            f"Fixed-inventory event contrasts: {'included where available' if args.include_event_pairs else 'off'}.", "",
            f"Controls: {'included' if args.include_controls else 'off'}. Model revision: `{args.revision}`.", "",
            "| Score group | Pairs | Balanced accuracy | Target 1 direction | Target 2 direction |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name, summary in summaries.items():
        text.append(f"| {name} | {summary['paired_rows']} | {summary['accuracy']:.2%} | "
                    f"{summary['accuracy_direction1']:.2%} | {summary['accuracy_direction2']:.2%} |")
    if "quantitative_properties" in result:
        domain = result["quantitative_properties"]
        text[2:2] = [f"**Quantitative Properties accuracy {domain['accuracy']:.2%}** "
                     f"({domain['paired_rows']:,} pairs). {domain['aggregation']}", ""]
    else:
        text += ["", "The domain score requires all seven score groups."]
    text += ["", "Each score group retains its own design weights.",
             "Authored contexts and reused variants are not independent samples; no confidence intervals are reported.",
             "", result["validation"], ""]
    if args.include_controls:
        text += ["## Matched controls", "",
                 "| Ability | Core accuracy | Control accuracy | Core minus control |",
                 "| --- | ---: | ---: | ---: |"]
        for name, summary in summaries.items():
            if "controls" in summary:
                control = summary["controls"]
                text.append(f"| {name} | {summary['accuracy']:.2%} | {control['accuracy']:.2%} | "
                            f"{100 * control['core_minus_control_accuracy']:+.2f} pp |")
        text += ["", "Controls use identical source-item weights. Matched outcomes compare the same target-wise context preferences.", ""]
    (out / "report.md").write_text("\n".join(text))
    print("\n".join(text), flush=True)


if __name__ == "__main__":
    main()
