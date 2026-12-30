#!/usr/bin/env python3
"""Matched equality-premise wording diagnostic for comparison chains."""
import argparse
import hashlib
import json
import math
import re
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation import precision
from data.quantitative_properties import report
from data.quantitative_properties.comparison_chains import generate as chains
from scripts.evaluate_quantitative_properties import likelihood_records

STYLES = ("equal_numbers", "same_number", "as_many")
SUBCATEGORIES = ("comparison_chains", "comparison_chain_determinacy")


def wording_rows(rows, style):
    if style not in STYLES:
        raise ValueError("Unknown equality wording")
    result = deepcopy(rows)
    if style == "equal_numbers":
        return result
    for source, row in zip(rows, result):
        names = row["names_by_role"]
        for i in (1, 2):
            sentences = []
            for premise in row[f"premises{i}"]:
                if premise["relation"] == "eq":
                    a, b = names[premise["subject"]], names[premise["object"]]
                    sentence = (f"{a} has the same number of coins as {b}." if style == "same_number" else
                                f"{a} has as many coins as {b}.")
                else:
                    sentence = chains.rotate_names(chains.basic.render_premise(premise), names)
                sentences.append(sentence)
            text = " ".join(sentences)
            if len(text.split()) > 20:
                raise ValueError("Wording variant exceeds 20 words")
            row[f"Context{i}"] = text
            if text != source[f"Context{i}"]:
                # IDs identify the wording condition; even unchanged strict facts
                # can be linked through the common pair ID across conditions.
                row[f"context{i}_id"] += "__" + style
        row["equality_wording"] = style
    return result


def completion_diagnostics(records, rows, weights):
    summary, items = report.score(records, rows, weights, scoring_method="completion_choice")
    record_lookup = {r["pair_id"]: r for r in records}
    agreement = {"literal_equal_cue": 0.0, "equality_relation_cue": 0.0}
    baselines = {key: 0.0 for key in agreement}
    for row in rows:
        r = record_lookup[row["pair_id"]]
        for i in (1, 2):
            a = r[f"S{i}1_logp_T1_given_C{i}"]
            b = r[f"S{i}2_logp_T2_given_C{i}"]
            prediction = "Target1" if a > b else "Target2" if b > a else "tie"
            cues = {"literal_equal_cue": re.search(r"\bequal\b", row[f"Context{i}"]) is not None,
                    "equality_relation_cue": any(p["relation"] == "eq" for p in row[f"premises{i}"])}
            for label, present in cues.items():
                heuristic_prediction = "Target1" if present else "Target2"
                agreement[label] += weights[row["pair_id"]] / 2 * (prediction == heuristic_prediction)
                baselines[label] += weights[row["pair_id"]] / 2 * (heuristic_prediction == row[f"correct_target_for_context{i}"])
    return summary, items, dict(heuristic_completion_accuracy=baselines, model_completion_agreement=agreement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    precision.add_dtype_argument(parser)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import evaluation.ewok as ewok

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable inside this execution environment")
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    datasets, weights, source_bytes = {}, {}, {}
    for name in SUBCATEGORIES:
        source, weights[name], source_bytes[name] = report.load_dataset(name)
        for style in STYLES:
            datasets[style, name] = wording_rows(source, style)
    keys = list(dict.fromkeys((r[f"Context{c}"], r[f"Target{t}"])
                             for rows in datasets.values() for r in rows for c in (1, 2) for t in (1, 2)))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    for context, target in keys:
        prefix = tokenizer.encode(context, add_special_tokens=False)
        joint = tokenizer.encode(context + " " + target, add_special_tokens=False)
        if joint[:len(prefix)] != prefix or len(joint) <= len(prefix):
            raise ValueError("Invalid context/target token boundary")
    bos = ewok.resolve_bos_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=precision.weight_dtype(args), attn_implementation="eager")
    model.to(args.device).eval()
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(model_id=args.model_id, model_path=str(Path(args.model).resolve()), revision=args.revision,
                    created_utc=datetime.now(timezone.utc).isoformat(), device=args.device, **precision.metadata(args),
                    attention="eager", tf32=False, batch_size=args.batch_size, unique_sequences=len(keys),
                    torch=torch.__version__, transformers=transformers.__version__,
                    bos_token_id=bos, styles=STYLES, changed_factor="equality-premise wording only",
                    conclusions_changed=False, source_sha256={name: hashlib.sha256(data).hexdigest() for name, data in source_bytes.items()})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "evaluator.py").write_bytes(Path(__file__).read_bytes())
    (out / "benchmark_reporter.py").write_bytes(Path(report.__file__).read_bytes())
    (out / "precision.py").write_bytes(Path(precision.__file__).read_bytes())
    (out / "shared_likelihood_evaluator.py").write_bytes(Path(ewok.__file__).read_bytes())
    model.config.to_json_file(out / "model_config.json")
    for name, data in source_bytes.items():
        (out / f"source_{name}_pairs.jsonl").write_bytes(data)
    for (style, name), rows in datasets.items():
        (out / style / name).mkdir(parents=True)
        (out / style / name / "input_pairs.jsonl").write_bytes(report.encode_records(rows))
    scores = {}
    print(f"Loaded {sum(p.numel() for p in model.parameters()):,} parameters; scoring {len(keys)} sequences", flush=True)
    with torch.inference_mode(), (out / "token_scores.jsonl").open("w") as stream:
        for start in range(0, len(keys), 128):
            batch = keys[start:start + 128]
            values = ewok.per_token_conditional_log_likelihood(model, tokenizer,
                [c for c, t in batch], [t for c, t in batch], device=args.device, batch_size=args.batch_size)
            if len(values) != len(batch):
                raise ValueError("Wrong conditional-score count")
            for (context, target), value in zip(batch, values):
                value = value.detach().float().cpu()
                if not value.numel() or not torch.isfinite(value).all():
                    raise ValueError("Empty or nonfinite target likelihood")
                scores[context, target] = dict(mean=float(value.mean()), sum=float(value.sum()), count=len(value))
                stream.write(json.dumps(dict(context=context, target=target, token_log_probs=value.tolist())) + "\n")
            stream.flush()
            print(f"Scored {len(scores)}/{len(keys)}", flush=True)
    recovered = {}
    for line in (out / "token_scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        value = torch.tensor(r["token_log_probs"], dtype=torch.float32)
        recovered[r["context"], r["target"]] = dict(mean=float(value.mean()), sum=float(value.sum()), count=len(value))
    if recovered != scores or set(recovered) != set(keys):
        raise ValueError("Saved token-score reconstruction failed")
    context, target = keys[0]
    prefix = tokenizer.encode(context, add_special_tokens=False)
    joint = tokenizer.encode(context + " " + target, add_special_tokens=False)
    ids = torch.tensor([[bos] + joint], device=args.device)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        logps = logits[0, len(prefix):len(joint), :].float().log_softmax(-1)
        direct = logps.gather(-1, ids[0, len(prefix) + 1:, None]).squeeze(-1).mean()
    if not math.isclose(float(direct), recovered[context, target]["mean"], abs_tol=1e-4, rel_tol=0):
        raise ValueError("Direct single-sequence likelihood check failed")
    results = {}
    for (style, name), rows in datasets.items():
        path = out / style / name
        records = likelihood_records(rows, recovered)
        sensitivity, items = report.score(records, rows, weights[name])
        choice, choice_items = report.score(records, rows, weights[name], scoring_method="completion_choice")
        diagnostics = None
        if name == "comparison_chain_determinacy":
            choice, choice_items, diagnostics = completion_diagnostics(records, rows, weights[name])
        entry = dict(context_sensitivity=sensitivity, completion_choice=choice, shortcut_diagnostics=diagnostics)
        results.setdefault(style, {})[name] = entry
        (path / "likelihoods.jsonl").write_bytes(report.encode_records(records))
        (path / "context_sensitivity_items.jsonl").write_bytes(report.encode_records(items))
        (path / "completion_choice_items.jsonl").write_bytes(report.encode_records(choice_items))
        (path / "summary.json").write_text(json.dumps(entry, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(**metadata, results=results,
        validation="token reductions reconstructed; direct likelihood sanity check passed; exact matched targets and gold retained"), indent=2) + "\n")
    lines = [f"# Chain wording diagnostic: {args.model_id}", "",
             "Only equality premises change. Conclusions and all gold answers are held fixed.",
             f"Mean full-target likelihood with {args.dtype} weights, eager attention and float32 log-softmax. No PMI. Ties count as incorrect.", "",
             "| Equality premise wording | Comparison context sensitivity | Comparison choice | Determinacy context sensitivity | Determinacy choice |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for style in STYLES:
        comp, det = results[style][SUBCATEGORIES[0]], results[style][SUBCATEGORIES[1]]
        lines.append(f"| {style} | {comp['context_sensitivity']['accuracy']:.2%} | {comp['completion_choice']['accuracy']:.2%} | "
                     f"{det['context_sensitivity']['accuracy']:.2%} | {det['completion_choice']['accuracy']:.2%} |")
    lines += ["", "## Determinacy by basic pattern", "",
              "| Wording | Pattern | Context sensitivity | Choice | Both sensitivity directions correct |",
              "| --- | --- | ---: | ---: | ---: |"]
    for style in STYLES:
        det = results[style][SUBCATEGORIES[1]]
        for route, value in det["context_sensitivity"]["breakdowns"]["route_id"].items():
            lines.append(f"| {style} | {route} | {value['accuracy']:.2%} | "
                         f"{det['completion_choice']['breakdowns']['route_id'][route]['accuracy']:.2%} | "
                         f"{value['both_directions_correct_accuracy']:.2%} |")
    lines += ["", "Synonym robustness does not establish an internal reasoning mechanism. A semantic equality cue remains available in all three wordings.",
              "The literal-word and equality-relation heuristics are separately recorded in summary.json using completion-choice accuracy, not model context sensitivity.",
              "Authored designs and presentation variants are not independent samples.", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
