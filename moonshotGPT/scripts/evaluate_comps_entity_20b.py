#!/usr/bin/env python3
"""Evaluate final custom-pretrained Qwen3 checkpoints with explicit BOS.

Uses the local BabyLM item readers, continuation boundaries, and aggregators.
Only the continuation-token positions are projected through the vocabulary head;
a full-forward reference check verifies the scoring path before each task.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
BABYSTEPS = Path(os.environ.get("BABYSTEPS_REPO", ROOT.parent.parent / "babylm-baby-steps")).expanduser()
DATA = Path(os.environ.get("BABYSTEPS_EVAL_DATA", BABYSTEPS / "external/babylm-eval/strict/evaluation_data/full_eval")).expanduser()
RUNS = Path(os.environ.get("MOONSHOT_RUNS_DIR", ROOT / "runs/research/bos_aligned_proto")).expanduser()
MODELS = {
    "climbmix_10b": "qwen3_gpt2large_climbmix_10b_capacity_ws8_mbs2_production_20260825_032710",
    "climbmix_20b": "qwen3_gpt2large_climbmix_20b_ws8_mbs2_production_20260819_004551",
    "finewebedu_10b": "qwen3_gpt2large_finewebedu_sample10bt_ws8_mbs2_production_20260826_102836",
    "finewebedu_20b": "qwen3_gpt2large_finewebedu_20b_ws8_mbs2_production_20260823_004518",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def checkpoint_for(name):
    matches = list((RUNS / MODELS[name]).glob("runs/*/ckpt_final*"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one final checkpoint for {name}: {matches}")
    return matches[0]


def score_batch(model, batch, pad_id, device, *, reference=False):
    import torch

    ids = torch.full((len(batch), max(len(x[0]) for x in batch)), pad_id,
                     dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    rows, positions, targets, counts = [], [], [], []
    for row, (tokens, start, end) in enumerate(batch):
        ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
        mask[row, :len(tokens)] = 1
        rows.extend([row] * (end - start))
        positions.extend(range(start, end))
        targets.extend(tokens[start + 1:end + 1])
        counts.append(end - start)
    row_ids = torch.tensor(rows, dtype=torch.long, device=device)
    position_ids = torch.tensor(positions, dtype=torch.long, device=device)
    labels = torch.tensor(targets, dtype=torch.long, device=device)
    with torch.inference_mode():
        if reference:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            selected = logits[row_ids, position_ids]
        else:
            hidden = model.model(input_ids=ids, attention_mask=mask,
                                 use_cache=False).last_hidden_state
            selected = model.lm_head(hidden[row_ids, position_ids])
        token_scores = selected.float().log_softmax(-1).gather(1, labels[:, None])[:, 0]
        if not torch.isfinite(token_scores).all():
            raise RuntimeError("Non-finite continuation log probability")
        return [float(x.sum().item()) for x in token_scores.split(counts)]


def run_model(args, name):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(BABYSTEPS / "src"))
    from babysteps.evaluation import comps_likelihood as comps
    from babysteps.evaluation import entity_tracking_likelihood as entity

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for COMPS/entity evaluation")
    device = torch.device("cuda")
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 1024 ** 3:
        raise RuntimeError("Expected at least 8 GiB free on the selected GPU")
    checkpoint = checkpoint_for(name)
    out = args.output_dir / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise RuntimeError(f"Completed output already exists: {out}; choose a new output directory")
    start_time = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    bos = tokenizer.bos_token_id
    if bos is None:
        raise RuntimeError("Checkpoint tokenizer does not define BOS")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True,
        attn_implementation="sdpa",
    ).to(device).eval()
    if bos != model.config.bos_token_id:
        raise RuntimeError("Tokenizer BOS and model BOS disagree")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    metadata = {
        "name": name, "checkpoint": str(checkpoint),
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_tokens": state["tokens_seen_local_total"] * state["world_size"],
        "training_step": state["opt_step"], "dtype": "float32", "allow_tf32": False,
        "attention_implementation": "sdpa", "batch_size": args.batch_size,
        "bos_token_id": bos, "bos_token": tokenizer.bos_token,
        "tokenizer_class": type(tokenizer).__name__, "tokenizer_path": str(checkpoint),
        "prepend_bos": True, "add_special_tokens": False,
        "bos_scored": False, "eos_appended": False,
        "temperature": 1.0, "primary_score_reduction": "sum",
        "tie_policy": "strict: correct candidate must exceed all distractors",
        "entity_tracking_filter": "exclude entire item if any option contains 'nothing'",
        "device": torch.cuda.get_device_name(), "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "evaluator_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "smoke_max_items_per_task": args.max_items,
    }
    write_json(out / "metadata.json", metadata)
    print(f"{name}: loaded checkpoint; BOS={bos} {tokenizer.bos_token!r}", flush=True)
    task_results = {}
    for task, module in [("comps", comps), ("entity_tracking", entity)]:
        if task not in args.tasks:
            continue
        task_start = time.monotonic()
        items = (module.read_comps_items(DATA / task) if task == "comps"
                 else module.read_entity_tracking_items(DATA / task))
        full_count = len(items)
        if args.max_items:
            # Include all subgroups in smoke checks, rather than only the first file.
            groups = {}
            for item in items:
                key = item.subtask if task == "comps" else item.uid
                groups.setdefault(key, []).append(item)
            items = [group[i] for i in range(args.max_items) for group in groups.values()
                     if i < len(group)][:args.max_items]
        requests = module.make_continuation_requests(items)
        encoded = []
        audits = []
        for req in requests:
            original = module.encode_continuation(tokenizer, req)
            tokens = (bos, *original.input_ids)
            score_start, score_end = original.score_start + 1, original.score_end + 1
            # BOS shifts the scoring span by one but must never be a target.
            assert tokens[0] == bos and score_start >= 1
            assert tokens[score_start + 1:score_end + 1] == original.input_ids[
                original.score_start + 1:original.score_end + 1]
            if len(tokens) > model.config.max_position_embeddings:
                raise RuntimeError("Input exceeds the checkpoint context window")
            encoded.append((tokens, score_start, score_end))
            if len(audits) < 6:
                audits.append({"request": req.__dict__, "input_ids": tokens,
                               "score_start": score_start, "score_end": score_end,
                               "scored_token_ids": tokens[score_start + 1:score_end + 1]})
        write_json(out / f"{task}_bos_audit.json", audits)
        # Verify target-only projection against standard CausalLM full logits,
        # including different prompt lengths and answer positions.
        checks = [encoded[i] for i in sorted(set([0, len(encoded)//3, len(encoded)//2, len(encoded)-1]))]
        fast = score_batch(model, checks, bos, device)
        reference = score_batch(model, checks, bos, device, reference=True)
        error = max(abs(a-b) for a,b in zip(fast, reference))
        if error > 1e-4:
            raise RuntimeError(f"Full-forward reference check failed: max error {error}")
        print(f"{name}/{task}: {len(items):,} items, {len(encoded):,} candidate sequences; "
              f"BOS audits passed; reference error={error:.3g}", flush=True)
        values = [None] * len(encoded)
        # Exact duplicate requests are common in COMPS; reuse identical inputs.
        unique = {}
        for i, item in enumerate(encoded):
            unique.setdefault(item, []).append(i)
        order = sorted(unique, key=lambda x: len(x[0]))
        print(f"{name}/{task}: {len(order):,} unique candidate sequences", flush=True)
        last_progress = time.monotonic()
        for offset in range(0, len(order), args.batch_size):
            batch = order[offset:offset + args.batch_size]
            scored = score_batch(model, batch, bos, device)
            for key, score in zip(batch, scored):
                for index in unique[key]:
                    values[index] = module.ContinuationScore(score, key[2]-key[1], len(key[0]))
            if time.monotonic() - last_progress >= 20:
                complete = min(offset + args.batch_size, len(order))
                elapsed = time.monotonic()-task_start
                print(f"{name}/{task}: {complete:,}/{len(order):,} unique sequences "
                      f"({100*complete/len(order):.1f}%), {elapsed:.0f}s", flush=True)
                last_progress = time.monotonic()
        assert all(x is not None for x in values)
        score_map = {}
        if task == "entity_tracking":
            for req, value in zip(requests, values):
                score_map.setdefault(req.item_index, {})[req.option_index] = value
        summaries = []
        for reduction in ["sum", "mean"]:
            records = (module.build_item_records(items=items, scores=values, score_reduction=reduction)
                       if task == "comps" else module.build_item_records(
                           items=items, score_map=score_map, score_reduction=reduction))
            rows = module.aggregate_item_records(records)
            summaries.extend(rows)
            with (out / f"{task}_{reduction}_items.jsonl").open("w") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
            overall = next(r for r in rows if r["group_scope"] == "overall")
            print(f"{name}/{task}/{reduction}: macro={overall['score']:.6f}, "
                  f"items={len(items):,}, ties={overall['ties']}", flush=True)
        with (out / f"{task}_summary.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        task_results[task] = {
            "items": len(items), "full_filtered_item_count": full_count,
            "candidate_sequences": len(encoded), "unique_candidate_sequences": len(order),
            "max_input_tokens_including_bos": max(len(x[0]) for x in encoded),
            "reference_max_absolute_error": error, "all_inputs_bos_verified": True,
            "data_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((DATA/task).glob("*.jsonl"))},
            "evaluator_module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            "summary_rows": summaries, "elapsed_seconds": time.monotonic()-task_start,
        }
        write_json(out / f"{task}_metrics.json", task_results[task])
    write_json(out / "metrics.json", {"metadata": metadata, "tasks": task_results,
                                      "elapsed_seconds": time.monotonic()-start_time})
    print(f"{name}: complete in {time.monotonic()-start_time:.0f}s: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MODELS),
                        default=["climbmix_20b", "finewebedu_20b"])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--tasks", nargs="+", choices=["comps", "entity_tracking"],
                        default=["comps", "entity_tracking"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.models) != len(args.gpus):
        parser.error("Provide one GPU per model")
    if args.batch_size <= 0 or (args.max_items is not None and args.max_items <= 0):
        parser.error("Batch size and max items must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len(args.models) == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus[0])
        run_model(args, args.models[0])
        return
    children = []
    for name, gpu in zip(args.models, args.gpus):
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--models", name,
                   "--gpus", str(gpu), "--batch-size", str(args.batch_size),
                   "--output-dir", str(args.output_dir), "--tasks", *args.tasks]
        if args.max_items:
            command += ["--max-items", str(args.max_items)]
        log = (args.output_dir / f"{name}.log").open("w")
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        children.append((name, child, log))
        print(f"Started {name} on GPU {gpu}, PID {child.pid}", flush=True)
    failed = []
    for name, child, log in children:
        code = child.wait()
        log.close()
        print(f"{name}: exit={code}", flush=True)
        if code:
            failed.append(name)
    if failed:
        raise RuntimeError(f"Evaluation failed for {failed}; see per-model logs")


if __name__ == "__main__":
    main()
