"""Evaluate next-token loss by context position on sampled validation blocks."""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sequences", type=int, default=4096)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation")
    torch.set_num_threads(4)
    shards = sorted(args.data_dir.glob("val_*.bin"))
    arrays = [np.memmap(s, dtype=np.uint16, mode="r") for s in shards]
    counts = np.array([(len(a) - 1) // args.seq_len for a in arrays])
    if not arrays or args.sequences > counts.sum():
        raise ValueError("Insufficient validation blocks")
    # Uniform sampling without replacement of nonoverlapping input blocks.
    indices = np.sort(np.random.default_rng(args.seed).choice(
        int(counts.sum()), args.sequences, replace=False))
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="sdpa").cuda().eval()
    print(f"Loaded checkpoint; evaluating {args.sequences} sequences", flush=True)
    losses = np.empty((args.sequences, args.seq_len), dtype=np.float32)
    eot_targets = np.empty_like(losses, dtype=bool)
    tic = time.monotonic()
    with torch.inference_mode():
        for first in range(0, args.sequences, args.batch_size):
            selected = indices[first:first + args.batch_size]
            rows = []
            for block in selected:
                shard = int(np.searchsorted(ends, block, side="right"))
                offset = int(block - starts[shard]) * args.seq_len
                rows.append(np.asarray(arrays[shard][offset:offset + args.seq_len + 1], dtype=np.int64))
            tokens = torch.from_numpy(np.stack(rows)).cuda()
            x, y = tokens[:, :-1], tokens[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False).logits
            # Chunk the vocabulary projection output for stable FP32 CE without
            # keeping an additional full-batch FP32 logits tensor in memory.
            batch_losses = torch.stack([
                F.cross_entropy(row.float(), target, reduction="none")
                for row, target in zip(logits, y)
            ])
            values = batch_losses.cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite token loss")
            losses[first:first + len(selected)] = values
            eot_targets[first:first + len(selected)] = y.cpu().numpy() == 50256
            del logits, batch_losses
            done = first + len(selected)
            if first == 0 or done % 256 == 0 or done == args.sequences:
                print(f"{done}/{args.sequences} sequences, {time.monotonic()-tic:.1f}s", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mean = losses.mean(axis=0, dtype=np.float64)
    std = losses.std(axis=0, dtype=np.float64, ddof=1)
    q10, median, q90 = np.quantile(losses, [.1, .5, .9], axis=0)
    pos = np.arange(1, args.seq_len + 1)
    with (args.output_dir / "loss_by_position.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["context_tokens", "mean_nats", "std_nats", "p10_nats", "median_nats", "p90_nats", "n_sequences"])
        writer.writerows(zip(pos, mean, std, q10, median, q90, [args.sequences] * args.seq_len))
    np.savez_compressed(args.output_dir / "token_losses.npz", losses=losses,
                        validation_block_indices=indices, eot_targets=eot_targets)
    ranges = [(1, 1), (2, 8), (9, 32), (33, 128), (129, 256), (257, 512), (513, 768), (769, args.seq_len)]
    summary = {
        "checkpoint": str(args.checkpoint), "validation_shards": [str(s) for s in shards],
        "sequences": args.sequences, "predictions": int(losses.size), "seq_len": args.seq_len,
        "seed": args.seed, "sampling": "Uniform validation stream blocks without replacement",
        "position_definition": "Position k predicts the next token using k input tokens; no synthetic BOS added; context resets per block, not per document.",
        "precision": "FP32 weights, BF16 autocast, FP32 cross entropy", "units": "nats",
        "mean_loss": float(mean.mean()), "first_position_loss": float(mean[0]),
        "last_position_loss": float(mean[-1]),
        "ranges": [{"positions": [a, b], "mean_loss": float(losses[:, a-1:b].mean(dtype=np.float64))} for a, b in ranges],
        "elapsed_seconds": time.monotonic() - tic,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    axes[0].plot(pos, mean, color="#4179b5", alpha=.5, lw=.8, label="Mean at each position")
    bin_width = 32
    for start in range(0, args.seq_len, bin_width):
        stop = min(start + bin_width, args.seq_len)
        axes[0].plot([start + 1, stop], [mean[start:stop].mean()] * 2,
                     color="#123b67", lw=2, label="32-position mean" if start == 0 else None)
    axes[0].set_ylabel("Mean next-token loss (nats)")
    axes[0].set_title("Average loss by sequence position", loc="left")
    axes[0].legend(frameon=False)
    axes[1].fill_between(pos, q10, q90, color="#72a8d2", alpha=.35, label="10th–90th percentile of token losses")
    axes[1].plot(pos, median, color="#23618b", lw=1, label="Median token loss")
    axes[1].plot(pos, mean, color="#a55127", lw=.8, alpha=.8, label="Mean token loss")
    axes[1].set_ylabel("Next-token loss (nats)")
    axes[1].set_xlabel("Position / number of available context tokens")
    axes[1].set_title("Spread across validation sequences (not a confidence interval)", loc="left")
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.set_xlim(1, args.seq_len)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Qwen3 778M · FineWeb-Edu 20B · final checkpoint\n{args.sequences:,} held-out sequences / {losses.size:,} next-token predictions", fontsize=14)
    fig.savefig(args.output_dir / "loss_by_position.png", dpi=180)
    fig.savefig(args.output_dir / "loss_by_position.pdf")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
