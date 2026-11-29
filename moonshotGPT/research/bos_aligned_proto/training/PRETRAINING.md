# Standard Qwen3 pretraining recipes

Run the commands below from `moonshotGPT/` in an environment with the repository
requirements installed. The 778M recipes use a Qwen3 causal model with GPT-2
BPE: 36 layers, hidden size 1,280, intermediate size 4,096, 20 query heads,
5 KV heads, and tied embeddings, totaling 778,114,048 parameters. Context
length is 1,024 and the global batch is 491,520 tokens on eight GPUs.

The launch scripts use the active `python`, or `PYTHON_BIN` when set, including
for `python -m accelerate.commands.launch`. Paths default to this checkout;
`REPO_DIR`, `DATA_DIR`, and `CORE_BUNDLE` can override the checkout, prepared
artifact, and local CORE bundle. These are production recipes: invoking a
production launcher starts training after its data and resource checks pass.

The scripts request BF16, Muon PE, and Liger. The development environment used
PyTorch 2.12.1, Transformers 4.57.6, Accelerate 1.14.0, and liger-kernel 0.6.5.
Install `liger-kernel` separately when using `--use_liger_kernel`. Stage the
GPT-2 tokenizer in the Hugging Face cache and provide the local benchmark data
and `eval_bundle/core.yaml` before running the offline production recipes.

## Four 778M configurations

All four use seed 42, Muon LR 0.02, and AdamW LR 0.0006. Token totals below
are the actual optimizer-step budgets; the 10B/20B labels name the datasets.

| Corpus / nominal budget | Optimizer steps | Training tokens | Production script in `scripts/` |
| --- | ---: | ---: | --- |
| ClimbMix 10B | 20,345 | 9,999,974,400 | `run_qwen3_gpt2large_climbmix_10b_capacity_ws8_mbs2_production.sh` |
| ClimbMix 20B | 40,588 | 19,949,813,760 | `run_qwen3_gpt2large_climbmix_20b_ws8_mbs2_production.sh` |
| FineWeb-Edu sample-10BT | 20,047 | 9,853,501,440 | `run_qwen3_gpt2large_finewebedu_sample10bt_ws8_mbs2_production.sh` |
| FineWeb-Edu 20B from sample-100BT | 40,690 | 19,999,948,800 | `run_qwen3_gpt2large_finewebedu_20b_ws8_mbs2_production.sh` |

The launchers validate the exact stream layout and per-rank capacity, check
available disk and GPU memory, save their configuration, and retain periodic
and final checkpoints. The trainer also validates at the final step when that
step falls between periodic validation points.

## Data preparation and validation

`prepare_climbmix_gpt2_stream.py` writes `[BOS] + GPT-2 BPE(text)` streams from
local ClimbMix Parquet files, holding out `shard_06542.parquet` for validation.
Use `--help` for shard counts and sizes. The ClimbMix downloader requires a
nanochat checkout containing `nanochat.dataset`:

```bash
NANOCHAT_REPO=/path/to/nanochat bash scripts/download_climbmix_20b_source.sh
bash scripts/tokenize_climbmix_gpt2_20b.sh
```

The source cache defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/nanochat` and can
be changed with `NANOCHAT_BASE_DIR`; tokenization also accepts `SOURCE_DIR`.
The downloader defaults to the 366 source training shards required by the
tokenization wrapper. It always downloads nanochat's held-out validation shard.

The historical 20B ClimbMix artifact exhausted its source with one partial final
shard. `finalize_partial_climbmix_gpt2_stream.py` explicitly validates and records
that condition; it does not silently replace existing metadata. The 40,588-step
recipe is capped so no rank cycles its local stream. Recreating the artifact
requires matching the original source files and tokenizer, then validating the
actual per-rank capacity. A new tokenization with different contents requires
reviewing the step budget rather than assuming the same nominal 20B label.

For FineWeb-Edu, `download_finewebedu_sample10bt.sh` prepares the official
sample-10BT stream. Its production launcher repacks that stream into balanced
eight-GPU shards using `repack_finewebedu_sample10bt_ws8.py`. The 20B artifact
is a 20B training / 100M validation prefix of sample-100BT, prepared with
`fineweb.py` and checked by `validate_finewebedu_gpt2_stream.py`.
`finalize_finewebedu_gpt2_stream.py` can reconstruct completion metadata for an
already written artifact after checking its contents. Raw FineWeb counterparts
are provided for a corpus comparison.

Use `validate_climbmix_gpt2_stream.py`, `validate_finewebedu_gpt2_stream.py`,
and the sample-10BT validators before training. The smoke/resume wrappers and
`validate_qwen3_stream_smoke.py` check short runs and resumed checkpoints.

## Evaluation and controlled sweeps

- `evaluate_full_ewok_778m.py` scores full EWoK from a comparison manifest.
  The summaries keep completion choice and context sensitivity distinct and
  preserve both scoring orientations in their macro averages.
- `evaluate_custom_spatial_778m.py`, `evaluate_comps_entity_20b.py`, and
  `evaluate_direction_definitions_20b.py` provide companion evaluations.
  COMPS/entity evaluation uses item readers from a separate BabyLM Baby Steps
  checkout: set `BABYSTEPS_REPO` and optionally `BABYSTEPS_EVAL_DATA`.
  Set `MOONSHOT_RUNS_DIR` for checkpoints in a different run tree. Direction
  definitions accept `--source-dir` or `SPATIAL_PROBE_DATA` pointing at the
  generated probe datasets. Benchmark datasets are supplied separately.
- `run_qwen3_778m_finewebedu_shape_sweep.py` prepares parameter-matched wider
  and deeper variants; training requires `--run` or `--smoke-only`.
- `run_qwen3_climbmix_359m_muon_lr_sweep.py` and
  `run_qwen3_climbmix_359m_batch_sweep.py` reuse recorded baseline arguments
  for controlled optimizer and global-batch comparisons. Use `--dry-run` to
  inspect commands before launching either sweep.

The sweep defaults refer to historical run names. Set `MOONSHOT_BASELINE_ROOT`
to the directory containing your baseline's `runs/` subdirectory. The batch
sweep also accepts `MOONSHOT_HALF_LR_ROOT` and `MOONSHOT_SWEEP_ROOT`. Recorded
baseline arguments must refer to the data and benchmark locations on your
machine. Sweep manifests record configuration and source hashes to detect
changes during an experiment.

[NextLat](NEXTLAT.md) and [document attention](DOCUMENT_ATTENTION.md) are optional
training interventions. Both are disabled in the standard 778M recipes; their
downstream effects require matched experiments.
