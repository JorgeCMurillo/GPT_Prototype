# Benchmark files

Each folder is one of the **12 scored domains**. See the [theoretical foundations](../../README.md#theoretical-foundations) for sources and the [design catalog](../README.md) for examples. The [overall score](../evaluation/aggregation.py) averages the domains with equal weight.

| Area | Domain folders |
| --- | --- |
| Physical | [Relations](physical_relations_pilot/) · [Interactions](physical_interactions_pilot/) · [Dynamics](physical_dynamics_pilot/) |
| Materials | [Properties](material_properties_pilot/) · [Dynamics](material_dynamics_pilot/) |
| Agents and society | [Agent properties](agent_properties_pilot/) · [Social properties](social_properties_pilot/) · [Social relations](social_relations_pilot/) · [Social interactions](social_interactions_pilot/) |
| Quantity, space and time | [Quantitative properties](quantitative_properties/) · [Spatial relations](spatial_relations/) · [Temporal relations](temporal_relations_pilot/) |

**Controls** live with the benchmark that uses them. See the [order-control inventory](../evaluation/mention_order/) for the seven loaders with extra controls and [Social Properties](social_properties_pilot/order_controls.csv) for the controls compiled into that release. The [diagnostics directory](../diagnostics/) contains checks across domains.

## Reading a suite

- Start with the suite README for its scope, release version and review status. Files ending in `_draft.md` describe individual families where available.
- Open the review sheets in `generated/` to compare contexts and answers. For machine-readable pairs, look for `pairs.jsonl` or `probes.jsonl`.
- Use the suite's answer keys, grouping rules and scoring weights. Keep variants of the same scene together when splitting examples.
- For spatial tasks, see the [probe index](../README.md#spatial-probes), [definition probes](spatial_relations/supplemental/spatial_definition_probes/), [balanced score](spatial_relations/) and [answer preference checks](spatial_relations/supplemental/spatial_bias_report/).

## Setup and checks

To run the tests, start at the repository root with Python 3.11. The CPU audits use spaCy with the English pipeline. The original dynamics comparison used `en_core_web_sm` 3.8.0.

```bash
python -m pip install -r requirements-benchmarks.txt
python -m spacy download en_core_web_sm
cd moonshotGPT
python -m pytest -q -rs data diagnostics tests
```

Three spatial checks skip when local evaluation runs or an archived input snapshot are unavailable. The [model evaluators](../scripts/) need separate checkpoints. Some spatial generators also need a local tokenizer. Check the suite README before regenerating files.

## Model scoring precision

Pretrained model evaluators load **BF16 weights** by default. They compute token log probabilities in **FP32**, including for prompted answers. Pass `--dtype float32` to reproduce earlier FP32 runs or use hardware without BF16 support. Changing the weight precision can change close decisions even with FP32 log-softmax.

Run metadata records `dtype` for the weights and `log_softmax_dtype` for scoring. Use the same settings when reusing scores or comparing a probe with its parent. For example, use `--dtype float32` with an older FP32 `--reuse-run` directory. The closer/farther event extension accepts `--parent-result` for a newly scored parent.

## Design audits

Run from `moonshotGPT/` with a fresh output directory for each audit.

```bash
python -m diagnostics.physical_heuristic_audit.dynamics --output-dir runs/audits/dynamics
python -m diagnostics.physical_heuristic_audit --output-dir runs/audits/physical
python -m data.physical_relations_pilot.benchmark_audit --output-dir runs/audits/relations
python -m diagnostics.custom_benchmark_audit --output-dir runs/audits/other
python -m diagnostics.custom_benchmark_audit.habituality --suite all
```

For cross-suite `C0` neutral-context and BOS answer-prior baselines across all 19 non-spatial releases, see [neutral_context_prior_probe](../diagnostics/neutral_context_prior_probe/).

Read the methods for [physical benchmarks](../diagnostics/physical_heuristic_audit/), [physical relations](physical_relations_pilot/benchmark_audit/) and [quantitative, spatial and temporal benchmarks](../diagnostics/custom_benchmark_audit/). The [dynamics comparison](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/dynamics_v0_4/report.md) helped guide wording revisions for FD17 and FD20, so its results are diagnostic.

The earlier snapshot preserves the [audit reports](https://github.com/JorgeCMurillo/GPT_Prototype/tree/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports) and [spatial results](https://github.com/JorgeCMurillo/GPT_Prototype/tree/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/spatial_probe_results). References to `runs/` describe local files.
