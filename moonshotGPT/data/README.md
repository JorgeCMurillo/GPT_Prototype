# Benchmark files

The [design catalog](../README.md) groups the suites by topic and links directly to readable examples. For a first look, try [everyday spatial scenes](spatial_everyday_scenes/generated/review_examples.md), [fit and clearance](physical_relations_pilot/fit/generated/review.md) or [equivalent comparisons](target_converse_pilot/generated/review.md).

## Reading a suite

- Start with the suite README for its scope, release version and review status. Files ending in `_draft.md` describe individual families where available.
- Open the review sheets in `generated/` to compare contexts and answers. For machine-readable pairs, look for `pairs.jsonl` or `probes.jsonl`.
- Use the suite's answer keys, grouping rules and scoring weights. Keep variants of the same scene together when splitting examples.
- For spatial tasks, see the [probe index](../README.md#spatial-probes), [definition probes](spatial_definition_probes/), [balanced score](spatial_benchmark/) and [answer preference checks](spatial_bias_report/).

## Setup and checks

To run the tests, start at the repository root with Python 3.11. The CPU audits use spaCy with the English pipeline. The original dynamics comparison used `en_core_web_sm` 3.8.0.

```bash
python -m pip install -r requirements-benchmarks.txt
python -m spacy download en_core_web_sm
cd moonshotGPT
python -m pytest -q -rs data tests
```

Three spatial checks skip when local evaluation runs or an archived input snapshot are unavailable. The [model evaluators](../scripts/) need separate checkpoints. Some spatial generators also need a local tokenizer. Check the suite README before regenerating files.

## Design audits

Run from `moonshotGPT/` with a fresh output directory for each audit.

```bash
python -m data.physical_heuristic_audit.dynamics --output-dir runs/audits/dynamics
python -m data.physical_heuristic_audit --output-dir runs/audits/physical
python -m data.physical_relations_pilot.benchmark_audit --output-dir runs/audits/relations
python -m data.custom_benchmark_audit --output-dir runs/audits/other
```

Read the methods for [physical benchmarks](physical_heuristic_audit/), [physical relations](physical_relations_pilot/benchmark_audit/) and [quantitative, spatial and temporal benchmarks](custom_benchmark_audit/). The [dynamics comparison](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/dynamics_v0_4/report.md) helped guide wording revisions for FD17 and FD20, so its results are diagnostic.

The earlier snapshot preserves the [audit reports](https://github.com/JorgeCMurillo/GPT_Prototype/tree/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports) and [spatial results](https://github.com/JorgeCMurillo/GPT_Prototype/tree/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/spatial_probe_results). References to `runs/` describe local files.
