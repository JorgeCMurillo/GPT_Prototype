# Custom benchmarks and audits

These benchmarks use short, paired contexts and alternative outcomes to test specific inferences. Read each release manifest for the answer keys, scene groups and scoring weights. Keep variants of a scene together when splitting examples. Review sheets and pilot controls have their own status in each directory.

| Domain | Contents |
|---|---|
| [Physical relations](physical_relations_pilot/) | Fit, size including growth and shrinkage, support and coupling |
| [Physical interactions](physical_interactions_pilot/) | Applied forces, attraction, collisions, friction and heat transfer |
| [Physical dynamics](physical_dynamics_pilot/) | Six families, including rolling and sliding. The v0.4 release has 1,096 pairs. |
| [Material properties](material_properties_pilot/) | Drafts, compiled examples and review records |
| [Material dynamics](material_dynamics_pilot/) | Work in progress. The planned families have no released pairs. |
| [Quantitative properties](quantitative_properties/) | Counts, updates, comparisons and controls |
| [Temporal relations](temporal_relations_pilot/) | Order, duration and boundary cases |
| [Spatial relations](spatial_benchmark/) | Direction, distance, [everyday scenes](spatial_everyday_scenes/) and [neutral contexts](spatial_neutral_context_probe/) |
| [Target converse](target_converse_pilot/) | Matched rewordings across four domains |

## Setup and checks

Run from the repository root with Python 3.11. The audits use CPU and the English spaCy pipeline. The saved Dynamics comparison used en_core_web_sm 3.8.0.

```bash
python -m pip install -r requirements-benchmarks.txt
python -m spacy download en_core_web_sm
cd moonshotGPT
python -m pytest -q data tests/test_{cardinal*,chain_wording*,custom_benchmark*,front_behind*,left_right*,physical*,spatial_answer*,spatial_benchmark*,spatial_length*,spatial_neutral*,spatial_pair*}.py
```

The tests use the published data. Three spatial checks skip when local evaluation runs and the archived input snapshot are unavailable. Checkpoint evaluators in [scripts](../scripts/) require separate model files. Some historical spatial manifests record the original tokenizer path. For regeneration, supply your local tokenizer where required.

## Run the audits

Use fresh output directories from `moonshotGPT/`. The [Dynamics comparison](audit_reports/physical_heuristic_audit/dynamics_v0_4/report.md) checks FD17 and FD20 on both scoring axes against the archived v0.3 release. These checks informed the wording changes, so they provide diagnostic evidence.

```bash
python -m data.physical_heuristic_audit.dynamics --output-dir runs/audits/dynamics
python -m data.physical_heuristic_audit --output-dir runs/audits/physical
python -m data.physical_relations_pilot.benchmark_audit --output-dir runs/audits/relations
python -m data.custom_benchmark_audit --output-dir runs/audits/other
```

See the methods for [interactions and relations](physical_heuristic_audit/), [physical relations](physical_relations_pilot/benchmark_audit/) and [quantitative, spatial and temporal benchmarks](custom_benchmark_audit/). The [saved reports](audit_reports/) describe the versions recorded in their manifests. Rerunning on newer releases can change the results. Detailed output tables are generated locally.

## Spatial-relation probes

This directory contains the controlled spatial probes developed for the Qwen3
step-19,500 analysis. Each probe has a generator, component tables, generated
examples, an evaluator, and a README describing its design. The primary model
metric is binary choice accuracy between two complete target sentences, scored
by mean target-token log likelihood. PMI and context sensitivity are reported
separately where available.

| Concept | Probe directories | What they vary |
|---|---|---|
| Close / far | [definition](close_far_definition_probe/README.md), [situations](close_far_situation_probe/README.md), [matched evidence](close_far_evidence_probe/README.md) | Literal meaning, physical placement, distance wording, entity order, and direct labels |
| Closer / farther | [movement events](closer_farther_probe/README.md) | Numeric and nonnumeric evidence, moving entity, unchanged distance, wording length, and entity order |
| Above / below | [definition and synonyms](above_below_definition_probe/README.md), [situations](above_below_situation_probe/README.md) | Height paraphrases, static placement, target/reference movement, movement without crossing, and entity order |

The [bias reporter](spatial_bias_report/README.md) creates a common table of
answer preferences and matched-context behavior. [Compact result snapshots](spatial_probe_results/README.md)
preserve the reports and diagnostic tables from the local Qwen3 evaluation.
The model checkpoint and full token-level run outputs are not part of this
repository.

[Matched neutral contexts](spatial_neutral_context_probe/README.md) add an
uninformative C0 to 16,630 selected spatial pairs for measuring target preference
under neutral evidence. The compressed dataset, generator, provenance manifest,
and readable review examples are included; manual semantic review is pending.

Run generators from the `moonshotGPT` directory, for example:

```bash
python data/above_below_definition_probe/generate.py
```
