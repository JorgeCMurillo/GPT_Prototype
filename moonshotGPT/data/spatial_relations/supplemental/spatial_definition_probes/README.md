# Spatial definition probes

These probes test whether a model can match spatial terms to their meanings in both directions.

| Relation | Paired probes | Data |
| --- | ---: | --- |
| [Above and below](above_below_definition_probe/) | 80 | [JSONL](above_below_definition_probe/generated/probes.jsonl) |
| [North, south, east and west](cardinal_definition_probe/) | 80 | [JSONL](cardinal_definition_probe/generated/probes.jsonl) |
| [Close and far v1.0](close_far_definition_probe/) | 72 | [JSONL](close_far_definition_probe/generated/probes.jsonl) |
| [Close and far v1.1](close_far_definition_probe/v1_1/) | 90 | [JSONL](close_far_definition_probe/v1_1/generated/probes.jsonl) |

Close and far v1.1 includes all 72 v1.0 pairs plus 18 naming pairs. Use one version per evaluation to avoid counting the original pairs twice.

## Regeneration

Run these commands from `moonshotGPT/`, generating close and far v1.0 before v1.1.

```bash
python data/spatial_relations/supplemental/spatial_definition_probes/above_below_definition_probe/generate.py
python data/spatial_relations/supplemental/spatial_definition_probes/cardinal_definition_probe/generate.py
python data/spatial_relations/supplemental/spatial_definition_probes/close_far_definition_probe/generate.py
python data/spatial_relations/supplemental/spatial_definition_probes/close_far_definition_probe/v1_1/generate.py
```

See the [spatial probe index](../../../../README.md#spatial-probes) for related situation and evidence probes.
