# Archived flexible-material and fluid examples

These 15 pairs from fit v0.2 are excluded from the active rigid-body suite.
Original IDs, wording, annotations, and gold evidence are preserved in
[pairs.jsonl](pairs.jsonl); [review.md](review.md) provides a readable copy.
[cases.py](cases.py) preserves the authored `add_case` definitions without
importing the active generator. [manifest.json](manifest.json) records provenance
and reasons for each scenario's exclusion.

| Scenario | IDs | Reason | Possible reuse |
| --- | --- | --- | --- |
| `strap_bundle` | F15a–d | A wrapping strap changes shape. | Flexible-object reach and enclosure. |
| `mud_boots` | F18a–d | Flow and sealing assumptions. | Fluids, overflow, and protective containers. |
| `hamper_lid` | F19a–d | Compressible and rearrangeable clothes. | Deformation and compression, with force assumptions. |
| `stream_stone` | F20a–c | Fluid level and surface wetness. | Submergence; separate exposed from dry. |

The archive is frozen and is not regenerated or loaded by the active generator
or reporter. Reuse requires a separate dataset/category and fresh wording review;
these archived gold annotations do not establish natural-language entailment.
Original IDs remain reserved and should not be assigned to different scenarios.
