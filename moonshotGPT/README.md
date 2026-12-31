# Custom benchmark designs

The [data directory](data/) has one folder for each of the 12 domains. The [overall score](evaluation/aggregation.py) weights each domain equally. See [diagnostics](diagnostics/) for separate tests of wording and shortcut use.

Start with the [theoretical foundations](../README.md#theoretical-foundations) for the papers, physical principles and examples behind individual contrasts.

Seven domains load [counterbalanced mention orders](evaluation/mention_order/) from their own `order_controls.csv` files. Social Properties already includes its controls in the compiled release. The examples and counts below refer to the source releases.

| Design | What the design varies | Examples |
| --- | --- | --- |
| [Physical relations](data/physical_relations_pilot/) | Dimensions, clearance, contact or support | [Fit](data/physical_relations_pilot/fit/generated/review.md) · [Size](data/physical_relations_pilot/size/generated/review.md) · [Support and coupling](data/physical_relations_pilot/support_and_coupling/generated/review.md) |
| [Physical interactions](data/physical_interactions_pilot/) | Applied forces, collisions, friction, heat transfer or attraction | [Five families](data/physical_interactions_pilot/generated/review.md) |
| [Physical dynamics](data/physical_dynamics_pilot/) | Conditions that affect motion, such as slope, drag or buoyancy | [Six families](data/physical_dynamics_pilot/generated/review.md) · [Rolling and sliding](data/physical_dynamics_pilot/rolling_cue_review.md) |
| [Material properties](data/material_properties_pilot/) | What a material can contain, withstand or transmit | [Draft pairs](data/material_properties_pilot/generated/review.md) |
| [Material dynamics](data/material_dynamics_pilot/) | How materials flow, mix, heat up, age or burn | [806 pairs](data/material_dynamics_pilot/generated/review.md) · [Answer keys](data/material_dynamics_pilot/generated/pairs.jsonl) |
| [Agent properties](data/agent_properties_pilot/) | What a person perceives, believes, wants, can do, chooses or feels | [1,054 pairs](data/agent_properties_pilot/generated/review.md) · [Answer keys](data/agent_properties_pilot/generated/pairs.jsonl) |
| [Social properties](data/social_properties_pilot/) | How dispositions such as sociability, honesty and reliability shape behavior | [647 pairs](data/social_properties_pilot/generated/review.md) · [Answer keys](data/social_properties_pilot/generated/pairs.jsonl) |
| [Social relations](data/social_relations_pilot/) | Who knows, supervises, helps or owes whom, and how shared goals affect decisions | [1,162 pairs](data/social_relations_pilot/generated/review.md) · [Answer keys](data/social_relations_pilot/generated/pairs.jsonl) |
| [Social interactions](data/social_interactions_pilot/) | How people help or hinder each other, respond to requests, agree or disagree, and use threats or incentives | [481 pairs](data/social_interactions_pilot/generated/review.md) · [Answer keys](data/social_interactions_pilot/generated/pairs.jsonl) |
| [Quantitative properties](data/quantitative_properties/) | Counts, transfers, arithmetic or evidence about relative amounts | [State updates](data/quantitative_properties/state_updates/generated/review.md) · [Comparison chains](data/quantitative_properties/comparison_chains/generated/review.md) |
| [Spatial relations](data/spatial_relations/) | Direction, position, distance and movement | [Six scored categories](data/spatial_relations/) · [Supplemental probes](data/spatial_relations/supplemental/) |
| [Temporal relations](data/temporal_relations_pilot/) | Event order, duration or overlap | [Pairs and boundary cases](data/temporal_relations_pilot/generated/review.md) |

## Spatial probes

The [spatial benchmark](data/spatial_relations/) scores above/below, left/right, north/south, east/west, close/far and closer/farther. The [supplemental index](data/spatial_relations/supplemental/) lists separate diagnostics and the [35 everyday spatial scenes](data/spatial_relations/supplemental/spatial_everyday_scenes/generated/review_examples.md).

## Working with the designs

Each suite under [data](data/) describes its own coverage and review status. Where available, `generated/` contains the compiled examples, answer keys and release manifest. For model evaluation or design checks, see the [setup and test instructions](data/README.md#setup-and-checks).

**Claim scope.** These suites evaluate behavioral sensitivity to elementary regularities under controlled minimal-pair contrasts and matched controls—not direct evidence of internal mental-model representations or how many internal steps a model executes. Interpret `completion_choice` alongside `ewok_context_sensitivity` and neutral-context (`C0`) / BOS answer-prior diagnostics.
