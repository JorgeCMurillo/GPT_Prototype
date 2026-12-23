# Custom benchmark designs

Choose a **design** to read what it tests, or open **examples** to read the paired contexts and expected answers. The [35 everyday spatial scenes](data/spatial_everyday_scenes/generated/review_examples.md) cover seven relations in one short review sheet.

| Design | What the design varies | Examples |
| --- | --- | --- |
| [Physical relations](data/physical_relations_pilot/) | Dimensions, clearance, contact or support | [Fit](data/physical_relations_pilot/fit/generated/review.md) · [Size](data/physical_relations_pilot/size/generated/review.md) · [Support and coupling](data/physical_relations_pilot/support_and_coupling/generated/review.md) |
| [Physical interactions](data/physical_interactions_pilot/) | Applied forces, collisions, friction, heat transfer or attraction | [Five families](data/physical_interactions_pilot/generated/review.md) |
| [Physical dynamics](data/physical_dynamics_pilot/) | Conditions that affect motion, such as slope, drag or buoyancy | [Six families](data/physical_dynamics_pilot/generated/review.md) · [Rolling and sliding](data/physical_dynamics_pilot/rolling_cue_review.md) |
| [Material properties](data/material_properties_pilot/) | What a material can contain, withstand or transmit | [Draft pairs](data/material_properties_pilot/generated/review.md) |
| [Material dynamics](data/material_dynamics_pilot/) | How materials flow, mix, heat up, age or burn | [806 pairs](data/material_dynamics_pilot/generated/review.md) · [Answer keys](data/material_dynamics_pilot/generated/pairs.jsonl) |
| [Agent properties](data/agent_properties_pilot/) | What a person perceives, believes, wants, can do, chooses or feels | [1,054 pairs](data/agent_properties_pilot/generated/review.md) · [Answer keys](data/agent_properties_pilot/generated/pairs.jsonl) |
| [Social properties](data/social_properties_pilot/) | How dispositions such as sociability, honesty and reliability shape behavior | [592 pairs](data/social_properties_pilot/generated/review.md) · [Answer keys](data/social_properties_pilot/generated/pairs.jsonl) |
| [Social relations](data/social_relations_pilot/) | Who knows, supervises, helps or owes whom, and how shared goals affect decisions | [1,162 pairs](data/social_relations_pilot/generated/review.md) · [Answer keys](data/social_relations_pilot/generated/pairs.jsonl) |
| [Social interactions](data/social_interactions_pilot/) | How people help or hinder each other, respond to requests, agree or disagree, and use threats or incentives | [475 pairs](data/social_interactions_pilot/generated/review.md) · [Answer keys](data/social_interactions_pilot/generated/pairs.jsonl) |
| [Quantitative properties](data/quantitative_properties/) | Counts, transfers, arithmetic or evidence about relative amounts | [State updates](data/quantitative_properties/state_updates/generated/review.md) · [Comparison chains](data/quantitative_properties/comparison_chains/generated/review.md) |
| [Spatial relations](#spatial-probes) | Direction, viewpoint, distance or movement | [Everyday scenes](data/spatial_everyday_scenes/generated/review_examples.md) · [Neutral controls](data/spatial_neutral_context_probe/generated/review_examples.md) |
| [Temporal relations](data/temporal_relations_pilot/) | Event order, duration or overlap | [Pairs and boundary cases](data/temporal_relations_pilot/generated/review.md) |
| [Equivalent comparisons](data/target_converse_pilot/) | Two ways to phrase the same comparison while keeping the contexts fixed | [Side-by-side wording](data/target_converse_pilot/generated/review.md) |

## Spatial probes

The [definition probes](data/spatial_definition_probes/) test how models match spatial terms to their meanings.

| Relation | Designs |
| --- | --- |
| Above and below | [Definitions](data/spatial_definition_probes/above_below_definition_probe/) · [Height and movement](data/above_below_situation_probe/) · [Counterexamples](data/above_below_situation_probe/counterexamples/) · [26 example pairs](data/above_below_situation_probe/counterexamples/generated/review.md) |
| Left and right | [Fixed frame](data/left_right_situation_probe/) |
| Front and behind | [Compact scenes](data/front_behind_situation_probe/) |
| North, south, east and west | [Definitions](data/spatial_definition_probes/cardinal_definition_probe/) · [Situations](data/cardinal_situation_probe/) · [Minimal relations](data/cardinal_situation_probe/minimal_relations/) · [Observer turns](data/cardinal_situation_probe/observer_turn/) |
| Close and far | [Definitions](data/spatial_definition_probes/close_far_definition_probe/) · [Situations](data/close_far_situation_probe/) · [Matched evidence](data/close_far_evidence_probe/) |
| Closer and farther | [Movement](data/closer_farther_probe/) · [Nonnumeric evidence](data/closer_farther_probe/non_numeric/) · [Event variants](data/closer_farther_probe/event_extension/) · [Both objects move](data/closer_farther_probe/both_move_minimal/) |

See the [six-category scoring design](data/spatial_benchmark/) for how the selected spatial probes are weighted.

## Working with the designs

Each suite under [data](data/) describes its own coverage and review status. Where available, `generated/` contains the compiled examples, answer keys and release manifest. For model evaluation or design checks, see the [setup and test instructions](data/README.md#setup-and-checks).
