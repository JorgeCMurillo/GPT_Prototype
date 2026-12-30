# Custom benchmark designs

[Browse the design catalog](moonshotGPT/README.md) for the 12 scored domains, with links to the examples and source files. To see how a pair works, open the [everyday spatial scenes](moonshotGPT/data/spatial_relations/supplemental/spatial_everyday_scenes/generated/review_examples.md) or the [temporal pilot](moonshotGPT/data/temporal_relations_pilot/generated/review.md).

| Topic | Designs |
| --- | --- |
| Objects and motion | [Physical relations](moonshotGPT/data/physical_relations_pilot/) · [Physical interactions](moonshotGPT/data/physical_interactions_pilot/) · [Physical dynamics](moonshotGPT/data/physical_dynamics_pilot/) |
| Materials | [Material properties](moonshotGPT/data/material_properties_pilot/) · [Material dynamics](moonshotGPT/data/material_dynamics_pilot/) |
| People | [Agent properties](moonshotGPT/data/agent_properties_pilot/) · [Social properties](moonshotGPT/data/social_properties_pilot/) · [Social relations](moonshotGPT/data/social_relations_pilot/) · [Social interactions](moonshotGPT/data/social_interactions_pilot/) |
| Quantity, space and time | [Quantitative properties](moonshotGPT/data/quantitative_properties/) · [Spatial relations](moonshotGPT/data/spatial_relations/) · [Temporal relations](moonshotGPT/data/temporal_relations_pilot/) |

The [cross-domain diagnostics](moonshotGPT/diagnostics/) include wording controls, answer preferences and shortcut audits. Each benchmark keeps its own mention-order controls.

The [benchmark files and checks](moonshotGPT/data/README.md) include generators, scoring instructions and tests. You can read the examples directly on GitHub.

## Claim scope

These benchmarks measure **behavioral sensitivity to focal world-knowledge regularities under controlled minimal-pair contrasts**—alongside invariance to matched wording, entity-order, and competing-cue manipulations. High accuracy indicates reliable behavioral tracking of the tested dependency under the evaluated scoring axis (`ewok_context_sensitivity` and `completion_choice`), not direct proof of internal mental-model representations or a specific internal reasoning mechanism.
