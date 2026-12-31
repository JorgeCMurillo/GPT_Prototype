# Custom benchmark designs

[Browse the design catalog](moonshotGPT/README.md) for the 12 scored domains, with links to the examples and source files. To see how a pair works, open the [everyday spatial scenes](moonshotGPT/data/spatial_relations/supplemental/spatial_everyday_scenes/generated/review_examples.md) or the [temporal pilot](moonshotGPT/data/temporal_relations_pilot/generated/review.md).

## Theoretical foundations

The paired contexts and possible outcomes follow the [EWoK evaluation format](https://aclanthology.org/2025.tacl-1.57/). Open a domain to see which sources informed its design and how each idea translates into a test. The item codes beside the examples let you find the exact wording in the linked drafts.

| Domain | Foundation | What to check in an example |
| --- | --- | --- |
| [Social properties](moonshotGPT/data/social_properties_pilot/README.md#theoretical-foundations) | HEXACO, correspondent inference, the person–situation debate, agency and communion | Does a small voluntary gift tell us more about generosity than a large mandatory fee? |
| [Social relations](moonshotGPT/data/social_relations_pilot/README.md#theoretical-foundations) | Bugental's social domains, relational norms and social interdependence theory | Can two people who dislike each other still win together as teammates? |
| [Social interactions](moonshotGPT/data/social_interactions_pilot/README.md#theoretical-foundations) | Hinde on interactions, research on helping and hindering, Clark on joint projects | If someone means to help but makes the task harder, what was the actual effect? |
| [Physical relations](moonshotGPT/data/physical_relations_pilot/README.md#theoretical-foundations) | Piagetian conservation and infant research on support and containment | When milk moves to a narrower jar, what happens to its volume and depth? |
| [Physical interactions](moonshotGPT/data/physical_interactions_pilot/README.md#physical-principles) | Newton's laws, momentum, friction, heat transfer and electromagnetism | Which way does a person in a rolling chair move when pushing against a railing? |
| [Physical dynamics](moonshotGPT/data/physical_dynamics_pilot/README.md#physical-principles) | Classical mechanics and fluid mechanics | Why does the same gate turn more easily when pushed farther from its hinges? |

[Agent properties](moonshotGPT/data/agent_properties_pilot/README.md#related-research) includes a comparison with false-belief research. The original brief names EWoK as its starting point.

For [Material properties](moonshotGPT/data/material_properties_pilot/), [Material dynamics](moonshotGPT/data/material_dynamics_pilot/), [Quantitative properties](moonshotGPT/data/quantitative_properties/), [Spatial relations](moonshotGPT/data/spatial_relations/) and [Temporal relations](moonshotGPT/data/temporal_relations_pilot/), the design notes describe the regularities being tested without naming a founding theory or paper.

## Working with the benchmarks

The [cross-domain diagnostics](moonshotGPT/diagnostics/) include wording controls, answer preferences and shortcut audits. Each benchmark keeps its own mention-order controls.

The [benchmark files and checks](moonshotGPT/data/README.md) include generators, scoring instructions and tests. You can read the examples directly on GitHub.

## Claim scope

These benchmarks measure **behavioral sensitivity to focal world-knowledge regularities under controlled minimal-pair contrasts**—alongside invariance to matched wording, entity-order, and competing-cue manipulations. High accuracy indicates reliable behavioral tracking of the tested dependency under the evaluated scoring axis (`ewok_context_sensitivity` and `completion_choice`), not direct proof of internal mental-model representations or a specific internal reasoning mechanism.
