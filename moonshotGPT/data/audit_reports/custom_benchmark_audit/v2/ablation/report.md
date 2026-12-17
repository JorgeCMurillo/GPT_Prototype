# Contribution of domain-specific rules

The same classifiers and held-out folds are fitted twice. Generic uses only shared text features. Full adds the domain cues, including initial counts, raw numbers and relation words. Scores below give ties and unavailable answers half credit and weight each judgment equally. A score of 50% can mean all ties. See coverage and both axes (`metrics.csv`).

| Completion choice | Generic logistic | Full logistic | Generic tree | Full tree |
|---|---:|---:|---:|---:|
| static_cardinality | 51.4% | 88.6% | 52.2% | 88.6% |
| additive_updates | 50.0% | 50.0% | 50.0% | 50.0% |
| additive_updates_final_count | 50.0% | 100.0% | 50.0% | 100.0% |
| multiplicative_updates | 50.0% | 50.0% | 50.0% | 50.0% |
| multiplicative_updates_final_count | 50.0% | 100.0% | 50.0% | 100.0% |
| cardinality_invariance | 50.0% | 87.5% | 50.0% | 87.5% |
| cardinality_invariance_baseline | 50.0% | 87.5% | 50.0% | 87.5% |
| arithmetic_boundary_properties | 50.0% | 88.7% | 50.0% | 88.7% |
| arithmetic_boundary_properties_final_count | 50.0% | 100.0% | 50.0% | 100.0% |
| additive_number_variants | 50.0% | 50.0% | 50.0% | 50.0% |
| additive_number_variants_final_count | 50.0% | 100.0% | 50.0% | 100.0% |
| comparison_chains | — | — | — | — |
| comparison_chain_determinacy | 50.0% | 50.0% | 50.0% | 50.0% |
| above_below | 50.0% | 50.0% | 50.0% | 50.0% |
| close_far | 50.0% | 83.3% | 50.0% | 83.3% |
| closer_farther | 57.5% | 85.8% | 55.1% | 85.7% |
| east_west | 50.0% | 50.0% | 50.0% | 50.0% |
| front_behind | 50.0% | 50.0% | 50.0% | 50.0% |
| left_right | 50.0% | 50.0% | 50.0% | 50.0% |
| minimal_cardinal_east_west | 7.9% | 68.4% | 7.9% | 21.1% |
| minimal_cardinal_north_south | 7.9% | 68.4% | 7.9% | 21.1% |
| north_south | 50.0% | 50.0% | 50.0% | 50.0% |
| spatial_everyday_scenes | 54.3% | 57.1% | 43.6% | 54.3% |
| temporal_relations_pilot | 47.5% | 50.8% | 50.0% | 52.5% |
| temporal_relations_pilot_boundaries | 50.0% | 50.0% | 50.0% | 50.0% |

The dash marks a set with no valid context-disjoint split. Generic includes the pre-existing comparative and adjective lexicons. It tests both vocabulary and syntax. A difference between columns can reflect legitimate task information. These estimates are descriptive.

[Full audit](../report.md) · Generic models (`models.json`) · [Inputs](manifest.json)
