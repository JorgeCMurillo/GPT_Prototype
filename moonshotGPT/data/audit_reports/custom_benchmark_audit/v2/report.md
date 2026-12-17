# Custom benchmark diversity and artifact audit

All estimates use text only. Each set was evaluated separately. Core, pilot, candidate, control and supplemental rows can overlap. Do not pool them.

**How to read the table**  Logistic regression and the depth-three tree use held-out scenes. The percentage gives accuracy among decisive completion choices. The fraction in parentheses counts decided judgments out of all judgments. The last column assigns half credit to ties and abstentions for logistic regression. Click a set for the full results on both axes.

## Quantitative Properties

| Set | Role | Pairs | Scenes | Folds | Logistic | Tree | Half credit |
|---|---|---:|---:|---:|---:|---:|---:|
| [static_cardinality](static_cardinality.md) | core | 992 | 11 | 5 | 90.5% (1888/1984) | 97.5% (1612/1984) | 88.6% |
| [additive_updates](additive_updates.md) | core | 120 | 6 | 5 | — (0/240) | — (0/240) | 50.0% |
| [additive_updates_final_count](additive_updates_final_count.md) | control | 120 | 6 | 2 | 100.0% (240/240) | 100.0% (240/240) | 100.0% |
| [multiplicative_updates](multiplicative_updates.md) | core | 80 | 8 | 5 | — (0/160) | — (0/160) | 50.0% |
| [multiplicative_updates_final_count](multiplicative_updates_final_count.md) | control | 80 | 8 | 3 | 100.0% (160/160) | 100.0% (160/160) | 100.0% |
| [cardinality_invariance](cardinality_invariance.md) | core | 160 | 16 | 5 | 100.0% (240/320) | 100.0% (240/320) | 87.5% |
| [cardinality_invariance_baseline](cardinality_invariance_baseline.md) | control | 40 | 4 | 4 | 100.0% (60/80) | 100.0% (60/80) | 87.5% |
| [arithmetic_boundary_properties](arithmetic_boundary_properties.md) | core | 124 | 16 | 5 | 88.7% (248/248) | 91.4% (232/248) | 88.7% |
| [arithmetic_boundary_properties_final_count](arithmetic_boundary_properties_final_count.md) | control | 124 | 16 | 3 | 100.0% (248/248) | 100.0% (248/248) | 100.0% |
| [additive_number_variants](additive_number_variants.md) | diagnostic | 720 | 6 | 5 | — (0/1440) | — (0/1440) | 50.0% |
| [additive_number_variants_final_count](additive_number_variants_final_count.md) | control | 720 | 6 | 2 | 100.0% (1440/1440) | 100.0% (1440/1440) | 100.0% |
| [comparison_chains](comparison_chains.md) | core | 90 | 15 | 0 | — | — | — |
| [comparison_chain_determinacy](comparison_chain_determinacy.md) | core | 24 | 4 | 2 | — (0/48) | — (0/48) | 50.0% |

## Spatial

| Set | Role | Pairs | Scenes | Folds | Logistic | Tree | Half credit |
|---|---|---:|---:|---:|---:|---:|---:|
| [above_below](above_below.md) | core | 2,304 | 12 | 5 | — (0/4608) | — (0/4608) | 50.0% |
| [close_far](close_far.md) | core | 1,152 | 6 | 5 | 100.0% (1536/2304) | 100.0% (1536/2304) | 83.3% |
| [closer_farther](closer_farther.md) | core | 9,324 | 3 | 2 | 87.6% (17784/18648) | 100.0% (13320/18648) | 85.8% |
| [east_west](east_west.md) | core | 648 | 9 | 5 | — (0/1296) | — (0/1296) | 50.0% |
| [front_behind](front_behind.md) | supplement | 212 | 10 | 5 | 50.0% (344/424) | — (0/424) | 50.0% |
| [left_right](left_right.md) | core | 2,304 | 12 | 5 | — (0/4608) | — (0/4608) | 50.0% |
| [minimal_cardinal_east_west](minimal_cardinal_east_west.md) | supplement | 19 | 6 | 5 | 68.4% (38/38) | 21.1% (38/38) | 68.4% |
| [minimal_cardinal_north_south](minimal_cardinal_north_south.md) | supplement | 19 | 6 | 5 | 68.4% (38/38) | 21.1% (38/38) | 68.4% |
| [north_south](north_south.md) | core | 648 | 9 | 5 | — (0/1296) | — (0/1296) | 50.0% |

## Spatial Everyday Scenes

| Set | Role | Pairs | Scenes | Folds | Logistic | Tree | Half credit |
|---|---|---:|---:|---:|---:|---:|---:|
| [spatial_everyday_scenes](spatial_everyday_scenes.md) | candidate | 35 | 35 | 5 | 59.3% (54/70) | 56.5% (46/70) | 57.1% |

## Temporal Relations Pilot

| Set | Role | Pairs | Scenes | Folds | Logistic | Tree | Half credit |
|---|---|---:|---:|---:|---:|---:|---:|
| [temporal_relations_pilot](temporal_relations_pilot.md) | pilot | 30 | 30 | 5 | 51.2% (41/60) | 54.1% (37/60) | 50.8% |
| [temporal_relations_pilot_boundaries](temporal_relations_pilot_boundaries.md) | pairwise boundary diagnostic | 9 | 3 | 3 | — (0/18) | — (0/18) | 50.0% |

## Interpretation and data

A scene is a source-defined situation or design, including all its wording and number variants. Matching context texts connect scenes into indivisible cross-validation groups. Zero folds means only one group remained. Small numbers of groups limit generalization.

Boundary diagnostics show the three binary contrasts within each three-way set. They do not estimate three-way choice accuracy. No model checkpoint or benchmark score was used.

- All rules and slices (`heuristics.csv`) · Surface diversity (`diversity.csv`) · POS patterns (`patterns.json`)
- Scene inventory (`scenes.csv`) · Shared terms across scenes (`overlap.csv`)
- Folds, coefficients and trees (`models.json`) · [Versions and hashes](manifest.json)
