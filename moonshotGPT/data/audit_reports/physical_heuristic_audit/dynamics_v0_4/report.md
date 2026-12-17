# Physical Dynamics shortcut audit · v0.4

The 1,096 pairs cover six families and 661 scene groups. This audit checks what text cues can solve. This audit uses the compiled v0.4 release. No language model was evaluated.

## Findings

- The first-mention rule answers four of eight decisions correctly in every one of the 22 grids. This balance holds on both scoring axes.
- **FD17** now names both colored blocks and gives each the same verb. Naming both blocks alone neutralized bigram overlap in a trial, but the logistic model still got eight of eight. With both changes it gets four.
- **FD20** already tied on bigram overlap. In v0.3 the nearer verb rule picked the wrong answer eight times in eight, so inverting it solved the whole grid. Using parallel wording for the two boards breaks that pattern.
- These results describe the revised benchmark on the same probes that motivated the edits. They cannot establish that every shortcut is gone. No checkpoint inference was run.

## Before and after

Counts are correct / wrong / tied out of eight per grid. The old results come from [v0.3](../dynamics_v0_3/report.md).

| Grid | Method | Rule | v0.3 | v0.4 |
|---|---|---|---|---|
| FD17 | completion_choice | bigram_overlap | 8 / 0 / 0 | 0 / 0 / 8 |
| FD17 | completion_choice | nearest_verb | 0 / 8 / 0 | 4 / 4 / 0 |
| FD17 | completion_choice | final_clause | 4 / 4 / 0 | 4 / 4 / 0 |
| FD17 | completion_choice | logistic | 8 / 0 / 0 | 4 / 4 / 0 |
| FD17 | completion_choice | tree | 8 / 0 / 0 | 0 / 0 / 8 |
| FD17 | context_sensitivity | bigram_overlap | 8 / 0 / 0 | 0 / 0 / 8 |
| FD17 | context_sensitivity | nearest_verb | 0 / 8 / 0 | 4 / 4 / 0 |
| FD17 | context_sensitivity | final_clause | 4 / 4 / 0 | 4 / 4 / 0 |
| FD17 | context_sensitivity | logistic | 8 / 0 / 0 | 4 / 4 / 0 |
| FD17 | context_sensitivity | tree | 8 / 0 / 0 | 0 / 0 / 8 |
| FD20 | completion_choice | bigram_overlap | 0 / 0 / 8 | 0 / 0 / 8 |
| FD20 | completion_choice | nearest_verb | 0 / 8 / 0 | 0 / 0 / 8 |
| FD20 | completion_choice | final_clause | 4 / 4 / 0 | 4 / 4 / 0 |
| FD20 | completion_choice | logistic | 8 / 0 / 0 | 4 / 4 / 0 |
| FD20 | completion_choice | tree | 8 / 0 / 0 | 0 / 0 / 8 |
| FD20 | context_sensitivity | bigram_overlap | 0 / 0 / 8 | 0 / 0 / 8 |
| FD20 | context_sensitivity | nearest_verb | 0 / 8 / 0 | 0 / 0 / 8 |
| FD20 | context_sensitivity | final_clause | 4 / 4 / 0 | 4 / 4 / 0 |
| FD20 | context_sensitivity | logistic | 8 / 0 / 0 | 4 / 4 / 0 |
| FD20 | context_sensitivity | tree | 4 / 0 / 4 | 0 / 0 / 8 |

## Methods

Scores follow the release weights. Each cell gives accuracy / coverage. Ties and abstentions earn half credit and count outside coverage. Coverage is the fraction of weighted decisions with a preference. Completion choice selects a target for each context. Context sensitivity selects a context for each target. The neutral score is 50%.

Fits use five grouped folds within each family, seed 42. Linked scenes, shared contexts and variants stay in one fold. The generic logistic regression and depth-three tree use the 12 fixed rules listed below and mirrored option orders. Learned cues use words and adjacent word pairs with net votes from at least two training groups. No Dynamics-specific dictionary was used.

## All pairs

| Rule | Completion choice | Context sensitivity | Strict grids passed (choice / sensitivity) |
|---|---:|---:|---:|
| first_mention | 50.0% / 38.9% | 50.0% / 38.9% | 0 / 0 |
| last_mention | 50.0% / 38.9% | 50.0% / 38.9% | 0 / 0 |
| entity_order | 50.0% / 1.0% | 50.0% / 1.0% | 0 / 0 |
| unigram_overlap | 49.9% / 12.4% | 49.9% / 4.8% | 0 / 0 |
| bigram_overlap | 50.4% / 5.9% | 50.4% / 5.1% | 0 / 0 |
| negation_match | 50.0% / 0.9% | 50.0% / 0.7% | 0 / 0 |
| comparative_match | 49.9% / 0.1% | 49.9% / 0.2% | 0 / 0 |
| nearest_verb | 49.7% / 25.8% | 49.9% / 24.6% | 0 / 0 |
| subject_overlap | 50.1% / 9.7% | 50.1% / 12.0% | 0 / 0 |
| final_clause | 50.0% / 44.0% | 50.0% / 41.4% | 0 / 0 |
| adjective_outcome | 50.1% / 1.7% | 50.1% / 0.6% | 0 / 0 |
| shorter_text | 50.0% / 14.6% | 50.0% / 19.7% | 0 / 0 |
| logistic | 48.5% / 61.4% | 48.0% / 63.5% | 0 / 0 |
| tree | 47.9% / 33.0% | 47.8% / 32.3% | 0 / 0 |
| learned_cues | 52.7% / 15.2% | 52.8% / 12.4% | 0 / 0 |

A strict pass requires all eight decisions to be correct in the same grid. Each axis has 22 grids.

## Learned word associations

| Family or subset | Completion choice | Context sensitivity |
|---|---:|---:|
| gravity_and_slopes | 51.4% / 10.9% | 53.1% / 11.3% |
| buoyancy_and_density | 50.6% / 23.6% | 50.8% / 12.3% |
| fluid_drag_and_lift | 52.5% / 20.1% | 52.8% / 15.6% |
| elasticity_and_restoring_motion | 57.2% / 18.9% | 56.2% / 17.9% |
| rotation_rolling_and_pivots | 51.9% / 5.7% | 51.4% / 4.0% |
| kinematics_and_inertial_frames | 52.7% / 12.1% | 52.5% / 13.3% |
| rolling_vs_sliding | 52.1% / 4.2% | 54.2% / 8.3% |

## Files

All slices (`heuristics.csv`) · Decisions (`decisions.csv`) · Controls (`matched.csv`) · Grids (`grids.json`) · Model fits (`models.json`) · [Release hash and versions](manifest.json)

Run `python -m data.physical_heuristic_audit.dynamics --output-dir NEW_DIRECTORY` from moonshotGPT.
