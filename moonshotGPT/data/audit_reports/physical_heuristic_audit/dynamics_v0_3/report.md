# Physical Dynamics shortcut audit · v0.3

The 1,096 pairs cover six families and 661 scene groups. This audit checks what text cues can solve. No language model was evaluated and the benchmark files are unchanged.

## Findings

- The first-mention rule answers four of eight decisions correctly in every one of the 22 grids. This balance holds on both scoring axes.
- **FD17** has a wording shortcut. The bare block is called “tan block” or “pink block” while the canopy block loses the noun after its color. The shared color and noun identify the answer in all eight decisions, even when mention order and weight change. Shortening the shared opening to “Two blocks fall together.” and adding “block” after the canopy color in memory makes all eight bigram comparisons tie on both axes. This checks only that shortcut.
- **FD20** also merits review. Logistic regression on generic cues solves all eight grid decisions on both axes. The depth-three tree does so on completion choice. Check the subject and clause patterns when order reverses.
- Learned associations perform best in elasticity and restoring motion. An association can encode some of the intended knowledge. Inspect the items before attributing a model score to a shortcut.
- The 13 rolling and sliding pairs form just four scene groups. Limited coverage makes these estimates exploratory.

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
| bigram_overlap | 50.5% / 6.1% | 50.5% / 5.3% | 1 / 1 |
| negation_match | 50.0% / 0.9% | 50.0% / 0.7% | 0 / 0 |
| comparative_match | 49.9% / 0.1% | 49.9% / 0.2% | 0 / 0 |
| nearest_verb | 49.5% / 26.1% | 49.6% / 24.9% | 0 / 0 |
| subject_overlap | 50.0% / 9.8% | 50.0% / 12.2% | 0 / 0 |
| final_clause | 50.0% / 44.0% | 50.0% / 41.4% | 0 / 0 |
| adjective_outcome | 50.1% / 1.7% | 50.1% / 0.6% | 0 / 0 |
| shorter_text | 50.0% / 14.6% | 50.0% / 19.7% | 0 / 0 |
| logistic | 49.2% / 61.4% | 49.0% / 63.5% | 2 / 2 |
| tree | 48.6% / 34.2% | 48.4% / 33.1% | 2 / 1 |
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
