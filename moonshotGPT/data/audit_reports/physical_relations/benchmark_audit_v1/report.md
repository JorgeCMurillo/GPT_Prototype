# Physical relations benchmark audit

538 minimal pairs across 189 scenes. These are text-only shortcut tests. No language model was evaluated.

## Surface diversity

Means over 500 draws of one unique text per sampled scene. Each ratio divides distinct sequences by all sequences in that draw. Longer texts offer more chances to repeat words. Compare columns at similar lengths.

| Category | Text | Scenes per draw | Words | Unigrams | Bigrams | POS trigrams | Full POS patterns |
|---|---|---:|---:|---:|---:|---:|---:|
| fit | Context | 25 | 14.0 | 47.4% | 83.0% | 42.0% | 98.6% |
| fit | Target | 25 | 8.3 | 52.6% | 85.6% | 39.9% | 91.4% |
| size | Context | 25 | 17.8 | 44.3% | 82.3% | 37.4% | 99.1% |
| size | Target | 25 | 9.6 | 43.2% | 77.9% | 33.4% | 90.5% |
| support_and_coupling | Context | 25 | 17.5 | 44.2% | 86.7% | 35.1% | 100.0% |
| support_and_coupling | Target | 25 | 5.9 | 54.5% | 89.4% | 39.7% | 72.8% |

## Topics across scenes

Topic tags are provisional. Each scene contributes once. Nouns and verbs come from the contexts. Shared words identify scenes worth reviewing together, including different questions about similar objects.

| Category | Frequent nouns by scene count | Frequent verbs by scene count |
|---|---|---|
| fit | space (6), opening (6), metal (5), height (4), path (3) | sit (9), slide (6), hit (5), hold (5), fix (4) |
| size | length (15), width (10), area (6), block (5), oak (5) | match (8), keep (7), fill (6), check (6), lay (6) |
| support_and_coupling | end (15), box (9), tray (9), brick (8), board (7) | sit (21), hold (20), lift (17), touch (13), set (13) |

| Provisional topic | fit | size | support_and_coupling |
|---|---:|---:|---:|
| kitchen and tableware | 3 | 6 | 18 |
| construction and woodwork | 0 | 13 | 13 |
| household and personal items | 1 | 9 | 11 |
| books and stationery | 1 | 9 | 9 |
| packing and storage | 3 | 2 | 14 |
| food and drink | 0 | 12 | 4 |
| transport and travel | 7 | 0 | 7 |
| crafts and play | 0 | 6 | 7 |
| tools and hardware | 3 | 3 | 6 |
| measurement and demonstrations | 0 | 5 | 7 |
| buildings and access | 7 | 0 | 1 |
| outdoor spaces and utilities | 0 | 2 | 0 |

### Shared objects across physical families

Examples ranked by noun Jaccard similarity with at least two nouns in common.

| Scene A | Scene B | Shared nouns | Jaccard |
|---|---|---|---:|
| bowl_tray_clamp_negation | trays_tilt_reverse | steel, tray | 50.0% |
| bowl_tray_clamp_negation | trays_tilt_role_swap | steel, tray | 50.0% |
| plank_bridge_reverse | plank_oak_pine_support_swap | block, end, plank | 50.0% |
| plank_bridge_reverse | plank_redundant_middle_block | block, end, plank, span | 50.0% |
| olive_gold_tin_cans | tins_depth_lid_swap | gold, olive, tin | 42.9% |
| jar_marbles | jar_depth_vs_lid_invert | jar, marble | 40.0% |
| centered_coaster_covering | coaster_radius_equality | circle, coaster | 40.0% |
| centered_coaster_covering | plank_length_width | oak, pine | 40.0% |

## Shortcut tests

Each pair supplies two decisions per axis. Completion choice holds a context fixed. Context sensitivity holds a target fixed. Coverage counts decisive comparisons. Accuracy excludes ties and unavailable decisions. Both counts pairs with two correct decisions out of those with two decisive comparisons. The last column gives every tie or abstention half credit.

Scene accuracy averages decisive accuracy equally across covered scenes. Intervals resample those scenes with replacement at the 2.5th and 97.5th percentiles. Sparse slices and repeated comparisons warrant caution. The learned rows use five held-out scene folds per category. Intervals condition on the fitted predictions.

### fit

0.19-rigid-fit-opening-controls-pilot · 144 pairs · 25 scenes · [Inspect pair IDs by rule](review_fit.md)

#### Completion Choice

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 24 | 8.3% | 50.0% | 50.0% | 6/12 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| last_mention | 24 | 8.3% | 50.0% | 50.0% | 6/12 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| entity_order | 20 | 6.9% | 50.0% | 50.0% | 5/10 | 5 | 50.0% (50.0%–50.0%) | 50.0% |
| unigram_overlap | 32 | 11.1% | 56.2% | 43.8% | 1/15 | 11 | 57.3% (50.0%–68.2%) | 50.7% |
| bigram_overlap | 12 | 4.2% | 66.7% | 33.3% | 1/5 | 5 | 70.0% (50.0%–90.0%) | 50.7% |
| negation_match | 140 | 48.6% | 54.3% | 45.7% | 9/70 | 23 | 55.4% (50.8%–60.2%) | 52.1% |
| comparative_match | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| smaller_number | 20 | 6.9% | 60.0% | 40.0% | 6/10 | 2 | 60.0% (60.0%–60.0%) | 50.7% |
| nearest_verb | 6 | 2.1% | 0.0% | 100.0% | 0/2 | 2 | 0.0% (0.0%–0.0%) | 49.0% |
| subject_overlap | 21 | 7.3% | 57.1% | 42.9% | 3/10 | 7 | 54.8% (42.9%–71.4%) | 50.5% |
| final_clause | 24 | 8.3% | 54.2% | 45.8% | 2/12 | 9 | 52.8% (50.0%–58.3%) | 50.3% |
| adjective_outcome | 28 | 9.7% | 50.0% | 50.0% | 0/13 | 9 | 50.0% (33.3%–66.7%) | 50.0% |
| shorter_text | 66 | 22.9% | 50.0% | 50.0% | 0/33 | 17 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 6 | 2.1% | 0.0% | 100.0% | 0/2 | 2 | 0.0% (0.0%–0.0%) | 49.0% |
| logistic | 246 | 85.4% | 54.1% | 45.9% | 22/123 | 24 | 53.6% (49.8%–57.0%) | 53.5% |
| tree | 120 | 41.7% | 52.5% | 47.5% | 6/60 | 19 | 53.9% (48.9%–59.2%) | 51.0% |

#### Context Sensitivity

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 24 | 8.3% | 50.0% | 50.0% | 6/12 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| last_mention | 24 | 8.3% | 50.0% | 50.0% | 6/12 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| entity_order | 20 | 6.9% | 50.0% | 50.0% | 5/10 | 5 | 50.0% (50.0%–50.0%) | 50.0% |
| unigram_overlap | 13 | 4.5% | 61.5% | 38.5% | 1/6 | 6 | 62.5% (50.0%–79.2%) | 50.5% |
| bigram_overlap | 5 | 1.7% | 80.0% | 20.0% | 1/2 | 2 | 87.5% (75.0%–100.0%) | 50.5% |
| negation_match | 32 | 11.1% | 68.8% | 31.2% | 9/16 | 13 | 71.2% (46.2%–92.3%) | 52.1% |
| comparative_match | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| smaller_number | 20 | 6.9% | 60.0% | 40.0% | 6/10 | 2 | 60.0% (60.0%–60.0%) | 50.7% |
| nearest_verb | 6 | 2.1% | 0.0% | 100.0% | 0/2 | 2 | 0.0% (0.0%–0.0%) | 49.0% |
| subject_overlap | 47 | 16.3% | 53.2% | 46.8% | 3/23 | 14 | 51.9% (48.5%–57.1%) | 50.5% |
| final_clause | 22 | 7.6% | 54.5% | 45.5% | 2/11 | 7 | 57.1% (50.0%–71.4%) | 50.3% |
| adjective_outcome | 2 | 0.7% | 50.0% | 50.0% | 0/0 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| shorter_text | 38 | 13.2% | 50.0% | 50.0% | 0/19 | 13 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 6 | 2.1% | 0.0% | 100.0% | 0/2 | 2 | 0.0% (0.0%–0.0%) | 49.0% |
| logistic | 130 | 45.1% | 56.9% | 43.1% | 21/64 | 22 | 55.7% (49.1%–62.9%) | 53.1% |
| tree | 52 | 18.1% | 65.4% | 34.6% | 15/26 | 14 | 68.0% (47.1%–86.6%) | 52.8% |

### size

0.9-size-volume-pilot · 160 pairs · 67 scenes · [Inspect pair IDs by rule](review_size.md)

#### Completion Choice

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 84 | 26.2% | 59.5% | 40.5% | 20/42 | 27 | 58.3% (44.1%–72.2%) | 52.5% |
| last_mention | 84 | 26.2% | 38.1% | 61.9% | 14/42 | 27 | 40.7% (27.5%–54.9%) | 46.9% |
| entity_order | 72 | 22.5% | 63.9% | 36.1% | 23/36 | 22 | 62.5% (45.1%–78.8%) | 53.1% |
| unigram_overlap | 35 | 10.9% | 45.7% | 54.3% | 0/17 | 12 | 44.6% (34.2%–51.7%) | 49.5% |
| bigram_overlap | 35 | 10.9% | 48.6% | 51.4% | 3/17 | 12 | 52.1% (33.3%–70.8%) | 49.8% |
| negation_match | 30 | 9.4% | 63.3% | 36.7% | 6/15 | 9 | 77.8% (55.6%–94.4%) | 51.2% |
| comparative_match | 105 | 32.8% | 50.5% | 49.5% | 7/52 | 31 | 51.6% (40.3%–62.9%) | 50.2% |
| smaller_number | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 53 | 16.6% | 75.5% | 24.5% | 17/25 | 20 | 77.1% (62.1%–90.8%) | 54.2% |
| subject_overlap | 57 | 17.8% | 54.4% | 45.6% | 11/28 | 21 | 49.6% (33.3%–65.5%) | 50.8% |
| final_clause | 28 | 8.8% | 42.9% | 57.1% | 0/13 | 10 | 38.5% (25.0%–51.0%) | 49.4% |
| adjective_outcome | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 100 | 31.2% | 50.0% | 50.0% | 0/50 | 27 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 47 | 14.7% | 83.0% | 17.0% | 17/22 | 17 | 87.7% (77.9%–96.6%) | 54.8% |
| logistic | 282 | 88.1% | 57.8% | 42.2% | 40/141 | 63 | 58.2% (50.2%–65.6%) | 56.9% |
| tree | 88 | 27.5% | 68.2% | 31.8% | 25/44 | 25 | 69.1% (52.2%–83.8%) | 55.0% |

#### Context Sensitivity

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 64 | 20.0% | 62.5% | 37.5% | 20/32 | 22 | 61.4% (43.2%–78.0%) | 52.5% |
| last_mention | 76 | 23.8% | 36.8% | 63.2% | 14/38 | 24 | 38.5% (23.6%–54.9%) | 46.9% |
| entity_order | 72 | 22.5% | 63.9% | 36.1% | 23/36 | 22 | 62.5% (47.0%–77.7%) | 53.1% |
| unigram_overlap | 20 | 6.2% | 45.0% | 55.0% | 0/9 | 8 | 43.8% (25.0%–62.5%) | 49.7% |
| bigram_overlap | 43 | 13.4% | 51.2% | 48.8% | 3/20 | 11 | 49.2% (28.8%–70.5%) | 50.2% |
| negation_match | 28 | 8.8% | 64.3% | 35.7% | 6/14 | 11 | 72.7% (54.5%–90.9%) | 51.2% |
| comparative_match | 33 | 10.3% | 48.5% | 51.5% | 6/16 | 14 | 48.2% (23.2%–73.2%) | 49.8% |
| smaller_number | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 47 | 14.7% | 78.7% | 21.3% | 17/22 | 18 | 81.5% (63.9%–95.4%) | 54.2% |
| subject_overlap | 43 | 13.4% | 55.8% | 44.2% | 11/21 | 17 | 51.0% (30.4%–70.6%) | 50.8% |
| final_clause | 29 | 9.1% | 41.4% | 58.6% | 0/14 | 12 | 37.5% (25.0%–50.0%) | 49.2% |
| adjective_outcome | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 46 | 14.4% | 50.0% | 50.0% | 0/23 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 43 | 13.4% | 86.0% | 14.0% | 17/20 | 16 | 91.7% (82.3%–100.0%) | 54.8% |
| logistic | 195 | 60.9% | 60.0% | 40.0% | 38/97 | 55 | 60.3% (51.1%–69.6%) | 56.1% |
| tree | 72 | 22.5% | 73.6% | 26.4% | 26/36 | 24 | 73.8% (56.6%–88.2%) | 55.3% |

### support_and_coupling

support_and_coupling_v0_1 · 234 pairs · 97 scenes · [Inspect pair IDs by rule](review_support_and_coupling.md)

#### Completion Choice

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 162 | 34.6% | 47.5% | 52.5% | 32/81 | 39 | 49.6% (41.0%–58.5%) | 49.1% |
| last_mention | 162 | 34.6% | 53.7% | 46.3% | 39/81 | 39 | 53.0% (44.0%–62.4%) | 51.3% |
| entity_order | 60 | 12.8% | 50.0% | 50.0% | 15/30 | 18 | 50.0% (33.3%–66.7%) | 50.0% |
| unigram_overlap | 95 | 20.3% | 44.2% | 55.8% | 1/45 | 28 | 44.3% (39.3%–48.5%) | 48.8% |
| bigram_overlap | 42 | 9.0% | 42.9% | 57.1% | 4/20 | 11 | 52.3% (31.8%–72.7%) | 49.4% |
| negation_match | 32 | 6.8% | 50.0% | 50.0% | 0/16 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| comparative_match | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| smaller_number | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 108 | 23.1% | 42.6% | 57.4% | 16/49 | 29 | 52.0% (38.8%–64.7%) | 48.3% |
| subject_overlap | 54 | 11.5% | 33.3% | 66.7% | 5/25 | 14 | 33.9% (19.6%–50.0%) | 48.1% |
| final_clause | 69 | 14.7% | 42.0% | 58.0% | 8/31 | 24 | 40.6% (29.2%–52.1%) | 48.8% |
| adjective_outcome | 38 | 8.1% | 65.8% | 34.2% | 4/16 | 11 | 66.7% (48.5%–84.8%) | 51.3% |
| shorter_text | 58 | 12.4% | 50.0% | 50.0% | 0/29 | 25 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 94 | 20.1% | 42.6% | 57.4% | 13/42 | 26 | 50.3% (37.8%–62.8%) | 48.5% |
| logistic | 324 | 69.2% | 53.4% | 46.6% | 42/160 | 82 | 51.0% (46.4%–55.8%) | 52.4% |
| tree | 159 | 34.0% | 50.9% | 49.1% | 31/76 | 42 | 46.6% (36.1%–56.4%) | 50.3% |

#### Context Sensitivity

| Rule | Decided | Coverage | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 136 | 29.1% | 47.1% | 52.9% | 32/68 | 33 | 49.5% (39.4%–59.6%) | 49.1% |
| last_mention | 144 | 30.8% | 54.2% | 45.8% | 39/72 | 36 | 53.2% (43.1%–63.4%) | 51.3% |
| entity_order | 60 | 12.8% | 50.0% | 50.0% | 15/30 | 18 | 50.0% (33.3%–66.7%) | 50.0% |
| unigram_overlap | 28 | 6.0% | 32.1% | 67.9% | 1/10 | 11 | 25.0% (9.1%–45.5%) | 48.9% |
| bigram_overlap | 42 | 9.0% | 33.3% | 66.7% | 4/20 | 11 | 43.2% (20.5%–65.9%) | 48.5% |
| negation_match | 32 | 6.8% | 50.0% | 50.0% | 0/16 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| comparative_match | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| smaller_number | 0 | 0.0% | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 96 | 20.5% | 41.7% | 58.3% | 16/43 | 27 | 52.2% (38.3%–66.0%) | 48.3% |
| subject_overlap | 62 | 13.2% | 35.5% | 64.5% | 5/29 | 15 | 34.9% (21.3%–47.8%) | 48.1% |
| final_clause | 65 | 13.9% | 41.5% | 58.5% | 8/29 | 20 | 37.5% (25.0%–51.2%) | 48.8% |
| adjective_outcome | 10 | 2.1% | 90.0% | 10.0% | 0/0 | 6 | 83.3% (50.0%–100.0%) | 50.9% |
| shorter_text | 124 | 26.5% | 50.0% | 50.0% | 0/62 | 33 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 82 | 17.5% | 41.5% | 58.5% | 13/36 | 24 | 50.3% (36.1%–63.5%) | 48.5% |
| logistic | 320 | 68.4% | 52.2% | 47.8% | 44/156 | 75 | 51.2% (45.3%–57.1%) | 51.5% |
| tree | 117 | 25.0% | 49.6% | 50.4% | 21/56 | 30 | 41.5% (32.2%–50.5%) | 49.9% |

## Matched fit controls

Completion choice on the predeclared matched subsets. Rotations are excluded from the dimension test.

| Rule | Condition | Decisions | Accuracy |
|---|---|---:|---:|
| entity_order | successful_entity_position=first | 10 | 100.0% |
| entity_order | successful_entity_position=second | 10 | 0.0% |
| smaller_number | varying_dimension_owner=object | 8 | 100.0% |
| smaller_number | varying_dimension_owner=opening | 8 | 0.0% |

## Review files

- Results by category, family, skill and scene (`heuristics.csv`) and pair decisions with original text (`pairs.csv`). In d1 and d2, 1 means correct, −1 wrong, 0 tied and blank unavailable.
- Diversity (`diversity.csv`) and POS patterns and template entropy (`patterns.json`).
- Scene inventory (`scenes.csv`) and all cross-scene overlaps (`overlap.csv`).
- Fold assignments, coefficients and trees (`models.json`) and [run settings and hashes](manifest.json).
