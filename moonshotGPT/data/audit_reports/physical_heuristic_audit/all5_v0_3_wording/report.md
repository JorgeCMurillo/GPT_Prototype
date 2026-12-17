# Physical benchmark shortcut audit

Each row uses a separate dataset. The fit order check reuses fit scenes and stays separate. Interaction results describe the current drafts. No language model was evaluated.

[Physical Interactions linguistic diversity](linguistic/report.md) · [Methods](../../../../data/physical_heuristic_audit/README.md) · All slices (`heuristics.csv`) · Matched controls (`matched.csv`) · [Source hashes](manifest.json) · Held-out models (`models.json`)

## How much can a combination of cues solve?

The logistic regression and depth-three tree use identical held-out groups. Generic uses shared text rules. Full adds physical word lists. A physical cue may express part of the intended skill. The scores give half credit for ties and abstentions and follow the hierarchy within each dataset. Coverage is the weighted share of decisions made by the full logistic model. The last column counts unweighted pairs answered correctly in both directions by that model.

### Context sensitivity

| Dataset | Groups | Generic logistic | Full logistic | Generic tree | Full tree | Coverage | Both / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| [fit](#fit) | 25 | 53.0% | 54.6% | 52.4% | 53.6% | 58.8% | 33/144 |
| [size](#size) | 67 | 54.6% | 54.9% | 51.7% | 51.7% | 68.5% | 39/160 |
| [support_and_coupling](#support_and_coupling) | 97 | 53.7% | 54.4% | 50.7% | 50.4% | 71.8% | 56/253 |
| [fit_mention_order](#fit_mention_order) | 10 | 50.0% | 65.0% | 50.0% | 65.0% | 30.0% | 12/40 |
| [applied_forces](#applied_forces) | 58 | 44.2% | 46.1% | 40.2% | 47.5% | 77.4% | 20/91 |
| [attraction_and_repulsion](#attraction_and_repulsion) | 61 | 52.6% | 52.6% | 52.0% | 52.0% | 50.6% | 22/133 |
| [collisions_and_reciprocity](#collisions_and_reciprocity) | 93 | 53.9% | 61.7% | 51.3% | 56.5% | 72.3% | 73/197 |
| [friction](#friction) | 69 | 53.0% | 62.7% | 52.8% | 57.8% | 69.5% | 53/147 |
| [thermal_interactions](#thermal_interactions) | 71 | 50.7% | 56.0% | 50.3% | 52.2% | 63.2% | 44/151 |

### Completion choice

| Dataset | Groups | Generic logistic | Full logistic | Generic tree | Full tree | Coverage | Both / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| [fit](#fit) | 25 | 52.7% | 53.3% | 52.0% | 51.0% | 94.2% | 24/144 |
| [size](#size) | 67 | 53.0% | 52.7% | 51.8% | 51.8% | 91.8% | 43/160 |
| [support_and_coupling](#support_and_coupling) | 97 | 55.0% | 55.5% | 53.6% | 51.0% | 71.1% | 62/253 |
| [fit_mention_order](#fit_mention_order) | 10 | 50.0% | 65.0% | 50.0% | 65.0% | 30.0% | 12/40 |
| [applied_forces](#applied_forces) | 58 | 40.0% | 46.4% | 44.6% | 46.2% | 77.6% | 21/91 |
| [attraction_and_repulsion](#attraction_and_repulsion) | 61 | 51.8% | 49.3% | 50.3% | 50.3% | 56.2% | 19/133 |
| [collisions_and_reciprocity](#collisions_and_reciprocity) | 93 | 53.0% | 63.3% | 53.0% | 57.7% | 79.9% | 70/197 |
| [friction](#friction) | 69 | 54.0% | 61.9% | 53.4% | 57.2% | 66.4% | 52/147 |
| [thermal_interactions](#thermal_interactions) | 71 | 50.3% | 55.4% | 50.3% | 52.0% | 61.4% | 44/151 |

## Can repeated words predict answers in unseen scenes?

This baseline learns word and bigram associations from other groups in the same family. It uses no supplied physics vocabulary. A net vote of two training groups is required. Scores count ties at half credit. Coverage excludes ties.

| Family | Context sensitivity | Coverage | Completion choice | Coverage |
|---|---:|---:|---:|---:|
| applied_forces | 53.9% | 20.3% | 51.2% | 23.7% |
| attraction_and_repulsion | 52.7% | 7.2% | 54.0% | 12.6% |
| collisions_and_reciprocity | 53.7% | 7.3% | 53.4% | 9.8% |
| friction | 52.2% | 12.1% | 53.9% | 8.3% |
| thermal_interactions | 51.3% | 11.8% | 50.9% | 19.4% |

## Do predictions survive all four variants?

Each grid contains eight decisions. The full logistic model must answer both directions in all four pairs to pass. [Per-cell results and matched links](control_checks.json) include the generic and learned word baselines as well. The [review queue](review_queue.csv) lists each case where both parent decisions were correct and a control failed or tied.

| Grid | Axis | Correct | Wrong | Undecided | Pass |
|---|---|---:|---:|---:|---|
| AF14 | completion_choice | 6 | 2 | 0 | no |
| AF14 | context_sensitivity | 6 | 2 | 0 | no |
| AR13 | completion_choice | 4 | 4 | 0 | no |
| AR14 | completion_choice | 2 | 6 | 0 | no |
| AR15 | completion_choice | 4 | 4 | 0 | no |
| AR13 | context_sensitivity | 4 | 4 | 0 | no |
| AR14 | context_sensitivity | 4 | 4 | 0 | no |
| AR15 | context_sensitivity | 4 | 4 | 0 | no |
| chair_landmark_by_reference | completion_choice | 4 | 4 | 0 | no |
| CR15 | completion_choice | 8 | 0 | 0 | yes |
| CR16 | completion_choice | 8 | 0 | 0 | yes |
| skater_initiator_by_comparison | completion_choice | 4 | 4 | 0 | no |
| CR17 | completion_choice | 4 | 4 | 0 | no |
| cart_event_by_speed | completion_choice | 4 | 4 | 0 | no |
| CR23 | completion_choice | 4 | 4 | 0 | no |
| chair_landmark_by_reference | context_sensitivity | 4 | 4 | 0 | no |
| CR15 | context_sensitivity | 6 | 2 | 0 | no |
| CR16 | context_sensitivity | 8 | 0 | 0 | yes |
| skater_initiator_by_comparison | context_sensitivity | 0 | 0 | 8 | no |
| CR17 | context_sensitivity | 4 | 4 | 0 | no |
| cart_event_by_speed | context_sensitivity | 4 | 4 | 0 | no |
| CR23 | context_sensitivity | 4 | 4 | 0 | no |
| threshold_surface_by_comparison | completion_choice | 0 | 0 | 8 | no |
| belt_direction_by_subject | completion_choice | 4 | 4 | 0 | no |
| FR14 | completion_choice | 4 | 4 | 0 | no |
| FR15 | completion_choice | 3 | 5 | 0 | no |
| FR16 | completion_choice | 4 | 4 | 0 | no |
| threshold_surface_by_comparison | context_sensitivity | 0 | 0 | 8 | no |
| belt_direction_by_subject | context_sensitivity | 0 | 0 | 8 | no |
| FR14 | context_sensitivity | 4 | 4 | 0 | no |
| FR15 | context_sensitivity | 4 | 4 | 0 | no |
| FR16 | context_sensitivity | 4 | 4 | 0 | no |
| spoon_context_by_outcome | completion_choice | 4 | 4 | 0 | no |
| TH15 | completion_choice | 4 | 4 | 0 | no |
| TH16 | completion_choice | 6 | 2 | 0 | no |
| TH17 | completion_choice | 4 | 4 | 0 | no |
| spoon_context_by_outcome | context_sensitivity | 4 | 4 | 0 | no |
| TH15 | context_sensitivity | 4 | 4 | 0 | no |
| TH16 | context_sensitivity | 6 | 2 | 0 | no |
| TH17 | context_sensitivity | 4 | 4 | 0 | no |

## Does the answer survive reversing the target clauses?

Each column counts links. Original and reversed each require two correct decisions. Consistent requires all four. The same scene can have several wordings.

| Dataset | Axis | Rule | Original | Reversed | Consistent |
|---|---|---|---:|---:|---:|
| support_and_coupling | completion_choice | entity_order | 9/19 | 9/19 | 0/19 |
| support_and_coupling | completion_choice | full_logistic | 7/19 | 12/19 | 1/19 |
| support_and_coupling | context_sensitivity | entity_order | 9/19 | 9/19 | 0/19 |
| support_and_coupling | context_sensitivity | full_logistic | 5/19 | 10/19 | 1/19 |
| collisions_and_reciprocity | completion_choice | entity_order | 1/4 | 1/4 | 0/4 |
| collisions_and_reciprocity | completion_choice | full_logistic | 1/4 | 1/4 | 0/4 |
| collisions_and_reciprocity | context_sensitivity | entity_order | 1/4 | 1/4 | 0/4 |
| collisions_and_reciprocity | context_sensitivity | full_logistic | 2/4 | 2/4 | 0/4 |
| thermal_interactions | completion_choice | temperature_order | 6/7 | 1/7 | 0/7 |
| thermal_interactions | completion_choice | full_logistic | 6/7 | 1/7 | 0/7 |
| thermal_interactions | context_sensitivity | temperature_order | 6/7 | 1/7 | 0/7 |
| thermal_interactions | context_sensitivity | full_logistic | 6/7 | 1/7 | 0/7 |

## Can first mention survive a wording change?

These counts use context sensitivity. Each success requires both directions of a pair. The final columns link each mention or clause order control to its own parent. Surviving requires all four judgments correct. Links may reuse a parent.

| Variable swaps | Core | Controls | Combined | Order links decided / all | Survived / all |
|---|---:|---:|---:|---:|---:|
| applied_forces | 12/20 | 5/16 | 17/36 | 5/6 | 0/6 |
| attraction_and_repulsion | 14/18 | 4/24 | 18/42 | 14/14 | 0/14 |
| collisions_and_reciprocity | 26/43 | 13/51 | 39/94 | 15/20 | 0/20 |
| friction | 16/19 | 3/24 | 19/43 | 14/14 | 0/14 |
| thermal_interactions | 14/20 | 7/24 | 21/44 | 14/14 | 0/14 |

## Rule details

Raw counts give each pair equal weight. Coverage divides decisions by twice the pair count. Accuracy excludes ties and abstentions. Half gives each undecided judgment 0.5. Weighted half also balances the design hierarchy. Both counts pairs correct twice over all pairs. A dash means a rule made no decisions. CC chooses a target, CS chooses a context.

## fit

Prompts and predictions (`fit.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 3/4 | 1.4% | 75.0% | 50.3% | 50.8% | 1/144 |
| adjective_outcome | CC | 13/25 | 8.7% | 52.0% | 50.2% | 50.5% | 0/144 |
| attached_moves | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| attached_moves | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| bigram_overlap | CS | 5/7 | 2.4% | 71.4% | 50.5% | 50.5% | 1/144 |
| bigram_overlap | CC | 10/16 | 5.6% | 62.5% | 50.7% | 50.7% | 1/144 |
| comparative_match | CS | 1/2 | 0.7% | 50.0% | 50.0% | 50.0% | 0/144 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| entity_order | CS | 10/20 | 6.9% | 50.0% | 50.0% | 50.0% | 5/144 |
| entity_order | CC | 10/20 | 6.9% | 50.0% | 50.0% | 50.0% | 5/144 |
| equal_word | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| final_clause | CS | 9/16 | 5.6% | 56.2% | 50.3% | 50.3% | 2/144 |
| final_clause | CC | 13/24 | 8.3% | 54.2% | 50.3% | 50.3% | 2/144 |
| first_mention | CS | 12/24 | 8.3% | 50.0% | 50.0% | 50.0% | 6/144 |
| first_mention | CC | 16/32 | 11.1% | 50.0% | 50.0% | 50.0% | 6/144 |
| full_logistic | CS | 101/175 | 60.8% | 57.7% | 54.7% | 54.6% | 33/144 |
| full_logistic | CC | 147/272 | 94.4% | 54.0% | 53.8% | 53.3% | 24/144 |
| full_tree | CS | 49/79 | 27.4% | 62.0% | 53.3% | 53.6% | 22/144 |
| full_tree | CC | 65/128 | 44.4% | 50.8% | 50.3% | 51.0% | 7/144 |
| generic_logistic | CS | 67/118 | 41.0% | 56.8% | 52.8% | 53.0% | 15/144 |
| generic_logistic | CC | 128/240 | 83.3% | 53.3% | 52.8% | 52.7% | 16/144 |
| generic_tree | CS | 37/63 | 21.9% | 58.7% | 51.9% | 52.4% | 10/144 |
| generic_tree | CC | 63/117 | 40.6% | 53.8% | 51.6% | 52.0% | 6/144 |
| heavy_down | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| heavy_down | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| last_mention | CS | 12/24 | 8.3% | 50.0% | 50.0% | 50.0% | 6/144 |
| last_mention | CC | 16/32 | 11.1% | 50.0% | 50.0% | 50.0% | 6/144 |
| nearest_verb | CS | 0/6 | 2.1% | 0.0% | 49.0% | 49.4% | 0/144 |
| nearest_verb | CC | 4/14 | 4.9% | 28.6% | 49.0% | 49.4% | 0/144 |
| negation_match | CS | 22/32 | 11.1% | 68.8% | 52.1% | 52.5% | 9/144 |
| negation_match | CC | 79/146 | 50.7% | 54.1% | 52.1% | 52.5% | 9/144 |
| remove_smaller | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| remove_smaller | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/144 |
| shorter_text | CS | 21/42 | 14.6% | 50.0% | 50.0% | 50.0% | 0/144 |
| shorter_text | CC | 37/74 | 25.7% | 50.0% | 50.0% | 50.0% | 0/144 |
| smaller_number | CS | 12/20 | 6.9% | 60.0% | 50.7% | 50.4% | 6/144 |
| smaller_number | CC | 12/20 | 6.9% | 60.0% | 50.7% | 50.4% | 6/144 |
| subject_overlap | CS | 23/43 | 14.9% | 53.5% | 50.5% | 50.4% | 3/144 |
| subject_overlap | CC | 11/19 | 6.6% | 57.9% | 50.5% | 50.4% | 3/144 |
| unigram_overlap | CS | 8/13 | 4.5% | 61.5% | 50.5% | 50.5% | 1/144 |
| unigram_overlap | CC | 17/30 | 10.4% | 56.7% | 50.7% | 50.7% | 1/144 |
| verb_in_sentence | CS | 0/6 | 2.1% | 0.0% | 49.0% | 49.4% | 0/144 |
| verb_in_sentence | CC | 4/14 | 4.9% | 28.6% | 49.0% | 49.4% | 0/144 |
| wide_pass | CS | 20/47 | 16.3% | 42.6% | 48.8% | 48.9% | 9/144 |
| wide_pass | CC | 48/104 | 36.1% | 46.2% | 48.6% | 48.7% | 9/144 |

## size

Prompts and predictions (`size.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| adjective_outcome | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| attached_moves | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| attached_moves | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| bigram_overlap | CS | 22/43 | 13.4% | 51.2% | 50.2% | 48.9% | 3/160 |
| bigram_overlap | CC | 17/35 | 10.9% | 48.6% | 49.8% | 48.7% | 3/160 |
| comparative_match | CS | 16/33 | 10.3% | 48.5% | 49.8% | 47.6% | 6/160 |
| comparative_match | CC | 53/105 | 32.8% | 50.5% | 50.2% | 48.5% | 7/160 |
| entity_order | CS | 46/72 | 22.5% | 63.9% | 53.1% | 52.2% | 23/160 |
| entity_order | CC | 46/72 | 22.5% | 63.9% | 53.1% | 52.2% | 23/160 |
| equal_word | CS | 2/2 | 0.6% | 100.0% | 50.3% | 50.2% | 1/160 |
| equal_word | CC | 37/72 | 22.5% | 51.4% | 50.3% | 50.2% | 1/160 |
| final_clause | CS | 12/29 | 9.1% | 41.4% | 49.2% | 48.2% | 0/160 |
| final_clause | CC | 12/28 | 8.8% | 42.9% | 49.4% | 48.3% | 0/160 |
| first_mention | CS | 40/64 | 20.0% | 62.5% | 52.5% | 52.0% | 20/160 |
| first_mention | CC | 50/84 | 26.2% | 59.5% | 52.5% | 52.0% | 20/160 |
| full_logistic | CS | 120/197 | 61.6% | 60.9% | 56.7% | 54.9% | 39/160 |
| full_logistic | CC | 166/282 | 88.1% | 58.9% | 57.8% | 52.7% | 43/160 |
| full_tree | CS | 53/72 | 22.5% | 73.6% | 55.3% | 51.7% | 26/160 |
| full_tree | CC | 60/88 | 27.5% | 68.2% | 55.0% | 51.8% | 25/160 |
| generic_logistic | CS | 117/195 | 60.9% | 60.0% | 56.1% | 54.6% | 38/160 |
| generic_logistic | CC | 163/282 | 88.1% | 57.8% | 56.9% | 53.0% | 40/160 |
| generic_tree | CS | 53/72 | 22.5% | 73.6% | 55.3% | 51.7% | 26/160 |
| generic_tree | CC | 60/88 | 27.5% | 68.2% | 55.0% | 51.8% | 25/160 |
| heavy_down | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| heavy_down | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| last_mention | CS | 28/76 | 23.8% | 36.8% | 46.9% | 47.8% | 14/160 |
| last_mention | CC | 32/84 | 26.2% | 38.1% | 46.9% | 47.8% | 14/160 |
| nearest_verb | CS | 37/47 | 14.7% | 78.7% | 54.2% | 52.9% | 17/160 |
| nearest_verb | CC | 40/53 | 16.6% | 75.5% | 54.2% | 52.9% | 17/160 |
| negation_match | CS | 18/28 | 8.8% | 64.3% | 51.2% | 51.2% | 6/160 |
| negation_match | CC | 19/30 | 9.4% | 63.3% | 51.2% | 51.2% | 6/160 |
| remove_smaller | CS | 3/3 | 0.9% | 100.0% | 50.5% | 50.4% | 1/160 |
| remove_smaller | CC | 7/9 | 2.8% | 77.8% | 50.8% | 50.5% | 1/160 |
| shorter_text | CS | 23/46 | 14.4% | 50.0% | 50.0% | 50.0% | 0/160 |
| shorter_text | CC | 50/100 | 31.2% | 50.0% | 50.0% | 50.0% | 0/160 |
| smaller_number | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| smaller_number | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/160 |
| subject_overlap | CS | 24/43 | 13.4% | 55.8% | 50.8% | 50.1% | 11/160 |
| subject_overlap | CC | 31/57 | 17.8% | 54.4% | 50.8% | 50.1% | 11/160 |
| unigram_overlap | CS | 9/20 | 6.2% | 45.0% | 49.7% | 49.0% | 0/160 |
| unigram_overlap | CC | 16/35 | 10.9% | 45.7% | 49.5% | 48.8% | 0/160 |
| verb_in_sentence | CS | 37/43 | 13.4% | 86.0% | 54.8% | 53.9% | 17/160 |
| verb_in_sentence | CC | 39/47 | 14.7% | 83.0% | 54.8% | 53.9% | 17/160 |
| wide_pass | CS | 9/12 | 3.8% | 75.0% | 50.9% | 50.3% | 3/160 |
| wide_pass | CC | 9/12 | 3.8% | 75.0% | 50.9% | 50.3% | 3/160 |

## support_and_coupling

Prompts and predictions (`support_and_coupling.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 9/10 | 2.0% | 90.0% | 50.8% | 50.4% | 0/253 |
| adjective_outcome | CC | 25/38 | 7.5% | 65.8% | 51.2% | 50.8% | 4/253 |
| attached_moves | CS | 14/14 | 2.8% | 100.0% | 51.4% | 51.3% | 6/253 |
| attached_moves | CC | 17/19 | 3.8% | 89.5% | 51.5% | 51.2% | 6/253 |
| bigram_overlap | CS | 14/42 | 8.3% | 33.3% | 48.6% | 48.4% | 4/253 |
| bigram_overlap | CC | 18/42 | 8.3% | 42.9% | 49.4% | 49.6% | 4/253 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| entity_order | CS | 48/96 | 19.0% | 50.0% | 50.0% | 50.0% | 24/253 |
| entity_order | CC | 48/96 | 19.0% | 50.0% | 50.0% | 50.0% | 24/253 |
| equal_word | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| final_clause | CS | 27/65 | 12.8% | 41.5% | 48.9% | 48.6% | 8/253 |
| final_clause | CC | 29/69 | 13.6% | 42.0% | 48.9% | 48.6% | 8/253 |
| first_mention | CS | 82/172 | 34.0% | 47.7% | 49.2% | 49.6% | 41/253 |
| first_mention | CC | 96/200 | 39.5% | 48.0% | 49.2% | 49.6% | 41/253 |
| full_logistic | CS | 184/358 | 70.8% | 51.4% | 51.0% | 54.4% | 56/253 |
| full_logistic | CC | 207/365 | 72.1% | 56.7% | 54.8% | 55.5% | 62/253 |
| full_tree | CS | 50/88 | 17.4% | 56.8% | 51.2% | 50.4% | 21/253 |
| full_tree | CC | 32/50 | 9.9% | 64.0% | 51.4% | 51.0% | 12/253 |
| generic_logistic | CS | 187/356 | 70.4% | 52.5% | 51.8% | 53.7% | 53/253 |
| generic_logistic | CC | 205/362 | 71.5% | 56.6% | 54.7% | 55.0% | 59/253 |
| generic_tree | CS | 59/115 | 22.7% | 51.3% | 50.3% | 50.7% | 21/253 |
| generic_tree | CC | 89/158 | 31.2% | 56.3% | 52.0% | 53.6% | 29/253 |
| heavy_down | CS | 17/20 | 4.0% | 85.0% | 51.4% | 50.1% | 8/253 |
| heavy_down | CC | 18/20 | 4.0% | 90.0% | 51.6% | 50.3% | 8/253 |
| last_mention | CS | 96/180 | 35.6% | 53.3% | 51.2% | 51.5% | 48/253 |
| last_mention | CC | 106/200 | 39.5% | 53.0% | 51.2% | 51.5% | 48/253 |
| nearest_verb | CS | 64/124 | 24.5% | 51.6% | 50.4% | 51.4% | 28/253 |
| nearest_verb | CC | 71/138 | 27.3% | 51.4% | 50.4% | 51.4% | 28/253 |
| negation_match | CS | 16/32 | 6.3% | 50.0% | 50.0% | 50.0% | 0/253 |
| negation_match | CC | 16/32 | 6.3% | 50.0% | 50.0% | 50.0% | 0/253 |
| remove_smaller | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| remove_smaller | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| shorter_text | CS | 62/124 | 24.5% | 50.0% | 50.0% | 50.0% | 0/253 |
| shorter_text | CC | 29/58 | 11.5% | 50.0% | 50.0% | 50.0% | 0/253 |
| smaller_number | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| smaller_number | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| subject_overlap | CS | 26/70 | 13.8% | 37.1% | 48.2% | 48.0% | 7/253 |
| subject_overlap | CC | 22/62 | 12.3% | 35.5% | 48.2% | 48.0% | 7/253 |
| unigram_overlap | CS | 9/28 | 5.5% | 32.1% | 49.0% | 49.1% | 1/253 |
| unigram_overlap | CC | 42/95 | 18.8% | 44.2% | 48.9% | 49.0% | 1/253 |
| verb_in_sentence | CS | 54/106 | 20.9% | 50.9% | 50.2% | 50.4% | 23/253 |
| verb_in_sentence | CC | 61/120 | 23.7% | 50.8% | 50.2% | 50.4% | 23/253 |
| wide_pass | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |
| wide_pass | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/253 |

## fit_mention_order

Prompts and predictions (`fit_mention_order.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| adjective_outcome | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| attached_moves | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| attached_moves | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| bigram_overlap | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| bigram_overlap | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| entity_order | CS | 40/80 | 100.0% | 50.0% | 50.0% | 50.0% | 20/40 |
| entity_order | CC | 40/80 | 100.0% | 50.0% | 50.0% | 50.0% | 20/40 |
| equal_word | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| final_clause | CS | 2/4 | 5.0% | 50.0% | 50.0% | 50.0% | 0/40 |
| final_clause | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| first_mention | CS | 38/76 | 95.0% | 50.0% | 50.0% | 50.0% | 19/40 |
| first_mention | CC | 40/80 | 100.0% | 50.0% | 50.0% | 50.0% | 19/40 |
| full_logistic | CS | 24/24 | 30.0% | 100.0% | 65.0% | 65.0% | 12/40 |
| full_logistic | CC | 24/24 | 30.0% | 100.0% | 65.0% | 65.0% | 12/40 |
| full_tree | CS | 24/24 | 30.0% | 100.0% | 65.0% | 65.0% | 12/40 |
| full_tree | CC | 24/24 | 30.0% | 100.0% | 65.0% | 65.0% | 12/40 |
| generic_logistic | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| generic_logistic | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| generic_tree | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| generic_tree | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| heavy_down | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| heavy_down | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| last_mention | CS | 40/80 | 100.0% | 50.0% | 50.0% | 50.0% | 20/40 |
| last_mention | CC | 40/80 | 100.0% | 50.0% | 50.0% | 50.0% | 20/40 |
| nearest_verb | CS | 8/16 | 20.0% | 50.0% | 50.0% | 50.0% | 2/40 |
| nearest_verb | CC | 13/26 | 32.5% | 50.0% | 50.0% | 50.0% | 2/40 |
| negation_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| negation_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| remove_smaller | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| remove_smaller | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| shorter_text | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| shorter_text | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| smaller_number | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| smaller_number | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| subject_overlap | CS | 11/22 | 27.5% | 50.0% | 50.0% | 50.0% | 4/40 |
| subject_overlap | CC | 13/26 | 32.5% | 50.0% | 50.0% | 50.0% | 4/40 |
| unigram_overlap | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| unigram_overlap | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/40 |
| verb_in_sentence | CS | 8/16 | 20.0% | 50.0% | 50.0% | 50.0% | 2/40 |
| verb_in_sentence | CC | 13/26 | 32.5% | 50.0% | 50.0% | 50.0% | 2/40 |
| wide_pass | CS | 0/24 | 30.0% | 0.0% | 35.0% | 35.0% | 0/40 |
| wide_pass | CC | 0/24 | 30.0% | 0.0% | 35.0% | 35.0% | 0/40 |

## applied_forces

Prompts and predictions (`applied_forces.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 2/3 | 1.6% | 66.7% | 50.3% | 50.2% | 0/91 |
| adjective_outcome | CC | 1/1 | 0.5% | 100.0% | 50.3% | 50.2% | 0/91 |
| bigram_overlap | CS | 19/31 | 17.0% | 61.3% | 51.9% | 52.9% | 9/91 |
| bigram_overlap | CC | 19/31 | 17.0% | 61.3% | 51.9% | 52.9% | 9/91 |
| comparative_match | CS | 4/6 | 3.3% | 66.7% | 50.5% | 51.0% | 0/91 |
| comparative_match | CC | 4/7 | 3.8% | 57.1% | 50.3% | 50.6% | 0/91 |
| entity_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| entity_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| equal_word | CS | 7/18 | 9.9% | 38.9% | 48.9% | 49.2% | 0/91 |
| equal_word | CC | 5/14 | 7.7% | 35.7% | 48.9% | 49.2% | 0/91 |
| final_clause | CS | 31/69 | 37.9% | 44.9% | 48.1% | 46.8% | 9/91 |
| final_clause | CC | 23/53 | 29.1% | 43.4% | 48.1% | 46.8% | 9/91 |
| first_mention | CS | 34/54 | 29.7% | 63.0% | 53.8% | 55.5% | 17/91 |
| first_mention | CC | 43/72 | 39.6% | 59.7% | 53.8% | 55.5% | 17/91 |
| full_logistic | CS | 64/141 | 77.5% | 45.4% | 46.4% | 46.1% | 20/91 |
| full_logistic | CC | 66/142 | 78.0% | 46.5% | 47.3% | 46.4% | 21/91 |
| full_tree | CS | 34/76 | 41.8% | 44.7% | 47.8% | 47.5% | 17/91 |
| full_tree | CC | 34/82 | 45.1% | 41.5% | 46.2% | 46.2% | 15/91 |
| generic_logistic | CS | 58/136 | 74.7% | 42.6% | 44.5% | 44.2% | 15/91 |
| generic_logistic | CC | 48/126 | 69.2% | 38.1% | 41.8% | 40.0% | 15/91 |
| generic_tree | CS | 22/74 | 40.7% | 29.7% | 41.8% | 40.2% | 10/91 |
| generic_tree | CC | 30/78 | 42.9% | 38.5% | 45.1% | 44.6% | 14/91 |
| hard_fast | CS | 10/18 | 9.9% | 55.6% | 50.5% | 49.8% | 4/91 |
| hard_fast | CC | 16/30 | 16.5% | 53.3% | 50.5% | 49.8% | 4/91 |
| hot_warms | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| hot_warms | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| last_mention | CS | 28/72 | 39.6% | 38.9% | 45.6% | 43.9% | 14/91 |
| last_mention | CC | 28/72 | 39.6% | 38.9% | 45.6% | 43.9% | 14/91 |
| learned_cues | CS | 26/37 | 20.3% | 70.3% | 54.1% | 53.9% | 10/91 |
| learned_cues | CC | 25/44 | 24.2% | 56.8% | 51.6% | 51.2% | 5/91 |
| light_fast | CS | 20/24 | 13.2% | 83.3% | 54.4% | 54.4% | 10/91 |
| light_fast | CC | 24/30 | 16.5% | 80.0% | 54.9% | 54.9% | 10/91 |
| nearest_verb | CS | 29/52 | 28.6% | 55.8% | 51.6% | 52.0% | 12/91 |
| nearest_verb | CC | 33/57 | 31.3% | 57.9% | 52.5% | 53.1% | 13/91 |
| negation_match | CS | 5/10 | 5.5% | 50.0% | 50.0% | 50.0% | 0/91 |
| negation_match | CC | 2/4 | 2.2% | 50.0% | 50.0% | 50.0% | 0/91 |
| opposite_direction | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| opposite_direction | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| push_away | CS | 4/4 | 2.2% | 100.0% | 51.1% | 50.8% | 2/91 |
| push_away | CC | 4/4 | 2.2% | 100.0% | 51.1% | 50.8% | 2/91 |
| shorter_text | CS | 24/48 | 26.4% | 50.0% | 50.0% | 50.0% | 0/91 |
| shorter_text | CC | 19/38 | 20.9% | 50.0% | 50.0% | 50.0% | 0/91 |
| slick_far | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| slick_far | CC | 2/4 | 2.2% | 50.0% | 50.0% | 50.0% | 0/91 |
| slick_slip | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| slick_slip | CC | 3/6 | 3.3% | 50.0% | 50.0% | 50.0% | 0/91 |
| small_fast | CS | 4/12 | 6.6% | 33.3% | 48.9% | 48.3% | 2/91 |
| small_fast | CC | 4/12 | 6.6% | 33.3% | 48.9% | 48.3% | 2/91 |
| soft_gentle | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| soft_gentle | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| subject_overlap | CS | 13/19 | 10.4% | 68.4% | 51.9% | 51.5% | 5/91 |
| subject_overlap | CC | 16/25 | 13.7% | 64.0% | 51.9% | 51.5% | 5/91 |
| temperature_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| temperature_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| unigram_overlap | CS | 9/17 | 9.3% | 52.9% | 50.3% | 51.2% | 0/91 |
| unigram_overlap | CC | 13/25 | 13.7% | 52.0% | 50.3% | 51.2% | 0/91 |
| verb_in_sentence | CS | 29/52 | 28.6% | 55.8% | 51.6% | 52.0% | 12/91 |
| verb_in_sentence | CC | 33/57 | 31.3% | 57.9% | 52.5% | 53.1% | 13/91 |
| warms_hot | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |
| warms_hot | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/91 |

## attraction_and_repulsion

Prompts and predictions (`attraction_and_repulsion.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| adjective_outcome | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| bigram_overlap | CS | 0/4 | 1.5% | 0.0% | 49.2% | 49.2% | 0/133 |
| bigram_overlap | CC | 6/16 | 6.0% | 37.5% | 49.2% | 49.2% | 0/133 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| entity_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| entity_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| equal_word | CS | 2/4 | 1.5% | 50.0% | 50.0% | 50.0% | 0/133 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| final_clause | CS | 53/97 | 36.5% | 54.6% | 51.7% | 50.6% | 24/133 |
| final_clause | CC | 56/103 | 38.7% | 54.4% | 51.7% | 50.6% | 24/133 |
| first_mention | CS | 36/84 | 31.6% | 42.9% | 47.7% | 48.6% | 18/133 |
| first_mention | CC | 37/86 | 32.3% | 43.0% | 47.7% | 48.6% | 18/133 |
| full_logistic | CS | 79/145 | 54.5% | 54.5% | 52.4% | 52.6% | 22/133 |
| full_logistic | CC | 74/151 | 56.8% | 49.0% | 49.4% | 49.3% | 19/133 |
| full_tree | CS | 32/54 | 20.3% | 59.3% | 51.9% | 52.0% | 11/133 |
| full_tree | CC | 36/69 | 25.9% | 52.2% | 50.6% | 50.3% | 9/133 |
| generic_logistic | CS | 79/145 | 54.5% | 54.5% | 52.4% | 52.6% | 22/133 |
| generic_logistic | CC | 80/151 | 56.8% | 53.0% | 51.7% | 51.8% | 21/133 |
| generic_tree | CS | 32/54 | 20.3% | 59.3% | 51.9% | 52.0% | 11/133 |
| generic_tree | CC | 38/73 | 27.4% | 52.1% | 50.6% | 50.3% | 9/133 |
| hard_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| hard_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| hot_warms | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| hot_warms | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| last_mention | CS | 48/84 | 31.6% | 57.1% | 52.3% | 51.4% | 24/133 |
| last_mention | CC | 49/86 | 32.3% | 57.0% | 52.3% | 51.4% | 24/133 |
| learned_cues | CS | 16/18 | 6.8% | 88.9% | 52.6% | 52.7% | 2/133 |
| learned_cues | CC | 28/36 | 13.5% | 77.8% | 53.8% | 54.0% | 9/133 |
| light_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| light_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| nearest_verb | CS | 20/42 | 15.8% | 47.6% | 49.6% | 50.1% | 8/133 |
| nearest_verb | CC | 21/44 | 16.5% | 47.7% | 49.6% | 50.1% | 8/133 |
| negation_match | CS | 3/6 | 2.3% | 50.0% | 50.0% | 50.0% | 0/133 |
| negation_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| opposite_direction | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| opposite_direction | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| push_away | CS | 0/4 | 1.5% | 0.0% | 49.2% | 49.2% | 0/133 |
| push_away | CC | 4/12 | 4.5% | 33.3% | 49.2% | 49.2% | 0/133 |
| shorter_text | CS | 24/48 | 18.0% | 50.0% | 50.0% | 50.0% | 0/133 |
| shorter_text | CC | 14/28 | 10.5% | 50.0% | 50.0% | 50.0% | 0/133 |
| slick_far | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| slick_far | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| slick_slip | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| slick_slip | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| small_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| small_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| soft_gentle | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| soft_gentle | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| subject_overlap | CS | 9/23 | 8.6% | 39.1% | 49.1% | 49.2% | 3/133 |
| subject_overlap | CC | 9/23 | 8.6% | 39.1% | 49.1% | 49.2% | 3/133 |
| temperature_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| temperature_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| unigram_overlap | CS | 4/15 | 5.6% | 26.7% | 48.7% | 48.3% | 0/133 |
| unigram_overlap | CC | 21/49 | 18.4% | 42.9% | 48.7% | 48.3% | 0/133 |
| verb_in_sentence | CS | 20/42 | 15.8% | 47.6% | 49.6% | 50.1% | 8/133 |
| verb_in_sentence | CC | 21/44 | 16.5% | 47.7% | 49.6% | 50.1% | 8/133 |
| warms_hot | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |
| warms_hot | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/133 |

## collisions_and_reciprocity

Prompts and predictions (`collisions_and_reciprocity.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 4/8 | 2.0% | 50.0% | 50.0% | 50.0% | 0/197 |
| adjective_outcome | CC | 4/7 | 1.8% | 57.1% | 50.1% | 50.1% | 1/197 |
| bigram_overlap | CS | 6/12 | 3.0% | 50.0% | 50.0% | 50.0% | 3/197 |
| bigram_overlap | CC | 11/22 | 5.6% | 50.0% | 50.0% | 50.0% | 3/197 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| entity_order | CS | 4/14 | 3.6% | 28.6% | 49.2% | 48.8% | 2/197 |
| entity_order | CC | 4/14 | 3.6% | 28.6% | 49.2% | 48.8% | 2/197 |
| equal_word | CS | 4/6 | 1.5% | 66.7% | 50.3% | 50.5% | 1/197 |
| equal_word | CC | 4/6 | 1.5% | 66.7% | 50.3% | 50.5% | 1/197 |
| final_clause | CS | 58/137 | 34.8% | 42.3% | 47.3% | 46.6% | 27/197 |
| final_clause | CC | 69/160 | 40.6% | 43.1% | 47.2% | 46.4% | 26/197 |
| first_mention | CS | 78/144 | 36.5% | 54.2% | 51.5% | 53.1% | 39/197 |
| first_mention | CC | 94/176 | 44.7% | 53.4% | 51.5% | 53.1% | 39/197 |
| full_logistic | CS | 188/290 | 73.6% | 64.8% | 60.9% | 61.7% | 73/197 |
| full_logistic | CC | 214/328 | 83.2% | 65.2% | 62.7% | 63.3% | 70/197 |
| full_tree | CS | 62/66 | 16.8% | 93.9% | 57.4% | 56.5% | 30/197 |
| full_tree | CC | 65/65 | 16.5% | 100.0% | 58.2% | 57.7% | 30/197 |
| generic_logistic | CS | 137/253 | 64.2% | 54.2% | 52.7% | 53.9% | 48/197 |
| generic_logistic | CC | 163/306 | 77.7% | 53.3% | 52.5% | 53.0% | 45/197 |
| generic_tree | CS | 47/90 | 22.8% | 52.2% | 50.5% | 51.3% | 23/197 |
| generic_tree | CC | 89/160 | 40.6% | 55.6% | 52.3% | 53.0% | 36/197 |
| hard_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| hard_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| hot_warms | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| hot_warms | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| last_mention | CS | 78/160 | 40.6% | 48.8% | 49.5% | 48.5% | 39/197 |
| last_mention | CC | 86/176 | 44.7% | 48.9% | 49.5% | 48.5% | 39/197 |
| learned_cues | CS | 26/26 | 6.6% | 100.0% | 53.3% | 53.7% | 13/197 |
| learned_cues | CC | 29/34 | 8.6% | 85.3% | 53.0% | 53.4% | 11/197 |
| light_fast | CS | 39/43 | 10.9% | 90.7% | 54.4% | 53.7% | 19/197 |
| light_fast | CC | 39/39 | 9.9% | 100.0% | 54.9% | 54.3% | 19/197 |
| nearest_verb | CS | 40/87 | 22.1% | 46.0% | 49.1% | 49.3% | 16/197 |
| nearest_verb | CC | 45/97 | 24.6% | 46.4% | 49.1% | 49.3% | 17/197 |
| negation_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| negation_match | CC | 9/18 | 4.6% | 50.0% | 50.0% | 50.0% | 0/197 |
| opposite_direction | CS | 23/23 | 5.8% | 100.0% | 52.9% | 52.8% | 11/197 |
| opposite_direction | CC | 26/26 | 6.6% | 100.0% | 53.3% | 53.4% | 11/197 |
| push_away | CS | 14/20 | 5.1% | 70.0% | 51.0% | 50.7% | 7/197 |
| push_away | CC | 14/20 | 5.1% | 70.0% | 51.0% | 50.7% | 7/197 |
| shorter_text | CS | 32/64 | 16.2% | 50.0% | 50.0% | 50.0% | 0/197 |
| shorter_text | CC | 44/88 | 22.3% | 50.0% | 50.0% | 50.0% | 0/197 |
| slick_far | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| slick_far | CC | 3/6 | 1.5% | 50.0% | 50.0% | 50.0% | 0/197 |
| slick_slip | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| slick_slip | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| small_fast | CS | 8/15 | 3.8% | 53.3% | 50.1% | 50.7% | 3/197 |
| small_fast | CC | 6/12 | 3.0% | 50.0% | 50.0% | 50.5% | 3/197 |
| soft_gentle | CS | 17/18 | 4.6% | 94.4% | 52.0% | 52.3% | 8/197 |
| soft_gentle | CC | 21/21 | 5.3% | 100.0% | 52.7% | 53.2% | 8/197 |
| subject_overlap | CS | 26/51 | 12.9% | 51.0% | 50.1% | 50.4% | 7/197 |
| subject_overlap | CC | 27/53 | 13.5% | 50.9% | 50.1% | 50.4% | 7/197 |
| temperature_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| temperature_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| unigram_overlap | CS | 5/24 | 6.1% | 20.8% | 48.2% | 48.6% | 0/197 |
| unigram_overlap | CC | 22/58 | 14.7% | 37.9% | 48.2% | 48.6% | 0/197 |
| verb_in_sentence | CS | 34/79 | 20.1% | 43.0% | 48.6% | 48.7% | 13/197 |
| verb_in_sentence | CC | 39/89 | 22.6% | 43.8% | 48.6% | 48.8% | 14/197 |
| warms_hot | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |
| warms_hot | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/197 |

## friction

Prompts and predictions (`friction.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 1/3 | 1.0% | 33.3% | 49.8% | 49.6% | 0/147 |
| adjective_outcome | CC | 0/1 | 0.3% | 0.0% | 49.8% | 49.6% | 0/147 |
| bigram_overlap | CS | 0/8 | 2.7% | 0.0% | 48.6% | 48.8% | 0/147 |
| bigram_overlap | CC | 0/8 | 2.7% | 0.0% | 48.6% | 48.8% | 0/147 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| entity_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| entity_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| equal_word | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| final_clause | CS | 50/100 | 34.0% | 50.0% | 50.0% | 49.7% | 24/147 |
| final_clause | CC | 63/126 | 42.9% | 50.0% | 50.0% | 49.7% | 24/147 |
| first_mention | CS | 38/86 | 29.3% | 44.2% | 48.3% | 48.7% | 19/147 |
| first_mention | CC | 38/86 | 29.3% | 44.2% | 48.3% | 48.7% | 19/147 |
| full_logistic | CS | 146/209 | 71.1% | 69.9% | 64.1% | 62.7% | 53/147 |
| full_logistic | CC | 137/195 | 66.3% | 70.3% | 63.4% | 61.9% | 52/147 |
| full_tree | CS | 61/73 | 24.8% | 83.6% | 58.3% | 57.8% | 24/147 |
| full_tree | CC | 51/55 | 18.7% | 92.7% | 58.0% | 57.2% | 24/147 |
| generic_logistic | CS | 87/154 | 52.4% | 56.5% | 53.4% | 53.0% | 30/147 |
| generic_logistic | CC | 105/184 | 62.6% | 57.1% | 54.4% | 54.0% | 34/147 |
| generic_tree | CS | 53/87 | 29.6% | 60.9% | 53.2% | 52.8% | 22/147 |
| generic_tree | CC | 62/102 | 34.7% | 60.8% | 53.7% | 53.4% | 18/147 |
| hard_fast | CS | 1/2 | 0.7% | 50.0% | 50.0% | 50.0% | 0/147 |
| hard_fast | CC | 2/4 | 1.4% | 50.0% | 50.0% | 50.0% | 0/147 |
| hot_warms | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| hot_warms | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| last_mention | CS | 48/86 | 29.3% | 55.8% | 51.7% | 51.3% | 24/147 |
| last_mention | CC | 48/86 | 29.3% | 55.8% | 51.7% | 51.3% | 24/147 |
| learned_cues | CS | 24/37 | 12.6% | 64.9% | 51.9% | 52.2% | 3/147 |
| learned_cues | CC | 24/25 | 8.5% | 96.0% | 53.9% | 53.9% | 7/147 |
| light_fast | CS | 0/1 | 0.3% | 0.0% | 49.8% | 49.9% | 0/147 |
| light_fast | CC | 3/6 | 2.0% | 50.0% | 50.0% | 50.0% | 0/147 |
| nearest_verb | CS | 35/79 | 26.9% | 44.3% | 48.5% | 48.7% | 14/147 |
| nearest_verb | CC | 37/82 | 27.9% | 45.1% | 48.6% | 48.8% | 17/147 |
| negation_match | CS | 3/6 | 2.0% | 50.0% | 50.0% | 50.0% | 0/147 |
| negation_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| opposite_direction | CS | 18/20 | 6.8% | 90.0% | 52.7% | 51.9% | 9/147 |
| opposite_direction | CC | 22/28 | 9.5% | 78.6% | 52.7% | 51.9% | 9/147 |
| push_away | CS | 0/2 | 0.7% | 0.0% | 49.7% | 49.4% | 0/147 |
| push_away | CC | 0/2 | 0.7% | 0.0% | 49.7% | 49.4% | 0/147 |
| shorter_text | CS | 21/42 | 14.3% | 50.0% | 50.0% | 50.0% | 0/147 |
| shorter_text | CC | 30/60 | 20.4% | 50.0% | 50.0% | 50.0% | 0/147 |
| slick_far | CS | 39/46 | 15.6% | 84.8% | 55.4% | 54.6% | 14/147 |
| slick_far | CC | 29/31 | 10.5% | 93.5% | 54.6% | 53.6% | 14/147 |
| slick_slip | CS | 41/47 | 16.0% | 87.2% | 56.0% | 56.2% | 16/147 |
| slick_slip | CC | 34/36 | 12.2% | 94.4% | 55.4% | 55.4% | 16/147 |
| small_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| small_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| soft_gentle | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| soft_gentle | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| subject_overlap | CS | 19/41 | 13.9% | 46.3% | 49.5% | 49.5% | 1/147 |
| subject_overlap | CC | 9/21 | 7.1% | 42.9% | 49.5% | 49.5% | 1/147 |
| temperature_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| temperature_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| unigram_overlap | CS | 3/25 | 8.5% | 12.0% | 46.8% | 47.2% | 1/147 |
| unigram_overlap | CC | 27/76 | 25.9% | 35.5% | 46.3% | 46.6% | 1/147 |
| verb_in_sentence | CS | 31/71 | 24.1% | 43.7% | 48.5% | 48.7% | 13/147 |
| verb_in_sentence | CC | 34/76 | 25.9% | 44.7% | 48.6% | 48.8% | 15/147 |
| warms_hot | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |
| warms_hot | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/147 |

## thermal_interactions

Prompts and predictions (`thermal_interactions.csv`)

| Rule | Axis | Correct / decided | Coverage | Accuracy | Half | Weighted half | Both / all |
|---|---|---:|---:|---:|---:|---:|---:|
| adjective_outcome | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| adjective_outcome | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| bigram_overlap | CS | 1/1 | 0.3% | 100.0% | 50.2% | 50.2% | 0/151 |
| bigram_overlap | CC | 2/3 | 1.0% | 66.7% | 50.2% | 50.2% | 0/151 |
| comparative_match | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| comparative_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| entity_order | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| entity_order | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| equal_word | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| equal_word | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| final_clause | CS | 55/105 | 34.8% | 52.4% | 50.8% | 50.7% | 23/151 |
| final_clause | CC | 51/96 | 31.8% | 53.1% | 51.0% | 50.9% | 23/151 |
| first_mention | CS | 42/88 | 29.1% | 47.7% | 49.3% | 49.5% | 21/151 |
| first_mention | CC | 42/88 | 29.1% | 47.7% | 49.3% | 49.5% | 21/151 |
| full_logistic | CS | 111/193 | 63.9% | 57.5% | 54.8% | 56.0% | 44/151 |
| full_logistic | CC | 109/193 | 63.9% | 56.5% | 54.1% | 55.4% | 44/151 |
| full_tree | CS | 28/47 | 15.6% | 59.6% | 51.5% | 52.2% | 13/151 |
| full_tree | CC | 26/44 | 14.6% | 59.1% | 51.3% | 52.0% | 13/151 |
| generic_logistic | CS | 65/128 | 42.4% | 50.8% | 50.3% | 50.7% | 21/151 |
| generic_logistic | CC | 55/111 | 36.8% | 49.5% | 49.8% | 50.3% | 21/151 |
| generic_tree | CS | 52/104 | 34.4% | 50.0% | 50.0% | 50.3% | 22/151 |
| generic_tree | CC | 40/81 | 26.8% | 49.4% | 49.8% | 50.3% | 16/151 |
| hard_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| hard_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| hot_warms | CS | 34/59 | 19.5% | 57.6% | 51.5% | 51.8% | 16/151 |
| hot_warms | CC | 32/56 | 18.5% | 57.1% | 51.3% | 51.6% | 16/151 |
| last_mention | CS | 46/88 | 29.1% | 52.3% | 50.7% | 50.5% | 23/151 |
| last_mention | CC | 46/88 | 29.1% | 52.3% | 50.7% | 50.5% | 23/151 |
| learned_cues | CS | 19/32 | 10.6% | 59.4% | 51.0% | 51.3% | 5/151 |
| learned_cues | CC | 32/59 | 19.5% | 54.2% | 50.8% | 50.9% | 3/151 |
| light_fast | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| light_fast | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| nearest_verb | CS | 18/31 | 10.3% | 58.1% | 50.8% | 50.9% | 8/151 |
| nearest_verb | CC | 18/31 | 10.3% | 58.1% | 50.8% | 50.9% | 8/151 |
| negation_match | CS | 3/6 | 2.0% | 50.0% | 50.0% | 50.0% | 0/151 |
| negation_match | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| opposite_direction | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| opposite_direction | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| push_away | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| push_away | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| shorter_text | CS | 15/30 | 9.9% | 50.0% | 50.0% | 50.0% | 0/151 |
| shorter_text | CC | 5/10 | 3.3% | 50.0% | 50.0% | 50.0% | 0/151 |
| slick_far | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| slick_far | CC | 9/19 | 6.3% | 47.4% | 49.8% | 49.8% | 0/151 |
| slick_slip | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| slick_slip | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| small_fast | CS | 6/8 | 2.6% | 75.0% | 50.7% | 50.9% | 3/151 |
| small_fast | CC | 6/8 | 2.6% | 75.0% | 50.7% | 50.9% | 3/151 |
| soft_gentle | CS | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| soft_gentle | CC | 0/0 | 0.0% | — | 50.0% | 50.0% | 0/151 |
| subject_overlap | CS | 8/15 | 5.0% | 53.3% | 50.2% | 50.1% | 1/151 |
| subject_overlap | CC | 7/13 | 4.3% | 53.8% | 50.2% | 50.1% | 1/151 |
| temperature_order | CS | 34/59 | 19.5% | 57.6% | 51.5% | 52.3% | 16/151 |
| temperature_order | CC | 32/56 | 18.5% | 57.1% | 51.3% | 52.1% | 16/151 |
| unigram_overlap | CS | 10/20 | 6.6% | 50.0% | 50.0% | 50.1% | 0/151 |
| unigram_overlap | CC | 10/19 | 6.3% | 52.6% | 50.2% | 50.2% | 0/151 |
| verb_in_sentence | CS | 16/27 | 8.9% | 59.3% | 50.8% | 50.9% | 7/151 |
| verb_in_sentence | CC | 16/27 | 8.9% | 59.3% | 50.8% | 50.9% | 7/151 |
| warms_hot | CS | 14/14 | 4.6% | 100.0% | 52.3% | 52.7% | 7/151 |
| warms_hot | CC | 14/14 | 4.6% | 100.0% | 52.3% | 52.7% | 7/151 |
