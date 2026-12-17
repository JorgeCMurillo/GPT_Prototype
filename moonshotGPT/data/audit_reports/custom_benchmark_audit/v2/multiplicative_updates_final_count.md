# Multiplicative Updates Final Count

[All sets](report.md) · Pair texts, original keys and predictions (`multiplicative_updates_final_count.csv`)

80 pairs across 8 scene groups. 0 pairs assign Target2 to Context1. There are 3 distinct split groups after joining scenes with reused contexts.

Only 3 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 13 | 8 | 7.0 | 17.0% | 27.9% | 10.0% | 12.5% |
| Target | 8 | 8 | 7.5 | 23.9% | 39.4% | 20.7% | 24.9% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (8)
- **Nouns**  coin (8)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 32/64 | 40.0% | 96 | 0 | 50.0% | 50.0% | 0/32 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 32/64 | 40.0% | 96 | 0 | 50.0% | 50.0% | 8/16 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 64/128 | 80.0% | 32 | 0 | 50.0% | 50.0% | 0/64 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 32/64 | 40.0% | 96 | 0 | 50.0% | 50.0% | 8/16 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 160/160 | 100.0% | 0 | 0 | 100.0% | 0.0% | 80/80 | 8 | 100.0% (100.0%–100.0%) | 100.0% |
