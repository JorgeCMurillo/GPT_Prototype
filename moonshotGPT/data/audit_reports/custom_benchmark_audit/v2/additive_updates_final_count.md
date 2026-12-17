# Additive Updates Final Count

[All sets](report.md) · Pair texts, original keys and predictions (`additive_updates_final_count.csv`)

120 pairs across 6 scene groups. 0 pairs assign Target2 to Context1. There are 2 distinct split groups after joining scenes with reused contexts.

Only 2 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 6 | 6 | 7.0 | 19.7% | 30.2% | 13.3% | 16.7% |
| Target | 16 | 6 | 8.0 | 34.1% | 55.2% | 29.3% | 43.3% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (6)
- **Nouns**  coin (6)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 24/48 | 20.0% | 192 | 0 | 50.0% | 50.0% | 0/24 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| bigram_overlap | 24/48 | 20.0% | 192 | 0 | 50.0% | 50.0% | 0/24 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 24/48 | 20.0% | 192 | 0 | 50.0% | 50.0% | 0/24 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 48/96 | 40.0% | 144 | 0 | 50.0% | 50.0% | 0/48 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 48/96 | 40.0% | 144 | 0 | 50.0% | 50.0% | 12/24 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 96/192 | 80.0% | 48 | 0 | 50.0% | 50.0% | 0/96 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 240 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 48/96 | 40.0% | 144 | 0 | 50.0% | 50.0% | 12/24 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 0/0 | 0.0% | 240 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 240/240 | 100.0% | 0 | 0 | 100.0% | 0.0% | 120/120 | 6 | 100.0% (100.0%–100.0%) | 100.0% |
