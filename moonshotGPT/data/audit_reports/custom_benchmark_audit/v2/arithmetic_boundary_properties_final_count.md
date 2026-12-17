# Arithmetic Boundary Properties Final Count

[All sets](report.md) · Pair texts, original keys and predictions (`arithmetic_boundary_properties_final_count.csv`)

124 pairs across 16 scene groups. 0 pairs assign Target2 to Context1. There are 3 distinct split groups after joining scenes with reused contexts.

Only 3 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 13 | 16 | 7.0 | 8.5% | 13.9% | 5.0% | 6.2% |
| Target | 8 | 16 | 7.7 | 12.2% | 21.1% | 10.0% | 12.5% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (16)
- **Nouns**  coin (16)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 52/104 | 41.9% | 144 | 0 | 50.0% | 50.0% | 0/52 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 46/92 | 37.1% | 156 | 0 | 50.0% | 50.0% | 10/20 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 104/208 | 83.9% | 40 | 0 | 50.0% | 50.0% | 0/104 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 46/92 | 37.1% | 156 | 0 | 50.0% | 50.0% | 10/20 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |
| equal_word | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |
| tree | 248/248 | 100.0% | 0 | 0 | 100.0% | 0.0% | 124/124 | 16 | 100.0% (100.0%–100.0%) | 100.0% |
