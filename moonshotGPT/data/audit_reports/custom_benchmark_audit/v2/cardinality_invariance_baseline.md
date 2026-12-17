# Cardinality Invariance Baseline

[All sets](report.md) · Pair texts, original keys and predictions (`cardinality_invariance_baseline.csv`)

40 pairs across 4 scene groups. 0 pairs assign Target2 to Context1. There are 4 distinct split groups after joining scenes with reused contexts.

Only 4 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 12 | 4 | 7.8 | 35.4% | 62.9% | 43.5% | 50.0% |
| Target | 32 | 4 | 8.5 | 50.6% | 77.2% | 47.9% | 67.9% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  arranged_pieces (1), groups_of_people (1), loose_objects (1), natural_collections (1)
- **Nouns**  tile (1), player (1), team (1), button (1), pebble (1)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 16/32 | 40.0% | 48 | 0 | 50.0% | 50.0% | 0/16 | 4 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 16/32 | 40.0% | 48 | 0 | 50.0% | 50.0% | 4/8 | 4 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 60/60 | 75.0% | 0 | 20 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |
| equal_word | 32/64 | 80.0% | 16 | 0 | 50.0% | 50.0% | 0/32 | 4 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 60/60 | 75.0% | 20 | 0 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |
| tree | 60/60 | 75.0% | 20 | 0 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 80 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 16/32 | 40.0% | 48 | 0 | 50.0% | 50.0% | 4/8 | 4 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 60/60 | 75.0% | 0 | 20 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |
| equal_word | 0/0 | 0.0% | 80 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 60/60 | 75.0% | 20 | 0 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |
| tree | 60/60 | 75.0% | 20 | 0 | 100.0% | 0.0% | 30/30 | 3 | 100.0% (100.0%–100.0%) | 87.5% |
