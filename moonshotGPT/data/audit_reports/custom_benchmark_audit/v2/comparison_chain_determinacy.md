# Comparison Chain Determinacy

[All sets](report.md) · Pair texts, original keys and predictions (`comparison_chain_determinacy.csv`)

24 pairs across 4 scene groups. 0 pairs assign Target2 to Context1. There are 2 distinct split groups after joining scenes with reused contexts.

Only 2 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 36 | 4 | 13.0 | 21.9% | 41.7% | 24.2% | 58.9% |
| Target | 6 | 4 | 13.0 | 26.7% | 36.8% | 31.0% | 46.7% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (4)
- **Nouns**  coin (4), number (3)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 24/48 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/24 | 4 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 18/36 | 75.0% | 12 | 0 | 50.0% | 50.0% | 0/18 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| bigram_overlap | 12/24 | 50.0% | 24 | 0 | 50.0% | 50.0% | 0/12 | 2 | 50.0% (50.0%–50.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 18/36 | 75.0% | 12 | 0 | 50.0% | 50.0% | 0/18 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| final_clause | 6/12 | 25.0% | 36 | 0 | 50.0% | 50.0% | 0/6 | 2 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 18/36 | 75.0% | 12 | 0 | 50.0% | 50.0% | 0/18 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 0 | 48 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 18/36 | 75.0% | 12 | 0 | 50.0% | 50.0% | 0/18 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 48 | 0 | — | — | 0/0 | 0 | — | 50.0% |
