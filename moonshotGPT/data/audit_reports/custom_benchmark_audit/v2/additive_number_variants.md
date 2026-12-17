# Additive Number Variants

[All sets](report.md) · Pair texts, original keys and predictions (`additive_number_variants.csv`)

720 pairs across 6 scene groups. 0 pairs assign Target2 to Context1. There are 6 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 108 | 6 | 16.7 | 29.4% | 56.9% | 30.7% | 100.0% |
| Target | 16 | 6 | 8.0 | 34.1% | 55.2% | 29.3% | 43.3% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (6)
- **Nouns**  coin (6), change (4), bank (2), count (2), banker (2)
- **Verbs**  give (4), receive (2), occur (2), change (2)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 240/480 | 33.3% | 960 | 0 | 50.0% | 50.0% | 0/240 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| bigram_overlap | 192/384 | 26.7% | 1056 | 0 | 50.0% | 50.0% | 0/192 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 288/576 | 40.0% | 864 | 0 | 50.0% | 50.0% | 0/288 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 432/864 | 60.0% | 576 | 0 | 50.0% | 50.0% | 0/432 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 576/1152 | 80.0% | 288 | 0 | 50.0% | 50.0% | 0/576 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| equal_word | 576/1152 | 80.0% | 288 | 0 | 50.0% | 50.0% | 0/576 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 1440 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 1440 | 0 | — | — | 0/0 | 0 | — | 50.0% |
