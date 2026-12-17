# Multiplicative Updates

[All sets](report.md) · Pair texts, original keys and predictions (`multiplicative_updates.csv`)

80 pairs across 8 scene groups. 0 pairs assign Target2 to Context1. There are 8 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 24 | 8 | 18.2 | 22.1% | 40.6% | 20.0% | 50.0% |
| Target | 8 | 8 | 7.5 | 23.9% | 39.4% | 20.7% | 24.9% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (8)
- **Nouns**  bank (8), coin (8), change (4), count (4), half (2), third (2)
- **Verbs**  occur (4), change (4), take (4), double (2), triple (2)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 160 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 48/96 | 60.0% | 64 | 0 | 50.0% | 50.0% | 0/48 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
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
| raw_magnitude | 48/96 | 60.0% | 64 | 0 | 50.0% | 50.0% | 0/48 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 64/128 | 80.0% | 32 | 0 | 50.0% | 50.0% | 0/64 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| equal_word | 64/128 | 80.0% | 32 | 0 | 50.0% | 50.0% | 0/64 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |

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
| raw_magnitude | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 160 | 0 | — | — | 0/0 | 0 | — | 50.0% |
