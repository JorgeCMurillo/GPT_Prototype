# Arithmetic Boundary Properties

[All sets](report.md) · Pair texts, original keys and predictions (`arithmetic_boundary_properties.csv`)

124 pairs across 16 scene groups. 0 pairs assign Target2 to Context1. There are 16 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 42 | 16 | 19.4 | 9.4% | 18.9% | 11.5% | 25.0% |
| Target | 8 | 16 | 7.7 | 12.2% | 21.1% | 10.0% | 12.5% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (16)
- **Nouns**  change (16), coin (16), bank (14), count (12), multiplie (6), banker (2)
- **Verbs**  occur (16), divide (6), receive (2), give (2)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 248 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 52/104 | 41.9% | 144 | 0 | 50.0% | 50.0% | 0/52 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| bigram_overlap | 8/16 | 6.5% | 232 | 0 | 50.0% | 50.0% | 0/8 | 2 | 50.0% (50.0%–50.0%) | 50.0% |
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
| raw_magnitude | 52/104 | 41.9% | 144 | 0 | 50.0% | 50.0% | 8/32 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 212/232 | 93.5% | 16 | 0 | 91.4% | 8.6% | 96/116 | 16 | 87.5% (78.1%–96.9%) | 88.7% |
| equal_word | 104/208 | 83.9% | 40 | 0 | 50.0% | 50.0% | 0/104 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 220/248 | 100.0% | 0 | 0 | 88.7% | 11.3% | 96/124 | 16 | 87.5% (75.0%–96.9%) | 88.7% |
| tree | 212/232 | 93.5% | 16 | 0 | 91.4% | 8.6% | 96/116 | 16 | 87.5% (75.0%–96.9%) | 88.7% |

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
| raw_magnitude | 36/72 | 29.0% | 176 | 0 | 50.0% | 50.0% | 8/16 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 192/192 | 77.4% | 56 | 0 | 100.0% | 0.0% | 96/96 | 12 | 100.0% (100.0%–100.0%) | 88.7% |
| equal_word | 0/0 | 0.0% | 248 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 192/192 | 77.4% | 56 | 0 | 100.0% | 0.0% | 96/96 | 12 | 100.0% (100.0%–100.0%) | 88.7% |
| tree | 192/192 | 77.4% | 56 | 0 | 100.0% | 0.0% | 96/96 | 12 | 100.0% (100.0%–100.0%) | 88.7% |
