# Close Far

[All sets](report.md) · Pair texts, original keys and predictions (`close_far.csv`)

1,152 pairs across 6 scene groups. 0 pairs assign Target2 to Context1. There are 6 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 1152 | 6 | 12.3 | 39.1% | 66.0% | 39.5% | 57.5% |
| Target | 128 | 6 | 6.0 | 37.8% | 57.9% | 43.5% | 54.2% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  auditorium (1), courtyard (1), field (1), gym (1), hallway (1), platform (1)
- **Nouns**  bag (6), ball (6), book (6), box (6), cone (6), cup (6), distance (6), foot (6), helmet (6), key (6)
- **Verbs**  rest (6), separate (6), stand (6)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 1536/1536 | 66.7% | 0 | 768 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |
| logistic | 1536/1536 | 66.7% | 768 | 0 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |
| tree | 1536/1536 | 66.7% | 768 | 0 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 48/96 | 4.2% | 2208 | 0 | 50.0% | 50.0% | 0/48 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| final_clause | 384/768 | 33.3% | 1536 | 0 | 50.0% | 50.0% | 0/384 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 2304 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 1536/1536 | 66.7% | 0 | 768 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |
| logistic | 1536/1536 | 66.7% | 768 | 0 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |
| tree | 1536/1536 | 66.7% | 768 | 0 | 100.0% | 0.0% | 768/768 | 6 | 100.0% (100.0%–100.0%) | 83.3% |
