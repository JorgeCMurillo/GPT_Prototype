# Comparison Chains

[All sets](report.md) · Pair texts, original keys and predictions (`comparison_chains.csv`)

90 pairs across 15 scene groups. 0 pairs assign Target2 to Context1. There are 1 distinct split groups after joining scenes with reused contexts.

All scenes connect through shared contexts. Learned predictions are omitted.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 42 | 15 | 14.4 | 5.6% | 14.6% | 7.0% | 26.4% |
| Target | 21 | 15 | 8.0 | 17.1% | 35.1% | 15.6% | 20.0% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  coin inventories (15)
- **Nouns**  coin (15), number (14)
- **Verbs**  None

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 102/144 | 80.0% | 36 | 0 | 70.8% | 29.2% | 12/54 | 15 | 76.7% (63.3%–90.0%) | 66.7% |
| bigram_overlap | 66/108 | 60.0% | 72 | 0 | 61.1% | 38.9% | 0/42 | 11 | 68.2% (54.5%–81.8%) | 56.7% |
| negation_match | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 36/72 | 40.0% | 108 | 0 | 50.0% | 50.0% | 0/18 | 9 | 50.0% (22.2%–77.8%) | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 108/144 | 80.0% | 36 | 0 | 75.0% | 25.0% | 24/60 | 15 | 74.4% (65.6%–83.3%) | 70.0% |
| adjective_outcome | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 84/120 | 66.7% | 60 | 0 | 70.0% | 30.0% | 0/36 | 15 | 72.2% (63.3%–81.1%) | 63.3% |
| last_relation | 84/120 | 66.7% | 60 | 0 | 70.0% | 30.0% | 0/36 | 15 | 72.2% (63.3%–81.1%) | 63.3% |
| raw_magnitude | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 96/144 | 80.0% | 36 | 0 | 66.7% | 33.3% | 24/72 | 12 | 66.7% (54.2%–79.2%) | 63.3% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 60/72 | 40.0% | 108 | 0 | 83.3% | 16.7% | 12/24 | 8 | 87.5% (68.8%–100.0%) | 63.3% |
| bigram_overlap | 66/120 | 66.7% | 60 | 0 | 55.0% | 45.0% | 0/54 | 11 | 59.1% (50.0%–72.7%) | 53.3% |
| negation_match | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 18/36 | 20.0% | 144 | 0 | 50.0% | 50.0% | 0/0 | 6 | 50.0% (16.7%–83.3%) | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 60/120 | 66.7% | 60 | 0 | 50.0% | 50.0% | 0/60 | 10 | 50.0% (50.0%–50.0%) | 50.0% |
| final_clause | 60/84 | 46.7% | 96 | 0 | 71.4% | 28.6% | 12/36 | 12 | 75.0% (62.5%–87.5%) | 60.0% |
| adjective_outcome | 0/0 | 0.0% | 180 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 72/144 | 80.0% | 36 | 0 | 50.0% | 50.0% | 0/72 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 48/48 | 26.7% | 132 | 0 | 100.0% | 0.0% | 0/0 | 12 | 100.0% (100.0%–100.0%) | 63.3% |
| last_relation | 48/48 | 26.7% | 132 | 0 | 100.0% | 0.0% | 0/0 | 12 | 100.0% (100.0%–100.0%) | 63.3% |
| raw_magnitude | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| initial_counts | 0/0 | 0.0% | 0 | 180 | — | — | 0/0 | 0 | — | 50.0% |
| equal_word | 48/48 | 26.7% | 132 | 0 | 100.0% | 0.0% | 24/24 | 4 | 100.0% (100.0%–100.0%) | 63.3% |
