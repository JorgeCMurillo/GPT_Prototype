# Cardinality Invariance

[All sets](report.md) · Pair texts, original keys and predictions (`cardinality_invariance.csv`)

160 pairs across 16 scene groups. 0 pairs assign Target2 to Context1. There are 16 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 48 | 16 | 15.3 | 24.9% | 46.3% | 23.0% | 62.5% |
| Target | 32 | 16 | 8.5 | 14.7% | 32.6% | 13.4% | 24.4% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  arranged_pieces (4), groups_of_people (4), loose_objects (4), natural_collections (4)
- **Nouns**  tile (4), player (4), team (4), button (4), pebble (4), circle (2), arrangement (2), table (2), row (1), quarter (1)
- **Verbs**  turn (3), rearrange (1), divide (1), rotate (1), slide (1), change (1), split (1), face (1), walk (1), spread (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 44/88 | 27.5% | 232 | 0 | 50.0% | 50.0% | 0/44 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 6/12 | 3.8% | 308 | 0 | 50.0% | 50.0% | 0/6 | 1 | 50.0% | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 44/88 | 27.5% | 232 | 0 | 50.0% | 50.0% | 0/44 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 64/128 | 40.0% | 192 | 0 | 50.0% | 50.0% | 0/64 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 64/128 | 40.0% | 192 | 0 | 50.0% | 50.0% | 16/32 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 240/240 | 75.0% | 0 | 80 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |
| equal_word | 128/256 | 80.0% | 64 | 0 | 50.0% | 50.0% | 0/128 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 240/240 | 75.0% | 80 | 0 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |
| tree | 240/240 | 75.0% | 80 | 0 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 320 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 64/128 | 40.0% | 192 | 0 | 50.0% | 50.0% | 16/32 | 16 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 240/240 | 75.0% | 0 | 80 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |
| equal_word | 0/0 | 0.0% | 320 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 240/240 | 75.0% | 80 | 0 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |
| tree | 240/240 | 75.0% | 80 | 0 | 100.0% | 0.0% | 120/120 | 12 | 100.0% (100.0%–100.0%) | 87.5% |
