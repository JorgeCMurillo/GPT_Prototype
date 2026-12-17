# Front Behind

[All sets](report.md) · Pair texts, original keys and predictions (`front_behind.csv`)

212 pairs across 10 scene groups. 100 pairs assign Target2 to Context1. There are 10 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 212 | 10 | 15.4 | 21.3% | 47.5% | 33.4% | 88.0% |
| Target | 8 | 10 | 5.0 | 21.4% | 36.1% | 29.1% | 59.6% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  relative facing (10)
- **Nouns**  number (10), position (10), move (6), stay (4), start (2), approach (1), stop (1), direction (1), distance (1), walk (1)
- **Verbs**  decrease (10), face (10), increase (10), move (7), stay (7), turn (7), walk (3), start (2), approach (1), reach (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 8/16 | 3.8% | 408 | 0 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| bigram_overlap | 8/16 | 3.8% | 408 | 0 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 2/4 | 0.9% | 420 | 0 | 50.0% | 50.0% | 0/0 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| final_clause | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 212/424 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/212 | 10 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 8/16 | 3.8% | 8 | 400 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| last_relation | 0/8 | 1.9% | 16 | 400 | 0.0% | 100.0% | 0/4 | 1 | 0.0% | 49.1% |
| raw_magnitude | 0/0 | 0.0% | 320 | 104 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 0/0 | 0.0% | 52 | 372 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 172/344 | 81.1% | 80 | 0 | 50.0% | 50.0% | 0/172 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| tree | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 8/16 | 3.8% | 408 | 0 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| bigram_overlap | 8/16 | 3.8% | 408 | 0 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 28/56 | 13.2% | 368 | 0 | 50.0% | 50.0% | 0/26 | 4 | 50.0% (12.5%–87.5%) | 50.0% |
| final_clause | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 28/56 | 13.2% | 368 | 0 | 50.0% | 50.0% | 0/28 | 7 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 424 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 8/16 | 3.8% | 8 | 400 | 50.0% | 50.0% | 4/8 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| last_relation | 0/8 | 1.9% | 16 | 400 | 0.0% | 100.0% | 0/4 | 1 | 0.0% | 49.1% |
| raw_magnitude | 0/0 | 0.0% | 320 | 104 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 0/0 | 0.0% | 40 | 384 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 44/88 | 20.8% | 336 | 0 | 50.0% | 50.0% | 0/44 | 6 | 50.0% (50.0%–50.0%) | 50.0% |
| tree | 0/0 | 0.0% | 424 | 0 | — | — | 0/0 | 0 | — | 50.0% |
