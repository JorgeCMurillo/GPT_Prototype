# North South

[All sets](report.md) · Pair texts, original keys and predictions (`north_south.csv`)

648 pairs across 9 scene groups. 0 pairs assign Target2 to Context1. There are 9 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 648 | 9 | 43.3 | 12.1% | 29.2% | 20.2% | 97.8% |
| Target | 4 | 9 | 7.0 | 14.3% | 20.3% | 20.0% | 41.4% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  map locations (9)
- **Nouns**  column (9), east (9), line (9), location (9), map (9), marker (9), north (9), position (9), row (9), south (9)
- **Verbs**  fix (9), run (9), share (9), start (9), move (7), row (7), stay (6)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 648/1296 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/648 | 9 | 50.0% (50.0%–50.0%) | 50.0% |
| final_clause | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 648/1296 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/648 | 9 | 50.0% (50.0%–50.0%) | 50.0% |
| last_relation | 648/1296 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/648 | 9 | 50.0% (50.0%–50.0%) | 50.0% |
| raw_magnitude | 432/864 | 66.7% | 0 | 432 | 50.0% | 50.0% | 0/432 | 9 | 50.0% (50.0%–50.0%) | 50.0% |
| motion_cue | 648/1296 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/648 | 9 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1296 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 864 | 432 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 1296 | 0 | — | — | 0/0 | 0 | — | 50.0% |
