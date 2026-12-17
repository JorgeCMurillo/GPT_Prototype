# Left Right

[All sets](report.md) · Pair texts, original keys and predictions (`left_right.csv`)

2,304 pairs across 12 scene groups. 0 pairs assign Target2 to Context1. There are 12 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 2304 | 12 | 31.8 | 11.2% | 29.2% | 22.4% | 96.3% |
| Target | 16 | 12 | 11.0 | 11.2% | 19.6% | 8.9% | 21.9% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  screen positions (12)
- **Nouns**  ball (12), book (12), box (12), center (12), cone (12), cup (12), icon (12), jar (12), right (12), screen (12)
- **Verbs**  fix (12), leave (12), start (12), stay (12), move (9), center (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 296/592 | 12.8% | 4016 | 0 | 50.0% | 50.0% | 136/272 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 2304/4608 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/2304 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| last_relation | 2304/4608 | 100.0% | 0 | 0 | 50.0% | 50.0% | 264/2304 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| raw_magnitude | 1152/2304 | 50.0% | 0 | 2304 | 50.0% | 50.0% | 0/1152 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| motion_cue | 2304/4608 | 100.0% | 0 | 0 | 50.0% | 50.0% | 264/2304 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 68/136 | 3.0% | 4472 | 0 | 50.0% | 50.0% | 0/68 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| final_clause | 296/592 | 12.8% | 4016 | 0 | 50.0% | 50.0% | 136/272 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 528/1056 | 22.9% | 3552 | 0 | 50.0% | 50.0% | 264/528 | 11 | 50.0% (50.0%–50.0%) | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 2304 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 528/1056 | 22.9% | 3552 | 0 | 50.0% | 50.0% | 264/528 | 11 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
