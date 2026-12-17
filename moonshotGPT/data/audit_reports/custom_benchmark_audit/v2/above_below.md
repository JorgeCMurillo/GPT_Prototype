# Above Below

[All sets](report.md) · Pair texts, original keys and predictions (`above_below.csv`)

2,304 pairs across 12 scene groups. 0 pairs assign Target2 to Context1. There are 12 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 2304 | 12 | 34.2 | 17.0% | 38.9% | 18.7% | 93.6% |
| Target | 16 | 12 | 6.0 | 16.4% | 30.3% | 8.3% | 8.3% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  vertical positions (12)
- **Nouns**  ball (12), book (12), box (12), building (12), cone (12), cup (12), floor (12), foot (12), height (12), jar (12)
- **Verbs**  fix (12), measure (12), number (12), remain (12), run (12), stay (12), move (9), step (9)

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
| final_clause | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 768 | 3840 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 768 | 3840 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 1728/3456 | 75.0% | 0 | 1152 | 50.0% | 50.0% | 216/1728 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
| motion_cue | 1152/2304 | 50.0% | 0 | 2304 | 50.0% | 50.0% | 0/1152 | 12 | 50.0% (50.0%–50.0%) | 50.0% |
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
| subject_overlap | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 4608 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 768 | 3840 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 768 | 3840 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 432/864 | 18.8% | 2592 | 1152 | 50.0% | 50.0% | 216/432 | 10 | 50.0% (50.0%–50.0%) | 50.0% |
| motion_cue | 0/0 | 0.0% | 2304 | 2304 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 4608 | 0 | — | — | 0/0 | 0 | — | 50.0% |
