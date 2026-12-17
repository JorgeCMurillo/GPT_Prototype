# Minimal Cardinal East West

[All sets](report.md) · Pair texts, original keys and predictions (`minimal_cardinal_east_west.csv`)

19 pairs across 6 scene groups. 8 pairs assign Target2 to Context1. There are 6 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 38 | 6 | 14.7 | 35.0% | 58.6% | 60.0% | 100.0% |
| Target | 2 | 6 | 5.0 | 19.9% | 24.7% | 16.7% | 16.7% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  map locations (6)
- **Nouns**  east (6), position (6), west (6), head (3), move (3), distance (1), swap (1), stop (1)
- **Verbs**  stay (4), head (2), continue (2), move (1), reach (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 12/34 | 89.5% | 4 | 0 | 35.3% | 64.7% | 6/17 | 5 | 40.0% (0.0%–80.0%) | 36.8% |
| bigram_overlap | 16/38 | 100.0% | 0 | 0 | 42.1% | 57.9% | 8/19 | 6 | 50.0% (16.7%–83.3%) | 42.1% |
| negation_match | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 16/38 | 100.0% | 0 | 0 | 42.1% | 57.9% | 8/19 | 6 | 50.0% (16.7%–83.3%) | 42.1% |
| last_relation | 6/28 | 73.7% | 10 | 0 | 21.4% | 78.6% | 3/14 | 4 | 25.0% (0.0%–75.0%) | 28.9% |
| raw_magnitude | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 6/20 | 52.6% | 18 | 0 | 30.0% | 70.0% | 3/10 | 5 | 20.0% (0.0%–60.0%) | 39.5% |
| logistic | 26/38 | 100.0% | 0 | 0 | 68.4% | 31.6% | 13/19 | 6 | 50.0% (16.7%–83.3%) | 68.4% |
| tree | 8/38 | 100.0% | 0 | 0 | 21.1% | 78.9% | 4/19 | 6 | 13.3% (0.0%–26.7%) | 21.1% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 12/34 | 89.5% | 4 | 0 | 35.3% | 64.7% | 6/17 | 5 | 40.0% (0.0%–80.0%) | 36.8% |
| bigram_overlap | 16/38 | 100.0% | 0 | 0 | 42.1% | 57.9% | 8/19 | 6 | 50.0% (16.7%–83.3%) | 42.1% |
| negation_match | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 1/2 | 5.3% | 36 | 0 | 50.0% | 50.0% | 0/1 | 1 | 50.0% | 50.0% |
| final_clause | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 38 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 16/38 | 100.0% | 0 | 0 | 42.1% | 57.9% | 8/19 | 6 | 50.0% (16.7%–83.3%) | 42.1% |
| last_relation | 6/28 | 73.7% | 10 | 0 | 21.4% | 78.6% | 3/14 | 4 | 25.0% (0.0%–75.0%) | 28.9% |
| raw_magnitude | 0/0 | 0.0% | 0 | 38 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 6/20 | 52.6% | 18 | 0 | 30.0% | 70.0% | 3/10 | 5 | 20.0% (0.0%–60.0%) | 39.5% |
| logistic | 26/38 | 100.0% | 0 | 0 | 68.4% | 31.6% | 13/19 | 6 | 50.0% (16.7%–83.3%) | 68.4% |
| tree | 8/38 | 100.0% | 0 | 0 | 21.1% | 78.9% | 4/19 | 6 | 13.3% (0.0%–26.7%) | 21.1% |
