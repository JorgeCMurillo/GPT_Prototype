# Spatial Everyday Scenes

[All sets](report.md) · Pair texts, original keys and predictions (`spatial_everyday_scenes.csv`)

35 pairs across 35 scene groups. 0 pairs assign Target2 to Context1. There are 35 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 70 | 25 | 18.0 | 31.6% | 65.1% | 27.2% | 98.0% |
| Target | 64 | 25 | 6.9 | 32.0% | 58.7% | 27.3% | 67.1% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  school (9), home (7), park (6), woods (6), walking (4), driving (3)
- **Nouns**  end (9), trail (5), west (5), classroom (4), sign (4), foot (4), school (4), shelf (3), car (3), ball (3)
- **Verbs**  stay (14), stand (11), walk (10), stop (8), start (8), move (6), reach (6), face (5), rest (4), sit (2)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 12/20 | 28.6% | 50 | 0 | 60.0% | 40.0% | 3/7 | 13 | 65.4% (38.5%–88.5%) | 52.9% |
| bigram_overlap | 17/29 | 41.4% | 41 | 0 | 58.6% | 41.4% | 7/13 | 16 | 59.4% (37.5%–81.2%) | 53.6% |
| negation_match | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 3/12 | 17.1% | 58 | 0 | 25.0% | 75.0% | 0/5 | 7 | 35.7% (7.1%–71.4%) | 45.7% |
| adjective_outcome | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 5/10 | 14.3% | 60 | 0 | 50.0% | 50.0% | 0/5 | 5 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 22/38 | 54.3% | 5 | 27 | 57.9% | 42.1% | 10/19 | 19 | 57.9% (39.5%–76.3%) | 54.3% |
| last_relation | 9/32 | 45.7% | 11 | 27 | 28.1% | 71.9% | 3/16 | 16 | 28.1% (9.4%–46.9%) | 40.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 18/38 | 54.3% | 8 | 24 | 47.4% | 52.6% | 7/19 | 19 | 47.4% (26.3%–68.4%) | 48.6% |
| logistic | 32/54 | 77.1% | 16 | 0 | 59.3% | 40.7% | 12/27 | 27 | 59.3% (42.6%–74.1%) | 57.1% |
| tree | 26/46 | 65.7% | 24 | 0 | 56.5% | 43.5% | 10/22 | 24 | 56.2% (39.6%–75.0%) | 54.3% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 16/27 | 38.6% | 43 | 0 | 59.3% | 40.7% | 4/11 | 16 | 62.5% (43.8%–84.4%) | 53.6% |
| bigram_overlap | 16/27 | 38.6% | 43 | 0 | 59.3% | 40.7% | 7/12 | 15 | 60.0% (33.3%–86.7%) | 53.6% |
| negation_match | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 6/18 | 25.7% | 52 | 0 | 33.3% | 66.7% | 0/8 | 10 | 40.0% (20.0%–65.0%) | 45.7% |
| adjective_outcome | 0/0 | 0.0% | 70 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 13/26 | 37.1% | 44 | 0 | 50.0% | 50.0% | 0/13 | 13 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 20/34 | 48.6% | 4 | 32 | 58.8% | 41.2% | 10/17 | 17 | 58.8% (35.3%–82.4%) | 54.3% |
| last_relation | 6/26 | 37.1% | 12 | 32 | 23.1% | 76.9% | 3/13 | 13 | 23.1% (0.0%–46.2%) | 40.0% |
| raw_magnitude | 0/0 | 0.0% | 0 | 70 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 14/30 | 42.9% | 16 | 24 | 46.7% | 53.3% | 7/15 | 15 | 46.7% (20.0%–73.3%) | 48.6% |
| logistic | 34/56 | 80.0% | 14 | 0 | 60.7% | 39.3% | 14/28 | 28 | 60.7% (44.6%–76.8%) | 58.6% |
| tree | 27/44 | 62.9% | 26 | 0 | 61.4% | 38.6% | 10/20 | 24 | 64.6% (45.8%–81.2%) | 57.1% |
