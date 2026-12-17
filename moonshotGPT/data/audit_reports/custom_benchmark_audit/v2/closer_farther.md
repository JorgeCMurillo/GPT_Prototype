# Closer Farther

[All sets](report.md) · Pair texts, original keys and predictions (`closer_farther.csv`)

9,324 pairs across 3 scene groups. 0 pairs assign Target2 to Context1. There are 2 distinct split groups after joining scenes with reused contexts.

Only 2 folds were possible. Interpret learned estimates as exploratory.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 10656 | 3 | 26.6 | 53.7% | 86.4% | 67.9% | 98.5% |
| Target | 36 | 3 | 9.3 | 50.2% | 62.5% | 48.3% | 66.4% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  motion and distance (3)
- **Nouns**  bicycle (3), cone (3), distance (3), flag (3), ft (3), inch (3), metre (3), position (3), starting (3), line (2)
- **Verbs**  remain (3), begin (2), cross (2), move (2), start (2), stay (2), pass (1), reach (1), walk (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 6732/14304 | 76.7% | 4344 | 0 | 47.1% | 52.9% | 0/5844 | 3 | 49.3% (38.0%–60.0%) | 47.7% |
| bigram_overlap | 1848/4536 | 24.3% | 14112 | 0 | 40.7% | 59.3% | 0/912 | 2 | 63.2% (26.3%–100.0%) | 47.7% |
| negation_match | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 3180/4932 | 26.4% | 13716 | 0 | 64.5% | 35.5% | 0/456 | 3 | 78.5% (35.4%–100.0%) | 53.8% |
| adjective_outcome | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 5328/10656 | 57.1% | 7992 | 0 | 50.0% | 50.0% | 0/5328 | 1 | 50.0% | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 48/1824 | 9.8% | 7056 | 9768 | 2.6% | 97.4% | 0/0 | 1 | 2.6% | 45.4% |
| last_relation | 48/1824 | 9.8% | 7056 | 9768 | 2.6% | 97.4% | 0/48 | 1 | 2.6% | 45.4% |
| raw_magnitude | 6480/12960 | 69.5% | 5184 | 504 | 50.0% | 50.0% | 0/6480 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| motion_cue | 13320/13320 | 71.4% | 5328 | 0 | 100.0% | 0.0% | 3996/3996 | 3 | 100.0% (100.0%–100.0%) | 85.7% |
| logistic | 15576/17784 | 95.4% | 864 | 0 | 87.6% | 12.4% | 6252/8460 | 3 | 92.5% (77.5%–100.0%) | 85.8% |
| tree | 13320/13320 | 71.4% | 5328 | 0 | 100.0% | 0.0% | 3996/3996 | 3 | 100.0% (100.0%–100.0%) | 85.7% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 2688/8832 | 47.4% | 9816 | 0 | 30.4% | 69.6% | 0/2640 | 2 | 61.3% (22.7%–100.0%) | 40.7% |
| bigram_overlap | 984/4536 | 24.3% | 14112 | 0 | 21.7% | 78.3% | 0/912 | 2 | 51.3% (2.6%–100.0%) | 43.1% |
| negation_match | 5328/10656 | 57.1% | 7992 | 0 | 50.0% | 50.0% | 0/5328 | 1 | 50.0% | 50.0% |
| comparative_match | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 8/16 | 0.1% | 18632 | 0 | 50.0% | 50.0% | 0/8 | 1 | 50.0% | 50.0% |
| final_clause | 4932/8892 | 47.7% | 9756 | 0 | 55.5% | 44.5% | 12/3108 | 3 | 80.2% (40.6%–100.0%) | 52.6% |
| adjective_outcome | 0/0 | 0.0% | 18648 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 9324/18648 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/9324 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 18648 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/1776 | 9.5% | 3552 | 13320 | 0.0% | 100.0% | 0/0 | 1 | 0.0% | 45.2% |
| last_relation | 0/1728 | 9.3% | 3600 | 13320 | 0.0% | 100.0% | 0/0 | 1 | 0.0% | 45.4% |
| raw_magnitude | 0/0 | 0.0% | 18144 | 504 | — | — | 0/0 | 0 | — | 50.0% |
| motion_cue | 13320/13320 | 71.4% | 5328 | 0 | 100.0% | 0.0% | 3996/3996 | 3 | 100.0% (100.0%–100.0%) | 85.7% |
| logistic | 17352/18648 | 100.0% | 0 | 0 | 93.1% | 6.9% | 8028/9324 | 3 | 95.9% (87.8%–100.0%) | 93.1% |
| tree | 13320/13320 | 71.4% | 5328 | 0 | 100.0% | 0.0% | 3996/3996 | 3 | 100.0% (100.0%–100.0%) | 85.7% |
