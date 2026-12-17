# Temporal Relations Pilot

[All sets](report.md) · Pair texts, original keys and predictions (`temporal_relations_pilot.csv`)

30 pairs across 30 scene groups. 0 pairs assign Target2 to Context1. There are 30 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 60 | 25 | 17.7 | 37.6% | 71.4% | 25.5% | 100.0% |
| Target | 60 | 25 | 6.7 | 40.5% | 69.2% | 24.6% | 46.6% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  chronology_order (16), duration_timescale (8), interval_overlap (6)
- **Nouns**  pm (13), hour (4), minute (3), movie (2), ride (2), parade (2), rehearsal (2), speech (2), delivery (2), shift (2)
- **Verbs**  run (10), stay (7), start (6), end (5), move (4), begin (3), happen (3), last (2), extend (2), finish (2)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/2 | 3.3% | 58 | 0 | 0.0% | 100.0% | 0/1 | 1 | 0.0% | 48.3% |
| bigram_overlap | 2/4 | 6.7% | 56 | 0 | 50.0% | 50.0% | 1/2 | 2 | 50.0% (0.0%–100.0%) | 50.0% |
| negation_match | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 1/4 | 6.7% | 56 | 0 | 25.0% | 75.0% | 0/2 | 2 | 25.0% (0.0%–50.0%) | 48.3% |
| adjective_outcome | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 1/4 | 6.7% | 17 | 39 | 25.0% | 75.0% | 0/2 | 2 | 25.0% (0.0%–50.0%) | 48.3% |
| last_relation | 1/4 | 6.7% | 17 | 39 | 25.0% | 75.0% | 0/2 | 2 | 25.0% (0.0%–50.0%) | 48.3% |
| raw_magnitude | 21/37 | 61.7% | 1 | 22 | 56.8% | 43.2% | 6/18 | 19 | 55.3% (39.5%–71.1%) | 54.2% |
| schedule_cue | 4/10 | 16.7% | 15 | 35 | 40.0% | 60.0% | 0/5 | 5 | 40.0% (20.0%–50.0%) | 48.3% |
| logistic | 21/41 | 68.3% | 19 | 0 | 51.2% | 48.8% | 5/20 | 21 | 50.0% (35.7%–64.3%) | 50.8% |
| tree | 20/37 | 61.7% | 23 | 0 | 54.1% | 45.9% | 5/18 | 19 | 52.6% (36.8%–68.4%) | 52.5% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/2 | 3.3% | 58 | 0 | 0.0% | 100.0% | 0/1 | 1 | 0.0% | 48.3% |
| bigram_overlap | 4/8 | 13.3% | 52 | 0 | 50.0% | 50.0% | 1/4 | 4 | 50.0% (12.5%–87.5%) | 50.0% |
| negation_match | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 1/2 | 3.3% | 58 | 0 | 50.0% | 50.0% | 0/1 | 1 | 50.0% | 50.0% |
| final_clause | 1/4 | 6.7% | 56 | 0 | 25.0% | 75.0% | 0/2 | 2 | 25.0% (0.0%–50.0%) | 48.3% |
| adjective_outcome | 0/0 | 0.0% | 60 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 1/2 | 3.3% | 58 | 0 | 50.0% | 50.0% | 0/1 | 1 | 50.0% | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 60 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/2 | 3.3% | 18 | 40 | 0.0% | 100.0% | 0/1 | 1 | 0.0% | 48.3% |
| last_relation | 0/2 | 3.3% | 18 | 40 | 0.0% | 100.0% | 0/1 | 1 | 0.0% | 48.3% |
| raw_magnitude | 12/20 | 33.3% | 18 | 22 | 60.0% | 40.0% | 6/10 | 10 | 60.0% (30.0%–90.0%) | 53.3% |
| schedule_cue | 0/2 | 3.3% | 22 | 36 | 0.0% | 100.0% | 0/1 | 1 | 0.0% | 48.3% |
| logistic | 7/22 | 36.7% | 38 | 0 | 31.8% | 68.2% | 2/11 | 11 | 31.8% (9.1%–54.5%) | 43.3% |
| tree | 4/12 | 20.0% | 48 | 0 | 33.3% | 66.7% | 2/6 | 6 | 33.3% (0.0%–66.7%) | 46.7% |
