# Temporal Relations Pilot Boundaries

[All sets](report.md) · Pair texts, original keys and predictions (`temporal_relations_pilot_boundaries.csv`)

9 pairs across 3 scene groups. 0 pairs assign Target2 to Context1. There are 3 distinct split groups after joining scenes with reused contexts.

Only 3 folds were possible. Interpret learned estimates as exploratory.

These are pairwise projections of three-way boundary sets. Each set contributes three comparisons.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 9 | 3 | 18.0 | 66.7% | 96.1% | 33.3% | 100.0% |
| Target | 9 | 3 | 7.7 | 69.2% | 97.9% | 80.5% | 100.0% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  duration_timescale (1), interval_overlap (1), chronology_order (1)
- **Nouns**  pm (2), debate (1), minute (1), panel (1), bell (1), class (1), hour (1), lab (1), quiz (1)
- **Verbs**  stay (2), extend (1), plan (1), ring (1), run (1), delay (1), start (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 2/4 | 22.2% | 14 | 0 | 50.0% | 50.0% | 0/2 | 1 | 50.0% | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 4/8 | 44.4% | 10 | 0 | 50.0% | 50.0% | 0/4 | 2 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 9/18 | 100.0% | 0 | 0 | 50.0% | 50.0% | 0/9 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| schedule_cue | 4/8 | 44.4% | 4 | 6 | 50.0% | 50.0% | 0/4 | 2 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| bigram_overlap | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| negation_match | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| comparative_match | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| final_clause | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| adjective_outcome | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| shorter_text | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 0 | 18 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| schedule_cue | 0/0 | 0.0% | 12 | 6 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| tree | 0/0 | 0.0% | 18 | 0 | — | — | 0/0 | 0 | — | 50.0% |
