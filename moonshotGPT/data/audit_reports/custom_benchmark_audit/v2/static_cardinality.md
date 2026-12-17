# Static Cardinality

[All sets](report.md) · Pair texts, original keys and predictions (`static_cardinality.csv`)

992 pairs across 11 scene groups. 0 pairs assign Target2 to Context1. There are 11 distinct split groups after joining scenes with reused contexts.

## Diversity

A draw uses one distinct text per sampled scene. The ratios are means over draws. Compare similar lengths and scene counts.

| Side | Distinct texts | Scenes per draw | Mean tokens | Unigrams | Bigrams | POS trigrams | Full POS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | 172 | 11 | 13.4 | 52.8% | 83.5% | 52.6% | 83.0% |
| Target | 196 | 11 | 8.9 | 51.2% | 81.1% | 38.8% | 81.8% |

Most frequent tags and lemmas by number of scene groups

- **Topic**  cartons_marbles (1), coats_hooks (1), coins_small_gap (1), envelopes_stamps (1), guests_chairs (1), jars_lids (1), parking_rows_cars (1), sheets_cards (1), shells_empty_set (1), stickers_large_gap (1)
- **Nouns**  slot (3), count (2), carton (1), marble (1), coat (1), hook (1), coin (1), envelope (1), stamp (1), chair (1)
- **Verbs**  occupy (2), remain (2), sit (2), hang (1), hold (1), bear (1), leave (1), mark (1), seat (1), pair (1)

## Shortcut tests

Decided accuracy excludes ties and unavailable judgments. Both counts fully correct pairs among fully decided pairs. Scene accuracy gives each covered scene equal weight. The intervals resample covered scenes with predictions fixed. Shared contexts, thin coverage and repeated comparisons limit interpretation. Half credit includes all judgments.

### Completion Choice

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 260/460 | 23.2% | 1524 | 0 | 56.5% | 43.5% | 4/198 | 11 | 68.6% (59.1%–79.1%) | 51.5% |
| bigram_overlap | 178/355 | 17.9% | 1629 | 0 | 50.1% | 49.9% | 0/176 | 9 | 50.0% (33.3%–66.7%) | 50.0% |
| negation_match | 38/64 | 3.2% | 1920 | 0 | 59.4% | 40.6% | 6/32 | 4 | 59.4% (50.0%–78.1%) | 50.3% |
| comparative_match | 0/0 | 0.0% | 1984 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 36/36 | 1.8% | 1948 | 0 | 100.0% | 0.0% | 0/0 | 4 | 100.0% (100.0%–100.0%) | 50.9% |
| final_clause | 166/340 | 17.1% | 1644 | 0 | 48.8% | 51.2% | 0/162 | 6 | 37.5% (20.8%–50.0%) | 49.8% |
| adjective_outcome | 30/80 | 4.0% | 1904 | 0 | 37.5% | 62.5% | 6/40 | 4 | 35.9% (12.5%–50.0%) | 49.5% |
| shorter_text | 432/864 | 43.5% | 1120 | 0 | 50.0% | 50.0% | 0/432 | 11 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 26/42 | 2.1% | 108 | 1834 | 61.9% | 38.1% | 0/16 | 4 | 87.5% (62.5%–100.0%) | 50.3% |
| last_relation | 26/42 | 2.1% | 108 | 1834 | 61.9% | 38.1% | 0/16 | 4 | 87.5% (62.5%–100.0%) | 50.3% |
| raw_magnitude | 144/288 | 14.5% | 448 | 1248 | 50.0% | 50.0% | 36/72 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 1472/1472 | 74.2% | 0 | 512 | 100.0% | 0.0% | 736/736 | 3 | 100.0% (100.0%–100.0%) | 87.1% |
| equal_word | 768/1536 | 77.4% | 448 | 0 | 50.0% | 50.0% | 0/768 | 11 | 50.0% (50.0%–50.0%) | 50.0% |
| logistic | 1709/1888 | 95.2% | 96 | 0 | 90.5% | 9.5% | 777/944 | 11 | 69.0% (57.7%–81.0%) | 88.6% |
| tree | 1572/1612 | 81.2% | 372 | 0 | 97.5% | 2.5% | 740/774 | 11 | 82.3% (72.3%–91.8%) | 88.6% |

### Context Sensitivity

| Rule | Correct / decided | Coverage | Ties | Unavailable | Accuracy | Inverse | Both | Scenes | Scene accuracy (95% CI) | Half credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first_mention | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| last_mention | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| entity_order | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| unigram_overlap | 130/192 | 9.7% | 1792 | 0 | 67.7% | 32.3% | 6/64 | 8 | 73.0% (61.4%–85.0%) | 51.7% |
| bigram_overlap | 5/9 | 0.5% | 1975 | 0 | 55.6% | 44.4% | 0/3 | 2 | 50.0% (33.3%–66.7%) | 50.0% |
| negation_match | 40/68 | 3.4% | 1916 | 0 | 58.8% | 41.2% | 6/34 | 2 | 56.8% (50.0%–63.6%) | 50.3% |
| comparative_match | 0/0 | 0.0% | 1984 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| nearest_verb | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| subject_overlap | 116/196 | 9.9% | 1788 | 0 | 59.2% | 40.8% | 0/80 | 7 | 65.2% (53.6%–79.5%) | 50.9% |
| final_clause | 190/388 | 19.6% | 1596 | 0 | 49.0% | 51.0% | 0/186 | 8 | 48.3% (45.9%–50.0%) | 49.8% |
| adjective_outcome | 38/86 | 4.3% | 1898 | 0 | 44.2% | 55.8% | 0/32 | 2 | 43.9% (40.0%–47.8%) | 49.7% |
| shorter_text | 212/424 | 21.4% | 1560 | 0 | 50.0% | 50.0% | 0/212 | 8 | 50.0% (50.0%–50.0%) | 50.0% |
| verb_in_sentence | 0/0 | 0.0% | 0 | 1984 | — | — | 0/0 | 0 | — | 50.0% |
| first_relation | 0/0 | 0.0% | 100 | 1884 | — | — | 0/0 | 0 | — | 50.0% |
| last_relation | 0/0 | 0.0% | 100 | 1884 | — | — | 0/0 | 0 | — | 50.0% |
| raw_magnitude | 150/300 | 15.1% | 436 | 1248 | 50.0% | 50.0% | 36/78 | 3 | 50.0% (50.0%–50.0%) | 50.0% |
| initial_counts | 1472/1472 | 74.2% | 0 | 512 | 100.0% | 0.0% | 736/736 | 3 | 100.0% (100.0%–100.0%) | 87.1% |
| equal_word | 0/0 | 0.0% | 1984 | 0 | — | — | 0/0 | 0 | — | 50.0% |
| logistic | 1750/1932 | 97.4% | 52 | 0 | 90.6% | 9.4% | 786/966 | 11 | 69.7% (58.2%–81.9%) | 89.5% |
| tree | 1602/1664 | 83.9% | 320 | 0 | 96.3% | 3.7% | 742/800 | 11 | 80.3% (68.3%–91.4%) | 88.8% |
