# Comparison chains

The expanded set contains **114 paired rows and 228 individual probes**:
90 comparison pairs and 24 determinacy pairs. It uses **54 distinct context
texts**, derived from 19 basic designs × three name-role rotations × two
premise orders. Conclusion wording is fixed apart from entity names.

This belongs to static quantitative reasoning: no counts change. The evidence
consists of two comparisons among Alex (A), Sam (B) and Lee (C); the queried
comparison is between the people currently assigned endpoint roles A and C.

Read the [full 114-pair review](generated_expanded/review.md),
[CSV](generated_expanded/pairs.csv), or [JSONL](generated_expanded/pairs.jsonl).
The [original 19 basic pairs](generated/review.md) are preserved separately;
their 15 comparison and four determinacy designs use nine canonical contexts.

## The 15 determined-comparison pairs

There are three routes to a strict endpoint relation:

| Route | Greater outcome | Less outcome |
| --- | --- | --- |
| Strict chain | A > B; B > C | A < B; B < C |
| Equality in first link | A = B; B > C | A = B; B < C |
| Equality in second link | A > B; B = C | A < B; B = C |

The equality context is A = B; B = C. These contexts yield:

| Contrast | Basic pairs |
| --- | ---: |
| Greater versus less, one per route | 3 |
| Equal versus greater, one per route | 3 |
| Equal versus less, one per route | 3 |
| Equal versus unequal, both directions per route | 6 |
| **Total** | **15** |

Conclusions change minimally within each pair: more/fewer, equal/unequal,
equal to/greater than, or equal to/less than. The same two conclusions are
evaluated under both contexts. Context 1 supports Target 1; Context 2 supports
Target 2. Equality evidence is intentionally shared across several contrasts.

## The four determinacy pairs

Four determined patterns are paired with two reused undetermined contexts:

| Pattern | Determined context | Undetermined context |
| --- | --- | --- |
| Two strict comparisons | A > B; B > C | A > B; B < C |
| Equality in the first premise | A = B; B > C | A < B; B > C |
| Equality in the second premise | A < B; B = C | A < B; B > C |
| Equality in both premises | A = B; B = C | A > B; B < C |

The four determined contexts establish greater, greater, less and equal
endpoint comparisons, respectively. Each undetermined context is reused twice,
giving six distinct context texts within this block. All are already among
the nine contexts used by the complete basic set.

English premises express strict relations using "more" and subject/object
reversal. The strict pair therefore uses "more" twice in both contexts. A
premise stays fixed wherever the selected patterns allow it; the all-equal
case necessarily changes both premises to reach an undetermined two-link chain.

The conclusions are exactly the agreed short pair:

- "These facts tell us how Alex's and Lee's counts compare."
- "These facts don't tell us how Alex's and Lee's counts compare."

For both undetermined patterns, Alex can have fewer, equal or more coins than
Lee under different count assignments satisfying the same premises. An
undetermined comparison is not assigned a greater/less/equal answer.

## Expansion and scoring

Every basic design receives exactly six variants:

| Rotation | Role A | Role B (middle) | Role C |
| --- | --- | --- | --- |
| 0 | Alex | Sam | Lee |
| 1 | Sam | Lee | Alex |
| 2 | Lee | Alex | Sam |

Each rotation appears with A–B then B–C premises and with B–C then A–B
premises. The facts, endpoint possibilities and conclusion predicates are
unchanged. Conclusions use the basic sentence templates, with names substituted
simultaneously; no paraphrases or extra target-perspective variants are added.
Identical contexts are shared across designs using stable context IDs.

The shared reporter exposes **two separate score groups**:

| Reporter subcategory | Input file in `generated_expanded/` | Pairs |
| --- | --- | ---: |
| `comparison_chains` | `comparison_pairs.jsonl` | 90 |
| `comparison_chain_determinacy` | `determinacy_pairs.jsonl` | 24 |

Both default to context sensitivity with mean full-target conditional token
likelihood and ties incorrect. The comparison score gives greater/less,
equal/greater, equal/less and equal/unequal **25% each**, balancing the three
chain patterns and both unequal directions. The six variants of each basic
design are averaged. Equal/unequal's larger row count does not increase its
headline weight.

Determinacy has its own headline, averaging the four basic designs with
**25% each**, then averaging each design's six variants. There is no pooled
headline across all 114 rows. Reports include per-design, rotation and premise
order breakdowns, both directional accuracies and both-directions-correct
accuracy. Completion choice remains available via
`--scoring-method completion_choice`, using the same four input likelihoods.

Both groups are included in the evaluator's default categories. Matched
controls have not been defined for chains; `--include-controls` in the model
runner applies only to categories with implemented control supplements.
An initial model evaluation and matched equality-wording diagnostic are linked below.

## Validation

Gold is derived by enumerating ranks 0, 1 and 2 for all three counts. Every
possible ordering and tie among three nonnegative counts has such a rank
representation, so this covers the complete qualitative possibility space.
Tests also supply explicit ambiguity witnesses and check that either premise
alone leaves the endpoint relation undetermined.

All contexts and conclusions have at most 20 words. Generation is reproducible
and records source/output hashes. Tests verify complete logical coverage,
minimal conclusion edits, target entailment, ambiguity, literal-name binding,
premise-order invariance, balanced weights and export integrity. An independent
test parses the emitted English and checks all count orderings for the literal
names, so canonical role metadata alone cannot hide an incorrect substitution.
Human wording review is pending. Repeated presentations are not independent
reasoning cases, and the logical scope remains two-premise chains.

From the repository root:

```bash
python3 data/quantitative_properties/comparison_chains/generate_basic.py
python3 data/quantitative_properties/comparison_chains/generate.py
python3 -m unittest discover -s data/quantitative_properties/comparison_chains -p 'test_*.py' -v
python3 data/quantitative_properties/report.py \
  --subcategory comparison_chains \
  --scores /path/to/comparison_likelihoods.jsonl \
  --output-dir /path/to/new_comparison_report
python3 data/quantitative_properties/report.py \
  --subcategory comparison_chain_determinacy \
  --scores /path/to/determinacy_likelihoods.jsonl \
  --output-dir /path/to/new_determinacy_report
```

## Initial model and wording diagnostic

The pinned `Jorgeis1/qwen3-778m-finewebedu-20b` checkpoint was evaluated on
the 114 pairs with three equality-premise wordings. Only those premises change;
all conclusions and gold answers stay fixed. The benchmark's default examples
remain unchanged, and the rewordings are saved as a separate diagnostic.

| Premise wording | Comparison context sensitivity | Comparison choice | Determinacy context sensitivity | Determinacy choice |
| --- | ---: | ---: | ---: | ---: |
| Equal numbers | 50.00% | 51.04% | 47.92% | 50.00% |
| The same number | 48.61% | 50.00% | 33.33% | 50.00% |
| As many | 60.07% | 50.00% | 37.50% | 50.00% |

On determinacy, the model preferred the "don't tell us" conclusion in every
context in all three wording conditions. A heuristic using the presence of
an equality relation to predict determinacy would score 87.5% completion-choice
accuracy here, missing the strict determined case. The model's results do not
establish successful use of that heuristic or identify its internal strategy.
Changing the word tests lexical sensitivity; the semantic equality cue remains.

Inputs, token likelihoods, per-design metrics, model revision and validation are
saved in the wording diagnostic report (local file `runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_chains_wording_20261210/report.md`).
The diagnostic runner is `scripts/evaluate_chain_wording.py` at the repository root.
