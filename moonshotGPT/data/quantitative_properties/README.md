# Custom quantitative properties

## Coverage by ability

The benchmark is organized around what a model must understand. Counts below
refer to current core releases; paired rows and repeated target variants are
not independent situations. Human wording review is pending. The notes below refer to local model runs.

| Ability | Evidence required | Current subcategory | Core pairs | Distinct core contexts |
| --- | --- | --- | ---: | ---: |
| Compare collection sizes, including equality and zero | Read explicit counts; infer relations from one-to-one matching and equal-capacity occupancy | [Static cardinality comparison v2](static_cardinality/README_EXTENDED.md) | 992 | 172 |
| Track additive changes and transfers | Update the affected owner's count; update both counts for a transfer | [Numeric state updates](state_updates/README.md) | 120 | 18 |
| Track multiplicative changes | Double, triple, halve or reduce one owner's count to one third | [Multiplicative state updates](state_updates/multiplicative/README.md) | 80 | 24 |
| Preserve cardinality under changes of arrangement or location | Retain the same individual objects or members through rearrangement, reorientation, translation and regrouping | [Cardinality invariance](cardinality_invariance/README.md) | 160 | 48 |
| Recognize arithmetic boundary properties (identity and zero laws) | +0, −0, ×1, ÷1; multiplication by zero; operations on zero; positive self-division | [Arithmetic boundary properties](arithmetic_boundary_properties/README.md) | 124 | 42 |
| Combine comparison chains and recognize undetermined endpoints | Two premises across three collections; seven determined and two undetermined premise patterns | [Comparison chains](comparison_chains/README.md) | 114 (90 comparison + 24 determinacy) | 54 shared across the two score groups |
| **Total** | | | **1,590** | **358 across ability categories** |

The context total sums per-subcategory distinct texts; it is not a count of
independent mathematical structures. Shared chain contexts are counted once
across comparison and determinacy scores. The preserved static v1 release is excluded.
These custom items are separate from the official EWoK quantitative-properties domain.

## Fixed-inventory event contrasts

The optional [expanded design](event_pairs.py)
integrates new pairs into the existing category scores. Use `--include-event-pairs`
with `scripts/evaluate_quantitative_properties.py` or the shared `report.py`.
The original release remains the default. Identify the design in comparisons
across runs. The original release and the expanded design use different weights.

| Category | Original pairs | New pairs | Expanded pairs | Original / new weight |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic boundary properties | 124 | 120 | 244 | 62.5% / 37.5% |
| Additive updates | 120 | 80 | 200 | 50% / 50% |
| Multiplicative updates | 80 | 60 | 140 | 50% / 50% |

The [generator](event_pairs.py) fixes the inventories and both targets within
a pair. For arithmetic, it changes one operand word. For updates, it changes
the event direction, amount, scale or transfer roles. Each event contrast
uses three reference counts. For instance, if Alex starts with 6 and receives
zero or two coins, the two answers are equal and more against 6, fewer and
more against 7, and fewer and equal against 8. Each event can therefore lead
to equality. Ranking the events by how much they add can still solve some
greater/less items. Check the equality breakdowns before inferring exact
calculation. The category measures comparative outcomes after a single event.

Arithmetic balances properties first. Identity, multiplication by zero, zero
input and positive self-division each get 25%. Within each property, split
weight evenly across feasible designs. Four identity contrasts share 12.5%
of the category. Multiplication by zero and self-division each have one new
contrast worth 12.5%. Each pair counts once under its focal property, even
when an identity operation serves as the alternative.

A zero collection stays empty under both multiplication and division by two.
All zero-input weight stays on the original comparisons. The additional
`zero_input_check` reports the fraction of eight matched groups that pass both
directions for both operations. It uses existing scores and adds no weight.
An unchanged initial comparison can pass these items, so this check alone
cannot establish that a model applied the law.

Within the new pairs, balance event families, actors, comparison blocks,
directions and target perspectives. Each family has 20 variants, including
both unequal directions in the equal/unequal block. The expanded version
also uses singular wording for Alex's one coin in contexts and controls.
Matched final-count controls inherit the new weights for diagnostic reporting.
The four-likelihood scoring rule, tie handling and other categories are unchanged.

For a local model, run the three expanded categories from the repository root.

```bash
python3 scripts/evaluate_quantitative_properties.py \
  --model /path/to/local/model --out-dir /path/to/new_run \
  --subcategories arithmetic_boundary_properties additive_updates multiplicative_updates \
  --include-event-pairs --include-controls
```

## Language and consistency checks

The [comparison-chain set](comparison_chains/README.md) expands the preserved
[19 basic designs](comparison_chains/generated/review.md) into
[114 paired rows](comparison_chains/generated_expanded/review.md). Three
name-role rotations and both premise orders provide six variants per design;
conclusion wording is fixed apart from names. Comparison and determinacy are
reported separately, with variants averaged within their source design.
An initial chain wording diagnostic (local file `runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_chains_wording_20261210/report.md`)
compares equality premises expressed as equal numbers, the same number or as many.

The separate [additive number-variants diagnostic](state_updates/number_variants/README.md)
tests event amounts 2/3 crossed with common count shifts 0/+8/+11. Its 720 pairs
include the original 120-pair condition plus 600 new variants, with matched
targets, final relations and optional controls. It is an extension of the
additive ability, selected explicitly as `additive_number_variants`; it is not
added to the primary-suite total or default evaluator list.

These checks run across ability categories; they are not additional examples or
independently weighted abilities.

| Check | Current coverage | Limit |
| --- | --- | --- |
| Distinguish greater, less, equal and unequal | All six ability categories include four contrast blocks; equal/unequal includes both unequal directions where feasible | Contexts recur across contrasts; zero families omit impossible outcomes |
| Vary entity roles and comparison perspective | The original five categories use both target perspectives; chains rotate names through endpoint and middle roles | Chain conclusion perspective is fixed within each basic design |
| Vary premise order | Chains present their two premises in both orders | Chain length remains two premises |
| Interpret alternative comparison wording | Two target wording families in static comparison and additive updates | Multiplicative updates, invariance, arithmetic boundary properties and chains use one family |
| Interpret negation | Sparse static target negation and the tell us/don't tell us determinacy contrast | No general claim about negation or logical scope |
| Respond to an event rather than copy the initial ordering | Each additive and multiplicative family includes preserved order, equality and reversed order | Single events and fixed numerical sets |

## Matched diagnostic controls

Controls isolate simpler comparison judgments. They are exported separately
and do not increase any core ability's score or row count.

| Control | Matched subcategory | Control pairs | Distinct control contexts |
| --- | --- | ---: | ---: |
| State the computed final counts directly, without the event | Additive updates | 120 | 6 |
| State the computed final counts directly, without the event | Multiplicative updates | 80 | 13 |
| State the computed final counts directly, without the event | Arithmetic boundary properties | 124 | 13 |
| State the initial counts, without the transformation | Cardinality invariance | 40 shared baselines | 12 |

Final-count controls preserve both answer choices, their order, the target
perspective and the correct answer. Each has a `source_pair_id` and source
context IDs linking it to its update item. Identical count-only contexts are
shared across families; the 324 final-count pairs are matched comparisons,
not 324 independent control situations.

For example, "Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count.
No other changes occur." is matched to "Alex has 10 coins; Sam has 8."
Both use exactly the same more/fewer choices. See the full
[additive](state_updates/generated/final_count_review.md),
[multiplicative](state_updates/multiplicative/generated/final_count_review.md), and
[arithmetic boundary](arithmetic_boundary_properties/generated/final_count_review.md)
side-by-side reviews.

At evaluation time, report update and control performance separately with the
same source-item weights. Also report the matched outcomes: both correct,
control only correct, update only correct, and neither correct. Control-correct /
update-incorrect cases help locate difficulty in the update sentence or its
application, but do not by themselves establish a unique cause. A high
final-count-control score alone does not establish update understanding.
The shared reporter supports these optional diagnostics. For context sensitivity,
the matched outcomes compare target-wise context preferences; for completion
choice, they compare context-wise target preferences.

## Scoring and remaining coverage

**Context sensitivity is the default for all abilities.** The shared
[reporter](report.py) implements balanced aggregate scoring and optional matched
control reporting. An initial model evaluation is available in the
Qwen3 report (local file `runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_context_controls_20261210/report.md`).

### Domain score

The full evaluator averages the six ability scores equally. Static cardinality,
additive updates, multiplicative updates, invariance and arithmetic boundaries
each receive 1/6. The last sixth is the mean of comparison and determinacy,
so each of those two groups receives 1/12. Each group keeps its own design
weights. Pooling pairs would give static cardinality 992 of 1,590 votes.

The evaluator writes `quantitative_properties.accuracy` in the run summary
when all seven groups are present. Optional controls and number variants
carry no extra weight. A run with event pairs uses its expanded group scores.
The twelve-domain comparison uses the original groups, with each domain worth
1/12 of the overall score. Apply these means separately to each metric before
rounding. See [the aggregation code](../../evaluation/aggregation.py).

### Pair scoring

For each pair, inference supplies four conditional target log likelihoods:

| Field | Meaning |
| --- | --- |
| `S11_logp_T1_given_C1` | Target1 after Context1 |
| `S12_logp_T2_given_C1` | Target2 after Context1 |
| `S21_logp_T1_given_C2` | Target1 after Context2 |
| `S22_logp_T2_given_C2` | Target2 after Context2 |

With C1/T1 and C2/T2 gold alignment, context sensitivity checks `S11 > S21`
and `S22 > S12`: hold each target fixed and compare its likelihood across
contexts. The headline averages the correctness of these two judgments with
equal weight, matching the existing evaluator's combined context-sensitivity
accuracy. The report also saves each directional accuracy separately: direction
1 corresponds to the existing official/K1 convention and direction 2 to its
symmetric/K2 counterpart. It does not threshold the average margin. Exact ties
are incorrect. Reports also record the weighted fraction of pairs with both
directional judgments correct. No true/false labels or prompts are required.

The default likelihood reduction is **mean per target token**, without PMI.
The reporter consumes already-computed likelihoods; it does not run inference
or convert between mean and sum reductions. Supply `score_reduction: "mean"`
in each record to make the input convention explicit. If using sum likelihoods,
pass `--score-reduction sum` and label records consistently.

From the repository root:

```bash
python3 data/quantitative_properties/report.py \
  --subcategory multiplicative_updates \
  --scores /path/to/multiplicative_likelihoods.jsonl \
  --output-dir /path/to/new_report_directory
```

Other subcategory choices are `static_cardinality` (current v2),
`additive_updates`, `cardinality_invariance`, `arithmetic_boundary_properties`,
`comparison_chains`, `comparison_chain_determinacy`, and the optional diagnostic
`additive_number_variants`. Each input JSONL record must
have `pair_id` and all four likelihood fields above. Missing, duplicate,
unexpected, nonfinite or malformed scores are rejected. Label-only predictions
from older scorers cannot establish context sensitivity.

Controls are **optional**, omitted by default. Add
`--control-scores /path/to/control_likelihoods.jsonl` to report matched control
accuracy and the four matched outcomes. For updates, use the generated
`final_count_pairs.jsonl` IDs; for invariance, use `baseline_pairs.jsonl` IDs.
Control weights inherit source-item weights; the 40 shared invariance baseline
pairs accumulate the weights of their matched transformations. Controls never
enter core accuracy. Static comparison and the two chain score groups have no
separate control supplement in this release.

Weights preserve the existing static and additive designs. Multiplicative
updates balance contrast blocks, unequal directions, operations, affected
people and target perspectives. Invariance balances contrast blocks, unequal
directions, settings, transformations and target perspectives.
Arithmetic boundary properties balance the four properties first, then operations,
affected people and each family's feasible contrasts and target perspectives.
Chain comparisons give each of four contrast groups 25%, balancing chain
patterns and unequal directions and averaging six variants within each basic
design. Chain determinacy is a separate score with 25% per basic design and
six variants averaged within each. The domain score averages these two group scores
equally for the comparison-chain ability. The default model evaluator includes both chain groups.
The report saves
likelihoods, margins, weights, per-item decisions, per-ability breakdowns, input
copies and hashes; it does not overwrite an existing report directory.

An explicit `--scoring-method completion_choice` option compares targets
within each context using the same likelihood inputs. The original
subcategory-specific `report.py` and `report_extended.py` scripts are retained
as legacy completion-choice reporters; use the shared reporter above for the
default context-sensitivity evaluation.

Coverage extensions should add evidence for abilities, with new numbers and
natural descriptions, rather than only add target paraphrases. Current gaps
include longer chains and distractor premises; equal changes to both collections; multi-step or
nonnumeric updates; equal-group total inference; continuous quantities;
sufficiency; quantifiers; and net change. Generalization to held-out quantities,
objects and event descriptions has not been established.
