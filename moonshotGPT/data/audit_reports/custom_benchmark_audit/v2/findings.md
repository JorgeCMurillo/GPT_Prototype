# Where to review the custom benchmarks

[All 25 sets](report.md) · [Generic versus domain rules](ablation/report.md) · [Methods](../../../../data/custom_benchmark_audit/README.md)

**Start with distance and arithmetic boundaries.** Both let simple rules
answer many questions. The informative cases are the ones where the cue and
the outcome diverge. These are completion-choice diagnostics on benchmark
text. They do not measure a language model's strategy.

## Spatial distance

| Rule | Correct choices / decisive | Coverage | Pairs correct both ways / all |
|---|---:|---:|---:|
| Match short to close and long to far | 1,536 / 1,536 | 66.7% | 768 / 1,152 |
| Match directional movement to distance change | 13,320 / 13,320 | 71.4% | 3,996 / 9,324 |

The [close/far](close_far.md) rule covers the explicit distance phrases.
It abstains on all 768 endpoint-placement judgments. Report endpoint
placement separately to see whether success transfers to other evidence.

In [closer/farther](closer_farther.md), the cue is sufficient in the
single-mover contrasts. In the 5,328 contrasts comparing different movement
families it decides one direction and ties on the other. All 9,324 variants
come from three movement families, with just two context-disjoint groups.
A useful follow-up would hold the direction word fixed while changing both
objects' displacements so the distance can decrease, increase or stay constant.
Keep the contrast about unchanged distance visible in the results.

For the compact cardinal supplements, the generic logistic baseline scores
only 7.9% with half credit on each axis. It gets 32 judgments wrong and ties
on six per axis. Reviewing the east/west pairs (`minimal_cardinal_east_west.csv`)
shows that crossing reverses the direction given at the start, while moving
away preserves it. The mapping changes between the six held-out cases.
Inverting the aggregate after seeing these results would not establish a
generalizable shortcut. These are supplements outside the six-category core.

## Quantitative properties

The rule that reads the two starting inventories and ignores all later
operations is a useful control. It gets 212 of 232 decisive choices right on
[arithmetic boundaries](arithmetic_boundary_properties.md), with 16 ties among
248 judgments. Breaking this down gives a different interpretation.

| Operation group | Correct | Wrong | Tied |
|---|---:|---:|---:|
| Identity | 160 | 0 | 0 |
| Zero input | 32 | 0 | 0 |
| Multiply by zero | 4 | 4 | 8 |
| Divide by self | 16 | 16 | 8 |

The starting comparison already works on the first two groups. Prioritize
the last two when testing sensitivity to an actual change. The same rule
gets 96/192 decisive choices right on additive updates and 64/128 on
multiplicative updates, with zero fully correct pairs on either set. It gets
every judgment right on their explicit final-count controls. This makes the
matched controls useful for distinguishing count comparison from state tracking.

### What the current pairs test

All 124 arithmetic, 120 additive and 80 multiplicative pairs hold the
operation fixed and vary starting counts. This tests whether the model
distinguishes outcomes under the same operation. On more/fewer contrasts
a model can sometimes rank the two contexts by their initial gaps alone.
For example, adding two to Alex's count when Sam has eight gives Alex
more if he starts with seven and fewer if he starts with five. Seven
already outranks five before the addition.

A complementary diagnostic would fix both starting counts, the actor and
the targets, then change one part of the event. Two existing arithmetic
contexts start Alex at eight and Sam at six. Multiplying Alex's count by
one leaves him ahead. Multiplying by zero puts him behind. These contexts
currently belong to separate pairs. For updates, vary the operator with
the amount fixed, then test the same operator at different amounts that
straddle the comparison threshold. Score these contrasts separately and
require both answers to be correct.

## Temporal and everyday spatial pilots

On [temporal relations](temporal_relations_pilot.md), ignoring units and
clock conventions and comparing the first two digit values gives 21 correct
choices out of 37 decisive ones across 60 judgments. The full logistic model
scores 50.8% with half credit, compared with 47.5% for the generic model.
The [everyday spatial set](spatial_everyday_scenes.md) gives 57.1% and 54.3%
respectively. With 30 and 35 pairs these are exploratory checks. Retain
the AM/PM, wraparound and reference-frame contrasts as separate review cases.

## Scope and limits

The core runs cover 16,380 spatial and 1,590 quantitative-properties pairs.
The remaining sets include exploratory items, reused controls, number variants and
pairwise boundary projections. No single pooled accuracy is appropriate.
High performance on a direct measure such as an explicit count can reflect
the intended ability. The [generic comparison](ablation/report.md) helps
separate that effect from more general wording cues.

All learned results use held-out groups within the corresponding set.
[Comparison chains](comparison_chains.md) have only one connected component
after enforcing no shared contexts, so only deterministic rules are reported
there. A half-credit score of 50% sometimes reflects ties on every judgment.
Use the coverage columns before interpreting any result.
