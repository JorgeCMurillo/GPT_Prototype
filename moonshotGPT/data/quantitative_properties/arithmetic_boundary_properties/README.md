# Arithmetic boundary properties (identity and zero laws)

This compact draft tests identity operations, multiplication by zero, operations
on zero, and positive self-division. It adds **42 distinct context texts,
124 paired rows and 248 individual probes**. Both affected people and both
target perspectives are covered. Every context and target has at most 20 words.
Start with [all contexts and final counts](generated/overview.md), or inspect
[every pair and answer](generated/review.md).

## Coverage by mathematical property

| Property | Operations | Contexts | Paired rows |
| --- | --- | ---: | ---: |
| Identity | +0, −0, ×1, ÷1 | 24 | 80 |
| Multiplication by zero | A positive count ×0 | 4 | 8 |
| Zero input | 0×2, 0÷2 | 8 | 16 |
| Positive self-division | 6÷6=1 | 6 | 20 |
| **Total** | | **42** | **124** |

The 21-context core is mirrored by applying each operation to the other person:

- **Identity:** affected count 4, 6 or 8; the other person's count is 6.
  Each of the four operations preserves the count and covers all three final
  relations. Four operations × two people × three outcomes = 24 contexts.
- **Multiplication by zero:** affected count 8; the other count is 0 or 6.
  The result is zero, supporting equality or a strict comparison with a
  positive collection. Two people × two feasible outcomes = four contexts.
- **Zero input:** affected count 0, multiplied or divided by 2; the other count
  is 0 or 6. Two operations × two people × two outcomes = eight contexts.
- **Self-division:** affected count 6, divided by 6; the other count is 0, 1
  or 2. Two people × three outcomes = six contexts.

Names are Alex and Sam, initial quantities use digits, initial mention order
is Alex then Sam, and counted objects are coins. Each context specifies one
operation and ends with "No other changes occur." Events affect only the
named person's count; any coins supplied or removed are external to the two
compared people. Mathematical count wording makes multiplication and division
explicit. These are controlled descriptions, not tests of general story wording.

## Paired comparisons and feasible outcomes

The identity and self-division families each support the existing five
comparisons: greater/less, equal/greater, equal/less, and equal/unequal with
each unequal direction. With both target perspectives, these give
`(8 identity families + 2 self-division families) × 5 × 2 = 100` pairs.

The six zero-related operation/person families each have only two outcomes.
They support equal/strict and equal/unequal, giving `6 × 2 × 2 = 24` pairs.
No impossible final relation is manufactured to fill a design cell. The total
is **124 pairs**, with 20 greater/less, 26 equal/greater, 52 equal/unequal and
26 equal/less rows. One plain target wording family is used.

Target perspective reversal preserves the context and final counts. C1 supports
T1 and C2 supports T2. Contexts recur across target choices and perspectives;
the 124 pairs are not independent mathematical situations.

## Scoring and optional controls

The [shared reporter](../report.py) accepts `--subcategory arithmetic_boundary_properties`
and defaults to **context sensitivity**, averaging the correctness of both
target-wise comparisons across contexts. It consumes four conditional target
likelihoods per pair; mean target-token log likelihood is the default reduction.
No true/false response format is used.

Each of the four properties receives **25% weight**. Within a property, average
operations, affected people, available contrast blocks, unequal directions and
target perspectives equally. Zero-related families have fewer possible
comparisons, so the headline does not force global 25% weights on all four
contrast blocks. Reports include a `property_id` breakdown. Raw row pooling
would give the 80 identity rows disproportionate weight.

The generator also writes **124 optional final-count control pairs** separately,
retaining the same target choices and correct answers. Inspect the
[side-by-side control review](generated/final_count_review.md). Controls use
`source_pair_id` and source context IDs to link back to property items. They
do not contribute to core accuracy. Supply `--control-scores` only when control
likelihoods are available; controls are off by default.

From the repository root:

```bash
python3 data/quantitative_properties/arithmetic_boundary_properties/generate.py
python3 -m unittest discover -s data/quantitative_properties/arithmetic_boundary_properties -p 'test_*.py' -v
python3 data/quantitative_properties/report.py \
  --subcategory arithmetic_boundary_properties \
  --scores /path/to/arithmetic_likelihoods.jsonl \
  --output-dir /path/to/new_arithmetic_report
```

Exports include contexts, paired JSONL/CSV, probes, full reviews and source/output
hashes. Generation and validation are implemented; human wording review and
model evaluation are pending. Division by zero, fractional inventories,
alternative numerical sets, paraphrase generalization and undefined-operation
classification are excluded.

Interpret this block alongside ordinary additive and multiplicative updates.
Ignoring events can succeed on identity and zero-input items; performance on
this subset alone does not establish that a model processes operations.
