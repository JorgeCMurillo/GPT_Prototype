# Multiplicative state updates: simple draft, v0.1

The separate [arithmetic-boundary-properties extension](../../arithmetic_boundary_properties/README.md)
adds ×1, ×0, zero input, ÷1 and positive self-division alongside additive
identities. It has 42 contexts and 124 pairs across both affected people.

Start with [all 24 underlying contexts](generated/overview.md), or inspect
[the paired answer choices](generated/review.md).

The four operations are **doubling, tripling, halving, and reducing to one third**.
Each applies to Alex or Sam, giving eight operation/actor families. Each family
has fewer, equal and more final outcomes, with one scaling event per context.

| Family | Initial Alex values | Initial Sam | Final Alex/Sam |
| --- | --- | ---: | --- |
| Target doubles | 3, 4, 5 | 8 | 6/8, 8/8, 10/8 |
| Reference doubles | 7, 8, 9 | 4 | 7/8, 8/8, 9/8 |
| Target triples | 2, 3, 4 | 9 | 6/9, 9/9, 12/9 |
| Reference triples | 8, 9, 10 | 3 | 8/9, 9/9, 10/9 |
| Target halves | 10, 12, 14 | 6 | 5/6, 6/6, 7/6 |
| Reference halves | 5, 6, 7 | 12 | 5/6, 6/6, 7/6 |
| Target reduces to one third | 15, 18, 21 | 6 | 5/6, 6/6, 7/6 |
| Reference reduces to one third | 5, 6, 7 | 18 | 5/6, 6/6, 7/6 |

Canonical target A is Alex; reference B is Sam. Event-family roles remain fixed
when the answer statement's perspective reverses.

## Constraints

- Apply exactly one of ×2, ×3, ÷2 or ÷3 to one person's count. The other count stays unchanged.
- All initial/final inventories are nonnegative integers. Division is exact; no rounding, remainders or fractional objects are included.
- Within each family, the scale, actor, event wording and initial comparison direction stay fixed. Only Alex's initial count varies to produce all three final relations.
- Every family includes non-crossing, equality and crossing cases. Doubling/tripling does not necessarily leave the actor with more; halving/reducing to one third does not necessarily leave the actor with fewer.
- The bank is external to both compared people. A bank doubling/tripling a count supplies the extra coins. A bank taking half leaves half; taking **two thirds** leaves **one third**.
- Short closure phrases exclude other changes and are shared with the additive core. No universal "now" marker is added.
- Every context and target stays within 20 whitespace-delimited words; the current maximum context length is 19.
- This draft uses one object type, one name pair, digits, and fixed initial mention order. It adds no quantity offsets, alternate target synonyms, target negation or multi-step events.

This is genuine scaling of the holding. Merely regrouping all coins into piles
would preserve the owner's total count and belongs to cardinality invariance.
Equal-group total inference (e.g. packs × cards per pack) is not included here.

## Size and target choices

**4 scale changes × 2 actors × 3 outcomes = 24 distinct contexts.**

Each three-outcome set supports greater/less, equal/greater, equal/less, and
equal/unequal in both unequal directions. Using both target perspectives and
one plain wording family gives **8 × 5 × 2 = 80 paired rows**, or 160 individual
context/answer-choice records. Targets reuse the additive core's wording,
including "more/fewer", "the same number", and "a different number".

Reversing perspective keeps contexts and final counts fixed; more/fewer swap
while equal/unequal are symmetric. C1 supports T1 and C2 supports T2 in each pair.
The 80 rows reuse the same 24 contexts and are not independent situations.

## Matched final-count controls

An additional **80 control pairs and 160 control probes** state the computed
final inventories directly, using **13 distinct count-only contexts**. Each
control preserves its update item's exact target statements, their order,
target perspective and correct answer. The control requires comparison but
does not require interpreting or applying a scaling event.

For example:

- Update: "Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur."
- Final-count control: "Alex has 10 coins; Sam has 8."
- Both choices: "Alex has more coins than Sam." / "Alex has fewer coins than Sam."

Controls are separate exports: `final_count_pairs.jsonl`,
`final_count_pairs.csv`, `final_count_probes.jsonl`,
`final_count_contexts.jsonl`, and the
[side-by-side review](generated/final_count_review.md). Each pair carries
`source_pair_id` and `source_context1_id`/`source_context2_id`; each probe also
carries `source_probe_id`. Identical final-count texts share context IDs,
including those reached through different scaling operations.

Use the same inference method and target choices for updates and controls.
Present only the context and target choices to the model, without metadata,
gold, source update text or answer indices. Compare matched C1/C2 correctness
and report control results separately, with the same source-item weights.
Control-correct / update-incorrect cases suggest a difficulty involving the
scaling event; the pattern does not uniquely identify its cause. These controls
do not add independent scaling situations or increase the 80-pair core size.
Generation, validation and aggregate reporting are implemented. The
[shared reporter](../../README.md#scoring-and-remaining-coverage) defaults to
context sensitivity and optionally compares matched controls. It balances
the four contrast blocks, unequal directions, four operations, two affected
people and both target perspectives. Model inference has not been run.

## Generate and validate

From the repository root, Python 3 standard library only:

```bash
python3 data/quantitative_properties/state_updates/multiplicative/generate.py
python3 -m unittest discover -s data/quantitative_properties/state_updates/multiplicative -p 'test_*.py' -v
```

Outputs include core and final-count-control contexts, paired JSONL/CSV,
individual probes, a complete context overview, reviews, and a source/output
hash manifest. The generator reuses the additive core's target-rendering and
shared final-count-control helpers and records those source dependencies.
It writes only its own known generated outputs.

The draft awaits human wording review and model evaluation. Context-sensitivity
scoring is available through the shared reporter. The original 120-pair
additive/transfer core remains a separate ability score. The future notes for **adding/removing 3 or 4
coins** still apply: tripling a count is a different operation from adding three.
