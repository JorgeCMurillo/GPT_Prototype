# Static cardinality comparison

**Current release: [v2 equality contrasts and sparse negation](README_EXTENDED.md).**
Start with its [overview](generated_extended/overview.md). It has 992 paired rows,
including eight target-negation probes in each of four contrast blocks.

The documentation below describes the preserved original v1 release. Use
`generate_extended.py` and `report_extended.py` for the expanded current release.

## Original more/fewer release, v1.0

This subcategory of the custom quantitative-properties benchmark tests whether a
model can establish **|A| > |B|** or **|A| < |B|** for two finite collections.
Every context has **at most 20 whitespace-delimited words**. There are no state
updates, equality answers, or direct statements of the target inequality.

Start with the [11-case overview](generated/overview.md), or inspect
[every pair and its gold constraints](generated/review.md).
All items are generated and programmatically validated, awaiting human review.
No models have been evaluated. The EWoK-style export is a compatibility view of
new custom items, not an addition to the official EWoK dataset.

## Evidence branches

| Branch | Purpose | Subtypes and cases | Pairs |
| --- | --- | --- | ---: |
| Explicit cardinality comparison (`explicit_cardinality`) | Compare numerically stated collection sizes. | Small cardinality gap: 8/6 coins; large cardinality gap: 12/3 stickers; empty-set boundary: 4/0 shells. | 144 |
| Structural cardinality comparison (`structural_cardinality`) | Infer the cardinality relation without explicit counts. | Injective matching with unmatched remainder; equal-capacity occupancy comparison. | 48 |

**Injective matching with unmatched remainder** (`injective_matching`): every
element of one collection is matched to a distinct element of the other, which
has a nonempty unmatched remainder. For finite sets, an injection from A into B
that is not surjective implies |A| < |B|. Scenes: jars/lids, guests/chairs,
coats/hooks, and envelopes/stamps.

**Equal-capacity occupancy comparison** (`equal_capacity_occupancy`): two sets
have equally many slots; all counted objects occupy slots, one per occupied
slot. One collection fills every slot, and the other leaves at least one empty.
If capacity is n and the partial collection has k objects, then k < n. Scenes:
cartons/marbles, trays/pencils, card sheets/cards, and parking rows/cars. Slot
counts, not physical volume, determine capacity. Each described scene concerns
the named objects and their slots; unrelated slot contents are outside the scene.

## Crossed variants

| Component | Factors before target wording | Base pairs | With both target templates |
| --- | --- | ---: | ---: |
| Explicit cardinality | 3 cases × 2 number forms × 3 offsets × 2 context entity orders × 2 target entity orders | 72 | 144 |
| Injective matching | 4 scenes × 2 target entity orders | 8 | 16 |
| Equal-capacity occupancy | 4 scenes × 2 context entity orders × 2 target entity orders | 16 | 32 |
| **Total** | | **96** | **192** |

There are **384 context records, 96 distinct context texts, and 11 authored cases**.
Context IDs are stable across target templates and target entity reversal.
Those target variants reuse evidence; they are not independent situations.

Numeric evidence uses digits and number words. Ordinary offsets add 0, 3, or 7
to both cardinalities, preserving the gap. The empty-set case instead retains
zero: **4/0, 7/0, 11/0**, with mirrored versions. Its gap therefore changes.

`context_entity_order` controls the inventory clause order or the order in which
the two slot collections are listed. It does not add a second constraint-clause
order factor. Matching contexts have `not_applicable` for this control.
`target_entity_order` switches the comparison from A versus B to B versus A.

Each base pair has both `target_template_id` values:

- `more_fewer`: "Alex has more coins than Sam." / "Alex has fewer coins than Sam."
- `greater_smaller_number`: "Alex has a greater number of coins than Sam." /
  "Alex has a smaller number of coins than Sam."

Scenes involving different object types use "There are more jars than lids."
and "There is a greater number of jars than lids.", with corresponding lower-count
targets. Contrasting targets have equal word counts within each template; model
token counts may differ. Occupancy scenes use "Carton A holds more marbles than
carton B." and its variants. Scene wording varies while keeping sufficient constraints.

Targets are fixed across each context pair. For EWoK compatibility, Context1
supports Target1 and Context2 supports Target2. Target1 always expresses a higher
count for the target subject; reversing target entity order also reverses the
context placement. Structured gold always describes canonical A versus B.
Answer-option order is not an additional crossed factor. A fixed choice of
either target scores 50% across the two contexts.

## One averaged score

1. Average the two context judgments within each paired row.
2. Average target wording templates equally within each matched variant.
3. Average offsets, number forms, and entity-order variants within each case.
4. Average cases within each subtype, then subtypes within each branch.
5. Average **explicit cardinality and structural cardinality equally (50/50)**.

Thus each numeric case receives 1/6 of the final weight. Each structural scene
receives 1/16. A raw average of all rows would give numeric evidence 75% weight
and is not the benchmark score. The main report shows one balanced accuracy;
template IDs and item-level results allow later diagnostics. Ties count as incorrect.

## Generate, validate, and score

This preserved v1 release's scorer uses completion choice. For the current
v2 benchmark, the [shared reporter](../README.md#scoring-and-remaining-coverage)
defaults to context sensitivity using four likelihoods per pair.

From the repository root, using Python 3 (standard library only):

```bash
python3 data/quantitative_properties/static_cardinality/generate.py
python3 -m unittest discover -s data/quantitative_properties/static_cardinality -p 'test_*.py' -v
```

Regeneration replaces only this subcategory's known files in `generated/`.
Authored cases and renderers in [generate.py](generate.py) are the source of truth.

The report accepts **paired predictions**, one JSON object per pair:

```json
{"pair_id": "<pair_id from pairs.jsonl>", "prediction_context1": "Target1", "prediction_context2": "Target2"}
```

Predictions must be `Target1`, `Target2`, or `tie`. All 192 pair IDs must be
present exactly once. Choose each prediction by comparing the same two target
statements under its context, using one consistent model and scoring method.
For comparison with the existing spatial reports, use raw mean conditional
target-token log likelihood without PMI. This report aggregates supplied
predictions; it does not run inference or verify the model/scoring provenance.

```bash
python3 data/quantitative_properties/static_cardinality/report.py \
  --predictions /path/to/paired_predictions.jsonl \
  --output-dir /path/to/new_report_directory
```

The report rejects missing, duplicate, unknown or malformed predictions and
incomplete/modified designs. It saves `report.md`, `summary.json`,
`item_scores.jsonl` (including weights and template IDs), and exact input copies
with hashes. Existing report directories are not overwritten.

## Files

- `generated/pairs.jsonl`: 192 paired rows with EWoK-style fields, explicit gold, and variant metadata.
- `generated/pairs.csv`: spreadsheet-friendly view, excluding nested gold.
- `generated/probes.jsonl`: 384 individual context/target-choice records; zero-based correct target indices.
- `generated/contexts.jsonl`: 96 distinct contexts with stable IDs and structured evidence.
- `generated/overview.md`: representative pair for every authored case.
- `generated/review.md`: all variants, target choices, word counts, and gold constraints.
- `generated/manifest.json`: counts, weighting, validation status, and source/output SHA-256 hashes.

## Scope and limitations

The numeric and structural branches require different inferences, so their
contrast does not isolate the effect of numeric notation. Gap size and object
identity are confounded in the three numeric cases. The eight structural scenes
instantiate two underlying inference patterns; renamed objects and wording
variants are not new independent structures. These authored development cases
are not random samples of quantitative reasoning. No split or confidence interval
is defined.

Validation derives gold from structured evidence and checks its agreement with
authored text renderers. It does not prove natural-language entailment; human
review is still needed. No hidden numerical witness counts determine structural
labels.

Dynamic comparisons, transfers, quantity preservation, equality, direct-label
controls, neutral C0 contexts, continuous quantities (more/less), sufficiency,
quantifiers, and net change are deferred.
