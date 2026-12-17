# Cardinality invariance: contexts and targets, v0.2

This is an authored context draft for reviewing whether transformations that
change arrangement, orientation or location preserve the number of individual
objects or people in each collection. Begin with
[all 48 contexts and expected relations](generated/overview.md).

**4 settings × 4 transformations × 3 relations = 48 core contexts.**
The maximum context length is **17 words**, below the 20-word limit. The core
sentences and gold counts are unchanged by the target expansion.
There are **160 transformed paired rows**, using one plain target wording family
and both target perspectives. Start with the [target and perspective table](generated/targets.md),
or inspect [all paired contexts and choices](generated/paired_review.md).
No model evaluation has been performed. Aggregate scoring is implemented in the
[shared reporter](../README.md#scoring-and-remaining-coverage), with context
sensitivity as the default and optional baseline-control reporting.

## Settings and transformations

| Setting | Counted individuals | Rearrangement | Reorientation | Translation | Regrouping |
| --- | --- | --- | --- | --- | --- |
| Loose objects | Buttons | Spread across a table | Turn each over | Move to another table | Separate into piles |
| Arranged pieces | Tiles | Rearrange into a circle | Rotate the arrangement | Slide the whole arrangement | Divide among rows |
| Natural collections | Pebbles | Line up scattered pebbles | Turn each over | Carry to another spot | Gather into clusters |
| Groups of people | Team players | Change line into circle | Face the opposite direction | Walk to another field | Split into smaller groups |

These are four everyday settings, not four independent mathematical structures.
All instantiate cardinality invariance. Reorientation includes rotating an
arrangement as well as turning individual objects or people.

## Counting scope and gold

Canonical A is Alex's collection or team; B is Sam's. The three starting cases
are **8/6, 6/6, and 6/8**, with expected relations **more, equal, and fewer**.
Both final cardinalities equal their initial values: |T(A)| = |A| and
|T(B)| = |B|. The comparison is therefore preserved.

Count the same individual **buttons, tiles, pebbles or players**. Piles, rows,
clusters and subgroups describe arrangements; they are not the counted units.
Possession and team membership remain the collection boundaries even when
objects or people move elsewhere. These contexts concern total collection
membership, rather than the number visible in a region.

Each action is authored to preserve all individuals and their collection
membership. No counted individual is added, removed, split into new individuals,
or merged with another. Splitting a team into subgroups preserves its original
members; it does not split people or create new players. These constraints are
recorded explicitly in structured gold, without repeating a universal closure
sentence or inserting "now" into every context.

The validator checks these authored constraints and counts. It cannot prove
that every sentence expresses them unambiguously; the draft awaits human
wording review.

## Controls

- Every setting/transformation combination covers all three relations.
- The exact action and affected owner stay fixed across those three outcomes.
- Two transformations affect Alex and two affect Sam within each setting.
- Each transformation affects Alex in two settings and Sam in two settings.
- Digits, initial Alex-then-Sam mention order, and the three count combinations
  are fixed for this first draft. No common quantity-offset factor is added.
- Original collection identity and counting units remain fixed across a transformation.
- Actions vary naturally across settings; they do not state the expected comparison.

This compact draft tests whether arrangement/location changes interfere with
an otherwise supported comparison. The separate state-update dataset tests
responding to events that really change cardinalities. Success on invariance
alone would not establish that a model processes all events correctly.

## Matched baselines

Each core context references its initial-count statement without the action.
There are **12 distinct baseline texts**: four settings × three relations.
Each baseline is shared by the four transformations of that same setting and
relation. They are exported separately and are not additional transformed
contexts or paired rows.

Baseline IDs and text are included in each core record. The paired export adds
**40 distinct baseline pairs**, shared across the four transformations of each
setting. Each uses the exact same two answer choices and perspective as its
transformed partners. Later evaluation can measure changes in correctness or
likelihood. The shared reporter supports these optional baseline comparisons
using the same source-item weights. No model baseline score has been computed yet.

## Targets and reversed perspectives

The core contexts support five context pairs per scene: greater/less,
equal/greater, equal/less, and equal/unequal in both unequal directions.
Each appears from both perspectives:

| Canonical fact | Alex-first wording | Sam-first wording |
| --- | --- | --- |
| A > B | Alex has more buttons than Sam. | Sam has fewer buttons than Alex. |
| A = B | Alex has the same number of buttons as Sam. | Sam has the same number of buttons as Alex. |
| A < B | Alex has fewer buttons than Sam. | Sam has more buttons than Alex. |
| A ≠ B | Alex has a different number of buttons from Sam. | Sam has a different number of buttons from Alex. |

For people, targets refer to the teams and count players: "Alex's team has more
players than Sam's team." The reverse statement is "Sam's team has fewer players
than Alex's team." Buttons, tiles, pebbles and players remain the counted units.

**16 scenes × 5 comparisons × 2 perspectives = 160 paired rows**, or 320
individual context/answer-choice records. These reuse the same 48 context texts.
There is one `plain` target template; extra greater/smaller-number synonyms and
target negation are not crossed in this expansion.

Within each pair, both contexts use the same two target statements, with one
correct choice per context. Context1 supports Target1 and Context2 supports
Target2. Reversing target perspective preserves context text, context positions,
baseline links and gold counts. Strict comparisons swap more/fewer; equality
and inequality are symmetric. Thus Target1 may say "fewer" in a Sam-first pair.
Validation checks target truth from both initial and final cardinalities.

## Files and validation

- [generate.py](generate.py): authored settings/actions, controls and structured gold.
- [generated/overview.md](generated/overview.md): every core sentence, word count, expected relation and before/after counts.
- `generated/contexts.jsonl`: 48 core records with metadata, baseline links and gold.
- `generated/contexts.csv`: spreadsheet-friendly view with initial/final counts.
- `generated/baselines.jsonl`: 12 shared baseline records.
- [generated/targets.md](generated/targets.md): all target statements and their perspective reversals, plus an example pair.
- [generated/paired_review.md](generated/paired_review.md): all 160 pairs with both choices, contexts, baseline text and gold.
- `generated/pairs.jsonl` and `generated/pairs.csv`: 160 transformed EWoK-style paired rows with explicit gold and variant metadata.
- `generated/baseline_pairs.jsonl`: 40 distinct baseline pairs with identical target choices.
- `generated/probes.jsonl`: 320 individual context/answer-choice records, with zero-based correct target indices.
- `generated/manifest.json`: coverage, controls, validation status and source/output hashes.

From the repository root, using Python 3 standard library only:

```bash
python3 data/quantitative_properties/cardinality_invariance/generate.py
python3 -m unittest discover -s data/quantitative_properties/cardinality_invariance -p 'test_*.py' -v
```

Regeneration overwrites only the known outputs in this draft's `generated/`
directory. The static and state-update datasets are separate. These authored
development contexts and repeated baseline facts are not independent random
samples; no confidence interval or train/test split is defined.

The shared scorer balances contrast blocks, unequal directions, settings,
transformations and both target perspectives. Its default headline averages
the two target-wise context-sensitivity judgments, with ties incorrect.

Additional objects, counts, names, number forms, context orders, synonymous
target wordings and negation can be considered after review of the contexts
and targets.
