# Static cardinality comparison, v2.0

The current static-comparison dataset covers strict inequality and equality of
finite collection sizes. It adds **sparse target negation**, rather than fully
crossing negation with every scene and numerical variant. Every context and
target has at most **20 whitespace-delimited words**. There are no state updates.

Start with the [overview](generated_extended/overview.md), or inspect
[every pair and gold constraint](generated_extended/review.md).
All items are generated and programmatically validated, awaiting wording review.
No models have been evaluated. These are custom items, not additions to official EWoK.

## Four contrast blocks

Write a = |A| and b = |B|. The symbols below describe canonical collection A versus B. Target-perspective
reversal expresses the same evidence from B's perspective: greater becomes less,
while equal and unequal remain unchanged.

| Contrast ID | Context outcomes | Affirmative pairs | Negation pairs | Total |
| --- | --- | ---: | ---: | ---: |
| `greater_less` | a > b versus a < b | 192 | 8 | 200 |
| `equal_greater` | a = b versus a > b | 192 | 8 | 200 |
| `equal_unequal` | a = b versus a ≠ b; unequal directions balanced | 384 | 8 | 392 |
| `equal_less` | a = b versus a < b | 192 | 8 | 200 |
| **Total** | | **960** | **32** | **992** |

There are **1,984 context records and 172 distinct context texts**, reusing the
11 original authored cases. These are not 992 independent situations.

The preserved original more/fewer release remains in `generated/`. Its 192
affirmative rows retain their original pair IDs, context IDs, texts and gold in
v2; new metadata identifies their contrast and predicate semantics. V2 output is
in `generated_extended/`. Existing saved reports are not modified.

## Evidence and equality

The two branches remain equally weighted:

- **Explicit cardinality comparison** (`explicit_cardinality`): small-gap coins,
  large-gap stickers, and the empty-set shell boundary. Both digits and number
  words, offsets 0/3/7, context entity orders, and target perspectives remain
  crossed in affirmative items. Zero remains zero in the underlying unequal
  shell variants.
- **Structural cardinality comparison** (`structural_cardinality`): injective
  matching and equal-capacity occupancy, with the same four scenes per subtype
  and original context/target order controls.

Numeric equality is constructed by **holding canonical B fixed and matching A
to B**. For example, 8/6 is paired with 6/6; 6/8 is paired with 8/8. The equal/unequal
block includes both directions, covering both lower- and higher-count equality
anchors. Shell cases include 0/0 as well as positive equal counts. The original
`quantity_rule` describes the underlying unequal inventory variants; equality
is derived from their reference count.

Matching equality uses a **bijection**: complete one-to-one matching with no
unmatched element on either side. Slot equality requires equal slot counts,
one object per occupied slot, and **both collections full**. Equal capacity
alone, or both collections being partly occupied, would not determine equality.

Equality contexts are shared across contrasts and target wordings using stable
context IDs. Reversing target perspective keeps the same context texts; it does
not regenerate different equality evidence. All pairs retain C1T1/C2T2 gold
alignment for EWoK-style evaluation.

## Same, equal, different, and unequal

These are wording alternatives, not separate abilities:

- Equality: "the same number" / "equal numbers".
- Inequality: "a different number" / "unequal numbers".
- Strict comparisons: "more/fewer" / "a greater/smaller number".

Templates refer to the **number of objects**, not whether the collections contain
the same individual objects. Each affirmative evidence variant has two target
templates. The main report averages wording rather than showing template-specific
scores. Template IDs remain available for later analysis.

## Sparse target-negation coverage

Each contrast has **eight** negation pairs: two numeric cases, one matching
case and one occupancy case, each from both target perspectives. This gives
four numeric and four structural negation pairs per block. It samples both
negation placements: four pairs negate Target1 and four negate Target2.

The deterministic subset is:

- Coins: digits, offset 0, context order A_B.
- Shells: number words, offset 0, context order B_A.
- Jars/lids: the authored matching contexts.
- Cartons/marbles: context order A_B.

Every selected condition includes both target entity orders. In equal/unequal,
coins and jars use the greater direction; shells and cartons use the less
direction, balancing both directions within each evidence branch.

Examples include "does not have more", "does not have fewer", "not the same
number", and "not different". Negation appears in a correct choice in one
context and an incorrect choice in its paired context. It cannot predict which
choice is correct on its own.

**Predicate metadata preserves the actual meaning**:

| Predicate | Meaning |
| --- | --- |
| `gt`, `lt` | strictly greater, strictly less |
| `eq`, `ne` | equal, unequal |
| `le` | not more: less **or equal** |
| `ge` | not fewer: greater **or equal** |

Thus "not more" is never assigned the predicate `lt`. Sparse target pairs must
have exactly one true choice in each of their actual contexts. Some choices
are complementary only on the block's selected outcomes: for example, "same"
versus "not same" in equal/greater also applies to the less direction in
equal/unequal. The validator evaluates truth conditions rather than assuming
all negated templates are universal synonyms of affirmative ones.

This is limited coverage of target negation; it does not test every wording,
scene or logical scope. Implicit negatives already present in structural evidence
(e.g. unmatched items) are not counted as additional target-negation probes.

## One averaged score

Each of the four contrast blocks receives **25%** weight. Within each block:

1. Balance the greater/less directions where both occur in equal/unequal.
2. Give explicit and structural evidence **50% each**.
3. Average subtypes, then cases, equally within their parents.
4. Average evidence variants equally within a case.
5. Average the available target wordings within each matched evidence variant.

A selected evidence variant has two affirmative targets and one additional
negated target template; an unselected variant has two affirmative templates.
The extra wording does **not increase that variant's total weight**, the scene's
weight, or its branch's weight. Negation is included in the single headline
score. It is not a separately weighted fifth contrast block.

Raw pooling would overweight numeric rows and the larger equal/unequal block.
Use `report_extended.py`. Ties are incorrect. Item exports retain effective
weights, contrast IDs, directions, target templates, and target polarity for
later diagnostics. No confidence interval is defined for these authored cases.

## Generate and score

The current default is **context sensitivity** using the
[shared reporter](../README.md#scoring-and-remaining-coverage), which consumes
all four context/target likelihoods per pair. Its `static_cardinality` option
uses this v2 release and preserves the weighting above. The command below is
the retained legacy completion-choice reporter, which accepts target labels.

From the repository root, using Python 3 standard library only:

```bash
python3 data/quantitative_properties/static_cardinality/generate_extended.py
python3 -m unittest discover -s data/quantitative_properties/static_cardinality -p 'test_*.py' -v
python3 data/quantitative_properties/static_cardinality/report_extended.py \
  --predictions /path/to/v2_paired_predictions.jsonl \
  --output-dir /path/to/new_v2_report_directory
```

Each prediction record supplies `pair_id`, `prediction_context1`, and
`prediction_context2`, with choices `Target1`, `Target2`, or `tie`. Every one of
the 992 pair IDs must be present exactly once. The report aggregates predictions;
it does not run model inference. Use one consistent model and scoring method
for all rows. The spatial benchmark's primary convention is raw mean conditional
target-token log likelihood without PMI.

Generated files include paired JSONL/CSV, individual probes, deduplicated contexts,
an overview, the complete review, and a manifest with source/output hashes.
The report saves exact inputs, a per-pair audit, hashes, one JSON summary, and one
headline accuracy in Markdown. Existing report directories are not overwritten.

The original v1 commands still operate on the preserved strict-comparison release.
All original limitations concerning hand-authored structures, repeated variants,
and human review of language entailment still apply. Dynamic updates, transfers,
continuous quantities, sufficiency, quantifiers and net change remain deferred.
