# Numeric quantitative state updates: compact core, v0.3

The separate [arithmetic-boundary-properties extension](../arithmetic_boundary_properties/README.md)
adds +0 and −0 alongside multiplicative identities, zero cases and positive
self-division. It has 42 contexts and 124 pairs across both affected people.

This draft contains **120 paired rows, 240 context records, and 18 distinct
context texts**. Start with [all 18 underlying situations](generated/overview.md)
or [every paired target variant](generated/review.md).
An initial model evaluation is saved in the
Qwen3 report (local file `runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_context_controls_20261210/report.md`).
Programmatic gold checks do not replace review
of natural-language entailment. The items are custom, not additions to official EWoK.

The separate [multiplicative extension](multiplicative/README.md) drafts doubling,
tripling, halving and reducing to one third, applied to either person. It has
24 underlying contexts and 80 paired rows with plain targets and both target
perspectives. The additive/transfer core and its scoring below remain separate.

## Operation types

Canonical A is Alex, the initial target; B is Sam, the initial reference.
These roles describe the event families and remain fixed when target statements
are expressed from Sam's perspective.

| Operation | Alex's possible initial counts | Sam initially | Fixed event | Final Alex/Sam |
| --- | --- | ---: | --- | --- |
| `target_gain` | 5, 6, 7 | 8 | Alex receives 2 from a bank. | 7/8, 8/8, 9/8 |
| `target_loss` | 7, 8, 9 | 6 | Alex gives a banker 2. | 5/6, 6/6, 7/6 |
| `reference_gain` | 7, 8, 9 | 6 | Sam receives 2 from a bank. | 7/8, 8/8, 9/8 |
| `reference_loss` | 5, 6, 7 | 8 | Sam gives a banker 2. | 5/6, 6/6, 7/6 |
| `reference_to_target` | 3, 4, 5 | 8 | Sam gives Alex 2. | 5/6, 6/6, 7/6 |
| `target_to_reference` | 7, 8, 9 | 4 | Alex gives Sam 2. | 5/6, 6/6, 7/6 |

All quantities are coins. Within each operation the initial comparison has the
same direction, but the final relation can be fewer, equal or more. Thus every
operation has a non-crossing case, an equality boundary, and an ordering reversal.
The event sentence is identical across its three situations; only Alex's starting
count varies, one coin at a time. Copying the initial relation or using only the
event's gain/loss direction cannot solve all three.

## Constraints and controls

- **One exhaustive event per context.** Three closure phrases exclude additional changes: "No other changes occur.", "Nothing else changes.", and "Neither count changes otherwise."
- **Explicit external exchanges.** A bank supplies gains; a banker receives external losses. The other person's count remains unchanged.
- **Conservative transfers.** A transfer changes both counts and preserves their sum. It changes the signed A-minus-B gap by twice the amount.
- **Feasible inventories.** Counts are nonnegative integers; no event removes more objects than the giver owns.
- **Final-state targets.** Gold is derived from the counts after the stated event. Target wording matches ordinary static comparisons, without a repeated temporal marker identifying update items.
- **Short wording.** At most 20 whitespace-delimited words per context and target; the current maximum context length is 18.
- **Controlled target perspectives.** Both A_B and B_A appear for every comparison and wording. Context texts, events, gold counts and context positions stay unchanged when perspective reverses.
- **Two wordings.** More/fewer and greater/smaller number; same/different number and equal/unequal numbers. These are averaged in one score.
- **Fixed core factors.** Digits, a two-coin event, Alex-then-Sam initial mention order, no common quantity offsets, one object type and one name pair.
- **No extra negation factor.** The core contains affirmative target statements. A sparse target-negation supplement can be designed separately.

This is a numeric core. It does not claim coverage of nonnumeric state updates,
different event magnitudes, multiple-step updates, equal changes to both people,
quantity-preserving rearrangements, or lexical/scene generalization. Initial
values vary to change the final comparison; they are not offset variants that
preserve the outcome.

## Closure wording

| Phrase | Operations |
| --- | --- |
| No other changes occur. | Target gains; reference loses |
| Nothing else changes. | Target loses; reference transfers to target |
| Neither count changes otherwise. | Reference gains; target transfers to reference |

Each phrase appears in two operation types, once with Alex as the event actor
and once with Sam. Each covers all three final relations twice across the 18
underlying contexts, and occurs in 40 paired rows. The wording stays identical
within each operation's three-outcome set and across target perspective/wording
variants. It therefore cannot distinguish outcomes within a matched comparison.
`closure_template_id` records the choice for later analysis. This is a balanced
allocation across operations, not an additional fully crossed wording factor;
it keeps the core at 120 paired rows.

## Matched final-count controls

The generator also exports **120 final-count control pairs, 240 control probes,
and six distinct count-only contexts**. These are separate from the 120 core
update pairs. Each control states the exact final inventories without the event,
retaining both target statements, their order, the target perspective and the
correct answer. Controls assess explicit comparison of the update's endpoint.

For example:

- Update: "Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur."
- Final-count control: "Alex has 9 coins; Sam has 8."
- Both choices: "Alex has more coins than Sam." / "Alex has fewer coins than Sam."

The exported files are `final_count_pairs.jsonl`, `final_count_pairs.csv`,
`final_count_probes.jsonl`, `final_count_contexts.jsonl`, and the
[side-by-side review](generated/final_count_review.md). Control pairs link to
updates through `source_pair_id` and `source_context1_id`/`source_context2_id`;
control probes also retain `source_probe_id`. Shared count-only contexts have
the same context ID. Pair IDs are distinct from core update IDs.

Evaluate controls using the same inference method as updates, showing only
the control context and its target choices to the model. Metadata, gold counts,
source update text and correct-answer indices are for evaluation bookkeeping.
For matched diagnostics, reuse each source pair's score weight and compare
correctness separately for C1 and C2. Report update and control accuracy and
the four matched correctness outcomes; do not add controls to core accuracy.
Getting the control right but the update wrong suggests difficulty involving
the update, rather than the endpoint comparison alone. Controls reuse only
six count statements, so these are not 120 independent comparison situations.

Generation validates the controls and records their counts, hashes and source
dependency in the manifest. The [shared reporter](../README.md#scoring-and-remaining-coverage)
now supports default context sensitivity and optional matched control reports.
The legacy scorer below still accepts core completion-choice labels only.

## Numeric generalization extension

The [number-variants diagnostic](number_variants/README.md) crosses event
amounts **2 and 3** with common starting-count offsets **0, 8 and 11** across all
six families. It contains **108 contexts and 720 pairs**: the original 120-pair
condition plus 600 new matched variants. Offset 11 was sampled uniformly from
3–19 excluding 8, recorded and frozen. Three-coin starting inventories are
recomputed to preserve the two-coin final inventories; adding the same offset
to both people preserves each final relation. Targets and event descriptions are matched.

The shared reporter accepts `--subcategory additive_number_variants`, with
context sensitivity by default, per-condition breakdowns and optional matched
final-count controls. This overlapping diagnostic is selected explicitly;
the original core below retains its original exports and score definition.

## Further extensions

- The number-variants extension implements three-coin magnitudes and a common count shift. Four-coin magnitudes and additional numerical sets can extend that design later.
- Within each matched outcome set, keep the action, actor and amount identical. Balance magnitudes across operation types so an amount does not identify a particular operation.
- Avoid making a temporal cue such as "now" a universal feature of update targets. If temporal-wording variants are introduced, counterbalance them across relevant conditions rather than tying a cue to the update category.
- The 120-pair core and expanded matched diagnostic have separate exports and reporting choices.

## Why 120 pairs

Each three-outcome set supports five context pairs:

- Greater versus less.
- Equal versus greater.
- Equal versus less.
- Equal versus unequal with the greater outcome.
- Equal versus unequal with the less outcome.

**6 operations × 5 pairs × 2 target perspectives × 2 wording templates = 120.**
The greater/less and two directional equality blocks each have 24 rows;
equal/unequal has 48. Context IDs link the repeated evidence across these rows.
Context1 supports Target1 and Context2 supports Target2 in every row.

## Scoring

The current default is **context sensitivity**, using the
[shared reporter](../README.md#scoring-and-remaining-coverage) and four likelihoods
per pair. It supports optional final-count-control reporting. The description
and command below document the retained legacy completion-choice scorer.

Give each of the four contrast blocks **25%** weight. Within equal/unequal,
balance the two unequal directions. Within every block/direction, average the
six operation types, two target perspectives and two wordings equally. Each
pair's accuracy is the average of its two context judgments. Ties are incorrect.

Each greater/less or directional equality row therefore has weight **1/96**;
each equal/unequal row has weight **1/192**. Raw pooling would overweight the
equal/unequal block. The headline is one balanced accuracy. No 50/50 numeric versus
structural split applies to this numeric-only core. Additive updates receive
1/6 of the [domain score](../README.md#domain-score). Repeated target variants are not independent situations,
and no confidence interval is defined.

From the repository root, using Python 3 standard library only:

```bash
python3 data/quantitative_properties/state_updates/generate.py
python3 -m unittest discover -s data/quantitative_properties/state_updates -p 'test_*.py' -v
python3 data/quantitative_properties/state_updates/report.py \
  --predictions /path/to/paired_predictions.jsonl \
  --output-dir /path/to/new_report_directory
```

Predictions are JSONL with `pair_id`, `prediction_context1`, and
`prediction_context2`; values are `Target1`, `Target2`, or `tie`. All 120 pair IDs
must occur exactly once. The report aggregates supplied predictions rather than
running model inference. Use one model and scoring method consistently; raw mean
conditional target-token log likelihood matches the primary spatial convention.

Generation exports paired JSONL/CSV, 240 individual probes, 18 unique contexts,
the overview and complete review, and a hashed manifest. Regeneration overwrites
only this draft's known generated files. The report saves exact inputs, hashes,
per-item weights and decisions, and a summary; existing report directories are
not overwritten. The static-comparison datasets remain separate.
