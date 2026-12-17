# Additive number generalization

This diagnostic extension crosses **event amounts 2 and 3** with **common count
offsets 0, 8 and 11**, producing six matched conditions. Each contains the same
six operation families, three final outcomes, both target perspectives and two
wording templates: **18 contexts and 120 paired rows per condition**.
The complete extension has **108 context texts, 720 pairs and 1,440 probes**.
The original-number/two-coin condition reproduces the 120-pair core; the other
five other conditions add **600 new pairs**. The original core exports and saved
model evaluations are preserved.

The additional offset **11** was selected with one uniform `secrets.choice`
draw from integers 3–19, excluding the already-present offset 8. The draw and
candidate list are recorded in [offset_selection.json](offset_selection.json)
and the generated manifest. The value is frozen; regeneration does not redraw it.

Inspect [all starting/final counts](generated/overview.md),
[every paired comparison](generated/review.md), or
[the optional final-count controls](generated/final_count_review.md).

## The matched design

For the target-gain family, with the same more/fewer/equal target statements:

| Condition | Equality case | Fewer case |
| --- | --- | --- |
| Amount 2, offset 0 | Alex 6, Sam 8; Alex receives 2 → 8/8 | Alex 5, Sam 8; Alex receives 2 → 7/8 |
| Amount 2, offset 8 | Alex 14, Sam 16; Alex receives 2 → 16/16 | Alex 13, Sam 16; Alex receives 2 → 15/16 |
| Amount 3, offset 0 | Alex 5, Sam 8; Alex receives 3 → 8/8 | Alex 4, Sam 8; Alex receives 3 → 7/8 |
| Amount 3, offset 8 | Alex 13, Sam 16; Alex receives 3 → 16/16 | Alex 12, Sam 16; Alex receives 3 → 15/16 |
| Amount 2, offset 11 | Alex 17, Sam 19; Alex receives 2 → 19/19 | Alex 16, Sam 19; Alex receives 2 → 18/19 |
| Amount 3, offset 11 | Alex 16, Sam 19; Alex receives 3 → 19/19 | Alex 15, Sam 19; Alex receives 3 → 18/19 |

Every family also includes a more-than case. Within each condition and family,
the event's kind, actor, amount and closure sentence stay fixed across the
three outcomes. Initial ordering stays fixed while the final ordering can be
preserved, reach equality or reverse.

The design applies to external gains/losses for either person and transfers
in both directions. Three-coin events are formed by working backward from
the desired final counts: subtract the gain from the affected starting count,
add a loss to it, or add the transfer to the giver and subtract it from the
receiver. Thus amounts 2 and 3 have **identical endpoints** within an offset,
while each shifted condition adds its offset to both starting and final counts.
Transfers conserve the two-person total and change the signed count gap by
twice the transferred amount.

Names, objects, target text, perspective, event wording apart from the amount,
closure phrasing and correct answers are matched. All inventories are feasible
nonnegative integers; contexts and targets remain within 20 words.

Changing event amount necessarily changes the initial inventories to preserve
the endpoint. This is a matched generalization test, not an isolated lexical
substitution of "2" with "3". It does not separate numeral familiarity from
arithmetic computation by itself.

## Scoring and controls

Use the shared reporter's **`additive_number_variants`** subcategory. Default
scoring is context sensitivity with mean full-target conditional log likelihood.
Give each amount/offset condition equal weight, then balance contrast blocks,
unequal directions, operation families, target perspectives and wording.
The report includes `variant_id`, `event_amount` and `quantity_offset`
breakdowns so each of the six conditions can be compared directly.

The main benchmark retains its five primary categories. This overlapping
diagnostic extension is selected explicitly and is excluded from the evaluator's
default category list and the primary-suite total.

`baseline_pair_id` identifies the original core pair; `matched_pair_id` groups
all six conditions. `variant_matches.jsonl` contains **600 links** from the
extension's baseline condition to its other conditions.

There are also **720 optional final-count control pairs** using **18 distinct
count-only contexts**. Amounts 2 and 3 share final-count control text and target
choices at a given offset. Controls inherit source-item weights and do not
enter the update score. They are off by default; include them with
`--control-scores` when using the reporter or `--include-controls` when running
model inference.

```bash
python3 data/quantitative_properties/state_updates/number_variants/generate.py
python3 -m unittest discover -s data/quantitative_properties/state_updates/number_variants -p 'test_*.py' -v
python3 data/quantitative_properties/report.py \
  --subcategory additive_number_variants \
  --scores /path/to/number_variant_likelihoods.jsonl \
  --output-dir /path/to/new_variant_report
```

Generation records source and output hashes. Arithmetic, matching, truth
conditions, ordering transitions and export reproducibility are validated.
Human wording review is pending. These are authored matched variants, not
independent samples or a broad test of numerical generalization.

## Initial model evaluation

The initial four conditions (offsets 0 and 8) of the pinned
`Jorgeis1/qwen3-778m-finewebedu-20b` checkpoint were evaluated with
default context sensitivity and optional final-count controls. Each condition
contains 120 pairs with the same design weights.

| Event amount | Common count offset | Update accuracy | Final-count control | Equal versus less |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 61.20% | 45.83% | 70.83% |
| 2 | +8 | 50.26% | 55.21% | 52.08% |
| 3 | 0 | 51.82% | 45.83% | 54.17% |
| 3 | +8 | 46.09% | 55.21% | 41.67% |

The baseline's likelihoods were reproduced exactly by reusing the original
token-level scores. New sequences were evaluated with the same float32/eager
settings; token reductions and aggregate scores passed reconstruction checks.
These results suggest sensitivity to the chosen numerical sets, without
identifying a unique cause. Full scores, matched inputs and provenance are in
the [evaluation report](../../../../runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_additive_number_variants_20261210/report.md).

## Random-offset follow-up

The frozen +11 offset was evaluated with the same checkpoint and numerical
settings, reusing the prior condition likelihoods exactly.

| Event amount | Count offset | Update accuracy | Final-count control | Equal versus less |
| ---: | ---: | ---: | ---: | ---: |
| 2 | +11 | 46.88% | 60.94% | 47.92% |
| 3 | +11 | 50.78% | 60.94% | 50.00% |

All six conditions and the saved draw are available in the
[follow-up report](../../../../runs/research/quantitative_properties/qwen3_778m_finewebedu_20b_additive_offset11_20261210/report.md).
