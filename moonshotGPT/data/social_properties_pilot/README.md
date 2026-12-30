# Social properties

**647 pairs** · 384 core pairs · 263 matched controls · 8 comparison grids

[All examples](generated/review.md) · [Pairs and answer keys](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair tests how a disposition affects behavior or what an action suggests about a person. These are ordinary expectations about behavior. The design draws on HEXACO facets, correspondent inference theory (Jones & Davis, 1965), the person–situation debate (Mischel, 1968), and research on agency and communion (Abele et al., 2016). Mischel's person–situation critique motivates relying on habitual, voluntary conduct rather than single situationally constrained acts—while requiring shortcut audits (`diagnostics.custom_benchmark_audit.habituality`) to verify that habituality adverbs themselves do not become exploitable lexical cues.

This pilot draws on EWoK’s social properties domain. The release identifier is `social_properties_v0_2`. The answer keys are proposed judgments pending human review.

## Families

| Family and draft | Prefix | Core | Controls | Examples |
| --- | --- | ---: | ---: | ---: |
| [Social engagement and assertiveness](social_engagement_and_assertiveness/social_engagement_and_assertiveness_v0_1_draft.md) | `SE` | 96 | 63 | [159 pairs](social_engagement_and_assertiveness/generated/review.md) |
| [Warmth, temperament and prosociality](warmth_temperament_and_prosociality/warmth_temperament_and_prosociality_v0_1_draft.md) | `WP` | 96 | 66 | [162 pairs](warmth_temperament_and_prosociality/generated/review.md) |
| [Integrity and humility](integrity_and_humility/integrity_and_humility_v0_1_draft.md) | `IH` | 96 | 69 | [165 pairs](integrity_and_humility/generated/review.md) |
| [Reliability and discretion](reliability_and_discretion/reliability_and_discretion_v0_1_draft.md) | `RD` | 96 | 65 | [161 pairs](reliability_and_discretion/generated/review.md) |

## Two-person counterbalancing

The 63 two-person scenes contain 82 wordings, including 19 tense, voice and other variants. Each wording appears in both mention orders with the same target texts and the same people performing the same actions. The v0.1 drafts include 27 reversals. The compiler adds [55 authored reversals](order_controls.csv) for v0.2. IH08g introduces both climbers before describing their actions, so its counterpart also reverses the introduction.

For each reversal, `order_source_id` identifies the exact wording it reverses. `parent_pair_id` identifies the original scene item. Keep the whole scene in one fold and weight the two orders equally. The first person mentioned is correct on 164 of 328 two-person choices and receives exactly 50% under the release weights. The score for a scene still has the same total weight as in v0.1.

Use the full release by default. For a smaller balanced evaluation, call `report.balanced_core(rows)` and recompute the weights with `report.hierarchical_weights(subset)`. This keeps the 384 original pairs, 63 corresponding reversals and eight additional clause-order controls needed to complete the grids. Filtering out all controls would restore the first-mention bias.

## Reading and scoring

Each item has two contexts and two targets. The intended matches are Context1 with Target1 and Context2 with Target2. For completion choice, compare the two targets under each context. For context sensitivity, compare the two contexts for each target. Both use mean target-token log likelihood.

The [scoring module](report.py) weights families equally, then splits weight within each family by skill, subscenario, scene, contrast design and pair. Keep matched controls together with their parent. A 2×2 grid passes on an axis only when all eight judgments are correct.

Contexts have at most 20 words and targets at most 12. The two contexts may differ by up to two words, as may the two targets. See the [generator](generate.py) for the checks on control pairs and answer keys.

## Regenerate and test

Follow the [setup instructions](../README.md#setup-and-checks), then run these commands from `moonshotGPT/`.

```bash
python data/social_properties_pilot/generate.py
python -m pytest -q data/social_properties_pilot/test_generate_and_report.py
```
