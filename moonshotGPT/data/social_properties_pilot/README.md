# Social properties

**647 pairs** · 384 core pairs · 263 matched controls · 8 comparison grids

[All examples](generated/review.md) · [Pairs and answer keys](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair asks what a disposition predicts about behavior or what behavior suggests about a person. The keys capture everyday expectations about fictional people.

This pilot draws on EWoK’s social properties domain. The release identifier is `social_properties_v0_2`. The answer keys are proposed judgments pending human review.

## Theoretical foundations

The design uses HEXACO to select traits and correspondent inference theory to decide what evidence supports a trait judgment. Two further sources help separate traits and limit how much we infer from one episode.

| Source | What to look for in the items |
| --- | --- |
| [Lee and Ashton, HEXACO personality facets](https://hexaco.org/scaledescriptions) | **Sociability and social boldness.** Nora enjoys hosting neighbors but shies away from crowds. In the other version she speaks confidently in public and spends evenings alone. Use her choice of company to judge sociability. [SE10b](social_engagement_and_assertiveness/social_engagement_and_assertiveness_v0_1_draft.md) |
| [Jones and Davis (1965), correspondent inference theory](https://www.sciencedirect.com/science/article/abs/pii/S0065260108601070) | **Choice and obligation.** Eli gives a small sum freely while Sam pays a large required fee. The voluntary gift gives stronger evidence of generosity. Swapping who gives freely should reverse the judgment. [WP11b](warmth_temperament_and_prosociality/warmth_temperament_and_prosociality_v0_1_draft.md) |
| [Mischel (1968), *Personality and Assessment*](https://ci.nii.ac.jp/ncid/BD05213412?l=en) | **Person and situation.** Omar chooses to miss short shifts while floods keep Hana from long ones. The flood explains Hana's absence. Look for repeated choices before inferring a stable disposition. [RD11b](reliability_and_discretion/reliability_and_discretion_v0_1_draft.md) |
| [Abele et al. (2016), agency and communion](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01810/full) | **Warmth and morality.** Maya greets colleagues stiffly but reports her billing errors. In the other version she greets them cheerfully and hides her errors. Her reporting behavior provides the evidence about honesty. [IH10b](integrity_and_humility/integrity_and_humility_v0_1_draft.md) |

The [habituality audit](../../diagnostics/custom_benchmark_audit/habituality.py) checks whether words such as “usually” or “always” can give away the answer on their own.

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
