# Social properties

**592 pairs** · 384 core pairs · 208 matched controls · 8 comparison grids

[All examples](generated/review.md) · [Pairs and answer keys](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair tests how a disposition affects behavior or what an action suggests about a person. These are ordinary expectations about behavior. The design draws on HEXACO facets, correspondent inference theory, and research on agency and communion.

This pilot draws on EWoK’s social properties domain. The release identifier is `social_properties_v0_1`. The answer keys are proposed judgments pending human review.

## Families

| Family and draft | Prefix | Core | Controls | Examples |
| --- | --- | ---: | ---: | ---: |
| [Social engagement and assertiveness](social_engagement_and_assertiveness/social_engagement_and_assertiveness_v0_1_draft.md) | `SE` | 96 | 52 | [148 pairs](social_engagement_and_assertiveness/generated/review.md) |
| [Warmth, temperament and prosociality](warmth_temperament_and_prosociality/warmth_temperament_and_prosociality_v0_1_draft.md) | `WP` | 96 | 52 | [148 pairs](warmth_temperament_and_prosociality/generated/review.md) |
| [Integrity and humility](integrity_and_humility/integrity_and_humility_v0_1_draft.md) | `IH` | 96 | 52 | [148 pairs](integrity_and_humility/generated/review.md) |
| [Reliability and discretion](reliability_and_discretion/reliability_and_discretion_v0_1_draft.md) | `RD` | 96 | 52 | [148 pairs](reliability_and_discretion/generated/review.md) |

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
