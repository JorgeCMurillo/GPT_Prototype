# Social interactions

**481 pairs** · 304 core pairs · 177 matched controls · 9 comparison grids

[All examples](generated/review.md) · [Pairs and answer keys](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair asks how one person's action affects another person in a particular situation. For example, Ben shuts the blinds. Does that help Nora? In [HH01a](helping_and_hindering/generated/review.md), the answer changes depending on whether Nora wants a dimmer or brighter room.

This pilot draws on EWoK’s social interactions domain. The release identifier is `social_interactions_v0_1`. All answer keys await human review.

See the [benchmark design review](../../../benchmark_checks/standardization/README.md) and [three-agent pilot](../../../benchmark_checks/standardization/pilot/README.md) for the audit, mathematical checks and proposed drink-order item. The draft remains separate from the scored release.

## Families

| Family and draft | Prefix | Core | Controls | Examples |
| --- | --- | ---: | ---: | ---: |
| [Helping and hindering](helping_and_hindering/helping_and_hindering_v0_1_draft.md) | `HH` | 80 | 47 | [127 pairs](helping_and_hindering/generated/review.md) |
| [Requests and responses](requests_and_responses/requests_and_responses_v0_1_draft.md) | `RR` | 64 | 38 | [102 pairs](requests_and_responses/generated/review.md) |
| [Agreement and disagreement](agreement_and_disagreement/agreement_and_disagreement_v0_1_draft.md) | `AD` | 64 | 38 | [102 pairs](agreement_and_disagreement/generated/review.md) |
| [Threats and incentives](threats_and_incentives/threats_and_incentives_v0_1_draft.md) | `TI` | 96 | 54 | [150 pairs](threats_and_incentives/generated/review.md) |

## Reading and scoring

Each pair has two contexts and two targets. Context1 supports Target1 and Context2 supports Target2. Context sensitivity compares the two contexts for each target. Completion choice compares the two targets under each context. Both use mean target-token log likelihood.

The [scoring module](report.py) weights families equally, then splits weight within each family by skill, subscenario, scene, contrast design and pair. It also reports results for substantive skills alone and compares matched forward and reverse inferences.

Keep matched controls with their parent pair. They vary tense, target wording, negation, clause order, participant roles or an irrelevant detail. Each family includes two role swaps that exchange the names in both contexts and both targets. The nine 2×2 grids vary cue alignment and clause order. A grid passes on a scoring axis only if all eight judgments are correct. Ties fail.

Each scene features two named people. Contexts have at most 20 words and targets at most 12. The two contexts may differ in length by up to two words, as may the two targets. See the [generator](generate.py) for the validation rules.

## Regenerate and test

Follow the [setup instructions](../README.md#setup-and-checks), then run these commands from `moonshotGPT/`.

```bash
python data/social_interactions_pilot/generate.py
python -m pytest -q data/social_interactions_pilot/test_generate_and_report.py
```
