# Social relations

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **1,587 pairs**. The source release and its review records are documented below.

**1,162 pairs** · 720 core pairs · 442 matched controls · 14 comparison grids

[All examples](generated/review.md) · [Pairs and answer keys](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair tests how a relationship affects behavior or what an action suggests about a relationship. Some judgments follow from an explicit rule. Others express an everyday expectation. The setting label records the source scene and may be implicit in the shortened wording. See the [authoring guide](AUTHORING_GUIDE.md) for the design rules.

This pilot draws on EWoK’s social relations domain. The release identifier is `social_relations_v0_1`. The answer keys are proposed judgments pending human review.

## Theoretical foundations

A relationship can tell us who has authority, who owes whom money or whether two people can succeed together. These sources motivated specific comparisons. The seven families are the benchmark authors' own grouping.

| Source | What to look for in the items |
| --- | --- |
| [Bugental (2000), social domains](https://pubmed.ncbi.nlm.nih.gov/10748640/) | **Hierarchy and reciprocity.** Maya is Leo's boss, so Maya approves Leo's time off. When Nora lends Ben money, Ben owes Nora repayment. Swapping roles reverses who acts in each case. [AU01a](authority/authority_v0_1_draft.md) · [EX01a](exchange_and_obligation/exchange_and_obligation_v0_1_draft.md) |
| [Earp et al. (2021), relational norms](https://www.nature.com/articles/s41467-021-26067-4) | **Multiple functions of a relationship.** Ask which aspect of the relationship matters here. Sharing an office for years supports recognizing a colleague by name. Getting along well supports choosing to sit together at lunch. These are different predictions. [FM01a](familiarity/familiarity_v0_1_draft.md) · [AF01a](affiliation/affiliation_v0_1_draft.md) |
| [Roseth, Johnson and Johnson (2008), social interdependence theory](https://pubmed.ncbi.nlm.nih.gov/18298270/) | **Shared goals and personal feelings.** In a soccer final with no draws, Maya and Leo are enemies on the same team or friends on opposing teams. If Maya wins, Leo wins in the first case and loses in the second. [GI11b](goal_interdependence/goal_interdependence_v0_1_draft.md) |

The soccer rules determine the result. The lunch choice is a plausible expectation that admits exceptions. The same distinction matters when reviewing the two remaining families. A tutor would usually explain a proof to a learner ([IN01a](instruction_and_guidance/instruction_and_guidance_v0_1_draft.md)), and a babysitter would usually check on a crying child ([CG01a](caregiving/caregiving_v0_1_draft.md)).

## Families

| Family and draft | Prefix | Core | Controls | Examples |
| --- | --- | ---: | ---: | ---: |
| [Familiarity](familiarity/familiarity_v0_1_draft.md) | `FM` | 108 | 62 | [170 pairs](familiarity/generated/review.md) |
| [Affiliation](affiliation/affiliation_v0_1_draft.md) | `AF` | 124 | 75 | [199 pairs](affiliation/generated/review.md) |
| [Goal interdependence](goal_interdependence/goal_interdependence_v0_1_draft.md) | `GI` | 104 | 55 | [159 pairs](goal_interdependence/generated/review.md) |
| [Authority](authority/authority_v0_1_draft.md) | `AU` | 96 | 60 | [156 pairs](authority/generated/review.md) |
| [Instruction and guidance](instruction_and_guidance/instruction_and_guidance_v0_1_draft.md) | `IN` | 96 | 62 | [158 pairs](instruction_and_guidance/generated/review.md) |
| [Caregiving](caregiving/caregiving_v0_1_draft.md) | `CG` | 96 | 64 | [160 pairs](caregiving/generated/review.md) |
| [Exchange and obligation](exchange_and_obligation/exchange_and_obligation_v0_1_draft.md) | `EX` | 96 | 64 | [160 pairs](exchange_and_obligation/generated/review.md) |

## Reading and scoring

Each item has two contexts and two targets. The intended matches are Context1 with Target1 and Context2 with Target2. For completion choice, compare the two targets under each context. For context sensitivity, compare the two contexts for each target. Both use mean target-token log likelihood.

The [scoring module](report.py) weights families equally, then splits weight within each family by skill, subscenario, scene, contrast design and pair. Keep matched controls together with their parent. A 2×2 grid passes on an axis only when all eight judgments are correct.

Contexts have at most 20 words and targets at most 12. The two contexts may differ by up to two words, as may the two targets. See the [generator](generate.py) for the checks on control pairs and answer keys.

## Regenerate and test

Follow the [setup instructions](../README.md#setup-and-checks), then run these commands from `moonshotGPT/`.

```bash
python data/social_relations_pilot/generate.py
python -m pytest -q data/social_relations_pilot/test_generate_and_report.py
```
