# Custom physical interactions (`physical_interactions_v0_3`)

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **761 pairs**. The source release and its review records are documented below.

Compiled minimal-pair benchmark covering five equal-weight physical-interaction families (**719 pairs** with 370 core pairs and 349 matched controls across 26 skills, 89 sub-scenarios and 367 scenes). Official EWoK physical-interactions items were not consulted.

## Physical principles

The family drafts use qualitative predictions from physics. When reviewing a pair, identify which interaction changes and which object the question asks about.

| Family | Principle and example |
| --- | --- |
| Applied forces | **Newton's first and second laws.** A stationary cart starts moving away when Maya pushes it and toward her when she pulls it. Once moving, it needs no continuing push to maintain a steady velocity if the net force is zero. [AF01a](applied_forces/applied_forces_v0_1_draft.md) |
| Collisions and reciprocity | **Newton's third law, momentum and impulse.** Maya pushes against a railing from a rolling chair. The railing pushes back on Maya, so she rolls away. Pulling on the railing reverses her motion. [CR01a](collisions_and_reciprocity/collisions_and_reciprocity_v0_1_draft.md) |
| Friction | **Sliding friction.** The same wooden block slows sooner on thick rough carpet than on smooth polished tile under comparable starting conditions. [FR01a](friction/friction_v0_1_draft.md) |
| Thermal interactions | **Heat transfer.** A lukewarm jar warms in hot water and cools in cold water. The temperature difference determines the direction of heat flow. [TH01a](thermal_interactions/thermal_interactions_v0_1_draft.md) |
| Attraction and repulsion | **Magnetism and electrostatics.** Bring two bar magnets close together. Opposite poles attract and matching poles repel. [AR01a](attraction_and_repulsion/attraction_and_repulsion_v0_1_draft.md) |

## Compiled releases

| Family | Skills | Sub-scenarios | Scenes | Pairs (core + ctrl) | Weight share | Release |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `applied_forces` | 5 | 17 | 59 | 91 (59 + 32) | 20.0% | [generated/](applied_forces/generated/review.md) |
| `collisions_and_reciprocity` | 6 | 23 | 98 | 197 (101 + 96) | 20.0% | [generated/](collisions_and_reciprocity/generated/review.md) |
| `friction` | 5 | 17 | 72 | 147 (72 + 75) | 20.0% | [generated/](friction/generated/review.md) |
| `thermal_interactions` | 5 | 17 | 74 | 151 (74 + 77) | 20.0% | [generated/](thermal_interactions/generated/review.md) |
| `attraction_and_repulsion` | 5 | 15 | 64 | 133 (64 + 69) | 20.0% | [generated/](attraction_and_repulsion/generated/review.md) |
| **Combined (`all`)** | **26** | **89** | **367** | **719 (370 + 349)** | **100.0%** | [generated/](generated/review.md) |

## Weighting & scoring

The scoring hierarchy follows `physical_relations_pilot`.

`category -> family (1/5 each) -> skill_id -> subscenario_id -> scenario_group_id -> contrast_design_id -> pair_id`

Matched controls share their parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights. Both `ewok_context_sensitivity` (default) and `completion_choice` are supported via `data.physical_interactions_pilot.report`.

## Reviewing v0.3

Start with the [review queue](generated/review_queue.md). In the [label sheet](review_labels.csv), enter decisions in `human_grade` and comments in `human_note`, then run the compiler. Edit prompts in the family drafts. The CSV contains a snapshot of each reviewed prompt. If any context or target changes, the compiler clears its grade and requests a new review.

Three agents audited the original 705 pairs for initial motion, force duration, force versus displacement, starting versus later speeds, time of observation and relevant properties held equal. The [wording changes](wording_changes_v0_3.csv) show every field edited in 183 existing pairs, including matched variants. FR16 now compares speeds a moment after skidding or launching. CR13 compares average stopping forces after separate stops from equal speeds.

Each agent then scored other families from anonymized pairs in shuffled order with randomized choices. Reviewers chose the most plausible mapping and graded both directions together. Everyday assumptions were acceptable. A different agent independently checked every C, D or disagreement with the key. The [initial flags](initial_flags.csv) retain all 12 original judgments and second opinions. After revisions to AF03h/l, CR15c/g/h and FR13c, two agents rescored those six pairs and both assigned B to each.

| Grade | Interpretation | Pairs at release |
| --- | --- | ---: |
| A | Strongly supported | 268 |
| B | Ordinary everyday expectation | 451 |
| C | Plausible everyday alternative | 0 |
| D | Incorrect or indefensible | 0 |

The follow-up cleared the six remaining flags. Two reviewers independently checked all 24 revised pairs with shuffled choices, including the matched controls. FR04b and FR04g now compare the same push on two surfaces after both reviewers flagged a gentle push as inconclusive. The [review history](review_history.csv) preserves the earlier ratings, including the intermediate review of FR04b. CR10h uses a positive claim and its direct negation, tagged `mixed` to distinguish it from controls with two negative targets. No human grades were assigned.

All 142 reverse diagnostics were scored, with 32 A and 110 B. A human decision takes precedence over the second opinion, which takes precedence over the first. Grades and review status appear in diagnostic slices and leave all weights unchanged.

## Strict comparisons

The 20 grids include six original comparisons, thirteen tests of cue alignment against mention order and one test of cue alignment against grammatical voice. In an aligned pair a superficial cue points to the keyed answer. In a conflicting pair it points to the alternative. Each row of a mention-order grid places the correct participant first in one pair and second in the other, for both contexts. The targets stay fixed.

| Cue comparisons | Grid IDs |
| --- | --- |
| Existing order variants added to strict scoring | AF14, CR15, CR23, FR14, TH15, AR13 |
| Fourteen new order controls | CR17i/j, FR15i/j, FR16i/j, TH16i/j, TH17h/i, AR14i/j, AR15h/i |
| Active and passive skaters, with mention order changing too | CR16c/d/e/g |

The original six comparisons remain in the same scenes.

| Pair IDs | First factor | Second factor |
| --- | --- | --- |
| CR01k–n | First landmark mentioned | Landmark used to describe motion |
| CR16j–m | Who pushes | Weighs more or less |
| CR18a/d/e/f | First impact described | Faster or slower cart |
| FR04h–k | Surface used to find the starting push | Better or worse grip |
| FR17a–d | Direction of belt and box | Whose speed is compared first |
| TH02a/j/p/q | First object in the context | First object in the outcome |

The compiler checks all four distinct cells and verifies the core links. Each order control shares its parent's scene and preserves the words in each context. The aligned and conflicting cores can occupy different scenes. Scene weights are unchanged from v0.2.

For either scoring axis, `report.score` returns `summary["control_checks"]`. Its `grids` section reports every cell and requires all eight judgments for a pass. The `matched_links` section counts how often a correct parent survives its controls. The `failures` list identifies the corresponding pair IDs. A tie fails the strict test. These diagnostics do not add any points to the overall score.

The [v0.3 shortcut audit](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/report.md) and [per-cell results](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/control_checks.json) measure baseline behavior. The audit's own queue tracks prediction failures. Use the [pair review queue](generated/review_queue.md) for judgments about physical plausibility.

## Recompile & test

Run these commands from the repository root.

```bash
python data/physical_interactions_pilot/generate.py
python -m pytest -q data/physical_interactions_pilot/test_generate_and_report.py
```
