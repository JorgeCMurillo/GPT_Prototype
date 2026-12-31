# Agent properties

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **1,182 pairs**. The source release and its review records are documented below.

**1,054 pairs across six families** · 706 core pairs and 348 matched controls

[Read all examples](generated/review.md) · [Pairs and answer keys (JSONL)](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

Each pair changes one fact about a person or their surroundings. The task is to identify which mental state, ability or action should change and which should stay the same. This pilot draws on EWoK’s agent properties domain. See the [authoring guide](AUTHORING_GUIDE.md) for the design rules.

## Related research

The knowledge and belief family includes first-order false belief, a task familiar from theory of mind research. [Wimmer and Perner (1983)](https://pubmed.ncbi.nlm.nih.gov/6681741/) provide a useful comparison. The design brief identifies [EWoK](https://aclanthology.org/2025.tacl-1.57/) as the starting point and makes no claim of direct adaptation from that study.

**What did Hana see?** Hana thinks a report is on the desk. Sam moves it to the shelf. If Hana watches, she now thinks it is on the shelf. If she is outside during the move, she still thinks it is on the desk. The report ends up in the same place in both stories. Only Hana's access to the move changes. [KB05a](knowledge_and_belief/knowledge_and_belief_v0_1_draft.md)

## Families

| Family | Pairs | Prefix | Skills |
| --- | --- | --- | --- |
| [Perception](perception/perception_v0_1_draft.md) · [Examples](perception/generated/review.md) | **165** (107 core + 58 controls) · 2 grids | `PC` | Visual access and obstruction, auditory access and distance, contact and chemical senses, perception cue dissociation |
| [Knowledge and belief](knowledge_and_belief/knowledge_and_belief_v0_1_draft.md) · [Examples](knowledge_and_belief/generated/review.md) | **162** (104 core + 58 controls) · 2 grids | `KB` | Epistemic access and ignorance, belief persistence and false belief, belief revision from evidence, belief cue dissociation |
| [Needs and preferences](needs_and_preferences/needs_and_preferences_v0_1_draft.md) · [Examples](needs_and_preferences/generated/review.md) | **212** (151 core + 61 controls) · 2 grids | `NP` | Bodily states to desire, consumption and satiation, situational desirability, personal preferences, needs cue dissociation |
| [Capability and constraints](capability_and_constraints/capability_and_constraints_v0_1_draft.md) · [Examples](capability_and_constraints/generated/review.md) | **179** (120 core + 59 controls) · 2 grids | `CC` | Physical reach strength and mobility, learned skills and task match, tools and enabling resources, capability cue dissociation |
| [Goal-directed action](goal_directed_action/goal_directed_action_v0_1_draft.md) · [Examples](goal_directed_action/generated/review.md) | **180** (120 core + 60 controls) · 2 grids | `GA` | Belief guided search, choice approach and avoidance, effort efficiency and cost minimization, enabling actions and info seeking, action cue dissociation |
| [Emotion and appraisal](emotion_and_appraisal/emotion_and_appraisal_v0_1_draft.md) · [Examples](emotion_and_appraisal/generated/review.md) | **156** (104 core + 52 controls) · 2 grids | `EA` | Goal outcome and blocked progress, expectation and surprise, threat fear and relief, emotion cue dissociation |

## Minimal-pair & experimental control rules

- **Both-axes admissibility:** Every item in the main benchmark must be naturally decidable by human readers on both `ewok_context_sensitivity` and `completion_choice` (avoid awkward negated foils with lopsided base rates).
- **Scene minimalism & length caps:** Default to 1 focal agent + 1 object/event/setting (`simple_baseline`). Reserve 2-entity / 2-option swaps for `binding_control` (`role_swap__variable_swap`) and `mention_order` 2×2 grids. Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits (`\d`), `"identical"`, `"alike"`, or cardinal directions.
- **Operational invariance:** Test the "should remain unchanged" half of each regularity via strict 2×2 cue-dissociation grids (`cue_alignment` × `{mention_order | context_voice | clause_order | framing}`) and/or matched `irrelevant_change` controls.
- **Passive-voice scope:** Restrict `context_voice=passive` to event/action clauses that passivize naturally; use `clause_order` or `context_framing` controls on stative families (`needs_and_preferences`, `emotion_and_appraisal`).
- **Grid label constraint:** Strict `mention_order` 2×2 grids require `(Target1, Target2)` to stay fixed across all four cells, differ by **exactly one label token**, and mention both distinguishing tokens **exactly once** in each context with identical word multisets.
- **Weighting & scoring:** Uses the 7-level uniform-tree hierarchy:
  `category -> family -> skill_id -> subscenario_id -> scenario_group_id -> contrast_design_id -> pair_id`.
  Both `ewok_context_sensitivity` (default) and `completion_choice` are supported via `data.agent_properties_pilot.report`.

## Regenerate and test

Follow the [setup instructions](../README.md#setup-and-checks), then run these commands from `moonshotGPT/`.

```bash
python data/agent_properties_pilot/generate.py
python -m pytest -q data/agent_properties_pilot/test_generate_and_report.py
```
