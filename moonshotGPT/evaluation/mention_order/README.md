# Counterbalancing the first mention

The default evaluation in these seven domains includes **762 additional context pairs**. The first-mention rule scores 50% within all 1,221 eligible scenes across 46 families. These percentages describe the answer keys. Model scores require a new evaluation.

| Domain | Source pairs | Added | Evaluation pairs | Eligible after | First mention before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Agent Properties](../../data/agent_properties_pilot/order_controls.csv) | 1,054 | 128 | 1,182 | 355 | 62.9% | 50% |
| [Social Relations](../../data/social_relations_pilot/order_controls.csv) | 1,162 | 425 | 1,587 | 1,126 | 49.4% | 50% |
| [Physical Interactions](../../data/physical_interactions_pilot/order_controls.csv) | 719 | 42 | 761 | 295 | 53.3% | 50% |
| [Physical Relations](../../data/physical_relations_pilot/order_controls.csv) | 578 | 31 | 609 | 186 | 51.4% | 50% |
| [Physical Dynamics](../../data/physical_dynamics_pilot/order_controls.csv) | 1,096 | 127 | 1,223 | 550 | 50.0% | 50% |
| [Material Properties](../../data/material_properties_pilot/order_controls.csv) | 646 | 7 | 653 | 194 | 50.1% | 50% |
| [Material Dynamics](../../data/material_dynamics_pilot/order_controls.csv) | 806 | 2 | 808 | 190 | 51.0% | 50% |

Each linked file belongs to its domain. [Social Properties](../../data/social_properties_pilot/order_controls.csv) compiles its controls directly. Applying these extra loader edits to that domain would double count them.

The current Agent Properties controls use the updated stories for EA04d, EA04g, EA04k, EA10f, EA12i and EA12j. Earlier versions of the rice and pasta controls listed the same person first as the revised source. The updated controls reverse the mention order and keep each source’s words. [Previous snapshot hashes](../../data/agent_properties_pilot/previous_agent_snapshots.json) allow older evaluations to be replayed.

## What the check covers

For variable-swap targets of equal token length, take the first slot where the targets differ. When both labels occur in both contexts, choose the target whose label occurs first in each context. Average those two decisions, then apply the release weights renormalized over eligible pairs. Fifteen tagged source pairs lack a usable contrast and remain unchanged. A scene is identified by category, family and scenario group together.

Controls fill the missing order in each scene. Already balanced scenes need no additional order controls. Each added pair has the same targets and answer keys as its source. For example, in EX01g Mia borrows cash from Zara. In EX01g_order Zara lends the cash to Mia. Both support the answer that Mia must pay Zara back.

The evaluator checks both raw and weighted balance within scenes and preserves each scene's total weight. Individual wording weights can change. A family may have been close to 50% overall while containing opposing scene biases. This check addresses mention order only. Other cues such as grammatical voice and verb choice may remain.

## Use the balanced evaluation

The seven domain reporters apply the edits by default. The original generated files, human review labels and hashes are preserved. For example, from the moonshotGPT directory run the following in Python.

```python
from data.social_relations_pilot import report

rows, weights, payload = report.load_dataset("all")
subset, local_weights, _ = report.load_dataset("instruction_and_guidance")
original, old_weights, _ = report.load_dataset("all", balanced=False)
```

Use the original release for historical predictions. The separate fit_mention_order diagnostic remains unchanged. To write the active JSONL inputs, weights, manifest, family scores and side-by-side review sheet, run the following command.

```sh
python3 -m evaluation.mention_order runs/research/mention_order_current
```

Each domain CSV gives source IDs and controls. The active evaluation uses the [revised Emotion and Appraisal draft](../../data/agent_properties_pilot/emotion_and_appraisal/emotion_and_appraisal_v0_1_draft.md) and its generated files. The 24 added order controls for EA08, EA10 and EA12 follow those stories. The evaluator retains the earlier direct expressions of relief in eight source items and their four order controls. These 12 rows carry `wording_revision=relief_v4`. The previous [relief edits](../../data/agent_properties_pilot/relief.csv) are historical and no longer override the draft. Earlier balanced snapshots are recognized by their file hashes.

The exported rows carry `order_release=mention_order_v1`. Added rows link back through `order_source_id` and have `control=order_reversal`. They remain outside the existing comparison grids. In `review.csv`, the 287 rephrased pairs come first. The other 475 preserve each active source context's multiset of lowercase word tokens. All additions await human review. Check the roles, scope of modifiers, and intended answer in both contexts.
