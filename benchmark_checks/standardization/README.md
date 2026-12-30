# Standardizing the custom world-knowledge benchmarks

Design review · 27 December 2026
[Worked checks and scoring results](evidence.md) · [Reusable authoring and review sheet](template.md) · [Read-only analysis](checks.py)

Follow-up · 28 December 2026 · [Three-agent critique of Social Interactions](pilot/README.md) · [Mathematical checks for paired items](pilot/math.md)

**Use [the agreed terminology](#agreed-terminology) when writing and reviewing benchmarks.** Preserve historical field names and scoring rules. The audit and scoring changes below remain recommendations.

This review describes a December 2026 research snapshot that included uncommitted benchmark revisions. The [pilot](pilot/README.md) identifies the paired texts and scores used for the Social Interactions analysis.

## Why this matters

Two grids in the [saved Llama 3.1 8B Instruct evaluation](pilot/tables/grids.csv) scored **4/8** on completion choice. I checked every text, key and item weight against the current Social Interactions release before rescoring.

| Grid | What the model chose | What to examine |
| --- | --- | --- |
| [HH09, volume dial](../../moonshotGPT/data/social_interactions_pilot/helping_and_hindering/helping_and_hindering_v0_1_draft.md) | All four choices right when intent and effect agreed, all four wrong when they conflicted, in both clause orders. | The choices tracked stated intent. Does that pattern recur on new topics with different words for intent? |
| [RR07, cider order](../../moonshotGPT/data/social_interactions_pilot/requests_and_responses/requests_and_responses_v0_1_draft.md) | Chose “Leo got Maya's drink order wrong” in all eight contexts, including every correct delivery. | Check target preference with a neutral context, an equivalent target wording and a simpler delivery comparison. |

Both fail the strict grid check. The same average hides two distinct patterns. Each grid is one example of a possible failure. Neither identifies a general model strategy. **Retain the cell decisions and report the pattern next to the score.**

## Agreed terminology

Classify content as **domain → family → capability**. Record a short rule in words for each capability. Treat design, scene and wording as separate descriptions of its evidence. An author should be able to reuse the same design for different capabilities and the same scene for different questions.

| Historical term | Agreed term | How to use it |
| --- | --- | --- |
| Category | **Domain** | Name the broad area of knowledge, such as Social Interactions. Some legacy `category` values name a subdomain, such as Fit within Physical Relations. |
| Family | **Family** | Group related phenomena, such as Helping and Hindering. |
| Skill | **Capability** | State what the model should do given specific evidence, such as judging whether an observed change advances a stated goal. |
| Subscenario | **Content facet**, **experimental condition** or **test design** | Use a facet for a subtype of knowledge, a condition for one combination of factor levels and a test design for the comparison across conditions. |
| Scenario group | **Scene** | Identify the particular people, objects and event, such as Nora, Ben and the blinds. “Household” is a setting. |
| Contrast design | **Experimental design** | Specify what changes, what stays fixed and which response should follow. For example, hold the effect fixed and reverse the goal. |
| Pair | **Item** | Identify the complete evaluation unit. In the paired benchmarks, one item includes C1, C2, T1, T2 and the answer key. |
| Control | **Matched control** | Link the item to its parent and name the alternative explanation it tests. For example, `HH01i` reorders the clauses of `HH01a` to test sensitivity to clause order. |

### Additional distinctions for authors

| Term | Decision rule | Example or mapping |
| --- | --- | --- |
| Regularity | What relationship licenses the judgment, and under which assumptions? | For a directional goal, a change in the desired direction counts as progress. Keep a reusable rule separate from a matched episode such as `hh_goal_progress_lighting`. |
| Operation and query | What must the model do, and which property does it answer about? | Compare directions and judge progress, or recover the missing direction of an effect. Operations such as updating and comparing can recur across domains. |
| Factor and level | Which variable is deliberately manipulated, and at which level? | Cue alignment is a factor. Conflicting is a level. Conflicting cue with reversed clause order is one experimental condition in a grid. |
| Variant | Which other item is this derived from? | A reworded item is a variant. Reserve “minimal pair” for the two texts being contrasted, where the intended minimality holds. |
| Linked group | Which observations must stay together in a split or resample? | Include variants, controls, all cells of a matched grid, matched direction links and reused contexts. Store this separately from scoring weights. |

**Keep `subscenario_id` as a historical scoring field.** Translate each value according to its meaning. In [Perception](../../moonshotGPT/data/agent_properties_pilot/perception/perception_v0_1_draft.md), `illumination_and_darkness` describes a condition affecting vision, `reverse_visual_access_diagnosis` specifies a direction of inference, and `proximity_vs_line_of_sight` describes a competing cue. A single global rename would hide those differences. The existing `contrast_design_id` often captures only the context manipulation and the way the targets differ. Retain both as explicit fields.

The original reason for this layer is worth keeping. In [Size v0.9](../../moonshotGPT/data/physical_relations_pilot/size/README.md#volume-family-and-sub-scenario-hierarchy-in-v09), the skill of inferring volume from dimensions assigned one third each to prisms, cylinders and similar shapes. These are useful **content facets**. Their equal shares express a choice about coverage. If ten more cylinder scenes were written, that share should still be one third. Use a facet only where it clarifies the claim or the intended coverage. Record the intended weight separately.

**A useful test for a new capability** is to find a scene where two proposed judgments come apart. Maya asks Leo to open a window to cool a room. He opens it, letting in hotter air that warms the room. He fulfilled the request and hindered the goal. Those are distinct predictions. Moving that episode to a classroom changes the setting. Reordering its clauses while preserving the timing tests invariance. This test for distinct claims builds on the Social Interactions design brief and earlier research note.

**Keep the operation visible across domains.** A ball moves up, a child gains coins, or a meeting is delayed. Each change might preserve, reach or cross a reference point. Label the shared operation “update and compare” and vary the starting gap, then the size of the change. Match evidence format and prerequisites before interpreting a difference across domains.

The vocabulary draws on several precedents. [EWoK](https://aclanthology.org/2025.tacl-1.57/) uses domains, concepts and paired contexts and targets. [BLiMP, section 3](https://aclanthology.org/2020.tacl-1.25.pdf) distinguishes phenomena from experimental paradigms. [CheckList](https://aclanthology.org/2020.acl-main.442/) crosses capabilities with test types. [Evidence-centered design](https://www.ets.org/research/policy_research_reports/publications/report/2003/hsgs.html) connects claims to tasks and observable evidence. None requires this particular hierarchy.

## How the strategy evolved

The project combined **controlled contrasts, matched controls, hierarchical weighting and iterative review**. The clearest chronology comes from the [Size release notes](../../moonshotGPT/data/physical_relations_pilot/size/README.md). Other lines of work developed complementary checks.

| Stage | Change and reason to keep it |
| --- | --- |
| Spatial designs | A case could generate many wordings, entity orders and evidence formats. The [spatial composite](../../moonshotGPT/data/spatial_relations/README.md) balanced formats and cases, kept structurally parallel axes together during resampling, and flagged singleton strata. |
| Quantity and time | Models can succeed by copying the initial state, following an event word or comparing raw digits. [Quantitative controls](../../moonshotGPT/data/quantitative_properties/README.md) isolate prerequisite comparisons. [Temporal designs](../../moonshotGPT/data/temporal_relations_pilot/README.md) explicitly anchor cycles and compute the expected outcome from facts. |
| Fit and Size | [Fit](../../moonshotGPT/data/physical_relations_pilot/fit/README.md) grouped principles, scenes and variants. Size v0.2 split eight broad scenario groups into skills and 35 everyday scenes. v0.4 linked matched wordings. v0.5 gave contrast designs equal weight inside a scene. v0.9 added sub-scenarios so a subtype with many examples could not dominate a skill. |
| Support, interactions and dynamics | [Support and coupling](../../moonshotGPT/data/physical_relations_pilot/README.md) crossed competing cues with mention order. [Physical Interactions](../../moonshotGPT/data/physical_interactions_pilot/README.md) formalized complete grids, matched parent failures, blind agent review and second opinions. [Dynamics](../../moonshotGPT/data/physical_dynamics_pilot/README.md) also changed the question on the same scene. |
| Materials | [Material Properties](../../moonshotGPT/data/material_properties_pilot/README.md) and [Material Dynamics](../../moonshotGPT/data/material_dynamics_pilot/README.md) documented scope exclusions, substance inventories and coverage. These help diagnose whether a purported property is always tied to one object or setting. |
| Agents and social life | The [Agent](../../moonshotGPT/data/agent_properties_pilot/AUTHORING_GUIDE.md) and [Social Relations](../../moonshotGPT/data/social_relations_pilot/AUTHORING_GUIDE.md) guides start by separating neighboring claims. Review two examples and the planned topics before expanding. Define the goal, conditions, background, strongest alternative and expected invariant. Compile the drafts, test links and keys, inspect balance and language, then try to solve the items with shortcuts. |
| Cross-suite evaluation | The [mention-order layer](evidence.md#source-releases-and-default-evaluation-inputs) adds 762 items to seven source releases while preserving total scene weights. The aggregate currently gives each of 12 domains equal weight. The [target-converse pilot](../../moonshotGPT/diagnostics/target_converse_pilot/README.md) is a separate wording diagnostic. |

Many current reporters use **category → family → skill → sub-scenario → scene → contrast design → item**, splitting each parent's weight equally across children. This answers a scoring question. Adding a wording inside a design preserves the scene's total weight. Adding a new skill redistributes weight among sibling skills. Even if no old text changes, the reported score can move.

### How I would combine the audit procedures

| When | Practice to keep | Evidence to record |
| --- | --- | --- |
| Before writing a family | Define the closest competing capability and one case where its prediction differs. Review two examples per design, then plan coverage. | Short claim, explicit conditions, background assumptions, strongest alternative, expected invariant and topic list. |
| After compilation | Check keys, parent links, weights and complete grids. Inspect repeated verbs, settings, polarity and mention order within each comparison. | Machine checks and a coverage table. Use wording similarity to find outliers for reading. A high similarity score cannot establish minimality. |
| Before seeing model failures | Follow the [Physical Interactions review](../../moonshotGPT/data/physical_interactions_pilot/README.md#reviewing-v03). Hide the key and notes, shuffle choices and have another reviewer inspect flags. | A means strong support, B an ordinary expectation, C a plausible competing reading and D a broken item or key. Keep the first decision, a second opinion for C, D or key disagreement, the final disposition and the exact reviewed text. The original blind reviewers here were agents. |
| During diagnostic evaluation | Cross whether a tempting cue agrees with the key and whether the wording or order is reversed. Four cells with two judgments each give an eight-decision check on each scoring axis. | Report all cells, ties, strict passes and failures on matched variants of correctly solved parents. Keep a queue of heuristic successes separate from the queue for ambiguous items. |
| After edits | Follow the [Dynamics review history](../../moonshotGPT/data/physical_dynamics_pilot/review_history.csv). Invalidate stale grades, preserve earlier decisions and recheck related controls. | Publish how many items were revised, held out or excluded. A separate sample of new scenes tests whether a fix transfers beyond the examples that prompted it. |

### What would be lost by standardizing only on the latest format?

1. **A clue can be perfect for the wrong reason.** I reproduced the [above/below check](../../moonshotGPT/data/spatial_relations/above_below_situation_probe/counterexamples/README.md). At a cutoff of four, looking only at the sole mover's final level, or the answer subject's when there is no sole mover, scored 100% on the original applied set and 50% on the same-band challenge. Moving the cutoff to three recovered 80.83% on the challenge. Comparing both levels stayed perfect. Always try a nearby variation of a shortcut and reserve fresh examples for confirmation.
2. **Measure the prerequisite.** [Additive updates](../../moonshotGPT/data/quantitative_properties/state_updates/README.md) have 120 items but just 18 distinct context texts. The matched control states the final totals with the same targets. Report both right, control only, update only and neither. Apply this to social scenes by separately checking whether readers can identify the stated effect before judging whether it served a goal.
3. **Keep the boundary outcome.** A delay can leave an event earlier, put it exactly on time or make it later. The temporal pilot keeps three-way boundaries separate. A pending reply, an undecided speaker and a neutral effect deserve similar treatment. An intentionally underdetermined task can have a valid key. An accidentally ambiguous binary item needs review.
4. **Change the question on the same evidence.** In the [pebble example](../../moonshotGPT/data/physical_dynamics_pilot/README.md), arrival time and impact speed select opposite pebbles. For the [drink-order item](template.md#worked-example-from-requests-and-responses), keep the question fixed and change only the requested temperature.
5. **Keep the original audit denominators.** In the Dynamics comparison, the nearest-verb rule on FD20 went from eight wrong decisions to eight ties. Both would register zero strict passes. Record correct, wrong, tied and unavailable choices, coverage, inverse performance and matched failures. Test fixed rules, learned word associations, logistic regression and shallow trees on grouped folds. Compare generic versus domain cues on the same folds. A cue may express part of the intended knowledge. Inspect the text before declaring a shortcut.
6. **Preserve uncertainty about generalization.** The shortened spatial report has 16,380 rows but only 30 units under its shared-axis clustering. Closer/farther alone has 9,324 rows and only one structure per fixed family. Report scene uncertainty as unavailable for those strata. For transfer claims, hold out whole structures or topics.

## Changes I would make first

### 1. Publish the content score alongside the full score

The planning brief proposed nine substantive skills plus four cue diagnostics. The [compiled release](../../moonshotGPT/data/social_interactions_pilot/generated/manifest.json) has **ten plus four**. It separates comparing positions from telling disagreement apart from non-conflict. That distinction is defensible because compatible or undecided positions require a different judgment. It also reduces the cue block's share of Agreement and Disagreement from the planned half to one third.

Across Social Interactions those four cue blocks account for **118 of 481 items and 29.17% of score weight**. The [reporter](../../moonshotGPT/data/social_interactions_pilot/report.py) already computes `substantive_skills_only` by rebalancing the remaining skills within families. In the saved Llama run, context sensitivity is 70.60% overall and 72.29% on this subset. Completion choice is 59.59% overall and 61.39% on the subset. Only 23.03% of weighted items get both completion choices right. Keep these measures distinct.

For a new release, name the capability that each challenge targets. Predeclare which balanced contrasts count toward the main claim. Report matched challenge performance separately. A distinction such as separating thickness from surface area can itself be a substantive claim. Review it on the merits before moving a block based on its name.

**Do not drop all controls.** On Social Properties v0.2, the first-mention rule gets 125/126 eligible choices right after that filter. The [balanced subset](../../moonshotGPT/data/social_properties_pilot/README.md) restores 126/252, and the full release gives 164/328. Report eligible counts. In Physical Dynamics the source rule was already near 50% overall, yet 120 of 260 eligible scenes were individually unbalanced. The default evaluation fixes all 120.

### 2. Separate scoring, matching and resampling

- Preserve historical keys and weights. In a separate mapping, record the versioned domain and item ID, claim, design, condition, scene, control purpose, linked items, split group and inclusion in each score. A bare `pair_id` repeats across domains in 76 cases.
- Across all 7,951 default rows in the nine authored pilots, `scene_cluster_id` equals `scenario_group_id`. In Social Interactions, all 80 cross-direction links and all nine grids span scene IDs. Joining the explicit links, grid cells, scenes and identical contexts gives **215 candidate groups for 304 scoring scenes**. Use the groups for split checks and paired resampling. The count alone cannot establish statistical independence.
- Distinguish a matched episode from a shared rule. [Agent Properties](../../moonshotGPT/data/agent_properties_pilot/report.py) compares directions grouped by `regularity_id`. There are 113 such IDs with both directions but 100 distinct explicit forward/reverse links. For example, KB12c and KB09f concern different people and different evidence. Label comparisons by what they actually match. For an exact comparison, verify the episode, then compute within-link differences using common weights.
- Compare models on the same groups, with the same resampling draws. Preserve fixed family weights and cluster dependence. If a group crosses scoring strata, give its rows the same resampling multiplier before recomputing the weighted result. Test generalization to new templates separately.

### 3. Make review and versioning visible

All 279 entries in the four agent and social manifests have the five design fields. All 3,897 evaluation items in those domains also carry `needs_new_review`. The status records a pending check for those texts. Earlier editorial decisions and blind review materials are valuable, but a shortened or rephrased item can admit a new interpretation.

Keep `inference_strength`, `judgment_basis`, reviewer grade, reviewer type and release decision separate. The [physical review code](../../moonshotGPT/data/physical_dynamics_pilot/review_labels.py) maps A to `entailed`. A reviewer can strongly endorse an everyday prediction without judging it logically necessary. Preserve the [physical review history and flags](../../moonshotGPT/data/physical_relations_pilot/generated/review_queue.md), blind and shuffle choices, permit “unclear” and check each of the four judgments independently. Predeclare a retention rule and publish agreement and unresolved counts. [EWoK's human norming study](https://aclanthology.org/2025.tacl-1.57.pdf) is a useful precedent.

Pin the exact evaluated texts, keys, weights, code and scoring protocol to every audit. The [neutral-context snapshot](evidence.md#neutral-context-snapshot) is internally consistent but misses Social Interactions. Compared with the working files recorded in the appendix, 117 Agent Properties IDs have changed texts or keys and Social Properties adds 55 IDs. Keep that snapshot as historical evidence. Generate future baselines against the chosen evaluation inputs, including any order expansion.

## Scope and reproduction

I used the [custom checkout](../../moonshotGPT/README.md) at base commit `5df5f7d` with local changes, design briefs, earlier release notes and saved audits. The [appendix](evidence.md) separates source and default inputs. I used existing scores for the two models. No new checkpoint inference or human validation was performed.

The Agent Properties source changed during the review. For the seven domains with order controls I used the [frozen December 27 export](evidence.md#pilot-input-hashes) that matched the initial inputs. The neutral-context comparison uses the newer working source files. The appendix identifies both by hash.

**One version mismatch illustrates why parent links matter.** With Agent Properties source hash `3f25fc1f487f…`, the [order controls](evidence.md#pilot-input-hashes) failed the reversal check for `EA04d` and `EA04k`. In the frozen `EA04d`, the correct person was mentioned first in both contexts and second in its control. After the edit the correct person appeared second in both versions. The loader caught this. Bind each control to the reviewed version of its parent and recheck both together when either changes.

The [evidence appendix](evidence.md) preserves the cross-domain results. Recomputing it with `python3 -B checks.py /path/to/moonshotGPT` requires the research checkout with the December 27 mention-order and neutral-context data, aggregation code and `runs/research/mention_order_v1_appraisal_v2` export. The saved-model section also requires the December 25 score files. These local research inputs are outside this commit. The [pilot reproduction instructions](pilot/README.md#reproduction) cover the checks available from this repository alone.

The original review reproduced the above/below rule results. Before the source edits, 287 targeted tests passed. A spatial check skipped in this checkout passed separately using the matching manifests and saved scores.
