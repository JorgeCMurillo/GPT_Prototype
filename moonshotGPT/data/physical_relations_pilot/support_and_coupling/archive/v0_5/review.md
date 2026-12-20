# Physical relations — support and coupling (253 minimal pairs)

Tests 1-step fundamental **gravity support, mechanical attachment, stability/balance, and containment/transport** plus crossed-cue property dissociation without multi-hop chains, digits, or ambiguous bare `loose`.

Implements **4 principles (`family`)**, **13 skills**, **40 sub-scenarios**, and **97 scenes (`scenario_group_id`)**, with 1–9 wording/contrast variants per scenario.
Constraints: contexts <= 20 words (|C1-C2| <= 2), targets <= 12 words (|T1-T2| <= 2), qualitative only (no digits).

Context1 supports Target1; Context2 supports Target2. Human wording review is pending.
See the [annotation guide](../../../ANNOTATIONS.md) for the diagnostic reasoning, support and cue labels.

## Active principles (4)

| Principle (`family`) | What it tests | Sub-scenarios | Scenarios | Pairs |
| --- | --- | ---: | ---: | ---: |
| `gravity_support` | Bottom-up unattached support, load-bearing contact geometry and props, and support dissociated from side contact, air gaps, or distractor weight. | 8 | 21 | 56 |
| `attachment_and_contact` | Direct mechanical fastening vs. mere touching, attachment opposing gravity (inversion, steep tilt, underside, walls, hooks), and fastening dissociated from contact or proximity. | 12 | 31 | 72 |
| `stability_and_balance` | Center-of-mass overhang and plank support, seesaw/lever torque and pedestal balance, mass-vs.-visual stability dissociations, and comparative base-width/COM-height stability. | 11 | 24 | 66 |
| `containment_transport` | Enclosure-mediated lifting and sliding, lid/wall/bottom retention and release, container-vs.-content motion asymmetry, and containment dissociated from occlusion, depth, or size. | 9 | 21 | 59 |

## Skill weighting

Equal family weights (1/4 each), then equal skills within each family, then equal sub-scenarios within each skill, then equal everyday scenes within each sub-scenario, then equal contrast designs within each scene, then equal paired variants within each design. Both directional judgments receive equal weight; ties are incorrect.

| Family | Skill | What it tests | Sub-scenarios | Scenes | Pairs | Share of score |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `gravity_support` | `bottom_up_support` | Directional bottom-up lift coupling and tilt asymmetry for unattached stacked objects. | 2 | 6 | 14 | 8.33% |
| `gravity_support` | `support_geometry_and_props` | Load-bearing horizontal tops, leaning props, and bridge end supports vs. smooth sides or air gaps. | 3 | 9 | 23 | 8.33% |
| `gravity_support` | `contact_vs_support_dissociation` | Distinguishing load-bearing underneath support from side contact, clearance gaps, or heavier distractors. | 3 | 6 | 19 | 8.33% |
| `attachment_and_contact` | `direct_attachment_vs_contact` | Distinguishing glued, taped, clipped, stapled, buckled, rigid-bar, and tight-rope fastening from mere contact. | 4 | 13 | 30 | 8.33% |
| `attachment_and_contact` | `attachment_against_gravity` | Fastening holding objects on inverted, steeply tilted, underside, vertical wall, or hooked mounts. | 5 | 13 | 26 | 8.33% |
| `attachment_and_contact` | `contact_vs_attachment_dissociation` | Distinguishing mechanical links from side contact, wide gaps, or closer unlinked distractors. | 3 | 5 | 16 | 8.33% |
| `stability_and_balance` | `center_of_mass_and_overhang` | Uniform overhang thresholds, redundant vs. necessary plank support, and weighted-end overhang. | 3 | 8 | 19 | 6.25% |
| `stability_and_balance` | `balance_and_tipping_geometry` | Centered seesaw weight balance, lever-arm distance torque, and centered vs. edge pedestal loads. | 3 | 6 | 19 | 6.25% |
| `stability_and_balance` | `stability_cue_dissociation` | Dissociating weight from size on a seesaw, overhang from total weight, and mass center from visual length. | 3 | 6 | 20 | 6.25% |
| `stability_and_balance` | `comparative_stability` | Comparing tip resistance by base width (flat vs. upright) and center-of-gravity height. | 2 | 4 | 8 | 6.25% |
| `containment_transport` | `enclosure_and_transport` | Inside-vs.-outside carrying, solid bottoms vs. open tubes, and inverted-enclosure sliding vs. lifting. | 3 | 8 | 21 | 8.33% |
| `containment_transport` | `retention_and_release` | Lidded vs. open inversion, intact vs. open bottoms/doors, and container-vs.-content lifting asymmetry. | 3 | 7 | 20 | 8.33% |
| `containment_transport` | `containment_cue_dissociation` | Dissociating true enclosure from occlusion/side contact, lid closure from depth, and solid bottoms from size. | 3 | 6 | 18 | 8.33% |

## Family: `gravity_support` (21 scenarios, 56 pairs)

### G01a (skill=`bottom_up_support` | sub=`level_lift_coupling` | `books_lift_role_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:5/5 | context_voice=`active` | matched=`G01d`)

**Context1:** Sam sets the red book on the blue book, then lifts the blue book level.

**Context2:** Sam sets the blue book on the red book, then lifts the blue book level.

**Target1:** The red book rises too.

**Target2:** The red book stays down.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); `sets` guarantees unattached; `level` prevents tipping; active baseline paired with `G01d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting the bottom unattached book level carries the top book; lifting the top book leaves the bottom book down.

### G01b (skill=`bottom_up_support` | sub=`level_lift_coupling` | `mug_tray_action_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:15/16, T:6/6 | context_voice=`active` | matched=`G01g`)

**Context1:** Ana sets a mug on a tray on the counter, then raises the tray level.

**Context2:** Ana sets a mug on a tray on the counter, then raises the mug straight up.

**Target1:** Both the mug and tray rise.

**Target2:** The tray stays on the counter.

Review: 15w / 16w; 6w / 6w. Fixed everyday kitchen scene, action-target swap; penalizes lexical-recency shortcut on `tray`; active baseline paired with `G01g`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Raising the supporting tray carries both objects; raising only the unattached mug leaves the tray on the counter.

### G01c (skill=`bottom_up_support` | sub=`level_lift_coupling` | `books_lift_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:8/8 | target_polarity=`primary` | matched=`G01h`)

**Context1:** The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.

**Context2:** The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.

**Target1:** The blue book rested on the red book.

**Target2:** The red book rested on the blue book.

Review: 20w / 20w; 8w / 8w. Reverse diagnostic; exact word-bag swap in both contexts and targets; paired with `G01h`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting one unattached stacked book level leaves the other down, the lifted book rested on top.

### G01d (skill=`bottom_up_support` | sub=`level_lift_coupling` | `books_lift_role_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:5/5 | context_voice=`passive` | matched=`G01a`)

**Context1:** The red book is set on the blue book by Sam, then the blue book is lifted level.

**Context2:** The blue book is set on the red book by Sam, then the blue book is lifted level.

**Target1:** The red book rises too.

**Target2:** The red book stays down.

Review: 18w / 18w; 5w / 5w. Matched passive-voice twin of `G01a`, holding targets and exact `red` ↔ `blue` word-bag swap fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting the bottom unattached book level carries the top book; lifting the top book leaves the bottom book down.

### G01e (skill=`bottom_up_support` | sub=`level_lift_coupling` | `books_lift_reverse` | design=`outcome_negation__variable_swap__exact` | ContextDiff=`negation` | TargetDiff=`variable swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:17/18, T:8/8)

**Context1:** Two books sit stacked, unattached. When Eli lifts the blue book level, the red book rises too.

**Context2:** Two books sit stacked, unattached. When Eli lifts the blue book level, the red book does not rise.

**Target1:** The red book rested on the blue book.

**Target2:** The blue book rested on the red book.

Review: 17w / 18w; 8w / 8w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`) and affirmative variable-swap targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting one unattached stacked book level leaves the other down, the lifted book rested on top.

### G01f (skill=`bottom_up_support` | sub=`level_lift_coupling` | `toolbox_crate_carry_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/16, T:7/7 | tense=`present` | matched=`G01i`)

**Context1:** Ben sets a toolbox flat on a crate, then carries the crate level down the hall.

**Context2:** Ben sets a toolbox flat on a crate, then carries the toolbox off down the hall.

**Target1:** Both the toolbox and crate travel along.

**Target2:** The crate remains behind where it sat.

Review: 16w / 16w; 7w / 7w. Everyday carrying action (`carries` + `travel along` / `remains behind`) diversifying verbs away from `lifts`/`stays`; present-tense baseline paired with `G01i`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying the supporting crate level brings the unattached toolbox along; carrying only the toolbox leaves the crate behind.

### G01g (skill=`bottom_up_support` | sub=`level_lift_coupling` | `mug_tray_action_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:18/19, T:6/6 | context_voice=`passive` | matched=`G01b`)

**Context1:** A mug is set on a tray on the counter by Ana, then the tray is raised level.

**Context2:** A mug is set on a tray on the counter by Ana, then the mug is raised straight up.

**Target1:** Both the mug and tray rise.

**Target2:** The tray stays on the counter.

Review: 18w / 19w; 6w / 6w. Matched passive-voice twin of `G01b`, holding targets fixed on a distinct kitchen scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Raising the supporting tray carries both objects; raising only the unattached mug leaves the tray on the counter.

### G01h (skill=`bottom_up_support` | sub=`level_lift_coupling` | `books_lift_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:8/8 | target_polarity=`converse` | matched=`G01c`)

**Context1:** The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.

**Context2:** The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.

**Target1:** The red book sat beneath the blue book.

**Target2:** The blue book sat beneath the red book.

Review: 20w / 20w; 8w / 8w. Matched `target_polarity` twin of `G01c`, querying the bottom/supporting book on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting one unattached stacked book level leaves the other down, the lifted book rested on top.

### G01i (skill=`bottom_up_support` | sub=`level_lift_coupling` | `toolbox_crate_carry_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/16, T:7/7 | tense=`past` | matched=`G01f`)

**Context1:** Ben set a toolbox flat on a crate, then carried the crate level down the hall.

**Context2:** Ben set a toolbox flat on a crate, then carried the toolbox off down the hall.

**Target1:** Both the toolbox and crate traveled along.

**Target2:** The crate remained behind where it sat.

Review: 16w / 16w; 7w / 7w. Matched past-tense narrative twin of `G01f`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying the supporting crate level brings the unattached toolbox along; carrying only the toolbox leaves the crate behind.

### G02a (skill=`bottom_up_support` | sub=`tilt_asymmetry` | `trays_tilt_role_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:5/6 | target_form=`affirmative` | matched=`G02d`)

**Context1:** Lee stacks two smooth, flat trays without rims, brass on steel, then tilts the steel tray steeply.

**Context2:** Lee stacks two smooth, flat trays without rims, steel on brass, then tilts the steel tray steeply.

**Target1:** The brass tray slides off.

**Target2:** The brass tray stays in place.

Review: 17w / 17w; 5w / 6w. Exact word-bag swap (`brass` ↔ `steel`); flat trays without rims cannot nest; affirmative-target baseline paired with `G02d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The smooth trays have no rims to catch each other. Tilting the lower tray sends the upper tray sliding off. Tilting the upper tray leaves the lower one in place.

### G02b (skill=`bottom_up_support` | sub=`tilt_asymmetry` | `trays_tilt_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8 | target_polarity=`primary` | matched=`G02e`)

**Context1:** Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.

**Context2:** Two smooth, flat trays without rims are stacked. Lee tilts the steel tray steeply. The brass tray slides off.

**Target1:** The steel tray rested on the brass tray.

**Target2:** The brass tray rested on the steel tray.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic on tilting; exact word-bag swap in both contexts and targets; paired with `G02e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When steeply tilting one smooth stacked tray makes the other slide off, the sliding tray rested on top.

### G02c (skill=`bottom_up_support` | sub=`tilt_asymmetry` | `trays_tilt_reverse` | design=`outcome_negation__variable_swap__exact` | ContextDiff=`negation` | TargetDiff=`variable swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:19/20, T:8/8)

**Context1:** Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.

**Context2:** Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray does not slide.

**Target1:** The steel tray rested on the brass tray.

**Target2:** The brass tray rested on the steel tray.

Review: 19w / 20w; 8w / 8w. Reverse diagnostic with explicit context negation (`slides off` ↔ `does not slide`) and exact 2-entity word-bag targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When steeply tilting one smooth stacked tray makes the other slide off, the sliding tray rested on top.

### G02d (skill=`bottom_up_support` | sub=`tilt_asymmetry` | `trays_tilt_role_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:5/7 | target_form=`negated` | matched=`G02a`)

**Context1:** Lee stacks two smooth, flat trays without rims, brass on steel, then tilts the steel tray steeply.

**Context2:** Lee stacks two smooth, flat trays without rims, steel on brass, then tilts the steel tray steeply.

**Target1:** The brass tray slides off.

**Target2:** The brass tray does not slide off.

Review: 17w / 17w; 5w / 7w. Matched `target_negation` twin of `G02a` (`does not slide off` vs. `stays in place`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The smooth trays have no rims to catch each other. Tilting the lower tray sends the upper tray sliding off. Tilting the upper tray leaves the lower one in place.

### G02e (skill=`bottom_up_support` | sub=`tilt_asymmetry` | `trays_tilt_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8 | target_polarity=`converse` | matched=`G02b`)

**Context1:** Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.

**Context2:** Two smooth, flat trays without rims are stacked. Lee tilts the steel tray steeply. The brass tray slides off.

**Target1:** The brass tray sat under the steel tray.

**Target2:** The steel tray sat under the brass tray.

Review: 19w / 19w; 8w / 8w. Matched `target_polarity` twin of `G02b`, querying the bottom/supporting tray on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When steeply tilting one smooth stacked tray makes the other slide off, the sliding tray rested on top.

### G03a (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | design=`contact_type_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`contact_type_swap` | dir=`forward` | words=C:17/19, T:5/6 | synonym_predicate=`base` | target_synonym=`base` | matched=`G03c, G03g`)

**Context1:** High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.

**Context2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.

**Target1:** The block stays in place.

**Target2:** The block falls to the ground.

Review: 17w / 19w; 5w / 6w. Baillargeon top-vs-side support boundary; `High off the ground` rules out base support and `flat-topped` guarantees a valid top resting surface; exact 2×2 counterpart to `attachment_against_gravity` (`A08a`); paired with `G03c` and `G03g`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat horizontal post top supports a released block; pressing against a smooth vertical side does not.

### G03b (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | design=`contact_type_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`contact_type_swap` | dir=`forward` | words=C:15/16, T:4/4 | target_form=`affirmative` | matched=`G03e`)

**Context1:** Ben places a brick flat on a stool, then takes his hand off the brick.

**Context2:** Ben holds a brick in midair above a stool, then takes his hand off the brick.

**Target1:** The brick stays put.

**Target2:** The brick drops down.

Review: 15w / 16w; 4w / 4w. Direct contact underneath vs. empty air gap; explicit agent and released object; affirmative-target baseline paired with `G03e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Direct underneath contact on a stool supports a released brick; an air gap above the stool lets it drop.

### G03c (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | design=`contact_type_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`contact_type_swap` | dir=`forward` | words=C:19/19, T:5/6 | synonym_predicate=`synonym` | matched=`G03a`)

**Context1:** High off the ground, Eva sets a wooden block on top of a flat-topped post, then releases the block.

**Context2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.

**Target1:** The block stays in place.

**Target2:** The block falls to the ground.

Review: 19w / 19w; 5w / 6w. Matched `synonym_predicate` twin of `G03a` isolating high-frequency `on top of` vs. `atop`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat horizontal post top supports a released block; pressing against a smooth vertical side does not.

### G03d (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:15/16, T:4/4)

**Context1:** Ben holds a brick right above a stool, touching its top, then releases the brick.

**Context2:** Ben holds a brick right above a stool, not touching its top, then releases the brick.

**Target1:** The brick stays put.

**Target2:** The brick drops down.

Review: 15w / 16w; 4w / 4w. Explicit 1-word context negation (`touching` ↔ `not touching`) testing bag-of-words shortcuts with affirmative targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Direct underneath contact on a stool supports a released brick; an air gap above the stool lets it drop.

### G03e (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | design=`contact_type_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`contact_type_swap` | dir=`forward` | words=C:15/16, T:5/4 | target_form=`negated` | matched=`G03b`)

**Context1:** Ben places a brick flat on a stool, then takes his hand off the brick.

**Context2:** Ben holds a brick in midair above a stool, then takes his hand off the brick.

**Target1:** The brick does not drop.

**Target2:** The brick drops down.

Review: 15w / 16w; 5w / 4w. Matched `target_negation` twin of `G03b` (`does not drop` vs. `stays put`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Direct underneath contact on a stool supports a released brick; an air gap above the stool lets it drop.

### G03f (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `shelf_wall_mug_jar_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9 | target_clause_order=`original` | matched=`G03f_rev`)

**Context1:** Eva sets the mug atop a high shelf, holds the jar high against a smooth wall, and releases both.

**Context2:** Eva sets the jar atop a high shelf, holds the mug high against a smooth wall, and releases both.

**Target1:** The mug stays up while the jar drops down.

**Target2:** The jar stays up while the mug drops down.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`mug` ↔ `jar`) in both contexts and 2-entity targets; closes the context word-bag gap in `top_vs_non_supporting_contact`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The object resting atop the shelf stays up upon release while the object pressed against the smooth wall drops.

### G03g (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | design=`contact_type_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`contact_type_swap` | dir=`forward` | words=C:17/19, T:6/6 | target_synonym=`synonym` | matched=`G03a`)

**Context1:** High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.

**Context2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.

**Target1:** The block holds steady on top.

**Target2:** The block tumbles to the ground.

Review: 17w / 19w; 6w / 6w. Matched `target_synonym` twin of `G03a` (`holds steady` / `tumbles` vs. `stays in place` / `falls`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — A flat horizontal post top supports a released block; pressing against a smooth vertical side does not.

### G04a (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `leaning_broomstick_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:4/4 | target_synonym=`base` | clause_order=`primary_first` | matched=`G04h, G04e`)

**Context1:** A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.

**Context2:** A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.

**Target1:** The broomstick falls over.

**Target2:** The broomstick stays leaning.

Review: 19w / 19w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); `only against` + `sits apart` prevents leaning on both chairs; paired with `G04e` and `G04h`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole chair a broomstick leans against makes it fall; removing an untouched chair apart leaves it leaning.

### G04b (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `leaning_ladder_reverse` | design=`role_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:7/7)

**Context1:** Walnut and birch crates sit apart; a ladder leans on one. Pulling the walnut crate away makes the ladder fall.

**Context2:** Walnut and birch crates sit apart; a ladder leans on one. Pulling the birch crate away makes the ladder fall.

**Target1:** The ladder leaned against the walnut crate.

**Target2:** The ladder leaned against the birch crate.

Review: 20w / 20w; 7w / 7w. Reverse diagnostic; `sit apart` + `Pulling ... away` rules out bumping the ladder over; single-entity swap (`walnut` ↔ `birch`) in contexts and targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When pulling one of two separated crates away makes a leaning ladder fall, the ladder leaned against that crate.

### G04c (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `trunk_lid_prop_stick` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:17/17, T:5/5 | target_form=`affirmative` | synonym_predicate=`base` | matched=`G04g, G04d`)

**Context1:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.

**Context2:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.

**Target1:** The trunk lid drops shut.

**Target2:** The trunk lid stays open.

Review: 17w / 17w; 5w / 5w. Distractor-first baseline clause order (`brush` before `stick`); `alone` rules out spring hinges or backup props; paired with `G04d` and `G04g`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole stick propping a lid open lets the lid drop shut; removing a bystander brush leaves it open.

### G04d (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `trunk_lid_prop_stick` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:17/17, T:5/5 | synonym_predicate=`synonym` | matched=`G04c`)

**Context1:** A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the stick.

**Context2:** A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the brush.

**Target1:** The trunk lid drops shut.

**Target2:** The trunk lid stays open.

Review: 17w / 17w; 5w / 5w. Matched `synonym_predicate` twin of `G04c` isolating `holds ... open` vs. `props ... open`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole stick propping a lid open lets the lid drop shut; removing a bystander brush leaves it open.

### G04e (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `leaning_broomstick_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:4/4 | clause_order=`distractor_first` | matched=`G04a`)

**Context1:** The pine chair sits apart; a broomstick leans only against the oak chair. Lee pulls the oak chair away.

**Context2:** The oak chair sits apart; a broomstick leans only against the pine chair. Lee pulls the oak chair away.

**Target1:** The broomstick falls over.

**Target2:** The broomstick stays leaning.

Review: 19w / 19w; 4w / 4w. Matched `clause_order` twin of `G04a`, placing the non-supporting chair clause first with identical word bag and targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole chair a broomstick leans against makes it fall; removing an untouched chair apart leaves it leaning.

### G04f (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `hatch_brace_slide_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | tense=`present` | matched=`G04i`)

**Context1:** The maple brace lies nearby; the cedar brace alone props the heavy hatch open. Nia slides the cedar brace out.

**Context2:** The cedar brace lies nearby; the maple brace alone props the heavy hatch open. Nia slides the cedar brace out.

**Target1:** The heavy hatch slams shut.

**Target2:** The heavy hatch remains open.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (`cedar` ↔ `maple`); distractor-first clause order with fresh verbs (`lies`, `slides ... out`, `slams shut`, `remains open`); present-tense baseline paired with `G04i`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Sliding out the sole brace propping a heavy hatch drops it shut; sliding away the nearby unused brace leaves it open.

### G04g (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `trunk_lid_prop_stick` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:17/17, T:5/7 | target_form=`negated` | matched=`G04c`)

**Context1:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.

**Context2:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.

**Target1:** The trunk lid drops shut.

**Target2:** The trunk lid does not drop shut.

Review: 17w / 17w; 5w / 7w. Matched `target_negation` twin of `G04c` (`does not drop shut` vs. `stays open`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole stick propping a lid open lets the lid drop shut; removing a bystander brush leaves it open.

### G04h (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `leaning_broomstick_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:4/4 | target_synonym=`synonym` | matched=`G04a`)

**Context1:** A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.

**Context2:** A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.

**Target1:** The broomstick topples over.

**Target2:** The broomstick remains leaning.

Review: 19w / 19w; 4w / 4w. Matched `target_synonym` twin of `G04a` (`topples over` / `remains leaning` vs. `falls over` / `stays leaning`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Removing the sole chair a broomstick leans against makes it fall; removing an untouched chair apart leaves it leaning.

### G04i (skill=`support_geometry_and_props` | sub=`leaning_and_propped_support` | `hatch_brace_slide_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | tense=`past` | matched=`G04f`)

**Context1:** The maple brace lay nearby; the cedar brace alone propped the heavy hatch open. Nia slid the cedar brace out.

**Context2:** The cedar brace lay nearby; the maple brace alone propped the heavy hatch open. Nia slid the cedar brace out.

**Target1:** The heavy hatch slammed shut.

**Target2:** The heavy hatch remained open.

Review: 20w / 20w; 5w / 5w. Matched past-tense narrative twin of `G04f`, preserving exact `cedar` ↔ `maple` word-bag swap.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Sliding out the sole brace propping a heavy hatch drops it shut; sliding away the nearby unused brace leaves it open.

### G05a (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_end_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:5/5 | context_voice=`active` | target_polarity=`primary` | matched=`G05d, G05e`)

**Context1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.

**Context2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.

**Target1:** The plank's left end drops.

**Target2:** The plank's right end drops.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`tan` ↔ `gray`); `uniform` ensures center of mass falls past the remaining end block; `removes` avoids horizontal-drag ambiguity; paired with `G05c`, `G05d`, and `G05e`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the block under one end of a bridged uniform plank drops that end while the other end stays supported.

### G05b (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_reverse` | design=`role_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:8/8)

**Context1:** A uniform plank spans the tan and gray blocks. Removing the tan block drops the left end.

**Context2:** A uniform plank spans the tan and gray blocks. Removing the gray block drops the left end.

**Target1:** The left end rested on the tan block.

**Target2:** The left end rested on the gray block.

Review: 17w / 17w; 8w / 8w. Reverse diagnostic on bridged end supports; single-entity swap (`tan` ↔ `gray`) in contexts and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — When removing a block drops the plank's left end, that block supported the left end.

### G05c (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_end_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:10/10 | target_clause_order=`original` | matched=`G05c_rev` | source=`G05a`)

**Context1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.

**Context2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.

**Target1:** The left end drops while the right end stays supported.

**Target2:** The right end drops while the left end stays supported.

Review: 18w / 18w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G05a` (`left` ↔ `right`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the block under one end of a bridged uniform plank drops that end while the other end stays supported.

### G05d (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_end_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | context_voice=`passive` | matched=`G05a`)

**Context1:** A uniform plank rests across two blocks: left on tan, right on gray. The tan block is removed by Mia.

**Context2:** A uniform plank rests across two blocks: left on gray, right on tan. The tan block is removed by Mia.

**Target1:** The plank's left end drops.

**Target2:** The plank's right end drops.

Review: 20w / 20w; 5w / 5w. Matched passive-voice twin of `G05a`, holding targets and exact `tan` ↔ `gray` word-bag swap fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the block under one end of a bridged uniform plank drops that end while the other end stays supported.

### G05e (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_end_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:6/6 | target_polarity=`converse` | matched=`G05a`)

**Context1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.

**Context2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.

**Target1:** The plank's right end stays supported.

**Target2:** The plank's left end stays supported.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `G05a`, querying which end stays supported on identical contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the block under one end of a bridged uniform plank drops that end while the other end stays supported.

### G06a (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `brick_support_vs_side_touch` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | target_form=`affirmative` | synonym_predicate=`base` | matched=`G06d, G06f`)

**Context1:** A brick rests flat on the box, touching the side of the step. Sam removes the box.

**Context2:** A brick rests flat on the step, touching the side of the box. Sam removes the box.

**Target1:** The brick drops down.

**Target2:** The brick stays put.

Review: 17w / 17w; 4w / 4w. The box and step swap roles. Only the support underneath holds the brick up. Paired with `G06d` and `G06f`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The brick drops when the box supports it. When the step supports the brick, the box only touches its side.

### G06b (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:5/5 | target_polarity=`primary` | clause_order=`primary_first` | matched=`G06h, G06c`)

**Context1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.

**Context2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.

**Target1:** The oak block was removed.

**Target2:** The slate block was removed.

Review: 20w / 20w; 5w / 5w. Reverse diagnostic; exact word-bag swap (`oak` ↔ `slate`) in contexts with single-entity swap targets; paired with `G06c`, `G06e`, and `G06h`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When removing one block drops an unattached kettle, the removed block was the one underneath rather than the side-touching block.

### G06c (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:5/5 | clause_order=`distractor_first` | matched=`G06b`)

**Context1:** Touching the slate block's smooth side, a kettle sits unattached on the oak block. Removing one block drops the kettle.

**Context2:** Touching the oak block's smooth side, a kettle sits unattached on the slate block. Removing one block drops the kettle.

**Target1:** The oak block was removed.

**Target2:** The slate block was removed.

Review: 20w / 20w; 5w / 5w. Matched `clause_order` twin of `G06b`, placing side contact first with identical word bag and targets.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When removing one block drops an unattached kettle, the removed block was the one underneath rather than the side-touching block.

### G06d (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `brick_support_vs_side_touch` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/5 | target_form=`negated` | matched=`G06a`)

**Context1:** A brick rests flat on the box, touching the side of the step. Sam removes the box.

**Context2:** A brick rests flat on the step, touching the side of the box. Sam removes the box.

**Target1:** The brick drops down.

**Target2:** The brick does not drop.

Review: 17w / 17w; 4w / 5w. Matched `target_negation` twin of `G06a` (`does not drop` vs. `stays put`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The brick drops when the box supports it. When the step supports the brick, the box only touches its side.

### G06e (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:10/10 | target_clause_order=`original` | matched=`G06e_rev` | source=`G06b`)

**Context1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.

**Context2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.

**Target1:** The oak block was removed while the slate block stayed.

**Target2:** The slate block was removed while the oak block stayed.

Review: 20w / 20w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G06b` (`oak` ↔ `slate`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When removing one block drops an unattached kettle, the removed block was the one underneath rather than the side-touching block.

### G06f (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `brick_support_vs_side_touch` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:4/4 | synonym_predicate=`synonym` | matched=`G06a`)

**Context1:** A brick rests flat on the box, touching the side of the step. Sam pulls the box clear.

**Context2:** A brick rests flat on the step, touching the side of the box. Sam pulls the box clear.

**Target1:** The brick drops down.

**Target2:** The brick stays put.

Review: 18w / 18w; 4w / 4w. Matched `context_synonym` twin of `G06a`. Sam pulls the box clear in both cases. Only its role changes.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The brick drops when the box supports it. When the step supports the brick, the box only touches its side.

### G06g (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `pot_stool_crate_negation` | design=`outcome_negation__variable_swap` | ContextDiff=`negation` | TargetDiff=`variable swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:18/20, T:6/6)

**Context1:** A pot rests on the stool or crate, touching the other's side. Removing the stool drops the pot.

**Context2:** A pot rests on the stool or crate, touching the other's side. Removing the stool does not drop the pot.

**Target1:** The pot rested on the stool.

**Target2:** The pot rested on the crate.

Review: 18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`drops` ↔ `does not drop`) on a distinct competing-contact kitchen scene.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — Whether removing the stool drops the pot determines whether the pot rested on the stool or on the crate.

### G06h (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:6/6 | target_polarity=`converse` | matched=`G06b`)

**Context1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.

**Context2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.

**Target1:** The slate block was left behind.

**Target2:** The oak block was left behind.

Review: 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `G06b`, querying which block remained in place on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When removing one block drops an unattached kettle, the removed block was the one underneath rather than the side-touching block.

### G07a (skill=`contact_vs_support_dissociation` | sub=`underneath_gap_vs_support` | `board_clearing_short_box` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:15/16, T:4/4 | context_voice=`active` | synonym_predicate=`base` | matched=`G07c, G07d`)

**Context1:** A uniform board spans two stools, clearing a short box below. Dan removes one stool.

**Context2:** A uniform board spans two stools, clearing a short box below. Dan removes the short box.

**Target1:** The board drops down.

**Target2:** The board stays level.

Review: 15w / 16w; 4w / 4w. Crosses `"below"` against actual load-bearing contact (`clearing` establishes an air gap above the short box); active baseline paired with `G07c` and `G07d`.

**Diagnostics** · `physical_relation` · `entailed` · `irrelevant_dimension` — A short box underneath with clearance does not bear load; removing a supporting stool drops the board, while removing the short box does not.

### G07b (skill=`contact_vs_support_dissociation` | sub=`underneath_gap_vs_support` | `shelf_clearing_crate_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | target_synonym=`base` | matched=`G07e`)

**Context1:** Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.

**Context2:** Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.

**Target1:** The shelf drops down.

**Target2:** The shelf stays level.

Review: 20w / 20w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); distractor-first baseline clause order crossing `"below"` against load-bearing support in a workshop scene; paired with `G07e`.

**Diagnostics** · `physical_relation` · `entailed` · `irrelevant_dimension` — Removing the load-bearing crate drops the bridged shelf; removing the shorter crate clearing underneath leaves the shelf level.

### G07c (skill=`contact_vs_support_dissociation` | sub=`underneath_gap_vs_support` | `board_clearing_short_box` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:17/18, T:4/4 | context_voice=`passive` | matched=`G07a`)

**Context1:** A uniform board spans two stools, clearing a short box below. One stool is removed by Dan.

**Context2:** A uniform board spans two stools, clearing a short box below. The short box is removed by Dan.

**Target1:** The board drops down.

**Target2:** The board stays level.

Review: 17w / 18w; 4w / 4w. Matched passive-voice twin of `G07a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `irrelevant_dimension` — A short box underneath with clearance does not bear load; removing a supporting stool drops the board, while removing the short box does not.

### G07d (skill=`contact_vs_support_dissociation` | sub=`underneath_gap_vs_support` | `board_clearing_short_box` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:17/18, T:4/4 | synonym_predicate=`synonym` | matched=`G07a`)

**Context1:** A uniform board spans two stools, with a gap above a short box. Dan removes one stool.

**Context2:** A uniform board spans two stools, with a gap above a short box. Dan removes the short box.

**Target1:** The board drops down.

**Target2:** The board stays level.

Review: 17w / 18w; 4w / 4w. Matched `synonym_predicate` twin of `G07a` isolating explicit `with a gap above` vs. `clearing ... below`.

**Diagnostics** · `physical_relation` · `entailed` · `irrelevant_dimension` — A short box underneath with clearance does not bear load; removing a supporting stool drops the board, while removing the short box does not.

### G07e (skill=`contact_vs_support_dissociation` | sub=`underneath_gap_vs_support` | `shelf_clearing_crate_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | target_synonym=`synonym` | matched=`G07b`)

**Context1:** Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.

**Context2:** Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.

**Target1:** The shelf tips downward.

**Target2:** The shelf remains level.

Review: 20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G07b` (`tips downward` / `remains level` vs. `drops down` / `stays level`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `irrelevant_dimension` — Removing the load-bearing crate drops the bridged shelf; removing the shorter crate clearing underneath leaves the shelf level.

### G08a (skill=`contact_vs_support_dissociation` | sub=`support_vs_weight_alignment` | `vase_heavy_light_support` | design=`role_swap__concept_swap__aligned` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | target_synonym=`base` | clause_order=`primary_first` | cue_alignment=`aligned` | matched=`G08c, G08d, G08b`)

**Context1:** Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.

**Context2:** Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.

**Target1:** The vase drops down.

**Target2:** The vase stays put.

Review: 20w / 20w; 4w / 4w. Aligned half of matched competing-cue pair (the heavier box is the actual supporter; weight-neutral `olive`/`gold` colors keep both aligned and conflicting geometries valid); paired with `G08b` and `G08c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Load-bearing underneath support determines whether removing a box drops the vase, independent of which box is heavier.

### G08b (skill=`contact_vs_support_dissociation` | sub=`support_vs_weight_alignment` | `vase_heavy_light_support` | design=`role_swap__concept_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | clause_order=`primary_first` | cue_alignment=`conflicting` | matched=`G08e, G08a`)

**Context1:** Eva sets a vase on the light olive box, touching the heavy gold box's side. She removes the olive box.

**Context2:** Eva sets a vase on the light gold box, touching the heavy olive box's side. She removes the olive box.

**Target1:** The vase drops down.

**Target2:** The vase stays put.

Review: 20w / 20w; 4w / 4w. Conflicting twin of `G08a`: flips only `heavy` ↔ `light` across the identical word bag and targets.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — Underneath support determines dropping even when the side-touching distractor box is heavier.

### G08c (skill=`contact_vs_support_dissociation` | sub=`support_vs_weight_alignment` | `vase_heavy_light_support` | design=`role_swap__concept_swap__aligned` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | target_synonym=`synonym` | matched=`G08a`)

**Context1:** Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.

**Context2:** Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.

**Target1:** The vase tumbles down.

**Target2:** The vase remains steady.

Review: 20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G08a` (`tumbles down` / `remains steady` vs. `drops down` / `stays put`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Load-bearing underneath support determines whether removing a box drops the vase, independent of which box is heavier.

### G08d (skill=`contact_vs_support_dissociation` | sub=`support_vs_weight_alignment` | `vase_heavy_light_support` | design=`role_swap__concept_swap__aligned` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | clause_order=`distractor_first` | cue_alignment=`aligned` | matched=`G08a, G08e`)

**Context1:** Eva sets a vase, touching the light gold box's side, on the heavy olive box. She removes the olive box.

**Context2:** Eva sets a vase, touching the light olive box's side, on the heavy gold box. She removes the olive box.

**Target1:** The vase drops down.

**Target2:** The vase stays put.

Review: 20w / 20w; 4w / 4w. The side contact comes first. The heavy box supports the vase as in `G08a`. Eva removes the olive box in both contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Load-bearing underneath support determines whether removing a box drops the vase, independent of which box is heavier.

### G08e (skill=`contact_vs_support_dissociation` | sub=`support_vs_weight_alignment` | `vase_heavy_light_support` | design=`role_swap__concept_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4 | clause_order=`distractor_first` | cue_alignment=`conflicting` | matched=`G08b, G08d`)

**Context1:** Eva sets a vase, touching the heavy gold box's side, on the light olive box. She removes the olive box.

**Context2:** Eva sets a vase, touching the heavy olive box's side, on the light gold box. She removes the olive box.

**Target1:** The vase drops down.

**Target2:** The vase stays put.

Review: 20w / 20w; 4w / 4w. The side contact comes first. The light box supports the vase as in `G08b`. Only heavy and light trade places relative to `G08d`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — Underneath support determines dropping even when the heavier side-touching distractor box is mentioned first.

### G03f_rev (skill=`support_geometry_and_props` | sub=`top_vs_non_supporting_contact` | `shelf_wall_mug_jar_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:9/9 | target_clause_order=`reversed` | matched=`G03f` | source=`G03f`)

**Context1:** Eva sets the mug atop a high shelf, holds the jar high against a smooth wall, and releases both.

**Context2:** Eva sets the jar atop a high shelf, holds the mug high against a smooth wall, and releases both.

**Target1:** The jar drops down while the mug stays up.

**Target2:** The mug drops down while the jar stays up.

Review: Same outcomes as G03f, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The object resting atop the shelf stays up upon release while the object pressed against the smooth wall drops.

### G05c_rev (skill=`support_geometry_and_props` | sub=`bridge_end_support` | `plank_bridge_end_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:10/10 | target_clause_order=`reversed` | matched=`G05c` | source=`G05c`)

**Context1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.

**Context2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.

**Target1:** The right end stays supported while the left end drops.

**Target2:** The left end stays supported while the right end drops.

Review: Same outcomes as G05c, with the second clause first in both targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the block under one end of a bridged uniform plank drops that end while the other end stays supported.

### G06e_rev (skill=`contact_vs_support_dissociation` | sub=`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:10/10 | target_clause_order=`reversed` | matched=`G06e` | source=`G06e`)

**Context1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.

**Context2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.

**Target1:** The slate block stayed while the oak block was removed.

**Target2:** The oak block stayed while the slate block was removed.

Review: Same outcomes as G06e, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When removing one block drops an unattached kettle, the removed block was the one underneath rather than the side-touching block.

## Family: `attachment_and_contact` (31 scenarios, 72 pairs)

### A01a (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `tiles_glued_vs_touching` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:20/19, T:5/5 | synonym_predicate=`base` | target_synonym=`base` | matched=`A01d, A01h`)

**Context1:** On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.

**Context2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.

**Target1:** The blue tile rises too.

**Target2:** The blue tile stays down.

Review: 20w / 19w; 5w / 5w. `edge to edge` prevents vertical stacking; vertical lift prevents horizontal pushing; paired with `A01d` and `A01h`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A firm bond lifts the blue tile with the red one. With only edge contact, the blue tile stays on the table.

### A01b (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `poster_chart_taped_vs_touching` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | context_voice=`active` | matched=`A01g`)

**Context1:** A poster and a chart lie flat, taped together along one edge. Sam drags the poster away.

**Context2:** A poster and a chart lie flat, merely touching along one edge. Sam drags the poster away.

**Target1:** The chart slides along.

**Target2:** The chart stays behind.

Review: 17w / 17w; 4w / 4w. Tape joins the poster to the chart in the first context. See `A01g` for the passive version.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tape along an edge couples the chart to the dragged poster; mere side touching does not.

### A01c (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `adjacent_boxes_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:15/16, T:6/5)

**Context1:** When Sam picks up one of two adjacent boxes, the other box rises with it.

**Context2:** When Sam picks up one of two adjacent boxes, the other box stays on the floor.

**Target1:** The two boxes are joined together.

**Target2:** The two boxes are separate.

Review: 15w / 16w; 6w / 5w. Reverse diagnostic; `When`-clause syntax; `adjacent` + `on the floor` rules out stacking.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When picking up one of two adjacent boxes lifts the other too, the two boxes are joined together.

### A01d (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `tiles_glued_vs_touching` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:20/19, T:5/5 | synonym_predicate=`synonym` | matched=`A01a`)

**Context1:** On a table, the red and blue craft tiles are firmly bonded edge to edge. Mia lifts the red tile.

**Context2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.

**Target1:** The blue tile rises too.

**Target2:** The blue tile stays down.

Review: 20w / 19w; 5w / 5w. Matched `synonym_predicate` twin of `A01a` isolating `bonded` vs. `glued`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A firm bond lifts the blue tile with the red one. With only edge contact, the blue tile stays on the table.

### A01e (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `adjacent_boxes_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:15/15, T:6/5)

**Context1:** When Sam picks up one of two adjacent boxes, the other box rises with it.

**Context2:** When Sam picks up one of two adjacent boxes, the other box does not rise.

**Target1:** The two boxes are joined together.

**Target2:** The two boxes are separate.

Review: 15w / 15w; 6w / 5w. Reverse diagnostic with explicit context negation (`rises with it` ↔ `does not rise`) and affirmative targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When picking up one of two adjacent boxes lifts the other too, the two boxes are joined together.

### A01f (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `mat_cards_taped_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10 | target_clause_order=`original` | matched=`A01f_rev`)

**Context1:** The oak card is taped to a mat's edge; the pine card touches its other edge. Mia lifts the mat.

**Context2:** The pine card is taped to a mat's edge; the oak card touches its other edge. Mia lifts the mat.

**Target1:** The oak card rises while the pine card stays down.

**Target2:** The pine card rises while the oak card stays down.

Review: 20w / 20w; 10w / 10w. Exact word-bag swap (`oak` ↔ `pine`) in both contexts and 2-entity targets; closes the context word-bag gap in `surface_bond_vs_touch`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting the mat raises only the card taped to its edge while the merely touching card stays down.

### A01g (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `poster_chart_taped_vs_touching` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:19/19, T:4/4 | context_voice=`passive` | matched=`A01b`)

**Context1:** A poster and a chart lie flat, taped together along one edge. The poster is dragged away by Sam.

**Context2:** A poster and a chart lie flat, merely touching along one edge. The poster is dragged away by Sam.

**Target1:** The chart slides along.

**Target2:** The chart stays behind.

Review: 19w / 19w; 4w / 4w. Passive version of `A01b` with the same targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tape along an edge couples the chart to the dragged poster; mere side touching does not.

### A01h (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `tiles_glued_vs_touching` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:20/19, T:6/7 | target_synonym=`synonym` | matched=`A01a`)

**Context1:** On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.

**Context2:** On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.

**Target1:** The blue tile lifts off too.

**Target2:** The blue tile stays on the table.

Review: 20w / 19w; 6w / 7w. Matched `target_synonym` twin of `A01a` (`lifts off too` / `stays on the table` vs. `rises too` / `stays down`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A firm bond lifts the blue tile with the red one. With only edge contact, the blue tile stays on the table.

### A02a (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `note_clipped_vs_unclipped` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:12/12, T:4/4 | context_voice=`active` | matched=`A02c`)

**Context1:** The note is clipped to the folder. Dan picks up the folder.

**Context2:** The note sits unclipped beside the folder. Dan picks up the folder.

**Target1:** The note rises too.

**Target2:** The note stays down.

Review: 12w / 12w; 4w / 4w. Ultra-short 1-on-1 contrast; `beside` rules out resting on top of the folder; active baseline paired with `A02c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Clipping a note to a folder makes it rise with the folder; lying unclipped beside it leaves the note down.

### A02b (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `receipt_stapled_vs_separate` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:12/12, T:4/4 | target_form=`affirmative` | matched=`A02d`)

**Context1:** The receipt is stapled to the envelope. Ana carries the envelope away.

**Context2:** The receipt lies unstapled beside the envelope. Ana carries the envelope away.

**Target1:** The receipt comes along.

**Target2:** The receipt stays behind.

Review: 12w / 12w; 4w / 4w. Everyday paper fastening (`stapled` vs. `unstapled`) + carrying action; affirmative-target baseline paired with `A02d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A stapled receipt moves with the carried envelope; a separate receipt beside it stays behind.

### A02c (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `note_clipped_vs_unclipped` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | context_voice=`passive` | matched=`A02a`)

**Context1:** The note is clipped to the folder. The folder is picked up by Dan.

**Context2:** The note sits unclipped beside the folder. The folder is picked up by Dan.

**Target1:** The note rises too.

**Target2:** The note stays down.

Review: 14w / 14w; 4w / 4w. Matched passive-voice twin of `A02a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Clipping a note to a folder makes it rise with the folder; lying unclipped beside it leaves the note down.

### A02d (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `receipt_stapled_vs_separate` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:12/12, T:4/6 | target_form=`negated` | matched=`A02b`)

**Context1:** The receipt is stapled to the envelope. Ana carries the envelope away.

**Context2:** The receipt lies unstapled beside the envelope. Ana carries the envelope away.

**Target1:** The receipt comes along.

**Target2:** The receipt does not come along.

Review: 12w / 12w; 4w / 6w. Matched `target_negation` twin of `A02b` (`does not come along` vs. `stays behind`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A stapled receipt moves with the carried envelope; a separate receipt beside it stays behind.

### A02e (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `binder_tickets_clipped_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10 | target_clause_order=`original` | matched=`A02e_rev`)

**Context1:** The yellow ticket lies unclipped beside the binder; the green ticket is clipped to the binder. Dan lifts the binder.

**Context2:** The green ticket lies unclipped beside the binder; the yellow ticket is clipped to the binder. Dan lifts the binder.

**Target1:** The green ticket rises while the yellow ticket stays down.

**Target2:** The yellow ticket rises while the green ticket stays down.

Review: 20w / 20w; 10w / 10w. Exact word-bag swap (`green` ↔ `yellow`) in both contexts and 2-entity targets; distractor-first baseline order closing the word-bag gap in `clip_staple_vs_separate`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the clipped ticket rises with the binder while the unclipped ticket stays down.

### A02f (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:12/12 | target_clause_order=`original` | tense=`present` | matched=`A02g, A02f_rev`)

**Context1:** The tan tag lies beside the suitcase; the navy tag is buckled to its handle. Cora wheels the suitcase away.

**Context2:** The navy tag lies beside the suitcase; the tan tag is buckled to its handle. Cora wheels the suitcase away.

**Target1:** The navy tag travels along while the tan tag is left behind.

**Target2:** The tan tag travels along while the navy tag is left behind.

Review: 20w / 20w; 12w / 12w. Exact word-bag swap (`tan` ↔ `navy`) in both contexts and 2-entity targets; fresh everyday fastener (`buckled`), action (`wheels`), and outcomes (`travels along` / `is left behind`); present-tense baseline paired with `A02g`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the tag buckled to the suitcase handle travels along when wheeled away.

### A02g (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:12/12 | target_clause_order=`original` | tense=`past` | matched=`A02f, A02g_rev`)

**Context1:** The tan tag lay beside the suitcase; the navy tag was buckled to its handle. Cora wheeled the suitcase away.

**Context2:** The navy tag lay beside the suitcase; the tan tag was buckled to its handle. Cora wheeled the suitcase away.

**Target1:** The navy tag traveled along while the tan tag was left behind.

**Target2:** The tan tag traveled along while the navy tag was left behind.

Review: 20w / 20w; 12w / 12w. Matched past-tense narrative twin of `A02f`, preserving exact word-bag swaps in contexts and 2-entity targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the tag buckled to the suitcase handle travels along when wheeled away.

### A03a (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `bike_trailer_tow_bar` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/13, T:4/4 | target_synonym=`base` | matched=`A03d`)

**Context1:** A tow bar hitches the trailer behind the bike. Eva rides the bike forward.

**Context2:** The trailer stands unhitched right behind the bike. Eva rides the bike forward.

**Target1:** The trailer rolls forward.

**Target2:** The trailer stays still.

Review: 14w / 13w; 4w / 4w. Rigid zero-slack connector (`tow bar`); wheeled trailer avoids floor-friction ambiguity; paired with `A03d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A hitched tow bar pulls the trailer forward with the bike; an unhitched trailer stays still.

### A03b (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `train_coupler_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_polarity=`primary` | matched=`A03f`)

**Context1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.

**Context2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.

**Target1:** The boxcar rolls along.

**Target2:** The caboose rolls along.

Review: 16w / 16w; 4w / 4w. Exact word-bag entity swap in contexts (`boxcar` ↔ `caboose`); distractor-first baseline clause order; paired with `A03c` and `A03f`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the railcar joined to the engine by the coupler rolls forward.

### A03c (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `train_coupler_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | source=`A03b`)

**Context1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.

**Context2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.

**Target1:** The boxcar rolls along.

**Target2:** The boxcar stays still.

Review: 16w / 16w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A03b`, holding `boxcar` fixed and flipping its physical outcome.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the railcar joined to the engine by the coupler rolls forward.

### A03d (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `bike_trailer_tow_bar` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/13, T:4/4 | target_synonym=`synonym` | matched=`A03a`)

**Context1:** A tow bar hitches the trailer behind the bike. Eva rides the bike forward.

**Context2:** The trailer stands unhitched right behind the bike. Eva rides the bike forward.

**Target1:** The trailer follows along.

**Target2:** The trailer remains stationary.

Review: 14w / 13w; 4w / 4w. Matched `target_synonym` twin of `A03a` (`follows along` / `remains stationary` vs. `rolls forward` / `stays still`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A hitched tow bar pulls the trailer forward with the bike; an unhitched trailer stays still.

### A03e (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `wagon_hitch_negation` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/18, T:4/4)

**Context1:** A wagon stands behind a tractor with its tow bar latched on. Ben drives the tractor forward.

**Context2:** A wagon stands behind a tractor with its tow bar not latched on. Ben drives the tractor forward.

**Target1:** The wagon rolls forward.

**Target2:** The wagon stays behind.

Review: 17w / 18w; 4w / 4w. Explicit 1-word context negation (`latched on` ↔ `not latched on`) on a distinct farm-tractor scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A latched tow bar pulls the wagon with the tractor; an unlatched tow bar leaves the wagon behind.

### A03f (skill=`direct_attachment_vs_contact` | sub=`rigid_connector_vs_separate` | `train_coupler_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_polarity=`converse` | matched=`A03b`)

**Context1:** The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.

**Context2:** The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.

**Target1:** The caboose stays still.

**Target2:** The boxcar stays still.

Review: 16w / 16w; 4w / 4w. Matched `target_polarity` twin of `A03b`, querying which car stays behind on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the railcar joined to the engine by the coupler rolls forward.

### A04a (skill=`direct_attachment_vs_contact` | sub=`flexible_link_vs_untied` | `boats_tight_rope` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | target_form=`affirmative` | synonym_predicate=`base` | matched=`A04e, A04b`)

**Context1:** A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.

**Context2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.

**Target1:** The rowboat moves forward.

**Target2:** The rowboat stays behind.

Review: 14w / 14w; 4w / 4w. High-frequency `tight rope` baseline paired with `A04b` and `A04e`; `stays behind` avoids wake-bobbing ambiguity.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A tight rope linking the boats tows the rowboat forward; an untied boat stays behind.

### A04b (skill=`direct_attachment_vs_contact` | sub=`flexible_link_vs_untied` | `boats_tight_rope` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | synonym_predicate=`synonym` | matched=`A04a`)

**Context1:** A taut rope links the rowboat behind the motorboat. Mia steers the motorboat forward.

**Context2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.

**Target1:** The rowboat moves forward.

**Target2:** The rowboat stays behind.

Review: 14w / 14w; 4w / 4w. Matched `synonym_predicate` twin of `A04a` isolating the single predicate `taut` vs. `tight`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A tight rope linking the boats tows the rowboat forward; an untied boat stays behind.

### A04c (skill=`direct_attachment_vs_contact` | sub=`flexible_link_vs_untied` | `skier_strap_sled_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:5/5 | synonym_predicate=`base` | matched=`A04d`)

**Context1:** The cobalt sled sits apart; a tight strap links the amber sled to Ben's pack. Ben skis forward.

**Context2:** The amber sled sits apart; a tight strap links the cobalt sled to Ben's pack. Ben skis forward.

**Target1:** The amber sled slides along.

**Target2:** The cobalt sled slides along.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and targets; distractor-first baseline clause order in an outdoor winter scene; paired with `A04d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the sled linked to Ben's pack by the tight strap slides along when he skis forward.

### A04d (skill=`direct_attachment_vs_contact` | sub=`flexible_link_vs_untied` | `skier_strap_sled_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:5/5 | synonym_predicate=`synonym` | matched=`A04c`)

**Context1:** The cobalt sled sits apart; a tight strap tethers the amber sled to Ben's pack. Ben skis forward.

**Context2:** The amber sled sits apart; a tight strap tethers the cobalt sled to Ben's pack. Ben skis forward.

**Target1:** The amber sled slides along.

**Target2:** The cobalt sled slides along.

Review: 18w / 18w; 5w / 5w. Matched `context_synonym` twin of `A04c` isolating `tethers` vs. `links`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the sled linked to Ben's pack by the tight strap slides along when he skis forward.

### A04e (skill=`direct_attachment_vs_contact` | sub=`flexible_link_vs_untied` | `boats_tight_rope` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/5 | target_form=`negated` | matched=`A04a`)

**Context1:** A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.

**Context2:** An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.

**Target1:** The rowboat moves forward.

**Target2:** The rowboat does not move.

Review: 14w / 14w; 4w / 5w. Matched `target_negation` twin of `A04a` (`does not move` vs. `stays behind`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A tight rope linking the boats tows the rowboat forward; an untied boat stays behind.

### A05a (skill=`attachment_against_gravity` | sub=`inverted_surface` | `craft_board_glued_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:4/4)

**Context1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.

**Context2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.

**Target1:** The bead falls off.

**Target2:** The button falls off.

Review: 15w / 15w; 4w / 4w. Exact word-bag entity swap in contexts; action-first syntax; paired with `A05f` and `A05g`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When a board is inverted, the glued object stays on while the unglued object falls off.

### A05b (skill=`attachment_against_gravity` | sub=`inverted_surface` | `cutting_board_taped` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | target_form=`affirmative` | matched=`A05e`)

**Context1:** A photo is taped to a cutting board. Ben lifts the board and turns it face down.

**Context2:** A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.

**Target1:** The photo stays on.

**Target2:** The photo falls off.

Review: 17w / 17w; 4w / 4w. Everyday `taped` vs. `untaped` contrast; `lifts the board` guarantees midair inversion so the untaped photo falls off; affirmative-target baseline paired with `A05e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tape holds a photo against gravity when the cutting board is flipped face down; an untaped photo falls off.

### A05c (skill=`attachment_against_gravity` | sub=`inverted_surface` | `craft_board_reverse` | design=`outcome_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:7/7)

**Context1:** When Ana flips the craft board over, the button stays on and the bead drops off.

**Context2:** When Ana flips the craft board over, the bead stays on and the button drops off.

**Target1:** The button is attached to the board.

**Target2:** The bead is attached to the board.

Review: 16w / 16w; 7w / 7w. Reverse diagnostic; exact word-bag swap in both contexts and targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On an inverted board, the object that stays on is the attached one.

### A05d (skill=`attachment_against_gravity` | sub=`inverted_surface` | `cutting_board_taped` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/18, T:4/4)

**Context1:** A photo lies on a cutting board and is taped down. Ben lifts and flips the board.

**Context2:** A photo lies on a cutting board and is not taped down. Ben lifts and flips the board.

**Target1:** The photo stays on.

**Target2:** The photo falls off.

Review: 17w / 18w; 4w / 4w. Explicit 1-word context negation (`is taped down` ↔ `is not taped down`) with affirmative targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tape holds a photo against gravity when the cutting board is flipped face down; an untaped photo falls off.

### A05e (skill=`attachment_against_gravity` | sub=`inverted_surface` | `cutting_board_taped` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:6/4 | target_form=`negated` | matched=`A05b`)

**Context1:** A photo is taped to a cutting board. Ben lifts the board and turns it face down.

**Context2:** A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.

**Target1:** The photo does not fall off.

**Target2:** The photo falls off.

Review: 17w / 17w; 6w / 4w. Matched `target_negation` twin of `A05b` (`does not fall off` vs. `stays on`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tape holds a photo against gravity when the cutting board is flipped face down; an untaped photo falls off.

### A05f (skill=`attachment_against_gravity` | sub=`inverted_surface` | `craft_board_glued_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:4/4 | source=`A05a`)

**Context1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.

**Context2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.

**Target1:** The bead falls off.

**Target2:** The bead stays on.

Review: 15w / 15w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A05a`, holding `bead` fixed and flipping its outcome.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When a board is inverted, the glued object stays on while the unglued object falls off.

### A05g (skill=`attachment_against_gravity` | sub=`inverted_surface` | `craft_board_glued_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:9/9 | target_clause_order=`original` | matched=`A05g_rev` | source=`A05a`)

**Context1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.

**Context2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.

**Target1:** The button stays on while the bead falls off.

**Target2:** The bead stays on while the button falls off.

Review: 15w / 15w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `A05a` (`button` ↔ `bead`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When a board is inverted, the glued object stays on while the unglued object falls off.

### A06a (skill=`attachment_against_gravity` | sub=`steeply_tilted_surface` | `tray_clamped_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:14/14, T:4/4 | target_polarity=`primary` | matched=`A06e`)

**Context1:** Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.

**Context2:** Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.

**Target1:** The cup slides off.

**Target2:** The bowl slides off.

Review: 14w / 14w; 4w / 4w. Exact word-bag swap in both contexts and targets; unattached-first baseline clause order with unambiguous steep tilt; paired with `A06e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a steeply tilted smooth tray, the unclamped item slides off while the clamped item stays put.

### A06b (skill=`attachment_against_gravity` | sub=`steeply_tilted_surface` | `sled_strapped_upright` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:4/4 | target_synonym=`base` | matched=`A06c`)

**Context1:** A cooler is strapped tight to a smooth sled. Mia stands the sled on end.

**Context2:** A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.

**Target1:** The cooler stays put.

**Target2:** The cooler slides off.

Review: 15w / 14w; 4w / 4w. Everyday `strapped tight` vs. `unstrapped` when standing a smooth sled on end; paired with `A06c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A tight strap holds the cooler when the smooth sled is stood on end; an unstrapped cooler slides off.

### A06c (skill=`attachment_against_gravity` | sub=`steeply_tilted_surface` | `sled_strapped_upright` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:5/4 | target_synonym=`synonym` | matched=`A06b`)

**Context1:** A cooler is strapped tight to a smooth sled. Mia stands the sled on end.

**Context2:** A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.

**Target1:** The cooler holds its place.

**Target2:** The cooler tumbles off.

Review: 15w / 14w; 5w / 4w. Matched `target_synonym` twin of `A06b` (`holds its place` / `tumbles off` vs. `stays put` / `slides off`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A tight strap holds the cooler when the smooth sled is stood on end; an unstrapped cooler slides off.

### A06d (skill=`attachment_against_gravity` | sub=`steeply_tilted_surface` | `bowl_tray_clamp_negation` | design=`negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`negation` | dir=`forward` | words=C:17/18, T:5/5)

**Context1:** A steel bowl rests on a smooth tray and is clamped down. Leo tilts the tray steeply.

**Context2:** A steel bowl rests on a smooth tray and is not clamped down. Leo tilts the tray steeply.

**Target1:** The steel bowl stays put.

**Target2:** The steel bowl slides off.

Review: 17w / 18w; 5w / 5w. Explicit 1-word context negation (`is clamped down` ↔ `is not clamped down`) on a distinct kitchen scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A clamped bowl stays on a steeply tilted smooth tray; an unclamped bowl slides off.

### A06e (skill=`attachment_against_gravity` | sub=`steeply_tilted_surface` | `tray_clamped_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:14/14, T:6/6 | target_polarity=`converse` | matched=`A06a`)

**Context1:** Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.

**Context2:** Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.

**Target1:** The bowl stays on the tray.

**Target2:** The cup stays on the tray.

Review: 14w / 14w; 6w / 6w. Matched `target_polarity` twin of `A06a`, querying which item remains on the tray on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a steeply tilted smooth tray, the unclamped item slides off while the clamped item stays put.

### A07a (skill=`attachment_against_gravity` | sub=`underside_mount` | `cabinet_lamp_bolted` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | context_voice=`active` | matched=`A07c`)

**Context1:** Mia bolts a small lamp under a kitchen cabinet, then takes her hand off the lamp.

**Context2:** Mia presses a small lamp under a kitchen cabinet, then takes her hand off the lamp.

**Target1:** The lamp stays up.

**Target2:** The lamp drops down.

Review: 16w / 16w; 4w / 4w. Explicit active agent and released object (`the lamp`); 1-word contrast (`bolts` vs. `presses`); active baseline paired with `A07c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Bolting holds a lamp under a cabinet after release; merely pressing it against the underside lets it drop.

### A07b (skill=`attachment_against_gravity` | sub=`underside_mount` | `rack_tins_underside_reverse` | design=`outcome_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8)

**Context1:** Dan releases two spice tins under a high rack. The brass tin stays up; the copper tin drops down.

**Context2:** Dan releases two spice tins under a high rack. The copper tin stays up; the brass tin drops down.

**Target1:** The brass tin is fastened to the rack.

**Target2:** The copper tin is fastened to the rack.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic on underside mounting; exact word-bag swap (`brass` ↔ `copper`) in both contexts and targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Under a high rack, the tin that stays up upon release is the fastened tin.

### A07c (skill=`attachment_against_gravity` | sub=`underside_mount` | `cabinet_lamp_bolted` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | context_voice=`passive` | matched=`A07a`)

**Context1:** A small lamp is bolted under a kitchen cabinet by Mia, then released from her hand.

**Context2:** A small lamp is pressed under a kitchen cabinet by Mia, then released from her hand.

**Target1:** The lamp stays up.

**Target2:** The lamp drops down.

Review: 16w / 16w; 4w / 4w. Matched passive-voice twin of `A07a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Bolting holds a lamp under a cabinet after release; merely pressing it against the underside lets it drop.

### A08a (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `bathroom_mirror_screwed` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:6/6 | tense=`present` | matched=`A08f`)

**Context1:** Eva screws a mirror high on the bathroom wall and takes her hands off it.

**Context2:** Eva holds a mirror high against the bathroom wall and takes her hands off it.

**Target1:** The mirror stays on the wall.

**Target2:** The mirror falls to the floor.

Review: 15w / 15w; 6w / 6w. Everyday installation scene; `high on/against` rules out floor or counter base support; present-tense baseline paired with `A08f`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Screwing a mirror to a vertical wall keeps it up upon release; merely pressing it flat lets it fall.

### A08b (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `wall_poster_map_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:6/6 | matched=`A08c` | action_order=`attached_first`)

**Context1:** Leo tapes the poster high on the wall and presses the map beside it, then releases both.

**Context2:** Leo tapes the map high on the wall and presses the poster beside it, then releases both.

**Target1:** The map drops to the floor.

**Target2:** The poster drops to the floor.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap in both contexts and targets; `high on the wall` rules out base support; `attached_first` baseline paired with `A08c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a vertical wall, the taped item stays up while the pressed-only item drops upon release.

### A08c (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `wall_poster_map_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:6/6 | matched=`A08b` | action_order=`unattached_first`)

**Context1:** Leo presses the map high on the wall and tapes the poster beside it, then releases both.

**Context2:** Leo presses the poster high on the wall and tapes the map beside it, then releases both.

**Target1:** The map drops to the floor.

**Target2:** The poster drops to the floor.

Review: 17w / 17w; 6w / 6w. Matched `action_order` (`unattached_first`) twin of `A08b` with identical word bag and targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a vertical wall, the taped item stays up while the pressed-only item drops upon release.

### A08d (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `corkboard_flyer_pinned` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:5/6 | context_voice=`active` | matched=`A08e`)

**Context1:** Nia pins a flyer high on the corkboard, then takes her hand off the flyer.

**Context2:** Nia presses a flyer high against the corkboard, then takes her hand off the flyer.

**Target1:** The flyer remains in place.

**Target2:** The flyer tumbles to the floor.

Review: 15w / 15w; 5w / 6w. Everyday office fastener (`pins` vs. `presses`) with fresh outcome verbs (`remains in place` / `tumbles to the floor`); active baseline paired with `A08e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Pinning holds a flyer on a vertical corkboard; merely holding it flat against the board lets it tumble upon release.

### A08e (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `corkboard_flyer_pinned` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:5/6 | context_voice=`passive` | matched=`A08d`)

**Context1:** A flyer is pinned high on the corkboard by Nia, then released from her hand.

**Context2:** A flyer is pressed high against the corkboard by Nia, then released from her hand.

**Target1:** The flyer remains in place.

**Target2:** The flyer tumbles to the floor.

Review: 15w / 15w; 5w / 6w. Matched passive-voice twin of `A08d`, holding targets fixed on a distinct office scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Pinning holds a flyer on a vertical corkboard; merely holding it flat against the board lets it tumble upon release.

### A08f (skill=`attachment_against_gravity` | sub=`vertical_wall_mount` | `bathroom_mirror_screwed` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:6/6 | tense=`past` | matched=`A08a`)

**Context1:** Eva screwed a mirror high on the bathroom wall and took her hands off it.

**Context2:** Eva held a mirror high against the bathroom wall and took her hands off it.

**Target1:** The mirror stayed on the wall.

**Target2:** The mirror fell to the floor.

Review: 15w / 15w; 6w / 6w. Matched past-tense narrative twin of `A08a`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Screwing a mirror to a vertical wall keeps it up upon release; merely pressing it flat lets it fall.

### A09a (skill=`attachment_against_gravity` | sub=`hanging_suspension` | `wall_hook_coat_bag_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:6/6 | target_polarity=`primary` | matched=`A09c`)

**Context1:** Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.

**Context2:** Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.

**Target1:** The bag falls to the floor.

**Target2:** The coat falls to the floor.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap in both contexts and targets; unattached-first baseline action order; `high wall hook` rules out floor contact; paired with `A09c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The item hung on the high hook stays suspended while the item merely held beside the hook falls upon release.

### A09b (skill=`attachment_against_gravity` | sub=`hanging_suspension` | `high_peg_lantern` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/4 | target_synonym=`base` | matched=`A09d`)

**Context1:** Mia hooks a lantern onto a high peg, then takes her hand off the lantern.

**Context2:** Mia holds a lantern beside a high peg, then takes her hand off the lantern.

**Target1:** The lantern stays hanging.

**Target2:** The lantern drops down.

Review: 15w / 15w; 4w / 4w. Explicit agent and released object (`the lantern`); 1-word contrast (`hooks ... onto` vs. `holds ... beside`); paired with `A09d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Hooking a lantern onto a high peg keeps it hanging; merely holding it beside the peg lets it drop.

### A09c (skill=`attachment_against_gravity` | sub=`hanging_suspension` | `wall_hook_coat_bag_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:6/6 | target_polarity=`converse` | matched=`A09a`)

**Context1:** Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.

**Context2:** Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.

**Target1:** The coat stays on the hook.

**Target2:** The bag stays on the hook.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `A09a`, querying which item stays hanging on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — The item hung on the high hook stays suspended while the item merely held beside the hook falls upon release.

### A09d (skill=`attachment_against_gravity` | sub=`hanging_suspension` | `high_peg_lantern` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/4 | target_synonym=`synonym` | matched=`A09b`)

**Context1:** Mia hooks a lantern onto a high peg, then takes her hand off the lantern.

**Context2:** Mia holds a lantern beside a high peg, then takes her hand off the lantern.

**Target1:** The lantern hangs steady.

**Target2:** The lantern tumbles down.

Review: 15w / 15w; 4w / 4w. Matched `target_synonym` twin of `A09b` (`hangs steady` / `tumbles down` vs. `stays hanging` / `drops down`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Hooking a lantern onto a high peg keeps it hanging; merely holding it beside the peg lets it drop.

### A10a (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | synonym_predicate=`base` | target_polarity=`primary` | clause_order=`primary_first` | matched=`A10d, A10f, A10c`)

**Context1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.

**Context2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.

**Target1:** The red cube rises too.

**Target2:** The blue cube rises too.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); vertical lift rules out horizontal pushing, and side contact rules out resting on top; paired with `A10c`, `A10d`, `A10e`, and `A10f`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A fastening bar couples its cube to the lifted box while the cube merely touching the box's side stays down.

### A10b (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `toolbox_badges_touch_reverse` | design=`outcome_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:20/20, T:8/8)

**Context1:** Both badges touch a toolbox's side. When Sam lifts the toolbox, the gold badge rises and the silver badge stays.

**Context2:** Both badges touch a toolbox's side. When Sam lifts the toolbox, the silver badge rises and the gold badge stays.

**Target1:** The gold badge is fastened to the toolbox.

**Target2:** The silver badge is fastened to the toolbox.

Review: 20w / 20w; 8w / 8w. Reverse diagnostic in a workshop scene (`gold` ↔ `silver`); both badges touch the vertical side, so rising when lifted isolates mechanical fastening.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — When both badges touch a toolbox's side, the badge that rises with the toolbox is the fastened one.

### A10c (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | clause_order=`distractor_first` | matched=`A10a`)

**Context1:** The blue cube touches the box's side; a bar fastens the red cube to the box. Mia lifts the box.

**Context2:** The red cube touches the box's side; a bar fastens the blue cube to the box. Mia lifts the box.

**Target1:** The red cube rises too.

**Target2:** The blue cube rises too.

Review: 20w / 20w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `A10a` with identical word bag and targets.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A fastening bar couples its cube to the lifted box while the cube merely touching the box's side stays down.

### A10d (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | synonym_predicate=`synonym` | matched=`A10a`)

**Context1:** A bar secures the red cube to the box; the blue cube touches the box's side. Mia lifts the box.

**Context2:** A bar secures the blue cube to the box; the red cube touches the box's side. Mia lifts the box.

**Target1:** The red cube rises too.

**Target2:** The blue cube rises too.

Review: 20w / 20w; 5w / 5w. Matched `synonym_predicate` twin of `A10a` isolating `secures` vs. `fastens`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A fastening bar couples its cube to the lifted box while the cube merely touching the box's side stays down.

### A10e (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5)

**Context1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.

**Context2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.

**Target1:** The red cube rises too.

**Target2:** The red cube stays down.

Review: 20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` twin of `A10a`, holding `red cube` fixed and flipping its outcome.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A fastening bar couples its cube to the lifted box while the cube merely touching the box's side stays down.

### A10f (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_fastener` | `bar_fasten_vs_side_touch_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | target_polarity=`converse` | matched=`A10a`)

**Context1:** A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.

**Context2:** A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.

**Target1:** The blue cube stays down.

**Target2:** The red cube stays down.

Review: 20w / 20w; 5w / 5w. Matched `target_polarity` twin of `A10a`, querying which cube stays down on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A fastening bar couples its cube to the lifted box while the cube merely touching the box's side stays down.

### A11a (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_flexible_link` | `kayak_rope_vs_side_touch_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5)

**Context1:** The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.

**Context2:** The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.

**Target1:** The green kayak moves along.

**Target2:** The yellow kayak moves along.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`); distractor-first baseline clause order crossing direct side contact against a flexible rope link; paired with `A11c`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A tight rope across a gap tows the linked kayak while the kayak merely touching the boat's side stays behind.

### A11b (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_flexible_link` | `sled_gap_cord_vs_touch` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/17, T:4/4 | target_form=`affirmative` | matched=`A11d`)

**Context1:** A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.

**Context2:** An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.

**Target1:** The sled moves forward.

**Target2:** The sled stays behind.

Review: 18w / 17w; 4w / 4w. Crosses wide gap + flexible link against zero-gap rear contact; driving forward away from the rear rules out pushing; affirmative-target baseline paired with `A11d`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A tight cord across a wide gap pulls the sled forward, whereas direct unlinked bumper contact does not.

### A11c (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_flexible_link` | `kayak_rope_vs_side_touch_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | target_clause_order=`original` | matched=`A11c_rev`)

**Context1:** The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.

**Context2:** The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.

**Target1:** The green kayak moves along while the yellow kayak stays behind.

**Target2:** The yellow kayak moves along while the green kayak stays behind.

Review: 20w / 20w; 11w / 11w. Matched 2-entity exact-word-bag target swap twin of `A11a` (`green` ↔ `yellow`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A tight rope across a gap tows the linked kayak while the kayak merely touching the boat's side stays behind.

### A11d (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_flexible_link` | `sled_gap_cord_vs_touch` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/17, T:4/5 | target_form=`negated` | matched=`A11b`)

**Context1:** A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.

**Context2:** An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.

**Target1:** The sled moves forward.

**Target2:** The sled does not move.

Review: 18w / 17w; 4w / 5w. Matched `target_negation` twin of `A11b` (`does not move` vs. `stays behind`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A tight cord across a wide gap pulls the sled forward, whereas direct unlinked bumper contact does not.

### A12a (skill=`contact_vs_attachment_dissociation` | sub=`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | design=`role_swap__variable_swap__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | clause_order=`primary_first` | cue_alignment=`aligned` | matched=`A12d, A12b`)

**Context1:** A bar links the near tan wagon to the scooter; the far olive wagon sits aside, unlinked. Dan rides forward.

**Context2:** A bar links the near olive wagon to the scooter; the far tan wagon sits aside, unlinked. Dan rides forward.

**Target1:** The tan wagon rolls along.

**Target2:** The olive wagon rolls along.

Review: 20w / 20w; 5w / 5w. Aligned half of matched competing-cue pair (the nearer wagon is mechanically linked); `sits aside` keeps the unlinked wagon clear of the scooter's path.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Mechanical linkage by a bar determines which wagon rolls with the scooter, independent of near vs. far proximity.

### A12b (skill=`contact_vs_attachment_dissociation` | sub=`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | design=`role_swap__variable_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | clause_order=`primary_first` | cue_alignment=`conflicting` | matched=`A12e, A12a`)

**Context1:** A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.

**Context2:** A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.

**Target1:** The tan wagon rolls along.

**Target2:** The olive wagon rolls along.

Review: 20w / 20w; 5w / 5w. Conflicting twin of `A12a`: flips only `near` ↔ `far` across the identical word bag and targets; paired with `A12c`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The bar link pulls the linked wagon even when it sits farther away than the unlinked distractor wagon.

### A12c (skill=`contact_vs_attachment_dissociation` | sub=`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | design=`role_swap__concept_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | source=`A12b`)

**Context1:** A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.

**Context2:** A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.

**Target1:** The tan wagon rolls along.

**Target2:** The tan wagon stays still.

Review: 20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` conflicting twin of `A12b`, holding `tan wagon` fixed and flipping its outcome (mirrors `S12j`/`S12k`).

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The bar link pulls the far linked wagon while the near unlinked wagon stays put.

### A12d (skill=`contact_vs_attachment_dissociation` | sub=`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | design=`role_swap__variable_swap__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | clause_order=`distractor_first` | cue_alignment=`aligned` | matched=`A12a, A12e`)

**Context1:** The far olive wagon sits aside, unlinked. A bar links the near tan wagon to the scooter. Dan rides forward.

**Context2:** The far tan wagon sits aside, unlinked. A bar links the near olive wagon to the scooter. Dan rides forward.

**Target1:** The tan wagon rolls along.

**Target2:** The olive wagon rolls along.

Review: 20w / 20w; 5w / 5w. The unlinked wagon comes first. The near wagon moves as in `A12a`. Compare `A12e` for the opposite distance cue.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Mechanical linkage by a bar determines which wagon rolls with the scooter, independent of near vs. far proximity.

### A12e (skill=`contact_vs_attachment_dissociation` | sub=`proximity_vs_link_alignment` | `scooter_wagon_near_far_link` | design=`role_swap__variable_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | clause_order=`distractor_first` | cue_alignment=`conflicting` | matched=`A12b, A12d`)

**Context1:** The near olive wagon sits aside, unlinked. A bar links the far tan wagon to the scooter. Dan rides forward.

**Context2:** The near tan wagon sits aside, unlinked. A bar links the far olive wagon to the scooter. Dan rides forward.

**Target1:** The tan wagon rolls along.

**Target2:** The olive wagon rolls along.

Review: 20w / 20w; 5w / 5w. The unlinked wagon comes first. The far wagon moves as in `A12b`. Only near and far trade places relative to `A12d`.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The bar link pulls the far linked wagon even when the near unlinked distractor is mentioned first.

### A01f_rev (skill=`direct_attachment_vs_contact` | sub=`surface_bond_vs_touch` | `mat_cards_taped_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10 | target_clause_order=`reversed` | matched=`A01f` | source=`A01f`)

**Context1:** The oak card is taped to a mat's edge; the pine card touches its other edge. Mia lifts the mat.

**Context2:** The pine card is taped to a mat's edge; the oak card touches its other edge. Mia lifts the mat.

**Target1:** The pine card stays down while the oak card rises.

**Target2:** The oak card stays down while the pine card rises.

Review: Same outcomes as A01f, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting the mat raises only the card taped to its edge while the merely touching card stays down.

### A02e_rev (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `binder_tickets_clipped_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:10/10 | target_clause_order=`reversed` | matched=`A02e` | source=`A02e`)

**Context1:** The yellow ticket lies unclipped beside the binder; the green ticket is clipped to the binder. Dan lifts the binder.

**Context2:** The green ticket lies unclipped beside the binder; the yellow ticket is clipped to the binder. Dan lifts the binder.

**Target1:** The yellow ticket stays down while the green ticket rises.

**Target2:** The green ticket stays down while the yellow ticket rises.

Review: Same outcomes as A02e, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the clipped ticket rises with the binder while the unclipped ticket stays down.

### A02f_rev (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:12/12 | target_clause_order=`reversed` | tense=`present` | matched=`A02g_rev, A02f` | source=`A02f`)

**Context1:** The tan tag lies beside the suitcase; the navy tag is buckled to its handle. Cora wheels the suitcase away.

**Context2:** The navy tag lies beside the suitcase; the tan tag is buckled to its handle. Cora wheels the suitcase away.

**Target1:** The tan tag is left behind while the navy tag travels along.

**Target2:** The navy tag is left behind while the tan tag travels along.

Review: Same outcomes as A02f, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the tag buckled to the suitcase handle travels along when wheeled away.

### A02g_rev (skill=`direct_attachment_vs_contact` | sub=`clip_staple_vs_separate` | `suitcase_tag_buckled_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:12/12 | target_clause_order=`reversed` | tense=`past` | matched=`A02f_rev, A02g` | source=`A02g`)

**Context1:** The tan tag lay beside the suitcase; the navy tag was buckled to its handle. Cora wheeled the suitcase away.

**Context2:** The navy tag lay beside the suitcase; the tan tag was buckled to its handle. Cora wheeled the suitcase away.

**Target1:** The tan tag was left behind while the navy tag traveled along.

**Target2:** The navy tag was left behind while the tan tag traveled along.

Review: Same outcomes as A02g, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the tag buckled to the suitcase handle travels along when wheeled away.

### A05g_rev (skill=`attachment_against_gravity` | sub=`inverted_surface` | `craft_board_glued_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:15/15, T:9/9 | target_clause_order=`reversed` | matched=`A05g` | source=`A05g`)

**Context1:** Ana turns a craft board upside down; the button is glued on, the bead unglued.

**Context2:** Ana turns a craft board upside down; the bead is glued on, the button unglued.

**Target1:** The bead falls off while the button stays on.

**Target2:** The button falls off while the bead stays on.

Review: Same outcomes as A05g, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When a board is inverted, the glued object stays on while the unglued object falls off.

### A11c_rev (skill=`contact_vs_attachment_dissociation` | sub=`side_touch_vs_flexible_link` | `kayak_rope_vs_side_touch_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | target_clause_order=`reversed` | matched=`A11c` | source=`A11c`)

**Context1:** The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.

**Context2:** The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.

**Target1:** The yellow kayak stays behind while the green kayak moves along.

**Target2:** The green kayak stays behind while the yellow kayak moves along.

Review: Same outcomes as A11c, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — A tight rope across a gap tows the linked kayak while the kayak merely touching the boat's side stays behind.

## Family: `stability_and_balance` (24 scenarios, 66 pairs)

### B01a (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `shelf_brick_overhang` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:13/14, T:4/4 | context_voice=`active` | target_form=`affirmative` | tense=`present` | matched=`B01c, B01e, B01f`)

**Context1:** Mia holds a uniform brick mostly on a shelf, then releases the brick.

**Context2:** Mia holds a uniform brick mostly past a shelf edge, then releases the brick.

**Target1:** The brick stays flat.

**Target2:** The brick tips off.

Review: 13w / 14w; 4w / 4w. Clean 1-object overhang contrast; `uniform` and `mostly on / mostly past` isolate center-of-mass placement; paired with `B01c`, `B01e`, and `B01f`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A uniform brick stays flat when most of it rests on the shelf and tips off when most hangs past the edge.

### B01b (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `counter_tray_overhang_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:14/14, T:8/8)

**Context1:** Ben releases a uniform brass tray across a counter edge. The tray stays flat.

**Context2:** Ben releases a uniform brass tray across a counter edge. The tray falls off.

**Target1:** Most of the tray rested on the counter.

**Target2:** Most of the tray hung past the edge.

Review: 14w / 14w; 8w / 8w. Clean 1-object reverse diagnostic in a kitchen scene.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Whether a released uniform tray stays flat or falls off determines whether most of it rested on the counter.

### B01c (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `shelf_brick_overhang` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:13/14, T:4/4 | context_voice=`passive` | matched=`B01a`)

**Context1:** A uniform brick is held mostly on a shelf by Mia, then released.

**Context2:** A uniform brick is held mostly past a shelf edge by Mia, then released.

**Target1:** The brick stays flat.

**Target2:** The brick tips off.

Review: 13w / 14w; 4w / 4w. Matched passive-voice twin of `B01a`, holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A uniform brick stays flat when most of it rests on the shelf and tips off when most hangs past the edge.

### B01d (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `counter_tray_overhang_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:14/16, T:8/8)

**Context1:** Ben releases a uniform brass tray across a counter edge. The tray falls off.

**Context2:** Ben releases a uniform brass tray across a counter edge. The tray does not fall off.

**Target1:** Most of the tray hung past the edge.

**Target2:** Most of the tray rested on the counter.

Review: 14w / 16w; 8w / 8w. Reverse diagnostic with explicit context negation (`falls off` ↔ `does not fall off`).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Whether a released uniform tray stays flat or falls off determines whether most of it rested on the counter.

### B01e (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `shelf_brick_overhang` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:13/14, T:6/4 | target_form=`negated` | matched=`B01a`)

**Context1:** Mia holds a uniform brick mostly on a shelf, then releases the brick.

**Context2:** Mia holds a uniform brick mostly past a shelf edge, then releases the brick.

**Target1:** The brick does not tip off.

**Target2:** The brick tips off.

Review: 13w / 14w; 6w / 4w. Matched `target_negation` twin of `B01a` (`does not tip off` vs. `stays flat`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A uniform brick stays flat when most of it rests on the shelf and tips off when most hangs past the edge.

### B01f (skill=`center_of_mass_and_overhang` | sub=`uniform_overhang` | `shelf_brick_overhang` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:13/14, T:4/4 | tense=`past` | matched=`B01a`)

**Context1:** Mia held a uniform brick mostly on a shelf, then released the brick.

**Context2:** Mia held a uniform brick mostly past a shelf edge, then released the brick.

**Target1:** The brick stayed flat.

**Target2:** The brick tipped off.

Review: 13w / 14w; 4w / 4w. Matched past-tense narrative twin of `B01a`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A uniform brick stays flat when most of it rests on the shelf and tips off when most hangs past the edge.

### B02a (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `plank_redundant_middle_block` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/16, T:4/4 | context_voice=`active` | synonym_predicate=`base` | target_synonym=`base` | matched=`B02c, B02e, B02f`)

**Context1:** A uniform plank rests on two end stools and a wide center block. Eva removes one stool.

**Context2:** A uniform plank spans only two end stools, with empty air below. Eva removes one stool.

**Target1:** The plank stays level.

**Target2:** The plank tips down.

Review: 17w / 16w; 4w / 4w. Deferred from `gravity_support`: `wide center block` keeps center of mass strictly supported when one end stool is removed; paired with `B02c`, `B02e`, and `B02f`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A wide center block keeps a uniform plank balanced when one end stool is removed; without it, removing one stool tips the plank.

### B02b (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `wide_block_tray_center_vs_end` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/17, T:4/4 | target_form=`affirmative` | matched=`B02d`)

**Context1:** Lee holds a uniform tray with its center on a wide block, then releases the tray.

**Context2:** Lee holds a uniform tray with only one end on a wide block, then releases the tray.

**Target1:** The tray stays balanced.

**Target2:** The tray falls off.

Review: 16w / 17w; 4w / 4w. Clean 1-object contrast isolating centered single support vs. single-end support; paired with `B02d`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Supporting a uniform tray's center on a wide block keeps it balanced; supporting only one end makes it fall off.

### B02c (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `plank_redundant_middle_block` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:19/18, T:4/4 | context_voice=`passive` | matched=`B02a`)

**Context1:** A uniform plank rests on two end stools and a wide center block. One stool is removed by Eva.

**Context2:** A uniform plank spans only two end stools, with empty air below. One stool is removed by Eva.

**Target1:** The plank stays level.

**Target2:** The plank tips down.

Review: 19w / 18w; 4w / 4w. Matched passive-voice twin of `B02a`, holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A wide center block keeps a uniform plank balanced when one end stool is removed; without it, removing one stool tips the plank.

### B02d (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `wide_block_tray_center_vs_end` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/17, T:6/4 | target_form=`negated` | matched=`B02b`)

**Context1:** Lee holds a uniform tray with its center on a wide block, then releases the tray.

**Context2:** Lee holds a uniform tray with only one end on a wide block, then releases the tray.

**Target1:** The tray does not fall off.

**Target2:** The tray falls off.

Review: 16w / 17w; 6w / 4w. Matched `target_negation` twin of `B02b` (`does not fall off` vs. `stays balanced`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Supporting a uniform tray's center on a wide block keeps it balanced; supporting only one end makes it fall off.

### B02e (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `plank_redundant_middle_block` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/17, T:4/4 | synonym_predicate=`synonym` | matched=`B02a`)

**Context1:** A uniform plank rests on two end stools and a wide center block. Eva slides one stool out.

**Context2:** A uniform plank spans only two end stools, with empty air below. Eva slides one stool out.

**Target1:** The plank stays level.

**Target2:** The plank tips down.

Review: 18w / 17w; 4w / 4w. Matched `context_synonym` twin of `B02a` isolating `slides ... out` vs. `removes`, holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A wide center block keeps a uniform plank balanced when one end stool is removed; without it, removing one stool tips the plank.

### B02f (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `plank_redundant_middle_block` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/16, T:4/4 | target_synonym=`synonym` | matched=`B02a`)

**Context1:** A uniform plank rests on two end stools and a wide center block. Eva removes one stool.

**Context2:** A uniform plank spans only two end stools, with empty air below. Eva removes one stool.

**Target1:** The plank remains flat.

**Target2:** The plank drops downward.

Review: 17w / 16w; 4w / 4w. Matched `target_synonym` twin of `B02a` (`remains flat` / `drops downward` vs. `stays level` / `tips down`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — A wide center block keeps a uniform plank balanced when one end stool is removed; without it, removing one stool tips the plank.

### B02g (skill=`center_of_mass_and_overhang` | sub=`centered_vs_redundant_support` | `plank_oak_pine_support_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4)

**Context1:** A uniform plank rests across the oak end block and the wide pine center block. Eva removes the oak block.

**Context2:** A uniform plank rests across the pine end block and the wide oak center block. Eva removes the oak block.

**Target1:** The plank stays level.

**Target2:** The plank tips down.

Review: 20w / 20w; 4w / 4w. Exact context word-bag swap (`oak` ↔ `pine`); removing the end block leaves the wide center support intact, while removing the center block drops the plank.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Removing the end block leaves the uniform plank balanced on the wide center block; removing the center block tips it down.

### B03a (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `counter_board_kettle_end` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | synonym_predicate=`base` | target_synonym=`base` | matched=`B03d, B03e`)

**Context1:** A light board lies half off a counter. Ana sets a heavy kettle on the counter end.

**Context2:** A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.

**Target1:** The board stays flat.

**Target2:** The board falls off.

Review: 17w / 17w; 4w / 4w. Midpoint at counter edge makes heavy kettle placement strictly decisive for center of mass; paired with `B03d` and `B03e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Setting a heavy kettle on the supported end keeps a half-off light board flat; setting it on the hanging end tips it off.

### B03b (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `bench_plank_brick_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8)

**Context1:** A light plank rests half off a bench. Adding a heavy brick to one end keeps the plank flat.

**Context2:** A light plank rests half off a bench. Adding a heavy brick to one end tips the plank off.

**Target1:** The brick was set on the bench end.

**Target2:** The brick was set on the overhanging end.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic on weighted-end overhang in a workshop scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Whether adding a heavy brick to a half-off light plank keeps it flat or tips it determines which end holds the brick.

### B03c (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `bench_plank_brick_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:18/20, T:8/8)

**Context1:** A light plank lies half off a bench. Set on one end, a heavy brick tips the plank.

**Context2:** A light plank lies half off a bench. Set on one end, a heavy brick does not tip the plank.

**Target1:** The brick was set on the overhanging end.

**Target2:** The brick was set on the bench end.

Review: 18w / 20w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — Whether adding a heavy brick to a half-off light plank keeps it flat or tips it determines which end holds the brick.

### B03d (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `counter_board_kettle_end` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | synonym_predicate=`synonym` | matched=`B03a`)

**Context1:** A light board lies half off a counter. Ana places a heavy kettle on the counter end.

**Context2:** A light board lies half off a counter. Ana places a heavy kettle on the overhanging end.

**Target1:** The board stays flat.

**Target2:** The board falls off.

Review: 17w / 17w; 4w / 4w. Matched `context_synonym` twin of `B03a` (`places` / `overhanging` vs. `sets` / `hanging`), holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Setting a heavy kettle on the supported end keeps a half-off light board flat; setting it on the hanging end tips it off.

### B03e (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `counter_board_kettle_end` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | target_synonym=`synonym` | matched=`B03a`)

**Context1:** A light board lies half off a counter. Ana sets a heavy kettle on the counter end.

**Context2:** A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.

**Target1:** The board holds steady.

**Target2:** The board tumbles off.

Review: 17w / 17w; 4w / 4w. Matched `target_synonym` twin of `B03a` (`holds steady` / `tumbles off` vs. `stays flat` / `falls off`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Setting a heavy kettle on the supported end keeps a half-off light board flat; setting it on the hanging end tips it off.

### B03f (skill=`center_of_mass_and_overhang` | sub=`weighted_end_overhang` | `table_board_sponge_brick_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:4/4)

**Context1:** Half off a table, a light board has a sponge on its hanging end, a brick on its table end.

**Context2:** Half off a table, a light board has a brick on its hanging end, a sponge on its table end.

**Target1:** The board stays flat.

**Target2:** The board tips off.

Review: 20w / 20w; 4w / 4w. Exact context word-bag swap (`sponge` ↔ `brick`); distractor-first clause order on a single light board.

**Diagnostics** · `physical_relation` · `entailed` · `crossed_dimensions` — The heavy brick dictates balance of a half-off board despite a light sponge on the opposite end.

### B04a (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `seesaw_owner_crates_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:8/8 | target_clause_order=`original` | tense=`present` | matched=`B04e, B04a_rev`)

**Context1:** Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.

**Context2:** Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.

**Target1:** Eli's end tilts down while Cora's end rises.

**Target2:** Cora's end tilts down while Eli's end rises.

Review: 16w / 16w; 8w / 8w. Exact word-bag swap (`Eli's` ↔ `Cora's`) in both contexts and 2-entity targets; owner labels prevent material-weight priors; paired with `B04d` and `B04e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At equal distances on a centered seesaw, the heavier crate's end tilts down while the lighter end rises.

### B04b (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `beam_buckets_weight_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9 | target_polarity=`primary` | matched=`B04c`)

**Context1:** At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.

**Context2:** At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.

**Target1:** The amber bucket is heavier than the cobalt bucket.

**Target2:** The cobalt bucket is heavier than the amber bucket.

Review: 17w / 17w; 9w / 9w. Reverse diagnostic; exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and 2-entity targets; paired with `B04c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At opposite ends of a centered balance beam, the bucket that drops is heavier than the bucket that rises.

### B04c (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `beam_buckets_weight_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:9/9 | target_polarity=`converse` | matched=`B04b`)

**Context1:** At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.

**Context2:** At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.

**Target1:** The cobalt bucket is lighter than the amber bucket.

**Target2:** The amber bucket is lighter than the cobalt bucket.

Review: 17w / 17w; 9w / 9w. Matched `target_polarity` twin of `B04b` (`lighter` vs. `heavier`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At opposite ends of a centered balance beam, the bucket that drops is heavier than the bucket that rises.

### B04d (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `seesaw_owner_crates_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4)

**Context1:** Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.

**Context2:** Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.

**Target1:** Eli's end tilts down.

**Target2:** Eli's end rises up.

Review: 16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `B04a`, holding `Eli's end` fixed and flipping its outcome.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At equal distances on a centered seesaw, the heavier crate's end tilts down while the lighter end rises.

### B04e (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `seesaw_owner_crates_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:8/8 | target_clause_order=`original` | tense=`past` | matched=`B04a, B04e_rev`)

**Context1:** Eli's crate was heavier than Cora's. Nia set them at opposite ends of a centered seesaw.

**Context2:** Cora's crate was heavier than Eli's. Nia set them at opposite ends of a centered seesaw.

**Target1:** Eli's end tilted down while Cora's end rose.

**Target2:** Cora's end tilted down while Eli's end rose.

Review: 16w / 16w; 8w / 8w. Matched past-tense narrative twin of `B04a`, preserving exact word-bag swaps in contexts and 2-entity targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At equal distances on a centered seesaw, the heavier crate's end tilts down while the lighter end rises.

### B05a (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `seesaw_bricks_slide_swap` | design=`action_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`action_swap` | dir=`forward` | words=C:16/16, T:5/5 | context_voice=`active` | synonym_predicate=`base` | target_polarity=`primary` | matched=`B05c, B05d, B05e`)

**Context1:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.

**Context2:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.

**Target1:** The right end tilts down.

**Target2:** The left end tilts down.

Review: 16w / 16w; 5w / 5w. Crisp 1-action lever-distance shift on an initially balanced seesaw; paired with `B05c`, `B05d`, and `B05e`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Sliding one of two identical balanced bricks inward shortens its lever arm so the opposite end tilts down.

### B05b (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `beam_pots_distance_reverse` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:8/8 | target_polarity=`primary` | matched=`B05f`)

**Context1:** Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.

**Context2:** Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.

**Target1:** The white pot sits farther from the middle.

**Target2:** The black pot sits farther from the middle.

Review: 18w / 18w; 8w / 8w. Reverse diagnostic inferring lever distance from tilt with identical weights; exact context word-bag swap (`white` ↔ `black`); paired with `B05f`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For identical pots on a centered beam, the pot that drops sits farther from the middle.

### B05c (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `seesaw_bricks_slide_swap` | design=`action_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`action_swap` | dir=`forward` | words=C:18/18, T:5/5 | context_voice=`passive` | matched=`B05a`)

**Context1:** Identical bricks balance at opposite ends of a centered seesaw. The left brick is slid inward by Sam.

**Context2:** Identical bricks balance at opposite ends of a centered seesaw. The right brick is slid inward by Sam.

**Target1:** The right end tilts down.

**Target2:** The left end tilts down.

Review: 18w / 18w; 5w / 5w. Matched passive-voice twin of `B05a`, holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Sliding one of two identical balanced bricks inward shortens its lever arm so the opposite end tilts down.

### B05d (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `seesaw_bricks_slide_swap` | design=`action_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`action_swap` | dir=`forward` | words=C:18/18, T:5/5 | synonym_predicate=`synonym` | matched=`B05a`)

**Context1:** Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the left brick toward the center.

**Context2:** Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the right brick toward the center.

**Target1:** The right end tilts down.

**Target2:** The left end tilts down.

Review: 18w / 18w; 5w / 5w. Matched `context_synonym` twin of `B05a` (`shifts ... toward the center` vs. `slides ... inward`), holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Sliding one of two identical balanced bricks inward shortens its lever arm so the opposite end tilts down.

### B05e (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `seesaw_bricks_slide_swap` | design=`action_swap__variable_swap` | ContextDiff=`other` | TargetDiff=`variable swap` | manip=`action_swap` | dir=`forward` | words=C:16/16, T:5/5 | target_polarity=`converse` | matched=`B05a`)

**Context1:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.

**Context2:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.

**Target1:** The left end rises up.

**Target2:** The right end rises up.

Review: 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `B05a`, querying which end rises up on identical contexts.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Sliding one of two identical balanced bricks inward shortens its lever arm so the opposite end tilts down.

### B05f (skill=`balance_and_tipping_geometry` | sub=`lever_distance_torque` | `beam_pots_distance_reverse` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:8/8 | target_polarity=`converse` | matched=`B05b`)

**Context1:** Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.

**Context2:** Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.

**Target1:** The black pot sits closer to the middle.

**Target2:** The white pot sits closer to the middle.

Review: 18w / 18w; 8w / 8w. Matched `target_polarity` twin of `B05b` (`closer to` vs. `farther from`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — For identical pots on a centered beam, the pot that drops sits farther from the middle.

### B06a (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `cafe_table_toolbox_load` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/18, T:4/4 | context_voice=`active` | target_form=`affirmative` | target_synonym=`base` | matched=`B06c, B06e, B06f`)

**Context1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.

**Context2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.

**Target1:** The tabletop stays level.

**Target2:** The tabletop tips sideways.

Review: 18w / 18w; 4w / 4w. The tabletop rests freely on the post. Only the load at the edge tips it. Paired with `B06c`, `B06e`, and `B06f`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The tabletop rests freely on the post. A heavy toolbox at the center keeps it level. At the edge the same load tips it.

### B06b (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `pedestal_tray_pitcher_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:18/18, T:6/6)

**Context1:** A light tray balances on a narrow stand. Setting a heavy pitcher on top leaves the tray level.

**Context2:** A light tray balances on a narrow stand. Setting a heavy pitcher on top tips the tray sideways.

**Target1:** The pitcher sat over the center.

**Target2:** The pitcher sat near the edge.

Review: 18w / 18w; 6w / 6w. Reverse diagnostic on pedestal stability in a dining scene.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Whether a heavy pitcher leaves a pedestal tray level or tips it determines whether it sat over the center or near the edge.

### B06c (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `cafe_table_toolbox_load` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:20/20, T:4/4 | context_voice=`passive` | matched=`B06a`)

**Context1:** A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the center by Dan.

**Context2:** A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the edge by Dan.

**Target1:** The tabletop stays level.

**Target2:** The tabletop tips sideways.

Review: 20w / 20w; 4w / 4w. Matched passive-voice twin of `B06a`, holding targets fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The tabletop rests freely on the post. A heavy toolbox at the center keeps it level. At the edge the same load tips it.

### B06d (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `pedestal_tray_pitcher_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:18/20, T:6/6)

**Context1:** A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray tips.

**Context2:** A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray does not tip.

**Target1:** The pitcher sat near the edge.

**Target2:** The pitcher sat over the center.

Review: 18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Whether a heavy pitcher leaves a pedestal tray level or tips it determines whether it sat over the center or near the edge.

### B06e (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `cafe_table_toolbox_load` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/18, T:5/4 | target_form=`negated` | matched=`B06a`)

**Context1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.

**Context2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.

**Target1:** The tabletop does not tip.

**Target2:** The tabletop tips sideways.

Review: 18w / 18w; 5w / 4w. Matched `target_negation` twin of `B06a` (`does not tip` vs. `stays level`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The tabletop rests freely on the post. A heavy toolbox at the center keeps it level. At the edge the same load tips it.

### B06f (skill=`balance_and_tipping_geometry` | sub=`off_center_pedestal_load` | `cafe_table_toolbox_load` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/18, T:4/4 | target_synonym=`synonym` | matched=`B06a`)

**Context1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.

**Context2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.

**Target1:** The tabletop remains steady.

**Target2:** The tabletop tilts sideways.

Review: 18w / 18w; 4w / 4w. Matched `target_synonym` twin of `B06a` (`remains steady` / `tilts sideways` vs. `stays level` / `tips sideways`), holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — The tabletop rests freely on the post. A heavy toolbox at the center keeps it level. At the edge the same load tips it.

### B07a (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`primary_first` | target_clause_order=`original` | cue_alignment=`aligned` | matched=`B07g, B07b, B07a_rev`)

**Context1:** Opposite ends of a centered seesaw hold a big heavy gold cube and a small light silver cube.

**Context2:** Opposite ends of a centered seesaw hold a big heavy silver cube and a small light gold cube.

**Target1:** The gold cube drops while the silver cube rises.

**Target2:** The silver cube drops while the gold cube rises.

Review: 18w / 18w; 9w / 9w. Aligned half of matched competing-cue pair (`big` agrees with `heavy`); exact word-bag swap (`gold` ↔ `silver`) in contexts and targets.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Weight rather than physical size determines which end of a centered seesaw drops.

### B07b (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`primary_first` | target_clause_order=`original` | cue_alignment=`conflicting` | matched=`B07e, B07a, B07b_rev`)

**Context1:** Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.

**Context2:** Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.

**Target1:** The gold cube drops while the silver cube rises.

**Target2:** The silver cube drops while the gold cube rises.

Review: 18w / 18w; 9w / 9w. Conflicting twin of `B07a`: flips only `big` ↔ `small` across identical word bag and targets (`small heavy` beats `big light`); paired with `B07e` and `B07f`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Weight rather than size determines seesaw motion even when the heavier cube is smaller.

### B07c (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `beam_small_big_box_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:9/9 | target_polarity=`primary` | matched=`B07d`)

**Context1:** At opposite ends of a centered beam, the small box drops while the big box rises.

**Context2:** At opposite ends of a centered beam, the big box drops while the small box rises.

**Target1:** The small box is heavier than the big box.

**Target2:** The big box is heavier than the small box.

Review: 16w / 16w; 9w / 9w. Reverse diagnostic dissociating weight from visual size; exact word-bag swap (`small` ↔ `big`) in both contexts and targets; paired with `B07d`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — On a centered beam, dropping reveals greater weight even when the dropping box is smaller.

### B07d (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `beam_small_big_box_reverse` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:9/9 | target_polarity=`converse` | matched=`B07c`)

**Context1:** At opposite ends of a centered beam, the small box drops while the big box rises.

**Context2:** At opposite ends of a centered beam, the big box drops while the small box rises.

**Target1:** The big box is lighter than the small box.

**Target2:** The small box is lighter than the big box.

Review: 16w / 16w; 9w / 9w. Matched `target_polarity` twin of `B07c` (`lighter` vs. `heavier`), holding contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — On a centered beam, dropping reveals greater weight even when the dropping box is smaller.

### B07e (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`distractor_first` | target_clause_order=`original` | cue_alignment=`conflicting` | matched=`B07b, B07g, B07e_rev`)

**Context1:** Opposite ends of a centered seesaw hold a big light silver cube and a small heavy gold cube.

**Context2:** Opposite ends of a centered seesaw hold a big light gold cube and a small heavy silver cube.

**Target1:** The gold cube drops while the silver cube rises.

**Target2:** The silver cube drops while the gold cube rises.

Review: 18w / 18w; 9w / 9w. Matched `clause_order` (`distractor_first`) twin of `B07b`, placing the misleading `big light` cube first with identical word bag and targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Weight determines seesaw motion even when the bigger lighter cube is mentioned first.

### B07f (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__concept_swap__conflicting` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:5/5 | source=`B07b`)

**Context1:** Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.

**Context2:** Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.

**Target1:** The gold cube drops down.

**Target2:** The gold cube rises up.

Review: 18w / 18w; 5w / 5w. Matched `(ctx_wb, tgt_concept)` conflicting twin of `B07b`, holding `gold cube` fixed and flipping its outcome.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Weight determines seesaw motion even when the smaller cube is heavier.

### B07g (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`distractor_first` | target_clause_order=`original` | cue_alignment=`aligned` | matched=`B07a, B07e, B07g_rev`)

**Context1:** Opposite ends of a centered seesaw hold a small light silver cube and a big heavy gold cube.

**Context2:** Opposite ends of a centered seesaw hold a small light gold cube and a big heavy silver cube.

**Target1:** The gold cube drops while the silver cube rises.

**Target2:** The silver cube drops while the gold cube rises.

Review: 18w / 18w; 9w / 9w. The light cube comes first. The big heavy cube drops as in `B07a`. Compare `B07e` with the same order and reversed sizes.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Weight rather than physical size determines which end of a centered seesaw drops.

### B08a (skill=`stability_cue_dissociation` | sub=`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | design=`state_swap__concept_swap__aligned` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:4/4 | cue_alignment=`aligned` | matched=`B08b`)

**Context1:** Eva holds a heavy uniform bar mostly past a shelf edge, then releases the bar.

**Context2:** Eva holds a light uniform bar mostly on a shelf, then releases the bar.

**Target1:** The bar tips off.

**Target2:** The bar stays flat.

Review: 15w / 14w; 4w / 4w. Aligned half of matched 1-object competing-cue pair (`heavy` agrees with `mostly past` / tipping; mirrors `S12i`).

**Diagnostics** · `property_dissociation` · `entailed` · `none` — For a uniform bar, whether most of it overhangs the shelf edge determines tipping, regardless of whether it is heavy or light.

### B08b (skill=`stability_cue_dissociation` | sub=`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:4/4 | target_form=`affirmative` | target_synonym=`base` | cue_alignment=`conflicting` | matched=`B08d, B08e, B08a`)

**Context1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.

**Context2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.

**Target1:** The bar tips off.

**Target2:** The bar stays flat.

Review: 15w / 14w; 4w / 4w. Conflicting twin of `B08a`: flips only `heavy` ↔ `light` (`light` mostly past still tips; `heavy` mostly on still stays flat); paired with `B08d` and `B08e`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Overhang governs uniform tipping even when the overhanging bar is light and the supported bar is heavy.

### B08c (skill=`stability_cue_dissociation` | sub=`weight_vs_overhang_alignment` | `counter_foam_iron_brick` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/15, T:4/4)

**Context1:** Leo holds a light uniform foam brick mostly past a counter edge, then releases the brick.

**Context2:** Leo holds a heavy uniform iron brick mostly on a counter, then releases the brick.

**Target1:** The brick falls off.

**Target2:** The brick stays flat.

Review: 16w / 15w; 4w / 4w. Clean 1-object conflicting contrast in a kitchen scene: the light foam brick falls off while the heavy iron brick stays flat.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even a light uniform foam brick falls when mostly past the edge, while a heavy uniform iron brick stays flat when mostly on the counter.

### B08d (skill=`stability_cue_dissociation` | sub=`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:4/6 | target_form=`negated` | matched=`B08b`)

**Context1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.

**Context2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.

**Target1:** The bar tips off.

**Target2:** The bar does not tip off.

Review: 15w / 14w; 4w / 6w. Matched `target_negation` twin of `B08b` (`does not tip off` vs. `stays flat`), holding contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Overhang governs uniform tipping even when the overhanging bar is light and the supported bar is heavy.

### B08e (skill=`stability_cue_dissociation` | sub=`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/14, T:4/4 | target_synonym=`synonym` | matched=`B08b`)

**Context1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.

**Context2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.

**Target1:** The bar tumbles off.

**Target2:** The bar remains flat.

Review: 15w / 14w; 4w / 4w. Matched `target_synonym` twin of `B08b` (`tumbles off` / `remains flat` vs. `tips off` / `stays flat`), holding contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Overhang governs uniform tipping even when the overhanging bar is light and the supported bar is heavy.

### B09a (skill=`stability_cue_dissociation` | sub=`mass_distribution_vs_visual_length` | `mallet_heavy_head_shelf` | design=`state_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/18, T:6/6 | synonym_predicate=`base` | matched=`B09d`)

**Context1:** A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle sticking out.

**Context2:** A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head sticking out.

**Target1:** The mallet stays on the shelf.

**Target2:** The mallet falls off the shelf.

Review: 18w / 18w; 6w / 6w. Dissociates visual overhang length (`handle sticking out`) from mass distribution (`nearly all its weight` in the head); paired with `B09d`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Balance follows the mallet's heavy head (center of mass) rather than the longer light handle.

### B09b (skill=`stability_cue_dissociation` | sub=`mass_distribution_vs_visual_length` | `weighted_pole_ledge_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:19/19, T:8/8)

**Context1:** Nearly all a pole's weight sits in its iron end. Set mostly past a ledge, the pole stays flat.

**Context2:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, the pole tips off.

**Target1:** The heavy iron end rested on the ledge.

**Target2:** The heavy iron end hung past the ledge.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic: `Nearly all` guarantees center of mass lies in the iron end, so staying flat while mostly off (or tipping while mostly on) uniquely locates it.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even when visually mostly past a ledge, staying flat vs. tipping reveals whether the heavy iron end rested on the ledge.

### B09c (skill=`stability_cue_dissociation` | sub=`mass_distribution_vs_visual_length` | `weighted_pole_ledge_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:18/19, T:8/8)

**Context1:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it tips off.

**Context2:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it does not tip.

**Target1:** The heavy iron end hung past the ledge.

**Target2:** The heavy iron end rested on the ledge.

Review: 18w / 19w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips off` ↔ `does not tip`).

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even when visually mostly past a ledge, staying flat vs. tipping reveals whether the heavy iron end rested on the ledge.

### B09d (skill=`stability_cue_dissociation` | sub=`mass_distribution_vs_visual_length` | `mallet_heavy_head_shelf` | design=`state_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:6/6 | synonym_predicate=`synonym` | matched=`B09a`)

**Context1:** A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle overhanging.

**Context2:** A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head overhanging.

**Target1:** The mallet stays on the shelf.

**Target2:** The mallet falls off the shelf.

Review: 17w / 17w; 6w / 6w. Matched `context_synonym` twin of `B09a` isolating `overhanging` vs. `sticking out`, holding targets fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Balance follows the mallet's heavy head (center of mass) rather than the longer light handle.

### B10a (skill=`comparative_stability` | sub=`base_width_stability` | `table_bricks_flat_vs_upright` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11 | target_polarity=`primary` | matched=`B10c`)

**Context1:** Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.

**Context2:** Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.

**Target1:** The tan brick is harder to tip than the gray brick.

**Target2:** The gray brick is harder to tip than the tan brick.

Review: 19w / 19w; 11w / 11w. Exact word-bag swap (`tan` ↔ `gray`) in both contexts and 2-entity targets; wide flat base + lower center of mass makes lying flat strictly more stable than standing on end; paired with `B10c`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Lying flat gives an identical brick a wider base and lower center of gravity, making it harder to tip than standing on end.

### B10b (skill=`comparative_stability` | sub=`base_width_stability` | `grippy_tray_boxes_tilt` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:5/5 | clause_order=`primary_first` | matched=`B10d`)

**Context1:** On a grippy tray, Eli's tall box stands upright and Cora's identical box lies flat. Mia tilts the tray.

**Context2:** On a grippy tray, Cora's tall box stands upright and Eli's identical box lies flat. Mia tilts the tray.

**Target1:** Eli's box tips over first.

**Target2:** Cora's box tips over first.

Review: 19w / 19w; 5w / 5w. Exact context word-bag swap (`Eli's` ↔ `Cora's`); `grippy tray` rules out sliding so the narrower upright orientation strictly reaches its critical tipping angle first; paired with `B10d`.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — On a tilting grippy tray, the tall upright box has a narrower base and tips over before the identical flat box.

### B10c (skill=`comparative_stability` | sub=`base_width_stability` | `table_bricks_flat_vs_upright` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:11/11 | target_polarity=`converse` | matched=`B10a`)

**Context1:** Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.

**Context2:** Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.

**Target1:** The gray brick is easier to tip than the tan brick.

**Target2:** The tan brick is easier to tip than the gray brick.

Review: 19w / 19w; 11w / 11w. Matched `target_polarity` twin of `B10a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — Lying flat gives an identical brick a wider base and lower center of gravity, making it harder to tip than standing on end.

### B10d (skill=`comparative_stability` | sub=`base_width_stability` | `grippy_tray_boxes_tilt` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:19/19, T:5/5 | clause_order=`distractor_first` | matched=`B10b`)

**Context1:** On a grippy tray, Cora's identical box lies flat and Eli's tall box stands upright. Mia tilts the tray.

**Context2:** On a grippy tray, Eli's identical box lies flat and Cora's tall box stands upright. Mia tilts the tray.

**Target1:** Eli's box tips over first.

**Target2:** Cora's box tips over first.

Review: 19w / 19w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `B10b`, placing the flatter, more stable box first with identical word bag and targets.

**Diagnostics** · `geometric_reasoning` · `entailed` · `none` — On a tilting grippy tray, the tall upright box has a narrower base and tips over before the identical flat box.

### B11a (skill=`comparative_stability` | sub=`center_of_gravity_height` | `bookcases_bottom_vs_top_shelf` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | target_polarity=`primary` | matched=`B11c`)

**Context1:** Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.

**Context2:** Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.

**Target1:** The olive bookcase is harder to tip than the gold bookcase.

**Target2:** The gold bookcase is harder to tip than the olive bookcase.

Review: 20w / 20w; 11w / 11w. Exact word-bag swap (`olive` ↔ `gold`) in both contexts and 2-entity targets; same base width and total weight, lower center of gravity strictly increases stability; paired with `B11c`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Loading equal books on the bottom shelf lowers the center of gravity, making that bookcase harder to tip.

### B11b (skill=`comparative_stability` | sub=`center_of_gravity_height` | `grippy_board_cans_tilt` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:6/6 | target_synonym=`base` | matched=`B11d`)

**Context1:** On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.

**Context2:** On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.

**Target1:** The navy can tips over first.

**Target2:** The green can tips over first.

Review: 20w / 20w; 6w / 6w. Exact context word-bag swap (`green` ↔ `navy`); distractor-first baseline order; `grippy board` prevents sliding so the top-heavy can tips first; paired with `B11d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a tilting grippy board, the top-heavy can tips over before the identical bottom-heavy can.

### B11c (skill=`comparative_stability` | sub=`center_of_gravity_height` | `bookcases_bottom_vs_top_shelf` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | target_polarity=`converse` | matched=`B11a`)

**Context1:** Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.

**Context2:** Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.

**Target1:** The gold bookcase is easier to tip than the olive bookcase.

**Target2:** The olive bookcase is easier to tip than the gold bookcase.

Review: 20w / 20w; 11w / 11w. Matched `target_polarity` twin of `B11a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Loading equal books on the bottom shelf lowers the center of gravity, making that bookcase harder to tip.

### B11d (skill=`comparative_stability` | sub=`center_of_gravity_height` | `grippy_board_cans_tilt` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:5/5 | target_synonym=`synonym` | matched=`B11b`)

**Context1:** On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.

**Context2:** On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.

**Target1:** The navy can topples first.

**Target2:** The green can topples first.

Review: 20w / 20w; 5w / 5w. Matched `target_synonym` twin of `B11b` (`topples first` vs. `tips over first`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — On a tilting grippy board, the top-heavy can tips over before the identical bottom-heavy can.

### B04a_rev (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `seesaw_owner_crates_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:8/8 | target_clause_order=`reversed` | tense=`present` | matched=`B04e_rev, B04a` | source=`B04a`)

**Context1:** Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.

**Context2:** Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.

**Target1:** Cora's end rises while Eli's end tilts down.

**Target2:** Eli's end rises while Cora's end tilts down.

Review: Same outcomes as B04a, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At equal distances on a centered seesaw, the heavier crate's end tilts down while the lighter end rises.

### B04e_rev (skill=`balance_and_tipping_geometry` | sub=`seesaw_weight_balance` | `seesaw_owner_crates_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:8/8 | target_clause_order=`reversed` | tense=`past` | matched=`B04a_rev, B04e` | source=`B04e`)

**Context1:** Eli's crate was heavier than Cora's. Nia set them at opposite ends of a centered seesaw.

**Context2:** Cora's crate was heavier than Eli's. Nia set them at opposite ends of a centered seesaw.

**Target1:** Cora's end rose while Eli's end tilted down.

**Target2:** Eli's end rose while Cora's end tilted down.

Review: Same outcomes as B04e, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — At equal distances on a centered seesaw, the heavier crate's end tilts down while the lighter end rises.

### B07a_rev (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`primary_first` | target_clause_order=`reversed` | cue_alignment=`aligned` | matched=`B07g_rev, B07b_rev, B07a` | source=`B07a`)

**Context1:** Opposite ends of a centered seesaw hold a big heavy gold cube and a small light silver cube.

**Context2:** Opposite ends of a centered seesaw hold a big heavy silver cube and a small light gold cube.

**Target1:** The silver cube rises while the gold cube drops.

**Target2:** The gold cube rises while the silver cube drops.

Review: Same outcomes as B07a, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Weight rather than physical size determines which end of a centered seesaw drops.

### B07b_rev (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`primary_first` | target_clause_order=`reversed` | cue_alignment=`conflicting` | matched=`B07e_rev, B07a_rev, B07b` | source=`B07b`)

**Context1:** Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.

**Context2:** Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.

**Target1:** The silver cube rises while the gold cube drops.

**Target2:** The gold cube rises while the silver cube drops.

Review: Same outcomes as B07b, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Weight rather than size determines seesaw motion even when the heavier cube is smaller.

### B07e_rev (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__conflicting` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`distractor_first` | target_clause_order=`reversed` | cue_alignment=`conflicting` | matched=`B07b_rev, B07g_rev, B07e` | source=`B07e`)

**Context1:** Opposite ends of a centered seesaw hold a big light silver cube and a small heavy gold cube.

**Context2:** Opposite ends of a centered seesaw hold a big light gold cube and a small heavy silver cube.

**Target1:** The silver cube rises while the gold cube drops.

**Target2:** The gold cube rises while the silver cube drops.

Review: Same outcomes as B07e, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Weight determines seesaw motion even when the bigger lighter cube is mentioned first.

### B07g_rev (skill=`stability_cue_dissociation` | sub=`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | design=`role_swap__variable_swap__exact__aligned` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:9/9 | clause_order=`distractor_first` | target_clause_order=`reversed` | cue_alignment=`aligned` | matched=`B07a_rev, B07e_rev, B07g` | source=`B07g`)

**Context1:** Opposite ends of a centered seesaw hold a small light silver cube and a big heavy gold cube.

**Context2:** Opposite ends of a centered seesaw hold a small light gold cube and a big heavy silver cube.

**Target1:** The silver cube rises while the gold cube drops.

**Target2:** The gold cube rises while the silver cube drops.

Review: Same outcomes as B07g, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Weight rather than physical size determines which end of a centered seesaw drops.

## Family: `containment_transport` (21 scenarios, 59 pairs)

### C01a (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | context_voice=`active` | target_form=`affirmative` | synonym_predicate=`base` | tense=`present` | matched=`C01c, C01e, C01f, C01j`)

**Context1:** An apple rests inside a wicker basket. Mia carries the basket into the kitchen.

**Context2:** An apple rests beside a wicker basket. Mia carries the basket into the kitchen.

**Target1:** The apple comes along.

**Target2:** The apple stays behind.

Review: 14w / 14w; 4w / 4w. Clean 1-word contrast (`inside` vs. `beside`) isolating enclosure-mediated carrying; paired with `C01c`, `C01e`, `C01f`, and `C01j`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying a solid-bottom basket brings the apple resting inside along while leaving an apple beside it behind.

### C01b (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `tote_key_lift_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:7/7)

**Context1:** Sam lifts an open tote bag off a desk. An unattached key rises with the bag.

**Context2:** Sam lifts an open tote bag off a desk. An unattached key stays on the desk.

**Target1:** The key sat inside the tote bag.

**Target2:** The key sat outside the tote bag.

Review: 16w / 16w; 7w / 7w. Reverse diagnostic; `open tote bag` + `unattached` rules out resting on top or fastening.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting an open tote bag lifts an unattached key too, the key sat inside the bag.

### C01c (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | context_voice=`passive` | matched=`C01a`)

**Context1:** An apple rests inside a wicker basket. The basket is carried into the kitchen by Mia.

**Context2:** An apple rests beside a wicker basket. The basket is carried into the kitchen by Mia.

**Target1:** The apple comes along.

**Target2:** The apple stays behind.

Review: 16w / 16w; 4w / 4w. Matched passive-voice twin of `C01a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying a solid-bottom basket brings the apple resting inside along while leaving an apple beside it behind.

### C01d (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `tote_key_lift_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:16/17, T:7/7)

**Context1:** Sam lifts an open tote bag off a desk. An unattached key rises with the bag.

**Context2:** Sam lifts an open tote bag off a desk. An unattached key does not rise with it.

**Target1:** The key sat inside the tote bag.

**Target2:** The key sat outside the tote bag.

Review: 16w / 17w; 7w / 7w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting an open tote bag lifts an unattached key too, the key sat inside the bag.

### C01e (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/6 | target_form=`negated` | matched=`C01a`)

**Context1:** An apple rests inside a wicker basket. Mia carries the basket into the kitchen.

**Context2:** An apple rests beside a wicker basket. Mia carries the basket into the kitchen.

**Target1:** The apple comes along.

**Target2:** The apple does not come along.

Review: 14w / 14w; 4w / 6w. Matched `target_negation` twin of `C01a` (`does not come along` vs. `stays behind`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying a solid-bottom basket brings the apple resting inside along while leaving an apple beside it behind.

### C01f (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | synonym_predicate=`synonym` | matched=`C01a`)

**Context1:** An apple rests inside a wicker basket. Mia takes the basket into the kitchen.

**Context2:** An apple rests beside a wicker basket. Mia takes the basket into the kitchen.

**Target1:** The apple comes along.

**Target2:** The apple stays behind.

Review: 14w / 14w; 4w / 4w. Matched `context_synonym` twin of `C01a` isolating `takes` vs. `carries`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying a solid-bottom basket brings the apple resting inside along while leaving an apple beside it behind.

### C01g (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | target_polarity=`primary` | matched=`C01h`)

**Context1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.

**Context2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.

**Target1:** The pear travels along.

**Target2:** The plum travels along.

Review: 17w / 17w; 4w / 4w. Exact context word-bag swap (`pear` ↔ `plum`); distractor-first baseline order; paired with `C01h` and `C01i`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the fruit sitting inside the carried lunchbox travels along; the fruit resting beside it stays behind.

### C01h (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | target_polarity=`converse` | matched=`C01g`)

**Context1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.

**Context2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.

**Target1:** The plum stays behind.

**Target2:** The pear stays behind.

Review: 17w / 17w; 4w / 4w. Matched `target_polarity` twin of `C01g`, querying which fruit stays behind on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the fruit sitting inside the carried lunchbox travels along; the fruit resting beside it stays behind.

### C01i (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `lunchbox_pear_plum_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:4/4 | source=`C01g`)

**Context1:** The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.

**Context2:** The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.

**Target1:** The pear travels along.

**Target2:** The pear stays behind.

Review: 17w / 17w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C01g`, holding `pear` fixed and flipping its outcome.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Only the fruit sitting inside the carried lunchbox travels along; the fruit resting beside it stays behind.

### C01j (skill=`enclosure_and_transport` | sub=`inside_vs_outside_transport` | `basket_apple_inside_vs_beside` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | tense=`past` | matched=`C01a`)

**Context1:** An apple rested inside a wicker basket. Mia carried the basket into the kitchen.

**Context2:** An apple rested beside a wicker basket. Mia carried the basket into the kitchen.

**Target1:** The apple came along.

**Target2:** The apple stayed behind.

Review: 14w / 14w; 4w / 4w. Matched past-tense narrative twin of `C01a`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying a solid-bottom basket brings the apple resting inside along while leaving an apple beside it behind.

### C02a (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:5/6 | context_voice=`active` | target_synonym=`base` | matched=`C02c, C02e`)

**Context1:** A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.

**Context2:** A marble sits in a bottomless tube on a table. Ana lifts the tube up.

**Target1:** The marble lifts up too.

**Target2:** The marble stays on the table.

Review: 15w / 15w; 5w / 6w. Classic Hespos/Baillargeon solid-bottom container vs. bottomless tube lift contrast; paired with `C02c` and `C02e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup lifts the marble inside; lifting a bottomless tube leaves the marble on the table.

### C02b (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `table_tin_bottom_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:6/6)

**Context1:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.

**Context2:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt stays.

**Target1:** The tin has a solid bottom.

**Target2:** The tin has an open bottom.

Review: 17w / 17w; 6w / 6w. Reverse diagnostic inferring container bottom integrity from vertical transport.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When picking up a tin containing a bolt lifts the bolt too, the tin has a solid bottom rather than an open bottom.

### C02c (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:5/6 | context_voice=`passive` | matched=`C02a`)

**Context1:** A marble sits in a solid-bottom cup on a table. The cup is lifted up by Ana.

**Context2:** A marble sits in a bottomless tube on a table. The tube is lifted up by Ana.

**Target1:** The marble lifts up too.

**Target2:** The marble stays on the table.

Review: 17w / 17w; 5w / 6w. Matched passive-voice twin of `C02a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup lifts the marble inside; lifting a bottomless tube leaves the marble on the table.

### C02d (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `table_tin_bottom_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:17/19, T:6/6)

**Context1:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.

**Context2:** A bolt sits inside a tin on a table. Leo picks up the tin; the bolt does not rise.

**Target1:** The tin has a solid bottom.

**Target2:** The tin has an open bottom.

Review: 17w / 19w; 6w / 6w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — When picking up a tin containing a bolt lifts the bolt too, the tin has a solid bottom rather than an open bottom.

### C02e (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `cup_vs_tube_marble_lift` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/4 | target_synonym=`synonym` | matched=`C02a`)

**Context1:** A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.

**Context2:** A marble sits in a bottomless tube on a table. Ana lifts the tube up.

**Target1:** The marble comes along.

**Target2:** The marble remains behind.

Review: 15w / 15w; 4w / 4w. Matched `target_synonym` twin of `C02a` (`comes along` / `remains behind` vs. `lifts up too` / `stays on the table`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup lifts the marble inside; lifting a bottomless tube leaves the marble on the table.

### C02f (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `desk_sleeve_mug_button_bead_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:8/8 | target_clause_order=`original` | matched=`C02f_rev`)

**Context1:** On a desk, an open-ended sleeve surrounds the bead; a closed-bottom mug holds the button. Ana lifts both.

**Context2:** On a desk, an open-ended sleeve surrounds the button; a closed-bottom mug holds the bead. Ana lifts both.

**Target1:** The button rises while the bead stays down.

**Target2:** The bead rises while the button stays down.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`bead` ↔ `button`) in both contexts and 2-entity targets; distractor-first baseline order.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting both containers raises only the item in the closed-bottom mug while the item inside the open-ended sleeve stays down.

### C03a (skill=`enclosure_and_transport` | sub=`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/15, T:4/4 | target_form=`affirmative` | synonym_predicate=`base` | matched=`C03c, C03d`)

**Context1:** An upside-down mug covers a coin on a table. Eva slides the mug across the table.

**Context2:** An upside-down mug covers a coin on a table. Eva lifts the mug straight up.

**Target1:** The coin moves along.

**Target2:** The coin stays put.

Review: 16w / 15w; 4w / 4w. Directional enclosure transport: inverted walls carry horizontally across a flat table, but lack a floor for vertical lift; paired with `C03c` and `C03d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Sliding an upside-down mug across a table pushes the enclosed coin along; lifting it straight up leaves the coin put.

### C03b (skill=`enclosure_and_transport` | sub=`inverted_enclosure_slide_vs_lift` | `inverted_bowl_marble_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:17/17, T:8/6)

**Context1:** An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble moves along.

**Context2:** An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble stays put.

**Target1:** Dan slid the bowl flat across the counter.

**Target2:** Dan lifted the bowl straight up.

Review: 17w / 17w; 8w / 6w. Reverse diagnostic inferring lateral slide vs. vertical lift from whether the covered marble moved.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When moving an inverted bowl moves the enclosed marble along on a counter, the bowl was slid flat rather than lifted straight up.

### C03c (skill=`enclosure_and_transport` | sub=`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/15, T:4/5 | target_form=`negated` | matched=`C03a`)

**Context1:** An upside-down mug covers a coin on a table. Eva slides the mug across the table.

**Context2:** An upside-down mug covers a coin on a table. Eva lifts the mug straight up.

**Target1:** The coin moves along.

**Target2:** The coin does not move.

Review: 16w / 15w; 4w / 5w. Matched `target_negation` twin of `C03a` (`does not move` vs. `stays put`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Sliding an upside-down mug across a table pushes the enclosed coin along; lifting it straight up leaves the coin put.

### C03d (skill=`enclosure_and_transport` | sub=`inverted_enclosure_slide_vs_lift` | `upside_down_mug_coin_motion` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/15, T:4/4 | synonym_predicate=`synonym` | matched=`C03a`)

**Context1:** An upside-down mug covers a coin on a table. Eva pushes the mug across the table.

**Context2:** An upside-down mug covers a coin on a table. Eva raises the mug straight up.

**Target1:** The coin moves along.

**Target2:** The coin stays put.

Review: 16w / 15w; 4w / 4w. Matched `context_synonym` twin of `C03a` (`pushes` / `raises` vs. `slides` / `lifts`), holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Sliding an upside-down mug across a table pushes the enclosed coin along; lifting it straight up leaves the coin put.

### C04a (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:4/4 | context_voice=`active` | target_form=`affirmative` | matched=`C04c, C04e`)

**Context1:** A jar holds beads, its lid screwed shut. Nia holds the jar upside down.

**Context2:** A jar holds beads, its lid taken off. Nia holds the jar upside down.

**Target1:** The beads stay inside.

**Target2:** The beads fall out.

Review: 14w / 14w; 4w / 4w. Unattached contents retained by closed lid vs. falling out when inverted in midair; paired with `C04c` and `C04e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A screwed-shut lid retains beads when a jar is held upside down; without a lid, the beads fall out.

### C04b (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `pouch_coins_zip_reverse` | design=`outcome_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:16/16, T:5/5)

**Context1:** When Cora holds a coin pouch upside down in midair, the coins stay inside the pouch.

**Context2:** When Cora holds a coin pouch upside down in midair, the coins spill onto the floor.

**Target1:** The pouch is zipped shut.

**Target2:** The pouch is left unzipped.

Review: 16w / 16w; 5w / 5w. Reverse diagnostic on zipper/closure retention in a pocket/bag scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Holding a coin pouch upside down in midair reveals whether it is zipped shut or unzipped.

### C04c (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | context_voice=`passive` | matched=`C04a`)

**Context1:** A jar holds beads, its lid screwed shut. The jar is held upside down by Nia.

**Context2:** A jar holds beads, its lid taken off. The jar is held upside down by Nia.

**Target1:** The beads stay inside.

**Target2:** The beads fall out.

Review: 16w / 16w; 4w / 4w. Matched passive-voice twin of `C04a`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A screwed-shut lid retains beads when a jar is held upside down; without a lid, the beads fall out.

### C04d (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `pouch_coins_zip_reverse` | design=`outcome_negation__concept_swap` | ContextDiff=`negation` | TargetDiff=`concept swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:14/16, T:5/5)

**Context1:** When Cora holds a coin pouch upside down in midair, the coins spill out.

**Context2:** When Cora holds a coin pouch upside down in midair, the coins do not spill out.

**Target1:** The pouch is left unzipped.

**Target2:** The pouch is zipped shut.

Review: 14w / 16w; 5w / 5w. Reverse diagnostic with explicit context negation (`spill out` ↔ `do not spill out`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — Holding a coin pouch upside down in midair reveals whether it is zipped shut or unzipped.

### C04e (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jar_beads_lid_inversion` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:14/14, T:6/4 | target_form=`negated` | matched=`C04a`)

**Context1:** A jar holds beads, its lid screwed shut. Nia holds the jar upside down.

**Context2:** A jar holds beads, its lid taken off. Nia holds the jar upside down.

**Target1:** The beads do not fall out.

**Target2:** The beads fall out.

Review: 14w / 14w; 6w / 4w. Matched `target_negation` twin of `C04a` (`do not fall out` vs. `stay inside`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A screwed-shut lid retains beads when a jar is held upside down; without a lid, the beads fall out.

### C04f (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_polarity=`primary` | matched=`C04g`)

**Context1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.

**Context2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.

**Target1:** The tea pours out.

**Target2:** The soup pours out.

Review: 16w / 16w; 4w / 4w. Exact context word-bag swap (`soup` ↔ `tea`); distractor-first baseline order; paired with `C04g`, `C04h`, and `C04i`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When two jars are turned mouth down, the open jar pours out while the sealed jar retains its liquid.

### C04g (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_polarity=`converse` | matched=`C04f`)

**Context1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.

**Context2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.

**Target1:** The soup remains inside.

**Target2:** The tea remains inside.

Review: 16w / 16w; 4w / 4w. Matched `target_polarity` twin of `C04f`, querying which liquid remains inside on identical contexts.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When two jars are turned mouth down, the open jar pours out while the sealed jar retains its liquid.

### C04h (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:9/9 | target_clause_order=`original` | matched=`C04h_rev` | source=`C04f`)

**Context1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.

**Context2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.

**Target1:** The tea pours out while the soup remains inside.

**Target2:** The soup pours out while the tea remains inside.

Review: 16w / 16w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `C04f` (`soup` ↔ `tea`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When two jars are turned mouth down, the open jar pours out while the sealed jar retains its liquid.

### C04i (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:4/4 | source=`C04f`)

**Context1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.

**Context2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.

**Target1:** The tea pours out.

**Target2:** The tea remains inside.

Review: 16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C04f`, holding `tea` fixed and flipping its outcome.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When two jars are turned mouth down, the open jar pours out while the sealed jar retains its liquid.

### C05a (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/4 | synonym_predicate=`base` | target_synonym=`base` | matched=`C05d, C05e`)

**Context1:** Holding a solid metal cup in midair, Ben drops a small pebble into the cup.

**Context2:** Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.

**Target1:** The pebble stays inside.

**Target2:** The pebble falls through.

Review: 15w / 15w; 4w / 4w. Bottom integrity for catching/retaining dropped contents in midair; paired with `C05d` and `C05e`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup held in midair catches a dropped pebble; an open pipe lets it fall straight through.

### C05b (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | context_voice=`active` | tense=`present` | matched=`C05c, C05f`)

**Context1:** A crate holds cans, its side door latched shut. Lee tips the crate onto that side.

**Context2:** A crate holds cans, its side door wide open. Lee tips the crate onto that side.

**Target1:** The cans stay inside.

**Target2:** The cans spill out.

Review: 16w / 16w; 4w / 4w. Side-wall enclosure retention when tipped onto that side (`latched shut` closes the container wall, not the cans); paired with `C05c` and `C05f`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tipping a crate onto its side retains cans when the side door is latched shut and spills them when it hangs open.

### C05c (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:18/18, T:4/4 | context_voice=`passive` | matched=`C05b`)

**Context1:** A crate holds cans, its side door latched shut. The crate is tipped onto that side by Lee.

**Context2:** A crate holds cans, its side door wide open. The crate is tipped onto that side by Lee.

**Target1:** The cans stay inside.

**Target2:** The cans spill out.

Review: 18w / 18w; 4w / 4w. Matched passive-voice twin of `C05b`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tipping a crate onto its side retains cans when the side door is latched shut and spills them when it hangs open.

### C05d (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/4 | synonym_predicate=`synonym` | matched=`C05a`)

**Context1:** Holding a solid metal cup in midair, Ben tosses a small pebble into the cup.

**Context2:** Holding an open-ended metal pipe in midair, Ben tosses a small pebble into the pipe.

**Target1:** The pebble stays inside.

**Target2:** The pebble falls through.

Review: 15w / 15w; 4w / 4w. Matched `context_synonym` twin of `C05a` isolating `tosses` vs. `drops`, holding targets fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup held in midair catches a dropped pebble; an open pipe lets it fall straight through.

### C05e (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `midair_cup_vs_pipe_pebble` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:15/15, T:4/5 | target_synonym=`synonym` | matched=`C05a`)

**Context1:** Holding a solid metal cup in midair, Ben drops a small pebble into the cup.

**Context2:** Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.

**Target1:** The pebble remains caught.

**Target2:** The pebble drops straight out.

Review: 15w / 15w; 4w / 5w. Matched `target_synonym` twin of `C05a` (`remains caught` / `drops straight out` vs. `stays inside` / `falls through`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — A solid-bottom cup held in midair catches a dropped pebble; an open pipe lets it fall straight through.

### C05f (skill=`retention_and_release` | sub=`intact_vs_open_bottom_or_wall` | `crate_side_door_cans` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | tense=`past` | matched=`C05b`)

**Context1:** A crate held cans, its side door latched shut. Lee tipped the crate onto that side.

**Context2:** A crate held cans, its side door wide open. Lee tipped the crate onto that side.

**Target1:** The cans stayed inside.

**Target2:** The cans spilled out.

Review: 16w / 16w; 4w / 4w. Matched past-tense narrative twin of `C05b`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Tipping a crate onto its side retains cans when the side door is latched shut and spills them when it hangs open.

### C06a (skill=`retention_and_release` | sub=`container_vs_content_motion` | `bucket_stone_action_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/17, T:6/6 | target_synonym=`base` | matched=`C06d`)

**Context1:** An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.

**Context2:** An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.

**Target1:** Both the stone and bucket move.

**Target2:** The bucket stays on the porch.

Review: 16w / 17w; 6w / 6w. Container-content asymmetry: moving the container carries the stone, while lifting the stone leaves the bucket behind; paired with `C06d`.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying the bucket carries the stone inside too; carrying only the unattached stone leaves the bucket behind.

### C06b (skill=`retention_and_release` | sub=`container_vs_content_motion` | `pot_mug_lift_reverse` | design=`outcome_swap__variable_swap` | ContextDiff=`antonym` | TargetDiff=`variable swap` | manip=`outcome_swap` | dir=`reverse_diagnostic` | words=C:17/18, T:4/4)

**Context1:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, both rise together.

**Context2:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other stays down.

**Target1:** Mia lifted the pot.

**Target2:** Mia lifted the mug.

Review: 17w / 18w; 4w / 4w. Reverse diagnostic on container-vs.-content lifting asymmetry in a kitchen scene.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting one of an enclosed mug-pot pair lifts both together, the outer pot was lifted.

### C06c (skill=`retention_and_release` | sub=`container_vs_content_motion` | `pot_mug_lift_reverse` | design=`outcome_negation__variable_swap` | ContextDiff=`negation` | TargetDiff=`variable swap` | manip=`outcome_negation` | dir=`reverse_diagnostic` | words=C:18/19, T:4/4)

**Context1:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other rises too.

**Context2:** An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other does not rise.

**Target1:** Mia lifted the pot.

**Target2:** Mia lifted the mug.

Review: 18w / 19w; 4w / 4w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`).

**Diagnostics** · `physical_relation` · `entailed` · `none` — When lifting one of an enclosed mug-pot pair lifts both together, the outer pot was lifted.

### C06d (skill=`retention_and_release` | sub=`container_vs_content_motion` | `bucket_stone_action_swap` | design=`action_swap__concept_swap` | ContextDiff=`other` | TargetDiff=`concept swap` | manip=`action_swap` | dir=`forward` | words=C:16/17, T:6/6 | target_synonym=`synonym` | matched=`C06a`)

**Context1:** An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.

**Context2:** An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.

**Target1:** Both the stone and bucket travel.

**Target2:** The bucket remains on the porch.

Review: 16w / 17w; 6w / 6w. Matched `target_synonym` twin of `C06a` (`travel` / `remains` vs. `move` / `stays`), holding contexts fixed.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Carrying the bucket carries the stone inside too; carrying only the unattached stone leaves the bucket behind.

### C07a (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | clause_order=`distractor_first` | target_clause_order=`original` | matched=`C07d, C07a_rev`)

**Context1:** The steel coin sits hidden behind a box; the brass coin lies inside the box. Mia picks up the box.

**Context2:** The brass coin sits hidden behind a box; the steel coin lies inside the box. Mia picks up the box.

**Target1:** The brass coin rises while the steel coin is left behind.

**Target2:** The steel coin rises while the brass coin is left behind.

Review: 20w / 20w; 11w / 11w. Exact word-bag swap (`brass` ↔ `steel`) in both contexts and 2-entity targets; distractor-first (`hidden behind` vs. `inside`); paired with `C07d`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the coin enclosed inside the box rises when the box is picked up; the coin merely hidden behind it stays down.

### C07b (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:4/4 | target_polarity=`primary` | matched=`C07c`)

**Context1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.

**Context2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.

**Target1:** The key travels along.

**Target2:** The ring travels along.

Review: 18w / 18w; 4w / 4w. Exact context word-bag swap (`ring` ↔ `key`); distractor-first dissociating outside contact from true enclosure; paired with `C07c` and `C07e`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the object inside the closed bag travels along; the object merely touching its side stays behind.

### C07c (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:4/4 | target_polarity=`converse` | matched=`C07b`)

**Context1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.

**Context2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.

**Target1:** The ring stays behind.

**Target2:** The key stays behind.

Review: 18w / 18w; 4w / 4w. Matched `target_polarity` twin of `C07b`, querying which item stays behind on identical contexts.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the object inside the closed bag travels along; the object merely touching its side stays behind.

### C07d (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | clause_order=`primary_first` | target_clause_order=`original` | matched=`C07a, C07d_rev`)

**Context1:** The brass coin lies inside a box; the steel coin sits hidden behind the box. Mia picks up the box.

**Context2:** The steel coin lies inside a box; the brass coin sits hidden behind the box. Mia picks up the box.

**Target1:** The brass coin rises while the steel coin is left behind.

**Target2:** The steel coin rises while the brass coin is left behind.

Review: 20w / 20w; 11w / 11w. Matched `clause_order` (`inside_first`) twin of `C07a` with identical word bag and targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the coin enclosed inside the box rises when the box is picked up; the coin merely hidden behind it stays down.

### C07e (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `bag_inside_vs_side_touch` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:4/4 | source=`C07b`)

**Context1:** The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.

**Context2:** The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.

**Target1:** The key travels along.

**Target2:** The key stays behind.

Review: 18w / 18w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C07b`, holding `key` fixed and flipping its outcome.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the object inside the closed bag travels along; the object merely touching its side stays behind.

### C08a (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | design=`state_swap__concept_swap__aligned` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | cue_alignment=`aligned` | matched=`C08b`)

**Context1:** A deep sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Context2:** A shallow open jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Target1:** The marbles stay inside.

**Target2:** The marbles fall out.

Review: 16w / 16w; 4w / 4w. Aligned half of matched 1-jar competing-cue pair (`deep` agrees with `sealed` / retention).

**Diagnostics** · `property_dissociation` · `entailed` · `none` — Whether a jar's lid is sealed—not jar depth—determines whether marbles stay inside when turned upside down.

### C08b (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_form=`affirmative` | target_synonym=`base` | cue_alignment=`conflicting` | matched=`C08d, C08e, C08a`)

**Context1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Context2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Target1:** The marbles stay inside.

**Target2:** The marbles fall out.

Review: 16w / 16w; 4w / 4w. Conflicting twin of `C08a`: flips only `deep` ↔ `shallow` (`shallow sealed` retains; `deep open` spills); paired with `C08d` and `C08e`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Lid sealing—not jar depth—retains marbles when inverted, even for a shallow sealed jar vs. a deep open jar.

### C08c (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `tins_depth_lid_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:6/6 | target_polarity=`primary` | matched=`C08f`)

**Context1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.

**Context2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.

**Target1:** Nuts spill from the olive tin.

**Target2:** Nuts spill from the gold tin.

Review: 17w / 17w; 6w / 6w. Exact context word-bag swap (`olive` ↔ `gold`) crossing container depth against lid closure; paired with `C08f` and `C08g`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even when the open tin is deeper and the sealed tin is shallow, nuts spill only from the open tin.

### C08d (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:6/4 | target_form=`negated` | matched=`C08b`)

**Context1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Context2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Target1:** The marbles do not fall out.

**Target2:** The marbles fall out.

Review: 16w / 16w; 6w / 4w. Matched `target_negation` twin of `C08b` (`do not fall out` vs. `stay inside`), holding contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Lid sealing—not jar depth—retains marbles when inverted, even for a shallow sealed jar vs. a deep open jar.

### C08e (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `jar_depth_vs_lid_invert` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:16/16, T:4/4 | target_synonym=`synonym` | matched=`C08b`)

**Context1:** A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Context2:** A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.

**Target1:** The marbles remain inside.

**Target2:** The marbles spill out.

Review: 16w / 16w; 4w / 4w. Matched `target_synonym` twin of `C08b` (`remain inside` / `spill out` vs. `stay inside` / `fall out`), holding contexts fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Lid sealing—not jar depth—retains marbles when inverted, even for a shallow sealed jar vs. a deep open jar.

### C08f (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `tins_depth_lid_swap` | design=`role_swap__variable_swap` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:6/6 | target_polarity=`converse` | matched=`C08c`)

**Context1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.

**Context2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.

**Target1:** Nuts stay in the gold tin.

**Target2:** Nuts stay in the olive tin.

Review: 17w / 17w; 6w / 6w. Matched `target_polarity` twin of `C08c`, querying which tin retains nuts on identical contexts.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even when the open tin is deeper and the sealed tin is shallow, nuts spill only from the open tin.

### C08g (skill=`containment_cue_dissociation` | sub=`depth_vs_lid_alignment` | `tins_depth_lid_swap` | design=`role_swap__concept_swap` | ContextDiff=`variable swap` | TargetDiff=`concept swap` | manip=`role_swap` | dir=`forward` | words=C:17/17, T:6/6 | source=`C08c`)

**Context1:** Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.

**Context2:** Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.

**Target1:** Nuts spill from the olive tin.

**Target2:** Nuts stay in the olive tin.

Review: 17w / 17w; 6w / 6w. Matched `(ctx_wb, tgt_concept)` twin of `C08c`, holding `olive tin` fixed and flipping its outcome.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Even when the open tin is deeper and the sealed tin is shallow, nuts spill only from the open tin.

### C09a (skill=`containment_cue_dissociation` | sub=`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | design=`state_swap__concept_swap__aligned` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | cue_alignment=`aligned` | matched=`C09b`)

**Context1:** A ball sits inside a big solid-bottom bin on the floor. Leo lifts the bin straight up.

**Context2:** A ball sits inside a small bottomless bin on the floor. Leo lifts the bin straight up.

**Target1:** The ball rises too.

**Target2:** The ball stays down.

Review: 17w / 17w; 4w / 4w. Aligned half of matched 1-bin competing-cue pair (`big` agrees with `solid-bottom` / carrying).

**Diagnostics** · `property_dissociation` · `entailed` · `none` — A solid bottom—not overall bin size—determines whether lifting a bin carries the ball inside.

### C09b (skill=`containment_cue_dissociation` | sub=`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | synonym_predicate=`base` | cue_alignment=`conflicting` | matched=`C09d, C09a`)

**Context1:** A ball sits inside a small solid-bottom bin on the floor. Leo lifts the bin straight up.

**Context2:** A ball sits inside a big bottomless bin on the floor. Leo lifts the bin straight up.

**Target1:** The ball rises too.

**Target2:** The ball stays down.

Review: 17w / 17w; 4w / 4w. Conflicting twin of `C09a`: flips only `big` ↔ `small` (`small solid-bottom` carries; `big bottomless` leaves behind); paired with `C09d`.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — A solid bottom—not bin size—lifts the ball, even when the solid bin is small and the bottomless bin is big.

### C09c (skill=`containment_cue_dissociation` | sub=`size_vs_bottom_alignment` | `desk_box_vs_bowl_apple` | design=`state_swap__concept_swap` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/19, T:4/6)

**Context1:** An apple sits inside a small closed-bottom bowl on a desk. Mia lifts the bowl straight up.

**Context2:** An apple sits inside a big box missing its bottom on a desk. Mia lifts the box straight up.

**Target1:** The apple rises too.

**Target2:** The apple remains on the desk.

Review: 17w / 19w; 4w / 6w. Clean 1-object conflicting contrast in an office scene: the small closed-bottom bowl lifts the apple while the big box missing its bottom leaves it behind.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — A small closed-bottom bowl lifts the apple while a large open-bottom box leaves the apple on the desk.

### C09d (skill=`containment_cue_dissociation` | sub=`size_vs_bottom_alignment` | `bin_size_vs_bottom_lift` | design=`state_swap__concept_swap__conflicting` | ContextDiff=`antonym` | TargetDiff=`concept swap` | manip=`state_swap` | dir=`forward` | words=C:17/17, T:4/4 | synonym_predicate=`synonym` | matched=`C09b`)

**Context1:** A ball sits inside a small solid-bottom bin on the floor. Leo raises the bin straight up.

**Context2:** A ball sits inside a big open-bottom bin on the floor. Leo raises the bin straight up.

**Target1:** The ball rises too.

**Target2:** The ball stays down.

Review: 17w / 17w; 4w / 4w. Matched `context_synonym` twin of `C09b` (`raises` / `open-bottom` vs. `lifts` / `bottomless`), holding targets fixed.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — A solid bottom—not bin size—lifts the ball, even when the solid bin is small and the bottomless bin is big.

### C02f_rev (skill=`enclosure_and_transport` | sub=`solid_bottom_vs_open_tube` | `desk_sleeve_mug_button_bead_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:18/18, T:8/8 | target_clause_order=`reversed` | matched=`C02f` | source=`C02f`)

**Context1:** On a desk, an open-ended sleeve surrounds the bead; a closed-bottom mug holds the button. Ana lifts both.

**Context2:** On a desk, an open-ended sleeve surrounds the button; a closed-bottom mug holds the bead. Ana lifts both.

**Target1:** The bead stays down while the button rises.

**Target2:** The button stays down while the bead rises.

Review: Same outcomes as C02f, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — Lifting both containers raises only the item in the closed-bottom mug while the item inside the open-ended sleeve stays down.

### C04h_rev (skill=`retention_and_release` | sub=`lidded_vs_open_inversion` | `jars_soup_tea_inversion_swap` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:16/16, T:9/9 | target_clause_order=`reversed` | matched=`C04h` | source=`C04h`)

**Context1:** Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.

**Context2:** Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.

**Target1:** The soup remains inside while the tea pours out.

**Target2:** The tea remains inside while the soup pours out.

Review: Same outcomes as C04h, with the second clause first in both targets.

**Diagnostics** · `physical_relation` · `entailed` · `none` — When two jars are turned mouth down, the open jar pours out while the sealed jar retains its liquid.

### C07a_rev (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | clause_order=`distractor_first` | target_clause_order=`reversed` | matched=`C07d_rev, C07a` | source=`C07a`)

**Context1:** The steel coin sits hidden behind a box; the brass coin lies inside the box. Mia picks up the box.

**Context2:** The brass coin sits hidden behind a box; the steel coin lies inside the box. Mia picks up the box.

**Target1:** The steel coin is left behind while the brass coin rises.

**Target2:** The brass coin is left behind while the steel coin rises.

Review: Same outcomes as C07a, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the coin enclosed inside the box rises when the box is picked up; the coin merely hidden behind it stays down.

### C07d_rev (skill=`containment_cue_dissociation` | sub=`enclosure_vs_occlusion_proximity` | `box_inside_vs_behind_coins` | design=`role_swap__variable_swap__exact` | ContextDiff=`variable swap` | TargetDiff=`variable swap` | manip=`role_swap` | dir=`forward` | words=C:20/20, T:11/11 | clause_order=`primary_first` | target_clause_order=`reversed` | matched=`C07a_rev, C07d` | source=`C07d`)

**Context1:** The brass coin lies inside a box; the steel coin sits hidden behind the box. Mia picks up the box.

**Context2:** The steel coin lies inside a box; the brass coin sits hidden behind the box. Mia picks up the box.

**Target1:** The steel coin is left behind while the brass coin rises.

**Target2:** The brass coin is left behind while the steel coin rises.

Review: Same outcomes as C07d, with the second clause first in both targets.

**Diagnostics** · `property_dissociation` · `entailed` · `crossed_dimensions` — Only the coin enclosed inside the box rises when the box is picked up; the coin merely hidden behind it stays down.
