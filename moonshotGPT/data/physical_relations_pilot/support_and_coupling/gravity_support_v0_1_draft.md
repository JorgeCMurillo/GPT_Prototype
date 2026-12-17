# Gravity support family draft — v0.1 (53 pairs)

Unscored design draft for `gravity_support`, one of four planned families in the `support_and_coupling` category (`gravity_support`, `stability_and_balance`, `attachment_and_contact`, `containment_transport`).

- **Weighting:** `category (support_and_coupling) → family (gravity_support, 1/4) → skill_id (1/3 each) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step unattached gravitational support—directional bottom-up dependency, valid support geometries and props, and load-bearing support dissociated from mere contact, air gaps, or distractor weight. Zero fasteners (fastened coupling lives in `attachment_and_contact`); zero multi-hop stack transitivity; zero ambiguous bare `"loose"`; includes explicit context-negation and matched target-negation controls.
- **Deferred boundary note:** Necessary vs. redundant centered support under a plank (`center stool` vs. `end stools only`) is deferred to `stability_and_balance`.
- **Length caps:** Contexts `<= 20` words (all authored items 15–20w, `|C1 - C2| <= 2`); targets `<= 12` words (all 4–10w, `|T1 - T2| <= 2`).
- **Inventory:** 3 skills, 8 balanced sub-scenarios (`subscenario_id`), 53 minimal pairs (22 core + 31 linguistic/negation/target controls across `context_voice`, `clause_order`, `synonym_predicate`, `context_synonym`, `target_synonym`, `context_negation`, `target_negation`, `target_polarity`, `tense`, and `exact_target_swap`).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Sub-scenario share of skill | IDs | Pairs |
| --- | --- | ---: | --- | ---: |
| `bottom_up_support` | `level_lift_coupling`, `tilt_asymmetry` | 1/2 each | `G01a–G02e` | 14 |
| `support_geometry_and_props` | `top_vs_non_supporting_contact`, `leaning_and_propped_support`, `bridge_end_support` | 1/3 each | `G03a–G05e` | 21 |
| `contact_vs_support_dissociation` | `under_support_vs_side_touch`, `underneath_gap_vs_support`, `support_vs_weight_alignment` | 1/3 each | `G06a–G08e` | 18 |
| **Total** | **8 sub-scenarios** | | | **53** |

---

## Skill 1: `bottom_up_support` (`G01a–G02e`, 2 sub-scenarios, 14 pairs)

### Sub-scenario 1.1: `level_lift_coupling` (9 pairs)

### G01a (`level_lift_coupling` | `books_lift_role_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=G01d`)
- **C1:** Sam sets the red book on the blue book, then lifts the blue book level.
- **C2:** Sam sets the blue book on the red book, then lifts the blue book level.
- **T1:** The red book rises too.
- **T2:** The red book stays down.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); `sets` guarantees unattached; `level` prevents tipping; active baseline paired with `G01d`.

### G01b (`level_lift_coupling` | `mug_tray_action_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `context_voice=active` | `matched=G01g`)
- **C1:** Ana sets a mug on a tray on the counter, then raises the tray level.
- **C2:** Ana sets a mug on a tray on the counter, then raises the mug straight up.
- **T1:** Both the mug and tray rise.
- **T2:** The tray stays on the counter.
- **Notes:** 15w / 16w; 6w / 6w. Fixed everyday kitchen scene, action-target swap; penalizes lexical-recency shortcut on `tray`; active baseline paired with `G01g`.

### G01c (`level_lift_coupling` | `books_lift_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `target_polarity=top` | `matched=G01h`)
- **C1:** The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.
- **C2:** The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.
- **T1:** The blue book rested on the red book.
- **T2:** The red book rested on the blue book.
- **Notes:** 20w / 20w; 8w / 8w. Reverse diagnostic; exact word-bag swap in both contexts and targets; paired with `G01h`.

### G01d (`level_lift_coupling` | `books_lift_role_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=G01a`)
- **C1:** The red book is set on the blue book by Sam, then the blue book is lifted level.
- **C2:** The blue book is set on the red book by Sam, then the blue book is lifted level.
- **T1:** The red book rises too.
- **T2:** The red book stays down.
- **Notes:** 18w / 18w; 5w / 5w. Matched passive-voice twin of `G01a`, holding targets and exact `red` ↔ `blue` word-bag swap fixed.

### G01e (`level_lift_coupling` | `books_lift_reverse` | `outcome_negation__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** Two books sit stacked, unattached. When Eli lifts the blue book level, the red book rises too.
- **C2:** Two books sit stacked, unattached. When Eli lifts the blue book level, the red book does not rise.
- **T1:** The red book rested on the blue book.
- **T2:** The blue book rested on the red book.
- **Notes:** 17w / 18w; 8w / 8w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`) and affirmative variable-swap targets.

### G01f (`level_lift_coupling` | `toolbox_crate_carry_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `tense=present` | `matched=G01i`)
- **C1:** Ben sets a toolbox flat on a crate, then carries the crate level down the hall.
- **C2:** Ben sets a toolbox flat on a crate, then carries the toolbox off down the hall.
- **T1:** Both the toolbox and crate travel along.
- **T2:** The crate remains behind where it sat.
- **Notes:** 16w / 16w; 7w / 7w. Everyday carrying action (`carries` + `travel along` / `remains behind`) diversifying verbs away from `lifts`/`stays`; present-tense baseline paired with `G01i`.

### G01g (`level_lift_coupling` | `mug_tray_action_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `control=context_voice` | `context_voice=passive` | `matched=G01b`)
- **C1:** A mug is set on a tray on the counter by Ana, then the tray is raised level.
- **C2:** A mug is set on a tray on the counter by Ana, then the mug is raised straight up.
- **T1:** Both the mug and tray rise.
- **T2:** The tray stays on the counter.
- **Notes:** 18w / 19w; 6w / 6w. Matched passive-voice twin of `G01b`, holding targets fixed on a distinct kitchen scene.

### G01h (`level_lift_coupling` | `books_lift_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=target_polarity` | `target_polarity=bottom` | `matched=G01c`)
- **C1:** The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.
- **C2:** The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.
- **T1:** The red book sat beneath the blue book.
- **T2:** The blue book sat beneath the red book.
- **Notes:** 20w / 20w; 8w / 8w. Matched `target_polarity` twin of `G01c`, querying the bottom/supporting book on identical contexts.

### G01i (`level_lift_coupling` | `toolbox_crate_carry_swap` | `action_swap__concept_swap` | `forward` | `physical_relation` | `control=tense` | `tense=past` | `matched=G01f`)
- **C1:** Ben set a toolbox flat on a crate, then carried the crate level down the hall.
- **C2:** Ben set a toolbox flat on a crate, then carried the toolbox off down the hall.
- **T1:** Both the toolbox and crate traveled along.
- **T2:** The crate remained behind where it sat.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense narrative twin of `G01f`.

### Sub-scenario 1.2: `tilt_asymmetry` (5 pairs)

### G02a (`tilt_asymmetry` | `trays_tilt_role_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=G02d`)
- **C1:** Lee stacks two smooth, flat trays, brass on steel, then tilts the steel tray steeply.
- **C2:** Lee stacks two smooth, flat trays, steel on brass, then tilts the steel tray steeply.
- **T1:** The brass tray slides off.
- **T2:** The brass tray stays in place.
- **Notes:** 15w / 15w; 5w / 6w. Exact word-bag swap (`brass` ↔ `steel`); affirmative-target baseline paired with `G02d`.

### G02b (`tilt_asymmetry` | `trays_tilt_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `target_polarity=top` | `matched=G02e`)
- **C1:** Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray slides off.
- **C2:** Two smooth, flat trays are stacked. Lee tilts the steel tray steeply. The brass tray slides off.
- **T1:** The steel tray rested on the brass tray.
- **T2:** The brass tray rested on the steel tray.
- **Notes:** 17w / 17w; 8w / 8w. Reverse diagnostic on tilting; exact word-bag swap in both contexts and targets; paired with `G02e`.

### G02c (`tilt_asymmetry` | `trays_tilt_reverse` | `outcome_negation__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray slides off.
- **C2:** Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray does not slide.
- **T1:** The steel tray rested on the brass tray.
- **T2:** The brass tray rested on the steel tray.
- **Notes:** 17w / 18w; 8w / 8w. Reverse diagnostic with explicit context negation (`slides off` ↔ `does not slide`) and exact 2-entity word-bag targets.

### G02d (`tilt_asymmetry` | `trays_tilt_role_swap` | `role_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=G02a`)
- **C1:** Lee stacks two smooth, flat trays, brass on steel, then tilts the steel tray steeply.
- **C2:** Lee stacks two smooth, flat trays, steel on brass, then tilts the steel tray steeply.
- **T1:** The brass tray slides off.
- **T2:** The brass tray does not slide off.
- **Notes:** 15w / 15w; 5w / 7w. Matched `target_negation` twin of `G02a` (`does not slide off` vs. `stays in place`), holding contexts fixed.

### G02e (`tilt_asymmetry` | `trays_tilt_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=target_polarity` | `target_polarity=bottom` | `matched=G02b`)
- **C1:** Two smooth, flat trays are stacked. Lee tilts the brass tray steeply. The steel tray slides off.
- **C2:** Two smooth, flat trays are stacked. Lee tilts the steel tray steeply. The brass tray slides off.
- **T1:** The brass tray sat under the steel tray.
- **T2:** The steel tray sat under the brass tray.
- **Notes:** 17w / 17w; 8w / 8w. Matched `target_polarity` twin of `G02b`, querying the bottom/supporting tray on identical contexts.

---

## Skill 2: `support_geometry_and_props` (`G03a–G05e`, 3 sub-scenarios, 21 pairs)

### Sub-scenario 2.1: `top_vs_non_supporting_contact` (7 pairs)

### G03a (`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | `contact_type_swap__concept_swap` | `forward` | `physical_relation` | `matched=G03c,G03g`)
- **C1:** High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.
- **C2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.
- **T1:** The block stays in place.
- **T2:** The block falls to the ground.
- **Notes:** 17w / 19w; 5w / 6w. Baillargeon top-vs-side support boundary; `High off the ground` rules out base support and `flat-topped` guarantees a valid top resting surface; exact 2×2 counterpart to `attachment_against_gravity` (`A08a`); paired with `G03c` and `G03g`.

### G03b (`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | `contact_type_swap__concept_swap` | `forward` | `physical_relation` | `target_form=affirmative` | `matched=G03e`)
- **C1:** Ben places a brick flat on a stool, then takes his hand off the brick.
- **C2:** Ben holds a brick in midair above a stool, then takes his hand off the brick.
- **T1:** The brick stays put.
- **T2:** The brick drops down.
- **Notes:** 15w / 16w; 4w / 4w. Direct contact underneath vs. empty air gap; explicit agent and released object; affirmative-target baseline paired with `G03e`.

### G03c (`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | `contact_type_swap__concept_swap` | `forward` | `physical_relation` | `control=synonym_predicate` | `matched=G03a`)
- **C1:** High off the ground, Eva sets a wooden block on top of a flat-topped post, then releases the block.
- **C2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.
- **T1:** The block stays in place.
- **T2:** The block falls to the ground.
- **Notes:** 19w / 19w; 5w / 6w. Matched `synonym_predicate` twin of `G03a` isolating high-frequency `on top of` vs. `atop`.

### G03d (`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | `negation__concept_swap` | `forward` | `physical_relation` | `control=context_negation`)
- **C1:** Ben holds a brick right above a stool, touching its top, then releases the brick.
- **C2:** Ben holds a brick right above a stool, not touching its top, then releases the brick.
- **T1:** The brick stays put.
- **T2:** The brick drops down.
- **Notes:** 15w / 16w; 4w / 4w. Explicit 1-word context negation (`touching` ↔ `not touching`) testing bag-of-words shortcuts with affirmative targets.

### G03e (`top_vs_non_supporting_contact` | `stool_contact_vs_air_gap` | `contact_type_swap__target_negation` | `forward` | `physical_relation` | `control=target_negation` | `target_form=negated` | `matched=G03b`)
- **C1:** Ben places a brick flat on a stool, then takes his hand off the brick.
- **C2:** Ben holds a brick in midair above a stool, then takes his hand off the brick.
- **T1:** The brick does not drop.
- **T2:** The brick drops down.
- **Notes:** 15w / 16w; 5w / 4w. Matched `target_negation` twin of `G03b` (`does not drop` vs. `stays put`), holding contexts fixed.

### G03f (`top_vs_non_supporting_contact` | `shelf_wall_mug_jar_swap` | `role_swap__variable_swap` | `forward` | `physical_relation`)
- **C1:** Eva sets the mug atop a high shelf, holds the jar high against a smooth wall, and releases both.
- **C2:** Eva sets the jar atop a high shelf, holds the mug high against a smooth wall, and releases both.
- **T1:** The mug stays up while the jar drops down.
- **T2:** The jar stays up while the mug drops down.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag swap (`mug` ↔ `jar`) in both contexts and 2-entity targets; closes the context word-bag gap in `top_vs_non_supporting_contact`.

### G03g (`top_vs_non_supporting_contact` | `post_top_vs_smooth_side` | `contact_type_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=G03a`)
- **C1:** High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.
- **C2:** High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.
- **T1:** The block holds steady on top.
- **T2:** The block tumbles to the ground.
- **Notes:** 17w / 19w; 6w / 6w. Matched `target_synonym` twin of `G03a` (`holds steady` / `tumbles` vs. `stays in place` / `falls`).

### Sub-scenario 2.2: `leaning_and_propped_support` (9 pairs)

### G04a (`leaning_and_propped_support` | `leaning_broomstick_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=support_first` | `matched=G04e,G04h`)
- **C1:** A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.
- **C2:** A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.
- **T1:** The broomstick falls over.
- **T2:** The broomstick stays leaning.
- **Notes:** 19w / 19w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); `only against` + `sits apart` prevents leaning on both chairs; paired with `G04e` and `G04h`.

### G04b (`leaning_and_propped_support` | `leaning_ladder_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** Walnut and birch crates sit apart; a ladder leans on one. Pulling the walnut crate away makes the ladder fall.
- **C2:** Walnut and birch crates sit apart; a ladder leans on one. Pulling the birch crate away makes the ladder fall.
- **T1:** The ladder leaned against the walnut crate.
- **T2:** The ladder leaned against the birch crate.
- **Notes:** 20w / 20w; 7w / 7w. Reverse diagnostic; `sit apart` + `Pulling ... away` rules out bumping the ladder over; single-entity swap (`walnut` ↔ `birch`) in contexts and targets.

### G04c (`leaning_and_propped_support` | `trunk_lid_prop_stick` | `action_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `target_form=affirmative` | `matched=G04d,G04g`)
- **C1:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.
- **C2:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.
- **T1:** The trunk lid drops shut.
- **T2:** The trunk lid stays open.
- **Notes:** 17w / 17w; 5w / 5w. Distractor-first baseline clause order (`brush` before `stick`); `alone` rules out spring hinges or backup props; paired with `G04d` and `G04g`.

### G04d (`leaning_and_propped_support` | `trunk_lid_prop_stick` | `action_swap__concept_swap` | `forward` | `physical_relation` | `control=synonym_predicate` | `clause_order=distractor_first` | `matched=G04c`)
- **C1:** A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the stick.
- **C2:** A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the brush.
- **T1:** The trunk lid drops shut.
- **T2:** The trunk lid stays open.
- **Notes:** 17w / 17w; 5w / 5w. Matched `synonym_predicate` twin of `G04c` isolating `holds ... open` vs. `props ... open`.

### G04e (`leaning_and_propped_support` | `leaning_broomstick_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `control=clause_order` | `clause_order=distractor_first` | `matched=G04a`)
- **C1:** The pine chair sits apart; a broomstick leans only against the oak chair. Lee pulls the oak chair away.
- **C2:** The oak chair sits apart; a broomstick leans only against the pine chair. Lee pulls the oak chair away.
- **T1:** The broomstick falls over.
- **T2:** The broomstick stays leaning.
- **Notes:** 19w / 19w; 4w / 4w. Matched `clause_order` twin of `G04a`, placing the non-supporting chair clause first with identical word bag and targets.

### G04f (`leaning_and_propped_support` | `hatch_brace_slide_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `tense=present` | `matched=G04i`)
- **C1:** The maple brace lies nearby; the cedar brace alone props the heavy hatch open. Nia slides the cedar brace out.
- **C2:** The cedar brace lies nearby; the maple brace alone props the heavy hatch open. Nia slides the cedar brace out.
- **T1:** The heavy hatch slams shut.
- **T2:** The heavy hatch remains open.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (`cedar` ↔ `maple`); distractor-first clause order with fresh verbs (`lies`, `slides ... out`, `slams shut`, `remains open`); present-tense baseline paired with `G04i`.

### G04g (`leaning_and_propped_support` | `trunk_lid_prop_stick` | `action_swap__target_negation` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=target_negation` | `target_form=negated` | `matched=G04c`)
- **C1:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.
- **C2:** A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.
- **T1:** The trunk lid drops shut.
- **T2:** The trunk lid does not drop shut.
- **Notes:** 17w / 17w; 5w / 7w. Matched `target_negation` twin of `G04c` (`does not drop shut` vs. `stays open`), holding contexts fixed.

### G04h (`leaning_and_propped_support` | `leaning_broomstick_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=support_first` | `control=target_synonym` | `matched=G04a`)
- **C1:** A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.
- **C2:** A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.
- **T1:** The broomstick topples over.
- **T2:** The broomstick remains leaning.
- **Notes:** 19w / 19w; 4w / 4w. Matched `target_synonym` twin of `G04a` (`topples over` / `remains leaning` vs. `falls over` / `stays leaning`), holding contexts fixed.

### G04i (`leaning_and_propped_support` | `hatch_brace_slide_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=tense` | `tense=past` | `matched=G04f`)
- **C1:** The maple brace lay nearby; the cedar brace alone propped the heavy hatch open. Nia slid the cedar brace out.
- **C2:** The cedar brace lay nearby; the maple brace alone propped the heavy hatch open. Nia slid the cedar brace out.
- **T1:** The heavy hatch slammed shut.
- **T2:** The heavy hatch remained open.
- **Notes:** 20w / 20w; 5w / 5w. Matched past-tense narrative twin of `G04f`, preserving exact `cedar` ↔ `maple` word-bag swap.

### Sub-scenario 2.3: `bridge_end_support` (5 pairs)

### G05a (`bridge_end_support` | `plank_bridge_end_swap` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `context_voice=active` | `target_polarity=drops` | `matched=G05c,G05d,G05e`)
- **C1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.
- **C2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.
- **T1:** The plank's left end drops.
- **T2:** The plank's right end drops.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`tan` ↔ `gray`); `uniform` ensures center of mass falls past the remaining end block; `removes` avoids horizontal-drag ambiguity; paired with `G05c`, `G05d`, and `G05e`.

### G05b (`bridge_end_support` | `plank_bridge_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** A uniform plank spans the tan and gray blocks. Removing the tan block drops the left end.
- **C2:** A uniform plank spans the tan and gray blocks. Removing the gray block drops the left end.
- **T1:** The left end rested on the tan block.
- **T2:** The left end rested on the gray block.
- **Notes:** 17w / 17w; 8w / 8w. Reverse diagnostic on bridged end supports; single-entity swap (`tan` ↔ `gray`) in contexts and targets.

### G05c (`bridge_end_support` | `plank_bridge_end_swap` | `role_swap__exact_target_swap` | `forward` | `geometric_reasoning` | `matched=G05a`)
- **C1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.
- **C2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.
- **T1:** The left end drops while the right end stays supported.
- **T2:** The right end drops while the left end stays supported.
- **Notes:** 18w / 18w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G05a` (`left` ↔ `right`), holding contexts fixed.

### G05d (`bridge_end_support` | `plank_bridge_end_swap` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=context_voice` | `context_voice=passive` | `matched=G05a`)
- **C1:** A uniform plank rests across two blocks: left on tan, right on gray. The tan block is removed by Mia.
- **C2:** A uniform plank rests across two blocks: left on gray, right on tan. The tan block is removed by Mia.
- **T1:** The plank's left end drops.
- **T2:** The plank's right end drops.
- **Notes:** 20w / 20w; 5w / 5w. Matched passive-voice twin of `G05a`, holding targets and exact `tan` ↔ `gray` word-bag swap fixed.

### G05e (`bridge_end_support` | `plank_bridge_end_swap` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=target_polarity` | `target_polarity=supported` | `matched=G05a`)
- **C1:** A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.
- **C2:** A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.
- **T1:** The plank's right end stays supported.
- **T2:** The plank's left end stays supported.
- **Notes:** 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `G05a`, querying which end stays supported on identical contexts.

---

## Skill 3: `contact_vs_support_dissociation` (`G06a–G08e`, 3 sub-scenarios, 18 pairs)

### Sub-scenario 3.1: `under_support_vs_side_touch` (8 pairs)

### G06a (`under_support_vs_side_touch` | `brick_support_vs_side_touch` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `target_form=affirmative` | `matched=G06d,G06f`)
- **C1:** A brick rests flat on the box, touching the side of the step. Sam removes the box.
- **C2:** A brick rests flat on the step, touching the side of the box. Sam removes the box.
- **T1:** The brick drops down.
- **T2:** The brick stays put.
- **Notes:** 17w / 17w; 4w / 4w. The box and step swap roles. Only the support underneath holds the brick up. Paired with `G06d` and `G06f`.

### G06b (`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `target_polarity=removed` | `matched=G06c,G06e,G06h`)
- **C1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.
- **C2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.
- **T1:** The oak block was removed.
- **T2:** The slate block was removed.
- **Notes:** 20w / 20w; 5w / 5w. Reverse diagnostic; exact word-bag swap (`oak` ↔ `slate`) in contexts with single-entity swap targets; paired with `G06c`, `G06e`, and `G06h`.

### G06c (`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact` | `control=clause_order` | `clause_order=distractor_first` | `matched=G06b`)
- **C1:** Touching the slate block's smooth side, a kettle sits unattached on the oak block. Removing one block drops the kettle.
- **C2:** Touching the oak block's smooth side, a kettle sits unattached on the slate block. Removing one block drops the kettle.
- **T1:** The oak block was removed.
- **T2:** The slate block was removed.
- **Notes:** 20w / 20w; 5w / 5w. Matched `clause_order` twin of `G06b`, placing side contact first with identical word bag and targets.

### G06d (`under_support_vs_side_touch` | `brick_support_vs_side_touch` | `role_swap__target_negation` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `control=target_negation` | `target_form=negated` | `matched=G06a`)
- **C1:** A brick rests flat on the box, touching the side of the step. Sam removes the box.
- **C2:** A brick rests flat on the step, touching the side of the box. Sam removes the box.
- **T1:** The brick drops down.
- **T2:** The brick does not drop.
- **Notes:** 17w / 17w; 4w / 5w. Matched `target_negation` twin of `G06a` (`does not drop` vs. `stays put`), holding contexts fixed.

### G06e (`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | `role_swap__exact_target_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `matched=G06b`)
- **C1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.
- **C2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.
- **T1:** The oak block was removed while the slate block stayed.
- **T2:** The slate block was removed while the oak block stayed.
- **Notes:** 20w / 20w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G06b` (`oak` ↔ `slate`), holding contexts fixed.

### G06f (`under_support_vs_side_touch` | `brick_support_vs_side_touch` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `control=context_synonym` | `matched=G06a`)
- **C1:** A brick rests flat on the box, touching the side of the step. Sam pulls the box clear.
- **C2:** A brick rests flat on the step, touching the side of the box. Sam pulls the box clear.
- **T1:** The brick drops down.
- **T2:** The brick stays put.
- **Notes:** 18w / 18w; 4w / 4w. Matched `context_synonym` twin of `G06a`. Sam pulls the box clear in both cases. Only its role changes.

### G06g (`under_support_vs_side_touch` | `pot_stool_crate_negation` | `outcome_negation__variable_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact` | `control=context_negation`)
- **C1:** A pot rests on the stool or crate, touching the other's side. Removing the stool drops the pot.
- **C2:** A pot rests on the stool or crate, touching the other's side. Removing the stool does not drop the pot.
- **T1:** The pot rested on the stool.
- **T2:** The pot rested on the crate.
- **Notes:** 18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`drops` ↔ `does not drop`) on a distinct competing-contact kitchen scene.

### G06h (`under_support_vs_side_touch` | `kettle_support_vs_side_touch_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `cue_design=competing_contact` | `clause_order=support_first` | `control=target_polarity` | `target_polarity=stayed` | `matched=G06b`)
- **C1:** A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.
- **C2:** A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.
- **T1:** The slate block was left behind.
- **T2:** The oak block was left behind.
- **Notes:** 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `G06b`, querying which block remained in place on identical contexts.

### Sub-scenario 3.2: `underneath_gap_vs_support` (5 pairs)

### G07a (`underneath_gap_vs_support` | `board_clearing_short_box` | `action_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `context_voice=active` | `matched=G07c,G07d`)
- **C1:** A uniform board spans two stools, clearing a short box below. Dan removes one stool.
- **C2:** A uniform board spans two stools, clearing a short box below. Dan removes the short box.
- **T1:** The board drops down.
- **T2:** The board stays level.
- **Notes:** 15w / 16w; 4w / 4w. Crosses `"below"` against actual load-bearing contact (`clearing` establishes an air gap above the short box); active baseline paired with `G07c` and `G07d`.

### G07b (`underneath_gap_vs_support` | `shelf_clearing_crate_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `matched=G07e`)
- **C1:** Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.
- **C2:** Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.
- **T1:** The shelf drops down.
- **T2:** The shelf stays level.
- **Notes:** 20w / 20w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); distractor-first baseline clause order crossing `"below"` against load-bearing support in a workshop scene; paired with `G07e`.

### G07c (`underneath_gap_vs_support` | `board_clearing_short_box` | `action_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `control=context_voice` | `context_voice=passive` | `matched=G07a`)
- **C1:** A uniform board spans two stools, clearing a short box below. One stool is removed by Dan.
- **C2:** A uniform board spans two stools, clearing a short box below. The short box is removed by Dan.
- **T1:** The board drops down.
- **T2:** The board stays level.
- **Notes:** 17w / 18w; 4w / 4w. Matched passive-voice twin of `G07a`, holding targets fixed.

### G07d (`underneath_gap_vs_support` | `board_clearing_short_box` | `action_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `control=synonym_predicate` | `matched=G07a`)
- **C1:** A uniform board spans two stools, with a gap above a short box. Dan removes one stool.
- **C2:** A uniform board spans two stools, with a gap above a short box. Dan removes the short box.
- **T1:** The board drops down.
- **T2:** The board stays level.
- **Notes:** 17w / 18w; 4w / 4w. Matched `synonym_predicate` twin of `G07a` isolating explicit `with a gap above` vs. `clearing ... below`.

### G07e (`underneath_gap_vs_support` | `shelf_clearing_crate_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=competing_contact` | `clause_order=distractor_first` | `control=target_synonym` | `matched=G07b`)
- **C1:** Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.
- **C2:** Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.
- **T1:** The shelf tips downward.
- **T2:** The shelf remains level.
- **Notes:** 20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G07b` (`tips downward` / `remains level` vs. `drops down` / `stays level`), holding contexts fixed.

### Sub-scenario 3.3: `support_vs_weight_alignment` (5 pairs)

### G08a (`support_vs_weight_alignment` | `vase_heavy_light_support` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=aligned` | `clause_order=support_first` | `matched=G08b,G08c,G08d`)
- **C1:** Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.
- **C2:** Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.
- **T1:** The vase drops down.
- **T2:** The vase stays put.
- **Notes:** 20w / 20w; 4w / 4w. Aligned half of matched competing-cue pair (the heavier box is the actual supporter; weight-neutral `olive`/`gold` colors keep both aligned and conflicting geometries valid); paired with `G08b` and `G08c`.

### G08b (`support_vs_weight_alignment` | `vase_heavy_light_support` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=conflicting` | `clause_order=support_first` | `matched=G08a,G08e`)
- **C1:** Eva sets a vase on the light olive box, touching the heavy gold box's side. She removes the olive box.
- **C2:** Eva sets a vase on the light gold box, touching the heavy olive box's side. She removes the olive box.
- **T1:** The vase drops down.
- **T2:** The vase stays put.
- **Notes:** 20w / 20w; 4w / 4w. Conflicting twin of `G08a`: flips only `heavy` ↔ `light` across the identical word bag and targets.

### G08c (`support_vs_weight_alignment` | `vase_heavy_light_support` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=aligned` | `control=target_synonym` | `matched=G08a`)
- **C1:** Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.
- **C2:** Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.
- **T1:** The vase tumbles down.
- **T2:** The vase remains steady.
- **Notes:** 20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G08a` (`tumbles down` / `remains steady` vs. `drops down` / `stays put`), holding contexts fixed.

### G08d (`support_vs_weight_alignment` | `vase_heavy_light_support` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=aligned` | `control=clause_order` | `clause_order=distractor_first` | `matched=G08a,G08e`)
- **C1:** Eva sets a vase, touching the light gold box's side, on the heavy olive box. She removes the olive box.
- **C2:** Eva sets a vase, touching the light olive box's side, on the heavy gold box. She removes the olive box.
- **T1:** The vase drops down.
- **T2:** The vase stays put.
- **Notes:** 20w / 20w; 4w / 4w. The side contact comes first. The heavy box supports the vase as in `G08a`. Eva removes the olive box in both contexts.

### G08e (`support_vs_weight_alignment` | `vase_heavy_light_support` | `role_swap__concept_swap` | `forward` | `physical_relation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=clause_order` | `clause_order=distractor_first` | `matched=G08b,G08d`)
- **C1:** Eva sets a vase, touching the heavy gold box's side, on the light olive box. She removes the olive box.
- **C2:** Eva sets a vase, touching the heavy olive box's side, on the light gold box. She removes the olive box.
- **T1:** The vase drops down.
- **T2:** The vase stays put.
- **Notes:** 20w / 20w; 4w / 4w. The side contact comes first. The light box supports the vase as in `G08b`. Only heavy and light trade places relative to `G08d`.
