# Gravity and slopes family draft — v0.2 (160 pairs: 81 core + 79 matched controls)

Unscored design draft for `gravity_and_slopes`, Family 1 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`).

- **Weighting:** `domain (physical_dynamics) → family (gravity_and_slopes) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **gravity-driven vertical motion, smooth-slope motion, incline geometry, 2D edge trajectories/settling, and gravity cue dissociations** for compact dense objects, free-rolling items, and uncontained liquids in calm air across five everyday settings (`nature`, `household`, `street_transit`, `playground_sport`, `workshop_shipping`).
- **Explicit boundary exclusions:**
  - **No static support, stacking, tipping, or overhang stability** → covered in `physical_relations_pilot` (`gravity_support`, `stability_and_balance`).
  - **No surface-roughness, grip, or static-friction slip contrasts on slopes** → covered in `physical_interactions_pilot` (`friction`); all slopes here use uniform smooth surfaces.
  - **No flat-surface external pushes/pulls or pairwise contact impacts** → covered in `physical_interactions_pilot` (`applied_forces`, `collisions_and_reciprocity`).
  - **No floating/sinking or air-drag/gliding contrasts** → deferred to Families 2 (`buoyancy_and_density`) and 3 (`fluid_drag_and_lift`); falling items here use compact dense objects over everyday heights where air drag is negligible.
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`.
- **Scene minimalism & length caps:** Core baselines and `reverse_diagnostic`s use **1 object + 1 environment** (at most 1 actor, no extra props); a 2nd entity is added only for exact word-bag `role_swap__variable_swap` binding controls and Skill 5 `cue_alignment` dissociations. Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/textbook jargon; never call color-differentiated pairs `"identical"`; 1-step; see the separate physical determinacy review.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with exact word-bag `role_swap__variable_swap` binding controls, `reverse_diagnostic` pairs, `cue_alignment` dissociation grids, and a symmetric 13-control-per-skill linguistic control grid.

In addition to the 65 base controls, Skill 5 includes 14 matched variants for the crossed comparisons. See the domain README for scoring.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `free_fall_and_vertical_motion` | `downward_fall_acceleration`, `upward_throw_deceleration_and_return`, `drop_height_and_impact_speed`, `reverse_vertical_motion_inference` | Drafted | `GS01a–GS04h` | 30 (17 core + 13 ctrl) |
| `slope_direction_and_gravity` | `downhill_onset_vs_level`, `rolling_downhill_vs_uphill`, `tilt_direction_and_roll`, `reverse_slope_direction_inference` | Drafted | `GS05a–GS08g` | 29 (16 core + 13 ctrl) |
| `slope_steepness_and_height` | `steepness_and_acceleration`, `starting_height_and_bottom_speed`, `uphill_steepness_and_climb`, `reverse_steepness_or_height_inference` | Drafted | `GS09a–GS12g` | 29 (16 core + 13 ctrl) |
| `launch_and_falling_trajectories` | `curved_drop_off_edge`, `horizontal_speed_and_range`, `gravity_settling_low_point`, `reverse_launch_speed_inference` | Drafted | `GS13a–GS16g` | 29 (16 core + 13 ctrl) |
| `gravity_and_slopes_dissociation` | `weight_vs_drop_height`, `weight_vs_slope_steepness`, `motion_direction_vs_gravity_direction`, `height_speed_vs_arrival_time` | Drafted | `GS17a–GS20p` | 43 (16 core + 27 ctrl) |
| **Total** | **20 sub-scenarios** | **Drafted** | **`GS01a–GS20p`** | **160 (81 core + 79 ctrl)** |

## Base linguistic and wording controls (65 pairs; exact symmetric 13-control grid per skill)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `weight_vs_drop_height`):**
  - Aligned, winning stone first: `GS17a` | Aligned, winning stone second: `GS17e`
  - Conflicting, winning stone first: `GS17b` | Conflicting, winning stone second: `GS17f`
- **`cue_alignment` (`aligned` ↔ `conflicting` on identical targets or identical contexts):** `GS18a↔GS18b` (`weight_vs_slope_steepness`), `GS19a↔GS19b` (`motion_direction_vs_gravity_direction`), `GS20a↔GS20b` (`height_speed_vs_arrival_time`)
- **`mention_order` / `clause_order` (10 matched pairs, 2 per skill):** `GS01d↔GS01e`, `GS04d↔GS04f`, `GS05d↔GS05e`, `GS06d↔GS06e`, `GS09d↔GS09e`, `GS10d↔GS10e`, `GS14d↔GS14e`, `GS16c↔GS16e`, `GS17a↔GS17e`, `GS17b↔GS17f`
- **`target_polarity` (`primary` ↔ `converse`, 10 matched pairs, 2 per skill):** `GS02d↔GS02e`, `GS04e↔GS04g`, `GS06d↔GS06f`, `GS08c↔GS08e`, `GS11d↔GS11e`, `GS12d↔GS12e`, `GS13d↔GS13e`, `GS16d↔GS16f`, `GS18b↔GS18e`, `GS19b↔GS19e`
- **`context_voice` (`active` ↔ `passive`, 5 matched pairs, 1 per skill):** `GS03a↔GS03e`, `GS05c↔GS05f`, `GS09a↔GS09f`, `GS13c↔GS13f`, `GS17d↔GS17g`
- **`synonym_predicate` (10 matched pairs, 2 per skill):** `GS02a↔GS02f`, `GS03b↔GS03f`, `GS05a↔GS05g`, `GS07b↔GS07e`, `GS09b↔GS09g`, `GS11a↔GS11f`, `GS14a↔GS14f`, `GS15a↔GS15e`, `GS17c↔GS17h`, `GS18c↔GS18f`
- **`target_synonym` (10 matched pairs, 2 per skill):** `GS01a↔GS01f`, `GS04a↔GS04h`, `GS06a↔GS06g`, `GS08a↔GS08f`, `GS10a↔GS10f`, `GS12b↔GS12f`, `GS14b↔GS14g`, `GS15c↔GS15f`, `GS19d↔GS19f`, `GS20d↔GS20e`
- **`target_form` (`affirmative` ↔ `negated`, 10 matched pairs, 2 per skill):** `GS02c↔GS02g`, `GS03c↔GS03g`, `GS05b↔GS05h`, `GS07c↔GS07f`, `GS09c↔GS09h`, `GS11b↔GS11g`, `GS14c↔GS14h`, `GS16a↔GS16g`, `GS18d↔GS18g`, `GS19c↔GS19g`
- **`tense` (`present` ↔ `past`, 10 matched pairs, 2 per skill):** `GS01b↔GS01g`, `GS03a↔GS03h`, `GS07a↔GS07g`, `GS08b↔GS08g`, `GS10c↔GS10g`, `GS12a↔GS12g`, `GS13b↔GS13g`, `GS15b↔GS15g`, `GS17d↔GS17i`, `GS20c↔GS20f`

---

## Skill 1: `free_fall_and_vertical_motion` (`GS01a–GS04h`, 4 sub-scenarios, 30 pairs)

*Plain definition: Tests whether the model understands how gravity governs vertical motion of compact dense objects in calm air—falling objects gain speed as they drop, objects thrown straight up lose speed and fall back down, higher drops hit faster and harder, and observed speed changes or impact traces reveal the prior drop or throw.*

### Sub-scenario 1.1: `downward_fall_acceleration` (7 pairs: 4 core + 3 ctrl)
*Plain goal: A compact object released in calm air falls downward and gains speed the longer it falls, moving slowly right after release and fast after dropping farther.*

### GS01a (`downward_fall_acceleration` | `pebble_balcony_fall_stage` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** Maya drops a small pebble off a high balcony. It has just left her hand.
- **C2:** Maya drops a small pebble off a high balcony. It is nearly at the ground.
- **T1:** The pebble is falling slowly.
- **T2:** The pebble is falling fast.
- **Notes:** 15w / 15w; 5w / 5w. Single-object fall-stage baseline testing gravitational acceleration during a drop; parent for `GS01f`.

### GS01b (`downward_fall_acceleration` | `coconut_tree_fall_stage` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** A heavy coconut snaps off a tall palm tree. It has just broken free.
- **C2:** A heavy coconut snaps off a tall palm tree. It is right above the sand.
- **T1:** The coconut is dropping slowly.
- **T2:** The coconut is dropping fast.
- **Notes:** 14w / 15w; 5w / 5w. Non-human nature scene with a heavier compact object contrasting early vs. late fall speed; parent for past-tense `GS01g`.

### GS01c (`downward_fall_acceleration` | `bolt_scaffold_fall_stage` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** A steel bolt slips off a high crane hook and has barely cleared the latch.
- **C2:** A steel bolt slips off a high crane hook and has dropped past several floors.
- **T1:** The bolt falls at a crawl.
- **T2:** The bolt falls at rapid speed.
- **Notes:** 15w / 15w; 6w / 6w. Workshop/construction scene using varied target syntax (`at a crawl` ↔ `at rapid speed`) with zero `high` echo.

### GS01d (`downward_fall_acceleration` | `stones_bridge_drop_timing_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_transit`)
- **C1:** Still falling from a tall bridge, the red stone was dropped earlier and the blue stone just now.
- **C2:** Still falling from a tall bridge, the blue stone was dropped earlier and the red stone just now.
- **T1:** The red stone is falling faster.
- **T2:** The blue stone is falling faster.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) in both contexts and targets; `"Still falling"` guarantees both stones are midair; parent for `GS01e`.

### GS01e (`downward_fall_acceleration` | `stones_bridge_drop_timing_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GS01d` | `setting=street_transit`)
- **C1:** Still falling from a tall bridge, the blue stone was dropped just now and the red stone earlier.
- **C2:** Still falling from a tall bridge, the red stone was dropped just now and the blue stone earlier.
- **T1:** The red stone is falling faster.
- **T2:** The blue stone is falling faster.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `GS01d`, preserving every word while naming the faster earlier-dropped stone second.

### GS01f (`downward_fall_acceleration` | `pebble_balcony_fall_stage` | `stage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS01a` | `setting=household`)
- **C1:** Maya drops a small pebble off a high balcony. It has just left her hand.
- **C2:** Maya drops a small pebble off a high balcony. It is nearly at the ground.
- **T1:** The pebble is moving at a crawl.
- **T2:** The pebble is moving rapidly.
- **Notes:** 15w / 15w; 7w / 5w. Matched target-synonym twin of `GS01a` (`falling slowly`/`fast` ↔ `moving at a crawl`/`rapidly`), holding contexts fixed.

### GS01g (`downward_fall_acceleration` | `coconut_tree_fall_stage` | `stage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS01b` | `setting=nature`)
- **C1:** A heavy coconut snapped off a tall palm tree. It had just broken free.
- **C2:** A heavy coconut snapped off a tall palm tree. It was right above the sand.
- **T1:** The coconut was dropping slowly.
- **T2:** The coconut was dropping fast.
- **Notes:** 14w / 15w; 5w / 5w. Matched past-tense twin of `GS01b`.

---

### Sub-scenario 1.2: `upward_throw_deceleration_and_return` (7 pairs: 4 core + 3 ctrl)
*Plain goal: A compact object thrown straight upward slows down as it rises and falls back down, whereas a dropped object gains speed right away.*

### GS02a (`upward_throw_deceleration_and_return` | `stone_toss_vs_drop` | `action_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=household`)
- **C1:** From a high balcony, Nora tosses a dense stone straight upward.
- **C2:** From a high balcony, Nora drops a dense stone straight downward.
- **T1:** The stone loses speed right away.
- **T2:** The stone gains speed right away.
- **Notes:** 11w / 11w; 6w / 6w. Fronted-PP baseline avoiding `"slows down"` so `"down"` cannot echo `"downward"`; parent for `GS02f`.

### GS02b (`upward_throw_deceleration_and_return` | `rubber_ball_skyward_vs_drop` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Standing on a flat roof, Maya throws a heavy rubber ball straight skyward.
- **C2:** Standing on a flat roof, Maya drops a heavy rubber ball straight down.
- **T1:** The ball slows before falling back.
- **T2:** The ball falls faster and faster.
- **Notes:** 13w / 13w; 6w / 6w. Captures upward deceleration and turnaround return against continuous downward acceleration with zero `"drops"` lexical overlap.

### GS02c (`upward_throw_deceleration_and_return` | `baseball_climbing_vs_plunging` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Ben pops a baseball straight upward in calm air. It is still climbing.
- **C2:** Ben pops a baseball straight upward in calm air. It is now plunging.
- **T1:** The baseball is losing speed.
- **T2:** The baseball is gaining speed.
- **Notes:** 13w / 13w; 5w / 5w. Sports scene holding `"straight upward"` fixed in both contexts while contrasting the rising vs. falling leg; parent for `GS02g`.

### GS02d (`upward_throw_deceleration_and_return` | `marbles_rising_vs_falling_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=playground_sport`)
- **C1:** Two tossed marbles are in midair; the green marble is still rising and the yellow marble is already falling.
- **C2:** Two tossed marbles are in midair; the yellow marble is still rising and the green marble is already falling.
- **T1:** The green marble is slowing down.
- **T2:** The yellow marble is slowing down.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) querying the rising marble to defeat an `"up/rising → faster"` shortcut; parent for `GS02e`.

### GS02e (`upward_throw_deceleration_and_return` | `marbles_rising_vs_falling_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=GS02d` | `setting=playground_sport`)
- **C1:** Two tossed marbles are in midair; the green marble is still rising and the yellow marble is already falling.
- **C2:** Two tossed marbles are in midair; the yellow marble is still rising and the green marble is already falling.
- **T1:** The yellow marble is speeding up.
- **T2:** The green marble is speeding up.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `GS02d`, querying the falling accelerating marble on identical contexts.

### GS02f (`upward_throw_deceleration_and_return` | `stone_toss_vs_drop` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS02a` | `setting=household`)
- **C1:** From a high balcony, Nora flings a dense stone straight upward.
- **C2:** From a high balcony, Nora releases a dense stone straight downward.
- **T1:** The stone loses speed right away.
- **T2:** The stone gains speed right away.
- **Notes:** 11w / 11w; 6w / 6w. Matched context-wording synonym twin of `GS02a` (`tosses`/`drops` ↔ `flings`/`releases`), holding targets fixed.

### GS02g (`upward_throw_deceleration_and_return` | `baseball_climbing_vs_plunging` | `stage_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS02c` | `setting=playground_sport`)
- **C1:** Ben pops a baseball straight upward in calm air. It is still climbing.
- **C2:** Ben pops a baseball straight upward in calm air. It is now plunging.
- **T1:** The baseball is not gaining speed.
- **T2:** The baseball is not losing speed.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `GS02c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 1.3: `drop_height_and_impact_speed` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Dropping the same or equal-weight compact object from higher up makes it hit moving faster and leave a stronger impact trace than dropping it from lower down.*

### GS03a (`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | `height_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=workshop_shipping`)
- **C1:** Ana drops a heavy brick onto soft sand from a tall roof.
- **C2:** Ana drops a heavy brick onto soft sand from a low step.
- **T1:** The brick hits the sand fast.
- **T2:** The brick hits the sand slowly.
- **Notes:** 12w / 12w; 6w / 6w. Heavy-object baseline cleanly querying impact speed without `"quickly"` ambiguity; parent for `GS03e` and `GS03h`.

### GS03b (`drop_height_and_impact_speed` | `apple_pond_branch_height` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** A heavy apple drops into a still pond from a high branch.
- **C2:** A heavy apple drops into a still pond from a low branch.
- **T1:** The apple makes a big splash.
- **T2:** The apple makes a tiny splash.
- **Notes:** 12w / 12w; 6w / 6w. Nature scene testing impact strength via water splash size; parent for `GS03f`.

### GS03c (`drop_height_and_impact_speed` | `soup_can_clay_shelf_height` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** Sam drops a full soup can onto soft clay from an upper shelf.
- **C2:** Sam drops a full soup can onto soft clay from a bottom shelf.
- **T1:** The can leaves a deep dent.
- **T2:** The can leaves a shallow dent.
- **Notes:** 13w / 13w; 6w / 6w. Household scene using `"upper"` ↔ `"bottom"` and impact-dent observable; parent for `GS03g`.

### GS03d (`drop_height_and_impact_speed` | `marbles_cabinet_bench_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household`)
- **C1:** Maya lets two equal-weight glass marbles fall; the brown from a high cabinet, the gray from a low bench.
- **C2:** Maya lets two equal-weight glass marbles fall; the gray from a high cabinet, the brown from a low bench.
- **T1:** The brown marble is moving faster on impact.
- **T2:** The gray marble is moving faster on impact.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) using `"equal-weight"` and explicit `"moving faster on impact"`.

### GS03e (`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | `height_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=GS03a` | `setting=workshop_shipping`)
- **C1:** A heavy brick is dropped onto soft sand from a tall roof by Ana.
- **C2:** A heavy brick is dropped onto soft sand from a low step by Ana.
- **T1:** The brick hits the sand fast.
- **T2:** The brick hits the sand slowly.
- **Notes:** 14w / 14w; 6w / 6w. Matched passive-voice twin of `GS03a`, holding targets fixed.

### GS03f (`drop_height_and_impact_speed` | `apple_pond_branch_height` | `height_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS03b` | `setting=nature`)
- **C1:** A heavy apple plunges into a still pond from an upper limb.
- **C2:** A heavy apple plunges into a still pond from a lower limb.
- **T1:** The apple makes a big splash.
- **T2:** The apple makes a tiny splash.
- **Notes:** 12w / 12w; 6w / 6w. Matched context-wording synonym twin of `GS03b` (`drops ... high/low branch` ↔ `plunges ... upper/lower limb`), holding targets fixed.

### GS03g (`drop_height_and_impact_speed` | `soup_can_clay_shelf_height` | `height_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS03c` | `setting=household`)
- **C1:** Sam drops a full soup can onto soft clay from an upper shelf.
- **C2:** Sam drops a full soup can onto soft clay from a bottom shelf.
- **T1:** The can does not leave a shallow dent.
- **T2:** The can does not leave a deep dent.
- **Notes:** 13w / 13w; 8w / 8w. Matched negated-target twin of `GS03c`, holding contexts fixed with zero negation in contexts.

### GS03h (`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | `height_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS03a` | `setting=workshop_shipping`)
- **C1:** Ana dropped a heavy brick onto soft sand from a tall roof.
- **C2:** Ana dropped a heavy brick onto soft sand from a low step.
- **T1:** The brick hit the sand fast.
- **T2:** The brick hit the sand slowly.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense twin of `GS03a`.

---

### Sub-scenario 1.4: `reverse_vertical_motion_inference` (8 pairs: 5 core + 3 ctrl)
*Plain goal: Working backward—observing a midair object's speed change, midair speed difference, or impact trace reveals whether it is rising vs. falling, was thrown up vs. dropped, was dropped earlier, or fell from higher up.*

### GS04a (`reverse_vertical_motion_inference` | `sky_ball_speed_change_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily losing speed.
- **C2:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily gaining speed.
- **T1:** The ball is rising.
- **T2:** The ball is falling.
- **Notes:** 16w / 16w; 4w / 4w. Everyday throw-and-return narrative (Option A) with zero `up`/`down` lexical echo; parent for `GS04h`.

### GS04b (`reverse_vertical_motion_inference` | `rock_release_action_reverse` | `outcome_swap__action_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_transit`)
- **C1:** Right after leaving Maya's hand in calm air, a heavy rock steadily loses speed.
- **C2:** Right after leaving Maya's hand in calm air, a heavy rock steadily gains speed.
- **T1:** Maya threw the rock upward.
- **T2:** Maya let the rock fall.
- **Notes:** 14w / 14w; 5w / 5w. Causal reverse of `1.2`, inferring the unseen initial release action directly from immediate speed change.

### GS04c (`reverse_vertical_motion_inference` | `boulder_pond_splash_reverse` | `outcome_swap__height_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=nature`)
- **C1:** Ana drops a heavy boulder into a deep pond. It raises a huge splash.
- **C2:** Ana drops a heavy boulder into a deep pond. It barely makes a splash.
- **T1:** The boulder fell from high up.
- **T2:** The boulder fell from low down.
- **Notes:** 14w / 14w; 6w / 6w. Single-object reverse of `1.3` inferring drop height from splash size with zero `up`/`down` overlap in contexts.

### GS04d (`reverse_vertical_motion_inference` | `pebbles_bridge_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_transit`)
- **C1:** Still falling from a bridge, the white pebble moves fast while the black pebble moves slowly.
- **C2:** Still falling from a bridge, the black pebble moves fast while the white pebble moves slowly.
- **T1:** The white pebble was dropped earlier.
- **T2:** The black pebble was dropped earlier.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`white` ↔ `black`) reverse of `1.1`, inferring earlier release from faster midair speed; parent for `GS04f`.

### GS04e (`reverse_vertical_motion_inference` | `metal_balls_mud_dent_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Leo drops two equal-weight metal balls into mud; the striped sinks deep and the spotted barely dents it.
- **C2:** Leo drops two equal-weight metal balls into mud; the spotted sinks deep and the striped barely dents it.
- **T1:** The striped ball fell from higher up.
- **T2:** The spotted ball fell from higher up.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) reverse of `1.3` with natural `"drops"` phrasing; parent for `GS04g`.

### GS04f (`reverse_vertical_motion_inference` | `pebbles_bridge_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=GS04d` | `setting=street_transit`)
- **C1:** Still falling from a bridge, while the black pebble moves slowly, the white pebble moves fast.
- **C2:** Still falling from a bridge, while the white pebble moves slowly, the black pebble moves fast.
- **T1:** The white pebble was dropped earlier.
- **T2:** The black pebble was dropped earlier.
- **Notes:** 16w / 16w; 6w / 6w. Matched clause-order twin of `GS04d`, preserving exact word bag while fronting the slower-pebble `while`-clause.

### GS04g (`reverse_vertical_motion_inference` | `metal_balls_mud_dent_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=GS04e` | `setting=workshop_shipping`)
- **C1:** Leo drops two equal-weight metal balls into mud; the striped sinks deep and the spotted barely dents it.
- **C2:** Leo drops two equal-weight metal balls into mud; the spotted sinks deep and the striped barely dents it.
- **T1:** The spotted ball fell from lower down.
- **T2:** The striped ball fell from lower down.
- **Notes:** 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `GS04e`, querying the lower-dropped ball on identical contexts.

### GS04h (`reverse_vertical_motion_inference` | `sky_ball_speed_change_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS04a` | `setting=playground_sport`)
- **C1:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily losing speed.
- **C2:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily gaining speed.
- **T1:** The ball is heading upward.
- **T2:** The ball is heading downward.
- **Notes:** 16w / 16w; 5w / 5w. Matched target-synonym twin of `GS04a` (`rising`/`falling` ↔ `heading upward`/`heading downward`), holding contexts fixed.

---

## Skill 2: `slope_direction_and_gravity` (`GS05a–GS08g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands how gravity directs motion on uniform smooth surfaces—free-to-move objects stay still on level surfaces but roll downhill on slopes, gain speed downhill and lose speed uphill, move toward the lower end when a surface is tilted, and reveal which way a surface slopes from how they roll or flow.*

### Sub-scenario 2.1: `downhill_onset_vs_level` (8 pairs: 4 core + 4 ctrl)
*Plain goal: A free-rolling object set down on a smooth level surface stays still, whereas set down on a smooth sloped surface it starts rolling downhill on its own.*

### GS05a (`downhill_onset_vs_level` | `cart_level_vs_sloped_path` | `slope_presence__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=street_transit`)
- **C1:** Maya sets a wheeled cart on a smooth level path and lets go.
- **C2:** Maya sets a wheeled cart on a smooth sloped path and lets go.
- **T1:** The cart stays still.
- **T2:** The cart rolls downhill.
- **Notes:** 13w / 13w; 4w / 4w. Single-object baseline holding surface noun (`path`) fixed while contrasting level rest against spontaneous downhill rolling; parent for `GS05g`.

### GS05b (`downhill_onset_vs_level` | `soup_can_counter_level_vs_slanted` | `slope_presence__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** A round soup can lies sideways on a smooth level kitchen counter.
- **C2:** A round soup can lies sideways on a smooth slanted kitchen counter.
- **T1:** The can stays put.
- **T2:** The can starts rolling.
- **Notes:** 12w / 12w; 4w / 4w. Everyday rolling-cylinder household scene contrasting `level` ↔ `slanted`; parent for `GS05h`.

### GS05c (`downhill_onset_vs_level` | `barrel_flat_vs_sloped_deck` | `slope_presence__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Eli unhooks a heavy wooden barrel lying on its side across a flat loading deck.
- **C2:** Eli unhooks a heavy wooden barrel lying on its side across a sloped loading deck.
- **T1:** The barrel stays still.
- **T2:** The barrel begins rolling.
- **Notes:** 15w / 15w; 4w / 4w. The barrel rests on its curved side across the deck, free to roll when unhooked. Parent for `GS05f`.

### GS05d (`downhill_onset_vs_level` | `balls_level_vs_tilted_board_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=playground_sport`)
- **C1:** Nora places a tan ball on a level board and a pink ball on a tilted board.
- **C2:** Nora places a pink ball on a level board and a tan ball on a tilted board.
- **T1:** The pink ball begins to roll.
- **T2:** The tan ball begins to roll.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`tan` ↔ `pink`) querying the second-mentioned ball; parent for `GS05e`.

### GS05e (`downhill_onset_vs_level` | `balls_level_vs_tilted_board_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=GS05d` | `setting=playground_sport`)
- **C1:** Nora places a pink ball on a tilted board and a tan ball on a level board.
- **C2:** Nora places a tan ball on a tilted board and a pink ball on a level board.
- **T1:** The pink ball begins to roll.
- **T2:** The tan ball begins to roll.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `GS05d`, preserving every word while naming the rolling ball first.

### GS05f (`downhill_onset_vs_level` | `barrel_flat_vs_sloped_deck` | `slope_presence__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=GS05c` | `setting=workshop_shipping`)
- **C1:** A heavy wooden barrel lying on its side across a flat loading deck is unhooked by Eli.
- **C2:** A heavy wooden barrel lying on its side across a sloped loading deck is unhooked by Eli.
- **T1:** The barrel stays still.
- **T2:** The barrel begins rolling.
- **Notes:** 17w / 17w; 4w / 4w. Matched passive-voice twin of `GS05c`, holding targets fixed.

### GS05g (`downhill_onset_vs_level` | `cart_level_vs_sloped_path` | `slope_presence__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS05a` | `setting=street_transit`)
- **C1:** Maya puts a wheeled cart on a smooth flat path and releases it.
- **C2:** Maya puts a wheeled cart on a smooth inclined path and releases it.
- **T1:** The cart stays still.
- **T2:** The cart rolls downhill.
- **Notes:** 13w / 13w; 4w / 4w. Matched context-wording synonym twin of `GS05a` (`sets ... level/sloped ... lets go` ↔ `puts ... flat/inclined ... releases it`), holding targets fixed.

### GS05h (`downhill_onset_vs_level` | `soup_can_counter_level_vs_slanted` | `slope_presence__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS05b` | `setting=household`)
- **C1:** A round soup can lies sideways on a smooth level kitchen counter.
- **C2:** A round soup can lies sideways on a smooth slanted kitchen counter.
- **T1:** The can does not start rolling.
- **T2:** The can does not stay put.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `GS05b`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 2.2: `rolling_downhill_vs_uphill` (7 pairs: 4 core + 3 ctrl)
*Plain goal: An unpowered moving object gains speed as it travels downhill on a smooth slope and loses speed as it travels uphill.*

### GS06a (`rolling_downhill_vs_uphill` | `bike_coast_hill` | `direction_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=street_transit`)
- **C1:** Feet off the pedals, Leo lets his bike coast downhill on a smooth road.
- **C2:** Feet off the pedals, Leo lets his bike coast uphill on a smooth road.
- **T1:** The bike gains speed.
- **T2:** The bike loses speed.
- **Notes:** 14w / 14w; 4w / 4w. Positive unpowered phrasing (`Feet off the pedals`) with zero `up`/`down` echo in targets; parent for `GS06g`.

### GS06b (`rolling_downhill_vs_uphill` | `skier_glide_icy_trail` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** Tucking both poles, Ana glides smoothly downhill along an icy mountain trail.
- **C2:** Tucking both poles, Ana glides smoothly uphill along an icy mountain trail.
- **T1:** Ana gains speed.
- **T2:** Ana loses speed.
- **Notes:** 12w / 12w; 3w / 3w. Nature skiing scene using `glides` instead of `coasts`, with zero negation and zero `up`/`down` in targets.

### GS06c (`rolling_downhill_vs_uphill` | `sled_slide_icy_path` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Seated on a sled, Maya slides down a smooth icy grade.
- **C2:** Seated on a sled, Maya slides up a smooth icy grade.
- **T1:** The sled moves faster.
- **T2:** The sled moves slower.
- **Notes:** 11w / 11w; 4w / 4w. Playground sledding scene using `slides down/up a ... grade` instead of repeating `downhill`/`uphill`.

### GS06d (`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Two empty wagons roll freely on a smooth hill; the purple wagon heads uphill and the teal wagon heads downhill.
- **C2:** Two empty wagons roll freely on a smooth hill; the teal wagon heads uphill and the purple wagon heads downhill.
- **T1:** The purple wagon loses speed.
- **T2:** The teal wagon loses speed.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) using `roll freely` and zero `up`/`down` in targets; parent for `GS06e` and `GS06f`.

### GS06e (`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GS06d` | `setting=workshop_shipping`)
- **C1:** Two empty wagons roll freely on a smooth hill; the teal wagon heads downhill and the purple wagon heads uphill.
- **C2:** Two empty wagons roll freely on a smooth hill; the purple wagon heads downhill and the teal wagon heads uphill.
- **T1:** The purple wagon loses speed.
- **T2:** The teal wagon loses speed.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `GS06d`, preserving every word while naming the queried slowing wagon second.

### GS06f (`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=GS06d` | `setting=workshop_shipping`)
- **C1:** Two empty wagons roll freely on a smooth hill; the purple wagon heads uphill and the teal wagon heads downhill.
- **C2:** Two empty wagons roll freely on a smooth hill; the teal wagon heads uphill and the purple wagon heads downhill.
- **T1:** The teal wagon gains speed.
- **T2:** The purple wagon gains speed.
- **Notes:** 20w / 20w; 5w / 5w. Matched `target_polarity` twin of `GS06d`, querying the downhill accelerating wagon on identical contexts.

### GS06g (`rolling_downhill_vs_uphill` | `bike_coast_hill` | `direction_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS06a` | `setting=street_transit`)
- **C1:** Feet off the pedals, Leo lets his bike coast downhill on a smooth road.
- **C2:** Feet off the pedals, Leo lets his bike coast uphill on a smooth road.
- **T1:** The bike speeds up.
- **T2:** The bike slows down.
- **Notes:** 14w / 14w; 4w / 4w. Matched target-synonym twin of `GS06a` (`gains`/`loses speed` ↔ `speeds up`/`slows down`), anti-correlated with `downhill`/`uphill`.

---

### Sub-scenario 2.3: `tilt_direction_and_roll` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Raising one end of a flat board, tray, or bed makes a resting object or liquid roll or flow away from the lifted end toward the lower end.*

### GS07a (`tilt_direction_and_roll` | `plank_bowling_ball_door_end` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** A bowling ball rests in the middle of a smooth plank. Sam lifts the end near the door.
- **C2:** A bowling ball rests in the middle of a smooth plank. Sam lowers the end near the door.
- **T1:** The ball rolls away from the door.
- **T2:** The ball rolls toward the door.
- **Notes:** 18w / 18w; 7w / 6w. Heavy object (`bowling ball`) contrasting lifting vs. lowering one end of a plank; parent for past-tense `GS07g`.

### GS07b (`tilt_direction_and_roll` | `juice_tray_handle_tilt` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** A puddle of juice sits centered on a tray. Maya raises the handle near her.
- **C2:** A puddle of juice sits centered on a tray. Maya dips the handle near her.
- **T1:** The juice runs away from Maya.
- **T2:** The juice runs toward Maya.
- **Notes:** 15w / 15w; 6w / 5w. Liquid household scene testing gravity-driven tilt flow without rolling solids; parent for `GS07e`.

### GS07c (`tilt_direction_and_roll` | `drum_flatbed_jack_end` | `end_swap__direction_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the front end.
- **C2:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the rear end.
- **T1:** The drum rolls toward the rear.
- **T2:** The drum rolls toward the front.
- **Notes:** 19w / 19w; 6w / 6w. The drum can roll lengthwise when one end rises. Parent for `GS07f`.

### GS07d (`tilt_direction_and_roll` | `tray_metal_ball_end_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household`)
- **C1:** A metal ball sits on a flat tray. Ana lifts the navy end and holds the maroon end steady.
- **C2:** A metal ball sits on a flat tray. Ana lifts the maroon end and holds the navy end steady.
- **T1:** The ball rolls toward the maroon end.
- **T2:** The ball rolls toward the navy end.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`navy` ↔ `maroon`) with zero `lower`/`down` words in contexts.

### GS07e (`tilt_direction_and_roll` | `juice_tray_handle_tilt` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS07b` | `setting=household`)
- **C1:** A puddle of juice rests centered on a tray. Maya lifts the handle near her.
- **C2:** A puddle of juice rests centered on a tray. Maya lowers the handle near her.
- **T1:** The juice runs away from Maya.
- **T2:** The juice runs toward Maya.
- **Notes:** 15w / 15w; 6w / 5w. Matched context-wording synonym twin of `GS07b` (`sits ... raises/dips` ↔ `rests ... lifts/lowers`), holding targets fixed.

### GS07f (`tilt_direction_and_roll` | `drum_flatbed_jack_end` | `end_swap__direction_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS07c` | `setting=workshop_shipping`)
- **C1:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the front end.
- **C2:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the rear end.
- **T1:** The drum does not roll toward the front.
- **T2:** The drum does not roll toward the rear.
- **Notes:** 19w / 19w; 8w / 8w. Negated targets for `GS07c` with the same drum orientation.

### GS07g (`tilt_direction_and_roll` | `plank_bowling_ball_door_end` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS07a` | `setting=playground_sport`)
- **C1:** A bowling ball rested in the middle of a smooth plank. Sam lifted the end near the door.
- **C2:** A bowling ball rested in the middle of a smooth plank. Sam lowered the end near the door.
- **T1:** The ball rolled away from the door.
- **T2:** The ball rolled toward the door.
- **Notes:** 18w / 18w; 7w / 6w. Matched past-tense twin of `GS07a`.

---

### Sub-scenario 2.4: `reverse_slope_direction_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing an unpushed object or spilled liquid rolling, flowing, gaining speed, or reversing reveals whether a smooth surface is level vs. tilted and which end is lower.*

### GS08a (`reverse_slope_direction_inference` | `suitcase_hallway_slope_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_transit`)
- **C1:** Eli sends a rolling suitcase freely along a smooth hallway. It keeps gaining speed.
- **C2:** Eli sends a rolling suitcase freely along a smooth hallway. It slows and rolls back.
- **T1:** The hallway slopes downhill ahead.
- **T2:** The hallway slopes uphill ahead.
- **Notes:** 14w / 15w; 5w / 5w. Non-ball transit object; `"slows and rolls back"` closes the flat-surface friction loophole; parent for `GS08f`.

### GS08b (`reverse_slope_direction_inference` | `barrel_warehouse_ramp_tilt_reverse` | `outcome_swap__slope_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Released on a smooth warehouse deck, an empty wooden barrel rolls briskly ahead.
- **C2:** Released on a smooth warehouse deck, an empty wooden barrel stays completely still.
- **T1:** The warehouse deck is tilted.
- **T2:** The warehouse deck is level.
- **Notes:** 13w / 13w; 5w / 5w. Reverse of `2.1`, inferring tilted vs. level deck from spontaneous motion vs. rest; parent for past-tense `GS08g`.

### GS08c (`reverse_slope_direction_inference` | `counter_water_lower_side_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=household`)
- **C1:** Spilled water on a smooth counter runs away from the stove toward the sink.
- **C2:** Spilled water on a smooth counter runs away from the sink toward the stove.
- **T1:** The sink side is lower.
- **T2:** The stove side is lower.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag swap (`stove` ↔ `sink`) liquid-flow reverse diagnostic in a kitchen scene; parent for `GS08e`.

### GS08d (`reverse_slope_direction_inference` | `shopping_cart_lot_lower_side_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_transit`)
- **C1:** Left unlocked on a smooth lot, a shopping cart rolls away from the gate toward the curb.
- **C2:** Left unlocked on a smooth lot, a shopping cart rolls away from the curb toward the gate.
- **T1:** The curb side is lower.
- **T2:** The gate side is lower.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`gate` ↔ `curb`) everyday parking-lot reverse diagnostic.

### GS08e (`reverse_slope_direction_inference` | `counter_water_lower_side_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=GS08c` | `setting=household`)
- **C1:** Spilled water on a smooth counter runs away from the stove toward the sink.
- **C2:** Spilled water on a smooth counter runs away from the sink toward the stove.
- **T1:** The stove side is higher.
- **T2:** The sink side is higher.
- **Notes:** 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `GS08c`, querying the higher end of the counter on identical contexts.

### GS08f (`reverse_slope_direction_inference` | `suitcase_hallway_slope_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS08a` | `setting=street_transit`)
- **C1:** Eli sends a rolling suitcase freely along a smooth hallway. It keeps gaining speed.
- **C2:** Eli sends a rolling suitcase freely along a smooth hallway. It slows and rolls back.
- **T1:** The hallway tilts downward ahead.
- **T2:** The hallway tilts upward ahead.
- **Notes:** 14w / 15w; 5w / 5w. Matched target-synonym twin of `GS08a` (`slopes downhill`/`uphill` ↔ `tilts downward`/`upward`), holding contexts fixed.

### GS08g (`reverse_slope_direction_inference` | `barrel_warehouse_ramp_tilt_reverse` | `outcome_swap__slope_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GS08b` | `setting=workshop_shipping`)
- **C1:** Released on a smooth warehouse deck, an empty wooden barrel rolled briskly ahead.
- **C2:** Released on a smooth warehouse deck, an empty wooden barrel stayed completely still.
- **T1:** The warehouse deck was tilted.
- **T2:** The warehouse deck was level.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `GS08b`.

---

## Skill 3: `slope_steepness_and_height` (`GS09a–GS12g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands how slope angle and starting height control motion along smooth inclines—sharper slopes build speed faster downhill and stop motion sooner uphill, higher release points on the same slope produce faster exit speeds, and observed acceleration or exit speed reveals slope angle or release height.*

### Sub-scenario 3.1: `steepness_and_acceleration` (8 pairs: 4 core + 4 ctrl)
*Plain goal: On uniform smooth slopes, a sharper incline (expressed via pitch, tilt, or prop height) makes a released object or stream build speed faster than a shallow incline.*

### GS09a (`steepness_and_acceleration` | `sled_steep_vs_gentle_snow` | `steepness_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=nature`)
- **C1:** Maya releases an empty wooden sled at the top of a steep icy hill.
- **C2:** Maya releases an empty wooden sled at the top of a gentle icy hill.
- **T1:** The sled gains speed rapidly.
- **T2:** The sled gains speed gradually.
- **Notes:** 14w / 14w; 5w / 5w. Single-object baseline querying acceleration rate (valid regardless of hill length); parent for `GS09f`.

### GS09b (`steepness_and_acceleration` | `rainwater_roof_pitch` | `steepness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** Rainwater runs off a sharply pitched metal roof.
- **C2:** Rainwater runs off a nearly flat metal roof.
- **T1:** The water rushes down quickly.
- **T2:** The water trickles down slowly.
- **Notes:** 8w / 8w; 5w / 5w. Household liquid-runoff scene using `"sharply pitched"` ↔ `"nearly flat"`; parent for `GS09g`.

### GS09c (`steepness_and_acceleration` | `logs_chute_prop_height` | `prop_height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Round logs are released on a smooth chute propped on a tall crate.
- **C2:** Round logs are released on a smooth chute propped on a low brick.
- **T1:** The logs build speed rapidly.
- **T2:** The logs build speed slowly.
- **Notes:** 13w / 13w; 5w / 5w. Grounded prop-height geometry with zero steepness adjectives in contexts; parent for `GS09h`.

### GS09d (`steepness_and_acceleration` | `tracks_prop_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Two smooth tracks lean down; the brown rests on a low brick and the gray on a tall crate.
- **C2:** Two smooth tracks lean down; the gray rests on a low brick and the brown on a tall crate.
- **T1:** A marble builds speed faster on the gray track.
- **T2:** A marble builds speed faster on the brown track.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag swap (`brown` ↔ `gray`) using grounded prop height and querying the second-mentioned track; parent for `GS09e`.

### GS09e (`steepness_and_acceleration` | `tracks_prop_height_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=GS09d` | `setting=workshop_shipping`)
- **C1:** Two smooth tracks lean down; the gray rests on a tall crate and the brown on a low brick.
- **C2:** Two smooth tracks lean down; the brown rests on a tall crate and the gray on a low brick.
- **T1:** A marble builds speed faster on the gray track.
- **T2:** A marble builds speed faster on the brown track.
- **Notes:** 19w / 19w; 9w / 9w. Strict mention-order twin of `GS09d`, preserving every word while naming the taller steeper track first.

### GS09f (`steepness_and_acceleration` | `sled_steep_vs_gentle_snow` | `steepness_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=GS09a` | `setting=nature`)
- **C1:** An empty wooden sled is released at the top of a steep icy hill by Maya.
- **C2:** An empty wooden sled is released at the top of a gentle icy hill by Maya.
- **T1:** The sled gains speed rapidly.
- **T2:** The sled gains speed gradually.
- **Notes:** 16w / 16w; 5w / 5w. Matched passive-voice twin of `GS09a`, holding targets fixed.

### GS09g (`steepness_and_acceleration` | `rainwater_roof_pitch` | `steepness_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS09b` | `setting=household`)
- **C1:** Rainwater streams off a steeply angled metal roof.
- **C2:** Rainwater streams off a barely tilted metal roof.
- **T1:** The water rushes down quickly.
- **T2:** The water trickles down slowly.
- **Notes:** 8w / 8w; 5w / 5w. Matched context-wording synonym twin of `GS09b` (`runs ... sharply pitched/nearly flat` ↔ `streams ... steeply angled/barely tilted`), holding targets fixed.

### GS09h (`steepness_and_acceleration` | `logs_chute_prop_height` | `prop_height_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS09c` | `setting=workshop_shipping`)
- **C1:** Round logs are released on a smooth chute propped on a tall crate.
- **C2:** Round logs are released on a smooth chute propped on a low brick.
- **T1:** The logs do not build speed slowly.
- **T2:** The logs do not build speed rapidly.
- **Notes:** 13w / 13w; 7w / 7w. Matched negated-target twin of `GS09c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 3.2: `starting_height_and_bottom_speed` (7 pairs: 4 core + 3 ctrl)
*Plain goal: On the same smooth slope, an object released higher up reaches the bottom moving faster than one released lower down.*

### GS10a (`starting_height_and_bottom_speed` | `barrel_top_vs_bottom_ramp` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Sam lets a wooden barrel roll from near the top of a long smooth ramp.
- **C2:** Sam lets a wooden barrel roll from near the bottom of a long smooth ramp.
- **T1:** The barrel reaches the floor moving fast.
- **T2:** The barrel reaches the floor moving slowly.
- **Notes:** 15w / 15w; 7w / 7w. Heavy cylinder on the same smooth ramp with unambiguous exit-speed wording; parent for `GS10f`.

### GS10b (`starting_height_and_bottom_speed` | `child_playground_slide_height` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** On a tall smooth slide, Nora lets go right at the summit.
- **C2:** On a tall smooth slide, Nora lets go just above the exit.
- **T1:** She shoots off the bottom fast.
- **T2:** She slides off the bottom slowly.
- **Notes:** 12w / 12w; 6w / 6w. Everyday playground slide contrasting summit vs. near-exit release.

### GS10c (`starting_height_and_bottom_speed` | `boulder_hillside_release_height` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** A round boulder breaks loose high up a smooth rocky hillside.
- **C2:** A round boulder breaks loose low down a smooth rocky hillside.
- **T1:** It reaches the valley moving fast.
- **T2:** It reaches the valley moving slowly.
- **Notes:** 11w / 11w; 6w / 6w. Nature scene contrasting high vs. low starting points on the same hillside; parent for past-tense `GS10g`.

### GS10d (`starting_height_and_bottom_speed` | `toy_cars_ramp_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household`)
- **C1:** On a smooth ramp, Leo releases the striped toy car low down and the spotted high up.
- **C2:** On a smooth ramp, Leo releases the spotted toy car low down and the striped high up.
- **T1:** The spotted toy car reaches the floor moving faster.
- **T2:** The striped toy car reaches the floor moving faster.
- **Notes:** 17w / 17w; 9w / 9w. Exact word-bag swap (`striped` ↔ `spotted`) cleanly distinguishing exit speed from arrival time; parent for `GS10e`.

### GS10e (`starting_height_and_bottom_speed` | `toy_cars_ramp_height_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=GS10d` | `setting=household`)
- **C1:** On a smooth ramp, Leo releases the spotted toy car high up and the striped low down.
- **C2:** On a smooth ramp, Leo releases the striped toy car high up and the spotted low down.
- **T1:** The spotted toy car reaches the floor moving faster.
- **T2:** The striped toy car reaches the floor moving faster.
- **Notes:** 17w / 17w; 9w / 9w. Strict mention-order twin of `GS10d`, preserving every word while naming the higher-released car first.

### GS10f (`starting_height_and_bottom_speed` | `barrel_top_vs_bottom_ramp` | `height_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS10a` | `setting=workshop_shipping`)
- **C1:** Sam lets a wooden barrel roll from near the top of a long smooth ramp.
- **C2:** Sam lets a wooden barrel roll from near the bottom of a long smooth ramp.
- **T1:** The barrel exits the ramp at high speed.
- **T2:** The barrel exits the ramp at low speed.
- **Notes:** 15w / 15w; 8w / 8w. Matched target-synonym twin of `GS10a` (`reaches the floor moving fast`/`slowly` ↔ `exits the ramp at high`/`low speed`), with zero `high`/`low` in contexts.

### GS10g (`starting_height_and_bottom_speed` | `boulder_hillside_release_height` | `height_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS10c` | `setting=nature`)
- **C1:** A round boulder broke loose high up a smooth rocky hillside.
- **C2:** A round boulder broke loose low down a smooth rocky hillside.
- **T1:** It reached the valley moving fast.
- **T2:** It reached the valley moving slowly.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `GS10c`.

---

### Sub-scenario 3.3: `uphill_steepness_and_climb` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Moving uphill at the same starting speed on smooth inclines, an object loses speed faster and stops sooner on a sharper slope than on a shallower slope.*

### GS11a (`uphill_steepness_and_climb` | `skateboard_steep_vs_gentle_uphill` | `steepness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Nora sends a skateboard rolling uphill onto a steep smooth ramp.
- **C2:** Nora sends a skateboard rolling uphill onto a gentle smooth ramp.
- **T1:** The skateboard loses speed rapidly.
- **T2:** The skateboard loses speed gradually.
- **Notes:** 11w / 11w; 5w / 5w. Single-object uphill deceleration baseline with zero `up`/`down` echo in targets; parent for `GS11f`.

### GS11b (`uphill_steepness_and_climb` | `cyclist_angled_vs_nearly_flat_street` | `steepness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_transit`)
- **C1:** Coasting steadily, a cyclist turns onto a sharply angled uphill street.
- **C2:** Coasting steadily, a cyclist turns onto a nearly flat uphill street.
- **T1:** The bicycle slows down abruptly.
- **T2:** The bicycle slows down gradually.
- **Notes:** 11w / 11w; 5w / 5w. Street-transit scene using `"sharply angled"` ↔ `"nearly flat"`; parent for `GS11g`.

### GS11c (`uphill_steepness_and_climb` | `drum_propped_plank_uphill` | `prop_height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Ben rolls a metal drum uphill onto a smooth plank propped high.
- **C2:** Ben rolls a metal drum uphill onto a smooth plank propped slightly.
- **T1:** The drum stops after a short climb.
- **T2:** The drum rolls far up the plank.
- **Notes:** 12w / 12w; 7w / 7w. Grounded prop-height contrast querying uphill stopping distance along the slope.

### GS11d (`uphill_steepness_and_climb` | `scooters_uphill_sharp_shallow_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_transit`)
- **C1:** Moving uphill equally fast, the crimson scooter takes a sharp smooth lane and the violet a shallow smooth lane.
- **C2:** Moving uphill equally fast, the violet scooter takes a sharp smooth lane and the crimson a shallow smooth lane.
- **T1:** The crimson scooter stops sooner.
- **T2:** The violet scooter stops sooner.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`crimson` ↔ `violet`) using `"sharp"` ↔ `"shallow"` on smooth lanes; parent for `GS11e`.

### GS11e (`uphill_steepness_and_climb` | `scooters_uphill_sharp_shallow_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=GS11d` | `setting=street_transit`)
- **C1:** Moving uphill equally fast, the crimson scooter takes a sharp smooth lane and the violet a shallow smooth lane.
- **C2:** Moving uphill equally fast, the violet scooter takes a sharp smooth lane and the crimson a shallow smooth lane.
- **T1:** The violet scooter rolls farther.
- **T2:** The crimson scooter rolls farther.
- **Notes:** 19w / 19w; 5w / 5w. Matched `target_polarity` twin of `GS11d`, querying the shallow-lane scooter that climbs farther along its slope.

### GS11f (`uphill_steepness_and_climb` | `skateboard_steep_vs_gentle_uphill` | `steepness_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS11a` | `setting=playground_sport`)
- **C1:** Nora starts a skateboard rolling uphill onto a sharp smooth ramp.
- **C2:** Nora starts a skateboard rolling uphill onto a shallow smooth ramp.
- **T1:** The skateboard loses speed rapidly.
- **T2:** The skateboard loses speed gradually.
- **Notes:** 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `GS11a` (`sends ... steep/gentle` ↔ `starts ... sharp/shallow`), holding targets fixed.

### GS11g (`uphill_steepness_and_climb` | `cyclist_angled_vs_nearly_flat_street` | `steepness_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS11b` | `setting=street_transit`)
- **C1:** Coasting steadily, a cyclist turns onto a sharply angled uphill street.
- **C2:** Coasting steadily, a cyclist turns onto a nearly flat uphill street.
- **T1:** The bicycle does not slow down gradually.
- **T2:** The bicycle does not slow down abruptly.
- **Notes:** 11w / 11w; 7w / 7w. Matched negated-target twin of `GS11b`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 3.4: `reverse_steepness_or_height_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing how quickly an object accelerates down a smooth slope or how fast it reaches the bottom reveals which slope is sharper or which object started higher.*

### GS12a (`reverse_steepness_or_height_inference` | `sled_hill_steepness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=nature`)
- **C1:** Ana lets go of a heavy sled on a smooth snowy hill. It gains speed rapidly.
- **C2:** Ana lets go of a heavy sled on a smooth snowy hill. It gains speed very slowly.
- **T1:** The snowy hill is steep.
- **T2:** The snowy hill is gentle.
- **Notes:** 16w / 17w; 5w / 5w. Reverse diagnostic inferring hill steepness from acceleration rate; parent for past-tense `GS12g`.

### GS12b (`reverse_steepness_or_height_inference` | `roof_water_pitch_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household`)
- **C1:** Rain pours onto a smooth metal roof and rushes off swiftly.
- **C2:** Rain pours onto a smooth metal roof and trickles off sluggishly.
- **T1:** The roof is sharply pitched.
- **T2:** The roof is nearly flat.
- **Notes:** 11w / 11w; 5w / 5w. Household liquid-flow reverse diagnostic avoiding `steep`/`gentle`; parent for `GS12f`.

### GS12c (`reverse_steepness_or_height_inference` | `strollers_driveway_slope_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_transit`)
- **C1:** Released on smooth driveways, the tan stroller builds speed rapidly and the pink builds speed slowly.
- **C2:** Released on smooth driveways, the pink stroller builds speed rapidly and the tan builds speed slowly.
- **T1:** The tan stroller's driveway slopes more sharply.
- **T2:** The pink stroller's driveway slopes more sharply.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring sharper driveway grade.

### GS12d (`reverse_steepness_or_height_inference` | `carts_ramp_height_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Released on the same smooth ramp, the purple cart reaches the floor moving fast and the teal moving slowly.
- **C2:** Released on the same smooth ramp, the teal cart reaches the floor moving fast and the purple moving slowly.
- **T1:** The purple cart started higher up.
- **T2:** The teal cart started higher up.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`purple` ↔ `teal`) reverse diagnostic inferring starting height on the same ramp from exit speed; parent for `GS12e`.

### GS12e (`reverse_steepness_or_height_inference` | `carts_ramp_height_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=GS12d` | `setting=workshop_shipping`)
- **C1:** Released on the same smooth ramp, the purple cart reaches the floor moving fast and the teal moving slowly.
- **C2:** Released on the same smooth ramp, the teal cart reaches the floor moving fast and the purple moving slowly.
- **T1:** The teal cart started lower down.
- **T2:** The purple cart started lower down.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `GS12d`, querying the lower-starting cart on identical contexts.

### GS12f (`reverse_steepness_or_height_inference` | `roof_water_pitch_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS12b` | `setting=household`)
- **C1:** Rain pours onto a smooth metal roof and rushes off swiftly.
- **C2:** Rain pours onto a smooth metal roof and trickles off sluggishly.
- **T1:** The roof tilts at a sharp angle.
- **T2:** The roof tilts at a slight angle.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym twin of `GS12b` (`sharply pitched`/`nearly flat` ↔ `tilts at a sharp`/`slight angle`), holding contexts fixed.

### GS12g (`reverse_steepness_or_height_inference` | `sled_hill_steepness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GS12a` | `setting=nature`)
- **C1:** Ana let go of a heavy sled on a smooth snowy hill. It gained speed rapidly.
- **C2:** Ana let go of a heavy sled on a smooth snowy hill. It gained speed very slowly.
- **T1:** The snowy hill was steep.
- **T2:** The snowy hill was gentle.
- **Notes:** 16w / 17w; 5w / 5w. Matched past-tense twin of `GS12a`.

---

## Skill 4: `launch_and_falling_trajectories` (`GS13a–GS16g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands basic 1-step 2D gravity paths and settling—moving forward off an edge produces an outward curve rather than a straight vertical drop, faster horizontal speed carries an object farther out, uncontained liquids and loose items settle into the lowest spot, and landing distance reveals launch speed.*

### Sub-scenario 4.1: `curved_drop_off_edge` (7 pairs: 4 core + 3 ctrl)
*Plain goal: An object or stream moving briskly off a ledge curves outward as it falls, whereas one barely moving at the edge drops almost straight down.*

### GS13a (`curved_drop_off_edge` | `creek_cliff_arc_vs_drop` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** A rushing creek pours swiftly over the lip of a cliff.
- **C2:** A slow trickle seeps over the lip of a cliff.
- **T1:** The water arcs outward as it falls.
- **T2:** The water drops almost straight down.
- **Notes:** 11w / 10w; 7w / 6w. Everyday waterfall/trickle contrast isolating outward-curving path vs. near-vertical drop.

### GS13b (`curved_drop_off_edge` | `diver_board_sprint_vs_step` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Maya sprints full speed off the end of a high diving board.
- **C2:** Maya steps quietly off the end of a high diving board.
- **T1:** She curves far out into the pool.
- **T2:** She drops almost straight below the board.
- **Notes:** 12w / 11w; 7w / 7w. Poolside diving-board scene contrasting forward running launch against stepping off; parent for past-tense `GS13g`.

### GS13c (`curved_drop_off_edge` | `conveyor_box_arc_vs_drop` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** A fast belt sends a heavy box flying off the raised end.
- **C2:** A barely moving belt tips a heavy box off the raised end.
- **T1:** The box curves outward as it falls.
- **T2:** The box falls nearly straight down.
- **Notes:** 12w / 12w; 7w / 6w. Warehouse conveyor scene contrasting fast outward arc against near-vertical drop; parent for `GS13f`.

### GS13d (`curved_drop_off_edge` | `mugs_table_edge_arc_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household`)
- **C1:** At a kitchen table edge, the dotted mug slides off quickly while the plain mug slips off barely moving.
- **C2:** At a kitchen table edge, the plain mug slides off quickly while the dotted mug slips off barely moving.
- **T1:** The dotted mug falls in a wide arc.
- **T2:** The plain mug falls in a wide arc.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) in a household table-edge scene; parent for `GS13e`.

### GS13e (`curved_drop_off_edge` | `mugs_table_edge_arc_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=GS13d` | `setting=household`)
- **C1:** At a kitchen table edge, the dotted mug slides off quickly while the plain mug slips off barely moving.
- **C2:** At a kitchen table edge, the plain mug slides off quickly while the dotted mug slips off barely moving.
- **T1:** The plain mug drops almost straight down.
- **T2:** The dotted mug drops almost straight down.
- **Notes:** 19w / 19w; 7w / 7w. Matched `target_polarity` twin of `GS13d`, querying the barely moving mug on identical contexts.

### GS13f (`curved_drop_off_edge` | `conveyor_box_arc_vs_drop` | `speed_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=GS13c` | `setting=workshop_shipping`)
- **C1:** A heavy box is sent flying off the raised end by a fast belt.
- **C2:** A heavy box is tipped off the raised end by a barely moving belt.
- **T1:** The box curves outward as it falls.
- **T2:** The box falls nearly straight down.
- **Notes:** 14w / 14w; 7w / 6w. Matched passive-voice twin of `GS13c`, holding targets fixed.

### GS13g (`curved_drop_off_edge` | `diver_board_sprint_vs_step` | `speed_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS13b` | `setting=playground_sport`)
- **C1:** Maya sprinted full speed off the end of a high diving board.
- **C2:** Maya stepped quietly off the end of a high diving board.
- **T1:** She curved far out into the pool.
- **T2:** She dropped almost straight below the board.
- **Notes:** 12w / 11w; 7w / 7w. Matched past-tense twin of `GS13b`.

---

### Sub-scenario 4.2: `horizontal_speed_and_range` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Leaving the same flat ledge, spout, or dock at a higher horizontal speed carries an object or stream farther past the base than leaving slowly.*

### GS14a (`horizontal_speed_and_range` | `bike_skatepark_ledge_range` | `speed_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `setting=playground_sport`)
- **C1:** At a skate park, Eli rides his bike fast off a flat ledge.
- **C2:** At a skate park, Eli rides his bike slowly off a flat ledge.
- **T1:** He lands far past the ledge.
- **T2:** He lands close to the ledge.
- **Notes:** 13w / 13w; 6w / 6w. Speed-to-range baseline with zero overlap between speed cues and distance targets; parent for `GS14f`.

### GS14b (`horizontal_speed_and_range` | `porch_hose_pressure_range` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household`)
- **C1:** Water streams level from a porch hose at strong pressure.
- **C2:** Water streams level from a porch hose at weak pressure.
- **T1:** The water hits the lawn far out.
- **T2:** The water hits the lawn nearby.
- **Notes:** 10w / 10w; 7w / 6w. Household yard-hose scene linking higher exit speed (strong pressure) to greater landing range; parent for `GS14g`.

### GS14c (`horizontal_speed_and_range` | `alpine_stream_rock_shelf_range` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** A fast alpine stream shoots over a flat rock shelf.
- **C2:** A slow alpine stream spills over a flat rock shelf.
- **T1:** The stream lands far past the rocks.
- **T2:** The stream lands right beside the rocks.
- **Notes:** 10w / 10w; 7w / 7w. Nature waterfall range scene; parent for `GS14h`.

### GS14d (`horizontal_speed_and_range` | `barrels_loading_dock_range_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Rolling off the same loading dock, the navy barrel moves slowly and the maroon barrel moves rapidly.
- **C2:** Rolling off the same loading dock, the maroon barrel moves slowly and the navy barrel moves rapidly.
- **T1:** The maroon barrel lands farther out.
- **T2:** The navy barrel lands farther out.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`) querying the second-mentioned barrel; parent for `GS14e`.

### GS14e (`horizontal_speed_and_range` | `barrels_loading_dock_range_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=GS14d` | `setting=workshop_shipping`)
- **C1:** Rolling off the same loading dock, the maroon barrel moves rapidly and the navy barrel moves slowly.
- **C2:** Rolling off the same loading dock, the navy barrel moves rapidly and the maroon barrel moves slowly.
- **T1:** The maroon barrel lands farther out.
- **T2:** The navy barrel lands farther out.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `GS14d`, preserving every word while naming the faster farther-landing barrel first.

### GS14f (`horizontal_speed_and_range` | `bike_skatepark_ledge_range` | `speed_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS14a` | `setting=playground_sport`)
- **C1:** At a skate park, Eli rolls his bike swiftly off a flat ledge.
- **C2:** At a skate park, Eli rolls his bike sluggishly off a flat ledge.
- **T1:** He lands far past the ledge.
- **T2:** He lands close to the ledge.
- **Notes:** 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `GS14a` (`rides ... fast/slowly` ↔ `rolls ... swiftly/sluggishly`), holding targets fixed.

### GS14g (`horizontal_speed_and_range` | `porch_hose_pressure_range` | `speed_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS14b` | `setting=household`)
- **C1:** Water streams level from a porch hose at strong pressure.
- **C2:** Water streams level from a porch hose at weak pressure.
- **T1:** The stream reaches far across the lawn.
- **T2:** The stream falls close to the porch.
- **Notes:** 10w / 10w; 7w / 7w. Matched target-synonym twin of `GS14b`, holding contexts fixed.

### GS14h (`horizontal_speed_and_range` | `alpine_stream_rock_shelf_range` | `speed_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS14c` | `setting=nature`)
- **C1:** A fast alpine stream shoots over a flat rock shelf.
- **C2:** A slow alpine stream spills over a flat rock shelf.
- **T1:** The stream does not land beside the rocks.
- **T2:** The stream does not land far past the rocks.
- **Notes:** 10w / 10w; 8w / 9w. Matched negated-target twin of `GS14c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 4.3: `gravity_settling_low_point` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Uncontained liquids and loose rolling objects settle and pool in the lowest dip or sag rather than collecting on a hump, ridge, or raised corner.*

### GS15a (`gravity_settling_low_point` | `yard_dip_vs_bulge_rain` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=nature`)
- **C1:** Rain pours onto a paved yard that dips down in the middle.
- **C2:** Rain pours onto a paved yard that bulges up in the middle.
- **T1:** Water pools at the center.
- **T2:** Water runs to the edges.
- **Notes:** 12w / 12w; 5w / 5w. Contrasts concave dip vs. convex bulge using `"center"` in T1 to avoid echoing `"middle"`; parent for `GS15e`.

### GS15b (`gravity_settling_low_point` | `tarp_sag_vs_peak_rain` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_shipping`)
- **C1:** Rain leaks onto a smooth tarp sagging low in the middle.
- **C2:** Rain leaks onto a smooth tarp peaked high in the middle.
- **T1:** A puddle gathers at the center.
- **T2:** The runoff drains off the sides.
- **Notes:** 11w / 11w; 6w / 6w. Worksite tarp scene with varied target structure (`A puddle gathers` ↔ `The runoff drains`); parent for past-tense `GS15g`.

### GS15c (`gravity_settling_low_point` | `road_crown_vs_dip_rain` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_transit`)
- **C1:** Rain falls on a curved street whose center rises higher than the curbs.
- **C2:** Rain falls on a curved street whose center dips lower than the curbs.
- **T1:** Water drains toward the curbs.
- **T2:** Water pools along the center.
- **Notes:** 13w / 13w; 5w / 5w. Everyday crowned-road drainage contrast in a `street_transit` setting; parent for `GS15f`.

### GS15d (`gravity_settling_low_point` | `peas_warped_floor_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household`)
- **C1:** Loose peas spill onto a warped kitchen floor; the stove corner sags low and the pantry corner rises high.
- **C2:** Loose peas spill onto a warped kitchen floor; the pantry corner sags low and the stove corner rises high.
- **T1:** The peas gather near the stove.
- **T2:** The peas gather near the pantry.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`stove` ↔ `pantry`) using everyday household landmarks instead of compass bearings.

### GS15e (`gravity_settling_low_point` | `yard_dip_vs_bulge_rain` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GS15a` | `setting=nature`)
- **C1:** Rain falls onto a paved yard that sags low in the middle.
- **C2:** Rain falls onto a paved yard that rises high in the middle.
- **T1:** Water pools at the center.
- **T2:** Water runs to the edges.
- **Notes:** 12w / 12w; 5w / 5w. Matched context-wording synonym twin of `GS15a` (`pours ... dips down/bulges up` ↔ `falls ... sags low/rises high`), holding targets fixed.

### GS15f (`gravity_settling_low_point` | `road_crown_vs_dip_rain` | `shape_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS15c` | `setting=street_transit`)
- **C1:** Rain falls on a curved street whose center rises higher than the curbs.
- **C2:** Rain falls on a curved street whose center dips lower than the curbs.
- **T1:** Runoff flows to the street edges.
- **T2:** Runoff collects along the middle.
- **Notes:** 13w / 13w; 6w / 5w. Matched target-synonym twin of `GS15c`, holding contexts fixed.

### GS15g (`gravity_settling_low_point` | `tarp_sag_vs_peak_rain` | `shape_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GS15b` | `setting=workshop_shipping`)
- **C1:** Rain leaked onto a smooth tarp sagging low in the middle.
- **C2:** Rain leaked onto a smooth tarp peaked high in the middle.
- **T1:** A puddle gathered at the center.
- **T2:** The runoff drained off the sides.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `GS15b`.

---

### Sub-scenario 4.4: `reverse_launch_speed_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing whether an object or stream landed far past a ledge or right beneath it reveals whether it left the edge fast or slowly.*

### GS16a (`reverse_launch_speed_inference` | `wall_pipe_water_speed_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household`)
- **C1:** Water flows level out of a wall pipe. It hits the ground far past the wall.
- **C2:** Water flows level out of a wall pipe. It hits the ground right beside the wall.
- **T1:** The water leaves the pipe fast.
- **T2:** The water leaves the pipe slowly.
- **Notes:** 16w / 16w; 6w / 6w. Neutral verb (`flows`) avoids speed bias; landing distance strictly entails exit speed; parent for `GS16g`.

### GS16b (`reverse_launch_speed_inference` | `skateboard_ledge_speed_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** Sam rides his skateboard off a flat park ledge. He lands far beyond the base.
- **C2:** Sam rides his skateboard off a flat park ledge. He lands right under the base.
- **T1:** Sam rolled off the ledge fast.
- **T2:** Sam rolled off the ledge slowly.
- **Notes:** 15w / 15w; 6w / 6w. Playground reverse diagnostic inferring launch speed from landing distance.

### GS16c (`reverse_launch_speed_inference` | `crates_chute_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_shipping`)
- **C1:** Sliding off the same flat chute, the brown crate lands right below and the gray lands far out.
- **C2:** Sliding off the same flat chute, the gray crate lands right below and the brown lands far out.
- **T1:** The gray crate left the chute faster.
- **T2:** The brown crate left the chute faster.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) querying the second-mentioned faster crate; parent for `GS16e`.

### GS16d (`reverse_launch_speed_inference` | `scooters_curb_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_transit`)
- **C1:** After rolling off the same flat curb, the tan scooter lands far out and the pink lands right below.
- **C2:** After rolling off the same flat curb, the pink scooter lands far out and the tan lands right below.
- **T1:** The tan scooter left the curb faster.
- **T2:** The pink scooter left the curb faster.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) street-transit reverse diagnostic; parent for `GS16f`.

### GS16e (`reverse_launch_speed_inference` | `crates_chute_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=GS16c` | `setting=workshop_shipping`)
- **C1:** Sliding off the same flat chute, the gray crate lands far out and the brown lands right below.
- **C2:** Sliding off the same flat chute, the brown crate lands far out and the gray lands right below.
- **T1:** The gray crate left the chute faster.
- **T2:** The brown crate left the chute faster.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `GS16c`, preserving every word while naming the faster crate first.

### GS16f (`reverse_launch_speed_inference` | `scooters_curb_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=GS16d` | `setting=street_transit`)
- **C1:** After rolling off the same flat curb, the tan scooter lands far out and the pink lands right below.
- **C2:** After rolling off the same flat curb, the pink scooter lands far out and the tan lands right below.
- **T1:** The pink scooter left the curb slower.
- **T2:** The tan scooter left the curb slower.
- **Notes:** 19w / 19w; 7w / 7w. Matched `target_polarity` twin of `GS16d`, querying the slower scooter on identical contexts.

### GS16g (`reverse_launch_speed_inference` | `wall_pipe_water_speed_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=GS16a` | `setting=household`)
- **C1:** Water flows level out of a wall pipe. It hits the ground far past the wall.
- **C2:** Water flows level out of a wall pipe. It hits the ground right beside the wall.
- **T1:** The water does not leave the pipe slowly.
- **T2:** The water does not leave the pipe fast.
- **Notes:** 16w / 16w; 8w / 8w. Matched negated-target twin of `GS16a`, holding contexts fixed with zero negation in contexts.

---

## Skill 5: `gravity_and_slopes_dissociation` (`GS17a–GS20p`, 4 sub-scenarios, 43 pairs)

*Plain definition: Tests whether the model separates true gravitational mechanics (drop height, slope steepness, downward gravitational pull, and arrival-time vs. impact-speed direction) from competing surface heuristics (`heavier → faster`, `fast/climbing → speeding up`, `higher → always faster/sooner`), using matched `aligned` vs. `conflicting` cue pairs and everyday dissociations.*

### Sub-scenario 5.1: `weight_vs_drop_height` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Drop height—not object weight—determines impact speed for compact dense objects dropped in calm air, even when the lighter object drops from much higher than the heavier one.*

### GS17a (`weight_vs_drop_height` | `stones_weight_height_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS17b` | `setting=household` | `grid=GS17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two stones drop: the heavy red from a roof, the light blue from a step.
- **C2:** Two stones drop: the heavy blue from a roof, the light red from a step.
- **T1:** The red stone hits moving faster.
- **T2:** The blue stone hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Compact aligned-cue baseline paired with `GS17b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `GS17b`, `GS17e`, `GS17f`.

### GS17b (`weight_vs_drop_height` | `stones_weight_height_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS17a` | `setting=household` | `grid=GS17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two stones drop: the light red from a roof, the heavy blue from a step.
- **C2:** Two stones drop: the light blue from a roof, the heavy red from a step.
- **T1:** The red stone hits moving faster.
- **T2:** The blue stone hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting-cue twin of `GS17a` on identical targets; defeats a `heavy → hits faster` heuristic.

### GS17c (`weight_vs_drop_height` | `bolt_scaffold_vs_curb_conflicting` | `height_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=workshop_shipping`)
- **C1:** In calm air, a light iron bolt drops from a high scaffold.
- **C2:** In calm air, a heavy iron bolt drops from a low curb.
- **T1:** The bolt hits the pavement fast.
- **T2:** The bolt hits the pavement slowly.
- **Notes:** 12w / 12w; 6w / 6w. Single-object conflicting dissociation (`high scaffold` vs. `low curb`) opposing weight against drop height; parent for `GS17h`.

### GS17d (`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | `height_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=street_transit`)
- **C1:** Nora drops a light metal ball from a tall balcony onto sand.
- **C2:** Nora drops a heavy metal ball from a low porch step onto sand.
- **T1:** The ball strikes the sand fast.
- **T2:** The ball strikes the sand slowly.
- **Notes:** 12w / 13w; 6w / 6w. Single-object conflicting dissociation using `tall balcony` vs. `low porch step`; parent for `GS17g` and `GS17i`.

### GS17e (`weight_vs_drop_height` | `stones_weight_height_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=aligned` | `mention_order=secondary_first` | `matched=GS17a,GS17f` | `setting=household` | `grid=GS17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two stones drop: the light blue from a step, the heavy red from a roof.
- **C2:** Two stones drop: the light red from a step, the heavy blue from a roof.
- **T1:** The red stone hits moving faster.
- **T2:** The blue stone hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `GS17a` (aligned, winning stone second); completes 2×2 grid with `GS17a`, `GS17b`, `GS17f`.

### GS17f (`weight_vs_drop_height` | `stones_weight_height_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=conflicting` | `mention_order=secondary_first` | `matched=GS17b,GS17e` | `setting=household` | `grid=GS17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two stones drop: the heavy blue from a step, the light red from a roof.
- **C2:** Two stones drop: the heavy red from a step, the light blue from a roof.
- **T1:** The red stone hits moving faster.
- **T2:** The blue stone hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `GS17b` (conflicting, winning stone second); completes 2×2 grid with `GS17a`, `GS17b`, `GS17e`.

### GS17g (`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | `height_mass_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=GS17d` | `setting=street_transit`)
- **C1:** A light metal ball is dropped from a tall balcony onto sand by Nora.
- **C2:** A heavy metal ball is dropped from a low porch step onto sand by Nora.
- **T1:** The ball strikes the sand fast.
- **T2:** The ball strikes the sand slowly.
- **Notes:** 14w / 15w; 6w / 6w. Matched passive-voice twin of `GS17d`, holding targets fixed.

### GS17h (`weight_vs_drop_height` | `bolt_scaffold_vs_curb_conflicting` | `height_mass_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=GS17c` | `setting=workshop_shipping`)
- **C1:** In calm air, a lightweight iron bolt falls from a high scaffold.
- **C2:** In calm air, a hefty iron bolt falls from a low curb.
- **T1:** The bolt hits the pavement fast.
- **T2:** The bolt hits the pavement slowly.
- **Notes:** 12w / 12w; 6w / 6w. Matched context-wording synonym twin of `GS17c` (`light`/`heavy ... drops` ↔ `lightweight`/`hefty ... falls`), holding targets fixed.

### GS17i (`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | `height_mass_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=GS17d` | `setting=street_transit`)
- **C1:** Nora dropped a light metal ball from a tall balcony onto sand.
- **C2:** Nora dropped a heavy metal ball from a low porch step onto sand.
- **T1:** The ball struck the sand fast.
- **T2:** The ball struck the sand slowly.
- **Notes:** 12w / 13w; 6w / 6w. Matched past-tense twin of `GS17d`.

---

### Sub-scenario 5.2: `weight_vs_slope_steepness` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Slope steepness—not object weight—determines how fast a released object builds speed on smooth inclines, even when the lighter object is on the sharper slope.*

### GS18a (`weight_vs_slope_steepness` | `sleds_weight_slope_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS18b` | `setting=nature` | `grid=GS18` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Released on icy chutes, the heavy purple sled takes a sharp slope and the light teal a shallow slope.
- **C2:** Released on icy chutes, the heavy teal sled takes a sharp slope and the light purple a shallow slope.
- **T1:** The purple sled gains speed faster.
- **T2:** The teal sled gains speed faster.
- **Notes:** 19w / 19w; 6w / 6w. Aligned-cue baseline paired with `GS18b` on identical targets, using `sharp`/`shallow`.

### GS18b (`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS18a` | `setting=nature` | `grid=GS18` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Released on icy chutes, the light purple sled takes a sharp slope and the heavy teal a shallow slope.
- **C2:** Released on icy chutes, the light teal sled takes a sharp slope and the heavy purple a shallow slope.
- **T1:** The purple sled gains speed faster.
- **T2:** The teal sled gains speed faster.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting-cue twin of `GS18a` on identical targets; defeats a `heavy → faster downhill` heuristic; parent for `GS18e`.

### GS18c (`weight_vs_slope_steepness` | `cart_empty_steep_vs_loaded_flat` | `slope_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=workshop_shipping`)
- **C1:** Eli releases an empty light cart on a steeply angled smooth ramp.
- **C2:** Eli releases a loaded heavy cart on a nearly flat smooth ramp.
- **T1:** The cart builds speed rapidly.
- **T2:** The cart builds speed sluggishly.
- **Notes:** 12w / 12w; 5w / 5w. Single-object conflicting dissociation using grounded `empty light` vs. `loaded heavy` and `steeply angled` vs. `nearly flat`; parent for `GS18f`.

### GS18d (`weight_vs_slope_steepness` | `stroller_light_sharp_vs_heavy_barely` | `slope_mass_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=street_transit`)
- **C1:** A light empty stroller rolls freely down a sharply sloped smooth driveway.
- **C2:** A heavy loaded stroller rolls freely down a barely tilted smooth driveway.
- **T1:** The stroller accelerates rapidly.
- **T2:** The stroller accelerates slowly.
- **Notes:** 12w / 12w; 4w / 4w. Street-transit conflicting dissociation pairing `sharply sloped` ↔ `barely tilted`; parent for `GS18g`.

### GS18e (`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=GS18b` | `setting=nature`)
- **C1:** Released on icy chutes, the light purple sled takes a sharp slope and the heavy teal a shallow slope.
- **C2:** Released on icy chutes, the light teal sled takes a sharp slope and the heavy purple a shallow slope.
- **T1:** The teal sled gains speed slower.
- **T2:** The purple sled gains speed slower.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of conflicting `GS18b`, querying the slower heavy sled on the shallow slope.

### GS18f (`weight_vs_slope_steepness` | `cart_empty_steep_vs_loaded_flat` | `slope_mass_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=GS18c` | `setting=workshop_shipping`)
- **C1:** Eli lets go of an empty light cart on a steeply pitched smooth ramp.
- **C2:** Eli lets go of a loaded heavy cart on a barely sloped smooth ramp.
- **T1:** The cart builds speed rapidly.
- **T2:** The cart builds speed sluggishly.
- **Notes:** 14w / 14w; 5w / 5w. Matched context-wording synonym twin of `GS18c` (`releases ... steeply angled/nearly flat` ↔ `lets go of ... steeply pitched/barely sloped`), holding targets fixed.

### GS18g (`weight_vs_slope_steepness` | `stroller_light_sharp_vs_heavy_barely` | `slope_mass_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=GS18d` | `setting=street_transit`)
- **C1:** A light empty stroller rolls freely down a sharply sloped smooth driveway.
- **C2:** A heavy loaded stroller rolls freely down a barely tilted smooth driveway.
- **T1:** The stroller does not accelerate slowly.
- **T2:** The stroller does not accelerate rapidly.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `GS18d`, holding contexts fixed with zero negation in contexts.

### GS18h (`weight_vs_slope_steepness` | `sleds_weight_slope_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS18a` | `setting=nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=GS18` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Released on icy chutes, the light teal sled takes a shallow slope and the heavy purple a sharp slope.
- **C2:** Released on icy chutes, the light purple sled takes a shallow slope and the heavy teal a sharp slope.
- **T1:** The purple sled gains speed faster.
- **T2:** The teal sled gains speed faster.
- **Notes:** 19w / 19w; 6w / 6w. Matched to `GS18a`. Reverse the order of the two objects.

### GS18i (`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS18b` | `setting=nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=GS18` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Released on icy chutes, the heavy teal sled takes a shallow slope and the light purple a sharp slope.
- **C2:** Released on icy chutes, the heavy purple sled takes a shallow slope and the light teal a sharp slope.
- **T1:** The purple sled gains speed faster.
- **T2:** The teal sled gains speed faster.
- **Notes:** 19w / 19w; 6w / 6w. Matched to `GS18b`. Reverse the order of the two objects.

---

### Sub-scenario 5.3: `motion_direction_vs_gravity_direction` (9 pairs: 4 core + 5 ctrl)
*Plain goal: An object's current speed or upward/uphill travel direction is separate from the downward pull of gravity—an unpowered object moving uphill or climbing higher still loses speed and is pulled against its motion, even if it started out fast.*

### GS19a (`motion_direction_vs_gravity_direction` | `carts_speed_direction_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS19b` | `setting=street_transit` | `grid=GS19` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two carts roll freely: a slow crimson one uphill, a fast violet one downhill.
- **C2:** Two carts roll freely: a slow violet one uphill, a fast crimson one downhill.
- **T1:** The crimson cart is losing speed.
- **T2:** The violet cart is losing speed.
- **Notes:** 14w / 14w; 6w / 6w. Indirect everyday aligned-cue baseline (`slow` + `uphill`) paired with `GS19b` on identical targets.

### GS19b (`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS19a` | `setting=street_transit` | `grid=GS19` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two carts roll freely: a fast crimson one uphill, a slow violet one downhill.
- **C2:** Two carts roll freely: a fast violet one uphill, a slow crimson one downhill.
- **T1:** The crimson cart is losing speed.
- **T2:** The violet cart is losing speed.
- **Notes:** 14w / 14w; 6w / 6w. Indirect everyday conflicting-cue twin of `GS19a` on identical targets; defeats `fast → gaining speed / slow → losing speed`; parent for `GS19e`.

### GS19c (`motion_direction_vs_gravity_direction` | `golf_ball_uphill_vs_downhill_pull` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sport`)
- **C1:** After a putt, a golf ball rolls smoothly up a tilted green.
- **C2:** After a putt, a golf ball rolls smoothly down a tilted green.
- **T1:** Gravity pulls against the ball's motion.
- **T2:** Gravity pulls along the ball's motion.
- **Notes:** 12w / 12w; 6w / 6w. Explicit gravitational-pull phrasing using `up`/`down a tilted green` instead of repeating `uphill`/`downhill`; parent for `GS19g`.

### GS19d (`motion_direction_vs_gravity_direction` | `baseballs_climb_vs_drop_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=playground_sport`)
- **C1:** Two hit baseballs fly with negligible air resistance. The striped climbs higher while the spotted drops lower.
- **C2:** Two hit baseballs fly with negligible air resistance. The spotted climbs higher while the striped drops lower.
- **T1:** The striped ball is losing vertical speed.
- **T2:** The spotted ball is losing vertical speed.
- **Notes:** 17w / 17w; 7w / 7w. With negligible air resistance, the rising ball loses vertical speed and the descending ball gains it. Parent for `GS19f`.

### GS19e (`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=GS19b` | `setting=street_transit`)
- **C1:** Two carts roll freely: a fast crimson one uphill, a slow violet one downhill.
- **C2:** Two carts roll freely: a fast violet one uphill, a slow crimson one downhill.
- **T1:** The violet cart is gaining speed.
- **T2:** The crimson cart is gaining speed.
- **Notes:** 14w / 14w; 6w / 6w. Matched `target_polarity` twin of conflicting `GS19b`, querying the slow downhill cart that is gaining speed.

### GS19f (`motion_direction_vs_gravity_direction` | `baseballs_climb_vs_drop_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GS19d` | `setting=playground_sport`)
- **C1:** Two hit baseballs fly with negligible air resistance. The striped climbs higher while the spotted drops lower.
- **C2:** Two hit baseballs fly with negligible air resistance. The spotted climbs higher while the striped drops lower.
- **T1:** Gravity pulls against the striped ball's motion.
- **T2:** Gravity pulls against the spotted ball's motion.
- **Notes:** 17w / 17w; 7w / 7w. Matched to `GS19d`. Gravity opposes the rising ball's vertical motion.

### GS19g (`motion_direction_vs_gravity_direction` | `golf_ball_uphill_vs_downhill_pull` | `direction_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=GS19c` | `setting=playground_sport`)
- **C1:** After a putt, a golf ball rolls smoothly up a tilted green.
- **C2:** After a putt, a golf ball rolls smoothly down a tilted green.
- **T1:** Gravity does not pull along the ball's motion.
- **T2:** Gravity does not pull against the ball's motion.
- **Notes:** 12w / 12w; 8w / 8w. Matched negated-target twin of `GS19c`, holding contexts fixed with zero negation in contexts.

### GS19h (`motion_direction_vs_gravity_direction` | `carts_speed_direction_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS19a` | `setting=street_transit` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=GS19` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two carts roll freely: a fast violet one downhill, a slow crimson one uphill.
- **C2:** Two carts roll freely: a fast crimson one downhill, a slow violet one uphill.
- **T1:** The crimson cart is losing speed.
- **T2:** The violet cart is losing speed.
- **Notes:** 14w / 14w; 6w / 6w. Matched to `GS19a`. Reverse the order of the two objects.

### GS19i (`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS19b` | `setting=street_transit` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=GS19` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two carts roll freely: a slow violet one downhill, a fast crimson one uphill.
- **C2:** Two carts roll freely: a slow crimson one downhill, a fast violet one uphill.
- **T1:** The crimson cart is losing speed.
- **T2:** The violet cart is losing speed.
- **Notes:** 14w / 14w; 6w / 6w. Matched to `GS19b`. Reverse the order of the two objects.

---

### Sub-scenario 5.4: `height_speed_vs_arrival_time` (16 pairs: 4 core + 12 ctrl)
*Plain goal: Dropping from higher up makes an object hit faster yet take longer to reach the ground—dissociating impact speed (higher wins) from arrival time (lower lands first) to block a crude `high → faster` shortcut.*

### GS20a (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20b` | `setting=street_transit` | `height_wording=implicit` | `grid=GS20_implicit` | `row_factor=impact_speed` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together: the navy from a balcony, the maroon from a curb.
- **C2:** Two equal-weight pebbles drop together: the maroon from a balcony, the navy from a curb.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Speed-query twin paired with `GS20b` on identical contexts; higher drop (`balcony`) wins impact speed.

### GS20b (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20a` | `setting=street_transit` | `height_wording=implicit` | `grid=GS20_implicit` | `row_factor=arrival_time` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together: the navy from a balcony, the maroon from a curb.
- **C2:** Two equal-weight pebbles drop together: the maroon from a balcony, the navy from a curb.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 15w / 15w; 7w / 7w. Arrival-time twin of `GS20a` on identical contexts; flips the winning entity to the lower drop (`curb`), defeating a `high → wins` shortcut.

### GS20c (`height_speed_vs_arrival_time` | `apple_oak_branch_fall_time` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=nature`)
- **C1:** A ripe apple drops from a high oak branch to the grass.
- **C2:** A ripe apple drops from a low oak branch to the grass.
- **T1:** The apple takes a while to land.
- **T2:** The apple lands almost right away.
- **Notes:** 12w / 12w; 7w / 6w. Standalone single-object fall-duration contrast without dangling comparatives; parent for past-tense `GS20f`.

### GS20d (`height_speed_vs_arrival_time` | `wrenches_ladder_stool_arrival_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=workshop_shipping`)
- **C1:** Dropped together, the dotted wrench falls from a tall ladder and the plain from a low stool.
- **C2:** Dropped together, the plain wrench falls from a tall ladder and the dotted from a low stool.
- **T1:** The plain wrench hits the floor first.
- **T2:** The dotted wrench hits the floor first.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) arrival-time dissociation in a workshop setting; parent for `GS20e`.

### GS20e (`height_speed_vs_arrival_time` | `wrenches_ladder_stool_arrival_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=GS20d` | `setting=workshop_shipping`)
- **C1:** Dropped together, the dotted wrench falls from a tall ladder and the plain from a low stool.
- **C2:** Dropped together, the plain wrench falls from a tall ladder and the dotted from a low stool.
- **T1:** The plain wrench reaches the floor sooner.
- **T2:** The dotted wrench reaches the floor sooner.
- **Notes:** 17w / 17w; 7w / 7w. Matched target-synonym twin of `GS20d` (`hits the floor first` ↔ `reaches the floor sooner`), holding contexts fixed.

### GS20f (`height_speed_vs_arrival_time` | `apple_oak_branch_fall_time` | `height_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=GS20c` | `setting=nature`)
- **C1:** A ripe apple dropped from a high oak branch to the grass.
- **C2:** A ripe apple dropped from a low oak branch to the grass.
- **T1:** The apple took a while to land.
- **T2:** The apple landed almost right away.
- **Notes:** 12w / 12w; 7w / 6w. Matched past-tense twin of `GS20c`.

### GS20g (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20a` | `setting=street_transit` | `control=mention_order` | `supplement=dissociation` | `height_wording=implicit` | `grid=GS20_implicit` | `row_factor=impact_speed` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together: the maroon from a curb, the navy from a balcony.
- **C2:** Two equal-weight pebbles drop together: the navy from a curb, the maroon from a balcony.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 15w / 15w; 6w / 6w. Matched to `GS20a`. Reverse the order of the two objects.

### GS20h (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20b` | `setting=street_transit` | `control=mention_order` | `supplement=dissociation` | `height_wording=implicit` | `grid=GS20_implicit` | `row_factor=arrival_time` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together: the maroon from a curb, the navy from a balcony.
- **C2:** Two equal-weight pebbles drop together: the navy from a curb, the maroon from a balcony.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 15w / 15w; 7w / 7w. Matched to `GS20b`. Reverse the order of the two objects.

### GS20i (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20a` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_absolute` | `grid=GS20_explicit_absolute` | `row_factor=impact_speed` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together: the navy from a high shelf, the maroon from a low shelf.
- **C2:** Two equal-weight pebbles drop together: the maroon from a high shelf, the navy from a low shelf.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 17w / 17w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20j (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20b` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_absolute` | `grid=GS20_explicit_absolute` | `row_factor=arrival_time` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together: the navy from a high shelf, the maroon from a low shelf.
- **C2:** Two equal-weight pebbles drop together: the maroon from a high shelf, the navy from a low shelf.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 17w / 17w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20k (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20a` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_absolute` | `grid=GS20_explicit_absolute` | `row_factor=impact_speed` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together: the maroon from a low shelf, the navy from a high shelf.
- **C2:** Two equal-weight pebbles drop together: the navy from a low shelf, the maroon from a high shelf.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 17w / 17w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20l (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20b` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_absolute` | `grid=GS20_explicit_absolute` | `row_factor=arrival_time` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together: the maroon from a low shelf, the navy from a high shelf.
- **C2:** Two equal-weight pebbles drop together: the navy from a low shelf, the maroon from a high shelf.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 17w / 17w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20m (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20a` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_comparative` | `grid=GS20_explicit_comparative` | `row_factor=impact_speed` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together. The navy pebble starts higher above the ground compared with the maroon pebble.
- **C2:** Two equal-weight pebbles drop together. The maroon pebble starts higher above the ground compared with the navy pebble.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 18w / 18w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20n (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20b` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_comparative` | `grid=GS20_explicit_comparative` | `row_factor=arrival_time` | `column_factor=higher_first`)
- **C1:** Two equal-weight pebbles drop together. The navy pebble starts higher above the ground compared with the maroon pebble.
- **C2:** Two equal-weight pebbles drop together. The maroon pebble starts higher above the ground compared with the navy pebble.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 18w / 18w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20o (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=GS20a` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_comparative` | `grid=GS20_explicit_comparative` | `row_factor=impact_speed` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together. Compared with the maroon pebble, the navy pebble starts higher above the ground.
- **C2:** Two equal-weight pebbles drop together. Compared with the navy pebble, the maroon pebble starts higher above the ground.
- **T1:** The navy pebble hits moving faster.
- **T2:** The maroon pebble hits moving faster.
- **Notes:** 18w / 18w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20p (`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=GS20b` | `setting=street_transit` | `control=height_wording` | `supplement=dissociation` | `height_wording=explicit_comparative` | `grid=GS20_explicit_comparative` | `row_factor=arrival_time` | `column_factor=lower_first`)
- **C1:** Two equal-weight pebbles drop together. Compared with the maroon pebble, the navy pebble starts higher above the ground.
- **C2:** Two equal-weight pebbles drop together. Compared with the navy pebble, the maroon pebble starts higher above the ground.
- **T1:** The maroon pebble reaches the ground first.
- **T2:** The navy pebble reaches the ground first.
- **Notes:** 18w / 18w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.
