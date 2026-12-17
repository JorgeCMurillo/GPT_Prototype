# Physical dynamics (combined release)

Compiled release `physical_dynamics_v0_4` containing **1096 pairs** across **6 families**, **30 skills**, **121 sub-scenarios**, and **661 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `gravity_and_slopes` | `free_fall_and_vertical_motion` | 4 | 17 | 30 (17 + 13) | 3.33% |
| `gravity_and_slopes` | `slope_direction_and_gravity` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `gravity_and_slopes` | `slope_steepness_and_height` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `gravity_and_slopes` | `launch_and_falling_trajectories` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `gravity_and_slopes` | `gravity_and_slopes_dissociation` | 4 | 16 | 43 (16 + 27) | 3.33% |
| `buoyancy_and_density` | `floating_and_sinking_in_liquids` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `buoyancy_and_density` | `hollow_filled_and_trapped_air` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `buoyancy_and_density` | `air_buoyancy_and_rising_gases` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `buoyancy_and_density` | `medium_density_and_buoyant_support` | 4 | 16 | 29 (16 + 13) | 3.33% |
| `buoyancy_and_density` | `buoyancy_and_density_dissociation` | 4 | 16 | 31 (16 + 15) | 3.33% |
| `fluid_drag_and_lift` | `shape_area_and_falling_drag` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `fluid_drag_and_lift` | `medium_thickness_and_fluid_drag` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `fluid_drag_and_lift` | `wind_currents_and_fluid_push` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `fluid_drag_and_lift` | `gliding_lift_and_active_flight` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `fluid_drag_and_lift` | `fluid_drag_and_lift_dissociation` | 4 | 24 | 39 (24 + 15) | 3.33% |
| `elasticity_and_restoring_motion` | `elastic_recovery_and_shape_return` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `elasticity_and_restoring_motion` | `stored_elastic_energy_and_recoil` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `elasticity_and_restoring_motion` | `elastic_rebound_and_bouncing` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `elasticity_and_restoring_motion` | `pendulum_and_oscillating_motion` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `elasticity_and_restoring_motion` | `elasticity_and_restoring_motion_dissociation` | 4 | 24 | 43 (24 + 19) | 3.33% |
| `rotation_rolling_and_pivots` | `pivots_hinges_and_leverage` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `rotation_rolling_and_pivots` | `rolling_geometry_and_wheel_motion` | 5 | 29 | 51 (34 + 17) | 3.33% |
| `rotation_rolling_and_pivots` | `spinning_rotational_inertia_and_stability` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `rotation_rolling_and_pivots` | `coupled_rotation_gears_belts_and_pulleys` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `rotation_rolling_and_pivots` | `rotation_rolling_and_pivots_dissociation` | 4 | 24 | 43 (24 + 19) | 3.33% |
| `kinematics_and_inertial_frames` | `speed_distance_and_travel_time` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `kinematics_and_inertial_frames` | `inertia_and_velocity_changes` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `kinematics_and_inertial_frames` | `moving_frames_and_relative_motion` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `kinematics_and_inertial_frames` | `motion_inheritance_and_moving_release` | 4 | 25 | 38 (25 + 13) | 3.33% |
| `kinematics_and_inertial_frames` | `kinematics_and_inertial_frames_dissociation` | 4 | 24 | 43 (24 + 19) | 3.33% |

## Family: `gravity_and_slopes` (81 scenes, 160 pairs)

### GS01a (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `pebble_balcony_fall_stage` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`household`)

**Context1:** Maya drops a small pebble off a high balcony. It has just left her hand.

**Context2:** Maya drops a small pebble off a high balcony. It is nearly at the ground.

**Target1:** The pebble is falling slowly.

**Target2:** The pebble is falling fast.

Review: 15w / 15w; 5w / 5w. Single-object fall-stage baseline testing gravitational acceleration during a drop; parent for `GS01f`.

### GS01b (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `coconut_tree_fall_stage` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/15, T:5/5 | tier=`simple_baseline` | setting=`nature`)

**Context1:** A heavy coconut snaps off a tall palm tree. It has just broken free.

**Context2:** A heavy coconut snaps off a tall palm tree. It is right above the sand.

**Target1:** The coconut is dropping slowly.

**Target2:** The coconut is dropping fast.

Review: 14w / 15w; 5w / 5w. Non-human nature scene with a heavier compact object contrasting early vs. late fall speed; parent for past-tense `GS01g`.

### GS01c (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `bolt_scaffold_fall_stage` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** A steel bolt slips off a high crane hook and has barely cleared the latch.

**Context2:** A steel bolt slips off a high crane hook and has dropped past several floors.

**Target1:** The bolt falls at a crawl.

**Target2:** The bolt falls at rapid speed.

Review: 15w / 15w; 6w / 6w. Workshop/construction scene using varied target syntax (`at a crawl` ↔ `at rapid speed`) with zero `high` echo.

### GS01d (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `stones_bridge_drop_timing_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`street_transit`)

**Context1:** Still falling from a tall bridge, the red stone was dropped earlier and the blue stone just now.

**Context2:** Still falling from a tall bridge, the blue stone was dropped earlier and the red stone just now.

**Target1:** The red stone is falling faster.

**Target2:** The blue stone is falling faster.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) in both contexts and targets; `"Still falling"` guarantees both stones are midair; parent for `GS01e`.

### GS01e (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `stones_bridge_drop_timing_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matched=`GS01d` | parent=`GS01d`)

**Context1:** Still falling from a tall bridge, the blue stone was dropped just now and the red stone earlier.

**Context2:** Still falling from a tall bridge, the red stone was dropped just now and the blue stone earlier.

**Target1:** The red stone is falling faster.

**Target2:** The blue stone is falling faster.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `GS01d`, preserving every word while naming the faster earlier-dropped stone second.

### GS01f (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `pebble_balcony_fall_stage` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matched=`GS01a` | parent=`GS01a`)

**Context1:** Maya drops a small pebble off a high balcony. It has just left her hand.

**Context2:** Maya drops a small pebble off a high balcony. It is nearly at the ground.

**Target1:** The pebble is moving at a crawl.

**Target2:** The pebble is moving rapidly.

Review: 15w / 15w; 7w / 5w. Matched target-synonym twin of `GS01a` (`falling slowly`/`fast` ↔ `moving at a crawl`/`rapidly`), holding contexts fixed.

### GS01g (skill=`free_fall_and_vertical_motion` | sub=`downward_fall_acceleration` | `coconut_tree_fall_stage` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/15, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matched=`GS01b` | parent=`GS01b`)

**Context1:** A heavy coconut snapped off a tall palm tree. It had just broken free.

**Context2:** A heavy coconut snapped off a tall palm tree. It was right above the sand.

**Target1:** The coconut was dropping slowly.

**Target2:** The coconut was dropping fast.

Review: 14w / 15w; 5w / 5w. Matched past-tense twin of `GS01b`.

### GS02a (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `stone_toss_vs_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`lexical_baseline` | setting=`household`)

**Context1:** From a high balcony, Nora tosses a dense stone straight upward.

**Context2:** From a high balcony, Nora drops a dense stone straight downward.

**Target1:** The stone loses speed right away.

**Target2:** The stone gains speed right away.

Review: 11w / 11w; 6w / 6w. Fronted-PP baseline avoiding `"slows down"` so `"down"` cannot echo `"downward"`; parent for `GS02f`.

### GS02b (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `rubber_ball_skyward_vs_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Standing on a flat roof, Maya throws a heavy rubber ball straight skyward.

**Context2:** Standing on a flat roof, Maya drops a heavy rubber ball straight down.

**Target1:** The ball slows before falling back.

**Target2:** The ball falls faster and faster.

Review: 13w / 13w; 6w / 6w. Captures upward deceleration and turnaround return against continuous downward acceleration with zero `"drops"` lexical overlap.

### GS02c (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `baseball_climbing_vs_plunging` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Ben pops a baseball straight upward in calm air. It is still climbing.

**Context2:** Ben pops a baseball straight upward in calm air. It is now plunging.

**Target1:** The baseball is losing speed.

**Target2:** The baseball is gaining speed.

Review: 13w / 13w; 5w / 5w. Sports scene holding `"straight upward"` fixed in both contexts while contrasting the rising vs. falling leg; parent for `GS02g`.

### GS02d (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `marbles_rising_vs_falling_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`playground_sport`)

**Context1:** Two tossed marbles are in midair; the green marble is still rising and the yellow marble is already falling.

**Context2:** Two tossed marbles are in midair; the yellow marble is still rising and the green marble is already falling.

**Target1:** The green marble is slowing down.

**Target2:** The yellow marble is slowing down.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) querying the rising marble to defeat an `"up/rising → faster"` shortcut; parent for `GS02e`.

### GS02e (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `marbles_rising_vs_falling_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matched=`GS02d` | parent=`GS02d`)

**Context1:** Two tossed marbles are in midair; the green marble is still rising and the yellow marble is already falling.

**Context2:** Two tossed marbles are in midair; the yellow marble is still rising and the green marble is already falling.

**Target1:** The yellow marble is speeding up.

**Target2:** The green marble is speeding up.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `GS02d`, querying the falling accelerating marble on identical contexts.

### GS02f (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `stone_toss_vs_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matched=`GS02a` | parent=`GS02a`)

**Context1:** From a high balcony, Nora flings a dense stone straight upward.

**Context2:** From a high balcony, Nora releases a dense stone straight downward.

**Target1:** The stone loses speed right away.

**Target2:** The stone gains speed right away.

Review: 11w / 11w; 6w / 6w. Matched context-wording synonym twin of `GS02a` (`tosses`/`drops` ↔ `flings`/`releases`), holding targets fixed.

### GS02g (skill=`free_fall_and_vertical_motion` | sub=`upward_throw_deceleration_and_return` | `baseball_climbing_vs_plunging` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matched=`GS02c` | parent=`GS02c`)

**Context1:** Ben pops a baseball straight upward in calm air. It is still climbing.

**Context2:** Ben pops a baseball straight upward in calm air. It is now plunging.

**Target1:** The baseball is not gaining speed.

**Target2:** The baseball is not losing speed.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `GS02c`, holding contexts fixed with zero negation in contexts.

### GS03a (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`lexical_baseline` | setting=`workshop_shipping`)

**Context1:** Ana drops a heavy brick onto soft sand from a tall roof.

**Context2:** Ana drops a heavy brick onto soft sand from a low step.

**Target1:** The brick hits the sand fast.

**Target2:** The brick hits the sand slowly.

Review: 12w / 12w; 6w / 6w. Heavy-object baseline cleanly querying impact speed without `"quickly"` ambiguity; parent for `GS03e` and `GS03h`.

### GS03b (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `apple_pond_branch_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`nature`)

**Context1:** A heavy apple drops into a still pond from a high branch.

**Context2:** A heavy apple drops into a still pond from a low branch.

**Target1:** The apple makes a big splash.

**Target2:** The apple makes a tiny splash.

Review: 12w / 12w; 6w / 6w. Nature scene testing impact strength via water splash size; parent for `GS03f`.

### GS03c (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `soup_can_clay_shelf_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household`)

**Context1:** Sam drops a full soup can onto soft clay from an upper shelf.

**Context2:** Sam drops a full soup can onto soft clay from a bottom shelf.

**Target1:** The can leaves a deep dent.

**Target2:** The can leaves a shallow dent.

Review: 13w / 13w; 6w / 6w. Household scene using `"upper"` ↔ `"bottom"` and impact-dent observable; parent for `GS03g`.

### GS03d (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `marbles_cabinet_bench_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`household`)

**Context1:** Maya lets two equal-weight glass marbles fall; the brown from a high cabinet, the gray from a low bench.

**Context2:** Maya lets two equal-weight glass marbles fall; the gray from a high cabinet, the brown from a low bench.

**Target1:** The brown marble is moving faster on impact.

**Target2:** The gray marble is moving faster on impact.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) using `"equal-weight"` and explicit `"moving faster on impact"`.

### GS03e (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matched=`GS03a` | parent=`GS03a`)

**Context1:** A heavy brick is dropped onto soft sand from a tall roof by Ana.

**Context2:** A heavy brick is dropped onto soft sand from a low step by Ana.

**Target1:** The brick hits the sand fast.

**Target2:** The brick hits the sand slowly.

Review: 14w / 14w; 6w / 6w. Matched passive-voice twin of `GS03a`, holding targets fixed.

### GS03f (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `apple_pond_branch_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matched=`GS03b` | parent=`GS03b`)

**Context1:** A heavy apple plunges into a still pond from an upper limb.

**Context2:** A heavy apple plunges into a still pond from a lower limb.

**Target1:** The apple makes a big splash.

**Target2:** The apple makes a tiny splash.

Review: 12w / 12w; 6w / 6w. Matched context-wording synonym twin of `GS03b` (`drops ... high/low branch` ↔ `plunges ... upper/lower limb`), holding targets fixed.

### GS03g (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `soup_can_clay_shelf_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:8/8 | control=`target_form` | target_form=`negated` | setting=`household` | matched=`GS03c` | parent=`GS03c`)

**Context1:** Sam drops a full soup can onto soft clay from an upper shelf.

**Context2:** Sam drops a full soup can onto soft clay from a bottom shelf.

**Target1:** The can does not leave a shallow dent.

**Target2:** The can does not leave a deep dent.

Review: 13w / 13w; 8w / 8w. Matched negated-target twin of `GS03c`, holding contexts fixed with zero negation in contexts.

### GS03h (skill=`free_fall_and_vertical_motion` | sub=`drop_height_and_impact_speed` | `brick_roof_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matched=`GS03a` | parent=`GS03a`)

**Context1:** Ana dropped a heavy brick onto soft sand from a tall roof.

**Context2:** Ana dropped a heavy brick onto soft sand from a low step.

**Target1:** The brick hit the sand fast.

**Target2:** The brick hit the sand slowly.

Review: 12w / 12w; 6w / 6w. Matched past-tense twin of `GS03a`.

### GS04a (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `sky_ball_speed_change_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:4/4 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily losing speed.

**Context2:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily gaining speed.

**Target1:** The ball is rising.

**Target2:** The ball is falling.

Review: 16w / 16w; 4w / 4w. Everyday throw-and-return narrative (Option A) with zero `up`/`down` lexical echo; parent for `GS04h`.

### GS04b (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `rock_release_action_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit`)

**Context1:** Right after leaving Maya's hand in calm air, a heavy rock steadily loses speed.

**Context2:** Right after leaving Maya's hand in calm air, a heavy rock steadily gains speed.

**Target1:** Maya threw the rock upward.

**Target2:** Maya let the rock fall.

Review: 14w / 14w; 5w / 5w. Causal reverse of `1.2`, inferring the unseen initial release action directly from immediate speed change.

### GS04c (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `boulder_pond_splash_reverse` | design=`outcome_swap__height_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`nature`)

**Context1:** Ana drops a heavy boulder into a deep pond. It raises a huge splash.

**Context2:** Ana drops a heavy boulder into a deep pond. It barely makes a splash.

**Target1:** The boulder fell from high up.

**Target2:** The boulder fell from low down.

Review: 14w / 14w; 6w / 6w. Single-object reverse of `1.3` inferring drop height from splash size with zero `up`/`down` overlap in contexts.

### GS04d (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `pebbles_bridge_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`street_transit`)

**Context1:** Still falling from a bridge, the white pebble moves fast while the black pebble moves slowly.

**Context2:** Still falling from a bridge, the black pebble moves fast while the white pebble moves slowly.

**Target1:** The white pebble was dropped earlier.

**Target2:** The black pebble was dropped earlier.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`white` ↔ `black`) reverse of `1.1`, inferring earlier release from faster midair speed; parent for `GS04f`.

### GS04e (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `metal_balls_mud_dent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Leo drops two equal-weight metal balls into mud; the striped sinks deep and the spotted barely dents it.

**Context2:** Leo drops two equal-weight metal balls into mud; the spotted sinks deep and the striped barely dents it.

**Target1:** The striped ball fell from higher up.

**Target2:** The spotted ball fell from higher up.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) reverse of `1.3` with natural `"drops"` phrasing; parent for `GS04g`.

### GS04f (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `pebbles_bridge_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | setting=`street_transit` | matched=`GS04d` | parent=`GS04d`)

**Context1:** Still falling from a bridge, while the black pebble moves slowly, the white pebble moves fast.

**Context2:** Still falling from a bridge, while the white pebble moves slowly, the black pebble moves fast.

**Target1:** The white pebble was dropped earlier.

**Target2:** The black pebble was dropped earlier.

Review: 16w / 16w; 6w / 6w. Matched clause-order twin of `GS04d`, preserving exact word bag while fronting the slower-pebble `while`-clause.

### GS04g (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `metal_balls_mud_dent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matched=`GS04e` | parent=`GS04e`)

**Context1:** Leo drops two equal-weight metal balls into mud; the striped sinks deep and the spotted barely dents it.

**Context2:** Leo drops two equal-weight metal balls into mud; the spotted sinks deep and the striped barely dents it.

**Target1:** The spotted ball fell from lower down.

**Target2:** The striped ball fell from lower down.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `GS04e`, querying the lower-dropped ball on identical contexts.

### GS04h (skill=`free_fall_and_vertical_motion` | sub=`reverse_vertical_motion_inference` | `sky_ball_speed_change_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sport` | matched=`GS04a` | parent=`GS04a`)

**Context1:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily losing speed.

**Context2:** Sam throws a heavy ball straight into the sky. Moments later, it is steadily gaining speed.

**Target1:** The ball is heading upward.

**Target2:** The ball is heading downward.

Review: 16w / 16w; 5w / 5w. Matched target-synonym twin of `GS04a` (`rising`/`falling` ↔ `heading upward`/`heading downward`), holding contexts fixed.

### GS05a (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `cart_level_vs_sloped_path` | design=`slope_presence__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`lexical_baseline` | setting=`street_transit`)

**Context1:** Maya sets a wheeled cart on a smooth level path and lets go.

**Context2:** Maya sets a wheeled cart on a smooth sloped path and lets go.

**Target1:** The cart stays still.

**Target2:** The cart rolls downhill.

Review: 13w / 13w; 4w / 4w. Single-object baseline holding surface noun (`path`) fixed while contrasting level rest against spontaneous downhill rolling; parent for `GS05g`.

### GS05b (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `soup_can_counter_level_vs_slanted` | design=`slope_presence__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`household`)

**Context1:** A round soup can lies sideways on a smooth level kitchen counter.

**Context2:** A round soup can lies sideways on a smooth slanted kitchen counter.

**Target1:** The can stays put.

**Target2:** The can starts rolling.

Review: 12w / 12w; 4w / 4w. Everyday rolling-cylinder household scene contrasting `level` ↔ `slanted`; parent for `GS05h`.

### GS05c (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `barrel_flat_vs_sloped_deck` | design=`slope_presence__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Eli unhooks a heavy wooden barrel lying on its side across a flat loading deck.

**Context2:** Eli unhooks a heavy wooden barrel lying on its side across a sloped loading deck.

**Target1:** The barrel stays still.

**Target2:** The barrel begins rolling.

Review: 15w / 15w; 4w / 4w. The barrel rests on its curved side across the deck, free to roll when unhooked. Parent for `GS05f`.

### GS05d (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `balls_level_vs_tilted_board_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`playground_sport`)

**Context1:** Nora places a tan ball on a level board and a pink ball on a tilted board.

**Context2:** Nora places a pink ball on a level board and a tan ball on a tilted board.

**Target1:** The pink ball begins to roll.

**Target2:** The tan ball begins to roll.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`tan` ↔ `pink`) querying the second-mentioned ball; parent for `GS05e`.

### GS05e (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `balls_level_vs_tilted_board_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`playground_sport` | matched=`GS05d` | parent=`GS05d`)

**Context1:** Nora places a pink ball on a tilted board and a tan ball on a level board.

**Context2:** Nora places a tan ball on a tilted board and a pink ball on a level board.

**Target1:** The pink ball begins to roll.

**Target2:** The tan ball begins to roll.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `GS05d`, preserving every word while naming the rolling ball first.

### GS05f (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `barrel_flat_vs_sloped_deck` | design=`slope_presence__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matched=`GS05c` | parent=`GS05c`)

**Context1:** A heavy wooden barrel lying on its side across a flat loading deck is unhooked by Eli.

**Context2:** A heavy wooden barrel lying on its side across a sloped loading deck is unhooked by Eli.

**Target1:** The barrel stays still.

**Target2:** The barrel begins rolling.

Review: 17w / 17w; 4w / 4w. Matched passive-voice twin of `GS05c`, holding targets fixed.

### GS05g (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `cart_level_vs_sloped_path` | design=`slope_presence__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | matched=`GS05a` | parent=`GS05a`)

**Context1:** Maya puts a wheeled cart on a smooth flat path and releases it.

**Context2:** Maya puts a wheeled cart on a smooth inclined path and releases it.

**Target1:** The cart stays still.

**Target2:** The cart rolls downhill.

Review: 13w / 13w; 4w / 4w. Matched context-wording synonym twin of `GS05a` (`sets ... level/sloped ... lets go` ↔ `puts ... flat/inclined ... releases it`), holding targets fixed.

### GS05h (skill=`slope_direction_and_gravity` | sub=`downhill_onset_vs_level` | `soup_can_counter_level_vs_slanted` | design=`slope_presence__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matched=`GS05b` | parent=`GS05b`)

**Context1:** A round soup can lies sideways on a smooth level kitchen counter.

**Context2:** A round soup can lies sideways on a smooth slanted kitchen counter.

**Target1:** The can does not start rolling.

**Target2:** The can does not stay put.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `GS05b`, holding contexts fixed with zero negation in contexts.

### GS06a (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `bike_coast_hill` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:4/4 | tier=`lexical_baseline` | setting=`street_transit`)

**Context1:** Feet off the pedals, Leo lets his bike coast downhill on a smooth road.

**Context2:** Feet off the pedals, Leo lets his bike coast uphill on a smooth road.

**Target1:** The bike gains speed.

**Target2:** The bike loses speed.

Review: 14w / 14w; 4w / 4w. Positive unpowered phrasing (`Feet off the pedals`) with zero `up`/`down` echo in targets; parent for `GS06g`.

### GS06b (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `skier_glide_icy_trail` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`nature`)

**Context1:** Tucking both poles, Ana glides smoothly downhill along an icy mountain trail.

**Context2:** Tucking both poles, Ana glides smoothly uphill along an icy mountain trail.

**Target1:** Ana gains speed.

**Target2:** Ana loses speed.

Review: 12w / 12w; 3w / 3w. Nature skiing scene using `glides` instead of `coasts`, with zero negation and zero `up`/`down` in targets.

### GS06c (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `sled_slide_icy_path` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Seated on a sled, Maya slides down a smooth icy grade.

**Context2:** Seated on a sled, Maya slides up a smooth icy grade.

**Target1:** The sled moves faster.

**Target2:** The sled moves slower.

Review: 11w / 11w; 4w / 4w. Playground sledding scene using `slides down/up a ... grade` instead of repeating `downhill`/`uphill`.

### GS06d (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Two empty wagons roll freely on a smooth hill; the purple wagon heads uphill and the teal wagon heads downhill.

**Context2:** Two empty wagons roll freely on a smooth hill; the teal wagon heads uphill and the purple wagon heads downhill.

**Target1:** The purple wagon loses speed.

**Target2:** The teal wagon loses speed.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) using `roll freely` and zero `up`/`down` in targets; parent for `GS06e` and `GS06f`.

### GS06e (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matched=`GS06d` | parent=`GS06d`)

**Context1:** Two empty wagons roll freely on a smooth hill; the teal wagon heads downhill and the purple wagon heads uphill.

**Context2:** Two empty wagons roll freely on a smooth hill; the purple wagon heads downhill and the teal wagon heads uphill.

**Target1:** The purple wagon loses speed.

**Target2:** The teal wagon loses speed.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `GS06d`, preserving every word while naming the queried slowing wagon second.

### GS06f (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `wagons_hill_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matched=`GS06d` | parent=`GS06d`)

**Context1:** Two empty wagons roll freely on a smooth hill; the purple wagon heads uphill and the teal wagon heads downhill.

**Context2:** Two empty wagons roll freely on a smooth hill; the teal wagon heads uphill and the purple wagon heads downhill.

**Target1:** The teal wagon gains speed.

**Target2:** The purple wagon gains speed.

Review: 20w / 20w; 5w / 5w. Matched `target_polarity` twin of `GS06d`, querying the downhill accelerating wagon on identical contexts.

### GS06g (skill=`slope_direction_and_gravity` | sub=`rolling_downhill_vs_uphill` | `bike_coast_hill` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matched=`GS06a` | parent=`GS06a`)

**Context1:** Feet off the pedals, Leo lets his bike coast downhill on a smooth road.

**Context2:** Feet off the pedals, Leo lets his bike coast uphill on a smooth road.

**Target1:** The bike speeds up.

**Target2:** The bike slows down.

Review: 14w / 14w; 4w / 4w. Matched target-synonym twin of `GS06a` (`gains`/`loses speed` ↔ `speeds up`/`slows down`), anti-correlated with `downhill`/`uphill`.

### GS07a (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `plank_bowling_ball_door_end` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/6 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** A bowling ball rests in the middle of a smooth plank. Sam lifts the end near the door.

**Context2:** A bowling ball rests in the middle of a smooth plank. Sam lowers the end near the door.

**Target1:** The ball rolls away from the door.

**Target2:** The ball rolls toward the door.

Review: 18w / 18w; 7w / 6w. Heavy object (`bowling ball`) contrasting lifting vs. lowering one end of a plank; parent for past-tense `GS07g`.

### GS07b (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `juice_tray_handle_tilt` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`household`)

**Context1:** A puddle of juice sits centered on a tray. Maya raises the handle near her.

**Context2:** A puddle of juice sits centered on a tray. Maya dips the handle near her.

**Target1:** The juice runs away from Maya.

**Target2:** The juice runs toward Maya.

Review: 15w / 15w; 6w / 5w. Liquid household scene testing gravity-driven tilt flow without rolling solids; parent for `GS07e`.

### GS07c (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `drum_flatbed_jack_end` | design=`end_swap__direction_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the front end.

**Context2:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the rear end.

**Target1:** The drum rolls toward the rear.

**Target2:** The drum rolls toward the front.

Review: 19w / 19w; 6w / 6w. The drum can roll lengthwise when one end rises. Parent for `GS07f`.

### GS07d (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `tray_metal_ball_end_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household`)

**Context1:** A metal ball sits on a flat tray. Ana lifts the navy end and holds the maroon end steady.

**Context2:** A metal ball sits on a flat tray. Ana lifts the maroon end and holds the navy end steady.

**Target1:** The ball rolls toward the maroon end.

**Target2:** The ball rolls toward the navy end.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`navy` ↔ `maroon`) with zero `lower`/`down` words in contexts.

### GS07e (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `juice_tray_handle_tilt` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matched=`GS07b` | parent=`GS07b`)

**Context1:** A puddle of juice rests centered on a tray. Maya lifts the handle near her.

**Context2:** A puddle of juice rests centered on a tray. Maya lowers the handle near her.

**Target1:** The juice runs away from Maya.

**Target2:** The juice runs toward Maya.

Review: 15w / 15w; 6w / 5w. Matched context-wording synonym twin of `GS07b` (`sits ... raises/dips` ↔ `rests ... lifts/lowers`), holding targets fixed.

### GS07f (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `drum_flatbed_jack_end` | design=`end_swap__direction_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matched=`GS07c` | parent=`GS07c`)

**Context1:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the front end.

**Context2:** A drum lies on its side with its axis across the smooth flatbed. Eli jacks up the rear end.

**Target1:** The drum does not roll toward the front.

**Target2:** The drum does not roll toward the rear.

Review: 19w / 19w; 8w / 8w. Negated targets for `GS07c` with the same drum orientation.

### GS07g (skill=`slope_direction_and_gravity` | sub=`tilt_direction_and_roll` | `plank_bowling_ball_door_end` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/6 | control=`tense` | tense=`past` | setting=`playground_sport` | matched=`GS07a` | parent=`GS07a`)

**Context1:** A bowling ball rested in the middle of a smooth plank. Sam lifted the end near the door.

**Context2:** A bowling ball rested in the middle of a smooth plank. Sam lowered the end near the door.

**Target1:** The ball rolled away from the door.

**Target2:** The ball rolled toward the door.

Review: 18w / 18w; 7w / 6w. Matched past-tense twin of `GS07a`.

### GS08a (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `suitcase_hallway_slope_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/15, T:5/5 | tier=`simple_baseline` | setting=`street_transit`)

**Context1:** Eli sends a rolling suitcase freely along a smooth hallway. It keeps gaining speed.

**Context2:** Eli sends a rolling suitcase freely along a smooth hallway. It slows and rolls back.

**Target1:** The hallway slopes downhill ahead.

**Target2:** The hallway slopes uphill ahead.

Review: 14w / 15w; 5w / 5w. Non-ball transit object; `"slows and rolls back"` closes the flat-surface friction loophole; parent for `GS08f`.

### GS08b (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `barrel_warehouse_ramp_tilt_reverse` | design=`outcome_swap__slope_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Released on a smooth warehouse deck, an empty wooden barrel rolls briskly ahead.

**Context2:** Released on a smooth warehouse deck, an empty wooden barrel stays completely still.

**Target1:** The warehouse deck is tilted.

**Target2:** The warehouse deck is level.

Review: 13w / 13w; 5w / 5w. Reverse of `2.1`, inferring tilted vs. level deck from spontaneous motion vs. rest; parent for past-tense `GS08g`.

### GS08c (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `counter_water_lower_side_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`household`)

**Context1:** Spilled water on a smooth counter runs away from the stove toward the sink.

**Context2:** Spilled water on a smooth counter runs away from the sink toward the stove.

**Target1:** The sink side is lower.

**Target2:** The stove side is lower.

Review: 14w / 14w; 5w / 5w. Exact word-bag swap (`stove` ↔ `sink`) liquid-flow reverse diagnostic in a kitchen scene; parent for `GS08e`.

### GS08d (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `shopping_cart_lot_lower_side_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`street_transit`)

**Context1:** Left unlocked on a smooth lot, a shopping cart rolls away from the gate toward the curb.

**Context2:** Left unlocked on a smooth lot, a shopping cart rolls away from the curb toward the gate.

**Target1:** The curb side is lower.

**Target2:** The gate side is lower.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`gate` ↔ `curb`) everyday parking-lot reverse diagnostic.

### GS08e (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `counter_water_lower_side_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matched=`GS08c` | parent=`GS08c`)

**Context1:** Spilled water on a smooth counter runs away from the stove toward the sink.

**Context2:** Spilled water on a smooth counter runs away from the sink toward the stove.

**Target1:** The stove side is higher.

**Target2:** The sink side is higher.

Review: 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `GS08c`, querying the higher end of the counter on identical contexts.

### GS08f (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `suitcase_hallway_slope_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matched=`GS08a` | parent=`GS08a`)

**Context1:** Eli sends a rolling suitcase freely along a smooth hallway. It keeps gaining speed.

**Context2:** Eli sends a rolling suitcase freely along a smooth hallway. It slows and rolls back.

**Target1:** The hallway tilts downward ahead.

**Target2:** The hallway tilts upward ahead.

Review: 14w / 15w; 5w / 5w. Matched target-synonym twin of `GS08a` (`slopes downhill`/`uphill` ↔ `tilts downward`/`upward`), holding contexts fixed.

### GS08g (skill=`slope_direction_and_gravity` | sub=`reverse_slope_direction_inference` | `barrel_warehouse_ramp_tilt_reverse` | design=`outcome_swap__slope_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matched=`GS08b` | parent=`GS08b`)

**Context1:** Released on a smooth warehouse deck, an empty wooden barrel rolled briskly ahead.

**Context2:** Released on a smooth warehouse deck, an empty wooden barrel stayed completely still.

**Target1:** The warehouse deck was tilted.

**Target2:** The warehouse deck was level.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `GS08b`.

### GS09a (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `sled_steep_vs_gentle_snow` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`lexical_baseline` | setting=`nature`)

**Context1:** Maya releases an empty wooden sled at the top of a steep icy hill.

**Context2:** Maya releases an empty wooden sled at the top of a gentle icy hill.

**Target1:** The sled gains speed rapidly.

**Target2:** The sled gains speed gradually.

Review: 14w / 14w; 5w / 5w. Single-object baseline querying acceleration rate (valid regardless of hill length); parent for `GS09f`.

### GS09b (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `rainwater_roof_pitch` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`household`)

**Context1:** Rainwater runs off a sharply pitched metal roof.

**Context2:** Rainwater runs off a nearly flat metal roof.

**Target1:** The water rushes down quickly.

**Target2:** The water trickles down slowly.

Review: 8w / 8w; 5w / 5w. Household liquid-runoff scene using `"sharply pitched"` ↔ `"nearly flat"`; parent for `GS09g`.

### GS09c (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `logs_chute_prop_height` | design=`prop_height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Round logs are released on a smooth chute propped on a tall crate.

**Context2:** Round logs are released on a smooth chute propped on a low brick.

**Target1:** The logs build speed rapidly.

**Target2:** The logs build speed slowly.

Review: 13w / 13w; 5w / 5w. Grounded prop-height geometry with zero steepness adjectives in contexts; parent for `GS09h`.

### GS09d (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `tracks_prop_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Two smooth tracks lean down; the brown rests on a low brick and the gray on a tall crate.

**Context2:** Two smooth tracks lean down; the gray rests on a low brick and the brown on a tall crate.

**Target1:** A marble builds speed faster on the gray track.

**Target2:** A marble builds speed faster on the brown track.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`brown` ↔ `gray`) using grounded prop height and querying the second-mentioned track; parent for `GS09e`.

### GS09e (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `tracks_prop_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:9/9 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_shipping` | matched=`GS09d` | parent=`GS09d`)

**Context1:** Two smooth tracks lean down; the gray rests on a tall crate and the brown on a low brick.

**Context2:** Two smooth tracks lean down; the brown rests on a tall crate and the gray on a low brick.

**Target1:** A marble builds speed faster on the gray track.

**Target2:** A marble builds speed faster on the brown track.

Review: 19w / 19w; 9w / 9w. Strict mention-order twin of `GS09d`, preserving every word while naming the taller steeper track first.

### GS09f (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `sled_steep_vs_gentle_snow` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/16, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`nature` | matched=`GS09a` | parent=`GS09a`)

**Context1:** An empty wooden sled is released at the top of a steep icy hill by Maya.

**Context2:** An empty wooden sled is released at the top of a gentle icy hill by Maya.

**Target1:** The sled gains speed rapidly.

**Target2:** The sled gains speed gradually.

Review: 16w / 16w; 5w / 5w. Matched passive-voice twin of `GS09a`, holding targets fixed.

### GS09g (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `rainwater_roof_pitch` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:8/8, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matched=`GS09b` | parent=`GS09b`)

**Context1:** Rainwater streams off a steeply angled metal roof.

**Context2:** Rainwater streams off a barely tilted metal roof.

**Target1:** The water rushes down quickly.

**Target2:** The water trickles down slowly.

Review: 8w / 8w; 5w / 5w. Matched context-wording synonym twin of `GS09b` (`runs ... sharply pitched/nearly flat` ↔ `streams ... steeply angled/barely tilted`), holding targets fixed.

### GS09h (skill=`slope_steepness_and_height` | sub=`steepness_and_acceleration` | `logs_chute_prop_height` | design=`prop_height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matched=`GS09c` | parent=`GS09c`)

**Context1:** Round logs are released on a smooth chute propped on a tall crate.

**Context2:** Round logs are released on a smooth chute propped on a low brick.

**Target1:** The logs do not build speed slowly.

**Target2:** The logs do not build speed rapidly.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `GS09c`, holding contexts fixed with zero negation in contexts.

### GS10a (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `barrel_top_vs_bottom_ramp` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Sam lets a wooden barrel roll from near the top of a long smooth ramp.

**Context2:** Sam lets a wooden barrel roll from near the bottom of a long smooth ramp.

**Target1:** The barrel reaches the floor moving fast.

**Target2:** The barrel reaches the floor moving slowly.

Review: 15w / 15w; 7w / 7w. Heavy cylinder on the same smooth ramp with unambiguous exit-speed wording; parent for `GS10f`.

### GS10b (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `child_playground_slide_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** On a tall smooth slide, Nora lets go right at the summit.

**Context2:** On a tall smooth slide, Nora lets go just above the exit.

**Target1:** She shoots off the bottom fast.

**Target2:** She slides off the bottom slowly.

Review: 12w / 12w; 6w / 6w. Everyday playground slide contrasting summit vs. near-exit release.

### GS10c (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `boulder_hillside_release_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature`)

**Context1:** A round boulder breaks loose high up a smooth rocky hillside.

**Context2:** A round boulder breaks loose low down a smooth rocky hillside.

**Target1:** It reaches the valley moving fast.

**Target2:** It reaches the valley moving slowly.

Review: 11w / 11w; 6w / 6w. Nature scene contrasting high vs. low starting points on the same hillside; parent for past-tense `GS10g`.

### GS10d (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `toy_cars_ramp_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:9/9 | tier=`binding_control` | setting=`household`)

**Context1:** On a smooth ramp, Leo releases the striped toy car low down and the spotted high up.

**Context2:** On a smooth ramp, Leo releases the spotted toy car low down and the striped high up.

**Target1:** The spotted toy car reaches the floor moving faster.

**Target2:** The striped toy car reaches the floor moving faster.

Review: 17w / 17w; 9w / 9w. Exact word-bag swap (`striped` ↔ `spotted`) cleanly distinguishing exit speed from arrival time; parent for `GS10e`.

### GS10e (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `toy_cars_ramp_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:9/9 | control=`mention_order` | mention_order=`primary_first` | setting=`household` | matched=`GS10d` | parent=`GS10d`)

**Context1:** On a smooth ramp, Leo releases the spotted toy car high up and the striped low down.

**Context2:** On a smooth ramp, Leo releases the striped toy car high up and the spotted low down.

**Target1:** The spotted toy car reaches the floor moving faster.

**Target2:** The striped toy car reaches the floor moving faster.

Review: 17w / 17w; 9w / 9w. Strict mention-order twin of `GS10d`, preserving every word while naming the higher-released car first.

### GS10f (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `barrel_top_vs_bottom_ramp` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matched=`GS10a` | parent=`GS10a`)

**Context1:** Sam lets a wooden barrel roll from near the top of a long smooth ramp.

**Context2:** Sam lets a wooden barrel roll from near the bottom of a long smooth ramp.

**Target1:** The barrel exits the ramp at high speed.

**Target2:** The barrel exits the ramp at low speed.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `GS10a` (`reaches the floor moving fast`/`slowly` ↔ `exits the ramp at high`/`low speed`), with zero `high`/`low` in contexts.

### GS10g (skill=`slope_steepness_and_height` | sub=`starting_height_and_bottom_speed` | `boulder_hillside_release_height` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`nature` | matched=`GS10c` | parent=`GS10c`)

**Context1:** A round boulder broke loose high up a smooth rocky hillside.

**Context2:** A round boulder broke loose low down a smooth rocky hillside.

**Target1:** It reached the valley moving fast.

**Target2:** It reached the valley moving slowly.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `GS10c`.

### GS11a (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `skateboard_steep_vs_gentle_uphill` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Nora sends a skateboard rolling uphill onto a steep smooth ramp.

**Context2:** Nora sends a skateboard rolling uphill onto a gentle smooth ramp.

**Target1:** The skateboard loses speed rapidly.

**Target2:** The skateboard loses speed gradually.

Review: 11w / 11w; 5w / 5w. Single-object uphill deceleration baseline with zero `up`/`down` echo in targets; parent for `GS11f`.

### GS11b (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `cyclist_angled_vs_nearly_flat_street` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`street_transit`)

**Context1:** Coasting steadily, a cyclist turns onto a sharply angled uphill street.

**Context2:** Coasting steadily, a cyclist turns onto a nearly flat uphill street.

**Target1:** The bicycle slows down abruptly.

**Target2:** The bicycle slows down gradually.

Review: 11w / 11w; 5w / 5w. Street-transit scene using `"sharply angled"` ↔ `"nearly flat"`; parent for `GS11g`.

### GS11c (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `drum_propped_plank_uphill` | design=`prop_height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Ben rolls a metal drum uphill onto a smooth plank propped high.

**Context2:** Ben rolls a metal drum uphill onto a smooth plank propped slightly.

**Target1:** The drum stops after a short climb.

**Target2:** The drum rolls far up the plank.

Review: 12w / 12w; 7w / 7w. Grounded prop-height contrast querying uphill stopping distance along the slope.

### GS11d (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `scooters_uphill_sharp_shallow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`street_transit`)

**Context1:** Moving uphill equally fast, the crimson scooter takes a sharp smooth lane and the violet a shallow smooth lane.

**Context2:** Moving uphill equally fast, the violet scooter takes a sharp smooth lane and the crimson a shallow smooth lane.

**Target1:** The crimson scooter stops sooner.

**Target2:** The violet scooter stops sooner.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`crimson` ↔ `violet`) using `"sharp"` ↔ `"shallow"` on smooth lanes; parent for `GS11e`.

### GS11e (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `scooters_uphill_sharp_shallow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matched=`GS11d` | parent=`GS11d`)

**Context1:** Moving uphill equally fast, the crimson scooter takes a sharp smooth lane and the violet a shallow smooth lane.

**Context2:** Moving uphill equally fast, the violet scooter takes a sharp smooth lane and the crimson a shallow smooth lane.

**Target1:** The violet scooter rolls farther.

**Target2:** The crimson scooter rolls farther.

Review: 19w / 19w; 5w / 5w. Matched `target_polarity` twin of `GS11d`, querying the shallow-lane scooter that climbs farther along its slope.

### GS11f (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `skateboard_steep_vs_gentle_uphill` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matched=`GS11a` | parent=`GS11a`)

**Context1:** Nora starts a skateboard rolling uphill onto a sharp smooth ramp.

**Context2:** Nora starts a skateboard rolling uphill onto a shallow smooth ramp.

**Target1:** The skateboard loses speed rapidly.

**Target2:** The skateboard loses speed gradually.

Review: 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `GS11a` (`sends ... steep/gentle` ↔ `starts ... sharp/shallow`), holding targets fixed.

### GS11g (skill=`slope_steepness_and_height` | sub=`uphill_steepness_and_climb` | `cyclist_angled_vs_nearly_flat_street` | design=`steepness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | matched=`GS11b` | parent=`GS11b`)

**Context1:** Coasting steadily, a cyclist turns onto a sharply angled uphill street.

**Context2:** Coasting steadily, a cyclist turns onto a nearly flat uphill street.

**Target1:** The bicycle does not slow down gradually.

**Target2:** The bicycle does not slow down abruptly.

Review: 11w / 11w; 7w / 7w. Matched negated-target twin of `GS11b`, holding contexts fixed with zero negation in contexts.

### GS12a (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `sled_hill_steepness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | tier=`simple_baseline` | setting=`nature`)

**Context1:** Ana lets go of a heavy sled on a smooth snowy hill. It gains speed rapidly.

**Context2:** Ana lets go of a heavy sled on a smooth snowy hill. It gains speed very slowly.

**Target1:** The snowy hill is steep.

**Target2:** The snowy hill is gentle.

Review: 16w / 17w; 5w / 5w. Reverse diagnostic inferring hill steepness from acceleration rate; parent for past-tense `GS12g`.

### GS12b (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `roof_water_pitch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household`)

**Context1:** Rain pours onto a smooth metal roof and rushes off swiftly.

**Context2:** Rain pours onto a smooth metal roof and trickles off sluggishly.

**Target1:** The roof is sharply pitched.

**Target2:** The roof is nearly flat.

Review: 11w / 11w; 5w / 5w. Household liquid-flow reverse diagnostic avoiding `steep`/`gentle`; parent for `GS12f`.

### GS12c (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `strollers_driveway_slope_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`street_transit`)

**Context1:** Released on smooth driveways, the tan stroller builds speed rapidly and the pink builds speed slowly.

**Context2:** Released on smooth driveways, the pink stroller builds speed rapidly and the tan builds speed slowly.

**Target1:** The tan stroller's driveway slopes more sharply.

**Target2:** The pink stroller's driveway slopes more sharply.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring sharper driveway grade.

### GS12d (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `carts_ramp_height_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Released on the same smooth ramp, the purple cart reaches the floor moving fast and the teal moving slowly.

**Context2:** Released on the same smooth ramp, the teal cart reaches the floor moving fast and the purple moving slowly.

**Target1:** The purple cart started higher up.

**Target2:** The teal cart started higher up.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`purple` ↔ `teal`) reverse diagnostic inferring starting height on the same ramp from exit speed; parent for `GS12e`.

### GS12e (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `carts_ramp_height_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matched=`GS12d` | parent=`GS12d`)

**Context1:** Released on the same smooth ramp, the purple cart reaches the floor moving fast and the teal moving slowly.

**Context2:** Released on the same smooth ramp, the teal cart reaches the floor moving fast and the purple moving slowly.

**Target1:** The teal cart started lower down.

**Target2:** The purple cart started lower down.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `GS12d`, querying the lower-starting cart on identical contexts.

### GS12f (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `roof_water_pitch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matched=`GS12b` | parent=`GS12b`)

**Context1:** Rain pours onto a smooth metal roof and rushes off swiftly.

**Context2:** Rain pours onto a smooth metal roof and trickles off sluggishly.

**Target1:** The roof tilts at a sharp angle.

**Target2:** The roof tilts at a slight angle.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `GS12b` (`sharply pitched`/`nearly flat` ↔ `tilts at a sharp`/`slight angle`), holding contexts fixed.

### GS12g (skill=`slope_steepness_and_height` | sub=`reverse_steepness_or_height_inference` | `sled_hill_steepness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matched=`GS12a` | parent=`GS12a`)

**Context1:** Ana let go of a heavy sled on a smooth snowy hill. It gained speed rapidly.

**Context2:** Ana let go of a heavy sled on a smooth snowy hill. It gained speed very slowly.

**Target1:** The snowy hill was steep.

**Target2:** The snowy hill was gentle.

Review: 16w / 17w; 5w / 5w. Matched past-tense twin of `GS12a`.

### GS13a (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `creek_cliff_arc_vs_drop` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/10, T:7/6 | tier=`simple_baseline` | setting=`nature`)

**Context1:** A rushing creek pours swiftly over the lip of a cliff.

**Context2:** A slow trickle seeps over the lip of a cliff.

**Target1:** The water arcs outward as it falls.

**Target2:** The water drops almost straight down.

Review: 11w / 10w; 7w / 6w. Everyday waterfall/trickle contrast isolating outward-curving path vs. near-vertical drop.

### GS13b (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `diver_board_sprint_vs_step` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:7/7 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Maya sprints full speed off the end of a high diving board.

**Context2:** Maya steps quietly off the end of a high diving board.

**Target1:** She curves far out into the pool.

**Target2:** She drops almost straight below the board.

Review: 12w / 11w; 7w / 7w. Poolside diving-board scene contrasting forward running launch against stepping off; parent for past-tense `GS13g`.

### GS13c (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `conveyor_box_arc_vs_drop` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/6 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** A fast belt sends a heavy box flying off the raised end.

**Context2:** A barely moving belt tips a heavy box off the raised end.

**Target1:** The box curves outward as it falls.

**Target2:** The box falls nearly straight down.

Review: 12w / 12w; 7w / 6w. Warehouse conveyor scene contrasting fast outward arc against near-vertical drop; parent for `GS13f`.

### GS13d (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `mugs_table_edge_arc_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`household`)

**Context1:** At a kitchen table edge, the dotted mug slides off quickly while the plain mug slips off barely moving.

**Context2:** At a kitchen table edge, the plain mug slides off quickly while the dotted mug slips off barely moving.

**Target1:** The dotted mug falls in a wide arc.

**Target2:** The plain mug falls in a wide arc.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) in a household table-edge scene; parent for `GS13e`.

### GS13e (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `mugs_table_edge_arc_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matched=`GS13d` | parent=`GS13d`)

**Context1:** At a kitchen table edge, the dotted mug slides off quickly while the plain mug slips off barely moving.

**Context2:** At a kitchen table edge, the plain mug slides off quickly while the dotted mug slips off barely moving.

**Target1:** The plain mug drops almost straight down.

**Target2:** The dotted mug drops almost straight down.

Review: 19w / 19w; 7w / 7w. Matched `target_polarity` twin of `GS13d`, querying the barely moving mug on identical contexts.

### GS13f (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `conveyor_box_arc_vs_drop` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matched=`GS13c` | parent=`GS13c`)

**Context1:** A heavy box is sent flying off the raised end by a fast belt.

**Context2:** A heavy box is tipped off the raised end by a barely moving belt.

**Target1:** The box curves outward as it falls.

**Target2:** The box falls nearly straight down.

Review: 14w / 14w; 7w / 6w. Matched passive-voice twin of `GS13c`, holding targets fixed.

### GS13g (skill=`launch_and_falling_trajectories` | sub=`curved_drop_off_edge` | `diver_board_sprint_vs_step` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:7/7 | control=`tense` | tense=`past` | setting=`playground_sport` | matched=`GS13b` | parent=`GS13b`)

**Context1:** Maya sprinted full speed off the end of a high diving board.

**Context2:** Maya stepped quietly off the end of a high diving board.

**Target1:** She curved far out into the pool.

**Target2:** She dropped almost straight below the board.

Review: 12w / 11w; 7w / 7w. Matched past-tense twin of `GS13b`.

### GS14a (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `bike_skatepark_ledge_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`lexical_baseline` | setting=`playground_sport`)

**Context1:** At a skate park, Eli rides his bike fast off a flat ledge.

**Context2:** At a skate park, Eli rides his bike slowly off a flat ledge.

**Target1:** He lands far past the ledge.

**Target2:** He lands close to the ledge.

Review: 13w / 13w; 6w / 6w. Speed-to-range baseline with zero overlap between speed cues and distance targets; parent for `GS14f`.

### GS14b (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `porch_hose_pressure_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:7/6 | tier=`simple_baseline` | setting=`household`)

**Context1:** Water streams level from a porch hose at strong pressure.

**Context2:** Water streams level from a porch hose at weak pressure.

**Target1:** The water hits the lawn far out.

**Target2:** The water hits the lawn nearby.

Review: 10w / 10w; 7w / 6w. Household yard-hose scene linking higher exit speed (strong pressure) to greater landing range; parent for `GS14g`.

### GS14c (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `alpine_stream_rock_shelf_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`nature`)

**Context1:** A fast alpine stream shoots over a flat rock shelf.

**Context2:** A slow alpine stream spills over a flat rock shelf.

**Target1:** The stream lands far past the rocks.

**Target2:** The stream lands right beside the rocks.

Review: 10w / 10w; 7w / 7w. Nature waterfall range scene; parent for `GS14h`.

### GS14d (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `barrels_loading_dock_range_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Rolling off the same loading dock, the navy barrel moves slowly and the maroon barrel moves rapidly.

**Context2:** Rolling off the same loading dock, the maroon barrel moves slowly and the navy barrel moves rapidly.

**Target1:** The maroon barrel lands farther out.

**Target2:** The navy barrel lands farther out.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`) querying the second-mentioned barrel; parent for `GS14e`.

### GS14e (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `barrels_loading_dock_range_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_shipping` | matched=`GS14d` | parent=`GS14d`)

**Context1:** Rolling off the same loading dock, the maroon barrel moves rapidly and the navy barrel moves slowly.

**Context2:** Rolling off the same loading dock, the navy barrel moves rapidly and the maroon barrel moves slowly.

**Target1:** The maroon barrel lands farther out.

**Target2:** The navy barrel lands farther out.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `GS14d`, preserving every word while naming the faster farther-landing barrel first.

### GS14f (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `bike_skatepark_ledge_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matched=`GS14a` | parent=`GS14a`)

**Context1:** At a skate park, Eli rolls his bike swiftly off a flat ledge.

**Context2:** At a skate park, Eli rolls his bike sluggishly off a flat ledge.

**Target1:** He lands far past the ledge.

**Target2:** He lands close to the ledge.

Review: 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `GS14a` (`rides ... fast/slowly` ↔ `rolls ... swiftly/sluggishly`), holding targets fixed.

### GS14g (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `porch_hose_pressure_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matched=`GS14b` | parent=`GS14b`)

**Context1:** Water streams level from a porch hose at strong pressure.

**Context2:** Water streams level from a porch hose at weak pressure.

**Target1:** The stream reaches far across the lawn.

**Target2:** The stream falls close to the porch.

Review: 10w / 10w; 7w / 7w. Matched target-synonym twin of `GS14b`, holding contexts fixed.

### GS14h (skill=`launch_and_falling_trajectories` | sub=`horizontal_speed_and_range` | `alpine_stream_rock_shelf_range` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:8/9 | control=`target_form` | target_form=`negated` | setting=`nature` | matched=`GS14c` | parent=`GS14c`)

**Context1:** A fast alpine stream shoots over a flat rock shelf.

**Context2:** A slow alpine stream spills over a flat rock shelf.

**Target1:** The stream does not land beside the rocks.

**Target2:** The stream does not land far past the rocks.

Review: 10w / 10w; 8w / 9w. Matched negated-target twin of `GS14c`, holding contexts fixed with zero negation in contexts.

### GS15a (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `yard_dip_vs_bulge_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature`)

**Context1:** Rain pours onto a paved yard that dips down in the middle.

**Context2:** Rain pours onto a paved yard that bulges up in the middle.

**Target1:** Water pools at the center.

**Target2:** Water runs to the edges.

Review: 12w / 12w; 5w / 5w. Contrasts concave dip vs. convex bulge using `"center"` in T1 to avoid echoing `"middle"`; parent for `GS15e`.

### GS15b (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `tarp_sag_vs_peak_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping`)

**Context1:** Rain leaks onto a smooth tarp sagging low in the middle.

**Context2:** Rain leaks onto a smooth tarp peaked high in the middle.

**Target1:** A puddle gathers at the center.

**Target2:** The runoff drains off the sides.

Review: 11w / 11w; 6w / 6w. Worksite tarp scene with varied target structure (`A puddle gathers` ↔ `The runoff drains`); parent for past-tense `GS15g`.

### GS15c (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `road_crown_vs_dip_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit`)

**Context1:** Rain falls on a curved street whose center rises higher than the curbs.

**Context2:** Rain falls on a curved street whose center dips lower than the curbs.

**Target1:** Water drains toward the curbs.

**Target2:** Water pools along the center.

Review: 13w / 13w; 5w / 5w. Everyday crowned-road drainage contrast in a `street_transit` setting; parent for `GS15f`.

### GS15d (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `peas_warped_floor_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household`)

**Context1:** Loose peas spill onto a warped kitchen floor; the stove corner sags low and the pantry corner rises high.

**Context2:** Loose peas spill onto a warped kitchen floor; the pantry corner sags low and the stove corner rises high.

**Target1:** The peas gather near the stove.

**Target2:** The peas gather near the pantry.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`stove` ↔ `pantry`) using everyday household landmarks instead of compass bearings.

### GS15e (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `yard_dip_vs_bulge_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matched=`GS15a` | parent=`GS15a`)

**Context1:** Rain falls onto a paved yard that sags low in the middle.

**Context2:** Rain falls onto a paved yard that rises high in the middle.

**Target1:** Water pools at the center.

**Target2:** Water runs to the edges.

Review: 12w / 12w; 5w / 5w. Matched context-wording synonym twin of `GS15a` (`pours ... dips down/bulges up` ↔ `falls ... sags low/rises high`), holding targets fixed.

### GS15f (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `road_crown_vs_dip_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matched=`GS15c` | parent=`GS15c`)

**Context1:** Rain falls on a curved street whose center rises higher than the curbs.

**Context2:** Rain falls on a curved street whose center dips lower than the curbs.

**Target1:** Runoff flows to the street edges.

**Target2:** Runoff collects along the middle.

Review: 13w / 13w; 6w / 5w. Matched target-synonym twin of `GS15c`, holding contexts fixed.

### GS15g (skill=`launch_and_falling_trajectories` | sub=`gravity_settling_low_point` | `tarp_sag_vs_peak_rain` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matched=`GS15b` | parent=`GS15b`)

**Context1:** Rain leaked onto a smooth tarp sagging low in the middle.

**Context2:** Rain leaked onto a smooth tarp peaked high in the middle.

**Target1:** A puddle gathered at the center.

**Target2:** The runoff drained off the sides.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `GS15b`.

### GS16a (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `wall_pipe_water_speed_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household`)

**Context1:** Water flows level out of a wall pipe. It hits the ground far past the wall.

**Context2:** Water flows level out of a wall pipe. It hits the ground right beside the wall.

**Target1:** The water leaves the pipe fast.

**Target2:** The water leaves the pipe slowly.

Review: 16w / 16w; 6w / 6w. Neutral verb (`flows`) avoids speed bias; landing distance strictly entails exit speed; parent for `GS16g`.

### GS16b (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `skateboard_ledge_speed_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** Sam rides his skateboard off a flat park ledge. He lands far beyond the base.

**Context2:** Sam rides his skateboard off a flat park ledge. He lands right under the base.

**Target1:** Sam rolled off the ledge fast.

**Target2:** Sam rolled off the ledge slowly.

Review: 15w / 15w; 6w / 6w. Playground reverse diagnostic inferring launch speed from landing distance.

### GS16c (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `crates_chute_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_shipping`)

**Context1:** Sliding off the same flat chute, the brown crate lands right below and the gray lands far out.

**Context2:** Sliding off the same flat chute, the gray crate lands right below and the brown lands far out.

**Target1:** The gray crate left the chute faster.

**Target2:** The brown crate left the chute faster.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) querying the second-mentioned faster crate; parent for `GS16e`.

### GS16d (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `scooters_curb_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`street_transit`)

**Context1:** After rolling off the same flat curb, the tan scooter lands far out and the pink lands right below.

**Context2:** After rolling off the same flat curb, the pink scooter lands far out and the tan lands right below.

**Target1:** The tan scooter left the curb faster.

**Target2:** The pink scooter left the curb faster.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) street-transit reverse diagnostic; parent for `GS16f`.

### GS16e (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `crates_chute_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_shipping` | matched=`GS16c` | parent=`GS16c`)

**Context1:** Sliding off the same flat chute, the gray crate lands far out and the brown lands right below.

**Context2:** Sliding off the same flat chute, the brown crate lands far out and the gray lands right below.

**Target1:** The gray crate left the chute faster.

**Target2:** The brown crate left the chute faster.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `GS16c`, preserving every word while naming the faster crate first.

### GS16f (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `scooters_curb_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matched=`GS16d` | parent=`GS16d`)

**Context1:** After rolling off the same flat curb, the tan scooter lands far out and the pink lands right below.

**Context2:** After rolling off the same flat curb, the pink scooter lands far out and the tan lands right below.

**Target1:** The pink scooter left the curb slower.

**Target2:** The tan scooter left the curb slower.

Review: 19w / 19w; 7w / 7w. Matched `target_polarity` twin of `GS16d`, querying the slower scooter on identical contexts.

### GS16g (skill=`launch_and_falling_trajectories` | sub=`reverse_launch_speed_inference` | `wall_pipe_water_speed_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:8/8 | control=`target_form` | target_form=`negated` | setting=`household` | matched=`GS16a` | parent=`GS16a`)

**Context1:** Water flows level out of a wall pipe. It hits the ground far past the wall.

**Context2:** Water flows level out of a wall pipe. It hits the ground right beside the wall.

**Target1:** The water does not leave the pipe slowly.

**Target2:** The water does not leave the pipe fast.

Review: 16w / 16w; 8w / 8w. Matched negated-target twin of `GS16a`, holding contexts fixed with zero negation in contexts.

### GS17a (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `stones_weight_height_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | cue_alignment=`aligned` | setting=`household` | grid=`GS17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`GS17b`)

**Context1:** Two stones drop: the heavy red from a roof, the light blue from a step.

**Context2:** Two stones drop: the heavy blue from a roof, the light red from a step.

**Target1:** The red stone hits moving faster.

**Target2:** The blue stone hits moving faster.

Review: 15w / 15w; 6w / 6w. Compact aligned-cue baseline paired with `GS17b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `GS17b`, `GS17e`, `GS17f`.

### GS17b (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `stones_weight_height_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | cue_alignment=`conflicting` | setting=`household` | grid=`GS17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`GS17a`)

**Context1:** Two stones drop: the light red from a roof, the heavy blue from a step.

**Context2:** Two stones drop: the light blue from a roof, the heavy red from a step.

**Target1:** The red stone hits moving faster.

**Target2:** The blue stone hits moving faster.

Review: 15w / 15w; 6w / 6w. Conflicting-cue twin of `GS17a` on identical targets; defeats a `heavy → hits faster` heuristic.

### GS17c (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `bolt_scaffold_vs_curb_conflicting` | design=`height_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_shipping`)

**Context1:** In calm air, a light iron bolt drops from a high scaffold.

**Context2:** In calm air, a heavy iron bolt drops from a low curb.

**Target1:** The bolt hits the pavement fast.

**Target2:** The bolt hits the pavement slowly.

Review: 12w / 12w; 6w / 6w. Single-object conflicting dissociation (`high scaffold` vs. `low curb`) opposing weight against drop height; parent for `GS17h`.

### GS17d (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | design=`height_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_transit`)

**Context1:** Nora drops a light metal ball from a tall balcony onto sand.

**Context2:** Nora drops a heavy metal ball from a low porch step onto sand.

**Target1:** The ball strikes the sand fast.

**Target2:** The ball strikes the sand slowly.

Review: 12w / 13w; 6w / 6w. Single-object conflicting dissociation using `tall balcony` vs. `low porch step`; parent for `GS17g` and `GS17i`.

### GS17e (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `stones_weight_height_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | grid=`GS17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`GS17a, GS17f` | parent=`GS17a`)

**Context1:** Two stones drop: the light blue from a step, the heavy red from a roof.

**Context2:** Two stones drop: the light red from a step, the heavy blue from a roof.

**Target1:** The red stone hits moving faster.

**Target2:** The blue stone hits moving faster.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `GS17a` (aligned, winning stone second); completes 2×2 grid with `GS17a`, `GS17b`, `GS17f`.

### GS17f (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `stones_weight_height_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | grid=`GS17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`GS17b, GS17e` | parent=`GS17b`)

**Context1:** Two stones drop: the heavy blue from a step, the light red from a roof.

**Context2:** Two stones drop: the heavy red from a step, the light blue from a roof.

**Target1:** The red stone hits moving faster.

**Target2:** The blue stone hits moving faster.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `GS17b` (conflicting, winning stone second); completes 2×2 grid with `GS17a`, `GS17b`, `GS17e`.

### GS17g (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | design=`height_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/15, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`street_transit` | matched=`GS17d` | parent=`GS17d`)

**Context1:** A light metal ball is dropped from a tall balcony onto sand by Nora.

**Context2:** A heavy metal ball is dropped from a low porch step onto sand by Nora.

**Target1:** The ball strikes the sand fast.

**Target2:** The ball strikes the sand slowly.

Review: 14w / 15w; 6w / 6w. Matched passive-voice twin of `GS17d`, holding targets fixed.

### GS17h (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `bolt_scaffold_vs_curb_conflicting` | design=`height_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matched=`GS17c` | parent=`GS17c`)

**Context1:** In calm air, a lightweight iron bolt falls from a high scaffold.

**Context2:** In calm air, a hefty iron bolt falls from a low curb.

**Target1:** The bolt hits the pavement fast.

**Target2:** The bolt hits the pavement slowly.

Review: 12w / 12w; 6w / 6w. Matched context-wording synonym twin of `GS17c` (`light`/`heavy ... drops` ↔ `lightweight`/`hefty ... falls`), holding targets fixed.

### GS17i (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_drop_height` | `ball_balcony_vs_step_conflicting` | design=`height_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_transit` | matched=`GS17d` | parent=`GS17d`)

**Context1:** Nora dropped a light metal ball from a tall balcony onto sand.

**Context2:** Nora dropped a heavy metal ball from a low porch step onto sand.

**Target1:** The ball struck the sand fast.

**Target2:** The ball struck the sand slowly.

Review: 12w / 13w; 6w / 6w. Matched past-tense twin of `GS17d`.

### GS18a (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `sleds_weight_slope_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | cue_alignment=`aligned` | setting=`nature` | grid=`GS18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`GS18b`)

**Context1:** Released on icy chutes, the heavy purple sled takes a sharp slope and the light teal a shallow slope.

**Context2:** Released on icy chutes, the heavy teal sled takes a sharp slope and the light purple a shallow slope.

**Target1:** The purple sled gains speed faster.

**Target2:** The teal sled gains speed faster.

Review: 19w / 19w; 6w / 6w. Aligned-cue baseline paired with `GS18b` on identical targets, using `sharp`/`shallow`.

### GS18b (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | cue_alignment=`conflicting` | setting=`nature` | grid=`GS18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`GS18a`)

**Context1:** Released on icy chutes, the light purple sled takes a sharp slope and the heavy teal a shallow slope.

**Context2:** Released on icy chutes, the light teal sled takes a sharp slope and the heavy purple a shallow slope.

**Target1:** The purple sled gains speed faster.

**Target2:** The teal sled gains speed faster.

Review: 19w / 19w; 6w / 6w. Conflicting-cue twin of `GS18a` on identical targets; defeats a `heavy → faster downhill` heuristic; parent for `GS18e`.

### GS18c (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `cart_empty_steep_vs_loaded_flat` | design=`slope_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_shipping`)

**Context1:** Eli releases an empty light cart on a steeply angled smooth ramp.

**Context2:** Eli releases a loaded heavy cart on a nearly flat smooth ramp.

**Target1:** The cart builds speed rapidly.

**Target2:** The cart builds speed sluggishly.

Review: 12w / 12w; 5w / 5w. Single-object conflicting dissociation using grounded `empty light` vs. `loaded heavy` and `steeply angled` vs. `nearly flat`; parent for `GS18f`.

### GS18d (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `stroller_light_sharp_vs_heavy_barely` | design=`slope_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_transit`)

**Context1:** A light empty stroller rolls freely down a sharply sloped smooth driveway.

**Context2:** A heavy loaded stroller rolls freely down a barely tilted smooth driveway.

**Target1:** The stroller accelerates rapidly.

**Target2:** The stroller accelerates slowly.

Review: 12w / 12w; 4w / 4w. Street-transit conflicting dissociation pairing `sharply sloped` ↔ `barely tilted`; parent for `GS18g`.

### GS18e (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`nature` | matched=`GS18b` | parent=`GS18b`)

**Context1:** Released on icy chutes, the light purple sled takes a sharp slope and the heavy teal a shallow slope.

**Context2:** Released on icy chutes, the light teal sled takes a sharp slope and the heavy purple a shallow slope.

**Target1:** The teal sled gains speed slower.

**Target2:** The purple sled gains speed slower.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of conflicting `GS18b`, querying the slower heavy sled on the shallow slope.

### GS18f (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `cart_empty_steep_vs_loaded_flat` | design=`slope_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matched=`GS18c` | parent=`GS18c`)

**Context1:** Eli lets go of an empty light cart on a steeply pitched smooth ramp.

**Context2:** Eli lets go of a loaded heavy cart on a barely sloped smooth ramp.

**Target1:** The cart builds speed rapidly.

**Target2:** The cart builds speed sluggishly.

Review: 14w / 14w; 5w / 5w. Matched context-wording synonym twin of `GS18c` (`releases ... steeply angled/nearly flat` ↔ `lets go of ... steeply pitched/barely sloped`), holding targets fixed.

### GS18g (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `stroller_light_sharp_vs_heavy_barely` | design=`slope_mass_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`street_transit` | matched=`GS18d` | parent=`GS18d`)

**Context1:** A light empty stroller rolls freely down a sharply sloped smooth driveway.

**Context2:** A heavy loaded stroller rolls freely down a barely tilted smooth driveway.

**Target1:** The stroller does not accelerate slowly.

**Target2:** The stroller does not accelerate rapidly.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `GS18d`, holding contexts fixed with zero negation in contexts.

### GS18h (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `sleds_weight_slope_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | supplement=`dissociation` | grid=`GS18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`GS18a` | parent=`GS18a`)

**Context1:** Released on icy chutes, the light teal sled takes a shallow slope and the heavy purple a sharp slope.

**Context2:** Released on icy chutes, the light purple sled takes a shallow slope and the heavy teal a sharp slope.

**Target1:** The purple sled gains speed faster.

**Target2:** The teal sled gains speed faster.

Review: 19w / 19w; 6w / 6w. Matched to `GS18a`. Reverse the order of the two objects.

### GS18i (skill=`gravity_and_slopes_dissociation` | sub=`weight_vs_slope_steepness` | `sleds_weight_slope_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`nature` | supplement=`dissociation` | grid=`GS18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`GS18b` | parent=`GS18b`)

**Context1:** Released on icy chutes, the heavy teal sled takes a shallow slope and the light purple a sharp slope.

**Context2:** Released on icy chutes, the heavy purple sled takes a shallow slope and the light teal a sharp slope.

**Target1:** The purple sled gains speed faster.

**Target2:** The teal sled gains speed faster.

Review: 19w / 19w; 6w / 6w. Matched to `GS18b`. Reverse the order of the two objects.

### GS19a (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `carts_speed_direction_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | cue_alignment=`aligned` | setting=`street_transit` | grid=`GS19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`GS19b`)

**Context1:** Two carts roll freely: a slow crimson one uphill, a fast violet one downhill.

**Context2:** Two carts roll freely: a slow violet one uphill, a fast crimson one downhill.

**Target1:** The crimson cart is losing speed.

**Target2:** The violet cart is losing speed.

Review: 14w / 14w; 6w / 6w. Indirect everyday aligned-cue baseline (`slow` + `uphill`) paired with `GS19b` on identical targets.

### GS19b (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | cue_alignment=`conflicting` | setting=`street_transit` | grid=`GS19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`GS19a`)

**Context1:** Two carts roll freely: a fast crimson one uphill, a slow violet one downhill.

**Context2:** Two carts roll freely: a fast violet one uphill, a slow crimson one downhill.

**Target1:** The crimson cart is losing speed.

**Target2:** The violet cart is losing speed.

Review: 14w / 14w; 6w / 6w. Indirect everyday conflicting-cue twin of `GS19a` on identical targets; defeats `fast → gaining speed / slow → losing speed`; parent for `GS19e`.

### GS19c (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `golf_ball_uphill_vs_downhill_pull` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`playground_sport`)

**Context1:** After a putt, a golf ball rolls smoothly up a tilted green.

**Context2:** After a putt, a golf ball rolls smoothly down a tilted green.

**Target1:** Gravity pulls against the ball's motion.

**Target2:** Gravity pulls along the ball's motion.

Review: 12w / 12w; 6w / 6w. Explicit gravitational-pull phrasing using `up`/`down a tilted green` instead of repeating `uphill`/`downhill`; parent for `GS19g`.

### GS19d (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `baseballs_climb_vs_drop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`playground_sport`)

**Context1:** Two hit baseballs fly with negligible air resistance. The striped climbs higher while the spotted drops lower.

**Context2:** Two hit baseballs fly with negligible air resistance. The spotted climbs higher while the striped drops lower.

**Target1:** The striped ball is losing vertical speed.

**Target2:** The spotted ball is losing vertical speed.

Review: 17w / 17w; 7w / 7w. With negligible air resistance, the rising ball loses vertical speed and the descending ball gains it. Parent for `GS19f`.

### GS19e (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matched=`GS19b` | parent=`GS19b`)

**Context1:** Two carts roll freely: a fast crimson one uphill, a slow violet one downhill.

**Context2:** Two carts roll freely: a fast violet one uphill, a slow crimson one downhill.

**Target1:** The violet cart is gaining speed.

**Target2:** The crimson cart is gaining speed.

Review: 14w / 14w; 6w / 6w. Matched `target_polarity` twin of conflicting `GS19b`, querying the slow downhill cart that is gaining speed.

### GS19f (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `baseballs_climb_vs_drop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sport` | matched=`GS19d` | parent=`GS19d`)

**Context1:** Two hit baseballs fly with negligible air resistance. The striped climbs higher while the spotted drops lower.

**Context2:** Two hit baseballs fly with negligible air resistance. The spotted climbs higher while the striped drops lower.

**Target1:** Gravity pulls against the striped ball's motion.

**Target2:** Gravity pulls against the spotted ball's motion.

Review: 17w / 17w; 7w / 7w. Matched to `GS19d`. Gravity opposes the rising ball's vertical motion.

### GS19g (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `golf_ball_uphill_vs_downhill_pull` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matched=`GS19c` | parent=`GS19c`)

**Context1:** After a putt, a golf ball rolls smoothly up a tilted green.

**Context2:** After a putt, a golf ball rolls smoothly down a tilted green.

**Target1:** Gravity does not pull along the ball's motion.

**Target2:** Gravity does not pull against the ball's motion.

Review: 12w / 12w; 8w / 8w. Matched negated-target twin of `GS19c`, holding contexts fixed with zero negation in contexts.

### GS19h (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `carts_speed_direction_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_transit` | supplement=`dissociation` | grid=`GS19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`GS19a` | parent=`GS19a`)

**Context1:** Two carts roll freely: a fast violet one downhill, a slow crimson one uphill.

**Context2:** Two carts roll freely: a fast crimson one downhill, a slow violet one uphill.

**Target1:** The crimson cart is losing speed.

**Target2:** The violet cart is losing speed.

Review: 14w / 14w; 6w / 6w. Matched to `GS19a`. Reverse the order of the two objects.

### GS19i (skill=`gravity_and_slopes_dissociation` | sub=`motion_direction_vs_gravity_direction` | `carts_speed_direction_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | supplement=`dissociation` | grid=`GS19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`GS19b` | parent=`GS19b`)

**Context1:** Two carts roll freely: a slow violet one downhill, a fast crimson one uphill.

**Context2:** Two carts roll freely: a slow crimson one downhill, a fast violet one uphill.

**Target1:** The crimson cart is losing speed.

**Target2:** The violet cart is losing speed.

Review: 14w / 14w; 6w / 6w. Matched to `GS19b`. Reverse the order of the two objects.

### GS20a (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`implicit` | grid=`GS20_implicit` | row_factor=`impact_speed` | column_factor=`higher_first` | matched=`GS20b`)

**Context1:** Two equal-weight pebbles drop together: the navy from a balcony, the maroon from a curb.

**Context2:** Two equal-weight pebbles drop together: the maroon from a balcony, the navy from a curb.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 15w / 15w; 6w / 6w. Speed-query twin paired with `GS20b` on identical contexts; higher drop (`balcony`) wins impact speed.

### GS20b (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`implicit` | grid=`GS20_implicit` | row_factor=`arrival_time` | column_factor=`higher_first` | matched=`GS20a`)

**Context1:** Two equal-weight pebbles drop together: the navy from a balcony, the maroon from a curb.

**Context2:** Two equal-weight pebbles drop together: the maroon from a balcony, the navy from a curb.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 15w / 15w; 7w / 7w. Arrival-time twin of `GS20a` on identical contexts; flips the winning entity to the lower drop (`curb`), defeating a `high → wins` shortcut.

### GS20c (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `apple_oak_branch_fall_time` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature`)

**Context1:** A ripe apple drops from a high oak branch to the grass.

**Context2:** A ripe apple drops from a low oak branch to the grass.

**Target1:** The apple takes a while to land.

**Target2:** The apple lands almost right away.

Review: 12w / 12w; 7w / 6w. Standalone single-object fall-duration contrast without dangling comparatives; parent for past-tense `GS20f`.

### GS20d (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `wrenches_ladder_stool_arrival_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_shipping`)

**Context1:** Dropped together, the dotted wrench falls from a tall ladder and the plain from a low stool.

**Context2:** Dropped together, the plain wrench falls from a tall ladder and the dotted from a low stool.

**Target1:** The plain wrench hits the floor first.

**Target2:** The dotted wrench hits the floor first.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) arrival-time dissociation in a workshop setting; parent for `GS20e`.

### GS20e (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `wrenches_ladder_stool_arrival_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matched=`GS20d` | parent=`GS20d`)

**Context1:** Dropped together, the dotted wrench falls from a tall ladder and the plain from a low stool.

**Context2:** Dropped together, the plain wrench falls from a tall ladder and the dotted from a low stool.

**Target1:** The plain wrench reaches the floor sooner.

**Target2:** The dotted wrench reaches the floor sooner.

Review: 17w / 17w; 7w / 7w. Matched target-synonym twin of `GS20d` (`hits the floor first` ↔ `reaches the floor sooner`), holding contexts fixed.

### GS20f (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `apple_oak_branch_fall_time` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matched=`GS20c` | parent=`GS20c`)

**Context1:** A ripe apple dropped from a high oak branch to the grass.

**Context2:** A ripe apple dropped from a low oak branch to the grass.

**Target1:** The apple took a while to land.

**Target2:** The apple landed almost right away.

Review: 12w / 12w; 7w / 6w. Matched past-tense twin of `GS20c`.

### GS20g (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | control=`mention_order` | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`implicit` | supplement=`dissociation` | grid=`GS20_implicit` | row_factor=`impact_speed` | column_factor=`lower_first` | matched=`GS20a` | parent=`GS20a`)

**Context1:** Two equal-weight pebbles drop together: the maroon from a curb, the navy from a balcony.

**Context2:** Two equal-weight pebbles drop together: the navy from a curb, the maroon from a balcony.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 15w / 15w; 6w / 6w. Matched to `GS20a`. Reverse the order of the two objects.

### GS20h (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`mention_order` | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`implicit` | supplement=`dissociation` | grid=`GS20_implicit` | row_factor=`arrival_time` | column_factor=`lower_first` | matched=`GS20b` | parent=`GS20b`)

**Context1:** Two equal-weight pebbles drop together: the maroon from a curb, the navy from a balcony.

**Context2:** Two equal-weight pebbles drop together: the navy from a curb, the maroon from a balcony.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 15w / 15w; 7w / 7w. Matched to `GS20b`. Reverse the order of the two objects.

### GS20i (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | control=`height_wording` | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`explicit_absolute` | supplement=`dissociation` | grid=`GS20_explicit_absolute` | row_factor=`impact_speed` | column_factor=`higher_first` | matched=`GS20a` | parent=`GS20a`)

**Context1:** Two equal-weight pebbles drop together: the navy from a high shelf, the maroon from a low shelf.

**Context2:** Two equal-weight pebbles drop together: the maroon from a high shelf, the navy from a low shelf.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 17w / 17w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20j (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`height_wording` | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`explicit_absolute` | supplement=`dissociation` | grid=`GS20_explicit_absolute` | row_factor=`arrival_time` | column_factor=`higher_first` | matched=`GS20b` | parent=`GS20b`)

**Context1:** Two equal-weight pebbles drop together: the navy from a high shelf, the maroon from a low shelf.

**Context2:** Two equal-weight pebbles drop together: the maroon from a high shelf, the navy from a low shelf.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 17w / 17w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20k (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | control=`height_wording` | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`explicit_absolute` | supplement=`dissociation` | grid=`GS20_explicit_absolute` | row_factor=`impact_speed` | column_factor=`lower_first` | matched=`GS20a` | parent=`GS20a`)

**Context1:** Two equal-weight pebbles drop together: the maroon from a low shelf, the navy from a high shelf.

**Context2:** Two equal-weight pebbles drop together: the navy from a low shelf, the maroon from a high shelf.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 17w / 17w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20l (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`height_wording` | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`explicit_absolute` | supplement=`dissociation` | grid=`GS20_explicit_absolute` | row_factor=`arrival_time` | column_factor=`lower_first` | matched=`GS20b` | parent=`GS20b`)

**Context1:** Two equal-weight pebbles drop together: the maroon from a low shelf, the navy from a high shelf.

**Context2:** Two equal-weight pebbles drop together: the navy from a low shelf, the maroon from a high shelf.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 17w / 17w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20m (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`height_wording` | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`explicit_comparative` | supplement=`dissociation` | grid=`GS20_explicit_comparative` | row_factor=`impact_speed` | column_factor=`higher_first` | matched=`GS20a` | parent=`GS20a`)

**Context1:** Two equal-weight pebbles drop together. The navy pebble starts higher above the ground compared with the maroon pebble.

**Context2:** Two equal-weight pebbles drop together. The maroon pebble starts higher above the ground compared with the navy pebble.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 18w / 18w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20n (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`height_wording` | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`explicit_comparative` | supplement=`dissociation` | grid=`GS20_explicit_comparative` | row_factor=`arrival_time` | column_factor=`higher_first` | matched=`GS20b` | parent=`GS20b`)

**Context1:** Two equal-weight pebbles drop together. The navy pebble starts higher above the ground compared with the maroon pebble.

**Context2:** Two equal-weight pebbles drop together. The maroon pebble starts higher above the ground compared with the navy pebble.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 18w / 18w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20o (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_impact_speed` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`height_wording` | cue_alignment=`aligned` | setting=`street_transit` | height_wording=`explicit_comparative` | supplement=`dissociation` | grid=`GS20_explicit_comparative` | row_factor=`impact_speed` | column_factor=`lower_first` | matched=`GS20a` | parent=`GS20a`)

**Context1:** Two equal-weight pebbles drop together. Compared with the maroon pebble, the navy pebble starts higher above the ground.

**Context2:** Two equal-weight pebbles drop together. Compared with the navy pebble, the maroon pebble starts higher above the ground.

**Target1:** The navy pebble hits moving faster.

**Target2:** The maroon pebble hits moving faster.

Review: 18w / 18w; 6w / 6w. Matched to `GS20a`. Hold the outcome question fixed while varying how the drop heights are stated.

### GS20p (skill=`gravity_and_slopes_dissociation` | sub=`height_speed_vs_arrival_time` | `pebbles_balcony_curb_arrival_time` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`height_wording` | cue_alignment=`conflicting` | setting=`street_transit` | height_wording=`explicit_comparative` | supplement=`dissociation` | grid=`GS20_explicit_comparative` | row_factor=`arrival_time` | column_factor=`lower_first` | matched=`GS20b` | parent=`GS20b`)

**Context1:** Two equal-weight pebbles drop together. Compared with the maroon pebble, the navy pebble starts higher above the ground.

**Context2:** Two equal-weight pebbles drop together. Compared with the navy pebble, the maroon pebble starts higher above the ground.

**Target1:** The maroon pebble reaches the ground first.

**Target2:** The navy pebble reaches the ground first.

Review: 18w / 18w; 7w / 7w. Matched to `GS20b`. Hold the outcome question fixed while varying how the drop heights are stated.

## Family: `buoyancy_and_density` (80 scenes, 147 pairs)

### BD01a (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `marker_density_harbor_dock` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | tier=`lexical_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Maya drops a solid marker less dense than water off a harbor dock.

**Context2:** Maya drops a solid marker denser than water off a harbor dock.

**Target1:** The marker floats at the surface.

**Target2:** The marker sinks to the bottom.

Review: 13w / 12w; 6w / 6w. Explicit relative-density baseline in a harbor setting; parent for `BD01f`.

### BD01b (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Sam tosses a dry pine block into a deep forest pond.

**Context2:** Sam tosses a solid iron block into a deep forest pond.

**Target1:** The block stays afloat overhead.

**Target2:** The block plunges to the mud.

Review: 11w / 11w; 5w / 6w. Universal everyday nature baseline holding target noun (`The block`) fixed; parent for `BD01g`.

### BD01c (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `tile_density_wash_vat` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed gently in a water tank, a sample tile is lighter per volume than water.

**Context2:** Placed gently in a water tank, a sample tile is heavier per volume than water.

**Target1:** The tile remains buoyant near the top.

**Target2:** The tile settles all the way down.

Review: 15w / 15w; 7w / 7w. Expresses relative density without the word `"dense"` (`lighter/heavier per volume`) in a workshop tank scene.

### BD01d (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `plugs_density_sink_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Placed in a full sink, the red plug is denser than water and the blue is less dense.

**Context2:** Placed in a full sink, the blue plug is denser than water and the red is less dense.

**Target1:** The blue plug stays floating.

**Target2:** The red plug stays floating.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) querying the second-mentioned buoyant plug; parent for `BD01e`.

### BD01e (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `plugs_density_sink_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`household_kitchen` | medium=`liquid` | matched=`BD01d` | parent=`BD01d`)

**Context1:** Placed in a full sink, the blue plug is less dense than water and the red is denser.

**Context2:** Placed in a full sink, the red plug is less dense than water and the blue is denser.

**Target1:** The blue plug stays floating.

**Target2:** The red plug stays floating.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD01d`, preserving every word while naming the buoyant plug first.

### BD01f (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `marker_density_harbor_dock` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`marine_boating` | medium=`liquid` | matched=`BD01a` | parent=`BD01a`)

**Context1:** A solid marker less dense than water is dropped off a harbor dock by Maya.

**Context2:** A solid marker denser than water is dropped off a harbor dock by Maya.

**Target1:** The marker floats at the surface.

**Target2:** The marker sinks to the bottom.

Review: 15w / 14w; 6w / 6w. Matched passive-voice twin of `BD01a`, holding targets fixed.

### BD01g (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD01b` | parent=`BD01b`)

**Context1:** Sam pitches a dry cedar block into a deep forest pond.

**Context2:** Sam pitches a solid steel block into a deep forest pond.

**Target1:** The block stays afloat overhead.

**Target2:** The block plunges to the mud.

Review: 11w / 11w; 5w / 6w. Matched context-wording synonym twin of `BD01b` (`tosses ... pine/iron` ↔ `pitches ... cedar/steel`), holding targets fixed.

### BD02a (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | design=`object_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** At the bottom of a pool, Eli lets go of an inflated beach ball.

**Context2:** At the bottom of a pool, Eli lets go of a solid bowling ball.

**Target1:** The ball rises straight to the surface.

**Target2:** The ball stays put on the floor.

Review: 14w / 14w; 7w / 7w. Grounded everyday pool contrast keeping target noun (`The ball`) fixed; parent for `BD02f`.

### BD02b (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.

**Context2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.

**Target1:** The toy pops up quickly.

**Target2:** The toy stays down below.

Review: 14w / 13w; 5w / 5w. Explicit relative-density submerged-release scene in a bathtub; parent for `BD02g`.

### BD02c (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `branch_vs_rock_riverbed` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Pinned to a riverbed, a dry cedar stick breaks loose into the water.

**Context2:** Pinned to a riverbed, a heavy stone slab breaks loose into the water.

**Target1:** It rises upward toward the surface.

**Target2:** It remains down on the riverbed.

Review: 13w / 13w; 6w / 6w. Non-human nature scene using neutral `"It"` in targets.

### BD02d (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Released underwater by a pier, the green buoy is denser than water and the yellow is less dense.

**Context2:** Released underwater by a pier, the yellow buoy is denser than water and the green is less dense.

**Target1:** The yellow buoy shoots upward.

**Target2:** The green buoy shoots upward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`) isolating upward buoyant rise from submerged release; parent for `BD02e`.

### BD02e (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`marine_boating` | medium=`liquid` | matched=`BD02d` | parent=`BD02d`)

**Context1:** Released underwater by a pier, the yellow buoy is less dense than water and the green is denser.

**Context2:** Released underwater by a pier, the green buoy is less dense than water and the yellow is denser.

**Target1:** The yellow buoy shoots upward.

**Target2:** The green buoy shoots upward.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD02d`, preserving every word while naming the rising buoy first.

### BD02f (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | design=`object_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`pool_recreation` | medium=`liquid` | matched=`BD02a` | parent=`BD02a`)

**Context1:** At the bottom of a pool, Eli lets go of an inflated beach ball.

**Context2:** At the bottom of a pool, Eli lets go of a solid bowling ball.

**Target1:** The ball shoots up to the top.

**Target2:** The ball rests still at the base.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `BD02a`, holding contexts fixed.

### BD02g (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_kitchen` | medium=`liquid` | matched=`BD02b` | parent=`BD02b`)

**Context1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.

**Context2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.

**Target1:** The toy does not stay down below.

**Target2:** The toy does not pop up quickly.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `BD02b`, holding contexts fixed with zero negation in contexts.

### BD03a (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Ana pours cooking oil slowly into a tall glass of cold water.

**Context2:** Ana pours thick honey slowly into a tall glass of cold water.

**Target1:** A thin layer forms on top.

**Target2:** A thick pool gathers underneath.

Review: 12w / 12w; 6w / 5w. Everyday kitchen layering contrast with varied non-pronoun target structure; parent for `BD03f`.

### BD03b (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | design=`substance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.

**Context2:** Halfway down a deep pond, coarse gravel spills from a torn sack.

**Target1:** It travels upward toward the surface.

**Target2:** It drops downward toward the mud.

Review: 11w / 12w; 6w / 6w. Nature scene contrasting buoyant rising gas bubbles against dense sinking gravel underwater; parent for `BD03g`.

### BD03c (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Underwater in a calm pool, a swimmer releases tiny air bubbles.

**Context2:** Underwater in a calm pool, a swimmer releases small metal coins.

**Target1:** They drift straight upward to the top.

**Target2:** They sink straight down to the floor.

Review: 11w / 11w; 7w / 7w. Swimming-pool contrast holding verb (`releases`) fixed between air bubbles and metal coins; parent for past-tense `BD03h`.

### BD03d (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oils_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** In a water vat, the white oil is less dense than water and the black oil is denser.

**Context2:** In a water vat, the black oil is less dense than water and the white oil is denser.

**Target1:** The white oil gathers at the top.

**Target2:** The black oil gathers at the top.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`); using `oil` naturally entails immiscibility with water; parent for `BD03e`.

### BD03e (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oils_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD03d` | parent=`BD03d`)

**Context1:** In a water vat, the white oil is less dense than water and the black oil is denser.

**Context2:** In a water vat, the black oil is less dense than water and the white oil is denser.

**Target1:** The black oil settles at the bottom.

**Target2:** The white oil settles at the bottom.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `BD03d`, querying the denser sinking oil on identical contexts.

### BD03f (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD03a` | parent=`BD03a`)

**Context1:** Ana streams vegetable oil gently into a tall glass of cold water.

**Context2:** Ana streams dark syrup gently into a tall glass of cold water.

**Target1:** A thin layer forms on top.

**Target2:** A thick pool gathers underneath.

Review: 12w / 12w; 6w / 5w. Matched context-wording synonym twin of `BD03a` (`pours ... cooking oil/thick honey slowly` ↔ `streams ... vegetable oil/dark syrup gently`), holding targets fixed.

### BD03g (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | design=`substance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD03b` | parent=`BD03b`)

**Context1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.

**Context2:** Halfway down a deep pond, coarse gravel spills from a torn sack.

**Target1:** It does not drop downward toward the mud.

**Target2:** It does not travel upward toward the surface.

Review: 11w / 12w; 8w / 8w. Matched negated-target twin of `BD03b`, holding contexts fixed with zero negation in contexts.

### BD03h (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/7 | control=`tense` | tense=`past` | setting=`pool_recreation` | medium=`liquid` | matched=`BD03c` | parent=`BD03c`)

**Context1:** Underwater in a calm pool, a swimmer released tiny air bubbles.

**Context2:** Underwater in a calm pool, a swimmer released small metal coins.

**Target1:** They drifted straight upward to the top.

**Target2:** They sank straight down to the floor.

Review: 11w / 11w; 7w / 7w. Matched past-tense twin of `BD03c`.

### BD04a (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Sam places a solid cube in a calm lake. It stays right at the surface.

**Context2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.

**Target1:** The cube is less dense than water.

**Target2:** The cube is denser than water.

Review: 15w / 15w; 7w / 6w. Reverse diagnostic inferring relative density directly from floating vs. settling on the lakebed; parent for `BD04f`.

### BD04b (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Poured into a clear water tank, a sample oil collects along the upper surface.

**Context2:** Poured into a clear water tank, a sample oil settles along the lower floor.

**Target1:** The oil has lower density than water.

**Target2:** The oil has higher density than water.

Review: 14w / 14w; 7w / 7w. Liquid-layering reverse diagnostic using `lower`/`higher density`; parent for past-tense `BD04g`.

### BD04c (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `balls_pool_rise_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Released underwater in a deep pool, the striped ball pops to the surface and the spotted rests on the floor.

**Context2:** Released underwater in a deep pool, the spotted ball pops to the surface and the striped rests on the floor.

**Target1:** The striped ball is less dense than water.

**Target2:** The spotted ball is less dense than water.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) reverse diagnostic inferring relative density from rising vs. staying down.

### BD04d (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.

**Context2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.

**Target1:** The brown marker is denser than water.

**Target2:** The gray marker is denser than water.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic querying the denser sinking marker; parent for `BD04e`.

### BD04e (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`marine_boating` | medium=`liquid` | matched=`BD04d` | parent=`BD04d`)

**Context1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.

**Context2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.

**Target1:** The gray marker is less dense than water.

**Target2:** The brown marker is less dense than water.

Review: 18w / 18w; 8w / 8w. Matched `target_polarity` twin of `BD04d`, querying the floating marker on identical contexts.

### BD04f (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD04a` | parent=`BD04a`)

**Context1:** Sam places a solid cube in a calm lake. It stays right at the surface.

**Context2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.

**Target1:** The cube has lower density than water.

**Target2:** The cube has higher density than water.

Review: 15w / 15w; 7w / 7w. Matched target-synonym twin of `BD04a`, holding contexts fixed.

### BD04g (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/7 | control=`tense` | tense=`past` | setting=`workshop_utility` | medium=`liquid` | matched=`BD04b` | parent=`BD04b`)

**Context1:** Poured into a clear water tank, a sample oil collected along the upper surface.

**Context2:** Poured into a clear water tank, a sample oil settled along the lower floor.

**Target1:** The oil had lower density than water.

**Target2:** The oil had higher density than water.

Review: 14w / 14w; 7w / 7w. Matched past-tense twin of `BD04b`.

### BD05a (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya seals an empty glass jar tightly and drops it in a deep tub.

**Context2:** Maya seals a sand-filled glass jar tightly and drops it in a deep tub.

**Target1:** The jar floats on the water.

**Target2:** The jar sinks to the bottom.

Review: 14w / 14w; 6w / 6w. Same-container baseline contrasting trapped air against dense sand filling; parent for `BD05f` and `BD05g`.

### BD05b (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `canteen_air_vs_pebbles_river` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Eli screws the cap onto an empty metal canteen and drops it in a river.

**Context2:** Eli screws the cap onto a pebble-filled metal canteen and drops it in a river.

**Target1:** The canteen stays buoyant on top.

**Target2:** The canteen plunges down to rock.

Review: 15w / 15w; 6w / 6w. Outdoor river scene contrasting an air-filled vs. pebble-filled sealed metal canteen.

### BD05c (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `jug_empty_vs_stones_pool` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Tossed into a swimming pool, a tightly capped jug holds only air inside.

**Context2:** Tossed into a swimming pool, a tightly capped jug holds packed wet sand.

**Target1:** The jug stays above water.

**Target2:** The jug drops to the floor.

Review: 13w / 13w; 5w / 6w. Poolside scene testing trapped air vs. packed wet sand inside a capped jug.

### BD05d (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Two sealed steel drums drop into water. The tan drum is empty and the pink drum is full of gravel.

**Context2:** Two sealed steel drums drop into water. The pink drum is empty and the tan drum is full of gravel.

**Target1:** The tan drum stays afloat.

**Target2:** The pink drum stays afloat.

Review: 20w / 20w; 5w / 5w. A full gravel load contrasts with an empty sealed drum. Parent for `BD05e`.

### BD05e (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_utility` | medium=`liquid` | matched=`BD05d` | parent=`BD05d`)

**Context1:** Two sealed steel drums drop into water. The pink drum is full of gravel and the tan drum is empty.

**Context2:** Two sealed steel drums drop into water. The tan drum is full of gravel and the pink drum is empty.

**Target1:** The tan drum stays afloat.

**Target2:** The pink drum stays afloat.

Review: 20w / 20w; 5w / 5w. Mention-order twin of `BD05d`. The empty drum is named second.

### BD05f (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD05a` | parent=`BD05a`)

**Context1:** Maya closes an empty glass jar tightly and places it in a deep tub.

**Context2:** Maya closes a sand-filled glass jar tightly and places it in a deep tub.

**Target1:** The jar floats on the water.

**Target2:** The jar sinks to the bottom.

Review: 14w / 14w; 6w / 6w. Matched context-wording synonym twin of `BD05a` (`seals ... drops` ↔ `closes ... places`), holding targets fixed.

### BD05g (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`tense` | tense=`past` | setting=`household_kitchen` | medium=`liquid` | matched=`BD05a` | parent=`BD05a`)

**Context1:** Maya sealed an empty glass jar tightly and dropped it in a deep tub.

**Context2:** Maya sealed a sand-filled glass jar tightly and dropped it in a deep tub.

**Target1:** The jar floated on the water.

**Target2:** The jar sank to the bottom.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `BD05a`.

### BD06a (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** An open metal rowboat sits dry and upright on a calm deep bay.

**Context2:** An open metal rowboat fills completely with water on a calm deep bay.

**Target1:** The rowboat stays on the surface.

**Target2:** The rowboat drops below the surface.

Review: 13w / 13w; 6w / 6w. Upright metal hull on calm water avoids foam-core canoe or tipping ambiguities; parent for `BD06f`.

### BD06b (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:4/4 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.

**Context2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.

**Target1:** The skiff stays afloat.

**Target2:** The skiff sinks under.

Review: 14w / 15w; 4w / 4w. Lake scene contrasting a dry hull against a flooded hull; parent for `BD06g`.

### BD06c (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/16, T:6/6 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed upright on a still water tank, an open steel pan holds only air.

**Context2:** Placed upright on a still water tank, an open steel pan is filled to the brim.

**Target1:** The pan rides above the waterline.

**Target2:** The pan drops beneath the waterline.

Review: 14w / 16w; 6w / 6w. Workshop water-tank scene explicitly specifying upright placement on still water; parent for `BD06h`.

### BD06d (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Upright in a deep sink, the purple steel bowl stays dry inside while the teal fills with water.

**Context2:** Upright in a deep sink, the teal steel bowl stays dry inside while the purple fills with water.

**Target1:** The teal bowl sinks down.

**Target2:** The purple bowl sinks down.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) specifying upright bowls and querying the second-mentioned flooded bowl; parent for `BD06e`.

### BD06e (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`household_kitchen` | medium=`liquid` | matched=`BD06d` | parent=`BD06d`)

**Context1:** Upright in a deep sink, the teal steel bowl fills with water while the purple stays dry inside.

**Context2:** Upright in a deep sink, the purple steel bowl fills with water while the teal stays dry inside.

**Target1:** The teal bowl sinks down.

**Target2:** The purple bowl sinks down.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD06d`, preserving every word while naming the flooded bowl first.

### BD06f (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD06a` | parent=`BD06a`)

**Context1:** An open metal rowboat rests dry and upright on a calm deep bay.

**Context2:** An open metal rowboat floods completely with water on a calm deep bay.

**Target1:** The rowboat stays on the surface.

**Target2:** The rowboat drops below the surface.

Review: 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD06a` (`sits`/`fills` ↔ `rests`/`floods`), holding targets fixed.

### BD06g (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD06b` | parent=`BD06b`)

**Context1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.

**Context2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.

**Target1:** The skiff stays on top.

**Target2:** The skiff goes under water.

Review: 14w / 15w; 5w / 5w. Matched target-synonym twin of `BD06b`, holding contexts fixed.

### BD06h (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/16, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`liquid` | matched=`BD06c` | parent=`BD06c`)

**Context1:** Placed upright on a still water tank, an open steel pan holds only air.

**Context2:** Placed upright on a still water tank, an open steel pan is filled to the brim.

**Target1:** The pan does not drop beneath the waterline.

**Target2:** The pan does not ride above the waterline.

Review: 14w / 16w; 8w / 8w. Matched negated-target twin of `BD06c`, holding contexts fixed with zero negation in contexts.

### BD07a (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** The inner tube's rubber is denser than water. Nora drops the fully inflated tube into a pool.

**Context2:** The inner tube's rubber is denser than water. Nora drops the fully deflated tube into a pool.

**Target1:** The tube floats on the surface.

**Target2:** The tube sinks to the bottom.

Review: 17w / 17w; 6w / 6w. The rubber itself is denser than water. Inflation lowers the overall density. Parent for `BD07f`.

### BD07b (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.

**Context2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.

**Target1:** The bag remains above water.

**Target2:** The bag disappears under water.

Review: 17w / 17w; 5w / 5w. Enclosed metal lantern ensures sinking once trapped air is squeezed out; parent for `BD07g`.

### BD07c (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Tied around a metal spoon, a sealed plastic pouch is blown full of air in a tub.

**Context2:** Tied around a metal spoon, a sealed plastic pouch is squeezed flat of air in a tub.

**Target1:** The pouch bobs on top.

**Target2:** The pouch drops right down.

Review: 17w / 17w; 5w / 5w. Kitchen tub scene where the enclosed metal spoon guarantees sinking once air is removed; parent for past-tense `BD07h`.

### BD07d (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.

**Context2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.

**Target1:** The navy float stays above water.

**Target2:** The maroon float stays above water.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`); attached metal anchors make sinking upon air loss strictly entailed; parent for `BD07e`.

### BD07e (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`marine_boating` | medium=`liquid` | matched=`BD07d` | parent=`BD07d`)

**Context1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.

**Context2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.

**Target1:** The maroon float sinks below water.

**Target2:** The navy float sinks below water.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD07d`, querying the deflated sinking float on identical contexts.

### BD07f (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`pool_recreation` | medium=`liquid` | matched=`BD07a` | parent=`BD07a`)

**Context1:** The inner tube's rubber is denser than water. The fully inflated tube is dropped into a pool by Nora.

**Context2:** The inner tube's rubber is denser than water. The fully deflated tube is dropped into a pool by Nora.

**Target1:** The tube floats on the surface.

**Target2:** The tube sinks to the bottom.

Review: 19w / 19w; 6w / 6w. Passive counterpart of `BD07a` with the same material density and targets.

### BD07g (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD07b` | parent=`BD07b`)

**Context1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.

**Context2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.

**Target1:** The bag does not disappear under water.

**Target2:** The bag does not remain above water.

Review: 17w / 17w; 7w / 7w. Matched negated-target twin of `BD07b`, holding contexts fixed with zero negation in contexts.

### BD07h (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | setting=`household_kitchen` | medium=`liquid` | matched=`BD07c` | parent=`BD07c`)

**Context1:** Tied around a metal spoon, a sealed plastic pouch was blown full of air in a tub.

**Context2:** Tied around a metal spoon, a sealed plastic pouch was squeezed flat of air in a tub.

**Target1:** The pouch bobbed on top.

**Target2:** The pouch dropped right down.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `BD07c`.

### BD08a (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.

**Context2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.

**Target1:** The bottle is empty inside.

**Target2:** The bottle is full inside.

Review: 15w / 15w; 5w / 5w. Reverse diagnostic inferring air-filled vs. filled interior on a capped glass bottle; parent for `BD08f`.

### BD08b (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `metal_skiff_harbor_flood_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Left tied in a calm harbor, an open steel skiff rides high on the surface.

**Context2:** Left tied in a calm harbor, an open steel skiff disappears down to the harbor floor.

**Target1:** The skiff kept water out.

**Target2:** The skiff flooded with water.

Review: 15w / 16w; 5w / 5w. Reverse diagnostic inferring dry vs. flooded open steel hull from floating high vs. disappearing underwater.

### BD08c (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.

**Context2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.

**Target1:** The crimson tin is empty inside.

**Target2:** The violet tin is empty inside.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring which sealed steel tin traps air; parent for `BD08e`.

### BD08d (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `tin_boats_pool_flood_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Two open tin boats enter a pool; the dotted stays on top and the plain rests on the floor.

**Context2:** Two open tin boats enter a pool; the plain stays on top and the dotted rests on the floor.

**Target1:** The plain boat filled with water.

**Target2:** The dotted boat filled with water.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`dotted` ↔ `plain`) reverse diagnostic inferring which open metal boat flooded.

### BD08e (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD08c` | parent=`BD08c`)

**Context1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.

**Context2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.

**Target1:** The violet tin is full inside.

**Target2:** The crimson tin is full inside.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD08c`, querying the filled sinking tin on identical contexts.

### BD08f (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD08a` | parent=`BD08a`)

**Context1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.

**Context2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.

**Target1:** The bottle traps only air inside.

**Target2:** The bottle holds dense matter inside.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD08a`, holding contexts fixed.

### BD09a (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`gas`)

**Context1:** In a calm room, Maya releases a balloon filled with gas far less dense than air.

**Context2:** In a calm room, Maya releases a balloon filled with gas far denser than air.

**Target1:** The balloon rises to the ceiling.

**Target2:** The balloon sinks to the floor.

Review: 16w / 15w; 6w / 6w. Explicit relative-density baseline in air with zero chemistry trivia; parent for `BD09f`.

### BD09b (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.

**Context2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.

**Target1:** The bag climbs toward the roof.

**Target2:** The bag settles toward the ground.

Review: 17w / 17w; 6w / 6w. Uses `much lighter`/`heavier than air` for a thin gas bag inside a tall hall; parent for `BD09h`.

### BD09c (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`marine_boating` | medium=`gas`)

**Context1:** On a calm deck, Ana releases a signal balloon filled with light helium gas.

**Context2:** On a calm deck, Ana releases a signal balloon filled with ordinary breath air.

**Target1:** The balloon drifts up skyward.

**Target2:** The balloon drops down deckward.

Review: 14w / 14w; 5w / 5w. Familiar everyday `helium` vs. `breath air` contrast on a boat deck; parent for `BD09g`.

### BD09d (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`pool_recreation` | medium=`gas`)

**Context1:** At a park fair, Sam releases two balloons; the purple holds helium and the teal holds regular air.

**Context2:** At a park fair, Sam releases two balloons; the teal holds helium and the purple holds regular air.

**Target1:** The purple balloon floats skyward.

**Target2:** The teal balloon floats skyward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) contrasting helium against regular air; parent for `BD09e`.

### BD09e (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`pool_recreation` | medium=`gas` | matched=`BD09d` | parent=`BD09d`)

**Context1:** At a park fair, Sam releases two balloons; the teal holds regular air and the purple holds helium.

**Context2:** At a park fair, Sam releases two balloons; the purple holds regular air and the teal holds helium.

**Target1:** The purple balloon floats skyward.

**Target2:** The teal balloon floats skyward.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD09d`, preserving every word while naming the rising helium balloon second.

### BD09f (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:18/17, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_kitchen` | medium=`gas` | matched=`BD09a` | parent=`BD09a`)

**Context1:** In a calm room, a balloon filled with gas far less dense than air is released by Maya.

**Context2:** In a calm room, a balloon filled with gas far denser than air is released by Maya.

**Target1:** The balloon rises to the ceiling.

**Target2:** The balloon sinks to the floor.

Review: 18w / 17w; 6w / 6w. Matched passive-voice twin of `BD09a`, holding targets fixed.

### BD09g (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`marine_boating` | medium=`gas` | matched=`BD09c` | parent=`BD09c`)

**Context1:** On a calm deck, Ana frees a signal balloon holding light helium gas.

**Context2:** On a calm deck, Ana frees a signal balloon holding ordinary breath air.

**Target1:** The balloon drifts up skyward.

**Target2:** The balloon drops down deckward.

Review: 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `BD09c` (`releases ... filled with` ↔ `frees ... holding`), holding targets fixed.

### BD09h (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`gas` | matched=`BD09b` | parent=`BD09b`)

**Context1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.

**Context2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.

**Target1:** The bag does not settle toward the ground.

**Target2:** The bag does not climb toward the roof.

Review: 17w / 17w; 8w / 8w. Matched negated-target twin of `BD09b`, holding contexts fixed with zero negation in contexts.

### BD10a (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.

**Context2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.

**Target1:** The balloon climbs higher.

**Target2:** The balloon drops lower.

Review: 14w / 14w; 4w / 4w. `"Hovering in cool air"` ensures room to climb or drop cleanly; parent for `BD10f`.

### BD10b (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `kettle_steam_vs_chilled_mist_kitchen` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`gas`)

**Context1:** In a chilly kitchen, hot steam puffs out from a boiling kettle spout.

**Context2:** In a chilly kitchen, frigid mist spills out from an open freezer door.

**Target1:** The plume curls up toward the ceiling.

**Target2:** The plume sinks down toward the floor.

Review: 13w / 13w; 7w / 7w. Everyday kitchen thermal-air-buoyancy contrast using neutral `"The plume"` so temperature cues never echo.

### BD10c (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:4/4 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`gas`)

**Context1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.

**Context2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.

**Target1:** The lantern rises higher.

**Target2:** The lantern sinks lower.

Review: 14w / 15w; 4w / 4w. Airborne paper lantern testing warming vs. cooling trapped air; parent for `BD10g`.

### BD10d (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`marine_boating` | medium=`gas`)

**Context1:** By a cool harbor, two paper lanterns are released; the tan holds hot air and the pink cool air.

**Context2:** By a cool harbor, two paper lanterns are released; the pink holds hot air and the tan cool air.

**Target1:** The tan lantern drifts upward.

**Target2:** The pink lantern drifts upward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`tan` ↔ `pink`) testing thermal air buoyancy over a cool harbor; parent for `BD10e`.

### BD10e (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`marine_boating` | medium=`gas` | matched=`BD10d` | parent=`BD10d`)

**Context1:** By a cool harbor, two paper lanterns are released; the pink holds cool air and the tan hot air.

**Context2:** By a cool harbor, two paper lanterns are released; the tan holds cool air and the pink hot air.

**Target1:** The tan lantern drifts upward.

**Target2:** The pink lantern drifts upward.

Review: 19w / 19w; 5w / 5w. Strict mention-order twin of `BD10d`, preserving every word while naming the rising hot-air lantern second.

### BD10f (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`gas` | matched=`BD10a` | parent=`BD10a`)

**Context1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.

**Context2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.

**Target1:** The balloon rises upward.

**Target2:** The balloon descends downward.

Review: 14w / 14w; 4w / 4w. Matched target-synonym twin of `BD10a`, holding contexts fixed.

### BD10g (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | control=`target_form` | target_form=`negated` | setting=`pool_recreation` | medium=`gas` | matched=`BD10c` | parent=`BD10c`)

**Context1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.

**Context2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.

**Target1:** The lantern does not sink lower.

**Target2:** The lantern does not rise higher.

Review: 14w / 15w; 6w / 6w. Matched negated-target twin of `BD10c`, holding contexts fixed with zero negation in contexts.

### BD11a (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `dock_post_balloon_snap` | design=`content_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`gas`)

**Context1:** Tied high on a dock post, a helium balloon snaps free.

**Context2:** Tied high on a dock post, a water-filled balloon snaps free.

**Target1:** The balloon shoots into the sky.

**Target2:** The balloon plunges to the dock.

Review: 11w / 11w; 6w / 6w. Neutral tether framing gives room to rise or fall without hinting direction; parent for past-tense `BD11g`.

### BD11b (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `rafter_balloon_unclipped_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** Clipped mid-wall in a high shed, a balloon holding gas less dense than air slips loose.

**Context2:** Clipped mid-wall in a high shed, a balloon holding gas denser than air slips loose.

**Target1:** It drifts straight up to the roof.

**Target2:** It falls straight down to the floor.

Review: 16w / 15w; 7w / 7w. Explicit relative-density release from mid-wall height in a workshop shed.

### BD11c (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `fence_balloon_untied_park` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Leo unties a balloon full of lighter-than-air gas from a tall park post.

**Context2:** Leo unties a balloon full of plain breath air from a tall park post.

**Target1:** The balloon rises away overhead.

**Target2:** The balloon tumbles toward grass.

Review: 13w / 14w; 5w / 5w. Outdoor park release contrasting lighter-than-air gas against plain breath air; parent for `BD11f`.

### BD11d (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `hook_balloons_snap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`gas`)

**Context1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.

**Context2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.

**Target1:** The spotted balloon drops downward.

**Target2:** The striped balloon drops downward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`striped` ↔ `spotted`) querying the second-mentioned sinking balloon; parent for `BD11e`.

### BD11e (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `hook_balloons_snap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`household_kitchen` | medium=`gas` | matched=`BD11d` | parent=`BD11d`)

**Context1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.

**Context2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.

**Target1:** The striped balloon floats upward.

**Target2:** The spotted balloon floats upward.

Review: 19w / 19w; 5w / 5w. Matched `target_polarity` twin of `BD11d`, querying the rising balloon on identical contexts.

### BD11f (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `fence_balloon_untied_park` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`gas` | matched=`BD11c` | parent=`BD11c`)

**Context1:** Leo unfastens a balloon packed with lighter-than-air gas from a tall park post.

**Context2:** Leo unfastens a balloon packed with plain breath air from a tall park post.

**Target1:** The balloon rises away overhead.

**Target2:** The balloon tumbles toward grass.

Review: 13w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD11c` (`unties ... full of` ↔ `unfastens ... packed with`), holding targets fixed.

### BD11g (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `dock_post_balloon_snap` | design=`content_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`marine_boating` | medium=`gas` | matched=`BD11a` | parent=`BD11a`)

**Context1:** Tied high on a dock post, a helium balloon snapped free.

**Context2:** Tied high on a dock post, a water-filled balloon snapped free.

**Target1:** The balloon shot into the sky.

**Target2:** The balloon plunged to the dock.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `BD11a`.

### BD12a (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:10/9 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.

**Context2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.

**Target1:** The balloon as a whole is less dense than air.

**Target2:** The balloon as a whole is denser than air.

Review: 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

### BD12b (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `hot_air_balloon_climb_drop_reverse` | design=`outcome_swap__temperature_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`gas`)

**Context1:** Airborne above a cool field, a hot-air balloon begins climbing steadily skyward.

**Context2:** Airborne above a cool field, a hot-air balloon begins sinking steadily groundward.

**Target1:** The air inside its canopy grew warmer.

**Target2:** The air inside its canopy grew cooler.

Review: 12w / 12w; 7w / 7w. Reverse thermal-buoyancy diagnostic inferring canopy warming vs. cooling from climbing vs. sinking.

### BD12c (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.

**Context2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.

**Target1:** The crimson lantern holds warmer air.

**Target2:** The violet lantern holds warmer air.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring warmer trapped air; parent for `BD12e`.

### BD12d (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `kitchen_balloons_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`household_kitchen` | medium=`gas`)

**Context1:** Let go indoors, the brown balloon hugs the ceiling while the gray balloon rests on the tiles.

**Context2:** Let go indoors, the gray balloon hugs the ceiling while the brown balloon rests on the tiles.

**Target1:** The gray balloon is denser overall.

**Target2:** The brown balloon is denser overall.

Review: 17w / 17w; 6w / 6w. The comparison concerns each balloon as a whole.

### BD12e (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature_outdoors` | medium=`gas` | matched=`BD12c` | parent=`BD12c`)

**Context1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.

**Context2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.

**Target1:** The violet lantern holds cooler air.

**Target2:** The crimson lantern holds cooler air.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `BD12c`, querying the sinking cooler-air lantern on identical contexts.

### BD12f (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:11/11 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_utility` | medium=`gas` | matched=`BD12a` | parent=`BD12a`)

**Context1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.

**Context2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.

**Target1:** The entire balloon weighs less than an equal volume of air.

**Target2:** The entire balloon weighs more than an equal volume of air.

Review: 15w / 15w; 11w / 11w. Matched target-synonym twin of `BD12a`, holding contexts fixed.

### BD12g (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:10/9 | control=`tense` | tense=`past` | setting=`workshop_utility` | medium=`gas` | matched=`BD12a` | parent=`BD12a`)

**Context1:** In a still workshop, Eli released a sealed balloon. It rose straight to the rafters.

**Context2:** In a still workshop, Eli released a sealed balloon. It sank straight to the floor.

**Target1:** The balloon as a whole was less dense than air.

**Target2:** The balloon as a whole was denser than air.

Review: 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

### BD13a (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya drops a small bead into a liquid denser than the bead.

**Context2:** Maya drops a small bead into a liquid less dense than the bead.

**Target1:** The bead floats near the top.

**Target2:** The bead sinks to the bottom.

Review: 12w / 13w; 6w / 6w. Explicit relational-medium baseline requiring zero material trivia; parent for `BD13f`.

### BD13b (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:7/7 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** A swimmer lies back in very salty dense sea water.

**Context2:** A swimmer lies back in plain fresh river water.

**Target1:** The swimmer floats higher in the water.

**Target2:** The swimmer sits lower in the water.

Review: 10w / 9w; 7w / 7w. Universal saltwater-vs-freshwater buoyancy scene grounded explicitly with `"dense"`; parent for `BD13h`.

### BD13c (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** A loaded freighter sails from a fresh river into denser salt sea water.

**Context2:** A loaded freighter sails from denser salt sea water into a fresh river.

**Target1:** The ship now rides slightly higher.

**Target2:** The ship now rides slightly lower.

Review: 13w / 13w; 6w / 6w. Before→after harbor/river transition using `"now"` so `"higher"`/`"lower"` is non-dangling; parent for `BD13g`.

### BD13d (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Matching beads enter two vats; the navy liquid is denser than a bead and the maroon is less dense.

**Context2:** Matching beads enter two vats; the maroon liquid is denser than a bead and the navy is less dense.

**Target1:** The bead floats in the navy liquid.

**Target2:** The bead floats in the maroon liquid.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`navy` ↔ `maroon`) stating liquid density relative to the bead; parent for `BD13e`.

### BD13e (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_utility` | medium=`liquid` | matched=`BD13d` | parent=`BD13d`)

**Context1:** Matching beads enter two vats; the maroon liquid is less dense than a bead and the navy is denser.

**Context2:** Matching beads enter two vats; the navy liquid is less dense than a bead and the maroon is denser.

**Target1:** The bead floats in the navy liquid.

**Target2:** The bead floats in the maroon liquid.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `BD13d`, preserving every word while naming the denser floating-bead liquid second.

### BD13f (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD13a` | parent=`BD13a`)

**Context1:** Maya places a small bead in a fluid denser than the bead.

**Context2:** Maya places a small bead in a fluid less dense than the bead.

**Target1:** The bead floats near the top.

**Target2:** The bead sinks to the bottom.

Review: 12w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD13a` (`drops ... into a liquid` ↔ `places ... in a fluid`), holding targets fixed.

### BD13g (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD13c` | parent=`BD13c`)

**Context1:** A loaded freighter sails from a fresh river into denser salt sea water.

**Context2:** A loaded freighter sails from denser salt sea water into a fresh river.

**Target1:** The hull now sits higher in water.

**Target2:** The hull now sits lower in water.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `BD13c`, holding contexts fixed.

### BD13h (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:9/9 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD13b` | parent=`BD13b`)

**Context1:** A swimmer lies back in very salty dense sea water.

**Context2:** A swimmer lies back in plain fresh river water.

**Target1:** The swimmer does not sit lower in the water.

**Target2:** The swimmer does not float higher in the water.

Review: 10w / 9w; 9w / 9w. Matched negated-target twin of `BD13b`, holding contexts fixed with zero negation in contexts.

### BD14a (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`mixed`)

**Context1:** Wading in a lake, Eli lowers a heavy rock from the air beneath the water.

**Context2:** Wading in a lake, Eli lifts a heavy rock from beneath the water into the air.

**Target1:** The rock suddenly feels lighter.

**Target2:** The rock suddenly feels heavier.

Review: 15w / 16w; 5w / 5w. Before→after cross-medium transition makes `"lighter"`/`"heavier"` physically exact even for a heavy rock; parent for `BD14f`.

### BD14b (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`marine_boating` | medium=`mixed`)

**Context1:** Hauling a heavy iron anchor, Leo pulls it out of the harbor into open air.

**Context2:** Lowering a heavy iron anchor, Leo dips it from open air down into the harbor.

**Target1:** The rope now feels a stronger tug.

**Target2:** The rope now feels a weaker tug.

Review: 15w / 15w; 7w / 7w. Marine anchor cross-medium scene using `"now"`; parent for past-tense `BD14g`.

### BD14c (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `pot_dipped_vs_lifted_sink` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/19, T:7/7 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`mixed`)

**Context1:** The sealed metal pot would sink if released. Sam lowers it fully underwater and holds it still.

**Context2:** The sealed metal pot would sink if released. Sam lifts it clear of the water and holds it still.

**Target1:** Holding the pot now takes less strain.

**Target2:** Holding the pot now takes more strain.

Review: 17w / 19w; 7w / 7w. Compare stationary support after immersion and removal. The sealed pot has negative buoyancy.

### BD14d (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`pool_recreation` | medium=`mixed`)

**Context1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.

**Context2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.

**Target1:** The dotted brick feels lighter to hold.

**Target2:** The plain brick feels lighter to hold.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) with natural inline equivalence phrasing; parent for `BD14e`.

### BD14e (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`pool_recreation` | medium=`mixed` | matched=`BD14d` | parent=`BD14d`)

**Context1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.

**Context2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.

**Target1:** The plain brick feels heavier to hold.

**Target2:** The dotted brick feels heavier to hold.

Review: 16w / 16w; 7w / 7w. Matched `target_polarity` twin of `BD14d`, querying the air-held heavier brick on identical contexts.

### BD14f (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`mixed` | matched=`BD14a` | parent=`BD14a`)

**Context1:** Wading in a lake, Eli dips a heavy rock from the air under the water.

**Context2:** Wading in a lake, Eli raises a heavy rock from under the water into the air.

**Target1:** The rock suddenly feels lighter.

**Target2:** The rock suddenly feels heavier.

Review: 15w / 16w; 5w / 5w. Matched context-wording synonym twin of `BD14a` (`lowers`/`lifts ... beneath` ↔ `dips`/`raises ... under`), holding targets fixed.

### BD14g (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`tense` | tense=`past` | setting=`marine_boating` | medium=`mixed` | matched=`BD14b` | parent=`BD14b`)

**Context1:** Hauling a heavy iron anchor, Leo pulled it out of the harbor into open air.

**Context2:** Lowering a heavy iron anchor, Leo dipped it from open air down into the harbor.

**Target1:** The rope then felt a stronger tug.

**Target2:** The rope then felt a weaker tug.

Review: 15w / 15w; 7w / 7w. Matched past-tense twin of `BD14b`.

### BD15a (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/8 | tier=`lexical_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Dock workers stack heavy steel crates onto a floating cargo barge.

**Context2:** Dock workers unload heavy steel crates off a floating cargo barge.

**Target1:** The barge now sits deeper in the water.

**Target2:** The barge now rides higher in the water.

Review: 11w / 11w; 8w / 8w. Harbor cargo-barge baseline with `"now"` making the draft-depth shift explicit; parent for `BD15f`.

### BD15b (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `canoe_campers_board_vs_step_out` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Two campers step into a floating canoe beside a quiet riverbank.

**Context2:** Two campers step out of a floating canoe onto a quiet riverbank.

**Target1:** The canoe settles lower now.

**Target2:** The canoe rises higher now.

Review: 11w / 12w; 5w / 5w. Outdoor canoe loading/unloading scene with crisp trailing `"now"`.

### BD15c (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.

**Context2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.

**Target1:** The tray now sinks lower in the tank.

**Target2:** The tray now floats higher in the tank.

Review: 14w / 14w; 8w / 8w. Workshop wash-tank scene contrasting adding vs. removing load; parent for `BD15g`.

### BD15d (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** On a calm pool, two matching rafts float; the striped carries heavy gear and the spotted sits empty.

**Context2:** On a calm pool, two matching rafts float; the spotted carries heavy gear and the striped sits empty.

**Target1:** The striped raft sits deeper in water.

**Target2:** The spotted raft sits deeper in water.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) on matching pool rafts; parent for `BD15e`.

### BD15e (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`pool_recreation` | medium=`liquid` | matched=`BD15d` | parent=`BD15d`)

**Context1:** On a calm pool, two matching rafts float; the spotted sits empty and the striped carries heavy gear.

**Context2:** On a calm pool, two matching rafts float; the striped sits empty and the spotted carries heavy gear.

**Target1:** The striped raft sits deeper in water.

**Target2:** The spotted raft sits deeper in water.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `BD15d`, preserving every word while naming the loaded deeper raft second.

### BD15f (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`marine_boating` | medium=`liquid` | matched=`BD15a` | parent=`BD15a`)

**Context1:** Heavy steel crates are stacked onto a floating cargo barge by dock workers.

**Context2:** Heavy steel crates are unloaded off a floating cargo barge by dock workers.

**Target1:** The barge now sits deeper in the water.

**Target2:** The barge now rides higher in the water.

Review: 13w / 13w; 8w / 8w. Matched passive-voice twin of `BD15a`, holding targets fixed.

### BD15g (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`liquid` | matched=`BD15c` | parent=`BD15c`)

**Context1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.

**Context2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.

**Target1:** The tray does not float higher in the tank.

**Target2:** The tray does not sink lower in the tank.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `BD15c`, holding contexts fixed with zero negation in contexts.

### BD16a (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.

**Context2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.

**Target1:** The barge carries a heavy load.

**Target2:** The barge carries a light load.

Review: 15w / 15w; 6w / 6w. Reverse diagnostic inferring cargo load from floating draft depth; parent for `BD16f`.

### BD16b (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Floating on a pool, Maya's toy raft sits almost up to its rim in water.

**Context2:** Floating on a pool, Maya's toy raft rides high with most of its hull dry.

**Target1:** The raft is heavily loaded.

**Target2:** The raft is lightly loaded.

Review: 15w / 15w; 5w / 5w. Poolside reverse diagnostic inferring load from draft height; parent for past-tense `BD16g`.

### BD16c (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `bead_two_jars_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Tested in two clear jars, the same bead floats in the tan jar and sinks in the pink jar.

**Context2:** Tested in two clear jars, the same bead floats in the pink jar and sinks in the tan jar.

**Target1:** The tan jar holds a denser liquid.

**Target2:** The pink jar holds a denser liquid.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring which jar contains the denser liquid without food trivia.

### BD16d (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.

**Context2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.

**Target1:** The teal liquid is denser.

**Target2:** The purple liquid is denser.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) querying the second-mentioned denser vat; parent for `BD16e`.

### BD16e (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD16d` | parent=`BD16d`)

**Context1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.

**Context2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.

**Target1:** The purple liquid is less dense.

**Target2:** The teal liquid is less dense.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD16d`, querying the less-dense liquid on identical contexts.

### BD16f (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD16a` | parent=`BD16a`)

**Context1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.

**Context2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.

**Target1:** Heavy cargo weighs the barge down.

**Target2:** Little cargo weighs the barge down.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD16a`, holding contexts fixed.

### BD16g (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | control=`tense` | tense=`past` | setting=`pool_recreation` | medium=`liquid` | matched=`BD16b` | parent=`BD16b`)

**Context1:** Floating on a pool, Maya's toy raft sat almost up to its rim in water.

**Context2:** Floating on a pool, Maya's toy raft rode high with most of its hull dry.

**Target1:** The raft was heavily loaded.

**Target2:** The raft was lightly loaded.

Review: 15w / 15w; 5w / 5w. Matched past-tense twin of `BD16b`.

### BD17a (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`BD17b`)

**Context1:** In a harbor, two blocks drop: the light red is less dense than water, the heavy blue denser.

**Context2:** In a harbor, two blocks drop: the light blue is less dense than water, the heavy red denser.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `BD17b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `BD17b`, `BD17e`, `BD17f`.

### BD17b (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`BD17a`)

**Context1:** In a harbor, two blocks drop: the heavy red is less dense than water, the light blue denser.

**Context2:** In a harbor, two blocks drop: the heavy blue is less dense than water, the light red denser.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of `BD17a` on identical targets; defeats a `heavy → sinks, light → floats` heuristic.

### BD17c (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Into a calm lake, Sam places a heavy solid object less dense than water.

**Context2:** Into a calm lake, Sam places a light solid object denser than water.

**Target1:** The object stays afloat.

**Target2:** The object sinks down.

Review: 14w / 13w; 4w / 4w. Single-object density-grounded conflicting baseline holding the placement verb (`places`) fixed; parent for `BD17g` and `BD17i`.

### BD17d (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** In a full bathtub, Maya releases a heavy sealed empty jug on the water.

**Context2:** In a full bathtub, Maya releases a light tiny metal coin on the water.

**Target1:** It bobs happily on top.

**Target2:** It plunges straight down below.

Review: 14w / 14w; 5w / 5w. Everyday household conflicting dissociation holding the verb (`releases`) fixed across both contexts; parent for `BD17h`.

### BD17e (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`BD17a, BD17f` | parent=`BD17a`)

**Context1:** In a harbor, two blocks drop: the heavy blue is denser than water, the light red less dense.

**Context2:** In a harbor, two blocks drop: the heavy red is denser than water, the light blue less dense.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17a` (aligned, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17f`.

### BD17f (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`BD17b, BD17e` | parent=`BD17b`)

**Context1:** In a harbor, two blocks drop: the light blue is denser than water, the heavy red less dense.

**Context2:** In a harbor, two blocks drop: the light red is denser than water, the heavy blue less dense.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17b` (conflicting, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17e`.

### BD17g (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD17c` | parent=`BD17c`)

**Context1:** Into a calm lake, a heavy solid object less dense than water is placed by Sam.

**Context2:** Into a calm lake, a light solid object denser than water is placed by Sam.

**Target1:** The object stays afloat.

**Target2:** The object sinks down.

Review: 16w / 15w; 4w / 4w. Matched passive-voice twin of `BD17c`, holding targets fixed.

### BD17h (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid` | matched=`BD17d` | parent=`BD17d`)

**Context1:** In a full bathtub, Maya puts a hefty sealed empty jug onto the water.

**Context2:** In a full bathtub, Maya puts a featherweight tiny metal coin onto the water.

**Target1:** It bobs happily on top.

**Target2:** It plunges straight down below.

Review: 14w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD17d` (`releases ... heavy/light on` ↔ `puts ... hefty/featherweight onto`), holding targets fixed.

### BD17i (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD17c` | parent=`BD17c`)

**Context1:** Into a calm lake, Sam placed a heavy solid object less dense than water.

**Context2:** Into a calm lake, Sam placed a light solid object denser than water.

**Target1:** The object stayed afloat.

**Target2:** The object sank down.

Review: 14w / 13w; 4w / 4w. Matched past-tense twin of `BD17c`.

### BD18a (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | setting=`pool_recreation` | medium=`liquid` | grid=`BD18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`BD18b`)

**Context1:** In a pool, two blocks drop: the tiny brown is less dense than water, the huge gray denser.

**Context2:** In a pool, two blocks drop: the tiny gray is less dense than water, the huge brown denser.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Density-grounded aligned-cue baseline paired with `BD18b` on identical targets (zero material lookup).

### BD18b (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | grid=`BD18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`BD18a`)

**Context1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.

**Context2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `BD18a` on identical targets; defeats a `huge → sinks, tiny → floats` heuristic; parent for `BD18e`.

### BD18c (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed in a deep water tank, a huge cube is less dense than water.

**Context2:** Placed in a deep water tank, a tiny cube is denser than water.

**Target1:** The cube stays on the surface.

**Target2:** The cube drops to the bottom.

Review: 14w / 13w; 6w / 6w. Single-object density-grounded conflicting dissociation opposing size against relative density; parent for `BD18f`.

### BD18d (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** In calm outdoor air, Eli releases a huge balloon holding gas far less dense than air.

**Context2:** In calm outdoor air, Eli releases a tiny balloon holding gas far denser than air.

**Target1:** The balloon rises into the sky.

**Target2:** The balloon falls to the grass.

Review: 16w / 15w; 6w / 6w. Gas-medium size-vs-buoyancy dissociation extending Skill 5 beyond water to air; parent for past-tense `BD18g`.

### BD18e (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | matched=`BD18b` | parent=`BD18b`)

**Context1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.

**Context2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.

**Target1:** The gray block sinks to the bottom.

**Target2:** The brown block sinks to the bottom.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of conflicting `BD18b`, querying the tiny sinking block on identical contexts.

### BD18f (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid` | matched=`BD18c` | parent=`BD18c`)

**Context1:** Placed in a deep water tank, a huge cube is less dense than water.

**Context2:** Placed in a deep water tank, a tiny cube is denser than water.

**Target1:** The cube remains afloat.

**Target2:** The cube sinks underwater.

Review: 14w / 13w; 4w / 4w. Matched target-synonym twin of `BD18c`, paraphrasing the motion outcome without leaking size/density cues.

### BD18g (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature_outdoors` | medium=`gas` | matched=`BD18d` | parent=`BD18d`)

**Context1:** In calm outdoor air, Eli released a huge balloon holding gas far less dense than air.

**Context2:** In calm outdoor air, Eli released a tiny balloon holding gas far denser than air.

**Target1:** The balloon rose into the sky.

**Target2:** The balloon fell to the grass.

Review: 16w / 15w; 6w / 6w. Matched past-tense twin of `BD18d`.

### BD18h (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`pool_recreation` | medium=`liquid` | supplement=`dissociation` | grid=`BD18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`BD18a` | parent=`BD18a`)

**Context1:** In a pool, two blocks drop: the huge gray is denser than water, the tiny brown less dense.

**Context2:** In a pool, two blocks drop: the huge brown is denser than water, the tiny gray less dense.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Matched to `BD18a`. Reverse the order of the two objects.

### BD18i (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | supplement=`dissociation` | grid=`BD18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`BD18b` | parent=`BD18b`)

**Context1:** In a pool, two blocks drop: the tiny gray is denser than water, the huge brown less dense.

**Context2:** In a pool, two blocks drop: the tiny brown is denser than water, the huge gray less dense.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Matched to `BD18b`. Reverse the order of the two objects.

### BD19a (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya shapes dense clay into a solid ball and sets it upright on calm water.

**Context2:** Maya shapes dense clay into a thin bowl and sets it upright on calm water.

**Target1:** The clay sinks under.

**Target2:** The clay stays afloat.

Review: 15w / 15w; 4w / 4w. Same-mass, same-material shaping dissociation specifying `"dense clay"` and `"upright on calm water"`; parent for `BD19f`.

### BD19b (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:4/4 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.

**Context2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.

**Target1:** The maroon box floats.

**Target2:** The navy box floats.

Review: 20w / 20w; 4w / 4w. The thin walls and trapped air support floating under everyday conditions. Parent for `BD19e`.

### BD19c (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.

**Context2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.

**Target1:** The steel plunges to the seabed.

**Target2:** The steel rides on the surface.

Review: 16w / 15w; 6w / 6w. Marine-hull dissociation explaining why hollow steel boats float while solid steel sinks; parent for `BD19g`.

### BD19d (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_metal_lump_vs_sealed_ball_pool` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Leo places a solid steel ball on the surface of a calm pool.

**Context2:** Leo places a sealed, thin-walled, air-filled steel ball on the surface of a calm pool.

**Target1:** The ball sinks to the bottom.

**Target2:** The ball bobs on the surface.

Review: 13w / 15w; 6w / 6w. Both balls are steel. The thin shell traps a large volume of air.

### BD19e (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:4/4 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid` | matched=`BD19b` | parent=`BD19b`)

**Context1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.

**Context2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.

**Target1:** The navy box sinks.

**Target2:** The maroon box sinks.

Review: 20w / 20w; 4w / 4w. Matched `target_polarity` twin of `BD19b`, querying the solid sinking box on identical contexts.

### BD19f (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid` | matched=`BD19a` | parent=`BD19a`)

**Context1:** Maya forms dense clay into a solid sphere and places it upright on calm water.

**Context2:** Maya forms dense clay into a thin cup and places it upright on calm water.

**Target1:** The clay sinks under.

**Target2:** The clay stays afloat.

Review: 15w / 15w; 4w / 4w. Matched context-wording synonym twin of `BD19a` (`shapes ... ball/bowl ... sets` ↔ `forms ... sphere/cup ... places`), holding targets fixed.

### BD19g (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:8/8 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | matched=`BD19c` | parent=`BD19c`)

**Context1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.

**Context2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.

**Target1:** The steel does not ride on the surface.

**Target2:** The steel does not plunge to the seabed.

Review: 16w / 15w; 8w / 8w. Matched negated-target twin of `BD19c`, holding contexts fixed with zero negation in contexts.

### BD20a (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`mixed`)

**Context1:** Eli lets go of a solid block less dense than water high in open air.

**Context2:** Eli lets go of a solid block less dense than water deep under a river.

**Target1:** The block falls downward.

**Target2:** The block rises upward.

Review: 15w / 15w; 4w / 4w. Zero-trivia cross-medium dissociation holding the release verb (`lets go of`) identical across air vs. water; parent for `BD20f`.

### BD20b (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`mixed`)

**Context1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.

**Context2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.

**Target1:** The crimson cube rises to the surface.

**Target2:** The violet cube rises to the surface.

Review: 19w / 19w; 7w / 7w. Density-grounded exact word-bag swap (`crimson` ↔ `violet`) stating both fall in air before testing underwater reversal; parent for `BD20e`.

### BD20c (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `empty_jar_air_vs_tub_kitchen` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`mixed`)

**Context1:** Nora lets go of a sealed empty jar high in kitchen air.

**Context2:** Nora lets go of a sealed empty jar deep inside a filled tub.

**Target1:** The jar drops straight down.

**Target2:** The jar pops straight up.

Review: 12w / 13w; 5w / 5w. Household air-vs-water reversal on the exact same sealed empty jar.

### BD20d (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `dock_wood_vs_iron_air_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`mixed`)

**Context1:** Both solid blocks fall in air. Sam releases the striped wooden block and the spotted iron block underwater.

**Context2:** Both solid blocks fall in air. Sam releases the spotted wooden block and the striped iron block underwater.

**Target1:** The striped block floats back up.

**Target2:** The spotted block floats back up.

Review: 18w / 18w; 6w / 6w. Both blocks are solid. Ordinary dry wood rises in water while solid iron sinks.

### BD20e (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`mixed` | matched=`BD20b` | parent=`BD20b`)

**Context1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.

**Context2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.

**Target1:** The crimson cube pops upward.

**Target2:** The violet cube pops upward.

Review: 19w / 19w; 5w / 5w. Matched target-synonym twin of `BD20b`, holding contexts fixed.

### BD20f (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`mixed` | matched=`BD20a` | parent=`BD20a`)

**Context1:** Eli lets go of a solid block less dense than water high in open air.

**Context2:** Eli lets go of a solid block less dense than water deep under a river.

**Target1:** The block does not rise upward.

**Target2:** The block does not fall downward.

Review: 15w / 15w; 6w / 6w. Matched negated-target twin of `BD20a`, holding contexts fixed with zero negation in contexts.

## Family: `fluid_drag_and_lift` (124 scenes, 191 pairs)

### FD01a (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `bedsheet_spread_vs_bundled_balcony` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/14, T:5/5 | tier=`lexical_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Maya releases a cotton bedsheet spread out flat off a high balcony.

**Context2:** Maya releases a cotton bedsheet rolled into a tight bundle off a high balcony.

**Target1:** The bedsheet drifts down slowly.

**Target2:** The bedsheet drops down fast.

Review: 12w / 14w; 5w / 5w. Subject-first comma-free baseline isolating spread area vs. compact bundle on the same bedsheet.

### FD01b (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `paper_sheet_flat_vs_ball_stairs` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Leo lets go of a wide unfolded sheet of notebook paper from a loft.

**Context2:** Leo lets go of a tightly crumpled ball of notebook paper from a loft.

**Target1:** The paper flutters down gently.

**Target2:** The paper plunges straight down.

Review: 14w / 14w; 5w / 5w. Everyday paper anchor holding verb (`lets go of`) fixed without commas.

### FD01c (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `jacket_spread_vs_packed_cliff` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Sam holds a light rain jacket wide open off a bridge and lets go.

**Context2:** Sam holds a light rain jacket packed tight off a bridge and lets go.

**Target1:** The jacket glides down slowly.

**Target2:** The jacket falls down swiftly.

Review: 14w / 14w; 5w / 5w. Outdoor bridge scene contrasting open rain jacket against packed tight jacket.

### FD01d (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `cardboard_flat_vs_folded_stadium` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Nora drops a wide flat foam mat off the top bleacher row.

**Context2:** Nora drops a tightly rolled foam mat off the top bleacher row.

**Target1:** The mat floats slowly downward.

**Target2:** The mat plummets rapidly downward.

Review: 12w / 12w; 5w / 5w. Sports bleacher scene contrasting flat wide mat against tightly rolled mat.

### FD01e (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `tarps_spread_vs_packed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two equal-weight tarps fall off a roof. The brown is spread flat and the gray packed tight.

**Context2:** Two equal-weight tarps fall off a roof. The gray is spread flat and the brown packed tight.

**Target1:** The gray tarp lands first.

**Target2:** The brown tarp lands first.

Review: 17w / 17w; 5w / 5w. Two-sentence comma-free exact word-bag swap (`brown` ↔ `gray`) querying the second-mentioned compact tarp.

### FD01f (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `cloth_squares_pool_deck_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Eli drops matching towels from a pier deck. The purple hangs wide open while the teal is knotted tight.

**Context2:** Eli drops matching towels from a pier deck. The teal hangs wide open while the purple is knotted tight.

**Target1:** The purple towel lands later.

**Target2:** The teal towel lands later.

Review: 19w / 19w; 5w / 5w. Two-sentence comma-free exact word-bag swap (`purple` ↔ `teal`) querying the slower spread towel.

### FD01g (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `tarps_spread_vs_packed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_transit` | medium=`gas` | matched=`FD01e` | parent=`FD01e`)

**Context1:** Two equal-weight tarps fall off a roof. The gray is packed tight and the brown spread flat.

**Context2:** Two equal-weight tarps fall off a roof. The brown is packed tight and the gray spread flat.

**Target1:** The gray tarp lands first.

**Target2:** The brown tarp lands first.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `FD01e`, preserving every word while naming the faster packed tarp first.

### FD01h (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `bedsheet_spread_vs_bundled_balcony` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/16, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | medium=`gas` | matched=`FD01a` | parent=`FD01a`)

**Context1:** A cotton bedsheet spread out flat is released by Maya off a high balcony.

**Context2:** A cotton bedsheet rolled into a tight bundle is released by Maya off a high balcony.

**Target1:** The bedsheet drifts down slowly.

**Target2:** The bedsheet drops down fast.

Review: 14w / 16w; 5w / 5w. Matched passive-voice twin of `FD01a`, holding targets fixed.

### FD01i (skill=`shape_area_and_falling_drag` | sub=`spread_vs_compact_fall` | `cardboard_flat_vs_folded_stadium` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_recreation` | medium=`gas` | matched=`FD01d` | parent=`FD01d`)

**Context1:** Nora lets go of a broad flat foam mat off the top bleacher row.

**Context2:** Nora lets go of a compact coiled foam mat off the top bleacher row.

**Target1:** The mat floats slowly downward.

**Target2:** The mat plummets rapidly downward.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `FD01d`, holding targets fixed.

### FD02a (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `supply_crate_canopy_open_vs_packed` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** A heavy supply crate falls through calm sky with its wide canopy fully open.

**Context2:** A heavy supply crate falls through calm sky with its wide canopy packed shut.

**Target1:** The crate descends slowly.

**Target2:** The crate plunges rapidly.

Review: 14w / 14w; 4w / 4w. Subject-first scene focusing on open vs. packed canopy area without relying on `"parachute"`.

### FD02b (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `umbrella_open_vs_shut_balcony` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Ana lets go of a wide open umbrella off a third-floor porch.

**Context2:** Ana lets go of a tightly closed umbrella off a third-floor porch.

**Target1:** The umbrella drifts down gently.

**Target2:** The umbrella drops straight fast.

Review: 12w / 12w; 5w / 5w. Everyday umbrella anchor using subject-first comma-free wording.

### FD02c (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `parachute_pack_open_vs_stowed_jump` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/13, T:7/6 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** High above a meadow, a skydiver's wide parachute billows completely open.

**Context2:** High above a meadow, a skydiver's wide parachute remains stowed inside its pack.

**Target1:** The skydiver slows to a gentle descent.

**Target2:** The skydiver falls at blistering speed.

Review: 11w / 13w; 7w / 6w. Familiar parachute anchor paired with non-cliché canopy scenes.

### FD02d (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `boat_sea_anchor_open_vs_folded` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Towed behind a moving boat, a canvas drag cone opens wide underwater.

**Context2:** Towed behind a moving boat, a canvas drag cone stays folded slim underwater.

**Target1:** The cone pulls back hard on the line.

**Target2:** The cone slips smoothly through the water.

Review: 12w / 13w; 8w / 7w. Underwater canopy drag (`medium=liquid`) extending open-vs-folded drag beyond air.

### FD02e (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `plastic_bags_open_vs_twisted_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`household_everyday` | medium=`gas`)

**Context1:** Two plastic bags tied to matching keys drop. The striped opens wide and the spotted stays twisted tight.

**Context2:** Two plastic bags tied to matching keys drop. The spotted opens wide and the striped stays twisted tight.

**Target1:** The striped bag drifts down slower.

**Target2:** The spotted bag drifts down slower.

Review: 18w / 18w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) with everyday non-cliché objects.

### FD02f (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `cargo_chutes_drop_zone_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two tool boxes drop from a crane. The navy chute opens wide while the maroon chute stays bundled shut.

**Context2:** Two tool boxes drop from a crane. The maroon chute opens wide while the navy chute stays bundled shut.

**Target1:** The maroon box hits the ground sooner.

**Target2:** The navy box hits the ground sooner.

Review: 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) querying the faster bundled box.

### FD02g (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `supply_crate_canopy_open_vs_packed` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD02a` | parent=`FD02a`)

**Context1:** A heavy supply crate falls through calm sky with its wide canopy fully open.

**Context2:** A heavy supply crate falls through calm sky with its wide canopy packed shut.

**Target1:** The crate drifts downward gently.

**Target2:** The crate drops downward swiftly.

Review: 14w / 14w; 5w / 5w. Matched target-synonym twin of `FD02a`, holding contexts fixed.

### FD02h (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `umbrella_open_vs_shut_balcony` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | medium=`gas` | matched=`FD02b` | parent=`FD02b`)

**Context1:** Ana lets go of a wide open umbrella off a third-floor porch.

**Context2:** Ana lets go of a tightly closed umbrella off a third-floor porch.

**Target1:** The umbrella does not drop straight fast.

**Target2:** The umbrella does not drift down gently.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `FD02b` on negation-free contexts.

### FD02i (skill=`shape_area_and_falling_drag` | sub=`open_canopy_vs_closed_drag` | `boat_sea_anchor_open_vs_folded` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/7 | control=`tense` | tense=`past` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD02d` | parent=`FD02d`)

**Context1:** Towed behind a moving boat, a canvas drag cone opened wide underwater.

**Context2:** Towed behind a moving boat, a canvas drag cone stayed folded slim underwater.

**Target1:** The cone pulled back hard on the line.

**Target2:** The cone slipped smoothly through the water.

Review: 12w / 13w; 8w / 7w. Matched past-tense twin of `FD02d`.

### FD03a (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `cyclist_crouched_vs_upright_track` | design=`posture_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Nora speeds along a flat track crouched low and narrow over her handlebars.

**Context2:** Nora speeds along a flat track sitting tall and wide on her seat.

**Target1:** She cuts through the air easily.

**Target2:** She pushes against heavy air drag.

Review: 13w / 13w; 6w / 6w. Comma-free sports streamlining scene contrasting narrow crouched posture against wide upright frontal area.

### FD03b (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `train_pointed_vs_flat_nose` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** A fast express train runs along a straight rail with a sleek pointed nose.

**Context2:** A fast express train runs along a straight rail with a flat boxy front.

**Target1:** Air parts smoothly around the train.

**Target2:** Air pushes hard against the train.

Review: 14w / 14w; 6w / 6w. Transit streamlining contrast comparing sleek pointed front against flat boxy front.

### FD03c (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `diver_streamlined_vs_sprawled_pool` | design=`posture_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Eli pushes off a pool wall stretched straight and narrow like a spear.

**Context2:** Eli pushes off a pool wall with arms and legs spread wide apart.

**Target1:** He glides far across the pool.

**Target2:** He slows to a halt quickly.

Review: 13w / 13w; 6w / 6w. Swimming hydrodynamics scene testing streamlined glide vs. wide spread braking.

### FD03d (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `hand_flat_vs_edge_car_window` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Sam holds a flat wooden board thin edge forward into a steady wind.

**Context2:** Sam holds a flat wooden board wide face forward into a steady wind.

**Target1:** The wind slides past with little push.

**Target2:** The wind shoves back with strong drag.

Review: 13w / 13w; 7w / 7w. Plain everyday `thin edge forward` vs. `wide face forward` phrasing without hyphens or commas.

### FD03e (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `paddles_edge_vs_flat_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Two paddles sweep underwater equally fast. The crimson cuts thin edge first while the violet moves wide face first.

**Context2:** Two paddles sweep underwater equally fast. The violet cuts thin edge first while the crimson moves wide face first.

**Target1:** The violet paddle meets heavier water drag.

**Target2:** The crimson paddle meets heavier water drag.

Review: 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) avoiding `"edge-on"`/`"broad-side"`.

### FD03f (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `trays_fan_stream_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`household_everyday` | medium=`gas`)

**Context1:** Two kitchen trays face a steady fan blast. The dotted turns narrow edge forward and the plain flat face forward.

**Context2:** Two kitchen trays face a steady fan blast. The plain turns narrow edge forward and the dotted flat face forward.

**Target1:** The plain tray feels stronger air push.

**Target2:** The dotted tray feels stronger air push.

Review: 20w / 20w; 7w / 7w. Two-sentence household exact word-bag swap (`dotted` ↔ `plain`) testing orientation in a fan stream.

### FD03g (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `paddles_edge_vs_flat_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD03e` | parent=`FD03e`)

**Context1:** Two paddles sweep underwater equally fast. The crimson cuts thin edge first while the violet moves wide face first.

**Context2:** Two paddles sweep underwater equally fast. The violet cuts thin edge first while the crimson moves wide face first.

**Target1:** The crimson paddle slices through more easily.

**Target2:** The violet paddle slices through more easily.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `FD03e`, querying the streamlined paddle instead.

### FD03h (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `train_pointed_vs_flat_nose` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_transit` | medium=`gas` | matched=`FD03b` | parent=`FD03b`)

**Context1:** A speedy express train glides along a straight rail with a sharp tapered nose.

**Context2:** A speedy express train glides along a straight rail with a blunt square front.

**Target1:** Air parts smoothly around the train.

**Target2:** Air pushes hard against the train.

Review: 14w / 14w; 6w / 6w. Matched synonym-predicate twin of `FD03b`, holding targets fixed.

### FD03i (skill=`shape_area_and_falling_drag` | sub=`streamlined_vs_blunt_motion_in_fluid` | `diver_streamlined_vs_sprawled_pool` | design=`posture_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:8/8 | control=`target_form` | target_form=`negated` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD03c` | parent=`FD03c`)

**Context1:** Eli pushes off a pool wall stretched straight and narrow like a spear.

**Context2:** Eli pushes off a pool wall with arms and legs spread wide apart.

**Target1:** He does not slow to a quick halt.

**Target2:** He does not glide far across the pool.

Review: 13w / 13w; 8w / 8w. Matched negated-target twin of `FD03c` on negation-free contexts.

### FD04a (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `boat_bow_drag_shape_reverse` | design=`outcome_swap__shape_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** A wooden boat moves across a calm lake and slices cleanly with little drag.

**Context2:** A wooden boat moves across a calm lake and plows sluggishly with heavy drag.

**Target1:** The boat has a narrow pointed bow.

**Target2:** The boat has a wide flat front.

Review: 14w / 14w; 7w / 7w. Comma-free reverse streamlining diagnostic in water with zero shape words in contexts.

### FD04b (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `swimmer_glide_posture_reverse` | design=`outcome_swap__posture_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`liquid`)

**Context1:** Maya kicks off a pool wall and glides effortlessly across half the lane.

**Context2:** Maya kicks off a pool wall and slows abruptly within a short stretch.

**Target1:** Maya kept her body narrow and straight.

**Target2:** Maya spread her arms and legs wide.

Review: 13w / 13w; 7w / 7w. Swimming reverse diagnostic inferring streamlined vs. wide posture from glide distance.

### FD04c (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `cloth_drop_fold_reverse` | design=`outcome_swap__shape_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Dropped from a stairwell landing, a linen napkin drifts slowly side to side.

**Context2:** Dropped from a stairwell landing, a linen napkin drops straight and fast.

**Target1:** The napkin is unfolded flat.

**Target2:** The napkin is wadded tight.

Review: 13w / 12w; 5w / 5w. Household reverse diagnostic inferring unfolded vs. wadded cloth from fall behavior.

### FD04d (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `crate_chute_speed_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Released from a cargo plane, a heavy supply box drifts steadily down at gentle speed.

**Context2:** Released from a cargo plane, a heavy supply box plummets toward the runway at huge speed.

**Target1:** Its wide canopy opened fully.

**Target2:** Its wide canopy stayed shut.

Review: 15w / 16w; 5w / 5w. Transit reverse diagnostic inferring open vs. shut canopy from fall speed.

### FD04e (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `blankets_tower_drop_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Matching wool blankets fall off a tower. The tan drifts slowly while the pink drops fast.

**Context2:** Matching wool blankets fall off a tower. The pink drifts slowly while the tan drops fast.

**Target1:** The tan blanket is spread out flat.

**Target2:** The pink blanket is spread out flat.

Review: 16w / 16w; 7w / 7w. Two-sentence exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring spread shape.

### FD04f (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `paddles_water_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Two matching oars pull through pond water. The red cuts easily while the blue strains against heavy drag.

**Context2:** Two matching oars pull through pond water. The blue cuts easily while the red strains against heavy drag.

**Target1:** The blue oar faces wide side forward.

**Target2:** The red oar faces wide side forward.

Review: 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`red` ↔ `blue`) reverse diagnostic inferring flat-face orientation.

### FD04g (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `cyclists_track_air_drag_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Coasting equally fast on a windless track, the green cyclist slows soon while the yellow glides far ahead.

**Context2:** Coasting equally fast on a windless track, the yellow cyclist slows soon while the green glides far ahead.

**Target1:** The green cyclist sits upright and wide.

**Target2:** The yellow cyclist sits upright and wide.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `yellow`) reverse diagnostic inferring upright posture from faster air-drag slowing.

### FD04h (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `paddles_water_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD04f` | parent=`FD04f`)

**Context1:** Two matching oars pull through pond water. The blue strains against heavy drag while the red cuts easily.

**Context2:** Two matching oars pull through pond water. The red strains against heavy drag while the blue cuts easily.

**Target1:** The blue oar faces wide side forward.

**Target2:** The red oar faces wide side forward.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `FD04f`, preserving every word while naming the queried oar first.

### FD04i (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `boat_bow_drag_shape_reverse` | design=`outcome_swap__shape_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD04a` | parent=`FD04a`)

**Context1:** A wooden boat moves across a calm lake and slices cleanly with little drag.

**Context2:** A wooden boat moves across a calm lake and plows sluggishly with heavy drag.

**Target1:** The boat sports a slim tapered bow.

**Target2:** The boat sports a broad blunt nose.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `FD04a`, holding contexts fixed.

### FD04j (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `blankets_tower_drop_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD04e` | parent=`FD04e`)

**Context1:** Matching wool blankets fall off a tower. The tan drifts slowly while the pink drops fast.

**Context2:** Matching wool blankets fall off a tower. The pink drifts slowly while the tan drops fast.

**Target1:** The pink blanket is rolled compact and tight.

**Target2:** The tan blanket is rolled compact and tight.

Review: 16w / 16w; 8w / 8w. Matched converse-polarity twin of `FD04e`, querying the fast-dropping blanket instead.

### FD04k (skill=`shape_area_and_falling_drag` | sub=`reverse_shape_drag_inference` | `cloth_drop_fold_reverse` | design=`outcome_swap__shape_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | medium=`gas` | matched=`FD04c` | parent=`FD04c`)

**Context1:** Dropped from a stairwell landing, a linen napkin drifted slowly side to side.

**Context2:** Dropped from a stairwell landing, a linen napkin dropped straight and fast.

**Target1:** The napkin was unfolded flat.

**Target2:** The napkin was wadded tight.

Review: 13w / 12w; 5w / 5w. Matched past-tense twin of `FD04c`.

### FD05a (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `coin_air_vs_lake_fall` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:8/8 | tier=`lexical_baseline` | setting=`water_swimming_boating` | medium=`mixed`)

**Context1:** Eli releases a flat metal coin into open air from a high dock.

**Context2:** Eli releases a flat metal coin beneath the surface of a deep lake.

**Target1:** As it drops, the coin gains speed rapidly.

**Target2:** As it drops, the coin settles down slowly.

Review: 13w / 13w; 8w / 8w. Ongoing-descent wording makes air vs. water drag unmistakable on a flat coin with zero `air`/`water` echo in targets.

### FD05b (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `pebble_balcony_vs_pool_drop` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`mixed`)

**Context1:** Maya lets a flat river stone fall through open air down a deep pit.

**Context2:** Maya lets a flat river stone fall through clear water down a deep pool.

**Target1:** The stone accelerates fast as it drops.

**Target2:** The stone sinks slowly as it drops.

Review: 14w / 14w; 7w / 7w. Holds verb (`lets ... fall`) fixed across pit air vs. pool water.

### FD05c (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `button_air_vs_bath_drop` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/8 | tier=`simple_baseline` | setting=`household_everyday` | medium=`mixed`)

**Context1:** A heavy glass button slips from Nora's fingers into open bathroom air.

**Context2:** A heavy glass button slips from Nora's fingers beneath deep bath water.

**Target1:** The button drops in a flash.

**Target2:** The button drifts down at a slow pace.

Review: 12w / 12w; 6w / 8w. Everyday bathroom scene with zero commas and zero `air`/`water` in targets.

### FD05d (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `acorn_air_vs_pond_fall` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`mixed`)

**Context1:** A dense wet pebble falls through still air beside a cliff wall.

**Context2:** A dense wet pebble falls through still water inside a deep spring.

**Target1:** The pebble picks up speed swiftly.

**Target2:** The pebble sinks down gently.

Review: 12w / 12w; 6w / 5w. Nature contrast isolating air vs. water drag on a dense pebble.

### FD05e (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `keys_air_vs_water_tube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_transit` | medium=`mixed`)

**Context1:** Matching brass keys drop down tall tubes. The navy falls through air and the maroon falls through water.

**Context2:** Matching brass keys drop down tall tubes. The maroon falls through air and the navy falls through water.

**Target1:** The navy key reaches the bottom first.

**Target2:** The maroon key reaches the bottom first.

Review: 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) contrasting fall speed through air vs. water.

### FD05f (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `washers_shaft_air_vs_tank_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`workshop_transit` | medium=`mixed`)

**Context1:** Two metal washers drop equal heights. The striped drops in water while the spotted drops in open air.

**Context2:** Two metal washers drop equal heights. The spotted drops in water while the striped drops in open air.

**Target1:** The striped washer takes longer to reach bottom.

**Target2:** The spotted washer takes longer to reach bottom.

Review: 18w / 18w; 8w / 8w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) querying the slower water-dropped washer.

### FD05g (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `keys_air_vs_water_tube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_transit` | medium=`mixed` | matched=`FD05e` | parent=`FD05e`)

**Context1:** Matching brass keys drop down tall tubes. The maroon falls through water and the navy falls through air.

**Context2:** Matching brass keys drop down tall tubes. The navy falls through water and the maroon falls through air.

**Target1:** The navy key reaches the bottom first.

**Target2:** The maroon key reaches the bottom first.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `FD05e`, preserving every word while naming the air-falling key second.

### FD05h (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `coin_air_vs_lake_fall` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`water_swimming_boating` | medium=`mixed` | matched=`FD05a` | parent=`FD05a`)

**Context1:** A flat metal coin is released by Eli into open air from a high dock.

**Context2:** A flat metal coin is released by Eli beneath the surface of a deep lake.

**Target1:** As it drops, the coin gains speed rapidly.

**Target2:** As it drops, the coin settles down slowly.

Review: 15w / 15w; 8w / 8w. Matched passive-voice twin of `FD05a`, holding targets fixed.

### FD05i (skill=`medium_thickness_and_fluid_drag` | sub=`falling_in_air_vs_water` | `acorn_air_vs_pond_fall` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`outdoors_wind_sky` | medium=`mixed` | matched=`FD05d` | parent=`FD05d`)

**Context1:** A heavy wet pebble drops through calm air beside a cliff wall.

**Context2:** A heavy wet pebble drops through calm water inside a deep spring.

**Target1:** The pebble picks up speed swiftly.

**Target2:** The pebble sinks down gently.

Review: 12w / 12w; 6w / 5w. Matched synonym-predicate twin of `FD05d`, holding targets fixed.

### FD06a (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `spoon_water_vs_batter_stir` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Maya stirs a wooden spoon steadily around a bowl of thin water.

**Context2:** Maya stirs a wooden spoon steadily around a bowl of thick batter.

**Target1:** The spoon glides with little drag.

**Target2:** The spoon pushes against heavy drag.

Review: 12w / 12w; 6w / 6w. Everyday kitchen stirring contrast holding verb (`stirs`) fixed with zero commas.

### FD06b (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `toy_boat_tow_water_vs_mud` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`liquid`)

**Context1:** Sam pulls a weighted toy boat by a string across clear thin pond water.

**Context2:** Sam pulls a weighted toy boat by a string across thick liquid mud.

**Target1:** The boat glides forward smoothly.

**Target2:** The boat drags forward sluggishly.

Review: 14w / 13w; 5w / 5w. Towing through thin water vs. thick mud (non-stirring motion through liquid).

### FD06c (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `whisk_lifted_water_vs_honey` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/6 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Leo pulls a wire whisk straight upward through a deep jar of water.

**Context2:** Leo pulls a wire whisk straight upward through a deep jar of honey.

**Target1:** The whisk lifts easily.

**Target2:** The whisk pulls hard against drag.

Review: 13w / 13w; 4w / 6w. Lifting motion through thin water vs. thick honey.

### FD06d (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `wader_clear_stream_vs_thick_sludge` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Ana walks knee-deep across a clear shallow bay of thin water.

**Context2:** Ana walks knee-deep across a soft shallow bog of thick mud.

**Target1:** Her legs swing forward easily.

**Target2:** Her legs strain against heavy drag.

Review: 11w / 11w; 5w / 6w. Wading motion through thin water vs. thick mud.

### FD06e (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `rings_thin_vs_thick_fluid_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_transit` | medium=`liquid`)

**Context1:** Matching metal rings drop into tall jars. The crimson enters a thin fluid and the violet a thick fluid.

**Context2:** Matching metal rings drop into tall jars. The violet enters a thin fluid and the crimson a thick fluid.

**Target1:** The violet ring sinks more slowly.

**Target2:** The crimson ring sinks more slowly.

Review: 19w / 19w; 6w / 6w. Property-grounded two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the slower thick-fluid ring.

### FD06f (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `stirrers_oil_vs_water_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_transit` | medium=`liquid`)

**Context1:** Two rods sweep across vats at equal speed. The brown crosses thin water and the gray crosses thick oil.

**Context2:** Two rods sweep across vats at equal speed. The gray crosses thin water and the brown crosses thick oil.

**Target1:** The gray rod meets stronger drag.

**Target2:** The brown rod meets stronger drag.

Review: 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) moving rods through water vs. thick motor oil.

### FD06g (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `spoon_water_vs_batter_stir` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | medium=`liquid` | matched=`FD06a` | parent=`FD06a`)

**Context1:** Maya stirs a wooden spoon steadily around a bowl of thin water.

**Context2:** Maya stirs a wooden spoon steadily around a bowl of thick batter.

**Target1:** The spoon moves around smoothly.

**Target2:** The spoon strains against strong drag.

Review: 12w / 12w; 5w / 6w. Matched target-synonym twin of `FD06a`, holding contexts fixed.

### FD06h (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `toy_boat_tow_water_vs_mud` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`outdoors_wind_sky` | medium=`liquid` | matched=`FD06b` | parent=`FD06b`)

**Context1:** Sam pulls a weighted toy boat by a string across clear thin pond water.

**Context2:** Sam pulls a weighted toy boat by a string across thick liquid mud.

**Target1:** The boat does not drag forward sluggishly.

**Target2:** The boat does not glide forward smoothly.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `FD06b` on negation-free contexts.

### FD06i (skill=`medium_thickness_and_fluid_drag` | sub=`thin_vs_thick_liquid_drag` | `whisk_lifted_water_vs_honey` | design=`fluid_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/6 | control=`tense` | tense=`past` | setting=`household_everyday` | medium=`liquid` | matched=`FD06c` | parent=`FD06c`)

**Context1:** Leo pulled a wire whisk straight upward through a deep jar of water.

**Context2:** Leo pulled a wire whisk straight upward through a deep jar of honey.

**Target1:** The whisk lifted easily.

**Target2:** The whisk pulled hard against drag.

Review: 13w / 13w; 4w / 6w. Matched past-tense twin of `FD06c`.

### FD07a (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `jogger_arms_path_vs_pool` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`mixed`)

**Context1:** Nora swings her arms briskly while jogging along an open dry path.

**Context2:** Nora swings her arms briskly while jogging chest-deep in a pool.

**Target1:** Her arms move forward effortlessly.

**Target2:** Her arms fight strong drag.

Review: 12w / 11w; 5w / 5w. Comma-free athletic contrast isolating water drag against arm motion.

### FD07b (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `pendulum_air_vs_tank_swing` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:8/7 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`mixed`)

**Context1:** A hanging metal weight swings back and forth inside an empty dry tank.

**Context2:** A hanging metal weight swings back and forth inside a full water tank.

**Target1:** The weight keeps swinging for a long time.

**Target2:** The weight slows to a stop quickly.

Review: 13w / 13w; 8w / 7w. Hanging weight swinging in air vs. underwater.

### FD07c (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `bat_swing_yard_vs_pool` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`mixed`)

**Context1:** Ben swings a wooden bat at full force through calm yard air.

**Context2:** Ben swings a wooden bat at full force beneath deep pool water.

**Target1:** The bat whips around rapidly.

**Target2:** The bat moves around sluggishly.

Review: 12w / 12w; 5w / 5w. Everyday bat swing contrasting air vs. underwater drag.

### FD07d (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `ladle_wave_air_vs_soup_pot` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/13, T:6/6 | tier=`simple_baseline` | setting=`household_everyday` | medium=`mixed`)

**Context1:** Maya sweeps a wide metal ladle swiftly across empty kitchen air.

**Context2:** Maya sweeps a wide metal ladle swiftly through a full pot of water.

**Target1:** Her wrist feels almost no resistance.

**Target2:** Her wrist feels a heavy tug.

Review: 11w / 13w; 6w / 6w. Household kitchen ladle sweep contrasting empty air vs. full pot of water.

### FD07e (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `oars_air_vs_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`mixed`)

**Context1:** Two oars swing equally hard. The dotted sweeps through open air while the plain sweeps underwater.

**Context2:** Two oars swing equally hard. The plain sweeps through open air while the dotted sweeps underwater.

**Target1:** The plain oar slows down sooner.

**Target2:** The dotted oar slows down sooner.

Review: 16w / 16w; 6w / 6w. Two-sentence exact word-bag swap (`dotted` ↔ `plain`) querying the second-mentioned underwater oar.

### FD07f (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `sticks_air_vs_stream_sweep_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`mixed`)

**Context1:** Eli sweeps two sticks equally fast. The tan slices through breezy air and the pink pushes through stream water.

**Context2:** Eli sweeps two sticks equally fast. The pink slices through breezy air and the tan pushes through stream water.

**Target1:** The pink stick meets stronger drag.

**Target2:** The tan stick meets stronger drag.

Review: 19w / 19w; 6w / 6w. Outdoor stream exact word-bag swap (`tan` ↔ `pink`).

### FD07g (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `oars_air_vs_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`water_swimming_boating` | medium=`mixed` | matched=`FD07e` | parent=`FD07e`)

**Context1:** Two oars swing equally hard. The dotted sweeps through open air while the plain sweeps underwater.

**Context2:** Two oars swing equally hard. The plain sweeps through open air while the dotted sweeps underwater.

**Target1:** The dotted oar slices through more freely.

**Target2:** The plain oar slices through more freely.

Review: 16w / 16w; 7w / 7w. Matched converse-polarity twin of `FD07e`, querying the open-air oar instead.

### FD07h (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `bat_swing_yard_vs_pool` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_recreation` | medium=`mixed` | matched=`FD07c` | parent=`FD07c`)

**Context1:** Ben sweeps a wooden bat with full effort through still yard air.

**Context2:** Ben sweeps a wooden bat with full effort beneath deep pool water.

**Target1:** The bat whips around rapidly.

**Target2:** The bat moves around sluggishly.

Review: 12w / 12w; 5w / 5w. Matched synonym-predicate twin of `FD07c`, holding targets fixed.

### FD07i (skill=`medium_thickness_and_fluid_drag` | sub=`sweeping_through_air_vs_water` | `pendulum_air_vs_tank_swing` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/8 | control=`target_form` | target_form=`negated` | setting=`workshop_transit` | medium=`mixed` | matched=`FD07b` | parent=`FD07b`)

**Context1:** A hanging metal weight swings back and forth inside an empty dry tank.

**Context2:** A hanging metal weight swings back and forth inside a full water tank.

**Target1:** The weight does not halt right away.

**Target2:** The weight does not keep swinging for long.

Review: 13w / 13w; 7w / 8w. Matched negated-target twin of `FD07b` on negation-free contexts.

### FD08a (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `paddle_bucket_thickness_reverse` | design=`outcome_swap__fluid_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Sam drags a flat wooden paddle across a bucket of liquid. It glides easily.

**Context2:** Sam drags a flat wooden paddle across a bucket of liquid. It strains heavily.

**Target1:** The liquid is thin and watery.

**Target2:** The liquid is thick and syrupy.

Review: 14w / 14w; 6w / 6w. Reverse diagnostic inferring fluid viscosity from stirring effort.

### FD08b (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `pendulum_damp_air_vs_water_reverse` | design=`outcome_swap__medium_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`mixed`)

**Context1:** Released inside a sealed glass tank, a swinging metal ball keeps swinging back and forth freely.

**Context2:** Released inside a sealed glass tank, a swinging metal ball slows and stops after one swing.

**Target1:** The tank holds open air.

**Target2:** The tank holds dense liquid.

Review: 16w / 16w; 5w / 5w. Reverse diagnostic inferring air vs. dense liquid from pendulum damping.

### FD08c (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `spoon_lift_fluid_thickness_reverse` | design=`outcome_swap__fluid_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Nora lifts a metal spoon straight out of a deep jar. It rises smoothly with little pull.

**Context2:** Nora lifts a metal spoon straight out of a deep jar. It pulls sluggishly with heavy drag.

**Target1:** The jar holds thin liquid.

**Target2:** The jar holds thick syrup.

Review: 17w / 17w; 5w / 5w. Kitchen reverse diagnostic inferring thin liquid vs. thick syrup from lifting drag.

### FD08d (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `coin_drop_tube_medium_reverse` | design=`outcome_swap__medium_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:4/4 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`mixed`)

**Context1:** Dropped down a tall clear cylinder, a flat coin reaches the bottom in a split second.

**Context2:** Dropped down a tall clear cylinder, a flat coin flutters gently down over several long seconds.

**Target1:** The cylinder holds air.

**Target2:** The cylinder holds water.

Review: 16w / 16w; 4w / 4w. Reverse diagnostic inferring air vs. water from coin descent speed.

### FD08e (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `nuts_jars_thickness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`workshop_transit` | medium=`liquid`)

**Context1:** Matching metal nuts sink in two tall jars. The brown plunges fast and the gray crawls slowly.

**Context2:** Matching metal nuts sink in two tall jars. The gray plunges fast and the brown crawls slowly.

**Target1:** The gray nut's jar holds thicker liquid.

**Target2:** The brown nut's jar holds thicker liquid.

Review: 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic inferring thicker liquid.

### FD08f (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `waders_bay_mud_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`liquid`)

**Context1:** Two walkers wade across shallow channels. The purple steps easily while the teal strains against sluggish drag.

**Context2:** Two walkers wade across shallow channels. The teal steps easily while the purple strains against sluggish drag.

**Target1:** The teal channel holds thicker mud.

**Target2:** The purple channel holds thicker mud.

Review: 17w / 17w; 6w / 6w. Outdoor reverse diagnostic exact word-bag swap (`purple` ↔ `teal`).

### FD08g (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `balls_swing_chambers_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`sports_recreation` | medium=`mixed`)

**Context1:** Two hanging balls swing inside clear chambers. The red swings smoothly for ages while the blue halts right away.

**Context2:** Two hanging balls swing inside clear chambers. The blue swings smoothly for ages while the red halts right away.

**Target1:** The blue chamber is filled with liquid.

**Target2:** The red chamber is filled with liquid.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) reverse diagnostic inferring liquid-filled vs. air-filled chamber.

### FD08h (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `waders_bay_mud_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`outdoors_wind_sky` | medium=`liquid` | matched=`FD08f` | parent=`FD08f`)

**Context1:** Two walkers wade across shallow channels. The teal strains against sluggish drag while the purple steps easily.

**Context2:** Two walkers wade across shallow channels. The purple strains against sluggish drag while the teal steps easily.

**Target1:** The teal channel holds thicker mud.

**Target2:** The purple channel holds thicker mud.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `FD08f`, preserving every word while naming the mud channel first.

### FD08i (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `paddle_bucket_thickness_reverse` | design=`outcome_swap__fluid_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | medium=`liquid` | matched=`FD08a` | parent=`FD08a`)

**Context1:** Sam drags a flat wooden paddle across a bucket of liquid. It glides easily.

**Context2:** Sam drags a flat wooden paddle across a bucket of liquid. It strains heavily.

**Target1:** The bucket holds runny thin fluid.

**Target2:** The bucket holds dense viscous fluid.

Review: 14w / 14w; 6w / 6w. Matched target-synonym twin of `FD08a`, holding contexts fixed.

### FD08j (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `balls_swing_chambers_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_recreation` | medium=`mixed` | matched=`FD08g` | parent=`FD08g`)

**Context1:** Two hanging balls swing inside clear chambers. The red swings smoothly for ages while the blue halts right away.

**Context2:** Two hanging balls swing inside clear chambers. The blue swings smoothly for ages while the red halts right away.

**Target1:** The red chamber is filled with air.

**Target2:** The blue chamber is filled with air.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `FD08g`, querying the air-filled chamber instead.

### FD08k (skill=`medium_thickness_and_fluid_drag` | sub=`reverse_fluid_drag_inference` | `coin_drop_tube_medium_reverse` | design=`outcome_swap__medium_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:4/4 | control=`tense` | tense=`past` | setting=`water_swimming_boating` | medium=`mixed` | matched=`FD08d` | parent=`FD08d`)

**Context1:** Dropped down a tall clear cylinder, a flat coin reached the bottom in a split second.

**Context2:** Dropped down a tall clear cylinder, a flat coin fluttered gently down over several long seconds.

**Target1:** The cylinder held air.

**Target2:** The cylinder held water.

Review: 16w / 16w; 4w / 4w. Matched past-tense twin of `FD08d`.

### FD09a (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `curtain_fan_draft_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:4/5 | tier=`lexical_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** A light sheer curtain hangs in a steady fan draft.

**Context2:** A light sheer curtain hangs in still room air.

**Target1:** The curtain billows sideways.

**Target2:** The curtain hangs straight down.

Review: 10w / 9w; 4w / 5w. Direct indoor airflow baseline avoiding any appliance switch-state hop.

### FD09b (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `rain_crosswind_vs_calm_yard` | design=`flow_presence__concept_swap` | dir=`forward` | review=`A` | words=C:11/10, T:4/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Light rain falls across an open field during a strong crosswind.

**Context2:** Light rain falls across an open field during dead-calm weather.

**Target1:** The raindrops slant sideways.

**Target2:** The raindrops drop straight down.

Review: 11w / 10w; 4w / 5w. Outdoor weather scene contrasting crosswind slant against straight vertical fall.

### FD09c (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `laundry_breeze_vs_still_line` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Wet shirts hang from a backyard clothesline in a brisk gust.

**Context2:** Wet shirts hang from a backyard clothesline in still air.

**Target1:** The shirts flap outward sideways.

**Target2:** The shirts dangle straight downward.

Review: 11w / 10w; 5w / 5w. Everyday household clothesline contrast.

### FD09d (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `shuttlecock_breeze_vs_calm_court` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Maya pops a light shuttlecock straight up in a strong crosswind.

**Context2:** Maya pops a light shuttlecock straight up in completely calm air.

**Target1:** It drifts far off to one side.

**Target2:** It lands back near her feet.

Review: 11w / 11w; 7w / 6w. Sports scene testing sideways wind drift on a light shuttlecock with zero lexical overlap.

### FD09e (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `ribbons_air_vent_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two cloth ribbons hang near vents. Air blasts past the purple ribbon while air stays still by the teal.

**Context2:** Two cloth ribbons hang near vents. Air blasts past the teal ribbon while air stays still by the purple.

**Target1:** The purple ribbon streams out sideways.

**Target2:** The teal ribbon streams out sideways.

Review: 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) using indoor air-vent flow.

### FD09f (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `flags_pier_wind_vs_shelter_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Two boat pennants hang on a pier. Brisk wind sweeps the crimson pennant while calm air surrounds the violet.

**Context2:** Two boat pennants hang on a pier. Brisk wind sweeps the violet pennant while calm air surrounds the crimson.

**Target1:** The violet pennant hangs limp.

**Target2:** The crimson pennant hangs limp.

Review: 19w / 19w; 5w / 5w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the calm-air pennant.

### FD09g (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `ribbons_air_vent_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_transit` | medium=`gas` | matched=`FD09e` | parent=`FD09e`)

**Context1:** Two cloth ribbons hang near vents. Air stays still by the teal while air blasts past the purple ribbon.

**Context2:** Two cloth ribbons hang near vents. Air stays still by the purple while air blasts past the teal ribbon.

**Target1:** The purple ribbon streams out sideways.

**Target2:** The teal ribbon streams out sideways.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `FD09e`, preserving every word while naming the blowing vent second.

### FD09h (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `shuttlecock_breeze_vs_calm_court` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`sports_recreation` | medium=`gas` | matched=`FD09d` | parent=`FD09d`)

**Context1:** A light shuttlecock is popped straight up by Maya in a strong crosswind.

**Context2:** A light shuttlecock is popped straight up by Maya in completely calm air.

**Target1:** It drifts far off to one side.

**Target2:** It lands back near her feet.

Review: 13w / 13w; 7w / 6w. Matched passive-voice twin of `FD09d`, holding targets fixed.

### FD09i (skill=`wind_currents_and_fluid_push` | sub=`wind_and_airflow_drift` | `curtain_fan_draft_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:4/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | medium=`gas` | matched=`FD09a` | parent=`FD09a`)

**Context1:** A light sheer curtain dangles inside a brisk fan breeze.

**Context2:** A light sheer curtain dangles inside calm quiet air.

**Target1:** The curtain billows sideways.

**Target2:** The curtain hangs straight down.

Review: 10w / 9w; 4w / 5w. Matched synonym-predicate twin of `FD09a`, holding targets fixed.

### FD10a (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `plywood_sheet_wide_vs_edge_wind` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Eli carries a wide plywood sheet flat face forward into a brisk wind.

**Context2:** Eli carries a wide plywood sheet thin edge forward into a brisk wind.

**Target1:** The wind shoves the sheet back hard.

**Target2:** The wind slips past with little push.

Review: 13w / 13w; 7w / 7w. Comma-free worksite orientation scene avoiding `"broad-side"`/`"edge-on"`.

### FD10b (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `tarp_spread_vs_rolled_camp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Nora holds a large camp tarp stretched wide across a gusty ridge.

**Context2:** Nora holds a large camp tarp rolled tight across a gusty ridge.

**Target1:** The gusts yank hard on her arms.

**Target2:** The gusts barely tug on her arms.

Review: 12w / 12w; 7w / 7w. Outdoor camp tarp stretched wide vs. rolled tight on a windy ridge.

### FD10c (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `plate_faucet_flat_vs_edge_sink` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Sam holds a dinner plate flat side up under a rushing faucet stream.

**Context2:** Sam holds a dinner plate thin edge up under a rushing faucet stream.

**Target1:** The stream pushes down hard on it.

**Target2:** The stream slices cleanly past its sides.

Review: 13w / 13w; 7w / 7w. Everyday kitchen faucet jet (`medium=liquid`) testing flow catch by orientation.

### FD10d (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `skater_coat_open_vs_zipped_breeze` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Rolling on skates in a tailwind, Ben spreads his wide coat open behind him.

**Context2:** Rolling on skates in a tailwind, Ben keeps his wide coat zipped tight around him.

**Target1:** The wind pushes Ben forward strongly.

**Target2:** The wind gives Ben little push.

Review: 14w / 15w; 6w / 6w. Everyday recreation scene turning a wide coat into a wind catcher.

### FD10e (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `boats_furled_vs_raised_sail_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Two boats drift in a steady breeze. The tan keeps its sail furled and the pink raises its sail.

**Context2:** Two boats drift in a steady breeze. The pink keeps its sail furled and the tan raises its sail.

**Target1:** The pink boat moves briskly ahead.

**Target2:** The tan boat moves briskly ahead.

Review: 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`tan` ↔ `pink`) querying the second-mentioned unfurled sailboat.

### FD10f (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `signs_gust_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two street signs stand in a gale. The navy faces flat into wind while the maroon turns sideways.

**Context2:** Two street signs stand in a gale. The maroon faces flat into wind while the navy turns sideways.

**Target1:** The navy sign bends harder under wind.

**Target2:** The maroon sign bends harder under wind.

Review: 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) contrasting flat-facing vs. sideways signs in a gale.

### FD10g (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `plywood_sheet_wide_vs_edge_wind` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_transit` | medium=`gas` | matched=`FD10a` | parent=`FD10a`)

**Context1:** Eli carries a wide plywood sheet flat face forward into a brisk wind.

**Context2:** Eli carries a wide plywood sheet thin edge forward into a brisk wind.

**Target1:** The breeze presses back strongly.

**Target2:** The breeze glides past effortlessly.

Review: 13w / 13w; 5w / 5w. Matched target-synonym twin of `FD10a`, holding contexts fixed.

### FD10h (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `tarp_spread_vs_rolled_camp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD10b` | parent=`FD10b`)

**Context1:** Nora holds a large camp tarp stretched wide across a gusty ridge.

**Context2:** Nora holds a large camp tarp rolled tight across a gusty ridge.

**Target1:** The gusts do not tug gently on her arms.

**Target2:** The gusts do not yank hard on her arms.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `FD10b` on negation-free contexts.

### FD10i (skill=`wind_currents_and_fluid_push` | sub=`surface_area_and_flow_catch` | `plate_faucet_flat_vs_edge_sink` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`household_everyday` | medium=`liquid` | matched=`FD10c` | parent=`FD10c`)

**Context1:** Sam held a dinner plate flat side up under a rushing faucet stream.

**Context2:** Sam held a dinner plate thin edge up under a rushing faucet stream.

**Target1:** The stream pushed down hard on it.

**Target2:** The stream sliced cleanly past its sides.

Review: 13w / 13w; 7w / 7w. Matched past-tense twin of `FD10c`.

### FD11a (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `swimmer_tidal_channel_direction` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`liquid`)

**Context1:** Maya swims with steady strokes downstream along a strong tidal channel.

**Context2:** Maya swims with steady strokes upstream against a strong tidal channel.

**Target1:** She passes shore markers rapidly.

**Target2:** She passes shore markers slowly.

Review: 11w / 11w; 5w / 5w. Comma-free tidal swimming scene holding verb (`swims`) fixed.

### FD11b (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `runner_tailwind_vs_headwind_track` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Leo jogs at steady effort with a brisk gale blowing from behind.

**Context2:** Leo jogs at steady effort into a brisk gale blowing from ahead.

**Target1:** He covers the track rapidly.

**Target2:** He covers the track sluggishly.

Review: 12w / 12w; 5w / 5w. Wind-assisted vs. wind-opposed jogging scene holding both verbs (`jogs`, `blowing`) fixed.

### FD11c (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `toy_boat_pool_jet_direction` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household_everyday` | medium=`liquid`)

**Context1:** A wound toy boat motors straight along a strong backyard hose stream.

**Context2:** A wound toy boat motors straight against a strong backyard hose stream.

**Target1:** The toy boat races forward fast.

**Target2:** The toy boat struggles slowly ahead.

Review: 12w / 12w; 6w / 6w. Household garden-hose water-jet current scene.

### FD11d (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `delivery_ferry_river_current` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`liquid`)

**Context1:** At steady engine power, a barge heads downstream with a swift river current.

**Context2:** At steady engine power, a barge heads upstream against a swift river current.

**Target1:** The barge reaches the next pier quickly.

**Target2:** The barge takes much longer to arrive.

Review: 13w / 13w; 7w / 7w. Transit barge moving with vs. against a river current.

### FD11e (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `kayaks_river_current_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Two kayaks paddle equally hard in a fast river. The striped goes downstream and the spotted goes upstream.

**Context2:** Two kayaks paddle equally hard in a fast river. The spotted goes downstream and the striped goes upstream.

**Target1:** The striped kayak covers ground faster.

**Target2:** The spotted kayak covers ground faster.

Review: 18w / 18w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) testing ground speed with vs. against a river current.

### FD11f (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `planes_wind_corridor_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Two planes cruise at equal airspeed. The white flies with a fierce tailwind and the black into a headwind.

**Context2:** Two planes cruise at equal airspeed. The black flies with a fierce tailwind and the white into a headwind.

**Target1:** The white plane reaches its city sooner.

**Target2:** The black plane reaches its city sooner.

Review: 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`white` ↔ `black`) testing tailwind vs. headwind ground speed.

### FD11g (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `kayaks_river_current_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD11e` | parent=`FD11e`)

**Context1:** Two kayaks paddle equally hard in a fast river. The striped goes downstream and the spotted goes upstream.

**Context2:** Two kayaks paddle equally hard in a fast river. The spotted goes downstream and the striped goes upstream.

**Target1:** The spotted kayak makes slower progress.

**Target2:** The striped kayak makes slower progress.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `FD11e`, querying the upstream kayak instead.

### FD11h (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `swimmer_tidal_channel_direction` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_recreation` | medium=`liquid` | matched=`FD11a` | parent=`FD11a`)

**Context1:** Maya paddles steadily with the flow along a swift tidal channel.

**Context2:** Maya paddles steadily into the flow against a swift tidal channel.

**Target1:** She passes shore markers rapidly.

**Target2:** She passes shore markers slowly.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `FD11a`, holding targets fixed.

### FD11i (skill=`wind_currents_and_fluid_push` | sub=`with_vs_against_fluid_flow` | `runner_tailwind_vs_headwind_track` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:8/7 | control=`target_form` | target_form=`negated` | setting=`sports_recreation` | medium=`gas` | matched=`FD11b` | parent=`FD11b`)

**Context1:** Leo jogs at steady effort with a brisk gale blowing from behind.

**Context2:** Leo jogs at steady effort into a brisk gale blowing from ahead.

**Target1:** He does not move sluggishly along the track.

**Target2:** He does not cover the track rapidly.

Review: 12w / 12w; 8w / 7w. Matched negated-target twin of `FD11b` on negation-free contexts.

### FD12a (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `snowflakes_slant_vs_straight_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Light snowflakes streak sharply sideways past a cabin window as they fall.

**Context2:** Light snowflakes drift straight downward past a cabin window as they fall.

**Target1:** A brisk wind is blowing.

**Target2:** The outdoor air is calm.

Review: 12w / 12w; 5w / 5w. Comma-free reverse diagnostic inferring wind vs. calm air from snowfall angle.

### FD12b (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `campfire_smoke_column_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Thin campfire smoke bends low and streams sideways across the camp.

**Context2:** Thin campfire smoke rises straight upward in a tall vertical plume.

**Target1:** A steady breeze blows across camp.

**Target2:** The air around camp sits still.

Review: 11w / 11w; 6w / 6w. Outdoor smoke-plume reverse diagnostic.

### FD12c (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `raft_dock_drift_current_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/15, T:6/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Untied beside a dock in calm air, an empty raft drifts swiftly downstream.

**Context2:** Untied beside a dock in calm air, an empty raft stays right beside the posts.

**Target1:** A strong water current is flowing.

**Target2:** The water around the dock sits still.

Review: 13w / 15w; 6w / 7w. Boating reverse diagnostic inferring water current (holding air calm).

### FD12d (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `curtain_vent_draft_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Hanging above a floor register, a light scarf flutters outward toward the room.

**Context2:** Hanging above a floor register, a light scarf hangs straight down without stirring.

**Target1:** Air is streaming from the register.

**Target2:** The register air is still.

Review: 13w / 13w; 6w / 5w. Household air-register reverse diagnostic.

### FD12e (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `gutters_leaf_flow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`household_everyday` | medium=`liquid`)

**Context1:** Floating leaves sit in two gutters. One stays still in the crimson gutter and races along the violet.

**Context2:** Floating leaves sit in two gutters. One stays still in the violet gutter and races along the crimson.

**Target1:** Water is flowing in the violet gutter.

**Target2:** Water is flowing in the crimson gutter.

Review: 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) using everyday `"gutter"`.

### FD12f (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `flags_harbor_wind_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two banners hang over warehouse bays. The white banner snaps straight out sideways while the black hangs flat down.

**Context2:** Two banners hang over warehouse bays. The black banner snaps straight out sideways while the white hangs flat down.

**Target1:** Strong air blows across the white bay.

**Target2:** Strong air blows across the black bay.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) inferring active airflow from banner motion.

### FD12g (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `pool_lanes_current_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`sports_recreation` | medium=`liquid`)

**Context1:** Equal rubber ducks float in two pool channels. The tan stays put while the pink drifts quickly down its lane.

**Context2:** Equal rubber ducks float in two pool channels. The pink stays put while the tan drifts quickly down its lane.

**Target1:** Water jets push through the pink channel.

**Target2:** Water jets push through the tan channel.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) inferring active pool-jet flow.

### FD12h (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `flags_harbor_wind_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_transit` | medium=`gas` | matched=`FD12f` | parent=`FD12f`)

**Context1:** Two banners hang over warehouse bays. The black hangs flat down while the white banner snaps straight out sideways.

**Context2:** Two banners hang over warehouse bays. The white hangs flat down while the black banner snaps straight out sideways.

**Target1:** Strong air blows across the white bay.

**Target2:** Strong air blows across the black bay.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `FD12f`, preserving every word while naming the windy bay second.

### FD12i (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `snowflakes_slant_vs_straight_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD12a` | parent=`FD12a`)

**Context1:** Light snowflakes streak sharply sideways past a cabin window as they fall.

**Context2:** Light snowflakes drift straight downward past a cabin window as they fall.

**Target1:** A strong gust sweeps across outside.

**Target2:** The outside air sits dead still.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `FD12a`, holding contexts fixed.

### FD12j (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `pool_lanes_current_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_recreation` | medium=`liquid` | matched=`FD12g` | parent=`FD12g`)

**Context1:** Equal rubber ducks float in two pool channels. The tan stays put while the pink drifts quickly down its lane.

**Context2:** Equal rubber ducks float in two pool channels. The pink stays put while the tan drifts quickly down its lane.

**Target1:** The water sits still in the tan channel.

**Target2:** The water sits still in the pink channel.

Review: 20w / 20w; 8w / 8w. Matched converse-polarity twin of `FD12g`, querying the still channel instead.

### FD12k (skill=`wind_currents_and_fluid_push` | sub=`reverse_fluid_flow_inference` | `campfire_smoke_column_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD12b` | parent=`FD12b`)

**Context1:** Thin campfire smoke bent low and streamed sideways across the camp.

**Context2:** Thin campfire smoke rose straight upward in a tall vertical plume.

**Target1:** A steady breeze blew across camp.

**Target2:** The air around camp sat still.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `FD12b`.

### FD13a (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `ping_pong_ball_air_jet_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:5/6 | tier=`lexical_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Maya releases a light ping-pong ball inside a strong upward air jet.

**Context2:** Maya releases a light ping-pong ball inside still calm room air.

**Target1:** The ball hovers in midair.

**Target2:** The ball drops to the floor.

Review: 12w / 11w; 5w / 6w. Comma-free upward-airflow lift baseline with zero switch-state hop.

### FD13b (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `frisbee_thrown_fast_vs_dropped_park` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:8/7 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Sam flings a flat flying disc swiftly forward across a calm field.

**Context2:** Sam releases a flat flying disc motionless in a calm field.

**Target1:** The disc stays airborne over a long stretch.

**Target2:** The disc hits the grass right away.

Review: 12w / 11w; 8w / 7w. Sports field contrast isolating forward speed needed for disc glide lift.

### FD13c (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `scarf_heater_updraft_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:11/10, T:7/7 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Nora releases a featherlight silk scarf above a strong warm updraft.

**Context2:** Nora releases a featherlight silk scarf inside dead-still hallway air.

**Target1:** The scarf lifts upward on the air.

**Target2:** The scarf settles downward to the floor.

Review: 11w / 10w; 7w / 7w. Thermal updraft lift scene using a light silk scarf.

### FD13d (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `waterskier_towed_fast_vs_stopped` | design=`speed_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:9/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** A speedboat pulls a waterskier swiftly forward across a smooth lake.

**Context2:** A speedboat stops dead beside a waterskier on a smooth lake.

**Target1:** The skier stays skimming on top of the water.

**Target2:** The skier sinks down into the water.

Review: 11w / 11w; 9w / 7w. Boating liquid-lift contrast isolating forward towing speed for waterski skimming.

### FD13e (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `kites_breeze_vs_calm_beach_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Two kites stand at beach spots. The brown kite meets brisk wind while the gray kite meets dead calm.

**Context2:** Two kites stand at beach spots. The gray kite meets brisk wind while the brown kite meets dead calm.

**Target1:** The brown kite climbs into the sky.

**Target2:** The gray kite climbs into the sky.

Review: 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) contrasting beach breeze against calm.

### FD13f (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `hang_gliders_updraft_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Two gliders soar over ridges. The purple rides a strong rising updraft while the teal flies through still air.

**Context2:** Two gliders soar over ridges. The teal rides a strong rising updraft while the purple flies through still air.

**Target1:** The purple glider gains height.

**Target2:** The teal glider gains height.

Review: 19w / 19w; 5w / 5w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) testing ridge updraft lift.

### FD13g (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `kites_breeze_vs_calm_beach_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`water_swimming_boating` | medium=`gas` | matched=`FD13e` | parent=`FD13e`)

**Context1:** Two kites stand at beach spots. The gray kite meets dead calm while the brown kite meets brisk wind.

**Context2:** Two kites stand at beach spots. The brown kite meets dead calm while the gray kite meets brisk wind.

**Target1:** The brown kite climbs into the sky.

**Target2:** The gray kite climbs into the sky.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `FD13e`, preserving every word while naming the rising kite second.

### FD13h (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `ping_pong_ball_air_jet_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/6 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | medium=`gas` | matched=`FD13a` | parent=`FD13a`)

**Context1:** A light ping-pong ball is released by Maya inside a strong upward air jet.

**Context2:** A light ping-pong ball is released by Maya inside still calm room air.

**Target1:** The ball hovers in midair.

**Target2:** The ball drops to the floor.

Review: 14w / 13w; 5w / 6w. Matched passive-voice twin of `FD13a`, holding targets fixed.

### FD13i (skill=`gliding_lift_and_active_flight` | sub=`airflow_lift_and_gliding` | `scarf_heater_updraft_vs_still` | design=`flow_presence__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | medium=`gas` | matched=`FD13c` | parent=`FD13c`)

**Context1:** Nora lets go of a featherlight silk scarf over a brisk warm rising draft.

**Context2:** Nora lets go of a featherlight silk scarf inside completely calm hallway air.

**Target1:** The scarf lifts upward on the air.

**Target2:** The scarf settles downward to the floor.

Review: 14w / 13w; 7w / 7w. Matched synonym-predicate twin of `FD13c`, holding targets fixed.

### FD14a (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `rescue_craft_blades_spin_vs_stop` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** A small rescue craft hovers above a roof with its top blades spinning fast.

**Context2:** A small rescue craft hovers above a roof as its top blades stop dead.

**Target1:** The craft stays aloft overhead.

**Target2:** The craft drops straight downward.

Review: 14w / 14w; 5w / 5w. Comma-free direct blade-motion contrast with zero switch-state hop.

### FD14b (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `hummingbird_flap_vs_stop_garden` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Pausing beside a flower, a small hummingbird beats its wings rapidly.

**Context2:** Pausing beside a flower, a small hummingbird stops beating its wings.

**Target1:** The bird stays hovering in place.

**Target2:** The bird begins dropping downward.

Review: 11w / 11w; 6w / 5w. Grounded physical wing-flapping thrust contrast on the same bird (not species trivia).

### FD14c (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `hovercraft_cushion_blow_vs_stop` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** A flat hovercraft blasts strong air downward beneath its rubber skirt.

**Context2:** A flat hovercraft stops blasting air downward beneath its rubber skirt.

**Target1:** The hovercraft lifts clear of the floor.

**Target2:** The hovercraft settles onto the floor.

Review: 11w / 11w; 7w / 6w. Direct air-cushion thrust scene without `"switched on/off"`.

### FD14d (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `model_rocket_engine_burn_vs_out` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:5/6 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Pointed straight skyward in midair, a model rocket fires strong downward exhaust.

**Context2:** Pointed straight skyward in midair, a model rocket runs out of thrust completely.

**Target1:** The rocket surges faster upward.

**Target2:** The rocket loses speed right away.

Review: 12w / 13w; 5w / 6w. Active downward rocket thrust vs. thrust cutoff.

### FD14e (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `rotor_toys_spin_vs_stop_park_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Two rotor toys hover in a park. The navy spins blades rapidly and the maroon stops spinning.

**Context2:** Two rotor toys hover in a park. The maroon spins blades rapidly and the navy stops spinning.

**Target1:** The maroon toy drops to the grass.

**Target2:** The navy toy drops to the grass.

Review: 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) querying the second-mentioned falling toy.

### FD14f (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `blower_balls_hall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household_everyday` | medium=`gas`)

**Context1:** Two light balls sit above upright pipes. Air rushes up under the dotted ball and stops under the plain.

**Context2:** Two light balls sit above upright pipes. Air rushes up under the plain ball and stops under the dotted.

**Target1:** The dotted ball rises into midair.

**Target2:** The plain ball rises into midair.

Review: 19w / 19w; 6w / 6w. Household exact word-bag swap (`dotted` ↔ `plain`) contrasting upward air blast against stopped air.

### FD14g (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `rescue_craft_blades_spin_vs_stop` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_transit` | medium=`gas` | matched=`FD14a` | parent=`FD14a`)

**Context1:** A small rescue craft hovers above a roof with its top blades spinning fast.

**Context2:** A small rescue craft hovers above a roof as its top blades stop dead.

**Target1:** The craft remains steady in midair.

**Target2:** The craft falls straight toward ground.

Review: 14w / 14w; 6w / 6w. Matched target-synonym twin of `FD14a`, holding contexts fixed.

### FD14h (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `hummingbird_flap_vs_stop_garden` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/8 | control=`target_form` | target_form=`negated` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD14b` | parent=`FD14b`)

**Context1:** Pausing beside a flower, a small hummingbird beats its wings rapidly.

**Context2:** Pausing beside a flower, a small hummingbird stops beating its wings.

**Target1:** The bird does not begin falling downward.

**Target2:** The bird does not stay hovering in place.

Review: 11w / 11w; 7w / 8w. Matched negated-target twin of `FD14b` on negation-free contexts.

### FD14i (skill=`gliding_lift_and_active_flight` | sub=`active_thrust_and_hovering` | `hovercraft_cushion_blow_vs_stop` | design=`thrust_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/6 | control=`tense` | tense=`past` | setting=`workshop_transit` | medium=`gas` | matched=`FD14c` | parent=`FD14c`)

**Context1:** A flat hovercraft blasted strong air downward beneath its rubber skirt.

**Context2:** A flat hovercraft stopped blasting air downward beneath its rubber skirt.

**Target1:** The hovercraft lifted clear of the floor.

**Target2:** The hovercraft settled onto the floor.

Review: 11w / 11w; 7w / 6w. Matched past-tense twin of `FD14c`.

### FD15a (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `foam_glider_wings_open_vs_folded` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Leo launches a foam glider forward with its wide wings locked open.

**Context2:** Leo launches a foam glider forward with its wide wings folded shut.

**Target1:** The glider sails far across the field.

**Target2:** The glider dives straight to the ground.

Review: 12w / 12w; 7w / 7w. Comma-free baseline holding launch verb (`launches`) fixed.

### FD15b (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `paper_plane_open_vs_bent_hall` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:8/7 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Eli throws a paper airplane across a hallway with flat outstretched wings.

**Context2:** Eli throws a paper airplane across a hallway with wings crushed tight together.

**Target1:** The plane carries almost the full hall length.

**Target2:** The plane pitches nose-first onto the floor.

Review: 12w / 13w; 8w / 7w. Familiar everyday paper-plane anchor (only paper-plane scene in the family).

### FD15c (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `hydrofoil_wings_extended_vs_retracted` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Racing across a bay, a fast boat spreads wide underwater foil wings.

**Context2:** Racing across a bay, a fast boat tucks its foil wings flat shut.

**Target1:** The boat lifts up above the waves.

**Target2:** The boat stays down inside the water.

Review: 12w / 13w; 7w / 7w. Hydrofoil liquid-lift contrast with extended vs. tucked underwater foil wings.

### FD15d (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `seagull_gliding_vs_diving_pier` | design=`posture_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Moving swiftly above the waves, a gull stretches both long wings flat out.

**Context2:** Moving swiftly above the waves, a gull folds both long wings tight back.

**Target1:** The gull coasts gently across the bay.

**Target2:** The gull plunges steeply toward the sea.

Review: 13w / 13w; 7w / 7w. Physical wing posture on the same gull above the bay.

### FD15e (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `hawks_spread_vs_tucked_valley_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Two hawks fly high above a valley. The striped spreads both wings wide and the spotted tucks both tight.

**Context2:** Two hawks fly high above a valley. The spotted spreads both wings wide and the striped tucks both tight.

**Target1:** The spotted hawk dives steeply down.

**Target2:** The striped hawk dives steeply down.

Review: 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) testing physical wing posture.

### FD15f (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `model_planes_wings_tunnel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two model craft launch down a hall. The crimson keeps wide wings open and the violet folds wings shut.

**Context2:** Two model craft launch down a hall. The violet keeps wide wings open and the crimson folds wings shut.

**Target1:** The crimson craft glides much farther.

**Target2:** The violet craft glides much farther.

Review: 19w / 19w; 6w / 6w. Workshop two-sentence exact word-bag swap (`crimson` ↔ `violet`).

### FD15g (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `hawks_spread_vs_tucked_valley_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD15e` | parent=`FD15e`)

**Context1:** Two hawks fly high above a valley. The striped spreads both wings wide and the spotted tucks both tight.

**Context2:** Two hawks fly high above a valley. The spotted spreads both wings wide and the striped tucks both tight.

**Target1:** The striped hawk coasts smoothly aloft.

**Target2:** The spotted hawk coasts smoothly aloft.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `FD15e`, querying the spread-wing gliding hawk instead.

### FD15h (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `foam_glider_wings_open_vs_folded` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_recreation` | medium=`gas` | matched=`FD15a` | parent=`FD15a`)

**Context1:** Leo tosses a foam glider forward with its broad wings stretched out.

**Context2:** Leo tosses a foam glider forward with its broad wings tucked close.

**Target1:** The glider sails far across the field.

**Target2:** The glider dives straight to the ground.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `FD15a`, holding targets fixed.

### FD15i (skill=`gliding_lift_and_active_flight` | sub=`wings_spread_gliding_vs_tucked_drop` | `seagull_gliding_vs_diving_pier` | design=`posture_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`water_swimming_boating` | medium=`gas` | matched=`FD15d` | parent=`FD15d`)

**Context1:** Moving swiftly above the waves, a gull stretches both long wings flat out.

**Context2:** Moving swiftly above the waves, a gull folds both long wings tight back.

**Target1:** The gull does not plunge steeply downward.

**Target2:** The gull does not coast gently ahead.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `FD15d` on negation-free contexts.

### FD16a (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `nozzle_ball_hover_drop_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`household_everyday` | medium=`gas`)

**Context1:** Released above an upright blower nozzle, a light ball hovers steadily in midair.

**Context2:** Released above an upright blower nozzle, a light ball drops straight onto the nozzle.

**Target1:** Strong air blows upward from the nozzle.

**Target2:** The air above the nozzle sits still.

Review: 13w / 14w; 7w / 7w. Reverse diagnostic inferring upward airflow vs. still air without negation in targets.

### FD16b (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `kite_meadow_wind_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/16, T:5/5 | tier=`simple_baseline` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Maya lets out kite string in a wide meadow. The kite climbs high overhead.

**Context2:** Maya lets out kite string in a wide meadow. The kite drops flat on the grass.

**Target1:** A brisk breeze is blowing.

**Target2:** The meadow air is calm.

Review: 14w / 16w; 5w / 5w. Reverse diagnostic inferring wind vs. calm air from kite lift.

### FD16c (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `rotor_craft_hover_vs_drop_reverse` | design=`outcome_swap__thrust_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:11/13, T:9/10 | tier=`simple_baseline` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Above a landing pad, a small helicopter holds steady in midair.

**Context2:** Above a landing pad, a small helicopter starts to drop from a hover.

**Target1:** Its blades produce enough lift to balance its weight.

**Target2:** Its blades produce too little lift to balance its weight.

Review: 11w / 13w; 9w / 10w. Infer lift from steady hovering versus the onset of a drop. The blades can spin in both cases.

### FD16d (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `waterskier_skim_vs_sink_reverse` | design=`outcome_swap__speed_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/7 | tier=`simple_baseline` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Behind a lake boat, a waterskier skims smoothly on top of the water.

**Context2:** Behind a lake boat, a waterskier sinks chest-deep down into the water.

**Target1:** The boat is pulling swiftly forward.

**Target2:** The boat has slowed to a stop.

Review: 13w / 12w; 6w / 7w. Water-lift reverse diagnostic inferring forward towing speed from skimming vs. sinking.

### FD16e (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `gliders_sail_vs_dive_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Two gliders launch equally fast off a hill. The purple sails far ahead and the teal plunges steeply down.

**Context2:** Two gliders launch equally fast off a hill. The teal sails far ahead and the purple plunges steeply down.

**Target1:** The purple glider has spread wings.

**Target2:** The teal glider has spread wings.

Review: 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) reverse diagnostic inferring spread wings.

### FD16f (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `scarves_vents_updraft_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household_everyday` | medium=`gas`)

**Context1:** Two silk scarves are released over floor vents. The tan floats upward while the pink settles on the grate.

**Context2:** Two silk scarves are released over floor vents. The pink floats upward while the tan settles on the grate.

**Target1:** Warm air rises from the tan vent.

**Target2:** Warm air rises from the pink vent.

Review: 19w / 19w; 7w / 7w. Household reverse diagnostic exact word-bag swap (`tan` ↔ `pink`).

### FD16g (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `hovercraft_pad_thrust_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Two small hovercraft sit on a flat track. The green glides above the surface while the yellow scrapes the floor.

**Context2:** Two small hovercraft sit on a flat track. The yellow glides above the surface while the green scrapes the floor.

**Target1:** Air blasts downward under the green craft.

**Target2:** Air blasts downward under the yellow craft.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`green` ↔ `yellow`) reverse diagnostic inferring active downward air thrust.

### FD16h (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `scarves_vents_updraft_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`household_everyday` | medium=`gas` | matched=`FD16f` | parent=`FD16f`)

**Context1:** Two silk scarves are released over floor vents. The pink settles on the grate while the tan floats upward.

**Context2:** Two silk scarves are released over floor vents. The tan settles on the grate while the pink floats upward.

**Target1:** Warm air rises from the tan vent.

**Target2:** Warm air rises from the pink vent.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `FD16f`, preserving every word while naming the rising-air vent second.

### FD16i (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `kite_meadow_wind_reverse` | design=`outcome_swap__flow_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/16, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD16b` | parent=`FD16b`)

**Context1:** Maya lets out kite string in a wide meadow. The kite climbs high overhead.

**Context2:** Maya lets out kite string in a wide meadow. The kite drops flat on the grass.

**Target1:** Steady wind sweeps across the field.

**Target2:** The air over the field sits still.

Review: 14w / 16w; 6w / 7w. Matched target-synonym twin of `FD16b`, holding contexts fixed.

### FD16j (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `gliders_sail_vs_dive_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD16e` | parent=`FD16e`)

**Context1:** Two gliders launch equally fast off a hill. The purple sails far ahead and the teal plunges steeply down.

**Context2:** Two gliders launch equally fast off a hill. The teal sails far ahead and the purple plunges steeply down.

**Target1:** The teal glider has folded wings.

**Target2:** The purple glider has folded wings.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `FD16e`, querying the diving glider instead.

### FD16k (skill=`gliding_lift_and_active_flight` | sub=`reverse_lift_or_flight_inference` | `waterskier_skim_vs_sink_reverse` | design=`outcome_swap__speed_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/7 | control=`tense` | tense=`past` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD16d` | parent=`FD16d`)

**Context1:** Behind a lake boat, a waterskier skimmed smoothly on top of the water.

**Context2:** Behind a lake boat, a waterskier sank chest-deep down into the water.

**Target1:** The boat was pulling swiftly forward.

**Target2:** The boat had slowed to a stop.

Review: 13w / 12w; 6w / 7w. Matched past-tense twin of `FD16d`.

### FD17a (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `blocks_area_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | cue_alignment=`aligned` | setting=`outdoors_wind_sky` | medium=`gas` | grid=`FD17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FD17b`)

**Context1:** Two blocks drop together. The heavy tan block is bare while the light pink block is under an open canopy.

**Context2:** Two blocks drop together. The heavy pink block is bare while the light tan block is under an open canopy.

**Target1:** The tan block lands first.

**Target2:** The pink block lands first.

Review: 20w / 20w; 5w / 5w. Two-sentence aligned-cue baseline paired with `FD17b` on identical targets (candidate for the 2×2 `cue_alignment × mention_order` grid).

### FD17b (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `blocks_area_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas` | grid=`FD17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FD17a`)

**Context1:** Two blocks drop together. The light tan block is bare while the heavy pink block is under an open canopy.

**Context2:** Two blocks drop together. The light pink block is bare while the heavy tan block is under an open canopy.

**Target1:** The tan block lands first.

**Target2:** The pink block lands first.

Review: 20w / 20w; 5w / 5w. Conflicting-cue twin of `FD17a` on identical targets; defeats a `heavy → always lands first` heuristic in air.

### FD17c (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `pebble_vs_heavy_blanket_balcony` | design=`area_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas`)

**Context1:** Sam lets go of a light compact pebble off a high balcony.

**Context2:** Sam lets go of a heavy spread bedsheet off a high balcony.

**Target1:** It drops straight down fast.

**Target2:** It drifts downward slowly.

Review: 12w / 12w; 5w / 4w. Single-object conflicting baseline opposing total weight against spread surface area with neutral `"It"` in targets.

### FD17d (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `coin_vs_open_umbrella_porch` | design=`area_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/13, T:7/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Ana releases a light bare bolt cleanly from a high catwalk.

**Context2:** Ana releases a heavy crate with an open canopy from a high catwalk.

**Target1:** Its fall finishes in a split second.

**Target2:** Its descent stays slow and gentle.

Review: 11w / 13w; 7w / 6w. Workshop conflicting baseline opposing total mass against open canopy drag.

### FD17e (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `keys_vs_heavy_bag_canopy_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Two weights drop from bleachers. The light navy falls bare while the heavy maroon hangs under an open chute.

**Context2:** Two weights drop from bleachers. The light maroon falls bare while the heavy navy hangs under an open chute.

**Target1:** The maroon weight drifts down slower.

**Target2:** The navy weight drifts down slower.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`) querying the heavier slower-drifting chute load.

### FD17f (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `pebble_vs_wide_tarp_dock_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Dropped together from a bridge, the slightly heavier brown sheet stays spread horizontally while the gray sheet stays tightly crumpled.

**Context2:** Dropped together from a bridge, the slightly heavier gray sheet stays spread horizontally while the brown sheet stays tightly crumpled.

**Target1:** The gray sheet hits the water first.

**Target2:** The brown sheet hits the water first.

Review: 20w / 20w; 7w / 7w. Both sheets drop together. The broad face stays exposed to the air despite a small weight difference.

### FD17g (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `blocks_area_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoors_wind_sky` | medium=`gas` | grid=`FD17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FD17a, FD17h` | parent=`FD17a`)

**Context1:** Two blocks drop together. The light pink block is under an open canopy while the heavy tan block is bare.

**Context2:** Two blocks drop together. The light tan block is under an open canopy while the heavy pink block is bare.

**Target1:** The tan block lands first.

**Target2:** The pink block lands first.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `FD17a` (aligned, faster bare block second); completes 2×2 grid with `FD17a`, `FD17b`, `FD17h`.

### FD17h (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `blocks_area_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas` | grid=`FD17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FD17b, FD17g` | parent=`FD17b`)

**Context1:** Two blocks drop together. The heavy pink block is under an open canopy while the light tan block is bare.

**Context2:** Two blocks drop together. The heavy tan block is under an open canopy while the light pink block is bare.

**Target1:** The tan block lands first.

**Target2:** The pink block lands first.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `FD17b` (conflicting, faster bare block second); completes 2×2 grid with `FD17a`, `FD17b`, `FD17g`.

### FD17i (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `pebble_vs_heavy_blanket_balcony` | design=`area_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas` | matched=`FD17c` | parent=`FD17c`)

**Context1:** A light compact pebble is released by Sam off a high balcony.

**Context2:** A heavy spread bedsheet is released by Sam off a high balcony.

**Target1:** It drops straight down fast.

**Target2:** It drifts downward slowly.

Review: 12w / 12w; 5w / 4w. Matched passive-voice twin of `FD17c`, holding targets fixed.

### FD17j (skill=`fluid_drag_and_lift_dissociation` | sub=`area_vs_weight_in_air` | `coin_vs_open_umbrella_porch` | design=`area_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/13, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas` | matched=`FD17d` | parent=`FD17d`)

**Context1:** Ana drops a small bare bolt cleanly from a high catwalk.

**Context2:** Ana drops a weighty crate with an open chute from a high catwalk.

**Target1:** Its fall finishes in a split second.

**Target2:** Its descent stays slow and gentle.

Review: 11w / 13w; 7w / 6w. Matched synonym-predicate twin of `FD17d`, holding targets fixed.

### FD18a (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `foil_square_flat_vs_crushed_balcony` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas`)

**Context1:** Maya drops a square of thin foil unfolded flat off a balcony.

**Context2:** Maya drops a square of thin foil crushed into a ball off a balcony.

**Target1:** The foil flutters down slowly.

**Target2:** The foil plunges straight down.

Review: 12w / 14w; 5w / 5w. Standalone comma-free baseline holding mass, material, and verb (`drops`) fixed.

### FD18b (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `matching_scarves_flat_vs_knotted_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Two matching scarves drop off a balcony. The crimson is spread wide and the violet knotted tight.

**Context2:** Two matching scarves drop off a balcony. The violet is spread wide and the crimson knotted tight.

**Target1:** The violet scarf hits the ground first.

**Target2:** The crimson scarf hits the ground first.

Review: 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the faster knotted scarf at equal weight.

### FD18c (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `equal_weight_sheets_workshop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two equal-weight plastic sheets drop together. The striped stays flat wide open and the spotted is wadded into a lump.

**Context2:** Two equal-weight plastic sheets drop together. The spotted stays flat wide open and the striped is wadded into a lump.

**Target1:** The striped sheet lands later.

**Target2:** The spotted sheet lands later.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slower spread sheet at equal weight.

### FD18d (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `matching_towels_dock_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Nora drops matching beach towels off a pier with the purple unfolded flat and the teal rolled tight.

**Context2:** Nora drops matching beach towels off a pier with the teal unfolded flat and the purple rolled tight.

**Target1:** The teal towel beats the other down.

**Target2:** The purple towel beats the other down.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing equal-weight shape drag off a pier.

### FD18e (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `clay_disk_vs_sphere_pool_drop` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`liquid`)

**Context1:** Leo drops a fist of modeling clay flattened into a wide plate into deep water.

**Context2:** Leo drops a fist of modeling clay rolled into a compact ball into deep water.

**Target1:** The clay drifts down slowly.

**Target2:** The clay sinks down fast.

Review: 15w / 15w; 5w / 5w. Same-mass shape drag in water (`medium=liquid`) with zero commas.

### FD18f (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `equal_weight_jackets_bleacher_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Eli drops matching windbreakers from a railing, keeping the dotted wide open and the plain bundled tight.

**Context2:** Eli drops matching windbreakers from a railing, keeping the plain wide open and the dotted bundled tight.

**Target1:** Air slows the dotted windbreaker more.

**Target2:** Air slows the plain windbreaker more.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`dotted` ↔ `plain`) on matching windbreakers.

### FD18g (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `foil_square_flat_vs_crushed_balcony` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas` | matched=`FD18a` | parent=`FD18a`)

**Context1:** Maya drops a square of thin foil unfolded flat off a balcony.

**Context2:** Maya drops a square of thin foil crushed into a ball off a balcony.

**Target1:** The foil drifts downward gently.

**Target2:** The foil drops swiftly downward.

Review: 12w / 14w; 5w / 5w. Matched target-synonym twin of `FD18a`, holding contexts fixed.

### FD18h (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `clay_disk_vs_sphere_pool_drop` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`liquid` | matched=`FD18e` | parent=`FD18e`)

**Context1:** Leo drops a fist of modeling clay flattened into a wide plate into deep water.

**Context2:** Leo drops a fist of modeling clay rolled into a compact ball into deep water.

**Target1:** The clay does not sink down fast.

**Target2:** The clay does not drift down slowly.

Review: 15w / 15w; 7w / 7w. Matched negated-target twin of `FD18e` on negation-free contexts.

### FD18i (skill=`fluid_drag_and_lift_dissociation` | sub=`same_mass_shape_in_air` | `matching_scarves_flat_vs_knotted_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD18b` | parent=`FD18b`)

**Context1:** Two matching scarves drop off a balcony. The crimson is spread wide and the violet knotted tight.

**Context2:** Two matching scarves drop off a balcony. The violet is spread wide and the crimson knotted tight.

**Target1:** The crimson scarf settles down much later.

**Target2:** The violet scarf settles down much later.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `FD18b`, querying the slower spread scarf instead.

### FD19a (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `silk_scarf_vs_helium_balloon_room` | design=`mechanism_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/13, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas`)

**Context1:** Eli lets go of a wide open silk scarf at waist height in calm air.

**Context2:** Eli lets go of a helium-filled balloon at waist height in calm air.

**Target1:** It drifts slowly downward to the floor.

**Target2:** It floats steadily upward to the ceiling.

Review: 15w / 13w; 7w / 7w. Comma-free baseline holding verb (`lets go of`) fixed to separate slow downward drag from upward buoyancy.

### FD19b (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `canopy_vs_gas_toy_hall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two toys are released in still hall air. The purple has an open canopy and the teal holds lighter-than-air gas.

**Context2:** Two toys are released in still hall air. The teal has an open canopy and the purple holds lighter-than-air gas.

**Target1:** The purple toy still falls downward.

**Target2:** The teal toy still falls downward.

Review: 20w / 20w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) directly separating Family 3 drag from Family 2 buoyancy.

### FD19c (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `feather_vs_hot_lantern_calm_air` | design=`mechanism_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Maya releases a soft wide bird feather in dead-calm cool night air.

**Context2:** Maya releases a glowing hot-air silk lantern in dead-calm cool night air.

**Target1:** Air drag merely slows its downward fall.

**Target2:** Warm lift carries it clear overhead.

Review: 12w / 12w; 7w / 6w. Outdoor contrast separating a slow-falling feather from a buoyant hot-air lantern.

### FD19d (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `napkin_vs_gas_bag_gym_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_recreation` | medium=`gas`)

**Context1:** Two light objects are released inside a calm gym. The red is flat tissue and the blue holds helium.

**Context2:** Two light objects are released inside a calm gym. The blue is flat tissue and the red holds helium.

**Target1:** The red object settles onto the floor.

**Target2:** The blue object settles onto the floor.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) contrasting flat tissue drag against helium buoyancy.

### FD19e (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `open_chute_vs_buoyant_bag_pier_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`gas`)

**Context1:** Sam releases a green parcel under an open chute and a yellow hydrogen-filled parcel less dense overall than air.

**Context2:** Sam releases a yellow parcel under an open chute and a green hydrogen-filled parcel less dense overall than air.

**Target1:** Only the yellow parcel climbs to the rafters.

**Target2:** Only the green parcel climbs to the rafters.

Review: 19w / 19w; 8w / 8w. The density comparison applies to the entire filled parcel. The chute slows the other parcel’s fall.

### FD19f (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `coffee_filter_vs_lighter_gas_room` | design=`mechanism_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:8/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas`)

**Context1:** Nora opens her hand on a wide coffee filter in still kitchen air.

**Context2:** Nora opens her hand on a balloon of lighter-than-air gas in still kitchen air.

**Target1:** It ends up resting down on the tiles.

**Target2:** It rises until it bumps the ceiling.

Review: 13w / 14w; 8w / 7w. Kitchen contrast separating high-drag filter fall from lighter-than-air rise.

### FD19g (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `silk_scarf_vs_helium_balloon_room` | design=`mechanism_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/11, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas` | matched=`FD19a` | parent=`FD19a`)

**Context1:** Eli drops a broad unfolded silk scarf from waist height in still air.

**Context2:** Eli drops a helium-filled balloon from waist height in still air.

**Target1:** It drifts slowly downward to the floor.

**Target2:** It floats steadily upward to the ceiling.

Review: 13w / 11w; 7w / 7w. Matched synonym-predicate twin of `FD19a`, holding targets fixed.

### FD19h (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `coffee_filter_vs_lighter_gas_room` | design=`mechanism_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas` | matched=`FD19f` | parent=`FD19f`)

**Context1:** Nora opens her hand on a wide coffee filter in still kitchen air.

**Context2:** Nora opens her hand on a balloon of lighter-than-air gas in still kitchen air.

**Target1:** It does not climb toward the ceiling.

**Target2:** It does not settle onto the tiles.

Review: 13w / 14w; 7w / 7w. Matched negated-target twin of `FD19f` on negation-free contexts.

### FD19i (skill=`fluid_drag_and_lift_dissociation` | sub=`drag_vs_buoyancy_in_air` | `napkin_vs_gas_bag_gym_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`sports_recreation` | medium=`gas` | matched=`FD19d` | parent=`FD19d`)

**Context1:** Two light objects were released inside a calm gym. The red was flat tissue and the blue held helium.

**Context2:** Two light objects were released inside a calm gym. The blue was flat tissue and the red held helium.

**Target1:** The red object settled onto the floor.

**Target2:** The blue object settled onto the floor.

Review: 19w / 19w; 7w / 7w. Matched past-tense twin of `FD19d`.

### FD20a (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `boards_orientation_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`aligned` | setting=`water_swimming_boating` | medium=`liquid` | grid=`FD20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FD20b`)

**Context1:** Both move equally fast underwater. The larger brown board travels broadside. Exposing less area, the smaller gray board travels edgewise.

**Context2:** Both move equally fast underwater. The larger gray board travels broadside. Exposing less area, the smaller brown board travels edgewise.

**Target1:** The brown board meets stronger water drag.

**Target2:** The gray board meets stronger water drag.

Review: 20w / 20w; 7w / 7w. The edgewise board presents less area to the water, regardless of overall size.

### FD20b (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `boards_orientation_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`liquid` | grid=`FD20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FD20a`)

**Context1:** Both move equally fast underwater. The smaller brown board travels broadside. Exposing less area, the larger gray board travels edgewise.

**Context2:** Both move equally fast underwater. The smaller gray board travels broadside. Exposing less area, the larger brown board travels edgewise.

**Target1:** The brown board meets stronger water drag.

**Target2:** The gray board meets stronger water drag.

Review: 20w / 20w; 7w / 7w. The edgewise board presents less area to the water, regardless of overall size.

### FD20c (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `tray_small_flat_vs_large_edge_fan` | design=`orientation_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas`)

**Context1:** Ben holds a small baking tray wide face forward in front of a strong fan.

**Context2:** Ben holds a large baking tray thin edge forward in front of a strong fan.

**Target1:** The air pushes hard on the tray.

**Target2:** The air slips easily past the tray.

Review: 15w / 15w; 7w / 7w. Household conflicting orientation-vs-size baseline with zero commas.

### FD20d (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `sheets_wind_orientation_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas`)

**Context1:** Two plywood panels face a steady gale. The small tan turns flat face into wind and the large pink sideways.

**Context2:** Two plywood panels face a steady gale. The small pink turns flat face into wind and the large tan sideways.

**Target1:** The tan panel catches heavier wind push.

**Target2:** The pink panel catches heavier wind push.

Review: 20w / 20w; 7w / 7w. Worksite conflicting exact word-bag swap (`tan` ↔ `pink`).

### FD20e (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `paddles_small_flat_vs_large_edge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_recreation` | medium=`liquid`)

**Context1:** Two paddles cut through pool water equally fast. The large navy moves narrow edge first and the small maroon flat.

**Context2:** Two paddles cut through pool water equally fast. The large maroon moves narrow edge first and the small navy flat.

**Target1:** The maroon paddle drags much harder.

**Target2:** The navy paddle drags much harder.

Review: 20w / 20w; 6w / 6w. Pool conflicting exact word-bag swap (`navy` ↔ `maroon`) querying the smaller flat-facing paddle.

### FD20f (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `cardboard_wind_orientation_size_nature` | design=`orientation_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`outdoors_wind_sky` | medium=`gas`)

**Context1:** Sam carries a small stiff sign turned square against a brisk valley gust.

**Context2:** Sam carries a huge stiff sign turned sideways against a brisk valley gust.

**Target1:** The gust pushes back hard.

**Target2:** The gust slips past with ease.

Review: 13w / 13w; 5w / 6w. Outdoor conflicting dissociation opposing sign size against square-facing vs. sideways orientation.

### FD20g (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `tray_small_flat_vs_large_edge_fan` | design=`orientation_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household_everyday` | medium=`gas` | matched=`FD20c` | parent=`FD20c`)

**Context1:** Ben holds a small baking tray wide face forward in front of a strong fan.

**Context2:** Ben holds a large baking tray thin edge forward in front of a strong fan.

**Target1:** The breeze shoves firmly against the tray.

**Target2:** The breeze flows smoothly around the tray.

Review: 15w / 15w; 7w / 7w. Matched target-synonym twin of `FD20c`, holding contexts fixed.

### FD20h (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `sheets_wind_orientation_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_transit` | medium=`gas` | matched=`FD20d` | parent=`FD20d`)

**Context1:** Two plywood panels face a steady gale. The small tan turns flat face into wind and the large pink sideways.

**Context2:** Two plywood panels face a steady gale. The small pink turns flat face into wind and the large tan sideways.

**Target1:** The pink panel feels much lighter wind push.

**Target2:** The tan panel feels much lighter wind push.

Review: 20w / 20w; 8w / 8w. Matched converse-polarity twin of `FD20d`, querying the sideways-turned panel instead.

### FD20i (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `cardboard_wind_orientation_size_nature` | design=`orientation_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`outdoors_wind_sky` | medium=`gas` | matched=`FD20f` | parent=`FD20f`)

**Context1:** Sam carried a small stiff sign turned square against a brisk valley gust.

**Context2:** Sam carried a huge stiff sign turned sideways against a brisk valley gust.

**Target1:** The gust pushed back hard.

**Target2:** The gust slipped past with ease.

Review: 13w / 13w; 5w / 6w. Matched past-tense twin of `FD20f`.

### FD20j (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `boards_orientation_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`water_swimming_boating` | medium=`liquid` | supplement=`dissociation` | grid=`FD20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FD20a` | parent=`FD20a`)

**Context1:** Both move equally fast underwater. Exposing less area, the smaller gray board travels edgewise. The larger brown board travels broadside.

**Context2:** Both move equally fast underwater. Exposing less area, the smaller brown board travels edgewise. The larger gray board travels broadside.

**Target1:** The brown board meets stronger water drag.

**Target2:** The gray board meets stronger water drag.

Review: 20w / 20w; 7w / 7w. Matched to `FD20a`. Reverse the order of the two objects.

### FD20k (skill=`fluid_drag_and_lift_dissociation` | sub=`orientation_vs_size_drag` | `boards_orientation_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`water_swimming_boating` | medium=`liquid` | supplement=`dissociation` | grid=`FD20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FD20b` | parent=`FD20b`)

**Context1:** Both move equally fast underwater. Exposing less area, the larger gray board travels edgewise. The smaller brown board travels broadside.

**Context2:** Both move equally fast underwater. Exposing less area, the larger brown board travels edgewise. The smaller gray board travels broadside.

**Target1:** The brown board meets stronger water drag.

**Target2:** The gray board meets stronger water drag.

Review: 20w / 20w; 7w / 7w. Matched to `FD20b`. Reverse the order of the two objects.

## Family: `elasticity_and_restoring_motion` (124 scenes, 195 pairs)

### ER01a (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya pulls a strip of elastic silicone outward and releases it.

**Context2:** Maya pulls a strip of soft dough outward and releases it.

**Target1:** The strip snaps back to its original length.

**Target2:** The strip stays stretched out and long.

Review: 11w / 11w; 8w / 7w. Household baseline isolating elastic silicone length recovery vs. soft dough staying drawn out.

### ER01b (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** A gymnast tugs an elastic rubber loop outward and lets go.

**Context2:** A gymnast tugs a soft clay loop outward and lets go.

**Target1:** The loop shrinks back to size.

**Target2:** The loop stays drawn out wide.

Review: 11w / 11w; 6w / 6w. Sports baseline contrasting elastic rubber loop contraction vs. soft clay staying extended.

### ER01c (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `rubber_vs_taffy_ring_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli stretches an elastic rubber ring wide between his thumbs and lets go.

**Context2:** Eli stretches a warm taffy ring wide between his thumbs and lets go.

**Target1:** The ring pulls back small again.

**Target2:** The ring remains wide and loose.

Review: 13w / 13w; 6w / 6w. Recreation baseline contrasting elastic ring recovery vs. warm taffy staying extended.

### ER01d (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `latex_vs_putty_ring_passive` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:7/6 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A springy latex ring is tugged wide apart and released.

**Context2:** A soft putty ring is tugged wide apart and released.

**Target1:** The ring contracts to a tight circle.

**Target2:** The ring stays pulled out far.

Review: 10w / 10w; 7w / 6w. Passive object-first craft baseline contrasting latex contraction vs. soft putty deformation.

### ER01e (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Leo tugs two strips then releases both. The brown strip is elastic latex while the gray strip is soft clay.

**Context2:** Leo tugs two strips then releases both. The gray strip is elastic latex while the brown strip is soft clay.

**Target1:** The brown strip returns to its original size.

**Target2:** The gray strip returns to its original size.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (brown ↔ gray) with explicit nouns querying the elastic strip.

### ER01f (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `rings_silicone_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Ana stretches two rings wide then releases. The purple ring is elastic silicone while the teal ring is bread dough.

**Context2:** Ana stretches two rings wide then releases. The teal ring is elastic silicone while the purple ring is bread dough.

**Target1:** The teal ring stays drawn out wide.

**Target2:** The purple ring stays drawn out wide.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned plastic dough ring.

### ER01g (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_craft` | matched=`ER01e` | parent=`ER01e`)

**Context1:** Leo tugs two strips then releases both. The gray strip is soft clay while the brown strip is elastic latex.

**Context2:** Leo tugs two strips then releases both. The brown strip is soft clay while the gray strip is elastic latex.

**Target1:** The brown strip returns to its original size.

**Target2:** The gray strip returns to its original size.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `ER01e`, preserving every word while naming the elastic strip second.

### ER01h (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:8/7 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`ER01a` | parent=`ER01a`)

**Context1:** A strip of elastic silicone is pulled outward and released by Maya.

**Context2:** A strip of soft dough is pulled outward and released by Maya.

**Target1:** The strip snaps back to its original length.

**Target2:** The strip stays stretched out and long.

Review: 12w / 12w; 8w / 7w. Matched passive-voice twin of `ER01a`, holding targets fixed.

### ER01i (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER01b` | parent=`ER01b`)

**Context1:** A gymnast stretches a springy rubber loop outward and releases it.

**Context2:** A gymnast stretches a pliable clay loop outward and releases it.

**Target1:** The loop shrinks back to size.

**Target2:** The loop stays drawn out wide.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `ER01b`, holding targets fixed.

### ER02a (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Nora flexes a springy bamboo rod into an arc and releases it.

**Context2:** Nora flexes a soft wax rod into an arc and releases it.

**Target1:** The rod flips back straight.

**Target2:** The rod holds that curve.

Review: 12w / 12w; 5w / 5w. Outdoor baseline isolating flexural recovery of springy bamboo vs. soft wax.

### ER02b (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya folds a flexible silicone pastry mat half over and releases it.

**Context2:** Maya folds a thin aluminum foil sheet half over and releases it.

**Target1:** It unfolds flat right away.

**Target2:** It keeps a sharp crease.

Review: 12w / 12w; 5w / 5w. Everyday kitchen baseline contrasting flexible silicone liner recovery vs. aluminum foil creasing.

### ER02c (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A camper bows a springy fiberglass tent pole aside and lets go.

**Context2:** A camper bows a soft copper tube aside and lets go.

**Target1:** It straightens out cleanly.

**Target2:** It stays curved out of line.

Review: 12w / 11w; 4w / 6w. Camp baseline contrasting springy fiberglass tent pole vs. soft copper tube.

### ER02d (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `plastic_vs_foil_card_curl` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli curls a flexible plastic card backward and lets go.

**Context2:** Eli curls a thin metal foil card backward and lets go.

**Target1:** The card flattens smooth again.

**Target2:** The card stays curled up.

Review: 10w / 11w; 5w / 5w. Recreation baseline contrasting flexible plastic card vs. thin foil card recovery.

### ER02e (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `flat_strips_plastic_vs_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam curves two strips sideways before freeing them. The crimson strip is springy plastic and the violet strip is foil.

**Context2:** Sam curves two strips sideways before freeing them. The violet strip is springy plastic and the crimson strip is foil.

**Target1:** The violet strip stays crooked.

**Target2:** The crimson strip stays crooked.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (crimson ↔ violet) querying the second-mentioned foil strip.

### ER02f (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `rods_bamboo_vs_copper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Leo bows two kite spars then frees both. The tan spar is springy bamboo while the pink spar is copper.

**Context2:** Leo bows two kite spars then frees both. The pink spar is springy bamboo while the tan spar is copper.

**Target1:** Only the tan spar whips straight again.

**Target2:** Only the pink spar whips straight again.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the first-mentioned springy bamboo spar.

### ER02g (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER02a` | parent=`ER02a`)

**Context1:** Nora flexes a springy bamboo rod into an arc and releases it.

**Context2:** Nora flexes a soft wax rod into an arc and releases it.

**Target1:** The rod straightens back smoothly.

**Target2:** The rod stays bent sideways.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `ER02a`, holding contexts fixed.

### ER02h (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`ER02b` | parent=`ER02b`)

**Context1:** Maya folds a flexible silicone pastry mat half over and releases it.

**Context2:** Maya folds a thin aluminum foil sheet half over and releases it.

**Target1:** It does not stay creased.

**Target2:** It does not unfold flat.

Review: 12w / 12w; 5w / 5w. Matched negated-target twin of `ER02b` on negation-free contexts.

### ER02i (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/6 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER02c` | parent=`ER02c`)

**Context1:** A camper bowed a springy fiberglass tent pole aside and let go.

**Context2:** A camper bowed a soft copper tube aside and let go.

**Target1:** It straightened out cleanly.

**Target2:** It stayed curved out of line.

Review: 12w / 11w; 4w / 6w. Matched past-tense twin of `ER02c`.

### ER03a (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli presses a thumb deep into a springy foam sponge and lifts his hand.

**Context2:** Eli presses a thumb deep into a soft dough lump and lifts his hand.

**Target1:** The surface puffs back smooth.

**Target2:** The surface keeps a hollow dent.

Review: 14w / 14w; 5w / 6w. Kitchen baseline contrasting foam sponge re-expansion vs. soft dough retaining a dent.

### ER03b (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `gym_cushion_vs_sandbag_kneel` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Nora kneels heavily on a bouncy gym cushion and stands back up.

**Context2:** Nora kneels heavily on a loose sandbag and stands back up.

**Target1:** It rises back to full thickness.

**Target2:** It keeps deep hollow prints.

Review: 12w / 11w; 6w / 5w. Gym baseline contrasting bouncy cushion recovery vs. loose sandbag keeping knee prints.

### ER03c (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hiker presses his boot onto a thick foam mat and lifts his foot.

**Context2:** A hiker presses his boot onto thick wet mud and lifts his foot.

**Target1:** It rebounds flat right away.

**Target2:** It keeps a deep boot print.

Review: 14w / 13w; 5w / 6w. Outdoor baseline contrasting thick rubber mat recovery vs. wet mud retaining a footprint.

### ER03d (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `sofa_pillow_vs_beanbag_press_passive` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A puffy foam sofa pillow is pressed down hard and let go.

**Context2:** A cloth beanbag cushion is pressed down hard and let go.

**Target1:** It swells back plump and round.

**Target2:** It stays squashed in a low heap.

Review: 12w / 11w; 6w / 7w. Passive household baseline contrasting foam pillow re-expansion vs. cloth beanbag staying squashed.

### ER03e (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.

**Context2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.

**Target1:** The maroon pad swells back to full size.

**Target2:** The navy pad swells back to full size.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (maroon ↔ navy) querying the first-mentioned bouncy foam pad.

### ER03f (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `blocks_foam_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Maya pinches two blocks hard then releases. The striped block is elastic foam while the spotted block is soft putty.

**Context2:** Maya pinches two blocks hard then releases. The spotted block is elastic foam while the striped block is soft putty.

**Target1:** The spotted block keeps deep finger dents.

**Target2:** The striped block keeps deep finger dents.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (striped ↔ spotted) querying the second-mentioned soft putty block.

### ER03g (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`music_recreation` | matched=`ER03e` | parent=`ER03e`)

**Context1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.

**Context2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.

**Target1:** The navy pad stays flattened with dents.

**Target2:** The maroon pad stays flattened with dents.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER03e`, querying the inelastic dough pad instead.

### ER03h (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`ER03a` | parent=`ER03a`)

**Context1:** Eli pushes a thumb deep into a bouncy foam sponge and takes his hand away.

**Context2:** Eli pushes a thumb deep into a pliable dough wad and takes his hand away.

**Target1:** The surface puffs back smooth.

**Target2:** The surface keeps a hollow dent.

Review: 15w / 15w; 5w / 6w. Matched synonym-predicate twin of `ER03a`, holding targets fixed.

### ER03i (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/6 | control=`target_form` | target_form=`negated` | setting=`outdoors_nature` | matched=`ER03c` | parent=`ER03c`)

**Context1:** A hiker presses his boot onto a thick foam mat and lifts his foot.

**Context2:** A hiker presses his boot onto thick wet mud and lifts his foot.

**Target1:** It does not keep a boot print.

**Target2:** It does not rebound flat again.

Review: 14w / 13w; 7w / 6w. Matched negated-target twin of `ER03c` on negation-free contexts.

### ER04a (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `craft_strip_bend_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/8 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.

**Context2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.

**Target1:** The strip is made of springy material.

**Target2:** The strip is made of soft molding material.

Review: 17w / 17w; 7w / 8w. Reverse diagnostic inferring springy vs. soft molding material from bend recovery.

### ER04b (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `floor_pad_step_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli steps off a thick floor pad after standing on it. The pad swells smooth immediately.

**Context2:** Eli steps off a thick floor pad after standing on it. The pad keeps twin heel dents.

**Target1:** The pad holds bouncy foam.

**Target2:** The pad holds packed sand.

Review: 16w / 17w; 5w / 5w. Reverse diagnostic inferring bouncy foam vs. packed sand from compression recovery.

### ER04c (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `camp_cord_stretch_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/15, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Tugged wide between two camp posts and released, a cord zips back to its resting length.

**Context2:** Tugged wide between two camp posts and released, a cord stays loose and drawn out.

**Target1:** The cord is elastic rubber.

**Target2:** The cord is soft wax.

Review: 16w / 15w; 5w / 5w. Object-first reverse diagnostic inferring elastic rubber vs. soft wax from stretch recovery.

### ER04d (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `grip_ring_squish_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Nora squishes a craft ring in her palm and opens her hand. It pops round again.

**Context2:** Nora squishes a craft ring in her palm and opens her hand. It stays pinched flat.

**Target1:** The ring is elastic silicone.

**Target2:** The ring is modeling clay.

Review: 16w / 16w; 5w / 5w. Reverse diagnostic inferring elastic silicone vs. modeling clay from squeeze recovery.

### ER04e (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.

**Context2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.

**Target1:** The dotted pad is elastic foam.

**Target2:** The plain pad is elastic foam.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring elastic foam.

### ER04f (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `rods_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam flexes two rods and releases both. The red rod whips straight while the blue rod stays curved.

**Context2:** Sam flexes two rods and releases both. The blue rod whips straight while the red rod stays curved.

**Target1:** The blue rod is soft wax.

**Target2:** The red rod is soft wax.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (red ↔ blue) reverse diagnostic querying the second-mentioned soft rod.

### ER04g (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `loops_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Ana tugs two loops wide before freeing them. The green loop shrinks tight while the yellow loop stays stretched.

**Context2:** Ana tugs two loops wide before freeing them. The yellow loop shrinks tight while the green loop stays stretched.

**Target1:** The green loop is made of elastic latex.

**Target2:** The yellow loop is made of elastic latex.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) reverse diagnostic inferring elastic rubber.

### ER04h (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `rods_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_craft` | matched=`ER04f` | parent=`ER04f`)

**Context1:** Sam flexes two rods and releases both. The blue rod stays curved while the red rod whips straight.

**Context2:** Sam flexes two rods and releases both. The red rod stays curved while the blue rod whips straight.

**Target1:** The blue rod is soft wax.

**Target2:** The red rod is soft wax.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `ER04f`, preserving every word while naming the queried wax rod first.

### ER04i (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `craft_strip_bend_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`music_recreation` | matched=`ER04a` | parent=`ER04a`)

**Context1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.

**Context2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.

**Target1:** The strip has an elastic makeup.

**Target2:** The strip has a soft pliable makeup.

Review: 17w / 17w; 6w / 7w. Matched target-synonym twin of `ER04a`, holding contexts fixed.

### ER04j (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER04e` | parent=`ER04e`)

**Context1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.

**Context2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.

**Target1:** The plain pad is soft molding clay.

**Target2:** The dotted pad is soft molding clay.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER04e`, querying the dented pad instead.

### ER04k (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `floor_pad_step_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER04b` | parent=`ER04b`)

**Context1:** Eli stepped off a thick floor pad after standing on it. The pad swelled smooth immediately.

**Context2:** Eli stepped off a thick floor pad after standing on it. The pad kept twin heel dents.

**Target1:** The pad held bouncy foam.

**Target2:** The pad held packed sand.

Review: 16w / 17w; 5w / 5w. Matched past-tense twin of `ER04b`.

### ER05a (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Maya flexes a flexible tree branch low toward the grass and releases it.

**Context2:** Maya flexes a flexible tree branch high toward the sky and releases it.

**Target1:** The branch whips upward.

**Target2:** The branch whips downward.

Review: 13w / 13w; 4w / 4w. Outdoor baseline isolating opposite restoring direction without overlapping direction words.

### ER05b (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli pushes a flexible diving board tip toward the water and releases it.

**Context2:** Eli pushes a flexible diving board tip toward the roof and releases it.

**Target1:** The board kicks upward.

**Target2:** The board kicks downward.

Review: 13w / 13w; 4w / 4w. Poolside baseline testing upward vs. downward restoring recoil of a flexed diving board.

### ER05c (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `doorstop_coil_rear_vs_front_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A coiled metal doorstop is pushed toward the rear wall and released.

**Context2:** A coiled metal doorstop is pushed toward the front door and released.

**Target1:** The doorstop springs forward.

**Target2:** The doorstop springs backward.

Review: 12w / 12w; 4w / 4w. Passive household baseline testing opposite restoring snap direction (rear/front ↔ forward/backward).

### ER05d (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `car_antenna_rear_vs_front_draw` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Nora draws a flexible antenna tip toward the rear bumper and lets go.

**Context2:** Nora draws a flexible antenna tip toward the front hood and lets go.

**Target1:** The antenna whips forward.

**Target2:** The antenna whips backward.

Review: 13w / 13w; 4w / 4w. Garage baseline testing forward vs. backward elastic whip on an anchored antenna.

### ER05e (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two flexible rulers overhang a bench. Leo flexes the white ruler downward and the black ruler upward before releasing.

**Context2:** Two flexible rulers overhang a bench. Leo flexes the black ruler downward and the white ruler upward before releasing.

**Target1:** The white ruler whips upward.

**Target2:** The black ruler whips upward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (white ↔ black) where the wrong entity sits adjacent to 'upward' in context.

### ER05f (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `saplings_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two young saplings stand upright. Sam bends the brown sapling backward and the gray sapling forward before letting go.

**Context2:** Two young saplings stand upright. Sam bends the gray sapling backward and the brown sapling forward before letting go.

**Target1:** The gray sapling whips backward.

**Target2:** The brown sapling whips backward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (brown ↔ gray) querying the second-mentioned sapling's opposite whip.

### ER05g (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_craft` | matched=`ER05e` | parent=`ER05e`)

**Context1:** Two flexible rulers overhang a bench. Leo flexes the black ruler upward and the white ruler downward before releasing.

**Context2:** Two flexible rulers overhang a bench. Leo flexes the white ruler upward and the black ruler downward before releasing.

**Target1:** The white ruler whips upward.

**Target2:** The black ruler whips upward.

Review: 19w / 19w; 5w / 5w. Strict mention-order twin of `ER05e`, preserving every word while naming the upward-whipping ruler second.

### ER05h (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`outdoors_nature` | matched=`ER05a` | parent=`ER05a`)

**Context1:** A flexible tree branch is flexed low toward the grass and released by Maya.

**Context2:** A flexible tree branch is flexed high toward the sky and released by Maya.

**Target1:** The branch whips upward.

**Target2:** The branch whips downward.

Review: 14w / 14w; 4w / 4w. Matched passive-voice twin of `ER05a`, holding targets fixed.

### ER05i (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER05b` | parent=`ER05b`)

**Context1:** Eli presses a bendy diving board end toward the pool and frees it.

**Context2:** Eli presses a bendy diving board end toward the ceiling and frees it.

**Target1:** The board kicks upward.

**Target2:** The board kicks downward.

Review: 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `ER05b`, holding targets fixed.

### ER06a (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.

**Context2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.

**Target1:** The arrow shoots swiftly across the field.

**Target2:** The arrow drops weakly near her feet.

Review: 14w / 14w; 7w / 7w. Archery baseline contrasting deep bowstring draw vs. minimal draw.

### ER06b (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.

**Context2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.

**Target1:** The pebble sails clear across the yard.

**Target2:** The pebble lands right near his toes.

Review: 12w / 12w; 7w / 7w. Slingshot baseline (1/2 slingshot cap) contrasting deep vs. slight elastic stretch.

### ER06c (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `clamped_ruler_coin_launch_extent` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A clamped flexible ruler holds a coin and flexes deep down before release.

**Context2:** A clamped flexible ruler holds a coin and flexes slightly down before release.

**Target1:** The coin soars high overhead.

**Target2:** The coin makes a tiny low hop.

Review: 13w / 13w; 5w / 7w. Object-first household baseline contrasting deep vs. slight ruler flex launching a coin.

### ER06d (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Ana compresses a coiled marble launcher completely inward and frees the knob.

**Context2:** Ana compresses a coiled marble launcher barely inward and frees the knob.

**Target1:** The marble zooms swiftly down the chute.

**Target2:** The marble rolls gently past the gate.

Review: 12w / 12w; 7w / 7w. Workshop baseline testing full vs. slight compression on a coiled marble launcher.

### ER06e (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `clamped_spoons_cork_launch_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two clamped spoons hold corks. The striped spoon is pressed deep and the spotted spoon slightly before release.

**Context2:** Two clamped spoons hold corks. The spotted spoon is pressed deep and the striped spoon slightly before release.

**Target1:** The striped spoon flings its cork farther.

**Target2:** The spotted spoon flings its cork farther.

Review: 18w / 18w; 7w / 7w. Passive exact word-bag swap (striped ↔ spotted) with explicit nouns querying launch distance.

### ER06f (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `camp_bands_pebble_launch_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Maya hooks pebbles to two camp bands. She stretches the purple band slightly and the teal band far before release.

**Context2:** Maya hooks pebbles to two camp bands. She stretches the teal band slightly and the purple band far before release.

**Target1:** The teal band launches its pebble faster.

**Target2:** The purple band launches its pebble faster.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned farther-stretched band.

### ER06g (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_playground` | matched=`ER06a` | parent=`ER06a`)

**Context1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.

**Context2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.

**Target1:** The arrow flies fast a long distance.

**Target2:** The arrow falls feebly right nearby.

Review: 14w / 14w; 7w / 6w. Matched target-synonym twin of `ER06a`, holding contexts fixed.

### ER06h (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/8 | control=`target_form` | target_form=`negated` | setting=`music_recreation` | matched=`ER06b` | parent=`ER06b`)

**Context1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.

**Context2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.

**Target1:** The pebble does not drop nearby.

**Target2:** The pebble does not fly across the yard.

Review: 12w / 12w; 6w / 8w. Matched negated-target twin of `ER06b` on negation-free contexts.

### ER06i (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`workshop_craft` | matched=`ER06d` | parent=`ER06d`)

**Context1:** Ana compressed a coiled marble launcher completely inward and freed the knob.

**Context2:** Ana compressed a coiled marble launcher barely inward and freed the knob.

**Target1:** The marble zoomed swiftly down the chute.

**Target2:** The marble rolled gently past the gate.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `ER06d`.

### ER07a (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `guitar_string_taut_vs_floppy_passive` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A stiff taut guitar string is plucked sideways and released.

**Context2:** A loose floppy guitar string is plucked sideways and released.

**Target1:** The string whips back sharply.

**Target2:** The string wobbles back sluggishly.

Review: 10w / 10w; 5w / 5w. Passive music baseline isolating string tension on recoil speed.

### ER07b (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli draws a heavy stiff bow back to his cheek and frees the arrow.

**Context2:** Eli draws a soft flimsy bow back to his cheek and frees the arrow.

**Target1:** The arrow rockets down the range.

**Target2:** The arrow lobs out slowly.

Review: 14w / 14w; 6w / 5w. Archery stiffness baseline holding draw length fixed.

### ER07c (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.

**Context2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.

**Target1:** The strip snaps up forcefully.

**Target2:** The strip lifts back gently.

Review: 17w / 17w; 5w / 5w. Both strips bend by the same distance before release. Parent for `ER07i`.

### ER07d (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `hammock_cord_taut_vs_loose_slip` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Stretched equally far aside, a thick stiff camp cord slips off its tree hook.

**Context2:** Stretched equally far aside, a thin weak camp cord slips off its tree hook.

**Target1:** The cord recoils with a brisk crack.

**Target2:** The cord drifts back softly.

Review: 14w / 14w; 7w / 5w. Outdoor baseline holding stretch distance fixed while varying cord stiffness.

### ER07e (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bungee_cords_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Ana extends two cords equally far and releases. The dotted cord is stiff while the plain cord is floppy.

**Context2:** Ana extends two cords equally far and releases. The plain cord is stiff while the dotted cord is floppy.

**Target1:** The dotted cord beats the plain one back.

**Target2:** The plain cord beats the dotted one back.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (dotted ↔ plain) querying the stiffer faster-recoiling cord.

### ER07f (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.

**Context2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.

**Target1:** The pink board kicks upward harder.

**Target2:** The tan board kicks upward harder.

Review: 20w / 20w; 6w / 6w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned stiffer board.

### ER07g (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_playground` | matched=`ER07f` | parent=`ER07f`)

**Context1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.

**Context2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.

**Target1:** The tan board lifts upward more weakly.

**Target2:** The pink board lifts upward more weakly.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER07f`, querying the softer weaker board instead.

### ER07h (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER07b` | parent=`ER07b`)

**Context1:** Eli pulls a rigid tight bow back to his cheek and releases the arrow.

**Context2:** Eli pulls a weak limp bow back to his cheek and releases the arrow.

**Target1:** The arrow rockets down the range.

**Target2:** The arrow lobs out slowly.

Review: 14w / 14w; 6w / 5w. Matched synonym-predicate twin of `ER07b`, holding targets fixed.

### ER07i (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_craft` | matched=`ER07c` | parent=`ER07c`)

**Context1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.

**Context2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.

**Target1:** The strip does not rise back gently.

**Target2:** The strip does not snap up hard.

Review: 17w / 17w; 7w / 7w. Negated targets for `ER07c` with the same deflection in both contexts.

### ER08a (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `clamped_ruler_cork_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Leo releases a clamped flexible ruler under a light cork. The cork sails far across the workshop.

**Context2:** Leo releases a clamped flexible ruler under a light cork. The cork barely hops off the table.

**Target1:** Leo had pressed the ruler down deeply.

**Target2:** Leo had pressed the ruler down slightly.

Review: 17w / 17w; 7w / 7w. Reverse diagnostic inferring deep vs. slight ruler flex from cork launch distance.

### ER08b (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `foam_dart_launcher_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Maya frees a foam dart from a stretchy launcher. It zips across the gym.

**Context2:** Maya frees a foam dart from a stretchy launcher. It flops right by her shoe.

**Target1:** She drew the band far back first.

**Target2:** She drew the band barely back first.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring draw distance from foam dart travel.

### ER08c (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | design=`outcome_swap__stiffness_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Plucked sideways and freed, a violin string whips back in a crisp blur.

**Context2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.

**Target1:** The string is stretched tightly taut.

**Target2:** The string is hanging quite loose.

Review: 13w / 12w; 6w / 6w. Object-first reverse diagnostic inferring string tension from recoil sharpness.

### ER08d (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight up.

**Context2:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight down.

**Target1:** Nora bent the tip low first.

**Target2:** Nora bent the tip high first.

Review: 16w / 16w; 6w / 6w. Reverse diagnostic inferring initial displacement direction from opposite restoring flick.

### ER08e (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.

**Context2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.

**Target1:** Nora bent the red stake backward first.

**Target2:** Nora bent the blue stake backward first.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (red ↔ blue) reverse diagnostic testing opposite displacement-to-whip mapping.

### ER08f (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Eli launches two darts from matching bows. The maroon dart drops close while the navy dart sails far.

**Context2:** Eli launches two darts from matching bows. The navy dart drops close while the maroon dart sails far.

**Target1:** Eli drew the navy bowstring farther back.

**Target2:** Eli drew the maroon bowstring farther back.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the second-mentioned farther-drawn bow.

### ER08g (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `clamped_blades_stiffness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two clamped blades flex equally then release. The green blade whips back hard while the yellow blade lifts slowly.

**Context2:** Two clamped blades flex equally then release. The yellow blade whips back hard while the green blade lifts slowly.

**Target1:** The green blade is much stiffer.

**Target2:** The yellow blade is much stiffer.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (green ↔ yellow) reverse diagnostic inferring stiffness.

### ER08h (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`sports_playground` | matched=`ER08f` | parent=`ER08f`)

**Context1:** Eli launches two darts from matching bows. The navy dart sails far while the maroon dart drops close.

**Context2:** Eli launches two darts from matching bows. The maroon dart sails far while the navy dart drops close.

**Target1:** Eli drew the navy bowstring farther back.

**Target2:** Eli drew the maroon bowstring farther back.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `ER08f`, preserving every word while naming the farther-drawn bow first.

### ER08i (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | design=`outcome_swap__stiffness_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/12, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`music_recreation` | matched=`ER08c` | parent=`ER08c`)

**Context1:** Plucked sideways and freed, a violin string whips back in a crisp blur.

**Context2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.

**Target1:** The string holds strong high tension.

**Target2:** The string sits completely slack.

Review: 13w / 12w; 6w / 5w. Matched target-synonym twin of `ER08c`, holding contexts fixed.

### ER08j (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoors_nature` | matched=`ER08e` | parent=`ER08e`)

**Context1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.

**Context2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.

**Target1:** Nora bent the blue stake forward first.

**Target2:** Nora bent the red stake forward first.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `ER08e`, querying the forward-bent stake instead.

### ER08k (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:7/7 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER08d` | parent=`ER08d`)

**Context1:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight up.

**Context2:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight down.

**Target1:** Nora had bent the tip low first.

**Target2:** Nora had bent the tip high first.

Review: 16w / 16w; 7w / 7w. Matched past-tense twin of `ER08d`.

### ER09a (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** A firm inflated basketball drops onto a smooth gym floor.

**Context2:** A flat deflated basketball drops onto a smooth gym floor.

**Target1:** The basketball springs high into the air.

**Target2:** The basketball lands with a dull thud.

Review: 10w / 10w; 7w / 7w. Object-first sports baseline (1/2 ball cap) contrasting inflated vs. deflated rebound.

### ER09b (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `glass_marble_vs_dough_tile_drop` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Leo drops a solid glass marble from his hand onto kitchen tile.

**Context2:** Leo drops a soft dough slab from his hand onto kitchen tile.

**Target1:** It leaps briskly back upward.

**Target2:** It flattens still on the floor.

Review: 12w / 12w; 5w / 6w. Kitchen baseline contrasting hard elastic glass marble rebound vs. soft dough landing flat.

### ER09c (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `nylon_puck_vs_beanbag_stage_drop` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/10, T:6/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Dropped onto a stage floor, a hard nylon puck strikes flat.

**Context2:** Dropped onto a stage floor, a cloth beanbag strikes flat.

**Target1:** It kicks high off the wood.

**Target2:** It settles still right where it hits.

Review: 11w / 10w; 6w / 7w. Stage baseline contrasting hard nylon puck rebound vs. cloth beanbag settling still.

### ER09d (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Sam drops a pumped bicycle inner tube onto a stone path.

**Context2:** Sam drops an empty limp inner tube onto a stone path.

**Target1:** The tube hops high off the stones.

**Target2:** The tube flops down without rising.

Review: 11w / 11w; 7w / 6w. Outdoor baseline contrasting pumped vs. limp bicycle tube rebound.

### ER09e (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `pucks_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Maya drops two pucks onto stone. The green puck is bouncy rubber while the yellow puck is wet clay.

**Context2:** Maya drops two pucks onto stone. The yellow puck is bouncy rubber while the green puck is wet clay.

**Target1:** The yellow puck lands flat with no hop.

**Target2:** The green puck lands flat with no hop.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) querying the second-mentioned inelastic clay puck.

### ER09f (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two small spheres drop onto concrete. The crimson sphere is hard steel while the violet sphere is soft putty.

**Context2:** Two small spheres drop onto concrete. The violet sphere is hard steel while the crimson sphere is soft putty.

**Target1:** The crimson sphere leaps high upward.

**Target2:** The violet sphere leaps high upward.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (crimson ↔ violet) contrasting steel vs. soft putty rebound.

### ER09g (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`sports_playground` | matched=`ER09f` | parent=`ER09f`)

**Context1:** Two small spheres drop onto concrete. The violet sphere is soft putty while the crimson sphere is hard steel.

**Context2:** Two small spheres drop onto concrete. The crimson sphere is soft putty while the violet sphere is hard steel.

**Target1:** The crimson sphere leaps high upward.

**Target2:** The violet sphere leaps high upward.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER09f`, preserving every word while naming the bouncing steel sphere second.

### ER09h (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`outdoors_nature` | matched=`ER09d` | parent=`ER09d`)

**Context1:** A pumped bicycle inner tube is dropped onto a stone path by Sam.

**Context2:** An empty limp inner tube is dropped onto a stone path by Sam.

**Target1:** The tube hops high off the stones.

**Target2:** The tube flops down without rising.

Review: 13w / 13w; 7w / 6w. Matched passive-voice twin of `ER09d`, holding targets fixed.

### ER09i (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER09a` | parent=`ER09a`)

**Context1:** A tightly pumped basketball falls onto a smooth gym floor.

**Context2:** A soft empty basketball falls onto a smooth gym floor.

**Target1:** The basketball springs high into the air.

**Target2:** The basketball lands with a dull thud.

Review: 10w / 10w; 7w / 7w. Matched synonym-predicate twin of `ER09a`, holding targets fixed.

### ER10a (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A solid rubber puck drops from waist height onto a flat granite slab.

**Context2:** A solid rubber puck drops from waist height onto a thick mud patch.

**Target1:** The puck kicks sharply upward.

**Target2:** The puck sinks in with no hop.

Review: 13w / 13w; 5w / 7w. Object-first outdoor baseline contrasting hard granite vs. absorbing mud.

### ER10b (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | design=`surface_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/11, T:5/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Ana drops a wooden bead onto a taut trampoline mat.

**Context2:** Ana drops a wooden bead onto a loose pile of towels.

**Target1:** The bead shoots cleanly upward.

**Target2:** The bead stays nestled down inside.

Review: 10w / 11w; 5w / 6w. Sports baseline (1/2 trampoline cap) contrasting taut elastic mat vs. loose towels.

### ER10c (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A steel bearing slips off a table onto hard tile flooring.

**Context2:** A steel bearing slips off a table onto a thick down pillow.

**Target1:** It pops briskly back upward.

**Target2:** It settles quietly without rising.

Review: 11w / 12w; 5w / 5w. Object-first household baseline contrasting hard tile vs. soft down pillow.

### ER10d (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `hockey_puck_pavement_vs_sand_passive` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:9/11, T:6/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A firm hockey puck is dropped onto solid pavement.

**Context2:** A firm hockey puck is dropped onto deep dry beach sand.

**Target1:** The puck jumps crisply off impact.

**Target2:** The puck thuds flat and stays down.

Review: 9w / 11w; 6w / 7w. Passive outdoor baseline contrasting packed pavement vs. deep dry sand.

### ER10e (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `drumheads_taut_vs_slack_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Matching marbles drop onto two drums. The white drumhead is pulled taut while the black drumhead hangs slack.

**Context2:** Matching marbles drop onto two drums. The black drumhead is pulled taut while the white drumhead hangs slack.

**Target1:** The marble on the white drumhead leaps higher.

**Target2:** The marble on the black drumhead leaps higher.

Review: 18w / 18w; 8w / 8w. Object-first exact word-bag swap (white ↔ black) contrasting taut vs. slack drumhead.

### ER10f (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `tennis_rackets_tight_vs_loose_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Marbles drop onto two rackets. The brown racket has taut strings while the gray racket's strings sag around the marble.

**Context2:** Marbles drop onto two rackets. The gray racket has taut strings while the brown racket's strings sag around the marble.

**Target1:** The marble on the gray racket barely hops.

**Target2:** The marble on the brown racket barely hops.

Review: 20w / 20w; 8w / 8w. The sagging strings cradle the marble. Query the second racket in both contexts.

### ER10g (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER10a` | parent=`ER10a`)

**Context1:** A solid rubber puck drops from waist height onto a flat granite slab.

**Context2:** A solid rubber puck drops from waist height onto a thick mud patch.

**Target1:** The puck springs cleanly back up.

**Target2:** The puck settles still without bouncing.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `ER10a`, holding contexts fixed.

### ER10h (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | design=`surface_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/11, T:7/7 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER10b` | parent=`ER10b`)

**Context1:** Ana drops a wooden bead onto a taut trampoline mat.

**Context2:** Ana drops a wooden bead onto a loose pile of towels.

**Target1:** The bead does not stay nestled down.

**Target2:** The bead does not shoot back upward.

Review: 10w / 11w; 7w / 7w. Matched negated-target twin of `ER10b` on negation-free contexts.

### ER10i (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER10c` | parent=`ER10c`)

**Context1:** A steel bearing slipped off a table onto hard tile flooring.

**Context2:** A steel bearing slipped off a table onto a thick down pillow.

**Target1:** It popped briskly back upward.

**Target2:** It settled quietly without rising.

Review: 11w / 12w; 5w / 5w. Matched past-tense twin of `ER10c`.

### ER11a (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora lets a firm silicone cube fall onto tile from high above her head.

**Context2:** Nora lets a firm silicone cube fall onto tile from just above the floor.

**Target1:** The cube springs up in a tall leap.

**Target2:** The cube makes a tiny low hop.

Review: 14w / 14w; 8w / 7w. Household baseline isolating drop height effect on rebound height.

### ER11b (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `steel_bearing_anvil_height_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/6 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A steel bearing falls onto an iron anvil from a high shelf.

**Context2:** A steel bearing falls onto an iron anvil from a low edge.

**Target1:** It rockets far up into the air.

**Target2:** It lifts only a small bit.

Review: 12w / 12w; 7w / 6w. Object-first workshop baseline contrasting high shelf vs. low edge rebound.

### ER11c (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.

**Context2:** Eli drops a pumped soccer ball onto concrete from the bottom step.

**Target1:** The ball surges high overhead.

**Target2:** The ball makes a modest hop.

Review: 12w / 12w; 5w / 6w. Sports baseline (2/2 ball cap) contrasting top bleacher vs. bottom step drop height.

### ER11d (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `glass_marble_first_vs_later_bounce` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:4/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A glass marble falls from a high ledge onto stone. It strikes for the first time.

**Context2:** A glass marble falls from a high ledge onto stone. It has already bounced many times alone.

**Target1:** It springs high upward.

**Target2:** It barely lifts off the ground.

Review: 16w / 17w; 4w / 6w. Sequential two-sentence baseline contrasting first impact vs. faded later bounce.

### ER11e (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `rubber_discs_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two bouncy discs fall on stage. The purple disc drops from a loft and the teal disc from a stool.

**Context2:** Two bouncy discs fall on stage. The teal disc drops from a loft and the purple disc from a stool.

**Target1:** The purple disc reaches a much taller rebound.

**Target2:** The teal disc reaches a much taller rebound.

Review: 20w / 20w; 8w / 8w. Object-first exact word-bag swap (purple ↔ teal) contrasting loft vs. stool drop height.

### ER11f (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.

**Context2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.

**Target1:** The pink bead makes a lower hop.

**Target2:** The tan bead makes a lower hop.

Review: 20w / 20w; 7w / 7w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned lower drop.

### ER11g (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`music_recreation` | matched=`ER11f` | parent=`ER11f`)

**Context1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.

**Context2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.

**Target1:** The tan bead makes a taller rebound.

**Target2:** The pink bead makes a taller rebound.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER11f`, querying the higher-dropped bead instead.

### ER11h (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`ER11a` | parent=`ER11a`)

**Context1:** Nora releases a bouncy silicone cube over tile from way above her shoulders.

**Context2:** Nora releases a bouncy silicone cube over tile from barely above the ground.

**Target1:** The cube springs up in a tall leap.

**Target2:** The cube makes a tiny low hop.

Review: 13w / 13w; 8w / 7w. Matched synonym-predicate twin of `ER11a`, holding targets fixed.

### ER11i (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:8/7 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER11c` | parent=`ER11c`)

**Context1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.

**Context2:** Eli drops a pumped soccer ball onto concrete from the bottom step.

**Target1:** The ball does not make a tiny hop.

**Target2:** The ball does not surge high overhead.

Review: 12w / 12w; 8w / 7w. Matched negated-target twin of `ER11c` on negation-free contexts.

### ER12a (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A bouncy rubber toy falls off a porch rail and springs high upward.

**Context2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.

**Target1:** The toy struck hard stone.

**Target2:** The toy struck deep mud.

Review: 13w / 14w; 5w / 5w. Object-first reverse diagnostic inferring stone vs. mud landing surface.

### ER12b (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `bike_tire_inflation_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:7/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Maya drops a bike tire onto asphalt. It springs briskly back to her waist.

**Context2:** Maya drops a bike tire onto asphalt. It lands limply with a dull thud.

**Target1:** The tire is pumped firm with air.

**Target2:** The tire is completely flat.

Review: 14w / 14w; 7w / 5w. Reverse diagnostic inferring tire inflation state from rebound vs. dull thud.

### ER12c (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `steel_bearing_height_reverse` | design=`outcome_swap__height_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A steel bearing falls onto a concrete floor and shoots up past waist level.

**Context2:** A steel bearing falls onto a concrete floor and barely clears the floor.

**Target1:** The bearing dropped from a tall shelf.

**Target2:** The bearing dropped from a low ledge.

Review: 14w / 13w; 7w / 7w. Object-first reverse diagnostic inferring tall vs. low drop height from rebound.

### ER12d (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `marble_drum_tension_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/14, T:5/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A wooden marble falls onto a drum and leaps cleanly back up.

**Context2:** A wooden marble falls onto a drum and settles still right where it hits.

**Target1:** The drumhead is stretched tight.

**Target2:** The drumhead hangs loose and slack.

Review: 12w / 14w; 5w / 6w. Object-first reverse diagnostic inferring taut vs. slack drumhead from marble rebound.

### ER12e (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two inner tubes drop onto concrete. The brown tube springs high while the gray tube flops limply immediately.

**Context2:** Two inner tubes drop onto concrete. The gray tube springs high while the brown tube flops limply immediately.

**Target1:** The gray tube is out of air.

**Target2:** The brown tube is out of air.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (brown ↔ gray) reverse diagnostic querying the deflated tube.

### ER12f (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `pucks_material_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.

**Context2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.

**Target1:** The striped puck is firm rubber.

**Target2:** The spotted puck is firm rubber.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic inferring firm rubber.

### ER12g (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `marbles_height_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two matching marbles drop onto flat stone. The maroon marble springs overhead while the navy marble barely hops.

**Context2:** Two matching marbles drop onto flat stone. The navy marble springs overhead while the maroon marble barely hops.

**Target1:** The navy marble fell from lower down.

**Target2:** The maroon marble fell from lower down.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the lower drop.

### ER12h (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`sports_playground` | matched=`ER12e` | parent=`ER12e`)

**Context1:** Two inner tubes drop onto concrete. The gray tube flops limply immediately while the brown tube springs high.

**Context2:** Two inner tubes drop onto concrete. The brown tube flops limply immediately while the gray tube springs high.

**Target1:** The gray tube is out of air.

**Target2:** The brown tube is out of air.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `ER12e`, preserving every word while naming the deflated tube first.

### ER12i (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/14, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER12a` | parent=`ER12a`)

**Context1:** A bouncy rubber toy falls off a porch rail and springs high upward.

**Context2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.

**Target1:** It landed on solid rock.

**Target2:** It landed in soft wet soil.

Review: 13w / 14w; 5w / 6w. Matched target-synonym twin of `ER12a`, holding contexts fixed.

### ER12j (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `pucks_material_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER12f` | parent=`ER12f`)

**Context1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.

**Context2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.

**Target1:** The spotted puck is soft dough.

**Target2:** The striped puck is soft dough.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `ER12f`, querying the non-bouncing puck instead.

### ER12k (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `steel_bearing_height_reverse` | design=`outcome_swap__height_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/13, T:8/8 | control=`tense` | tense=`past` | setting=`workshop_craft` | matched=`ER12c` | parent=`ER12c`)

**Context1:** A steel bearing fell onto a concrete floor and shot up past waist level.

**Context2:** A steel bearing fell onto a concrete floor and barely cleared the floor.

**Target1:** The bearing had dropped from a tall shelf.

**Target2:** The bearing had dropped from a low ledge.

Review: 14w / 13w; 8w / 8w. Matched past-tense twin of `ER12c`.

### ER13a (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `playground_swing_rear_vs_front_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** An empty playground swing is drawn far to the rear and released.

**Context2:** An empty playground swing is drawn far to the front and released.

**Target1:** The swing glides forward through center.

**Target2:** The swing glides backward through center.

Review: 12w / 12w; 6w / 6w. Passive playground baseline testing opposite restoring swing direction (rear/front ↔ forward/backward).

### ER13b (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `camp_lantern_peak_vs_bottom_arc` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hanging camp lantern swings up to its highest turning peak.

**Context2:** A hanging camp lantern sweeps through the very bottom of its arc.

**Target1:** The lantern pauses and reverses direction.

**Target2:** The lantern moves fastest past center.

Review: 11w / 12w; 6w / 6w. Object-first outdoor baseline contrasting turning-peak reversal vs. bottom-of-arc peak speed.

### ER13c (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya tilts a hanging hallway lamp toward the rear wall and lets go.

**Context2:** Maya tilts a hanging hallway lamp toward the front door and lets go.

**Target1:** The lamp swings forward past the middle.

**Target2:** The lamp swings backward past the middle.

Review: 13w / 13w; 7w / 7w. Household baseline using 'tilts' to test opposite restoring swing direction.

### ER13d (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli lifts a hanging brass bell toward the rear curtain and lets go.

**Context2:** Eli lifts a hanging brass bell toward the front row and lets go.

**Target1:** The bell sweeps forward across center.

**Target2:** The bell sweeps backward across center.

Review: 13w / 13w; 6w / 6w. Stage bell baseline using 'lifts' to test restoring motion through center.

### ER13e (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two lanterns hang on cords. Sam lifts the tan lantern rearward and the pink lantern forward before letting go.

**Context2:** Two lanterns hang on cords. Sam lifts the pink lantern rearward and the tan lantern forward before letting go.

**Target1:** The pink lantern sweeps backward through center.

**Target2:** The tan lantern sweeps backward through center.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the second-mentioned lantern's opposite sweep.

### ER13f (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `plumbs_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two plumbs hang freely. Nora holds the dotted plumb behind center and the plain plumb ahead before releasing.

**Context2:** Two plumbs hang freely. Nora holds the plain plumb behind center and the dotted plumb ahead before releasing.

**Target1:** The dotted plumb swings forward first.

**Target2:** The plain plumb swings forward first.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) testing behind/ahead release to forward initial swing.

### ER13g (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`outdoors_nature` | matched=`ER13e` | parent=`ER13e`)

**Context1:** Two lanterns hang on cords. Sam lifts the pink lantern forward and the tan lantern rearward before letting go.

**Context2:** Two lanterns hang on cords. Sam lifts the tan lantern forward and the pink lantern rearward before letting go.

**Target1:** The pink lantern sweeps backward through center.

**Target2:** The tan lantern sweeps backward through center.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `ER13e`, preserving every word while naming the backward-sweeping lantern first.

### ER13h (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`ER13c` | parent=`ER13c`)

**Context1:** A hanging hallway lamp is tilted toward the rear wall and released by Maya.

**Context2:** A hanging hallway lamp is tilted toward the front door and released by Maya.

**Target1:** The lamp swings forward past the middle.

**Target2:** The lamp swings backward past the middle.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `ER13c`, holding targets fixed.

### ER13i (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`music_recreation` | matched=`ER13d` | parent=`ER13d`)

**Context1:** Eli raises a dangling brass bell toward the rear drape and releases it.

**Context2:** Eli raises a dangling brass bell toward the front seats and releases it.

**Target1:** The bell sweeps forward across center.

**Target2:** The bell sweeps backward across center.

Review: 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER13d`, holding targets fixed.

### ER14a (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.

**Context2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.

**Target1:** The lamp sweeps across in a wide arc.

**Target2:** The lamp sways gently in a narrow path.

Review: 14w / 14w; 8w / 8w. Household baseline contrasting wide vs. minimal initial displacement amplitude.

### ER14b (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Leo tilts a hanging tire swing high off to one side and lets go.

**Context2:** Leo tilts a hanging tire swing slightly off to one side and lets go.

**Target1:** The tire sweeps in a huge arc.

**Target2:** The tire rocks in a tiny path.

Review: 14w / 14w; 7w / 7w. Playground baseline contrasting high vs. slight initial tilt amplitude.

### ER14c (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/16, T:7/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hanging porch lantern swings free after a wide push. It is on its very first pass.

**Context2:** A hanging porch lantern swings free after a wide push. Many calm minutes have passed since.

**Target1:** The lantern sweeps broadly side to side.

**Target2:** The lantern hangs still straight down.

Review: 17w / 16w; 7w / 6w. Sequential outdoor baseline testing natural swing damping over time.

### ER14d (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `wind_chime_early_vs_late_passive` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/16, T:7/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A wind chime is lifted wide aside and let go. It begins its initial sweep.

**Context2:** A wind chime is lifted wide aside and let go. A quiet quarter hour goes by.

**Target1:** The chime swings far back and forth.

**Target2:** The chime rests motionless at center.

Review: 15w / 16w; 7w / 6w. Passive music baseline contrasting initial wide sweep vs. settled stillness at center.

### ER14e (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `plumb_weights_amplitude_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam releases two hanging plumb weights. He lifted the red weight high aside and the blue weight barely aside.

**Context2:** Sam releases two hanging plumb weights. He lifted the blue weight high aside and the red weight barely aside.

**Target1:** The red weight sweeps across a wider arc.

**Target2:** The blue weight sweeps across a wider arc.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (red ↔ blue) contrasting high vs. minimal side lift.

### ER14f (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `park_swings_damping_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two park swings sway alone without pushes. The green swing started moments ago while the yellow swing started minutes ago.

**Context2:** Two park swings sway alone without pushes. The yellow swing started moments ago while the green swing started minutes ago.

**Target1:** The yellow swing moves in a smaller arc.

**Target2:** The green swing moves in a smaller arc.

Review: 20w / 20w; 8w / 8w. Object-first exact word-bag swap (green ↔ yellow) querying the more-damped earlier-started swing.

### ER14g (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`ER14a` | parent=`ER14a`)

**Context1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.

**Context2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.

**Target1:** The lamp swings across in broad strokes.

**Target2:** The lamp rocks softly in tiny steps.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `ER14a`, holding contexts fixed.

### ER14h (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER14b` | parent=`ER14b`)

**Context1:** Leo tilts a hanging tire swing high off to one side and lets go.

**Context2:** Leo tilts a hanging tire swing slightly off to one side and lets go.

**Target1:** The tire does not rock in a tiny path.

**Target2:** The tire does not sweep in a wide arc.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `ER14b` on negation-free contexts.

### ER14i (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/16, T:7/6 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER14c` | parent=`ER14c`)

**Context1:** A hanging porch lantern swung free after a wide push. It was on its very first pass.

**Context2:** A hanging porch lantern swung free after a wide push. Many calm minutes had passed since.

**Target1:** The lantern swept broadly side to side.

**Target2:** The lantern hung still straight down.

Review: 17w / 16w; 7w / 6w. Matched past-tense twin of `ER14c`.

### ER15a (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A brass plumb weight hangs on a stubby string and swings freely from a hook.

**Context2:** A brass plumb weight hangs on a lengthy string and swings freely from a hook.

**Target1:** The weight ticks back and forth quickly.

**Target2:** The weight sways back and forth slowly.

Review: 15w / 15w; 7w / 7w. Object-first workshop baseline using 'stubby'/'trailing' length synonyms.

### ER15b (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `clamped_ruler_overhang_tempo` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora flicks a clamped plastic ruler jutting barely past the desk edge.

**Context2:** Nora flicks a clamped plastic ruler jutting far past the desk edge.

**Target1:** The ruler buzzes rapidly up and down.

**Target2:** The ruler wobbles slowly up and down.

Review: 12w / 12w; 7w / 7w. Household baseline testing clamped flexible overhang length vs. vibration speed.

### ER15c (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `clock_pendulum_close_vs_way_down` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A clock pendulum hangs close beneath its top pin and swings freely.

**Context2:** A clock pendulum hangs way down beneath its top pin and swings freely.

**Target1:** It beats in a brisk rapid rhythm.

**Target2:** It sweeps in a slow lazy rhythm.

Review: 12w / 13w; 7w / 7w. Object-first music/clock baseline (1/2 pendulum cap) using 'close'/'way down' length wording.

### ER15d (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Eli swings his keys on a compact lanyard beside a trail sign.

**Context2:** Eli swings his keys on an extended lanyard beside a trail sign.

**Target1:** The keys zip side to side swiftly.

**Target2:** The keys drift side to side slowly.

Review: 12w / 12w; 7w / 7w. Outdoor baseline using 'compact'/'extended' length wording.

### ER15e (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `swings_chain_length_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.

**Context2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.

**Target1:** The navy swing completes each sweep more slowly.

**Target2:** The maroon swing completes each sweep more slowly.

Review: 19w / 19w; 8w / 8w. Object-first exact word-bag swap (maroon ↔ navy) querying the second-mentioned slower swing.

### ER15f (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `steel_strips_overhang_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two clamped steel strips twang freely. The white strip juts barely past the vice while the black strip juts far.

**Context2:** Two clamped steel strips twang freely. The black strip juts barely past the vice while the white strip juts far.

**Target1:** The white strip vibrates faster.

**Target2:** The black strip vibrates faster.

Review: 20w / 20w; 5w / 5w. Object-first exact word-bag swap (white ↔ black) contrasting short vs. far clamped overhang.

### ER15g (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `swings_chain_length_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_playground` | matched=`ER15e` | parent=`ER15e`)

**Context1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.

**Context2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.

**Target1:** The maroon swing finishes each sweep sooner.

**Target2:** The navy swing finishes each sweep sooner.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER15e`, querying the faster short-chain swing instead.

### ER15h (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_craft` | matched=`ER15a` | parent=`ER15a`)

**Context1:** A brass plumb weight dangles on a brief cord and rocks freely from a peg.

**Context2:** A brass plumb weight dangles on a tall cord and rocks freely from a peg.

**Target1:** The weight ticks back and forth quickly.

**Target2:** The weight sways back and forth slowly.

Review: 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `ER15a`, holding targets fixed.

### ER15i (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | setting=`outdoors_nature` | matched=`ER15d` | parent=`ER15d`)

**Context1:** Eli swings his keys on a compact lanyard beside a trail sign.

**Context2:** Eli swings his keys on an extended lanyard beside a trail sign.

**Target1:** The keys do not drift back and forth slowly.

**Target2:** The keys do not zip back and forth quickly.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `ER15d` on negation-free contexts.

### ER16a (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:7/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.

**Context2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.

**Target1:** Only a stubby tip overhangs the edge.

**Target2:** An extended section overhangs the edge.

Review: 15w / 15w; 7w / 6w. Reverse diagnostic inferring stubby vs. extended clamped overhang from vibration tempo.

### ER16b (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `park_swing_tempo_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** An empty swing rocks back and forth in quick rapid beats.

**Context2:** An empty swing rocks back and forth in slow lazy sweeps.

**Target1:** Its chains are quite brief.

**Target2:** Its chains are very lengthy.

Review: 11w / 11w; 5w / 5w. Object-first reverse diagnostic inferring brief vs. lengthy swing chains from tempo.

### ER16c (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:8/8 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly forward through center.

**Context2:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly backward through center.

**Target1:** Maya held the lantern toward the rear first.

**Target2:** Maya held the lantern toward the front first.

Review: 16w / 16w; 8w / 8w. Reverse diagnostic inferring starting side (rear/front) from opposite initial sweep (forward/backward).

### ER16d (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `brass_plumb_amplitude_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Sam frees a hanging brass plumb from his hand. It sweeps wide across the whole bench.

**Context2:** Sam frees a hanging brass plumb from his hand. It trembles barely past the middle.

**Target1:** Sam raised the plumb far aside first.

**Target2:** Sam raised the plumb slightly aside first.

Review: 16w / 15w; 7w / 7w. Reverse diagnostic inferring wide vs. slight initial lift from observed swing arc.

### ER16e (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Maya lets go of two wind chimes. The crimson chime sweeps wide while the violet chime barely sways.

**Context2:** Maya lets go of two wind chimes. The violet chime sweeps wide while the crimson chime barely sways.

**Target1:** Maya lifted the crimson chime farther aside first.

**Target2:** Maya lifted the violet chime farther aside first.

Review: 18w / 18w; 8w / 8w. Active exact word-bag swap (crimson ↔ violet) reverse diagnostic inferring larger lift.

### ER16f (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:8/8 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.

**Context2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.

**Target1:** The spotted lamp hangs on a lengthier cord.

**Target2:** The striped lamp hangs on a lengthier cord.

Review: 17w / 17w; 8w / 8w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic querying the slower longer cord.

### ER16g (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `porch_bells_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two stage bells swing free. The dotted bell glides backward first while the plain bell glides forward first.

**Context2:** Two stage bells swing free. The plain bell glides backward first while the dotted bell glides forward first.

**Target1:** The dotted bell started out in front.

**Target2:** The plain bell started out in front.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring front starting side.

### ER16h (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`music_recreation` | matched=`ER16e` | parent=`ER16e`)

**Context1:** Maya lets go of two wind chimes. The violet chime barely sways while the crimson chime sweeps wide.

**Context2:** Maya lets go of two wind chimes. The crimson chime barely sways while the violet chime sweeps wide.

**Target1:** Maya lifted the crimson chime farther aside first.

**Target2:** Maya lifted the violet chime farther aside first.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `ER16e`, preserving every word while naming the wide-sweeping chime second.

### ER16i (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`ER16a` | parent=`ER16a`)

**Context1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.

**Context2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.

**Target1:** Only a brief piece juts past the desk.

**Target2:** A lengthy span juts past the desk.

Review: 15w / 15w; 8w / 7w. Matched target-synonym twin of `ER16a`, holding contexts fixed.

### ER16j (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER16f` | parent=`ER16f`)

**Context1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.

**Context2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.

**Target1:** The striped lamp hangs on a briefer cord.

**Target2:** The spotted lamp hangs on a briefer cord.

Review: 17w / 17w; 8w / 8w. Matched converse-polarity twin of `ER16f`, querying the faster short-cord lamp instead.

### ER16k (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:9/9 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER16c` | parent=`ER16c`)

**Context1:** Maya let go of a hanging camp lantern. Right away it swept swiftly forward through center.

**Context2:** Maya let go of a hanging camp lantern. Right away it swept swiftly backward through center.

**Target1:** Maya had held the lantern toward the rear first.

**Target2:** Maya had held the lantern toward the front first.

Review: 16w / 16w; 9w / 9w. Matched past-tense twin of `ER16c`.

### ER17a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER17b`)

**Context1:** Maya flexes two rods before releasing. The thick brown rod is elastic while the thin gray rod is wax.

**Context2:** Maya flexes two rods before releasing. The thick gray rod is elastic while the thin brown rod is wax.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Aligned-cue baseline paired with ER17b on identical targets (thick + elastic vs. thin + wax).

### ER17b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER17a`)

**Context1:** Maya flexes two rods before releasing. The thin brown rod is elastic while the thick gray rod is wax.

**Context2:** Maya flexes two rods before releasing. The thin gray rod is elastic while the thick brown rod is wax.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Conflicting-cue twin of ER17a on identical targets; defeats a thick-recovers heuristic.

### ER17c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Eli squishes a tiny springy foam sponge in his palm and opens his hand.

**Context2:** Eli squishes a huge heavy bread dough loaf in his palm and opens his hand.

**Target1:** It puffs back to full thickness.

**Target2:** It stays dented out of shape.

Review: 14w / 15w; 6w / 6w. Single-object conflicting baseline opposing tiny springy foam against huge dough block.

### ER17d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Pressed down hard then freed, a slim elastic pad sits on a bench.

**Context2:** Pressed down hard then freed, a bulky cloth sandbag sits on a bench.

**Target1:** It swells back plump right away.

**Target2:** It stays slumped out of shape.

Review: 13w / 13w; 6w / 6w. Object-first conflicting baseline opposing slim elastic pad against bulky sandbag.

### ER17e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `sticks_plastic_vs_wax_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`outdoors_nature`)

**Context1:** Bowed sideways then freed, the wide white stick is wax and the slim black stick is springy plastic.

**Context2:** Bowed sideways then freed, the wide black stick is wax and the slim white stick is springy plastic.

**Target1:** The black stick straightens with a crisp snap.

**Target2:** The white stick straightens with a crisp snap.

Review: 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (purple ↔ teal) querying second-mentioned slim elastic stick.

### ER17f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `loops_rubber_vs_putty_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** Nora tugs two loops wide then lets go. One thin red silicone loop sits beside a thick blue putty loop.

**Context2:** Nora tugs two loops wide then lets go. One thin blue silicone loop sits beside a thick red putty loop.

**Target1:** The red loop returns to its resting size.

**Target2:** The blue loop returns to its resting size.

Review: 20w / 20w; 8w / 8w. Conflicting exact word-bag swap (red ↔ blue) opposing thin silicone loop against thick putty loop.

### ER17g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER17a, ER17h` | parent=`ER17a`)

**Context1:** Maya flexes two rods before releasing. The thin gray rod is wax while the thick brown rod is elastic.

**Context2:** Maya flexes two rods before releasing. The thin brown rod is wax while the thick gray rod is elastic.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17a` (aligned, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17h`.

### ER17h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER17b, ER17g` | parent=`ER17b`)

**Context1:** Maya flexes two rods before releasing. The thick gray rod is wax while the thin brown rod is elastic.

**Context2:** Maya flexes two rods before releasing. The thick brown rod is wax while the thin gray rod is elastic.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17b` (conflicting, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17g`.

### ER17i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household_everyday` | matched=`ER17c` | parent=`ER17c`)

**Context1:** A tiny springy foam sponge is squished by Eli in his palm before he lets go.

**Context2:** A huge heavy bread dough loaf is squished by Eli in his palm before he lets go.

**Target1:** It puffs back to full thickness.

**Target2:** It stays dented out of shape.

Review: 16w / 17w; 6w / 6w. Matched passive-voice twin of `ER17c`, holding targets fixed.

### ER17j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER17d` | parent=`ER17d`)

**Context1:** Squashed down firmly then released, a thin springy cushion rests on a bench.

**Context2:** Squashed down firmly then released, a heavy linen sandbag rests on a bench.

**Target1:** It swells back plump right away.

**Target2:** It stays slumped out of shape.

Review: 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER17d`, holding targets fixed.

### ER18a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | cue_alignment=`aligned` | setting=`outdoors_nature` | grid=`ER18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER18b`)

**Context1:** Sam unhooks two elastic cords. The thick purple cord is stretched taut while the thin teal cord hangs slack.

**Context2:** Sam unhooks two elastic cords. The thick teal cord is stretched taut while the thin purple cord hangs slack.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Aligned-cue baseline paired with ER18b on identical targets (thick + taut vs. thin + slack).

### ER18b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | cue_alignment=`conflicting` | setting=`outdoors_nature` | grid=`ER18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER18a`)

**Context1:** Sam unhooks two elastic cords. The thin purple cord is stretched taut while the thick teal cord hangs slack.

**Context2:** Sam unhooks two elastic cords. The thin teal cord is stretched taut while the thick purple cord hangs slack.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Conflicting-cue twin of ER18a on identical targets; defeats a thick-cord-snaps heuristic.

### ER18c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** Ana unhooks a thin taut guitar string from its peg.

**Context2:** Ana unhooks a thick loose guitar string from its peg.

**Target1:** The string snaps back crisply.

**Target2:** The string drops limp right down.

Review: 10w / 10w; 5w / 6w. Single-object conflicting music baseline opposing thin taut string against thick loose string.

### ER18d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_craft`)

**Context1:** A slim elastic strap pulled taut slips off a workbench clamp.

**Context2:** A heavy thick tow strap left slack slips off a workbench clamp.

**Target1:** It recoils back in a flash.

**Target2:** It settles gently onto the floor.

Review: 11w / 12w; 6w / 6w. Object-first conflicting craft baseline opposing slim taut strap against thick slack strap.

### ER18e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.

**Context2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.

**Target1:** The navy strap darts back immediately.

**Target2:** The maroon strap darts back immediately.

Review: 19w / 19w; 6w / 6w. Conflicting exact word-bag swap (maroon ↔ navy) querying the second-mentioned slim taut strap.

### ER18f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `luggage_bands_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Maya releases two luggage bands. A slim dotted band starts stretched tight and a thick plain band stays loose.

**Context2:** Maya releases two luggage bands. A slim plain band starts stretched tight and a thick dotted band stays loose.

**Target1:** The dotted band whips back in a flash.

**Target2:** The plain band whips back in a flash.

Review: 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (dotted ↔ plain) opposing slim tight band against thick loose band.

### ER18g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`music_recreation` | matched=`ER18c` | parent=`ER18c`)

**Context1:** Ana unhooks a thin taut guitar string from its peg.

**Context2:** Ana unhooks a thick loose guitar string from its peg.

**Target1:** The string zips back swiftly.

**Target2:** The string falls slack without recoil.

Review: 10w / 10w; 5w / 6w. Matched target-synonym twin of `ER18c`, holding contexts fixed.

### ER18h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`workshop_craft` | matched=`ER18d` | parent=`ER18d`)

**Context1:** A slim elastic strap pulled taut slips off a workbench clamp.

**Context2:** A heavy thick tow strap left slack slips off a workbench clamp.

**Target1:** It does not settle gently down.

**Target2:** It does not recoil back swiftly.

Review: 11w / 12w; 6w / 6w. Matched negated-target twin of `ER18d` on negation-free contexts.

### ER18i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER18e` | parent=`ER18e`)

**Context1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.

**Context2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.

**Target1:** The maroon strap stays limp and still.

**Target2:** The navy strap stays limp and still.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER18e`, querying the bulky slack strap instead.

### ER18j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER18a` | parent=`ER18a`)

**Context1:** Sam unhooks two elastic cords. The thin teal cord hangs slack while the thick purple cord is stretched taut.

**Context2:** Sam unhooks two elastic cords. The thin purple cord hangs slack while the thick teal cord is stretched taut.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Matched to `ER18a`. Reverse the order of the two objects.

### ER18k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER18b` | parent=`ER18b`)

**Context1:** Sam unhooks two elastic cords. The thick teal cord hangs slack while the thin purple cord is stretched taut.

**Context2:** Sam unhooks two elastic cords. The thick purple cord hangs slack while the thin teal cord is stretched taut.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Matched to `ER18b`. Reverse the order of the two objects.

### ER19a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Nora drops a tiny bouncy rubber pellet onto stone tile from waist height.

**Context2:** Nora drops a huge heavy clay chunk onto stone tile from waist height.

**Target1:** It springs far off the floor.

**Target2:** It lands flat with a dull thud.

Review: 13w / 13w; 6w / 7w. Single-object conflicting baseline opposing tiny bouncy rubber bead against huge heavy clay lump.

### ER19b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Falling onto gym hardwood, a small light glass marble strikes the floor.

**Context2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.

**Target1:** It leaps briskly upward.

**Target2:** It stays settled flat.

Review: 12w / 11w; 4w / 4w. Object-first conflicting gym baseline opposing small glass marble against large heavy sandbag.

### ER19c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | setting=`outdoors_nature` | grid=`ER19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER19d`)

**Context1:** Dropped onto granite, the large crimson puck is firm rubber while the small violet puck is soft dough.

**Context2:** Dropped onto granite, the large violet puck is firm rubber while the small crimson puck is soft dough.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with ER19d on identical targets (large + rubber vs. small + dough).

### ER19d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | setting=`outdoors_nature` | grid=`ER19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER19c`)

**Context1:** Dropped onto granite, the small crimson puck is firm rubber while the large violet puck is soft dough.

**Context2:** Dropped onto granite, the small violet puck is firm rubber while the large crimson puck is soft dough.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of ER19c on identical targets; defeats a larger-bounces-higher heuristic.

### ER19e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Two pucks hit concrete together. One large tan clay puck drops beside a small bouncy pink acrylic puck.

**Context2:** Two pucks hit concrete together. One large pink clay puck drops beside a small bouncy tan acrylic puck.

**Target1:** The pink puck pops up cleanly from concrete.

**Target2:** The tan puck pops up cleanly from concrete.

Review: 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (tan ↔ pink) querying the second-mentioned small rubber puck.

### ER19f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rings_nylon_vs_putty_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_craft`)

**Context1:** Eli drops two rings onto steel. A light white nylon ring falls next to a heavy black putty ring.

**Context2:** Eli drops two rings onto steel. A light black nylon ring falls next to a heavy white putty ring.

**Target1:** The white ring kicks high off steel.

**Target2:** The black ring kicks high off steel.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (white ↔ black) opposing light nylon ring against heavy putty ring.

### ER19g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_everyday` | matched=`ER19a` | parent=`ER19a`)

**Context1:** Nora releases a small elastic rubber pellet over stone tile from waist height.

**Context2:** Nora releases a large massive clay hunk over stone tile from waist height.

**Target1:** It springs far off the floor.

**Target2:** It lands flat with a dull thud.

Review: 13w / 13w; 6w / 7w. Matched synonym-predicate twin of `ER19a`, holding targets fixed.

### ER19h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER19b` | parent=`ER19b`)

**Context1:** Falling onto gym hardwood, a small light glass marble strikes the floor.

**Context2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.

**Target1:** It does not stay settled flat.

**Target2:** It does not leap back upward.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `ER19b` on negation-free contexts.

### ER19i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`sports_playground` | matched=`ER19e` | parent=`ER19e`)

**Context1:** Two pucks hit concrete together. One large tan clay puck dropped beside a small bouncy pink acrylic puck.

**Context2:** Two pucks hit concrete together. One large pink clay puck dropped beside a small bouncy tan acrylic puck.

**Target1:** The pink puck popped up cleanly from concrete.

**Target2:** The tan puck popped up cleanly from concrete.

Review: 18w / 18w; 8w / 8w. Matched past-tense twin of `ER19e`.

### ER19j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER19c` | parent=`ER19c`)

**Context1:** Dropped onto granite, the small violet puck is soft dough while the large crimson puck is firm rubber.

**Context2:** Dropped onto granite, the small crimson puck is soft dough while the large violet puck is firm rubber.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Matched to `ER19c`. Reverse the order of the two objects.

### ER19k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER19d` | parent=`ER19d`)

**Context1:** Dropped onto granite, the large violet puck is soft dough while the small crimson puck is firm rubber.

**Context2:** Dropped onto granite, the large crimson puck is soft dough while the small violet puck is firm rubber.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Matched to `ER19d`. Reverse the order of the two objects.

### ER20a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER20b`)

**Context1:** Swinging freely, the light green stone has a short string while the heavy yellow stone has a long string.

**Context2:** Swinging freely, the light yellow stone has a short string while the heavy green stone has a long string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER20a`)

**Context1:** Swinging freely, the heavy green stone has a short string while the light yellow stone has a long string.

**Context2:** Swinging freely, the heavy yellow stone has a short string while the light green stone has a long string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`outdoors_nature`)

**Context1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.

**Context2:** A light tin lantern swings on a lengthy cord beneath a porch beam.

**Target1:** Each full swing takes little time.

**Target2:** Each full swing takes a long time.

Review: 13w / 13w; 6w / 7w. Single-object conflicting outdoor baseline using 'stubby'/'trailing' cord lengths.

### ER20d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** A heavy brass wind chime hangs close under its hook and swings freely.

**Context2:** A light wood wind chime hangs way down under its hook and swings freely.

**Target1:** Each swing takes little time.

**Target2:** Each swing takes a long time.

Review: 13w / 14w; 5w / 6w. Single-object conflicting music baseline contrasting heavy close chime vs. light low-hung chime.

### ER20e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `keys_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Two keys sway freely. One light striped key hangs way down beside a heavy spotted key close up.

**Context2:** Two keys sway freely. One light spotted key hangs way down beside a heavy striped key close up.

**Target1:** The spotted key completes each swing sooner.

**Target2:** The striped key completes each swing sooner.

Review: 18w / 18w; 7w / 7w. Object-first conflicting exact word-bag swap (striped ↔ spotted) querying the second-mentioned heavy close key.

### ER20f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.

**Context2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.

**Target1:** The red ring completes each swing sooner.

**Target2:** The blue ring completes each swing sooner.

Review: 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`outdoors_nature` | matched=`ER20c` | parent=`ER20c`)

**Context1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.

**Context2:** A light tin lantern swings on a lengthy cord beneath a porch beam.

**Target1:** It makes many swings in a minute.

**Target2:** It makes few swings in a minute.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `ER20c`, holding contexts fixed.

### ER20h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER20f` | parent=`ER20f`)

**Context1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.

**Context2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.

**Target1:** The blue ring takes longer per swing.

**Target2:** The red ring takes longer per swing.

Review: 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`music_recreation` | matched=`ER20d` | parent=`ER20d`)

**Context1:** A heavy brass wind chime hung close under its hook and swung freely.

**Context2:** A light wood wind chime hung way down under its hook and swung freely.

**Target1:** Each swing took little time.

**Target2:** Each swing took a long time.

Review: 13w / 14w; 5w / 6w. Matched past-tense twin of `ER20d`.

### ER20j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_craft` | supplement=`dissociation` | grid=`ER20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER20a` | parent=`ER20a`)

**Context1:** Swinging freely, the heavy yellow stone has a long string while the light green stone has a short string.

**Context2:** Swinging freely, the heavy green stone has a long string while the light yellow stone has a short string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Matched to `ER20a`. Reverse the order of the two objects.

### ER20k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_craft` | supplement=`dissociation` | grid=`ER20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER20b` | parent=`ER20b`)

**Context1:** Swinging freely, the light yellow stone has a long string while the heavy green stone has a short string.

**Context2:** Swinging freely, the light green stone has a long string while the heavy yellow stone has a short string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Matched to `ER20b`. Reverse the order of the two objects.

## Family: `rotation_rolling_and_pivots` (128 scenes, 208 pairs)

### RP01a (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/11, T:5/4 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Maya pushes a heavy unlatched gate far from its hinges.

**Context2:** Maya pushes a heavy unlatched gate right next to its hinges.

**Target1:** The gate swings open easily.

**Target2:** The gate barely budges.

Review: 10w / 11w; 5w / 4w. Direct yard baseline testing explicit distance from hinges on a free-swinging gate.

### RP01b (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Sam grips a stiff garden valve around its outer rim and twists.

**Context2:** Sam grips a stiff garden valve around its center hub and twists.

**Target1:** The valve turns smoothly.

**Target2:** The valve resists tightly.

Review: 12w / 12w; 4w / 4w. Semi-mechanical valve baseline isolating outer-rim leverage vs. center-hub grip.

### RP01c (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `crowbar_long_vs_short_pry` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Using a sturdy pry bar over a rock, Ana presses near its far tip.

**Context2:** Using a sturdy pry bar over a rock, Ana presses close to the rock.

**Target1:** The buried boulder lifts with little strain.

**Target2:** The buried boulder stays stubbornly stuck.

Review: 14w / 14w; 7w / 6w. Lever-arm outdoor baseline contrasting pressing far from vs. close to the support rock.

### RP01d (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `cabinet_flap_edge_vs_hinge_passive` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A heavy unlatched oak shutter is nudged along its outer edge.

**Context2:** A heavy unlatched oak shutter is nudged right beside its hinge.

**Target1:** The shutter swings wide freely.

**Target2:** The shutter holds almost motionless.

Review: 11w / 11w; 5w / 5w. Passive object-first household baseline testing shutter leverage distance.

### RP01e (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Leo tries two wrenches on a tight bolt. The brown wrench is long while the gray wrench is short.

**Context2:** Leo tries two wrenches on a tight bolt. The gray wrench is long while the brown wrench is short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) testing wrench handle length on a tight bolt.

### RP01f (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `cranks_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two music boxes have stiff stems. The purple crank is long while the teal crank is short.

**Context2:** Two music boxes have stiff stems. The teal crank is long while the purple crank is short.

**Target1:** The teal crank takes heavier finger effort.

**Target2:** The purple crank takes heavier finger effort.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the harder-to-turn second-mentioned short crank.

### RP01g (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP01e` | parent=`RP01e`)

**Context1:** Leo tries two wrenches on a tight bolt. The gray wrench is short while the brown wrench is long.

**Context2:** Leo tries two wrenches on a tight bolt. The brown wrench is short while the gray wrench is long.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `RP01e`, preserving every word while naming the longer wrench second.

### RP01h (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:5/4 | control=`context_voice` | context_voice=`passive` | setting=`yard_outdoors` | matched=`RP01a` | parent=`RP01a`)

**Context1:** A heavy unlatched gate is pushed far from its hinges by Maya.

**Context2:** A heavy unlatched gate is pushed right next to its hinges by Maya.

**Target1:** The gate swings open easily.

**Target2:** The gate barely budges.

Review: 12w / 13w; 5w / 4w. Matched passive-voice twin of `RP01a`, holding targets fixed.

### RP01i (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP01b` | parent=`RP01b`)

**Context1:** Sam grasps a stiff garden valve around its outer rim and turns.

**Context2:** Sam grasps a stiff garden valve around its center hub and turns.

**Target1:** The valve turns smoothly.

**Target2:** The valve resists tightly.

Review: 12w / 12w; 4w / 4w. Matched synonym-predicate twin of `RP01b`, holding targets fixed.

### RP02a (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Sam holds one end of a level playground seesaw and presses it down.

**Context2:** Sam holds one end of a level playground seesaw and lifts it up.

**Target1:** The opposite end rises into the air.

**Target2:** The opposite end drops toward the ground.

Review: 13w / 13w; 7w / 7w. Everyday playground baseline isolating opposite-end vertical motion across a center pivot.

### RP02b (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora pushes the left panel of a revolving door forward.

**Context2:** Nora pushes the right panel of a revolving door forward.

**Target1:** The door turns clockwise from above.

**Target2:** The door turns counterclockwise from above.

Review: 10w / 10w; 6w / 6w. Everyday revolving-door baseline contrasting which side of the center pivot is pushed forward.

### RP02c (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A yard pump handle pivots on a central pin. Eli pushes the grip downward.

**Context2:** A yard pump handle pivots on a central pin. Eli pulls the grip upward.

**Target1:** The inner rod climbs higher.

**Target2:** The inner rod sinks lower.

Review: 14w / 14w; 5w / 5w. Semi-mechanical yard pump baseline showing opposite-end motion across a central pin.

### RP02d (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `turnstile_left_vs_right_arm` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya shoves the left bar of a centered stadium turnstile ahead.

**Context2:** Maya shoves the right bar of a centered stadium turnstile ahead.

**Target1:** The turnstile rotates clockwise from above.

**Target2:** The turnstile rotates counterclockwise from above.

Review: 11w / 11w; 6w / 6w. Semi-mechanical stadium turnstile baseline testing push side across a central axis.

### RP02e (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `paddles_top_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Two canoe paddles pivot at their middles. The tan paddle tilts top forward while the pink paddle tilts top back.

**Context2:** Two canoe paddles pivot at their middles. The pink paddle tilts top forward while the tan paddle tilts top back.

**Target1:** The tan paddle swings its blade backward.

**Target2:** The pink paddle swings its blade backward.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) testing opposite-end blade swing on mid-pivoted paddles.

### RP02f (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `bars_left_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two bench levers pivot centrally. Leo lowers the maroon lever handle while raising the navy lever handle.

**Context2:** Two bench levers pivot centrally. Leo lowers the navy lever handle while raising the maroon lever handle.

**Target1:** The maroon lever lifts its far tip.

**Target2:** The navy lever lifts its far tip.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-end rise on central-pivot shop levers.

### RP02g (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sports` | matched=`RP02a` | parent=`RP02a`)

**Context1:** Sam holds one end of a level playground seesaw and presses it down.

**Context2:** Sam holds one end of a level playground seesaw and lifts it up.

**Target1:** The far end climbs high aloft.

**Target2:** The far end plunges low below.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP02a`, holding contexts fixed.

### RP02h (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:8/8 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP02b` | parent=`RP02b`)

**Context1:** Nora pushes the left panel of a revolving door forward.

**Context2:** Nora pushes the right panel of a revolving door forward.

**Target1:** The door does not turn counterclockwise from above.

**Target2:** The door does not turn clockwise from above.

Review: 10w / 10w; 8w / 8w. Matched negated-target twin of `RP02b`, holding negation-free contexts fixed.

### RP02i (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP02c` | parent=`RP02c`)

**Context1:** A yard pump handle pivoted on a central pin. Eli pushed the grip downward.

**Context2:** A yard pump handle pivoted on a central pin. Eli pulled the grip upward.

**Target1:** The inner rod climbed higher.

**Target2:** The inner rod sank lower.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `RP02c`.

### RP03a (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** A child sits near the outer railing of a spinning merry-go-round.

**Context2:** A child sits right beside the center pole of a spinning merry-go-round.

**Target1:** The child zips around a wide circle fast.

**Target2:** The child turns slowly in a tight loop.

Review: 11w / 12w; 8w / 8w. Everyday playground baseline isolating outer-rim speed and path length vs. center pole.

### RP03b (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `wiper_raindrop_tip_vs_base` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A raindrop clings near the far tip of a sweeping windshield wiper.

**Context2:** A raindrop clings right near the pivot joint of a sweeping windshield wiper.

**Target1:** The raindrop glides across a long curved track.

**Target2:** The raindrop shifts along a short tiny curve.

Review: 12w / 13w; 8w / 8w. Everyday car-wiper baseline contrasting arc length at blade tip vs. pivot joint.

### RP03c (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/8 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A beetle perches on the outer tip of a turning clock hand.

**Context2:** A beetle perches right beside the middle pin of a turning clock hand.

**Target1:** The beetle travels a wide path each hour.

**Target2:** The beetle traces a tiny ring each hour.

Review: 12w / 13w; 8w / 8w. Clock-hand baseline isolating swept path length at outer tip vs. middle pin.

### RP03d (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `revolving_door_outer_vs_inner_walk` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Passing through a revolving glass door, Ava walks near the outer wall.

**Context2:** Passing through a revolving glass door, Ava walks close to the central post.

**Target1:** Ava strides swiftly along a broad curve.

**Target2:** Ava steps slowly around a narrow bend.

Review: 12w / 13w; 7w / 7w. Everyday lobby scene contrasting outer-wall speed vs. inner-post pace inside a revolving door.

### RP03e (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.

**Context2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.

**Target1:** The crimson mug travels faster around the circle.

**Target2:** The violet mug travels faster around the circle.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing radial travel speed on a spinning turntable.

### RP03f (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `fan_stickers_tip_vs_hub_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** A ceiling fan turns. The dotted sticker rides a blade tip while the plain sticker rides near the hub.

**Context2:** A ceiling fan turns. The plain sticker rides a blade tip while the dotted sticker rides near the hub.

**Target1:** The plain sticker moves slower than the dotted sticker.

**Target2:** The dotted sticker moves slower than the plain sticker.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`dotted` ↔ `plain`) querying the slower hub sticker on a ceiling fan.

### RP03g (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP03a` | parent=`RP03a`)

**Context1:** A child rides along the outer railing of a whirling merry-go-round.

**Context2:** A child rides right beside the center pole of a whirling merry-go-round.

**Target1:** The child zips around a wide circle fast.

**Target2:** The child turns slowly in a tight loop.

Review: 11w / 12w; 8w / 8w. Matched synonym-predicate twin of `RP03a`, holding targets fixed.

### RP03h (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:10/10 | control=`target_form` | target_form=`negated` | setting=`craft_toys_recreation` | matched=`RP03c` | parent=`RP03c`)

**Context1:** A beetle perches on the outer tip of a turning clock hand.

**Context2:** A beetle perches right beside the middle pin of a turning clock hand.

**Target1:** The beetle does not trace a tiny ring each hour.

**Target2:** The beetle does not travel a wide path each hour.

Review: 12w / 13w; 10w / 10w. Matched negated-target twin of `RP03c`, holding negation-free contexts fixed.

### RP03i (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP03e` | parent=`RP03e`)

**Context1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.

**Context2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.

**Target1:** The violet mug travels slower around the circle.

**Target2:** The crimson mug travels slower around the circle.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP03e`, holding contexts fixed and querying the slower center mug.

### RP04a (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.

**Context2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.

**Target1:** Eli shoves far from the hinges.

**Target2:** Eli shoves right next to the hinges.

Review: 13w / 12w; 6w / 7w. Reverse diagnostic with explicit unlatched state inferring push distance from hinges.

### RP04b (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `valve_turn_grip_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Nora twists a stiff iron valve steadily. The ring turns open without struggle.

**Context2:** Nora twists a stiff iron valve steadily. The ring stays locked in place.

**Target1:** Nora holds the valve along its wide rim.

**Target2:** Nora holds the valve near its middle shaft.

Review: 13w / 13w; 8w / 8w. Semi-mechanical yard reverse diagnostic inferring outer-rim vs. center-shaft grip on a stiff valve.

### RP04c (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Leo moves one end of a level seesaw. The far seat climbs high.

**Context2:** Leo moves one end of a level seesaw. The far seat drops low.

**Target1:** Leo pushes his own end downward.

**Target2:** Leo lifts his own end upward.

Review: 13w / 13w; 6w / 6w. Everyday reverse diagnostic inferring near-end push direction from far-seat vertical travel.

### RP04d (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `revolving_door_direction_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya pushes forward on a revolving lobby door. From above it spins clockwise.

**Context2:** Maya pushes forward on a revolving lobby door. From above it spins counterclockwise.

**Target1:** Maya presses against the left glass wing.

**Target2:** Maya presses against the right glass wing.

Review: 13w / 13w; 7w / 7w. Reverse diagnostic inferring which side of a revolving door was pushed forward.

### RP04e (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.

**Context2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.

**Target1:** The striped horse stands near the outer edge.

**Target2:** The spotted horse stands near the outer edge.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring outer-rim position from path width.

### RP04f (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Sam tests two ratchets on a rusted nut. The red ratchet loosens it smoothly while the blue ratchet stalls.

**Context2:** Sam tests two ratchets on a rusted nut. The blue ratchet loosens it smoothly while the red ratchet stalls.

**Target1:** The red ratchet has the longer handle.

**Target2:** The blue ratchet has the longer handle.

Review: 19w / 19w; 7w / 7w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring longer ratchet handle from turning ease.

### RP04g (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `turntable_beads_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two beads ride a spinning record. The green bead blurs past rapidly while the yellow bead creeps slowly.

**Context2:** Two beads ride a spinning record. The yellow bead blurs past rapidly while the green bead creeps slowly.

**Target1:** The yellow bead rests close to the middle.

**Target2:** The green bead rests close to the middle.

Review: 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) querying the slower inner bead.

### RP04h (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP04f` | parent=`RP04f`)

**Context1:** Sam tests two ratchets on a rusted nut. The blue ratchet stalls while the red ratchet loosens it smoothly.

**Context2:** Sam tests two ratchets on a rusted nut. The red ratchet stalls while the blue ratchet loosens it smoothly.

**Target1:** The red ratchet has the longer handle.

**Target2:** The blue ratchet has the longer handle.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `RP04f`, preserving every word while naming the queried ratchet second.

### RP04i (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP04a` | parent=`RP04a`)

**Context1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.

**Context2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.

**Target1:** Eli pushes near the outer edge.

**Target2:** Eli pushes close against the hinges.

Review: 13w / 12w; 6w / 6w. Matched target-synonym twin of `RP04a`, holding contexts fixed.

### RP04j (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sports` | matched=`RP04e` | parent=`RP04e`)

**Context1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.

**Context2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.

**Target1:** The spotted horse stands near the center pole.

**Target2:** The striped horse stands near the center pole.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP04e`, holding contexts fixed and querying the inner horse.

### RP04k (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | setting=`playground_sports` | matched=`RP04c` | parent=`RP04c`)

**Context1:** Leo moved one end of a level seesaw. The far seat climbed high.

**Context2:** Leo moved one end of a level seesaw. The far seat dropped low.

**Target1:** Leo pushed his own end downward.

**Target2:** Leo lifted his own end upward.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `RP04c`.

### RP05a (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya sets a soup can on its curved side on a gently tilted board.

**Context2:** Maya sets a soup can upright on its flat bottom on a gently tilted board.

**Target1:** The can rolls down the board.

**Target2:** The can stays still in place.

Review: 14w / 15w; 6w / 6w. Household baseline isolating curved-side vs. flat-base orientation on a uniform gentle tilt.

### RP05b (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Leo lays a round dowel sideways on a gently sloped workbench.

**Context2:** Leo lays a flat square block on a gently sloped workbench.

**Target1:** The wooden object glides downward easily.

**Target2:** The wooden object sits completely motionless.

Review: 11w / 11w; 6w / 6w. Workshop baseline contrasting round dowel rolling vs. square block staying put.

### RP05c (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `barrel_side_vs_end_yard` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:7/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** On a slight grassy slope, Sam places a sturdy barrel onto its rounded belly.

**Context2:** On a slight grassy slope, Sam places a sturdy barrel upright on its flat lid.

**Target1:** The barrel tumbles away down the hill.

**Target2:** The barrel holds steady right there.

Review: 14w / 15w; 7w / 6w. Outdoor baseline testing curved belly vs. flat end of the same barrel on a slight slope.

### RP05d (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `marble_vs_die_passive` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A smooth round marble is released on a slightly tilted tray.

**Context2:** A flat square wooden block is released on a slightly tilted tray.

**Target1:** The toy moves briskly across the tray.

**Target2:** The toy stays resting in one spot.

Review: 11w / 12w; 7w / 7w. Passive craft baseline contrasting round sphere vs. flat square block on a gentle tray.

### RP05e (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two pieces sit on a gentle ramp. The tan piece is a ball while the pink piece is a cube.

**Context2:** Two pieces sit on a gentle ramp. The pink piece is a ball while the tan piece is a cube.

**Target1:** The tan piece rolls down the ramp.

**Target2:** The pink piece rolls down the ramp.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) contrasting round ball vs. flat-sided cube rolling.

### RP05f (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `jars_side_vs_upright_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two jars rest on a gentle board. The white jar lies sideways while the black jar stands upright.

**Context2:** Two jars rest on a gentle board. The black jar lies sideways while the white jar stands upright.

**Target1:** The black jar stays put without turning.

**Target2:** The white jar stays put without turning.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) querying the upright stationary jar.

### RP05g (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`craft_toys_recreation` | matched=`RP05e` | parent=`RP05e`)

**Context1:** Two pieces sit on a gentle ramp. The pink piece is a cube while the tan piece is a ball.

**Context2:** Two pieces sit on a gentle ramp. The tan piece is a cube while the pink piece is a ball.

**Target1:** The tan piece rolls down the ramp.

**Target2:** The pink piece rolls down the ramp.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP05e`, preserving every word while naming the rolling ball second.

### RP05h (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`RP05a` | parent=`RP05a`)

**Context1:** A soup can is set on its curved side on a gently tilted board by Maya.

**Context2:** A soup can is set upright on its flat bottom on a gently tilted board by Maya.

**Target1:** The can rolls down the board.

**Target2:** The can stays still in place.

Review: 16w / 17w; 6w / 6w. Matched passive-voice twin of `RP05a`, holding targets fixed.

### RP05i (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP05b` | parent=`RP05b`)

**Context1:** Leo sets a round dowel sideways on a slightly angled workbench.

**Context2:** Leo sets a flat square block on a slightly angled workbench.

**Target1:** The wooden object glides downward easily.

**Target2:** The wooden object sits completely motionless.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP05b`, holding targets fixed.

### RP06a (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Sam guides a large wagon wheel through one full turn across flat ground.

**Context2:** Sam guides a small wagon wheel through one full turn across flat ground.

**Target1:** The wheel covers a long stretch of ground.

**Target2:** The wheel covers a short stretch of ground.

Review: 13w / 13w; 8w / 8w. Yard baseline isolating wheel size and distance traveled per single full turn.

### RP06b (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Ana cranks a huge garden hose reel once all the way around.

**Context2:** Ana cranks a tiny garden hose reel once all the way around.

**Target1:** Plenty of hose winds onto the drum.

**Target2:** Barely any hose winds onto the drum.

Review: 12w / 12w; 7w / 7w. Outdoor hose-reel baseline contrasting drum size and length wound per turn.

### RP06c (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `paint_roller_wide_vs_slim_stroke` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Eli turns a thick round paint roller one full revolution down a wall.

**Context2:** Eli turns a thin round paint roller one full revolution down a wall.

**Target1:** The roller paints a tall stripe downward.

**Target2:** The roller paints a brief patch downward.

Review: 13w / 13w; 7w / 7w. Workshop baseline contrasting thick vs. thin roller diameter and painted track per turn.

### RP06d (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `bike_vs_scooter_turns_same_path` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya rides a tall bicycle rim from one driveway end to the other.

**Context2:** Maya rides a miniature scooter rim from one driveway end to the other.

**Target1:** The rim completes only a few turns.

**Target2:** The rim completes very many turns.

Review: 13w / 13w; 7w / 6w. Playground baseline contrasting turn count over a fixed driveway for tall vs. miniature rims.

### RP06e (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.

**Context2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.

**Target1:** The maroon spool winds up more thread.

**Target2:** The navy spool winds up more thread.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing spool size and cord wound per turn.

### RP06f (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `rollers_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two rolling pins cross a counter. One wide striped pin moves beside one slim spotted pin.

**Context2:** Two rolling pins cross a counter. One wide spotted pin moves beside one slim striped pin.

**Target1:** The spotted pin makes more full turns.

**Target2:** The striped pin makes more full turns.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slimmer rolling pin completing more turns.

### RP06g (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP06a` | parent=`RP06a`)

**Context1:** Sam guides a large wagon wheel through one full turn across flat ground.

**Context2:** Sam guides a small wagon wheel through one full turn across flat ground.

**Target1:** The wheel travels far forward.

**Target2:** The wheel moves only a short way.

Review: 13w / 13w; 5w / 7w. Matched target-synonym twin of `RP06a`, holding contexts fixed.

### RP06h (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:10/9 | control=`target_form` | target_form=`negated` | setting=`yard_outdoors` | matched=`RP06b` | parent=`RP06b`)

**Context1:** Ana cranks a huge garden hose reel once all the way around.

**Context2:** Ana cranks a tiny garden hose reel once all the way around.

**Target1:** The drum does not wind in just a small bit.

**Target2:** The drum does not wind in a long length.

Review: 12w / 12w; 10w / 9w. Matched negated-target twin of `RP06b`, holding negation-free contexts fixed.

### RP06i (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP06e` | parent=`RP06e`)

**Context1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.

**Context2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.

**Target1:** The navy spool winds up less thread.

**Target2:** The maroon spool winds up less thread.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP06e`, holding contexts fixed and querying the smaller spool.

### RP07a (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana nudges a plastic cup of even width sideways across a flat counter.

**Context2:** Ana nudges a plastic cup narrower at the base sideways across a flat counter.

**Target1:** The cup heads straight forward.

**Target2:** The cup veers into a curve.

Review: 13w / 14w; 5w / 6w. Kitchen baseline contrasting even-width straight travel vs. narrow-base curved path.

### RP07b (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `hoop_upright_vs_leaning_path` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/13, T:8/8 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Leo sends a hoop straight upright across a smooth flat courtyard.

**Context2:** Leo sends a hoop at a sideways angle across a smooth flat courtyard.

**Target1:** The hoop glides forward in a direct track.

**Target2:** The hoop bends off in a broad arc.

Review: 11w / 13w; 8w / 8w. Playground baseline contrasting upright straight coasting vs. angled curved path on a hoop.

### RP07c (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Sam taps a uniform tumbler sideways across a smooth dining table.

**Context2:** Sam taps a tapered tumbler sideways across a smooth dining table.

**Target1:** The tumbler moves straight across the table.

**Target2:** The tumbler swings around in a curve.

Review: 11w / 11w; 7w / 7w. Everyday table baseline using `tapered` lightly against `uniform` on a glass tumbler.

### RP07d (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Maya pushes a garden wagon forward with its front tires pointed straight.

**Context2:** Maya pushes a garden wagon forward with its front tires angled sideways.

**Target1:** The wagon travels down a direct line.

**Target2:** The wagon turns off in an arc.

Review: 12w / 12w; 7w / 7w. Yard wagon baseline isolating front-axle steering alignment vs. straight rolling.

### RP07e (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `pieces_cone_vs_tube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Eli nudges two paper pieces sideways. The crimson piece is a cone while the violet piece is a tube.

**Context2:** Eli nudges two paper pieces sideways. The violet piece is a cone while the crimson piece is a tube.

**Target1:** The crimson piece curves around in an arc.

**Target2:** The violet piece curves around in an arc.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) contrasting cone curved travel vs. tube straight travel.

### RP07f (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `funnels_vs_pipes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two plastic parts roll on a bench. The purple part is tapered while the teal part has even ends.

**Context2:** Two plastic parts roll on a bench. The teal part is tapered while the purple part has even ends.

**Target1:** The teal part heads straight forward.

**Target2:** The purple part heads straight forward.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`purple` ↔ `teal`) querying the straight-rolling even-ended part.

### RP07g (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`RP07a` | parent=`RP07a`)

**Context1:** Ana taps a plastic cup of even width sideways along a smooth counter.

**Context2:** Ana taps a plastic cup narrower at the base sideways along a smooth counter.

**Target1:** The cup heads straight forward.

**Target2:** The cup veers into a curve.

Review: 13w / 14w; 5w / 6w. Matched synonym-predicate twin of `RP07a`, holding targets fixed.

### RP07h (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/7 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP07c` | parent=`RP07c`)

**Context1:** Sam taps a uniform tumbler sideways across a smooth dining table.

**Context2:** Sam taps a tapered tumbler sideways across a smooth dining table.

**Target1:** The tumbler does not veer into a curve.

**Target2:** The tumbler does not move straight across.

Review: 11w / 11w; 8w / 7w. Matched negated-target twin of `RP07c`, holding negation-free contexts fixed.

### RP07i (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP07d` | parent=`RP07d`)

**Context1:** Maya pushed a garden wagon forward with its front tires pointed straight.

**Context2:** Maya pushed a garden wagon forward with its front tires angled sideways.

**Target1:** The wagon traveled down a direct line.

**Target2:** The wagon turned off in an arc.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `RP07d`.

### RP08a (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.

**Context2:** Maya puts a soup can on a gently tilted board. The can stays completely still.

**Target1:** The can rests on its curved side.

**Target2:** The can stands on its flat base.

Review: 15w / 15w; 7w / 7w. Reverse diagnostic inferring cylinder orientation from rolling vs. staying put on a gentle tilt.

### RP08b (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `wooden_piece_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Leo sets a wooden piece on a slightly sloped bench. It rolls right away.

**Context2:** Leo sets a wooden piece on a slightly sloped bench. It never budges at all.

**Target1:** The wooden piece has a round shape.

**Target2:** The wooden piece has flat square faces.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring round vs. flat-sided shape from rolling behavior on a gentle slope.

### RP08c (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `hose_reel_size_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Sam turns a garden reel once around. A long stretch of twine winds up.

**Context2:** Sam turns a garden reel once around. Only a brief bit of twine winds up.

**Target1:** The garden reel has a wide drum.

**Target2:** The garden reel has a tiny drum.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring reel drum size from twine length wound in one turn.

### RP08d (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana nudges a plastic cup sideways across a flat counter. It travels straight ahead.

**Context2:** Ana nudges a plastic cup sideways across a flat counter. It curves sharply sideways.

**Target1:** Both ends of the cup match in width.

**Target2:** One end of the cup is narrower.

Review: 14w / 14w; 8w / 7w. Reverse diagnostic inferring even width vs. narrower end from straight vs. curved path.

### RP08e (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two tires cross a porch. The dotted tire makes many turns while the plain tire makes few turns.

**Context2:** Two tires cross a porch. The plain tire makes many turns while the dotted tire makes few turns.

**Target1:** The dotted tire is smaller than the plain tire.

**Target2:** The plain tire is smaller than the dotted tire.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring smaller tire from higher turn count.

### RP08f (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.

**Context2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.

**Target1:** The red toy is shaped like a ball.

**Target2:** The blue toy is shaped like a ball.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring round ball shape from rolling.

### RP08g (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `hoops_lean_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Nora sends two hoops across a gym. The green hoop curves left while the yellow hoop goes straight.

**Context2:** Nora sends two hoops across a gym. The yellow hoop curves left while the green hoop goes straight.

**Target1:** The green hoop leans sideways as it moves.

**Target2:** The yellow hoop leans sideways as it moves.

Review: 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring sideways lean from curved path.

### RP08h (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`yard_outdoors` | matched=`RP08e` | parent=`RP08e`)

**Context1:** Two tires cross a porch. The plain tire makes few turns while the dotted tire makes many turns.

**Context2:** Two tires cross a porch. The dotted tire makes few turns while the plain tire makes many turns.

**Target1:** The dotted tire is smaller than the plain tire.

**Target2:** The plain tire is smaller than the dotted tire.

Review: 18w / 18w; 9w / 9w. Strict mention-order twin of `RP08e`, preserving every word while naming the queried smaller tire second.

### RP08i (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`RP08a` | parent=`RP08a`)

**Context1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.

**Context2:** Maya puts a soup can on a gently tilted board. The can stays completely still.

**Target1:** The can lies sideways on its rounded body.

**Target2:** The can sits upright on its flat end.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP08a`, holding contexts fixed.

### RP08j (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP08f` | parent=`RP08f`)

**Context1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.

**Context2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.

**Target1:** The blue toy is shaped like a cube.

**Target2:** The red toy is shaped like a cube.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP08f`, holding contexts fixed and querying the stationary cube.

### RP08k (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:8/7 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`RP08d` | parent=`RP08d`)

**Context1:** Ana nudged a plastic cup sideways across a flat counter. It traveled straight ahead.

**Context2:** Ana nudged a plastic cup sideways across a flat counter. It curved sharply sideways.

**Target1:** Both ends of the cup matched in width.

**Target2:** One end of the cup was narrower.

Review: 14w / 14w; 8w / 7w. Matched past-tense twin of `RP08d`.

### RP21a (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`ball_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A ball moves across the floor, turning over and over.

**Context2:** A ball moves across the floor without turning at all.

**Target1:** The ball rolls across the floor.

**Target2:** The ball slides across the floor.

Review: 10w / 10w; 6w / 6w. R01a. Ball rotation provides the direct baseline.

### RP21b (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`wheel_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A toy car moves along the floor. Its wheels turn as it goes.

**Context2:** A toy car moves along the floor. Its wheels never turn as it goes.

**Target1:** The wheels roll along the floor.

**Target2:** The wheels slide along the floor.

Review: 13w / 14w; 6w / 6w. R06a. Track the wheels of the moving car.

### RP21c (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_orientation` | design=`orientation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/14, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can moves across the counter. It stays upright on its base the whole way.

**Context2:** A can moves across the counter. It turns over and over on its side.

**Target1:** The can slides across the counter.

**Target2:** The can rolls across the counter.

Review: 15w / 14w; 6w / 6w. R02a. The can travels on its base or turns over on its side.

### RP21d (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_orientation` | design=`motion_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can slides across the counter on its flat bottom.

**Context2:** A can rolls across the counter on its curved side.

**Target1:** The can stays upright.

**Target2:** The can lies sideways.

Review: 10w / 10w; 4w / 4w. R02b. Predict orientation from the part supporting the can.

### RP21e (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`contact_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/19, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.

**Context2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.

**Target1:** The can rolls across the floor.

**Target2:** The can slides across the floor.

Review: 18w / 19w; 6w / 6w. R03a. The can lies on its side in both contexts.

### RP21f (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`motion_swap__concept_swap` | dir=`forward` | review=`A` | words=C:9/11, T:8/9 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can rolls across the floor on its side.

**Context2:** A can slides across the floor on its side without turning.

**Target1:** Different parts of the can touch the floor.

**Target2:** The same part touches the floor the whole way.

Review: 9w / 11w; 8w / 9w. R03b. Predict whether the contact patch changes.

### RP21g (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A wheel has a red spot at the top. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the top. It slides forward without turning.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 15w / 14w; 7w / 7w. R04a. A half turn brings the spot to the opposite side.

### RP21h (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`bottom_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A wheel has a red spot at the bottom. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the bottom. It slides forward without turning.

**Target1:** The spot ends up at the top.

**Target2:** The spot ends up at the bottom.

Review: 15w / 14w; 7w / 7w. R04b. Reverse the starting position of the spot.

### RP21i (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`turn_amount` | turn_amount=`full_turn` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21g` | parent=`RP21g`)

**Context1:** A wheel has a red spot at the top. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the top. It rolls forward one full turn.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 15w / 15w; 7w / 7w. R04c. A full turn returns the spot to its starting position.

### RP21j (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`star_path_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/19, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A ball with a star on top moves across the floor. The star passes under the ball.

**Context2:** A ball with a star on top moves across the floor. The star stays on top the whole way.

**Target1:** The ball rolls across the floor.

**Target2:** The ball slides across the floor.

Review: 17w / 19w; 6w / 6w. R04d. Use the path of the star during the entire motion.

### RP21k (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`wheel_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21b` | parent=`RP21b`)

**Context1:** A toy car moves along the floor. Its wheels turn as it goes.

**Context2:** A toy car moves along the floor. Its wheels never turn as it goes.

**Target1:** The wheels roll along the floor.

**Target2:** The wheels skid along the floor.

Review: 13w / 14w; 6w / 6w. R06b. Replace slide with skid for the wheels.

### RP21l (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`contact_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/19, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | supplement=`rolling` | matched=`RP21e` | parent=`RP21e`)

**Context1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.

**Context2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.

**Target1:** The can turns over as it moves.

**Target2:** The can slides along without turning.

Review: 18w / 19w; 7w / 6w. R03c. Describe turning directly in the answers.

### RP21m (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21g` | parent=`RP21g`)

**Context1:** A wheel has a red spot at the top. It makes half a turn while moving forward.

**Context2:** A wheel has a red spot at the top. It skids straight ahead without turning.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 17w / 15w; 7w / 7w. R04e. Paraphrase the half turn and skid.

### RP09a (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Leo gives a light plastic pottery wheel a quick push at its rim.

**Context2:** Leo gives a heavy stone pottery wheel a quick push at its rim.

**Target1:** The wheel zips into a brisk whirl.

**Target2:** The wheel starts turning very sluggishly.

Review: 13w / 13w; 7w / 6w. Craft baseline contrasting rotational starting inertia of light plastic vs. heavy stone pottery wheels.

### RP09b (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya shoves an empty park carousel with a steady hand.

**Context2:** Maya shoves a crowded park carousel with a steady hand.

**Target1:** The platform speeds up right away.

**Target2:** The platform gets moving very slowly.

Review: 10w / 10w; 6w / 6w. Everyday playground baseline isolating loaded vs. empty carousel rotational inertia.

### RP09c (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheel_hub_vs_rim_weighted` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Sam flicks a metal flywheel with lead weights fixed near its center.

**Context2:** Sam flicks a metal flywheel with lead weights fixed around its outer rim.

**Target1:** The flywheel accelerates into spin easily.

**Target2:** The flywheel resists the twist heavily.

Review: 12w / 13w; 6w / 6w. Equal-mass rim-vs.-center rotational inertia contrast on a workshop flywheel.

### RP09d (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `lazy_susan_empty_vs_loaded_stop` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** An empty spinning lazy Susan is brushed lightly by Ana's palm.

**Context2:** A heavily loaded spinning lazy Susan is brushed lightly by Ana's palm.

**Target1:** The tray halts almost immediately.

**Target2:** The tray keeps turning past her hand.

Review: 11w / 12w; 5w / 7w. Passive household baseline contrasting stopping effort on an empty vs. loaded spinning tray.

### RP09e (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two flywheels spin equally fast. The red flywheel is heavy iron while the blue flywheel is light plastic.

**Context2:** Two flywheels spin equally fast. The blue flywheel is heavy iron while the red flywheel is light plastic.

**Target1:** The red flywheel takes more effort to halt.

**Target2:** The blue flywheel takes more effort to halt.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) contrasting stopping effort on heavy iron vs. light plastic flywheels.

### RP09f (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `disks_center_vs_rim_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two disks weigh alike. One white disk holds clay centrally while one black disk holds clay along its rim.

**Context2:** Two disks weigh alike. One black disk holds clay centrally while one white disk holds clay along its rim.

**Target1:** The white disk starts spinning more easily.

**Target2:** The black disk starts spinning more easily.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) contrasting equal-mass center vs. rim clay placement.

### RP09g (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP09e` | parent=`RP09e`)

**Context1:** Two flywheels spin equally fast. The blue flywheel is light plastic while the red flywheel is heavy iron.

**Context2:** Two flywheels spin equally fast. The red flywheel is light plastic while the blue flywheel is heavy iron.

**Target1:** The red flywheel takes more effort to halt.

**Target2:** The blue flywheel takes more effort to halt.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `RP09e`, preserving every word while naming the heavy flywheel second.

### RP09h (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`craft_toys_recreation` | matched=`RP09a` | parent=`RP09a`)

**Context1:** A light plastic pottery wheel is given a quick rim push by Leo.

**Context2:** A heavy stone pottery wheel is given a quick rim push by Leo.

**Target1:** The wheel zips into a brisk whirl.

**Target2:** The wheel starts turning very sluggishly.

Review: 13w / 13w; 7w / 6w. Matched passive-voice twin of `RP09a`, holding targets fixed.

### RP09i (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP09b` | parent=`RP09b`)

**Context1:** Maya pushes an unloaded park carousel with a steady hand.

**Context2:** Maya pushes a packed park carousel with a steady hand.

**Target1:** The platform speeds up right away.

**Target2:** The platform gets moving very slowly.

Review: 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `RP09b`, holding targets fixed.

### RP10a (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Maya lets go of a pointed wooden top while it spins fast on a table.

**Context2:** Maya lets go of a pointed wooden top while it stands still on a table.

**Target1:** The top balances upright on its tip.

**Target2:** The top tumbles flat onto its side.

Review: 15w / 15w; 7w / 7w. Toy baseline isolating upright stability of a fast-spinning vs. stationary pointed top.

### RP10b (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.

**Context2:** Eli releases a brass coin standing still on its narrow edge across a desk.

**Target1:** The coin remains upright as it turns.

**Target2:** The coin tips flat onto the desk.

Review: 14w / 14w; 7w / 7w. Everyday coin baseline contrasting rapid edge spin vs. motionless edge release.

### RP10c (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `bike_tire_fast_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Sam lets go of a bicycle tire rolling briskly along a flat lane.

**Context2:** Sam lets go of a bicycle tire standing motionless along a flat lane.

**Target1:** The tire holds upright as it moves.

**Target2:** The tire flops flat onto the asphalt.

Review: 13w / 13w; 7w / 7w. Playground bicycle-tire baseline contrasting rolling upright balance vs. motionless flop.

### RP10d (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `hoop_spinning_vs_still_yard` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Released on a patio, a wooden hoop spins rapidly on its narrow rim.

**Context2:** Released on a patio, a wooden hoop rests still on its narrow rim.

**Target1:** The hoop holds upright without tipping.

**Target2:** The hoop collapses flat right away.

Review: 13w / 13w; 6w / 6w. Fronted-clause outdoor baseline isolating spinning vs. still upright stability on a hoop.

### RP10e (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.

**Context2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.

**Target1:** The green disc stays balanced upright.

**Target2:** The yellow disc stays balanced upright.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) contrasting spinning vs. still upright balance on narrow discs.

### RP10f (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `tokens_fast_vs_stopped_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two metal tokens stand on a counter. The brown token spins fast while the gray token stays motionless.

**Context2:** Two metal tokens stand on a counter. The gray token spins fast while the brown token stays motionless.

**Target1:** The gray token topples onto its face.

**Target2:** The brown token topples onto its face.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) querying the stationary toppling token.

### RP10g (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`craft_toys_recreation` | matched=`RP10a` | parent=`RP10a`)

**Context1:** Maya lets go of a pointed wooden top while it spins fast on a table.

**Context2:** Maya lets go of a pointed wooden top while it stands still on a table.

**Target1:** The top stays poised tall on its point.

**Target2:** The top falls over flat on the tabletop.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP10a`, holding contexts fixed.

### RP10h (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/8 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP10b` | parent=`RP10b`)

**Context1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.

**Context2:** Eli releases a brass coin standing still on its narrow edge across a desk.

**Target1:** The coin does not tip flat onto the desk.

**Target2:** The coin does not remain upright on edge.

Review: 14w / 14w; 9w / 8w. Matched negated-target twin of `RP10b`, holding negation-free contexts fixed.

### RP10i (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP10e` | parent=`RP10e`)

**Context1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.

**Context2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.

**Target1:** The yellow disc falls flat onto its side.

**Target2:** The green disc falls flat onto its side.

Review: 17w / 17w; 8w / 8w. Matched converse-polarity twin of `RP10e`, holding contexts fixed and querying the falling disc.

### RP11a (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** An ice skater spins smoothly and pulls both arms tightly against her chest.

**Context2:** An ice skater spins smoothly and spreads both arms wide out sideways.

**Target1:** The skater speeds up her spin.

**Target2:** The skater slows down her spin.

Review: 13w / 12w; 6w / 6w. Everyday skating baseline contrasting tucking arms inward vs. spreading arms wide during a spin.

### RP11b (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.

**Context2:** Nora spins freely on a swivel chair and stretches her legs far outward.

**Target1:** Her chair whirls around rapidly.

**Target2:** Her chair turns around sluggishly.

Review: 13w / 13w; 5w / 5w. Household swivel-chair baseline isolating leg tuck vs. leg extension spin change.

### RP11c (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Turning in midair above a pool, a diver curls his knees tightly inward.

**Context2:** Turning in midair above a pool, a diver opens his body straight outward.

**Target1:** The diver accelerates his somersault.

**Target2:** The diver brakes his somersault.

Review: 13w / 13w; 5w / 5w. Diving baseline contrasting tight midair tuck vs. open body extension.

### RP11d (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `stool_weights_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Spinning on a shop stool, Leo draws two hand weights close to his chest.

**Context2:** Spinning on a shop stool, Leo extends two hand weights out at arm's length.

**Target1:** Leo's rotation picks up briskly.

**Target2:** Leo's rotation drops off noticeably.

Review: 14w / 14w; 5w / 5w. Workshop stool baseline testing pulling hand weights inward vs. holding them far outward.

### RP11e (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `washers_inward_vs_outward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two washers whirl on cords. Sam pulls the white washer inward while letting the black washer swing outward.

**Context2:** Two washers whirl on cords. Sam pulls the black washer inward while letting the white washer swing outward.

**Target1:** The white washer circles faster than the black washer.

**Target2:** The black washer circles faster than the white washer.

Review: 18w / 18w; 9w / 9w. Exact word-bag swap (`white` ↔ `black`) testing radius reduction speeding up circular whirling.

### RP11f (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `stones_string_short_vs_long_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two stones orbit on strings. Ana reels the purple stone closer while feeding the teal stone farther out.

**Context2:** Two stones orbit on strings. Ana reels the teal stone closer while feeding the purple stone farther out.

**Target1:** The teal stone slows its circling pace.

**Target2:** The purple stone slows its circling pace.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the outward-drifting slowing stone.

### RP11g (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP11a` | parent=`RP11a`)

**Context1:** An ice skater whirls smoothly and draws both arms closely against her chest.

**Context2:** An ice skater whirls smoothly and opens both arms wide out sideways.

**Target1:** The skater speeds up her spin.

**Target2:** The skater slows down her spin.

Review: 13w / 12w; 6w / 6w. Matched synonym-predicate twin of `RP11a`, holding targets fixed.

### RP11h (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP11b` | parent=`RP11b`)

**Context1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.

**Context2:** Nora spins freely on a swivel chair and stretches her legs far outward.

**Target1:** Her chair does not turn around sluggishly.

**Target2:** Her chair does not whirl around rapidly.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `RP11b`, holding negation-free contexts fixed.

### RP11i (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sports` | matched=`RP11c` | parent=`RP11c`)

**Context1:** Turning in midair above a pool, a diver curled his knees tightly inward.

**Context2:** Turning in midair above a pool, a diver opened his body straight outward.

**Target1:** The diver accelerated his somersault.

**Target2:** The diver braked his somersault.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `RP11c`.

### RP12a (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.

**Context2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.

**Target1:** Eli pulls his arms and legs inward.

**Target2:** Eli stretches his arms and legs outward.

Review: 12w / 12w; 7w / 7w. Household reverse diagnostic inferring inward tuck vs. outward stretch from sudden spin change.

### RP12b (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `skater_spin_posture_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Spinning smoothly on ice, a figure skater abruptly accelerates into a blur.

**Context2:** Spinning smoothly on ice, a figure skater abruptly eases into a gentle turn.

**Target1:** The skater tucks her arms close in.

**Target2:** The skater opens her arms wide out.

Review: 12w / 13w; 7w / 7w. Skating reverse diagnostic inferring tucked vs. wide arms from abrupt spin rate change.

### RP12c (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya lets go of a coin on its narrow edge. The coin stays upright.

**Context2:** Maya lets go of a coin on its narrow edge. The coin flops flat.

**Target1:** The coin is whirling briskly.

**Target2:** The coin is standing still.

Review: 14w / 14w; 5w / 5w. Everyday coin reverse diagnostic inferring brisk spin vs. stillness from upright balance.

### RP12d (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `pottery_turntable_weight_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/14, T:5/5 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Leo gives a potter's disk a light flick. It jumps straight into a rapid spin.

**Context2:** Leo gives a potter's disk a light flick. It barely starts turning at all.

**Target1:** The disk is very light.

**Target2:** The disk is very heavy.

Review: 15w / 14w; 5w / 5w. Craft reverse diagnostic inferring disk weight from starting ease under a light flick.

### RP12e (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Nora releases two pointed tops on a table. The brown top is upright while the gray top falls flat.

**Context2:** Nora releases two pointed tops on a table. The gray top is upright while the brown top falls flat.

**Target1:** The brown top is spinning fast.

**Target2:** The gray top is spinning fast.

Review: 19w / 19w; 6w / 6w. Reverse diagnostic exact word-bag swap (`brown` ↔ `gray`) inferring fast spin from upright posture.

### RP12f (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.

**Context2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.

**Target1:** The pink drum is heavier than the tan drum.

**Target2:** The tan drum is heavier than the pink drum.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`tan` ↔ `pink`) inferring heavier drum from stopping resistance.

### RP12g (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `carousels_start_load_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Two carousels get equal shoves. The maroon carousel starts briskly while the navy carousel barely moves.

**Context2:** Two carousels get equal shoves. The navy carousel starts briskly while the maroon carousel barely moves.

**Target1:** The navy carousel carries a heavy load.

**Target2:** The maroon carousel carries a heavy load.

Review: 16w / 16w; 7w / 7w. Reverse diagnostic exact word-bag swap (`maroon` ↔ `navy`) inferring heavier load from sluggish start.

### RP12h (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`craft_toys_recreation` | matched=`RP12e` | parent=`RP12e`)

**Context1:** Nora releases two pointed tops on a table. The gray top falls flat while the brown top is upright.

**Context2:** Nora releases two pointed tops on a table. The brown top falls flat while the gray top is upright.

**Target1:** The brown top is spinning fast.

**Target2:** The gray top is spinning fast.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `RP12e`, preserving every word while naming the upright spinning top second.

### RP12i (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`RP12a` | parent=`RP12a`)

**Context1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.

**Context2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.

**Target1:** Eli tucks his limbs close to his body.

**Target2:** Eli spreads his limbs wide away from himself.

Review: 12w / 12w; 8w / 8w. Matched target-synonym twin of `RP12a`, holding contexts fixed.

### RP12j (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`yard_outdoors` | matched=`RP12f` | parent=`RP12f`)

**Context1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.

**Context2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.

**Target1:** The tan drum is lighter than the pink drum.

**Target2:** The pink drum is lighter than the tan drum.

Review: 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP12f`, holding contexts fixed and querying the lighter drum.

### RP12k (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`RP12c` | parent=`RP12c`)

**Context1:** Maya let go of a coin on its narrow edge. The coin stayed upright.

**Context2:** Maya let go of a coin on its narrow edge. The coin flopped flat.

**Target1:** The coin was whirling briskly.

**Target2:** The coin was standing still.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `RP12c`.

### RP13a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Two clockwork dials mesh in a row as Owen rotates the front dial.

**Context2:** Three clockwork dials mesh in a row as Owen rotates the front dial.

**Target1:** The final dial moves the opposite way.

**Target2:** The final dial moves the same way.

Review: 13w / 13w; 7w / 7w. Craft baseline testing odd vs. even meshed-dial direction alternation with fixed verbs.

### RP13b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `rollers_touching_vs_shared_axle` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Two pasta cylinders press rim to rim as Zoe cranks the near cylinder.

**Context2:** Two pasta cylinders sit joined on one rod as Zoe cranks the near cylinder.

**Target1:** The partner cylinder revolves in reverse.

**Target2:** The partner cylinder revolves in unison.

Review: 13w / 14w; 6w / 6w. Household roller baseline contrasting rim-to-rim reversal vs. shared-axle same-way motion.

### RP13c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Four mill pinions interlock in a line while Ben twists the lead pinion.

**Context2:** Three mill pinions interlock in a line while Ben twists the lead pinion.

**Target1:** The tail pinion circles opposite the lead pinion.

**Target2:** The tail pinion circles matching the lead pinion.

Review: 13w / 13w; 8w / 8w. Workshop baseline extending meshed-gear alternation to four vs. three pinions in a line.

### RP13d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `beaters_gears_passive` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A pair of mixer beaters is driven together from one side.

**Context2:** A trio of mixer beaters is driven together from one side.

**Target1:** The far beater swings backward from the starter.

**Target2:** The far beater swings forward with the starter.

Review: 11w / 11w; 8w / 8w. Passive household mixer baseline testing two vs. three meshed beaters.

### RP13e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Three meshed cogs form a row. The purple cog sits middle while the teal cog sits last.

**Context2:** Three meshed cogs form a row. The teal cog sits middle while the purple cog sits last.

**Target1:** The purple cog opposes the opening cog.

**Target2:** The teal cog opposes the opening cog.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing alternating turn direction along a meshed gear chain.

### RP13f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `rollers_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Three rubber rollers meet edge to edge. The crimson roller comes second and the violet roller comes third.

**Context2:** Three rubber rollers meet edge to edge. The violet roller comes second and the crimson roller comes third.

**Target1:** The violet roller follows the opening roller's path.

**Target2:** The crimson roller follows the opening roller's path.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) querying the third roller matching the first roller's direction.

### RP13g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP13e` | parent=`RP13e`)

**Context1:** Three meshed cogs form a row. The teal cog sits last while the purple cog sits middle.

**Context2:** Three meshed cogs form a row. The purple cog sits last while the teal cog sits middle.

**Target1:** The purple cog opposes the opening cog.

**Target2:** The teal cog opposes the opening cog.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `RP13e`, preserving every word while naming the opposing cog second.

### RP13h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`craft_toys_recreation` | matched=`RP13a` | parent=`RP13a`)

**Context1:** Two clockwork dials mesh in a row while the front dial is rotated by Owen.

**Context2:** Three clockwork dials mesh in a row while the front dial is rotated by Owen.

**Target1:** The final dial moves the opposite way.

**Target2:** The final dial moves the same way.

Review: 15w / 15w; 7w / 7w. Matched passive-voice twin of `RP13a`, holding targets fixed.

### RP13i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`tense` | tense=`past` | setting=`workshop_tools` | matched=`RP13c` | parent=`RP13c`)

**Context1:** Four mill pinions interlocked in a line while Ben twisted the lead pinion.

**Context2:** Three mill pinions interlocked in a line while Ben twisted the lead pinion.

**Target1:** The tail pinion circled opposite the lead pinion.

**Target2:** The tail pinion circled matching the lead pinion.

Review: 13w / 13w; 8w / 8w. Matched past-tense twin of `RP13c`.

### RP14a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A straight strap connects two garage sheaves. Hana drives the left sheave.

**Context2:** A crossed strap connects two garage sheaves. Hana drives the left sheave.

**Target1:** The right sheave rotates the same way.

**Target2:** The right sheave rotates the opposite way.

Review: 12w / 12w; 7w / 7w. Workshop baseline contrasting open-strap same-way coupling vs. crossed-strap reversal.

### RP14b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.

**Context2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.

**Target1:** The hanging pail climbs higher.

**Target2:** The hanging pail drops lower.

Review: 18w / 18w; 5w / 5w. Yard baseline isolating fixed overhead hoist direction reversal between rope end and hanging pail.

### RP14c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `bike_chain_vs_crossed_band` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** An open chain joins two bicycle sprockets as Nora pedals the front ring.

**Context2:** A twisted band joins two bicycle sprockets as Nora pedals the front ring.

**Target1:** The rear sprocket spins in matching direction.

**Target2:** The rear sprocket spins in reverse direction.

Review: 13w / 13w; 7w / 7w. Playground baseline contrasting open chain same-direction drive vs. twisted band reversal.

### RP14d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.

**Context2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.

**Target1:** The cloth flag rises toward the peak.

**Target2:** The cloth flag descends toward the lawn.

Review: 14w / 14w; 7w / 7w. Everyday flagpole pulley scene isolating opposite vertical motion on the two cable sides.

### RP14e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `belts_open_vs_crossed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two loom pairs revolve. The dotted belt stays flat whereas the plain belt crosses over.

**Context2:** Two loom pairs revolve. The plain belt stays flat whereas the dotted belt crosses over.

**Target1:** The dotted belt drives both shafts alike.

**Target2:** The plain belt drives both shafts alike.

Review: 15w / 15w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) contrasting flat-loop vs. crossed-belt direction coupling.

### RP14f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `ropes_pulley_lift_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two baskets dangle over porch pulleys. Kai hauls the white rope down while lifting the black rope up.

**Context2:** Two baskets dangle over porch pulleys. Kai hauls the black rope down while lifting the white rope up.

**Target1:** The white rope elevates its basket.

**Target2:** The black rope elevates its basket.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`white` ↔ `black`) testing overhead pulley upward lift from downward pull.

### RP14g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP14a` | parent=`RP14a`)

**Context1:** An open strap links two garage sheaves. Hana turns the left sheave.

**Context2:** A twisted strap links two garage sheaves. Hana turns the left sheave.

**Target1:** The right sheave rotates the same way.

**Target2:** The right sheave rotates the opposite way.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP14a`, holding targets fixed.

### RP14h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP14b` | parent=`RP14b`)

**Context1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.

**Context2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.

**Target1:** The hanging pail rises upward.

**Target2:** The hanging pail sinks downward.

Review: 18w / 18w; 5w / 5w. Matched target-synonym twin of `RP14b`, holding contexts fixed.

### RP14i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`yard_outdoors` | matched=`RP14d` | parent=`RP14d`)

**Context1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.

**Context2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.

**Target1:** The cloth flag does not descend toward the lawn.

**Target2:** The cloth flag does not rise toward the peak.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `RP14d`, holding negation-free contexts fixed.

### RP15a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Nora pedals a bicycle whose chain drives a tiny rear sprocket.

**Context2:** Nora pedals a bicycle whose chain drives a huge rear sprocket.

**Target1:** The rear sprocket whips around rapidly.

**Target2:** The rear sprocket creeps around slowly.

Review: 11w / 11w; 6w / 6w. Everyday bicycle baseline contrasting tiny vs. huge driven sprocket spin speed.

### RP15b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.

**Context2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.

**Target1:** The whisk pinion blurs through quick rotations.

**Target2:** The whisk pinion plods through lazy rotations.

Review: 12w / 12w; 7w / 7w. Kitchen eggbeater baseline isolating little vs. giant driven whisk pinion speed.

### RP15c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `belted_drum_small_vs_large` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A sewing band links a steady spindle to a narrow metal drum.

**Context2:** A sewing band links a steady spindle to a wide metal drum.

**Target1:** The drum completes brisk rapid cycles.

**Target2:** The drum completes slow gradual cycles.

Review: 12w / 12w; 6w / 6w. Workshop belted-drum baseline contrasting narrow vs. wide driven drum spin speed.

### RP15d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `toy_crank_big_vs_small_driver` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Sam steadily turns a giant windup gear meshed with a petite toy cog.

**Context2:** Sam steadily turns a tiny windup gear meshed with a giant toy cog.

**Target1:** The toy cog zips around briskly.

**Target2:** The toy cog drifts around sluggishly.

Review: 13w / 13w; 6w / 6w. Craft baseline contrasting big-driving-small speedup vs. small-driving-big slowdown.

### RP15e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.

**Context2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.

**Target1:** The maroon gear outpaces its partner.

**Target2:** The navy gear outpaces its partner.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`maroon` ↔ `navy`) testing compact meshed gear outpacing broad partner.

### RP15f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `pulleys_large_vs_small_speed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** A strap ties two shed reels. The red reel is miniature while the blue reel is oversized.

**Context2:** A strap ties two shed reels. The blue reel is miniature while the red reel is oversized.

**Target1:** The blue reel lags behind the red reel.

**Target2:** The red reel lags behind the blue reel.

Review: 17w / 17w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower oversized belted reel.

### RP15g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP15a` | parent=`RP15a`)

**Context1:** Nora cranks a bicycle whose chain turns a little rear sprocket.

**Context2:** Nora cranks a bicycle whose chain turns a giant rear sprocket.

**Target1:** The rear sprocket whips around rapidly.

**Target2:** The rear sprocket creeps around slowly.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP15a`, holding targets fixed.

### RP15h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP15b` | parent=`RP15b`)

**Context1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.

**Context2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.

**Target1:** The whisk pinion does not plod through lazy rotations.

**Target2:** The whisk pinion does not blur through quick rotations.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `RP15b`, holding negation-free contexts fixed.

### RP15i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP15e` | parent=`RP15e`)

**Context1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.

**Context2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.

**Target1:** The navy gear lags behind its partner.

**Target2:** The maroon gear lags behind its partner.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `RP15e`, holding contexts fixed and querying the slower broad gear.

### RP16a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.

**Context2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.

**Target1:** The loop runs open without twisting.

**Target2:** The loop crosses over at center.

Review: 13w / 13w; 6w / 6w. Reverse diagnostic inferring open vs. crossed loop routing from drill pulley turn directions.

### RP16b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A banner hangs over a tall yard hoist. The banner climbs steadily higher.

**Context2:** A banner hangs over a tall yard hoist. The banner drops steadily lower.

**Target1:** Someone pulls the free cord downward.

**Target2:** Someone lets the free cord rise upward.

Review: 13w / 13w; 6w / 7w. Yard reverse diagnostic inferring downward cord pull vs. upward release from banner motion.

### RP16c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `gears_row_count_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Meshed puzzle gears form a short row. The end gear turns opposite the lead gear.

**Context2:** Meshed puzzle gears form a short row. The end gear mirrors the lead gear's motion.

**Target1:** An even count of gears meshes together.

**Target2:** An odd count of gears meshes together.

Review: 15w / 15w; 7w / 7w. Reverse diagnostic inferring even vs. odd meshed-gear count from end-gear direction.

### RP16d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `rollers_coupling_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya cranks one of two craft rollers. The partner roller swirls backward from it.

**Context2:** Maya cranks one of two craft rollers. The partner roller swirls along with it.

**Target1:** Their edges press directly against each other.

**Target2:** Both rollers share one straight band.

Review: 14w / 14w; 7w / 6w. Reverse diagnostic inferring direct edge contact vs. straight band coupling from spin directions.

### RP16e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:9/9 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** A chain binds two whirling rings. One striped ring zooms rapidly while one spotted ring crawls slowly.

**Context2:** A chain binds two whirling rings. One spotted ring zooms rapidly while one striped ring crawls slowly.

**Target1:** The striped ring is narrower than the spotted ring.

**Target2:** The spotted ring is narrower than the striped ring.

Review: 17w / 17w; 9w / 9w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring narrower ring from faster spin.

### RP16f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.

**Context2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.

**Target1:** The green cog is broader than the yellow cog.

**Target2:** The yellow cog is broader than the green cog.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring broader cog from fewer revolutions.

### RP16g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `belts_same_vs_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two strapped drum pairs move. One dotted strap drives drums alike while one plain strap drives drums oppositely.

**Context2:** Two strapped drum pairs move. One plain strap drives drums alike while one dotted strap drives drums oppositely.

**Target1:** The plain strap twists across its middle.

**Target2:** The dotted strap twists across its middle.

Review: 18w / 18w; 7w / 7w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring crossed strap from opposite drum spins.

### RP16h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sports` | matched=`RP16e` | parent=`RP16e`)

**Context1:** A chain binds two whirling rings. One spotted ring crawls slowly while one striped ring zooms rapidly.

**Context2:** A chain binds two whirling rings. One striped ring crawls slowly while one spotted ring zooms rapidly.

**Target1:** The striped ring is narrower than the spotted ring.

**Target2:** The spotted ring is narrower than the striped ring.

Review: 17w / 17w; 9w / 9w. Strict mention-order twin of `RP16e`, preserving every word while naming the faster narrow ring second.

### RP16i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_tools` | matched=`RP16a` | parent=`RP16a`)

**Context1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.

**Context2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.

**Target1:** The loop stays straight and uncrossed.

**Target2:** The loop twists into a crossing shape.

Review: 13w / 13w; 6w / 7w. Matched target-synonym twin of `RP16a`, holding contexts fixed.

### RP16j (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_tools` | matched=`RP16f` | parent=`RP16f`)

**Context1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.

**Context2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.

**Target1:** The yellow cog is narrower than the green cog.

**Target2:** The green cog is narrower than the yellow cog.

Review: 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP16f`, holding contexts fixed and querying the narrower cog.

### RP16k (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP16b` | parent=`RP16b`)

**Context1:** A banner hung over a tall yard hoist. The banner climbed steadily higher.

**Context2:** A banner hung over a tall yard hoist. The banner dropped steadily lower.

**Target1:** Someone pulled the free cord downward.

**Target2:** Someone let the free cord rise upward.

Review: 13w / 13w; 6w / 7w. Matched past-tense twin of `RP16b`.

### RP17a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | cue_alignment=`aligned` | setting=`workshop_tools` | grid=`RP17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP17b`)

**Context1:** Two steel wrenches fit a stuck bolt. One thick brown wrench reaches far while one slim gray wrench stays short.

**Context2:** Two steel wrenches fit a stuck bolt. One thick gray wrench reaches far while one slim brown wrench stays short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Aligned-cue baseline paired with `RP17b` on identical targets (thick + far-reaching vs. slim + short).

### RP17b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | cue_alignment=`conflicting` | setting=`workshop_tools` | grid=`RP17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP17a`)

**Context1:** Two steel wrenches fit a stuck bolt. One slim brown wrench reaches far while one thick gray wrench stays short.

**Context2:** Two steel wrenches fit a stuck bolt. One slim gray wrench reaches far while one thick brown wrench stays short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Conflicting-cue twin of `RP17a` on identical targets; defeats a chunky/thick-tool heuristic.

### RP17c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | design=`position_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** Maya presses a tiny knob far from a massive unlatched gate's hinges.

**Context2:** Maya presses a huge pad right next to a massive unlatched gate's hinges.

**Target1:** Gentle pressure swings the gate wide.

**Target2:** Intense strain barely budges the gate.

Review: 12w / 13w; 6w / 6w. Concise conflicting baseline opposing tiny far-edge knob against huge near-hinge pad.

### RP17d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | design=`shape_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** A nailed crate lid is pried upward using a long slender crowbar.

**Context2:** A nailed crate lid is pried upward using a brief chunky crowbar.

**Target1:** The lid pops loose smoothly.

**Target2:** The lid refuses to move.

Review: 12w / 12w; 5w / 5w. Passive conflicting baseline opposing long slender crowbar against brief chunky crowbar.

### RP17e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `cranks_slim_long_vs_thick_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:16/16, T:9/9 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** On a stiff well windlass, a narrow extended purple crank opposes a bulky stubby teal crank.

**Context2:** On a stiff well windlass, a narrow extended teal crank opposes a bulky stubby purple crank.

**Target1:** Winding the bucket feels smoother using the purple crank.

**Target2:** Winding the bucket feels smoother using the teal crank.

Review: 16w / 16w; 9w / 9w. Concise conflicting exact word-bag swap (`purple` ↔ `teal`) opposing narrow extended crank against bulky stubby crank.

### RP17f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `handles_gate_pad_vs_knob_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:11/11 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** An unlatched shed door carries two grips. A petite crimson grip perches outward beside a massive violet grip near hinges.

**Context2:** An unlatched shed door carries two grips. A petite violet grip perches outward beside a massive crimson grip near hinges.

**Target1:** Pushing open the shed requires lower effort at the crimson grip.

**Target2:** Pushing open the shed requires lower effort at the violet grip.

Review: 20w / 20w; 11w / 11w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing petite outward grip against massive near-hinge grip.

### RP17g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_tools` | grid=`RP17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP17a, RP17h` | parent=`RP17a`)

**Context1:** Two steel wrenches fit a stuck bolt. One slim gray wrench stays short while one thick brown wrench reaches far.

**Context2:** Two steel wrenches fit a stuck bolt. One slim brown wrench stays short while one thick gray wrench reaches far.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17a` (aligned, longer wrench second); completes 2×2 grid `RP17`.

### RP17h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_tools` | grid=`RP17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP17b, RP17g` | parent=`RP17b`)

**Context1:** Two steel wrenches fit a stuck bolt. One thick gray wrench stays short while one slim brown wrench reaches far.

**Context2:** Two steel wrenches fit a stuck bolt. One thick brown wrench stays short while one slim gray wrench reaches far.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17b` (conflicting, longer wrench second); completes 2×2 grid `RP17`.

### RP17i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | design=`position_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`yard_outdoors` | matched=`RP17c` | parent=`RP17c`)

**Context1:** A tiny knob far from a massive unlatched gate's hinges is pressed by Maya.

**Context2:** A huge pad right next to a massive unlatched gate's hinges is pressed by Maya.

**Target1:** Gentle pressure swings the gate wide.

**Target2:** Intense strain barely budges the gate.

Review: 14w / 15w; 6w / 6w. Matched passive-voice twin of `RP17c`, holding targets fixed.

### RP17j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | design=`shape_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`yard_outdoors` | matched=`RP17d` | parent=`RP17d`)

**Context1:** A nailed crate lid is pried upward using a long slender crowbar.

**Context2:** A nailed crate lid is pried upward using a brief chunky crowbar.

**Target1:** The lid does not refuse to move.

**Target2:** The lid does not pop loose smoothly.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `RP17d`, holding negation-free contexts fixed.

### RP18a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | setting=`yard_outdoors` | grid=`RP18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP18b`)

**Context1:** Leo rolls two rollers once around. One weighty big crimson roller pairs with one airy tiny violet roller.

**Context2:** Leo rolls two rollers once around. One weighty big violet roller pairs with one airy tiny crimson roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `RP18b` on identical targets (weighty + big vs. airy + tiny).

### RP18b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | setting=`yard_outdoors` | grid=`RP18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP18a`)

**Context1:** Leo rolls two rollers once around. One airy big crimson roller pairs with one weighty tiny violet roller.

**Context2:** Leo rolls two rollers once around. One airy big violet roller pairs with one weighty tiny crimson roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `RP18a` on identical targets; defeats a heavier-covers-more heuristic.

### RP18c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** Nora rolls a hollow giant hoop one full cycle across a court.

**Context2:** Nora rolls a dense little hoop one full cycle across a court.

**Target1:** A lengthy stretch passes beneath the hoop.

**Target2:** A brief span passes beneath the hoop.

Review: 12w / 12w; 7w / 7w. Concise conflicting court baseline opposing hollow giant hoop against dense little hoop.

### RP18d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Eli cranks a lightweight wide foam spool once all the way around.

**Context2:** Eli cranks a hefty narrow iron spool once all the way around.

**Target1:** Plenty of ribbon coils onto the spool.

**Target2:** Scant ribbon coils onto the spool.

Review: 12w / 12w; 7w / 6w. Concise conflicting craft baseline opposing lightweight wide spool against hefty narrow iron spool.

### RP18e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.

**Context2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.

**Target1:** The tan reel takes in extra twine.

**Target2:** The pink reel takes in extra twine.

Review: 18w / 18w; 7w / 7w. Concise conflicting exact word-bag swap (`tan` ↔ `pink`) opposing light broad reel against heavy compact reel.

### RP18f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `tires_turns_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** Crossing a track, a light tall white tire races a weighted squat black tire.

**Context2:** Crossing a track, a light tall black tire races a weighted squat white tire.

**Target1:** Fewer rotations carry the white tire across.

**Target2:** Fewer rotations carry the black tire across.

Review: 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`white` ↔ `black`) testing fewer rotations for light tall tire.

### RP18g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP18c` | parent=`RP18c`)

**Context1:** Nora guides a hollow huge hoop one full rotation across a court.

**Context2:** Nora guides a dense tiny hoop one full rotation across a court.

**Target1:** A lengthy stretch passes beneath the hoop.

**Target2:** A brief span passes beneath the hoop.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP18c`, holding targets fixed.

### RP18h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP18d` | parent=`RP18d`)

**Context1:** Eli cranks a lightweight wide foam spool once all the way around.

**Context2:** Eli cranks a hefty narrow iron spool once all the way around.

**Target1:** A long strip wraps onto the spool.

**Target2:** A tiny bit wraps onto the spool.

Review: 12w / 12w; 7w / 7w. Matched target-synonym twin of `RP18d`, holding contexts fixed.

### RP18i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP18e` | parent=`RP18e`)

**Context1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.

**Context2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.

**Target1:** The pink reel takes in less twine.

**Target2:** The tan reel takes in less twine.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP18e`, holding contexts fixed and querying the smaller reel.

### RP18j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`yard_outdoors` | supplement=`dissociation` | grid=`RP18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP18a` | parent=`RP18a`)

**Context1:** Leo rolls two rollers once around. One airy tiny violet roller pairs with one weighty big crimson roller.

**Context2:** Leo rolls two rollers once around. One airy tiny crimson roller pairs with one weighty big violet roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18a` (aligned, bigger roller second); completes 2×2 grid `RP18`.

### RP18k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`yard_outdoors` | supplement=`dissociation` | grid=`RP18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP18b` | parent=`RP18b`)

**Context1:** Leo rolls two rollers once around. One weighty tiny violet roller pairs with one airy big crimson roller.

**Context2:** Leo rolls two rollers once around. One weighty tiny crimson roller pairs with one airy big violet roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18b` (conflicting, bigger roller second); completes 2×2 grid `RP18`.

### RP19a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`aligned` | setting=`household_everyday` | grid=`RP19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP19b`)

**Context1:** A turntable spins. One light tan jar rests at the edge while one heavy pink jar rests near the middle.

**Context2:** A turntable spins. One light pink jar rests at the edge while one heavy tan jar rests near the middle.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Aligned-cue baseline paired with `RP19b` on identical targets (light + edge vs. heavy + middle).

### RP19b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`conflicting` | setting=`household_everyday` | grid=`RP19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP19a`)

**Context1:** A turntable spins. One heavy tan jar rests at the edge while one light pink jar rests near the middle.

**Context2:** A turntable spins. One heavy pink jar rests at the edge while one light tan jar rests near the middle.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Conflicting-cue twin of `RP19a` on identical targets; defeats a lighter-moves-faster heuristic.

### RP19c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** On a spinning carousel, a loaded trunk sits at the outer rail.

**Context2:** On a spinning carousel, a featherlight cup sits beside the middle post.

**Target1:** The cargo zips along a wide ring.

**Target2:** The cargo crawls around a tiny bend.

Review: 12w / 12w; 7w / 7w. Concise conflicting carousel baseline opposing loaded outer trunk against featherlight inner cup.

### RP19d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Glued near a turning potter's rim, a weighty pebble goes around once.

**Context2:** Glued near a turning potter's center, an airy cork goes around once.

**Target1:** A long curving loop carries it past.

**Target2:** A tight compact loop carries it past.

Review: 12w / 12w; 7w / 7w. Concise conflicting craft baseline opposing weighty outer pebble against airy center cork.

### RP19e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** A revolving merry-go-round carries a hefty red crate outside and a lightweight blue crate inside.

**Context2:** A revolving merry-go-round carries a hefty blue crate outside and a lightweight red crate inside.

**Target1:** Quicker speed belongs to the red crate.

**Target2:** Quicker speed belongs to the blue crate.

Review: 15w / 15w; 7w / 7w. Concise conflicting exact word-bag swap (`red` ↔ `blue`) opposing hefty outer crate against lightweight inner crate.

### RP19f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `bowls_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** A rotating kitchen tray holds a weighted striped bowl outward and an empty spotted bowl centrally.

**Context2:** A rotating kitchen tray holds a weighted spotted bowl outward and an empty striped bowl centrally.

**Target1:** Gentler pace guides the spotted bowl.

**Target2:** Gentler pace guides the striped bowl.

Review: 16w / 16w; 6w / 6w. Concise conflicting exact word-bag swap (`striped` ↔ `spotted`) querying slower center bowl on a turning tray.

### RP19g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP19c` | parent=`RP19c`)

**Context1:** On a turning carousel, a heavy chest perches at the outer rail.

**Context2:** On a turning carousel, a small light mug perches beside the middle post.

**Target1:** The cargo zips along a wide ring.

**Target2:** The cargo crawls around a tiny bend.

Review: 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `RP19c`, holding targets fixed.

### RP19h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP19d` | parent=`RP19d`)

**Context1:** Glued near a turning potter's rim, a weighty pebble goes around once.

**Context2:** Glued near a turning potter's center, an airy cork goes around once.

**Target1:** A tight compact loop does not carry it past.

**Target2:** A long curving loop does not carry it past.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `RP19d`, holding negation-free contexts fixed.

### RP19i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`playground_sports` | matched=`RP19e` | parent=`RP19e`)

**Context1:** A revolving merry-go-round carried a hefty red crate outside and a lightweight blue crate inside.

**Context2:** A revolving merry-go-round carried a hefty blue crate outside and a lightweight red crate inside.

**Target1:** Quicker speed belonged to the red crate.

**Target2:** Quicker speed belonged to the blue crate.

Review: 15w / 15w; 7w / 7w. Matched past-tense twin of `RP19e`.

### RP19j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household_everyday` | supplement=`dissociation` | grid=`RP19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP19a` | parent=`RP19a`)

**Context1:** A turntable spins. One heavy pink jar rests near the middle while one light tan jar rests at the edge.

**Context2:** A turntable spins. One heavy tan jar rests near the middle while one light pink jar rests at the edge.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19a` (aligned, outer jar second); completes 2×2 grid `RP19`.

### RP19k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household_everyday` | supplement=`dissociation` | grid=`RP19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP19b` | parent=`RP19b`)

**Context1:** A turntable spins. One light pink jar rests near the middle while one heavy tan jar rests at the edge.

**Context2:** A turntable spins. One light tan jar rests near the middle while one heavy pink jar rests at the edge.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19b` (conflicting, outer jar second); completes 2×2 grid `RP19`.

### RP20a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | setting=`playground_sports` | grid=`RP20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP20b`)

**Context1:** A bicycle chain drives a light small green sprocket and a heavy large yellow sprocket together.

**Context2:** A bicycle chain drives a light small yellow sprocket and a heavy large green sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `RP20b` on identical targets (light + small vs. heavy + large).

### RP20b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | setting=`playground_sports` | grid=`RP20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP20a`)

**Context1:** A bicycle chain drives a heavy small green sprocket and a light large yellow sprocket together.

**Context2:** A bicycle chain drives a heavy small yellow sprocket and a light large green sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Conflicting-cue twin of `RP20a` on identical targets; defeats a lighter-spins-faster heuristic.

### RP20c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** A bike chain links a pedal ring to a dense little steel cog.

**Context2:** A bike chain links a pedal ring to a hollow huge foam cog.

**Target1:** Rapid spinning drives the rear cog.

**Target2:** Sluggish turning drives the rear cog.

Review: 13w / 13w; 6w / 6w. Concise conflicting bicycle baseline opposing dense little cog against hollow huge cog.

### RP20d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** Belted to a crank, a solid miniature iron drum spins on a shed post.

**Context2:** Belted to a crank, a hollow jumbo plastic drum spins on a shed post.

**Target1:** Brisk whirling carries the drum around.

**Target2:** Leisurely drifting carries the drum around.

Review: 14w / 14w; 6w / 6w. Concise conflicting shed baseline opposing solid miniature iron drum against hollow jumbo plastic drum.

### RP20e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.

**Context2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.

**Target1:** Extra spins add up on the white pinion.

**Target2:** Extra spins add up on the black pinion.

Review: 14w / 14w; 8w / 8w. Concise conflicting exact word-bag swap (`white` ↔ `black`) opposing hefty compact pinion against featherweight oversized pinion.

### RP20f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulleys_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_tools`)

**Context1:** One loop connects a weighty petite maroon sheave to an airy broad navy sheave.

**Context2:** One loop connects a weighty petite navy sheave to an airy broad maroon sheave.

**Target1:** Fewer cycles happen on the navy sheave.

**Target2:** Fewer cycles happen on the maroon sheave.

Review: 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`maroon` ↔ `navy`) querying fewer cycles on airy broad sheave.

### RP20g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP20c` | parent=`RP20c`)

**Context1:** A bike chain links a pedal ring to a dense little steel cog.

**Context2:** A bike chain links a pedal ring to a hollow huge foam cog.

**Target1:** The rear cog whirls around briskly.

**Target2:** The rear cog revolves very slowly.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP20c`, holding contexts fixed.

### RP20h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP20e` | parent=`RP20e`)

**Context1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.

**Context2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.

**Target1:** Fewer spins happen on the black pinion.

**Target2:** Fewer spins happen on the white pinion.

Review: 14w / 14w; 7w / 7w. Matched converse-polarity twin of `RP20e`, holding contexts fixed and querying the slower large pinion.

### RP20i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`yard_outdoors` | matched=`RP20d` | parent=`RP20d`)

**Context1:** Belted to a crank, a solid miniature iron drum spun on a shed post.

**Context2:** Belted to a crank, a hollow jumbo plastic drum spun on a shed post.

**Target1:** Brisk whirling carried the drum around.

**Target2:** Leisurely drifting carried the drum around.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `RP20d`.

### RP20j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`playground_sports` | supplement=`dissociation` | grid=`RP20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP20a` | parent=`RP20a`)

**Context1:** A bicycle chain drives a heavy large yellow sprocket and a light small green sprocket together.

**Context2:** A bicycle chain drives a heavy large green sprocket and a light small yellow sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20a` (aligned, small sprocket second); completes 2×2 grid `RP20`.

### RP20k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`playground_sports` | supplement=`dissociation` | grid=`RP20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP20b` | parent=`RP20b`)

**Context1:** A bicycle chain drives a light large yellow sprocket and a heavy small green sprocket together.

**Context2:** A bicycle chain drives a light large green sprocket and a heavy small yellow sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20b` (conflicting, small sprocket second); completes 2×2 grid `RP20`.

## Family: `kinematics_and_inertial_frames` (124 scenes, 195 pairs)

### KI01a (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter ferry travels briskly across the calm harbor channel.

**Context2:** A commuter ferry travels slowly across the calm harbor channel.

**Target1:** The crossing takes very little time.

**Target2:** The crossing takes a long time.

Review: 10w / 10w; 6w / 6w. Harbor baseline contrasting brisk vs. slow steady ferry crossing duration.

### KI01b (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya guides a lawn mower swiftly down her straight backyard strip.

**Context2:** Maya guides a lawn mower sluggishly down her straight backyard strip.

**Target1:** She finishes mowing the strip early.

**Target2:** She spends much extra time mowing.

Review: 11w / 11w; 6w / 6w. Active household baseline contrasting swift vs. sluggish steady mowing speed.

### KI01c (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `conveyor_rapid_vs_lazy_parcels` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A sorting conveyor carries sealed cartons briskly down the straight hall.

**Context2:** A sorting conveyor carries sealed cartons lazily down the straight hall.

**Target1:** Each carton reaches the bay soon.

**Target2:** Each carton needs ages to arrive.

Review: 11w / 11w; 6w / 6w. Shipping baseline contrasting brisk vs. lazy conveyor speed over one hall.

### KI01d (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `sled_towed_fast_vs_slow_passive` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A wooden sled is towed swiftly across the flat snowfield for one minute.

**Context2:** A wooden sled is towed slowly across the flat snowfield for one minute.

**Target1:** Great distance passes beneath the runners.

**Target2:** Scant ground passes beneath the runners.

Review: 13w / 13w; 6w / 6w. Passive recreation baseline testing distance covered in equal time at swift vs. slow steady speed.

### KI01e (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two scooters leave for the gate together. The brown scooter rolls briskly while the gray scooter creeps slowly.

**Context2:** Two scooters leave for the gate together. The gray scooter rolls briskly while the brown scooter creeps slowly.

**Target1:** The brown scooter reaches the gate first.

**Target2:** The gray scooter reaches the gate first.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) contrasting brisk vs. slow scooters heading to one gate.

### KI01f (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `canoes_swift_vs_sluggish_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two canoes leave one dock for an island. The red canoe surges swiftly while the blue canoe drifts sluggishly.

**Context2:** Two canoes leave one dock for an island. The blue canoe surges swiftly while the red canoe drifts sluggishly.

**Target1:** The blue canoe arrives last at the island.

**Target2:** The red canoe arrives last at the island.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower second-mentioned canoe.

### KI01g (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI01e` | parent=`KI01e`)

**Context1:** Two scooters leave for the gate together. The gray scooter creeps slowly while the brown scooter rolls briskly.

**Context2:** Two scooters leave for the gate together. The brown scooter creeps slowly while the gray scooter rolls briskly.

**Target1:** The brown scooter reaches the gate first.

**Target2:** The gray scooter reaches the gate first.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `KI01e`, preserving every word while naming the faster scooter second.

### KI01h (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI01b` | parent=`KI01b`)

**Context1:** A lawn mower is guided swiftly down her straight backyard strip by Maya.

**Context2:** A lawn mower is guided sluggishly down her straight backyard strip by Maya.

**Target1:** She finishes mowing the strip early.

**Target2:** She spends much extra time mowing.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `KI01b`, holding targets fixed.

### KI01i (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI01a` | parent=`KI01a`)

**Context1:** A commuter ferry cruises rapidly over the calm harbor channel.

**Context2:** A commuter ferry cruises gently over the calm harbor channel.

**Target1:** The crossing takes very little time.

**Target2:** The crossing takes a long time.

Review: 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `KI01a`, holding targets fixed.

### KI02a (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya jogs at a steady pace along the short inner loop around the field.

**Context2:** Maya jogs at a steady pace along the long outer loop around the field.

**Target1:** Her lap takes very little time.

**Target2:** Her lap takes quite a while.

Review: 14w / 14w; 6w / 6w. Track baseline isolating short inner vs. long outer loop at one steady jogging pace.

### KI02b (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.

**Context2:** Leo pedals evenly down a straight bike path to the distant highway bakery.

**Target1:** He gets to the shop in moments.

**Target2:** He rides for quite a while.

Review: 13w / 13w; 7w / 6w. Street baseline contrasting nearby vs. distant destination at constant pedaling rate.

### KI02c (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `hound_close_pond_vs_far_orchard` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A hound trots at one steady gait from the barn to the nearby pond.

**Context2:** A hound trots at one steady gait from the barn to the far orchard.

**Target1:** Brief moments complete the hound's outing.

**Target2:** Many minutes stretch out the hound's outing.

Review: 14w / 14w; 6w / 7w. Yard animal baseline contrasting nearby pond vs. far orchard at equal steady trot.

### KI02d (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `shuttle_adjacent_vs_whole_line` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter shuttle rolls evenly between two close stops on its straight line.

**Context2:** A commuter shuttle rolls evenly across the entire length of its straight line.

**Target1:** Riders step off very soon.

**Target2:** Riders wait a long while.

Review: 13w / 13w; 5w / 5w. Transit baseline contrasting two close stops vs. entire line at steady speed.

### KI02e (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.

**Context2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.

**Target1:** The purple trolley finishes its route first.

**Target2:** The teal trolley finishes its route first.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing short vs. long warehouse lane at equal speed.

### KI02f (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `sweepers_narrow_vs_vast_hall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two sweepers roll equally fast. The green sweeper clears a tiny bay while the yellow sweeper clears a vast aisle.

**Context2:** Two sweepers roll equally fast. The yellow sweeper clears a tiny bay while the green sweeper clears a vast aisle.

**Target1:** The yellow sweeper needs extra time.

**Target2:** The green sweeper needs extra time.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) querying the longer-route second-mentioned warehouse sweeper.

### KI02g (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_track_recreation` | matched=`KI02a` | parent=`KI02a`)

**Context1:** Maya jogs at a steady pace along the short inner loop around the field.

**Context2:** Maya jogs at a steady pace along the long outer loop around the field.

**Target1:** She finishes the lap rapidly.

**Target2:** She spends much extra time jogging.

Review: 14w / 14w; 5w / 6w. Matched target-synonym twin of `KI02a`, holding contexts fixed.

### KI02h (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`target_form` | target_form=`negated` | setting=`street_cycling_paths` | matched=`KI02b` | parent=`KI02b`)

**Context1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.

**Context2:** Leo pedals evenly down a straight bike path to the distant highway bakery.

**Target1:** He does not ride for quite a while.

**Target2:** He does not get to the shop soon.

Review: 13w / 13w; 8w / 8w. Matched negated-target twin of `KI02b`, holding negation-free contexts fixed.

### KI02i (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI02e` | parent=`KI02e`)

**Context1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.

**Context2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.

**Target1:** The teal trolley finishes its route later.

**Target2:** The purple trolley finishes its route later.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI02e`, holding contexts fixed and querying the longer-route trolley.

### KI03a (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Nora trails a milk pickup going forward and pedals faster than it.

**Context2:** Nora trails a milk pickup going forward and pedals slower than it.

**Target1:** The space between Nora and the pickup shrinks.

**Target2:** The space between Nora and the pickup grows.

Review: 12w / 12w; 8w / 8w. Street baseline contrasting faster vs. slower trailing cyclist behind a pickup.

### KI03b (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A rear streetcar follows a lead streetcar down one track at a brisker clip.

**Context2:** A rear streetcar follows a lead streetcar down one track at a gentler clip.

**Target1:** The rear streetcar closes in steadily.

**Target2:** The rear streetcar drops farther behind.

Review: 14w / 14w; 6w / 6w. Transit baseline contrasting brisker vs. gentler trailing streetcar along one track.

### KI03c (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.

**Context2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.

**Target1:** Sam catches up near the rear bumper.

**Target2:** Sam drops far behind the rolling forklift.

Review: 14w / 14w; 7w / 7w. Warehouse baseline testing catching up vs. falling behind a moving forklift.

### KI03d (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `terrier_swifter_vs_slower_rabbit` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A terrier chases a rabbit along a straight hedge and runs swifter than the rabbit.

**Context2:** A terrier chases a rabbit along a straight hedge and runs slower than the rabbit.

**Target1:** Every stride narrows the rabbit's lead.

**Target2:** Every stride widens the rabbit's lead.

Review: 15w / 15w; 6w / 6w. Yard animal baseline testing closing vs. widening separation during a chase.

### KI03e (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `skaters_faster_vs_slower_coach_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two skaters trail a coach. The tan skater moves faster than the coach while the pink skater moves slower.

**Context2:** Two skaters trail a coach. The pink skater moves faster than the coach while the tan skater moves slower.

**Target1:** The tan skater catches up to the coach.

**Target2:** The pink skater catches up to the coach.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`tan` ↔ `pink`) testing faster vs. slower trailing skater.

### KI03f (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `carts_faster_vs_slower_tug_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two supply carts follow a tug. The striped cart rolls faster than the tug while the spotted cart rolls slower.

**Context2:** Two supply carts follow a tug. The spotted cart rolls faster than the tug while the striped cart rolls slower.

**Target1:** The spotted cart lags farther behind the tug.

**Target2:** The striped cart lags farther behind the tug.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slower trailing cart.

### KI03g (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI03b` | parent=`KI03b`)

**Context1:** A rear streetcar trails a lead streetcar down one track at a quicker rate.

**Context2:** A rear streetcar trails a lead streetcar down one track at a milder rate.

**Target1:** The rear streetcar closes in steadily.

**Target2:** The rear streetcar drops farther behind.

Review: 14w / 14w; 6w / 6w. Matched synonym-predicate twin of `KI03b`, holding targets fixed.

### KI03h (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/8 | control=`target_form` | target_form=`negated` | setting=`warehouse_factory_shipping` | matched=`KI03c` | parent=`KI03c`)

**Context1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.

**Context2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.

**Target1:** Sam does not drop behind the forklift.

**Target2:** Sam does not catch up to the bumper.

Review: 14w / 14w; 7w / 8w. Matched negated-target twin of `KI03c`, holding negation-free contexts fixed.

### KI03i (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | control=`tense` | tense=`past` | setting=`street_cycling_paths` | matched=`KI03a` | parent=`KI03a`)

**Context1:** Nora trailed a milk pickup going forward and pedaled faster than it.

**Context2:** Nora trailed a milk pickup going forward and pedaled slower than it.

**Target1:** The space between Nora and the pickup shrank.

**Target2:** The space between Nora and the pickup grew.

Review: 12w / 12w; 8w / 8w. Matched past-tense twin of `KI03a`.

### KI04a (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.

**Context2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.

**Target1:** Eli walks along the driveway briskly.

**Target2:** Eli walks along the driveway slowly.

Review: 15w / 16w; 6w / 6w. Household reverse diagnostic inferring walking speed from driveway trip duration.

### KI04b (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `kayak_quick_vs_long_cove_infer_distance` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Nora rows at one steady rhythm across a calm cove and lands on shore quickly.

**Context2:** Nora rows at one steady rhythm across a calm cove and spends hours crossing over.

**Target1:** A nearby cove beach was Nora's target.

**Target2:** A distant cove beach was Nora's target.

Review: 15w / 15w; 7w / 7w. Recreation reverse diagnostic inferring route distance from crossing duration at constant rhythm.

### KI04c (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `cyclist_closing_vs_losing_trolley_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Maya follows a city streetcar down one lane and steadily closes the open gap behind.

**Context2:** Maya follows a city streetcar down one lane and watches the streetcar pull far ahead.

**Target1:** Maya pedals quicker than the streetcar.

**Target2:** Maya pedals slower than the streetcar.

Review: 15w / 15w; 6w / 6w. Street reverse diagnostic inferring relative trailing speed from closing vs. widening gap.

### KI04d (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:6/6 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A forklift rolls at one fixed rate down the aisle and finishes its haul in moments.

**Context2:** A forklift rolls at one fixed rate down the aisle and takes quite a while.

**Target1:** Its assigned bay sits close by.

**Target2:** Its assigned bay sits far away.

Review: 16w / 15w; 6w / 6w. Warehouse reverse diagnostic inferring bay distance from haul time at fixed rate.

### KI04e (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `rail_fast_vs_slow_station_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter rail leaves town for the harbor and pulls into the station right away.

**Context2:** A commuter rail leaves town for the harbor and takes forever to reach the station.

**Target1:** Rapid speed carries the rail downtown.

**Target2:** Sluggish speed drags the rail downtown.

Review: 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring steady rail speed from trip duration.

### KI04f (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.

**Context2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.

**Target1:** The maroon shuttle runs at a higher speed.

**Target2:** The navy shuttle runs at a higher speed.

Review: 18w / 18w; 8w / 8w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring faster shuttle from arrival order.

### KI04g (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two couriers cycle equally fast. The dotted bike finishes its errand early while the plain bike finishes much later.

**Context2:** Two couriers cycle equally fast. The plain bike finishes its errand early while the dotted bike finishes much later.

**Target1:** The dotted bike covers a shorter street route.

**Target2:** The plain bike covers a shorter street route.

Review: 19w / 19w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring shorter route at equal steady speed.

### KI04h (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI04g` | parent=`KI04g`)

**Context1:** Two couriers cycle equally fast. The plain bike finishes much later while the dotted bike finishes its errand early.

**Context2:** Two couriers cycle equally fast. The dotted bike finishes much later while the plain bike finishes its errand early.

**Target1:** The dotted bike covers a shorter street route.

**Target2:** The plain bike covers a shorter street route.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `KI04g`, preserving every word while naming the shorter-route bike second.

### KI04i (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI04a` | parent=`KI04a`)

**Context1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.

**Context2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.

**Target1:** Eli strides down the drive swiftly.

**Target2:** Eli strolls down the drive sluggishly.

Review: 15w / 16w; 6w / 6w. Matched target-synonym twin of `KI04a`, holding contexts fixed.

### KI04j (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`transit_commute` | matched=`KI04f` | parent=`KI04f`)

**Context1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.

**Context2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.

**Target1:** The navy shuttle runs at a lower speed.

**Target2:** The maroon shuttle runs at a lower speed.

Review: 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI04f`, holding contexts fixed and querying the slower shuttle.

### KI04k (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:6/6 | control=`tense` | tense=`past` | setting=`warehouse_factory_shipping` | matched=`KI04d` | parent=`KI04d`)

**Context1:** A forklift rolled at one fixed rate down the aisle and finished its haul in moments.

**Context2:** A forklift rolled at one fixed rate down the aisle and took quite a while.

**Target1:** Its assigned bay sat close by.

**Target2:** Its assigned bay sat far away.

Review: 16w / 15w; 6w / 6w. Matched past-tense twin of `KI04d`.

### KI05a (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** The driver inside a moving commuter tram slams the brakes abruptly.

**Context2:** The driver inside a stopped commuter tram presses the throttle abruptly.

**Target1:** A hanging grab strap swings forward.

**Target2:** A hanging grab strap swings backward.

Review: 11w / 11w; 6w / 6w. Transit baseline contrasting braking vs. surging on a hanging tram strap.

### KI05b (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya carries a level tray with an upright cup and halts abruptly.

**Context2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.

**Target1:** The cup tips toward the front edge.

**Target2:** The cup tips back toward her chest.

Review: 12w / 13w; 7w / 7w. Non-vehicle household baseline testing cup inertia when a server halts vs. lunges.

### KI05c (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `pallet_jack_stop_vs_jerk_cartons` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A rolling pallet jack hits a floor bumper and stops dead.

**Context2:** A parked pallet jack is jerked ahead in a sudden rush.

**Target1:** Loose cartons slide toward the front lip.

**Target2:** Loose cartons slide toward the rear lip.

Review: 11w / 11w; 7w / 7w. Warehouse baseline testing loose cargo slide on abrupt stop vs. abrupt forward jerk.

### KI05d (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wheelbarrow_halt_vs_yank_water_passive` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/11, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A rolling garden wheelbarrow full of water is stopped abruptly against a curb.

**Context2:** A standing garden wheelbarrow full of water is yanked abruptly ahead.

**Target1:** Water splashes over the front rim.

**Target2:** Water splashes over the back rim.

Review: 13w / 11w; 6w / 6w. Passive yard baseline testing water slosh during abrupt wheelbarrow stop vs. yank.

### KI05e (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`household_yard_everyday`)

**Context1:** Loose marbles ride two rolling wagons. The white wagon brakes hard while the black wagon speeds up hard.

**Context2:** Loose marbles ride two rolling wagons. The black wagon brakes hard while the white wagon speeds up hard.

**Target1:** The marble on the white wagon rolls forward.

**Target2:** The marble on the black wagon rolls forward.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`white` ↔ `black` on wagons) contrasting braking vs. accelerating rolling wagons.

### KI05f (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `sleds_halt_vs_jerk_rider_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Riders sit on two sliding sleds. The crimson sled halts suddenly while the violet sled jerks swiftly ahead.

**Context2:** Riders sit on two sliding sleds. The violet sled halts suddenly while the crimson sled jerks swiftly ahead.

**Target1:** The violet sled's rider leans backward.

**Target2:** The crimson sled's rider leans backward.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) querying backward lean on the surging sled.

### KI05g (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`household_yard_everyday` | matched=`KI05e` | parent=`KI05e`)

**Context1:** Loose marbles ride two rolling wagons. The black wagon speeds up hard while the white wagon brakes hard.

**Context2:** Loose marbles ride two rolling wagons. The white wagon speeds up hard while the black wagon brakes hard.

**Target1:** The marble on the white wagon rolls forward.

**Target2:** The marble on the black wagon rolls forward.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI05e`, preserving every word while naming the braking wagon second.

### KI05h (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI05a` | parent=`KI05a`)

**Context1:** The operator inside a moving commuter tram hits the brakes suddenly.

**Context2:** The operator inside a stopped commuter tram pushes the throttle suddenly.

**Target1:** A hanging grab strap swings forward.

**Target2:** A hanging grab strap swings backward.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `KI05a`, holding targets fixed.

### KI05i (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI05b` | parent=`KI05b`)

**Context1:** Maya carries a level tray with an upright cup and halts abruptly.

**Context2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.

**Target1:** The cup leans forward over the rim.

**Target2:** The cup leans rearward toward Maya.

Review: 12w / 13w; 7w / 6w. Matched target-synonym twin of `KI05b`, holding contexts fixed.

### KI06a (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:8/8 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli moves a lunch trolley smoothly straight down a hallway.

**Context2:** Eli moves a lunch trolley sharply around a tight corner.

**Target1:** The soup bowl stays centered on the tray.

**Target2:** The soup bowl slides toward the outer rim.

Review: 10w / 10w; 8w / 8w. Household baseline holding verb `moves` fixed while contrasting straight hall vs. tight corner.

### KI06b (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:5/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A wide riverboat sails smoothly straight across the open channel.

**Context2:** A wide riverboat sails sharply around a narrow harbor corner.

**Target1:** Standing riders remain balanced upright.

**Target2:** Standing riders lean toward the outside rail.

Review: 10w / 10w; 5w / 7w. Transit baseline holding verb `sails` fixed while contrasting straight crossing vs. sharp turn.

### KI06c (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `skater_straight_vs_curve_satchel` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Nora glides smoothly straight down the rink carrying a loose satchel.

**Context2:** Nora glides swiftly around a banked corner carrying a loose satchel.

**Target1:** The satchel hangs calmly beside her hip.

**Target2:** The satchel swings wide toward the outer boards.

Review: 11w / 11w; 7w / 8w. Recreation baseline holding verbs fixed while contrasting straight glide vs. banked corner.

### KI06d (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `dolly_straight_vs_corner_toolbox` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/8 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Leo guides a loaded dolly smoothly straight down a flat warehouse aisle.

**Context2:** Leo guides a loaded dolly quickly past a sharp aisle corner.

**Target1:** An untied toolbox sits firmly in place.

**Target2:** An untied toolbox shifts toward the outside edge.

Review: 12w / 11w; 7w / 8w. Warehouse baseline holding verb `guides` fixed across straight aisle vs. sharp corner.

### KI06e (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.

**Context2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.

**Target1:** Boxes inside the maroon van slide right.

**Target2:** Boxes inside the navy van slide right.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-side outward slide during left vs. right turns.

### KI06f (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `food_trucks_right_vs_left_swerve_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Loose pans ride two food trucks. The white truck swerves hard right while the black truck swerves hard left.

**Context2:** Loose pans ride two food trucks. The black truck swerves hard right while the white truck swerves hard left.

**Target1:** Pans inside the white truck slide left.

**Target2:** Pans inside the black truck slide left.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black` on food trucks) testing leftward outward slide on a sharp right swerve.

### KI06g (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI06a` | parent=`KI06a`)

**Context1:** A lunch trolley is moved smoothly straight down a hallway by Eli.

**Context2:** A lunch trolley is moved sharply around a tight corner by Eli.

**Target1:** The soup bowl stays centered on the tray.

**Target2:** The soup bowl slides toward the outer rim.

Review: 12w / 12w; 8w / 8w. Matched passive-voice twin of `KI06a`, holding targets fixed.

### KI06h (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`transit_commute` | matched=`KI06b` | parent=`KI06b`)

**Context1:** A wide riverboat sails smoothly straight across the open channel.

**Context2:** A wide riverboat sails sharply around a narrow harbor corner.

**Target1:** Standing riders do not lean outward.

**Target2:** Standing riders do not remain upright.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `KI06b`, holding negation-free contexts fixed.

### KI06i (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_cycling_paths` | matched=`KI06e` | parent=`KI06e`)

**Context1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.

**Context2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.

**Target1:** Boxes inside the navy van slide left.

**Target2:** Boxes inside the maroon van slide left.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI06e`, holding contexts fixed and querying leftward slide.

### KI07a (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `beanbag_loop_vs_release` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya whirls a dense beanbag on a cord in a steady loop.

**Context2:** Maya whirls a dense beanbag on a cord and lets go suddenly.

**Target1:** The beanbag keeps curving around Maya.

**Target2:** The beanbag shoots away straight ahead.

Review: 12w / 12w; 6w / 6w. Recreation baseline contrasting continuous cord tether vs. sudden release.

### KI07b (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A glass marble rolls fast inside a closed circular tin on the floor.

**Context2:** A glass marble rolls fast out of a curved spout onto a flat floor.

**Target1:** The marble keeps tracing the inner wall.

**Target2:** The marble heads straight across the tile.

Review: 13w / 14w; 7w / 7w. Household baseline contrasting closed circular wall vs. open exit onto flat tile.

### KI07c (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A wet clump of mud sticks firmly to a fast spinning bike rim.

**Context2:** A wet clump of mud breaks free from a fast spinning bike rim.

**Target1:** The mud keeps circling with the wheel.

**Target2:** The mud flies off in a straight line.

Review: 13w / 13w; 7w / 8w. Street baseline contrasting clinging mud vs. mud released from a spinning tire.

### KI07d (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `washer_closed_ring_vs_open_guide_bench` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:6/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A steel washer slides rapidly around a closed circular groove on a bench.

**Context2:** A steel washer slides rapidly out of a curved chute onto a flat bench.

**Target1:** Continuous curves guide the spinning washer.

**Target2:** Straight motion carries the washer across wood.

Review: 13w / 14w; 6w / 7w. Warehouse baseline contrasting closed circular groove vs. open curved chute onto a flat bench.

### KI07e (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `keys_release_vs_hold_string_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two kids whirl brass keys on strings. One releases the purple string while the other holds the teal string.

**Context2:** Two kids whirl brass keys on strings. One releases the teal string while the other holds the purple string.

**Target1:** The purple key flies off in a straight line.

**Target2:** The teal key flies off in a straight line.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing straight-line tangent flight upon string release.

### KI07f (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marbles_exit_rug_vs_closed_ring_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`household_yard_everyday`)

**Context1:** Two marbles roll in curved rails. The green marble exits onto a flat rug while the yellow marble stays enclosed.

**Context2:** Two marbles roll in curved rails. The yellow marble exits onto a flat rug while the green marble stays enclosed.

**Target1:** The green marble glides straight across the rug.

**Target2:** The yellow marble glides straight across the rug.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) contrasting open flat-rug exit vs. closed ring.

### KI07g (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `beanbag_loop_vs_release` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_track_recreation` | matched=`KI07a` | parent=`KI07a`)

**Context1:** Maya swings a dense beanbag on a cord in a smooth circle.

**Context2:** Maya swings a dense beanbag on a cord and releases it abruptly.

**Target1:** The beanbag keeps curving around Maya.

**Target2:** The beanbag shoots away straight ahead.

Review: 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `KI07a`, holding targets fixed.

### KI07h (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_cycling_paths` | matched=`KI07c` | parent=`KI07c`)

**Context1:** A wet clump of mud sticks firmly to a fast spinning bike rim.

**Context2:** A wet clump of mud breaks free from a fast spinning bike rim.

**Target1:** The mud does not fly off straight.

**Target2:** The mud does not keep circling around.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `KI07c`, holding negation-free contexts fixed.

### KI07i (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | control=`tense` | tense=`past` | setting=`household_yard_everyday` | matched=`KI07b` | parent=`KI07b`)

**Context1:** A glass marble rolled fast inside a closed circular tin on the floor.

**Context2:** A glass marble rolled fast out of a curved spout onto a flat floor.

**Target1:** The marble kept tracing the inner wall.

**Target2:** The marble headed straight across the tile.

Review: 13w / 14w; 7w / 7w. Matched past-tense twin of `KI07b`.

### KI08a (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.

**Context2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.

**Target1:** The shuttle brakes sharply.

**Target2:** The shuttle surges ahead.

Review: 13w / 13w; 4w / 4w. Transit reverse diagnostic inferring braking vs. surging from forward vs. rear cocoa slosh.

### KI08b (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora carries a smooth tray across the kitchen and sees the tall glass tip forward.

**Context2:** Nora carries a smooth tray across the kitchen and sees the tall glass tip backward.

**Target1:** Nora comes to a sudden stop.

**Target2:** Nora steps ahead in a rush.

Review: 15w / 15w; 6w / 6w. Non-vehicle household reverse diagnostic inferring sudden halt vs. forward rush from glass tip.

### KI08c (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `stopper_straight_vs_circle_infer_release` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A whirled rubber stopper on a cord suddenly shoots straight toward the bleachers.

**Context2:** A whirled rubber stopper on a cord sweeps evenly around in a circle.

**Target1:** The player lets the cord slip free.

**Target2:** The player still grips the cord tightly.

Review: 13w / 13w; 7w / 7w. Recreation reverse diagnostic inferring cord release vs. continued hold from straight vs. circular flight.

### KI08d (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `moped_pouch_calm_vs_swing_infer_turn` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A canvas pouch hangs steadily vertical beneath a moving moped handlebar.

**Context2:** A canvas pouch swings far sideways beneath a moving moped handlebar.

**Target1:** The moped glides along a straight lane.

**Target2:** The moped whips around a tight bend.

Review: 11w / 11w; 7w / 7w. Street reverse diagnostic inferring straight lane vs. sharp turn from hanging pouch swing.

### KI08e (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `wheelbarrow_splash_lip_infer_halt_vs_jerk` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:6/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the front lip.

**Context2:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the back lip.

**Target1:** An abrupt stop jolts the wheelbarrow.

**Target2:** A swift forward jerk pulls the wheelbarrow.

Review: 17w / 17w; 6w / 7w. Yard reverse diagnostic inferring abrupt stop vs. sudden forward jerk from water splash.

### KI08f (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.

**Context2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.

**Target1:** The tan flatbed turns sharply left.

**Target2:** The pink flatbed turns sharply left.

Review: 19w / 19w; 6w / 6w. Exact word-bag reverse swap (`tan` ↔ `pink`) inferring sharp left turn from rightward crate slide.

### KI08g (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Riders stand in two rolling vans. Riders pitch forward in the striped van and pitch backward in the spotted van.

**Context2:** Riders stand in two rolling vans. Riders pitch forward in the spotted van and pitch backward in the striped van.

**Target1:** The spotted van accelerates abruptly.

**Target2:** The striped van accelerates abruptly.

Review: 20w / 20w; 5w / 5w. Exact word-bag reverse swap (`striped` ↔ `spotted`) querying the surging van from backward rider pitch.

### KI08h (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI08g` | parent=`KI08g`)

**Context1:** Riders stand in two rolling vans. Riders pitch backward in the spotted van and pitch forward in the striped van.

**Context2:** Riders stand in two rolling vans. Riders pitch backward in the striped van and pitch forward in the spotted van.

**Target1:** The spotted van accelerates abruptly.

**Target2:** The striped van accelerates abruptly.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `KI08g`, preserving every word while flipping clause order.

### KI08i (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI08a` | parent=`KI08a`)

**Context1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.

**Context2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.

**Target1:** The driver hits the shuttle brakes.

**Target2:** The driver speeds the shuttle up.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `KI08a`, holding contexts fixed.

### KI08j (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI08f` | parent=`KI08f`)

**Context1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.

**Context2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.

**Target1:** The pink flatbed turns sharply right.

**Target2:** The tan flatbed turns sharply right.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `KI08f`, holding contexts fixed and querying the right-turning flatbed.

### KI08k (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | control=`tense` | tense=`past` | setting=`household_yard_everyday` | matched=`KI08b` | parent=`KI08b`)

**Context1:** Nora carried a smooth tray across the kitchen and saw the tall glass tip forward.

**Context2:** Nora carried a smooth tray across the kitchen and saw the tall glass tip backward.

**Target1:** Nora came to a sudden stop.

**Target2:** Nora stepped ahead in a rush.

Review: 15w / 15w; 6w / 6w. Matched past-tense twin of `KI08b`.

### KI09a (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya walks briskly along a gently gliding airport walkway in its travel direction.

**Context2:** Maya walks briskly along a gently gliding airport walkway against its travel direction.

**Target1:** Maya moves past the wall signs rapidly.

**Target2:** Maya moves past the wall signs gradually.

Review: 13w / 13w; 7w / 7w. Transit baseline contrasting walking with vs. against a gently gliding walkway.

### KI09b (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `escalator_climb_vs_stand_upward` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo climbs the rising steps steadily on an upward mall escalator.

**Context2:** Leo stands motionless on one rising step of an upward mall escalator.

**Target1:** Upper floor arrival happens much sooner.

**Target2:** Upper floor arrival takes extra time.

Review: 11w / 12w; 6w / 6w. Transit baseline contrasting climbing vs. standing still on an ascending escalator.

### KI09c (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `tractor_with_vs_against_factory_conveyor` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A toy tractor rolls briskly on a gently moving conveyor in the conveyor's direction.

**Context2:** A toy tractor rolls briskly on a gently moving conveyor opposite the conveyor's direction.

**Target1:** The tractor sweeps past the bench swiftly.

**Target2:** The tractor inches past the bench slowly.

Review: 14w / 14w; 7w / 7w. Warehouse baseline contrasting rolling with vs. opposite a slowly moving conveyor.

### KI09d (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `rug_puppy_with_vs_against_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A flat runner rug is pulled gently down the hall while a puppy trots with the pull.

**Context2:** A flat runner rug is pulled gently down the hall while a puppy trots against the pull.

**Target1:** Quick progress carries the puppy past doors.

**Target2:** Slow progress carries the puppy past doors.

Review: 17w / 17w; 7w / 7w. Passive household baseline testing puppy headway with vs. against a gently dragged rug.

### KI09e (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Both bots roll equally on a moving ramp. The crimson bot goes with it while the violet bot opposes it.

**Context2:** Both bots roll equally on a moving ramp. The violet bot goes with it while the crimson bot opposes it.

**Target1:** The crimson bot crosses the room faster.

**Target2:** The violet bot crosses the room faster.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`crimson` ↔ `violet`) comparing equal-speed bots going with vs. against a moving ramp.

### KI09f (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.

**Context2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.

**Target1:** The red board passes the dock sooner.

**Target2:** The blue board passes the dock sooner.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) testing forward vs. backward rolling on a cruising barge.

### KI09g (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`warehouse_factory_shipping` | matched=`KI09e` | parent=`KI09e`)

**Context1:** Both bots roll equally on a moving ramp. The violet bot opposes it while the crimson bot goes with it.

**Context2:** Both bots roll equally on a moving ramp. The crimson bot opposes it while the violet bot goes with it.

**Target1:** The crimson bot crosses the room faster.

**Target2:** The violet bot crosses the room faster.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `KI09e`, preserving every word while naming the faster bot second.

### KI09h (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI09a` | parent=`KI09a`)

**Context1:** Maya strides swiftly over a gently moving airport walkway with its travel direction.

**Context2:** Maya strides swiftly over a gently moving airport walkway opposite its travel direction.

**Target1:** Maya moves past the wall signs rapidly.

**Target2:** Maya moves past the wall signs gradually.

Review: 13w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI09a`, holding targets fixed.

### KI09i (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`transit_commute` | matched=`KI09f` | parent=`KI09f`)

**Context1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.

**Context2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.

**Target1:** The blue board passes the dock later.

**Target2:** The red board passes the dock later.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI09f`, holding contexts fixed and querying the slower board.

### KI10a (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.

**Context2:** Eli stands stiffly on a running gym treadmill with its backward moving track.

**Target1:** Eli stays level beside the gym wall.

**Target2:** Eli gets carried toward the rear edge.

Review: 14w / 13w; 7w / 7w. Gym baseline contrasting canceling treadmill motion vs. standing still.

### KI10b (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `escalator_up_offset_vs_ride_down` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/11, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Nora climbs upward on a descending escalator at the steps' exact downward rate.

**Context2:** Nora rides passively on one moving step of a descending escalator.

**Target1:** Nora remains beside the same glass post.

**Target2:** Nora descends smoothly toward the lobby.

Review: 13w / 11w; 7w / 6w. Transit baseline contrasting climbing at a descending escalator's rate vs. riding passively.

### KI10c (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.

**Context2:** A wheeled robot rests still on a gliding conveyor with locked wheels.

**Target1:** One ceiling lamp stays right above it.

**Target2:** The sorting chute draws nearer every second.

Review: 12w / 12w; 7w / 7w. Warehouse baseline contrasting reverse-canceling motion vs. riding along on a conveyor.

### KI10d (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:7/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Sam pulls a runner rug smoothly back while a hamster walks ahead at the rug's rate.

**Context2:** Sam pulls a runner rug smoothly back while a hamster sits motionless on the cloth.

**Target1:** The sofa leg stays right beside it.

**Target2:** The open doorway slides steadily closer.

Review: 16w / 15w; 7w / 6w. Household baseline contrasting walking ahead at a pulled rug's rate vs. sitting still.

### KI10e (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `wagons_cancel_vs_sit_carousel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** On a moving baggage belt, the green wagon rolls back at belt speed while the yellow wagon sits still.

**Context2:** On a moving baggage belt, the yellow wagon rolls back at belt speed while the green wagon sits still.

**Target1:** The green wagon stays beside the wall post.

**Target2:** The yellow wagon stays beside the wall post.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) testing canceling baggage-belt motion vs. sitting still.

### KI10f (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `bots_cancel_vs_idle_line_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two bots ride a factory line. The dotted bot drives back at line speed while the plain bot stands idle.

**Context2:** Two bots ride a factory line. The plain bot drives back at line speed while the dotted bot stands idle.

**Target1:** The plain bot gets carried toward the dock.

**Target2:** The dotted bot gets carried toward the dock.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) querying the idle bot carried along by the factory line.

### KI10g (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/17, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI10d` | parent=`KI10d`)

**Context1:** A runner rug is pulled smoothly back by Sam while a hamster walks ahead at the rug's rate.

**Context2:** A runner rug is pulled smoothly back by Sam while a hamster sits motionless on the cloth.

**Target1:** The sofa leg stays right beside it.

**Target2:** The open doorway slides steadily closer.

Review: 18w / 17w; 7w / 6w. Matched passive-voice twin of `KI10d`, holding targets fixed.

### KI10h (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_track_recreation` | matched=`KI10a` | parent=`KI10a`)

**Context1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.

**Context2:** Eli stands stiffly on a running gym treadmill with its backward moving track.

**Target1:** Eli holds one spot beside the wall.

**Target2:** Eli drifts away toward the far end.

Review: 14w / 13w; 7w / 7w. Matched target-synonym twin of `KI10a`, holding contexts fixed.

### KI10i (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | setting=`warehouse_factory_shipping` | matched=`KI10c` | parent=`KI10c`)

**Context1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.

**Context2:** A wheeled robot rests still on a gliding conveyor with locked wheels.

**Target1:** It does not drift toward the chute.

**Target2:** It does not stay under one lamp.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `KI10c`, holding negation-free contexts fixed.

### KI11a (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Sam pedals just as fast beside a city streetcar heading the same direction.

**Context2:** Sam pedals just as fast beside a city streetcar heading the opposite direction.

**Target1:** Sam stays even with one side window.

**Target2:** Sam sweeps past every side window swiftly.

Review: 13w / 13w; 7w / 7w. Street baseline contrasting equal-speed same-direction vs. opposite-direction passing.

### KI11b (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:8/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Two sprinters run equally briskly in neighboring lanes going one way together.

**Context2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.

**Target1:** They hold shoulder to shoulder down the track.

**Target2:** They flash past each other in a blink.

Review: 12w / 11w; 8w / 8w. Track baseline contrasting side-by-side equal rate vs. opposite-direction passing.

### KI11c (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Two harbor ferries cruise equally swiftly along parallel buoys heading one way.

**Context2:** Two harbor ferries cruise equally swiftly along parallel buoys heading opposite ways.

**Target1:** Each cabin window stays aligned across water.

**Target2:** Both hulls zip past each other rapidly.

Review: 12w / 12w; 7w / 7w. Harbor baseline contrasting equal-speed parallel ferries going the same vs. opposite ways.

### KI11d (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `skaters_same_vs_toward_park_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Two roller skaters glide equally swiftly down parallel paths heading one way together.

**Context2:** Two roller skaters glide equally swiftly down parallel paths heading directly toward each other.

**Target1:** Both skaters remain abreast along the path.

**Target2:** Both skaters cross paths in an instant.

Review: 13w / 14w; 7w / 7w. Park-lane baseline holding verbs fixed across equal-speed same-way glide vs. head-on passing.

### KI11e (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `kayaks_keep_pace_vs_toward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Maya rows across calm water. The tan kayak keeps pace beside her while the pink kayak rows toward her.

**Context2:** Maya rows across calm water. The pink kayak keeps pace beside her while the tan kayak rows toward her.

**Target1:** The pink kayak flashes past Maya rapidly.

**Target2:** The tan kayak flashes past Maya rapidly.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) querying the opposing kayak passing rapidly.

### KI11f (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclists_keep_pace_vs_toward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Eli skates steadily down a boardwalk. The crimson cyclist keeps pace alongside while the violet cyclist pedals toward him.

**Context2:** Eli skates steadily down a boardwalk. The violet cyclist keeps pace alongside while the crimson cyclist pedals toward him.

**Target1:** Eli keeps the crimson cyclist right beside him.

**Target2:** Eli keeps the violet cyclist right beside him.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing which cyclist stays abreast of a skater.

### KI11g (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_cycling_paths` | matched=`KI11a` | parent=`KI11a`)

**Context1:** Sam cycles equally swiftly alongside a city streetcar moving the same way.

**Context2:** Sam cycles equally swiftly alongside a city streetcar moving the opposite way.

**Target1:** Sam stays even with one side window.

**Target2:** Sam sweeps past every side window swiftly.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI11a`, holding targets fixed.

### KI11h (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | control=`target_form` | target_form=`negated` | setting=`sports_track_recreation` | matched=`KI11b` | parent=`KI11b`)

**Context1:** Two sprinters run equally briskly in neighboring lanes going one way together.

**Context2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.

**Target1:** They do not flash past each other.

**Target2:** They do not hold side by side.

Review: 12w / 11w; 7w / 7w. Matched negated-target twin of `KI11b`, holding negation-free contexts fixed.

### KI11i (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`transit_commute` | matched=`KI11c` | parent=`KI11c`)

**Context1:** Two harbor ferries cruised equally swiftly along parallel buoys heading one way.

**Context2:** Two harbor ferries cruised equally swiftly along parallel buoys heading opposite ways.

**Target1:** Each cabin window stayed aligned across water.

**Target2:** Both hulls zipped past each other rapidly.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `KI11c`.

### KI12a (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.

**Context2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.

**Target1:** Both trains travel in the same direction.

**Target2:** The trains travel in opposite directions.

Review: 16w / 16w; 7w / 6w. Transit reverse diagnostic inferring same vs. opposite travel direction at equal speed.

### KI12b (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `treadmill_level_vs_drift_infer_rate` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya jogs forward on a running treadmill and remains right beside the side window.

**Context2:** Maya jogs forward on a running treadmill and drifts steadily toward the rear roller.

**Target1:** Maya matches the moving track's speed.

**Target2:** Maya runs slower than the moving track.

Review: 14w / 14w; 6w / 7w. Gym reverse diagnostic inferring jogger-vs.-track speed from stationary vs. rearward drift.

### KI12c (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `cyclists_abreast_vs_cross_infer_heading` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Two cyclists ride equally swiftly in adjacent lanes and stay abreast past three blocks.

**Context2:** Two cyclists ride equally swiftly in adjacent lanes and flash past each other instantly.

**Target1:** Both cyclists ride the same way.

**Target2:** Both cyclists ride opposite ways.

Review: 14w / 14w; 6w / 5w. Street reverse diagnostic inferring same vs. opposite cycling heading from passing speed.

### KI12d (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Sam walks briskly on a gently moving walkway and sweeps past the pillar signs rapidly.

**Context2:** Sam walks briskly on a gently moving walkway and inches past the pillar signs gradually.

**Target1:** The walkway glides along Sam's path.

**Target2:** The walkway glides against Sam's path.

Review: 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring walkway travel direction from brisk walker's ground speed.

### KI12e (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `puppy_rug_frame_infer_pull_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A puppy trots forward on a pulled hallway rug and stays level with the doorframe.

**Context2:** A puppy trots forward on a pulled hallway rug and shoots swiftly past the doorframe.

**Target1:** The rug slides opposite the puppy's path.

**Target2:** The rug slides along the puppy's path.

Review: 15w / 15w; 7w / 7w. Household reverse diagnostic inferring rug pull direction from puppy's progress past doorframe.

### KI12f (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two carts ride a forward conveyor. The maroon cart stays by a wall mark while the navy cart zooms past.

**Context2:** Two carts ride a forward conveyor. The navy cart stays by a wall mark while the maroon cart zooms past.

**Target1:** The maroon cart drives backward against it.

**Target2:** The navy cart drives backward against it.

Review: 20w / 20w; 7w / 7w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring backward driving from staying by a wall mark.

### KI12g (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.

**Context2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.

**Target1:** The yellow scull travels opposite Leo's course.

**Target2:** The green scull travels opposite Leo's course.

Review: 19w / 19w; 7w / 7w. Exact word-bag reverse swap (`green` ↔ `yellow`) inferring opposite heading at equal speed.

### KI12h (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`warehouse_factory_shipping` | matched=`KI12f` | parent=`KI12f`)

**Context1:** Two carts ride a forward conveyor. The navy cart zooms past while the maroon cart stays by a wall mark.

**Context2:** Two carts ride a forward conveyor. The maroon cart zooms past while the navy cart stays by a wall mark.

**Target1:** The maroon cart drives backward against it.

**Target2:** The navy cart drives backward against it.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `KI12f`, preserving every word while naming the reversing cart second.

### KI12i (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI12a` | parent=`KI12a`)

**Context1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.

**Context2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.

**Target1:** Both trains move the same way.

**Target2:** The trains move opposing ways.

Review: 16w / 16w; 6w / 5w. Matched target-synonym twin of `KI12a`, holding contexts fixed.

### KI12j (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_track_recreation` | matched=`KI12g` | parent=`KI12g`)

**Context1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.

**Context2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.

**Target1:** The green scull follows Leo's own course.

**Target2:** The yellow scull follows Leo's own course.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI12g`, holding contexts fixed and querying the same-course scull.

### KI12k (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | control=`tense` | tense=`past` | setting=`transit_commute` | matched=`KI12d` | parent=`KI12d`)

**Context1:** Sam walked briskly on a gently moving walkway and swept past the pillar signs rapidly.

**Context2:** Sam walked briskly on a gently moving walkway and inched past the pillar signs gradually.

**Target1:** The walkway glided along Sam's path.

**Target2:** The walkway glided against Sam's path.

Review: 15w / 15w; 6w / 6w. Matched past-tense twin of `KI12d`.

### KI13a (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya tosses a brass coin straight up while her closed ferry glides smoothly onward.

**Context2:** Maya tosses a brass coin straight up just as her closed ferry brakes sharply.

**Target1:** The coin falls back into her open hand.

**Target2:** The coin lands in front of her hand.

Review: 14w / 14w; 8w / 8w. Transit baseline contrasting smooth ferry cruise vs. abrupt braking during a coin toss.

### KI13b (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `sleeper_car_steady_vs_surge_acorn` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo flicks an acorn straight up inside a closed sleeper car cruising evenly.

**Context2:** Leo flicks an acorn straight up just as his closed sleeper car surges rapidly.

**Target1:** The acorn drops cleanly onto his palm.

**Target2:** The acorn falls behind his shoulder.

Review: 13w / 14w; 7w / 6w. Transit baseline contrasting steady railcar cruise vs. abrupt forward surge during a toss.

### KI13c (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora flips a firm grape straight up while walking steadily down her quiet hallway.

**Context2:** Nora flips a firm grape straight up and stops dead right after releasing it.

**Target1:** The grape drops back into her fingers.

**Target2:** The grape hits the rug in front.

Review: 14w / 14w; 7w / 7w. Non-vehicle household baseline testing motion inheritance during steady walking vs. abrupt halt.

### KI13d (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `skater_walnut_glide_vs_scrape_passive` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A small walnut is tossed straight upward by a skater coasting smoothly across ice.

**Context2:** A small walnut is tossed straight upward by a skater braking abruptly across ice.

**Target1:** The walnut lands back inside his glove.

**Target2:** The walnut hits ice ahead of his skates.

Review: 14w / 14w; 7w / 8w. Passive recreation baseline testing smooth ice glide vs. abrupt blade braking during a toss.

### KI13e (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** As riders toss keys up in two vans, the brown van brakes sharply while the gray van surges forward.

**Context2:** As riders toss keys up in two vans, the gray van brakes sharply while the brown van surges forward.

**Target1:** The key in the brown van lands ahead.

**Target2:** The key in the gray van lands ahead.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) contrasting braking vs. surging vans during key tosses.

### KI13f (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `railcars_steady_vs_surge_pebble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Clerks toss dense pebbles up in two rolling railcars. The white railcar cruises evenly while the black railcar surges ahead.

**Context2:** Clerks toss dense pebbles up in two rolling railcars. The black railcar cruises evenly while the white railcar surges ahead.

**Target1:** The black railcar's pebble lands behind.

**Target2:** The white railcar's pebble lands behind.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (`white` ↔ `black` on railcars) querying the surging railcar's rearward landing.

### KI13g (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI13e` | parent=`KI13e`)

**Context1:** As riders toss keys up in two vans, the gray van surges forward while the brown van brakes sharply.

**Context2:** As riders toss keys up in two vans, the brown van surges forward while the gray van brakes sharply.

**Target1:** The key in the brown van lands ahead.

**Target2:** The key in the gray van lands ahead.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `KI13e`, preserving every word while naming the braking van second.

### KI13h (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/16, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`transit_commute` | matched=`KI13a` | parent=`KI13a`)

**Context1:** A brass coin is tossed straight up by Maya while her closed ferry glides smoothly onward.

**Context2:** A brass coin is tossed straight up by Maya just as her closed ferry brakes sharply.

**Target1:** The coin falls back into her open hand.

**Target2:** The coin lands in front of her hand.

Review: 16w / 16w; 8w / 8w. Matched passive-voice twin of `KI13a`, holding targets fixed.

### KI13i (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_yard_everyday` | matched=`KI13c` | parent=`KI13c`)

**Context1:** Nora tosses a firm grape straight upward while striding evenly down her quiet hallway.

**Context2:** Nora tosses a firm grape straight upward and halts abruptly right after releasing it.

**Target1:** The grape drops back into her fingers.

**Target2:** The grape hits the rug in front.

Review: 14w / 14w; 7w / 7w. Matched synonym-predicate twin of `KI13c`, holding targets fixed.

### KI14a (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Eli glides swiftly along a low zip line and drops a beanbag over a ring.

**Context2:** Eli hangs completely still on a low zip line and drops a beanbag over a ring.

**Target1:** The beanbag hits grass past the ring.

**Target2:** The beanbag hits grass inside the ring.

Review: 15w / 16w; 7w / 7w. Recreation baseline contrasting gliding vs. stationary low zip-line beanbag release.

### KI14b (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora drops a dense apple right over a trail marker from a trotting horse.

**Context2:** Nora drops a dense apple right over a trail marker from a halted horse.

**Target1:** Dirt past the marker catches the apple.

**Target2:** Dirt at the marker catches the apple.

Review: 14w / 14w; 7w / 7w. Ridden-animal baseline contrasting trotting vs. halted horse release over a trail marker.

### KI14c (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `crow_flying_vs_perched_acorn_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:8/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A swiftly flying crow at branch height drops an acorn directly above a garden bench.

**Context2:** A still perched crow at branch height drops an acorn directly above a garden bench.

**Target1:** The acorn lands on grass beyond the bench.

**Target2:** The acorn strikes right onto the bench.

Review: 15w / 15w; 8w / 7w. Flying-bird baseline contrasting level flight vs. perched release at equal height.

### KI14d (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `jogger_early_vs_overhead_bucket_drop` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Sam jogs briskly toward a floor bucket and releases a chalk block just before the rim.

**Context2:** Sam jogs briskly toward a floor bucket and releases a chalk block right above the rim.

**Target1:** The block arcs neatly into the bucket.

**Target2:** The block sails well past the bucket.

Review: 16w / 16w; 7w / 7w. Everyday jogger baseline holding verbs fixed across early vs. overhead release.

### KI14e (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.

**Context2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.

**Target1:** The parcel from the purple bike overshoots its mat.

**Target2:** The parcel from the teal bike overshoots its mat.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing parcel overshoot from a rolling vs. stopped bike.

### KI14f (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `dogs_trotting_vs_still_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Over sidewalk cracks, two dogs drop heavy sticks. The striped dog trots briskly while the spotted dog stands still.

**Context2:** Over sidewalk cracks, two dogs drop heavy sticks. The spotted dog trots briskly while the striped dog stands still.

**Target1:** The striped dog's stick lands past its crack.

**Target2:** The spotted dog's stick lands past its crack.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) testing forward carry of a stick dropped by a trotting dog.

### KI14g (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_track_recreation` | matched=`KI14a` | parent=`KI14a`)

**Context1:** Eli zips briskly along a low zip line and releases a beanbag over a ring.

**Context2:** Eli pauses motionless on a low zip line and releases a beanbag over a ring.

**Target1:** The beanbag hits grass past the ring.

**Target2:** The beanbag hits grass inside the ring.

Review: 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `KI14a`, holding targets fixed.

### KI14h (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI14b` | parent=`KI14b`)

**Context1:** Nora drops a dense apple right over a trail marker from a trotting horse.

**Context2:** Nora drops a dense apple right over a trail marker from a halted horse.

**Target1:** The apple lands beyond the trail marker.

**Target2:** The apple lands right on the marker.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI14b`, holding contexts fixed.

### KI14i (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`street_cycling_paths` | matched=`KI14e` | parent=`KI14e`)

**Context1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.

**Context2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.

**Target1:** The parcel from the teal bike hits its mat.

**Target2:** The parcel from the purple bike hits its mat.

Review: 19w / 19w; 9w / 9w. Matched converse-polarity twin of `KI14e`, holding contexts fixed and querying the stopped bike's parcel.

### KI15a (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.

**Context2:** Nora steps off a parked porch wagon onto the grass on both feet.

**Target1:** Nora stumbles forward along the wagon's path.

**Target2:** Nora lands steadily in one spot.

Review: 14w / 13w; 7w / 6w. Yard baseline contrasting stepping off a rolling vs. parked porch wagon.

### KI15b (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Leo hops off a briskly coasting skateboard onto the lawn with stiff knees.

**Context2:** Leo hops off a halted skateboard onto the lawn with stiff knees.

**Target1:** Forward motion carries Leo several quick steps.

**Target2:** Steady balance roots Leo where he lands.

Review: 13w / 12w; 7w / 7w. Street baseline contrasting hopping off a coasting vs. halted skateboard.

### KI15c (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.

**Context2:** Maya steps straight off a stopped walkway onto fixed floor tile.

**Target1:** She pitches ahead over the tile.

**Target2:** She stays steady right beside the edge.

Review: 12w / 11w; 6w / 7w. Transit baseline contrasting stepping off a moving vs. stopped walkway onto fixed floor.

### KI15d (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `dolly_rolling_vs_parked_dismount` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Sam jumps down off a slowly rolling loading dolly onto smooth concrete.

**Context2:** Sam jumps down off a parked loading dolly onto smooth concrete.

**Target1:** Sam lurches ahead along the concrete aisle.

**Target2:** Sam holds steady on one concrete square.

Review: 12w / 11w; 7w / 7w. Warehouse baseline contrasting stepping down from a rolling vs. parked loading dolly.

### KI15e (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `flatbed_forward_vs_backward_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** From a rolling flatbed, two kids throw equally hard. The dotted ball flies forward while the plain ball flies backward.

**Context2:** From a rolling flatbed, two kids throw equally hard. The plain ball flies forward while the dotted ball flies backward.

**Target1:** The dotted ball moves faster over the ground.

**Target2:** The plain ball moves faster over the ground.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) comparing equal-effort forward vs. backward throws from a moving flatbed.

### KI15f (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `rickshaw_forward_vs_back_ring_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** From a rolling rickshaw, friends toss rings equally hard. The red ring flies forward while the blue ring flies back.

**Context2:** From a rolling rickshaw, friends toss rings equally hard. The blue ring flies forward while the red ring flies back.

**Target1:** The blue ring moves more slowly over asphalt.

**Target2:** The red ring moves more slowly over asphalt.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower ground speed of the backward-tossed ring.

### KI15g (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_yard_everyday` | matched=`KI15a` | parent=`KI15a`)

**Context1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.

**Context2:** Nora steps off a parked porch wagon onto the grass on both feet.

**Target1:** Nora does not land steadily in place.

**Target2:** Nora does not stumble ahead off balance.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `KI15a`, holding negation-free contexts fixed.

### KI15h (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:8/7 | control=`target_form` | target_form=`negated` | setting=`transit_commute` | matched=`KI15c` | parent=`KI15c`)

**Context1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.

**Context2:** Maya steps straight off a stopped walkway onto fixed floor tile.

**Target1:** She does not stay steady at the edge.

**Target2:** She does not pitch ahead over tile.

Review: 12w / 11w; 8w / 7w. Matched negated-target twin of `KI15c`, holding negation-free contexts fixed.

### KI15i (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | control=`tense` | tense=`past` | setting=`street_cycling_paths` | matched=`KI15b` | parent=`KI15b`)

**Context1:** Leo hopped off a briskly coasting skateboard onto the lawn with stiff knees.

**Context2:** Leo hopped off a halted skateboard onto the lawn with stiff knees.

**Target1:** Forward motion carried Leo several quick steps.

**Target2:** Steady balance rooted Leo where he landed.

Review: 13w / 12w; 7w / 7w. Matched past-tense twin of `KI15b`.

### KI16a (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.

**Context2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.

**Target1:** The subway glides at a steady rate.

**Target2:** The subway hits its brakes during flight.

Review: 18w / 18w; 7w / 7w. Transit reverse diagnostic inferring steady cruise vs. braking from airborne key landing.

### KI16b (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `hallway_coin_palm_vs_behind_infer_stride` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya flips a coin straight up while walking inside and catches it cleanly in her palm.

**Context2:** Maya flips a coin straight up while walking inside and watches it drop behind her heel.

**Target1:** One steady stride guides Maya forward.

**Target2:** A sudden speedup quickens Maya's stride.

Review: 16w / 16w; 6w / 6w. Household reverse diagnostic inferring steady walk vs. sudden speedup from coin landing.

### KI16c (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `courier_parcel_past_vs_mat_infer_bike` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A courier lets go right above a porch mat and the heavy parcel strikes past the mat.

**Context2:** A courier lets go right above a porch mat and the heavy parcel lands squarely on it.

**Target1:** A coasting bike carries the courier forward.

**Target2:** A parked curb stop holds the courier still.

Review: 17w / 17w; 7w / 8w. Street reverse diagnostic inferring rolling bike vs. stationary wait from parcel landing.

### KI16d (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `crow_acorn_past_vs_bench_infer_flight` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/16, T:6/8 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A crow drops an acorn directly above a bench and it hits grass well past the wood.

**Context2:** A crow drops an acorn directly above a bench and it strikes squarely onto the wood.

**Target1:** Swift flight carries the crow overhead.

**Target2:** A still branch holds the crow in place.

Review: 17w / 16w; 6w / 8w. Animal reverse diagnostic inferring bird flight vs. stationary perch from acorn impact spot.

### KI16e (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Eli steps down off a loading dolly onto concrete and stumbles ahead several hasty paces.

**Context2:** Eli steps down off a loading dolly onto concrete and plants both boots cleanly in place.

**Target1:** The dolly still rolls forward.

**Target2:** The dolly stands completely parked.

Review: 15w / 16w; 5w / 5w. Warehouse reverse diagnostic inferring rolling vs. parked dolly from dismount stumble.

### KI16f (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Over floor hoops, runners drop beanbags. The white bag lands past its hoop while the black bag lands inside.

**Context2:** Over floor hoops, runners drop beanbags. The black bag lands past its hoop while the white bag lands inside.

**Target1:** The runner dropping the white bag is jogging ahead.

**Target2:** The runner dropping the black bag is jogging ahead.

Review: 19w / 19w; 9w / 9w. Exact word-bag reverse swap (`white` ↔ `black` on beanbags) inferring moving runner from beanbag overshoot.

### KI16g (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.

**Context2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.

**Target1:** The boxcar carrying the dotted bolt surges ahead.

**Target2:** The boxcar carrying the plain bolt surges ahead.

Review: 20w / 20w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring forward surge from rearward bolt landing.

### KI16h (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`sports_track_recreation` | matched=`KI16f` | parent=`KI16f`)

**Context1:** Over floor hoops, runners drop beanbags. The black bag lands inside while the white bag lands past its hoop.

**Context2:** Over floor hoops, runners drop beanbags. The white bag lands inside while the black bag lands past its hoop.

**Target1:** The runner dropping the white bag is jogging ahead.

**Target2:** The runner dropping the black bag is jogging ahead.

Review: 19w / 19w; 9w / 9w. Strict mention-order twin of `KI16f`, preserving every word while naming the overshooting bag second.

### KI16i (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI16a` | parent=`KI16a`)

**Context1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.

**Context2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.

**Target1:** The subway keeps an even speed.

**Target2:** The subway slows sharply in midair.

Review: 18w / 18w; 6w / 6w. Matched target-synonym twin of `KI16a`, holding contexts fixed.

### KI16j (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI16g` | parent=`KI16g`)

**Context1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.

**Context2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.

**Target1:** The boxcar carrying the plain bolt brakes hard.

**Target2:** The boxcar carrying the dotted bolt brakes hard.

Review: 20w / 20w; 8w / 8w. Matched converse-polarity twin of `KI16g`, holding contexts fixed and querying the braking boxcar.

### KI16k (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:5/5 | control=`tense` | tense=`past` | setting=`warehouse_factory_shipping` | matched=`KI16e` | parent=`KI16e`)

**Context1:** Eli stepped down off a loading dolly onto concrete and stumbled ahead several hasty paces.

**Context2:** Eli stepped down off a loading dolly onto concrete and planted both boots cleanly in place.

**Target1:** The dolly still rolled forward.

**Target2:** The dolly stood completely parked.

Review: 15w / 16w; 5w / 5w. Matched past-tense twin of `KI16e`.

### KI17a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | cue_alignment=`aligned` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI17b`)

**Context1:** Leaving together for the porch, the huge brown dog sprints while the tiny gray dog strolls.

**Context2:** Leaving together for the porch, the huge gray dog sprints while the tiny brown dog strolls.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Aligned-cue core pair (`brown` ↔ `gray`) pairing huge size with sprinting vs. tiny size with strolling.

### KI17b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | cue_alignment=`conflicting` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI17a`)

**Context1:** Leaving together for the porch, the tiny brown dog sprints while the huge gray dog strolls.

**Context2:** Leaving together for the porch, the tiny gray dog sprints while the huge brown dog strolls.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Conflicting-cue core twin of `KI17a` on identical targets; tiny sprinting dog beats huge strolling dog.

### KI17c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** Along one straight road, Maya drives a compact buggy rapidly across town.

**Context2:** Along one straight road, Maya drives a giant freight rig sluggishly across town.

**Target1:** Her errand ends very quickly.

**Target2:** Her errand drags on endlessly.

Review: 12w / 13w; 5w / 5w. Active conflicting street baseline opposing compact rapid buggy against giant sluggish rig.

### KI17d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.

**Context2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.

**Target1:** The landing pier draws near quickly.

**Target2:** Long minutes pass before the pier nears.

Review: 14w / 14w; 6w / 7w. Passive conflicting recreation baseline holding verb `piloted` fixed across small swift skiff vs. massive slow yacht.

### KI17e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `jack_vs_forklift_speed_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Two loaders leave for the ramp together. A compact crimson jack zips swiftly while a bulky violet forklift creeps slowly.

**Context2:** Two loaders leave for the ramp together. A compact violet jack zips swiftly while a bulky crimson forklift creeps slowly.

**Target1:** The crimson jack reaches the ramp first.

**Target2:** The violet jack reaches the ramp first.

Review: 20w / 20w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing compact fast jack against bulky slow forklift.

### KI17f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `shuttle_vs_railcar_speed_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** Two vehicles depart one stop together. A small dotted shuttle glides briskly while a jumbo plain railcar crawls lazily.

**Context2:** Two vehicles depart one stop together. A small plain shuttle glides briskly while a jumbo dotted railcar crawls lazily.

**Target1:** The plain railcar pulls into the depot last.

**Target2:** The dotted railcar pulls into the depot last.

Review: 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (`dotted` ↔ `plain`) querying the slower jumbo railcar.

### KI17g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI17a, KI17h` | parent=`KI17a`)

**Context1:** Leaving together for the porch, the tiny gray dog strolls while the huge brown dog sprints.

**Context2:** Leaving together for the porch, the tiny brown dog strolls while the huge gray dog sprints.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17a` (aligned, faster dog second); completes 2×2 grid `KI17`.

### KI17h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI17b, KI17g` | parent=`KI17b`)

**Context1:** Leaving together for the porch, the huge gray dog strolls while the tiny brown dog sprints.

**Context2:** Leaving together for the porch, the huge brown dog strolls while the tiny gray dog sprints.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17b` (conflicting, faster dog second); completes 2×2 grid `KI17`.

### KI17i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/15, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | matched=`KI17c` | parent=`KI17c`)

**Context1:** Along one straight road, a compact buggy is driven rapidly across town by Maya.

**Context2:** Along one straight road, a giant freight rig is driven sluggishly across town by Maya.

**Target1:** Her errand ends very quickly.

**Target2:** Her errand drags on endlessly.

Review: 14w / 15w; 5w / 5w. Matched passive-voice twin of `KI17c`, holding targets fixed.

### KI17j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI17d` | parent=`KI17d`)

**Context1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.

**Context2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.

**Target1:** Long minutes do not pass before arrival.

**Target2:** The landing pier does not draw close.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `KI17d`, holding negation-free contexts fixed.

### KI18a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | cue_alignment=`aligned` | setting=`transit_commute` | grid=`KI18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI18b`)

**Context1:** The fast purple tram brakes abruptly while the slow teal tram cruises steadily onward.

**Context2:** The fast teal tram brakes abruptly while the slow purple tram cruises steadily onward.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Aligned-cue core pair (`purple` ↔ `teal`) pairing fast braking tram against slow steady tram.

### KI18b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | cue_alignment=`conflicting` | setting=`transit_commute` | grid=`KI18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI18a`)

**Context1:** The slow purple tram brakes abruptly while the fast teal tram cruises steadily onward.

**Context2:** The slow teal tram brakes abruptly while the fast purple tram cruises steadily onward.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Conflicting-cue core twin of `KI18a` on identical targets; slow braking tram causes lurch while fast steady tram does not.

### KI18c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_yard_everyday`)

**Context1:** Sam carries an open soup bowl slowly and stops dead in his tracks.

**Context2:** Sam carries an open soup bowl briskly at one smooth steady jog.

**Target1:** Hot broth sloshes over the front lip.

**Target2:** Calm broth stays level inside the bowl.

Review: 13w / 12w; 7w / 7w. Active conflicting household baseline opposing slow abrupt stop against brisk steady jog.

### KI18d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.

**Context2:** A fast highway coach cruises along smoothly at one unvarying speed.

**Target1:** Loose luggage slides forward across the floor.

**Target2:** Loose luggage stays calm on the floor.

Review: 12w / 11w; 7w / 7w. Conflicting street baseline opposing slow braking jeep against fast steady coach.

### KI18e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.

**Context2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.

**Target1:** Wrenches slide ahead on the green flatbed.

**Target2:** Wrenches slide ahead on the yellow flatbed.

Review: 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`green` ↔ `yellow`) opposing creeping abruptly-stopping flatbed against swift steady flatbed.

### KI18f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `sleds_gentle_halt_vs_swift_smooth_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Loose mittens rest on two sleds. The gentle striped sled halts abruptly while the swift spotted sled coasts smoothly.

**Context2:** Loose mittens rest on two sleds. The gentle spotted sled halts abruptly while the swift striped sled coasts smoothly.

**Target1:** Mittens stay still on the spotted sled.

**Target2:** Mittens stay still on the striped sled.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`striped` ↔ `spotted`) querying undisturbed mittens on the swift smooth sled.

### KI18g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_yard_everyday` | matched=`KI18c` | parent=`KI18c`)

**Context1:** Sam holds an open soup bowl gently and halts abruptly in his tracks.

**Context2:** Sam holds an open soup bowl swiftly at one even steady trot.

**Target1:** Hot broth sloshes over the front lip.

**Target2:** Calm broth stays level inside the bowl.

Review: 13w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI18c`, holding targets fixed.

### KI18h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | matched=`KI18d` | parent=`KI18d`)

**Context1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.

**Context2:** A fast highway coach cruises along smoothly at one unvarying speed.

**Target1:** Unstrapped bags shift ahead over the deck.

**Target2:** Unstrapped bags rest still upon the deck.

Review: 12w / 11w; 7w / 7w. Matched target-synonym twin of `KI18d`, holding contexts fixed.

### KI18i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | matched=`KI18e` | parent=`KI18e`)

**Context1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.

**Context2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.

**Target1:** Wrenches stay still on the yellow flatbed.

**Target2:** Wrenches stay still on the green flatbed.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `KI18e`, holding contexts fixed and querying undisturbed wrenches.

### KI18j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`transit_commute` | supplement=`dissociation` | grid=`KI18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI18a` | parent=`KI18a`)

**Context1:** The slow teal tram cruises steadily onward while the fast purple tram brakes abruptly.

**Context2:** The slow purple tram cruises steadily onward while the fast teal tram brakes abruptly.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18a` (aligned, braking tram second); completes 2×2 grid `KI18`.

### KI18k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`transit_commute` | supplement=`dissociation` | grid=`KI18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI18b` | parent=`KI18b`)

**Context1:** The fast teal tram cruises steadily onward while the slow purple tram brakes abruptly.

**Context2:** The fast purple tram cruises steadily onward while the slow teal tram brakes abruptly.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18b` (conflicting, braking tram second); completes 2×2 grid `KI18`.

### KI19a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | cue_alignment=`aligned` | setting=`street_cycling_paths` | grid=`KI19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI19b`)

**Context1:** Starting apart, the tan scooters zip toward each other while the pink scooters crawl ahead at one pace.

**Context2:** Starting apart, the pink scooters zip toward each other while the tan scooters crawl ahead at one pace.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Aligned-cue core pair (`tan` ↔ `pink`) pairing fast opposing scooters against slow same-way scooters.

### KI19b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | cue_alignment=`conflicting` | setting=`street_cycling_paths` | grid=`KI19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI19a`)

**Context1:** Starting apart, the tan scooters crawl toward each other while the pink scooters zip ahead at one pace.

**Context2:** Starting apart, the pink scooters crawl toward each other while the tan scooters zip ahead at one pace.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Conflicting-cue core twin of `KI19a` on identical targets; slow opposing scooters close gap while fast same-way scooters do not.

### KI19c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Two distant skaters glide slowly straight toward each other across the rink.

**Context2:** Two distant skaters glide rapidly one way at equal rate across the rink.

**Target1:** Both skaters meet midway across the ice.

**Target2:** Wide ice stays open between both skaters.

Review: 12w / 13w; 7w / 7w. Conflicting recreation baseline holding verb `glide` fixed across slow approach vs. fast equal-rate same-way glide.

### KI19d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/14, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** Two distant river barges move gently toward each other along one channel.

**Context2:** Two distant river barges move rapidly one way at equal speed along one channel.

**Target1:** Both hulls cross paths shortly.

**Target2:** Both hulls keep wide open water.

Review: 12w / 14w; 5w / 6w. Conflicting transit baseline holding verb `move` fixed across slow opposing barges vs. fast same-way barges.

### KI19e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_yard_everyday`)

**Context1:** Both pairs begin far apart across grass. White puppies toddle face to face while black puppies sprint ahead equally.

**Context2:** Both pairs begin far apart across grass. Black puppies toddle face to face while white puppies sprint ahead equally.

**Target1:** The white puppies meet along the lawn.

**Target2:** The black puppies meet along the lawn.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`white` ↔ `black` on puppies) opposing slow approach against fast equal-pace sprinting.

### KI19f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `trolleys_creep_toward_vs_race_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Both pairs start apart. Red trolleys creep toward each other while blue trolleys race one way equally fast.

**Context2:** Both pairs start apart. Blue trolleys creep toward each other while red trolleys race one way equally fast.

**Target1:** The blue trolleys keep their wide spacing.

**Target2:** The red trolleys keep their wide spacing.

Review: 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`red` ↔ `blue`) querying the fast same-way trolleys keeping their gap.

### KI19g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI19c` | parent=`KI19c`)

**Context1:** Two distant skaters coast gently straight toward each other across the rink.

**Context2:** Two distant skaters coast swiftly one way at equal speed across the rink.

**Target1:** Both skaters meet midway across the ice.

**Target2:** Wide ice stays open between both skaters.

Review: 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI19c`, holding targets fixed.

### KI19h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/14, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`transit_commute` | matched=`KI19d` | parent=`KI19d`)

**Context1:** Two distant river barges move gently toward each other along one channel.

**Context2:** Two distant river barges move rapidly one way at equal speed along one channel.

**Target1:** Both hulls do not stay far apart.

**Target2:** Both hulls do not cross paths soon.

Review: 12w / 14w; 7w / 7w. Matched negated-target twin of `KI19d`, holding negation-free contexts fixed.

### KI19i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`household_yard_everyday` | matched=`KI19e` | parent=`KI19e`)

**Context1:** Both pairs began far apart across grass. White puppies toddled face to face while black puppies sprinted ahead equally.

**Context2:** Both pairs began far apart across grass. Black puppies toddled face to face while white puppies sprinted ahead equally.

**Target1:** The white puppies met along the lawn.

**Target2:** The black puppies met along the lawn.

Review: 19w / 19w; 7w / 7w. Matched past-tense twin of `KI19e`.

### KI19j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_cycling_paths` | supplement=`dissociation` | grid=`KI19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI19a` | parent=`KI19a`)

**Context1:** Starting apart, the pink scooters crawl ahead at one pace while the tan scooters zip toward each other.

**Context2:** Starting apart, the tan scooters crawl ahead at one pace while the pink scooters zip toward each other.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19a` (aligned, approaching scooters second); completes 2×2 grid `KI19`.

### KI19k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | supplement=`dissociation` | grid=`KI19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI19b` | parent=`KI19b`)

**Context1:** Starting apart, the pink scooters zip ahead at one pace while the tan scooters crawl toward each other.

**Context2:** Starting apart, the tan scooters zip ahead at one pace while the pink scooters crawl toward each other.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19b` (conflicting, approaching scooters second); completes 2×2 grid `KI19`.

### KI20a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | setting=`warehouse_factory_shipping` | grid=`KI20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI20b`)

**Context1:** At equal height, fast carts drop heavy maroon bolts while slow carts drop light navy bolts.

**Context2:** At equal height, fast carts drop heavy navy bolts while slow carts drop light maroon bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Aligned-cue core pair (`maroon` ↔ `navy`) pairing fast cart + heavy bolts against slow cart + light bolts.

### KI20b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | grid=`KI20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI20a`)

**Context1:** At equal height, fast carts drop light maroon bolts while slow carts drop heavy navy bolts.

**Context2:** At equal height, fast carts drop light navy bolts while slow carts drop heavy maroon bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Conflicting-cue core twin of `KI20a` on identical targets; light bolts from fast carts outdistance heavy bolts from slow carts.

### KI20c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** A swift track runner drops a tiny brass ring from waist level over chalk.

**Context2:** A slow park walker drops a hefty iron block from waist level over chalk.

**Target1:** The falling metal strikes well past chalk.

**Target2:** The falling metal strikes right near chalk.

Review: 14w / 14w; 7w / 7w. Conflicting recreation baseline holding verb `drops` fixed across swift runner's tiny ring vs. slow walker's hefty block.

### KI20d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/8 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** A brisk cyclist releases a light steel coin from low bar height over a line.

**Context2:** A slow rider releases a heavy lead sinker from low bar height over a line.

**Target1:** Forward carry takes the metal far beyond.

**Target2:** A brief fall leaves the metal close by.

Review: 15w / 15w; 7w / 8w. Conflicting street baseline holding verb `releases` fixed across brisk cyclist's light coin vs. slow rider's heavy sinker.

### KI20e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.

**Context2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.

**Target1:** The brown stones fly farther past their drop.

**Target2:** The gray stones fly farther past their drop.

Review: 18w / 18w; 8w / 8w. Conflicting exact word-bag swap (`brown` ↔ `gray`) on ridden ponies dissociating inherited speed from stone weight.

### KI20f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cable_cars_brisk_light_vs_slow_heavy_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** At equal low clearance, brisk lifts drop light crimson washers while slow lifts drop heavy violet washers.

**Context2:** At equal low clearance, brisk lifts drop light violet washers while slow lifts drop heavy crimson washers.

**Target1:** The violet washers settle closer beneath release.

**Target2:** The crimson washers settle closer beneath release.

Review: 17w / 17w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) querying heavy washers from slow lifts landing closer.

### KI20g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI20c` | parent=`KI20c`)

**Context1:** A swift track runner drops a tiny brass ring from waist level over chalk.

**Context2:** A slow park walker drops a hefty iron block from waist level over chalk.

**Target1:** The released piece hits far beyond chalk.

**Target2:** The released piece hits close beside chalk.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI20c`, holding contexts fixed.

### KI20h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI20e` | parent=`KI20e`)

**Context1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.

**Context2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.

**Target1:** The gray stones land closer to their drop.

**Target2:** The brown stones land closer to their drop.

Review: 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI20e`, holding contexts fixed and querying shorter carry.

### KI20i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/8 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_cycling_paths` | matched=`KI20d` | parent=`KI20d`)

**Context1:** A brisk cyclist released a light steel coin from low bar height over a line.

**Context2:** A slow rider released a heavy lead sinker from low bar height over a line.

**Target1:** Forward carry took the metal far beyond.

**Target2:** A brief fall left the metal close by.

Review: 15w / 15w; 7w / 8w. Matched past-tense twin of `KI20d`.

### KI20j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`warehouse_factory_shipping` | supplement=`dissociation` | grid=`KI20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI20a` | parent=`KI20a`)

**Context1:** At equal height, slow carts drop light navy bolts while fast carts drop heavy maroon bolts.

**Context2:** At equal height, slow carts drop light maroon bolts while fast carts drop heavy navy bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20a` (aligned, fast-cart bolts second); completes 2×2 grid `KI20`.

### KI20k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | supplement=`dissociation` | grid=`KI20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI20b` | parent=`KI20b`)

**Context1:** At equal height, slow carts drop heavy navy bolts while fast carts drop light maroon bolts.

**Context2:** At equal height, slow carts drop heavy maroon bolts while fast carts drop light navy bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20b` (conflicting, fast-cart bolts second); completes 2×2 grid `KI20`.
