# Physical dynamics: gravity_and_slopes

Compiled release `physical_dynamics_v0_4` containing **160 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **81 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `gravity_and_slopes` | `free_fall_and_vertical_motion` | 4 | 17 | 30 (17 + 13) | 20.00% |
| `gravity_and_slopes` | `slope_direction_and_gravity` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `gravity_and_slopes` | `slope_steepness_and_height` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `gravity_and_slopes` | `launch_and_falling_trajectories` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `gravity_and_slopes` | `gravity_and_slopes_dissociation` | 4 | 16 | 43 (16 + 27) | 20.00% |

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
