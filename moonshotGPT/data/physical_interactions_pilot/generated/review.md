# Physical Interactions — All 5 Families (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **719 pairs** across **5 families**, **26 skills**, **89 sub-scenarios**, and **367 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `applied_forces` | `force_direction_and_motion` | 4 | 18 | 25 (18 + 7) | 4.00% |
| `applied_forces` | `force_magnitude` | 3 | 9 | 15 (9 + 6) | 4.00% |
| `applied_forces` | `mass_and_inertia` | 3 | 10 | 17 (10 + 7) | 4.00% |
| `applied_forces` | `combining_and_opposing_forces` | 4 | 12 | 18 (12 + 6) | 4.00% |
| `applied_forces` | `applied_force_dissociation` | 3 | 10 | 16 (10 + 6) | 4.00% |
| `collisions_and_reciprocity` | `reciprocal_forces_and_recoil` | 4 | 22 | 37 (22 + 15) | 3.33% |
| `collisions_and_reciprocity` | `collision_momentum_transfer` | 4 | 16 | 28 (16 + 12) | 3.33% |
| `collisions_and_reciprocity` | `mass_asymmetry_in_interactions` | 3 | 15 | 27 (15 + 12) | 3.33% |
| `collisions_and_reciprocity` | `impact_duration_and_cushioning` | 3 | 12 | 24 (12 + 12) | 3.33% |
| `collisions_and_reciprocity` | `collision_and_reciprocity_dissociation` | 4 | 16 | 38 (16 + 22) | 3.33% |
| `collisions_and_reciprocity` | `solidity_and_passage` | 5 | 17 | 43 (20 + 23) | 3.33% |
| `friction` | `kinetic_friction_and_stopping` | 3 | 15 | 28 (15 + 13) | 4.00% |
| `friction` | `static_friction_and_grip` | 4 | 18 | 34 (18 + 16) | 4.00% |
| `friction` | `load_and_rolling_vs_sliding` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `friction` | `friction_direction_and_opposition` | 4 | 13 | 29 (13 + 16) | 4.00% |
| `friction` | `friction_dissociation` | 3 | 13 | 30 (13 + 17) | 4.00% |
| `thermal_interactions` | `heat_flow_and_equilibrium` | 3 | 15 | 36 (15 + 21) | 4.00% |
| `thermal_interactions` | `heat_transfer_modes_and_barriers` | 4 | 17 | 30 (17 + 13) | 4.00% |
| `thermal_interactions` | `phase_changes_and_rubbing_heat` | 4 | 17 | 30 (17 + 13) | 4.00% |
| `thermal_interactions` | `thermal_rates_and_capacity` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `thermal_interactions` | `thermal_dissociation` | 3 | 12 | 29 (12 + 17) | 4.00% |
| `attraction_and_repulsion` | `magnetic_orientation_and_alignment` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `attraction_and_repulsion` | `electrostatic_charge_interactions` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `attraction_and_repulsion` | `distance_and_barriers` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `attraction_and_repulsion` | `magnetic_response_and_reciprocity` | 3 | 13 | 26 (13 + 13) | 4.00% |
| `attraction_and_repulsion` | `attraction_repulsion_dissociation` | 3 | 12 | 29 (12 + 17) | 4.00% |

## Family: `applied_forces` (59 scenes, 91 pairs)

### AF01a (skill=`force_direction_and_motion` | sub=`onset_direction` | `cart_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:6/5 | tier=`simple_baseline`)

**Context1:** A light cart sits before Maya. She pushes it firmly.

**Context2:** A light cart sits before Maya. She pulls it firmly.

**Target1:** The cart rolls away from Maya.

**Target2:** The cart rolls toward Maya.

Review: 10w / 10w; 6w / 5w. Simple single-object baseline testing `pushes → away` vs. `pulls → toward` with zero shared direction words.

### AF01b (skill=`force_direction_and_motion` | sub=`onset_direction` | `puck_two_agents_pull` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** A puck sits on ice between Eli and Maya. Eli pulls it while Maya watches.

**Context2:** A puck sits on ice between Eli and Maya. Maya pulls it while Eli watches.

**Target1:** The puck slides toward Eli.

**Target2:** The puck slides toward Maya.

Review: 15w / 15w; 5w / 5w. Single-puck exact word-bag swap in both contexts and targets.

### AF01c (skill=`force_direction_and_motion` | sub=`onset_direction` | `sled_onset_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/12, T:4/4)

**Context1:** Holding a sled's handle on ice, Ana makes it glide away from her.

**Context2:** Holding a sled's handle on ice, Ana makes it glide toward her.

**Target1:** Ana pushed the sled.

**Target2:** Ana pulled the sled.

Review: 13w / 12w; 4w / 4w. Reverse diagnostic without enumerating push/pull alternatives in the context.

### AF01d (skill=`force_direction_and_motion` | sub=`onset_direction` | `cart_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/5 | control=`context_voice` | context_voice=`passive` | matched=`AF01a` | parent=`AF01a`)

**Context1:** A light cart sits before Maya, and it is pushed firmly by her.

**Context2:** A light cart sits before Maya, and it is pulled firmly by her.

**Target1:** The cart rolls away from Maya.

**Target2:** The cart rolls toward Maya.

Review: 13w / 13w; 6w / 5w. Matched passive-voice twin of `AF01a`, holding targets fixed.

### AF01e (skill=`force_direction_and_motion` | sub=`onset_direction` | `puck_two_agents_pull` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | matched=`AF01b` | parent=`AF01b`)

**Context1:** A puck sits on ice between Eli and Maya. While Maya watches, Eli pulls it.

**Context2:** A puck sits on ice between Eli and Maya. While Eli watches, Maya pulls it.

**Target1:** The puck slides toward Eli.

**Target2:** The puck slides toward Maya.

Review: 15w / 15w; 5w / 5w. Matched clause-order twin of `AF01b`, preserving exact word bag while mentioning the watching agent first.

### AF02a (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `wagon_motion_aligned` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`simple_baseline`)

**Context1:** Sam lightly nudges a rolling wagon along its direction of motion.

**Context2:** Sam lightly nudges a rolling wagon against its direction of motion.

**Target1:** The wagon speeds up.

**Target2:** The wagon slows down.

Review: 11w / 11w; 4w / 4w. Simple single-object baseline without compass directions; `lightly nudges` guarantees slowing down rather than ambiguous reversal.

### AF02b (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `toy_car_contact_side` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline`)

**Context1:** Nora lightly pushes against the back of a rolling toy car.

**Context2:** Nora lightly pushes against the front of a rolling toy car.

**Target1:** The toy car speeds up.

**Target2:** The toy car slows down.

Review: 11w / 11w; 5w / 5w. Everyday contact-side wording; `against` stays fixed in both contexts so `against → slows down` is not a shortcut.

### AF02c (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `carts_push_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control`)

**Context1:** Two carts roll past. Ben lightly nudges the red cart's back and the blue cart's front.

**Context2:** Two carts roll past. Ben lightly nudges the blue cart's back and the red cart's front.

**Target1:** The red cart speeds up.

**Target2:** The blue cart speeds up.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap in both contexts and targets; natural candidate for a `target_polarity` twin (`The blue/red cart slows down.`).

### AF02d (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `cart_nudge_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7)

**Context1:** A cart rolls on a straight track. After Leo's light push, it rolls faster.

**Context2:** A cart rolls on a straight track. After Leo's light push, it rolls slower.

**Target1:** Leo pushed the cart along its motion.

**Target2:** Leo pushed the cart against its motion.

Review: 14w / 14w; 7w / 7w. Reverse diagnostic constrained to a straight track with zero compass words.

### AF02e (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `cyclist_wind_gust` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:4/4 | tier=`simple_baseline`)

**Context1:** A cyclist coasts slowly on a flat path when a strong gust hits from behind.

**Context2:** A cyclist coasts slowly on a flat path when a strong gust hits head-on.

**Target1:** The cyclist speeds up.

**Target2:** The cyclist slows down.

Review: 15w / 14w; 4w / 4w. Non-human wind-force scene diversifying away from human pushes/pulls.

### AF02f (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `carts_push_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`AF02c` | parent=`AF02c`)

**Context1:** Two carts roll past. Ben lightly nudges the red cart's back and the blue cart's front.

**Context2:** Two carts roll past. Ben lightly nudges the blue cart's back and the red cart's front.

**Target1:** The blue cart slows down.

**Target2:** The red cart slows down.

Review: 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `AF02c`, querying the decelerating cart on identical contexts.

### AF02g (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `wagon_motion_aligned` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`AF02a` | parent=`AF02a`)

**Context1:** Sam briefly taps a rolling wagon along its direction of motion.

**Context2:** Sam briefly taps a rolling wagon against its direction of motion.

**Target1:** The wagon speeds up.

**Target2:** The wagon slows down.

Review: 11w / 11w; 4w / 4w. Matched context-verb synonym twin of `AF02a` (`lightly nudges` ↔ `briefly taps`), holding targets fixed.

### AF02h (skill=`force_direction_and_motion` | sub=`with_vs_against_motion` | `toy_car_contact_side` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`AF02b` | parent=`AF02b`)

**Context1:** Nora lightly pushes against the back of a rolling toy car.

**Context2:** Nora lightly pushes against the front of a rolling toy car.

**Target1:** The toy car gains speed.

**Target2:** The toy car loses speed.

Review: 11w / 11w; 5w / 5w. Matched target-synonym twin of `AF02b` (`speeds up`/`slows down` ↔ `gains speed`/`loses speed`).

### AF03a (skill=`force_direction_and_motion` | sub=`rest_inertia` | `cart_rest_inertia` | design=`force_presence__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | tier=`simple_baseline`)

**Context1:** A cart rests on a level floor. Nobody pushes or touches it.

**Context2:** A cart rests on a level floor. Maya pushes it firmly forward.

**Target1:** The cart stays still.

**Target2:** The cart starts rolling.

Review: 12w / 12w; 4w / 4w. Minimal rest-inertia baseline (Newton's 1st law: zero force → stays at rest).

### AF03b (skill=`force_direction_and_motion` | sub=`rest_inertia` | `rubber_duck_rest_inertia` | design=`force_presence__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`simple_baseline`)

**Context1:** A rubber duck floats on a calm pond. No wind blows and nobody touches it.

**Context2:** A rubber duck floats on a calm pond. Maya gives it a gentle push forward.

**Target1:** The rubber duck stays still.

**Target2:** The rubber duck starts drifting.

Review: 15w / 15w; 5w / 5w. Calm-water rest-inertia scene diversifying away from floors/ice.

### AF03c (skill=`force_direction_and_motion` | sub=`rest_inertia` | `swing_rest_reverse` | design=`outcome_swap__negation` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline`)

**Context1:** An empty swing hangs on a calm day, then suddenly starts swinging.

**Context2:** An empty swing hangs on a calm day and stays completely still.

**Target1:** A net force acted on the swing.

**Target2:** No net force acted on the swing.

Review: 12w / 12w; 7w / 7w. Playground-swing reverse diagnostic for rest inertia.

### AF03d (skill=`force_direction_and_motion` | sub=`rest_inertia` | `beads_wire_rest_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** Red and blue beads rest on a level wire. Eli flicks only the red bead.

**Context2:** Red and blue beads rest on a level wire. Eli flicks only the blue bead.

**Target1:** The blue bead stays still.

**Target2:** The red bead stays still.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap querying the untouched bead to avoid a salience shortcut.

### AF03k (skill=`force_direction_and_motion` | sub=`rest_inertia` | `cart_rest_inertia` | design=`force_presence__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | matched=`AF03a` | parent=`AF03a`)

**Context1:** A cart rests on a level floor. Nobody pushes or touches it.

**Context2:** A cart rests on a level floor. Maya pushes it firmly forward.

**Target1:** The cart does not start rolling.

**Target2:** The cart does not stay still.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `AF03a`, holding contexts fixed.

### AF03e (skill=`force_direction_and_motion` | sub=`motion_inertia` | `air_hockey_speed_persistence` | design=`force_presence__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline`)

**Context1:** An air-hockey puck glides across a level table. Nothing touches or pushes it.

**Context2:** An air-hockey puck glides across a level table. Sam lightly pushes its front.

**Target1:** The puck keeps gliding steadily.

**Target2:** The puck slows down immediately.

Review: 13w / 13w; 5w / 5w. Air-hockey puck grounds near-zero friction in an everyday setting so steady coasting is entailed.

### AF03f (skill=`force_direction_and_motion` | sub=`motion_inertia` | `air_hockey_straight_path` | design=`force_presence__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:5/5 | tier=`simple_baseline`)

**Context1:** An air-hockey puck glides straight ahead. Nothing pushes it from either side.

**Context2:** An air-hockey puck glides straight ahead. Eva briefly taps it from the side.

**Target1:** The puck keeps going straight.

**Target2:** The puck shifts off course.

Review: 12w / 13w; 5w / 5w. Directional persistence (Newton's 1st law) with `straight` held fixed in both contexts.

### AF03g (skill=`force_direction_and_motion` | sub=`motion_inertia` | `air_hockey_veer_reverse` | design=`outcome_swap__negation` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:10/9, T:8/8)

**Context1:** An air-hockey puck glides straight, then suddenly veers off course.

**Context2:** An air-hockey puck glides straight and keeps moving straight.

**Target1:** A net sideways force acted on the puck.

**Target2:** No net sideways force acted on the puck.

Review: 10w / 9w; 8w / 8w. Single-puck reverse diagnostic; `net` keeps `T2` strictly entailed even against balanced opposing forces (can simplify to `A/No sideways force` if preferred).

### AF03h (skill=`force_direction_and_motion` | sub=`motion_inertia` | `bowling_ball_release` | design=`force_presence__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:9/7 | tier=`simple_baseline`)

**Context1:** Maya rolls a bowling ball down a smooth alley and lets it go.

**Context2:** Maya rolls a bowling ball down a smooth alley, then pushes back against it.

**Target1:** The ball keeps rolling at nearly the same speed.

**Target2:** The ball slows down noticeably right away.

Review: 13w / 14w; 9w / 7w. Tests Newton's 1st law after release (no continuous push needed to stay in motion).

### AF03i (skill=`force_direction_and_motion` | sub=`motion_inertia` | `sled_balanced_coasting` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/6 | tier=`simple_baseline`)

**Context1:** As a sled glides on ice, equal forward and backward pulls act on it.

**Context2:** As a sled glides on ice, only a steady backward pull acts on it.

**Target1:** The sled keeps gliding at steady speed.

**Target2:** The sled slows down right away.

Review: 14w / 14w; 7w / 6w. Tests that zero net force preserves constant velocity (not just rest).

### AF03j (skill=`force_direction_and_motion` | sub=`motion_inertia` | `marble_tray_carrythrough` | design=`motion_change__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:8/7 | tier=`simple_baseline`)

**Context1:** A marble rides on a flat rolling tray. The tray keeps rolling at steady speed.

**Context2:** A marble rides on a flat rolling tray. The tray brakes to a sudden stop.

**Target1:** The marble stays in place on the tray.

**Target2:** The marble rolls forward on the tray.

Review: 15w / 15w; 8w / 7w. Inertial carry-through when the supporting carrier stops; using a marble avoids static-friction ambiguity.

### AF03l (skill=`force_direction_and_motion` | sub=`motion_inertia` | `bowling_ball_release` | design=`force_presence__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:9/7 | control=`tense` | tense=`past` | matched=`AF03h` | parent=`AF03h`)

**Context1:** Maya rolled a bowling ball down a smooth alley and let it go.

**Context2:** Maya rolled a bowling ball down a smooth alley, then pushed back against it.

**Target1:** The ball kept rolling at nearly the same speed.

**Target2:** The ball slowed down noticeably right away.

Review: 13w / 14w; 9w / 7w. Matched past-tense twin of `AF03h`.

### AF04a (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `cart_push_change` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:6/7 | tier=`simple_baseline`)

**Context1:** Maya pushes a rolling cart steadily, then pushes much harder.

**Context2:** Maya pushes a rolling cart steadily, then pushes much more gently.

**Target1:** The cart picks up speed faster.

**Target2:** The cart picks up speed more slowly.

Review: 10w / 11w; 6w / 7w. Single-object baseline; comparing before vs. after on the same cart cancels out unknown mass for strict entailment.

### AF04b (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`binding_control`)

**Context1:** On ice, Eli pushes identical pucks: the red puck hard and the blue gently.

**Context2:** On ice, Eli pushes identical pucks: the blue puck hard and the red gently.

**Target1:** The red puck speeds up faster.

**Target2:** The blue puck speeds up faster.

Review: 14w / 14w; 6w / 6w. Exact word-bag swap in both contexts and targets; natural candidate for a `target_polarity` twin (`speeds up more slowly`).

### AF04c (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `fan_beach_ball_speed` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/7 | tier=`simple_baseline`)

**Context1:** A fan on medium starts a beach ball rolling, then immediately switches to high.

**Context2:** A fan on medium starts a beach ball rolling, then immediately switches to low.

**Target1:** The beach ball speeds up faster.

**Target2:** The beach ball speeds up more slowly.

Review: 14w / 14w; 6w / 7w. Compare acceleration just after the fan switches from medium to high or low.

### AF04d (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`AF04b` | parent=`AF04b`)

**Context1:** On ice, Eli pushes identical pucks: the red puck hard and the blue gently.

**Context2:** On ice, Eli pushes identical pucks: the blue puck hard and the red gently.

**Target1:** The blue puck speeds up more slowly.

**Target2:** The red puck speeds up more slowly.

Review: 14w / 14w; 7w / 7w. Matched `target_polarity` twin of `AF04b`, querying the slower-accelerating puck on identical contexts.

### AF04e (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`AF04b` | parent=`AF04b`)

**Context1:** On ice, Eli pushes identical pucks: the blue puck gently and the red hard.

**Context2:** On ice, Eli pushes identical pucks: the red puck gently and the blue hard.

**Target1:** The red puck speeds up faster.

**Target2:** The blue puck speeds up faster.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `AF04b` preserving every word while naming the gently pushed puck first.

### AF04f (skill=`force_magnitude` | sub=`accelerating_force_magnitude` | `cart_push_change` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:6/7 | control=`context_voice` | context_voice=`passive` | matched=`AF04a` | parent=`AF04a`)

**Context1:** A rolling cart is pushed steadily by Maya, then pushed much harder.

**Context2:** A rolling cart is pushed steadily by Maya, then pushed much more gently.

**Target1:** The cart picks up speed faster.

**Target2:** The cart picks up speed more slowly.

Review: 12w / 13w; 6w / 7w. Matched passive-voice twin of `AF04a`, holding targets fixed.

### AF05a (skill=`force_magnitude` | sub=`braking_force_magnitude` | `cart_braking_change` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/6 | tier=`simple_baseline`)

**Context1:** Leo pulls back steadily on a rolling cart, then pulls harder.

**Context2:** Leo pulls back steadily on a rolling cart, then pulls more gently.

**Target1:** The cart slows down faster.

**Target2:** The cart slows down more slowly.

Review: 11w / 12w; 5w / 6w. Single-object braking baseline; comparing before vs. after on the same cart cancels out unknown mass.

### AF05b (skill=`force_magnitude` | sub=`braking_force_magnitude` | `carts_braking_magnitude_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`binding_control`)

**Context1:** Identical carts roll equally fast. Sam brakes the red cart hard and the blue gently.

**Context2:** Identical carts roll equally fast. Sam brakes the blue cart hard and the red gently.

**Target1:** The red cart slows down more quickly.

**Target2:** The blue cart slows down more quickly.

Review: 15w / 15w; 7w / 7w. Exact word-bag swap testing opposing-force magnitude so `hard` does not always map to `faster`.

### AF05c (skill=`force_magnitude` | sub=`braking_force_magnitude` | `carts_braking_magnitude_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`AF05b` | parent=`AF05b`)

**Context1:** Identical carts roll equally fast. Sam holds back the red cart firmly and the blue lightly.

**Context2:** Identical carts roll equally fast. Sam holds back the blue cart firmly and the red lightly.

**Target1:** The red cart slows down more quickly.

**Target2:** The blue cart slows down more quickly.

Review: 16w / 16w; 7w / 7w. Matched context-verb synonym twin of `AF05b` (`brakes ... hard/gently` ↔ `holds back ... firmly/lightly`).

### AF06a (skill=`force_magnitude` | sub=`reverse_force_inference` | `cart_speedup_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:4/5 | tier=`simple_baseline`)

**Context1:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much faster.

**Context2:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much more slowly.

**Target1:** Leo started pushing harder.

**Target2:** Leo started pushing more gently.

Review: 13w / 14w; 4w / 5w. Single-object reverse diagnostic; zero `harder`/`gently` wording in the context.

### AF06b (skill=`force_magnitude` | sub=`reverse_force_inference` | `pucks_push_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control`)

**Context1:** As Nora pushes identical pucks on ice, the red puck speeds up faster than the blue.

**Context2:** As Nora pushes identical pucks on ice, the blue puck speeds up faster than the red.

**Target1:** Nora pushes the red puck harder.

**Target2:** Nora pushes the blue puck harder.

Review: 16w / 16w; 6w / 6w. Simultaneous acceleration (`As Nora pushes`) closes the push-duration loophole so stronger force is strictly entailed.

### AF06c (skill=`force_magnitude` | sub=`reverse_force_inference` | `carts_braking_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | tier=`binding_control`)

**Context1:** As Sam pulls back on identical rolling carts, the red cart slows down faster than the blue.

**Context2:** As Sam pulls back on identical rolling carts, the blue cart slows down faster than the red.

**Target1:** Sam pulls harder on the red cart.

**Target2:** Sam pulls harder on the blue cart.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap reverse diagnostic for braking/opposing force magnitude.

### AF06d (skill=`force_magnitude` | sub=`reverse_force_inference` | `swing_push_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/7 | tier=`simple_baseline`)

**Context1:** Maya pushes Leo’s swing twice from rest for equal durations. The second time it goes much higher.

**Context2:** Maya pushes Leo’s swing twice from rest for equal durations. The second time it goes much lower.

**Target1:** Maya pushed harder the second time.

**Target2:** Maya pushed more gently the second time.

Review: 17w / 17w; 6w / 7w. Playground-swing reverse diagnostic inferring stronger vs. gentler push from swing height.

### AF06e (skill=`force_magnitude` | sub=`reverse_force_inference` | `pucks_push_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`tense` | tense=`past` | matched=`AF06b` | parent=`AF06b`)

**Context1:** As Nora pushed identical pucks on ice, the red puck sped up faster than the blue.

**Context2:** As Nora pushed identical pucks on ice, the blue puck sped up faster than the red.

**Target1:** Nora pushed the red puck harder.

**Target2:** Nora pushed the blue puck harder.

Review: 16w / 16w; 6w / 6w. Matched past-tense twin of `AF06b`.

### AF06f (skill=`force_magnitude` | sub=`reverse_force_inference` | `cart_speedup_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:7/6 | control=`target_form` | target_form=`negated` | matched=`AF06a` | parent=`AF06a`)

**Context1:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much faster.

**Context2:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much more slowly.

**Target1:** Leo did not start pushing more gently.

**Target2:** Leo did not start pushing harder.

Review: 13w / 14w; 7w / 6w. Matched negated-target twin of `AF06a`, holding contexts fixed with zero negation in the contexts.

### AF07a (skill=`mass_and_inertia` | sub=`starting_inertia` | `cart_empty_vs_loaded` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:5/5 | tier=`simple_baseline`)

**Context1:** Maya gives an empty shopping cart a gentle push.

**Context2:** Maya gives a brick-filled shopping cart a gentle push.

**Target1:** The cart speeds up quickly.

**Target2:** The cart barely speeds up.

Review: 9w / 9w; 5w / 5w. Short, standalone single-object baseline contrasting empty vs. heavy mass under the same push.

### AF07b (skill=`mass_and_inertia` | sub=`starting_inertia` | `sleds_heavy_light_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`binding_control`)

**Context1:** On ice, Ben gives the light red sled and heavy blue sled equal pulls.

**Context2:** On ice, Ben gives the light blue sled and heavy red sled equal pulls.

**Target1:** The red sled speeds up faster.

**Target2:** The blue sled speeds up faster.

Review: 14w / 14w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### AF07c (skill=`mass_and_inertia` | sub=`starting_inertia` | `fan_empty_vs_full_can` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/4 | tier=`simple_baseline`)

**Context1:** A fan blows briefly on an empty soda can lying sideways on a table.

**Context2:** A fan blows briefly on a full soda can lying sideways on a table.

**Target1:** The can rolls away quickly.

**Target2:** The can barely rolls.

Review: 14w / 14w; 5w / 4w. Non-human fan scene; identical outer dimensions keep wind force equal so mass is cleanly isolated.

### AF07d (skill=`mass_and_inertia` | sub=`starting_inertia` | `swing_empty_vs_adult` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/11, T:5/4 | tier=`simple_baseline`)

**Context1:** Ben gives an empty playground swing a light push.

**Context2:** Ben gives a playground swing holding an adult a light push.

**Target1:** The swing swings out easily.

**Target2:** The swing barely moves.

Review: 9w / 11w; 5w / 4w. Playground-swing starting-inertia baseline contrasting empty vs. occupied mass.

### AF07e (skill=`mass_and_inertia` | sub=`starting_inertia` | `sleds_heavy_light_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`AF07b` | parent=`AF07b`)

**Context1:** On ice, Ben gives the heavy blue sled and light red sled equal pulls.

**Context2:** On ice, Ben gives the heavy red sled and light blue sled equal pulls.

**Target1:** The red sled speeds up faster.

**Target2:** The blue sled speeds up faster.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `AF07b` preserving every word while naming the heavy sled first.

### AF07f (skill=`mass_and_inertia` | sub=`starting_inertia` | `sleds_heavy_light_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`AF07b` | parent=`AF07b`)

**Context1:** On ice, Ben gives the light red sled and heavy blue sled equal pulls.

**Context2:** On ice, Ben gives the light blue sled and heavy red sled equal pulls.

**Target1:** The blue sled speeds up more slowly.

**Target2:** The red sled speeds up more slowly.

Review: 14w / 14w; 7w / 7w. Matched `target_polarity` twin of `AF07b`, querying the slower-accelerating sled on identical contexts.

### AF07g (skill=`mass_and_inertia` | sub=`starting_inertia` | `cart_empty_vs_loaded` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`context_voice` | context_voice=`passive` | matched=`AF07a` | parent=`AF07a`)

**Context1:** An empty shopping cart is given a gentle push by Maya.

**Context2:** A brick-filled shopping cart is given a gentle push by Maya.

**Target1:** The cart speeds up quickly.

**Target2:** The cart barely speeds up.

Review: 11w / 11w; 5w / 5w. Matched passive-voice twin of `AF07a`, holding targets fixed.

### AF07h (skill=`mass_and_inertia` | sub=`starting_inertia` | `swing_empty_vs_adult` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/11, T:5/4 | control=`tense` | tense=`past` | matched=`AF07d` | parent=`AF07d`)

**Context1:** Ben gave an empty playground swing a light push.

**Context2:** Ben gave a playground swing holding an adult a light push.

**Target1:** The swing swung out easily.

**Target2:** The swing barely moved.

Review: 9w / 11w; 5w / 4w. Matched past-tense twin of `AF07d` (`gives`/`swings` ↔ `gave`/`swung`).

### AF08a (skill=`mass_and_inertia` | sub=`stopping_inertia` | `wagon_empty_vs_loaded_stop` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline`)

**Context1:** An empty wagon rolls steadily across a level floor toward Sam.

**Context2:** A brick-filled wagon rolls steadily across a level floor toward Sam.

**Target1:** A gentle backward pull slows the wagon quickly.

**Target2:** A gentle backward pull barely slows the wagon.

Review: 11w / 11w; 8w / 8w. Short, standalone single-object braking-inertia baseline.

### AF08b (skill=`mass_and_inertia` | sub=`stopping_inertia` | `pucks_stopping_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control`)

**Context1:** Light red and heavy blue pucks glide equally fast on ice. Eva applies equal braking forces.

**Context2:** Light blue and heavy red pucks glide equally fast on ice. Eva applies equal braking forces.

**Target1:** The red puck slows down faster.

**Target2:** The blue puck slows down faster.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap; equal applied braking on ice isolates mass ($a = F/m$) from ground friction.

### AF08c (skill=`mass_and_inertia` | sub=`stopping_inertia` | `merry_go_round_stop` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`simple_baseline`)

**Context1:** This time the merry-go-round is empty instead of crowded. It starts at the same speed with the same braking force.

**Context2:** This time the merry-go-round is crowded instead of empty. It starts at the same speed with the same braking force.

**Target1:** It takes less time to stop.

**Target2:** It takes more time to stop.

Review: 20w / 20w; 6w / 6w. Compare stopping times for the same ride at equal starting speed and braking force.

### AF08d (skill=`mass_and_inertia` | sub=`stopping_inertia` | `pucks_stopping_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`AF08b` | parent=`AF08b`)

**Context1:** Light red and heavy blue pucks glide equally fast on ice. Eva applies equal braking forces.

**Context2:** Light blue and heavy red pucks glide equally fast on ice. Eva applies equal braking forces.

**Target1:** The red puck loses speed faster.

**Target2:** The blue puck loses speed faster.

Review: 16w / 16w; 6w / 6w. Matched target-synonym twin of `AF08b` (`slows down` ↔ `loses speed`).

### AF09a (skill=`mass_and_inertia` | sub=`reverse_mass_inference` | `box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`simple_baseline`)

**Context1:** On ice, a gentle push speeds a sealed box up quickly.

**Context2:** On ice, a gentle push barely speeds a sealed box up.

**Target1:** The box is light.

**Target2:** The box is heavy.

Review: 11w / 11w; 4w / 4w. Short, standalone single-object reverse diagnostic.

### AF09b (skill=`mass_and_inertia` | sub=`reverse_mass_inference` | `crates_starting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** Given equal pushes on ice, the red crate speeds up faster than the blue crate.

**Context2:** Given equal pushes on ice, the blue crate speeds up faster than the red crate.

**Target1:** The blue crate is heavier.

**Target2:** The red crate is heavier.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap; querying `heavier` (the second-mentioned crate) avoids a first-entity shortcut.

### AF09c (skill=`mass_and_inertia` | sub=`reverse_mass_inference` | `carts_stopping_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control`)

**Context1:** Rolling equally fast under equal braking pulls, the red cart slows down faster than the blue.

**Context2:** Rolling equally fast under equal braking pulls, the blue cart slows down faster than the red.

**Target1:** The blue cart is heavier.

**Target2:** The red cart is heavier.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap reverse diagnostic from stopping inertia.

### AF09d (skill=`mass_and_inertia` | sub=`reverse_mass_inference` | `crates_starting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`AF09b` | parent=`AF09b`)

**Context1:** Given equal pushes on ice, the red crate speeds up faster than the blue crate.

**Context2:** Given equal pushes on ice, the blue crate speeds up faster than the red crate.

**Target1:** The red crate is lighter.

**Target2:** The blue crate is lighter.

Review: 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `AF09b` (`heavier` ↔ `lighter`), holding contexts fixed.

### AF09e (skill=`mass_and_inertia` | sub=`reverse_mass_inference` | `box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`target_form` | target_form=`negated` | matched=`AF09a` | parent=`AF09a`)

**Context1:** On ice, a gentle push speeds a sealed box up quickly.

**Context2:** On ice, a gentle push barely speeds a sealed box up.

**Target1:** The box is not heavy.

**Target2:** The box is not light.

Review: 11w / 11w; 5w / 5w. Matched negated-target twin of `AF09a`, holding contexts fixed.

### AF10a (skill=`combining_and_opposing_forces` | sub=`combined_same_direction` | `cart_helper_joins` | design=`force_addition__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/14, T:8/8 | tier=`simple_baseline`)

**Context1:** Ana keeps pushing a cart steadily. Then Ben joins her, pushing equally in the same direction.

**Context2:** Ana keeps pushing a cart steadily. Ben walks beside her without touching the cart.

**Target1:** The cart speeds up at a faster rate.

**Target2:** The cart speeds up at the same rate.

Review: 16w / 14w; 8w / 8w. Single-object baseline comparing additive same-direction force against unchanged single-agent force.

### AF10b (skill=`combining_and_opposing_forces` | sub=`combined_same_direction` | `sleds_two_vs_one_puller_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | tier=`binding_control`)

**Context1:** On ice, children pull identical sleds forward equally hard: two on the red sled, one on the blue.

**Context2:** On ice, children pull identical sleds forward equally hard: two on the blue sled, one on the red.

**Target1:** The red sled speeds up faster.

**Target2:** The blue sled speeds up faster.

Review: 18w / 18w; 6w / 6w. Each child pulls equally hard in the same direction. Only the number of children per sled changes.

### AF10c (skill=`combining_and_opposing_forces` | sub=`combined_same_direction` | `wagon_helper_stops` | design=`force_removal__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:8/8 | tier=`simple_baseline`)

**Context1:** Two friends push a wagon forward equally. One stops pushing while the other keeps pushing steadily.

**Context2:** Two friends push a wagon forward equally. Both keep pushing steadily in the same direction.

**Target1:** The wagon speeds up at a slower rate.

**Target2:** The wagon speeds up at the same rate.

Review: 16w / 15w; 8w / 8w. Single-object reduction contrast; remaining forward force means acceleration drops rather than stopping motion.

### AF10d (skill=`combining_and_opposing_forces` | sub=`combined_same_direction` | `cart_helper_joins` | design=`force_addition__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/14, T:8/8 | control=`tense` | tense=`past` | matched=`AF10a` | parent=`AF10a`)

**Context1:** Ana kept pushing a cart steadily. Then Ben joined her, pushing equally in the same direction.

**Context2:** Ana kept pushing a cart steadily. Ben walked beside her without touching the cart.

**Target1:** The cart sped up at a faster rate.

**Target2:** The cart sped up at the same rate.

Review: 16w / 14w; 8w / 8w. Matched past-tense twin of `AF10a`.

### AF11a (skill=`combining_and_opposing_forces` | sub=`balanced_equilibrium` | `sled_balanced_vs_single` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/5 | tier=`simple_baseline`)

**Context1:** Maya and Eli pull opposite ends of a stationary sled on ice equally hard.

**Context2:** Maya pulls her end of a stationary sled on ice while Eli lets go.

**Target1:** The sled stays still.

**Target2:** The sled slides toward Maya.

Review: 14w / 14w; 4w / 5w. Single-object baseline contrasting equal opposing pulls against a single unopposed pull.

### AF11b (skill=`combining_and_opposing_forces` | sub=`balanced_equilibrium` | `sled_balanced_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Two kids pull opposite ends of a sled on ice; it stays completely still.

**Context2:** Two kids pull opposite ends of a sled on ice; it starts sliding.

**Target1:** Their pulls are equal.

**Target2:** One pull is stronger.

Review: 14w / 13w; 4w / 4w. Single-object reverse diagnostic inferring force balance from rest vs. motion on ice.

### AF11c (skill=`combining_and_opposing_forces` | sub=`balanced_equilibrium` | `toy_boat_balanced_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`simple_baseline`)

**Context1:** Two kids tug a toy boat from either side on a calm pond; it stays still.

**Context2:** Two kids tug a toy boat from either side on a calm pond; it starts drifting.

**Target1:** Their tugs are equal.

**Target2:** One tug is stronger.

Review: 16w / 16w; 4w / 4w. Calm-water reverse diagnostic for balanced vs. unbalanced opposing pulls.

### AF11d (skill=`combining_and_opposing_forces` | sub=`balanced_equilibrium` | `sled_balanced_vs_single` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/6 | control=`target_form` | target_form=`negated` | matched=`AF11a` | parent=`AF11a`)

**Context1:** Maya and Eli pull opposite ends of a stationary sled on ice equally hard.

**Context2:** Maya pulls her end of a stationary sled on ice while Eli lets go.

**Target1:** The sled does not move toward Maya.

**Target2:** The sled does not stay still.

Review: 14w / 14w; 7w / 6w. Matched negated-target twin of `AF11a`, holding contexts fixed.

### AF12a (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `rope_tug_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control`)

**Context1:** Maya and Eli pull from both ends of a stationary rope. Maya pulls harder than Eli.

**Context2:** Maya and Eli pull from both ends of a stationary rope. Eli pulls harder than Maya.

**Target1:** The rope moves toward Maya.

**Target2:** The rope moves toward Eli.

Review: 16w / 16w; 5w / 5w. Single-object exact word-bag swap for opposing pulls (moves toward stronger puller).

### AF12b (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `cart_opposing_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** Ana and Ben push opposite ends of a stationary cart. Ana pushes harder than Ben.

**Context2:** Ana and Ben push opposite ends of a stationary cart. Ben pushes harder than Ana.

**Target1:** The cart rolls toward Ben.

**Target2:** The cart rolls toward Ana.

Review: 15w / 15w; 5w / 5w. Single-object exact word-bag swap for opposing pushes (moves toward weaker pusher), neutralizing a `stronger person = target` shortcut.

### AF12c (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `sled_tug_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control`)

**Context1:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Sam.

**Context2:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Nora.

**Target1:** Sam pulls harder than Nora.

**Target2:** Nora pulls harder than Sam.

Review: 16w / 16w; 5w / 5w. Single-object exact word-bag swap reverse diagnostic.

### AF12d (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `rope_tug_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`AF12a` | parent=`AF12a`)

**Context1:** Maya and Eli tug opposite ends of a stationary rope. Maya tugs with more force than Eli.

**Context2:** Maya and Eli tug opposite ends of a stationary rope. Eli tugs with more force than Maya.

**Target1:** The rope moves toward Maya.

**Target2:** The rope moves toward Eli.

Review: 17w / 17w; 5w / 5w. Matched context-verb synonym twin of `AF12a` (`pull/pulls harder` ↔ `tug/tugs with more force`).

### AF12e (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `cart_opposing_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`context_voice` | context_voice=`passive` | matched=`AF12b` | parent=`AF12b`)

**Context1:** Opposite ends of a stationary cart are pushed by Ana and Ben, harder by Ana than by Ben.

**Context2:** Opposite ends of a stationary cart are pushed by Ana and Ben, harder by Ben than by Ana.

**Target1:** The cart rolls toward Ben.

**Target2:** The cart rolls toward Ana.

Review: 18w / 18w; 5w / 5w. Matched passive-voice twin of `AF12b`, holding targets fixed.

### AF12f (skill=`combining_and_opposing_forces` | sub=`unbalanced_net_direction` | `sled_tug_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`AF12c` | parent=`AF12c`)

**Context1:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Sam.

**Context2:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Nora.

**Target1:** Nora pulls more gently than Sam.

**Target2:** Sam pulls more gently than Nora.

Review: 16w / 16w; 6w / 6w. Matched `target_polarity` twin of `AF12c` (`pulls harder` ↔ `pulls more gently`), holding contexts fixed.

### AF13a (skill=`combining_and_opposing_forces` | sub=`aligned_vs_opposing` | `cart_together_vs_opposite` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/11, T:4/4 | tier=`simple_baseline`)

**Context1:** Two friends push a resting cart equally hard in the same direction.

**Context2:** Two friends push a resting cart equally hard in opposite directions.

**Target1:** The cart starts rolling.

**Target2:** The cart stays still.

Review: 12w / 11w; 4w / 4w. Single-object baseline contrasting aligned vs. opposing equal pushes.

### AF13b (skill=`combining_and_opposing_forces` | sub=`aligned_vs_opposing` | `sleds_aligned_vs_opposing_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control`)

**Context1:** Two sleds rest on ice. Pairs pull equally: together on the red sled, against each other on the blue.

**Context2:** Two sleds rest on ice. Pairs pull equally: together on the blue sled, against each other on the red.

**Target1:** Only the red sled starts sliding.

**Target2:** Only the blue sled starts sliding.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### AF13c (skill=`combining_and_opposing_forces` | sub=`aligned_vs_opposing` | `tugboats_barge_alignment` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/12, T:4/4 | tier=`simple_baseline`)

**Context1:** Two matched tugboats pull a stationary barge equally hard in the same direction.

**Context2:** Two matched tugboats pull a stationary barge equally hard in opposite directions.

**Target1:** The barge starts moving.

**Target2:** The barge stays still.

Review: 13w / 12w; 4w / 4w. Non-human marine scene contrasting aligned vs. opposing equal towing forces.

### AF13d (skill=`combining_and_opposing_forces` | sub=`aligned_vs_opposing` | `cart_together_vs_opposite` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | matched=`AF13a` | parent=`AF13a`)

**Context1:** Two friends push a resting cart equally hard in the same direction.

**Context2:** Two friends push a resting cart equally hard in opposite directions.

**Target1:** The cart does not stay still.

**Target2:** The cart does not start rolling.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `AF13a`, holding contexts fixed.

### AF14a (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | grid=`AF14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AF14b`)

**Context1:** Maya pushes two blocks on ice equally hard: the small light red one and big heavy blue one.

**Context2:** Maya pushes two blocks on ice equally hard: the small light blue one and big heavy red one.

**Target1:** The red block speeds up faster.

**Target2:** The blue block speeds up faster.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `AF14b` on identical targets.

### AF14b (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | grid=`AF14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AF14a`)

**Context1:** Maya pushes two blocks on ice equally hard: the big light red one and small heavy blue one.

**Context2:** Maya pushes two blocks on ice equally hard: the big light blue one and small heavy red one.

**Target1:** The red block speeds up faster.

**Target2:** The blue block speeds up faster.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of `AF14a`; dissociates mass from visual size.

### AF14c (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `foam_vs_iron_baseline` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline`)

**Context1:** On ice, Ben gives a huge light foam box a gentle push.

**Context2:** On ice, Ben gives a small heavy iron block a gentle push.

**Target1:** The object speeds up quickly.

**Target2:** The object barely speeds up.

Review: 12w / 12w; 5w / 5w. Short single-object size-vs-mass dissociation baseline.

### AF14d (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `dog_leash_suitcase` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline`)

**Context1:** A dog gently tugs a leash tied to a huge light wheeled suitcase at rest.

**Context2:** A dog gently tugs a leash tied to a small heavy wheeled suitcase at rest.

**Target1:** The suitcase rolls quickly.

**Target2:** The suitcase barely rolls.

Review: 15w / 15w; 4w / 4w. Non-human pulling agent (`dog` on `leash`) with a wheeled household object dissociating visual size from mass.

### AF14e (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`AF14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AF14a, AF14f` | parent=`AF14a`)

**Context1:** Maya pushes two blocks on ice equally hard: the big heavy blue one and small light red one.

**Context2:** Maya pushes two blocks on ice equally hard: the big heavy red one and small light blue one.

**Target1:** The red block speeds up faster.

**Target2:** The blue block speeds up faster.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `AF14a` (aligned, winning block second); forms 2×2 grid with `AF14a`, `AF14b`, `AF14f`.

### AF14f (skill=`applied_force_dissociation` | sub=`size_vs_mass` | `size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`AF14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AF14b, AF14e` | parent=`AF14b`)

**Context1:** Maya pushes two blocks on ice equally hard: the small heavy blue one and big light red one.

**Context2:** Maya pushes two blocks on ice equally hard: the small heavy red one and big light blue one.

**Target1:** The red block speeds up faster.

**Target2:** The blue block speeds up faster.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `AF14b` (conflicting, winning block second); forms 2×2 grid with `AF14a`, `AF14b`, `AF14e`.

### AF15a (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `adults_balanced_vs_child` | design=`effort_net_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:4/4 | tier=`simple_baseline`)

**Context1:** On ice, two adults push against both sides of a stationary sled equally hard.

**Context2:** On ice, one child gives one end of a stationary sled a single gentle push.

**Target1:** The sled stays still.

**Target2:** The sled starts sliding.

Review: 14w / 15w; 4w / 4w. Dissociates total applied effort/headcount from nonzero net force.

### AF15b (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `effort_vs_net_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`binding_control`)

**Context1:** Two sleds rest on ice. Equal hard pulls oppose on the red sled, while one gentle pull tugs the blue.

**Context2:** Two sleds rest on ice. Equal hard pulls oppose on the blue sled, while one gentle pull tugs the red.

**Target1:** Only the blue sled starts sliding.

**Target2:** Only the red sled starts sliding.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap querying the single gentle pull over the two hard opposing pulls.

### AF15c (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `canoe_adults_vs_child` | design=`effort_net_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`simple_baseline`)

**Context1:** On a calm lake, two adults shove a stationary canoe simultaneously with equal and opposite forces.

**Context2:** On a calm lake, one child gives one end of a stationary canoe a light tap.

**Target1:** The canoe stays still.

**Target2:** The canoe starts drifting.

Review: 16w / 16w; 4w / 4w. Calm-water zero-static-friction scene dissociating total effort from nonzero net force.

### AF15d (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `effort_vs_net_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`clause_order` | clause_order=`primary_first` | matched=`AF15b` | parent=`AF15b`)

**Context1:** Two sleds rest on ice. One gentle pull tugs the blue sled, while equal hard pulls oppose on the red.

**Context2:** Two sleds rest on ice. One gentle pull tugs the red sled, while equal hard pulls oppose on the blue.

**Target1:** Only the blue sled starts sliding.

**Target2:** Only the red sled starts sliding.

Review: 20w / 20w; 6w / 6w. Matched clause-order twin of `AF15b`, preserving exact word bag while naming the moving sled first.

### AF15e (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `canoe_adults_vs_child` | design=`effort_net_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`AF15c` | parent=`AF15c`)

**Context1:** On a calm lake, two adults shove a stationary canoe simultaneously with equal and opposite forces.

**Context2:** On a calm lake, one child gives one end of a stationary canoe a light tap.

**Target1:** The canoe remains motionless.

**Target2:** The canoe begins to move.

Review: 16w / 16w; 4w / 5w. Matched target-synonym twin of `AF15c` (`stays still`/`starts drifting` ↔ `remains motionless`/`begins to move`).

### AF15f (skill=`applied_force_dissociation` | sub=`total_effort_vs_net_force` | `adults_balanced_vs_child` | design=`effort_net_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:6/6 | control=`target_form` | target_form=`negated` | matched=`AF15a` | parent=`AF15a`)

**Context1:** On ice, two adults push against both sides of a stationary sled equally hard.

**Context2:** On ice, one child gives one end of a stationary sled a single gentle push.

**Target1:** The sled does not start sliding.

**Target2:** The sled does not stay still.

Review: 14w / 15w; 6w / 6w. Matched negated-target twin of `AF15a`, holding contexts fixed with zero negation in the contexts.

### AF16a (skill=`applied_force_dissociation` | sub=`contact_side_vs_action` | `back_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`simple_baseline`)

**Context1:** A wagon rolls past. Sam lightly pushes on the wagon's back.

**Context2:** A wagon rolls past. Sam lightly pulls on the wagon's back.

**Target1:** The wagon speeds up.

**Target2:** The wagon slows down.

Review: 11w / 11w; 4w / 4w. Fixed contact side (`back`); flips action (`pushes` ↔ `pulls`).

### AF16b (skill=`applied_force_dissociation` | sub=`contact_side_vs_action` | `front_pull_vs_push` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline`)

**Context1:** A sled glides past on ice. Nora lightly pulls on the sled's front.

**Context2:** A sled glides past on ice. Nora lightly pushes on the sled's front.

**Target1:** The sled speeds up.

**Target2:** The sled slows down.

Review: 13w / 13w; 4w / 4w. Fixed contact side (`front`); together with `AF16a` defeats both `side → outcome` and `action → outcome` shortcuts.

### AF16c (skill=`applied_force_dissociation` | sub=`contact_side_vs_action` | `front_action_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control`)

**Context1:** Two carts roll past. Leo lightly pulls the red cart's front and pushes the blue cart's front.

**Context2:** Two carts roll past. Leo lightly pulls the blue cart's front and pushes the red cart's front.

**Target1:** The red cart speeds up.

**Target2:** The blue cart speeds up.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap holding contact side (`front`) constant across both carts.

### AF16d (skill=`applied_force_dissociation` | sub=`contact_side_vs_action` | `back_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | control=`tense` | tense=`past` | matched=`AF16a` | parent=`AF16a`)

**Context1:** A wagon rolled past. Sam lightly pushed on the wagon's back.

**Context2:** A wagon rolled past. Sam lightly pulled on the wagon's back.

**Target1:** The wagon sped up.

**Target2:** The wagon slowed down.

Review: 11w / 11w; 4w / 4w. Matched past-tense twin of `AF16a`.

## Family: `collisions_and_reciprocity` (98 scenes, 197 pairs)

### CR01a (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline`)

**Context1:** Maya sits in a rolling chair facing a railing. She pushes firmly against it.

**Context2:** Maya sits in a rolling chair facing a railing. She pulls firmly on it.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 14w / 14w; 6w / 5w. Single-agent indoor baseline testing push-off vs. pull-in recoil against an anchored fixture.

### CR01b (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** Both skaters glide apart.

**Target2:** Both skaters glide together.

Review: 13w / 13w; 4w / 4w. Two-body mutual push-off vs. pull-in baseline where both equal-weight skaters are free to move.

### CR01c (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `canoe_dock_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** In a still canoe beside a dock, Nora pushes firmly on the dock.

**Context2:** In a still canoe beside a dock, Nora pulls firmly on the dock.

**Target1:** The canoe drifts away from the dock.

**Target2:** The canoe drifts toward the dock.

Review: 13w / 13w; 7w / 6w. Calm-water boat baseline testing reaction motion of the agent-plus-craft system.

### CR01d (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_railing_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Ben and Eli wear skates by a railing. Ben pushes it while Eli pulls it.

**Context2:** Ben and Eli wear skates by a railing. Eli pushes it while Ben pulls it.

**Target1:** Ben rolls away from the railing.

**Target2:** Eli rolls away from the railing.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### CR01e (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `rowboat_oar_paddle` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Sitting in a still rowboat, Maya pushes the water backward with her oars.

**Context2:** Sitting in a still rowboat, Maya pushes the water forward with her oars.

**Target1:** The rowboat moves forward.

**Target2:** The rowboat moves backward.

Review: 13w / 13w; 4w / 4w. Everyday paddling/rowing recoil with opposite context/target direction words.

### CR01f (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `toy_cars_spring_vs_band` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline`)

**Context1:** A compressed spring sits between two resting toy cars and snaps open.

**Context2:** A stretched rubber band links two resting toy cars and snaps tight.

**Target1:** Both toy cars roll apart.

**Target2:** Both toy cars roll together.

Review: 12w / 12w; 5w / 5w. Non-human mechanical push-off vs. pull-in lexical baseline.

### CR01g (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_railing_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR01d` | parent=`CR01d`)

**Context1:** Ben and Eli wear skates by a railing. While Eli pulls it, Ben pushes it.

**Context2:** Ben and Eli wear skates by a railing. While Ben pulls it, Eli pushes it.

**Target1:** Ben rolls away from the railing.

**Target2:** Eli rolls away from the railing.

Review: 15w / 15w; 6w / 6w. Matched clause-order twin of `CR01d`, preserving exact word bag while fronting the secondary `while`-clause.

### CR01h (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR01a` | parent=`CR01a`)

**Context1:** Maya sits in a rolling chair facing a railing. She shoves hard against it.

**Context2:** Maya sits in a rolling chair facing a railing. She tugs hard on it.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 14w / 14w; 6w / 5w. Matched context-verb synonym twin of `CR01a` (`pushes/pulls firmly` ↔ `shoves/tugs hard`), holding targets fixed.

### CR01i (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR01b` | parent=`CR01b`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** Both skaters slide away from each other.

**Target2:** Both skaters slide toward each other.

Review: 13w / 13w; 7w / 6w. Matched target-synonym twin of `CR01b` (`glide apart/together` ↔ `slide away from/toward each other`).

### CR01j (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR01b` | parent=`CR01b`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** The skaters do not glide together.

**Target2:** The skaters do not glide apart.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `CR01b`, holding contexts fixed with zero negation in the contexts.

### CR01k (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/5 | tier=`simple_baseline` | grid=`chair_landmark_by_reference` | row_factor=`railing` | column_factor=`railing` | matched=`CR01a`)

**Context1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01l (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/6 | control=`reference_object` | grid=`chair_landmark_by_reference` | row_factor=`railing` | column_factor=`wall` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.

**Target1:** Maya rolls toward the wall.

**Target2:** Maya rolls away from the wall.

Review: 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01m (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/5 | control=`landmark_order` | grid=`chair_landmark_by_reference` | row_factor=`wall` | column_factor=`railing` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01n (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/6 | control=`grid_combination` | grid=`chair_landmark_by_reference` | row_factor=`wall` | column_factor=`wall` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.

**Target1:** Maya rolls toward the wall.

**Target2:** Maya rolls away from the wall.

Review: 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR02a (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `skateboard_ball_throw` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Sam stands still on a skateboard and throws a heavy ball straight forward.

**Context2:** Sam stands still on a skateboard and throws a heavy ball straight backward.

**Target1:** Sam rolls backward on the skateboard.

**Target2:** Sam rolls forward on the skateboard.

Review: 13w / 13w; 6w / 6w. Solid-ejection baseline with anti-correlated context/target direction words (`forward → backward`).

### CR02b (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `toy_boat_water_jet` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`water`)

**Context1:** A toy boat floats calmly, then shoots a jet of water out its back.

**Context2:** A toy boat floats calmly, then shoots a jet of water out its front.

**Target1:** The boat moves forward.

**Target2:** The boat moves backward.

Review: 14w / 14w; 4w / 4w. Non-human water-jet recoil baseline with unambiguous boat orientation.

### CR02c (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `canoes_pack_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`binding_control` | medium=`solid`)

**Context1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.

**Context2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.

**Target1:** Maya's canoe drifts backward.

**Target2:** Leo's canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Solid-ejection exact word-bag swap in both contexts and targets.

### CR02d (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `garden_hose_kickback` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/11, T:7/7 | tier=`lexical_baseline` | medium=`water`)

**Context1:** Sam holds a garden hose loosely and turns it on full blast.

**Context2:** Sam holds a garden hose loosely and leaves it turned off.

**Target1:** The nozzle kicks back in Sam's hands.

**Target2:** The nozzle stays still in Sam's hands.

Review: 12w / 11w; 7w / 7w. Plain everyday water-ejection lexical baseline checking basic kickback intuition.

### CR02e (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `space_probe_gas_jet` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A small probe floats still in space, then fires a gas jet out its back.

**Context2:** A small probe floats still in space, then fires a gas jet out its front.

**Target1:** The probe moves forward.

**Target2:** The probe moves backward.

Review: 15w / 15w; 4w / 4w. Zero-drag gas-jet propulsion recoil baseline.

### CR02f (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `balloon_toy_car` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A balloon taped to a toy car blasts air out the back.

**Context2:** A balloon taped to a toy car blasts air out the front.

**Target1:** The toy car rolls forward.

**Target2:** The toy car rolls backward.

Review: 12w / 12w; 5w / 5w. Everyday household air-recoil baseline complementing `CR02e` for exact 2/2/2 solid/water/gas balance.

### CR02g (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `canoes_pack_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`CR02c` | parent=`CR02c`)

**Context1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.

**Context2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.

**Target1:** Leo's canoe drifts forward.

**Target2:** Maya's canoe drifts forward.

Review: 14w / 14w; 4w / 4w. Matched `target_polarity` twin of `CR02c`, querying the forward-drifting canoe on identical contexts.

### CR02h (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `garden_hose_kickback` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`water` | matched=`CR02d` | parent=`CR02d`)

**Context1:** Sam holds a garden hose loosely and turns it on full blast.

**Context2:** Sam holds a garden hose loosely and leaves it turned off.

**Target1:** The nozzle does not stay still.

**Target2:** The nozzle does not kick back.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `CR02d`, holding contexts fixed with zero negation in the contexts.

### CR02i (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `skateboard_ball_throw` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`CR02a` | parent=`CR02a`)

**Context1:** Sam stands still on a skateboard and hurls a heavy ball straight forward.

**Context2:** Sam stands still on a skateboard and hurls a heavy ball straight backward.

**Target1:** Sam rolls backward on the skateboard.

**Target2:** Sam rolls forward on the skateboard.

Review: 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR02a` (`throws` ↔ `hurls`), holding targets fixed.

### CR03a (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `bat_baseball_jolt` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | tier=`lexical_baseline`)

**Context1:** Maya swings a wooden bat and hits a baseball squarely.

**Context2:** Maya swings a wooden bat and misses a baseball completely.

**Target1:** The bat jolts back in Maya's hands.

**Target2:** The bat swings smoothly through the air.

Review: 10w / 10w; 7w / 7w. Plain everyday sports lexical baseline checking basic impact pushback with zero physics jargon.

### CR03b (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `stuck_door_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:8/8 | tier=`simple_baseline`)

**Context1:** Eli pushes a heavy stuck door forward with both hands.

**Context2:** Eli pulls a heavy stuck door backward with both hands.

**Target1:** Eli's hands feel backward resistance from the door.

**Target2:** Eli's hands feel forward resistance from the door.

Review: 10w / 10w; 8w / 8w. Natural everyday `resistance` wording for opposite reaction direction on a planted actor.

### CR03c (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `tugboat_barge_reaction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | tier=`simple_baseline`)

**Context1:** A tugboat pushes a floating barge forward across a calm harbor.

**Context2:** A tugboat pushes a floating barge backward across a calm harbor.

**Target1:** The barge exerts a backward force on the tugboat.

**Target2:** The barge exerts a forward force on the tugboat.

Review: 11w / 11w; 9w / 9w. The targets describe the force exerted by the barge on the tugboat.

### CR03d (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `carts_reaction_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:8/8 | tier=`binding_control`)

**Context1:** Nora pushes the red cart forward, then pulls the blue cart backward.

**Context2:** Nora pushes the blue cart forward, then pulls the red cart backward.

**Target1:** Nora feels backward resistance from the red cart.

**Target2:** Nora feels backward resistance from the blue cart.

Review: 12w / 12w; 8w / 8w. Exact word-bag swap where both carts resist in opposite directions.

### CR03e (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `tugboat_barge_reaction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | control=`context_voice` | context_voice=`passive` | matched=`CR03c` | parent=`CR03c`)

**Context1:** A floating barge is pushed forward across a calm harbor by a tugboat.

**Context2:** A floating barge is pushed backward across a calm harbor by a tugboat.

**Target1:** The barge exerts a backward force on the tugboat.

**Target2:** The barge exerts a forward force on the tugboat.

Review: 13w / 13w; 9w / 9w. Matched passive-voice twin of `CR03c`, holding targets fixed.

### CR03f (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `stuck_door_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR03b` | parent=`CR03b`)

**Context1:** Eli pushes a heavy stuck door forward with both hands.

**Context2:** Eli pulls a heavy stuck door backward with both hands.

**Target1:** The door exerts a backward force on Eli's hands.

**Target2:** The door exerts a forward force on Eli's hands.

Review: 10w / 10w; 9w / 9w. Matched target-synonym twin of `CR03b`, pairing everyday `resistance` phrasing with explicit Newton's 3rd law phrasing.

### CR03g (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `carts_reaction_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_polarity` | target_polarity=`converse` | matched=`CR03d` | parent=`CR03d`)

**Context1:** Nora pushes the red cart forward, then pulls the blue cart backward.

**Context2:** Nora pushes the blue cart forward, then pulls the red cart backward.

**Target1:** Nora feels forward resistance from the blue cart.

**Target2:** Nora feels forward resistance from the red cart.

Review: 12w / 12w; 8w / 8w. Matched `target_polarity` twin of `CR03d`, querying the pulled cart's forward resistance on identical contexts.

### CR04a (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `chair_recoil_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`simple_baseline`)

**Context1:** Maya sits in a rolling chair facing a railing. She grips it and rolls backward.

**Context2:** Maya sits in a rolling chair facing a railing. She grips it and rolls forward.

**Target1:** Maya pushes against the railing.

**Target2:** Maya pulls on the railing.

Review: 15w / 15w; 5w / 5w. Single-agent reverse diagnostic with zero `push`/`pull` words in the context.

### CR04b (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `canoe_throw_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** In a still canoe, Leo tosses a heavy bag and drifts backward.

**Context2:** In a still canoe, Leo tosses a heavy bag and drifts forward.

**Target1:** Leo tosses the bag forward.

**Target2:** Leo tosses the bag backward.

Review: 12w / 12w; 5w / 5w. Reverse ejection-recoil baseline with opposite context/target direction words.

### CR04c (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** On stationary skateboards, Sam and Eva toss heavy balls; Sam rolls backward while Eva rolls forward.

**Context2:** On stationary skateboards, Sam and Eva toss heavy balls; Eva rolls backward while Sam rolls forward.

**Target1:** Sam tosses the ball forward.

**Target2:** Eva tosses the ball forward.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap reverse diagnostic for opposite-direction ejection recoil.

### CR04d (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `toy_boat_jet_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`water`)

**Context1:** A toy jet boat floats calmly, then suddenly shoots forward across the pond.

**Context2:** A toy jet boat floats calmly, then suddenly shoots backward across the pond.

**Target1:** Water blasts out the boat's back.

**Target2:** Water blasts out the boat's front.

Review: 13w / 13w; 6w / 6w. Non-human reverse diagnostic inferring ejection direction from craft motion.

### CR04e (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skaters_mutual_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline`)

**Context1:** Eli and Ana face each other on ice. They hold hands, then glide apart.

**Context2:** Eli and Ana face each other on ice. They hold hands, then glide together.

**Target1:** They push against each other.

**Target2:** They pull on each other.

Review: 14w / 14w; 5w / 5w. Two-body mutual push-off reverse diagnostic with zero `push`/`pull` words in the context.

### CR04f (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `canoe_throw_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | medium=`solid` | matched=`CR04b` | parent=`CR04b`)

**Context1:** In a still canoe, Leo tossed a heavy bag and drifted backward.

**Context2:** In a still canoe, Leo tossed a heavy bag and drifted forward.

**Target1:** Leo tossed the bag forward.

**Target2:** Leo tossed the bag backward.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `CR04b`.

### CR04g (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | medium=`solid` | matched=`CR04c` | parent=`CR04c`)

**Context1:** On stationary skateboards, Sam and Eva toss heavy balls; while Eva rolls forward, Sam rolls backward.

**Context2:** On stationary skateboards, Sam and Eva toss heavy balls; while Sam rolls forward, Eva rolls backward.

**Target1:** Sam tosses the ball forward.

**Target2:** Eva tosses the ball forward.

Review: 16w / 16w; 5w / 5w. Matched clause-order twin of `CR04c`, preserving exact word bag while fronting the secondary `while`-clause on a reverse diagnostic.

### CR05a (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pool_ball_hit_vs_miss` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:6/6 | tier=`lexical_baseline`)

**Context1:** A moving white pool ball strikes a resting red pool ball squarely.

**Context2:** A moving white pool ball rolls right past a resting red pool ball.

**Target1:** The red pool ball starts rolling.

**Target2:** The red pool ball stays still.

Review: 12w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic contact-to-motion transfer.

### CR05b (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `bumper_cars_back_vs_front` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** A parked bumper car sits still when another bumper car hits its back.

**Context2:** A parked bumper car sits still when another bumper car hits its front.

**Target1:** The parked bumper car jolts forward.

**Target2:** The parked bumper car jolts backward.

Review: 13w / 13w; 6w / 6w. Target-first collision direction transfer with anti-correlated words (`hits back → jolts forward`).

### CR05c (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `marble_striker_slowdown` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** A rolling marble speeds down a smooth lane and hits a resting marble.

**Context2:** A rolling marble speeds down a smooth lane and misses a resting marble.

**Target1:** The rolling marble slows down right away.

**Target2:** The rolling marble keeps rolling steadily.

Review: 13w / 13w; 7w / 6w. Queries the striker's momentum loss rather than the target's gain; strictly entailed for any elasticity.

### CR05d (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pucks_hit_miss_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`binding_control`)

**Context1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.

**Context2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.

**Target1:** The red puck starts sliding.

**Target2:** The blue puck starts sliding.

Review: 14w / 14w; 5w / 5w. Concise exact word-bag swap in both contexts and targets.

### CR05e (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pucks_hit_miss_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR05d` | parent=`CR05d`)

**Context1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.

**Context2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.

**Target1:** The blue puck stays still.

**Target2:** The red puck stays still.

Review: 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `CR05d`, querying the untouched puck on identical contexts.

### CR05f (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `marble_striker_slowdown` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR05c` | parent=`CR05c`)

**Context1:** A rolling marble speeds down a smooth lane and hits a resting marble.

**Context2:** A rolling marble speeds down a smooth lane and misses a resting marble.

**Target1:** The rolling marble loses speed immediately.

**Target2:** The rolling marble maintains steady speed.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `CR05c` (`slows down right away`/`keeps rolling steadily` ↔ `loses speed immediately`/`maintains steady speed`).

### CR05g (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pool_ball_hit_vs_miss` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:8/8 | control=`target_form` | target_form=`negated` | matched=`CR05a` | parent=`CR05a`)

**Context1:** A moving white pool ball strikes a resting red pool ball squarely.

**Context2:** A moving white pool ball rolls right past a resting red pool ball.

**Target1:** The red pool ball does not stay still.

**Target2:** The red pool ball does not start rolling.

Review: 12w / 13w; 8w / 8w. Matched negated-target twin of `CR05a`, holding contexts fixed with zero negation in the contexts.

### CR06a (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`lexical_baseline`)

**Context1:** A fast rolling marble strikes a resting marble squarely on a smooth floor.

**Context2:** A slow rolling marble strikes a resting marble squarely on a smooth floor.

**Target1:** The resting marble shoots away fast.

**Target2:** The resting marble rolls away slowly.

Review: 13w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic speed-transfer association (`fast → fast`, `slow → slowly`).

### CR06b (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `croquet_speed_vs_creep` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | tier=`simple_baseline`)

**Context1:** A croquet ball speeds across the grass and hits a resting ball squarely.

**Context2:** A croquet ball creeps across the grass and hits a resting ball squarely.

**Target1:** The resting ball rolls far away.

**Target2:** The resting ball barely moves.

Review: 13w / 13w; 6w / 5w. Everyday sports baseline with zero shared `fast`/`slow` words between context and target.

### CR06c (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marbles_speed_transfer_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control`)

**Context1:** Matching blocks rest. A fast marble hits the red block squarely; a slow matching marble hits the blue squarely.

**Context2:** Matching blocks rest. A fast marble hits the blue block squarely; a slow matching marble hits the red squarely.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap with equal striker mass explicit (`matching`).

### CR06d (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `pool_speed_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:6/6 | tier=`simple_baseline`)

**Context1:** A white pool ball hits a resting red ball squarely, sending it far away.

**Context2:** A white pool ball hits a resting red ball squarely, barely budging it.

**Target1:** The white ball was moving fast.

**Target2:** The white ball was moving slowly.

Review: 14w / 13w; 6w / 6w. Reverse diagnostic with zero `fast`/`slowly` words in the context.

### CR06e (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marbles_speed_transfer_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR06c` | parent=`CR06c`)

**Context1:** Matching blocks rest. A slow matching marble hits the blue block squarely; a fast marble hits the red squarely.

**Context2:** Matching blocks rest. A slow matching marble hits the red block squarely; a fast marble hits the blue squarely.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 19w / 19w; 6w / 6w. Matched clause-order twin of `CR06c`, preserving exact word bag while reversing semicolon clauses.

### CR06f (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`CR06a` | parent=`CR06a`)

**Context1:** A resting marble is struck squarely by a fast rolling marble on a smooth floor.

**Context2:** A resting marble is struck squarely by a slow rolling marble on a smooth floor.

**Target1:** The resting marble shoots away fast.

**Target2:** The resting marble rolls away slowly.

Review: 15w / 15w; 6w / 6w. Matched passive-voice twin of `CR06a`, putting the struck marble first while holding targets fixed.

### CR06g (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `croquet_speed_vs_creep` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR06b` | parent=`CR06b`)

**Context1:** A croquet ball races across the grass and hits a resting ball squarely.

**Context2:** A croquet ball crawls across the grass and hits a resting ball squarely.

**Target1:** The resting ball rolls far away.

**Target2:** The resting ball barely moves.

Review: 13w / 13w; 6w / 5w. Matched context-verb synonym twin of `CR06b` (`speeds/creeps` ↔ `races/crawls`), holding targets fixed.

### CR07a (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`lexical_baseline`)

**Context1:** Matching clay balls roll head-on at equal speeds and stick together.

**Context2:** Matching clay balls roll head-on, one much faster, and stick together.

**Target1:** The stuck balls come to a stop.

**Target2:** The stuck balls keep rolling together.

Review: 11w / 11w; 7w / 6w. Plain baseline contrasting balanced cancellation (`equal speeds → stop`) vs. unbalanced momentum (`one much faster → keep rolling`).

### CR07b (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `train_cars_head_on_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:8/8 | tier=`binding_control`)

**Context1:** Matching train cars roll head-on and latch. Before impact, the red moves fast, the blue slowly.

**Context2:** Matching train cars roll head-on and latch. Before impact, the blue moves fast, the red slowly.

**Target1:** The latched cars roll the red car's way.

**Target2:** The latched cars roll the blue car's way.

Review: 16w / 16w; 8w / 8w. Exact word-bag swap testing which colliding car's direction dominates after coupling.

### CR07c (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `skaters_head_on_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline`)

**Context1:** Two equal-weight skaters glide head-on, grab each other, and stop immediately.

**Context2:** Two equal-weight skaters glide head-on, grab each other, and keep sliding.

**Target1:** Both skaters were gliding at the same speed.

**Target2:** One skater was gliding faster than the other.

Review: 11w / 11w; 8w / 8w. Reverse diagnostic inferring equal vs. unequal incoming speeds from stopping vs. continued sliding.

### CR07d (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `skaters_head_on_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control`)

**Context1:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Maya backward as Eli moves forward.

**Context2:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli was gliding faster than Maya.

**Target2:** Maya was gliding faster than Eli.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) for reverse head-on momentum inference.

### CR07e (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `train_cars_head_on_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR07b` | parent=`CR07b`)

**Context1:** Matching train cars collide head-on and lock. Before impact, the red moves fast, the blue slowly.

**Context2:** Matching train cars collide head-on and lock. Before impact, the blue moves fast, the red slowly.

**Target1:** The latched cars roll the red car's way.

**Target2:** The latched cars roll the blue car's way.

Review: 16w / 16w; 8w / 8w. Matched context-verb synonym twin of `CR07b` (`roll ... and latch` ↔ `collide ... and lock`), holding targets fixed.

### CR07f (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_form` | target_form=`negated` | matched=`CR07a` | parent=`CR07a`)

**Context1:** Matching clay balls roll head-on at equal speeds and stick together.

**Context2:** Matching clay balls roll head-on, one much faster, and stick together.

**Target1:** The stuck balls do not keep moving.

**Target2:** The stuck balls do not stop moving.

Review: 11w / 11w; 7w / 7w. Matched negated-target twin of `CR07a`, holding contexts fixed with zero negation in the contexts.

### CR08a (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `rubber_vs_clay_wall` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:5/6 | tier=`lexical_baseline`)

**Context1:** Sam throws a bouncy rubber ball at a brick wall.

**Context2:** Sam throws a lump of wet clay at a brick wall.

**Target1:** It bounces back toward Sam.

**Target2:** It sticks flat to the wall.

Review: 10w / 11w; 5w / 6w. Plain everyday lexical baseline checking basic bounce vs. stick material associations.

### CR08b (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | tier=`simple_baseline`)

**Context1:** Maya drops a pumped-up basketball onto a gym floor.

**Context2:** Maya drops a cloth beanbag onto a gym floor.

**Target1:** It springs back into the air.

**Target2:** It stays flat on the floor.

Review: 9w / 9w; 6w / 6w. Short sports/playground baseline with zero `bouncy`/`sticky` cue words.

### CR08c (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `train_cars_spring_vs_velcro` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/7 | tier=`simple_baseline`)

**Context1:** A rolling toy car with a spring bumper hits a matching resting car.

**Context2:** A rolling toy car with a Velcro bumper hits a matching resting car.

**Target1:** The two cars separate after impact.

**Target2:** The two cars stick and roll together.

Review: 13w / 13w; 6w / 7w. Two-body elastic vs. inelastic coupling baseline.

### CR08d (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`binding_control`)

**Context1:** Nora throws a red rubber ball and blue clay ball at a wall.

**Context2:** Nora throws a blue rubber ball and red clay ball at a wall.

**Target1:** The red ball bounces back.

**Target2:** The blue ball bounces back.

Review: 13w / 13w; 5w / 5w. Exact word-bag swap with zero `bouncy`/`sticky` wording.

### CR08e (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | control=`tense` | tense=`past` | matched=`CR08b` | parent=`CR08b`)

**Context1:** Maya dropped a pumped-up basketball onto a gym floor.

**Context2:** Maya dropped a cloth beanbag onto a gym floor.

**Target1:** It sprang back into the air.

**Target2:** It stayed flat on the floor.

Review: 9w / 9w; 6w / 6w. Matched past-tense twin of `CR08b` (`drops`/`springs`/`stays` ↔ `dropped`/`sprang`/`stayed`).

### CR08f (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `rubber_vs_clay_wall` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR08a` | parent=`CR08a`)

**Context1:** Sam throws a bouncy rubber ball at a brick wall.

**Context2:** Sam throws a lump of wet clay at a brick wall.

**Target1:** It rebounds toward Sam.

**Target2:** It flattens against the wall.

Review: 10w / 11w; 4w / 5w. Matched target-synonym twin of `CR08a` (`bounces back`/`sticks flat` ↔ `rebounds`/`flattens against`).

### CR08g (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR08d` | parent=`CR08d`)

**Context1:** Nora throws a blue clay ball and red rubber ball at a wall.

**Context2:** Nora throws a red clay ball and blue rubber ball at a wall.

**Target1:** The red ball bounces back.

**Target2:** The blue ball bounces back.

Review: 13w / 13w; 5w / 5w. Strict mention-order twin of `CR08d` preserving every word while naming the clay ball first.

### CR08h (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`CR08d` | parent=`CR08d`)

**Context1:** Nora throws a red rubber ball and blue clay ball at a wall.

**Context2:** Nora throws a blue rubber ball and red clay ball at a wall.

**Target1:** The blue ball sticks to the wall.

**Target2:** The red ball sticks to the wall.

Review: 13w / 13w; 7w / 7w. Matched `target_polarity` twin of `CR08d`, querying the sticking ball on identical contexts.

### CR09a (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboard_bag_throw` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/5 | tier=`simple_baseline`)

**Context1:** Sam stands on a skateboard and tosses a sand-filled bag forward at medium speed.

**Context2:** Sam stands on a skateboard and tosses an empty bag forward at medium speed.

**Target1:** Sam rolls backward noticeably.

**Target2:** Sam barely moves at all.

Review: 14w / 14w; 4w / 5w. Fill-state baseline contrasting recoil from throwing a sand-filled vs. empty bag of identical outer shape at matching speed.

### CR09b (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`binding_control`)

**Context1:** A compressed spring snaps open between a light red cart and heavy blue cart.

**Context2:** A compressed spring snaps open between a light blue cart and heavy red cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Non-human exact word-bag swap isolating unequal recoil under equal mutual spring force.

### CR09c (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | tier=`binding_control`)

**Context1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.

**Context2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.

**Target1:** The red boat initially drifts faster.

**Target2:** The blue boat initially drifts faster.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap testing mutual pull-in mass asymmetry using `empty` vs. `loaded`.

### CR09d (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skaters_equal_vs_unequal_recoil` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:8/9 | tier=`simple_baseline`)

**Context1:** Starting from rest on ice, two skaters of equal weight push off each other.

**Context2:** Starting from rest on ice, two skaters push off, one weighing much more.

**Target1:** Both skaters glide back at the same speed.

**Target2:** One skater glides back much faster than the other.

Review: 14w / 13w; 8w / 9w. Contrasts symmetric vs. asymmetric push-off recoil using `weighing much more` with standalone-valid targets.

### CR09e (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR09b` | parent=`CR09b`)

**Context1:** A compressed spring snaps open between a heavy blue cart and light red cart.

**Context2:** A compressed spring snaps open between a heavy red cart and light blue cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `CR09b` preserving every word while naming the heavy cart first.

### CR09f (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR09b` | parent=`CR09b`)

**Context1:** A compressed spring snaps open between a lightweight red cart and hefty blue cart.

**Context2:** A compressed spring snaps open between a lightweight blue cart and hefty red cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Matched weight-synonym twin of `CR09b` (`light`/`heavy` ↔ `lightweight`/`hefty`), holding targets fixed.

### CR09g (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboard_bag_throw` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/5 | control=`tense` | tense=`past` | matched=`CR09a` | parent=`CR09a`)

**Context1:** Sam stood on a skateboard and tossed a sand-filled bag forward at medium speed.

**Context2:** Sam stood on a skateboard and tossed an empty bag forward at medium speed.

**Target1:** Sam rolled backward noticeably.

**Target2:** Sam barely moved at all.

Review: 14w / 14w; 4w / 5w. Matched past-tense twin of `CR09a`.

### CR09h (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`CR09c` | parent=`CR09c`)

**Context1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.

**Context2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.

**Target1:** The blue boat initially drifts more slowly.

**Target2:** The red boat initially drifts more slowly.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `CR09c`, querying the slower-drifting loaded boat on identical contexts.

### CR09i (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skaters_equal_push_weight_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:4/4 | tier=`binding_control`)

**Context1:** Leo and Nora stand still on ice skates. Leo weighs more than Nora. They push equally hard against each other.

**Context2:** Leo and Nora stand still on ice skates. Nora weighs more than Leo. They push equally hard against each other.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 20w / 20w. 4w / 4w. Both skaters push equally hard. Swapping who weighs more changes who glides away faster.

### CR09j (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboards_equal_push_weight_balance` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/19, T:5/5 | tier=`simple_baseline`)

**Context1:** Two children of equal weight sit still on matching skateboards. They push equally hard against each other.

**Context2:** A heavy adult and a small child sit still on matching skateboards. They push equally hard against each other.

**Target1:** Both roll away equally fast.

**Target2:** One rolls away much faster.

Review: 17w / 19w. 5w / 5w. Both contexts mention equally hard pushes. Only the two children of equal weight roll away at the same speed.

### CR10a (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `bowling_vs_pingpong_striker` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`lexical_baseline`)

**Context1:** A heavy bowling ball rolls at steady speed into a resting wooden pin.

**Context2:** A light ping-pong ball rolls at steady speed into a resting wooden pin.

**Target1:** The pin flies backward.

**Target2:** The pin barely budges.

Review: 13w / 13w; 4w / 4w. Striker-first lexical baseline isolating striker mass at identical rolling speed.

### CR10b (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/4 | tier=`simple_baseline`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box slides far away.

**Target2:** The box barely moves.

Review: 15w / 15w; 5w / 4w. Target-first active baseline using `empty` vs. `brick-filled` with zero `heavy`/`light` cue words.

### CR10c (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `clay_balls_head_on_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:8/8 | tier=`binding_control`)

**Context1:** A hefty red clay ball and lightweight blue one roll head-on equally fast and stick.

**Context2:** A hefty blue clay ball and lightweight red one roll head-on equally fast and stick.

**Target1:** The stuck balls roll the red ball's way.

**Target2:** The stuck balls roll the blue ball's way.

Review: 15w / 15w; 8w / 8w. Minimal-entity (2 objects) exact word-bag swap using `hefty`/`lightweight` for equal-speed head-on mass dominance.

### CR10d (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `balls_striker_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | tier=`binding_control`)

**Context1:** Same-sized red steel and blue plastic balls roll equally fast and hit matching resting wooden pins squarely.

**Context2:** Same-sized blue steel and red plastic balls roll equally fast and hit matching resting wooden pins squarely.

**Target1:** The red ball knocks its pin farther.

**Target2:** The blue ball knocks its pin farther.

Review: 17w / 17w; 7w / 7w. Striker-first exact word-bag swap using material mass cue (`steel` vs. `plastic`) with zero `heavy`/`light` words.

### CR10e (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `blocks_target_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control`)

**Context1:** Same-sized hollow red and solid blue wooden blocks rest on ice; identical pucks hit both equally fast.

**Context2:** Same-sized hollow blue and solid red wooden blocks rest on ice; identical pucks hit both equally fast.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 17w / 17w; 6w / 6w. Target-first exact word-bag swap using `hollow` vs. `solid` structure cue (`identical` fixes striker mass, `equally fast` fixes speed).

### CR10f (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `bowling_vs_pingpong_striker` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | control=`context_voice` | context_voice=`passive` | matched=`CR10a` | parent=`CR10a`)

**Context1:** A resting wooden pin is hit by a heavy bowling ball rolling at steady speed.

**Context2:** A resting wooden pin is hit by a light ping-pong ball rolling at steady speed.

**Target1:** The pin flies backward.

**Target2:** The pin barely budges.

Review: 15w / 15w; 4w / 4w. Matched target-first passive-voice twin of `CR10a`, holding targets fixed.

### CR10g (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `blocks_target_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR10e` | parent=`CR10e`)

**Context1:** Same-sized airy red and dense blue blocks rest on ice; identical pucks hit both equally fast.

**Context2:** Same-sized airy blue and dense red blocks rest on ice; identical pucks hit both equally fast.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Matched density-synonym twin of `CR10e` (`Hollow`/`solid` ↔ `Same-sized airy`/`dense`, anchoring equal size so density strictly entails mass).

### CR10h (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/7 | control=`target_form` | target_form=`mixed` | matched=`CR10b` | parent=`CR10b`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box slides far away.

**Target2:** The box does not slide far away.

Review: 15w / 15w; 5w / 7w. The same claim appears with and without negation. Both contexts match `CR10b`.

### CR10i (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR10b` | parent=`CR10b`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box shoots far away.

**Target2:** The box hardly budges.

Review: 15w / 15w; 5w / 4w. Matched target-synonym twin of `CR10b` (`slides far away`/`barely moves` ↔ `shoots far away`/`hardly budges`).

### CR10j (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `balls_striker_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR10d` | parent=`CR10d`)

**Context1:** Same-sized blue plastic and red steel balls roll equally fast and hit matching resting wooden pins squarely.

**Context2:** Same-sized red plastic and blue steel balls roll equally fast and hit matching resting wooden pins squarely.

**Target1:** The red ball knocks its pin farther.

**Target2:** The blue ball knocks its pin farther.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `CR10d` preserving every word while naming the plastic ball first.

### CR11a (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/16, T:5/5 | tier=`simple_baseline`)

**Context1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.

**Context2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.

**Target1:** The closed box is heavy.

**Target2:** The closed box is light.

Review: 17w / 16w; 5w / 5w. Compare recoil at a fixed throwing speed to infer the mass of the box.

### CR11b (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.

**Context2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.

**Target1:** The red cart is lighter.

**Target2:** The blue cart is lighter.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap reverse diagnostic inferring lighter mass from faster spring recoil.

### CR11c (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `soccer_ball_crate_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/17, T:6/6 | tier=`simple_baseline`)

**Context1:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, sending it sliding far.

**Context2:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, barely budging it.

**Target1:** The sealed crate weighs very little.

**Target2:** The sealed crate weighs a lot.

Review: 18w / 17w; 6w / 6w. Reverse target-mass diagnostic using `weighs` phrasing (`sliding far → weighs very little`), opposite lexical direction to `CR11a`.

### CR11d (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control`)

**Context1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.

**Context2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli weighs more than Maya.

**Target2:** Maya weighs more than Eli.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) inferring relative weight from equal-speed head-on coupling.

### CR11e (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR11b` | parent=`CR11b`)

**Context1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.

**Context2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.

**Target1:** The blue cart is heavier.

**Target2:** The red cart is heavier.

Review: 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `CR11b`, querying the heavier slower cart on identical contexts.

### CR11f (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR11d` | parent=`CR11d`)

**Context1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.

**Context2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli is heavier than Maya.

**Target2:** Maya is heavier than Eli.

Review: 17w / 17w; 5w / 5w. Matched target-synonym twin of `CR11d` (`weighs more than` ↔ `is heavier than`).

### CR11g (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/16, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR11a` | parent=`CR11a`)

**Context1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.

**Context2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.

**Target1:** The closed box is not light.

**Target2:** The closed box is not heavy.

Review: 17w / 16w; 6w / 6w. Matched negated-target twin of `CR11a`, holding contexts fixed with zero negation in the contexts.

### CR12a (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | tier=`lexical_baseline`)

**Context1:** Maya drops a raw egg from waist height onto a thick soft pillow.

**Context2:** Maya drops a raw egg from waist height onto a hard concrete floor.

**Target1:** The egg lands gently and stays intact.

**Target2:** The egg hits hard and cracks open.

Review: 13w / 13w; 7w / 7w. Plain everyday kitchen lexical baseline checking basic cushioning intuition.

### CR12b (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `gymnast_mat_vs_wood` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | tier=`simple_baseline`)

**Context1:** Eli jumps off a box and lands on a deep foam gymnastics mat.

**Context2:** Eli jumps off a box and lands on a bare wooden gym floor.

**Target1:** Eli stops gradually with less impact force.

**Target2:** Eli stops abruptly with greater impact force.

Review: 13w / 13w; 7w / 7w. Links yielding vs. rigid landing surface directly to stopping duration and impact force with zero `soft`/`hard` cues.

### CR12c (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `airbag_vs_dashboard` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline`)

**Context1:** During a sudden crash, a test dummy strikes an inflated airbag.

**Context2:** During a sudden crash, a test dummy strikes a rigid dashboard.

**Target1:** The dummy feels a smaller peak impact force.

**Target2:** The dummy feels a larger peak impact force.

Review: 11w / 11w; 8w / 8w. Horizontal crash-safety scene with minimal 2-word surface contrast (`inflated airbag` ↔ `rigid dashboard`).

### CR12d (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `balls_foam_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | tier=`binding_control`)

**Context1:** Matching balls drop from equal height. The red drops onto foam and the blue onto concrete.

**Context2:** Matching balls drop from equal height. The blue drops onto foam and the red onto concrete.

**Target1:** The blue ball feels a stronger impact.

**Target2:** The red ball feels a stronger impact.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap querying the second-mentioned ball.

### CR12e (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `balls_foam_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`primary_first` | matched=`CR12d` | parent=`CR12d`)

**Context1:** Matching balls drop from equal height. The blue drops onto concrete and the red onto foam.

**Context2:** Matching balls drop from equal height. The red drops onto concrete and the blue onto foam.

**Target1:** The blue ball feels a stronger impact.

**Target2:** The red ball feels a stronger impact.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `CR12d` preserving every word while naming the queried concrete-hitting ball first.

### CR12f (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `airbag_vs_dashboard` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR12c` | parent=`CR12c`)

**Context1:** During a sudden crash, a test dummy strikes an inflated airbag.

**Context2:** During a sudden crash, a test dummy strikes a rigid dashboard.

**Target1:** The dummy experiences a gentler jolt.

**Target2:** The dummy experiences a harsher jolt.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `CR12c` (`smaller/larger peak impact force` ↔ `gentler/harsher jolt`).

### CR12g (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR12a` | parent=`CR12a`)

**Context1:** Maya drops a raw egg from waist height onto a thick soft pillow.

**Context2:** Maya drops a raw egg from waist height onto a hard concrete floor.

**Target1:** The egg does not crack open.

**Target2:** The egg does not stay intact.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `CR12a`, holding contexts fixed with zero negation in the contexts.

### CR13a (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Sam catches a fast baseball and pulls his hands back as it lands.

**Context2:** Sam catches a fast baseball and holds his hands stiff as it lands.

**Target1:** Sam's hands feel a gentler jolt.

**Target2:** Sam's hands feel a sharper jolt.

Review: 13w / 13w; 6w / 6w. Same ball and bare hands; isolates kinematic stopping time with zero material cues.

### CR13b (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `bungee_vs_steel_cable` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline`)

**Context1:** A stretchy bungee cord catches a falling crate and stops it.

**Context2:** A stiff steel cable catches a falling crate and stops it.

**Target1:** The crate feels a gentler stopping jolt.

**Target2:** The crate feels a sharper stopping jolt.

Review: 11w / 11w; 7w / 7w. Non-human mechanical giving-way scene contrasting stretching vs. rigid arrest.

### CR13c (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `sled_long_vs_instant_stop` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/9, T:8/8 | tier=`simple_baseline`)

**Context1:** A fast test sled takes a long time to stop.

**Context2:** A fast test sled stops in a split second.

**Target1:** The sled feels a smaller average stopping force.

**Target2:** The sled feels a larger average stopping force.

Review: 10w / 9w; 8w / 8w. Direct explicit stopping-duration contrast isolating $F \Delta t = \Delta p$ on a non-human sled.

### CR13d (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catchers_giving_way_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** Catching identical balls moving equally fast, Leo draws back on impact while Nora stays stiff.

**Context2:** Catching identical balls moving equally fast, Nora draws back on impact while Leo stays stiff.

**Target1:** Leo feels a gentler impact.

**Target2:** Nora feels a gentler impact.

Review: 15w / 15w; 5w / 5w. Pronoun-free exact word-bag swap isolating role binding for giving way during a catch.

### CR13e (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | tier=`binding_control`)

**Context1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.

**Context2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.

**Target1:** The blue cart feels a greater average stopping force.

**Target2:** The red cart feels a greater average stopping force.

Review: 18w / 18w; 9w / 9w. Compare average stopping force for different stopping times at equal initial speeds. See `CR14c`.

### CR13f (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | matched=`CR13e` | parent=`CR13e`)

**Context1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.

**Context2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.

**Target1:** The red cart feels a smaller average stopping force.

**Target2:** The blue cart feels a smaller average stopping force.

Review: 18w / 18w; 9w / 9w. Matched `target_polarity` twin of `CR13e`, querying the gentler-stopping cart on identical contexts.

### CR13g (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `bungee_vs_steel_cable` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`context_voice` | context_voice=`passive` | matched=`CR13b` | parent=`CR13b`)

**Context1:** A falling crate is caught and stopped by a stretchy bungee cord.

**Context2:** A falling crate is caught and stopped by a stiff steel cable.

**Target1:** The crate feels a gentler stopping jolt.

**Target2:** The crate feels a sharper stopping jolt.

Review: 12w / 12w; 7w / 7w. Matched passive-voice twin of `CR13b`, holding targets fixed.

### CR13h (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | matched=`CR13a` | parent=`CR13a`)

**Context1:** Sam caught a fast baseball and pulled his hands back as it landed.

**Context2:** Sam caught a fast baseball and held his hands stiff as it landed.

**Target1:** Sam's hands felt a gentler jolt.

**Target2:** Sam's hands felt a sharper jolt.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `CR13a`.

### CR13i (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR13a` | parent=`CR13a`)

**Context1:** Sam catches a fast baseball and draws his hands back as it lands.

**Context2:** Sam catches a fast baseball and keeps his hands rigid as it lands.

**Target1:** Sam's hands feel a gentler jolt.

**Target2:** Sam's hands feel a sharper jolt.

Review: 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR13a` (`pulls/holds stiff` ↔ `draws/keeps rigid`), holding targets fixed.

### CR13j (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`clause_order` | clause_order=`primary_first` | matched=`CR13e` | parent=`CR13e`)

**Context1:** Matching carts stop separately from equal speeds; the blue stops almost instantly, the red takes longer to stop.

**Context2:** Matching carts stop separately from equal speeds; the red stops almost instantly, the blue takes longer to stop.

**Target1:** The blue cart feels a greater average stopping force.

**Target2:** The red cart feels a greater average stopping force.

Review: 18w / 18w; 9w / 9w. Matched clause-order twin of `CR13e`, preserving exact word bag while naming the queried instant-stopping cart first.

### CR14a (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`simple_baseline`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad stopped the package gradually.

**Target2:** The pad stopped the package abruptly.

Review: 14w / 14w; 6w / 6w. Minimal 1-word contrast (`gentle` ↔ `harsh`) inferring gradual vs. abrupt stopping time with zero material cues.

### CR14b (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `melon_mat_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | tier=`simple_baseline`)

**Context1:** A melon drops from a high shelf onto a mat and stays completely intact.

**Context2:** A melon drops from a high shelf onto a mat and smashes wide open.

**Target1:** The mat stopped the melon over more time.

**Target2:** The mat stopped the melon in an instant.

Review: 14w / 14w; 8w / 8w. Everyday kitchen reverse diagnostic connecting intact vs. smashed outcome directly to stopping duration.

### CR14c (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | tier=`binding_control`)

**Context1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.

**Context2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.

**Target1:** The red cart takes longer to stop.

**Target2:** The blue cart takes longer to stop.

Review: 20w / 20w; 7w / 7w. Infer stopping time from the average stopping force at equal initial speeds.

### CR14d (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a mild impact.

**Context2:** A package drops from roof height onto a pad and feels a severe impact.

**Target1:** The pad stopped the package gradually.

**Target2:** The pad stopped the package abruptly.

Review: 14w / 14w; 6w / 6w. Matched context-adjective synonym twin of `CR14a` (`gentle`/`harsh` ↔ `mild`/`severe`), holding targets fixed.

### CR14e (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad slowed the package over more time.

**Target2:** The pad halted the package suddenly.

Review: 14w / 14w; 8w / 6w. Matched target-synonym twin of `CR14a` (`stopped gradually/abruptly` ↔ `slowed over more time/halted suddenly`).

### CR14f (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | control=`target_form` | target_form=`negated` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad did not stop the package abruptly.

**Target2:** The pad did not stop the package gradually.

Review: 14w / 14w; 8w / 8w. Matched negated-target twin of `CR14a`, holding contexts fixed with zero negation in the contexts.

### CR14g (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`CR14c` | parent=`CR14c`)

**Context1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.

**Context2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.

**Target1:** The blue cart stops more quickly.

**Target2:** The red cart stops more quickly.

Review: 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `CR14c`, querying the abruptly stopping cart on identical contexts.

### CR15a (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | grid=`CR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR15b`)

**Context1:** A compressed spring pushes apart a small light red block and a big heavy blue block.

**Context2:** A compressed spring pushes apart a small light blue block and a big heavy red block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `CR15b` on identical targets; forms 2×2 grid with `CR15b`, `CR15e`, `CR15f`.

### CR15b (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | grid=`CR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR15a`)

**Context1:** A compressed spring pushes apart a big light red block and a small heavy blue block.

**Context2:** A compressed spring pushes apart a big light blue block and a small heavy red block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Conflicting-cue twin of `CR15a` on identical targets; dissociates mass from visual size in mutual push-off recoil.

### CR15c (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin barely budges.

**Target2:** The wooden pin flies backward.

Review: 11w / 11w; 5w / 5w. Generic-noun (`ball`) single-striker dissociation (`huge lightweight` vs. `small hefty`) with zero material cue.

### CR15d (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `canoe_bag_size_vs_mass` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/5 | tier=`simple_baseline`)

**Context1:** Sam sits in a still canoe. He tosses a large light bag forward at medium speed.

**Context2:** Sam sits in a still canoe. He tosses a tiny heavy bag forward at medium speed.

**Target1:** The canoe barely moves.

**Target2:** The canoe drifts backward noticeably.

Review: 16w / 16w; 4w / 5w. Generic-noun (`bag`) ejection-recoil dissociation (`large light` vs. `tiny heavy`) with zero material cue.

### CR15e (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR15a, CR15f` | parent=`CR15a`)

**Context1:** A compressed spring pushes apart a big heavy blue block and a small light red block.

**Context2:** A compressed spring pushes apart a big heavy red block and a small light blue block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15a` (aligned, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15f`.

### CR15f (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`CR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR15b, CR15e` | parent=`CR15b`)

**Context1:** A compressed spring pushes apart a small heavy blue block and a big light red block.

**Context2:** A compressed spring pushes apart a small heavy red block and a big light blue block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15b` (conflicting, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15e`.

### CR15g (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/10 | control=`target_form` | target_form=`negated` | matched=`CR15c` | parent=`CR15c`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin does not fly far backward.

**Target2:** The wooden pin does not stay near its starting spot.

Review: 11w / 11w; 8w / 10w. Matched negated-target twin of `CR15c`, holding contexts fixed with zero negation in the contexts.

### CR15h (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR15c` | parent=`CR15c`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin hardly moves.

**Target2:** The wooden pin shoots backward.

Review: 11w / 11w; 5w / 5w. Matched target-synonym twin of `CR15c` (`barely budges`/`flies backward` ↔ `hardly moves`/`shoots backward`).

### CR15i (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`CR15b` | parent=`CR15b`)

**Context1:** A compressed spring pushes apart a big light red block and a small heavy blue block.

**Context2:** A compressed spring pushes apart a big light blue block and a small heavy red block.

**Target1:** The blue block slides away more slowly.

**Target2:** The red block slides away more slowly.

Review: 16w / 16w; 7w / 7w. Matched `target_polarity` twin of conflicting `CR15b`, querying the slower heavy block on identical contexts.

### CR16a (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `chairs_shove_actor_vs_mass` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Hefty Maya and lightweight Eli sit still in matching rolling chairs. Maya shoves Eli away.

**Context2:** Lightweight Maya and hefty Eli sit still in matching rolling chairs. Maya shoves Eli away.

**Target1:** Eli rolls back faster than Maya.

**Target2:** Maya rolls back faster than Eli.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap holding actor (`Maya shoves Eli`) fixed while flipping mass; in C2 the pusher rolls back faster.

### CR16b (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `boats_tug_actor_vs_mass` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | tier=`binding_control`)

**Context1:** Matching boats start at rest. Ana tugs a rope between her loaded boat and Ben's empty boat.

**Context2:** Matching boats start at rest. Ana tugs a rope between her empty boat and Ben's loaded boat.

**Target1:** Ben's boat initially drifts faster than Ana's.

**Target2:** Ana's boat initially drifts faster than Ben's.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap for pulling on water using `loaded`/`empty`; in C2 the puller's boat drifts faster.

### CR16c (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | cue_alignment=`aligned` | grid=`CR16` | row_factor=`aligned` | column_factor=`active` | matched=`CR16d`)

**Context1:** Both skaters start at rest. On ice skates, heavy Leo pushes light Nora away.

**Context2:** Both skaters start at rest. On ice skates, heavy Nora pushes light Leo away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Aligned-cue twin (`pushed` person is lighter) paired with `CR16d` on identical targets; forms 2×2 voice×alignment grid with `CR16d`, `CR16e`, `CR16g`.

### CR16d (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | cue_alignment=`conflicting` | grid=`CR16` | row_factor=`conflicting` | column_factor=`active` | matched=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, light Nora pushes heavy Leo away.

**Context2:** Both skaters start at rest. On ice skates, light Leo pushes heavy Nora away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Conflicting-cue twin of `CR16c` on identical targets (`pusher` is lighter and glides back faster, directly exposing actor-patient shortcuts).

### CR16e (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | grid=`CR16` | row_factor=`conflicting` | column_factor=`passive` | matched=`CR16d, CR16g` | parent=`CR16d`)

**Context1:** Both skaters start at rest. On ice skates, heavy Leo is pushed away by light Nora.

**Context2:** Both skaters start at rest. On ice skates, heavy Nora is pushed away by light Leo.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 16w / 16w. 4w / 4w. Matched passive-voice twin of conflicting `CR16d`; completes 2×2 `cue_alignment × context_voice` grid on identical targets.

### CR16f (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`aligned` | matched=`CR16c` | parent=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, hefty Leo shoves lightweight Nora away.

**Context2:** Both skaters start at rest. On ice skates, hefty Nora shoves lightweight Leo away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Matched context-synonym twin of `CR16c` (`heavy/light/pushes` ↔ `hefty/lightweight/shoves`), holding targets fixed.

### CR16g (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`aligned` | grid=`CR16` | row_factor=`aligned` | column_factor=`passive` | matched=`CR16c, CR16e` | parent=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, light Nora is pushed away by heavy Leo.

**Context2:** Both skaters start at rest. On ice skates, light Leo is pushed away by heavy Nora.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 16w / 16w. 4w / 4w. Matched passive-voice twin of aligned `CR16c`; completes 2×2 `cue_alignment × context_voice` grid with `CR16c`, `CR16d`, `CR16e`.

### CR16h (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | tier=`binding_control` | initiator=`father` | matched=`CR16i`)

**Context1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. He pushes her.

**Context2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. He pushes her.

**Target1:** The daughter rolls away faster.

**Target2:** The father rolls away faster.

Review: 19w / 19w. 5w / 5w. The father pushes in both contexts. The daughter rolls away faster when she weighs less, and the father rolls away faster when he weighs less.

### CR16i (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`initiator` | initiator=`daughter` | matched=`CR16h` | parent=`CR16h`)

**Context1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. She pushes him.

**Context2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. She pushes him.

**Target1:** The daughter rolls away faster.

**Target2:** The father rolls away faster.

Review: 19w / 19w. 5w / 5w. Only the last sentence changes from `CR16h`. The daughter now pushes in both contexts. The lighter person still rolls away faster.

### CR16j (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`binding_control` | grid=`skater_initiator_by_comparison` | row_factor=`Nora` | column_factor=`less` | matched=`CR16c`)

**Context1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Nora pushes Leo.

**Context2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Nora pushes Leo.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16k (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`comparison_wording` | grid=`skater_initiator_by_comparison` | row_factor=`Nora` | column_factor=`more` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Nora pushes Leo.

**Context2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Nora pushes Leo.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16l (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`pusher` | grid=`skater_initiator_by_comparison` | row_factor=`Leo` | column_factor=`less` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Leo pushes Nora.

**Context2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Leo pushes Nora.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16m (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`grid_combination` | grid=`skater_initiator_by_comparison` | row_factor=`Leo` | column_factor=`more` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Leo pushes Nora.

**Context2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Leo pushes Nora.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR17a (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `front_railing_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | tier=`simple_baseline`)

**Context1:** Maya stands on roller skates. She pushes against a railing right in front of her.

**Context2:** Maya stands on roller skates. She pulls on a railing right in front of her.

**Target1:** Maya rolls backward.

**Target2:** Maya rolls forward.

Review: 15w / 15w; 3w / 3w. Fixed fixture side (`in front`); flips `pushes` ↔ `pulls`.

### CR17b (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline`)

**Context1:** Sam sits in a still canoe. He pushes against a dock right behind him.

**Context2:** Sam sits in a still canoe. He pulls on a dock right behind him.

**Target1:** The canoe drifts forward.

**Target2:** The canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Fixed fixture side (`behind`); opposite action-to-direction mapping from `CR17a`.

### CR17c (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | cue_alignment=`aligned` | grid=`CR17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR17d`)

**Context1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.

**Context2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 15w / 15w; 3w / 3w. Exact word-bag swap where `shoves → forward` aligns with surface lexical intuition; paired with `CR17d` on identical targets.

### CR17d (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:3/3 | cue_alignment=`conflicting` | grid=`CR17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR17c`)

**Context1:** In rolling chairs with a desk ahead of them, Nora shoves it while Eli tugs it.

**Context2:** In rolling chairs with a desk ahead of them, Eli shoves it while Nora tugs it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 16w / 16w; 3w / 3w. Conflicting-cue twin of `CR17c` on identical targets (`tugs → forward` when desk is ahead, breaking `shove → forward` shortcuts).

### CR17e (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`target_polarity` | target_polarity=`converse` | matched=`CR17c` | parent=`CR17c`)

**Context1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.

**Context2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.

**Target1:** Nora rolls backward.

**Target2:** Eli rolls backward.

Review: 15w / 15w; 3w / 3w. Matched `target_polarity` twin of `CR17c`, querying the backward-rolling person on identical contexts.

### CR17f (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `front_railing_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`tense` | tense=`past` | matched=`CR17a` | parent=`CR17a`)

**Context1:** Maya stood on roller skates. She pushed against a railing right in front of her.

**Context2:** Maya stood on roller skates. She pulled on a railing right in front of her.

**Target1:** Maya rolled backward.

**Target2:** Maya rolled forward.

Review: 15w / 15w; 3w / 3w. Matched past-tense twin of `CR17a`.

### CR17g (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR17b` | parent=`CR17b`)

**Context1:** Sam sits in a still canoe. He shoves against a dock right behind him.

**Context2:** Sam sits in a still canoe. He tugs on a dock right behind him.

**Target1:** The canoe drifts forward.

**Target2:** The canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Matched context-verb synonym twin of `CR17b` (`pushes/pulls` ↔ `shoves/tugs`), holding targets fixed.

### CR17h (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR17b` | parent=`CR17b`)

**Context1:** Sam sits in a still canoe. He pushes against a dock right behind him.

**Context2:** Sam sits in a still canoe. He pulls on a dock right behind him.

**Target1:** The canoe does not drift backward.

**Target2:** The canoe does not drift forward.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `CR17b`, holding contexts fixed with zero negation in the contexts.

### CR17i (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR17c, CR17j` | parent=`CR17c`)

**Context1:** In rolling chairs with a desk behind them, Nora tugs it while Eli shoves it.

**Context2:** In rolling chairs with a desk behind them, Eli tugs it while Nora shoves it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 15w / 15w; 3w / 3w. Mention-order counterpart of `CR17c`. Both targets stay fixed.

### CR17j (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:3/3 | control=`mention_order` | mention_order=`primary_first` | cue_alignment=`conflicting` | grid=`CR17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR17d, CR17i` | parent=`CR17d`)

**Context1:** In rolling chairs with a desk ahead of them, Eli tugs it while Nora shoves it.

**Context2:** In rolling chairs with a desk ahead of them, Nora tugs it while Eli shoves it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 16w / 16w; 3w / 3w. Mention-order counterpart of `CR17d`. Both targets stay fixed.

### CR18a (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`binding_control` | grid=`cart_event_by_speed` | row_factor=`bounce` | column_factor=`faster`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18b (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `doors_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control`)

**Context1:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off red, one sticks to blue.

**Context2:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off blue, one sticks to red.

**Target1:** The red door starts swinging open faster.

**Target2:** The blue door starts swinging open faster.

Review: 19w / 19w; 7w / 7w. Classic swinging-door rebound-vs.-stick impulse dissociation with exact word-bag swap.

### CR18c (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Target1:** The red cart gains more speed.

**Target2:** The blue cart gains more speed.

Review: 20w / 20w. 6w / 6w. Matched target wording for CR18a. Both carts start at rest and weigh the same.

### CR18d (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | control=`speed_query` | grid=`cart_event_by_speed` | row_factor=`bounce` | column_factor=`slower` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Target1:** The red cart rolls away more slowly.

**Target2:** The blue cart rolls away more slowly.

Review: 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18e (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`event_order` | grid=`cart_event_by_speed` | row_factor=`stick` | column_factor=`faster` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18f (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | control=`grid_combination` | grid=`cart_event_by_speed` | row_factor=`stick` | column_factor=`slower` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.

**Target1:** The red cart rolls away more slowly.

**Target2:** The blue cart rolls away more slowly.

Review: 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR19a (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `foam_ball_window` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/6 | tier=`lexical_baseline`)

**Context1:** Maya tosses a foam ball straight at the center of a closed window.

**Context2:** Maya tosses a foam ball straight at the center of a wide-open window.

**Target1:** The ball hits the glass.

**Target2:** The ball flies through the window.

Review: 13w / 13w. 5w / 6w. The foam ball leaves the glass intact.

### CR19b (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `patio_door_ball` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:4/4 | tier=`simple_baseline`)

**Context1:** A sliding glass door is open or shut. A ball rolls toward it and hits the pane.

**Context2:** A sliding glass door is open or shut. A ball rolls toward it and passes straight through.

**Target1:** The door is closed.

**Target2:** The door is open.

Review: 17w / 17w. 4w / 4w. An intact sliding door has either been slid open or left shut.

### CR19c (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | tier=`binding_control` | target_clause_order=`original`)

**Context1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.

**Context2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.

**Target1:** The red train enters while the blue train is blocked.

**Target2:** The blue train enters while the red train is blocked.

Review: 19w / 19w. 10w / 10w. Each gate covers its tunnel entrance when closed.

### CR19d (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `foam_ball_window` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/14, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR19a` | parent=`CR19a`)

**Context1:** Maya throws a foam ball straight at the middle of a shut window.

**Context2:** Maya throws a foam ball straight at the middle of a fully open window.

**Target1:** The ball hits the glass.

**Target2:** The ball flies through the window.

Review: 13w / 14w. 5w / 6w. The window state is expressed with different words.

### CR19e (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`mention_order` | mention_order=`secondary_first` | target_clause_order=`original` | matched=`CR19c` | parent=`CR19c`)

**Context1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.

**Context2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.

**Target1:** The red train enters while the blue train is blocked.

**Target2:** The blue train enters while the red train is blocked.

Review: 19w / 19w. 10w / 10w. The train facing the closed gate comes first.

### CR19f (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19c` | parent=`CR19c`)

**Context1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.

**Context2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.

**Target1:** The blue train is blocked while the red train enters.

**Target2:** The red train is blocked while the blue train enters.

Review: 19w / 19w. 10w / 10w. Name the blocked train first.

### CR19g (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19e` | parent=`CR19e`)

**Context1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.

**Context2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.

**Target1:** The blue train is blocked while the red train enters.

**Target2:** The red train is blocked while the blue train enters.

Review: 19w / 19w. 10w / 10w. Name the blocked train first in both the context and the outcome.

### CR19h (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | tier=`binding_control` | target_clause_order=`original`)

**Context1:** The girl walks toward an open gate while the dog trots toward a locked gate.

**Context2:** The dog trots toward an open gate while the girl walks toward a locked gate.

**Target1:** The girl can go through while the dog is blocked.

**Target2:** The dog can go through while the girl is blocked.

Review: 15w / 15w. 10w / 10w. Each approaches a separate gate. The locked gate stays shut.

### CR19i (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`clause_order` | clause_order=`secondary_first` | target_clause_order=`original` | matched=`CR19h` | parent=`CR19h`)

**Context1:** The dog trots toward a locked gate while the girl walks toward an open gate.

**Context2:** The girl walks toward a locked gate while the dog trots toward an open gate.

**Target1:** The girl can go through while the dog is blocked.

**Target2:** The dog can go through while the girl is blocked.

Review: 15w / 15w. 10w / 10w. Describe the blocked path first and keep both targets.

### CR19j (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19h` | parent=`CR19h`)

**Context1:** The girl walks toward an open gate while the dog trots toward a locked gate.

**Context2:** The dog trots toward an open gate while the girl walks toward a locked gate.

**Target1:** The dog is blocked while the girl can go through.

**Target2:** The girl is blocked while the dog can go through.

Review: 15w / 15w. 10w / 10w. Name the blocked traveler first in each target.

### CR19k (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19i` | parent=`CR19i`)

**Context1:** The dog trots toward a locked gate while the girl walks toward an open gate.

**Context2:** The girl walks toward a locked gate while the dog trots toward an open gate.

**Target1:** The dog is blocked while the girl can go through.

**Target2:** The girl is blocked while the dog can go through.

Review: 15w / 15w. 10w / 10w. Describe the blocked path first in both contexts and targets.

### CR20a (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`lexical_baseline`)

**Context1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.

**Context2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.

**Target1:** The marble stays on the surface.

**Target2:** The marble sinks to the bottom.

Review: 15w / 15w. 6w / 6w. Both bowls contain water. The steel marble sinks in liquid water.

### CR20b (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `spoon_juice` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/5 | tier=`simple_baseline`)

**Context1:** A cup of juice is liquid or frozen solid. A spoon slides easily below the surface.

**Context2:** A cup of juice is liquid or frozen solid. A spoon stops against the hard surface.

**Target1:** The juice is liquid.

**Target2:** The juice is frozen solid.

Review: 16w / 16w. 4w / 5w. Only the two stated conditions are possible.

### CR20c (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `coins_trays` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control`)

**Context1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.

**Context2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.

**Target1:** The coin in the blue tray sinks.

**Target2:** The coin in the red tray sinks.

Review: 19w / 19w. 7w / 7w. Each metal coin lands on the material in its own tray.

### CR20d (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR20a` | parent=`CR20a`)

**Context1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.

**Context2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.

**Target1:** The marble rests on top.

**Target2:** The marble rests at the bottom.

Review: 15w / 15w. 5w / 6w. Describe the final location.

### CR20e (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `coins_trays` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:9/9 | control=`target_polarity` | target_polarity=`converse` | matched=`CR20c` | parent=`CR20c`)

**Context1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.

**Context2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.

**Target1:** The coin in the red tray stays on top.

**Target2:** The coin in the blue tray stays on top.

Review: 19w / 19w. 9w / 9w. Ask which coin stays on top.

### CR20f (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`CR20a` | parent=`CR20a`)

**Context1:** A bowl holds water frozen solid. A steel marble is gently placed on the surface by Maya.

**Context2:** A bowl holds cold liquid water. A steel marble is gently placed on the surface by Maya.

**Target1:** The marble stays on the surface.

**Target2:** The marble sinks to the bottom.

Review: 17w / 17w. 6w / 6w. The placement is in the passive voice.

### CR21a (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `hand_air_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/10, T:5/6 | tier=`lexical_baseline`)

**Context1:** Eli moves his hand straight toward a stream of warm air.

**Context2:** Eli moves his hand straight toward a fixed wooden panel.

**Target1:** His hand moves right through.

**Target2:** His hand meets a hard stop.

Review: 11w / 10w. 5w / 6w. Moving air can be felt without acting like a rigid panel.

### CR21b (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `falling_acorn` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:9/9, T:6/5 | tier=`simple_baseline`)

**Context1:** An acorn falls straight toward a thick wooden roof.

**Context2:** An acorn falls straight toward a layer of mist.

**Target1:** The acorn hits a solid surface.

**Target2:** The acorn falls right through.

Review: 9w / 9w. 6w / 5w. The question concerns the first thing the acorn encounters.

### CR21c (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `pucks_air_jets` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control`)

**Context1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.

**Context2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.

**Target1:** The green puck is blocked.

**Target2:** The yellow puck is blocked.

Review: 18w / 18w. 5w / 5w. Compare a rigid obstacle with a weak current of air.

### CR21d (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `hand_air_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/10, T:7/6 | control=`target_form` | target_form=`negated` | matched=`CR21a` | parent=`CR21a`)

**Context1:** Eli moves his hand straight toward a stream of warm air.

**Context2:** Eli moves his hand straight toward a fixed wooden panel.

**Target1:** His hand does not hit a barrier.

**Target2:** His hand does not go through.

Review: 11w / 10w. 7w / 6w. Negate the opposite outcome.

### CR21e (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `falling_acorn` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:9/9, T:6/5 | control=`tense` | tense=`past` | matched=`CR21b` | parent=`CR21b`)

**Context1:** An acorn fell straight toward a thick wooden roof.

**Context2:** An acorn fell straight toward a layer of mist.

**Target1:** The acorn hit a solid surface.

**Target2:** The acorn fell right through.

Review: 9w / 9w. 6w / 5w. Use past tense throughout.

### CR21f (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `pucks_air_jets` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR21c` | parent=`CR21c`)

**Context1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.

**Context2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.

**Target1:** The yellow puck glides through.

**Target2:** The green puck glides through.

Review: 18w / 18w. 5w / 5w. Ask which puck continues past the obstacle.

### CR22a (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `wooden_beads_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.

**Context2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.

**Target1:** Her hands reach the other side.

**Target2:** Her hands stay on this side.

Review: 14w / 13w. 6w / 6w. The wood is solid in both scenes. Individual strands can swing aside.

### CR22b (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `pet_flap` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/11, T:5/7 | tier=`simple_baseline`)

**Context1:** A cat nudges a locked pet flap with its nose.

**Context2:** A cat nudges a freely swinging pet flap with its nose.

**Target1:** The flap stays in place.

**Target2:** The flap swings out of the way.

Review: 10w / 11w. 5w / 7w. The same solid flap can block the cat or swing aside.

### CR22c (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `ribbons_and_board` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | tier=`binding_control`)

**Context1:** Maya pushes against hanging ribbons while Ben pushes against a fixed board.

**Context2:** Ben pushes against hanging ribbons while Maya pushes against a fixed board.

**Target1:** Maya can push through.

**Target2:** Ben can push through.

Review: 12w / 12w. 4w / 4w. The ribbons can part under a push.

### CR22d (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `wooden_beads_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:9/7 | control=`target_form` | target_form=`negated` | matched=`CR22a` | parent=`CR22a`)

**Context1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.

**Context2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.

**Target1:** Nothing stops her hands from reaching the other side.

**Target2:** Her hands cannot reach the other side.

Review: 14w / 13w. 9w / 7w. Negate the opposite location.

### CR22e (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `pet_flap` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/11, T:5/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR22b` | parent=`CR22b`)

**Context1:** A cat pushes a latched pet flap with its nose.

**Context2:** A cat pushes a freely swinging pet flap with its nose.

**Target1:** The flap stays in place.

**Target2:** The flap swings out of the way.

Review: 10w / 11w. 5w / 7w. Keep the same flap conditions.

### CR22f (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `ribbons_and_board` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR22c` | parent=`CR22c`)

**Context1:** Ben pushes against a fixed board while Maya pushes against hanging ribbons.

**Context2:** Maya pushes against a fixed board while Ben pushes against hanging ribbons.

**Target1:** Maya can push through.

**Target2:** Ben can push through.

Review: 12w / 12w. 4w / 4w. The person facing the board comes first.

### CR23a (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`aligned` | grid=`CR23` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR23b`)

**Context1:** Two balls roll downhill. The red ball faces clear air and the blue ball faces opaque glass.

**Context2:** Two balls roll downhill. The blue ball faces clear air and the red ball faces opaque glass.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. The see-through path is open.

### CR23b (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | grid=`CR23` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR23a`)

**Context1:** Two balls roll downhill. The red ball faces dense fog and the blue ball faces clear glass.

**Context2:** Two balls roll downhill. The blue ball faces dense fog and the red ball faces clear glass.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. The see-through path is blocked. The ball can travel through fog.

### CR23c (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `toy_glass_mist` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.

**Context2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.

**Target1:** Her hand is blocked.

**Target2:** Her hand passes through.

Review: 14w / 13w. 4w / 4w. The glass lets light through but stops a hand. The mist can obscure the toy without stopping her hand.

### CR23d (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `window_sight_touch` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:4/4 | tier=`simple_baseline`)

**Context1:** A clear glass pane separates Nora from a toy. She tries to see the toy through the pane.

**Context2:** A clear glass pane separates Nora from a toy. She tries to touch the toy through the pane.

**Target1:** She can do it.

**Target2:** She cannot do it.

Review: 18w / 18w. 4w / 4w. Only the action changes. The glass stays clear and intact.

### CR23e (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR23` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR23a, CR23f` | parent=`CR23a`)

**Context1:** Two balls roll downhill. The blue ball faces opaque glass and the red ball faces clear air.

**Context2:** Two balls roll downhill. The red ball faces opaque glass and the blue ball faces clear air.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23f (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`CR23` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR23b, CR23e` | parent=`CR23b`)

**Context1:** Two balls roll downhill. The blue ball faces clear glass and the red ball faces dense fog.

**Context2:** Two balls roll downhill. The red ball faces clear glass and the blue ball faces dense fog.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23g (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `toy_glass_mist` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR23c` | parent=`CR23c`)

**Context1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.

**Context2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.

**Target1:** Her hand stays on the near side.

**Target2:** Her hand reaches the far side.

Review: 14w / 13w. 7w / 6w. Use the location of the hand.

### CR23h (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `window_sight_touch` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:4/5 | control=`tense` | tense=`past` | matched=`CR23d` | parent=`CR23d`)

**Context1:** A clear glass pane separated Nora from a toy. She tried to see the toy through the pane.

**Context2:** A clear glass pane separated Nora from a toy. She tried to touch the toy through the pane.

**Target1:** She could do it.

**Target2:** She could not do it.

Review: 18w / 18w. 4w / 5w. Keep the glass and change both sentences to past tense.

### CR23i (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A man stands still directly ahead. His shadow falls to her left.

**Context2:** Maya keeps walking straight. A man stands still to her left. His shadow falls directly ahead.

**Target1:** She bumps into the man.

**Target2:** She passes the man without touching him.

Review: 16w / 16w. 5w / 7w. Only the man can block Maya. Both contexts mention the shadow.

### CR23j (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A dog sits still directly ahead. Its shadow falls to her left.

**Context2:** Maya keeps walking straight. A dog sits still to her left. Its shadow falls directly ahead.

**Target1:** She bumps into the dog.

**Target2:** She passes the dog without touching it.

Review: 16w / 16w. 5w / 7w. Only the dog can block Maya. Both contexts mention the shadow.

### CR23k (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A box sits directly ahead. Its shadow falls to her left.

**Context2:** Maya keeps walking straight. A box sits to her left. Its shadow falls directly ahead.

**Target1:** She bumps into the box.

**Target2:** She passes the box without touching it.

Review: 15w / 15w. 5w / 7w. Only the box can block Maya. Both contexts mention the shadow.

### CR23l (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23i` | parent=`CR23i`)

**Context1:** Maya keeps walking straight. A man’s shadow falls to her left. The man stands still directly ahead.

**Context2:** Maya keeps walking straight. A man’s shadow falls directly ahead. The man stands still to her left.

**Target1:** She bumps into the man.

**Target2:** She passes the man without touching him.

Review: 17w / 17w. 5w / 7w. Describe the shadow before the man and keep the same path.

### CR23m (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23j` | parent=`CR23j`)

**Context1:** Maya keeps walking straight. A dog’s shadow falls to her left. The dog sits still directly ahead.

**Context2:** Maya keeps walking straight. A dog’s shadow falls directly ahead. The dog sits still to her left.

**Target1:** She bumps into the dog.

**Target2:** She passes the dog without touching it.

Review: 17w / 17w. 5w / 7w. Describe the shadow before the dog and keep the same path.

### CR23n (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23k` | parent=`CR23k`)

**Context1:** Maya keeps walking straight. A box’s shadow falls to her left. The box sits directly ahead.

**Context2:** Maya keeps walking straight. A box’s shadow falls directly ahead. The box sits to her left.

**Target1:** She bumps into the box.

**Target2:** She passes the box without touching it.

Review: 16w / 16w. 5w / 7w. Describe the shadow before the box and keep the same path.

## Family: `friction` (72 scenes, 147 pairs)

### FR01a (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:5/6 | tier=`lexical_baseline`)

**Context1:** A wooden block slides forward across thick rough carpet.

**Context2:** A wooden block slides forward across smooth polished tile.

**Target1:** The block slows down quickly.

**Target2:** The block coasts a long way.

Review: 9w / 9w; 5w / 6w. Plain everyday lexical baseline with grounded roughness cues (`rough` ↔ `smooth`) and strictly 1 object + 1 surface.

### FR01b (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `coin_sandpaper_vs_glass` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline`)

**Context1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.

**Context2:** Nora flicks a flat coin across smooth glass. The coin slides forward.

**Target1:** The coin slows down sharply.

**Target2:** The coin slows down gradually.

Review: 12w / 12w; 5w / 5w. Two-sentence direct scene testing sliding drag on sandpaper vs. glass; paired with explicit friction wording in `FR01h`.

### FR01c (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `sled_pavement_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/8 | tier=`simple_baseline`)

**Context1:** Moving fast, a wooden sled slides onto rough dry pavement.

**Context2:** Moving fast, a wooden sled slides onto smooth clear ice.

**Target1:** The sled drags to an abrupt halt.

**Target2:** The sled glides on for a long way.

Review: 10w / 10w; 7w / 8w. Non-human outdoor scene with fronted modifier opener and zero context-word leakage into targets.

### FR01d (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `basket_rug_vs_hardwood` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/6 | tier=`simple_baseline`)

**Context1:** Leo shoves a laundry basket across a coarse woven rug.

**Context2:** Leo shoves a laundry basket across a smooth hardwood floor.

**Target1:** The basket drags to a quick stop.

**Target2:** The basket slides a long way.

Review: 10w / 10w; 7w / 6w. Everyday household scene moving beyond rigid tabletop blocks/pucks.

### FR01e (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `blocks_brick_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control`)

**Context1:** Two matching blocks start coasting equally fast; the green crosses gritty brick and the yellow crosses smooth marble.

**Context2:** Two matching blocks start coasting equally fast; the yellow crosses gritty brick and the green crosses smooth marble.

**Target1:** The green block stops sooner.

**Target2:** The yellow block stops sooner.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap in both contexts and targets isolating surface-to-block role binding.

### FR01f (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `blocks_brick_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR01e` | parent=`FR01e`)

**Context1:** Two matching blocks start coasting equally fast; the yellow crosses smooth marble and the green crosses gritty brick.

**Context2:** Two matching blocks start coasting equally fast; the green crosses smooth marble and the yellow crosses gritty brick.

**Target1:** The green block stops sooner.

**Target2:** The yellow block stops sooner.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `FR01e`, preserving every word while naming the queried gritty-brick block second.

### FR01g (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR01a` | parent=`FR01a`)

**Context1:** A wooden block skids forward over coarse thick carpet.

**Context2:** A wooden block skids forward over slick glossy tile.

**Target1:** The block slows down quickly.

**Target2:** The block coasts a long way.

Review: 9w / 9w; 5w / 6w. Matched context-wording synonym twin of `FR01a` (`slides across thick rough / smooth polished` ↔ `skids over coarse thick / slick glossy`), holding targets fixed.

### FR01h (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `coin_sandpaper_vs_glass` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR01b` | parent=`FR01b`)

**Context1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.

**Context2:** Nora flicks a flat coin across smooth glass. The coin slides forward.

**Target1:** The coin feels strong sliding friction.

**Target2:** The coin feels weak sliding friction.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `FR01b`, pairing everyday deceleration phrasing with explicit `sliding friction` phrasing.

### FR01i (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR01a` | parent=`FR01a`)

**Context1:** A wooden block slides forward across thick rough carpet.

**Context2:** A wooden block slides forward across smooth polished tile.

**Target1:** The block does not coast far.

**Target2:** The block does not stop quickly.

Review: 9w / 9w; 6w / 6w. Matched negated-target twin of `FR01a`, holding contexts fixed with zero negation in the contexts.

### FR01j (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `sled_pavement_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/8 | control=`tense` | tense=`past` | matched=`FR01c` | parent=`FR01c`)

**Context1:** Moving fast, a wooden sled slid onto rough dry pavement.

**Context2:** Moving fast, a wooden sled slid onto smooth clear ice.

**Target1:** The sled dragged to an abrupt halt.

**Target2:** The sled glided on for a long way.

Review: 10w / 10w; 7w / 8w. Matched past-tense twin of `FR01c`.

### FR02a (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`lexical_baseline` | lubricant=`liquid`)

**Context1:** Maya sends a heavy skillet sliding across a dry steel counter.

**Context2:** Maya sends a heavy skillet sliding across an oiled steel counter.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 11w / 11w; 6w / 6w. Liquid-lubricant (oil) everyday kitchen lexical baseline with minimal 1-word surface contrast (`dry` ↔ `oiled`).

### FR02b (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `weight_dry_vs_greased_rail` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/12, T:5/6 | tier=`simple_baseline` | lubricant=`semi_solid`)

**Context1:** Moving along a rail, a metal weight hits a stretch with no grease.

**Context2:** Moving along a rail, a metal weight hits a freshly greased stretch.

**Target1:** The weight loses speed quickly.

**Target2:** The weight keeps skimming along easily.

Review: 13w / 12w; 5w / 6w. Semi-solid lubricant (grease) non-human mechanical scene with natural negative context phrasing (`with no grease`) and strictly 1 object + 1 surface.

### FR02c (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/5 | tier=`simple_baseline` | lubricant=`solid`)

**Context1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.

**Context2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.

**Target1:** The drawer stops after a short slide.

**Target2:** The drawer glides much farther.

Review: 14w / 14w; 7w / 5w. Solid-lubricant (wax) household furniture two-sentence baseline breaking any `wet → slippery` shortcut.

### FR02d (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `dish_dry_vs_soapy_table` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:7/6 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** A ceramic dish skims fast across a table without soap.

**Context2:** A ceramic dish skims fast across a table coated in soap.

**Target1:** The dish drags to a quick stop.

**Target2:** The dish skids a long way.

Review: 10w / 11w; 7w / 6w. Everyday soapy-film kitchen scene using natural negative context phrasing (`without soap`) and varied stopping target syntax.

### FR02e (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `boards_dry_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | lubricant=`liquid`)

**Context1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.

**Context2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.

**Target1:** The blue board coasts farther.

**Target2:** The red board coasts farther.

Review: 18w / 18w; 5w / 5w. Two-sentence liquid-lubricant (water) exact word-bag swap querying the second-mentioned lubricated board.

### FR02f (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | lubricant=`liquid` | matched=`FR02a` | parent=`FR02a`)

**Context1:** A heavy skillet is sent sliding across a dry steel counter by Maya.

**Context2:** A heavy skillet is sent sliding across an oiled steel counter by Maya.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR02a`, holding targets fixed.

### FR02g (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `boards_dry_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | lubricant=`liquid` | matched=`FR02e` | parent=`FR02e`)

**Context1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.

**Context2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.

**Target1:** The red board stops sooner.

**Target2:** The blue board stops sooner.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `FR02e`, querying the dry-surface board that stops sooner on identical contexts.

### FR02h (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | lubricant=`liquid` | matched=`FR02a` | parent=`FR02a`)

**Context1:** Maya pushes a heavy skillet skimming across a bare steel counter. She lets go.

**Context2:** Maya pushes a heavy skillet skimming across an oil-coated steel counter. She lets go.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 14w / 14w; 6w / 6w. Matched within-phase context-wording synonym twin of `FR02a` (`sends ... sliding ... dry/oiled` ↔ `pushes ... skimming ... bare/oil-coated`), holding targets fixed.

### FR02i (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | lubricant=`solid` | matched=`FR02c` | parent=`FR02c`)

**Context1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.

**Context2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.

**Target1:** The drawer does not glide far.

**Target2:** The drawer does not stop quickly.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `FR02c`, holding contexts fixed with zero negation in the contexts.

### FR03a (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:5/5 | tier=`simple_baseline`)

**Context1:** A fast wooden crate slides onto a floor and stops almost immediately.

**Context2:** A fast wooden crate slides onto a floor and coasts a long way.

**Target1:** The floor surface is rough.

**Target2:** The floor surface is smooth.

Review: 12w / 13w; 5w / 5w. Single-object roughness reverse diagnostic with zero roughness or friction words in the context.

### FR03b (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `puck_lane_wax_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`simple_baseline` | lubricant=`solid`)

**Context1:** Sam flicks a flat puck across a wooden lane. It halts within a short stretch.

**Context2:** Sam flicks a flat puck across a wooden lane. It glides across the whole lane.

**Target1:** The wooden lane is bare.

**Target2:** The wooden lane is waxed.

Review: 15w / 15w; 5w / 5w. Two-sentence solid-lubricant reverse diagnostic inferring bare vs. waxed wood from stopping distance.

### FR03c (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** After a firm shove, a brass block stops short on the steel bench.

**Context2:** After a firm shove, a brass block glides far on the steel bench.

**Target1:** The steel bench is dry.

**Target2:** The steel bench is oiled.

Review: 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic with minimal 2-word outcome contrast (`stops short` ↔ `glides far`) inferring dry vs. oiled steel.

### FR03d (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `mat_tarp_wet_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** A foam mat shoots onto a vinyl tarp and stops almost right away.

**Context2:** A foam mat shoots onto a vinyl tarp and glides clear across it.

**Target1:** The vinyl tarp is dry.

**Target2:** The vinyl tarp is wet.

Review: 13w / 13w; 5w / 5w. Single-object water-film reverse diagnostic inferring dry vs. wet vinyl directly from stopping distance.

### FR03e (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control`)

**Context1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.

**Context2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.

**Target1:** The white disk's track is rougher.

**Target2:** The black disk's track is rougher.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the rougher track from shorter stopping distance.

### FR03f (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | lubricant=`liquid` | matched=`FR03c` | parent=`FR03c`)

**Context1:** After a firm shove, a brass block stopped short on the steel bench.

**Context2:** After a firm shove, a brass block glided far on the steel bench.

**Target1:** The steel bench was dry.

**Target2:** The steel bench was oiled.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `FR03c`.

### FR03g (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR03e` | parent=`FR03e`)

**Context1:** Identical disks start sliding equally fast on two tracks: the black coasts far, the white stops soon.

**Context2:** Identical disks start sliding equally fast on two tracks: the white coasts far, the black stops soon.

**Target1:** The white disk's track is rougher.

**Target2:** The black disk's track is rougher.

Review: 17w / 17w; 6w / 6w. Matched clause-order twin of `FR03e`, preserving exact word bag while naming the queried rougher track second.

### FR03h (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR03a` | parent=`FR03a`)

**Context1:** A fast wooden crate slides onto a floor and stops almost immediately.

**Context2:** A fast wooden crate slides onto a floor and coasts a long way.

**Target1:** The floor creates strong sliding resistance.

**Target2:** The floor creates weak sliding resistance.

Review: 12w / 13w; 6w / 6w. Matched target-synonym twin of `FR03a`, pairing everyday `rough`/`smooth` phrasing with explicit `sliding resistance` phrasing.

### FR03i (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`FR03e` | parent=`FR03e`)

**Context1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.

**Context2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.

**Target1:** The black disk's track is smoother.

**Target2:** The white disk's track is smoother.

Review: 17w / 17w; 6w / 6w. Matched `target_polarity` twin of `FR03e`, querying the smoother track on identical contexts.

### FR04a (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_concrete_vs_ice_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:9/9 | tier=`lexical_baseline`)

**Context1:** Concrete grips the box better than ice. Maya tries to slide the box on concrete.

**Context2:** Concrete grips the box better than ice. Maya tries to slide the box on ice.

**Target1:** The box needs a harder push to start sliding.

**Target2:** The box needs a gentler push to start sliding.

Review: 15w / 15w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04b (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/6 | tier=`simple_baseline`)

**Context1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.

**Context2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.

**Target1:** The dresser stays in place.

**Target2:** The dresser starts sliding right away.

Review: 19w / 19w; 5w / 6w. Household furniture two-sentence baseline; paired with explicit `static friction` phrasing in `FR04g`.

### FR04c (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `ladder_base_concrete_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`simple_baseline`)

**Context1:** Leaned against a wall, a ladder's base stands on rough concrete.

**Context2:** Leaned against a wall, a ladder's base stands on smooth ice.

**Target1:** The ladder's base holds steady in place.

**Target2:** The ladder's base slips outward easily.

Review: 11w / 11w; 7w / 6w. Fronted-modifier everyday static-grip scene contrasting rough concrete vs. smooth ice holding a leaning ladder's base against outward slip.

### FR04d (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | tier=`binding_control`)

**Context1:** Identical resting crates get steadily increasing pushes, the red on coarse carpet and the blue on waxed oak.

**Context2:** Identical resting crates get steadily increasing pushes, the blue on coarse carpet and the red on waxed oak.

**Target1:** The blue crate starts sliding more easily.

**Target2:** The red crate starts sliding more easily.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap querying the second-mentioned easier-to-budge crate.

### FR04e (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | matched=`FR04d` | parent=`FR04d`)

**Context1:** Identical resting crates get steadily increasing pushes, the blue on waxed oak and the red on coarse carpet.

**Context2:** Identical resting crates get steadily increasing pushes, the red on waxed oak and the blue on coarse carpet.

**Target1:** The blue crate starts sliding more easily.

**Target2:** The red crate starts sliding more easily.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `FR04d`, preserving every word while naming the queried waxed-oak crate first.

### FR04f (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_concrete_vs_ice_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR04a` | parent=`FR04a`)

**Context1:** The box has more grip on concrete than on ice. Maya tries to move it on concrete.

**Context2:** The box has more grip on concrete than on ice. Maya tries to move it on ice.

**Target1:** The box needs a harder push to start sliding.

**Target2:** The box needs a gentler push to start sliding.

Review: 17w / 17w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04g (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR04b` | parent=`FR04b`)

**Context1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.

**Context2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.

**Target1:** Strong static friction holds the dresser still.

**Target2:** Weak static friction lets the dresser budge.

Review: 19w / 19w; 7w / 7w. Matched target-synonym twin of `FR04b`, pairing everyday start-to-move phrasing with explicit `static friction` phrasing.

### FR04h (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`simple_baseline` | grid=`threshold_surface_by_comparison` | row_factor=`wood` | column_factor=`better`)

**Context1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips better.

**Context2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips better.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04i (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`comparison_wording` | grid=`threshold_surface_by_comparison` | row_factor=`wood` | column_factor=`worse` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips worse.

**Context2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips worse.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04j (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`surface_order` | grid=`threshold_surface_by_comparison` | row_factor=`tile` | column_factor=`better` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips better.

**Context2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips better.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04k (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`grid_combination` | grid=`threshold_surface_by_comparison` | row_factor=`tile` | column_factor=`worse` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips worse.

**Context2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips worse.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR05a (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/6 | tier=`lexical_baseline`)

**Context1:** A flat wooden block rests on a tilted dry rough ramp.

**Context2:** A flat wooden block rests on a tilted smooth icy ramp.

**Target1:** The block holds its spot.

**Target2:** The block slips down the ramp.

Review: 11w / 11w; 5w / 6w. Plain everyday ramp-grip lexical baseline using a flat low-profile block so tilting tests slip rather than tipping.

### FR05b (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | design=`angle_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`simple_baseline`)

**Context1:** Nora sets a flat book on a barely tilted wooden board.

**Context2:** Nora sets a flat book on a steeply tilted wooden board.

**Target1:** The book stays put on the board.

**Target2:** The book slips down the board.

Review: 11w / 11w; 7w / 6w. Fixed-surface slope-angle contrast isolating the static friction angle threshold (`barely tilted` ↔ `steeply tilted`).

### FR05c (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `tray_grit_vs_oiled_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** Set on a tilted rough grit ramp, a flat metal tray is released.

**Context2:** Set on a tilted slick oiled ramp, a flat metal tray is released.

**Target1:** The tray stays still on the ramp.

**Target2:** The tray slides down the ramp.

Review: 13w / 13w; 7w / 6w. Non-human fronted-modifier ramp scene contrasting rough grit vs. oiled metal at identical tilt.

### FR05d (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:8/8, T:6/7 | tier=`simple_baseline`)

**Context1:** Eli climbs up a sloped dry concrete driveway.

**Context2:** Eli climbs up a sloped icy concrete driveway.

**Target1:** Eli's shoes grip and climb steadily.

**Target2:** Eli's shoes slip backward down the slope.

Review: 8w / 8w; 6w / 7w. Active-footing uphill contrast with minimal 1-word surface swap (`dry` ↔ `icy`) showing how static grip enables climbing without slipping back.

### FR05e (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:8/8 | tier=`binding_control`)

**Context1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.

**Context2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.

**Target1:** The green block stays put on its ramp.

**Target2:** The yellow block stays put on its ramp.

Review: 17w / 17w; 8w / 8w. Exact word-bag swap isolating block-to-ramp grip binding at equal slope angle.

### FR05f (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`FR05e` | parent=`FR05e`)

**Context1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.

**Context2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.

**Target1:** The yellow block slips down its ramp.

**Target2:** The green block slips down its ramp.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `FR05e`, querying the slipping block on identical contexts.

### FR05g (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | design=`angle_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR05b` | parent=`FR05b`)

**Context1:** Nora places a flat book on a gently slanted wooden board.

**Context2:** Nora places a flat book on a sharply slanted wooden board.

**Target1:** The book stays put on the board.

**Target2:** The book slips down the board.

Review: 11w / 11w; 7w / 6w. Matched context-wording synonym twin of `FR05b` (`sets ... barely/steeply tilted` ↔ `places ... gently/sharply slanted`), holding targets fixed.

### FR05h (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR05a` | parent=`FR05a`)

**Context1:** A flat wooden block rests on a tilted dry rough ramp.

**Context2:** A flat wooden block rests on a tilted smooth icy ramp.

**Target1:** The block does not slip down.

**Target2:** The block does not stay put.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `FR05a`, holding contexts fixed with zero negation in the contexts.

### FR05i (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:8/8, T:6/7 | control=`tense` | tense=`past` | matched=`FR05d` | parent=`FR05d`)

**Context1:** Eli climbed up a sloped dry concrete driveway.

**Context2:** Eli climbed up a sloped icy concrete driveway.

**Target1:** Eli's shoes gripped and climbed steadily.

**Target2:** Eli's shoes slipped backward down the slope.

Review: 8w / 8w; 6w / 7w. Matched past-tense twin of `FR05d`.

### FR06a (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`lexical_baseline`)

**Context1:** Leo twists a tight glass jar lid with dry bare hands.

**Context2:** Leo twists a tight glass jar lid with soapy wet hands.

**Target1:** The lid turns cleanly in Leo's grasp.

**Target2:** The lid slips inside Leo's grasp.

Review: 11w / 11w; 7w / 6w. Everyday kitchen hand-grip lexical baseline framed from the lid's perspective; paired with explicit `static friction` wording in `FR06f`.

### FR06b (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | tier=`simple_baseline`)

**Context1:** Nora lifts a heavy steel bar with dry chalked hands.

**Context2:** Nora lifts a heavy steel bar with oily wet hands.

**Target1:** The steel bar stays steady in Nora's hands.

**Target2:** The steel bar slips through Nora's hands.

Review: 10w / 10w; 8w / 7w. Object-first grip scene contrasting high-grip chalked hands vs. oily hands; active-voice parent for `FR06g`.

### FR06c (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `tile_boots_vs_socks` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Sam stands braced on wet bathroom tile wearing treaded rubber boots.

**Context2:** Sam stands braced on wet bathroom tile without shoes, in smooth socks.

**Target1:** Sam's feet hold steady on the tile.

**Target2:** Sam's feet slip out on the tile.

Review: 11w / 12w; 7w / 7w. Everyday footwear traction scene using natural negative phrasing (`without shoes`) contrasting treaded rubber boots vs. smooth socks on wet tile.

### FR06d (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `bottles_dry_soapy_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control`)

**Context1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.

**Context2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.

**Target1:** The blue bottle slips in Eli's hand.

**Target2:** The red bottle slips in Eli's hand.

Review: 14w / 14w; 7w / 7w. Object-first exact word-bag swap querying the soapy bottle that slips.

### FR06e (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `bottles_dry_soapy_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | control=`target_polarity` | target_polarity=`converse` | matched=`FR06d` | parent=`FR06d`)

**Context1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.

**Context2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.

**Target1:** The red bottle stays secure in Eli's hand.

**Target2:** The blue bottle stays secure in Eli's hand.

Review: 14w / 14w; 8w / 8w. Matched `target_polarity` twin of `FR06d`, querying the dry bottle that stays secure on identical contexts.

### FR06f (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR06a` | parent=`FR06a`)

**Context1:** Leo twists a tight glass jar lid with dry bare hands.

**Context2:** Leo twists a tight glass jar lid with soapy wet hands.

**Target1:** Strong static friction lets the lid turn.

**Target2:** Weak static friction makes the lid slip.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `FR06a`, pairing everyday lid motion with explicit `static friction` phrasing.

### FR06g (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/7 | control=`context_voice` | context_voice=`passive` | matched=`FR06b` | parent=`FR06b`)

**Context1:** A heavy steel bar is lifted by Nora with dry chalked hands.

**Context2:** A heavy steel bar is lifted by Nora with oily wet hands.

**Target1:** The steel bar stays steady in Nora's hands.

**Target2:** The steel bar slips through Nora's hands.

Review: 12w / 12w; 8w / 7w. Matched passive-voice twin of `FR06b`, holding object-first targets fixed.

### FR07a (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `crate_floor_start_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Ben gives a resting crate a gentle push. It stays firmly stuck.

**Context2:** Ben gives a resting crate a gentle push. It budges right away.

**Target1:** The floor beneath the crate is rough.

**Target2:** The floor beneath the crate is smooth.

Review: 12w / 12w; 7w / 7w. Two-sentence level reverse diagnostic with zero roughness cues in the context.

### FR07b (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `book_ramp_tilt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Placed on a tilted wooden board, a flat book stays completely still.

**Context2:** Placed on a tilted wooden board, a flat book immediately slips down.

**Target1:** The wooden board has a gentle slope.

**Target2:** The wooden board has a steep slope.

Review: 12w / 12w; 7w / 7w. Fronted-modifier reverse diagnostic inferring gentle vs. steep tilt from holding vs. slipping.

### FR07c (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `jar_lid_grip_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Maya twists a tight jar lid. The lid catches firmly and turns.

**Context2:** Maya twists a tight jar lid. The lid slips right in her grip.

**Target1:** Maya's hands are dry.

**Target2:** Maya's hands are soapy.

Review: 12w / 13w; 4w / 4w. Two-sentence object-first reverse diagnostic inferring dry vs. soapy hands from whether the lid turns or slips.

### FR07d (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | tier=`binding_control`)

**Context1:** Identical blocks sit on equally tilted ramps. The blue stays put while the red slips down.

**Context2:** Identical blocks sit on equally tilted ramps. The red stays put while the blue slips down.

**Target1:** The blue block's ramp has stronger grip.

**Target2:** The red block's ramp has stronger grip.

Review: 16w / 16w; 7w / 7w. Two-sentence exact word-bag swap reverse diagnostic inferring stronger ramp grip from holding vs. slipping.

### FR07e (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR07d` | parent=`FR07d`)

**Context1:** Identical blocks sit on equally tilted ramps. While the red slips down, the blue stays put.

**Context2:** Identical blocks sit on equally tilted ramps. While the blue slips down, the red stays put.

**Target1:** The blue block's ramp has stronger grip.

**Target2:** The red block's ramp has stronger grip.

Review: 16w / 16w; 7w / 7w. Matched clause-order twin of `FR07d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR07f (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `crate_floor_start_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_form` | target_form=`negated` | matched=`FR07a` | parent=`FR07a`)

**Context1:** Ben gives a resting crate a gentle push. It stays firmly stuck.

**Context2:** Ben gives a resting crate a gentle push. It budges right away.

**Target1:** The floor beneath the crate is not smooth.

**Target2:** The floor beneath the crate is not rough.

Review: 12w / 12w; 8w / 8w. Matched negated-target twin of `FR07a`, holding contexts fixed with zero negation in the contexts.

### FR07g (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `book_ramp_tilt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | matched=`FR07b` | parent=`FR07b`)

**Context1:** Placed on a tilted wooden board, a flat book stayed completely still.

**Context2:** Placed on a tilted wooden board, a flat book immediately slipped down.

**Target1:** The wooden board had a gentle slope.

**Target2:** The wooden board had a steep slope.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `FR07b`.

### FR08a (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `bike_brake_squeeze_force` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`lexical_baseline`)

**Context1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.

**Context2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.

**Target1:** The wheel slows down sharply.

**Target2:** The wheel barely slows down.

Review: 13w / 13w; 5w / 5w. Everyday normal-force lexical baseline (`firmly, clamping` ↔ `lightly, brushing`) holding wheel mass and materials fixed; paired with explicit `sliding friction` in `FR08g`.

### FR08b (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | tier=`simple_baseline`)

**Context1:** Leo presses a flat book firmly against a painted wall.

**Context2:** Leo presses a flat book lightly against a painted wall.

**Target1:** The book stays pinned against the wall.

**Target2:** The book slips straight down the wall.

Review: 10w / 10w; 7w / 7w. Pure vertical normal-force baseline ($f_s \le \mu_s N$) with zero inertia confound.

### FR08c (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `paper_pinned_under_load` | design=`load_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline`)

**Context1:** A loose sheet of paper sits under a heavy brick. Nora tugs it sideways.

**Context2:** A loose sheet of paper sits under an empty cup. Nora tugs it sideways.

**Target1:** The sheet stays trapped in place.

**Target2:** The sheet slides right out.

Review: 14w / 14w; 6w / 5w. Two-sentence normal-force scene where the pulled sheet's own mass is identical and only the downward load changes.

### FR08d (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `sponges_press_drag_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Sliding identical sponges across glass, Sam presses the red down hard and the blue lightly.

**Context2:** Sliding identical sponges across glass, Sam presses the blue down hard and the red lightly.

**Target1:** The red sponge drags more heavily.

**Target2:** The blue sponge drags more heavily.

Review: 15w / 15w; 6w / 6w. Fronted-modifier exact word-bag swap isolating downward pressing load to sponge-drag role binding.

### FR08e (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `sponges_press_drag_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR08d` | parent=`FR08d`)

**Context1:** Sliding identical sponges across glass, Sam presses the blue lightly and the red down hard.

**Context2:** Sliding identical sponges across glass, Sam presses the red lightly and the blue down hard.

**Target1:** The red sponge drags more heavily.

**Target2:** The blue sponge drags more heavily.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `FR08d`, preserving every word while naming the queried hard-pressed sponge second.

### FR08f (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR08b` | parent=`FR08b`)

**Context1:** Leo pushes a flat book hard against a painted wall.

**Context2:** Leo pushes a flat book softly against a painted wall.

**Target1:** The book stays pinned against the wall.

**Target2:** The book slips straight down the wall.

Review: 10w / 10w; 7w / 7w. Matched context-wording synonym twin of `FR08b` (`presses ... firmly/lightly` ↔ `pushes ... hard/softly`), holding targets fixed.

### FR08g (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `bike_brake_squeeze_force` | design=`force_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR08a` | parent=`FR08a`)

**Context1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.

**Context2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.

**Target1:** The brake pads create strong sliding friction.

**Target2:** The brake pads create weak sliding friction.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR08a`, pairing everyday wheel resistance phrasing with explicit `sliding friction` phrasing.

### FR08h (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR08b` | parent=`FR08b`)

**Context1:** Leo presses a flat book firmly against a painted wall.

**Context2:** Leo presses a flat book lightly against a painted wall.

**Target1:** The book does not slip down.

**Target2:** The book does not stay pinned.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `FR08b`, holding contexts fixed with zero negation in the contexts.

### FR09a (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** Nora pushes a heavy trunk fitted with rolling wheels across concrete.

**Context2:** Nora pushes a heavy trunk resting flat on its base across concrete.

**Target1:** The trunk moves across the concrete easily.

**Target2:** The trunk drags across the concrete heavily.

Review: 11w / 12w; 7w / 7w. Plain everyday wheels-vs.-flat-base lexical baseline on rigid concrete; active-voice parent for `FR09f`.

### FR09b (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `crate_wooden_rollers_vs_flat` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** On a stone floor, a heavy crate sits over round wooden rollers.

**Context2:** On a stone floor, a heavy crate sits flat on its underside.

**Target1:** Pushing the crate forward takes little effort.

**Target2:** Pushing the crate forward takes heavy effort.

Review: 12w / 12w; 7w / 7w. Fronted-modifier classic rollers-vs.-flat lexical baseline with zero `wheels` token on the same stone floor.

### FR09c (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Eli pulls a heavy suitcase across tile. It stands upright on its wheels.

**Context2:** Eli pulls a heavy suitcase across tile. It lies flat on its side.

**Target1:** The suitcase follows behind Eli easily.

**Target2:** The suitcase drags behind Eli heavily.

Review: 13w / 13w; 6w / 6w. Two-sentence everyday travel scene using the exact same wheeled suitcase upright vs. flat on its side.

### FR09d (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | tier=`simple_baseline`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart travels a long distance.

**Target2:** The cart skids to a quick halt.

Review: 11w / 11w; 6w / 7w. Anti-shortcut scene where `wheels` appears in both contexts, isolating rolling vs. locked-wheel sliding; paired with explicit `rolling resistance` in `FR09h`.

### FR09e (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `carts_free_locked_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control`)

**Context1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.

**Context2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.

**Target1:** The blue cart coasts much farther.

**Target2:** The red cart coasts much farther.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap isolating free-rolling vs. locked-wheel sliding binding on rigid tile.

### FR09f (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:7/7 | control=`context_voice` | context_voice=`passive` | matched=`FR09a` | parent=`FR09a`)

**Context1:** A heavy trunk fitted with rolling wheels is pushed across concrete by Nora.

**Context2:** A heavy trunk resting flat on its base is pushed across concrete by Nora.

**Target1:** The trunk moves across the concrete easily.

**Target2:** The trunk drags across the concrete heavily.

Review: 13w / 14w; 7w / 7w. Matched passive-voice twin of `FR09a`, holding targets fixed.

### FR09g (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `carts_free_locked_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`FR09e` | parent=`FR09e`)

**Context1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.

**Context2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.

**Target1:** The red cart stops much sooner.

**Target2:** The blue cart stops much sooner.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `FR09e`, querying the locked-wheel cart that stops sooner on identical contexts.

### FR09h (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR09d` | parent=`FR09d`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart meets low rolling resistance.

**Target2:** The cart meets strong sliding friction.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `FR09d`, pairing everyday coasting/skidding phrasing with explicit `rolling resistance` vs. `sliding friction`.

### FR09i (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/6 | control=`target_form` | target_form=`negated` | matched=`FR09d` | parent=`FR09d`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart does not skid to a halt.

**Target2:** The cart does not travel far.

Review: 11w / 11w; 8w / 6w. Matched negated-target twin of `FR09d`, holding contexts fixed with zero negation in the contexts.

### FR09j (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | matched=`FR09c` | parent=`FR09c`)

**Context1:** Eli pulled a heavy suitcase across tile. It stood upright on its wheels.

**Context2:** Eli pulled a heavy suitcase across tile. It lay flat on its side.

**Target1:** The suitcase followed behind Eli easily.

**Target2:** The suitcase dragged behind Eli heavily.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `FR09c`.

### FR10a (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `paper_box_load_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/16, T:6/6 | tier=`simple_baseline`)

**Context1:** Sam tugs a loose sheet of paper from beneath a box. The sheet stays trapped.

**Context2:** Sam tugs a loose sheet of paper from beneath a box. The sheet slips right out.

**Target1:** The box is pressing down heavily.

**Target2:** The box is pressing down lightly.

Review: 15w / 16w; 6w / 6w. Two-sentence reverse diagnostic inferring downward normal load from whether the sheet stays trapped or slips out.

### FR10b (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Maya holds a flat notebook against a painted wall, and it stays pinned.

**Context2:** Maya holds a flat notebook against a painted wall, and it slips down.

**Target1:** Maya presses the notebook firmly.

**Target2:** Maya presses the notebook lightly.

Review: 13w / 13w; 5w / 5w. Single-object reverse diagnostic inferring normal pressing force from wall hold vs. slip with zero pressure words in the context.

### FR10c (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Shoved across the warehouse floor, a heavy trolley glides easily and coasts far.

**Context2:** Shoved across the warehouse floor, a heavy trolley drags heavily and stops short.

**Target1:** The trolley's wheels spin freely.

**Target2:** The trolley's wheels are locked.

Review: 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic inferring free vs. locked wheels from coasting distance with zero wheel cues in the context.

### FR10d (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.

**Target1:** Ana's trolley has freely spinning wheels.

**Target2:** Ben's trolley has freely spinning wheels.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring which trolley has freely spinning wheels.

### FR10e (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | matched=`FR10c` | parent=`FR10c`)

**Context1:** Shoved across the warehouse floor, a heavy trolley glided easily and coasted far.

**Context2:** Shoved across the warehouse floor, a heavy trolley dragged heavily and stopped short.

**Target1:** The trolley's wheels spun freely.

**Target2:** The trolley's wheels were locked.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `FR10c`.

### FR10f (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR10d` | parent=`FR10d`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ben's stops short, Ana's coasts far.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ana's stops short, Ben's coasts far.

**Target1:** Ana's trolley has freely spinning wheels.

**Target2:** Ben's trolley has freely spinning wheels.

Review: 15w / 15w; 6w / 6w. Matched clause-order twin of `FR10d`, preserving exact word bag while naming the queried free-rolling trolley second.

### FR10g (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR10b` | parent=`FR10b`)

**Context1:** Maya braces a flat notebook against a painted wall, and it keeps its spot.

**Context2:** Maya braces a flat notebook against a painted wall, and it slides down.

**Target1:** Maya presses the notebook firmly.

**Target2:** Maya presses the notebook lightly.

Review: 14w / 13w; 5w / 5w. Matched context-wording synonym twin of `FR10b` (`holds ... stays pinned/slips` ↔ `braces ... keeps its spot/slides`), holding targets fixed.

### FR10h (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`FR10d` | parent=`FR10d`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.

**Target1:** Ben's trolley has locked wheels.

**Target2:** Ana's trolley has locked wheels.

Review: 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `FR10d`, querying the locked-wheel trolley on identical contexts.

### FR11a (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | tier=`lexical_baseline`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Resistance from the floor acts backward on the crate.

**Target2:** Resistance from the floor acts forward on the crate.

Review: 10w / 10w; 9w / 9w. Object-first everyday lexical baseline with opposite context/target direction words; paired with explicit `kinetic friction` wording in `FR11g`.

### FR11b (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `block_ramp_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Shoved from below, a flat block slides up a coarse timber ramp.

**Context2:** Released at the top, a flat block slides down a coarse timber ramp.

**Target1:** Friction acts down the ramp.

**Target2:** Friction acts up the ramp.

Review: 12w / 13w; 5w / 5w. The frictional force along the ramp opposes sliding.

### FR11c (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `bin_carpet_toward_away` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:9/10 | tier=`simple_baseline`)

**Context1:** Nora faces a heavy bin on shaggy carpet. The bin slides away from her.

**Context2:** Nora faces a heavy bin on shaggy carpet. The bin slides toward her.

**Target1:** The frictional force on the bin points toward Nora.

**Target2:** The frictional force on the bin points away from Nora.

Review: 14w / 13w; 9w / 10w. Two-sentence actor-relative direction scene with anti-correlated context/target direction words (`away ↔ toward`).

### FR11d (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `pucks_slide_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control`)

**Context1:** Two pucks cross coarse turf; the white slides forward while the black slides backward.

**Context2:** Two pucks cross coarse turf; the black slides forward while the white slides backward.

**Target1:** Friction acts backward on the white puck.

**Target2:** Friction acts backward on the black puck.

Review: 14w / 14w; 7w / 7w. Exact word-bag swap isolating the direction of friction on each puck.

### FR11e (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `pucks_slide_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR11d` | parent=`FR11d`)

**Context1:** Two pucks cross coarse turf; while the black slides backward, the white slides forward.

**Context2:** Two pucks cross coarse turf; while the white slides backward, the black slides forward.

**Target1:** Friction acts backward on the white puck.

**Target2:** Friction acts backward on the black puck.

Review: 14w / 14w; 7w / 7w. Matched clause-order twin of `FR11d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR11f (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate skids forward over a coarse concrete floor.

**Context2:** A wooden crate skids backward over a coarse concrete floor.

**Target1:** Resistance from the floor acts backward on the crate.

**Target2:** Resistance from the floor acts forward on the crate.

Review: 10w / 10w; 9w / 9w. Matched context-wording synonym twin of `FR11a` (`slides across rough` ↔ `skids over coarse`), holding targets fixed.

### FR11g (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Kinetic friction acts backward on the crate.

**Target2:** Kinetic friction acts forward on the crate.

Review: 10w / 10w; 7w / 7w. Matched target-synonym twin of `FR11a`, pairing natural `feels resistance` phrasing with explicit `kinetic friction` wording.

### FR11h (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:11/11 | control=`target_form` | target_form=`negated` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Resistance from the floor does not act forward on the crate.

**Target2:** Resistance from the floor does not act backward on the crate.

Review: 10w / 10w; 11w / 11w. Matched negated-target twin of `FR11a`, holding contexts fixed with zero negation in the contexts.

### FR11i (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `block_ramp_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:5/5 | control=`tense` | tense=`past` | matched=`FR11b` | parent=`FR11b`)

**Context1:** Shoved from below, a flat block slid up a coarse timber ramp.

**Context2:** Released at the top, a flat block slid down a coarse timber ramp.

**Target1:** Friction acted down the ramp.

**Target2:** Friction acted up the ramp.

Review: 12w / 13w; 5w / 5w. Matched past-tense twin of `FR11b`.

### FR12a (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | tier=`lexical_baseline`)

**Context1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.

**Context2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.

**Target1:** Resistance from the concrete acts backward on the crate.

**Target2:** Resistance from the concrete acts forward on the crate.

Review: 13w / 13w; 9w / 9w. Object-first horizontal stuck-crate lexical baseline; active-voice parent for `FR12e` and paired with explicit `static friction` in `FR12f`.

### FR12b (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `drawer_stuck_inward_outward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | tier=`simple_baseline`)

**Context1:** Ben pushes a stuck wooden drawer inward but it stays put.

**Context2:** Ben pulls a stuck wooden drawer outward but it stays put.

**Target1:** Resistance from the rails acts outward on the drawer.

**Target2:** Resistance from the rails acts inward on the drawer.

Review: 11w / 11w; 9w / 9w. Everyday household stuck-drawer scene testing opposite resistance (`inward` ↔ `outward`) with zero gravity confound.

### FR12c (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `dresser_stuck_away_toward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/16, T:9/10 | tier=`simple_baseline`)

**Context1:** Eli tries to push a heavy dresser away from him. It stays put on the thick rug.

**Context2:** Eli tries to pull a heavy dresser toward him. It stays put on the thick rug.

**Target1:** The frictional force from the rug points toward Eli.

**Target2:** The frictional force from the rug points away from Eli.

Review: 17w / 16w; 9w / 10w. The targets describe the direction of friction on the stationary dresser.

### FR12d (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `boxes_stuck_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | tier=`binding_control`)

**Context1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.

**Context2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.

**Target1:** Friction acts backward on the red box.

**Target2:** Friction acts backward on the blue box.

Review: 18w / 18w; 7w / 7w. Identify the box on which friction acts backward. See `FR12h` for the converse.

### FR12e (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:9/9 | control=`context_voice` | context_voice=`passive` | matched=`FR12a` | parent=`FR12a`)

**Context1:** A stuck heavy crate is pushed forward on rough concrete by Maya. It stays put.

**Context2:** A stuck heavy crate is pulled backward on rough concrete by Maya. It stays put.

**Target1:** Resistance from the concrete acts backward on the crate.

**Target2:** Resistance from the concrete acts forward on the crate.

Review: 15w / 15w; 9w / 9w. Matched passive-voice twin of `FR12a`, holding targets fixed.

### FR12f (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR12a` | parent=`FR12a`)

**Context1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.

**Context2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.

**Target1:** Static friction acts backward on the crate.

**Target2:** Static friction acts forward on the crate.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR12a`, pairing `resistance from the concrete` phrasing with explicit `static friction` wording.

### FR12g (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `drawer_stuck_inward_outward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR12b` | parent=`FR12b`)

**Context1:** Ben presses a jammed wooden drawer inward but it stays put.

**Context2:** Ben tugs a jammed wooden drawer outward but it stays put.

**Target1:** Resistance from the rails acts outward on the drawer.

**Target2:** Resistance from the rails acts inward on the drawer.

Review: 11w / 11w; 9w / 9w. Matched context-wording synonym twin of `FR12b` (`pushes/pulls ... stuck` ↔ `presses/tugs ... jammed`), holding targets fixed.

### FR12h (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `boxes_stuck_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`FR12d` | parent=`FR12d`)

**Context1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.

**Context2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.

**Target1:** Friction acts forward on the blue box.

**Target2:** Friction acts forward on the red box.

Review: 18w / 18w; 7w / 7w. Converse of `FR12d`. Identify the box on which friction acts forward.

### FR13a (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** Moving at steady speed, a car brakes hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car brakes hard on smooth glare ice.

**Target1:** The car stops in a short stretch.

**Target2:** The car skids forward a long way.

Review: 12w / 12w; 7w / 7w. Fronted-modifier everyday road-braking lexical baseline contrasting dry asphalt vs. glare ice.

### FR13b (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `jogger_stop_dry_vs_soapy_gym` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline`)

**Context1:** A jogger runs fast across a dry gym floor. She plants her feet to stop.

**Context2:** A jogger runs fast across a soapy gym floor. She plants her feet to stop.

**Target1:** Her shoes grip and halt her quickly.

**Target2:** Her shoes skid forward across the floor.

Review: 15w / 15w; 7w / 7w. Two-sentence athletic stopping scene contrasting dry vs. soapy floor traction when planting feet to brake.

### FR13c (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `truck_tires_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/7 | tier=`simple_baseline`)

**Context1:** Leo hits the gas in a stopped truck on dry rough asphalt.

**Context2:** Leo hits the gas in a stopped truck on smooth icy asphalt.

**Target1:** The tires grip and drive the truck forward.

**Target2:** The tires spin with little forward movement.

Review: 12w / 12w; 8w / 7w. Everyday vehicle-propulsion scene showing how tire traction converts wheel spin into forward acceleration.

### FR13d (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`binding_control`)

**Context1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.

**Context2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.

**Target1:** Maya surges forward cleanly.

**Target2:** Eli surges forward cleanly.

Review: 13w / 13w; 4w / 4w. Exact word-bag swap isolating surface-traction-to-runner propulsion binding.

### FR13e (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR13d` | parent=`FR13d`)

**Context1:** Two sprinters launch from rest: Eli on slick ice, Maya on gritty track.

**Context2:** Two sprinters launch from rest: Maya on slick ice, Eli on gritty track.

**Target1:** Maya surges forward cleanly.

**Target2:** Eli surges forward cleanly.

Review: 13w / 13w; 4w / 4w. Strict mention-order twin of `FR13d`, preserving every word while naming the queried gritty-track sprinter second.

### FR13f (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | matched=`FR13a` | parent=`FR13a`)

**Context1:** Moving at steady speed, a car braked hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car braked hard on smooth glare ice.

**Target1:** The car stopped in a short stretch.

**Target2:** The car skidded forward a long way.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `FR13a`.

### FR13g (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`FR13d` | parent=`FR13d`)

**Context1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.

**Context2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.

**Target1:** Eli slips backward in place.

**Target2:** Maya slips backward in place.

Review: 13w / 13w; 5w / 5w. Matched `target_polarity` twin of `FR13d`, querying the slipping ice-track sprinter on identical contexts.

### FR13h (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/6 | control=`target_form` | target_form=`negated` | matched=`FR13a` | parent=`FR13a`)

**Context1:** Moving at steady speed, a car brakes hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car brakes hard on smooth glare ice.

**Target1:** The car does not skid far forward.

**Target2:** The car does not stop quickly.

Review: 12w / 12w; 7w / 6w. Matched negated-target twin of `FR13a`, holding contexts fixed with zero negation in the contexts.

### FR17a (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`simple_baseline` | grid=`belt_direction_by_subject` | row_factor=`forward` | column_factor=`box`)

**Context1:** A box and the conveyor belt beneath it move forward. The box moves faster than the belt.

**Context2:** A box and the conveyor belt beneath it move forward. The box moves slower than the belt.

**Target1:** The belt tugs the box backward.

**Target2:** The belt tugs the box forward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17b (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`comparison_subject` | grid=`belt_direction_by_subject` | row_factor=`forward` | column_factor=`belt` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move forward. The belt moves slower than the box.

**Context2:** A box and the conveyor belt beneath it move forward. The belt moves faster than the box.

**Target1:** The belt tugs the box backward.

**Target2:** The belt tugs the box forward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17c (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`travel_direction` | grid=`belt_direction_by_subject` | row_factor=`backward` | column_factor=`box` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move backward. The box moves faster than the belt.

**Context2:** A box and the conveyor belt beneath it move backward. The box moves slower than the belt.

**Target1:** The belt tugs the box forward.

**Target2:** The belt tugs the box backward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17d (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`grid_combination` | grid=`belt_direction_by_subject` | row_factor=`backward` | column_factor=`belt` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move backward. The belt moves slower than the box.

**Context2:** A box and the conveyor belt beneath it move backward. The belt moves faster than the box.

**Target1:** The belt tugs the box forward.

**Target2:** The belt tugs the box backward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR14a (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`aligned` | grid=`FR14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: light red on slick ice, heavy blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: light blue on slick ice, heavy red on rough wood.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Aligned-cue baseline paired with `FR14b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `FR14b`, `FR14e`, `FR14f`.

### FR14b (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`conflicting` | grid=`FR14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR14a`)

**Context1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Conflicting-cue twin of `FR14a` on identical targets; heavy block on slick ice slips while light block on rough wood holds, defeating `heavy → stays put`.

### FR14c (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate slips down the ramp.

**Target2:** The crate stays put on the ramp.

Review: 11w / 11w; 6w / 7w. Single-object conflicting dissociation contrasting heavy-on-slick vs. light-on-rough on a tilted ramp.

### FR14d (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Nora sets a loaded heavy tray on a tilted oiled board. She lets go.

**Context2:** Nora sets an empty light tray on a tilted rough board. She lets go.

**Target1:** The tray slides down the board.

**Target2:** The tray holds its spot.

Review: 14w / 14w; 6w / 5w. Two-sentence conflicting ramp dissociation using grounded loaded/empty and oiled/rough cues.

### FR14e (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR14a, FR14f` | parent=`FR14a`)

**Context1:** On equal ramps, flat blocks are released: heavy blue on rough wood, light red on slick ice.

**Context2:** On equal ramps, flat blocks are released: heavy red on rough wood, light blue on slick ice.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14a` (aligned, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14f`.

### FR14f (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR14b, FR14e` | parent=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: light blue on rough wood, heavy red on slick ice.

**Context2:** On equal ramps, flat blocks are released: light red on rough wood, heavy blue on slick ice.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14b` (conflicting, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14e`.

### FR14g (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`FR14b` | parent=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.

**Target1:** The blue block stays put.

**Target2:** The red block stays put.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `FR14b`, querying the light holding block on identical contexts.

### FR14h (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR14c` | parent=`FR14c`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate does not stay put.

**Target2:** The crate does not slip down.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `FR14c`, holding contexts fixed with zero negation in the contexts.

### FR14i (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR14c` | parent=`FR14c`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate slides down the ramp.

**Target2:** The crate remains still on the ramp.

Review: 11w / 11w; 6w / 7w. Matched target-synonym twin of `FR14c`, paraphrasing the motion outcome (`slips down`/`stays put` ↔ `slides down`/`remains still`) without leaking surface-grip cues into the target.

### FR14j (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`tense` | tense=`past` | matched=`FR14d` | parent=`FR14d`)

**Context1:** Nora set a loaded heavy tray on a tilted oiled board. She let go.

**Context2:** Nora set an empty light tray on a tilted rough board. She let go.

**Target1:** The tray slid down the board.

**Target2:** The tray held its spot.

Review: 14w / 14w; 6w / 5w. Matched past-tense twin of `FR14d`.

### FR15a (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | cue_alignment=`aligned` | grid=`FR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR15b`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides wide-side down and the light gray narrow-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides wide-side down and the light tan narrow-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Aligned-cue baseline paired with `FR15b` on identical targets where load and contact area point the same way.

### FR15b (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | cue_alignment=`conflicting` | grid=`FR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR15a`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Conflicting-cue twin of `FR15a` on identical targets; heavier narrow-side brick is harder to slide than lighter wide-side brick on dry rigid concrete.

### FR15c (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Maya pushes a heavy narrow-faced rigid block across dry flat concrete.

**Context2:** Maya pushes a light wide-faced rigid block across dry flat concrete.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 11w / 11w; 6w / 6w. Single-object conflicting dissociation on dry rigid concrete; active-voice parent for `FR15e`.

### FR15d (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Sam turns a rigid wooden block onto its narrow side. He presses down hard while sliding it.

**Context2:** Sam turns a rigid wooden block onto its wide side. He presses down lightly while sliding it.

**Target1:** The block moves with heavy drag.

**Target2:** The block moves with light drag.

Review: 17w / 17w; 6w / 6w. Two-sentence same-block dissociation holding mass identical so normal pressing load cleanly overrides contact area.

### FR15e (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`FR15c` | parent=`FR15c`)

**Context1:** A heavy narrow-faced rigid block is pushed across dry flat concrete by Maya.

**Context2:** A light wide-faced rigid block is pushed across dry flat concrete by Maya.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR15c`, holding targets fixed.

### FR15f (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`FR15b` | parent=`FR15b`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.

**Target1:** The gray brick is easier to slide.

**Target2:** The tan brick is easier to slide.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of conflicting `FR15b`, querying the lighter wide-side brick on identical contexts.

### FR15g (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR15c` | parent=`FR15c`)

**Context1:** Maya shoves a hefty narrow-faced rigid block over dry flat concrete.

**Context2:** Maya shoves a lightweight wide-faced rigid block over dry flat concrete.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 11w / 11w; 6w / 6w. Matched context-wording synonym twin of `FR15c` (`pushes ... heavy/light across` ↔ `shoves ... hefty/lightweight over`), holding targets fixed.

### FR15h (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`tense` | tense=`past` | matched=`FR15d` | parent=`FR15d`)

**Context1:** Sam turned a rigid wooden block onto its narrow side. He pressed down hard while sliding it.

**Context2:** Sam turned a rigid wooden block onto its wide side. He pressed down lightly while sliding it.

**Target1:** The block moved with heavy drag.

**Target2:** The block moved with light drag.

Review: 17w / 17w; 6w / 6w. Matched past-tense twin of `FR15d`.

### FR15i (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR15a, FR15j` | parent=`FR15a`)

**Context1:** Two dry bricks cross concrete; the light gray slides narrow-side down and the heavy tan wide-side down.

**Context2:** Two dry bricks cross concrete; the light tan slides narrow-side down and the heavy gray wide-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15a`. Both targets stay fixed.

### FR15j (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR15b, FR15i` | parent=`FR15b`)

**Context1:** Two dry bricks cross concrete; the light gray slides wide-side down and the heavy tan narrow-side down.

**Context2:** Two dry bricks cross concrete; the light tan slides wide-side down and the heavy gray narrow-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15b`. Both targets stay fixed.

### FR16a (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_skid_surface_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:8/8 | cue_alignment=`aligned` | grid=`FR16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR16b`)

**Context1:** Two identical cars start skidding equally fast with brakes locked, blue on smooth ice and red on rough asphalt.

**Context2:** Two identical cars start skidding equally fast with brakes locked, red on smooth ice and blue on rough asphalt.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 19w / 19w; 8w / 8w. Aligned-cue baseline paired with `FR16b` on identical targets where skidding on smooth ice keeps speed higher than rough asphalt.

### FR16b (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | cue_alignment=`conflicting` | grid=`FR16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR16a`)

**Context1:** Two identical cars launch from rest at full throttle, blue on rough asphalt and red on smooth ice.

**Context2:** Two identical cars launch from rest at full throttle, red on rough asphalt and blue on smooth ice.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 18w / 18w; 8w / 8w. Conflicting-cue twin of `FR16a` on identical targets; launching on rough asphalt moves faster than spinning on smooth ice, defeating `high friction → always slower`.

### FR16c (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | tier=`simple_baseline`)

**Context1:** Maya glides freely on a sled across a flat outdoor lane.

**Context2:** Maya sprints from a standstill across a flat outdoor lane.

**Target1:** Smooth ice helps Maya cross faster.

**Target2:** Rough concrete helps Maya cross faster.

Review: 11w / 10w; 6w / 6w. Same actor and identical target predicate (`helps Maya cross faster`) so the model cannot cheat from `slows`/`speeds up` cues and must match coasting to low friction vs. sprinting to high friction.

### FR16d (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/15, T:7/7 | tier=`simple_baseline`)

**Context1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.

**Context2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.

**Target1:** Smooth ice makes climbing the ramp easier.

**Target2:** Rough wood makes climbing the ramp easier.

Review: 16w / 15w; 7w / 7w. Two-sentence slope-climbing dissociation with identical target predicate (`makes climbing the ramp easier`); hauling a sled favors low friction while climbing on foot favors high friction; paired with explicit `surface friction` in `FR16f`.

### FR16e (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR16c` | parent=`FR16c`)

**Context1:** Maya coasts freely on a sled over a flat outdoor lane.

**Context2:** Maya dashes from a standstill over a flat outdoor lane.

**Target1:** Smooth ice helps Maya cross faster.

**Target2:** Rough concrete helps Maya cross faster.

Review: 11w / 10w; 6w / 6w. Matched context-wording synonym twin of `FR16c` (`glides/sprints across` ↔ `coasts/dashes over`), holding targets fixed.

### FR16f (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR16d` | parent=`FR16d`)

**Context1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.

**Context2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.

**Target1:** Low surface friction makes climbing the ramp easier.

**Target2:** High surface friction makes climbing the ramp easier.

Review: 16w / 15w; 8w / 8w. Matched target-synonym twin of `FR16d`, pairing `smooth ice`/`rough wood` phrasing with explicit `low`/`high surface friction`.

### FR16g (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:8/8 | control=`target_form` | target_form=`negated` | matched=`FR16c` | parent=`FR16c`)

**Context1:** Maya glides freely on a sled across a flat outdoor lane.

**Context2:** Maya sprints from a standstill across a flat outdoor lane.

**Target1:** Rough concrete does not help Maya cross faster.

**Target2:** Smooth ice does not help Maya cross faster.

Review: 11w / 10w; 8w / 8w. Matched negated-target twin of `FR16c`, holding contexts fixed with zero negation in the contexts.

### FR16h (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `winch_chest_vs_tug_of_war` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:8/8 | tier=`simple_baseline`)

**Context1:** Across a flat gym floor, a wall winch drags a heavy chest by a rope.

**Context2:** On a flat gym floor, a player plants both feet to pull in tug-of-war.

**Target1:** A slick waxed floor makes the task easier.

**Target2:** A rough rubber floor makes the task easier.

Review: 15w / 14w; 8w / 8w. Flat-floor dissociation with identical target predicate (`makes the task easier`); wall-mounted winch dragging a chest favors low floor friction while bracing feet in tug-of-war favors high floor friction.

### FR16i (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_skid_surface_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR16a, FR16j` | parent=`FR16a`)

**Context1:** Two identical cars start skidding equally fast with brakes locked, red on rough asphalt and blue on smooth ice.

**Context2:** Two identical cars start skidding equally fast with brakes locked, blue on rough asphalt and red on smooth ice.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 19w / 19w; 8w / 8w. Mention-order counterpart of `FR16a`. Both targets stay fixed.

### FR16j (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR16b, FR16i` | parent=`FR16b`)

**Context1:** Two identical cars launch from rest at full throttle, red on smooth ice and blue on rough asphalt.

**Context2:** Two identical cars launch from rest at full throttle, blue on smooth ice and red on rough asphalt.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 18w / 18w; 8w / 8w. Mention-order counterpart of `FR16b`. Both targets stay fixed.

## Family: `thermal_interactions` (74 scenes, 151 pairs)

### TH01a (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A lukewarm glass jar rests in a basin of hot water.

**Context2:** A lukewarm glass jar rests in a basin of cold water.

**Target1:** The jar warms up.

**Target2:** The jar cools down.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word environment temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 water medium.

### TH01b (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.

**Context2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.

**Target1:** The cider in the jug turns colder.

**Target2:** The cider in the jug turns hotter.

Review: 15w / 15w; 7w / 7w. Two-sentence direct scene testing cooling in a cold room vs. warming in a hot room; paired with explicit heat-flow wording in `TH01h`.

### TH01c (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Fresh from the counter, a lukewarm milk bottle stands in an icy bath.

**Context2:** Fresh from the counter, a lukewarm milk bottle stands in a hot bath.

**Target1:** The milk inside grows colder.

**Target2:** The milk inside grows warmer.

Review: 13w / 13w; 5w / 5w. Non-human kitchen scene with fronted modifier opener and strictly 1 object + 1 bath medium; parent for past-tense `TH01j`.

### TH01d (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `bowl_attic_vs_garage` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A lukewarm stoneware bowl rests on a shelf in a hot attic.

**Context2:** A lukewarm stoneware bowl rests on a shelf in a cold garage.

**Target1:** The stoneware bowl heats up.

**Target2:** The stoneware bowl chills down.

Review: 12w / 12w; 5w / 5w. Everyday household scene with strictly 1 object + 1 surrounding air space and varied target verbs (`heats up` / `chills down`).

### TH01e (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** The lukewarm green can sits on hot stone while the lukewarm yellow can sits on cold stone.

**Context2:** The lukewarm yellow can sits on hot stone while the lukewarm green can sits on cold stone.

**Target1:** The green can warms up.

**Target2:** The yellow can warms up.

Review: 17w / 17w; 5w / 5w. Exact word-bag `while`-clause swap in both contexts and targets isolating surface-to-can role binding.

### TH01f (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | medium=`solid` | matched=`TH01e` | parent=`TH01e`)

**Context1:** The lukewarm yellow can sits on cold stone while the lukewarm green can sits on hot stone.

**Context2:** The lukewarm green can sits on cold stone while the lukewarm yellow can sits on hot stone.

**Target1:** The green can warms up.

**Target2:** The yellow can warms up.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `TH01e`, preserving every word while naming the queried hot-stone can second.

### TH01g (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH01a` | parent=`TH01a`)

**Context1:** A tepid glass jar sits in a pan of steaming water.

**Context2:** A tepid glass jar sits in a pan of icy water.

**Target1:** The jar warms up.

**Target2:** The jar cools down.

Review: 11w / 11w; 4w / 4w. Matched context-wording synonym twin of `TH01a` (`lukewarm ... rests ... basin ... hot/cold` ↔ `tepid ... sits ... pan ... steaming/icy`), holding targets fixed.

### TH01h (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH01b` | parent=`TH01b`)

**Context1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.

**Context2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.

**Target1:** Heat flows from the jug into the air.

**Target2:** Heat flows from the air into the jug.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `TH01b`, pairing everyday cooling/warming phrasing with explicit heat-flow direction phrasing.

### TH01i (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH01a` | parent=`TH01a`)

**Context1:** A lukewarm glass jar rests in a basin of hot water.

**Context2:** A lukewarm glass jar rests in a basin of cold water.

**Target1:** The jar does not cool down.

**Target2:** The jar does not warm up.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH01a`, holding contexts fixed with zero negation in the contexts.

### TH01j (skill=`heat_flow_and_equilibrium` | sub=`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | design=`environment_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH01c` | parent=`TH01c`)

**Context1:** Fresh from the counter, a lukewarm milk bottle stood in an icy bath.

**Context2:** Fresh from the counter, a lukewarm milk bottle stood in a hot bath.

**Target1:** The milk inside grew colder.

**Target2:** The milk inside grew warmer.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TH01c`.

### TH02a (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline` | target_clause_order=`original` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`spoon` | column_factor=`spoon`)

**Context1:** Eli dips a hot porcelain spoon into a bowl of cold cream.

**Context2:** Eli dips a cold porcelain spoon into a bowl of hot cream.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w. 7w / 7w. Solid-in-liquid two-body lexical baseline with exact temperature swap; active-voice parent for `TH02f` and `TH02h`.

### TH02b (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `tea_poured_into_milk` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`liquid`)

**Context1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.

**Context2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.

**Target1:** The tea loses warmth as the milk gains warmth.

**Target2:** The tea gains warmth as the milk loses warmth.

Review: 12w / 12w; 9w / 9w. Liquid-liquid mixing scene with fronted modifier opener testing mutual shift toward equilibrium.

### TH02c (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`solid`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The potato cools down and the plate warms up.

**Target2:** The potato warms up and the plate cools down.

Review: 12w / 12w; 9w / 9w. Solid-on-solid everyday kitchen contact scene; parent for negated-target `TH02i`.

### TH02d (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `palm_pressed_on_tile` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | tier=`simple_baseline` | target_clause_order=`original` | medium=`solid`)

**Context1:** A warm palm presses firmly against a cold clay tile.

**Context2:** A cold palm presses firmly against a warm clay tile.

**Target1:** The palm turns cooler while the tile turns warmer.

**Target2:** The palm turns warmer while the tile turns cooler.

Review: 10w / 10w; 9w / 9w. Direct skin-object thermal exchange with matched material across contexts and no conductivity contrast.

### TH02e (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `bricks_pressed_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.

**Context2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.

**Target1:** The black brick gains warmth.

**Target2:** The white brick gains warmth.

Review: 16w / 16w; 5w / 5w. Two-sentence exact word-bag swap querying the second-mentioned cold brick that gains warmth from contact.

### TH02f (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | target_clause_order=`original` | medium=`liquid` | matched=`TH02a` | parent=`TH02a`)

**Context1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.

**Context2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH02a`, holding targets fixed.

### TH02g (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `bricks_pressed_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`TH02e` | parent=`TH02e`)

**Context1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.

**Context2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.

**Target1:** The white brick loses warmth.

**Target2:** The black brick loses warmth.

Review: 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `TH02e`, querying the hot brick that loses warmth on identical contexts.

### TH02h (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | target_clause_order=`original` | medium=`liquid` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.

**Context2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH02a` (`dips ... hot ... bowl ... cold` ↔ `lowers ... heated ... dish ... chilled`), holding targets fixed.

### TH02i (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH02c` | parent=`TH02c`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The potato does not gain warmth from the plate.

**Target2:** The potato does not lose warmth to the plate.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `TH02c`, holding contexts fixed with zero negation in the contexts.

### TH02j (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`spoon` | column_factor=`cream` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Eli dips a hot porcelain spoon into a bowl of cold cream.

**Context2:** Eli dips a cold porcelain spoon into a bowl of hot cream.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. 7w / 7w. Matched to `TH02a`. The cream comes first in both outcomes.

### TH02k (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `tea_poured_into_milk` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02b` | parent=`TH02b`)

**Context1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.

**Context2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.

**Target1:** The milk gains warmth as the tea loses warmth.

**Target2:** The milk loses warmth as the tea gains warmth.

Review: 12w / 12w. 9w / 9w. Matched to `TH02b`. The milk comes first in both outcomes.

### TH02l (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `potato_set_on_plate` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`solid` | matched=`TH02c` | parent=`TH02c`)

**Context1:** Ben sets a hot baked potato directly onto a cold ceramic plate.

**Context2:** Ben sets a cold baked potato directly onto a hot ceramic plate.

**Target1:** The plate warms up and the potato cools down.

**Target2:** The plate cools down and the potato warms up.

Review: 12w / 12w. 9w / 9w. Matched to `TH02c`. The plate comes first in both outcomes.

### TH02m (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `palm_pressed_on_tile` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`solid` | matched=`TH02d` | parent=`TH02d`)

**Context1:** A warm palm presses firmly against a cold clay tile.

**Context2:** A cold palm presses firmly against a warm clay tile.

**Target1:** The tile turns warmer while the palm turns cooler.

**Target2:** The tile turns cooler while the palm turns warmer.

Review: 10w / 10w. 9w / 9w. Matched to `TH02d`. The tile comes first in both outcomes.

### TH02n (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02f` | parent=`TH02f`)

**Context1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.

**Context2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 14w / 14w. 7w / 7w. Matched to `TH02f`. The cream comes first with the passive context unchanged.

### TH02o (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | matched=`TH02h` | parent=`TH02h`)

**Context1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.

**Context2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. Matched to `TH02h`. The cream comes first with the alternate wording unchanged.

### TH02p (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`context_order` | target_clause_order=`original` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`cream` | column_factor=`spoon` | matched=`TH02a` | parent=`TH02a`)

**Context1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.

**Context2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.

**Target1:** The spoon cools while the cream warms.

**Target2:** The spoon warms while the cream cools.

Review: 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

### TH02q (skill=`heat_flow_and_equilibrium` | sub=`two_body_heat_exchange` | `spoon_dipped_in_cream` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_clause_order` | target_clause_order=`reversed` | medium=`liquid` | grid=`spoon_context_by_outcome` | row_factor=`cream` | column_factor=`cream` | matched=`TH02p` | parent=`TH02p`)

**Context1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.

**Context2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.

**Target1:** The cream warms while the spoon cools.

**Target2:** The cream cools while the spoon warms.

Review: 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

### TH03a (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:8/8 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.

**Context2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.

**Target1:** The kitchen air is cooler than the soup.

**Target2:** The kitchen air is warmer than the soup.

Review: 13w / 13w; 8w / 8w. Single-object reverse diagnostic with zero room-temperature cues in context; paired with explicit heat-flow wording in `TH03h`.

### TH03b (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `ladle_pot_broth_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:14/15, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly chills.

**Context2:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly heats up.

**Target1:** The broth in the pot is cold.

**Target2:** The broth in the pot is hot.

Review: 14w / 15w; 7w / 7w. Two-sentence liquid-bath reverse diagnostic with zero verbatim word echo between outcome (`chills` / `heats up`) and target (`cold` / `hot`).

### TH03c (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:8/8 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Left alone inside a closed locker, a lukewarm ceramic cup drops in temperature.

**Context2:** Left alone inside a closed locker, a lukewarm ceramic cup rises in temperature.

**Target1:** The locker air is colder than the cup.

**Target2:** The locker air is hotter than the cup.

Review: 13w / 13w; 8w / 8w. Fronted-modifier reverse diagnostic inferring relative air temperature directly from temperature drop vs. rise; parent for past-tense `TH03f`.

### TH03d (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `roll_tray_surface_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A lukewarm bread roll lies on a metal tray and steadily chills down.

**Context2:** A lukewarm bread roll lies on a metal tray and steadily heats up.

**Target1:** The metal tray is chilly.

**Target2:** The metal tray is hot.

Review: 13w / 13w; 5w / 5w. Single-object solid-surface reverse diagnostic with strictly 1 object + 1 tray and zero tray-temperature cues in context.

### TH03e (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control` | medium=`gas`)

**Context1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.

**Context2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.

**Target1:** The tan mug's room is colder.

**Target2:** The gray mug's room is colder.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the colder room from cooling vs. warming outcomes.

### TH03f (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:8/8 | control=`tense` | tense=`past` | medium=`gas` | matched=`TH03c` | parent=`TH03c`)

**Context1:** Left alone inside a closed locker, a lukewarm ceramic cup dropped in temperature.

**Context2:** Left alone inside a closed locker, a lukewarm ceramic cup rose in temperature.

**Target1:** The locker air was colder than the cup.

**Target2:** The locker air was hotter than the cup.

Review: 13w / 13w; 8w / 8w. Matched past-tense twin of `TH03c`.

### TH03g (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | medium=`gas` | matched=`TH03e` | parent=`TH03e`)

**Context1:** Two equally warm mugs stand in separate rooms: the gray warms up, the tan cools down.

**Context2:** Two equally warm mugs stand in separate rooms: the tan warms up, the gray cools down.

**Target1:** The tan mug's room is colder.

**Target2:** The gray mug's room is colder.

Review: 16w / 16w; 6w / 6w. Matched clause-order twin of `TH03e`, preserving exact word bag while naming the queried colder room second.

### TH03h (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH03a` | parent=`TH03a`)

**Context1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.

**Context2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.

**Target1:** Heat is flowing from the soup into the room.

**Target2:** Heat is flowing from the room into the soup.

Review: 13w / 13w; 9w / 9w. Matched target-synonym twin of `TH03a`, pairing everyday relative-temperature phrasing with explicit heat-flow direction phrasing.

### TH03i (skill=`heat_flow_and_equilibrium` | sub=`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH03e` | parent=`TH03e`)

**Context1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.

**Context2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.

**Target1:** The gray mug's room is warmer.

**Target2:** The tan mug's room is warmer.

Review: 16w / 16w; 6w / 6w. Matched `target_polarity` twin of `TH03e`, querying the warmer room on identical contexts.

### TH04a (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `stew_lidded_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A lidded pot of hot stew sits in a chilly kitchen.

**Context2:** An open pot of hot stew sits in a chilly kitchen.

**Target1:** The stew cools down slowly.

**Target2:** The stew cools down quickly.

Review: 11w / 11w; 5w / 5w. Plain everyday lexical baseline with 1-word barrier contrast (`lidded` ↔ `open`) and non-comparative cooling targets.

### TH04b (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Leo lifts a hot baking tray with a padded oven mitt.

**Context2:** Leo lifts a hot baking tray with his bare right hand.

**Target1:** Leo's hand stays cool for a while.

**Target2:** Leo's hand feels intense heat right away.

Review: 11w / 11w; 7w / 7w. Direct solid-to-solid conductive barrier scene pairing padded mitt vs. bare hand; parent for explicit thermal-transfer `TH04g`.

### TH04c (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `room_curtains_vs_bare_window` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** In a warm room, thick curtains cover a cold glass window.

**Context2:** In a warm room, no curtains cover a cold glass window.

**Target1:** The warm room holds its heat well.

**Target2:** The warm room loses its heat quickly.

Review: 11w / 11w; 7w / 7w. Fronted-modifier indoor air-retention barrier scene using natural negative context phrasing (`no curtains`) against thick curtain shielding.

### TH04d (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Two identical cups of equally hot cocoa sit in chilly air; Maya's has an insulated sleeve and Eli's sits bare.

**Context2:** Two identical cups of equally hot cocoa sit in chilly air; Eli's has an insulated sleeve and Maya's sits bare.

**Target1:** Maya's cocoa stays warm longer.

**Target2:** Eli's cocoa stays warm longer.

Review: 20w / 20w; 5w / 5w. Exact word-bag semicolon swap isolating insulated-sleeve binding across two identical cocoa cups.

### TH04e (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | medium=`liquid` | matched=`TH04d` | parent=`TH04d`)

**Context1:** Two identical cups of equally hot cocoa sit in chilly air; Eli's sits bare and Maya's has an insulated sleeve.

**Context2:** Two identical cups of equally hot cocoa sit in chilly air; Maya's sits bare and Eli's has an insulated sleeve.

**Target1:** Maya's cocoa stays warm longer.

**Target2:** Eli's cocoa stays warm longer.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH04d`, preserving every word while naming the queried insulated cup second.

### TH04f (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `stew_lidded_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH04a` | parent=`TH04a`)

**Context1:** A covered pot of steaming stew rests in a cold kitchen.

**Context2:** A lidless pot of steaming stew rests in a cold kitchen.

**Target1:** The stew cools down slowly.

**Target2:** The stew cools down quickly.

Review: 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH04a` (`lidded/open ... hot ... sits ... chilly` ↔ `covered/lidless ... steaming ... rests ... cold`), holding targets fixed.

### TH04g (skill=`heat_transfer_modes_and_barriers` | sub=`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH04b` | parent=`TH04b`)

**Context1:** Leo lifts a hot baking tray with a padded oven mitt.

**Context2:** Leo lifts a hot baking tray with his bare right hand.

**Target1:** Thermal energy transfers slowly into Leo's hand.

**Target2:** Thermal energy transfers rapidly into Leo's hand.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH04b`, pairing everyday hand sensation with explicit thermal-energy transfer rate phrasing.

### TH05a (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `soup_blowing_vs_still_air` | design=`airflow_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/10, T:5/5 | tier=`lexical_baseline` | medium=`gas`)

**Context1:** Maya blows steadily across a spoonful of hot soup.

**Context2:** Maya holds a spoonful of hot soup in still air.

**Target1:** The soup cools down quickly.

**Target2:** The soup cools down slowly.

Review: 9w / 10w; 5w / 5w. Everyday forced-convection lexical baseline contrasting steady blowing against still air; parent for negated-target `TH05h`.

### TH05b (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `palm_above_vs_beside_kettle` | design=`position_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Sam holds his palm just above a steaming kettle of tea.

**Context2:** Sam holds his palm just beside a steaming kettle of tea.

**Target1:** Sam's palm warms up quickly.

**Target2:** Sam's palm warms up slowly.

Review: 11w / 11w; 5w / 5w. Natural buoyancy convection scene with 1-word spatial contrast (`above` ↔ `beside`) at matched proximity; parent for `TH05g`.

### TH05c (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ben stirs a bowl of hot chowder steadily in a cool kitchen.

**Context2:** Ben leaves a bowl of hot chowder still in a cool kitchen.

**Target1:** The chowder loses its heat rapidly.

**Target2:** The chowder loses its heat gradually.

Review: 12w / 12w; 6w / 6w. Liquid-convection stirring scene with non-comparative rate targets; active-voice parent for `TH05f` and past-tense `TH05i`.

### TH05d (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `pies_breeze_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`binding_control` | medium=`gas`)

**Context1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.

**Context2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.

**Target1:** The blue pie cools down faster.

**Target2:** The red pie cools down faster.

Review: 20w / 20w; 6w / 6w. Two-sentence `while`-clause exact word-bag swap querying the second-mentioned pie sitting in a breeze.

### TH05e (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `pies_breeze_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH05d` | parent=`TH05d`)

**Context1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.

**Context2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.

**Target1:** The red pie stays hot longer.

**Target2:** The blue pie stays hot longer.

Review: 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `TH05d`, querying the still-air pie that stays hot longer on identical contexts.

### TH05f (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH05c` | parent=`TH05c`)

**Context1:** A bowl of hot chowder is stirred steadily in a cool kitchen by Ben.

**Context2:** A bowl of hot chowder is left still in a cool kitchen by Ben.

**Target1:** The chowder loses its heat rapidly.

**Target2:** The chowder loses its heat gradually.

Review: 14w / 14w; 6w / 6w. Matched passive-voice twin of `TH05c`, holding targets fixed.

### TH05g (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `palm_above_vs_beside_kettle` | design=`position_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`gas` | matched=`TH05b` | parent=`TH05b`)

**Context1:** Sam keeps his hand right over a boiling kettle of tea.

**Context2:** Sam keeps his hand right next to a boiling kettle of tea.

**Target1:** Sam's palm warms up quickly.

**Target2:** Sam's palm warms up slowly.

Review: 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `TH05b` (`holds his palm just above/beside ... steaming` ↔ `keeps his hand right over/next to ... boiling`), holding targets fixed.

### TH05h (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `soup_blowing_vs_still_air` | design=`airflow_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/10, T:6/6 | control=`target_form` | target_form=`negated` | medium=`gas` | matched=`TH05a` | parent=`TH05a`)

**Context1:** Maya blows steadily across a spoonful of hot soup.

**Context2:** Maya holds a spoonful of hot soup in still air.

**Target1:** The soup does not cool slowly.

**Target2:** The soup does not cool quickly.

Review: 9w / 10w; 6w / 6w. Matched negated-target twin of `TH05a`, holding contexts fixed with zero negation in the contexts.

### TH05i (skill=`heat_transfer_modes_and_barriers` | sub=`convection_and_airflow` | `chowder_stirred_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH05c` | parent=`TH05c`)

**Context1:** Ben stirred a bowl of hot chowder steadily in a cool kitchen.

**Context2:** Ben left a bowl of hot chowder still in a cool kitchen.

**Target1:** The chowder lost its heat rapidly.

**Target2:** The chowder lost its heat gradually.

Review: 12w / 12w; 6w / 6w. Matched past-tense twin of `TH05c`.

### TH06a (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `bench_sunlight_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/5 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** A cool stone bench sits outdoors in direct midday sunlight.

**Context2:** A cool stone bench sits outdoors in deep tree shade.

**Target1:** The stone bench warms up quickly.

**Target2:** The stone bench stays cool.

Review: 10w / 10w; 6w / 5w. Outdoor radiant-heating lexical baseline contrasting direct sunlight against shade; paired with explicit radiant-heat wording in `TH06f`.

### TH06b (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `eli_close_vs_far_heater` | design=`proximity_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Eli sits close to a glowing space heater. The room around him is cool.

**Context2:** Eli sits far from a glowing space heater. The room around him is cool.

**Target1:** Eli senses strong warmth from the heater.

**Target2:** Eli senses faint warmth from the heater.

Review: 14w / 14w; 7w / 7w. Two-sentence indoor radiant-proximity scene with 2-word contrast (`close to` ↔ `far from`) and zero contact.

### TH06c (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `lemonade_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Out on the lawn, a chilled pitcher of lemonade sits in bright sun.

**Context2:** Out on the lawn, a chilled pitcher of lemonade sits in deep shade.

**Target1:** The lemonade warms up rapidly.

**Target2:** The lemonade warms up slowly.

Review: 13w / 13w; 5w / 5w. Fronted-modifier liquid-in-sunlight scene with non-comparative warming targets.

### TH06d (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `campfire_close_far_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:4/4 | tier=`binding_control` | medium=`gas`)

**Context1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.

**Context2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.

**Target1:** Ana receives stronger heat.

**Target2:** Leo receives stronger heat.

Review: 17w / 17w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap isolating radiant-proximity binding across two campers.

### TH06e (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `campfire_close_far_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH06d` | parent=`TH06d`)

**Context1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.

**Context2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.

**Target1:** Leo receives weaker heat.

**Target2:** Ana receives weaker heat.

Review: 17w / 17w; 4w / 4w. Matched `target_polarity` twin of `TH06d`, querying the farther camper who receives weaker heat on identical contexts.

### TH06f (skill=`heat_transfer_modes_and_barriers` | sub=`radiation_and_proximity` | `bench_sunlight_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH06a` | parent=`TH06a`)

**Context1:** A cool stone bench sits outdoors in direct midday sunlight.

**Context2:** A cool stone bench sits outdoors in deep tree shade.

**Target1:** Radiant heat from the sun warms the bench.

**Target2:** Radiant heat from the sun misses the bench.

Review: 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH06a`, pairing everyday sun warming with explicit `radiant heat` phrasing and zero C→T lexical echo.

### TH07a (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `broth_pot_cover_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A pot of hot broth sits on a cool counter. It holds its heat well.

**Context2:** A pot of hot broth sits on a cool counter. It loses its heat fast.

**Target1:** The pot is covered.

**Target2:** The pot is open.

Review: 15w / 15w; 4w / 4w. Two-sentence reverse barrier diagnostic with minimal 1-word target contrast (`covered` ↔ `open`) and zero cover cues in context; parent for `TH07g`.

### TH07b (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `chair_sun_shade_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A cool porch chair sits outdoors at noon. It grows hot to the touch.

**Context2:** A cool porch chair sits outdoors at noon. It stays cool to the touch.

**Target1:** The chair sits in sunlight.

**Target2:** The chair sits in shade.

Review: 14w / 14w; 5w / 5w. Two-sentence reverse radiation diagnostic inferring sunlight vs. shade purely from warming; parent for past-tense `TH07h`.

### TH07c (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `oatmeal_airflow_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A dish of hot oatmeal sits by an open porch window and cools down fast.

**Context2:** A dish of hot oatmeal sits by an open porch window and cools down slowly.

**Target1:** The air around the oatmeal is moving.

**Target2:** The air around the oatmeal is still.

Review: 15w / 15w; 7w / 7w. Single-object reverse airflow diagnostic with 1-word target contrast (`moving` ↔ `still`) and zero device/appliance confounds.

### TH07d (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `nora_fire_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | tier=`simple_baseline` | medium=`gas`)

**Context1:** With a fire lit outdoors, Nora notices intense warmth.

**Context2:** With a fire lit outdoors, Nora notices faint warmth.

**Target1:** Nora sits close to the fire.

**Target2:** Nora sits far from the fire.

Review: 9w / 9w; 6w / 6w. Fronted-modifier reverse radiant-proximity diagnostic inferring close vs. far distance directly from noticed warmth.

### TH07e (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** One of two hot coffee mugs has a lid; Ana's stays hot while Ben's cools fast.

**Context2:** One of two hot coffee mugs has a lid; Ben's stays hot while Ana's cools fast.

**Target1:** Ana's mug has the lid.

**Target2:** Ben's mug has the lid.

Review: 16w / 16w; 5w / 5w. Semicolon exact word-bag swap reverse diagnostic uniquely isolating which mug has the lid from cooling speed.

### TH07f (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | medium=`liquid` | matched=`TH07e` | parent=`TH07e`)

**Context1:** One of two hot coffee mugs has a lid; Ben's cools fast while Ana's stays hot.

**Context2:** One of two hot coffee mugs has a lid; Ana's cools fast while Ben's stays hot.

**Target1:** Ana's mug has the lid.

**Target2:** Ben's mug has the lid.

Review: 16w / 16w; 5w / 5w. Matched clause-order twin of `TH07e`, preserving exact word bag while naming the queried lidded mug second.

### TH07g (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `broth_pot_cover_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH07a` | parent=`TH07a`)

**Context1:** A pot of hot broth sits on a cool counter. It holds its heat well.

**Context2:** A pot of hot broth sits on a cool counter. It loses its heat fast.

**Target1:** The pot is not open.

**Target2:** The pot is not covered.

Review: 15w / 15w; 5w / 5w. Matched negated-target twin of `TH07a`, holding contexts fixed with zero negation in the contexts.

### TH07h (skill=`heat_transfer_modes_and_barriers` | sub=`reverse_transfer_inference` | `chair_sun_shade_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | medium=`solid` | matched=`TH07b` | parent=`TH07b`)

**Context1:** A cool porch chair sat outdoors at noon. It grew hot to the touch.

**Context2:** A cool porch chair sat outdoors at noon. It stayed cool to the touch.

**Target1:** The chair sat in sunlight.

**Target2:** The chair sat in shade.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `TH07b`.

### TH08a (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `butter_hot_vs_cold_pan` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** A firm pat of butter sits inside a hot frying pan.

**Context2:** A firm pat of butter sits inside a cold frying pan.

**Target1:** The butter melts into a liquid.

**Target2:** The butter stays a firm solid.

Review: 11w / 11w; 6w / 6w. Everyday melting lexical baseline with 1-word temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 surface; parent for `TH08g`.

### TH08b (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `juice_freezing_vs_warm_night` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Nora leaves a shallow tray of apple juice outdoors all night in bitter cold.

**Context2:** Nora leaves a shallow tray of apple juice outdoors all night in warm weather.

**Target1:** The apple juice freezes solid.

**Target2:** The apple juice stays liquid.

Review: 14w / 14w; 5w / 5w. Contrast bitter cold and warm weather over a full night. See the passive version in `TH08f`.

### TH08c (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Eli sets a chunk of solid beeswax in a hot dish. He leaves it there.

**Context2:** Eli sets a chunk of solid beeswax in a cold dish. He leaves it there.

**Target1:** The beeswax softens and melts.

**Target2:** The beeswax stays hard and solid.

Review: 15w / 15w; 5w / 6w. Two-sentence non-water melting scene with purely reversible solid-liquid change; parent for past-tense `TH08h`.

### TH08d (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `pops_cold_hot_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** Two identical frozen pops start equally cold; the red sits in cold air and the blue sits in hot air.

**Context2:** Two identical frozen pops start equally cold; the blue sits in cold air and the red sits in hot air.

**Target1:** The blue pop melts first.

**Target2:** The red pop melts first.

Review: 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned frozen pop placed in hot air.

### TH08e (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `pops_cold_hot_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`primary_first` | medium=`solid` | matched=`TH08d` | parent=`TH08d`)

**Context1:** Two identical frozen pops start equally cold; the blue sits in hot air and the red sits in cold air.

**Context2:** Two identical frozen pops start equally cold; the red sits in hot air and the blue sits in cold air.

**Target1:** The blue pop melts first.

**Target2:** The red pop melts first.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH08d`, preserving every word while naming the queried hot-air pop first.

### TH08f (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `juice_freezing_vs_warm_night` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH08b` | parent=`TH08b`)

**Context1:** A shallow tray of apple juice is left outdoors all night in bitter cold by Nora.

**Context2:** A shallow tray of apple juice is left outdoors all night in warm weather by Nora.

**Target1:** The apple juice freezes solid.

**Target2:** The apple juice stays liquid.

Review: 16w / 16w; 5w / 5w. Matched passive-voice twin of `TH08b`, holding targets fixed.

### TH08g (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `butter_hot_vs_cold_pan` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`TH08a` | parent=`TH08a`)

**Context1:** A solid pat of butter rests inside a heated skillet.

**Context2:** A solid pat of butter rests inside a chilled skillet.

**Target1:** The butter melts into a liquid.

**Target2:** The butter stays a firm solid.

Review: 10w / 10w; 6w / 6w. Matched context-wording synonym twin of `TH08a` (`firm ... sits ... hot/cold frying pan` ↔ `solid ... rests ... heated/chilled skillet`), holding targets fixed.

### TH08h (skill=`phase_changes_and_rubbing_heat` | sub=`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/6 | control=`tense` | tense=`past` | medium=`solid` | matched=`TH08c` | parent=`TH08c`)

**Context1:** Eli set a chunk of solid beeswax in a hot dish. He left it there.

**Context2:** Eli set a chunk of solid beeswax in a cold dish. He left it there.

**Target1:** The beeswax softened and melted.

**Target2:** The beeswax stayed hard and solid.

Review: 15w / 15w; 5w / 6w. Matched past-tense twin of `TH08c`.

### TH09a (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A wet linen shirt hangs indoors in a hot dry room.

**Context2:** A wet linen shirt hangs indoors in a cold dry room.

**Target1:** The shirt dries out quickly.

**Target2:** The shirt dries out slowly.

Review: 11w / 11w; 5w / 5w. Drying lexical baseline holding room dryness fixed while contrasting hot vs. cold air; paired with explicit `evaporates` wording in `TH09f`.

### TH09b (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A chilled glass pitcher of lemonade sits in warm humid air.

**Context2:** A warm glass pitcher of lemonade sits in warm humid air.

**Target1:** The outer glass turns damp with droplets.

**Target2:** The outer glass stays dry and clear.

Review: 11w / 11w; 7w / 7w. Everyday surface-condensation scene with 1-word temperature contrast (`chilled` ↔ `warm`); paired with explicit `condenses` wording in `TH09g`.

### TH09c (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `broth_hot_vs_cold_burner` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/17, T:7/6 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ana leaves an open pot of cool broth on a lit hot burner for a while.

**Context2:** Ana leaves an open pot of cool broth on a burner with no heat for a while.

**Target1:** The broth boils and sends up steam.

**Target2:** The broth stays calm and still.

Review: 16w / 17w; 7w / 6w. Boiling and vaporization scene using natural negative phrasing (`with no heat`) and non-water liquid (`broth`).

### TH09d (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control` | medium=`gas`)

**Context1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.

**Context2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.

**Target1:** Wet droplets form on the tan cup.

**Target2:** Wet droplets form on the gray cup.

Review: 19w / 19w; 7w / 7w. Exact word-bag `while`-clause swap isolating which cup condenses droplets from warm steamy air.

### TH09e (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | medium=`gas` | matched=`TH09d` | parent=`TH09d`)

**Context1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.

**Context2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.

**Target1:** The gray cup stays dry outside.

**Target2:** The tan cup stays dry outside.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `TH09d`, querying the warm cup that stays dry on identical contexts.

### TH09f (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH09a` | parent=`TH09a`)

**Context1:** A wet linen shirt hangs indoors in a hot dry room.

**Context2:** A wet linen shirt hangs indoors in a cold dry room.

**Target1:** Moisture evaporates from the shirt rapidly.

**Target2:** Moisture evaporates from the shirt slowly.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `TH09a`, pairing everyday `dries out` phrasing with explicit `evaporates` phrasing.

### TH09g (skill=`phase_changes_and_rubbing_heat` | sub=`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`gas` | matched=`TH09b` | parent=`TH09b`)

**Context1:** A chilled glass pitcher of lemonade sits in warm humid air.

**Context2:** A warm glass pitcher of lemonade sits in warm humid air.

**Target1:** Air moisture condenses on the outer glass.

**Target2:** Air moisture stays vapor around the glass.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH09b`, pairing everyday droplet phrasing with explicit `condenses` / `vapor` phrasing.

### TH10a (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | medium=`solid`)

**Context1:** Out in the cold, Maya rubs her bare palms briskly together.

**Context2:** Out in the cold, Maya holds her bare palms still together.

**Target1:** Maya's palms warm up.

**Target2:** Maya's palms stay cold.

Review: 11w / 11w; 4w / 4w. Fronted-modifier frictional-warming lexical baseline contrasting brisk rubbing against holding still; parent for negated-target `TH10g`.

### TH10b (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Leo rubs a flat wooden block briskly across a rough wooden board.

**Context2:** Leo rests a flat wooden block still on a rough wooden board.

**Target1:** The bottom of the block warms up.

**Target2:** The bottom of the block stays cool.

Review: 12w / 12w; 7w / 7w. Object-on-surface rubbing scene testing warming with matched wood-on-wood materials and zero mechanical drag outcome; parent for `TH10f`.

### TH10c (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `coin_rubbed_vs_still_pad` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/12, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Ben rubs a smooth coin rapidly against a felt pad.

**Context2:** Ben presses a smooth coin against a felt pad without rubbing it.

**Target1:** The coin grows warm.

**Target2:** The coin stays cool.

Review: 10w / 12w; 4w / 4w. Frictional-warming scene using natural negative phrasing (`without rubbing it`) with matched materials across contexts.

### TH10d (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `hands_rub_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`binding_control` | medium=`solid`)

**Context1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.

**Context2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.

**Target1:** Nora's hands warm up.

**Target2:** Ana's hands warm up.

Review: 15w / 15w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap querying the second-mentioned actor rubbing her hands.

### TH10e (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `hands_rub_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`TH10d` | parent=`TH10d`)

**Context1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.

**Context2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.

**Target1:** Ana's hands stay chilly.

**Target2:** Nora's hands stay chilly.

Review: 15w / 15w; 4w / 4w. Matched `target_polarity` twin of `TH10d`, querying the actor holding her hands still on identical contexts.

### TH10f (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`TH10b` | parent=`TH10b`)

**Context1:** Leo slides a flat wooden block rapidly over a coarse wooden board.

**Context2:** Leo leaves a flat wooden block motionless on a coarse wooden board.

**Target1:** The bottom of the block warms up.

**Target2:** The bottom of the block stays cool.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH10b` (`rubs ... briskly across / rests ... still ... rough` ↔ `slides ... rapidly over / leaves ... motionless ... coarse`), holding targets fixed.

### TH10g (skill=`phase_changes_and_rubbing_heat` | sub=`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | design=`motion_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH10a` | parent=`TH10a`)

**Context1:** Out in the cold, Maya rubs her bare palms briskly together.

**Context2:** Out in the cold, Maya holds her bare palms still together.

**Target1:** Maya's palms do not stay cold.

**Target2:** Maya's palms do not warm up.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH10a`, holding contexts fixed with zero negation in the contexts.

### TH11a (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `chocolate_counter_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** A square of firm chocolate rests on a counter and melts into a puddle.

**Context2:** A square of firm chocolate rests on a counter and stays firm and solid.

**Target1:** The counter is warm.

**Target2:** The counter is cool.

Review: 14w / 14w; 4w / 4w. Single-object reverse melting diagnostic with zero surface-temperature cues in context; parent for negated-target `TH11g`.

### TH11b (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `jar_steamy_kitchen_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Sitting in a steamy kitchen, a sealed glass jar gets covered in wet droplets.

**Context2:** Sitting in a steamy kitchen, a sealed glass jar stays dry on the outside.

**Target1:** The jar is cold.

**Target2:** The jar is warm.

Review: 14w / 14w; 4w / 4w. Fronted-modifier reverse condensation diagnostic inferring jar temperature purely from surface droplets vs. staying dry.

### TH11c (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `orange_juice_porch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A bowl of orange juice sits on a porch overnight and turns solid.

**Context2:** A bowl of orange juice sits on a porch overnight and stays liquid.

**Target1:** The porch air is freezing.

**Target2:** The porch air is warm.

Review: 13w / 13w; 5w / 5w. Single-object reverse freezing diagnostic with zero verbatim echo between outcome (`turns solid` / `stays liquid`) and target (`freezing` / `warm`); parent for `TH11h`.

### TH11d (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `scarf_attic_drying_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** A wet wool scarf hangs inside a dry attic. It dries out very fast.

**Context2:** A wet wool scarf hangs inside a dry attic. It dries out very slowly.

**Target1:** The attic air is hot.

**Target2:** The attic air is cold.

Review: 14w / 14w; 5w / 5w. Two-sentence reverse evaporation diagnostic holding attic dryness fixed and inferring air temperature from drying speed.

### TH11e (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control` | medium=`solid`)

**Context1:** Two identical room-temperature wax blocks sit on separate trays: the green melts quickly, the yellow stays hard.

**Context2:** Two identical room-temperature wax blocks sit on separate trays: the yellow melts quickly, the green stays hard.

**Target1:** The green block's tray is hotter.

**Target2:** The yellow block's tray is hotter.

Review: 17w / 17w; 6w / 6w. Exact word-bag colon swap reverse diagnostic inferring the hotter tray from wax melting.

### TH11f (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | medium=`solid` | matched=`TH11e` | parent=`TH11e`)

**Context1:** Two identical room-temperature wax blocks sit on separate trays: the yellow stays hard, the green melts quickly.

**Context2:** Two identical room-temperature wax blocks sit on separate trays: the green stays hard, the yellow melts quickly.

**Target1:** The green block's tray is hotter.

**Target2:** The yellow block's tray is hotter.

Review: 17w / 17w; 6w / 6w. Matched clause-order twin of `TH11e`, preserving exact word bag while naming the queried hotter tray second.

### TH11g (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `chocolate_counter_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH11a` | parent=`TH11a`)

**Context1:** A square of firm chocolate rests on a counter and melts into a puddle.

**Context2:** A square of firm chocolate rests on a counter and stays firm and solid.

**Target1:** The counter is not cool.

**Target2:** The counter is not warm.

Review: 14w / 14w; 5w / 5w. Matched negated-target twin of `TH11a`, holding contexts fixed with zero negation in the contexts.

### TH11h (skill=`phase_changes_and_rubbing_heat` | sub=`reverse_phase_inference` | `orange_juice_porch_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH11c` | parent=`TH11c`)

**Context1:** A bowl of orange juice sat on a porch overnight and turned solid.

**Context2:** A bowl of orange juice sat on a porch overnight and stayed liquid.

**Target1:** The porch air was freezing.

**Target2:** The porch air was warm.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TH11c`.

### TH12a (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A mug of hot cider sits in freezing winter air.

**Context2:** A mug of hot cider sits in mild autumn air.

**Target1:** The cider cools down rapidly.

**Target2:** The cider cools down gradually.

Review: 10w / 10w; 5w / 5w. Cooling-rate lexical baseline where both environments are cooler than hot cider and only temperature gap varies; parent for `TH12g` and `TH12h`.

### TH12b (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Maya sets a cold ice cube in a hot frying pan.

**Context2:** Maya sets a cold ice cube in a lukewarm frying pan.

**Target1:** The ice cube melts rapidly.

**Target2:** The ice cube melts slowly.

Review: 11w / 11w; 5w / 5w. Melting-rate baseline where both pans are above freezing and only the temperature gap changes (`hot` ↔ `lukewarm`); active-voice parent for `TH12f`.

### TH12c (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `pitcher_sauna_vs_mild_room` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Nora brings a cold stone pitcher into a hot sauna. She checks it later.

**Context2:** Nora brings a cold stone pitcher into a mildly warm room. She checks it later.

**Target1:** The pitcher gains warmth rapidly.

**Target2:** The pitcher gains warmth slowly.

Review: 14w / 15w; 5w / 5w. Two-sentence warming-rate scene where both rooms are warmer than the cold pitcher and larger gap speeds warming.

### TH12d (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `soup_mild_icy_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Matching bowls of equally hot soup cool; the white sits in mild air and the black sits in icy air.

**Context2:** Matching bowls of equally hot soup cool; the black sits in mild air and the white sits in icy air.

**Target1:** The black bowl cools faster.

**Target2:** The white bowl cools faster.

Review: 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned bowl facing the larger temperature gap in icy air.

### TH12e (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `soup_mild_icy_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`primary_first` | medium=`liquid` | matched=`TH12d` | parent=`TH12d`)

**Context1:** Matching bowls of equally hot soup cool; the black sits in icy air and the white sits in mild air.

**Context2:** Matching bowls of equally hot soup cool; the white sits in icy air and the black sits in mild air.

**Target1:** The black bowl cools faster.

**Target2:** The white bowl cools faster.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `TH12d`, preserving every word while naming the queried icy-air bowl first.

### TH12f (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`context_voice` | context_voice=`passive` | medium=`solid` | matched=`TH12b` | parent=`TH12b`)

**Context1:** A cold ice cube is set in a hot frying pan by Maya.

**Context2:** A cold ice cube is set in a lukewarm frying pan by Maya.

**Target1:** The ice cube melts rapidly.

**Target2:** The ice cube melts slowly.

Review: 13w / 13w; 5w / 5w. Matched passive-voice twin of `TH12b`, holding targets fixed.

### TH12g (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH12a` | parent=`TH12a`)

**Context1:** A cup of steaming cider rests in frigid winter air.

**Context2:** A cup of steaming cider rests in cool autumn air.

**Target1:** The cider cools down rapidly.

**Target2:** The cider cools down gradually.

Review: 10w / 10w; 5w / 5w. Matched context-wording synonym twin of `TH12a` (`mug ... hot ... sits ... freezing/mild` ↔ `cup ... steaming ... rests ... frigid/cool`), holding targets fixed.

### TH12h (skill=`thermal_rates_and_capacity` | sub=`temperature_gap_rate` | `cider_freezing_vs_mild_air` | design=`gap_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`liquid` | matched=`TH12a` | parent=`TH12a`)

**Context1:** A mug of hot cider sits in freezing winter air.

**Context2:** A mug of hot cider sits in mild autumn air.

**Target1:** Heat leaves the cider at a rapid rate.

**Target2:** Heat leaves the cider at a gentle rate.

Review: 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH12a`, pairing everyday cooling speed with explicit heat-loss rate phrasing.

### TH13a (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`lexical_baseline` | medium=`liquid`)

**Context1:** A tiny cup of hot broth sits in a cool kitchen.

**Context2:** A huge pot of hot broth sits in a cool kitchen.

**Target1:** The broth cools down quickly.

**Target2:** The broth cools down slowly.

Review: 11w / 11w; 5w / 5w. Volume-based cooling lexical baseline contrasting a tiny cup against a huge pot; parent for `TH13g` and negated-target `TH13i`.

### TH13b (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `ice_crushed_vs_solid_block` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:4/4 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.

**Context2:** Eli sets an ice block on a warm tray and leaves it in one piece.

**Target1:** The ice melts rapidly.

**Target2:** The ice melts slowly.

Review: 16w / 15w; 4w / 4w. Same-mass surface-area scene holding total ice amount fixed while contrasting crushed chips against one solid cube; parent for `TH13h`.

### TH13c (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `gravy_plate_vs_mug` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Ana pours a ladle of hot gravy into a wide shallow plate. She leaves it to cool.

**Context2:** Ana pours a ladle of hot gravy into a tall narrow mug. She leaves it to cool.

**Target1:** The gravy cools down quickly.

**Target2:** The gravy cools down slowly.

Review: 17w / 17w; 5w / 5w. Two-sentence same-portion liquid surface-area scene holding volume fixed at one ladle; parent for past-tense `TH13j`.

### TH13d (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `radiator_tiny_room_vs_hall` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`gas`)

**Context1:** Set to steady heat, a warm radiator runs inside a tiny cold room.

**Context2:** Set to steady heat, a warm radiator runs inside a huge cold hall.

**Target1:** The air inside warms up quickly.

**Target2:** The air inside warms up slowly.

Review: 13w / 13w; 6w / 6w. Fronted-modifier gas-volume heating scene contrasting a tiny room against a huge hall under identical steady heat input.

### TH13e (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `milk_pots_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.

**Context2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.

**Target1:** The tan pot boils first.

**Target2:** The gray pot boils first.

Review: 20w / 20w; 5w / 5w. Only the amount of milk differs between pots heated over equal flames.

### TH13f (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `milk_pots_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`liquid` | matched=`TH13e` | parent=`TH13e`)

**Context1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.

**Context2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.

**Target1:** The gray pot boils later.

**Target2:** The tan pot boils later.

Review: 20w / 20w; 5w / 5w. Converse of `TH13e`. The pot with more milk boils later.

### TH13g (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH13a` | parent=`TH13a`)

**Context1:** A small mug of steaming broth rests in a chilly kitchen.

**Context2:** A large kettle of steaming broth rests in a chilly kitchen.

**Target1:** The broth cools down quickly.

**Target2:** The broth cools down slowly.

Review: 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH13a` (`tiny cup/huge pot ... hot ... sits ... cool` ↔ `small mug/large kettle ... steaming ... rests ... chilly`), holding targets fixed.

### TH13h (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `ice_crushed_vs_solid_block` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH13b` | parent=`TH13b`)

**Context1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.

**Context2:** Eli sets an ice block on a warm tray and leaves it in one piece.

**Target1:** The ice absorbs heat from the tray rapidly.

**Target2:** The ice absorbs heat from the tray slowly.

Review: 16w / 15w; 8w / 8w. Matched target-synonym twin of `TH13b`, pairing everyday melting speed with explicit heat-absorption rate phrasing.

### TH13i (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `broth_cup_vs_pot` | design=`volume_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`liquid` | matched=`TH13a` | parent=`TH13a`)

**Context1:** A tiny cup of hot broth sits in a cool kitchen.

**Context2:** A huge pot of hot broth sits in a cool kitchen.

**Target1:** The broth does not cool slowly.

**Target2:** The broth does not cool quickly.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `TH13a`, holding contexts fixed with zero negation in the contexts.

### TH13j (skill=`thermal_rates_and_capacity` | sub=`volume_and_surface_area` | `gravy_plate_vs_mug` | design=`surface_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH13c` | parent=`TH13c`)

**Context1:** Ana poured a ladle of hot gravy into a wide shallow plate. She left it to cool.

**Context2:** Ana poured a ladle of hot gravy into a tall narrow mug. She left it to cool.

**Target1:** The gravy cooled down quickly.

**Target2:** The gravy cooled down slowly.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `TH13c`.

### TH14a (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:8/8 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Over a steady stove flame, a pot of cool broth heats to a boil quickly.

**Context2:** Over a steady stove flame, a pot of cool broth heats to a boil slowly.

**Target1:** The pot holds a small amount of broth.

**Target2:** The pot holds a large amount of broth.

Review: 15w / 15w; 8w / 8w. Fronted-modifier reverse volume diagnostic inferring portion size from heating speed under a steady flame; parent for past-tense `TH14h`.

### TH14b (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.

**Context2:** Left outdoors on a flat plate, a solid butter pat melts slowly.

**Target1:** The outdoor air is very hot.

**Target2:** The outdoor air is mildly warm.

Review: 12w / 12w; 6w / 6w. Fronted-modifier reverse temperature-gap diagnostic inferring very hot vs. mildly warm air from rapid vs. slow melting; parent for `TH14g`.

### TH14c (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `ice_portion_shape_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Ben sets a measured portion of ice on a warm counter. It melts down rapidly.

**Context2:** Ben sets a measured portion of ice on a warm counter. It melts down slowly.

**Target1:** The ice is crushed into small pieces.

**Target2:** The ice is one solid block.

Review: 15w / 15w; 7w / 6w. Two-sentence reverse surface-area diagnostic holding total ice portion fixed and inferring crushed pieces vs. one solid block from melt speed.

### TH14d (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | medium=`liquid`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.

**Target1:** Leo's bowl holds less soup.

**Target2:** Maya's bowl holds less soup.

Review: 18w / 18w; 5w / 5w. Exact word-bag colon swap reverse diagnostic querying the second-mentioned faster-cooling bowl that holds less soup.

### TH14e (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`clause_order` | clause_order=`primary_first` | medium=`liquid` | matched=`TH14d` | parent=`TH14d`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools fast, Maya's cools slowly.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools fast, Leo's cools slowly.

**Target1:** Leo's bowl holds less soup.

**Target2:** Maya's bowl holds less soup.

Review: 18w / 18w; 5w / 5w. Matched clause-order twin of `TH14d`, preserving exact word bag while naming the queried smaller bowl first.

### TH14f (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | medium=`liquid` | matched=`TH14d` | parent=`TH14d`)

**Context1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.

**Context2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.

**Target1:** Maya's bowl holds more soup.

**Target2:** Leo's bowl holds more soup.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `TH14d`, querying the slower-cooling bowl that holds more soup on identical contexts.

### TH14g (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH14b` | parent=`TH14b`)

**Context1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.

**Context2:** Left outdoors on a flat plate, a solid butter pat melts slowly.

**Target1:** The outdoor air is not mildly warm.

**Target2:** The outdoor air is not very hot.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `TH14b`, holding contexts fixed with zero negation in the contexts.

### TH14h (skill=`thermal_rates_and_capacity` | sub=`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:8/8 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH14a` | parent=`TH14a`)

**Context1:** Over a steady stove flame, a pot of cool broth heated to a boil quickly.

**Context2:** Over a steady stove flame, a pot of cool broth heated to a boil slowly.

**Target1:** The pot held a small amount of broth.

**Target2:** The pot held a large amount of broth.

Review: 15w / 15w; 8w / 8w. Matched past-tense twin of `TH14a`.

### TH15a (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH15b`)

**Context1:** Two equally hot matching jugs sit in cold air; the green sits under a blanket and the yellow sits exposed.

**Context2:** Two equally hot matching jugs sit in cold air; the yellow sits under a blanket and the green sits exposed.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Aligned-cue baseline paired with `TH15b` on identical targets where wrapping a hot jug keeps it warmer in cold air; 2×2 grid cell (aligned, warmer first).

### TH15b (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH15a`)

**Context1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.

**Context2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. A blanket slows warming in warm air. Compare the exposed jug and the insulated jug after a few minutes.

### TH15c (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`solid`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** The ice block melts slowly.

**Target2:** The ice block melts quickly.

Review: 15w / 14w; 5w / 5w. Single-object conflicting dissociation defeating `winter coat → warms/melts`; parent for `TH15h` and `TH15i`.

### TH15d (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`liquid`)

**Context1:** Leo pours iced cider into a sealed insulated flask. He sets it in a hot room.

**Context2:** Leo pours iced cider into an open drink cup. He sets it in a hot room.

**Target1:** The cider gains warmth slowly.

**Target2:** The cider gains warmth quickly.

Review: 16w / 16w; 5w / 5w. Two-sentence conflicting dissociation showing a sealed insulated flask keeps a cold drink cold in hot air; parent for past-tense `TH15j`.

### TH15e (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH15a, TH15f` | parent=`TH15a`)

**Context1:** Two equally hot matching jugs sit in cold air; the yellow sits exposed and the green sits under a blanket.

**Context2:** Two equally hot matching jugs sit in cold air; the green sits exposed and the yellow sits under a blanket.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Strict mention-order twin of aligned `TH15a`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (aligned, warmer second).

### TH15f (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH15b, TH15e` | parent=`TH15b`)

**Context1:** Two equally cold matching jugs sit in warm air; the yellow sits under a blanket and the green sits exposed.

**Context2:** Two equally cold matching jugs sit in warm air; the green sits under a blanket and the yellow sits exposed.

**Target1:** The green jug is warmer after a few minutes.

**Target2:** The yellow jug is warmer after a few minutes.

Review: 20w / 20w; 9w / 9w. Strict mention-order twin of conflicting `TH15b`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (conflicting, warmer second).

### TH15g (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:20/20, T:9/9 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | medium=`liquid` | matched=`TH15b` | parent=`TH15b`)

**Context1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.

**Context2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.

**Target1:** The yellow jug is colder after a few minutes.

**Target2:** The green jug is colder after a few minutes.

Review: 20w / 20w; 9w / 9w. Matched `target_polarity` twin of conflicting `TH15b`, querying the blanket-wrapped icy jug that stays colder on identical contexts.

### TH15h (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:7/7 | control=`target_form` | target_form=`negated` | medium=`solid` | matched=`TH15c` | parent=`TH15c`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** The ice block does not melt quickly.

**Target2:** The ice block does not melt slowly.

Review: 15w / 14w; 7w / 7w. Matched negated-target twin of `TH15c`, holding contexts fixed with zero negation in the contexts.

### TH15i (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | medium=`solid` | matched=`TH15c` | parent=`TH15c`)

**Context1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.

**Context2:** Nora leaves a frozen ice block out in the open on a warm porch.

**Target1:** Heat flows slowly into the ice block.

**Target2:** Heat flows quickly into the ice block.

Review: 15w / 14w; 7w / 7w. Matched target-synonym twin of `TH15c`, pairing everyday melt speed with explicit heat-flow rate phrasing.

### TH15j (skill=`thermal_dissociation` | sub=`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | medium=`liquid` | matched=`TH15d` | parent=`TH15d`)

**Context1:** Leo poured iced cider into a sealed insulated flask. He set it in a hot room.

**Context2:** Leo poured iced cider into an open drink cup. He set it in a hot room.

**Target1:** The cider gained warmth slowly.

**Target2:** The cider gained warmth quickly.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `TH15d`.

### TH16a (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_bath_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH16b`)

**Context1:** Two lukewarm spoons sit in bowls; the tan sits in icy broth and the gray sits in scalding broth.

**Context2:** Two lukewarm spoons sit in bowls; the gray sits in icy broth and the tan sits in scalding broth.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH16b` on identical targets where the spoon paired with `icy` cools down.

### TH16b (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH16a`)

**Context1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.

**Context2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 17w / 17w; 5w / 5w. Conflicting-cue twin of `TH16a` on identical targets; inside the same lukewarm broth, the scalding spoon cools down while the icy spoon warms up.

### TH16c (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline` | medium=`liquid`)

**Context1:** Sam dips a scalding hot ladle into a pot of lukewarm broth.

**Context2:** Sam dips an icy cold ladle into a pot of lukewarm broth.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 12w / 12w; 7w / 7w. Single-object relative-temperature dissociation showing the exact same lukewarm broth cools a scalding ladle and warms an icy ladle; parent for `TH16e` and `TH16g`.

### TH16d (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A steaming hot muffin sits in mild room air for hours.

**Context2:** A frozen cold muffin sits in mild room air for hours.

**Target1:** The muffin cools down to match the air.

**Target2:** The muffin warms up to match the air.

Review: 11w / 11w; 8w / 8w. Equilibrium-convergence dissociation in mild room air with inverted temperature cues (`hot → cools`, `cold → warms`); parent for past-tense `TH16h`.

### TH16e (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | medium=`liquid` | matched=`TH16c` | parent=`TH16c`)

**Context1:** A scalding hot ladle is dipped into a pot of lukewarm broth by Sam.

**Context2:** An icy cold ladle is dipped into a pot of lukewarm broth by Sam.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH16c`, holding targets fixed.

### TH16f (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | medium=`liquid` | matched=`TH16b` | parent=`TH16b`)

**Context1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.

**Context2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.

**Target1:** The gray spoon warms up.

**Target2:** The tan spoon warms up.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `TH16b`, querying the icy spoon that warms up in lukewarm broth on identical contexts.

### TH16g (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH16c` | parent=`TH16c`)

**Context1:** Sam lowers a boiling hot ladle into a pan of tepid broth.

**Context2:** Sam lowers a freezing cold ladle into a pan of tepid broth.

**Target1:** The ladle cools down in the broth.

**Target2:** The ladle warms up in the broth.

Review: 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH16c` (`dips ... scalding/icy ... pot ... lukewarm` ↔ `lowers ... boiling/freezing ... pan ... tepid`), holding targets fixed.

### TH16h (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | design=`temperature_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | control=`tense` | tense=`past` | medium=`gas` | matched=`TH16d` | parent=`TH16d`)

**Context1:** A steaming hot muffin sat in mild room air for hours.

**Context2:** A frozen cold muffin sat in mild room air for hours.

**Target1:** The muffin cooled down to match the air.

**Target2:** The muffin warmed up to match the air.

Review: 11w / 11w; 8w / 8w. Matched past-tense twin of `TH16d`.

### TH16i (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_bath_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH16a, TH16j` | parent=`TH16a`)

**Context1:** Two lukewarm spoons sit in bowls; the gray sits in scalding broth and the tan sits in icy broth.

**Context2:** Two lukewarm spoons sit in bowls; the tan sits in scalding broth and the gray sits in icy broth.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH16a`. Both targets stay fixed.

### TH16j (skill=`thermal_dissociation` | sub=`relative_temperature_direction` | `spoons_lukewarm_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH16b, TH16i` | parent=`TH16b`)

**Context1:** Two spoons sit in lukewarm broth; the gray spoon is icy and the tan spoon is scalding.

**Context2:** Two spoons sit in lukewarm broth; the tan spoon is icy and the gray spoon is scalding.

**Target1:** The tan spoon cools down.

**Target2:** The gray spoon cools down.

Review: 17w / 17w; 5w / 5w. Mention-order counterpart of `TH16b`. Both targets stay fixed.

### TH17a (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`aligned` | medium=`liquid` | grid=`TH17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TH17b`)

**Context1:** Over separate ice sheets, Maya pours a bucket of boiling broth and Eli pours a drop of warm broth.

**Context2:** Over separate ice sheets, Eli pours a bucket of boiling broth and Maya pours a drop of warm broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH17b` on identical targets where both large volume and boiling temperature favor the same pour.

### TH17b (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TH17a`)

**Context1:** Over separate ice sheets, Maya pours a bucket of warm broth and Eli pours a drop of boiling broth.

**Context2:** Over separate ice sheets, Eli pours a bucket of warm broth and Maya pours a drop of boiling broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Conflicting-cue twin of `TH17a` on identical targets; a bucket of warm broth holds far more thermal energy and melts more ice than a boiling drop.

### TH17c (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`liquid`)

**Context1:** Ben pours a full pitcher of warm cider onto a pile of snow.

**Context2:** Ben pours a tiny spoonful of boiling cider onto a pile of snow.

**Target1:** A large amount of snow melts.

**Target2:** A tiny bit of snow melts.

Review: 13w / 13w; 6w / 6w. Single-actor conflicting dissociation contrasting a full warm pitcher against a tiny boiling spoonful on snow; parent for `TH17e`.

### TH17d (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | tier=`simple_baseline` | cue_alignment=`conflicting` | medium=`gas`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The air inside the box warms up noticeably.

**Target2:** The air inside the box stays nearly cold.

Review: 18w / 18w; 8w / 8w. Compare a large warm stone with a grain-sized scalding stone after several minutes in a closed box.

### TH17e (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`liquid` | matched=`TH17c` | parent=`TH17c`)

**Context1:** Ben tips a big jug of warm cider onto a heap of snow.

**Context2:** Ben tips a small drop of scalding cider onto a heap of snow.

**Target1:** A large amount of snow melts.

**Target2:** A tiny bit of snow melts.

Review: 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `TH17c` (`pours ... full pitcher/tiny spoonful ... boiling ... pile` ↔ `tips ... big jug/small drop ... scalding ... heap`), holding targets fixed.

### TH17f (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | medium=`gas` | matched=`TH17d` | parent=`TH17d`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The stone releases substantial thermal energy into the air.

**Target2:** The stone releases minimal thermal energy into the air.

Review: 18w / 18w; 9w / 9w. Matched target-synonym twin of `TH17d`, pairing everyday air warming with explicit thermal-energy release phrasing.

### TH17g (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | design=`amount_temp_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_form` | target_form=`negated` | medium=`gas` | matched=`TH17d` | parent=`TH17d`)

**Context1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.

**Context2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.

**Target1:** The air inside the box does not stay cold.

**Target2:** The air inside the box does not warm much.

Review: 18w / 18w; 9w / 9w. Matched negated-target twin of `TH17d`, holding contexts fixed with zero negation in the contexts.

### TH17h (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | medium=`liquid` | grid=`TH17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TH17a, TH17i` | parent=`TH17a`)

**Context1:** Over separate ice sheets, Eli pours a drop of warm broth and Maya pours a bucket of boiling broth.

**Context2:** Over separate ice sheets, Maya pours a drop of warm broth and Eli pours a bucket of boiling broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17a`. Both targets stay fixed.

### TH17i (skill=`thermal_dissociation` | sub=`amount_vs_temperature` | `broth_pours_ice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | medium=`liquid` | grid=`TH17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TH17b, TH17h` | parent=`TH17b`)

**Context1:** Over separate ice sheets, Eli pours a drop of boiling broth and Maya pours a bucket of warm broth.

**Context2:** Over separate ice sheets, Maya pours a drop of boiling broth and Eli pours a bucket of warm broth.

**Target1:** Maya's pour melts more ice.

**Target2:** Eli's pour melts more ice.

Review: 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17b`. Both targets stay fixed.

## Family: `attraction_and_repulsion` (64 scenes, 133 pairs)

### AR01a (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The magnets pull together.

**Target2:** The magnets push apart.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word orientation contrast (`opposite` ↔ `matching`); parent for `AR01f`, `AR01g`, and `AR01h`.

### AR01b (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `wand_magnets_color_ends` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's blue end.

**Context2:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's red end.

**Target1:** The two magnets snap together.

**Target2:** The two magnets slide apart.

Review: 18w / 18w; 5w / 5w. Color-coded identical wand magnets testing opposite vs. matching ends without using the words `opposite` or `matching`.

### AR01c (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `ring_magnets_pencil_stack` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Stacked on a pencil, two ring magnets have opposite sides facing.

**Context2:** Stacked on a pencil, two ring magnets have matching sides facing.

**Target1:** The top ring drops onto the other.

**Target2:** The top ring floats above the other.

Review: 11w / 11w; 7w / 7w. Fronted-modifier stacked ring-magnet scene contrasting clicking down against floating above.

### AR01d (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnet pairs sit apart; the green pair faces matching ends and the yellow pair faces opposite ends.

**Context2:** Two magnet pairs sit apart; the yellow pair faces matching ends and the green pair faces opposite ends.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned magnet pair with opposite ends facing.

### AR01e (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`magnetic` | matched=`AR01d` | parent=`AR01d`)

**Context1:** Two magnet pairs sit apart; the yellow pair faces opposite ends and the green pair faces matching ends.

**Context2:** Two magnet pairs sit apart; the green pair faces opposite ends and the yellow pair faces matching ends.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `AR01d`, preserving every word while naming the queried attracting pair first.

### AR01f (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya moves the unlike ends of two bar magnets near each other.

**Context2:** Maya moves the identical ends of two bar magnets near each other.

**Target1:** The magnets pull together.

**Target2:** The magnets push apart.

Review: 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR01a` (`brings ... opposite/matching ... close together` ↔ `moves ... unlike/identical ... near each other`), holding targets fixed.

### AR01g (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The two magnets attract each other.

**Target2:** The two magnets repel each other.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `AR01a`, pairing everyday `pull together`/`push apart` phrasing with explicit `attract`/`repel` phrasing.

### AR01h (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The magnets do not push apart.

**Target2:** The magnets do not pull together.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `AR01a`, holding contexts fixed with zero negation in the contexts.

### AR02a (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_turn_around` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Two disc magnets push each other apart. Nora turns one magnet around.

**Context2:** Two disc magnets pull each other together. Nora turns one magnet around.

**Target1:** The magnets now pull together.

**Target2:** The magnets now push apart.

Review: 12w / 12w; 5w / 5w. Two-sentence single-flip lexical baseline with inverted context-target verbs defeating lexical echo; active-voice parent for `AR02e`.

### AR02b (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging magnet faces a nearby magnet with matching ends.

**Context2:** A hanging magnet faces a nearby magnet with opposite ends.

**Target1:** The hanging magnet initially swings away from it.

**Target2:** The hanging magnet initially swings toward it.

Review: 10w / 10w; 8w / 7w. Compare the initial swing toward or away from the nearby magnet.

### AR02c (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `train_cars_flip_rear` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Two magnetic train cars keep pushing away when lined up. Ana flips the rear car around and realigns them.

**Context2:** Two magnetic train cars snap cleanly together when lined up. Ana flips the rear car around and realigns them.

**Target1:** The train cars now click together.

**Target2:** The train cars now push apart.

Review: 19w / 19w; 6w / 6w. Two-sentence everyday magnetic toy-train flip scene; parent for past-tense `AR02h`.

### AR02d (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.

**Context2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.

**Target1:** The white magnet now sticks.

**Target2:** The black magnet now sticks.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap isolating which repelling disc magnet was flipped to attract.

### AR02e (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_turn_around` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR02a` | parent=`AR02a`)

**Context1:** Two disc magnets push each other apart. One magnet is turned around by Nora.

**Context2:** Two disc magnets pull each other together. One magnet is turned around by Nora.

**Target1:** The magnets now pull together.

**Target2:** The magnets now push apart.

Review: 14w / 14w; 5w / 5w. Matched passive-voice twin of `AR02a`, holding targets fixed.

### AR02f (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR02d` | parent=`AR02d`)

**Context1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.

**Context2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.

**Target1:** The black magnet still pushes away.

**Target2:** The white magnet still pushes away.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `AR02d`, querying the unflipped magnet that keeps pushing away on identical contexts.

### AR02g (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR02b` | parent=`AR02b`)

**Context1:** A suspended magnet faces a close magnet with identical ends.

**Context2:** A suspended magnet faces a close magnet with different ends.

**Target1:** The hanging magnet initially swings away from it.

**Target2:** The hanging magnet initially swings toward it.

Review: 10w / 10w; 8w / 7w. Matched context-wording synonym twin of `AR02b` (`hanging ... nearby ... matching/opposite` ↔ `suspended ... close ... identical/different`), holding targets fixed.

### AR02h (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `train_cars_flip_rear` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR02c` | parent=`AR02c`)

**Context1:** Two magnetic train cars kept pushing away when lined up. Ana flipped the rear car around and realigned them.

**Context2:** Two magnetic train cars snapped cleanly together when lined up. Ana flipped the rear car around and realigned them.

**Target1:** The train cars then clicked together.

**Target2:** The train cars then pushed apart.

Review: 19w / 19w; 6w / 6w. Matched past-tense twin of `AR02c`.

### AR03a (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `button_magnets_table_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Held close on a table, two loose button magnets snap tightly together.

**Context2:** Held close on a table, two loose button magnets shove straight apart.

**Target1:** The facing ends are opposite.

**Target2:** The facing ends are matching.

Review: 12w / 12w; 5w / 5w. Fronted-modifier reverse orientation diagnostic with zero orientation words in context; paired with explicit `magnetic poles` wording in `AR03h`.

### AR03b (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `train_color_end_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train pulls closer.

**Context2:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train rolls away.

**Target1:** The train's front end is blue.

**Target2:** The train's front end is red.

Review: 19w / 19w; 6w / 6w. Two-sentence reverse color-coded orientation diagnostic inferring the toy train's facing end from pulling closer vs. rolling away.

### AR03c (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Stacked on a pencil, a ring magnet floats above another ring magnet.

**Context2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.

**Target1:** The facing sides are matching.

**Target2:** The facing sides are opposite.

Review: 12w / 12w; 5w / 5w. Fronted-modifier reverse ring-magnet diagnostic inferring matching vs. opposite facing sides from hovering vs. dropping; parent for `AR03i`.

### AR03d (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging magnetic wand initially swings toward a button magnet on the shelf.

**Context2:** A hanging magnetic wand initially swings away from a button magnet on the shelf.

**Target1:** Opposite ends face each other.

**Target2:** Matching ends face each other.

Review: 13w / 14w; 5w / 5w. Infer the facing poles from the initial direction of the swing.

### AR03e (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.

**Context2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.

**Target1:** The tan block faces an opposite end.

**Target2:** The gray block faces an opposite end.

Review: 15w / 15w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which block faces an opposite end from snapping in vs. pushing back.

### AR03f (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | force_type=`magnetic` | matched=`AR03e` | parent=`AR03e`)

**Context1:** Two magnetic blocks near a wall clasp: the gray pushes back, the tan snaps in.

**Context2:** Two magnetic blocks near a wall clasp: the tan pushes back, the gray snaps in.

**Target1:** The tan block faces an opposite end.

**Target2:** The gray block faces an opposite end.

Review: 15w / 15w; 7w / 7w. Matched clause-order twin of `AR03e`, preserving exact word bag while naming the queried snapping block second.

### AR03g (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR03e` | parent=`AR03e`)

**Context1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.

**Context2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.

**Target1:** The gray block faces a matching end.

**Target2:** The tan block faces a matching end.

Review: 15w / 15w; 7w / 7w. Matched `target_polarity` twin of `AR03e`, querying the repelled block facing a matching end on identical contexts.

### AR03h (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `button_magnets_table_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR03a` | parent=`AR03a`)

**Context1:** Held close on a table, two loose button magnets snap tightly together.

**Context2:** Held close on a table, two loose button magnets shove straight apart.

**Target1:** Opposite magnetic poles face each other.

**Target2:** Like magnetic poles face each other.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `AR03a`, pairing everyday `facing ends` phrasing with explicit `magnetic poles` phrasing.

### AR03i (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR03c` | parent=`AR03c`)

**Context1:** Stacked on a pencil, a ring magnet floats above another ring magnet.

**Context2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.

**Target1:** The facing sides are not opposite.

**Target2:** The facing sides are not matching.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `AR03c`, holding contexts fixed with zero negation in the contexts.

### AR03j (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR03d` | parent=`AR03d`)

**Context1:** A hanging magnetic wand initially swung toward a button magnet on the shelf.

**Context2:** A hanging magnetic wand initially swung away from a button magnet on the shelf.

**Target1:** Opposite ends faced each other.

**Target2:** Matching ends faced each other.

Review: 13w / 14w; 5w / 5w. Matched past-tense twin of `AR03d`.

### AR04a (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloon_wool_wall_cling` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:6/6 | tier=`lexical_baseline` | force_type=`electrostatic`)

**Context1:** After rubbing a balloon on wool, Maya presses it against a wall and lets go.

**Context2:** Holding a fresh neutral balloon, Maya presses it against a wall and lets go.

**Target1:** The balloon clings to the wall.

**Target2:** The balloon drops to the floor.

Review: 15w / 14w; 6w / 6w. Fronted-modifier static-cling lexical baseline contrasting wool-rubbed vs. neutral balloon; active-voice parent for `AR04f`.

### AR04b (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `comb_hair_paper_scraps` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/12, T:8/8 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Leo rubs a plastic comb through dry hair, then holds it over paper scraps.

**Context2:** Leo holds a plastic comb over paper scraps without rubbing it first.

**Target1:** The paper scraps jump up to the comb.

**Target2:** The paper scraps stay flat on the table.

Review: 14w / 12w; 8w / 8w. Everyday comb-and-paper static scene using natural negative phrasing (`without rubbing it first`); parent for past-tense `AR04h`.

### AR04c (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `spoon_wool_paper_confetti` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/15, T:6/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Nora rubs a plastic spoon on wool and holds it over paper confetti.

**Context2:** Nora takes a clean neutral spoon off the counter and holds it over paper confetti.

**Target1:** The confetti jumps onto the spoon.

**Target2:** The confetti stays still below.

Review: 13w / 15w; 6w / 5w. Everyday kitchen static scene contrasting a wool-rubbed spoon against a neutral spoon over paper confetti; parent for `AR04g`.

### AR04d (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloons_rub_neutral_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.

**Context2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.

**Target1:** The red balloon lifts paper scraps.

**Target2:** The blue balloon lifts paper scraps.

Review: 17w / 17w; 6w / 6w. Semicolon exact word-bag swap isolating which balloon was charged by rubbing on wool.

### AR04e (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloons_rub_neutral_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR04d` | parent=`AR04d`)

**Context1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.

**Context2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.

**Target1:** The blue balloon leaves paper scraps flat.

**Target2:** The red balloon leaves paper scraps flat.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `AR04d`, querying the neutral balloon that leaves paper scraps flat on identical contexts.

### AR04f (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloon_wool_wall_cling` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:6/6 | control=`context_voice` | context_voice=`passive` | force_type=`electrostatic` | matched=`AR04a` | parent=`AR04a`)

**Context1:** After being rubbed on wool, a balloon is pressed against a wall and released by Maya.

**Context2:** While completely neutral, a fresh balloon is pressed against a wall and released by Maya.

**Target1:** The balloon clings to the wall.

**Target2:** The balloon drops to the floor.

Review: 16w / 15w; 6w / 6w. Matched passive-voice twin of `AR04a`, holding targets fixed.

### AR04g (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `spoon_wool_paper_confetti` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR04c` | parent=`AR04c`)

**Context1:** Nora wipes a plastic spoon briskly on fleece and holds it above paper confetti.

**Context2:** Nora picks a fresh neutral spoon off the table and holds it above paper confetti.

**Target1:** The confetti jumps onto the spoon.

**Target2:** The confetti stays still below.

Review: 14w / 15w; 6w / 5w. Matched context-wording synonym twin of `AR04c` (`rubs ... wool / takes ... clean ... counter ... over` ↔ `wipes ... briskly on fleece / picks ... fresh ... table ... above`), holding targets fixed.

### AR04h (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `comb_hair_paper_scraps` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/12, T:8/8 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR04b` | parent=`AR04b`)

**Context1:** Leo rubbed a plastic comb through dry hair, then held it over paper scraps.

**Context2:** Leo held a plastic comb over paper scraps without rubbing it first.

**Target1:** The paper scraps jumped up to the comb.

**Target2:** The paper scraps stayed flat on the table.

Review: 14w / 12w; 8w / 8w. Matched past-tense twin of `AR04b`.

### AR05a (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:6/7 | tier=`lexical_baseline` | force_type=`electrostatic`)

**Context1:** Two hanging plastic strips carry opposite static charges close together.

**Context2:** Two hanging plastic strips carry matching static charges close together.

**Target1:** The strips swing toward each other.

**Target2:** The strips push away from each other.

Review: 10w / 10w; 6w / 7w. Electrostatic polarity lexical baseline with 1-word contrast (`opposite` ↔ `matching`); parent for `AR05f` and `AR05g`.

### AR05b (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloons_positive_vs_negative` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Hanging on strings, a positively charged balloon is released beside a negatively charged balloon.

**Context2:** Hanging on strings, a positively charged balloon is released beside another positively charged balloon.

**Target1:** The two balloons drift together.

**Target2:** The two balloons push apart.

Review: 14w / 14w; 5w / 5w. Fronted-modifier positive/negative charge-sign contrast on hanging balloons.

### AR05c (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:7/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Two hanging socks carry the same static charge near each other.

**Context2:** Two hanging socks carry opposite static charges near each other.

**Target1:** The socks push away from each other.

**Target2:** The socks cling tightly together.

Review: 11w / 10w; 7w / 5w. Everyday laundry static-charge contrast testing repulsion for same charge vs. clinging for opposite charges; parent for `AR05h`.

### AR05d (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloon pairs hang apart; the green pair has matching charges and the yellow pair has opposite charges.

**Context2:** Two balloon pairs hang apart; the yellow pair has matching charges and the green pair has opposite charges.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned balloon pair carrying opposite charges.

### AR05e (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`electrostatic` | matched=`AR05d` | parent=`AR05d`)

**Context1:** Two balloon pairs hang apart; the yellow pair has opposite charges and the green pair has matching charges.

**Context2:** Two balloon pairs hang apart; the green pair has opposite charges and the yellow pair has matching charges.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `AR05d`, preserving every word while naming the queried attracting pair first.

### AR05f (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR05a` | parent=`AR05a`)

**Context1:** Two suspended plastic strips hold unlike static charges near each other.

**Context2:** Two suspended plastic strips hold identical static charges near each other.

**Target1:** The strips swing toward each other.

**Target2:** The strips push away from each other.

Review: 11w / 11w; 6w / 7w. Matched context-wording synonym twin of `AR05a` (`hanging ... carry opposite/matching ... close together` ↔ `suspended ... hold unlike/identical ... near each other`), holding targets fixed.

### AR05g (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR05a` | parent=`AR05a`)

**Context1:** Two hanging plastic strips carry opposite static charges close together.

**Context2:** Two hanging plastic strips carry matching static charges close together.

**Target1:** The plastic strips attract each other.

**Target2:** The plastic strips repel each other.

Review: 10w / 10w; 6w / 6w. Matched target-synonym twin of `AR05a`, pairing everyday `swing toward`/`push away` phrasing with explicit `attract`/`repel` phrasing.

### AR05h (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR05c` | parent=`AR05c`)

**Context1:** Two hanging socks carry the same static charge near each other.

**Context2:** Two hanging socks carry opposite static charges near each other.

**Target1:** The socks do not cling together.

**Target2:** The socks do not push apart.

Review: 11w / 10w; 6w / 6w. Matched negated-target twin of `AR05c`, holding contexts fixed with zero negation in the contexts.

### AR06a (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloon_hair_lift_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Held right above dry hair, a rubber balloon makes strands lift straight up.

**Context2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.

**Target1:** The balloon is charged.

**Target2:** The balloon is neutral.

Review: 13w / 13w; 4w / 4w. Fronted-modifier reverse static-charge diagnostic inferring charged vs. neutral balloon directly from hair lifting; parent for `AR06i`.

### AR06b (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_swing_flare_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Two charged balloons released side by side on strings swing closely together.

**Context2:** Two charged balloons released side by side on strings flare wide apart.

**Target1:** The balloons hold opposite charges.

**Target2:** The balloons hold matching charges.

Review: 12w / 12w; 5w / 5w. Both balloons carry charge. Infer whether their charges match from the direction of motion.

### AR06c (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `laundry_sock_shirt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** A wool sock comes out of a laundry basket. It clings tightly to a dry shirt.

**Context2:** A wool sock comes out of a laundry basket. It slides right off a dry shirt.

**Target1:** The clothes carry static charge.

**Target2:** The clothes are electrically neutral.

Review: 16w / 16w; 5w / 5w. Two-sentence everyday laundry static-cling reverse diagnostic; parent for past-tense `AR06j`.

### AR06d (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `brushed_hair_fanning_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Eli brushes his hair on a dry day. The strands fan out and push apart.

**Context2:** Eli brushes his hair on a dry day. The strands lie flat and stay together.

**Target1:** The hair strands hold matching charges.

**Target2:** The hair strands are electrically neutral.

Review: 15w / 15w; 6w / 6w. Two-sentence everyday dry-hair repulsion diagnostic inferring matching static charges from strands fanning apart.

### AR06e (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloons press against a wall: the white sticks fast, the black falls down.

**Context2:** Two balloons press against a wall: the black sticks fast, the white falls down.

**Target1:** The white balloon carries a static charge.

**Target2:** The black balloon carries a static charge.

Review: 14w / 14w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which balloon is statically charged from clinging to the wall.

### AR06f (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | force_type=`electrostatic` | matched=`AR06e` | parent=`AR06e`)

**Context1:** Two balloons press against a wall: the black falls down, the white sticks fast.

**Context2:** Two balloons press against a wall: the white falls down, the black sticks fast.

**Target1:** The white balloon carries a static charge.

**Target2:** The black balloon carries a static charge.

Review: 14w / 14w; 7w / 7w. Matched clause-order twin of `AR06e`, preserving exact word bag while naming the queried clinging balloon second.

### AR06g (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR06e` | parent=`AR06e`)

**Context1:** Two balloons press against a wall: the white sticks fast, the black falls down.

**Context2:** Two balloons press against a wall: the black sticks fast, the white falls down.

**Target1:** The black balloon is electrically neutral.

**Target2:** The white balloon is electrically neutral.

Review: 14w / 14w; 6w / 6w. Matched `target_polarity` twin of `AR06e`, querying the falling neutral balloon on identical contexts.

### AR06h (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_swing_flare_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR06b` | parent=`AR06b`)

**Context1:** Two charged balloons released side by side on strings swing closely together.

**Context2:** Two charged balloons released side by side on strings flare wide apart.

**Target1:** Unlike electrical charges sit on the balloons.

**Target2:** Like electrical charges sit on the balloons.

Review: 12w / 12w; 7w / 7w. Matched target-synonym twin of `AR06b`, pairing everyday `opposite`/`matching charges` phrasing with explicit `unlike`/`like electrical charges` phrasing.

### AR06i (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloon_hair_lift_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR06a` | parent=`AR06a`)

**Context1:** Held right above dry hair, a rubber balloon makes strands lift straight up.

**Context2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.

**Target1:** The balloon is not neutral.

**Target2:** The balloon is not charged.

Review: 13w / 13w; 5w / 5w. Matched negated-target twin of `AR06a`, holding contexts fixed with zero negation in the contexts.

### AR06j (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `laundry_sock_shirt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR06c` | parent=`AR06c`)

**Context1:** A wool sock came out of a laundry basket. It clung tightly to a dry shirt.

**Context2:** A wool sock came out of a laundry basket. It slid right off a dry shirt.

**Target1:** The clothes carried static charge.

**Target2:** The clothes were electrically neutral.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `AR06c`.

### AR07a (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The paper clip snaps over.

**Target2:** The paper clip stays still.

Review: 12w / 12w; 5w / 5w. Plain everyday lexical baseline with 2-word distance swap (`close to` ↔ `far from`) and minimal object-first targets; parent for `AR07f`, `AR07g`, and `AR07h`.

### AR07b (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `comb_hair_paper_scraps_distance` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** After rubbing a plastic comb through dry hair, Leo keeps it close to tiny paper scraps.

**Context2:** After rubbing a plastic comb through dry hair, Leo keeps it far from tiny paper scraps.

**Target1:** The paper scraps jump up.

**Target2:** The paper scraps stay flat.

Review: 16w / 16w; 5w / 5w. Fronted-modifier electrostatic distance-falloff baseline with classic comb-and-paper-scraps scene and minimal 5-word targets.

### AR07c (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `repelling_magnets_distance` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Facing with matching ends on a table, two bar magnets sit close together.

**Context2:** Facing with matching ends on a table, two bar magnets sit far apart.

**Target1:** The magnets shove apart.

**Target2:** The magnets stay still.

Review: 13w / 13w; 4w / 4w. Fronted-modifier repulsion distance-falloff scene contrasting strong pushing at short range against stillness when far apart.

### AR07d (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `balloons_scraps_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two equally charged balloons hang over paper scraps; the green hangs far away and the yellow hangs close by.

**Context2:** Two equally charged balloons hang over paper scraps; the yellow hangs far away and the green hangs close by.

**Target1:** The yellow balloon lifts paper scraps.

**Target2:** The green balloon lifts paper scraps.

Review: 19w / 19w; 6w / 6w. Semicolon exact word-bag swap querying the second-mentioned charged balloon hanging close to paper scraps.

### AR07e (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `balloons_scraps_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`primary_first` | force_type=`electrostatic` | matched=`AR07d` | parent=`AR07d`)

**Context1:** Two equally charged balloons hang over paper scraps; the yellow hangs close by and the green hangs far away.

**Context2:** Two equally charged balloons hang over paper scraps; the green hangs close by and the yellow hangs far away.

**Target1:** The yellow balloon lifts paper scraps.

**Target2:** The green balloon lifts paper scraps.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `AR07d`, preserving every word while naming the queried close balloon first.

### AR07f (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya places a bar magnet right beside a loose steel paper clip.

**Context2:** Maya places a bar magnet well away from a loose steel paper clip.

**Target1:** The paper clip snaps over.

**Target2:** The paper clip stays still.

Review: 12w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR07a` (`sets ... close to/far from` ↔ `places ... right beside/well away from`), holding targets fixed.

### AR07g (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The magnetic attraction on the clip is strong.

**Target2:** The magnetic attraction on the clip is weak.

Review: 12w / 12w; 8w / 8w. Matched target-synonym twin of `AR07a`, pairing everyday `snaps over`/`stays still` phrasing with explicit `magnetic attraction` strength phrasing.

### AR07h (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The paper clip does not stay still.

**Target2:** The paper clip does not snap over.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `AR07a`, holding contexts fixed with zero negation in the contexts.

### AR08a (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `clip_paper_vs_thick_books` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** A steel clip rests on a thin sheet of paper. Nora begins sliding a magnet underneath.

**Context2:** A steel clip rests on a thick stack of books. Nora begins sliding a magnet underneath.

**Target1:** The steel clip slides along.

**Target2:** The steel clip stays still.

Review: 16w / 16w; 5w / 5w. Two-sentence thin-paper vs. thick-books barrier baseline with active `begins sliding` phrasing and minimal targets; active-voice parent for `AR08e`.

### AR08b (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging steel nail faces a magnet across a thin glass pane.

**Context2:** A hanging steel nail faces a magnet across a thick wooden block.

**Target1:** The nail swings closer.

**Target2:** The nail hangs still.

Review: 12w / 12w; 4w / 4w. Minimal thin-glass vs. thick-wood barrier contrast avoiding weight and surface-friction confounds; parent for `AR08g`.

### AR08c (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Without touching the paper scraps inside, Ana presses a charged balloon to a thin plastic cup.

**Context2:** Without touching the paper scraps inside, Ana presses a charged balloon to a thick wooden box.

**Target1:** The paper scraps jump inside.

**Target2:** The paper scraps stay still.

Review: 16w / 16w; 5w / 5w. Electrostatic thin-insulator vs. thick-box barrier scene using symmetric negative phrasing (`Without touching`); parent for past-tense `AR08h`.

### AR08d (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `boards_clips_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.

**Context2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.

**Target1:** The white board's clip slides.

**Target2:** The black board's clip slides.

Review: 19w / 19w; 5w / 5w. Semicolon exact word-bag swap isolating which board is thin enough for the magnet underneath to slide its steel clip; parent for `AR08f`.

### AR08e (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `clip_paper_vs_thick_books` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR08a` | parent=`AR08a`)

**Context1:** A steel clip rests on a thin sheet of paper. A magnet is slid underneath by Nora.

**Context2:** A steel clip rests on a thick stack of books. A magnet is slid underneath by Nora.

**Target1:** The steel clip slides along.

**Target2:** The steel clip stays still.

Review: 17w / 17w; 5w / 5w. Matched passive-voice twin of `AR08a`, holding targets fixed.

### AR08f (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `boards_clips_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR08d` | parent=`AR08d`)

**Context1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.

**Context2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.

**Target1:** The black board's clip stays still.

**Target2:** The white board's clip stays still.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `AR08d`, querying the thick-board clip that stays still on identical contexts.

### AR08g (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR08b` | parent=`AR08b`)

**Context1:** A suspended steel nail sits opposite a magnet across a slim glass sheet.

**Context2:** A suspended steel nail sits opposite a magnet across a bulky wooden slab.

**Target1:** The nail swings closer.

**Target2:** The nail hangs still.

Review: 13w / 13w; 4w / 4w. Matched context-wording synonym twin of `AR08b` (`hanging ... faces ... thin glass pane/thick wooden block` ↔ `suspended ... sits opposite ... slim glass sheet/bulky wooden slab`), holding targets fixed.

### AR08h (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR08c` | parent=`AR08c`)

**Context1:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thin plastic cup.

**Context2:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thick wooden box.

**Target1:** The paper scraps jumped inside.

**Target2:** The paper scraps stayed still.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `AR08c`.

### AR09a (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.

**Context2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.

**Target1:** The wooden board is thin.

**Target2:** The wooden board is thick.

Review: 16w / 16w; 5w / 5w. Single-sentence comma-clause reverse barrier-thickness diagnostic holding material fixed with zero thickness or distance cues in the context; parent for `AR09i`.

### AR09b (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.

**Context2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.

**Target1:** The balloon is close to the hair.

**Target2:** The balloon is far from the hair.

Review: 14w / 14w; 7w / 7w. Reverse electrostatic proximity diagnostic using `lifts`; specifying `freshly charged` isolates distance rather than charge state, with zero distance cues in the context; paired with explicit `electrostatic range` wording in `AR09h`.

### AR09c (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `bar_magnets_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Set on a table with opposite ends facing, two bar magnets snap straight together.

**Context2:** Set on a table with opposite ends facing, two bar magnets stay completely still.

**Target1:** The magnets started close by.

**Target2:** The magnets started far apart.

Review: 14w / 14w; 5w / 5w. Fronted-modifier reverse magnetic-proximity diagnostic; fixing `opposite ends facing` isolates distance rather than orientation, with zero distance cues or `together` echo.

### AR09d (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it swings over.

**Context2:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it hangs still.

**Target1:** The plastic divider is thin.

**Target2:** The plastic divider is thick.

Review: 17w / 17w; 5w / 5w. Reverse plastic-divider thickness diagnostic using a comma clause and zero thickness cues in context; parent for past-tense `AR09j`.

### AR09e (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.

**Context2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.

**Target1:** The tan comb is closer.

**Target2:** The gray comb is closer.

Review: 17w / 17w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which charged comb is closer to the paper scraps; parent for `AR09f` and `AR09g`.

### AR09f (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | force_type=`electrostatic` | matched=`AR09e` | parent=`AR09e`)

**Context1:** Two equally charged combs over paper scraps: the gray leaves scraps flat, the tan lifts scraps up.

**Context2:** Two equally charged combs over paper scraps: the tan leaves scraps flat, the gray lifts scraps up.

**Target1:** The tan comb is closer.

**Target2:** The gray comb is closer.

Review: 17w / 17w; 5w / 5w. Matched clause-order twin of `AR09e`, preserving exact word bag while naming the queried closer comb second.

### AR09g (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR09e` | parent=`AR09e`)

**Context1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.

**Context2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.

**Target1:** The gray comb is farther.

**Target2:** The tan comb is farther.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR09e`, querying the farther comb that leaves scraps flat on identical contexts.

### AR09h (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR09b` | parent=`AR09b`)

**Context1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.

**Context2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.

**Target1:** The balloon sits within electrostatic range.

**Target2:** The balloon sits outside electrostatic range.

Review: 14w / 14w; 6w / 6w. Matched target-synonym twin of `AR09b`, pairing everyday `close to`/`far from` phrasing with explicit `electrostatic range` phrasing.

### AR09i (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR09a` | parent=`AR09a`)

**Context1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.

**Context2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.

**Target1:** The wooden board is not thick.

**Target2:** The wooden board is not thin.

Review: 16w / 16w; 6w / 6w. Matched negated-target twin of `AR09a`, holding contexts fixed with zero negation in the contexts.

### AR09j (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR09d` | parent=`AR09d`)

**Context1:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it swung over.

**Context2:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it hung still.

**Target1:** The plastic divider was thin.

**Target2:** The plastic divider was thick.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `AR09d`.

### AR10a (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya brings a bar magnet close to a small steel clip.

**Context2:** Maya brings a bar magnet close to a small plastic clip.

**Target1:** The clip snaps over.

**Target2:** The clip stays still.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word material contrast (`steel` ↔ `plastic`) and shared noun `clip`; active-voice parent for `AR10f` and `AR10h`.

### AR10b (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | design=`object_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Leo sweeps a wand magnet right over an iron nail on a desk.

**Context2:** Leo sweeps a wand magnet right over a wooden stick on a desk.

**Target1:** The magnet lifts it up.

**Target2:** The magnet leaves it behind.

Review: 13w / 13w; 5w / 5w. Everyday `iron nail` vs. `wooden stick` baseline using neutral pronoun `it` in targets to prevent lexical matching; parent for `AR10g`.

### AR10c (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `marble_steel_vs_glass_deflect` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Eli rolls a steel marble slowly past a strong disc magnet on a table.

**Context2:** Eli rolls a glass marble slowly past a strong disc magnet on a table.

**Target1:** The marble curves toward the magnet.

**Target2:** The marble rolls straight past.

Review: 14w / 14w; 6w / 5w. Rolling-deflection scene contrasting `steel` vs. `glass` marble with shared noun `marble`.

### AR10d (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two buttons rest near a magnet; the green is plastic and the yellow is steel.

**Context2:** Two buttons rest near a magnet; the yellow is plastic and the green is steel.

**Target1:** The yellow button snaps over.

**Target2:** The green button snaps over.

Review: 15w / 15w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned steel button; parent for `AR10e`.

### AR10e (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`magnetic` | matched=`AR10d` | parent=`AR10d`)

**Context1:** Two buttons rest near a magnet; the yellow is steel and the green is plastic.

**Context2:** Two buttons rest near a magnet; the green is steel and the yellow is plastic.

**Target1:** The yellow button snaps over.

**Target2:** The green button snaps over.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `AR10d`, preserving every word while naming the queried steel button first.

### AR10f (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR10a` | parent=`AR10a`)

**Context1:** A bar magnet is brought close to a small steel clip by Maya.

**Context2:** A bar magnet is brought close to a small plastic clip by Maya.

**Target1:** The clip snaps over.

**Target2:** The clip stays still.

Review: 13w / 13w; 4w / 4w. Matched passive-voice twin of `AR10a`, holding targets fixed.

### AR10g (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | design=`object_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR10b` | parent=`AR10b`)

**Context1:** Leo glides a wand magnet directly above an iron nail on a table.

**Context2:** Leo glides a wand magnet directly above a wooden stick on a table.

**Target1:** The magnet lifts it up.

**Target2:** The magnet leaves it behind.

Review: 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR10b` (`sweeps ... right over ... desk` ↔ `glides ... directly above ... table`), holding targets fixed.

### AR10h (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR10a` | parent=`AR10a`)

**Context1:** Maya brings a bar magnet close to a small steel clip.

**Context2:** Maya brings a bar magnet close to a small plastic clip.

**Target1:** The clip does not stay still.

**Target2:** The clip does not snap over.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `AR10a`, holding contexts fixed with zero negation in the contexts.

### AR11a (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** A bar magnet hangs on a string right beside a heavy steel door.

**Context2:** A bar magnet hangs on a string right beside a heavy wooden door.

**Target1:** The magnet swings toward the door.

**Target2:** The magnet hangs straight down.

Review: 13w / 13w; 6w / 5w. Everyday fixed-partner reciprocity baseline showing an unmagnetized heavy steel door pulls a free hanging magnet toward it; parent for `AR11e`.

### AR11b (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `boats_magnet_steel_vs_wood_bar` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Two light toy boats float close on calm water; one carries a magnet, the other a steel bar.

**Context2:** Two light toy boats float close on calm water; one carries a magnet, the other a wooden bar.

**Target1:** Both boats move toward each other.

**Target2:** Both boats stay in place.

Review: 18w / 18w; 6w / 5w. Two-body free-floating reciprocity scene showing both the magnet boat and the steel-bar boat move toward each other on calm water.

### AR11c (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.

**Target1:** Both cars roll toward each other.

**Target2:** Both cars roll away from each other.

Review: 16w / 16w; 6w / 7w. Fronted-modifier mutual pull vs. push reciprocity scene on two free toy cars; parent for `AR11g` and past-tense `AR11h`.

### AR11d (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.

**Context2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.

**Target1:** The white magnet swings over.

**Target2:** The black magnet swings over.

Review: 17w / 17w; 5w / 5w. Semicolon exact word-bag swap isolating which hanging magnet is pulled by a fixed steel post; parent for `AR11f`.

### AR11e (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR11a` | parent=`AR11a`)

**Context1:** A bar magnet dangles from a thread right next to a thick steel door.

**Context2:** A bar magnet dangles from a thread right next to a thick wooden door.

**Target1:** The magnet swings toward the door.

**Target2:** The magnet hangs straight down.

Review: 14w / 14w; 6w / 5w. Matched context-wording synonym twin of `AR11a` (`hangs on a string right beside a heavy` ↔ `dangles from a thread right next to a thick`), holding targets fixed.

### AR11f (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR11d` | parent=`AR11d`)

**Context1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.

**Context2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.

**Target1:** The black magnet hangs still.

**Target2:** The white magnet hangs still.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR11d`, querying the magnet beside wood that hangs still on identical contexts.

### AR11g (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR11c` | parent=`AR11c`)

**Context1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.

**Target1:** Each car pulls equally on the other.

**Target2:** Each car pushes equally on the other.

Review: 16w / 16w; 7w / 7w. Matched target-synonym twin of `AR11c`, pairing everyday two-car motion with explicit equal-reciprocity force phrasing.

### AR11h (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/7 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR11c` | parent=`AR11c`)

**Context1:** Sitting close on a smooth floor, two light toy cars carried magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carried magnets with matching ends facing.

**Target1:** Both cars rolled toward each other.

**Target2:** Both cars rolled away from each other.

Review: 16w / 16w; 6w / 7w. Matched past-tense twin of `AR11c`.

### AR12a (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.

**Context2:** As Nora lowers a wand magnet near a small button, the button stays completely still.

**Target1:** The button is magnetic.

**Target2:** The button is non-magnetic.

Review: 15w / 15w; 4w / 4w. Comma-clause reverse response diagnostic with zero material cues in context; paired with `affected`/`unaffected` wording in `AR12h`.

### AR12b (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.

**Context2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.

**Target1:** The painted door is steel.

**Target2:** The painted door is wood.

Review: 15w / 14w; 5w / 5w. Fronted-modifier reverse reciprocity diagnostic inferring a fixed painted door's material from a free hanging magnet's motion; parent for `AR12i`.

### AR12c (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_marble_deflect_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Rolling slowly past a strong disc magnet on a desk, a painted marble curves sharply inward.

**Context2:** Rolling slowly past a strong disc magnet on a desk, a painted marble rolls straight ahead.

**Target1:** The marble is steel.

**Target2:** The marble is glass.

Review: 16w / 16w; 4w / 4w. Reverse rolling-deflection diagnostic inferring `steel` vs. `glass` from curving inward vs. rolling straight ahead, with zero material cues in context.

### AR12d (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/16, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** On calm water, a magnet boat and a boat carrying a wrapped block start drifting toward each other.

**Context2:** On calm water, a magnet boat and a boat carrying a wrapped block stay completely still.

**Target1:** The wrapped block is iron.

**Target2:** The wrapped block is wood.

Review: 18w / 16w; 5w / 5w. Two-boat reverse reciprocity diagnostic inferring `iron` vs. `wood` from mutual inward drifting vs. staying still; parent for past-tense `AR12j`.

### AR12e (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.

**Context2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.

**Target1:** The tan peg is steel.

**Target2:** The gray peg is steel.

Review: 14w / 14w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which painted peg is steel; parent for `AR12f` and `AR12g`.

### AR12f (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | force_type=`magnetic` | matched=`AR12e` | parent=`AR12e`)

**Context1:** Two painted pegs near a magnet: the gray stays still, the tan snaps over.

**Context2:** Two painted pegs near a magnet: the tan stays still, the gray snaps over.

**Target1:** The tan peg is steel.

**Target2:** The gray peg is steel.

Review: 14w / 14w; 5w / 5w. Matched clause-order twin of `AR12e`, preserving exact word bag while naming the queried snapping peg second.

### AR12g (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR12e` | parent=`AR12e`)

**Context1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.

**Context2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.

**Target1:** The gray peg is plastic.

**Target2:** The tan peg is plastic.

Review: 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `AR12e`, querying the unmoved plastic peg on identical contexts.

### AR12h (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR12a` | parent=`AR12a`)

**Context1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.

**Context2:** As Nora lowers a wand magnet near a small button, the button stays completely still.

**Target1:** The button is affected by magnets.

**Target2:** The button is unaffected by magnets.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `AR12a`, pairing `magnetic`/`non-magnetic` with `affected`/`unaffected by magnets` phrasing.

### AR12i (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR12b` | parent=`AR12b`)

**Context1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.

**Context2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.

**Target1:** The painted door is not wood.

**Target2:** The painted door is not steel.

Review: 15w / 14w; 6w / 6w. Matched negated-target twin of `AR12b`, holding contexts fixed with zero negation in the contexts.

### AR12j (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/16, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR12d` | parent=`AR12d`)

**Context1:** On calm water, a magnet boat and a boat carrying a wrapped block started drifting toward each other.

**Context2:** On calm water, a magnet boat and a boat carrying a wrapped block stayed completely still.

**Target1:** The wrapped block was iron.

**Target2:** The wrapped block was wood.

Review: 18w / 16w; 5w / 5w. Matched past-tense twin of `AR12d`.

### AR13a (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR13b`)

**Context1:** Near a magnet's south pole, the green bar's north pole faces it and the yellow bar is wood.

**Context2:** Near a magnet's south pole, the yellow bar's north pole faces it and the green bar is wood.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `AR13b` on identical targets where the `pole` cue aligns with pulling closer; 2×2 grid cell (aligned, pulling bar first).

### AR13b (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR13a`)

**Context1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.

**Context2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `AR13a` on identical targets; plain steel pulls closer while the same-pole magnet pushes away; 2×2 grid cell (conflicting, pulling bar first).

### AR13c (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:3/3 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** It pulls closer.

**Target2:** It pushes away.

Review: 11w / 12w; 3w / 3w. Two-object conflicting dissociation contrasting plain steel against a second magnet presented north pole first; parent for `AR13h` and `AR13i`.

### AR13d (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/18, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** A ring magnet sits north pole up on a pencil. Leo drops a steel ring down.

**Context2:** A ring magnet sits north pole up on a pencil. Leo drops a ring magnet north pole down.

**Target1:** The top ring clicks down.

**Target2:** The top ring floats above.

Review: 16w / 18w; 5w / 5w. Two-object ring-magnet dissociation contrasting a steel ring dropping flat against a north-pole-down ring magnet hovering above; parent for past-tense `AR13j`.

### AR13e (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR13a, AR13f` | parent=`AR13a`)

**Context1:** Near a magnet's south pole, the yellow bar is wood and the green bar's north pole faces it.

**Context2:** Near a magnet's south pole, the green bar is wood and the yellow bar's north pole faces it.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of aligned `AR13a`, preserving every word while naming the queried pulling bar second; 2×2 grid cell (aligned, pulling bar second).

### AR13f (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR13b, AR13e` | parent=`AR13b`)

**Context1:** Near a magnet's south pole, the yellow bar's south pole faces it and the green bar is steel.

**Context2:** Near a magnet's south pole, the green bar's south pole faces it and the yellow bar is steel.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of conflicting `AR13b`, preserving every word while naming the queried steel bar second; 2×2 grid cell (conflicting, pulling bar second).

### AR13g (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | force_type=`magnetic` | matched=`AR13b` | parent=`AR13b`)

**Context1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.

**Context2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.

**Target1:** The yellow bar pushes away.

**Target2:** The green bar pushes away.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR13b`, querying the repelled same-pole bar on identical contexts.

### AR13h (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR13c` | parent=`AR13c`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** It does not push away.

**Target2:** It does not pull closer.

Review: 11w / 12w; 5w / 5w. Matched negated-target twin of `AR13c`, holding contexts fixed with zero negation in the contexts.

### AR13i (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR13c` | parent=`AR13c`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** Magnetic attraction pulls it in.

**Target2:** Magnetic repulsion pushes it away.

Review: 11w / 12w; 5w / 5w. Matched target-synonym twin of `AR13c`, pairing everyday `pulls closer`/`pushes away` with explicit `magnetic attraction`/`repulsion` phrasing.

### AR13j (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/18, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR13d` | parent=`AR13d`)

**Context1:** A ring magnet sat north pole up on a pencil. Leo dropped a steel ring down.

**Context2:** A ring magnet sat north pole up on a pencil. Leo dropped a ring magnet north pole down.

**Target1:** The top ring clicked down.

**Target2:** The top ring floated above.

Review: 16w / 18w; 5w / 5w. Matched past-tense twin of `AR13d`.

### AR14a (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR14b`)

**Context1:** Two magnet pairs push apart; Sam flips one tan magnet around and leaves the gray pair steady.

**Context2:** Two magnet pairs push apart; Sam flips one gray magnet around and leaves the tan pair steady.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Aligned-cue baseline paired with `AR14b` on identical targets where flipping one magnet reverses pushing into pulling.

### AR14b (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR14a`)

**Context1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.

**Context2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Conflicting-cue twin of `AR14a` on identical targets; flipping both magnets preserves pulling while flipping one reverses it; parent for `AR14f`.

### AR14c (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Two bar magnets pull together. Sam flips one magnet around.

**Context2:** Two bar magnets pull together. Sam flips both magnets around.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 10w / 10w; 4w / 4w. Two-object single-vs-double-flip dissociation starting from attraction; active-voice parent for `AR14e` and `AR14g`.

### AR14d (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Two magnetic train cars push apart. Ana flips one car around and realigns them.

**Context2:** Two magnetic train cars push apart. Ana flips both cars around and realigns them.

**Target1:** The train cars click together.

**Target2:** The train cars push apart.

Review: 14w / 14w; 5w / 5w. Two-object single-vs-double-flip dissociation starting from repulsion; parent for past-tense `AR14h`.

### AR14e (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR14c` | parent=`AR14c`)

**Context1:** Two bar magnets pull together. One magnet is flipped around by Sam.

**Context2:** Two bar magnets pull together. Both magnets are flipped around by Sam.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 12w / 12w; 4w / 4w. Matched passive-voice twin of `AR14c`, holding targets fixed.

### AR14f (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | force_type=`magnetic` | matched=`AR14b` | parent=`AR14b`)

**Context1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.

**Context2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.

**Target1:** The gray pair pushes apart.

**Target2:** The tan pair pushes apart.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR14b`, querying the single-flipped pair that now pushes apart on identical contexts.

### AR14g (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR14c` | parent=`AR14c`)

**Context1:** Two bar magnets snap together. Sam turns one magnet end for end.

**Context2:** Two bar magnets snap together. Sam turns both magnets end for end.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR14c` (`pull ... flips ... around` ↔ `snap ... turns ... end for end`), holding targets fixed.

### AR14h (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR14d` | parent=`AR14d`)

**Context1:** Two magnetic train cars pushed apart. Ana flipped one car around and realigned them.

**Context2:** Two magnetic train cars pushed apart. Ana flipped both cars around and realigned them.

**Target1:** The train cars clicked together.

**Target2:** The train cars pushed apart.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `AR14d`.

### AR14i (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR14a, AR14j` | parent=`AR14a`)

**Context1:** Two magnet pairs push apart; Sam leaves the gray pair steady and flips one tan magnet around.

**Context2:** Two magnet pairs push apart; Sam leaves the tan pair steady and flips one gray magnet around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14a`. Both targets stay fixed.

### AR14j (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR14b, AR14i` | parent=`AR14b`)

**Context1:** Two magnet pairs pull together; Sam flips one gray magnet around and flips both tan magnets around.

**Context2:** Two magnet pairs pull together; Sam flips one tan magnet around and flips both gray magnets around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14b`. Both targets stay fixed.

### AR15a (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | force_type=`electrostatic` | grid=`AR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR15b`)

**Context1:** Two balloons hang near a neutral wall; the red is rubbed on wool and the blue is neutral.

**Context2:** Two balloons hang near a neutral wall; the blue is rubbed on wool and the red is neutral.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `AR15b` on identical targets where the wool-rubbed balloon pulls toward a neutral wall while the neutral balloon stays still.

### AR15b (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | force_type=`electrostatic` | grid=`AR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR15a`)

**Context1:** Two balloons hang near a wool-rubbed balloon; the red is neutral and the blue is rubbed on wool.

**Context2:** Two balloons hang near a wool-rubbed balloon; the blue is neutral and the red is rubbed on wool.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of `AR15a` on identical targets; near a wool-rubbed balloon, the neutral balloon pulls closer by induction while the identically rubbed balloon pushes away.

### AR15c (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`electrostatic`)

**Context1:** Nora brings a balloon rubbed on wool near a hanging balloon with no charge.

**Context2:** Nora brings a balloon rubbed on wool near another hanging balloon rubbed on wool.

**Target1:** The hanging balloon swings closer.

**Target2:** The hanging balloon pushes away.

Review: 14w / 14w; 5w / 5w. Two-object electrostatic dissociation using natural negative phrasing (`with no charge`) contrasting neutral attraction against like-charge repulsion; parent for `AR15e`.

### AR15d (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`electrostatic`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The hanging strip swings inward.

**Target2:** The hanging strip pushes away.

Review: 11w / 11w; 5w / 5w. Two-object plastic-strip dissociation contrasting attraction of a neutral strip against repulsion of a like-charged strip; parent for `AR15f` and `AR15g`.

### AR15e (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR15c` | parent=`AR15c`)

**Context1:** Nora moves a charged balloon close to an uncharged hanging balloon.

**Context2:** Nora moves a charged balloon close to an identically charged hanging balloon.

**Target1:** The hanging balloon swings closer.

**Target2:** The hanging balloon pushes away.

Review: 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `AR15c` (`brings ... wool-rubbed ... near ... neutral/another wool-rubbed` ↔ `moves ... charged ... close to ... uncharged/identically charged`), holding targets fixed.

### AR15f (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR15d` | parent=`AR15d`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The charged strip attracts the hanging strip.

**Target2:** The charged strip repels the hanging strip.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `AR15d`, pairing everyday `swings inward`/`pushes away` with explicit `attracts`/`repels` phrasing.

### AR15g (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR15d` | parent=`AR15d`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The hanging strip does not push away.

**Target2:** The hanging strip does not swing inward.

Review: 11w / 11w; 7w / 7w. Matched negated-target twin of `AR15d`, holding contexts fixed with zero negation in the contexts.

### AR15h (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`electrostatic` | grid=`AR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR15a, AR15i` | parent=`AR15a`)

**Context1:** Two balloons hang near a neutral wall; the blue is neutral and the red is rubbed on wool.

**Context2:** Two balloons hang near a neutral wall; the red is neutral and the blue is rubbed on wool.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15a`. Both targets stay fixed.

### AR15i (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`electrostatic` | grid=`AR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR15b, AR15h` | parent=`AR15b`)

**Context1:** Two balloons hang near a wool-rubbed balloon; the blue is rubbed on wool and the red is neutral.

**Context2:** Two balloons hang near a wool-rubbed balloon; the red is rubbed on wool and the blue is neutral.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15b`. Both targets stay fixed.
