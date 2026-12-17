# Physical Interactions — `applied_forces` (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **91 pairs** across **1 family**, **5 skills**, **17 sub-scenarios**, and **59 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `applied_forces` | `force_direction_and_motion` | 4 | 18 | 25 (18 + 7) | 20.00% |
| `applied_forces` | `force_magnitude` | 3 | 9 | 15 (9 + 6) | 20.00% |
| `applied_forces` | `mass_and_inertia` | 3 | 10 | 17 (10 + 7) | 20.00% |
| `applied_forces` | `combining_and_opposing_forces` | 4 | 12 | 18 (12 + 6) | 20.00% |
| `applied_forces` | `applied_force_dissociation` | 3 | 10 | 16 (10 + 6) | 20.00% |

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
