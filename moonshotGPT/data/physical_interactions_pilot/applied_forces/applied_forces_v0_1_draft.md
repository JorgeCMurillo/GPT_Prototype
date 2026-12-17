# Applied forces family draft — v0.3 (91 pairs: 59 core + 32 matched controls)

Source draft for `applied_forces`, Family 1 of 5 families in the `physical_interactions_pilot` domain (`applied_forces`, `collisions_and_reciprocity`, `friction`, `thermal_interactions`, `attraction_and_repulsion`).

- **Weighting:** `domain (physical_interactions) → family (applied_forces, 1/5) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step qualitative Newtonian dynamics (**Newton's 1st and 2nd laws**) for free-to-move rigid objects under direct external pushes or pulls on a uniform, level, low-friction surface (smooth floors, level tracks, ice, air-hockey tables).
- **Explicit boundary exclusions:**
  - **No surface-roughness, grip, or static-threshold contrasts** → deferred to `friction` (surfaces held identical and smooth).
  - **No object-to-object impact, recoil, or momentum exchange** → deferred to `collisions_and_reciprocity`.
  - **No gravity support, tipping/overhang, or mechanical fasteners** → covered in `physical_relations_pilot` (`support_and_coupling`).
  - **No compass/cardinal-direction reasoning** (`east`/`west`/`north`/`south`) → left to `spatial_benchmark`; force alignment is expressed directly relative to motion or the acting agent.
- **Length caps & constraints:** Contexts `<= 20` words (`|C1 - C2| <= 2`, aiming for natural 9–17w variety); targets `<= 12` words (`|T1 - T2| <= 2`); qualitative only (no digits/formulas); 1-step; see the pair-level review labels.
- **Diagnostic ladder:** Pair simple single-object baselines (`action_swap` / `antonym` / `force_presence`) with matched exact word-bag `variable_swap` controls and `reverse_diagnostic` items to separate basic lexical/physical associations from role binding.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `force_direction_and_motion` | `onset_direction`, `with_vs_against_motion`, `rest_inertia`, `motion_inertia` | Drafted | `AF01a–AF03l` | 25 *(18 core + 7 ctrl)* |
| `force_magnitude` | `accelerating_force_magnitude`, `braking_force_magnitude`, `reverse_force_inference` | Drafted | `AF04a–AF06f` | 15 *(9 core + 6 ctrl)* |
| `mass_and_inertia` | `starting_inertia`, `stopping_inertia`, `reverse_mass_inference` | Drafted | `AF07a–AF09e` | 17 *(10 core + 7 ctrl)* |
| `combining_and_opposing_forces` | `combined_same_direction`, `balanced_equilibrium`, `unbalanced_net_direction`, `aligned_vs_opposing` | Drafted | `AF10a–AF13d` | 18 *(12 core + 6 ctrl)* |
| `applied_force_dissociation` | `size_vs_mass`, `total_effort_vs_net_force`, `contact_side_vs_action` | Drafted | `AF14a–AF16d` | 16 *(10 core + 6 ctrl)* |
| **Total** | **17 sub-scenarios** | | | **91 *(59 core + 32 ctrl)*** |

## Matched linguistic & wording control slices (32 pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, or skill weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `size_vs_mass`):**
  - Aligned, winning block first: `AF14a` | Aligned, winning block second: `AF14e`
  - Conflicting, winning block first: `AF14b` | Conflicting, winning block second: `AF14f`
- **`mention_order` / `clause_order` (6 matched pairs):** `AF01b↔AF01e`, `AF04b↔AF04e`, `AF07b↔AF07e`, `AF14a↔AF14e`, `AF14b↔AF14f`, `AF15b↔AF15d`
- **`target_polarity` (`primary` ↔ `converse`, 5 matched pairs):** `AF02c↔AF02f`, `AF04b↔AF04d`, `AF07b↔AF07f`, `AF09b↔AF09d`, `AF12c↔AF12f`
- **`context_voice` (`active` ↔ `passive`, 4 matched pairs):** `AF01a↔AF01d`, `AF04a↔AF04f`, `AF07a↔AF07g`, `AF12b↔AF12e`
- **`synonym_predicate` (3 matched pairs):** `AF02a↔AF02g`, `AF05b↔AF05c`, `AF12a↔AF12d`
- **`target_synonym` (3 matched pairs):** `AF02b↔AF02h`, `AF08b↔AF08d`, `AF15c↔AF15e`
- **`target_form` (`affirmative` ↔ `negated`, 6 matched pairs):** `AF03a↔AF03k`, `AF06a↔AF06f`, `AF09a↔AF09e`, `AF11a↔AF11d`, `AF13a↔AF13d`, `AF15a↔AF15f`
- **`tense` (`present` ↔ `past`, 5 matched pairs):** `AF03h↔AF03l`, `AF06b↔AF06e`, `AF07d↔AF07h`, `AF10a↔AF10d`, `AF16a↔AF16d`

---

## Skill 1: `force_direction_and_motion` (`AF01a–AF03l`, 4 sub-scenarios, 25 pairs)

### Sub-scenario 1.1: `onset_direction` (5 pairs)

### AF01a (`onset_direction` | `cart_push_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A light cart sits before Maya. She pushes it firmly.
- **C2:** A light cart sits before Maya. She pulls it firmly.
- **T1:** The cart rolls away from Maya.
- **T2:** The cart rolls toward Maya.
- **Notes:** 10w / 10w; 6w / 5w. Simple single-object baseline testing `pushes → away` vs. `pulls → toward` with zero shared direction words.

### AF01b (`onset_direction` | `puck_two_agents_pull` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** A puck sits on ice between Eli and Maya. Eli pulls it while Maya watches.
- **C2:** A puck sits on ice between Eli and Maya. Maya pulls it while Eli watches.
- **T1:** The puck slides toward Eli.
- **T2:** The puck slides toward Maya.
- **Notes:** 15w / 15w; 5w / 5w. Single-puck exact word-bag swap in both contexts and targets.

### AF01c (`onset_direction` | `sled_onset_reverse` | `outcome_swap__action_swap` | `reverse_diagnostic`)
- **C1:** Holding a sled's handle on ice, Ana makes it glide away from her.
- **C2:** Holding a sled's handle on ice, Ana makes it glide toward her.
- **T1:** Ana pushed the sled.
- **T2:** Ana pulled the sled.
- **Notes:** 13w / 12w; 4w / 4w. Reverse diagnostic without enumerating push/pull alternatives in the context.

### AF01d (`onset_direction` | `cart_push_pull` | `action_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AF01a`)
- **C1:** A light cart sits before Maya, and it is pushed firmly by her.
- **C2:** A light cart sits before Maya, and it is pulled firmly by her.
- **T1:** The cart rolls away from Maya.
- **T2:** The cart rolls toward Maya.
- **Notes:** 13w / 13w; 6w / 5w. Matched passive-voice twin of `AF01a`, holding targets fixed.

### AF01e (`onset_direction` | `puck_two_agents_pull` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=AF01b`)
- **C1:** A puck sits on ice between Eli and Maya. While Maya watches, Eli pulls it.
- **C2:** A puck sits on ice between Eli and Maya. While Eli watches, Maya pulls it.
- **T1:** The puck slides toward Eli.
- **T2:** The puck slides toward Maya.
- **Notes:** 15w / 15w; 5w / 5w. Matched clause-order twin of `AF01b`, preserving exact word bag while mentioning the watching agent first.

---

### Sub-scenario 1.2: `with_vs_against_motion` (8 pairs)

### AF02a (`with_vs_against_motion` | `wagon_motion_aligned` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sam lightly nudges a rolling wagon along its direction of motion.
- **C2:** Sam lightly nudges a rolling wagon against its direction of motion.
- **T1:** The wagon speeds up.
- **T2:** The wagon slows down.
- **Notes:** 11w / 11w; 4w / 4w. Simple single-object baseline without compass directions; `lightly nudges` guarantees slowing down rather than ambiguous reversal.

### AF02b (`with_vs_against_motion` | `toy_car_contact_side` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Nora lightly pushes against the back of a rolling toy car.
- **C2:** Nora lightly pushes against the front of a rolling toy car.
- **T1:** The toy car speeds up.
- **T2:** The toy car slows down.
- **Notes:** 11w / 11w; 5w / 5w. Everyday contact-side wording; `against` stays fixed in both contexts so `against → slows down` is not a shortcut.

### AF02c (`with_vs_against_motion` | `carts_push_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two carts roll past. Ben lightly nudges the red cart's back and the blue cart's front.
- **C2:** Two carts roll past. Ben lightly nudges the blue cart's back and the red cart's front.
- **T1:** The red cart speeds up.
- **T2:** The blue cart speeds up.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap in both contexts and targets; natural candidate for a `target_polarity` twin (`The blue/red cart slows down.`).

### AF02d (`with_vs_against_motion` | `cart_nudge_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic`)
- **C1:** A cart rolls on a straight track. After Leo's light push, it rolls faster.
- **C2:** A cart rolls on a straight track. After Leo's light push, it rolls slower.
- **T1:** Leo pushed the cart along its motion.
- **T2:** Leo pushed the cart against its motion.
- **Notes:** 14w / 14w; 7w / 7w. Reverse diagnostic constrained to a straight track with zero compass words.

### AF02e (`with_vs_against_motion` | `cyclist_wind_gust` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A cyclist coasts slowly on a flat path when a strong gust hits from behind.
- **C2:** A cyclist coasts slowly on a flat path when a strong gust hits head-on.
- **T1:** The cyclist speeds up.
- **T2:** The cyclist slows down.
- **Notes:** 15w / 14w; 4w / 4w. Non-human wind-force scene diversifying away from human pushes/pulls.

### AF02f (`with_vs_against_motion` | `carts_push_role_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AF02c`)
- **C1:** Two carts roll past. Ben lightly nudges the red cart's back and the blue cart's front.
- **C2:** Two carts roll past. Ben lightly nudges the blue cart's back and the red cart's front.
- **T1:** The blue cart slows down.
- **T2:** The red cart slows down.
- **Notes:** 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `AF02c`, querying the decelerating cart on identical contexts.

### AF02g (`with_vs_against_motion` | `wagon_motion_aligned` | `antonym__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AF02a`)
- **C1:** Sam briefly taps a rolling wagon along its direction of motion.
- **C2:** Sam briefly taps a rolling wagon against its direction of motion.
- **T1:** The wagon speeds up.
- **T2:** The wagon slows down.
- **Notes:** 11w / 11w; 4w / 4w. Matched context-verb synonym twin of `AF02a` (`lightly nudges` ↔ `briefly taps`), holding targets fixed.

### AF02h (`with_vs_against_motion` | `toy_car_contact_side` | `antonym__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF02b`)
- **C1:** Nora lightly pushes against the back of a rolling toy car.
- **C2:** Nora lightly pushes against the front of a rolling toy car.
- **T1:** The toy car gains speed.
- **T2:** The toy car loses speed.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym twin of `AF02b` (`speeds up`/`slows down` ↔ `gains speed`/`loses speed`).

---

### Sub-scenario 1.3: `rest_inertia` (5 pairs)

### AF03a (`rest_inertia` | `cart_rest_inertia` | `force_presence__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A cart rests on a level floor. Nobody pushes or touches it.
- **C2:** A cart rests on a level floor. Maya pushes it firmly forward.
- **T1:** The cart stays still.
- **T2:** The cart starts rolling.
- **Notes:** 12w / 12w; 4w / 4w. Minimal rest-inertia baseline (Newton's 1st law: zero force → stays at rest).

### AF03b (`rest_inertia` | `rubber_duck_rest_inertia` | `force_presence__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A rubber duck floats on a calm pond. No wind blows and nobody touches it.
- **C2:** A rubber duck floats on a calm pond. Maya gives it a gentle push forward.
- **T1:** The rubber duck stays still.
- **T2:** The rubber duck starts drifting.
- **Notes:** 15w / 15w; 5w / 5w. Calm-water rest-inertia scene diversifying away from floors/ice.

### AF03c (`rest_inertia` | `swing_rest_reverse` | `outcome_swap__negation` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** An empty swing hangs on a calm day, then suddenly starts swinging.
- **C2:** An empty swing hangs on a calm day and stays completely still.
- **T1:** A net force acted on the swing.
- **T2:** No net force acted on the swing.
- **Notes:** 12w / 12w; 7w / 7w. Playground-swing reverse diagnostic for rest inertia.

### AF03d (`rest_inertia` | `beads_wire_rest_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Red and blue beads rest on a level wire. Eli flicks only the red bead.
- **C2:** Red and blue beads rest on a level wire. Eli flicks only the blue bead.
- **T1:** The blue bead stays still.
- **T2:** The red bead stays still.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap querying the untouched bead to avoid a salience shortcut.

### AF03k (`rest_inertia` | `cart_rest_inertia` | `force_presence__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AF03a`)
- **C1:** A cart rests on a level floor. Nobody pushes or touches it.
- **C2:** A cart rests on a level floor. Maya pushes it firmly forward.
- **T1:** The cart does not start rolling.
- **T2:** The cart does not stay still.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `AF03a`, holding contexts fixed.

---

### Sub-scenario 1.4: `motion_inertia` (7 pairs)

### AF03e (`motion_inertia` | `air_hockey_speed_persistence` | `force_presence__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** An air-hockey puck glides across a level table. Nothing touches or pushes it.
- **C2:** An air-hockey puck glides across a level table. Sam lightly pushes its front.
- **T1:** The puck keeps gliding steadily.
- **T2:** The puck slows down immediately.
- **Notes:** 13w / 13w; 5w / 5w. Air-hockey puck grounds near-zero friction in an everyday setting so steady coasting is entailed.

### AF03f (`motion_inertia` | `air_hockey_straight_path` | `force_presence__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** An air-hockey puck glides straight ahead. Nothing pushes it from either side.
- **C2:** An air-hockey puck glides straight ahead. Eva briefly taps it from the side.
- **T1:** The puck keeps going straight.
- **T2:** The puck shifts off course.
- **Notes:** 12w / 13w; 5w / 5w. Directional persistence (Newton's 1st law) with `straight` held fixed in both contexts.

### AF03g (`motion_inertia` | `air_hockey_veer_reverse` | `outcome_swap__negation` | `reverse_diagnostic`)
- **C1:** An air-hockey puck glides straight, then suddenly veers off course.
- **C2:** An air-hockey puck glides straight and keeps moving straight.
- **T1:** A net sideways force acted on the puck.
- **T2:** No net sideways force acted on the puck.
- **Notes:** 10w / 9w; 8w / 8w. Single-puck reverse diagnostic; `net` keeps `T2` strictly entailed even against balanced opposing forces (can simplify to `A/No sideways force` if preferred).

### AF03h (`motion_inertia` | `bowling_ball_release` | `force_presence__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya rolls a bowling ball down a smooth alley and lets it go.
- **C2:** Maya rolls a bowling ball down a smooth alley, then pushes back against it.
- **T1:** The ball keeps rolling at nearly the same speed.
- **T2:** The ball slows down noticeably right away.
- **Notes:** 13w / 14w; 9w / 7w. Tests Newton's 1st law after release (no continuous push needed to stay in motion).

### AF03i (`motion_inertia` | `sled_balanced_coasting` | `balance_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** As a sled glides on ice, equal forward and backward pulls act on it.
- **C2:** As a sled glides on ice, only a steady backward pull acts on it.
- **T1:** The sled keeps gliding at steady speed.
- **T2:** The sled slows down right away.
- **Notes:** 14w / 14w; 7w / 6w. Tests that zero net force preserves constant velocity (not just rest).

### AF03j (`motion_inertia` | `marble_tray_carrythrough` | `motion_change__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A marble rides on a flat rolling tray. The tray keeps rolling at steady speed.
- **C2:** A marble rides on a flat rolling tray. The tray brakes to a sudden stop.
- **T1:** The marble stays in place on the tray.
- **T2:** The marble rolls forward on the tray.
- **Notes:** 15w / 15w; 8w / 7w. Inertial carry-through when the supporting carrier stops; using a marble avoids static-friction ambiguity.

### AF03l (`motion_inertia` | `bowling_ball_release` | `force_presence__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF03h`)
- **C1:** Maya rolled a bowling ball down a smooth alley and let it go.
- **C2:** Maya rolled a bowling ball down a smooth alley, then pushed back against it.
- **T1:** The ball kept rolling at nearly the same speed.
- **T2:** The ball slowed down noticeably right away.
- **Notes:** 13w / 14w; 9w / 7w. Matched past-tense twin of `AF03h`.

---

## Skill 2: `force_magnitude` (`AF04a–AF06f`, 3 sub-scenarios, 15 pairs)

*Single-force magnitude scaling ($|F| \uparrow \implies |a| \uparrow$) holding mass and surface fixed; multi-force addition lives in Skill 4 (`combining_and_opposing_forces`).*

### Sub-scenario 2.1: `accelerating_force_magnitude` (6 pairs)

### AF04a (`accelerating_force_magnitude` | `cart_push_change` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya pushes a rolling cart steadily, then pushes much harder.
- **C2:** Maya pushes a rolling cart steadily, then pushes much more gently.
- **T1:** The cart picks up speed faster.
- **T2:** The cart picks up speed more slowly.
- **Notes:** 10w / 11w; 6w / 7w. Single-object baseline; comparing before vs. after on the same cart cancels out unknown mass for strict entailment.

### AF04b (`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** On ice, Eli pushes identical pucks: the red puck hard and the blue gently.
- **C2:** On ice, Eli pushes identical pucks: the blue puck hard and the red gently.
- **T1:** The red puck speeds up faster.
- **T2:** The blue puck speeds up faster.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag swap in both contexts and targets; natural candidate for a `target_polarity` twin (`speeds up more slowly`).

### AF04c (`accelerating_force_magnitude` | `fan_beach_ball_speed` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A fan on medium starts a beach ball rolling, then immediately switches to high.
- **C2:** A fan on medium starts a beach ball rolling, then immediately switches to low.
- **T1:** The beach ball speeds up faster.
- **T2:** The beach ball speeds up more slowly.
- **Notes:** 14w / 14w; 6w / 7w. Compare acceleration just after the fan switches from medium to high or low.

### AF04d (`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AF04b`)
- **C1:** On ice, Eli pushes identical pucks: the red puck hard and the blue gently.
- **C2:** On ice, Eli pushes identical pucks: the blue puck hard and the red gently.
- **T1:** The blue puck speeds up more slowly.
- **T2:** The red puck speeds up more slowly.
- **Notes:** 14w / 14w; 7w / 7w. Matched `target_polarity` twin of `AF04b`, querying the slower-accelerating puck on identical contexts.

### AF04e (`accelerating_force_magnitude` | `pucks_hard_gentle_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=AF04b`)
- **C1:** On ice, Eli pushes identical pucks: the blue puck gently and the red hard.
- **C2:** On ice, Eli pushes identical pucks: the red puck gently and the blue hard.
- **T1:** The red puck speeds up faster.
- **T2:** The blue puck speeds up faster.
- **Notes:** 14w / 14w; 6w / 6w. Strict mention-order twin of `AF04b` preserving every word while naming the gently pushed puck first.

### AF04f (`accelerating_force_magnitude` | `cart_push_change` | `antonym__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AF04a`)
- **C1:** A rolling cart is pushed steadily by Maya, then pushed much harder.
- **C2:** A rolling cart is pushed steadily by Maya, then pushed much more gently.
- **T1:** The cart picks up speed faster.
- **T2:** The cart picks up speed more slowly.
- **Notes:** 12w / 13w; 6w / 7w. Matched passive-voice twin of `AF04a`, holding targets fixed.

---

### Sub-scenario 2.2: `braking_force_magnitude` (3 pairs)

### AF05a (`braking_force_magnitude` | `cart_braking_change` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo pulls back steadily on a rolling cart, then pulls harder.
- **C2:** Leo pulls back steadily on a rolling cart, then pulls more gently.
- **T1:** The cart slows down faster.
- **T2:** The cart slows down more slowly.
- **Notes:** 11w / 12w; 5w / 6w. Single-object braking baseline; comparing before vs. after on the same cart cancels out unknown mass.

### AF05b (`braking_force_magnitude` | `carts_braking_magnitude_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Identical carts roll equally fast. Sam brakes the red cart hard and the blue gently.
- **C2:** Identical carts roll equally fast. Sam brakes the blue cart hard and the red gently.
- **T1:** The red cart slows down more quickly.
- **T2:** The blue cart slows down more quickly.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag swap testing opposing-force magnitude so `hard` does not always map to `faster`.

### AF05c (`braking_force_magnitude` | `carts_braking_magnitude_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AF05b`)
- **C1:** Identical carts roll equally fast. Sam holds back the red cart firmly and the blue lightly.
- **C2:** Identical carts roll equally fast. Sam holds back the blue cart firmly and the red lightly.
- **T1:** The red cart slows down more quickly.
- **T2:** The blue cart slows down more quickly.
- **Notes:** 16w / 16w; 7w / 7w. Matched context-verb synonym twin of `AF05b` (`brakes ... hard/gently` ↔ `holds back ... firmly/lightly`).

---

### Sub-scenario 2.3: `reverse_force_inference` (6 pairs)

### AF06a (`reverse_force_inference` | `cart_speedup_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much faster.
- **C2:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much more slowly.
- **T1:** Leo started pushing harder.
- **T2:** Leo started pushing more gently.
- **Notes:** 13w / 14w; 4w / 5w. Single-object reverse diagnostic; zero `harder`/`gently` wording in the context.

### AF06b (`reverse_force_inference` | `pucks_push_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** As Nora pushes identical pucks on ice, the red puck speeds up faster than the blue.
- **C2:** As Nora pushes identical pucks on ice, the blue puck speeds up faster than the red.
- **T1:** Nora pushes the red puck harder.
- **T2:** Nora pushes the blue puck harder.
- **Notes:** 16w / 16w; 6w / 6w. Simultaneous acceleration (`As Nora pushes`) closes the push-duration loophole so stronger force is strictly entailed.

### AF06c (`reverse_force_inference` | `carts_braking_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** As Sam pulls back on identical rolling carts, the red cart slows down faster than the blue.
- **C2:** As Sam pulls back on identical rolling carts, the blue cart slows down faster than the red.
- **T1:** Sam pulls harder on the red cart.
- **T2:** Sam pulls harder on the blue cart.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap reverse diagnostic for braking/opposing force magnitude.

### AF06d (`reverse_force_inference` | `swing_push_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Maya pushes Leo’s swing twice from rest for equal durations. The second time it goes much higher.
- **C2:** Maya pushes Leo’s swing twice from rest for equal durations. The second time it goes much lower.
- **T1:** Maya pushed harder the second time.
- **T2:** Maya pushed more gently the second time.
- **Notes:** 17w / 17w; 6w / 7w. Playground-swing reverse diagnostic inferring stronger vs. gentler push from swing height.

### AF06e (`reverse_force_inference` | `pucks_push_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AF06b`)
- **C1:** As Nora pushed identical pucks on ice, the red puck sped up faster than the blue.
- **C2:** As Nora pushed identical pucks on ice, the blue puck sped up faster than the red.
- **T1:** Nora pushed the red puck harder.
- **T2:** Nora pushed the blue puck harder.
- **Notes:** 16w / 16w; 6w / 6w. Matched past-tense twin of `AF06b`.

### AF06f (`reverse_force_inference` | `cart_speedup_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AF06a`)
- **C1:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much faster.
- **C2:** Leo pushes a rolling cart steadily. Suddenly it picks up speed much more slowly.
- **T1:** Leo did not start pushing more gently.
- **T2:** Leo did not start pushing harder.
- **Notes:** 13w / 14w; 7w / 6w. Matched negated-target twin of `AF06a`, holding contexts fixed with zero negation in the contexts.

---

## Skill 3: `mass_and_inertia` (`AF07a–AF09e`, 3 sub-scenarios, 17 pairs)

### Sub-scenario 3.1: `starting_inertia` (8 pairs)

### AF07a (`starting_inertia` | `cart_empty_vs_loaded` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya gives an empty shopping cart a gentle push.
- **C2:** Maya gives a brick-filled shopping cart a gentle push.
- **T1:** The cart speeds up quickly.
- **T2:** The cart barely speeds up.
- **Notes:** 9w / 9w; 5w / 5w. Short, standalone single-object baseline contrasting empty vs. heavy mass under the same push.

### AF07b (`starting_inertia` | `sleds_heavy_light_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** On ice, Ben gives the light red sled and heavy blue sled equal pulls.
- **C2:** On ice, Ben gives the light blue sled and heavy red sled equal pulls.
- **T1:** The red sled speeds up faster.
- **T2:** The blue sled speeds up faster.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### AF07c (`starting_inertia` | `fan_empty_vs_full_can` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A fan blows briefly on an empty soda can lying sideways on a table.
- **C2:** A fan blows briefly on a full soda can lying sideways on a table.
- **T1:** The can rolls away quickly.
- **T2:** The can barely rolls.
- **Notes:** 14w / 14w; 5w / 4w. Non-human fan scene; identical outer dimensions keep wind force equal so mass is cleanly isolated.

### AF07d (`starting_inertia` | `swing_empty_vs_adult` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Ben gives an empty playground swing a light push.
- **C2:** Ben gives a playground swing holding an adult a light push.
- **T1:** The swing swings out easily.
- **T2:** The swing barely moves.
- **Notes:** 9w / 11w; 5w / 4w. Playground-swing starting-inertia baseline contrasting empty vs. occupied mass.

### AF07e (`starting_inertia` | `sleds_heavy_light_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=AF07b`)
- **C1:** On ice, Ben gives the heavy blue sled and light red sled equal pulls.
- **C2:** On ice, Ben gives the heavy red sled and light blue sled equal pulls.
- **T1:** The red sled speeds up faster.
- **T2:** The blue sled speeds up faster.
- **Notes:** 14w / 14w; 6w / 6w. Strict mention-order twin of `AF07b` preserving every word while naming the heavy sled first.

### AF07f (`starting_inertia` | `sleds_heavy_light_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AF07b`)
- **C1:** On ice, Ben gives the light red sled and heavy blue sled equal pulls.
- **C2:** On ice, Ben gives the light blue sled and heavy red sled equal pulls.
- **T1:** The blue sled speeds up more slowly.
- **T2:** The red sled speeds up more slowly.
- **Notes:** 14w / 14w; 7w / 7w. Matched `target_polarity` twin of `AF07b`, querying the slower-accelerating sled on identical contexts.

### AF07g (`starting_inertia` | `cart_empty_vs_loaded` | `antonym__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AF07a`)
- **C1:** An empty shopping cart is given a gentle push by Maya.
- **C2:** A brick-filled shopping cart is given a gentle push by Maya.
- **T1:** The cart speeds up quickly.
- **T2:** The cart barely speeds up.
- **Notes:** 11w / 11w; 5w / 5w. Matched passive-voice twin of `AF07a`, holding targets fixed.

### AF07h (`starting_inertia` | `swing_empty_vs_adult` | `antonym__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF07d`)
- **C1:** Ben gave an empty playground swing a light push.
- **C2:** Ben gave a playground swing holding an adult a light push.
- **T1:** The swing swung out easily.
- **T2:** The swing barely moved.
- **Notes:** 9w / 11w; 5w / 4w. Matched past-tense twin of `AF07d` (`gives`/`swings` ↔ `gave`/`swung`).

---

### Sub-scenario 3.2: `stopping_inertia` (4 pairs)

### AF08a (`stopping_inertia` | `wagon_empty_vs_loaded_stop` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** An empty wagon rolls steadily across a level floor toward Sam.
- **C2:** A brick-filled wagon rolls steadily across a level floor toward Sam.
- **T1:** A gentle backward pull slows the wagon quickly.
- **T2:** A gentle backward pull barely slows the wagon.
- **Notes:** 11w / 11w; 8w / 8w. Short, standalone single-object braking-inertia baseline.

### AF08b (`stopping_inertia` | `pucks_stopping_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Light red and heavy blue pucks glide equally fast on ice. Eva applies equal braking forces.
- **C2:** Light blue and heavy red pucks glide equally fast on ice. Eva applies equal braking forces.
- **T1:** The red puck slows down faster.
- **T2:** The blue puck slows down faster.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap; equal applied braking on ice isolates mass ($a = F/m$) from ground friction.

### AF08c (`stopping_inertia` | `merry_go_round_stop` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** This time the merry-go-round is empty instead of crowded. It starts at the same speed with the same braking force.
- **C2:** This time the merry-go-round is crowded instead of empty. It starts at the same speed with the same braking force.
- **T1:** It takes less time to stop.
- **T2:** It takes more time to stop.
- **Notes:** 20w / 20w; 6w / 6w. Compare stopping times for the same ride at equal starting speed and braking force.

### AF08d (`stopping_inertia` | `pucks_stopping_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF08b`)
- **C1:** Light red and heavy blue pucks glide equally fast on ice. Eva applies equal braking forces.
- **C2:** Light blue and heavy red pucks glide equally fast on ice. Eva applies equal braking forces.
- **T1:** The red puck loses speed faster.
- **T2:** The blue puck loses speed faster.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-synonym twin of `AF08b` (`slows down` ↔ `loses speed`).

---

### Sub-scenario 3.3: `reverse_mass_inference` (5 pairs)

### AF09a (`reverse_mass_inference` | `box_mass_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** On ice, a gentle push speeds a sealed box up quickly.
- **C2:** On ice, a gentle push barely speeds a sealed box up.
- **T1:** The box is light.
- **T2:** The box is heavy.
- **Notes:** 11w / 11w; 4w / 4w. Short, standalone single-object reverse diagnostic.

### AF09b (`reverse_mass_inference` | `crates_starting_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Given equal pushes on ice, the red crate speeds up faster than the blue crate.
- **C2:** Given equal pushes on ice, the blue crate speeds up faster than the red crate.
- **T1:** The blue crate is heavier.
- **T2:** The red crate is heavier.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap; querying `heavier` (the second-mentioned crate) avoids a first-entity shortcut.

### AF09c (`reverse_mass_inference` | `carts_stopping_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Rolling equally fast under equal braking pulls, the red cart slows down faster than the blue.
- **C2:** Rolling equally fast under equal braking pulls, the blue cart slows down faster than the red.
- **T1:** The blue cart is heavier.
- **T2:** The red cart is heavier.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap reverse diagnostic from stopping inertia.

### AF09d (`reverse_mass_inference` | `crates_starting_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AF09b`)
- **C1:** Given equal pushes on ice, the red crate speeds up faster than the blue crate.
- **C2:** Given equal pushes on ice, the blue crate speeds up faster than the red crate.
- **T1:** The red crate is lighter.
- **T2:** The blue crate is lighter.
- **Notes:** 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `AF09b` (`heavier` ↔ `lighter`), holding contexts fixed.

### AF09e (`reverse_mass_inference` | `box_mass_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AF09a`)
- **C1:** On ice, a gentle push speeds a sealed box up quickly.
- **C2:** On ice, a gentle push barely speeds a sealed box up.
- **T1:** The box is not heavy.
- **T2:** The box is not light.
- **Notes:** 11w / 11w; 5w / 5w. Matched negated-target twin of `AF09a`, holding contexts fixed.

---

## Skill 4: `combining_and_opposing_forces` (`AF10a–AF13d`, 4 sub-scenarios, 18 pairs)

### Sub-scenario 4.1: `combined_same_direction` (4 pairs)

### AF10a (`combined_same_direction` | `cart_helper_joins` | `force_addition__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Ana keeps pushing a cart steadily. Then Ben joins her, pushing equally in the same direction.
- **C2:** Ana keeps pushing a cart steadily. Ben walks beside her without touching the cart.
- **T1:** The cart speeds up at a faster rate.
- **T2:** The cart speeds up at the same rate.
- **Notes:** 16w / 14w; 8w / 8w. Single-object baseline comparing additive same-direction force against unchanged single-agent force.

### AF10b (`combined_same_direction` | `sleds_two_vs_one_puller_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** On ice, children pull identical sleds forward equally hard: two on the red sled, one on the blue.
- **C2:** On ice, children pull identical sleds forward equally hard: two on the blue sled, one on the red.
- **T1:** The red sled speeds up faster.
- **T2:** The blue sled speeds up faster.
- **Notes:** 18w / 18w; 6w / 6w. Each child pulls equally hard in the same direction. Only the number of children per sled changes.

### AF10c (`combined_same_direction` | `wagon_helper_stops` | `force_removal__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Two friends push a wagon forward equally. One stops pushing while the other keeps pushing steadily.
- **C2:** Two friends push a wagon forward equally. Both keep pushing steadily in the same direction.
- **T1:** The wagon speeds up at a slower rate.
- **T2:** The wagon speeds up at the same rate.
- **Notes:** 16w / 15w; 8w / 8w. Single-object reduction contrast; remaining forward force means acceleration drops rather than stopping motion.

### AF10d (`combined_same_direction` | `cart_helper_joins` | `force_addition__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF10a`)
- **C1:** Ana kept pushing a cart steadily. Then Ben joined her, pushing equally in the same direction.
- **C2:** Ana kept pushing a cart steadily. Ben walked beside her without touching the cart.
- **T1:** The cart sped up at a faster rate.
- **T2:** The cart sped up at the same rate.
- **Notes:** 16w / 14w; 8w / 8w. Matched past-tense twin of `AF10a`.

---

### Sub-scenario 4.2: `balanced_equilibrium` (4 pairs)

### AF11a (`balanced_equilibrium` | `sled_balanced_vs_single` | `balance_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya and Eli pull opposite ends of a stationary sled on ice equally hard.
- **C2:** Maya pulls her end of a stationary sled on ice while Eli lets go.
- **T1:** The sled stays still.
- **T2:** The sled slides toward Maya.
- **Notes:** 14w / 14w; 4w / 5w. Single-object baseline contrasting equal opposing pulls against a single unopposed pull.

### AF11b (`balanced_equilibrium` | `sled_balanced_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Two kids pull opposite ends of a sled on ice; it stays completely still.
- **C2:** Two kids pull opposite ends of a sled on ice; it starts sliding.
- **T1:** Their pulls are equal.
- **T2:** One pull is stronger.
- **Notes:** 14w / 13w; 4w / 4w. Single-object reverse diagnostic inferring force balance from rest vs. motion on ice.

### AF11c (`balanced_equilibrium` | `toy_boat_balanced_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Two kids tug a toy boat from either side on a calm pond; it stays still.
- **C2:** Two kids tug a toy boat from either side on a calm pond; it starts drifting.
- **T1:** Their tugs are equal.
- **T2:** One tug is stronger.
- **Notes:** 16w / 16w; 4w / 4w. Calm-water reverse diagnostic for balanced vs. unbalanced opposing pulls.

### AF11d (`balanced_equilibrium` | `sled_balanced_vs_single` | `balance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AF11a`)
- **C1:** Maya and Eli pull opposite ends of a stationary sled on ice equally hard.
- **C2:** Maya pulls her end of a stationary sled on ice while Eli lets go.
- **T1:** The sled does not move toward Maya.
- **T2:** The sled does not stay still.
- **Notes:** 14w / 14w; 7w / 6w. Matched negated-target twin of `AF11a`, holding contexts fixed.

---

### Sub-scenario 4.3: `unbalanced_net_direction` (6 pairs)

### AF12a (`unbalanced_net_direction` | `rope_tug_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Maya and Eli pull from both ends of a stationary rope. Maya pulls harder than Eli.
- **C2:** Maya and Eli pull from both ends of a stationary rope. Eli pulls harder than Maya.
- **T1:** The rope moves toward Maya.
- **T2:** The rope moves toward Eli.
- **Notes:** 16w / 16w; 5w / 5w. Single-object exact word-bag swap for opposing pulls (moves toward stronger puller).

### AF12b (`unbalanced_net_direction` | `cart_opposing_push_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Ana and Ben push opposite ends of a stationary cart. Ana pushes harder than Ben.
- **C2:** Ana and Ben push opposite ends of a stationary cart. Ben pushes harder than Ana.
- **T1:** The cart rolls toward Ben.
- **T2:** The cart rolls toward Ana.
- **Notes:** 15w / 15w; 5w / 5w. Single-object exact word-bag swap for opposing pushes (moves toward weaker pusher), neutralizing a `stronger person = target` shortcut.

### AF12c (`unbalanced_net_direction` | `sled_tug_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Sam.
- **C2:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Nora.
- **T1:** Sam pulls harder than Nora.
- **T2:** Nora pulls harder than Sam.
- **Notes:** 16w / 16w; 5w / 5w. Single-object exact word-bag swap reverse diagnostic.

### AF12d (`unbalanced_net_direction` | `rope_tug_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AF12a`)
- **C1:** Maya and Eli tug opposite ends of a stationary rope. Maya tugs with more force than Eli.
- **C2:** Maya and Eli tug opposite ends of a stationary rope. Eli tugs with more force than Maya.
- **T1:** The rope moves toward Maya.
- **T2:** The rope moves toward Eli.
- **Notes:** 17w / 17w; 5w / 5w. Matched context-verb synonym twin of `AF12a` (`pull/pulls harder` ↔ `tug/tugs with more force`).

### AF12e (`unbalanced_net_direction` | `cart_opposing_push_swap` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AF12b`)
- **C1:** Opposite ends of a stationary cart are pushed by Ana and Ben, harder by Ana than by Ben.
- **C2:** Opposite ends of a stationary cart are pushed by Ana and Ben, harder by Ben than by Ana.
- **T1:** The cart rolls toward Ben.
- **T2:** The cart rolls toward Ana.
- **Notes:** 18w / 18w; 5w / 5w. Matched passive-voice twin of `AF12b`, holding targets fixed.

### AF12f (`unbalanced_net_direction` | `sled_tug_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AF12c`)
- **C1:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Sam.
- **C2:** Sam and Nora pull opposite ends of a stationary sled on ice. It slides toward Nora.
- **T1:** Nora pulls more gently than Sam.
- **T2:** Sam pulls more gently than Nora.
- **Notes:** 16w / 16w; 6w / 6w. Matched `target_polarity` twin of `AF12c` (`pulls harder` ↔ `pulls more gently`), holding contexts fixed.

---

### Sub-scenario 4.4: `aligned_vs_opposing` (4 pairs)

### AF13a (`aligned_vs_opposing` | `cart_together_vs_opposite` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Two friends push a resting cart equally hard in the same direction.
- **C2:** Two friends push a resting cart equally hard in opposite directions.
- **T1:** The cart starts rolling.
- **T2:** The cart stays still.
- **Notes:** 12w / 11w; 4w / 4w. Single-object baseline contrasting aligned vs. opposing equal pushes.

### AF13b (`aligned_vs_opposing` | `sleds_aligned_vs_opposing_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two sleds rest on ice. Pairs pull equally: together on the red sled, against each other on the blue.
- **C2:** Two sleds rest on ice. Pairs pull equally: together on the blue sled, against each other on the red.
- **T1:** Only the red sled starts sliding.
- **T2:** Only the blue sled starts sliding.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### AF13c (`aligned_vs_opposing` | `tugboats_barge_alignment` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Two matched tugboats pull a stationary barge equally hard in the same direction.
- **C2:** Two matched tugboats pull a stationary barge equally hard in opposite directions.
- **T1:** The barge starts moving.
- **T2:** The barge stays still.
- **Notes:** 13w / 12w; 4w / 4w. Non-human marine scene contrasting aligned vs. opposing equal towing forces.

### AF13d (`aligned_vs_opposing` | `cart_together_vs_opposite` | `antonym__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AF13a`)
- **C1:** Two friends push a resting cart equally hard in the same direction.
- **C2:** Two friends push a resting cart equally hard in opposite directions.
- **T1:** The cart does not stay still.
- **T2:** The cart does not start rolling.
- **Notes:** 12w / 11w; 6w / 6w. Matched negated-target twin of `AF13a`, holding contexts fixed.

---

## Skill 5: `applied_force_dissociation` (`AF14a–AF16d`, 3 sub-scenarios, 16 pairs)

### Sub-scenario 5.1: `size_vs_mass` (6 pairs)

### AF14a (`size_vs_mass` | `size_mass_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AF14b` | `grid=AF14` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Maya pushes two blocks on ice equally hard: the small light red one and big heavy blue one.
- **C2:** Maya pushes two blocks on ice equally hard: the small light blue one and big heavy red one.
- **T1:** The red block speeds up faster.
- **T2:** The blue block speeds up faster.
- **Notes:** 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `AF14b` on identical targets.

### AF14b (`size_vs_mass` | `size_mass_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AF14a` | `grid=AF14` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Maya pushes two blocks on ice equally hard: the big light red one and small heavy blue one.
- **C2:** Maya pushes two blocks on ice equally hard: the big light blue one and small heavy red one.
- **T1:** The red block speeds up faster.
- **T2:** The blue block speeds up faster.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting-cue twin of `AF14a`; dissociates mass from visual size.

### AF14c (`size_vs_mass` | `foam_vs_iron_baseline` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** On ice, Ben gives a huge light foam box a gentle push.
- **C2:** On ice, Ben gives a small heavy iron block a gentle push.
- **T1:** The object speeds up quickly.
- **T2:** The object barely speeds up.
- **Notes:** 12w / 12w; 5w / 5w. Short single-object size-vs-mass dissociation baseline.

### AF14d (`size_vs_mass` | `dog_leash_suitcase` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A dog gently tugs a leash tied to a huge light wheeled suitcase at rest.
- **C2:** A dog gently tugs a leash tied to a small heavy wheeled suitcase at rest.
- **T1:** The suitcase rolls quickly.
- **T2:** The suitcase barely rolls.
- **Notes:** 15w / 15w; 4w / 4w. Non-human pulling agent (`dog` on `leash`) with a wheeled household object dissociating visual size from mass.

### AF14e (`size_vs_mass` | `size_mass_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=aligned` | `mention_order=secondary_first` | `matched=AF14a,AF14f` | `grid=AF14` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Maya pushes two blocks on ice equally hard: the big heavy blue one and small light red one.
- **C2:** Maya pushes two blocks on ice equally hard: the big heavy red one and small light blue one.
- **T1:** The red block speeds up faster.
- **T2:** The blue block speeds up faster.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `AF14a` (aligned, winning block second); forms 2×2 grid with `AF14a`, `AF14b`, `AF14f`.

### AF14f (`size_vs_mass` | `size_mass_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=conflicting` | `mention_order=secondary_first` | `matched=AF14b,AF14e` | `grid=AF14` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Maya pushes two blocks on ice equally hard: the small heavy blue one and big light red one.
- **C2:** Maya pushes two blocks on ice equally hard: the small heavy red one and big light blue one.
- **T1:** The red block speeds up faster.
- **T2:** The blue block speeds up faster.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `AF14b` (conflicting, winning block second); forms 2×2 grid with `AF14a`, `AF14b`, `AF14e`.

---

### Sub-scenario 5.2: `total_effort_vs_net_force` (6 pairs)

### AF15a (`total_effort_vs_net_force` | `adults_balanced_vs_child` | `effort_net_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** On ice, two adults push against both sides of a stationary sled equally hard.
- **C2:** On ice, one child gives one end of a stationary sled a single gentle push.
- **T1:** The sled stays still.
- **T2:** The sled starts sliding.
- **Notes:** 14w / 15w; 4w / 4w. Dissociates total applied effort/headcount from nonzero net force.

### AF15b (`total_effort_vs_net_force` | `effort_vs_net_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two sleds rest on ice. Equal hard pulls oppose on the red sled, while one gentle pull tugs the blue.
- **C2:** Two sleds rest on ice. Equal hard pulls oppose on the blue sled, while one gentle pull tugs the red.
- **T1:** Only the blue sled starts sliding.
- **T2:** Only the red sled starts sliding.
- **Notes:** 20w / 20w; 6w / 6w. Exact word-bag swap querying the single gentle pull over the two hard opposing pulls.

### AF15c (`total_effort_vs_net_force` | `canoe_adults_vs_child` | `effort_net_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** On a calm lake, two adults shove a stationary canoe simultaneously with equal and opposite forces.
- **C2:** On a calm lake, one child gives one end of a stationary canoe a light tap.
- **T1:** The canoe stays still.
- **T2:** The canoe starts drifting.
- **Notes:** 16w / 16w; 4w / 4w. Calm-water zero-static-friction scene dissociating total effort from nonzero net force.

### AF15d (`total_effort_vs_net_force` | `effort_vs_net_swap` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=primary_first` | `matched=AF15b`)
- **C1:** Two sleds rest on ice. One gentle pull tugs the blue sled, while equal hard pulls oppose on the red.
- **C2:** Two sleds rest on ice. One gentle pull tugs the red sled, while equal hard pulls oppose on the blue.
- **T1:** Only the blue sled starts sliding.
- **T2:** Only the red sled starts sliding.
- **Notes:** 20w / 20w; 6w / 6w. Matched clause-order twin of `AF15b`, preserving exact word bag while naming the moving sled first.

### AF15e (`total_effort_vs_net_force` | `canoe_adults_vs_child` | `effort_net_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF15c`)
- **C1:** On a calm lake, two adults shove a stationary canoe simultaneously with equal and opposite forces.
- **C2:** On a calm lake, one child gives one end of a stationary canoe a light tap.
- **T1:** The canoe remains motionless.
- **T2:** The canoe begins to move.
- **Notes:** 16w / 16w; 4w / 5w. Matched target-synonym twin of `AF15c` (`stays still`/`starts drifting` ↔ `remains motionless`/`begins to move`).

### AF15f (`total_effort_vs_net_force` | `adults_balanced_vs_child` | `effort_net_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AF15a`)
- **C1:** On ice, two adults push against both sides of a stationary sled equally hard.
- **C2:** On ice, one child gives one end of a stationary sled a single gentle push.
- **T1:** The sled does not start sliding.
- **T2:** The sled does not stay still.
- **Notes:** 14w / 15w; 6w / 6w. Matched negated-target twin of `AF15a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 5.3: `contact_side_vs_action` (4 pairs)

### AF16a (`contact_side_vs_action` | `back_push_vs_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A wagon rolls past. Sam lightly pushes on the wagon's back.
- **C2:** A wagon rolls past. Sam lightly pulls on the wagon's back.
- **T1:** The wagon speeds up.
- **T2:** The wagon slows down.
- **Notes:** 11w / 11w; 4w / 4w. Fixed contact side (`back`); flips action (`pushes` ↔ `pulls`).

### AF16b (`contact_side_vs_action` | `front_pull_vs_push` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A sled glides past on ice. Nora lightly pulls on the sled's front.
- **C2:** A sled glides past on ice. Nora lightly pushes on the sled's front.
- **T1:** The sled speeds up.
- **T2:** The sled slows down.
- **Notes:** 13w / 13w; 4w / 4w. Fixed contact side (`front`); together with `AF16a` defeats both `side → outcome` and `action → outcome` shortcuts.

### AF16c (`contact_side_vs_action` | `front_action_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two carts roll past. Leo lightly pulls the red cart's front and pushes the blue cart's front.
- **C2:** Two carts roll past. Leo lightly pulls the blue cart's front and pushes the red cart's front.
- **T1:** The red cart speeds up.
- **T2:** The blue cart speeds up.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap holding contact side (`front`) constant across both carts.

### AF16d (`contact_side_vs_action` | `back_push_vs_pull` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF16a`)
- **C1:** A wagon rolled past. Sam lightly pushed on the wagon's back.
- **C2:** A wagon rolled past. Sam lightly pulled on the wagon's back.
- **T1:** The wagon sped up.
- **T2:** The wagon slowed down.
- **Notes:** 11w / 11w; 4w / 4w. Matched past-tense twin of `AF16a`.
