# Physical dynamics: fluid_drag_and_lift

Compiled release `physical_dynamics_v0_4` containing **191 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **124 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `fluid_drag_and_lift` | `shape_area_and_falling_drag` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `fluid_drag_and_lift` | `medium_thickness_and_fluid_drag` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `fluid_drag_and_lift` | `wind_currents_and_fluid_push` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `fluid_drag_and_lift` | `gliding_lift_and_active_flight` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `fluid_drag_and_lift` | `fluid_drag_and_lift_dissociation` | 4 | 24 | 39 (24 + 15) | 20.00% |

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
