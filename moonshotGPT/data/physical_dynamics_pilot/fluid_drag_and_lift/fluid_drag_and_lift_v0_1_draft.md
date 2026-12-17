# Fluid drag and lift family draft — v0.2 (191 pairs: 124 core + 67 matched controls)

Unscored design draft for `fluid_drag_and_lift`, Family 3 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`). The base set includes 13 linguistic controls per skill.

- **Weighting:** `domain (physical_dynamics) → family (fluid_drag_and_lift) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **exposed-area and streamlining drag, fluid density/viscosity drag, wind/fan/current fluid push, aerodynamic/hydrodynamic lift and active thrust, and drag/lift cue dissociations** across air (`medium=gas`), liquids (`medium=liquid`), and air-vs-water contrasts (`medium=mixed`) in five everyday settings (`outdoors_wind_sky`, `household_everyday`, `water_swimming_boating`, `sports_recreation`, `workshop_transit`).
- **Explicit boundary exclusions:**
  - **No solid-on-solid friction, grip, or traction** → covered in `physical_interactions_pilot` (`friction`).
  - **No static/density-driven floating or sinking in still fluids** → covered in Family 2 (`buoyancy_and_density`), except in Skill 5.3 where drag is explicitly dissociated from buoyancy.
  - **No negligible-drag free fall or gravity slopes** → covered in Family 1 (`gravity_and_slopes`).
  - **No biological species trivia or appliance switch-state hops** → flight/gliding is grounded directly in physical airflow, wing posture, or blade/thrust motion (`spinning blades` vs. `stopped blades`, `steady fan draft` vs. `still air`).
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`.
- **Scene minimalism & length caps:** Core baselines and `reverse_diagnostic`s use **1 object + 1 fluid environment**; a 2nd entity is added only for exact word-bag `role_swap__variable_swap` binding controls and Skill 5 `cue_alignment` dissociations. Contexts `<= 20` words (`|C1 - C2| <= 2`), 100% standalone; targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/hyphenated jargon (`edge-on`/`broad-side`); never call color-differentiated pairs `"identical"`; 1-step; see the separate physical determinacy review.

In addition to the 65 base controls, Skill 5 includes 2 matched variants for the crossed comparisons. See the domain README for scoring.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Pairs |
| --- | --- | --- | --- | ---: |
| `shape_area_and_falling_drag` | `spread_vs_compact_fall`, `open_canopy_vs_closed_drag`, `streamlined_vs_blunt_motion_in_fluid`, `reverse_shape_drag_inference` | Drafted | `FD01a–FD04k` | 38 (25 core + 13 ctrl) |
| `medium_thickness_and_fluid_drag` | `falling_in_air_vs_water`, `thin_vs_thick_liquid_drag`, `sweeping_through_air_vs_water`, `reverse_fluid_drag_inference` | Drafted | `FD05a–FD08k` | 38 (25 core + 13 ctrl) |
| `wind_currents_and_fluid_push` | `wind_and_airflow_drift`, `surface_area_and_flow_catch`, `with_vs_against_fluid_flow`, `reverse_fluid_flow_inference` | Drafted | `FD09a–FD12k` | 38 (25 core + 13 ctrl) |
| `gliding_lift_and_active_flight` | `airflow_lift_and_gliding`, `active_thrust_and_hovering`, `wings_spread_gliding_vs_tucked_drop`, `reverse_lift_or_flight_inference` | Drafted | `FD13a–FD16k` | 38 (25 core + 13 ctrl) |
| `fluid_drag_and_lift_dissociation` | `area_vs_weight_in_air`, `same_mass_shape_in_air`, `drag_vs_buoyancy_in_air`, `orientation_vs_size_drag` | Drafted | `FD17a–FD20k` | 39 (24 core + 15 ctrl) |
| **Total** | **20 sub-scenarios** | **Drafted** | **`FD01a–FD20k`** | **191 (124 core + 67 ctrl)** |

---

## Skill 1: `shape_area_and_falling_drag` (`FD01a–FD04k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how exposed surface area and streamlining govern fluid drag—wide, flat, spread-out, or open shapes catch far more air or water and slow down sharply, whereas compact, rolled, tucked, or thin-edge shapes cut through cleanly and move or fall fast.*

### Sub-scenario 1.1: `spread_vs_compact_fall` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding mass and material fixed, spreading an object wide and flat catches far more air so it drifts down slowly, whereas rolling, wadding, or packing it into a compact shape lets it drop fast.*

### FD01a (`spread_vs_compact_fall` | `bedsheet_spread_vs_bundled_balcony` | `shape_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Maya releases a cotton bedsheet spread out flat off a high balcony.
- **C2:** Maya releases a cotton bedsheet rolled into a tight bundle off a high balcony.
- **T1:** The bedsheet drifts down slowly.
- **T2:** The bedsheet drops down fast.
- **Notes:** 12w / 14w; 5w / 5w. Subject-first comma-free baseline isolating spread area vs. compact bundle on the same bedsheet.

### FD01b (`spread_vs_compact_fall` | `paper_sheet_flat_vs_ball_stairs` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Leo lets go of a wide unfolded sheet of notebook paper from a loft.
- **C2:** Leo lets go of a tightly crumpled ball of notebook paper from a loft.
- **T1:** The paper flutters down gently.
- **T2:** The paper plunges straight down.
- **Notes:** 14w / 14w; 5w / 5w. Everyday paper anchor holding verb (`lets go of`) fixed without commas.

### FD01c (`spread_vs_compact_fall` | `jacket_spread_vs_packed_cliff` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Sam holds a light rain jacket wide open off a bridge and lets go.
- **C2:** Sam holds a light rain jacket packed tight off a bridge and lets go.
- **T1:** The jacket glides down slowly.
- **T2:** The jacket falls down swiftly.
- **Notes:** 14w / 14w; 5w / 5w. Outdoor bridge scene contrasting open rain jacket against packed tight jacket.

### FD01d (`spread_vs_compact_fall` | `cardboard_flat_vs_folded_stadium` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Nora drops a wide flat foam mat off the top bleacher row.
- **C2:** Nora drops a tightly rolled foam mat off the top bleacher row.
- **T1:** The mat floats slowly downward.
- **T2:** The mat plummets rapidly downward.
- **Notes:** 12w / 12w; 5w / 5w. Sports bleacher scene contrasting flat wide mat against tightly rolled mat.

### FD01e (`spread_vs_compact_fall` | `tarps_spread_vs_packed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two equal-weight tarps fall off a roof. The brown is spread flat and the gray packed tight.
- **C2:** Two equal-weight tarps fall off a roof. The gray is spread flat and the brown packed tight.
- **T1:** The gray tarp lands first.
- **T2:** The brown tarp lands first.
- **Notes:** 17w / 17w; 5w / 5w. Two-sentence comma-free exact word-bag swap (`brown` ↔ `gray`) querying the second-mentioned compact tarp.

### FD01f (`spread_vs_compact_fall` | `cloth_squares_pool_deck_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Eli drops matching towels from a pier deck. The purple hangs wide open while the teal is knotted tight.
- **C2:** Eli drops matching towels from a pier deck. The teal hangs wide open while the purple is knotted tight.
- **T1:** The purple towel lands later.
- **T2:** The teal towel lands later.
- **Notes:** 19w / 19w; 5w / 5w. Two-sentence comma-free exact word-bag swap (`purple` ↔ `teal`) querying the slower spread towel.

### FD01g (`spread_vs_compact_fall` | `tarps_spread_vs_packed_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=FD01e` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two equal-weight tarps fall off a roof. The gray is packed tight and the brown spread flat.
- **C2:** Two equal-weight tarps fall off a roof. The brown is packed tight and the gray spread flat.
- **T1:** The gray tarp lands first.
- **T2:** The brown tarp lands first.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `FD01e`, preserving every word while naming the faster packed tarp first.

### FD01h (`spread_vs_compact_fall` | `bedsheet_spread_vs_bundled_balcony` | `shape_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FD01a` | `medium=gas` | `setting=household_everyday`)
- **C1:** A cotton bedsheet spread out flat is released by Maya off a high balcony.
- **C2:** A cotton bedsheet rolled into a tight bundle is released by Maya off a high balcony.
- **T1:** The bedsheet drifts down slowly.
- **T2:** The bedsheet drops down fast.
- **Notes:** 14w / 16w; 5w / 5w. Matched passive-voice twin of `FD01a`, holding targets fixed.

### FD01i (`spread_vs_compact_fall` | `cardboard_flat_vs_folded_stadium` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD01d` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Nora lets go of a broad flat foam mat off the top bleacher row.
- **C2:** Nora lets go of a compact coiled foam mat off the top bleacher row.
- **T1:** The mat floats slowly downward.
- **T2:** The mat plummets rapidly downward.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `FD01d`, holding targets fixed.

---

### Sub-scenario 1.2: `open_canopy_vs_closed_drag` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Opening a wide air-catching canopy, bag, or dome slows a falling load dramatically compared to keeping it packed, folded, or twisted shut.*

### FD02a (`open_canopy_vs_closed_drag` | `supply_crate_canopy_open_vs_packed` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** A heavy supply crate falls through calm sky with its wide canopy fully open.
- **C2:** A heavy supply crate falls through calm sky with its wide canopy packed shut.
- **T1:** The crate descends slowly.
- **T2:** The crate plunges rapidly.
- **Notes:** 14w / 14w; 4w / 4w. Subject-first scene focusing on open vs. packed canopy area without relying on `"parachute"`.

### FD02b (`open_canopy_vs_closed_drag` | `umbrella_open_vs_shut_balcony` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Ana lets go of a wide open umbrella off a third-floor porch.
- **C2:** Ana lets go of a tightly closed umbrella off a third-floor porch.
- **T1:** The umbrella drifts down gently.
- **T2:** The umbrella drops straight fast.
- **Notes:** 12w / 12w; 5w / 5w. Everyday umbrella anchor using subject-first comma-free wording.

### FD02c (`open_canopy_vs_closed_drag` | `parachute_pack_open_vs_stowed_jump` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** High above a meadow, a skydiver's wide parachute billows completely open.
- **C2:** High above a meadow, a skydiver's wide parachute remains stowed inside its pack.
- **T1:** The skydiver slows to a gentle descent.
- **T2:** The skydiver falls at blistering speed.
- **Notes:** 11w / 13w; 7w / 6w. Familiar parachute anchor paired with non-cliché canopy scenes.

### FD02d (`open_canopy_vs_closed_drag` | `boat_sea_anchor_open_vs_folded` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Towed behind a moving boat, a canvas drag cone opens wide underwater.
- **C2:** Towed behind a moving boat, a canvas drag cone stays folded slim underwater.
- **T1:** The cone pulls back hard on the line.
- **T2:** The cone slips smoothly through the water.
- **Notes:** 12w / 13w; 8w / 7w. Underwater canopy drag (`medium=liquid`) extending open-vs-folded drag beyond air.

### FD02e (`open_canopy_vs_closed_drag` | `plastic_bags_open_vs_twisted_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=household_everyday`)
- **C1:** Two plastic bags tied to matching keys drop. The striped opens wide and the spotted stays twisted tight.
- **C2:** Two plastic bags tied to matching keys drop. The spotted opens wide and the striped stays twisted tight.
- **T1:** The striped bag drifts down slower.
- **T2:** The spotted bag drifts down slower.
- **Notes:** 18w / 18w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) with everyday non-cliché objects.

### FD02f (`open_canopy_vs_closed_drag` | `cargo_chutes_drop_zone_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two tool boxes drop from a crane. The navy chute opens wide while the maroon chute stays bundled shut.
- **C2:** Two tool boxes drop from a crane. The maroon chute opens wide while the navy chute stays bundled shut.
- **T1:** The maroon box hits the ground sooner.
- **T2:** The navy box hits the ground sooner.
- **Notes:** 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) querying the faster bundled box.

### FD02g (`open_canopy_vs_closed_drag` | `supply_crate_canopy_open_vs_packed` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD02a` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** A heavy supply crate falls through calm sky with its wide canopy fully open.
- **C2:** A heavy supply crate falls through calm sky with its wide canopy packed shut.
- **T1:** The crate drifts downward gently.
- **T2:** The crate drops downward swiftly.
- **Notes:** 14w / 14w; 5w / 5w. Matched target-synonym twin of `FD02a`, holding contexts fixed.

### FD02h (`open_canopy_vs_closed_drag` | `umbrella_open_vs_shut_balcony` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD02b` | `medium=gas` | `setting=household_everyday`)
- **C1:** Ana lets go of a wide open umbrella off a third-floor porch.
- **C2:** Ana lets go of a tightly closed umbrella off a third-floor porch.
- **T1:** The umbrella does not drop straight fast.
- **T2:** The umbrella does not drift down gently.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `FD02b` on negation-free contexts.

### FD02i (`open_canopy_vs_closed_drag` | `boat_sea_anchor_open_vs_folded` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FD02d` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Towed behind a moving boat, a canvas drag cone opened wide underwater.
- **C2:** Towed behind a moving boat, a canvas drag cone stayed folded slim underwater.
- **T1:** The cone pulled back hard on the line.
- **T2:** The cone slipped smoothly through the water.
- **Notes:** 12w / 13w; 8w / 7w. Matched past-tense twin of `FD02d`.

---

### Sub-scenario 1.3: `streamlined_vs_blunt_motion_in_fluid` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Moving through air or water, a narrow, pointed, crouched, or thin-edge shape cuts through with little drag, whereas a wide, blunt, upright, or flat-face shape meets heavy fluid drag.*

### FD03a (`streamlined_vs_blunt_motion_in_fluid` | `cyclist_crouched_vs_upright_track` | `posture_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Nora speeds along a flat track crouched low and narrow over her handlebars.
- **C2:** Nora speeds along a flat track sitting tall and wide on her seat.
- **T1:** She cuts through the air easily.
- **T2:** She pushes against heavy air drag.
- **Notes:** 13w / 13w; 6w / 6w. Comma-free sports streamlining scene contrasting narrow crouched posture against wide upright frontal area.

### FD03b (`streamlined_vs_blunt_motion_in_fluid` | `train_pointed_vs_flat_nose` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A fast express train runs along a straight rail with a sleek pointed nose.
- **C2:** A fast express train runs along a straight rail with a flat boxy front.
- **T1:** Air parts smoothly around the train.
- **T2:** Air pushes hard against the train.
- **Notes:** 14w / 14w; 6w / 6w. Transit streamlining contrast comparing sleek pointed front against flat boxy front.

### FD03c (`streamlined_vs_blunt_motion_in_fluid` | `diver_streamlined_vs_sprawled_pool` | `posture_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Eli pushes off a pool wall stretched straight and narrow like a spear.
- **C2:** Eli pushes off a pool wall with arms and legs spread wide apart.
- **T1:** He glides far across the pool.
- **T2:** He slows to a halt quickly.
- **Notes:** 13w / 13w; 6w / 6w. Swimming hydrodynamics scene testing streamlined glide vs. wide spread braking.

### FD03d (`streamlined_vs_blunt_motion_in_fluid` | `hand_flat_vs_edge_car_window` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Sam holds a flat wooden board thin edge forward into a steady wind.
- **C2:** Sam holds a flat wooden board wide face forward into a steady wind.
- **T1:** The wind slides past with little push.
- **T2:** The wind shoves back with strong drag.
- **Notes:** 13w / 13w; 7w / 7w. Plain everyday `thin edge forward` vs. `wide face forward` phrasing without hyphens or commas.

### FD03e (`streamlined_vs_blunt_motion_in_fluid` | `paddles_edge_vs_flat_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two paddles sweep underwater equally fast. The crimson cuts thin edge first while the violet moves wide face first.
- **C2:** Two paddles sweep underwater equally fast. The violet cuts thin edge first while the crimson moves wide face first.
- **T1:** The violet paddle meets heavier water drag.
- **T2:** The crimson paddle meets heavier water drag.
- **Notes:** 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) avoiding `"edge-on"`/`"broad-side"`.

### FD03f (`streamlined_vs_blunt_motion_in_fluid` | `trays_fan_stream_orientation_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=household_everyday`)
- **C1:** Two kitchen trays face a steady fan blast. The dotted turns narrow edge forward and the plain flat face forward.
- **C2:** Two kitchen trays face a steady fan blast. The plain turns narrow edge forward and the dotted flat face forward.
- **T1:** The plain tray feels stronger air push.
- **T2:** The dotted tray feels stronger air push.
- **Notes:** 20w / 20w; 7w / 7w. Two-sentence household exact word-bag swap (`dotted` ↔ `plain`) testing orientation in a fan stream.

### FD03g (`streamlined_vs_blunt_motion_in_fluid` | `paddles_edge_vs_flat_water_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FD03e` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two paddles sweep underwater equally fast. The crimson cuts thin edge first while the violet moves wide face first.
- **C2:** Two paddles sweep underwater equally fast. The violet cuts thin edge first while the crimson moves wide face first.
- **T1:** The crimson paddle slices through more easily.
- **T2:** The violet paddle slices through more easily.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `FD03e`, querying the streamlined paddle instead.

### FD03h (`streamlined_vs_blunt_motion_in_fluid` | `train_pointed_vs_flat_nose` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD03b` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A speedy express train glides along a straight rail with a sharp tapered nose.
- **C2:** A speedy express train glides along a straight rail with a blunt square front.
- **T1:** Air parts smoothly around the train.
- **T2:** Air pushes hard against the train.
- **Notes:** 14w / 14w; 6w / 6w. Matched synonym-predicate twin of `FD03b`, holding targets fixed.

### FD03i (`streamlined_vs_blunt_motion_in_fluid` | `diver_streamlined_vs_sprawled_pool` | `posture_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD03c` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Eli pushes off a pool wall stretched straight and narrow like a spear.
- **C2:** Eli pushes off a pool wall with arms and legs spread wide apart.
- **T1:** He does not slow to a quick halt.
- **T2:** He does not glide far across the pool.
- **Notes:** 13w / 13w; 8w / 8w. Matched negated-target twin of `FD03c` on negation-free contexts.

---

### Sub-scenario 1.4: `reverse_shape_drag_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing which equal-weight object drifted down slowly vs. dropped fast in air, or cut through fluid cleanly vs. met heavy drag, reveals which was spread wide/open/flat-face vs. packed compact/pointed/thin-edge.*

### FD04a (`reverse_shape_drag_inference` | `boat_bow_drag_shape_reverse` | `outcome_swap__shape_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** A wooden boat moves across a calm lake and slices cleanly with little drag.
- **C2:** A wooden boat moves across a calm lake and plows sluggishly with heavy drag.
- **T1:** The boat has a narrow pointed bow.
- **T2:** The boat has a wide flat front.
- **Notes:** 14w / 14w; 7w / 7w. Comma-free reverse streamlining diagnostic in water with zero shape words in contexts.

### FD04b (`reverse_shape_drag_inference` | `swimmer_glide_posture_reverse` | `outcome_swap__posture_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Maya kicks off a pool wall and glides effortlessly across half the lane.
- **C2:** Maya kicks off a pool wall and slows abruptly within a short stretch.
- **T1:** Maya kept her body narrow and straight.
- **T2:** Maya spread her arms and legs wide.
- **Notes:** 13w / 13w; 7w / 7w. Swimming reverse diagnostic inferring streamlined vs. wide posture from glide distance.

### FD04c (`reverse_shape_drag_inference` | `cloth_drop_fold_reverse` | `outcome_swap__shape_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Dropped from a stairwell landing, a linen napkin drifts slowly side to side.
- **C2:** Dropped from a stairwell landing, a linen napkin drops straight and fast.
- **T1:** The napkin is unfolded flat.
- **T2:** The napkin is wadded tight.
- **Notes:** 13w / 12w; 5w / 5w. Household reverse diagnostic inferring unfolded vs. wadded cloth from fall behavior.

### FD04d (`reverse_shape_drag_inference` | `crate_chute_speed_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Released from a cargo plane, a heavy supply box drifts steadily down at gentle speed.
- **C2:** Released from a cargo plane, a heavy supply box plummets toward the runway at huge speed.
- **T1:** Its wide canopy opened fully.
- **T2:** Its wide canopy stayed shut.
- **Notes:** 15w / 16w; 5w / 5w. Transit reverse diagnostic inferring open vs. shut canopy from fall speed.

### FD04e (`reverse_shape_drag_inference` | `blankets_tower_drop_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Matching wool blankets fall off a tower. The tan drifts slowly while the pink drops fast.
- **C2:** Matching wool blankets fall off a tower. The pink drifts slowly while the tan drops fast.
- **T1:** The tan blanket is spread out flat.
- **T2:** The pink blanket is spread out flat.
- **Notes:** 16w / 16w; 7w / 7w. Two-sentence exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring spread shape.

### FD04f (`reverse_shape_drag_inference` | `paddles_water_effort_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two matching oars pull through pond water. The red cuts easily while the blue strains against heavy drag.
- **C2:** Two matching oars pull through pond water. The blue cuts easily while the red strains against heavy drag.
- **T1:** The blue oar faces wide side forward.
- **T2:** The red oar faces wide side forward.
- **Notes:** 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`red` ↔ `blue`) reverse diagnostic inferring flat-face orientation.

### FD04g (`reverse_shape_drag_inference` | `cyclists_track_air_drag_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Coasting equally fast on a windless track, the green cyclist slows soon while the yellow glides far ahead.
- **C2:** Coasting equally fast on a windless track, the yellow cyclist slows soon while the green glides far ahead.
- **T1:** The green cyclist sits upright and wide.
- **T2:** The yellow cyclist sits upright and wide.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `yellow`) reverse diagnostic inferring upright posture from faster air-drag slowing.

### FD04h (`reverse_shape_drag_inference` | `paddles_water_effort_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=FD04f` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two matching oars pull through pond water. The blue strains against heavy drag while the red cuts easily.
- **C2:** Two matching oars pull through pond water. The red strains against heavy drag while the blue cuts easily.
- **T1:** The blue oar faces wide side forward.
- **T2:** The red oar faces wide side forward.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `FD04f`, preserving every word while naming the queried oar first.

### FD04i (`reverse_shape_drag_inference` | `boat_bow_drag_shape_reverse` | `outcome_swap__shape_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD04a` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** A wooden boat moves across a calm lake and slices cleanly with little drag.
- **C2:** A wooden boat moves across a calm lake and plows sluggishly with heavy drag.
- **T1:** The boat sports a slim tapered bow.
- **T2:** The boat sports a broad blunt nose.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym twin of `FD04a`, holding contexts fixed.

### FD04j (`reverse_shape_drag_inference` | `blankets_tower_drop_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FD04e` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Matching wool blankets fall off a tower. The tan drifts slowly while the pink drops fast.
- **C2:** Matching wool blankets fall off a tower. The pink drifts slowly while the tan drops fast.
- **T1:** The pink blanket is rolled compact and tight.
- **T2:** The tan blanket is rolled compact and tight.
- **Notes:** 16w / 16w; 8w / 8w. Matched converse-polarity twin of `FD04e`, querying the fast-dropping blanket instead.

### FD04k (`reverse_shape_drag_inference` | `cloth_drop_fold_reverse` | `outcome_swap__shape_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FD04c` | `medium=gas` | `setting=household_everyday`)
- **C1:** Dropped from a stairwell landing, a linen napkin drifted slowly side to side.
- **C2:** Dropped from a stairwell landing, a linen napkin dropped straight and fast.
- **T1:** The napkin was unfolded flat.
- **T2:** The napkin was wadded tight.
- **Notes:** 13w / 12w; 5w / 5w. Matched past-tense twin of `FD04c`.

---

## Skill 2: `medium_thickness_and_fluid_drag` (`FD05a–FD08k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how fluid density and thickness (air vs. water vs. thick viscous liquids) control drag on moving, falling, towed, or swept objects—denser and thicker fluids oppose motion far more strongly than thin air or water.*

### Sub-scenario 2.1: `falling_in_air_vs_water` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A dense object that sinks in both air and water gains speed rapidly when falling through thin air yet settles down much more slowly through denser water because water creates far stronger drag.*

### FD05a (`falling_in_air_vs_water` | `coin_air_vs_lake_fall` | `medium_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** Eli releases a flat metal coin into open air from a high dock.
- **C2:** Eli releases a flat metal coin beneath the surface of a deep lake.
- **T1:** As it drops, the coin gains speed rapidly.
- **T2:** As it drops, the coin settles down slowly.
- **Notes:** 13w / 13w; 8w / 8w. Ongoing-descent wording makes air vs. water drag unmistakable on a flat coin with zero `air`/`water` echo in targets.

### FD05b (`falling_in_air_vs_water` | `pebble_balcony_vs_pool_drop` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Maya lets a flat river stone fall through open air down a deep pit.
- **C2:** Maya lets a flat river stone fall through clear water down a deep pool.
- **T1:** The stone accelerates fast as it drops.
- **T2:** The stone sinks slowly as it drops.
- **Notes:** 14w / 14w; 7w / 7w. Holds verb (`lets ... fall`) fixed across pit air vs. pool water.

### FD05c (`falling_in_air_vs_water` | `button_air_vs_bath_drop` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=household_everyday`)
- **C1:** A heavy glass button slips from Nora's fingers into open bathroom air.
- **C2:** A heavy glass button slips from Nora's fingers beneath deep bath water.
- **T1:** The button drops in a flash.
- **T2:** The button drifts down at a slow pace.
- **Notes:** 12w / 12w; 6w / 8w. Everyday bathroom scene with zero commas and zero `air`/`water` in targets.

### FD05d (`falling_in_air_vs_water` | `acorn_air_vs_pond_fall` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=outdoors_wind_sky`)
- **C1:** A dense wet pebble falls through still air beside a cliff wall.
- **C2:** A dense wet pebble falls through still water inside a deep spring.
- **T1:** The pebble picks up speed swiftly.
- **T2:** The pebble sinks down gently.
- **Notes:** 12w / 12w; 6w / 5w. Nature contrast isolating air vs. water drag on a dense pebble.

### FD05e (`falling_in_air_vs_water` | `keys_air_vs_water_tube_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** Matching brass keys drop down tall tubes. The navy falls through air and the maroon falls through water.
- **C2:** Matching brass keys drop down tall tubes. The maroon falls through air and the navy falls through water.
- **T1:** The navy key reaches the bottom first.
- **T2:** The maroon key reaches the bottom first.
- **Notes:** 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) contrasting fall speed through air vs. water.

### FD05f (`falling_in_air_vs_water` | `washers_shaft_air_vs_tank_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** Two metal washers drop equal heights. The striped drops in water while the spotted drops in open air.
- **C2:** Two metal washers drop equal heights. The spotted drops in water while the striped drops in open air.
- **T1:** The striped washer takes longer to reach bottom.
- **T2:** The spotted washer takes longer to reach bottom.
- **Notes:** 18w / 18w; 8w / 8w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) querying the slower water-dropped washer.

### FD05g (`falling_in_air_vs_water` | `keys_air_vs_water_tube_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FD05e` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** Matching brass keys drop down tall tubes. The maroon falls through water and the navy falls through air.
- **C2:** Matching brass keys drop down tall tubes. The navy falls through water and the maroon falls through air.
- **T1:** The navy key reaches the bottom first.
- **T2:** The maroon key reaches the bottom first.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `FD05e`, preserving every word while naming the air-falling key second.

### FD05h (`falling_in_air_vs_water` | `coin_air_vs_lake_fall` | `medium_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FD05a` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** A flat metal coin is released by Eli into open air from a high dock.
- **C2:** A flat metal coin is released by Eli beneath the surface of a deep lake.
- **T1:** As it drops, the coin gains speed rapidly.
- **T2:** As it drops, the coin settles down slowly.
- **Notes:** 15w / 15w; 8w / 8w. Matched passive-voice twin of `FD05a`, holding targets fixed.

### FD05i (`falling_in_air_vs_water` | `acorn_air_vs_pond_fall` | `medium_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD05d` | `medium=mixed` | `setting=outdoors_wind_sky`)
- **C1:** A heavy wet pebble drops through calm air beside a cliff wall.
- **C2:** A heavy wet pebble drops through calm water inside a deep spring.
- **T1:** The pebble picks up speed swiftly.
- **T2:** The pebble sinks down gently.
- **Notes:** 12w / 12w; 6w / 5w. Matched synonym-predicate twin of `FD05d`, holding targets fixed.

---

### Sub-scenario 2.2: `thin_vs_thick_liquid_drag` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Stirring, pulling, lifting, wading, or dropping an object through thin watery liquid creates light drag and brisk motion, whereas moving through thick viscous liquid (batter, motor oil, honey, shampoo, mud) creates heavy drag and sluggish motion.*

### FD06a (`thin_vs_thick_liquid_drag` | `spoon_water_vs_batter_stir` | `fluid_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Maya stirs a wooden spoon steadily around a bowl of thin water.
- **C2:** Maya stirs a wooden spoon steadily around a bowl of thick batter.
- **T1:** The spoon glides with little drag.
- **T2:** The spoon pushes against heavy drag.
- **Notes:** 12w / 12w; 6w / 6w. Everyday kitchen stirring contrast holding verb (`stirs`) fixed with zero commas.

### FD06b (`thin_vs_thick_liquid_drag` | `toy_boat_tow_water_vs_mud` | `fluid_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=outdoors_wind_sky`)
- **C1:** Sam pulls a weighted toy boat by a string across clear thin pond water.
- **C2:** Sam pulls a weighted toy boat by a string across thick liquid mud.
- **T1:** The boat glides forward smoothly.
- **T2:** The boat drags forward sluggishly.
- **Notes:** 14w / 13w; 5w / 5w. Towing through thin water vs. thick mud (non-stirring motion through liquid).

### FD06c (`thin_vs_thick_liquid_drag` | `whisk_lifted_water_vs_honey` | `fluid_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Leo pulls a wire whisk straight upward through a deep jar of water.
- **C2:** Leo pulls a wire whisk straight upward through a deep jar of honey.
- **T1:** The whisk lifts easily.
- **T2:** The whisk pulls hard against drag.
- **Notes:** 13w / 13w; 4w / 6w. Lifting motion through thin water vs. thick honey.

### FD06d (`thin_vs_thick_liquid_drag` | `wader_clear_stream_vs_thick_sludge` | `fluid_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Ana walks knee-deep across a clear shallow bay of thin water.
- **C2:** Ana walks knee-deep across a soft shallow bog of thick mud.
- **T1:** Her legs swing forward easily.
- **T2:** Her legs strain against heavy drag.
- **Notes:** 11w / 11w; 5w / 6w. Wading motion through thin water vs. thick mud.

### FD06e (`thin_vs_thick_liquid_drag` | `rings_thin_vs_thick_fluid_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=workshop_transit`)
- **C1:** Matching metal rings drop into tall jars. The crimson enters a thin fluid and the violet a thick fluid.
- **C2:** Matching metal rings drop into tall jars. The violet enters a thin fluid and the crimson a thick fluid.
- **T1:** The violet ring sinks more slowly.
- **T2:** The crimson ring sinks more slowly.
- **Notes:** 19w / 19w; 6w / 6w. Property-grounded two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the slower thick-fluid ring.

### FD06f (`thin_vs_thick_liquid_drag` | `stirrers_oil_vs_water_vat_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=workshop_transit`)
- **C1:** Two rods sweep across vats at equal speed. The brown crosses thin water and the gray crosses thick oil.
- **C2:** Two rods sweep across vats at equal speed. The gray crosses thin water and the brown crosses thick oil.
- **T1:** The gray rod meets stronger drag.
- **T2:** The brown rod meets stronger drag.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) moving rods through water vs. thick motor oil.

### FD06g (`thin_vs_thick_liquid_drag` | `spoon_water_vs_batter_stir` | `fluid_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD06a` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Maya stirs a wooden spoon steadily around a bowl of thin water.
- **C2:** Maya stirs a wooden spoon steadily around a bowl of thick batter.
- **T1:** The spoon moves around smoothly.
- **T2:** The spoon strains against strong drag.
- **Notes:** 12w / 12w; 5w / 6w. Matched target-synonym twin of `FD06a`, holding contexts fixed.

### FD06h (`thin_vs_thick_liquid_drag` | `toy_boat_tow_water_vs_mud` | `fluid_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD06b` | `medium=liquid` | `setting=outdoors_wind_sky`)
- **C1:** Sam pulls a weighted toy boat by a string across clear thin pond water.
- **C2:** Sam pulls a weighted toy boat by a string across thick liquid mud.
- **T1:** The boat does not drag forward sluggishly.
- **T2:** The boat does not glide forward smoothly.
- **Notes:** 14w / 13w; 7w / 7w. Matched negated-target twin of `FD06b` on negation-free contexts.

### FD06i (`thin_vs_thick_liquid_drag` | `whisk_lifted_water_vs_honey` | `fluid_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FD06c` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Leo pulled a wire whisk straight upward through a deep jar of water.
- **C2:** Leo pulled a wire whisk straight upward through a deep jar of honey.
- **T1:** The whisk lifted easily.
- **T2:** The whisk pulled hard against drag.
- **Notes:** 13w / 13w; 4w / 6w. Matched past-tense twin of `FD06c`.

---

### Sub-scenario 2.3: `sweeping_through_air_vs_water` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Swinging an arm, oar, bat, stick, or hanging weight through open air meets minimal drag, whereas sweeping it submerged through water meets heavy fluid drag and slows rapidly.*

### FD07a (`sweeping_through_air_vs_water` | `jogger_arms_path_vs_pool` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Nora swings her arms briskly while jogging along an open dry path.
- **C2:** Nora swings her arms briskly while jogging chest-deep in a pool.
- **T1:** Her arms move forward effortlessly.
- **T2:** Her arms fight strong drag.
- **Notes:** 12w / 11w; 5w / 5w. Comma-free athletic contrast isolating water drag against arm motion.

### FD07b (`sweeping_through_air_vs_water` | `pendulum_air_vs_tank_swing` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** A hanging metal weight swings back and forth inside an empty dry tank.
- **C2:** A hanging metal weight swings back and forth inside a full water tank.
- **T1:** The weight keeps swinging for a long time.
- **T2:** The weight slows to a stop quickly.
- **Notes:** 13w / 13w; 8w / 7w. Hanging weight swinging in air vs. underwater.

### FD07c (`sweeping_through_air_vs_water` | `bat_swing_yard_vs_pool` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Ben swings a wooden bat at full force through calm yard air.
- **C2:** Ben swings a wooden bat at full force beneath deep pool water.
- **T1:** The bat whips around rapidly.
- **T2:** The bat moves around sluggishly.
- **Notes:** 12w / 12w; 5w / 5w. Everyday bat swing contrasting air vs. underwater drag.

### FD07d (`sweeping_through_air_vs_water` | `ladle_wave_air_vs_soup_pot` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=household_everyday`)
- **C1:** Maya sweeps a wide metal ladle swiftly across empty kitchen air.
- **C2:** Maya sweeps a wide metal ladle swiftly through a full pot of water.
- **T1:** Her wrist feels almost no resistance.
- **T2:** Her wrist feels a heavy tug.
- **Notes:** 11w / 13w; 6w / 6w. Household kitchen ladle sweep contrasting empty air vs. full pot of water.

### FD07e (`sweeping_through_air_vs_water` | `oars_air_vs_underwater_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** Two oars swing equally hard. The dotted sweeps through open air while the plain sweeps underwater.
- **C2:** Two oars swing equally hard. The plain sweeps through open air while the dotted sweeps underwater.
- **T1:** The plain oar slows down sooner.
- **T2:** The dotted oar slows down sooner.
- **Notes:** 16w / 16w; 6w / 6w. Two-sentence exact word-bag swap (`dotted` ↔ `plain`) querying the second-mentioned underwater oar.

### FD07f (`sweeping_through_air_vs_water` | `sticks_air_vs_stream_sweep_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=mixed` | `setting=outdoors_wind_sky`)
- **C1:** Eli sweeps two sticks equally fast. The tan slices through breezy air and the pink pushes through stream water.
- **C2:** Eli sweeps two sticks equally fast. The pink slices through breezy air and the tan pushes through stream water.
- **T1:** The pink stick meets stronger drag.
- **T2:** The tan stick meets stronger drag.
- **Notes:** 19w / 19w; 6w / 6w. Outdoor stream exact word-bag swap (`tan` ↔ `pink`).

### FD07g (`sweeping_through_air_vs_water` | `oars_air_vs_underwater_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FD07e` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** Two oars swing equally hard. The dotted sweeps through open air while the plain sweeps underwater.
- **C2:** Two oars swing equally hard. The plain sweeps through open air while the dotted sweeps underwater.
- **T1:** The dotted oar slices through more freely.
- **T2:** The plain oar slices through more freely.
- **Notes:** 16w / 16w; 7w / 7w. Matched converse-polarity twin of `FD07e`, querying the open-air oar instead.

### FD07h (`sweeping_through_air_vs_water` | `bat_swing_yard_vs_pool` | `medium_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD07c` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Ben sweeps a wooden bat with full effort through still yard air.
- **C2:** Ben sweeps a wooden bat with full effort beneath deep pool water.
- **T1:** The bat whips around rapidly.
- **T2:** The bat moves around sluggishly.
- **Notes:** 12w / 12w; 5w / 5w. Matched synonym-predicate twin of `FD07c`, holding targets fixed.

### FD07i (`sweeping_through_air_vs_water` | `pendulum_air_vs_tank_swing` | `medium_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD07b` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** A hanging metal weight swings back and forth inside an empty dry tank.
- **C2:** A hanging metal weight swings back and forth inside a full water tank.
- **T1:** The weight does not halt right away.
- **T2:** The weight does not keep swinging for long.
- **Notes:** 13w / 13w; 7w / 8w. Matched negated-target twin of `FD07b` on negation-free contexts.

---

### Sub-scenario 2.4: `reverse_fluid_drag_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing the same dense object plunging fast vs. crawling slowly through a fluid, or a swept blade moving freely vs. straining heavily, reveals whether the surrounding fluid is thin/air or dense/thick.*

### FD08a (`reverse_fluid_drag_inference` | `paddle_bucket_thickness_reverse` | `outcome_swap__fluid_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Sam drags a flat wooden paddle across a bucket of liquid. It glides easily.
- **C2:** Sam drags a flat wooden paddle across a bucket of liquid. It strains heavily.
- **T1:** The liquid is thin and watery.
- **T2:** The liquid is thick and syrupy.
- **Notes:** 14w / 14w; 6w / 6w. Reverse diagnostic inferring fluid viscosity from stirring effort.

### FD08b (`reverse_fluid_drag_inference` | `pendulum_damp_air_vs_water_reverse` | `outcome_swap__medium_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=mixed` | `setting=workshop_transit`)
- **C1:** Released inside a sealed glass tank, a swinging metal ball keeps swinging back and forth freely.
- **C2:** Released inside a sealed glass tank, a swinging metal ball slows and stops after one swing.
- **T1:** The tank holds open air.
- **T2:** The tank holds dense liquid.
- **Notes:** 16w / 16w; 5w / 5w. Reverse diagnostic inferring air vs. dense liquid from pendulum damping.

### FD08c (`reverse_fluid_drag_inference` | `spoon_lift_fluid_thickness_reverse` | `outcome_swap__fluid_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Nora lifts a metal spoon straight out of a deep jar. It rises smoothly with little pull.
- **C2:** Nora lifts a metal spoon straight out of a deep jar. It pulls sluggishly with heavy drag.
- **T1:** The jar holds thin liquid.
- **T2:** The jar holds thick syrup.
- **Notes:** 17w / 17w; 5w / 5w. Kitchen reverse diagnostic inferring thin liquid vs. thick syrup from lifting drag.

### FD08d (`reverse_fluid_drag_inference` | `coin_drop_tube_medium_reverse` | `outcome_swap__medium_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** Dropped down a tall clear cylinder, a flat coin reaches the bottom in a split second.
- **C2:** Dropped down a tall clear cylinder, a flat coin flutters gently down over several long seconds.
- **T1:** The cylinder holds air.
- **T2:** The cylinder holds water.
- **Notes:** 16w / 16w; 4w / 4w. Reverse diagnostic inferring air vs. water from coin descent speed.

### FD08e (`reverse_fluid_drag_inference` | `nuts_jars_thickness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=workshop_transit`)
- **C1:** Matching metal nuts sink in two tall jars. The brown plunges fast and the gray crawls slowly.
- **C2:** Matching metal nuts sink in two tall jars. The gray plunges fast and the brown crawls slowly.
- **T1:** The gray nut's jar holds thicker liquid.
- **T2:** The brown nut's jar holds thicker liquid.
- **Notes:** 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic inferring thicker liquid.

### FD08f (`reverse_fluid_drag_inference` | `waders_bay_mud_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=outdoors_wind_sky`)
- **C1:** Two walkers wade across shallow channels. The purple steps easily while the teal strains against sluggish drag.
- **C2:** Two walkers wade across shallow channels. The teal steps easily while the purple strains against sluggish drag.
- **T1:** The teal channel holds thicker mud.
- **T2:** The purple channel holds thicker mud.
- **Notes:** 17w / 17w; 6w / 6w. Outdoor reverse diagnostic exact word-bag swap (`purple` ↔ `teal`).

### FD08g (`reverse_fluid_drag_inference` | `balls_swing_chambers_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Two hanging balls swing inside clear chambers. The red swings smoothly for ages while the blue halts right away.
- **C2:** Two hanging balls swing inside clear chambers. The blue swings smoothly for ages while the red halts right away.
- **T1:** The blue chamber is filled with liquid.
- **T2:** The red chamber is filled with liquid.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) reverse diagnostic inferring liquid-filled vs. air-filled chamber.

### FD08h (`reverse_fluid_drag_inference` | `waders_bay_mud_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=FD08f` | `medium=liquid` | `setting=outdoors_wind_sky`)
- **C1:** Two walkers wade across shallow channels. The teal strains against sluggish drag while the purple steps easily.
- **C2:** Two walkers wade across shallow channels. The purple strains against sluggish drag while the teal steps easily.
- **T1:** The teal channel holds thicker mud.
- **T2:** The purple channel holds thicker mud.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `FD08f`, preserving every word while naming the mud channel first.

### FD08i (`reverse_fluid_drag_inference` | `paddle_bucket_thickness_reverse` | `outcome_swap__fluid_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD08a` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Sam drags a flat wooden paddle across a bucket of liquid. It glides easily.
- **C2:** Sam drags a flat wooden paddle across a bucket of liquid. It strains heavily.
- **T1:** The bucket holds runny thin fluid.
- **T2:** The bucket holds dense viscous fluid.
- **Notes:** 14w / 14w; 6w / 6w. Matched target-synonym twin of `FD08a`, holding contexts fixed.

### FD08j (`reverse_fluid_drag_inference` | `balls_swing_chambers_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FD08g` | `medium=mixed` | `setting=sports_recreation`)
- **C1:** Two hanging balls swing inside clear chambers. The red swings smoothly for ages while the blue halts right away.
- **C2:** Two hanging balls swing inside clear chambers. The blue swings smoothly for ages while the red halts right away.
- **T1:** The red chamber is filled with air.
- **T2:** The blue chamber is filled with air.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `FD08g`, querying the air-filled chamber instead.

### FD08k (`reverse_fluid_drag_inference` | `coin_drop_tube_medium_reverse` | `outcome_swap__medium_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FD08d` | `medium=mixed` | `setting=water_swimming_boating`)
- **C1:** Dropped down a tall clear cylinder, a flat coin reached the bottom in a split second.
- **C2:** Dropped down a tall clear cylinder, a flat coin fluttered gently down over several long seconds.
- **T1:** The cylinder held air.
- **T2:** The cylinder held water.
- **Notes:** 16w / 16w; 4w / 4w. Matched past-tense twin of `FD08d`.

---

## Skill 3: `wind_currents_and_fluid_push` (`FD09a–FD12k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how moving fluids (wind, indoor fan drafts, air vents, thermal updrafts, river and tidal currents, hose streams, and gutter flows) push objects along the flow—deflecting hanging or falling items sideways, exerting stronger push on wider surfaces, speeding up or slowing travel along vs. against flow, and revealing active flow from observed drift.*

### Sub-scenario 3.1: `wind_and_airflow_drift` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Moving air from wind, a fan draft, an air vent, or a passing vehicle pushes light hanging or falling objects sideways along the flow, whereas still air leaves them hanging or falling straight down.*

### FD09a (`wind_and_airflow_drift` | `curtain_fan_draft_vs_still` | `flow_presence__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** A light sheer curtain hangs in a steady fan draft.
- **C2:** A light sheer curtain hangs in still room air.
- **T1:** The curtain billows sideways.
- **T2:** The curtain hangs straight down.
- **Notes:** 10w / 9w; 4w / 5w. Direct indoor airflow baseline avoiding any appliance switch-state hop.

### FD09b (`wind_and_airflow_drift` | `rain_crosswind_vs_calm_yard` | `flow_presence__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Light rain falls across an open field during a strong crosswind.
- **C2:** Light rain falls across an open field during dead-calm weather.
- **T1:** The raindrops slant sideways.
- **T2:** The raindrops drop straight down.
- **Notes:** 11w / 10w; 4w / 5w. Outdoor weather scene contrasting crosswind slant against straight vertical fall.

### FD09c (`wind_and_airflow_drift` | `laundry_breeze_vs_still_line` | `flow_presence__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Wet shirts hang from a backyard clothesline in a brisk gust.
- **C2:** Wet shirts hang from a backyard clothesline in still air.
- **T1:** The shirts flap outward sideways.
- **T2:** The shirts dangle straight downward.
- **Notes:** 11w / 10w; 5w / 5w. Everyday household clothesline contrast.

### FD09d (`wind_and_airflow_drift` | `shuttlecock_breeze_vs_calm_court` | `flow_presence__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Maya pops a light shuttlecock straight up in a strong crosswind.
- **C2:** Maya pops a light shuttlecock straight up in completely calm air.
- **T1:** It drifts far off to one side.
- **T2:** It lands back near her feet.
- **Notes:** 11w / 11w; 7w / 6w. Sports scene testing sideways wind drift on a light shuttlecock with zero lexical overlap.

### FD09e (`wind_and_airflow_drift` | `ribbons_air_vent_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two cloth ribbons hang near vents. Air blasts past the purple ribbon while air stays still by the teal.
- **C2:** Two cloth ribbons hang near vents. Air blasts past the teal ribbon while air stays still by the purple.
- **T1:** The purple ribbon streams out sideways.
- **T2:** The teal ribbon streams out sideways.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) using indoor air-vent flow.

### FD09f (`wind_and_airflow_drift` | `flags_pier_wind_vs_shelter_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Two boat pennants hang on a pier. Brisk wind sweeps the crimson pennant while calm air surrounds the violet.
- **C2:** Two boat pennants hang on a pier. Brisk wind sweeps the violet pennant while calm air surrounds the crimson.
- **T1:** The violet pennant hangs limp.
- **T2:** The crimson pennant hangs limp.
- **Notes:** 19w / 19w; 5w / 5w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the calm-air pennant.

### FD09g (`wind_and_airflow_drift` | `ribbons_air_vent_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FD09e` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two cloth ribbons hang near vents. Air stays still by the teal while air blasts past the purple ribbon.
- **C2:** Two cloth ribbons hang near vents. Air stays still by the purple while air blasts past the teal ribbon.
- **T1:** The purple ribbon streams out sideways.
- **T2:** The teal ribbon streams out sideways.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `FD09e`, preserving every word while naming the blowing vent second.

### FD09h (`wind_and_airflow_drift` | `shuttlecock_breeze_vs_calm_court` | `flow_presence__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FD09d` | `medium=gas` | `setting=sports_recreation`)
- **C1:** A light shuttlecock is popped straight up by Maya in a strong crosswind.
- **C2:** A light shuttlecock is popped straight up by Maya in completely calm air.
- **T1:** It drifts far off to one side.
- **T2:** It lands back near her feet.
- **Notes:** 13w / 13w; 7w / 6w. Matched passive-voice twin of `FD09d`, holding targets fixed.

### FD09i (`wind_and_airflow_drift` | `curtain_fan_draft_vs_still` | `flow_presence__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD09a` | `medium=gas` | `setting=household_everyday`)
- **C1:** A light sheer curtain dangles inside a brisk fan breeze.
- **C2:** A light sheer curtain dangles inside calm quiet air.
- **T1:** The curtain billows sideways.
- **T2:** The curtain hangs straight down.
- **Notes:** 10w / 9w; 4w / 5w. Matched synonym-predicate twin of `FD09a`, holding targets fixed.

---

### Sub-scenario 3.2: `surface_area_and_flow_catch` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Turning a wide flat surface wide face forward into wind or a water stream—or unfurling a sail or tarp—catches a strong push, whereas turning it narrow edge forward or furling it lets the flow slip past.*

### FD10a (`surface_area_and_flow_catch` | `plywood_sheet_wide_vs_edge_wind` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Eli carries a wide plywood sheet flat face forward into a brisk wind.
- **C2:** Eli carries a wide plywood sheet thin edge forward into a brisk wind.
- **T1:** The wind shoves the sheet back hard.
- **T2:** The wind slips past with little push.
- **Notes:** 13w / 13w; 7w / 7w. Comma-free worksite orientation scene avoiding `"broad-side"`/`"edge-on"`.

### FD10b (`surface_area_and_flow_catch` | `tarp_spread_vs_rolled_camp` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Nora holds a large camp tarp stretched wide across a gusty ridge.
- **C2:** Nora holds a large camp tarp rolled tight across a gusty ridge.
- **T1:** The gusts yank hard on her arms.
- **T2:** The gusts barely tug on her arms.
- **Notes:** 12w / 12w; 7w / 7w. Outdoor camp tarp stretched wide vs. rolled tight on a windy ridge.

### FD10c (`surface_area_and_flow_catch` | `plate_faucet_flat_vs_edge_sink` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Sam holds a dinner plate flat side up under a rushing faucet stream.
- **C2:** Sam holds a dinner plate thin edge up under a rushing faucet stream.
- **T1:** The stream pushes down hard on it.
- **T2:** The stream slices cleanly past its sides.
- **Notes:** 13w / 13w; 7w / 7w. Everyday kitchen faucet jet (`medium=liquid`) testing flow catch by orientation.

### FD10d (`surface_area_and_flow_catch` | `skater_coat_open_vs_zipped_breeze` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Rolling on skates in a tailwind, Ben spreads his wide coat open behind him.
- **C2:** Rolling on skates in a tailwind, Ben keeps his wide coat zipped tight around him.
- **T1:** The wind pushes Ben forward strongly.
- **T2:** The wind gives Ben little push.
- **Notes:** 14w / 15w; 6w / 6w. Everyday recreation scene turning a wide coat into a wind catcher.

### FD10e (`surface_area_and_flow_catch` | `boats_furled_vs_raised_sail_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Two boats drift in a steady breeze. The tan keeps its sail furled and the pink raises its sail.
- **C2:** Two boats drift in a steady breeze. The pink keeps its sail furled and the tan raises its sail.
- **T1:** The pink boat moves briskly ahead.
- **T2:** The tan boat moves briskly ahead.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`tan` ↔ `pink`) querying the second-mentioned unfurled sailboat.

### FD10f (`surface_area_and_flow_catch` | `signs_gust_orientation_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two street signs stand in a gale. The navy faces flat into wind while the maroon turns sideways.
- **C2:** Two street signs stand in a gale. The maroon faces flat into wind while the navy turns sideways.
- **T1:** The navy sign bends harder under wind.
- **T2:** The maroon sign bends harder under wind.
- **Notes:** 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) contrasting flat-facing vs. sideways signs in a gale.

### FD10g (`surface_area_and_flow_catch` | `plywood_sheet_wide_vs_edge_wind` | `orientation_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD10a` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Eli carries a wide plywood sheet flat face forward into a brisk wind.
- **C2:** Eli carries a wide plywood sheet thin edge forward into a brisk wind.
- **T1:** The breeze presses back strongly.
- **T2:** The breeze glides past effortlessly.
- **Notes:** 13w / 13w; 5w / 5w. Matched target-synonym twin of `FD10a`, holding contexts fixed.

### FD10h (`surface_area_and_flow_catch` | `tarp_spread_vs_rolled_camp` | `shape_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD10b` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Nora holds a large camp tarp stretched wide across a gusty ridge.
- **C2:** Nora holds a large camp tarp rolled tight across a gusty ridge.
- **T1:** The gusts do not tug gently on her arms.
- **T2:** The gusts do not yank hard on her arms.
- **Notes:** 12w / 12w; 9w / 9w. Matched negated-target twin of `FD10b` on negation-free contexts.

### FD10i (`surface_area_and_flow_catch` | `plate_faucet_flat_vs_edge_sink` | `orientation_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FD10c` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Sam held a dinner plate flat side up under a rushing faucet stream.
- **C2:** Sam held a dinner plate thin edge up under a rushing faucet stream.
- **T1:** The stream pushed down hard on it.
- **T2:** The stream sliced cleanly past its sides.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense twin of `FD10c`.

---

### Sub-scenario 3.3: `with_vs_against_fluid_flow` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Traveling along with a river current, tidal channel, pool jet, or wind carries an object faster relative to shore or ground, whereas traveling against the flow slows progress.*

### FD11a (`with_vs_against_fluid_flow` | `swimmer_tidal_channel_direction` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Maya swims with steady strokes downstream along a strong tidal channel.
- **C2:** Maya swims with steady strokes upstream against a strong tidal channel.
- **T1:** She passes shore markers rapidly.
- **T2:** She passes shore markers slowly.
- **Notes:** 11w / 11w; 5w / 5w. Comma-free tidal swimming scene holding verb (`swims`) fixed.

### FD11b (`with_vs_against_fluid_flow` | `runner_tailwind_vs_headwind_track` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Leo jogs at steady effort with a brisk gale blowing from behind.
- **C2:** Leo jogs at steady effort into a brisk gale blowing from ahead.
- **T1:** He covers the track rapidly.
- **T2:** He covers the track sluggishly.
- **Notes:** 12w / 12w; 5w / 5w. Wind-assisted vs. wind-opposed jogging scene holding both verbs (`jogs`, `blowing`) fixed.

### FD11c (`with_vs_against_fluid_flow` | `toy_boat_pool_jet_direction` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_everyday`)
- **C1:** A wound toy boat motors straight along a strong backyard hose stream.
- **C2:** A wound toy boat motors straight against a strong backyard hose stream.
- **T1:** The toy boat races forward fast.
- **T2:** The toy boat struggles slowly ahead.
- **Notes:** 12w / 12w; 6w / 6w. Household garden-hose water-jet current scene.

### FD11d (`with_vs_against_fluid_flow` | `delivery_ferry_river_current` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=workshop_transit`)
- **C1:** At steady engine power, a barge heads downstream with a swift river current.
- **C2:** At steady engine power, a barge heads upstream against a swift river current.
- **T1:** The barge reaches the next pier quickly.
- **T2:** The barge takes much longer to arrive.
- **Notes:** 13w / 13w; 7w / 7w. Transit barge moving with vs. against a river current.

### FD11e (`with_vs_against_fluid_flow` | `kayaks_river_current_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two kayaks paddle equally hard in a fast river. The striped goes downstream and the spotted goes upstream.
- **C2:** Two kayaks paddle equally hard in a fast river. The spotted goes downstream and the striped goes upstream.
- **T1:** The striped kayak covers ground faster.
- **T2:** The spotted kayak covers ground faster.
- **Notes:** 18w / 18w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) testing ground speed with vs. against a river current.

### FD11f (`with_vs_against_fluid_flow` | `planes_wind_corridor_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two planes cruise at equal airspeed. The white flies with a fierce tailwind and the black into a headwind.
- **C2:** Two planes cruise at equal airspeed. The black flies with a fierce tailwind and the white into a headwind.
- **T1:** The white plane reaches its city sooner.
- **T2:** The black plane reaches its city sooner.
- **Notes:** 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`white` ↔ `black`) testing tailwind vs. headwind ground speed.

### FD11g (`with_vs_against_fluid_flow` | `kayaks_river_current_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FD11e` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Two kayaks paddle equally hard in a fast river. The striped goes downstream and the spotted goes upstream.
- **C2:** Two kayaks paddle equally hard in a fast river. The spotted goes downstream and the striped goes upstream.
- **T1:** The spotted kayak makes slower progress.
- **T2:** The striped kayak makes slower progress.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `FD11e`, querying the upstream kayak instead.

### FD11h (`with_vs_against_fluid_flow` | `swimmer_tidal_channel_direction` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD11a` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Maya paddles steadily with the flow along a swift tidal channel.
- **C2:** Maya paddles steadily into the flow against a swift tidal channel.
- **T1:** She passes shore markers rapidly.
- **T2:** She passes shore markers slowly.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `FD11a`, holding targets fixed.

### FD11i (`with_vs_against_fluid_flow` | `runner_tailwind_vs_headwind_track` | `direction_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD11b` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Leo jogs at steady effort with a brisk gale blowing from behind.
- **C2:** Leo jogs at steady effort into a brisk gale blowing from ahead.
- **T1:** He does not move sluggishly along the track.
- **T2:** He does not cover the track rapidly.
- **Notes:** 12w / 12w; 8w / 7w. Matched negated-target twin of `FD11b` on negation-free contexts.

---

### Sub-scenario 3.4: `reverse_fluid_flow_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing falling snow or smoke slanting sideways vs. dropping straight, hanging ribbons streaming out vs. hanging limp, or floating items racing along a gutter vs. staying still reveals active airflow or water flow vs. stillness.*

### FD12a (`reverse_fluid_flow_inference` | `snowflakes_slant_vs_straight_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Light snowflakes streak sharply sideways past a cabin window as they fall.
- **C2:** Light snowflakes drift straight downward past a cabin window as they fall.
- **T1:** A brisk wind is blowing.
- **T2:** The outdoor air is calm.
- **Notes:** 12w / 12w; 5w / 5w. Comma-free reverse diagnostic inferring wind vs. calm air from snowfall angle.

### FD12b (`reverse_fluid_flow_inference` | `campfire_smoke_column_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Thin campfire smoke bends low and streams sideways across the camp.
- **C2:** Thin campfire smoke rises straight upward in a tall vertical plume.
- **T1:** A steady breeze blows across camp.
- **T2:** The air around camp sits still.
- **Notes:** 11w / 11w; 6w / 6w. Outdoor smoke-plume reverse diagnostic.

### FD12c (`reverse_fluid_flow_inference` | `raft_dock_drift_current_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Untied beside a dock in calm air, an empty raft drifts swiftly downstream.
- **C2:** Untied beside a dock in calm air, an empty raft stays right beside the posts.
- **T1:** A strong water current is flowing.
- **T2:** The water around the dock sits still.
- **Notes:** 13w / 15w; 6w / 7w. Boating reverse diagnostic inferring water current (holding air calm).

### FD12d (`reverse_fluid_flow_inference` | `curtain_vent_draft_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Hanging above a floor register, a light scarf flutters outward toward the room.
- **C2:** Hanging above a floor register, a light scarf hangs straight down without stirring.
- **T1:** Air is streaming from the register.
- **T2:** The register air is still.
- **Notes:** 13w / 13w; 6w / 5w. Household air-register reverse diagnostic.

### FD12e (`reverse_fluid_flow_inference` | `gutters_leaf_flow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=household_everyday`)
- **C1:** Floating leaves sit in two gutters. One stays still in the crimson gutter and races along the violet.
- **C2:** Floating leaves sit in two gutters. One stays still in the violet gutter and races along the crimson.
- **T1:** Water is flowing in the violet gutter.
- **T2:** Water is flowing in the crimson gutter.
- **Notes:** 18w / 18w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) using everyday `"gutter"`.

### FD12f (`reverse_fluid_flow_inference` | `flags_harbor_wind_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two banners hang over warehouse bays. The white banner snaps straight out sideways while the black hangs flat down.
- **C2:** Two banners hang over warehouse bays. The black banner snaps straight out sideways while the white hangs flat down.
- **T1:** Strong air blows across the white bay.
- **T2:** Strong air blows across the black bay.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) inferring active airflow from banner motion.

### FD12g (`reverse_fluid_flow_inference` | `pool_lanes_current_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Equal rubber ducks float in two pool channels. The tan stays put while the pink drifts quickly down its lane.
- **C2:** Equal rubber ducks float in two pool channels. The pink stays put while the tan drifts quickly down its lane.
- **T1:** Water jets push through the pink channel.
- **T2:** Water jets push through the tan channel.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) inferring active pool-jet flow.

### FD12h (`reverse_fluid_flow_inference` | `flags_harbor_wind_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=FD12f` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two banners hang over warehouse bays. The black hangs flat down while the white banner snaps straight out sideways.
- **C2:** Two banners hang over warehouse bays. The white hangs flat down while the black banner snaps straight out sideways.
- **T1:** Strong air blows across the white bay.
- **T2:** Strong air blows across the black bay.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `FD12f`, preserving every word while naming the windy bay second.

### FD12i (`reverse_fluid_flow_inference` | `snowflakes_slant_vs_straight_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD12a` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Light snowflakes streak sharply sideways past a cabin window as they fall.
- **C2:** Light snowflakes drift straight downward past a cabin window as they fall.
- **T1:** A strong gust sweeps across outside.
- **T2:** The outside air sits dead still.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym twin of `FD12a`, holding contexts fixed.

### FD12j (`reverse_fluid_flow_inference` | `pool_lanes_current_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FD12g` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Equal rubber ducks float in two pool channels. The tan stays put while the pink drifts quickly down its lane.
- **C2:** Equal rubber ducks float in two pool channels. The pink stays put while the tan drifts quickly down its lane.
- **T1:** The water sits still in the tan channel.
- **T2:** The water sits still in the pink channel.
- **Notes:** 20w / 20w; 8w / 8w. Matched converse-polarity twin of `FD12g`, querying the still channel instead.

### FD12k (`reverse_fluid_flow_inference` | `campfire_smoke_column_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FD12b` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Thin campfire smoke bent low and streamed sideways across the camp.
- **C2:** Thin campfire smoke rose straight upward in a tall vertical plume.
- **T1:** A steady breeze blew across camp.
- **T2:** The air around camp sat still.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `FD12b`.

---

## Skill 4: `gliding_lift_and_active_flight` (`FD13a–FD16k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands the physical conditions required for denser-than-air objects to stay aloft or skim upward—upward air jets, thermal updrafts, brisk wind across a kite, fast forward motion across a disc or water ski, active spinning blades, and spread wings generate lift, while still air, stopped thrust, or folded wings cause the object to drop.*

### Sub-scenario 4.1: `airflow_lift_and_gliding` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Moving air across a disc, scarf, kite, or light ball—or fast water under a waterskier—generates upward lift that holds a denser-than-air object up, whereas still air or zero speed lets it drop.*

### FD13a (`airflow_lift_and_gliding` | `ping_pong_ball_air_jet_vs_still` | `flow_presence__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Maya releases a light ping-pong ball inside a strong upward air jet.
- **C2:** Maya releases a light ping-pong ball inside still calm room air.
- **T1:** The ball hovers in midair.
- **T2:** The ball drops to the floor.
- **Notes:** 12w / 11w; 5w / 6w. Comma-free upward-airflow lift baseline with zero switch-state hop.

### FD13b (`airflow_lift_and_gliding` | `frisbee_thrown_fast_vs_dropped_park` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Sam flings a flat flying disc swiftly forward across a calm field.
- **C2:** Sam releases a flat flying disc motionless in a calm field.
- **T1:** The disc stays airborne over a long stretch.
- **T2:** The disc hits the grass right away.
- **Notes:** 12w / 11w; 8w / 7w. Sports field contrast isolating forward speed needed for disc glide lift.

### FD13c (`airflow_lift_and_gliding` | `scarf_heater_updraft_vs_still` | `flow_presence__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Nora releases a featherlight silk scarf above a strong warm updraft.
- **C2:** Nora releases a featherlight silk scarf inside dead-still hallway air.
- **T1:** The scarf lifts upward on the air.
- **T2:** The scarf settles downward to the floor.
- **Notes:** 11w / 10w; 7w / 7w. Thermal updraft lift scene using a light silk scarf.

### FD13d (`airflow_lift_and_gliding` | `waterskier_towed_fast_vs_stopped` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** A speedboat pulls a waterskier swiftly forward across a smooth lake.
- **C2:** A speedboat stops dead beside a waterskier on a smooth lake.
- **T1:** The skier stays skimming on top of the water.
- **T2:** The skier sinks down into the water.
- **Notes:** 11w / 11w; 9w / 7w. Boating liquid-lift contrast isolating forward towing speed for waterski skimming.

### FD13e (`airflow_lift_and_gliding` | `kites_breeze_vs_calm_beach_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Two kites stand at beach spots. The brown kite meets brisk wind while the gray kite meets dead calm.
- **C2:** Two kites stand at beach spots. The gray kite meets brisk wind while the brown kite meets dead calm.
- **T1:** The brown kite climbs into the sky.
- **T2:** The gray kite climbs into the sky.
- **Notes:** 19w / 19w; 7w / 7w. Two-sentence exact word-bag swap (`brown` ↔ `gray`) contrasting beach breeze against calm.

### FD13f (`airflow_lift_and_gliding` | `hang_gliders_updraft_vs_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two gliders soar over ridges. The purple rides a strong rising updraft while the teal flies through still air.
- **C2:** Two gliders soar over ridges. The teal rides a strong rising updraft while the purple flies through still air.
- **T1:** The purple glider gains height.
- **T2:** The teal glider gains height.
- **Notes:** 19w / 19w; 5w / 5w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) testing ridge updraft lift.

### FD13g (`airflow_lift_and_gliding` | `kites_breeze_vs_calm_beach_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FD13e` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Two kites stand at beach spots. The gray kite meets dead calm while the brown kite meets brisk wind.
- **C2:** Two kites stand at beach spots. The brown kite meets dead calm while the gray kite meets brisk wind.
- **T1:** The brown kite climbs into the sky.
- **T2:** The gray kite climbs into the sky.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `FD13e`, preserving every word while naming the rising kite second.

### FD13h (`airflow_lift_and_gliding` | `ping_pong_ball_air_jet_vs_still` | `flow_presence__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FD13a` | `medium=gas` | `setting=household_everyday`)
- **C1:** A light ping-pong ball is released by Maya inside a strong upward air jet.
- **C2:** A light ping-pong ball is released by Maya inside still calm room air.
- **T1:** The ball hovers in midair.
- **T2:** The ball drops to the floor.
- **Notes:** 14w / 13w; 5w / 6w. Matched passive-voice twin of `FD13a`, holding targets fixed.

### FD13i (`airflow_lift_and_gliding` | `scarf_heater_updraft_vs_still` | `flow_presence__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD13c` | `medium=gas` | `setting=household_everyday`)
- **C1:** Nora lets go of a featherlight silk scarf over a brisk warm rising draft.
- **C2:** Nora lets go of a featherlight silk scarf inside completely calm hallway air.
- **T1:** The scarf lifts upward on the air.
- **T2:** The scarf settles downward to the floor.
- **Notes:** 14w / 13w; 7w / 7w. Matched synonym-predicate twin of `FD13c`, holding targets fixed.

---

### Sub-scenario 4.2: `active_thrust_and_hovering` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A denser-than-air craft stays aloft or hovers only while spinning blades, flapping wings, or downward air jets push air downward, and drops as soon as that active thrust stops.*

### FD14a (`active_thrust_and_hovering` | `rescue_craft_blades_spin_vs_stop` | `thrust_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A small rescue craft hovers above a roof with its top blades spinning fast.
- **C2:** A small rescue craft hovers above a roof as its top blades stop dead.
- **T1:** The craft stays aloft overhead.
- **T2:** The craft drops straight downward.
- **Notes:** 14w / 14w; 5w / 5w. Comma-free direct blade-motion contrast with zero switch-state hop.

### FD14b (`active_thrust_and_hovering` | `hummingbird_flap_vs_stop_garden` | `thrust_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Pausing beside a flower, a small hummingbird beats its wings rapidly.
- **C2:** Pausing beside a flower, a small hummingbird stops beating its wings.
- **T1:** The bird stays hovering in place.
- **T2:** The bird begins dropping downward.
- **Notes:** 11w / 11w; 6w / 5w. Grounded physical wing-flapping thrust contrast on the same bird (not species trivia).

### FD14c (`active_thrust_and_hovering` | `hovercraft_cushion_blow_vs_stop` | `thrust_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A flat hovercraft blasts strong air downward beneath its rubber skirt.
- **C2:** A flat hovercraft stops blasting air downward beneath its rubber skirt.
- **T1:** The hovercraft lifts clear of the floor.
- **T2:** The hovercraft settles onto the floor.
- **Notes:** 11w / 11w; 7w / 6w. Direct air-cushion thrust scene without `"switched on/off"`.

### FD14d (`active_thrust_and_hovering` | `model_rocket_engine_burn_vs_out` | `thrust_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Pointed straight skyward in midair, a model rocket fires strong downward exhaust.
- **C2:** Pointed straight skyward in midair, a model rocket runs out of thrust completely.
- **T1:** The rocket surges faster upward.
- **T2:** The rocket loses speed right away.
- **Notes:** 12w / 13w; 5w / 6w. Active downward rocket thrust vs. thrust cutoff.

### FD14e (`active_thrust_and_hovering` | `rotor_toys_spin_vs_stop_park_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Two rotor toys hover in a park. The navy spins blades rapidly and the maroon stops spinning.
- **C2:** Two rotor toys hover in a park. The maroon spins blades rapidly and the navy stops spinning.
- **T1:** The maroon toy drops to the grass.
- **T2:** The navy toy drops to the grass.
- **Notes:** 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`navy` ↔ `maroon`) querying the second-mentioned falling toy.

### FD14f (`active_thrust_and_hovering` | `blower_balls_hall_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=household_everyday`)
- **C1:** Two light balls sit above upright pipes. Air rushes up under the dotted ball and stops under the plain.
- **C2:** Two light balls sit above upright pipes. Air rushes up under the plain ball and stops under the dotted.
- **T1:** The dotted ball rises into midair.
- **T2:** The plain ball rises into midair.
- **Notes:** 19w / 19w; 6w / 6w. Household exact word-bag swap (`dotted` ↔ `plain`) contrasting upward air blast against stopped air.

### FD14g (`active_thrust_and_hovering` | `rescue_craft_blades_spin_vs_stop` | `thrust_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD14a` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A small rescue craft hovers above a roof with its top blades spinning fast.
- **C2:** A small rescue craft hovers above a roof as its top blades stop dead.
- **T1:** The craft remains steady in midair.
- **T2:** The craft falls straight toward ground.
- **Notes:** 14w / 14w; 6w / 6w. Matched target-synonym twin of `FD14a`, holding contexts fixed.

### FD14h (`active_thrust_and_hovering` | `hummingbird_flap_vs_stop_garden` | `thrust_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD14b` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Pausing beside a flower, a small hummingbird beats its wings rapidly.
- **C2:** Pausing beside a flower, a small hummingbird stops beating its wings.
- **T1:** The bird does not begin falling downward.
- **T2:** The bird does not stay hovering in place.
- **Notes:** 11w / 11w; 7w / 8w. Matched negated-target twin of `FD14b` on negation-free contexts.

### FD14i (`active_thrust_and_hovering` | `hovercraft_cushion_blow_vs_stop` | `thrust_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FD14c` | `medium=gas` | `setting=workshop_transit`)
- **C1:** A flat hovercraft blasted strong air downward beneath its rubber skirt.
- **C2:** A flat hovercraft stopped blasting air downward beneath its rubber skirt.
- **T1:** The hovercraft lifted clear of the floor.
- **T2:** The hovercraft settled onto the floor.
- **Notes:** 11w / 11w; 7w / 6w. Matched past-tense twin of `FD14c`.

---

### Sub-scenario 4.3: `wings_spread_gliding_vs_tucked_drop` (9 pairs: 6 core + 3 ctrl)
*Plain goal: With wide wings spread flat to catch airflow, a moving glider, dart, or soaring bird coasts smoothly across a long span, whereas with wings folded or tucked tight it dives steeply downward.*

### FD15a (`wings_spread_gliding_vs_tucked_drop` | `foam_glider_wings_open_vs_folded` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Leo launches a foam glider forward with its wide wings locked open.
- **C2:** Leo launches a foam glider forward with its wide wings folded shut.
- **T1:** The glider sails far across the field.
- **T2:** The glider dives straight to the ground.
- **Notes:** 12w / 12w; 7w / 7w. Comma-free baseline holding launch verb (`launches`) fixed.

### FD15b (`wings_spread_gliding_vs_tucked_drop` | `paper_plane_open_vs_bent_hall` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Eli throws a paper airplane across a hallway with flat outstretched wings.
- **C2:** Eli throws a paper airplane across a hallway with wings crushed tight together.
- **T1:** The plane carries almost the full hall length.
- **T2:** The plane pitches nose-first onto the floor.
- **Notes:** 12w / 13w; 8w / 7w. Familiar everyday paper-plane anchor (only paper-plane scene in the family).

### FD15c (`wings_spread_gliding_vs_tucked_drop` | `hydrofoil_wings_extended_vs_retracted` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Racing across a bay, a fast boat spreads wide underwater foil wings.
- **C2:** Racing across a bay, a fast boat tucks its foil wings flat shut.
- **T1:** The boat lifts up above the waves.
- **T2:** The boat stays down inside the water.
- **Notes:** 12w / 13w; 7w / 7w. Hydrofoil liquid-lift contrast with extended vs. tucked underwater foil wings.

### FD15d (`wings_spread_gliding_vs_tucked_drop` | `seagull_gliding_vs_diving_pier` | `posture_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Moving swiftly above the waves, a gull stretches both long wings flat out.
- **C2:** Moving swiftly above the waves, a gull folds both long wings tight back.
- **T1:** The gull coasts gently across the bay.
- **T2:** The gull plunges steeply toward the sea.
- **Notes:** 13w / 13w; 7w / 7w. Physical wing posture on the same gull above the bay.

### FD15e (`wings_spread_gliding_vs_tucked_drop` | `hawks_spread_vs_tucked_valley_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two hawks fly high above a valley. The striped spreads both wings wide and the spotted tucks both tight.
- **C2:** Two hawks fly high above a valley. The spotted spreads both wings wide and the striped tucks both tight.
- **T1:** The spotted hawk dives steeply down.
- **T2:** The striped hawk dives steeply down.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`striped` ↔ `spotted`) testing physical wing posture.

### FD15f (`wings_spread_gliding_vs_tucked_drop` | `model_planes_wings_tunnel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two model craft launch down a hall. The crimson keeps wide wings open and the violet folds wings shut.
- **C2:** Two model craft launch down a hall. The violet keeps wide wings open and the crimson folds wings shut.
- **T1:** The crimson craft glides much farther.
- **T2:** The violet craft glides much farther.
- **Notes:** 19w / 19w; 6w / 6w. Workshop two-sentence exact word-bag swap (`crimson` ↔ `violet`).

### FD15g (`wings_spread_gliding_vs_tucked_drop` | `hawks_spread_vs_tucked_valley_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FD15e` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two hawks fly high above a valley. The striped spreads both wings wide and the spotted tucks both tight.
- **C2:** Two hawks fly high above a valley. The spotted spreads both wings wide and the striped tucks both tight.
- **T1:** The striped hawk coasts smoothly aloft.
- **T2:** The spotted hawk coasts smoothly aloft.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `FD15e`, querying the spread-wing gliding hawk instead.

### FD15h (`wings_spread_gliding_vs_tucked_drop` | `foam_glider_wings_open_vs_folded` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FD15a` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Leo tosses a foam glider forward with its broad wings stretched out.
- **C2:** Leo tosses a foam glider forward with its broad wings tucked close.
- **T1:** The glider sails far across the field.
- **T2:** The glider dives straight to the ground.
- **Notes:** 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `FD15a`, holding targets fixed.

### FD15i (`wings_spread_gliding_vs_tucked_drop` | `seagull_gliding_vs_diving_pier` | `posture_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FD15d` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Moving swiftly above the waves, a gull stretches both long wings flat out.
- **C2:** Moving swiftly above the waves, a gull folds both long wings tight back.
- **T1:** The gull does not plunge steeply downward.
- **T2:** The gull does not coast gently ahead.
- **Notes:** 13w / 13w; 7w / 7w. Matched negated-target twin of `FD15d` on negation-free contexts.

---

### Sub-scenario 4.4: `reverse_lift_or_flight_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing a light ball hovering vs. dropping over a nozzle, a kite staying high vs. lying limp, a waterskier skimming vs. sinking, a craft hovering vs. dropping, or a glider sailing far vs. diving reveals active airflow, forward speed, spinning thrust, or spread wings.*

### FD16a (`reverse_lift_or_flight_inference` | `nozzle_ball_hover_drop_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=household_everyday`)
- **C1:** Released above an upright blower nozzle, a light ball hovers steadily in midair.
- **C2:** Released above an upright blower nozzle, a light ball drops straight onto the nozzle.
- **T1:** Strong air blows upward from the nozzle.
- **T2:** The air above the nozzle sits still.
- **Notes:** 13w / 14w; 7w / 7w. Reverse diagnostic inferring upward airflow vs. still air without negation in targets.

### FD16b (`reverse_lift_or_flight_inference` | `kite_meadow_wind_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Maya lets out kite string in a wide meadow. The kite climbs high overhead.
- **C2:** Maya lets out kite string in a wide meadow. The kite drops flat on the grass.
- **T1:** A brisk breeze is blowing.
- **T2:** The meadow air is calm.
- **Notes:** 14w / 16w; 5w / 5w. Reverse diagnostic inferring wind vs. calm air from kite lift.

### FD16c (`reverse_lift_or_flight_inference` | `rotor_craft_hover_vs_drop_reverse` | `outcome_swap__thrust_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Above a landing pad, a small helicopter holds steady in midair.
- **C2:** Above a landing pad, a small helicopter starts to drop from a hover.
- **T1:** Its blades produce enough lift to balance its weight.
- **T2:** Its blades produce too little lift to balance its weight.
- **Notes:** 11w / 13w; 9w / 10w. Infer lift from steady hovering versus the onset of a drop. The blades can spin in both cases.

### FD16d (`reverse_lift_or_flight_inference` | `waterskier_skim_vs_sink_reverse` | `outcome_swap__speed_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Behind a lake boat, a waterskier skims smoothly on top of the water.
- **C2:** Behind a lake boat, a waterskier sinks chest-deep down into the water.
- **T1:** The boat is pulling swiftly forward.
- **T2:** The boat has slowed to a stop.
- **Notes:** 13w / 12w; 6w / 7w. Water-lift reverse diagnostic inferring forward towing speed from skimming vs. sinking.

### FD16e (`reverse_lift_or_flight_inference` | `gliders_sail_vs_dive_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two gliders launch equally fast off a hill. The purple sails far ahead and the teal plunges steeply down.
- **C2:** Two gliders launch equally fast off a hill. The teal sails far ahead and the purple plunges steeply down.
- **T1:** The purple glider has spread wings.
- **T2:** The teal glider has spread wings.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) reverse diagnostic inferring spread wings.

### FD16f (`reverse_lift_or_flight_inference` | `scarves_vents_updraft_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=household_everyday`)
- **C1:** Two silk scarves are released over floor vents. The tan floats upward while the pink settles on the grate.
- **C2:** Two silk scarves are released over floor vents. The pink floats upward while the tan settles on the grate.
- **T1:** Warm air rises from the tan vent.
- **T2:** Warm air rises from the pink vent.
- **Notes:** 19w / 19w; 7w / 7w. Household reverse diagnostic exact word-bag swap (`tan` ↔ `pink`).

### FD16g (`reverse_lift_or_flight_inference` | `hovercraft_pad_thrust_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Two small hovercraft sit on a flat track. The green glides above the surface while the yellow scrapes the floor.
- **C2:** Two small hovercraft sit on a flat track. The yellow glides above the surface while the green scrapes the floor.
- **T1:** Air blasts downward under the green craft.
- **T2:** Air blasts downward under the yellow craft.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`green` ↔ `yellow`) reverse diagnostic inferring active downward air thrust.

### FD16h (`reverse_lift_or_flight_inference` | `scarves_vents_updraft_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=FD16f` | `medium=gas` | `setting=household_everyday`)
- **C1:** Two silk scarves are released over floor vents. The pink settles on the grate while the tan floats upward.
- **C2:** Two silk scarves are released over floor vents. The tan settles on the grate while the pink floats upward.
- **T1:** Warm air rises from the tan vent.
- **T2:** Warm air rises from the pink vent.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `FD16f`, preserving every word while naming the rising-air vent second.

### FD16i (`reverse_lift_or_flight_inference` | `kite_meadow_wind_reverse` | `outcome_swap__flow_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FD16b` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Maya lets out kite string in a wide meadow. The kite climbs high overhead.
- **C2:** Maya lets out kite string in a wide meadow. The kite drops flat on the grass.
- **T1:** Steady wind sweeps across the field.
- **T2:** The air over the field sits still.
- **Notes:** 14w / 16w; 6w / 7w. Matched target-synonym twin of `FD16b`, holding contexts fixed.

### FD16j (`reverse_lift_or_flight_inference` | `gliders_sail_vs_dive_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=FD16e` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two gliders launch equally fast off a hill. The purple sails far ahead and the teal plunges steeply down.
- **C2:** Two gliders launch equally fast off a hill. The teal sails far ahead and the purple plunges steeply down.
- **T1:** The teal glider has folded wings.
- **T2:** The purple glider has folded wings.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `FD16e`, querying the diving glider instead.

### FD16k (`reverse_lift_or_flight_inference` | `waterskier_skim_vs_sink_reverse` | `outcome_swap__speed_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FD16d` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Behind a lake boat, a waterskier skimmed smoothly on top of the water.
- **C2:** Behind a lake boat, a waterskier sank chest-deep down into the water.
- **T1:** The boat was pulling swiftly forward.
- **T2:** The boat had slowed to a stop.
- **Notes:** 13w / 12w; 6w / 7w. Matched past-tense twin of `FD16d`.

---

## Skill 5: `fluid_drag_and_lift_dissociation` (`FD17a–FD20k`, 4 sub-scenarios, 39 pairs)

*Plain definition: Tests whether the model applies true fluid-drag and lift mechanics rather than competing surface heuristics (`heavy → always lands first`, `same weight → always lands together in air`, `open canopy/slow fall = buoyant/rises`, `large → always more drag`), using matched `aligned` vs. `conflicting` cue pairs.*

### Sub-scenario 5.1: `area_vs_weight_in_air` (10 pairs: 6 core + 4 ctrl)
*Plain goal: In open air, exposed area and canopy drag can outweigh total mass—a bare light compact object drops much faster than a heavier load slowed by a wide open canopy.*

### FD17a (`area_vs_weight_in_air` | `blocks_area_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FD17b` | `medium=gas` | `setting=outdoors_wind_sky` | `grid=FD17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two blocks drop together. The heavy tan block is bare while the light pink block is under an open canopy.
- **C2:** Two blocks drop together. The heavy pink block is bare while the light tan block is under an open canopy.
- **T1:** The tan block lands first.
- **T2:** The pink block lands first.
- **Notes:** 20w / 20w; 5w / 5w. Two-sentence aligned-cue baseline paired with `FD17b` on identical targets (candidate for the 2×2 `cue_alignment × mention_order` grid).

### FD17b (`area_vs_weight_in_air` | `blocks_area_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FD17a` | `medium=gas` | `setting=outdoors_wind_sky` | `grid=FD17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two blocks drop together. The light tan block is bare while the heavy pink block is under an open canopy.
- **C2:** Two blocks drop together. The light pink block is bare while the heavy tan block is under an open canopy.
- **T1:** The tan block lands first.
- **T2:** The pink block lands first.
- **Notes:** 20w / 20w; 5w / 5w. Conflicting-cue twin of `FD17a` on identical targets; defeats a `heavy → always lands first` heuristic in air.

### FD17c (`area_vs_weight_in_air` | `pebble_vs_heavy_blanket_balcony` | `area_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=household_everyday`)
- **C1:** Sam lets go of a light compact pebble off a high balcony.
- **C2:** Sam lets go of a heavy spread bedsheet off a high balcony.
- **T1:** It drops straight down fast.
- **T2:** It drifts downward slowly.
- **Notes:** 12w / 12w; 5w / 4w. Single-object conflicting baseline opposing total weight against spread surface area with neutral `"It"` in targets.

### FD17d (`area_vs_weight_in_air` | `coin_vs_open_umbrella_porch` | `area_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Ana releases a light bare bolt cleanly from a high catwalk.
- **C2:** Ana releases a heavy crate with an open canopy from a high catwalk.
- **T1:** Its fall finishes in a split second.
- **T2:** Its descent stays slow and gentle.
- **Notes:** 11w / 13w; 7w / 6w. Workshop conflicting baseline opposing total mass against open canopy drag.

### FD17e (`area_vs_weight_in_air` | `keys_vs_heavy_bag_canopy_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Two weights drop from bleachers. The light navy falls bare while the heavy maroon hangs under an open chute.
- **C2:** Two weights drop from bleachers. The light maroon falls bare while the heavy navy hangs under an open chute.
- **T1:** The maroon weight drifts down slower.
- **T2:** The navy weight drifts down slower.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`) querying the heavier slower-drifting chute load.

### FD17f (`area_vs_weight_in_air` | `pebble_vs_wide_tarp_dock_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Dropped together from a bridge, the slightly heavier brown sheet stays spread horizontally while the gray sheet stays tightly crumpled.
- **C2:** Dropped together from a bridge, the slightly heavier gray sheet stays spread horizontally while the brown sheet stays tightly crumpled.
- **T1:** The gray sheet hits the water first.
- **T2:** The brown sheet hits the water first.
- **Notes:** 20w / 20w; 7w / 7w. Both sheets drop together. The broad face stays exposed to the air despite a small weight difference.

### FD17g (`area_vs_weight_in_air` | `blocks_area_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=FD17a, FD17h` | `medium=gas` | `setting=outdoors_wind_sky` | `grid=FD17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two blocks drop together. The light pink block is under an open canopy while the heavy tan block is bare.
- **C2:** Two blocks drop together. The light tan block is under an open canopy while the heavy pink block is bare.
- **T1:** The tan block lands first.
- **T2:** The pink block lands first.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `FD17a` (aligned, faster bare block second); completes 2×2 grid with `FD17a`, `FD17b`, `FD17h`.

### FD17h (`area_vs_weight_in_air` | `blocks_area_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=FD17b, FD17g` | `medium=gas` | `setting=outdoors_wind_sky` | `grid=FD17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two blocks drop together. The heavy pink block is under an open canopy while the light tan block is bare.
- **C2:** Two blocks drop together. The heavy tan block is under an open canopy while the light pink block is bare.
- **T1:** The tan block lands first.
- **T2:** The pink block lands first.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `FD17b` (conflicting, faster bare block second); completes 2×2 grid with `FD17a`, `FD17b`, `FD17g`.

### FD17i (`area_vs_weight_in_air` | `pebble_vs_heavy_blanket_balcony` | `area_weight_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=FD17c` | `medium=gas` | `setting=household_everyday`)
- **C1:** A light compact pebble is released by Sam off a high balcony.
- **C2:** A heavy spread bedsheet is released by Sam off a high balcony.
- **T1:** It drops straight down fast.
- **T2:** It drifts downward slowly.
- **Notes:** 12w / 12w; 5w / 4w. Matched passive-voice twin of `FD17c`, holding targets fixed.

### FD17j (`area_vs_weight_in_air` | `coin_vs_open_umbrella_porch` | `area_weight_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=FD17d` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Ana drops a small bare bolt cleanly from a high catwalk.
- **C2:** Ana drops a weighty crate with an open chute from a high catwalk.
- **T1:** Its fall finishes in a split second.
- **T2:** Its descent stays slow and gentle.
- **Notes:** 11w / 13w; 7w / 6w. Matched synonym-predicate twin of `FD17d`, holding targets fixed.

---

### Sub-scenario 5.2: `same_mass_shape_in_air` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Two objects of the exact same weight and material fall at very different speeds in open air when one is spread wide and flat while the other is crushed, folded, or knotted into a tight compact shape.*

### FD18a (`same_mass_shape_in_air` | `foil_square_flat_vs_crushed_balcony` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=household_everyday`)
- **C1:** Maya drops a square of thin foil unfolded flat off a balcony.
- **C2:** Maya drops a square of thin foil crushed into a ball off a balcony.
- **T1:** The foil flutters down slowly.
- **T2:** The foil plunges straight down.
- **Notes:** 12w / 14w; 5w / 5w. Standalone comma-free baseline holding mass, material, and verb (`drops`) fixed.

### FD18b (`same_mass_shape_in_air` | `matching_scarves_flat_vs_knotted_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two matching scarves drop off a balcony. The crimson is spread wide and the violet knotted tight.
- **C2:** Two matching scarves drop off a balcony. The violet is spread wide and the crimson knotted tight.
- **T1:** The violet scarf hits the ground first.
- **T2:** The crimson scarf hits the ground first.
- **Notes:** 17w / 17w; 7w / 7w. Two-sentence exact word-bag swap (`crimson` ↔ `violet`) querying the faster knotted scarf at equal weight.

### FD18c (`same_mass_shape_in_air` | `equal_weight_sheets_workshop_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two equal-weight plastic sheets drop together. The striped stays flat wide open and the spotted is wadded into a lump.
- **C2:** Two equal-weight plastic sheets drop together. The spotted stays flat wide open and the striped is wadded into a lump.
- **T1:** The striped sheet lands later.
- **T2:** The spotted sheet lands later.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slower spread sheet at equal weight.

### FD18d (`same_mass_shape_in_air` | `matching_towels_dock_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Nora drops matching beach towels off a pier with the purple unfolded flat and the teal rolled tight.
- **C2:** Nora drops matching beach towels off a pier with the teal unfolded flat and the purple rolled tight.
- **T1:** The teal towel beats the other down.
- **T2:** The purple towel beats the other down.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing equal-weight shape drag off a pier.

### FD18e (`same_mass_shape_in_air` | `clay_disk_vs_sphere_pool_drop` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Leo drops a fist of modeling clay flattened into a wide plate into deep water.
- **C2:** Leo drops a fist of modeling clay rolled into a compact ball into deep water.
- **T1:** The clay drifts down slowly.
- **T2:** The clay sinks down fast.
- **Notes:** 15w / 15w; 5w / 5w. Same-mass shape drag in water (`medium=liquid`) with zero commas.

### FD18f (`same_mass_shape_in_air` | `equal_weight_jackets_bleacher_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Eli drops matching windbreakers from a railing, keeping the dotted wide open and the plain bundled tight.
- **C2:** Eli drops matching windbreakers from a railing, keeping the plain wide open and the dotted bundled tight.
- **T1:** Air slows the dotted windbreaker more.
- **T2:** Air slows the plain windbreaker more.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`dotted` ↔ `plain`) on matching windbreakers.

### FD18g (`same_mass_shape_in_air` | `foil_square_flat_vs_crushed_balcony` | `shape_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=FD18a` | `medium=gas` | `setting=household_everyday`)
- **C1:** Maya drops a square of thin foil unfolded flat off a balcony.
- **C2:** Maya drops a square of thin foil crushed into a ball off a balcony.
- **T1:** The foil drifts downward gently.
- **T2:** The foil drops swiftly downward.
- **Notes:** 12w / 14w; 5w / 5w. Matched target-synonym twin of `FD18a`, holding contexts fixed.

### FD18h (`same_mass_shape_in_air` | `clay_disk_vs_sphere_pool_drop` | `shape_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=FD18e` | `medium=liquid` | `setting=water_swimming_boating`)
- **C1:** Leo drops a fist of modeling clay flattened into a wide plate into deep water.
- **C2:** Leo drops a fist of modeling clay rolled into a compact ball into deep water.
- **T1:** The clay does not sink down fast.
- **T2:** The clay does not drift down slowly.
- **Notes:** 15w / 15w; 7w / 7w. Matched negated-target twin of `FD18e` on negation-free contexts.

### FD18i (`same_mass_shape_in_air` | `matching_scarves_flat_vs_knotted_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FD18b` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Two matching scarves drop off a balcony. The crimson is spread wide and the violet knotted tight.
- **C2:** Two matching scarves drop off a balcony. The violet is spread wide and the crimson knotted tight.
- **T1:** The crimson scarf settles down much later.
- **T2:** The violet scarf settles down much later.
- **Notes:** 17w / 17w; 7w / 7w. Matched converse-polarity twin of `FD18b`, querying the slower spread scarf instead.

---

### Sub-scenario 5.3: `drag_vs_buoyancy_in_air` (9 pairs: 6 core + 3 ctrl)
*Plain goal: In calm indoor air, aerodynamic drag only slows downward fall—it never lifts a denser-than-air object upward—whereas buoyancy sends a lighter-than-air object upward to the ceiling.*

### FD19a (`drag_vs_buoyancy_in_air` | `silk_scarf_vs_helium_balloon_room` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=household_everyday`)
- **C1:** Eli lets go of a wide open silk scarf at waist height in calm air.
- **C2:** Eli lets go of a helium-filled balloon at waist height in calm air.
- **T1:** It drifts slowly downward to the floor.
- **T2:** It floats steadily upward to the ceiling.
- **Notes:** 15w / 13w; 7w / 7w. Comma-free baseline holding verb (`lets go of`) fixed to separate slow downward drag from upward buoyancy.

### FD19b (`drag_vs_buoyancy_in_air` | `canopy_vs_gas_toy_hall_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two toys are released in still hall air. The purple has an open canopy and the teal holds lighter-than-air gas.
- **C2:** Two toys are released in still hall air. The teal has an open canopy and the purple holds lighter-than-air gas.
- **T1:** The purple toy still falls downward.
- **T2:** The teal toy still falls downward.
- **Notes:** 20w / 20w; 6w / 6w. Two-sentence exact word-bag swap (`purple` ↔ `teal`) directly separating Family 3 drag from Family 2 buoyancy.

### FD19c (`drag_vs_buoyancy_in_air` | `feather_vs_hot_lantern_calm_air` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Maya releases a soft wide bird feather in dead-calm cool night air.
- **C2:** Maya releases a glowing hot-air silk lantern in dead-calm cool night air.
- **T1:** Air drag merely slows its downward fall.
- **T2:** Warm lift carries it clear overhead.
- **Notes:** 12w / 12w; 7w / 6w. Outdoor contrast separating a slow-falling feather from a buoyant hot-air lantern.

### FD19d (`drag_vs_buoyancy_in_air` | `napkin_vs_gas_bag_gym_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Two light objects are released inside a calm gym. The red is flat tissue and the blue holds helium.
- **C2:** Two light objects are released inside a calm gym. The blue is flat tissue and the red holds helium.
- **T1:** The red object settles onto the floor.
- **T2:** The blue object settles onto the floor.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) contrasting flat tissue drag against helium buoyancy.

### FD19e (`drag_vs_buoyancy_in_air` | `open_chute_vs_buoyant_bag_pier_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=water_swimming_boating`)
- **C1:** Sam releases a green parcel under an open chute and a yellow hydrogen-filled parcel less dense overall than air.
- **C2:** Sam releases a yellow parcel under an open chute and a green hydrogen-filled parcel less dense overall than air.
- **T1:** Only the yellow parcel climbs to the rafters.
- **T2:** Only the green parcel climbs to the rafters.
- **Notes:** 19w / 19w; 8w / 8w. The density comparison applies to the entire filled parcel. The chute slows the other parcel’s fall.

### FD19f (`drag_vs_buoyancy_in_air` | `coffee_filter_vs_lighter_gas_room` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=household_everyday`)
- **C1:** Nora opens her hand on a wide coffee filter in still kitchen air.
- **C2:** Nora opens her hand on a balloon of lighter-than-air gas in still kitchen air.
- **T1:** It ends up resting down on the tiles.
- **T2:** It rises until it bumps the ceiling.
- **Notes:** 13w / 14w; 8w / 7w. Kitchen contrast separating high-drag filter fall from lighter-than-air rise.

### FD19g (`drag_vs_buoyancy_in_air` | `silk_scarf_vs_helium_balloon_room` | `mechanism_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=FD19a` | `medium=gas` | `setting=household_everyday`)
- **C1:** Eli drops a broad unfolded silk scarf from waist height in still air.
- **C2:** Eli drops a helium-filled balloon from waist height in still air.
- **T1:** It drifts slowly downward to the floor.
- **T2:** It floats steadily upward to the ceiling.
- **Notes:** 13w / 11w; 7w / 7w. Matched synonym-predicate twin of `FD19a`, holding targets fixed.

### FD19h (`drag_vs_buoyancy_in_air` | `coffee_filter_vs_lighter_gas_room` | `mechanism_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=FD19f` | `medium=gas` | `setting=household_everyday`)
- **C1:** Nora opens her hand on a wide coffee filter in still kitchen air.
- **C2:** Nora opens her hand on a balloon of lighter-than-air gas in still kitchen air.
- **T1:** It does not climb toward the ceiling.
- **T2:** It does not settle onto the tiles.
- **Notes:** 13w / 14w; 7w / 7w. Matched negated-target twin of `FD19f` on negation-free contexts.

### FD19i (`drag_vs_buoyancy_in_air` | `napkin_vs_gas_bag_gym_swap` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=FD19d` | `medium=gas` | `setting=sports_recreation`)
- **C1:** Two light objects were released inside a calm gym. The red was flat tissue and the blue held helium.
- **C2:** Two light objects were released inside a calm gym. The blue was flat tissue and the red held helium.
- **T1:** The red object settled onto the floor.
- **T2:** The blue object settled onto the floor.
- **Notes:** 19w / 19w; 7w / 7w. Matched past-tense twin of `FD19d`.

---

### Sub-scenario 5.4: `orientation_vs_size_drag` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Orientation relative to a fluid flow can outweigh overall size—pushing a smaller flat board, tray, or paddle wide face first meets heavier drag than slicing a larger one thin edge first.*

### FD20a (`orientation_vs_size_drag` | `boards_orientation_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FD20b` | `medium=liquid` | `setting=water_swimming_boating` | `grid=FD20` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Both move equally fast underwater. The larger brown board travels broadside. Exposing less area, the smaller gray board travels edgewise.
- **C2:** Both move equally fast underwater. The larger gray board travels broadside. Exposing less area, the smaller brown board travels edgewise.
- **T1:** The brown board meets stronger water drag.
- **T2:** The gray board meets stronger water drag.
- **Notes:** 20w / 20w; 7w / 7w. The edgewise board presents less area to the water, regardless of overall size.

### FD20b (`orientation_vs_size_drag` | `boards_orientation_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FD20a` | `medium=liquid` | `setting=water_swimming_boating` | `grid=FD20` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Both move equally fast underwater. The smaller brown board travels broadside. Exposing less area, the larger gray board travels edgewise.
- **C2:** Both move equally fast underwater. The smaller gray board travels broadside. Exposing less area, the larger brown board travels edgewise.
- **T1:** The brown board meets stronger water drag.
- **T2:** The gray board meets stronger water drag.
- **Notes:** 20w / 20w; 7w / 7w. The edgewise board presents less area to the water, regardless of overall size.

### FD20c (`orientation_vs_size_drag` | `tray_small_flat_vs_large_edge_fan` | `orientation_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=household_everyday`)
- **C1:** Ben holds a small baking tray wide face forward in front of a strong fan.
- **C2:** Ben holds a large baking tray thin edge forward in front of a strong fan.
- **T1:** The air pushes hard on the tray.
- **T2:** The air slips easily past the tray.
- **Notes:** 15w / 15w; 7w / 7w. Household conflicting orientation-vs-size baseline with zero commas.

### FD20d (`orientation_vs_size_drag` | `sheets_wind_orientation_size_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two plywood panels face a steady gale. The small tan turns flat face into wind and the large pink sideways.
- **C2:** Two plywood panels face a steady gale. The small pink turns flat face into wind and the large tan sideways.
- **T1:** The tan panel catches heavier wind push.
- **T2:** The pink panel catches heavier wind push.
- **Notes:** 20w / 20w; 7w / 7w. Worksite conflicting exact word-bag swap (`tan` ↔ `pink`).

### FD20e (`orientation_vs_size_drag` | `paddles_small_flat_vs_large_edge_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=liquid` | `setting=sports_recreation`)
- **C1:** Two paddles cut through pool water equally fast. The large navy moves narrow edge first and the small maroon flat.
- **C2:** Two paddles cut through pool water equally fast. The large maroon moves narrow edge first and the small navy flat.
- **T1:** The maroon paddle drags much harder.
- **T2:** The navy paddle drags much harder.
- **Notes:** 20w / 20w; 6w / 6w. Pool conflicting exact word-bag swap (`navy` ↔ `maroon`) querying the smaller flat-facing paddle.

### FD20f (`orientation_vs_size_drag` | `cardboard_wind_orientation_size_nature` | `orientation_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Sam carries a small stiff sign turned square against a brisk valley gust.
- **C2:** Sam carries a huge stiff sign turned sideways against a brisk valley gust.
- **T1:** The gust pushes back hard.
- **T2:** The gust slips past with ease.
- **Notes:** 13w / 13w; 5w / 6w. Outdoor conflicting dissociation opposing sign size against square-facing vs. sideways orientation.

### FD20g (`orientation_vs_size_drag` | `tray_small_flat_vs_large_edge_fan` | `orientation_size_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=FD20c` | `medium=gas` | `setting=household_everyday`)
- **C1:** Ben holds a small baking tray wide face forward in front of a strong fan.
- **C2:** Ben holds a large baking tray thin edge forward in front of a strong fan.
- **T1:** The breeze shoves firmly against the tray.
- **T2:** The breeze flows smoothly around the tray.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym twin of `FD20c`, holding contexts fixed.

### FD20h (`orientation_vs_size_drag` | `sheets_wind_orientation_size_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FD20d` | `medium=gas` | `setting=workshop_transit`)
- **C1:** Two plywood panels face a steady gale. The small tan turns flat face into wind and the large pink sideways.
- **C2:** Two plywood panels face a steady gale. The small pink turns flat face into wind and the large tan sideways.
- **T1:** The pink panel feels much lighter wind push.
- **T2:** The tan panel feels much lighter wind push.
- **Notes:** 20w / 20w; 8w / 8w. Matched converse-polarity twin of `FD20d`, querying the sideways-turned panel instead.

### FD20i (`orientation_vs_size_drag` | `cardboard_wind_orientation_size_nature` | `orientation_size_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=FD20f` | `medium=gas` | `setting=outdoors_wind_sky`)
- **C1:** Sam carried a small stiff sign turned square against a brisk valley gust.
- **C2:** Sam carried a huge stiff sign turned sideways against a brisk valley gust.
- **T1:** The gust pushed back hard.
- **T2:** The gust slipped past with ease.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense twin of `FD20f`.

### FD20j (`orientation_vs_size_drag` | `boards_orientation_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=FD20a` | `medium=liquid` | `setting=water_swimming_boating` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=FD20` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Both move equally fast underwater. Exposing less area, the smaller gray board travels edgewise. The larger brown board travels broadside.
- **C2:** Both move equally fast underwater. Exposing less area, the smaller brown board travels edgewise. The larger gray board travels broadside.
- **T1:** The brown board meets stronger water drag.
- **T2:** The gray board meets stronger water drag.
- **Notes:** 20w / 20w; 7w / 7w. Matched to `FD20a`. Reverse the order of the two objects.

### FD20k (`orientation_vs_size_drag` | `boards_orientation_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=FD20b` | `medium=liquid` | `setting=water_swimming_boating` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=FD20` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Both move equally fast underwater. Exposing less area, the larger gray board travels edgewise. The smaller brown board travels broadside.
- **C2:** Both move equally fast underwater. Exposing less area, the larger brown board travels edgewise. The smaller gray board travels broadside.
- **T1:** The brown board meets stronger water drag.
- **T2:** The gray board meets stronger water drag.
- **Notes:** 20w / 20w; 7w / 7w. Matched to `FD20b`. Reverse the order of the two objects.
