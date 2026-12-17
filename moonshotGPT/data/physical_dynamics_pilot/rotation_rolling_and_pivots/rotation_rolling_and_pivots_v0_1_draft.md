# Rotation, rolling, and pivots family draft — v0.2 (208 pairs, 133 core + 75 controls)

Compiled design draft for `rotation_rolling_and_pivots`, Family 5 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`). RP21 adds nine core pairs and four controls to the original 124 core pairs plus 65 base matched linguistic controls (13 per skill: `2 mention_order`, `1 context_voice=passive`, `2 synonym_predicate`, `2 target_synonym`, `2 target_form=negated`, `2 target_polarity=converse`, `2 tense=past`, including a 2×2 `cue_alignment × mention_order` grid in Skill 5) plus 6 `supplement=dissociation` mention-order controls completing all four 2×2 grids (`RP17`–`RP20`).

- **Weighting:** `domain (physical_dynamics) → family (rotation_rolling_and_pivots) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **pivots, hinges, and leverage; rolling geometry and wheel/spool motion; spinning rotational inertia, upright spin stability, and mass-radius spin changes; coupled gears, belts, chains, and fixed pulleys; and rotational cue dissociations** across five everyday settings (`workshop_tools`, `household_everyday`, `playground_sports`, `yard_outdoors`, `craft_toys_recreation`).
- **Explicit boundary exclusions:**
  - **No static overhang tipping, static seesaw weight equilibrium, or static base-width/CG stability** → covered in `physical_relations_pilot` (`stability_and_balance`).
  - **No rolling-vs.-sliding friction drag or locked-wheel braking resistance across floors** → covered in `physical_interactions_pilot` (`friction`).
  - **No flat-surface linear pushes or pairwise collisions** → covered in `physical_interactions_pilot` (`applied_forces`, `collisions_and_reciprocity`).
  - **No slope steepness/height races, buoyancy, fluid drag, wind pinwheels, or elastic pendulums/recoil** → covered in Families 1–4.
  - **No linear inertial lurching or moving reference frames** → deferred to Family 6 (`kinematics_and_inertial_frames`).
  - **No brittle breaking/snapping or cardinal directions (`north`/`south`/`east`/`west`)** → deferred to `material_properties` and `spatial_benchmark`.
- **Scene minimalism & length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`), 100% standalone; targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; explicit object nouns on every color/pattern label; 1-step; see the release labels for support under everyday assumptions.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `pivots_hinges_and_leverage` | `leverage_distance_and_turning_ease`, `pivot_side_and_opposite_end_motion`, `radius_and_arc_travel_on_pivot`, `reverse_pivot_and_leverage_inference` | Drafted | `RP01a–RP04k` | 38 (25 core + 13 ctrl) |
| `rolling_geometry_and_wheel_motion` | `rolling_shape_and_orientation`, `wheel_size_and_distance_per_turn`, `straight_vs_curved_rolling_path`, `reverse_rolling_geometry_inference`, `rolling_vs_sliding` | Drafted | `RP05a–RP08k`, `RP21a–m` | 51 (34 core + 17 ctrl) |
| `spinning_rotational_inertia_and_stability` | `spin_inertia_starting_and_stopping`, `spinning_upright_stability_vs_toppling`, `mass_radius_and_spin_speed_change`, `reverse_spin_and_inertia_inference` | Drafted | `RP09a–RP12k` | 38 (25 core + 13 ctrl) |
| `coupled_rotation_gears_belts_and_pulleys` | `meshed_gears_and_rollers_direction`, `belt_chain_and_pulley_direction`, `gear_and_pulley_size_speed_ratio`, `reverse_coupled_rotation_inference` | Drafted | `RP13a–RP16k` | 38 (25 core + 13 ctrl) |
| `rotation_rolling_and_pivots_dissociation` | `leverage_distance_vs_grip_size`, `wheel_size_vs_weight_per_turn`, `radial_distance_vs_weight_arc_speed`, `gear_size_vs_weight_spin_rate` | Drafted | `RP17a–RP20k` | 43 (24 core + 19 ctrl) |
| **Total** | **21 sub-scenarios** | **Drafted** | **`RP01a–RP21m`** | **208 (133 core + 75 ctrl)** |

## Matched control slices (75 pairs, 65 base + 6 grid + 4 rolling controls)

- RP21i checks a full turn. RP21k–m vary the wording of RP21b, RP21e and RP21g.

- **`cue_alignment × mention_order` (four 2×2 grids on identical targets in Skill 5):**
  - `RP17` (`leverage_distance_vs_grip_size`): `RP17a`, `RP17b`, `RP17g`, `RP17h`
  - `RP18` (`wheel_size_vs_weight_per_turn`): `RP18a`, `RP18b`, `RP18j`, `RP18k`
  - `RP19` (`radial_distance_vs_weight_arc_speed`): `RP19a`, `RP19b`, `RP19j`, `RP19k`
  - `RP20` (`gear_size_vs_weight_spin_rate`): `RP20a`, `RP20b`, `RP20j`, `RP20k`
- **`mention_order` (10 base + 6 supplement):** `RP01e↔RP01g`, `RP04f↔RP04h`, `RP05e↔RP05g`, `RP08e↔RP08h`, `RP09e↔RP09g`, `RP12e↔RP12h`, `RP13e↔RP13g`, `RP16e↔RP16h`, `RP17a↔RP17g`, `RP17b↔RP17h` (+ `RP18a↔RP18j`, `RP18b↔RP18k`, `RP19a↔RP19j`, `RP19b↔RP19k`, `RP20a↔RP20j`, `RP20b↔RP20k`)
- **`context_voice=passive` (5 matched pairs):** `RP01a↔RP01h`, `RP05a↔RP05h`, `RP09a↔RP09h`, `RP13a↔RP13h`, `RP17c↔RP17i`
- **`synonym_predicate` (10 matched pairs):** `RP01b↔RP01i`, `RP03a↔RP03g`, `RP05b↔RP05i`, `RP07a↔RP07g`, `RP09b↔RP09i`, `RP11a↔RP11g`, `RP14a↔RP14g`, `RP15a↔RP15g`, `RP18c↔RP18g`, `RP19c↔RP19g`
- **`target_synonym` (10 matched pairs):** `RP02a↔RP02g`, `RP04a↔RP04i`, `RP06a↔RP06g`, `RP08a↔RP08i`, `RP10a↔RP10g`, `RP12a↔RP12i`, `RP14b↔RP14h`, `RP16a↔RP16i`, `RP18d↔RP18h`, `RP20c↔RP20g`
- **`target_form=negated` (10 matched pairs, zero context negation):** `RP02b↔RP02h`, `RP03c↔RP03h`, `RP06b↔RP06h`, `RP07c↔RP07h`, `RP10b↔RP10h`, `RP11b↔RP11h`, `RP14d↔RP14i`, `RP15b↔RP15h`, `RP17d↔RP17j`, `RP19d↔RP19h`
- **`target_polarity=converse` (10 matched pairs):** `RP03e↔RP03i`, `RP04e↔RP04j`, `RP06e↔RP06i`, `RP08f↔RP08j`, `RP10e↔RP10i`, `RP12f↔RP12j`, `RP15e↔RP15i`, `RP16f↔RP16j`, `RP18e↔RP18i`, `RP20e↔RP20h`
- **`tense=past` (10 matched pairs):** `RP02c↔RP02i`, `RP04c↔RP04k`, `RP07d↔RP07i`, `RP08d↔RP08k`, `RP11c↔RP11i`, `RP12c↔RP12k`, `RP13c↔RP13i`, `RP16b↔RP16k`, `RP19e↔RP19i`, `RP20d↔RP20i`

---

## Skill 1: `pivots_hinges_and_leverage` (`RP01a–RP04k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how pushing or turning a hinged or pivoted rigid body produces rotational motion—pushing farther from a hinge, pivot, or bolt axis turns it far more easily than pushing close to the pivot; pushing one side of a pivot moves the opposite end the reverse way; and points farther from the pivot sweep through longer, faster arcs during the same turn.*

### Sub-scenario 1.1: `leverage_distance_and_turning_ease` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Pushing or pulling farther from a hinge, pivot, or bolt axis makes a rigid gate, wrench, lever, or handle turn easily, whereas pushing close to the pivot makes it hard to budge.*

### RP01a (`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Maya pushes a heavy unlatched gate far from its hinges.
- **C2:** Maya pushes a heavy unlatched gate right next to its hinges.
- **T1:** The gate swings open easily.
- **T2:** The gate barely budges.
- **Notes:** 10w / 11w; 5w / 4w. Direct yard baseline testing explicit distance from hinges on a free-swinging gate.

### RP01b (`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Sam grips a stiff garden valve around its outer rim and twists.
- **C2:** Sam grips a stiff garden valve around its center hub and twists.
- **T1:** The valve turns smoothly.
- **T2:** The valve resists tightly.
- **Notes:** 12w / 12w; 4w / 4w. Semi-mechanical valve baseline isolating outer-rim leverage vs. center-hub grip.

### RP01c (`leverage_distance_and_turning_ease` | `crowbar_long_vs_short_pry` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Using a sturdy pry bar over a rock, Ana presses near its far tip.
- **C2:** Using a sturdy pry bar over a rock, Ana presses close to the rock.
- **T1:** The buried boulder lifts with little strain.
- **T2:** The buried boulder stays stubbornly stuck.
- **Notes:** 14w / 14w; 7w / 6w. Lever-arm outdoor baseline contrasting pressing far from vs. close to the support rock.

### RP01d (`leverage_distance_and_turning_ease` | `cabinet_flap_edge_vs_hinge_passive` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A heavy unlatched oak shutter is nudged along its outer edge.
- **C2:** A heavy unlatched oak shutter is nudged right beside its hinge.
- **T1:** The shutter swings wide freely.
- **T2:** The shutter holds almost motionless.
- **Notes:** 11w / 11w; 5w / 5w. Passive object-first household baseline testing shutter leverage distance.

### RP01e (`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Leo tries two wrenches on a tight bolt. The brown wrench is long while the gray wrench is short.
- **C2:** Leo tries two wrenches on a tight bolt. The gray wrench is long while the brown wrench is short.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) testing wrench handle length on a tight bolt.

### RP01f (`leverage_distance_and_turning_ease` | `cranks_long_vs_short_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two music boxes have stiff stems. The purple crank is long while the teal crank is short.
- **C2:** Two music boxes have stiff stems. The teal crank is long while the purple crank is short.
- **T1:** The teal crank takes heavier finger effort.
- **T2:** The purple crank takes heavier finger effort.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the harder-to-turn second-mentioned short crank.

### RP01g (`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP01e` | `setting=workshop_tools`)
- **C1:** Leo tries two wrenches on a tight bolt. The gray wrench is short while the brown wrench is long.
- **C2:** Leo tries two wrenches on a tight bolt. The brown wrench is short while the gray wrench is long.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 19w / 19w; 8w / 8w. Strict mention-order twin of `RP01e`, preserving every word while naming the longer wrench second.

### RP01h (`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | `position_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RP01a` | `setting=yard_outdoors`)
- **C1:** A heavy unlatched gate is pushed far from its hinges by Maya.
- **C2:** A heavy unlatched gate is pushed right next to its hinges by Maya.
- **T1:** The gate swings open easily.
- **T2:** The gate barely budges.
- **Notes:** 12w / 13w; 5w / 4w. Matched passive-voice twin of `RP01a`, holding targets fixed.

### RP01i (`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | `position_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP01b` | `setting=workshop_tools`)
- **C1:** Sam grasps a stiff garden valve around its outer rim and turns.
- **C2:** Sam grasps a stiff garden valve around its center hub and turns.
- **T1:** The valve turns smoothly.
- **T2:** The valve resists tightly.
- **Notes:** 12w / 12w; 4w / 4w. Matched synonym-predicate twin of `RP01b`, holding targets fixed.

---

### Sub-scenario 1.2: `pivot_side_and_opposite_end_motion` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Pushing one end or side of a pivoted seesaw, revolving door, paddle, or lever moves the opposite end the reverse way, and pushing the opposite side or direction reverses the turn.*

### RP02a (`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Sam holds one end of a level playground seesaw and presses it down.
- **C2:** Sam holds one end of a level playground seesaw and lifts it up.
- **T1:** The opposite end rises into the air.
- **T2:** The opposite end drops toward the ground.
- **Notes:** 13w / 13w; 7w / 7w. Everyday playground baseline isolating opposite-end vertical motion across a center pivot.

### RP02b (`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Nora pushes the left panel of a revolving door forward.
- **C2:** Nora pushes the right panel of a revolving door forward.
- **T1:** The door turns clockwise from above.
- **T2:** The door turns counterclockwise from above.
- **Notes:** 10w / 10w; 6w / 6w. Everyday revolving-door baseline contrasting which side of the center pivot is pushed forward.

### RP02c (`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** A yard pump handle pivots on a central pin. Eli pushes the grip downward.
- **C2:** A yard pump handle pivots on a central pin. Eli pulls the grip upward.
- **T1:** The inner rod climbs higher.
- **T2:** The inner rod sinks lower.
- **Notes:** 14w / 14w; 5w / 5w. Semi-mechanical yard pump baseline showing opposite-end motion across a central pin.

### RP02d (`pivot_side_and_opposite_end_motion` | `turnstile_left_vs_right_arm` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Maya shoves the left bar of a centered stadium turnstile ahead.
- **C2:** Maya shoves the right bar of a centered stadium turnstile ahead.
- **T1:** The turnstile rotates clockwise from above.
- **T2:** The turnstile rotates counterclockwise from above.
- **Notes:** 11w / 11w; 6w / 6w. Semi-mechanical stadium turnstile baseline testing push side across a central axis.

### RP02e (`pivot_side_and_opposite_end_motion` | `paddles_top_push_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=playground_sports`)
- **C1:** Two canoe paddles pivot at their middles. The tan paddle tilts top forward while the pink paddle tilts top back.
- **C2:** Two canoe paddles pivot at their middles. The pink paddle tilts top forward while the tan paddle tilts top back.
- **T1:** The tan paddle swings its blade backward.
- **T2:** The pink paddle swings its blade backward.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) testing opposite-end blade swing on mid-pivoted paddles.

### RP02f (`pivot_side_and_opposite_end_motion` | `bars_left_push_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two bench levers pivot centrally. Leo lowers the maroon lever handle while raising the navy lever handle.
- **C2:** Two bench levers pivot centrally. Leo lowers the navy lever handle while raising the maroon lever handle.
- **T1:** The maroon lever lifts its far tip.
- **T2:** The navy lever lifts its far tip.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-end rise on central-pivot shop levers.

### RP02g (`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP02a` | `setting=playground_sports`)
- **C1:** Sam holds one end of a level playground seesaw and presses it down.
- **C2:** Sam holds one end of a level playground seesaw and lifts it up.
- **T1:** The far end climbs high aloft.
- **T2:** The far end plunges low below.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP02a`, holding contexts fixed.

### RP02h (`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | `position_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP02b` | `setting=household_everyday`)
- **C1:** Nora pushes the left panel of a revolving door forward.
- **C2:** Nora pushes the right panel of a revolving door forward.
- **T1:** The door does not turn counterclockwise from above.
- **T2:** The door does not turn clockwise from above.
- **Notes:** 10w / 10w; 8w / 8w. Matched negated-target twin of `RP02b`, holding negation-free contexts fixed.

### RP02i (`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RP02c` | `setting=yard_outdoors`)
- **C1:** A yard pump handle pivoted on a central pin. Eli pushed the grip downward.
- **C2:** A yard pump handle pivoted on a central pin. Eli pulled the grip upward.
- **T1:** The inner rod climbed higher.
- **T2:** The inner rod sank lower.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense twin of `RP02c`.

---

### Sub-scenario 1.3: `radius_and_arc_travel_on_pivot` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When a rotating platform, blade, or door turns around its center or hinge, a point or rider near the outer rim sweeps through a much longer curved path and moves faster than one near the center.*

### RP03a (`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** A child sits near the outer railing of a spinning merry-go-round.
- **C2:** A child sits right beside the center pole of a spinning merry-go-round.
- **T1:** The child zips around a wide circle fast.
- **T2:** The child turns slowly in a tight loop.
- **Notes:** 11w / 12w; 8w / 8w. Everyday playground baseline isolating outer-rim speed and path length vs. center pole.

### RP03b (`radius_and_arc_travel_on_pivot` | `wiper_raindrop_tip_vs_base` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A raindrop clings near the far tip of a sweeping windshield wiper.
- **C2:** A raindrop clings right near the pivot joint of a sweeping windshield wiper.
- **T1:** The raindrop glides across a long curved track.
- **T2:** The raindrop shifts along a short tiny curve.
- **Notes:** 12w / 13w; 8w / 8w. Everyday car-wiper baseline contrasting arc length at blade tip vs. pivot joint.

### RP03c (`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A beetle perches on the outer tip of a turning clock hand.
- **C2:** A beetle perches right beside the middle pin of a turning clock hand.
- **T1:** The beetle travels a wide path each hour.
- **T2:** The beetle traces a tiny ring each hour.
- **Notes:** 12w / 13w; 8w / 8w. Clock-hand baseline isolating swept path length at outer tip vs. middle pin.

### RP03d (`radius_and_arc_travel_on_pivot` | `revolving_door_outer_vs_inner_walk` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Passing through a revolving glass door, Ava walks near the outer wall.
- **C2:** Passing through a revolving glass door, Ava walks close to the central post.
- **T1:** Ava strides swiftly along a broad curve.
- **T2:** Ava steps slowly around a narrow bend.
- **Notes:** 12w / 13w; 7w / 7w. Everyday lobby scene contrasting outer-wall speed vs. inner-post pace inside a revolving door.

### RP03e (`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.
- **C2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.
- **T1:** The crimson mug travels faster around the circle.
- **T2:** The violet mug travels faster around the circle.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing radial travel speed on a spinning turntable.

### RP03f (`radius_and_arc_travel_on_pivot` | `fan_stickers_tip_vs_hub_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** A ceiling fan turns. The dotted sticker rides a blade tip while the plain sticker rides near the hub.
- **C2:** A ceiling fan turns. The plain sticker rides a blade tip while the dotted sticker rides near the hub.
- **T1:** The plain sticker moves slower than the dotted sticker.
- **T2:** The dotted sticker moves slower than the plain sticker.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag swap (`dotted` ↔ `plain`) querying the slower hub sticker on a ceiling fan.

### RP03g (`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | `position_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP03a` | `setting=playground_sports`)
- **C1:** A child rides along the outer railing of a whirling merry-go-round.
- **C2:** A child rides right beside the center pole of a whirling merry-go-round.
- **T1:** The child zips around a wide circle fast.
- **T2:** The child turns slowly in a tight loop.
- **Notes:** 11w / 12w; 8w / 8w. Matched synonym-predicate twin of `RP03a`, holding targets fixed.

### RP03h (`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | `position_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP03c` | `setting=craft_toys_recreation`)
- **C1:** A beetle perches on the outer tip of a turning clock hand.
- **C2:** A beetle perches right beside the middle pin of a turning clock hand.
- **T1:** The beetle does not trace a tiny ring each hour.
- **T2:** The beetle does not travel a wide path each hour.
- **Notes:** 12w / 13w; 10w / 10w. Matched negated-target twin of `RP03c`, holding negation-free contexts fixed.

### RP03i (`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=RP03e` | `setting=craft_toys_recreation`)
- **C1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.
- **C2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.
- **T1:** The violet mug travels slower around the circle.
- **T2:** The crimson mug travels slower around the circle.
- **Notes:** 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP03e`, holding contexts fixed and querying the slower center mug.

---

### Sub-scenario 1.4: `reverse_pivot_and_leverage_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Given an observed turning outcome—an unlatched door swinging easily vs. barely budging, the far end of a seesaw rising vs. dropping, or one rider sweeping a much wider path than another—infer push distance from the pivot, push direction, or radial position.*

### RP04a (`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.
- **C2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.
- **T1:** Eli shoves far from the hinges.
- **T2:** Eli shoves right next to the hinges.
- **Notes:** 13w / 12w; 6w / 7w. Reverse diagnostic with explicit unlatched state inferring push distance from hinges.

### RP04b (`reverse_pivot_and_leverage_inference` | `valve_turn_grip_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Nora twists a stiff iron valve steadily. The ring turns open without struggle.
- **C2:** Nora twists a stiff iron valve steadily. The ring stays locked in place.
- **T1:** Nora holds the valve along its wide rim.
- **T2:** Nora holds the valve near its middle shaft.
- **Notes:** 13w / 13w; 8w / 8w. Semi-mechanical yard reverse diagnostic inferring outer-rim vs. center-shaft grip on a stiff valve.

### RP04c (`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Leo moves one end of a level seesaw. The far seat climbs high.
- **C2:** Leo moves one end of a level seesaw. The far seat drops low.
- **T1:** Leo pushes his own end downward.
- **T2:** Leo lifts his own end upward.
- **Notes:** 13w / 13w; 6w / 6w. Everyday reverse diagnostic inferring near-end push direction from far-seat vertical travel.

### RP04d (`reverse_pivot_and_leverage_inference` | `revolving_door_direction_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya pushes forward on a revolving lobby door. From above it spins clockwise.
- **C2:** Maya pushes forward on a revolving lobby door. From above it spins counterclockwise.
- **T1:** Maya presses against the left glass wing.
- **T2:** Maya presses against the right glass wing.
- **Notes:** 13w / 13w; 7w / 7w. Reverse diagnostic inferring which side of a revolving door was pushed forward.

### RP04e (`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=playground_sports`)
- **C1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.
- **C2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.
- **T1:** The striped horse stands near the outer edge.
- **T2:** The spotted horse stands near the outer edge.
- **Notes:** 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring outer-rim position from path width.

### RP04f (`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Sam tests two ratchets on a rusted nut. The red ratchet loosens it smoothly while the blue ratchet stalls.
- **C2:** Sam tests two ratchets on a rusted nut. The blue ratchet loosens it smoothly while the red ratchet stalls.
- **T1:** The red ratchet has the longer handle.
- **T2:** The blue ratchet has the longer handle.
- **Notes:** 19w / 19w; 7w / 7w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring longer ratchet handle from turning ease.

### RP04g (`reverse_pivot_and_leverage_inference` | `turntable_beads_speed_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two beads ride a spinning record. The green bead blurs past rapidly while the yellow bead creeps slowly.
- **C2:** Two beads ride a spinning record. The yellow bead blurs past rapidly while the green bead creeps slowly.
- **T1:** The yellow bead rests close to the middle.
- **T2:** The green bead rests close to the middle.
- **Notes:** 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) querying the slower inner bead.

### RP04h (`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP04f` | `setting=workshop_tools`)
- **C1:** Sam tests two ratchets on a rusted nut. The blue ratchet stalls while the red ratchet loosens it smoothly.
- **C2:** Sam tests two ratchets on a rusted nut. The red ratchet stalls while the blue ratchet loosens it smoothly.
- **T1:** The red ratchet has the longer handle.
- **T2:** The blue ratchet has the longer handle.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `RP04f`, preserving every word while naming the queried ratchet second.

### RP04i (`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP04a` | `setting=yard_outdoors`)
- **C1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.
- **C2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.
- **T1:** Eli pushes near the outer edge.
- **T2:** Eli pushes close against the hinges.
- **Notes:** 13w / 12w; 6w / 6w. Matched target-synonym twin of `RP04a`, holding contexts fixed.

### RP04j (`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=RP04e` | `setting=playground_sports`)
- **C1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.
- **C2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.
- **T1:** The spotted horse stands near the center pole.
- **T2:** The striped horse stands near the center pole.
- **Notes:** 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP04e`, holding contexts fixed and querying the inner horse.

### RP04k (`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RP04c` | `setting=playground_sports`)
- **C1:** Leo moved one end of a level seesaw. The far seat climbed high.
- **C2:** Leo moved one end of a level seesaw. The far seat dropped low.
- **T1:** Leo pushed his own end downward.
- **T2:** Leo lifted his own end upward.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense twin of `RP04c`.

---

## Skill 2: `rolling_geometry_and_wheel_motion` (`RP05a–RP08k`, `RP21a–m`, 5 sub-scenarios, 51 pairs)

*Plain definition: Tests whether the model understands how shape geometry, rolling orientation, and wheel or spool size govern rolling motion—round curved surfaces roll readily while flat faces stay put without rolling, larger wheels and spools cover more distance (or wind more cord) per full turn than smaller ones, and uniform cylinders or upright hoops travel straight while tapered cones, narrow-base cups, or leaning hoops curve sideways. Contact and orientation distinguish rolling from sliding without turning.*

### Sub-scenario 2.1: `rolling_shape_and_orientation` (9 pairs: 6 core + 3 ctrl)
*Plain goal: On a gentle smooth tilt or under a light nudge, a round object or cylinder placed on its curved side rolls away smoothly, whereas a flat-sided cube or a cylinder stood upright on its flat base stays put without rolling.*

### RP05a (`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya sets a soup can on its curved side on a gently tilted board.
- **C2:** Maya sets a soup can upright on its flat bottom on a gently tilted board.
- **T1:** The can rolls down the board.
- **T2:** The can stays still in place.
- **Notes:** 14w / 15w; 6w / 6w. Household baseline isolating curved-side vs. flat-base orientation on a uniform gentle tilt.

### RP05b (`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Leo lays a round dowel sideways on a gently sloped workbench.
- **C2:** Leo lays a flat square block on a gently sloped workbench.
- **T1:** The wooden object glides downward easily.
- **T2:** The wooden object sits completely motionless.
- **Notes:** 11w / 11w; 6w / 6w. Workshop baseline contrasting round dowel rolling vs. square block staying put.

### RP05c (`rolling_shape_and_orientation` | `barrel_side_vs_end_yard` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** On a slight grassy slope, Sam places a sturdy barrel onto its rounded belly.
- **C2:** On a slight grassy slope, Sam places a sturdy barrel upright on its flat lid.
- **T1:** The barrel tumbles away down the hill.
- **T2:** The barrel holds steady right there.
- **Notes:** 14w / 15w; 7w / 6w. Outdoor baseline testing curved belly vs. flat end of the same barrel on a slight slope.

### RP05d (`rolling_shape_and_orientation` | `marble_vs_die_passive` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A smooth round marble is released on a slightly tilted tray.
- **C2:** A flat square wooden block is released on a slightly tilted tray.
- **T1:** The toy moves briskly across the tray.
- **T2:** The toy stays resting in one spot.
- **Notes:** 11w / 12w; 7w / 7w. Passive craft baseline contrasting round sphere vs. flat square block on a gentle tray.

### RP05e (`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two pieces sit on a gentle ramp. The tan piece is a ball while the pink piece is a cube.
- **C2:** Two pieces sit on a gentle ramp. The pink piece is a ball while the tan piece is a cube.
- **T1:** The tan piece rolls down the ramp.
- **T2:** The pink piece rolls down the ramp.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) contrasting round ball vs. flat-sided cube rolling.

### RP05f (`rolling_shape_and_orientation` | `jars_side_vs_upright_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Two jars rest on a gentle board. The white jar lies sideways while the black jar stands upright.
- **C2:** Two jars rest on a gentle board. The black jar lies sideways while the white jar stands upright.
- **T1:** The black jar stays put without turning.
- **T2:** The white jar stays put without turning.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) querying the upright stationary jar.

### RP05g (`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP05e` | `setting=craft_toys_recreation`)
- **C1:** Two pieces sit on a gentle ramp. The pink piece is a cube while the tan piece is a ball.
- **C2:** Two pieces sit on a gentle ramp. The tan piece is a cube while the pink piece is a ball.
- **T1:** The tan piece rolls down the ramp.
- **T2:** The pink piece rolls down the ramp.
- **Notes:** 20w / 20w; 7w / 7w. Strict mention-order twin of `RP05e`, preserving every word while naming the rolling ball second.

### RP05h (`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | `orientation_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RP05a` | `setting=household_everyday`)
- **C1:** A soup can is set on its curved side on a gently tilted board by Maya.
- **C2:** A soup can is set upright on its flat bottom on a gently tilted board by Maya.
- **T1:** The can rolls down the board.
- **T2:** The can stays still in place.
- **Notes:** 16w / 17w; 6w / 6w. Matched passive-voice twin of `RP05a`, holding targets fixed.

### RP05i (`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP05b` | `setting=workshop_tools`)
- **C1:** Leo sets a round dowel sideways on a slightly angled workbench.
- **C2:** Leo sets a flat square block on a slightly angled workbench.
- **T1:** The wooden object glides downward easily.
- **T2:** The wooden object sits completely motionless.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP05b`, holding targets fixed.

---

### Sub-scenario 2.2: `wheel_size_and_distance_per_turn` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Rolling without slipping, a larger wheel, roller, or spool covers far more distance (or winds far more cord) in one full turn than a smaller one, and needs fewer turns to cross the same path.*

### RP06a (`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Sam guides a large wagon wheel through one full turn across flat ground.
- **C2:** Sam guides a small wagon wheel through one full turn across flat ground.
- **T1:** The wheel covers a long stretch of ground.
- **T2:** The wheel covers a short stretch of ground.
- **Notes:** 13w / 13w; 8w / 8w. Yard baseline isolating wheel size and distance traveled per single full turn.

### RP06b (`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Ana cranks a huge garden hose reel once all the way around.
- **C2:** Ana cranks a tiny garden hose reel once all the way around.
- **T1:** Plenty of hose winds onto the drum.
- **T2:** Barely any hose winds onto the drum.
- **Notes:** 12w / 12w; 7w / 7w. Outdoor hose-reel baseline contrasting drum size and length wound per turn.

### RP06c (`wheel_size_and_distance_per_turn` | `paint_roller_wide_vs_slim_stroke` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Eli turns a thick round paint roller one full revolution down a wall.
- **C2:** Eli turns a thin round paint roller one full revolution down a wall.
- **T1:** The roller paints a tall stripe downward.
- **T2:** The roller paints a brief patch downward.
- **Notes:** 13w / 13w; 7w / 7w. Workshop baseline contrasting thick vs. thin roller diameter and painted track per turn.

### RP06d (`wheel_size_and_distance_per_turn` | `bike_vs_scooter_turns_same_path` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Maya rides a tall bicycle rim from one driveway end to the other.
- **C2:** Maya rides a miniature scooter rim from one driveway end to the other.
- **T1:** The rim completes only a few turns.
- **T2:** The rim completes very many turns.
- **Notes:** 13w / 13w; 7w / 6w. Playground baseline contrasting turn count over a fixed driveway for tall vs. miniature rims.

### RP06e (`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.
- **C2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.
- **T1:** The maroon spool winds up more thread.
- **T2:** The navy spool winds up more thread.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing spool size and cord wound per turn.

### RP06f (`wheel_size_and_distance_per_turn` | `rollers_small_vs_large_turns_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Two rolling pins cross a counter. One wide striped pin moves beside one slim spotted pin.
- **C2:** Two rolling pins cross a counter. One wide spotted pin moves beside one slim striped pin.
- **T1:** The spotted pin makes more full turns.
- **T2:** The striped pin makes more full turns.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slimmer rolling pin completing more turns.

### RP06g (`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | `size_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP06a` | `setting=yard_outdoors`)
- **C1:** Sam guides a large wagon wheel through one full turn across flat ground.
- **C2:** Sam guides a small wagon wheel through one full turn across flat ground.
- **T1:** The wheel travels far forward.
- **T2:** The wheel moves only a short way.
- **Notes:** 13w / 13w; 5w / 7w. Matched target-synonym twin of `RP06a`, holding contexts fixed.

### RP06h (`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | `size_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP06b` | `setting=yard_outdoors`)
- **C1:** Ana cranks a huge garden hose reel once all the way around.
- **C2:** Ana cranks a tiny garden hose reel once all the way around.
- **T1:** The drum does not wind in just a small bit.
- **T2:** The drum does not wind in a long length.
- **Notes:** 12w / 12w; 10w / 9w. Matched negated-target twin of `RP06b`, holding negation-free contexts fixed.

### RP06i (`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=RP06e` | `setting=craft_toys_recreation`)
- **C1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.
- **C2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.
- **T1:** The navy spool winds up less thread.
- **T2:** The maroon spool winds up less thread.
- **Notes:** 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP06e`, holding contexts fixed and querying the smaller spool.

---

### Sub-scenario 2.3: `straight_vs_curved_rolling_path` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Nudged across a smooth flat surface, an even-width cylinder, upright hoop, or straight-wheeled cart travels in a straight line, whereas a tapered cone or cup narrower at one end, a leaning hoop, or a cart with turned front wheels curves off to the side.*

### RP07a (`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Ana nudges a plastic cup of even width sideways across a flat counter.
- **C2:** Ana nudges a plastic cup narrower at the base sideways across a flat counter.
- **T1:** The cup heads straight forward.
- **T2:** The cup veers into a curve.
- **Notes:** 13w / 14w; 5w / 6w. Kitchen baseline contrasting even-width straight travel vs. narrow-base curved path.

### RP07b (`straight_vs_curved_rolling_path` | `hoop_upright_vs_leaning_path` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Leo sends a hoop straight upright across a smooth flat courtyard.
- **C2:** Leo sends a hoop at a sideways angle across a smooth flat courtyard.
- **T1:** The hoop glides forward in a direct track.
- **T2:** The hoop bends off in a broad arc.
- **Notes:** 11w / 13w; 8w / 8w. Playground baseline contrasting upright straight coasting vs. angled curved path on a hoop.

### RP07c (`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Sam taps a uniform tumbler sideways across a smooth dining table.
- **C2:** Sam taps a tapered tumbler sideways across a smooth dining table.
- **T1:** The tumbler moves straight across the table.
- **T2:** The tumbler swings around in a curve.
- **Notes:** 11w / 11w; 7w / 7w. Everyday table baseline using `tapered` lightly against `uniform` on a glass tumbler.

### RP07d (`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Maya pushes a garden wagon forward with its front tires pointed straight.
- **C2:** Maya pushes a garden wagon forward with its front tires angled sideways.
- **T1:** The wagon travels down a direct line.
- **T2:** The wagon turns off in an arc.
- **Notes:** 12w / 12w; 7w / 7w. Yard wagon baseline isolating front-axle steering alignment vs. straight rolling.

### RP07e (`straight_vs_curved_rolling_path` | `pieces_cone_vs_tube_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Eli nudges two paper pieces sideways. The crimson piece is a cone while the violet piece is a tube.
- **C2:** Eli nudges two paper pieces sideways. The violet piece is a cone while the crimson piece is a tube.
- **T1:** The crimson piece curves around in an arc.
- **T2:** The violet piece curves around in an arc.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) contrasting cone curved travel vs. tube straight travel.

### RP07f (`straight_vs_curved_rolling_path` | `funnels_vs_pipes_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two plastic parts roll on a bench. The purple part is tapered while the teal part has even ends.
- **C2:** Two plastic parts roll on a bench. The teal part is tapered while the purple part has even ends.
- **T1:** The teal part heads straight forward.
- **T2:** The purple part heads straight forward.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`purple` ↔ `teal`) querying the straight-rolling even-ended part.

### RP07g (`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP07a` | `setting=household_everyday`)
- **C1:** Ana taps a plastic cup of even width sideways along a smooth counter.
- **C2:** Ana taps a plastic cup narrower at the base sideways along a smooth counter.
- **T1:** The cup heads straight forward.
- **T2:** The cup veers into a curve.
- **Notes:** 13w / 14w; 5w / 6w. Matched synonym-predicate twin of `RP07a`, holding targets fixed.

### RP07h (`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | `shape_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP07c` | `setting=household_everyday`)
- **C1:** Sam taps a uniform tumbler sideways across a smooth dining table.
- **C2:** Sam taps a tapered tumbler sideways across a smooth dining table.
- **T1:** The tumbler does not veer into a curve.
- **T2:** The tumbler does not move straight across.
- **Notes:** 11w / 11w; 8w / 7w. Matched negated-target twin of `RP07c`, holding negation-free contexts fixed.

### RP07i (`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RP07d` | `setting=yard_outdoors`)
- **C1:** Maya pushed a garden wagon forward with its front tires pointed straight.
- **C2:** Maya pushed a garden wagon forward with its front tires angled sideways.
- **T1:** The wagon traveled down a direct line.
- **T2:** The wagon turned off in an arc.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense twin of `RP07d`.

---

### Sub-scenario 2.4: `reverse_rolling_geometry_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Given an observed rolling outcome—a can rolling down a gentle board vs. staying still, one wheel taking many turns vs. few across a porch, or a nudged cup traveling straight vs. curving—infer its orientation/shape, wheel/spool size, or straight vs. tapered form.*

### RP08a (`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.
- **C2:** Maya puts a soup can on a gently tilted board. The can stays completely still.
- **T1:** The can rests on its curved side.
- **T2:** The can stands on its flat base.
- **Notes:** 15w / 15w; 7w / 7w. Reverse diagnostic inferring cylinder orientation from rolling vs. staying put on a gentle tilt.

### RP08b (`reverse_rolling_geometry_inference` | `wooden_piece_shape_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Leo sets a wooden piece on a slightly sloped bench. It rolls right away.
- **C2:** Leo sets a wooden piece on a slightly sloped bench. It never budges at all.
- **T1:** The wooden piece has a round shape.
- **T2:** The wooden piece has flat square faces.
- **Notes:** 14w / 15w; 7w / 7w. Reverse diagnostic inferring round vs. flat-sided shape from rolling behavior on a gentle slope.

### RP08c (`reverse_rolling_geometry_inference` | `hose_reel_size_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Sam turns a garden reel once around. A long stretch of twine winds up.
- **C2:** Sam turns a garden reel once around. Only a brief bit of twine winds up.
- **T1:** The garden reel has a wide drum.
- **T2:** The garden reel has a tiny drum.
- **Notes:** 14w / 15w; 7w / 7w. Reverse diagnostic inferring reel drum size from twine length wound in one turn.

### RP08d (`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Ana nudges a plastic cup sideways across a flat counter. It travels straight ahead.
- **C2:** Ana nudges a plastic cup sideways across a flat counter. It curves sharply sideways.
- **T1:** Both ends of the cup match in width.
- **T2:** One end of the cup is narrower.
- **Notes:** 14w / 14w; 8w / 7w. Reverse diagnostic inferring even width vs. narrower end from straight vs. curved path.

### RP08e (`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=yard_outdoors`)
- **C1:** Two tires cross a porch. The dotted tire makes many turns while the plain tire makes few turns.
- **C2:** Two tires cross a porch. The plain tire makes many turns while the dotted tire makes few turns.
- **T1:** The dotted tire is smaller than the plain tire.
- **T2:** The plain tire is smaller than the dotted tire.
- **Notes:** 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring smaller tire from higher turn count.

### RP08f (`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.
- **C2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.
- **T1:** The red toy is shaped like a ball.
- **T2:** The blue toy is shaped like a ball.
- **Notes:** 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring round ball shape from rolling.

### RP08g (`reverse_rolling_geometry_inference` | `hoops_lean_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=playground_sports`)
- **C1:** Nora sends two hoops across a gym. The green hoop curves left while the yellow hoop goes straight.
- **C2:** Nora sends two hoops across a gym. The yellow hoop curves left while the green hoop goes straight.
- **T1:** The green hoop leans sideways as it moves.
- **T2:** The yellow hoop leans sideways as it moves.
- **Notes:** 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring sideways lean from curved path.

### RP08h (`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP08e` | `setting=yard_outdoors`)
- **C1:** Two tires cross a porch. The plain tire makes few turns while the dotted tire makes many turns.
- **C2:** Two tires cross a porch. The dotted tire makes few turns while the plain tire makes many turns.
- **T1:** The dotted tire is smaller than the plain tire.
- **T2:** The plain tire is smaller than the dotted tire.
- **Notes:** 18w / 18w; 9w / 9w. Strict mention-order twin of `RP08e`, preserving every word while naming the queried smaller tire second.

### RP08i (`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP08a` | `setting=household_everyday`)
- **C1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.
- **C2:** Maya puts a soup can on a gently tilted board. The can stays completely still.
- **T1:** The can lies sideways on its rounded body.
- **T2:** The can sits upright on its flat end.
- **Notes:** 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP08a`, holding contexts fixed.

### RP08j (`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=RP08f` | `setting=craft_toys_recreation`)
- **C1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.
- **C2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.
- **T1:** The blue toy is shaped like a cube.
- **T2:** The red toy is shaped like a cube.
- **Notes:** 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP08f`, holding contexts fixed and querying the stationary cube.

### RP08k (`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RP08d` | `setting=household_everyday`)
- **C1:** Ana nudged a plastic cup sideways across a flat counter. It traveled straight ahead.
- **C2:** Ana nudged a plastic cup sideways across a flat counter. It curved sharply sideways.
- **T1:** Both ends of the cup matched in width.
- **T2:** One end of the cup was narrower.
- **Notes:** 14w / 14w; 8w / 7w. Matched past-tense twin of `RP08d`.

### Sub-scenario 2.5: `rolling_vs_sliding` (13 pairs, 9 core + 4 controls)
*Plain goal: Use turning, upright orientation, ground contact and visible marks to distinguish rolling from sliding without turning. The observations do not establish absence of slip.*

### RP21a (`rolling_vs_sliding` | `rolling_direct_motion` | `ball_rotation_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A ball moves across the floor, turning over and over.
- **C2:** A ball moves across the floor without turning at all.
- **T1:** The ball rolls across the floor.
- **T2:** The ball slides across the floor.
- **Notes:** 10w / 10w; 6w / 6w. R01a. Ball rotation provides the direct baseline.

### RP21b (`rolling_vs_sliding` | `rolling_direct_motion` | `wheel_rotation_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A toy car moves along the floor. Its wheels turn as it goes.
- **C2:** A toy car moves along the floor. Its wheels never turn as it goes.
- **T1:** The wheels roll along the floor.
- **T2:** The wheels slide along the floor.
- **Notes:** 13w / 14w; 6w / 6w. R06a. Track the wheels of the moving car.

### RP21c (`rolling_vs_sliding` | `rolling_can_orientation` | `orientation_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A can moves across the counter. It stays upright on its base the whole way.
- **C2:** A can moves across the counter. It turns over and over on its side.
- **T1:** The can slides across the counter.
- **T2:** The can rolls across the counter.
- **Notes:** 15w / 14w; 6w / 6w. R02a. The can travels on its base or turns over on its side.

### RP21d (`rolling_vs_sliding` | `rolling_can_orientation` | `motion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A can slides across the counter on its flat bottom.
- **C2:** A can rolls across the counter on its curved side.
- **T1:** The can stays upright.
- **T2:** The can lies sideways.
- **Notes:** 10w / 10w; 4w / 4w. R02b. Predict orientation from the part supporting the can.

### RP21e (`rolling_vs_sliding` | `rolling_can_contact` | `contact_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.
- **C2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.
- **T1:** The can rolls across the floor.
- **T2:** The can slides across the floor.
- **Notes:** 18w / 19w; 6w / 6w. R03a. The can lies on its side in both contexts.

### RP21f (`rolling_vs_sliding` | `rolling_can_contact` | `motion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A can rolls across the floor on its side.
- **C2:** A can slides across the floor on its side without turning.
- **T1:** Different parts of the can touch the floor.
- **T2:** The same part touches the floor the whole way.
- **Notes:** 9w / 11w; 8w / 9w. R03b. Predict whether the contact patch changes.

### RP21g (`rolling_vs_sliding` | `rolling_visible_mark` | `top_start_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A wheel has a red spot at the top. It rolls forward half a turn.
- **C2:** A wheel has a red spot at the top. It slides forward without turning.
- **T1:** The spot ends up at the bottom.
- **T2:** The spot ends up at the top.
- **Notes:** 15w / 14w; 7w / 7w. R04a. A half turn brings the spot to the opposite side.

### RP21h (`rolling_vs_sliding` | `rolling_visible_mark` | `bottom_start_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A wheel has a red spot at the bottom. It rolls forward half a turn.
- **C2:** A wheel has a red spot at the bottom. It slides forward without turning.
- **T1:** The spot ends up at the top.
- **T2:** The spot ends up at the bottom.
- **Notes:** 15w / 14w; 7w / 7w. R04b. Reverse the starting position of the spot.

### RP21i (`rolling_vs_sliding` | `rolling_visible_mark` | `top_start_swap__concept_swap` | `forward` | `control=turn_amount` | `turn_amount=full_turn` | `matched=RP21g` | `supplement=rolling` | `setting=craft_toys_recreation`)
- **C1:** A wheel has a red spot at the top. It rolls forward half a turn.
- **C2:** A wheel has a red spot at the top. It rolls forward one full turn.
- **T1:** The spot ends up at the bottom.
- **T2:** The spot ends up at the top.
- **Notes:** 15w / 15w; 7w / 7w. R04c. A full turn returns the spot to its starting position.

### RP21j (`rolling_vs_sliding` | `rolling_visible_mark` | `star_path_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** A ball with a star on top moves across the floor. The star passes under the ball.
- **C2:** A ball with a star on top moves across the floor. The star stays on top the whole way.
- **T1:** The ball rolls across the floor.
- **T2:** The ball slides across the floor.
- **Notes:** 17w / 19w; 6w / 6w. R04d. Use the path of the star during the entire motion.

### RP21k (`rolling_vs_sliding` | `rolling_direct_motion` | `wheel_rotation_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP21b` | `supplement=rolling` | `setting=craft_toys_recreation`)
- **C1:** A toy car moves along the floor. Its wheels turn as it goes.
- **C2:** A toy car moves along the floor. Its wheels never turn as it goes.
- **T1:** The wheels roll along the floor.
- **T2:** The wheels skid along the floor.
- **Notes:** 13w / 14w; 6w / 6w. R06b. Replace slide with skid for the wheels.

### RP21l (`rolling_vs_sliding` | `rolling_can_contact` | `contact_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP21e` | `supplement=rolling` | `setting=household_everyday`)
- **C1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.
- **C2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.
- **T1:** The can turns over as it moves.
- **T2:** The can slides along without turning.
- **Notes:** 18w / 19w; 7w / 6w. R03c. Describe turning directly in the answers.

### RP21m (`rolling_vs_sliding` | `rolling_visible_mark` | `top_start_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP21g` | `supplement=rolling` | `setting=craft_toys_recreation`)
- **C1:** A wheel has a red spot at the top. It makes half a turn while moving forward.
- **C2:** A wheel has a red spot at the top. It skids straight ahead without turning.
- **T1:** The spot ends up at the bottom.
- **T2:** The spot ends up at the top.
- **Notes:** 17w / 15w; 7w / 7w. R04e. Paraphrase the half turn and skid.

---

## Skill 3: `spinning_rotational_inertia_and_stability` (`RP09a–RP12k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how spinning objects start, resist stopping, stay upright, and change spin rate—heavier or rim-weighted wheels are harder to get turning and harder to halt once spinning than light or center-weighted wheels, rapid spinning keeps pointed tops, coins, and discs balanced upright whereas standing still lets them topple onto their side, and pulling rotating arms or weights inward speeds up spin while spreading them outward slows it down.*

### Sub-scenario 3.1: `spin_inertia_starting_and_stopping` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A heavy or rim-weighted wheel, turntable, or merry-go-round resists changes in spin—taking more effort to start turning and more effort to stop once spinning—compared to a light or center-weighted one.*

### RP09a (`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Leo gives a light plastic pottery wheel a quick push at its rim.
- **C2:** Leo gives a heavy stone pottery wheel a quick push at its rim.
- **T1:** The wheel zips into a brisk whirl.
- **T2:** The wheel starts turning very sluggishly.
- **Notes:** 13w / 13w; 7w / 6w. Craft baseline contrasting rotational starting inertia of light plastic vs. heavy stone pottery wheels.

### RP09b (`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | `load_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Maya shoves an empty park carousel with a steady hand.
- **C2:** Maya shoves a crowded park carousel with a steady hand.
- **T1:** The platform speeds up right away.
- **T2:** The platform gets moving very slowly.
- **Notes:** 10w / 10w; 6w / 6w. Everyday playground baseline isolating loaded vs. empty carousel rotational inertia.

### RP09c (`spin_inertia_starting_and_stopping` | `flywheel_hub_vs_rim_weighted` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Sam flicks a metal flywheel with lead weights fixed near its center.
- **C2:** Sam flicks a metal flywheel with lead weights fixed around its outer rim.
- **T1:** The flywheel accelerates into spin easily.
- **T2:** The flywheel resists the twist heavily.
- **Notes:** 12w / 13w; 6w / 6w. Equal-mass rim-vs.-center rotational inertia contrast on a workshop flywheel.

### RP09d (`spin_inertia_starting_and_stopping` | `lazy_susan_empty_vs_loaded_stop` | `load_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** An empty spinning lazy Susan is brushed lightly by Ana's palm.
- **C2:** A heavily loaded spinning lazy Susan is brushed lightly by Ana's palm.
- **T1:** The tray halts almost immediately.
- **T2:** The tray keeps turning past her hand.
- **Notes:** 11w / 12w; 5w / 7w. Passive household baseline contrasting stopping effort on an empty vs. loaded spinning tray.

### RP09e (`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two flywheels spin equally fast. The red flywheel is heavy iron while the blue flywheel is light plastic.
- **C2:** Two flywheels spin equally fast. The blue flywheel is heavy iron while the red flywheel is light plastic.
- **T1:** The red flywheel takes more effort to halt.
- **T2:** The blue flywheel takes more effort to halt.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) contrasting stopping effort on heavy iron vs. light plastic flywheels.

### RP09f (`spin_inertia_starting_and_stopping` | `disks_center_vs_rim_start_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two disks weigh alike. One white disk holds clay centrally while one black disk holds clay along its rim.
- **C2:** Two disks weigh alike. One black disk holds clay centrally while one white disk holds clay along its rim.
- **T1:** The white disk starts spinning more easily.
- **T2:** The black disk starts spinning more easily.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) contrasting equal-mass center vs. rim clay placement.

### RP09g (`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP09e` | `setting=workshop_tools`)
- **C1:** Two flywheels spin equally fast. The blue flywheel is light plastic while the red flywheel is heavy iron.
- **C2:** Two flywheels spin equally fast. The red flywheel is light plastic while the blue flywheel is heavy iron.
- **T1:** The red flywheel takes more effort to halt.
- **T2:** The blue flywheel takes more effort to halt.
- **Notes:** 18w / 18w; 8w / 8w. Strict mention-order twin of `RP09e`, preserving every word while naming the heavy flywheel second.

### RP09h (`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RP09a` | `setting=craft_toys_recreation`)
- **C1:** A light plastic pottery wheel is given a quick rim push by Leo.
- **C2:** A heavy stone pottery wheel is given a quick rim push by Leo.
- **T1:** The wheel zips into a brisk whirl.
- **T2:** The wheel starts turning very sluggishly.
- **Notes:** 13w / 13w; 7w / 6w. Matched passive-voice twin of `RP09a`, holding targets fixed.

### RP09i (`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | `load_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP09b` | `setting=playground_sports`)
- **C1:** Maya pushes an unloaded park carousel with a steady hand.
- **C2:** Maya pushes a packed park carousel with a steady hand.
- **T1:** The platform speeds up right away.
- **T2:** The platform gets moving very slowly.
- **Notes:** 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `RP09b`, holding targets fixed.

---

### Sub-scenario 3.2: `spinning_upright_stability_vs_toppling` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Rapid spinning keeps a pointed top, coin, disc, or hoop balanced upright on its tip or narrow edge, whereas standing still or barely turning lets it tilt and fall flat onto its side.*

### RP10a (`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Maya lets go of a pointed wooden top while it spins fast on a table.
- **C2:** Maya lets go of a pointed wooden top while it stands still on a table.
- **T1:** The top balances upright on its tip.
- **T2:** The top tumbles flat onto its side.
- **Notes:** 15w / 15w; 7w / 7w. Toy baseline isolating upright stability of a fast-spinning vs. stationary pointed top.

### RP10b (`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.
- **C2:** Eli releases a brass coin standing still on its narrow edge across a desk.
- **T1:** The coin remains upright as it turns.
- **T2:** The coin tips flat onto the desk.
- **Notes:** 14w / 14w; 7w / 7w. Everyday coin baseline contrasting rapid edge spin vs. motionless edge release.

### RP10c (`spinning_upright_stability_vs_toppling` | `bike_tire_fast_vs_stopped` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Sam lets go of a bicycle tire rolling briskly along a flat lane.
- **C2:** Sam lets go of a bicycle tire standing motionless along a flat lane.
- **T1:** The tire holds upright as it moves.
- **T2:** The tire flops flat onto the asphalt.
- **Notes:** 13w / 13w; 7w / 7w. Playground bicycle-tire baseline contrasting rolling upright balance vs. motionless flop.

### RP10d (`spinning_upright_stability_vs_toppling` | `hoop_spinning_vs_still_yard` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** Released on a patio, a wooden hoop spins rapidly on its narrow rim.
- **C2:** Released on a patio, a wooden hoop rests still on its narrow rim.
- **T1:** The hoop holds upright without tipping.
- **T2:** The hoop collapses flat right away.
- **Notes:** 13w / 13w; 6w / 6w. Fronted-clause outdoor baseline isolating spinning vs. still upright stability on a hoop.

### RP10e (`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.
- **C2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.
- **T1:** The green disc stays balanced upright.
- **T2:** The yellow disc stays balanced upright.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) contrasting spinning vs. still upright balance on narrow discs.

### RP10f (`spinning_upright_stability_vs_toppling` | `tokens_fast_vs_stopped_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Two metal tokens stand on a counter. The brown token spins fast while the gray token stays motionless.
- **C2:** Two metal tokens stand on a counter. The gray token spins fast while the brown token stays motionless.
- **T1:** The gray token topples onto its face.
- **T2:** The brown token topples onto its face.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) querying the stationary toppling token.

### RP10g (`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP10a` | `setting=craft_toys_recreation`)
- **C1:** Maya lets go of a pointed wooden top while it spins fast on a table.
- **C2:** Maya lets go of a pointed wooden top while it stands still on a table.
- **T1:** The top stays poised tall on its point.
- **T2:** The top falls over flat on the tabletop.
- **Notes:** 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP10a`, holding contexts fixed.

### RP10h (`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP10b` | `setting=household_everyday`)
- **C1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.
- **C2:** Eli releases a brass coin standing still on its narrow edge across a desk.
- **T1:** The coin does not tip flat onto the desk.
- **T2:** The coin does not remain upright on edge.
- **Notes:** 14w / 14w; 9w / 8w. Matched negated-target twin of `RP10b`, holding negation-free contexts fixed.

### RP10i (`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=RP10e` | `setting=craft_toys_recreation`)
- **C1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.
- **C2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.
- **T1:** The yellow disc falls flat onto its side.
- **T2:** The green disc falls flat onto its side.
- **Notes:** 17w / 17w; 8w / 8w. Matched converse-polarity twin of `RP10e`, holding contexts fixed and querying the falling disc.

---

### Sub-scenario 3.3: `mass_radius_and_spin_speed_change` (9 pairs: 6 core + 3 ctrl)
*Plain goal: While spinning freely, pulling outstretched arms, legs, or whirling weights inward toward the center speeds up the spin sharply, whereas extending them wide outward slows the spin down.*

### RP11a (`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** An ice skater spins smoothly and pulls both arms tightly against her chest.
- **C2:** An ice skater spins smoothly and spreads both arms wide out sideways.
- **T1:** The skater speeds up her spin.
- **T2:** The skater slows down her spin.
- **Notes:** 13w / 12w; 6w / 6w. Everyday skating baseline contrasting tucking arms inward vs. spreading arms wide during a spin.

### RP11b (`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.
- **C2:** Nora spins freely on a swivel chair and stretches her legs far outward.
- **T1:** Her chair whirls around rapidly.
- **T2:** Her chair turns around sluggishly.
- **Notes:** 13w / 13w; 5w / 5w. Household swivel-chair baseline isolating leg tuck vs. leg extension spin change.

### RP11c (`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Turning in midair above a pool, a diver curls his knees tightly inward.
- **C2:** Turning in midair above a pool, a diver opens his body straight outward.
- **T1:** The diver accelerates his somersault.
- **T2:** The diver brakes his somersault.
- **Notes:** 13w / 13w; 5w / 5w. Diving baseline contrasting tight midair tuck vs. open body extension.

### RP11d (`mass_radius_and_spin_speed_change` | `stool_weights_in_vs_out` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Spinning on a shop stool, Leo draws two hand weights close to his chest.
- **C2:** Spinning on a shop stool, Leo extends two hand weights out at arm's length.
- **T1:** Leo's rotation picks up briskly.
- **T2:** Leo's rotation drops off noticeably.
- **Notes:** 14w / 14w; 5w / 5w. Workshop stool baseline testing pulling hand weights inward vs. holding them far outward.

### RP11e (`mass_radius_and_spin_speed_change` | `washers_inward_vs_outward_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two washers whirl on cords. Sam pulls the white washer inward while letting the black washer swing outward.
- **C2:** Two washers whirl on cords. Sam pulls the black washer inward while letting the white washer swing outward.
- **T1:** The white washer circles faster than the black washer.
- **T2:** The black washer circles faster than the white washer.
- **Notes:** 18w / 18w; 9w / 9w. Exact word-bag swap (`white` ↔ `black`) testing radius reduction speeding up circular whirling.

### RP11f (`mass_radius_and_spin_speed_change` | `stones_string_short_vs_long_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two stones orbit on strings. Ana reels the purple stone closer while feeding the teal stone farther out.
- **C2:** Two stones orbit on strings. Ana reels the teal stone closer while feeding the purple stone farther out.
- **T1:** The teal stone slows its circling pace.
- **T2:** The purple stone slows its circling pace.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the outward-drifting slowing stone.

### RP11g (`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP11a` | `setting=playground_sports`)
- **C1:** An ice skater whirls smoothly and draws both arms closely against her chest.
- **C2:** An ice skater whirls smoothly and opens both arms wide out sideways.
- **T1:** The skater speeds up her spin.
- **T2:** The skater slows down her spin.
- **Notes:** 13w / 12w; 6w / 6w. Matched synonym-predicate twin of `RP11a`, holding targets fixed.

### RP11h (`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP11b` | `setting=household_everyday`)
- **C1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.
- **C2:** Nora spins freely on a swivel chair and stretches her legs far outward.
- **T1:** Her chair does not turn around sluggishly.
- **T2:** Her chair does not whirl around rapidly.
- **Notes:** 13w / 13w; 7w / 7w. Matched negated-target twin of `RP11b`, holding negation-free contexts fixed.

### RP11i (`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RP11c` | `setting=playground_sports`)
- **C1:** Turning in midair above a pool, a diver curled his knees tightly inward.
- **C2:** Turning in midair above a pool, a diver opened his body straight outward.
- **T1:** The diver accelerated his somersault.
- **T2:** The diver braked his somersault.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `RP11c`.

---

### Sub-scenario 3.4: `reverse_spin_and_inertia_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Given an observed spin outcome—a spinning rider suddenly speeding up vs. slowing down, a released top staying upright vs. falling flat, or a wheel taking heavy vs. light effort to start or halt—infer arm/weight movement, spinning vs. still state, or wheel heaviness/mass distribution.*

### RP12a (`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.
- **C2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.
- **T1:** Eli pulls his arms and legs inward.
- **T2:** Eli stretches his arms and legs outward.
- **Notes:** 12w / 12w; 7w / 7w. Household reverse diagnostic inferring inward tuck vs. outward stretch from sudden spin change.

### RP12b (`reverse_spin_and_inertia_inference` | `skater_spin_posture_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Spinning smoothly on ice, a figure skater abruptly accelerates into a blur.
- **C2:** Spinning smoothly on ice, a figure skater abruptly eases into a gentle turn.
- **T1:** The skater tucks her arms close in.
- **T2:** The skater opens her arms wide out.
- **Notes:** 12w / 13w; 7w / 7w. Skating reverse diagnostic inferring tucked vs. wide arms from abrupt spin rate change.

### RP12c (`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya lets go of a coin on its narrow edge. The coin stays upright.
- **C2:** Maya lets go of a coin on its narrow edge. The coin flops flat.
- **T1:** The coin is whirling briskly.
- **T2:** The coin is standing still.
- **Notes:** 14w / 14w; 5w / 5w. Everyday coin reverse diagnostic inferring brisk spin vs. stillness from upright balance.

### RP12d (`reverse_spin_and_inertia_inference` | `pottery_turntable_weight_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Leo gives a potter's disk a light flick. It jumps straight into a rapid spin.
- **C2:** Leo gives a potter's disk a light flick. It barely starts turning at all.
- **T1:** The disk is very light.
- **T2:** The disk is very heavy.
- **Notes:** 15w / 14w; 5w / 5w. Craft reverse diagnostic inferring disk weight from starting ease under a light flick.

### RP12e (`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Nora releases two pointed tops on a table. The brown top is upright while the gray top falls flat.
- **C2:** Nora releases two pointed tops on a table. The gray top is upright while the brown top falls flat.
- **T1:** The brown top is spinning fast.
- **T2:** The gray top is spinning fast.
- **Notes:** 19w / 19w; 6w / 6w. Reverse diagnostic exact word-bag swap (`brown` ↔ `gray`) inferring fast spin from upright posture.

### RP12f (`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=yard_outdoors`)
- **C1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.
- **C2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.
- **T1:** The pink drum is heavier than the tan drum.
- **T2:** The tan drum is heavier than the pink drum.
- **Notes:** 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`tan` ↔ `pink`) inferring heavier drum from stopping resistance.

### RP12g (`reverse_spin_and_inertia_inference` | `carousels_start_load_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=playground_sports`)
- **C1:** Two carousels get equal shoves. The maroon carousel starts briskly while the navy carousel barely moves.
- **C2:** Two carousels get equal shoves. The navy carousel starts briskly while the maroon carousel barely moves.
- **T1:** The navy carousel carries a heavy load.
- **T2:** The maroon carousel carries a heavy load.
- **Notes:** 16w / 16w; 7w / 7w. Reverse diagnostic exact word-bag swap (`maroon` ↔ `navy`) inferring heavier load from sluggish start.

### RP12h (`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP12e` | `setting=craft_toys_recreation`)
- **C1:** Nora releases two pointed tops on a table. The gray top falls flat while the brown top is upright.
- **C2:** Nora releases two pointed tops on a table. The brown top falls flat while the gray top is upright.
- **T1:** The brown top is spinning fast.
- **T2:** The gray top is spinning fast.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `RP12e`, preserving every word while naming the upright spinning top second.

### RP12i (`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP12a` | `setting=household_everyday`)
- **C1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.
- **C2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.
- **T1:** Eli tucks his limbs close to his body.
- **T2:** Eli spreads his limbs wide away from himself.
- **Notes:** 12w / 12w; 8w / 8w. Matched target-synonym twin of `RP12a`, holding contexts fixed.

### RP12j (`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=RP12f` | `setting=yard_outdoors`)
- **C1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.
- **C2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.
- **T1:** The tan drum is lighter than the pink drum.
- **T2:** The pink drum is lighter than the tan drum.
- **Notes:** 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP12f`, holding contexts fixed and querying the lighter drum.

### RP12k (`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RP12c` | `setting=household_everyday`)
- **C1:** Maya let go of a coin on its narrow edge. The coin stayed upright.
- **C2:** Maya let go of a coin on its narrow edge. The coin flopped flat.
- **T1:** The coin was whirling briskly.
- **T2:** The coin was standing still.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense twin of `RP12c`.

---

## Skill 4: `coupled_rotation_gears_belts_and_pulleys` (`RP13a–RP16k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how connected rotating parts transmit turning direction and speed—meshed gears or touching rollers turn in opposite directions, wheels linked by a straight open belt or chain turn in the same direction whereas a crossed belt reverses direction, a fixed overhead pulley turns a downward rope pull into an upward lift, and a larger wheel driving a smaller linked wheel makes the smaller wheel spin faster.*

### Sub-scenario 4.1: `meshed_gears_and_rollers_direction` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Two meshed gears or pressed rollers touching rim-to-rim turn in opposite directions, while a third meshed gear in a row reverses the turn back to match the first.*

### RP13a (`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | `count_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Two clockwork dials mesh in a row as Owen rotates the front dial.
- **C2:** Three clockwork dials mesh in a row as Owen rotates the front dial.
- **T1:** The final dial moves the opposite way.
- **T2:** The final dial moves the same way.
- **Notes:** 13w / 13w; 7w / 7w. Craft baseline testing odd vs. even meshed-dial direction alternation with fixed verbs.

### RP13b (`meshed_gears_and_rollers_direction` | `rollers_touching_vs_shared_axle` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Two pasta cylinders press rim to rim as Zoe cranks the near cylinder.
- **C2:** Two pasta cylinders sit joined on one rod as Zoe cranks the near cylinder.
- **T1:** The partner cylinder revolves in reverse.
- **T2:** The partner cylinder revolves in unison.
- **Notes:** 13w / 14w; 6w / 6w. Household roller baseline contrasting rim-to-rim reversal vs. shared-axle same-way motion.

### RP13c (`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | `count_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** Four mill pinions interlock in a line while Ben twists the lead pinion.
- **C2:** Three mill pinions interlock in a line while Ben twists the lead pinion.
- **T1:** The tail pinion circles opposite the lead pinion.
- **T2:** The tail pinion circles matching the lead pinion.
- **Notes:** 13w / 13w; 8w / 8w. Workshop baseline extending meshed-gear alternation to four vs. three pinions in a line.

### RP13d (`meshed_gears_and_rollers_direction` | `beaters_gears_passive` | `count_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A pair of mixer beaters is driven together from one side.
- **C2:** A trio of mixer beaters is driven together from one side.
- **T1:** The far beater swings backward from the starter.
- **T2:** The far beater swings forward with the starter.
- **Notes:** 11w / 11w; 8w / 8w. Passive household mixer baseline testing two vs. three meshed beaters.

### RP13e (`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Three meshed cogs form a row. The purple cog sits middle while the teal cog sits last.
- **C2:** Three meshed cogs form a row. The teal cog sits middle while the purple cog sits last.
- **T1:** The purple cog opposes the opening cog.
- **T2:** The teal cog opposes the opening cog.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing alternating turn direction along a meshed gear chain.

### RP13f (`meshed_gears_and_rollers_direction` | `rollers_second_vs_third_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Three rubber rollers meet edge to edge. The crimson roller comes second and the violet roller comes third.
- **C2:** Three rubber rollers meet edge to edge. The violet roller comes second and the crimson roller comes third.
- **T1:** The violet roller follows the opening roller's path.
- **T2:** The crimson roller follows the opening roller's path.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) querying the third roller matching the first roller's direction.

### RP13g (`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP13e` | `setting=workshop_tools`)
- **C1:** Three meshed cogs form a row. The teal cog sits last while the purple cog sits middle.
- **C2:** Three meshed cogs form a row. The purple cog sits last while the teal cog sits middle.
- **T1:** The purple cog opposes the opening cog.
- **T2:** The teal cog opposes the opening cog.
- **Notes:** 17w / 17w; 7w / 7w. Strict mention-order twin of `RP13e`, preserving every word while naming the opposing cog second.

### RP13h (`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | `count_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RP13a` | `setting=craft_toys_recreation`)
- **C1:** Two clockwork dials mesh in a row while the front dial is rotated by Owen.
- **C2:** Three clockwork dials mesh in a row while the front dial is rotated by Owen.
- **T1:** The final dial moves the opposite way.
- **T2:** The final dial moves the same way.
- **Notes:** 15w / 15w; 7w / 7w. Matched passive-voice twin of `RP13a`, holding targets fixed.

### RP13i (`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | `count_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RP13c` | `setting=workshop_tools`)
- **C1:** Four mill pinions interlocked in a line while Ben twisted the lead pinion.
- **C2:** Three mill pinions interlocked in a line while Ben twisted the lead pinion.
- **T1:** The tail pinion circled opposite the lead pinion.
- **T2:** The tail pinion circled matching the lead pinion.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense twin of `RP13c`.

---

### Sub-scenario 4.2: `belt_chain_and_pulley_direction` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Two wheels linked by a straight open belt or chain turn in the same direction whereas a crossed belt makes them turn in opposite directions, and pulling down on the loose rope of a fixed overhead pulley lifts the hanging load upward.*

### RP14a (`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** A straight strap connects two garage sheaves. Hana drives the left sheave.
- **C2:** A crossed strap connects two garage sheaves. Hana drives the left sheave.
- **T1:** The right sheave rotates the same way.
- **T2:** The right sheave rotates the opposite way.
- **Notes:** 12w / 12w; 7w / 7w. Workshop baseline contrasting open-strap same-way coupling vs. crossed-strap reversal.

### RP14b (`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.
- **C2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.
- **T1:** The hanging pail climbs higher.
- **T2:** The hanging pail drops lower.
- **Notes:** 18w / 18w; 5w / 5w. Yard baseline isolating fixed overhead hoist direction reversal between rope end and hanging pail.

### RP14c (`belt_chain_and_pulley_direction` | `bike_chain_vs_crossed_band` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** An open chain joins two bicycle sprockets as Nora pedals the front ring.
- **C2:** A twisted band joins two bicycle sprockets as Nora pedals the front ring.
- **T1:** The rear sprocket spins in matching direction.
- **T2:** The rear sprocket spins in reverse direction.
- **Notes:** 13w / 13w; 7w / 7w. Playground baseline contrasting open chain same-direction drive vs. twisted band reversal.

### RP14d (`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.
- **C2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.
- **T1:** The cloth flag rises toward the peak.
- **T2:** The cloth flag descends toward the lawn.
- **Notes:** 14w / 14w; 7w / 7w. Everyday flagpole pulley scene isolating opposite vertical motion on the two cable sides.

### RP14e (`belt_chain_and_pulley_direction` | `belts_open_vs_crossed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two loom pairs revolve. The dotted belt stays flat whereas the plain belt crosses over.
- **C2:** Two loom pairs revolve. The plain belt stays flat whereas the dotted belt crosses over.
- **T1:** The dotted belt drives both shafts alike.
- **T2:** The plain belt drives both shafts alike.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) contrasting flat-loop vs. crossed-belt direction coupling.

### RP14f (`belt_chain_and_pulley_direction` | `ropes_pulley_lift_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=yard_outdoors`)
- **C1:** Two baskets dangle over porch pulleys. Kai hauls the white rope down while lifting the black rope up.
- **C2:** Two baskets dangle over porch pulleys. Kai hauls the black rope down while lifting the white rope up.
- **T1:** The white rope elevates its basket.
- **T2:** The black rope elevates its basket.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`white` ↔ `black`) testing overhead pulley upward lift from downward pull.

### RP14g (`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP14a` | `setting=workshop_tools`)
- **C1:** An open strap links two garage sheaves. Hana turns the left sheave.
- **C2:** A twisted strap links two garage sheaves. Hana turns the left sheave.
- **T1:** The right sheave rotates the same way.
- **T2:** The right sheave rotates the opposite way.
- **Notes:** 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP14a`, holding targets fixed.

### RP14h (`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP14b` | `setting=yard_outdoors`)
- **C1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.
- **C2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.
- **T1:** The hanging pail rises upward.
- **T2:** The hanging pail sinks downward.
- **Notes:** 18w / 18w; 5w / 5w. Matched target-synonym twin of `RP14b`, holding contexts fixed.

### RP14i (`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP14d` | `setting=yard_outdoors`)
- **C1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.
- **C2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.
- **T1:** The cloth flag does not descend toward the lawn.
- **T2:** The cloth flag does not rise toward the peak.
- **Notes:** 14w / 14w; 9w / 9w. Matched negated-target twin of `RP14d`, holding negation-free contexts fixed.

---

### Sub-scenario 4.3: `gear_and_pulley_size_speed_ratio` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When two gears mesh or two wheels are linked by a belt or chain, the smaller wheel spins faster and completes more turns than the larger wheel.*

### RP15a (`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=playground_sports`)
- **C1:** Nora pedals a bicycle whose chain drives a tiny rear sprocket.
- **C2:** Nora pedals a bicycle whose chain drives a huge rear sprocket.
- **T1:** The rear sprocket whips around rapidly.
- **T2:** The rear sprocket creeps around slowly.
- **Notes:** 11w / 11w; 6w / 6w. Everyday bicycle baseline contrasting tiny vs. huge driven sprocket spin speed.

### RP15b (`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.
- **C2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.
- **T1:** The whisk pinion blurs through quick rotations.
- **T2:** The whisk pinion plods through lazy rotations.
- **Notes:** 12w / 12w; 7w / 7w. Kitchen eggbeater baseline isolating little vs. giant driven whisk pinion speed.

### RP15c (`gear_and_pulley_size_speed_ratio` | `belted_drum_small_vs_large` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** A sewing band links a steady spindle to a narrow metal drum.
- **C2:** A sewing band links a steady spindle to a wide metal drum.
- **T1:** The drum completes brisk rapid cycles.
- **T2:** The drum completes slow gradual cycles.
- **Notes:** 12w / 12w; 6w / 6w. Workshop belted-drum baseline contrasting narrow vs. wide driven drum spin speed.

### RP15d (`gear_and_pulley_size_speed_ratio` | `toy_crank_big_vs_small_driver` | `size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Sam steadily turns a giant windup gear meshed with a petite toy cog.
- **C2:** Sam steadily turns a tiny windup gear meshed with a giant toy cog.
- **T1:** The toy cog zips around briskly.
- **T2:** The toy cog drifts around sluggishly.
- **Notes:** 13w / 13w; 6w / 6w. Craft baseline contrasting big-driving-small speedup vs. small-driving-big slowdown.

### RP15e (`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=craft_toys_recreation`)
- **C1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.
- **C2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.
- **T1:** The maroon gear outpaces its partner.
- **T2:** The navy gear outpaces its partner.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`maroon` ↔ `navy`) testing compact meshed gear outpacing broad partner.

### RP15f (`gear_and_pulley_size_speed_ratio` | `pulleys_large_vs_small_speed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** A strap ties two shed reels. The red reel is miniature while the blue reel is oversized.
- **C2:** A strap ties two shed reels. The blue reel is miniature while the red reel is oversized.
- **T1:** The blue reel lags behind the red reel.
- **T2:** The red reel lags behind the blue reel.
- **Notes:** 17w / 17w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower oversized belted reel.

### RP15g (`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | `size_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=RP15a` | `setting=playground_sports`)
- **C1:** Nora cranks a bicycle whose chain turns a little rear sprocket.
- **C2:** Nora cranks a bicycle whose chain turns a giant rear sprocket.
- **T1:** The rear sprocket whips around rapidly.
- **T2:** The rear sprocket creeps around slowly.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP15a`, holding targets fixed.

### RP15h (`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | `size_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RP15b` | `setting=household_everyday`)
- **C1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.
- **C2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.
- **T1:** The whisk pinion does not plod through lazy rotations.
- **T2:** The whisk pinion does not blur through quick rotations.
- **Notes:** 12w / 12w; 9w / 9w. Matched negated-target twin of `RP15b`, holding negation-free contexts fixed.

### RP15i (`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=RP15e` | `setting=craft_toys_recreation`)
- **C1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.
- **C2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.
- **T1:** The navy gear lags behind its partner.
- **T2:** The maroon gear lags behind its partner.
- **Notes:** 17w / 17w; 7w / 7w. Matched converse-polarity twin of `RP15e`, holding contexts fixed and querying the slower broad gear.

---

### Sub-scenario 4.4: `reverse_coupled_rotation_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Given an observed coupled turning outcome—two belted pulleys turning the same way vs. opposite ways, one linked gear whirling faster than its partner, or a pulley-hung pail climbing vs. dropping—infer belt layout, gear size, or rope/driver motion.*

### RP16a (`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_tools`)
- **C1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.
- **C2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.
- **T1:** The loop runs open without twisting.
- **T2:** The loop crosses over at center.
- **Notes:** 13w / 13w; 6w / 6w. Reverse diagnostic inferring open vs. crossed loop routing from drill pulley turn directions.

### RP16b (`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=yard_outdoors`)
- **C1:** A banner hangs over a tall yard hoist. The banner climbs steadily higher.
- **C2:** A banner hangs over a tall yard hoist. The banner drops steadily lower.
- **T1:** Someone pulls the free cord downward.
- **T2:** Someone lets the free cord rise upward.
- **Notes:** 13w / 13w; 6w / 7w. Yard reverse diagnostic inferring downward cord pull vs. upward release from banner motion.

### RP16c (`reverse_coupled_rotation_inference` | `gears_row_count_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=craft_toys_recreation`)
- **C1:** Meshed puzzle gears form a short row. The end gear turns opposite the lead gear.
- **C2:** Meshed puzzle gears form a short row. The end gear mirrors the lead gear's motion.
- **T1:** An even count of gears meshes together.
- **T2:** An odd count of gears meshes together.
- **Notes:** 15w / 15w; 7w / 7w. Reverse diagnostic inferring even vs. odd meshed-gear count from end-gear direction.

### RP16d (`reverse_coupled_rotation_inference` | `rollers_coupling_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya cranks one of two craft rollers. The partner roller swirls backward from it.
- **C2:** Maya cranks one of two craft rollers. The partner roller swirls along with it.
- **T1:** Their edges press directly against each other.
- **T2:** Both rollers share one straight band.
- **Notes:** 14w / 14w; 7w / 6w. Reverse diagnostic inferring direct edge contact vs. straight band coupling from spin directions.

### RP16e (`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=playground_sports`)
- **C1:** A chain binds two whirling rings. One striped ring zooms rapidly while one spotted ring crawls slowly.
- **C2:** A chain binds two whirling rings. One spotted ring zooms rapidly while one striped ring crawls slowly.
- **T1:** The striped ring is narrower than the spotted ring.
- **T2:** The spotted ring is narrower than the striped ring.
- **Notes:** 17w / 17w; 9w / 9w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring narrower ring from faster spin.

### RP16f (`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_tools`)
- **C1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.
- **C2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.
- **T1:** The green cog is broader than the yellow cog.
- **T2:** The yellow cog is broader than the green cog.
- **Notes:** 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring broader cog from fewer revolutions.

### RP16g (`reverse_coupled_rotation_inference` | `belts_same_vs_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=yard_outdoors`)
- **C1:** Two strapped drum pairs move. One dotted strap drives drums alike while one plain strap drives drums oppositely.
- **C2:** Two strapped drum pairs move. One plain strap drives drums alike while one dotted strap drives drums oppositely.
- **T1:** The plain strap twists across its middle.
- **T2:** The dotted strap twists across its middle.
- **Notes:** 18w / 18w; 7w / 7w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring crossed strap from opposite drum spins.

### RP16h (`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=RP16e` | `setting=playground_sports`)
- **C1:** A chain binds two whirling rings. One spotted ring crawls slowly while one striped ring zooms rapidly.
- **C2:** A chain binds two whirling rings. One striped ring crawls slowly while one spotted ring zooms rapidly.
- **T1:** The striped ring is narrower than the spotted ring.
- **T2:** The spotted ring is narrower than the striped ring.
- **Notes:** 17w / 17w; 9w / 9w. Strict mention-order twin of `RP16e`, preserving every word while naming the faster narrow ring second.

### RP16i (`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RP16a` | `setting=workshop_tools`)
- **C1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.
- **C2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.
- **T1:** The loop stays straight and uncrossed.
- **T2:** The loop twists into a crossing shape.
- **Notes:** 13w / 13w; 6w / 7w. Matched target-synonym twin of `RP16a`, holding contexts fixed.

### RP16j (`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=RP16f` | `setting=workshop_tools`)
- **C1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.
- **C2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.
- **T1:** The yellow cog is narrower than the green cog.
- **T2:** The green cog is narrower than the yellow cog.
- **Notes:** 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP16f`, holding contexts fixed and querying the narrower cog.

### RP16k (`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RP16b` | `setting=yard_outdoors`)
- **C1:** A banner hung over a tall yard hoist. The banner climbed steadily higher.
- **C2:** A banner hung over a tall yard hoist. The banner dropped steadily lower.
- **T1:** Someone pulled the free cord downward.
- **T2:** Someone let the free cord rise upward.
- **Notes:** 13w / 13w; 6w / 7w. Matched past-tense twin of `RP16b`.

---

## Skill 5: `rotation_rolling_and_pivots_dissociation` (`RP17a–RP20k`, 4 sub-scenarios, 43 pairs)

*Plain definition: Tests whether the model isolates the true rotational or geometric driver (distance from a pivot, wheel size, radial position from a center hub, or meshed gear size) when crossed 1-to-1 against salient competing cues like handle thickness or object weight using matched aligned vs. conflicting cue pairs.*

### Sub-scenario 5.1: `leverage_distance_vs_grip_size` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Turning ease around a bolt or hinge depends on distance from the pivot (handle length), not handle thickness or grip bulk—a long slim steel bar or small outer-edge knob turns a load far more easily than a short thick bar or large pad right next to the hinge.*

### RP17a (`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=RP17b` | `setting=workshop_tools` | `grid=RP17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two steel wrenches fit a stuck bolt. One thick brown wrench reaches far while one slim gray wrench stays short.
- **C2:** Two steel wrenches fit a stuck bolt. One thick gray wrench reaches far while one slim brown wrench stays short.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 20w / 20w; 8w / 8w. Aligned-cue baseline paired with `RP17b` on identical targets (thick + far-reaching vs. slim + short).

### RP17b (`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=RP17a` | `setting=workshop_tools` | `grid=RP17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two steel wrenches fit a stuck bolt. One slim brown wrench reaches far while one thick gray wrench stays short.
- **C2:** Two steel wrenches fit a stuck bolt. One slim gray wrench reaches far while one thick brown wrench stays short.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 20w / 20w; 8w / 8w. Conflicting-cue twin of `RP17a` on identical targets; defeats a chunky/thick-tool heuristic.

### RP17c (`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | `position_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=yard_outdoors`)
- **C1:** Maya presses a tiny knob far from a massive unlatched gate's hinges.
- **C2:** Maya presses a huge pad right next to a massive unlatched gate's hinges.
- **T1:** Gentle pressure swings the gate wide.
- **T2:** Intense strain barely budges the gate.
- **Notes:** 12w / 13w; 6w / 6w. Concise conflicting baseline opposing tiny far-edge knob against huge near-hinge pad.

### RP17d (`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | `shape_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=yard_outdoors`)
- **C1:** A nailed crate lid is pried upward using a long slender crowbar.
- **C2:** A nailed crate lid is pried upward using a brief chunky crowbar.
- **T1:** The lid pops loose smoothly.
- **T2:** The lid refuses to move.
- **Notes:** 12w / 12w; 5w / 5w. Passive conflicting baseline opposing long slender crowbar against brief chunky crowbar.

### RP17e (`leverage_distance_vs_grip_size` | `cranks_slim_long_vs_thick_short_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=yard_outdoors`)
- **C1:** On a stiff well windlass, a narrow extended purple crank opposes a bulky stubby teal crank.
- **C2:** On a stiff well windlass, a narrow extended teal crank opposes a bulky stubby purple crank.
- **T1:** Winding the bucket feels smoother using the purple crank.
- **T2:** Winding the bucket feels smoother using the teal crank.
- **Notes:** 16w / 16w; 9w / 9w. Concise conflicting exact word-bag swap (`purple` ↔ `teal`) opposing narrow extended crank against bulky stubby crank.

### RP17f (`leverage_distance_vs_grip_size` | `handles_gate_pad_vs_knob_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=yard_outdoors`)
- **C1:** An unlatched shed door carries two grips. A petite crimson grip perches outward beside a massive violet grip near hinges.
- **C2:** An unlatched shed door carries two grips. A petite violet grip perches outward beside a massive crimson grip near hinges.
- **T1:** Pushing open the shed requires lower effort at the crimson grip.
- **T2:** Pushing open the shed requires lower effort at the violet grip.
- **Notes:** 20w / 20w; 11w / 11w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing petite outward grip against massive near-hinge grip.

### RP17g (`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=RP17a, RP17h` | `setting=workshop_tools` | `grid=RP17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two steel wrenches fit a stuck bolt. One slim gray wrench stays short while one thick brown wrench reaches far.
- **C2:** Two steel wrenches fit a stuck bolt. One slim brown wrench stays short while one thick gray wrench reaches far.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17a` (aligned, longer wrench second); completes 2×2 grid `RP17`.

### RP17h (`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=RP17b, RP17g` | `setting=workshop_tools` | `grid=RP17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two steel wrenches fit a stuck bolt. One thick gray wrench stays short while one slim brown wrench reaches far.
- **C2:** Two steel wrenches fit a stuck bolt. One thick brown wrench stays short while one slim gray wrench reaches far.
- **T1:** The brown wrench turns the bolt more easily.
- **T2:** The gray wrench turns the bolt more easily.
- **Notes:** 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17b` (conflicting, longer wrench second); completes 2×2 grid `RP17`.

### RP17i (`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | `position_size_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=RP17c` | `setting=yard_outdoors`)
- **C1:** A tiny knob far from a massive unlatched gate's hinges is pressed by Maya.
- **C2:** A huge pad right next to a massive unlatched gate's hinges is pressed by Maya.
- **T1:** Gentle pressure swings the gate wide.
- **T2:** Intense strain barely budges the gate.
- **Notes:** 14w / 15w; 6w / 6w. Matched passive-voice twin of `RP17c`, holding targets fixed.

### RP17j (`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | `shape_size_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=RP17d` | `setting=yard_outdoors`)
- **C1:** A nailed crate lid is pried upward using a long slender crowbar.
- **C2:** A nailed crate lid is pried upward using a brief chunky crowbar.
- **T1:** The lid does not refuse to move.
- **T2:** The lid does not pop loose smoothly.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `RP17d`, holding negation-free contexts fixed.

---

### Sub-scenario 5.2: `wheel_size_vs_weight_per_turn` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Distance covered (or cord wound) in one full turn depends on wheel or spool diameter rather than weight—a light large wheel or spool covers far more ground per turn than a heavy small one.*

### RP18a (`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=RP18b` | `setting=yard_outdoors` | `grid=RP18` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Leo rolls two rollers once around. One weighty big crimson roller pairs with one airy tiny violet roller.
- **C2:** Leo rolls two rollers once around. One weighty big violet roller pairs with one airy tiny crimson roller.
- **T1:** More ground passes beneath the crimson roller.
- **T2:** More ground passes beneath the violet roller.
- **Notes:** 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `RP18b` on identical targets (weighty + big vs. airy + tiny).

### RP18b (`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=RP18a` | `setting=yard_outdoors` | `grid=RP18` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Leo rolls two rollers once around. One airy big crimson roller pairs with one weighty tiny violet roller.
- **C2:** Leo rolls two rollers once around. One airy big violet roller pairs with one weighty tiny crimson roller.
- **T1:** More ground passes beneath the crimson roller.
- **T2:** More ground passes beneath the violet roller.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting-cue twin of `RP18a` on identical targets; defeats a heavier-covers-more heuristic.

### RP18c (`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | `size_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=playground_sports`)
- **C1:** Nora rolls a hollow giant hoop one full cycle across a court.
- **C2:** Nora rolls a dense little hoop one full cycle across a court.
- **T1:** A lengthy stretch passes beneath the hoop.
- **T2:** A brief span passes beneath the hoop.
- **Notes:** 12w / 12w; 7w / 7w. Concise conflicting court baseline opposing hollow giant hoop against dense little hoop.

### RP18d (`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | `size_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=craft_toys_recreation`)
- **C1:** Eli cranks a lightweight wide foam spool once all the way around.
- **C2:** Eli cranks a hefty narrow iron spool once all the way around.
- **T1:** Plenty of ribbon coils onto the spool.
- **T2:** Scant ribbon coils onto the spool.
- **Notes:** 12w / 12w; 7w / 6w. Concise conflicting craft baseline opposing lightweight wide spool against hefty narrow iron spool.

### RP18e (`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=craft_toys_recreation`)
- **C1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.
- **C2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.
- **T1:** The tan reel takes in extra twine.
- **T2:** The pink reel takes in extra twine.
- **Notes:** 18w / 18w; 7w / 7w. Concise conflicting exact word-bag swap (`tan` ↔ `pink`) opposing light broad reel against heavy compact reel.

### RP18f (`wheel_size_vs_weight_per_turn` | `tires_turns_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=playground_sports`)
- **C1:** Crossing a track, a light tall white tire races a weighted squat black tire.
- **C2:** Crossing a track, a light tall black tire races a weighted squat white tire.
- **T1:** Fewer rotations carry the white tire across.
- **T2:** Fewer rotations carry the black tire across.
- **Notes:** 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`white` ↔ `black`) testing fewer rotations for light tall tire.

### RP18g (`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | `size_weight_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=RP18c` | `setting=playground_sports`)
- **C1:** Nora guides a hollow huge hoop one full rotation across a court.
- **C2:** Nora guides a dense tiny hoop one full rotation across a court.
- **T1:** A lengthy stretch passes beneath the hoop.
- **T2:** A brief span passes beneath the hoop.
- **Notes:** 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP18c`, holding targets fixed.

### RP18h (`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | `size_weight_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=RP18d` | `setting=craft_toys_recreation`)
- **C1:** Eli cranks a lightweight wide foam spool once all the way around.
- **C2:** Eli cranks a hefty narrow iron spool once all the way around.
- **T1:** A long strip wraps onto the spool.
- **T2:** A tiny bit wraps onto the spool.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym twin of `RP18d`, holding contexts fixed.

### RP18i (`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=RP18e` | `setting=craft_toys_recreation`)
- **C1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.
- **C2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.
- **T1:** The pink reel takes in less twine.
- **T2:** The tan reel takes in less twine.
- **Notes:** 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP18e`, holding contexts fixed and querying the smaller reel.

### RP18j (`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=RP18a` | `setting=yard_outdoors` | `grid=RP18` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Leo rolls two rollers once around. One airy tiny violet roller pairs with one weighty big crimson roller.
- **C2:** Leo rolls two rollers once around. One airy tiny crimson roller pairs with one weighty big violet roller.
- **T1:** More ground passes beneath the crimson roller.
- **T2:** More ground passes beneath the violet roller.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18a` (aligned, bigger roller second); completes 2×2 grid `RP18`.

### RP18k (`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=RP18b` | `setting=yard_outdoors` | `grid=RP18` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Leo rolls two rollers once around. One weighty tiny violet roller pairs with one airy big crimson roller.
- **C2:** Leo rolls two rollers once around. One weighty tiny crimson roller pairs with one airy big violet roller.
- **T1:** More ground passes beneath the crimson roller.
- **T2:** More ground passes beneath the violet roller.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18b` (conflicting, bigger roller second); completes 2×2 grid `RP18`.

---

### Sub-scenario 5.3: `radial_distance_vs_weight_arc_speed` (11 pairs: 6 core + 5 ctrl)
*Plain goal: On a spinning platform, carousel, or arm, travel speed and path length depend on distance from the center rather than object weight—a heavy item at the outer edge still sweeps around faster than a light item near the middle.*

### RP19a (`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=RP19b` | `setting=household_everyday` | `grid=RP19` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** A turntable spins. One light tan jar rests at the edge while one heavy pink jar rests near the middle.
- **C2:** A turntable spins. One light pink jar rests at the edge while one heavy tan jar rests near the middle.
- **T1:** The tan jar sweeps a broad path.
- **T2:** The pink jar sweeps a broad path.
- **Notes:** 20w / 20w; 7w / 7w. Aligned-cue baseline paired with `RP19b` on identical targets (light + edge vs. heavy + middle).

### RP19b (`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=RP19a` | `setting=household_everyday` | `grid=RP19` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** A turntable spins. One heavy tan jar rests at the edge while one light pink jar rests near the middle.
- **C2:** A turntable spins. One heavy pink jar rests at the edge while one light tan jar rests near the middle.
- **T1:** The tan jar sweeps a broad path.
- **T2:** The pink jar sweeps a broad path.
- **Notes:** 20w / 20w; 7w / 7w. Conflicting-cue twin of `RP19a` on identical targets; defeats a lighter-moves-faster heuristic.

### RP19c (`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | `position_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=playground_sports`)
- **C1:** On a spinning carousel, a loaded trunk sits at the outer rail.
- **C2:** On a spinning carousel, a featherlight cup sits beside the middle post.
- **T1:** The cargo zips along a wide ring.
- **T2:** The cargo crawls around a tiny bend.
- **Notes:** 12w / 12w; 7w / 7w. Concise conflicting carousel baseline opposing loaded outer trunk against featherlight inner cup.

### RP19d (`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | `position_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=craft_toys_recreation`)
- **C1:** Glued near a turning potter's rim, a weighty pebble goes around once.
- **C2:** Glued near a turning potter's center, an airy cork goes around once.
- **T1:** A long curving loop carries it past.
- **T2:** A tight compact loop carries it past.
- **Notes:** 12w / 12w; 7w / 7w. Concise conflicting craft baseline opposing weighty outer pebble against airy center cork.

### RP19e (`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=playground_sports`)
- **C1:** A revolving merry-go-round carries a hefty red crate outside and a lightweight blue crate inside.
- **C2:** A revolving merry-go-round carries a hefty blue crate outside and a lightweight red crate inside.
- **T1:** Quicker speed belongs to the red crate.
- **T2:** Quicker speed belongs to the blue crate.
- **Notes:** 15w / 15w; 7w / 7w. Concise conflicting exact word-bag swap (`red` ↔ `blue`) opposing hefty outer crate against lightweight inner crate.

### RP19f (`radial_distance_vs_weight_arc_speed` | `bowls_radius_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=household_everyday`)
- **C1:** A rotating kitchen tray holds a weighted striped bowl outward and an empty spotted bowl centrally.
- **C2:** A rotating kitchen tray holds a weighted spotted bowl outward and an empty striped bowl centrally.
- **T1:** Gentler pace guides the spotted bowl.
- **T2:** Gentler pace guides the striped bowl.
- **Notes:** 16w / 16w; 6w / 6w. Concise conflicting exact word-bag swap (`striped` ↔ `spotted`) querying slower center bowl on a turning tray.

### RP19g (`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | `position_weight_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=RP19c` | `setting=playground_sports`)
- **C1:** On a turning carousel, a heavy chest perches at the outer rail.
- **C2:** On a turning carousel, a small light mug perches beside the middle post.
- **T1:** The cargo zips along a wide ring.
- **T2:** The cargo crawls around a tiny bend.
- **Notes:** 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `RP19c`, holding targets fixed.

### RP19h (`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | `position_weight_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=RP19d` | `setting=craft_toys_recreation`)
- **C1:** Glued near a turning potter's rim, a weighty pebble goes around once.
- **C2:** Glued near a turning potter's center, an airy cork goes around once.
- **T1:** A tight compact loop does not carry it past.
- **T2:** A long curving loop does not carry it past.
- **Notes:** 12w / 12w; 9w / 9w. Matched negated-target twin of `RP19d`, holding negation-free contexts fixed.

### RP19i (`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=RP19e` | `setting=playground_sports`)
- **C1:** A revolving merry-go-round carried a hefty red crate outside and a lightweight blue crate inside.
- **C2:** A revolving merry-go-round carried a hefty blue crate outside and a lightweight red crate inside.
- **T1:** Quicker speed belonged to the red crate.
- **T2:** Quicker speed belonged to the blue crate.
- **Notes:** 15w / 15w; 7w / 7w. Matched past-tense twin of `RP19e`.

### RP19j (`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=RP19a` | `setting=household_everyday` | `grid=RP19` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** A turntable spins. One heavy pink jar rests near the middle while one light tan jar rests at the edge.
- **C2:** A turntable spins. One heavy tan jar rests near the middle while one light pink jar rests at the edge.
- **T1:** The tan jar sweeps a broad path.
- **T2:** The pink jar sweeps a broad path.
- **Notes:** 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19a` (aligned, outer jar second); completes 2×2 grid `RP19`.

### RP19k (`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=RP19b` | `setting=household_everyday` | `grid=RP19` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** A turntable spins. One light pink jar rests near the middle while one heavy tan jar rests at the edge.
- **C2:** A turntable spins. One light tan jar rests near the middle while one heavy pink jar rests at the edge.
- **T1:** The tan jar sweeps a broad path.
- **T2:** The pink jar sweeps a broad path.
- **Notes:** 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19b` (conflicting, outer jar second); completes 2×2 grid `RP19`.

---

### Sub-scenario 5.4: `gear_size_vs_weight_spin_rate` (11 pairs: 6 core + 5 ctrl)
*Plain goal: When two gears mesh or two pulleys are belted together, spin rate depends solely on wheel size rather than weight—a heavy small gear still spins faster than a light large gear.*

### RP20a (`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=RP20b` | `setting=playground_sports` | `grid=RP20` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** A bicycle chain drives a light small green sprocket and a heavy large yellow sprocket together.
- **C2:** A bicycle chain drives a light small yellow sprocket and a heavy large green sprocket together.
- **T1:** The green sprocket completes more laps.
- **T2:** The yellow sprocket completes more laps.
- **Notes:** 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `RP20b` on identical targets (light + small vs. heavy + large).

### RP20b (`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=RP20a` | `setting=playground_sports` | `grid=RP20` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** A bicycle chain drives a heavy small green sprocket and a light large yellow sprocket together.
- **C2:** A bicycle chain drives a heavy small yellow sprocket and a light large green sprocket together.
- **T1:** The green sprocket completes more laps.
- **T2:** The yellow sprocket completes more laps.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting-cue twin of `RP20a` on identical targets; defeats a lighter-spins-faster heuristic.

### RP20c (`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | `size_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=playground_sports`)
- **C1:** A bike chain links a pedal ring to a dense little steel cog.
- **C2:** A bike chain links a pedal ring to a hollow huge foam cog.
- **T1:** Rapid spinning drives the rear cog.
- **T2:** Sluggish turning drives the rear cog.
- **Notes:** 13w / 13w; 6w / 6w. Concise conflicting bicycle baseline opposing dense little cog against hollow huge cog.

### RP20d (`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | `size_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=yard_outdoors`)
- **C1:** Belted to a crank, a solid miniature iron drum spins on a shed post.
- **C2:** Belted to a crank, a hollow jumbo plastic drum spins on a shed post.
- **T1:** Brisk whirling carries the drum around.
- **T2:** Leisurely drifting carries the drum around.
- **Notes:** 14w / 14w; 6w / 6w. Concise conflicting shed baseline opposing solid miniature iron drum against hollow jumbo plastic drum.

### RP20e (`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=craft_toys_recreation`)
- **C1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.
- **C2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.
- **T1:** Extra spins add up on the white pinion.
- **T2:** Extra spins add up on the black pinion.
- **Notes:** 14w / 14w; 8w / 8w. Concise conflicting exact word-bag swap (`white` ↔ `black`) opposing hefty compact pinion against featherweight oversized pinion.

### RP20f (`gear_size_vs_weight_spin_rate` | `pulleys_size_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=workshop_tools`)
- **C1:** One loop connects a weighty petite maroon sheave to an airy broad navy sheave.
- **C2:** One loop connects a weighty petite navy sheave to an airy broad maroon sheave.
- **T1:** Fewer cycles happen on the navy sheave.
- **T2:** Fewer cycles happen on the maroon sheave.
- **Notes:** 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`maroon` ↔ `navy`) querying fewer cycles on airy broad sheave.

### RP20g (`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | `size_weight_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=RP20c` | `setting=playground_sports`)
- **C1:** A bike chain links a pedal ring to a dense little steel cog.
- **C2:** A bike chain links a pedal ring to a hollow huge foam cog.
- **T1:** The rear cog whirls around briskly.
- **T2:** The rear cog revolves very slowly.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP20c`, holding contexts fixed.

### RP20h (`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=RP20e` | `setting=craft_toys_recreation`)
- **C1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.
- **C2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.
- **T1:** Fewer spins happen on the black pinion.
- **T2:** Fewer spins happen on the white pinion.
- **Notes:** 14w / 14w; 7w / 7w. Matched converse-polarity twin of `RP20e`, holding contexts fixed and querying the slower large pinion.

### RP20i (`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | `size_weight_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=RP20d` | `setting=yard_outdoors`)
- **C1:** Belted to a crank, a solid miniature iron drum spun on a shed post.
- **C2:** Belted to a crank, a hollow jumbo plastic drum spun on a shed post.
- **T1:** Brisk whirling carried the drum around.
- **T2:** Leisurely drifting carried the drum around.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense twin of `RP20d`.

### RP20j (`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=RP20a` | `setting=playground_sports` | `grid=RP20` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** A bicycle chain drives a heavy large yellow sprocket and a light small green sprocket together.
- **C2:** A bicycle chain drives a heavy large green sprocket and a light small yellow sprocket together.
- **T1:** The green sprocket completes more laps.
- **T2:** The yellow sprocket completes more laps.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20a` (aligned, small sprocket second); completes 2×2 grid `RP20`.

### RP20k (`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=RP20b` | `setting=playground_sports` | `grid=RP20` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** A bicycle chain drives a light large yellow sprocket and a heavy small green sprocket together.
- **C2:** A bicycle chain drives a light large green sprocket and a heavy small yellow sprocket together.
- **T1:** The green sprocket completes more laps.
- **T2:** The yellow sprocket completes more laps.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20b` (conflicting, small sprocket second); completes 2×2 grid `RP20`.
