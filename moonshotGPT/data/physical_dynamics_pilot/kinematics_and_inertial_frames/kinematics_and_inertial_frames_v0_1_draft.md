# Kinematics and inertial frames family draft — v0.1 (195 pairs: 124 core + 71 matched controls)

Compiled design draft for `kinematics_and_inertial_frames`, Family 6 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`). Contains 124 core scenes plus 65 base matched linguistic controls (13 per skill: `2 mention_order`, `1 context_voice=passive`, `2 synonym_predicate`, `2 target_synonym`, `2 target_form=negated`, `2 target_polarity=converse`, `2 tense=past`, including a 2×2 `cue_alignment × mention_order` grid in Skill 5) plus 6 `supplement=dissociation` mention-order controls completing all four 2×2 grids (`KI17`–`KI20`).

- **Weighting:** `domain (physical_dynamics) → family (kinematics_and_inertial_frames) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **steady speed, distance, travel time, and overtaking kinematics; straight-line inertia under braking, surging, sharp turning, and curved-path release; moving reference frames and relative passing motion; Galilean motion inheritance inside or from moving vehicles, animals, platforms, and people; and kinematics/frame cue dissociations** across five everyday settings (`transit_commute`, `street_cycling_paths`, `sports_track_recreation`, `warehouse_factory_shipping`, `household_yard_everyday`).
- **Explicit boundary exclusions:**
  - **No free-fall acceleration, slope steepness/height races, or stationary edge-launch ramps** → covered in Family 1 (`gravity_and_slopes`).
  - **No floating/sinking or density layering** → covered in Family 2 (`buoyancy_and_density`).
  - **No wind pushes, water-current swimming/paddling drag, or shape-drag falls** → covered in Family 3 (`fluid_drag_and_lift`).
  - **No elastic recoil, bouncing, or pendulum swings** → covered in Family 4 (`elasticity_and_restoring_motion`).
  - **No levers, wheel circumference, spinning-top stability, or meshed gears/pulleys** → covered in Family 5 (`rotation_rolling_and_pivots`).
  - **No direct flat-surface external pushes/pulls, surface-roughness friction/traction, or pairwise collisions** → covered in `physical_interactions_pilot`.
  - **No static containment/support/balance, brittle breaking, or cardinal directions (`north`/`south`/`east`/`west`)** → covered in `physical_relations_pilot`, `material_properties`, and `spatial_benchmark`.
- **Scene minimalism & length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`), 100% standalone; targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; explicit object nouns on every color/pattern label; 1-step; 100% entailed.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `speed_distance_and_travel_time` | `steady_speed_and_travel_time`, `distance_and_elapsed_time`, `closing_gap_and_overtaking`, `reverse_kinematics_inference` | Drafted | `KI01a–KI04k` | 38 (25 core + 13 ctrl) |
| `inertia_and_velocity_changes` | `braking_and_surging_lurch`, `turning_curve_outward_throw`, `curved_release_straight_path`, `reverse_carrier_change_inference` | Drafted | `KI05a–KI08k` | 38 (25 core + 13 ctrl) |
| `moving_frames_and_relative_motion` | `with_vs_against_moving_platform`, `canceling_platform_motion_in_place`, `same_direction_vs_opposite_passing`, `reverse_relative_motion_inference` | Drafted | `KI09a–KI12k` | 38 (25 core + 13 ctrl) |
| `motion_inheritance_and_moving_release` | `cabin_toss_steady_vs_speed_change`, `moving_drop_onto_stationary_ground`, `stepping_or_throwing_from_moving_carrier`, `reverse_motion_inheritance_inference` | Drafted | `KI13a–KI16k` | 38 (25 core + 13 ctrl) |
| `kinematics_and_inertial_frames_dissociation` | `speed_vs_size_arrival`, `speed_change_vs_steady_speed_lurch`, `relative_direction_vs_individual_speed`, `inherited_carrier_speed_vs_object_weight` | Drafted | `KI17a–KI20k` | 43 (24 core + 19 ctrl) |
| **Total** | **20 sub-scenarios** | **Drafted** | **`KI01a–KI20k`** | **195 (124 core + 71 ctrl)** |

## Matched control slices (71 pairs: 65 base + 6 dissociation grid supplements)

- **`cue_alignment × mention_order` (four 2×2 grids on identical targets in Skill 5):**
  - `KI17` (`speed_vs_size_arrival`): `KI17a`, `KI17b`, `KI17g`, `KI17h`
  - `KI18` (`speed_change_vs_steady_speed_lurch`): `KI18a`, `KI18b`, `KI18j`, `KI18k`
  - `KI19` (`relative_direction_vs_individual_speed`): `KI19a`, `KI19b`, `KI19j`, `KI19k`
  - `KI20` (`inherited_carrier_speed_vs_object_weight`): `KI20a`, `KI20b`, `KI20j`, `KI20k`
- **`mention_order` (10 base + 6 supplement):** `KI01e↔KI01g`, `KI04g↔KI04h`, `KI05e↔KI05g`, `KI08g↔KI08h`, `KI09e↔KI09g`, `KI12f↔KI12h`, `KI13e↔KI13g`, `KI16f↔KI16h`, `KI17a↔KI17g`, `KI17b↔KI17h` (+ `KI18a↔KI18j`, `KI18b↔KI18k`, `KI19a↔KI19j`, `KI19b↔KI19k`, `KI20a↔KI20j`, `KI20b↔KI20k`)
- **`context_voice=passive` (5 matched pairs):** `KI01b↔KI01h`, `KI06a↔KI06g`, `KI10d↔KI10g`, `KI13a↔KI13h`, `KI17c↔KI17i`
- **`synonym_predicate` (10 matched pairs):** `KI01a↔KI01i`, `KI03b↔KI03g`, `KI05a↔KI05h`, `KI07a↔KI07g`, `KI09a↔KI09h`, `KI11a↔KI11g`, `KI13c↔KI13i`, `KI14a↔KI14g`, `KI18c↔KI18g`, `KI19c↔KI19g`
- **`target_synonym` (10 matched pairs):** `KI02a↔KI02g`, `KI04a↔KI04i`, `KI05b↔KI05i`, `KI08a↔KI08i`, `KI10a↔KI10h`, `KI12a↔KI12i`, `KI14b↔KI14h`, `KI16a↔KI16i`, `KI18d↔KI18h`, `KI20c↔KI20g`
- **`target_form=negated` (10 matched pairs, zero context negation):** `KI02b↔KI02h`, `KI03c↔KI03h`, `KI06b↔KI06h`, `KI07c↔KI07h`, `KI10c↔KI10i`, `KI11b↔KI11h`, `KI15a↔KI15g`, `KI15c↔KI15h`, `KI17d↔KI17j`, `KI19d↔KI19h`
- **`target_polarity=converse` (10 matched pairs):** `KI02e↔KI02i`, `KI04f↔KI04j`, `KI06e↔KI06i`, `KI08f↔KI08j`, `KI09f↔KI09i`, `KI12g↔KI12j`, `KI14e↔KI14i`, `KI16g↔KI16j`, `KI18e↔KI18i`, `KI20e↔KI20h`
- **`tense=past` (10 matched pairs):** `KI03a↔KI03i`, `KI04d↔KI04k`, `KI07b↔KI07i`, `KI08b↔KI08k`, `KI11c↔KI11i`, `KI12d↔KI12k`, `KI15b↔KI15i`, `KI16e↔KI16k`, `KI19e↔KI19i`, `KI20d↔KI20i`

---

## Skill 1: `speed_distance_and_travel_time` (`KI01a–KI04k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands qualitative relationships among steady speed, travel distance, and elapsed time—moving faster covers more ground in equal time and finishes an equal route sooner, a longer route takes more time at equal steady speed, and a faster trailing mover closes the gap and catches up while a slower trailing mover falls farther behind.*

### Sub-scenario 1.1: `steady_speed_and_travel_time` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Moving at a higher steady speed finishes an equal route sooner and covers more ground in equal time than slower steady motion.*

### KI01a (`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** A commuter ferry travels briskly across the calm harbor channel.
- **C2:** A commuter ferry travels slowly across the calm harbor channel.
- **T1:** The crossing takes very little time.
- **T2:** The crossing takes a long time.
- **Notes:** 10w / 10w; 6w / 6w. Harbor baseline contrasting brisk vs. slow steady ferry crossing duration.

### KI01b (`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Maya guides a lawn mower swiftly down her straight backyard strip.
- **C2:** Maya guides a lawn mower sluggishly down her straight backyard strip.
- **T1:** She finishes mowing the strip early.
- **T2:** She spends much extra time mowing.
- **Notes:** 11w / 11w; 6w / 6w. Active household baseline contrasting swift vs. sluggish steady mowing speed.

### KI01c (`steady_speed_and_travel_time` | `conveyor_rapid_vs_lazy_parcels` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A sorting conveyor carries sealed cartons briskly down the straight hall.
- **C2:** A sorting conveyor carries sealed cartons lazily down the straight hall.
- **T1:** Each carton reaches the bay soon.
- **T2:** Each carton needs ages to arrive.
- **Notes:** 11w / 11w; 6w / 6w. Shipping baseline contrasting brisk vs. lazy conveyor speed over one hall.

### KI01d (`steady_speed_and_travel_time` | `sled_towed_fast_vs_slow_passive` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** A wooden sled is towed swiftly across the flat snowfield for one minute.
- **C2:** A wooden sled is towed slowly across the flat snowfield for one minute.
- **T1:** Great distance passes beneath the runners.
- **T2:** Scant ground passes beneath the runners.
- **Notes:** 13w / 13w; 6w / 6w. Passive recreation baseline testing distance covered in equal time at swift vs. slow steady speed.

### KI01e (`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Two scooters leave for the gate together. The brown scooter rolls briskly while the gray scooter creeps slowly.
- **C2:** Two scooters leave for the gate together. The gray scooter rolls briskly while the brown scooter creeps slowly.
- **T1:** The brown scooter reaches the gate first.
- **T2:** The gray scooter reaches the gate first.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) contrasting brisk vs. slow scooters heading to one gate.

### KI01f (`steady_speed_and_travel_time` | `canoes_swift_vs_sluggish_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Two canoes leave one dock for an island. The red canoe surges swiftly while the blue canoe drifts sluggishly.
- **C2:** Two canoes leave one dock for an island. The blue canoe surges swiftly while the red canoe drifts sluggishly.
- **T1:** The blue canoe arrives last at the island.
- **T2:** The red canoe arrives last at the island.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower second-mentioned canoe.

### KI01g (`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI01e` | `setting=street_cycling_paths`)
- **C1:** Two scooters leave for the gate together. The gray scooter creeps slowly while the brown scooter rolls briskly.
- **C2:** Two scooters leave for the gate together. The brown scooter creeps slowly while the gray scooter rolls briskly.
- **T1:** The brown scooter reaches the gate first.
- **T2:** The gray scooter reaches the gate first.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `KI01e`, preserving every word while naming the faster scooter second.

### KI01h (`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | `speed_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KI01b` | `setting=household_yard_everyday`)
- **C1:** A lawn mower is guided swiftly down her straight backyard strip by Maya.
- **C2:** A lawn mower is guided sluggishly down her straight backyard strip by Maya.
- **T1:** She finishes mowing the strip early.
- **T2:** She spends much extra time mowing.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `KI01b`, holding targets fixed.

### KI01i (`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | `speed_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI01a` | `setting=transit_commute`)
- **C1:** A commuter ferry cruises rapidly over the calm harbor channel.
- **C2:** A commuter ferry cruises gently over the calm harbor channel.
- **T1:** The crossing takes very little time.
- **T2:** The crossing takes a long time.
- **Notes:** 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `KI01a`, holding targets fixed.

### Sub-scenario 1.2: `distance_and_elapsed_time` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Traveling at an equal steady speed, a shorter route finishes sooner and takes less time than a longer route.*

### KI02a (`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Maya jogs at a steady pace along the short inner loop around the field.
- **C2:** Maya jogs at a steady pace along the long outer loop around the field.
- **T1:** Her lap takes very little time.
- **T2:** Her lap takes quite a while.
- **Notes:** 14w / 14w; 6w / 6w. Track baseline isolating short inner vs. long outer loop at one steady jogging pace.

### KI02b (`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.
- **C2:** Leo pedals evenly down a straight bike path to the distant highway bakery.
- **T1:** He gets to the shop in moments.
- **T2:** He rides for quite a while.
- **Notes:** 13w / 13w; 7w / 6w. Street baseline contrasting nearby vs. distant destination at constant pedaling rate.

### KI02c (`distance_and_elapsed_time` | `hound_close_pond_vs_far_orchard` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A hound trots at one steady gait from the barn to the nearby pond.
- **C2:** A hound trots at one steady gait from the barn to the far orchard.
- **T1:** Brief moments complete the hound's outing.
- **T2:** Many minutes stretch out the hound's outing.
- **Notes:** 14w / 14w; 6w / 7w. Yard animal baseline contrasting nearby pond vs. far orchard at equal steady trot.

### KI02d (`distance_and_elapsed_time` | `shuttle_adjacent_vs_whole_line` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** A commuter shuttle rolls evenly between two close stops on its straight line.
- **C2:** A commuter shuttle rolls evenly across the entire length of its straight line.
- **T1:** Riders step off very soon.
- **T2:** Riders wait a long while.
- **Notes:** 13w / 13w; 5w / 5w. Transit baseline contrasting two close stops vs. entire line at steady speed.

### KI02e (`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.
- **C2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.
- **T1:** The purple trolley finishes its route first.
- **T2:** The teal trolley finishes its route first.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing short vs. long warehouse lane at equal speed.

### KI02f (`distance_and_elapsed_time` | `sweepers_narrow_vs_vast_hall_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Two sweepers roll equally fast. The green sweeper clears a tiny bay while the yellow sweeper clears a vast aisle.
- **C2:** Two sweepers roll equally fast. The yellow sweeper clears a tiny bay while the green sweeper clears a vast aisle.
- **T1:** The yellow sweeper needs extra time.
- **T2:** The green sweeper needs extra time.
- **Notes:** 20w / 20w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) querying the longer-route second-mentioned warehouse sweeper.

### KI02g (`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | `distance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI02a` | `setting=sports_track_recreation`)
- **C1:** Maya jogs at a steady pace along the short inner loop around the field.
- **C2:** Maya jogs at a steady pace along the long outer loop around the field.
- **T1:** She finishes the lap rapidly.
- **T2:** She spends much extra time jogging.
- **Notes:** 14w / 14w; 5w / 6w. Matched target-synonym twin of `KI02a`, holding contexts fixed.

### KI02h (`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | `distance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI02b` | `setting=street_cycling_paths`)
- **C1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.
- **C2:** Leo pedals evenly down a straight bike path to the distant highway bakery.
- **T1:** He does not ride for quite a while.
- **T2:** He does not get to the shop soon.
- **Notes:** 13w / 13w; 8w / 8w. Matched negated-target twin of `KI02b`, holding negation-free contexts fixed.

### KI02i (`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=KI02e` | `setting=warehouse_factory_shipping`)
- **C1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.
- **C2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.
- **T1:** The teal trolley finishes its route later.
- **T2:** The purple trolley finishes its route later.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI02e`, holding contexts fixed and querying the longer-route trolley.

### Sub-scenario 1.3: `closing_gap_and_overtaking` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When two movers head the same way along a lane, a faster trailing mover shrinks the gap and catches up, whereas a slower trailing mover falls farther behind.*

### KI03a (`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Nora trails a milk pickup going forward and pedals faster than it.
- **C2:** Nora trails a milk pickup going forward and pedals slower than it.
- **T1:** The space between Nora and the pickup shrinks.
- **T2:** The space between Nora and the pickup grows.
- **Notes:** 12w / 12w; 8w / 8w. Street baseline contrasting faster vs. slower trailing cyclist behind a pickup.

### KI03b (`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** A rear streetcar follows a lead streetcar down one track at a brisker clip.
- **C2:** A rear streetcar follows a lead streetcar down one track at a gentler clip.
- **T1:** The rear streetcar closes in steadily.
- **T2:** The rear streetcar drops farther behind.
- **Notes:** 14w / 14w; 6w / 6w. Transit baseline contrasting brisker vs. gentler trailing streetcar along one track.

### KI03c (`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.
- **C2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.
- **T1:** Sam catches up near the rear bumper.
- **T2:** Sam drops far behind the rolling forklift.
- **Notes:** 14w / 14w; 7w / 7w. Warehouse baseline testing catching up vs. falling behind a moving forklift.

### KI03d (`closing_gap_and_overtaking` | `terrier_swifter_vs_slower_rabbit` | `speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A terrier chases a rabbit along a straight hedge and runs swifter than the rabbit.
- **C2:** A terrier chases a rabbit along a straight hedge and runs slower than the rabbit.
- **T1:** Every stride narrows the rabbit's lead.
- **T2:** Every stride widens the rabbit's lead.
- **Notes:** 15w / 15w; 6w / 6w. Yard animal baseline testing closing vs. widening separation during a chase.

### KI03e (`closing_gap_and_overtaking` | `skaters_faster_vs_slower_coach_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Two skaters trail a coach. The tan skater moves faster than the coach while the pink skater moves slower.
- **C2:** Two skaters trail a coach. The pink skater moves faster than the coach while the tan skater moves slower.
- **T1:** The tan skater catches up to the coach.
- **T2:** The pink skater catches up to the coach.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`tan` ↔ `pink`) testing faster vs. slower trailing skater.

### KI03f (`closing_gap_and_overtaking` | `carts_faster_vs_slower_tug_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Two supply carts follow a tug. The striped cart rolls faster than the tug while the spotted cart rolls slower.
- **C2:** Two supply carts follow a tug. The spotted cart rolls faster than the tug while the striped cart rolls slower.
- **T1:** The spotted cart lags farther behind the tug.
- **T2:** The striped cart lags farther behind the tug.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slower trailing cart.

### KI03g (`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | `speed_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI03b` | `setting=transit_commute`)
- **C1:** A rear streetcar trails a lead streetcar down one track at a quicker rate.
- **C2:** A rear streetcar trails a lead streetcar down one track at a milder rate.
- **T1:** The rear streetcar closes in steadily.
- **T2:** The rear streetcar drops farther behind.
- **Notes:** 14w / 14w; 6w / 6w. Matched synonym-predicate twin of `KI03b`, holding targets fixed.

### KI03h (`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | `speed_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI03c` | `setting=warehouse_factory_shipping`)
- **C1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.
- **C2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.
- **T1:** Sam does not drop behind the forklift.
- **T2:** Sam does not catch up to the bumper.
- **Notes:** 14w / 14w; 7w / 8w. Matched negated-target twin of `KI03c`, holding negation-free contexts fixed.

### KI03i (`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | `speed_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KI03a` | `setting=street_cycling_paths`)
- **C1:** Nora trailed a milk pickup going forward and pedaled faster than it.
- **C2:** Nora trailed a milk pickup going forward and pedaled slower than it.
- **T1:** The space between Nora and the pickup shrank.
- **T2:** The space between Nora and the pickup grew.
- **Notes:** 12w / 12w; 8w / 8w. Matched past-tense twin of `KI03a`.

### Sub-scenario 1.4: `reverse_kinematics_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Inferring which mover traveled faster or covered a shorter route from observed arrival order, duration, or changing separation.*

### KI04a (`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.
- **C2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.
- **T1:** Eli walks along the driveway briskly.
- **T2:** Eli walks along the driveway slowly.
- **Notes:** 15w / 16w; 6w / 6w. Household reverse diagnostic inferring walking speed from driveway trip duration.

### KI04b (`reverse_kinematics_inference` | `kayak_quick_vs_long_cove_infer_distance` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Nora rows at one steady rhythm across a calm cove and lands on shore quickly.
- **C2:** Nora rows at one steady rhythm across a calm cove and spends hours crossing over.
- **T1:** A nearby cove beach was Nora's target.
- **T2:** A distant cove beach was Nora's target.
- **Notes:** 15w / 15w; 7w / 7w. Recreation reverse diagnostic inferring route distance from crossing duration at constant rhythm.

### KI04c (`reverse_kinematics_inference` | `cyclist_closing_vs_losing_trolley_infer_speed` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Maya follows a city streetcar down one lane and steadily closes the open gap behind.
- **C2:** Maya follows a city streetcar down one lane and watches the streetcar pull far ahead.
- **T1:** Maya pedals quicker than the streetcar.
- **T2:** Maya pedals slower than the streetcar.
- **Notes:** 15w / 15w; 6w / 6w. Street reverse diagnostic inferring relative trailing speed from closing vs. widening gap.

### KI04d (`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A forklift rolls at one fixed rate down the aisle and finishes its haul in moments.
- **C2:** A forklift rolls at one fixed rate down the aisle and takes quite a while.
- **T1:** Its assigned bay sits close by.
- **T2:** Its assigned bay sits far away.
- **Notes:** 16w / 15w; 6w / 6w. Warehouse reverse diagnostic inferring bay distance from haul time at fixed rate.

### KI04e (`reverse_kinematics_inference` | `rail_fast_vs_slow_station_infer_speed` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** A commuter rail leaves town for the harbor and pulls into the station right away.
- **C2:** A commuter rail leaves town for the harbor and takes forever to reach the station.
- **T1:** Rapid speed carries the rail downtown.
- **T2:** Sluggish speed drags the rail downtown.
- **Notes:** 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring steady rail speed from trip duration.

### KI04f (`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=transit_commute`)
- **C1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.
- **C2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.
- **T1:** The maroon shuttle runs at a higher speed.
- **T2:** The navy shuttle runs at a higher speed.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring faster shuttle from arrival order.

### KI04g (`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Two couriers cycle equally fast. The dotted bike finishes its errand early while the plain bike finishes much later.
- **C2:** Two couriers cycle equally fast. The plain bike finishes its errand early while the dotted bike finishes much later.
- **T1:** The dotted bike covers a shorter street route.
- **T2:** The plain bike covers a shorter street route.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring shorter route at equal steady speed.

### KI04h (`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI04g` | `setting=street_cycling_paths`)
- **C1:** Two couriers cycle equally fast. The plain bike finishes much later while the dotted bike finishes its errand early.
- **C2:** Two couriers cycle equally fast. The dotted bike finishes much later while the plain bike finishes its errand early.
- **T1:** The dotted bike covers a shorter street route.
- **T2:** The plain bike covers a shorter street route.
- **Notes:** 19w / 19w; 8w / 8w. Strict mention-order twin of `KI04g`, preserving every word while naming the shorter-route bike second.

### KI04i (`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI04a` | `setting=household_yard_everyday`)
- **C1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.
- **C2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.
- **T1:** Eli strides down the drive swiftly.
- **T2:** Eli strolls down the drive sluggishly.
- **Notes:** 15w / 16w; 6w / 6w. Matched target-synonym twin of `KI04a`, holding contexts fixed.

### KI04j (`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=KI04f` | `setting=transit_commute`)
- **C1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.
- **C2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.
- **T1:** The navy shuttle runs at a lower speed.
- **T2:** The maroon shuttle runs at a lower speed.
- **Notes:** 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI04f`, holding contexts fixed and querying the slower shuttle.

### KI04k (`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KI04d` | `setting=warehouse_factory_shipping`)
- **C1:** A forklift rolled at one fixed rate down the aisle and finished its haul in moments.
- **C2:** A forklift rolled at one fixed rate down the aisle and took quite a while.
- **T1:** Its assigned bay sat close by.
- **T2:** Its assigned bay sat far away.
- **Notes:** 16w / 15w; 6w / 6w. Matched past-tense twin of `KI04d`.

---

## Skill 2: `inertia_and_velocity_changes` (`KI05a–KI08k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands straight-line inertia when a carrier abruptly changes speed or direction—unsecured items and riders lurch forward under sudden braking, tilt or slide backward under sudden forward surging, lean or slide toward the outside of a sharp turn, and travel straight along their release direction when freed from a curved path.*

### Sub-scenario 2.1: `braking_and_surging_lurch` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When a moving carrier brakes suddenly, loose items, hanging straps, liquids, or riders lurch forward; when a carrier surges forward suddenly, they lurch or tilt backward.*

### KI05a (`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** The driver inside a moving commuter tram slams the brakes abruptly.
- **C2:** The driver inside a stopped commuter tram presses the throttle abruptly.
- **T1:** A hanging grab strap swings forward.
- **T2:** A hanging grab strap swings backward.
- **Notes:** 11w / 11w; 6w / 6w. Transit baseline contrasting braking vs. surging on a hanging tram strap.

### KI05b (`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Maya carries a level tray with an upright cup and halts abruptly.
- **C2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.
- **T1:** The cup tips toward the front edge.
- **T2:** The cup tips back toward her chest.
- **Notes:** 12w / 13w; 7w / 7w. Non-vehicle household baseline testing cup inertia when a server halts vs. lunges.

### KI05c (`braking_and_surging_lurch` | `pallet_jack_stop_vs_jerk_cartons` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A rolling pallet jack hits a floor bumper and stops dead.
- **C2:** A parked pallet jack is jerked ahead in a sudden rush.
- **T1:** Loose cartons slide toward the front lip.
- **T2:** Loose cartons slide toward the rear lip.
- **Notes:** 11w / 11w; 7w / 7w. Warehouse baseline testing loose cargo slide on abrupt stop vs. abrupt forward jerk.

### KI05d (`braking_and_surging_lurch` | `wheelbarrow_halt_vs_yank_water_passive` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A rolling garden wheelbarrow full of water is stopped abruptly against a curb.
- **C2:** A standing garden wheelbarrow full of water is yanked abruptly ahead.
- **T1:** Water splashes over the front rim.
- **T2:** Water splashes over the back rim.
- **Notes:** 13w / 11w; 6w / 6w. Passive yard baseline testing water slosh during abrupt wheelbarrow stop vs. yank.

### KI05e (`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_yard_everyday`)
- **C1:** Loose marbles ride two rolling wagons. The white wagon brakes hard while the black wagon speeds up hard.
- **C2:** Loose marbles ride two rolling wagons. The black wagon brakes hard while the white wagon speeds up hard.
- **T1:** The marble on the white wagon rolls forward.
- **T2:** The marble on the black wagon rolls forward.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag swap (`white` ↔ `black` on wagons) contrasting braking vs. accelerating rolling wagons.

### KI05f (`braking_and_surging_lurch` | `sleds_halt_vs_jerk_rider_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Riders sit on two sliding sleds. The crimson sled halts suddenly while the violet sled jerks swiftly ahead.
- **C2:** Riders sit on two sliding sleds. The violet sled halts suddenly while the crimson sled jerks swiftly ahead.
- **T1:** The violet sled's rider leans backward.
- **T2:** The crimson sled's rider leans backward.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) querying backward lean on the surging sled.

### KI05g (`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI05e` | `setting=household_yard_everyday`)
- **C1:** Loose marbles ride two rolling wagons. The black wagon speeds up hard while the white wagon brakes hard.
- **C2:** Loose marbles ride two rolling wagons. The white wagon speeds up hard while the black wagon brakes hard.
- **T1:** The marble on the white wagon rolls forward.
- **T2:** The marble on the black wagon rolls forward.
- **Notes:** 18w / 18w; 8w / 8w. Strict mention-order twin of `KI05e`, preserving every word while naming the braking wagon second.

### KI05h (`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI05a` | `setting=transit_commute`)
- **C1:** The operator inside a moving commuter tram hits the brakes suddenly.
- **C2:** The operator inside a stopped commuter tram pushes the throttle suddenly.
- **T1:** A hanging grab strap swings forward.
- **T2:** A hanging grab strap swings backward.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `KI05a`, holding targets fixed.

### KI05i (`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI05b` | `setting=household_yard_everyday`)
- **C1:** Maya carries a level tray with an upright cup and halts abruptly.
- **C2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.
- **T1:** The cup leans forward over the rim.
- **T2:** The cup leans rearward toward Maya.
- **Notes:** 12w / 13w; 7w / 6w. Matched target-synonym twin of `KI05b`, holding contexts fixed.

### Sub-scenario 2.2: `turning_curve_outward_throw` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When a moving carrier makes a sharp turn, unsecured items and riders slide or lean toward the outside of the curve (right on a left turn, left on a right turn), whereas cruising straight keeps them centered.*

### KI06a (`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | `path_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Eli moves a lunch trolley smoothly straight down a hallway.
- **C2:** Eli moves a lunch trolley sharply around a tight corner.
- **T1:** The soup bowl stays centered on the tray.
- **T2:** The soup bowl slides toward the outer rim.
- **Notes:** 10w / 10w; 8w / 8w. Household baseline holding verb `moves` fixed while contrasting straight hall vs. tight corner.

### KI06b (`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | `path_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** A wide riverboat sails smoothly straight across the open channel.
- **C2:** A wide riverboat sails sharply around a narrow harbor corner.
- **T1:** Standing riders remain balanced upright.
- **T2:** Standing riders lean toward the outside rail.
- **Notes:** 10w / 10w; 5w / 7w. Transit baseline holding verb `sails` fixed while contrasting straight crossing vs. sharp turn.

### KI06c (`turning_curve_outward_throw` | `skater_straight_vs_curve_satchel` | `path_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Nora glides smoothly straight down the rink carrying a loose satchel.
- **C2:** Nora glides swiftly around a banked corner carrying a loose satchel.
- **T1:** The satchel hangs calmly beside her hip.
- **T2:** The satchel swings wide toward the outer boards.
- **Notes:** 11w / 11w; 7w / 8w. Recreation baseline holding verbs fixed while contrasting straight glide vs. banked corner.

### KI06d (`turning_curve_outward_throw` | `dolly_straight_vs_corner_toolbox` | `path_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** Leo guides a loaded dolly smoothly straight down a flat warehouse aisle.
- **C2:** Leo guides a loaded dolly quickly past a sharp aisle corner.
- **T1:** An untied toolbox sits firmly in place.
- **T2:** An untied toolbox shifts toward the outside edge.
- **Notes:** 12w / 11w; 7w / 8w. Warehouse baseline holding verb `guides` fixed across straight aisle vs. sharp corner.

### KI06e (`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.
- **C2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.
- **T1:** Boxes inside the maroon van slide right.
- **T2:** Boxes inside the navy van slide right.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-side outward slide during left vs. right turns.

### KI06f (`turning_curve_outward_throw` | `food_trucks_right_vs_left_swerve_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Loose pans ride two food trucks. The white truck swerves hard right while the black truck swerves hard left.
- **C2:** Loose pans ride two food trucks. The black truck swerves hard right while the white truck swerves hard left.
- **T1:** Pans inside the white truck slide left.
- **T2:** Pans inside the black truck slide left.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black` on food trucks) testing leftward outward slide on a sharp right swerve.

### KI06g (`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | `path_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KI06a` | `setting=household_yard_everyday`)
- **C1:** A lunch trolley is moved smoothly straight down a hallway by Eli.
- **C2:** A lunch trolley is moved sharply around a tight corner by Eli.
- **T1:** The soup bowl stays centered on the tray.
- **T2:** The soup bowl slides toward the outer rim.
- **Notes:** 12w / 12w; 8w / 8w. Matched passive-voice twin of `KI06a`, holding targets fixed.

### KI06h (`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | `path_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI06b` | `setting=transit_commute`)
- **C1:** A wide riverboat sails smoothly straight across the open channel.
- **C2:** A wide riverboat sails sharply around a narrow harbor corner.
- **T1:** Standing riders do not lean outward.
- **T2:** Standing riders do not remain upright.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `KI06b`, holding negation-free contexts fixed.

### KI06i (`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=KI06e` | `setting=street_cycling_paths`)
- **C1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.
- **C2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.
- **T1:** Boxes inside the navy van slide left.
- **T2:** Boxes inside the maroon van slide left.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI06e`, holding contexts fixed and querying leftward slide.

### Sub-scenario 2.3: `curved_release_straight_path` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When an object moving along a curved or circular path is released or exits its guide, it shoots straight ahead along its release direction instead of continuing to curve.*

### KI07a (`curved_release_straight_path` | `beanbag_loop_vs_release` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Maya whirls a dense beanbag on a cord in a steady loop.
- **C2:** Maya whirls a dense beanbag on a cord and lets go suddenly.
- **T1:** The beanbag keeps curving around Maya.
- **T2:** The beanbag shoots away straight ahead.
- **Notes:** 12w / 12w; 6w / 6w. Recreation baseline contrasting continuous cord tether vs. sudden release.

### KI07b (`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A glass marble rolls fast inside a closed circular tin on the floor.
- **C2:** A glass marble rolls fast out of a curved spout onto a flat floor.
- **T1:** The marble keeps tracing the inner wall.
- **T2:** The marble heads straight across the tile.
- **Notes:** 13w / 14w; 7w / 7w. Household baseline contrasting closed circular wall vs. open exit onto flat tile.

### KI07c (`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** A wet clump of mud sticks firmly to a fast spinning bike rim.
- **C2:** A wet clump of mud breaks free from a fast spinning bike rim.
- **T1:** The mud keeps circling with the wheel.
- **T2:** The mud flies off in a straight line.
- **Notes:** 13w / 13w; 7w / 8w. Street baseline contrasting clinging mud vs. mud released from a spinning tire.

### KI07d (`curved_release_straight_path` | `washer_closed_ring_vs_open_guide_bench` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A steel washer slides rapidly around a closed circular groove on a bench.
- **C2:** A steel washer slides rapidly out of a curved chute onto a flat bench.
- **T1:** Continuous curves guide the spinning washer.
- **T2:** Straight motion carries the washer across wood.
- **Notes:** 13w / 14w; 6w / 7w. Warehouse baseline contrasting closed circular groove vs. open curved chute onto a flat bench.

### KI07e (`curved_release_straight_path` | `keys_release_vs_hold_string_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Two kids whirl brass keys on strings. One releases the purple string while the other holds the teal string.
- **C2:** Two kids whirl brass keys on strings. One releases the teal string while the other holds the purple string.
- **T1:** The purple key flies off in a straight line.
- **T2:** The teal key flies off in a straight line.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing straight-line tangent flight upon string release.

### KI07f (`curved_release_straight_path` | `marbles_exit_rug_vs_closed_ring_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_yard_everyday`)
- **C1:** Two marbles roll in curved rails. The green marble exits onto a flat rug while the yellow marble stays enclosed.
- **C2:** Two marbles roll in curved rails. The yellow marble exits onto a flat rug while the green marble stays enclosed.
- **T1:** The green marble glides straight across the rug.
- **T2:** The yellow marble glides straight across the rug.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) contrasting open flat-rug exit vs. closed ring.

### KI07g (`curved_release_straight_path` | `beanbag_loop_vs_release` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI07a` | `setting=sports_track_recreation`)
- **C1:** Maya swings a dense beanbag on a cord in a smooth circle.
- **C2:** Maya swings a dense beanbag on a cord and releases it abruptly.
- **T1:** The beanbag keeps curving around Maya.
- **T2:** The beanbag shoots away straight ahead.
- **Notes:** 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `KI07a`, holding targets fixed.

### KI07h (`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI07c` | `setting=street_cycling_paths`)
- **C1:** A wet clump of mud sticks firmly to a fast spinning bike rim.
- **C2:** A wet clump of mud breaks free from a fast spinning bike rim.
- **T1:** The mud does not fly off straight.
- **T2:** The mud does not keep circling around.
- **Notes:** 13w / 13w; 7w / 7w. Matched negated-target twin of `KI07c`, holding negation-free contexts fixed.

### KI07i (`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | `shape_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KI07b` | `setting=household_yard_everyday`)
- **C1:** A glass marble rolled fast inside a closed circular tin on the floor.
- **C2:** A glass marble rolled fast out of a curved spout onto a flat floor.
- **T1:** The marble kept tracing the inner wall.
- **T2:** The marble headed straight across the tile.
- **Notes:** 13w / 14w; 7w / 7w. Matched past-tense twin of `KI07b`.

### Sub-scenario 2.4: `reverse_carrier_change_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Inferring whether a carrier braked, surged forward, turned sharply, or released an object from its observed lurch, spill, slide, or straight path.*

### KI08a (`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.
- **C2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.
- **T1:** The shuttle brakes sharply.
- **T2:** The shuttle surges ahead.
- **Notes:** 13w / 13w; 4w / 4w. Transit reverse diagnostic inferring braking vs. surging from forward vs. rear cocoa slosh.

### KI08b (`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Nora carries a smooth tray across the kitchen and sees the tall glass tip forward.
- **C2:** Nora carries a smooth tray across the kitchen and sees the tall glass tip backward.
- **T1:** Nora comes to a sudden stop.
- **T2:** Nora steps ahead in a rush.
- **Notes:** 15w / 15w; 6w / 6w. Non-vehicle household reverse diagnostic inferring sudden halt vs. forward rush from glass tip.

### KI08c (`reverse_carrier_change_inference` | `stopper_straight_vs_circle_infer_release` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** A whirled rubber stopper on a cord suddenly shoots straight toward the bleachers.
- **C2:** A whirled rubber stopper on a cord sweeps evenly around in a circle.
- **T1:** The player lets the cord slip free.
- **T2:** The player still grips the cord tightly.
- **Notes:** 13w / 13w; 7w / 7w. Recreation reverse diagnostic inferring cord release vs. continued hold from straight vs. circular flight.

### KI08d (`reverse_carrier_change_inference` | `moped_pouch_calm_vs_swing_infer_turn` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** A canvas pouch hangs steadily vertical beneath a moving moped handlebar.
- **C2:** A canvas pouch swings far sideways beneath a moving moped handlebar.
- **T1:** The moped glides along a straight lane.
- **T2:** The moped whips around a tight bend.
- **Notes:** 11w / 11w; 7w / 7w. Street reverse diagnostic inferring straight lane vs. sharp turn from hanging pouch swing.

### KI08e (`reverse_carrier_change_inference` | `wheelbarrow_splash_lip_infer_halt_vs_jerk` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the front lip.
- **C2:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the back lip.
- **T1:** An abrupt stop jolts the wheelbarrow.
- **T2:** A swift forward jerk pulls the wheelbarrow.
- **Notes:** 17w / 17w; 6w / 7w. Yard reverse diagnostic inferring abrupt stop vs. sudden forward jerk from water splash.

### KI08f (`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.
- **C2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.
- **T1:** The tan flatbed turns sharply left.
- **T2:** The pink flatbed turns sharply left.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag reverse swap (`tan` ↔ `pink`) inferring sharp left turn from rightward crate slide.

### KI08g (`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Riders stand in two rolling vans. Riders pitch forward in the striped van and pitch backward in the spotted van.
- **C2:** Riders stand in two rolling vans. Riders pitch forward in the spotted van and pitch backward in the striped van.
- **T1:** The spotted van accelerates abruptly.
- **T2:** The striped van accelerates abruptly.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag reverse swap (`striped` ↔ `spotted`) querying the surging van from backward rider pitch.

### KI08h (`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI08g` | `setting=street_cycling_paths`)
- **C1:** Riders stand in two rolling vans. Riders pitch backward in the spotted van and pitch forward in the striped van.
- **C2:** Riders stand in two rolling vans. Riders pitch backward in the striped van and pitch forward in the spotted van.
- **T1:** The spotted van accelerates abruptly.
- **T2:** The striped van accelerates abruptly.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `KI08g`, preserving every word while flipping clause order.

### KI08i (`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI08a` | `setting=transit_commute`)
- **C1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.
- **C2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.
- **T1:** The driver hits the shuttle brakes.
- **T2:** The driver speeds the shuttle up.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `KI08a`, holding contexts fixed.

### KI08j (`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=KI08f` | `setting=warehouse_factory_shipping`)
- **C1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.
- **C2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.
- **T1:** The pink flatbed turns sharply right.
- **T2:** The tan flatbed turns sharply right.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `KI08f`, holding contexts fixed and querying the right-turning flatbed.

### KI08k (`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KI08b` | `setting=household_yard_everyday`)
- **C1:** Nora carried a smooth tray across the kitchen and saw the tall glass tip forward.
- **C2:** Nora carried a smooth tray across the kitchen and saw the tall glass tip backward.
- **T1:** Nora came to a sudden stop.
- **T2:** Nora stepped ahead in a rush.
- **Notes:** 15w / 15w; 6w / 6w. Matched past-tense twin of `KI08b`.

---

## Skill 3: `moving_frames_and_relative_motion` (`KI09a–KI12k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how motion adds, subtracts, or compares across moving reference frames—moving with a moving walkway, escalator, conveyor, or deck increases ground progress while moving against it slows or cancels progress, and two movers traveling together at equal pace stay abreast whereas opposing movers pass rapidly.*

### Sub-scenario 3.1: `with_vs_against_moving_platform` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Walking or rolling in the same direction as a moving walkway, escalator, deck, or conveyor speeds up progress past stationary surroundings, whereas moving against the platform slows progress.*

### KI09a (`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Maya walks briskly along a gently gliding airport walkway in its travel direction.
- **C2:** Maya walks briskly along a gently gliding airport walkway against its travel direction.
- **T1:** Maya moves past the wall signs rapidly.
- **T2:** Maya moves past the wall signs gradually.
- **Notes:** 13w / 13w; 7w / 7w. Transit baseline contrasting walking with vs. against a gently gliding walkway.

### KI09b (`with_vs_against_moving_platform` | `escalator_climb_vs_stand_upward` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Leo climbs the rising steps steadily on an upward mall escalator.
- **C2:** Leo stands motionless on one rising step of an upward mall escalator.
- **T1:** Upper floor arrival happens much sooner.
- **T2:** Upper floor arrival takes extra time.
- **Notes:** 11w / 12w; 6w / 6w. Transit baseline contrasting climbing vs. standing still on an ascending escalator.

### KI09c (`with_vs_against_moving_platform` | `tractor_with_vs_against_factory_conveyor` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A toy tractor rolls briskly on a gently moving conveyor in the conveyor's direction.
- **C2:** A toy tractor rolls briskly on a gently moving conveyor opposite the conveyor's direction.
- **T1:** The tractor sweeps past the bench swiftly.
- **T2:** The tractor inches past the bench slowly.
- **Notes:** 14w / 14w; 7w / 7w. Warehouse baseline contrasting rolling with vs. opposite a slowly moving conveyor.

### KI09d (`with_vs_against_moving_platform` | `rug_puppy_with_vs_against_passive` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A flat runner rug is pulled gently down the hall while a puppy trots with the pull.
- **C2:** A flat runner rug is pulled gently down the hall while a puppy trots against the pull.
- **T1:** Quick progress carries the puppy past doors.
- **T2:** Slow progress carries the puppy past doors.
- **Notes:** 17w / 17w; 7w / 7w. Passive household baseline testing puppy headway with vs. against a gently dragged rug.

### KI09e (`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Both bots roll equally on a moving ramp. The crimson bot goes with it while the violet bot opposes it.
- **C2:** Both bots roll equally on a moving ramp. The violet bot goes with it while the crimson bot opposes it.
- **T1:** The crimson bot crosses the room faster.
- **T2:** The violet bot crosses the room faster.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`crimson` ↔ `violet`) comparing equal-speed bots going with vs. against a moving ramp.

### KI09f (`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=transit_commute`)
- **C1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.
- **C2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.
- **T1:** The red board passes the dock sooner.
- **T2:** The blue board passes the dock sooner.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) testing forward vs. backward rolling on a cruising barge.

### KI09g (`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI09e` | `setting=warehouse_factory_shipping`)
- **C1:** Both bots roll equally on a moving ramp. The violet bot opposes it while the crimson bot goes with it.
- **C2:** Both bots roll equally on a moving ramp. The crimson bot opposes it while the violet bot goes with it.
- **T1:** The crimson bot crosses the room faster.
- **T2:** The violet bot crosses the room faster.
- **Notes:** 20w / 20w; 7w / 7w. Strict mention-order twin of `KI09e`, preserving every word while naming the faster bot second.

### KI09h (`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI09a` | `setting=transit_commute`)
- **C1:** Maya strides swiftly over a gently moving airport walkway with its travel direction.
- **C2:** Maya strides swiftly over a gently moving airport walkway opposite its travel direction.
- **T1:** Maya moves past the wall signs rapidly.
- **T2:** Maya moves past the wall signs gradually.
- **Notes:** 13w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI09a`, holding targets fixed.

### KI09i (`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=KI09f` | `setting=transit_commute`)
- **C1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.
- **C2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.
- **T1:** The blue board passes the dock later.
- **T2:** The red board passes the dock later.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI09f`, holding contexts fixed and querying the slower board.

### Sub-scenario 3.2: `canceling_platform_motion_in_place` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Moving backward at the same pace a treadmill, walkway, escalator, or belt moves forward cancels the platform's motion and keeps a traveler beside a fixed wall mark, whereas standing still carries them along with the platform.*

### KI10a (`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.
- **C2:** Eli stands stiffly on a running gym treadmill with its backward moving track.
- **T1:** Eli stays level beside the gym wall.
- **T2:** Eli gets carried toward the rear edge.
- **Notes:** 14w / 13w; 7w / 7w. Gym baseline contrasting canceling treadmill motion vs. standing still.

### KI10b (`canceling_platform_motion_in_place` | `escalator_up_offset_vs_ride_down` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Nora climbs upward on a descending escalator at the steps' exact downward rate.
- **C2:** Nora rides passively on one moving step of a descending escalator.
- **T1:** Nora remains beside the same glass post.
- **T2:** Nora descends smoothly toward the lobby.
- **Notes:** 13w / 11w; 7w / 6w. Transit baseline contrasting climbing at a descending escalator's rate vs. riding passively.

### KI10c (`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.
- **C2:** A wheeled robot rests still on a gliding conveyor with locked wheels.
- **T1:** One ceiling lamp stays right above it.
- **T2:** The sorting chute draws nearer every second.
- **Notes:** 12w / 12w; 7w / 7w. Warehouse baseline contrasting reverse-canceling motion vs. riding along on a conveyor.

### KI10d (`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Sam pulls a runner rug smoothly back while a hamster walks ahead at the rug's rate.
- **C2:** Sam pulls a runner rug smoothly back while a hamster sits motionless on the cloth.
- **T1:** The sofa leg stays right beside it.
- **T2:** The open doorway slides steadily closer.
- **Notes:** 16w / 15w; 7w / 6w. Household baseline contrasting walking ahead at a pulled rug's rate vs. sitting still.

### KI10e (`canceling_platform_motion_in_place` | `wagons_cancel_vs_sit_carousel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=transit_commute`)
- **C1:** On a moving baggage belt, the green wagon rolls back at belt speed while the yellow wagon sits still.
- **C2:** On a moving baggage belt, the yellow wagon rolls back at belt speed while the green wagon sits still.
- **T1:** The green wagon stays beside the wall post.
- **T2:** The yellow wagon stays beside the wall post.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) testing canceling baggage-belt motion vs. sitting still.

### KI10f (`canceling_platform_motion_in_place` | `bots_cancel_vs_idle_line_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Two bots ride a factory line. The dotted bot drives back at line speed while the plain bot stands idle.
- **C2:** Two bots ride a factory line. The plain bot drives back at line speed while the dotted bot stands idle.
- **T1:** The plain bot gets carried toward the dock.
- **T2:** The dotted bot gets carried toward the dock.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) querying the idle bot carried along by the factory line.

### KI10g (`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | `action_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KI10d` | `setting=household_yard_everyday`)
- **C1:** A runner rug is pulled smoothly back by Sam while a hamster walks ahead at the rug's rate.
- **C2:** A runner rug is pulled smoothly back by Sam while a hamster sits motionless on the cloth.
- **T1:** The sofa leg stays right beside it.
- **T2:** The open doorway slides steadily closer.
- **Notes:** 18w / 17w; 7w / 6w. Matched passive-voice twin of `KI10d`, holding targets fixed.

### KI10h (`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI10a` | `setting=sports_track_recreation`)
- **C1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.
- **C2:** Eli stands stiffly on a running gym treadmill with its backward moving track.
- **T1:** Eli holds one spot beside the wall.
- **T2:** Eli drifts away toward the far end.
- **Notes:** 14w / 13w; 7w / 7w. Matched target-synonym twin of `KI10a`, holding contexts fixed.

### KI10i (`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI10c` | `setting=warehouse_factory_shipping`)
- **C1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.
- **C2:** A wheeled robot rests still on a gliding conveyor with locked wheels.
- **T1:** It does not drift toward the chute.
- **T2:** It does not stay under one lamp.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `KI10c`, holding negation-free contexts fixed.

### Sub-scenario 3.3: `same_direction_vs_opposite_passing` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Two movers traveling the same way at equal speed stay level and appear still to each other, whereas two movers heading in opposite directions pass swiftly.*

### KI11a (`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Sam pedals just as fast beside a city streetcar heading the same direction.
- **C2:** Sam pedals just as fast beside a city streetcar heading the opposite direction.
- **T1:** Sam stays even with one side window.
- **T2:** Sam sweeps past every side window swiftly.
- **Notes:** 13w / 13w; 7w / 7w. Street baseline contrasting equal-speed same-direction vs. opposite-direction passing.

### KI11b (`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Two sprinters run equally briskly in neighboring lanes going one way together.
- **C2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.
- **T1:** They hold shoulder to shoulder down the track.
- **T2:** They flash past each other in a blink.
- **Notes:** 12w / 11w; 8w / 8w. Track baseline contrasting side-by-side equal rate vs. opposite-direction passing.

### KI11c (`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Two harbor ferries cruise equally swiftly along parallel buoys heading one way.
- **C2:** Two harbor ferries cruise equally swiftly along parallel buoys heading opposite ways.
- **T1:** Each cabin window stays aligned across water.
- **T2:** Both hulls zip past each other rapidly.
- **Notes:** 12w / 12w; 7w / 7w. Harbor baseline contrasting equal-speed parallel ferries going the same vs. opposite ways.

### KI11d (`same_direction_vs_opposite_passing` | `skaters_same_vs_toward_park_lanes` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Two roller skaters glide equally swiftly down parallel paths heading one way together.
- **C2:** Two roller skaters glide equally swiftly down parallel paths heading directly toward each other.
- **T1:** Both skaters remain abreast along the path.
- **T2:** Both skaters cross paths in an instant.
- **Notes:** 13w / 14w; 7w / 7w. Park-lane baseline holding verbs fixed across equal-speed same-way glide vs. head-on passing.

### KI11e (`same_direction_vs_opposite_passing` | `kayaks_keep_pace_vs_toward_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Maya rows across calm water. The tan kayak keeps pace beside her while the pink kayak rows toward her.
- **C2:** Maya rows across calm water. The pink kayak keeps pace beside her while the tan kayak rows toward her.
- **T1:** The pink kayak flashes past Maya rapidly.
- **T2:** The tan kayak flashes past Maya rapidly.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) querying the opposing kayak passing rapidly.

### KI11f (`same_direction_vs_opposite_passing` | `cyclists_keep_pace_vs_toward_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Eli skates steadily down a boardwalk. The crimson cyclist keeps pace alongside while the violet cyclist pedals toward him.
- **C2:** Eli skates steadily down a boardwalk. The violet cyclist keeps pace alongside while the crimson cyclist pedals toward him.
- **T1:** Eli keeps the crimson cyclist right beside him.
- **T2:** Eli keeps the violet cyclist right beside him.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing which cyclist stays abreast of a skater.

### KI11g (`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI11a` | `setting=street_cycling_paths`)
- **C1:** Sam cycles equally swiftly alongside a city streetcar moving the same way.
- **C2:** Sam cycles equally swiftly alongside a city streetcar moving the opposite way.
- **T1:** Sam stays even with one side window.
- **T2:** Sam sweeps past every side window swiftly.
- **Notes:** 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI11a`, holding targets fixed.

### KI11h (`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | `direction_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI11b` | `setting=sports_track_recreation`)
- **C1:** Two sprinters run equally briskly in neighboring lanes going one way together.
- **C2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.
- **T1:** They do not flash past each other.
- **T2:** They do not hold side by side.
- **Notes:** 12w / 11w; 7w / 7w. Matched negated-target twin of `KI11b`, holding negation-free contexts fixed.

### KI11i (`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | `direction_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KI11c` | `setting=transit_commute`)
- **C1:** Two harbor ferries cruised equally swiftly along parallel buoys heading one way.
- **C2:** Two harbor ferries cruised equally swiftly along parallel buoys heading opposite ways.
- **T1:** Each cabin window stayed aligned across water.
- **T2:** Both hulls zipped past each other rapidly.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense twin of `KI11c`.

### Sub-scenario 3.4: `reverse_relative_motion_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Inferring a platform's direction, a mover's direction on a moving platform, or whether neighboring movers head the same way or opposite ways from observed ground progress or relative passing.*

### KI12a (`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.
- **C2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.
- **T1:** Both trains travel in the same direction.
- **T2:** The trains travel in opposite directions.
- **Notes:** 16w / 16w; 7w / 6w. Transit reverse diagnostic inferring same vs. opposite travel direction at equal speed.

### KI12b (`reverse_relative_motion_inference` | `treadmill_level_vs_drift_infer_rate` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Maya jogs forward on a running treadmill and remains right beside the side window.
- **C2:** Maya jogs forward on a running treadmill and drifts steadily toward the rear roller.
- **T1:** Maya matches the moving track's speed.
- **T2:** Maya runs slower than the moving track.
- **Notes:** 14w / 14w; 6w / 7w. Gym reverse diagnostic inferring jogger-vs.-track speed from stationary vs. rearward drift.

### KI12c (`reverse_relative_motion_inference` | `cyclists_abreast_vs_cross_infer_heading` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Two cyclists ride equally swiftly in adjacent lanes and stay abreast past three blocks.
- **C2:** Two cyclists ride equally swiftly in adjacent lanes and flash past each other instantly.
- **T1:** Both cyclists ride the same way.
- **T2:** Both cyclists ride opposite ways.
- **Notes:** 14w / 14w; 6w / 5w. Street reverse diagnostic inferring same vs. opposite cycling heading from passing speed.

### KI12d (`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Sam walks briskly on a gently moving walkway and sweeps past the pillar signs rapidly.
- **C2:** Sam walks briskly on a gently moving walkway and inches past the pillar signs gradually.
- **T1:** The walkway glides along Sam's path.
- **T2:** The walkway glides against Sam's path.
- **Notes:** 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring walkway travel direction from brisk walker's ground speed.

### KI12e (`reverse_relative_motion_inference` | `puppy_rug_frame_infer_pull_dir` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A puppy trots forward on a pulled hallway rug and stays level with the doorframe.
- **C2:** A puppy trots forward on a pulled hallway rug and shoots swiftly past the doorframe.
- **T1:** The rug slides opposite the puppy's path.
- **T2:** The rug slides along the puppy's path.
- **Notes:** 15w / 15w; 7w / 7w. Household reverse diagnostic inferring rug pull direction from puppy's progress past doorframe.

### KI12f (`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Two carts ride a forward conveyor. The maroon cart stays by a wall mark while the navy cart zooms past.
- **C2:** Two carts ride a forward conveyor. The navy cart stays by a wall mark while the maroon cart zooms past.
- **T1:** The maroon cart drives backward against it.
- **T2:** The navy cart drives backward against it.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring backward driving from staying by a wall mark.

### KI12g (`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.
- **C2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.
- **T1:** The yellow scull travels opposite Leo's course.
- **T2:** The green scull travels opposite Leo's course.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag reverse swap (`green` ↔ `yellow`) inferring opposite heading at equal speed.

### KI12h (`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI12f` | `setting=warehouse_factory_shipping`)
- **C1:** Two carts ride a forward conveyor. The navy cart zooms past while the maroon cart stays by a wall mark.
- **C2:** Two carts ride a forward conveyor. The maroon cart zooms past while the navy cart stays by a wall mark.
- **T1:** The maroon cart drives backward against it.
- **T2:** The navy cart drives backward against it.
- **Notes:** 20w / 20w; 7w / 7w. Strict mention-order twin of `KI12f`, preserving every word while naming the reversing cart second.

### KI12i (`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI12a` | `setting=transit_commute`)
- **C1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.
- **C2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.
- **T1:** Both trains move the same way.
- **T2:** The trains move opposing ways.
- **Notes:** 16w / 16w; 6w / 5w. Matched target-synonym twin of `KI12a`, holding contexts fixed.

### KI12j (`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=KI12g` | `setting=sports_track_recreation`)
- **C1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.
- **C2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.
- **T1:** The green scull follows Leo's own course.
- **T2:** The yellow scull follows Leo's own course.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI12g`, holding contexts fixed and querying the same-course scull.

### KI12k (`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KI12d` | `setting=transit_commute`)
- **C1:** Sam walked briskly on a gently moving walkway and swept past the pillar signs rapidly.
- **C2:** Sam walked briskly on a gently moving walkway and inched past the pillar signs gradually.
- **T1:** The walkway glided along Sam's path.
- **T2:** The walkway glided against Sam's path.
- **Notes:** 15w / 15w; 6w / 6w. Matched past-tense twin of `KI12d`.

---

## Skill 4: `motion_inheritance_and_moving_release` (`KI13a–KI16k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands that objects carried by a moving vehicle, animal, platform, or person inherit the carrier's horizontal motion—compact items tossed straight up inside a smoothly cruising enclosed cabin land back at the release point, sudden braking or surging during airtime shifts the landing spot ahead or behind, and items dropped or stepped off onto stationary ground carry forward along the travel path.*

### Sub-scenario 4.1: `cabin_toss_steady_vs_speed_change` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Inside a smoothly moving enclosed cabin or steady stride, a compact item tossed straight up lands back in the hand; if the carrier abruptly brakes or surges during airtime, it lands ahead of or behind the hand.*

### KI13a (`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Maya tosses a brass coin straight up while her closed ferry glides smoothly onward.
- **C2:** Maya tosses a brass coin straight up just as her closed ferry brakes sharply.
- **T1:** The coin falls back into her open hand.
- **T2:** The coin lands in front of her hand.
- **Notes:** 14w / 14w; 8w / 8w. Transit baseline contrasting smooth ferry cruise vs. abrupt braking during a coin toss.

### KI13b (`cabin_toss_steady_vs_speed_change` | `sleeper_car_steady_vs_surge_acorn` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Leo flicks an acorn straight up inside a closed sleeper car cruising evenly.
- **C2:** Leo flicks an acorn straight up just as his closed sleeper car surges rapidly.
- **T1:** The acorn drops cleanly onto his palm.
- **T2:** The acorn falls behind his shoulder.
- **Notes:** 13w / 14w; 7w / 6w. Transit baseline contrasting steady railcar cruise vs. abrupt forward surge during a toss.

### KI13c (`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Nora flips a firm grape straight up while walking steadily down her quiet hallway.
- **C2:** Nora flips a firm grape straight up and stops dead right after releasing it.
- **T1:** The grape drops back into her fingers.
- **T2:** The grape hits the rug in front.
- **Notes:** 14w / 14w; 7w / 7w. Non-vehicle household baseline testing motion inheritance during steady walking vs. abrupt halt.

### KI13d (`cabin_toss_steady_vs_speed_change` | `skater_walnut_glide_vs_scrape_passive` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** A small walnut is tossed straight upward by a skater coasting smoothly across ice.
- **C2:** A small walnut is tossed straight upward by a skater braking abruptly across ice.
- **T1:** The walnut lands back inside his glove.
- **T2:** The walnut hits ice ahead of his skates.
- **Notes:** 14w / 14w; 7w / 8w. Passive recreation baseline testing smooth ice glide vs. abrupt blade braking during a toss.

### KI13e (`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** As riders toss keys up in two vans, the brown van brakes sharply while the gray van surges forward.
- **C2:** As riders toss keys up in two vans, the gray van brakes sharply while the brown van surges forward.
- **T1:** The key in the brown van lands ahead.
- **T2:** The key in the gray van lands ahead.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) contrasting braking vs. surging vans during key tosses.

### KI13f (`cabin_toss_steady_vs_speed_change` | `railcars_steady_vs_surge_pebble_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Clerks toss dense pebbles up in two rolling railcars. The white railcar cruises evenly while the black railcar surges ahead.
- **C2:** Clerks toss dense pebbles up in two rolling railcars. The black railcar cruises evenly while the white railcar surges ahead.
- **T1:** The black railcar's pebble lands behind.
- **T2:** The white railcar's pebble lands behind.
- **Notes:** 20w / 20w; 6w / 6w. Exact word-bag swap (`white` ↔ `black` on railcars) querying the surging railcar's rearward landing.

### KI13g (`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI13e` | `setting=street_cycling_paths`)
- **C1:** As riders toss keys up in two vans, the gray van surges forward while the brown van brakes sharply.
- **C2:** As riders toss keys up in two vans, the brown van surges forward while the gray van brakes sharply.
- **T1:** The key in the brown van lands ahead.
- **T2:** The key in the gray van lands ahead.
- **Notes:** 19w / 19w; 8w / 8w. Strict mention-order twin of `KI13e`, preserving every word while naming the braking van second.

### KI13h (`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | `action_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KI13a` | `setting=transit_commute`)
- **C1:** A brass coin is tossed straight up by Maya while her closed ferry glides smoothly onward.
- **C2:** A brass coin is tossed straight up by Maya just as her closed ferry brakes sharply.
- **T1:** The coin falls back into her open hand.
- **T2:** The coin lands in front of her hand.
- **Notes:** 16w / 16w; 8w / 8w. Matched passive-voice twin of `KI13a`, holding targets fixed.

### KI13i (`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI13c` | `setting=household_yard_everyday`)
- **C1:** Nora tosses a firm grape straight upward while striding evenly down her quiet hallway.
- **C2:** Nora tosses a firm grape straight upward and halts abruptly right after releasing it.
- **T1:** The grape drops back into her fingers.
- **T2:** The grape hits the rug in front.
- **Notes:** 14w / 14w; 7w / 7w. Matched synonym-predicate twin of `KI13c`, holding targets fixed.

### Sub-scenario 4.2: `moving_drop_onto_stationary_ground` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A compact dense item dropped from a moving person, animal, or carrier right above a ground mark carries forward and lands past the mark, whereas dropping from a stopped state lands straight on the mark.*

### KI14a (`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Eli glides swiftly along a low zip line and drops a beanbag over a ring.
- **C2:** Eli hangs completely still on a low zip line and drops a beanbag over a ring.
- **T1:** The beanbag hits grass past the ring.
- **T2:** The beanbag hits grass inside the ring.
- **Notes:** 15w / 16w; 7w / 7w. Recreation baseline contrasting gliding vs. stationary low zip-line beanbag release.

### KI14b (`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Nora drops a dense apple right over a trail marker from a trotting horse.
- **C2:** Nora drops a dense apple right over a trail marker from a halted horse.
- **T1:** Dirt past the marker catches the apple.
- **T2:** Dirt at the marker catches the apple.
- **Notes:** 14w / 14w; 7w / 7w. Ridden-animal baseline contrasting trotting vs. halted horse release over a trail marker.

### KI14c (`moving_drop_onto_stationary_ground` | `crow_flying_vs_perched_acorn_drop` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A swiftly flying crow at branch height drops an acorn directly above a garden bench.
- **C2:** A still perched crow at branch height drops an acorn directly above a garden bench.
- **T1:** The acorn lands on grass beyond the bench.
- **T2:** The acorn strikes right onto the bench.
- **Notes:** 15w / 15w; 8w / 7w. Flying-bird baseline contrasting level flight vs. perched release at equal height.

### KI14d (`moving_drop_onto_stationary_ground` | `jogger_early_vs_overhead_bucket_drop` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_track_recreation`)
- **C1:** Sam jogs briskly toward a floor bucket and releases a chalk block just before the rim.
- **C2:** Sam jogs briskly toward a floor bucket and releases a chalk block right above the rim.
- **T1:** The block arcs neatly into the bucket.
- **T2:** The block sails well past the bucket.
- **Notes:** 16w / 16w; 7w / 7w. Everyday jogger baseline holding verbs fixed across early vs. overhead release.

### KI14e (`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.
- **C2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.
- **T1:** The parcel from the purple bike overshoots its mat.
- **T2:** The parcel from the teal bike overshoots its mat.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing parcel overshoot from a rolling vs. stopped bike.

### KI14f (`moving_drop_onto_stationary_ground` | `dogs_trotting_vs_still_stick_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** Over sidewalk cracks, two dogs drop heavy sticks. The striped dog trots briskly while the spotted dog stands still.
- **C2:** Over sidewalk cracks, two dogs drop heavy sticks. The spotted dog trots briskly while the striped dog stands still.
- **T1:** The striped dog's stick lands past its crack.
- **T2:** The spotted dog's stick lands past its crack.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) testing forward carry of a stick dropped by a trotting dog.

### KI14g (`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KI14a` | `setting=sports_track_recreation`)
- **C1:** Eli zips briskly along a low zip line and releases a beanbag over a ring.
- **C2:** Eli pauses motionless on a low zip line and releases a beanbag over a ring.
- **T1:** The beanbag hits grass past the ring.
- **T2:** The beanbag hits grass inside the ring.
- **Notes:** 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `KI14a`, holding targets fixed.

### KI14h (`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI14b` | `setting=household_yard_everyday`)
- **C1:** Nora drops a dense apple right over a trail marker from a trotting horse.
- **C2:** Nora drops a dense apple right over a trail marker from a halted horse.
- **T1:** The apple lands beyond the trail marker.
- **T2:** The apple lands right on the marker.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI14b`, holding contexts fixed.

### KI14i (`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=KI14e` | `setting=street_cycling_paths`)
- **C1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.
- **C2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.
- **T1:** The parcel from the teal bike hits its mat.
- **T2:** The parcel from the purple bike hits its mat.
- **Notes:** 19w / 19w; 9w / 9w. Matched converse-polarity twin of `KI14e`, holding contexts fixed and querying the stopped bike's parcel.

### Sub-scenario 4.3: `stepping_or_throwing_from_moving_carrier` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Stepping or hopping off a moving carrier onto stationary ground carries the person forward along the travel path, and throwing forward from a moving carrier produces greater ground speed than throwing backward with equal effort.*

### KI15a (`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.
- **C2:** Nora steps off a parked porch wagon onto the grass on both feet.
- **T1:** Nora stumbles forward along the wagon's path.
- **T2:** Nora lands steadily in one spot.
- **Notes:** 14w / 13w; 7w / 6w. Yard baseline contrasting stepping off a rolling vs. parked porch wagon.

### KI15b (`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** Leo hops off a briskly coasting skateboard onto the lawn with stiff knees.
- **C2:** Leo hops off a halted skateboard onto the lawn with stiff knees.
- **T1:** Forward motion carries Leo several quick steps.
- **T2:** Steady balance roots Leo where he lands.
- **Notes:** 13w / 12w; 7w / 7w. Street baseline contrasting hopping off a coasting vs. halted skateboard.

### KI15c (`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.
- **C2:** Maya steps straight off a stopped walkway onto fixed floor tile.
- **T1:** She pitches ahead over the tile.
- **T2:** She stays steady right beside the edge.
- **Notes:** 12w / 11w; 6w / 7w. Transit baseline contrasting stepping off a moving vs. stopped walkway onto fixed floor.

### KI15d (`stepping_or_throwing_from_moving_carrier` | `dolly_rolling_vs_parked_dismount` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** Sam jumps down off a slowly rolling loading dolly onto smooth concrete.
- **C2:** Sam jumps down off a parked loading dolly onto smooth concrete.
- **T1:** Sam lurches ahead along the concrete aisle.
- **T2:** Sam holds steady on one concrete square.
- **Notes:** 12w / 11w; 7w / 7w. Warehouse baseline contrasting stepping down from a rolling vs. parked loading dolly.

### KI15e (`stepping_or_throwing_from_moving_carrier` | `flatbed_forward_vs_backward_throw_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** From a rolling flatbed, two kids throw equally hard. The dotted ball flies forward while the plain ball flies backward.
- **C2:** From a rolling flatbed, two kids throw equally hard. The plain ball flies forward while the dotted ball flies backward.
- **T1:** The dotted ball moves faster over the ground.
- **T2:** The plain ball moves faster over the ground.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) comparing equal-effort forward vs. backward throws from a moving flatbed.

### KI15f (`stepping_or_throwing_from_moving_carrier` | `rickshaw_forward_vs_back_ring_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=street_cycling_paths`)
- **C1:** From a rolling rickshaw, friends toss rings equally hard. The red ring flies forward while the blue ring flies back.
- **C2:** From a rolling rickshaw, friends toss rings equally hard. The blue ring flies forward while the red ring flies back.
- **T1:** The blue ring moves more slowly over asphalt.
- **T2:** The red ring moves more slowly over asphalt.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower ground speed of the backward-tossed ring.

### KI15g (`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI15a` | `setting=household_yard_everyday`)
- **C1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.
- **C2:** Nora steps off a parked porch wagon onto the grass on both feet.
- **T1:** Nora does not land steadily in place.
- **T2:** Nora does not stumble ahead off balance.
- **Notes:** 14w / 13w; 7w / 7w. Matched negated-target twin of `KI15a`, holding negation-free contexts fixed.

### KI15h (`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=KI15c` | `setting=transit_commute`)
- **C1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.
- **C2:** Maya steps straight off a stopped walkway onto fixed floor tile.
- **T1:** She does not stay steady at the edge.
- **T2:** She does not pitch ahead over tile.
- **Notes:** 12w / 11w; 8w / 7w. Matched negated-target twin of `KI15c`, holding negation-free contexts fixed.

### KI15i (`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KI15b` | `setting=street_cycling_paths`)
- **C1:** Leo hopped off a briskly coasting skateboard onto the lawn with stiff knees.
- **C2:** Leo hopped off a halted skateboard onto the lawn with stiff knees.
- **T1:** Forward motion carried Leo several quick steps.
- **T2:** Steady balance rooted Leo where he landed.
- **Notes:** 13w / 12w; 7w / 7w. Matched past-tense twin of `KI15b`.

### Sub-scenario 4.4: `reverse_motion_inheritance_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Inferring whether a carrier, animal, or person kept steady speed vs. braked/surged, or was moving forward vs. standing still, from where a dropped or tossed compact object landed.*

### KI16a (`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=transit_commute`)
- **C1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.
- **C2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.
- **T1:** The subway glides at a steady rate.
- **T2:** The subway hits its brakes during flight.
- **Notes:** 18w / 18w; 7w / 7w. Transit reverse diagnostic inferring steady cruise vs. braking from airborne key landing.

### KI16b (`reverse_motion_inheritance_inference` | `hallway_coin_palm_vs_behind_infer_stride` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** Maya flips a coin straight up while walking inside and catches it cleanly in her palm.
- **C2:** Maya flips a coin straight up while walking inside and watches it drop behind her heel.
- **T1:** One steady stride guides Maya forward.
- **T2:** A sudden speedup quickens Maya's stride.
- **Notes:** 16w / 16w; 6w / 6w. Household reverse diagnostic inferring steady walk vs. sudden speedup from coin landing.

### KI16c (`reverse_motion_inheritance_inference` | `courier_parcel_past_vs_mat_infer_bike` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=street_cycling_paths`)
- **C1:** A courier lets go right above a porch mat and the heavy parcel strikes past the mat.
- **C2:** A courier lets go right above a porch mat and the heavy parcel lands squarely on it.
- **T1:** A coasting bike carries the courier forward.
- **T2:** A parked curb stop holds the courier still.
- **Notes:** 17w / 17w; 7w / 8w. Street reverse diagnostic inferring rolling bike vs. stationary wait from parcel landing.

### KI16d (`reverse_motion_inheritance_inference` | `crow_acorn_past_vs_bench_infer_flight` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_yard_everyday`)
- **C1:** A crow drops an acorn directly above a bench and it hits grass well past the wood.
- **C2:** A crow drops an acorn directly above a bench and it strikes squarely onto the wood.
- **T1:** Swift flight carries the crow overhead.
- **T2:** A still branch holds the crow in place.
- **Notes:** 17w / 16w; 6w / 8w. Animal reverse diagnostic inferring bird flight vs. stationary perch from acorn impact spot.

### KI16e (`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=warehouse_factory_shipping`)
- **C1:** Eli steps down off a loading dolly onto concrete and stumbles ahead several hasty paces.
- **C2:** Eli steps down off a loading dolly onto concrete and plants both boots cleanly in place.
- **T1:** The dolly still rolls forward.
- **T2:** The dolly stands completely parked.
- **Notes:** 15w / 16w; 5w / 5w. Warehouse reverse diagnostic inferring rolling vs. parked dolly from dismount stumble.

### KI16f (`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=sports_track_recreation`)
- **C1:** Over floor hoops, runners drop beanbags. The white bag lands past its hoop while the black bag lands inside.
- **C2:** Over floor hoops, runners drop beanbags. The black bag lands past its hoop while the white bag lands inside.
- **T1:** The runner dropping the white bag is jogging ahead.
- **T2:** The runner dropping the black bag is jogging ahead.
- **Notes:** 19w / 19w; 9w / 9w. Exact word-bag reverse swap (`white` ↔ `black` on beanbags) inferring moving runner from beanbag overshoot.

### KI16g (`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=warehouse_factory_shipping`)
- **C1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.
- **C2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.
- **T1:** The boxcar carrying the dotted bolt surges ahead.
- **T2:** The boxcar carrying the plain bolt surges ahead.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring forward surge from rearward bolt landing.

### KI16h (`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=KI16f` | `setting=sports_track_recreation`)
- **C1:** Over floor hoops, runners drop beanbags. The black bag lands inside while the white bag lands past its hoop.
- **C2:** Over floor hoops, runners drop beanbags. The white bag lands inside while the black bag lands past its hoop.
- **T1:** The runner dropping the white bag is jogging ahead.
- **T2:** The runner dropping the black bag is jogging ahead.
- **Notes:** 19w / 19w; 9w / 9w. Strict mention-order twin of `KI16f`, preserving every word while naming the overshooting bag second.

### KI16i (`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=KI16a` | `setting=transit_commute`)
- **C1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.
- **C2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.
- **T1:** The subway keeps an even speed.
- **T2:** The subway slows sharply in midair.
- **Notes:** 18w / 18w; 6w / 6w. Matched target-synonym twin of `KI16a`, holding contexts fixed.

### KI16j (`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=KI16g` | `setting=warehouse_factory_shipping`)
- **C1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.
- **C2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.
- **T1:** The boxcar carrying the plain bolt brakes hard.
- **T2:** The boxcar carrying the dotted bolt brakes hard.
- **Notes:** 20w / 20w; 8w / 8w. Matched converse-polarity twin of `KI16g`, holding contexts fixed and querying the braking boxcar.

### KI16k (`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KI16e` | `setting=warehouse_factory_shipping`)
- **C1:** Eli stepped down off a loading dolly onto concrete and stumbled ahead several hasty paces.
- **C2:** Eli stepped down off a loading dolly onto concrete and planted both boots cleanly in place.
- **T1:** The dolly still rolled forward.
- **T2:** The dolly stood completely parked.
- **Notes:** 15w / 16w; 5w / 5w. Matched past-tense twin of `KI16e`.

---

## Skill 5: `kinematics_and_inertial_frames_dissociation` (`KI17a–KI20k`, 4 sub-scenarios, 43 pairs)

*Plain definition: Tests whether the model relies on true kinematic and inertial-frame principles rather than shallow surface cues—separating steady travel speed from mover size, abrupt braking from high steady speed, relative approach direction from raw individual speed, and inherited carrier speed from dropped-object weight.*

### Sub-scenario 5.1: `speed_vs_size_arrival` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Reaching an equal destination first depends on steady travel speed, not the mover's size—defeating the `bigger → arrives first` shortcut.*

### KI17a (`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `setting=household_yard_everyday` | `matched=KI17b` | `grid=KI17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Leaving together for the porch, the huge brown dog sprints while the tiny gray dog strolls.
- **C2:** Leaving together for the porch, the huge gray dog sprints while the tiny brown dog strolls.
- **T1:** The brown dog reaches the porch first.
- **T2:** The gray dog reaches the porch first.
- **Notes:** 16w / 16w; 7w / 7w. Aligned-cue core pair (`brown` ↔ `gray`) pairing huge size with sprinting vs. tiny size with strolling.

### KI17b (`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `setting=household_yard_everyday` | `matched=KI17a` | `grid=KI17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Leaving together for the porch, the tiny brown dog sprints while the huge gray dog strolls.
- **C2:** Leaving together for the porch, the tiny gray dog sprints while the huge brown dog strolls.
- **T1:** The brown dog reaches the porch first.
- **T2:** The gray dog reaches the porch first.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting-cue core twin of `KI17a` on identical targets; tiny sprinting dog beats huge strolling dog.

### KI17c (`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | `speed_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=street_cycling_paths`)
- **C1:** Along one straight road, Maya drives a compact buggy rapidly across town.
- **C2:** Along one straight road, Maya drives a giant freight rig sluggishly across town.
- **T1:** Her errand ends very quickly.
- **T2:** Her errand drags on endlessly.
- **Notes:** 12w / 13w; 5w / 5w. Active conflicting street baseline opposing compact rapid buggy against giant sluggish rig.

### KI17d (`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | `speed_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=sports_track_recreation`)
- **C1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.
- **C2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.
- **T1:** The landing pier draws near quickly.
- **T2:** Long minutes pass before the pier nears.
- **Notes:** 14w / 14w; 6w / 7w. Passive conflicting recreation baseline holding verb `piloted` fixed across small swift skiff vs. massive slow yacht.

### KI17e (`speed_vs_size_arrival` | `jack_vs_forklift_speed_size_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=warehouse_factory_shipping`)
- **C1:** Two loaders leave for the ramp together. A compact crimson jack zips swiftly while a bulky violet forklift creeps slowly.
- **C2:** Two loaders leave for the ramp together. A compact violet jack zips swiftly while a bulky crimson forklift creeps slowly.
- **T1:** The crimson jack reaches the ramp first.
- **T2:** The violet jack reaches the ramp first.
- **Notes:** 20w / 20w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing compact fast jack against bulky slow forklift.

### KI17f (`speed_vs_size_arrival` | `shuttle_vs_railcar_speed_size_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=transit_commute`)
- **C1:** Two vehicles depart one stop together. A small dotted shuttle glides briskly while a jumbo plain railcar crawls lazily.
- **C2:** Two vehicles depart one stop together. A small plain shuttle glides briskly while a jumbo dotted railcar crawls lazily.
- **T1:** The plain railcar pulls into the depot last.
- **T2:** The dotted railcar pulls into the depot last.
- **Notes:** 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (`dotted` ↔ `plain`) querying the slower jumbo railcar.

### KI17g (`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=KI17a, KI17h` | `setting=household_yard_everyday` | `grid=KI17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Leaving together for the porch, the tiny gray dog strolls while the huge brown dog sprints.
- **C2:** Leaving together for the porch, the tiny brown dog strolls while the huge gray dog sprints.
- **T1:** The brown dog reaches the porch first.
- **T2:** The gray dog reaches the porch first.
- **Notes:** 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17a` (aligned, faster dog second); completes 2×2 grid `KI17`.

### KI17h (`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=KI17b, KI17g` | `setting=household_yard_everyday` | `grid=KI17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Leaving together for the porch, the huge gray dog strolls while the tiny brown dog sprints.
- **C2:** Leaving together for the porch, the huge brown dog strolls while the tiny gray dog sprints.
- **T1:** The brown dog reaches the porch first.
- **T2:** The gray dog reaches the porch first.
- **Notes:** 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17b` (conflicting, faster dog second); completes 2×2 grid `KI17`.

### KI17i (`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | `speed_size_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=KI17c` | `setting=street_cycling_paths`)
- **C1:** Along one straight road, a compact buggy is driven rapidly across town by Maya.
- **C2:** Along one straight road, a giant freight rig is driven sluggishly across town by Maya.
- **T1:** Her errand ends very quickly.
- **T2:** Her errand drags on endlessly.
- **Notes:** 14w / 15w; 5w / 5w. Matched passive-voice twin of `KI17c`, holding targets fixed.

### KI17j (`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | `speed_size_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=KI17d` | `setting=sports_track_recreation`)
- **C1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.
- **C2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.
- **T1:** Long minutes do not pass before arrival.
- **T2:** The landing pier does not draw close.
- **Notes:** 14w / 14w; 7w / 7w. Matched negated-target twin of `KI17d`, holding negation-free contexts fixed.

### Sub-scenario 5.2: `speed_change_vs_steady_speed_lurch` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Unsecured items or riders lurch forward because a carrier abruptly brakes, not simply because it cruises fast—defeating the `fast steady ride → lurches forward` shortcut.*

### KI18a (`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `setting=transit_commute` | `matched=KI18b` | `grid=KI18` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** The fast purple tram brakes abruptly while the slow teal tram cruises steadily onward.
- **C2:** The fast teal tram brakes abruptly while the slow purple tram cruises steadily onward.
- **T1:** A standing rider in the purple tram lurches forward.
- **T2:** A standing rider in the teal tram lurches forward.
- **Notes:** 14w / 14w; 9w / 9w. Aligned-cue core pair (`purple` ↔ `teal`) pairing fast braking tram against slow steady tram.

### KI18b (`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `setting=transit_commute` | `matched=KI18a` | `grid=KI18` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** The slow purple tram brakes abruptly while the fast teal tram cruises steadily onward.
- **C2:** The slow teal tram brakes abruptly while the fast purple tram cruises steadily onward.
- **T1:** A standing rider in the purple tram lurches forward.
- **T2:** A standing rider in the teal tram lurches forward.
- **Notes:** 14w / 14w; 9w / 9w. Conflicting-cue core twin of `KI18a` on identical targets; slow braking tram causes lurch while fast steady tram does not.

### KI18c (`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=household_yard_everyday`)
- **C1:** Sam carries an open soup bowl slowly and stops dead in his tracks.
- **C2:** Sam carries an open soup bowl briskly at one smooth steady jog.
- **T1:** Hot broth sloshes over the front lip.
- **T2:** Calm broth stays level inside the bowl.
- **Notes:** 13w / 12w; 7w / 7w. Active conflicting household baseline opposing slow abrupt stop against brisk steady jog.

### KI18d (`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=street_cycling_paths`)
- **C1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.
- **C2:** A fast highway coach cruises along smoothly at one unvarying speed.
- **T1:** Loose luggage slides forward across the floor.
- **T2:** Loose luggage stays calm on the floor.
- **Notes:** 12w / 11w; 7w / 7w. Conflicting street baseline opposing slow braking jeep against fast steady coach.

### KI18e (`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=warehouse_factory_shipping`)
- **C1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.
- **C2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.
- **T1:** Wrenches slide ahead on the green flatbed.
- **T2:** Wrenches slide ahead on the yellow flatbed.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`green` ↔ `yellow`) opposing creeping abruptly-stopping flatbed against swift steady flatbed.

### KI18f (`speed_change_vs_steady_speed_lurch` | `sleds_gentle_halt_vs_swift_smooth_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=sports_track_recreation`)
- **C1:** Loose mittens rest on two sleds. The gentle striped sled halts abruptly while the swift spotted sled coasts smoothly.
- **C2:** Loose mittens rest on two sleds. The gentle spotted sled halts abruptly while the swift striped sled coasts smoothly.
- **T1:** Mittens stay still on the spotted sled.
- **T2:** Mittens stay still on the striped sled.
- **Notes:** 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`striped` ↔ `spotted`) querying undisturbed mittens on the swift smooth sled.

### KI18g (`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=KI18c` | `setting=household_yard_everyday`)
- **C1:** Sam holds an open soup bowl gently and halts abruptly in his tracks.
- **C2:** Sam holds an open soup bowl swiftly at one even steady trot.
- **T1:** Hot broth sloshes over the front lip.
- **T2:** Calm broth stays level inside the bowl.
- **Notes:** 13w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI18c`, holding targets fixed.

### KI18h (`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=KI18d` | `setting=street_cycling_paths`)
- **C1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.
- **C2:** A fast highway coach cruises along smoothly at one unvarying speed.
- **T1:** Unstrapped bags shift ahead over the deck.
- **T2:** Unstrapped bags rest still upon the deck.
- **Notes:** 12w / 11w; 7w / 7w. Matched target-synonym twin of `KI18d`, holding contexts fixed.

### KI18i (`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=KI18e` | `setting=warehouse_factory_shipping`)
- **C1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.
- **C2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.
- **T1:** Wrenches stay still on the yellow flatbed.
- **T2:** Wrenches stay still on the green flatbed.
- **Notes:** 18w / 18w; 7w / 7w. Matched converse-polarity twin of `KI18e`, holding contexts fixed and querying undisturbed wrenches.

### KI18j (`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=KI18a` | `setting=transit_commute` | `grid=KI18` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** The slow teal tram cruises steadily onward while the fast purple tram brakes abruptly.
- **C2:** The slow purple tram cruises steadily onward while the fast teal tram brakes abruptly.
- **T1:** A standing rider in the purple tram lurches forward.
- **T2:** A standing rider in the teal tram lurches forward.
- **Notes:** 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18a` (aligned, braking tram second); completes 2×2 grid `KI18`.

### KI18k (`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=KI18b` | `setting=transit_commute` | `grid=KI18` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** The fast teal tram cruises steadily onward while the slow purple tram brakes abruptly.
- **C2:** The fast purple tram cruises steadily onward while the slow teal tram brakes abruptly.
- **T1:** A standing rider in the purple tram lurches forward.
- **T2:** A standing rider in the teal tram lurches forward.
- **Notes:** 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18b` (conflicting, braking tram second); completes 2×2 grid `KI18`.

### Sub-scenario 5.3: `relative_direction_vs_individual_speed` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Closing the gap between two movers depends on heading toward each other, not raw individual speed—defeating the `faster individual speed → closes gap` shortcut.*

### KI19a (`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `setting=street_cycling_paths` | `matched=KI19b` | `grid=KI19` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Starting apart, the tan scooters zip toward each other while the pink scooters crawl ahead at one pace.
- **C2:** Starting apart, the pink scooters zip toward each other while the tan scooters crawl ahead at one pace.
- **T1:** The tan scooters close the gap between them.
- **T2:** The pink scooters close the gap between them.
- **Notes:** 18w / 18w; 8w / 8w. Aligned-cue core pair (`tan` ↔ `pink`) pairing fast opposing scooters against slow same-way scooters.

### KI19b (`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `setting=street_cycling_paths` | `matched=KI19a` | `grid=KI19` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Starting apart, the tan scooters crawl toward each other while the pink scooters zip ahead at one pace.
- **C2:** Starting apart, the pink scooters crawl toward each other while the tan scooters zip ahead at one pace.
- **T1:** The tan scooters close the gap between them.
- **T2:** The pink scooters close the gap between them.
- **Notes:** 18w / 18w; 8w / 8w. Conflicting-cue core twin of `KI19a` on identical targets; slow opposing scooters close gap while fast same-way scooters do not.

### KI19c (`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | `direction_speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=sports_track_recreation`)
- **C1:** Two distant skaters glide slowly straight toward each other across the rink.
- **C2:** Two distant skaters glide rapidly one way at equal rate across the rink.
- **T1:** Both skaters meet midway across the ice.
- **T2:** Wide ice stays open between both skaters.
- **Notes:** 12w / 13w; 7w / 7w. Conflicting recreation baseline holding verb `glide` fixed across slow approach vs. fast equal-rate same-way glide.

### KI19d (`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | `direction_speed_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=transit_commute`)
- **C1:** Two distant river barges move gently toward each other along one channel.
- **C2:** Two distant river barges move rapidly one way at equal speed along one channel.
- **T1:** Both hulls cross paths shortly.
- **T2:** Both hulls keep wide open water.
- **Notes:** 12w / 14w; 5w / 6w. Conflicting transit baseline holding verb `move` fixed across slow opposing barges vs. fast same-way barges.

### KI19e (`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=household_yard_everyday`)
- **C1:** Both pairs begin far apart across grass. White puppies toddle face to face while black puppies sprint ahead equally.
- **C2:** Both pairs begin far apart across grass. Black puppies toddle face to face while white puppies sprint ahead equally.
- **T1:** The white puppies meet along the lawn.
- **T2:** The black puppies meet along the lawn.
- **Notes:** 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`white` ↔ `black` on puppies) opposing slow approach against fast equal-pace sprinting.

### KI19f (`relative_direction_vs_individual_speed` | `trolleys_creep_toward_vs_race_same_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=warehouse_factory_shipping`)
- **C1:** Both pairs start apart. Red trolleys creep toward each other while blue trolleys race one way equally fast.
- **C2:** Both pairs start apart. Blue trolleys creep toward each other while red trolleys race one way equally fast.
- **T1:** The blue trolleys keep their wide spacing.
- **T2:** The red trolleys keep their wide spacing.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`red` ↔ `blue`) querying the fast same-way trolleys keeping their gap.

### KI19g (`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | `direction_speed_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=KI19c` | `setting=sports_track_recreation`)
- **C1:** Two distant skaters coast gently straight toward each other across the rink.
- **C2:** Two distant skaters coast swiftly one way at equal speed across the rink.
- **T1:** Both skaters meet midway across the ice.
- **T2:** Wide ice stays open between both skaters.
- **Notes:** 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI19c`, holding targets fixed.

### KI19h (`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | `direction_speed_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=KI19d` | `setting=transit_commute`)
- **C1:** Two distant river barges move gently toward each other along one channel.
- **C2:** Two distant river barges move rapidly one way at equal speed along one channel.
- **T1:** Both hulls do not stay far apart.
- **T2:** Both hulls do not cross paths soon.
- **Notes:** 12w / 14w; 7w / 7w. Matched negated-target twin of `KI19d`, holding negation-free contexts fixed.

### KI19i (`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=KI19e` | `setting=household_yard_everyday`)
- **C1:** Both pairs began far apart across grass. White puppies toddled face to face while black puppies sprinted ahead equally.
- **C2:** Both pairs began far apart across grass. Black puppies toddled face to face while white puppies sprinted ahead equally.
- **T1:** The white puppies met along the lawn.
- **T2:** The black puppies met along the lawn.
- **Notes:** 19w / 19w; 7w / 7w. Matched past-tense twin of `KI19e`.

### KI19j (`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=KI19a` | `setting=street_cycling_paths` | `grid=KI19` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Starting apart, the pink scooters crawl ahead at one pace while the tan scooters zip toward each other.
- **C2:** Starting apart, the tan scooters crawl ahead at one pace while the pink scooters zip toward each other.
- **T1:** The tan scooters close the gap between them.
- **T2:** The pink scooters close the gap between them.
- **Notes:** 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19a` (aligned, approaching scooters second); completes 2×2 grid `KI19`.

### KI19k (`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=KI19b` | `setting=street_cycling_paths` | `grid=KI19` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Starting apart, the pink scooters zip ahead at one pace while the tan scooters crawl toward each other.
- **C2:** Starting apart, the tan scooters zip ahead at one pace while the pink scooters crawl toward each other.
- **T1:** The tan scooters close the gap between them.
- **T2:** The pink scooters close the gap between them.
- **Notes:** 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19b` (conflicting, approaching scooters second); completes 2×2 grid `KI19`.

### Sub-scenario 5.4: `inherited_carrier_speed_vs_object_weight` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Over equal low drops in calm air, how far past its drop spot a compact dense object lands depends on its carrier's forward speed, not the object's weight—defeating the `heavier → lands farther ahead` shortcut.*

### KI20a (`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `setting=warehouse_factory_shipping` | `matched=KI20b` | `grid=KI20` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** At equal height, fast carts drop heavy maroon bolts while slow carts drop light navy bolts.
- **C2:** At equal height, fast carts drop heavy navy bolts while slow carts drop light maroon bolts.
- **T1:** The maroon bolts land farther ahead.
- **T2:** The navy bolts land farther ahead.
- **Notes:** 16w / 16w; 6w / 6w. Aligned-cue core pair (`maroon` ↔ `navy`) pairing fast cart + heavy bolts against slow cart + light bolts.

### KI20b (`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `setting=warehouse_factory_shipping` | `matched=KI20a` | `grid=KI20` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** At equal height, fast carts drop light maroon bolts while slow carts drop heavy navy bolts.
- **C2:** At equal height, fast carts drop light navy bolts while slow carts drop heavy maroon bolts.
- **T1:** The maroon bolts land farther ahead.
- **T2:** The navy bolts land farther ahead.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting-cue core twin of `KI20a` on identical targets; light bolts from fast carts outdistance heavy bolts from slow carts.

### KI20c (`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | `speed_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=sports_track_recreation`)
- **C1:** A swift track runner drops a tiny brass ring from waist level over chalk.
- **C2:** A slow park walker drops a hefty iron block from waist level over chalk.
- **T1:** The falling metal strikes well past chalk.
- **T2:** The falling metal strikes right near chalk.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting recreation baseline holding verb `drops` fixed across swift runner's tiny ring vs. slow walker's hefty block.

### KI20d (`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | `speed_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=street_cycling_paths`)
- **C1:** A brisk cyclist releases a light steel coin from low bar height over a line.
- **C2:** A slow rider releases a heavy lead sinker from low bar height over a line.
- **T1:** Forward carry takes the metal far beyond.
- **T2:** A brief fall leaves the metal close by.
- **Notes:** 15w / 15w; 7w / 8w. Conflicting street baseline holding verb `releases` fixed across brisk cyclist's light coin vs. slow rider's heavy sinker.

### KI20e (`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=sports_track_recreation`)
- **C1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.
- **C2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.
- **T1:** The brown stones fly farther past their drop.
- **T2:** The gray stones fly farther past their drop.
- **Notes:** 18w / 18w; 8w / 8w. Conflicting exact word-bag swap (`brown` ↔ `gray`) on ridden ponies dissociating inherited speed from stone weight.

### KI20f (`inherited_carrier_speed_vs_object_weight` | `cable_cars_brisk_light_vs_slow_heavy_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=transit_commute`)
- **C1:** At equal low clearance, brisk lifts drop light crimson washers while slow lifts drop heavy violet washers.
- **C2:** At equal low clearance, brisk lifts drop light violet washers while slow lifts drop heavy crimson washers.
- **T1:** The violet washers settle closer beneath release.
- **T2:** The crimson washers settle closer beneath release.
- **Notes:** 17w / 17w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) querying heavy washers from slow lifts landing closer.

### KI20g (`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | `speed_weight_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=KI20c` | `setting=sports_track_recreation`)
- **C1:** A swift track runner drops a tiny brass ring from waist level over chalk.
- **C2:** A slow park walker drops a hefty iron block from waist level over chalk.
- **T1:** The released piece hits far beyond chalk.
- **T2:** The released piece hits close beside chalk.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI20c`, holding contexts fixed.

### KI20h (`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=KI20e` | `setting=sports_track_recreation`)
- **C1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.
- **C2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.
- **T1:** The gray stones land closer to their drop.
- **T2:** The brown stones land closer to their drop.
- **Notes:** 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI20e`, holding contexts fixed and querying shorter carry.

### KI20i (`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | `speed_weight_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=KI20d` | `setting=street_cycling_paths`)
- **C1:** A brisk cyclist released a light steel coin from low bar height over a line.
- **C2:** A slow rider released a heavy lead sinker from low bar height over a line.
- **T1:** Forward carry took the metal far beyond.
- **T2:** A brief fall left the metal close by.
- **Notes:** 15w / 15w; 7w / 8w. Matched past-tense twin of `KI20d`.

### KI20j (`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=KI20a` | `setting=warehouse_factory_shipping` | `grid=KI20` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** At equal height, slow carts drop light navy bolts while fast carts drop heavy maroon bolts.
- **C2:** At equal height, slow carts drop light maroon bolts while fast carts drop heavy navy bolts.
- **T1:** The maroon bolts land farther ahead.
- **T2:** The navy bolts land farther ahead.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20a` (aligned, fast-cart bolts second); completes 2×2 grid `KI20`.

### KI20k (`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=KI20b` | `setting=warehouse_factory_shipping` | `grid=KI20` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** At equal height, slow carts drop heavy navy bolts while fast carts drop light maroon bolts.
- **C2:** At equal height, slow carts drop heavy maroon bolts while fast carts drop light navy bolts.
- **T1:** The maroon bolts land farther ahead.
- **T2:** The navy bolts land farther ahead.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20b` (conflicting, fast-cart bolts second); completes 2×2 grid `KI20`.
