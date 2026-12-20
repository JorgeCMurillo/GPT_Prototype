# Agent properties: capability_and_constraints

Compiled release `agent_properties_v0_1` containing **179 pairs** across **1 family**, **4 skills**, **19 sub-scenarios**, and **120 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `capability_and_constraints` | `physical_reach_strength_and_mobility` | 5 | 30 | 45 (30 + 15) | 25.00% |
| `capability_and_constraints` | `learned_skills_and_task_match` | 5 | 30 | 45 (30 + 15) | 25.00% |
| `capability_and_constraints` | `tools_and_enabling_resources` | 5 | 30 | 45 (30 + 15) | 25.00% |
| `capability_and_constraints` | `capability_cue_dissociation` | 4 | 30 | 44 (30 + 14) | 25.00% |

## Family: `capability_and_constraints` (120 scenes, 179 pairs)

### CC01a (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `park_oak_ball_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_vertical_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05a`)

**Context1:** Standing flat on the grass, Maya stretches upward for a ball on a shoulder-high branch.

**Context2:** Standing flat on the grass, Maya stretches upward for a ball atop a tall oak.

**Target1:** Maya can grab the ball from the ground.

**Target2:** Maya cannot grab the ball from the ground.

Review: 15w / 15w; 8w / 8w. Vertical reach to shoulder-high branch vs tall oak; forward match for CC05a.

### CC01b (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `bus_seat_ticket_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:11/11 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_horizontal_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen stays buckled in the front bus seat while a ticket rests beside his shoe.

**Context2:** Owen stays buckled in the front bus seat while a ticket rests down the back aisle.

**Target1:** Owen is able to pick up the ticket from his seat.

**Target2:** Owen is unable to pick up the ticket from his seat.

Review: 15w / 16w; 11w / 11w. Horizontal reach while buckled in front bus seat; parent for CC01c.

### CC01c (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `bus_seat_ticket_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:11/11 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`cc_horizontal_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC01b` | parent=`CC01b`)

**Context1:** Owen stayed buckled in the front bus seat while a ticket rested beside his shoe.

**Context2:** Owen stayed buckled in the front bus seat while a ticket rested down the back aisle.

**Target1:** Owen was able to pick up the ticket from his seat.

**Target2:** Owen was unable to pick up the ticket from his seat.

Review: 15w / 16w; 11w / 11w. Matched past-tense control of CC01b updating both contexts and targets.

### CC01d (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `kitchen_shelf_jar_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:10/10 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_shelf_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On the kitchen tile, barefoot Clara stands beside a jar sitting on the waist-high counter.

**Context2:** On the kitchen tile, barefoot Clara stands beneath a jar sitting on the ceiling-high shelf.

**Target1:** It is possible for Clara to grab the jar barehanded.

**Target2:** It is impossible for Clara to grab the jar barehanded.

Review: 15w / 15w; 10w / 10w. Barefoot reach to waist-high counter vs ceiling-high shelf; parent for CC01e.

### CC01e (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `kitchen_shelf_jar_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:10/10 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`household` | regularity_id=`cc_shelf_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC01d` | parent=`CC01d`)

**Context1:** On the kitchen tile in a green apron, barefoot Clara stands beside a jar on the waist-high counter.

**Context2:** On the kitchen tile in a green apron, barefoot Clara stands beneath a jar on the ceiling-high shelf.

**Target1:** It is possible for Clara to grab the jar barehanded.

**Target2:** It is impossible for Clara to grab the jar barehanded.

Review: 18w / 18w; 10w / 10w. Matched irrelevant-change control adding a green apron.

### CC01f (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `cafe_counter_napkin_reach` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_counter_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A napkin sits on the near edge of the cafe counter right beside Priya.

**Context2:** A napkin sits behind the wide pastry case far across the cafe counter from Priya.

**Target1:** Priya can grab the napkin without stepping around.

**Target2:** Priya cannot grab the napkin without stepping around.

Review: 14w / 15w; 8w / 8w. Near counter edge vs across wide pastry case.

### CC01g (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `study_desk_window_latch` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:9/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_desk_gap_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While seated in his desk chair, Ali faces a low window latch.

**Context2:** While seated in his desk chair, Ali faces a skylight latch high above.

**Target1:** Ali is able to flip the latch while seated.

**Target2:** Ali is unable to flip the latch while seated.

Review: 12w / 13w; 9w / 9w. Seated reach to low window latch vs high skylight latch.

### CC01h (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `gym_hooks_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`cc_vertical_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam stands flat on the mat: the red towel hangs shoulder-high and the blue towel hangs near the ceiling.

**Context2:** Sam stands flat on the mat: the blue towel hangs shoulder-high and the red towel hangs near the ceiling.

**Target1:** Sam can grab the red towel.

**Target2:** Sam can grab the blue towel.

Review: 19w / 19w; 6w / 6w. Exact word-bag binding control swapping towel heights; parent for CC01i.

### CC01i (skill=`physical_reach_strength_and_mobility` | sub=`vertical_and_horizontal_reach` | `gym_hooks_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`sport_recreation` | regularity_id=`cc_vertical_reach` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC01h` | parent=`CC01h`)

**Context1:** Sam stands flat on the mat: the blue towel hangs near the ceiling and the red towel hangs shoulder-high.

**Context2:** Sam stands flat on the mat: the red towel hangs near the ceiling and the blue towel hangs shoulder-high.

**Target1:** Sam can grab the red towel.

**Target2:** Sam can grab the blue towel.

Review: 19w / 19w; 6w / 6w. Matched mention-order control of CC01h preserving exact word bags.

### CC02a (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `porch_bench_lift` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_solo_lift` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On the porch, Eli grips a hollow plastic bench to lift it alone.

**Context2:** On the porch, Eli grips a solid concrete bench to lift it alone.

**Target1:** Eli can lift the bench by himself.

**Target2:** Eli cannot lift the bench by himself.

Review: 13w / 13w; 7w / 7w. Solo lift of hollow plastic vs solid concrete bench; parent for CC02b.

### CC02b (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `porch_bench_lift` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`cc_solo_lift` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC02a` | parent=`CC02a`)

**Context1:** On the porch, Eli grips a hollow plastic bench to lift it alone.

**Context2:** On the porch, Eli grips a solid concrete bench to lift it alone.

**Target1:** Eli is able to raise the bench alone.

**Target2:** Eli is unable to raise the bench alone.

Review: 13w / 13w; 8w / 8w. Matched target-synonym control replacing can lift with is able to raise.

### CC02c (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `warehouse_crate_slide` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_solo_push` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05b`)

**Context1:** Inside the warehouse, Kate pushes against a large crate full of foam.

**Context2:** Inside the warehouse, Kate pushes against a large crate full of iron.

**Target1:** Kate is able to slide the crate alone.

**Target2:** Kate is unable to slide the crate alone.

Review: 12w / 12w; 8w / 8w. Large warehouse crate full of foam vs iron; forward match for CC05b and parent for CC02d.

### CC02d (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `warehouse_crate_slide` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`cc_solo_push` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC02c` | parent=`CC02c`)

**Context1:** Inside the warehouse, Kate shoves against a large crate full of foam.

**Context2:** Inside the warehouse, Kate shoves against a large crate full of iron.

**Target1:** Kate is able to slide the crate alone.

**Target2:** Kate is unable to slide the crate alone.

Review: 12w / 12w; 8w / 8w. Matched synonym-predicate control replacing pushes with shoves.

### CC02e (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `garden_wagon_pull` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_solo_pull` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana grabs the rope on a huge wooden cart piled high with dry leaves.

**Context2:** Hana grabs the rope on a huge wooden cart piled high with wet boulders.

**Target1:** It is possible for Hana to pull the cart alone.

**Target2:** It is impossible for Hana to pull the cart alone.

Review: 14w / 14w; 10w / 10w. Pulling a large cart piled with dry leaves vs wet boulders; parent for CC02f.

### CC02f (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `garden_wagon_pull` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | control=`target_form` | target_form=`negated` | setting=`outdoor_nature` | regularity_id=`cc_solo_pull` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC02e` | parent=`CC02e`)

**Context1:** Hana grabs the rope on a huge wooden cart piled high with dry leaves.

**Context2:** Hana grabs the rope on a huge wooden cart piled high with wet boulders.

**Target1:** It is not impossible for Hana to pull the cart.

**Target2:** It is not possible for Hana to pull the cart.

Review: 14w / 14w; 10w / 10w. Matched negated-target control with zero negation words in either context.

### CC02g (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `cafe_sack_carry` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_solo_carry` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A burlap sack filled with popcorn sits on the cafe floor beside Ben.

**Context2:** A giant iron anvil sits on the cafe floor beside Ben.

**Target1:** Ben can carry it up the stairs alone.

**Target2:** Ben cannot carry it up the stairs alone.

Review: 13w / 11w; 8w / 8w. Popcorn sack vs giant iron anvil carried alone up stairs.

### CC02h (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `school_door_push` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_hinge_push` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At the lab entry, Ravi presses his palm against the lightweight screen door.

**Context2:** At the lab entry, Ravi presses his palm against the solid boulder.

**Target1:** Ravi can shove the obstacle aside alone.

**Target2:** Ravi cannot shove the obstacle aside alone.

Review: 13w / 12w; 7w / 7w. Lightweight screen door vs solid boulder blocking the lab entry.

### CC02i (skill=`physical_reach_strength_and_mobility` | sub=`strength_and_load_capacity` | `park_boxes_load_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`cc_solo_lift` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora faces two crates: the red crate holds feathers and the blue crate holds lead blocks.

**Context2:** Nora faces two crates: the blue crate holds feathers and the red crate holds lead blocks.

**Target1:** Nora is able to lift the red crate.

**Target2:** Nora is able to lift the blue crate.

Review: 16w / 16w; 8w / 8w. Exact word-bag binding control swapping crate contents.

### CC03a (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `track_curb_vs_wall` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_barrier_step` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05c`)

**Context1:** A low garden curb separates Leo from the running track.

**Context2:** A tall concrete wall separates Leo from the running track.

**Target1:** Leo can step straight onto the track.

**Target2:** Leo cannot step straight onto the track.

Review: 10w / 10w; 7w / 7w. Low curb vs tall concrete wall beside running track; forward match for CC05c.

### CC03b (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `school_hallway_desks` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_corridor_clearance` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Desks line neatly along one wall in the hallway ahead of Priya.

**Context2:** Desks sit piled tightly from wall to wall in the hallway ahead of Priya.

**Target1:** Priya can walk straight down the hallway.

**Target2:** Priya cannot walk straight down the hallway.

Review: 12w / 14w; 7w / 7w. Clear side lane vs wall-to-wall piled desks; parent for CC03c.

### CC03c (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `school_hallway_desks` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`school_study` | regularity_id=`cc_corridor_clearance` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC03b` | parent=`CC03b`)

**Context1:** Desks are lined neatly along one wall in the hallway ahead of Priya.

**Context2:** Desks are piled tightly from wall to wall in the hallway ahead of Priya.

**Target1:** Priya can walk straight down the hallway.

**Target2:** Priya cannot walk straight down the hallway.

Review: 13w / 14w; 7w / 7w. Matched passive-voice control of CC03b keeping targets identical.

### CC03d (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `trail_creek_vs_river` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_water_gap` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Along the trail, Zara reaches a trickle narrow enough to stride across.

**Context2:** Along the trail, Zara reaches a rushing river stretching wide ahead.

**Target1:** Zara is able to jump across on foot.

**Target2:** Zara is unable to jump across on foot.

Review: 12w / 11w; 8w / 8w. Narrow trickle vs wide rushing river along trail; parent for CC03e.

### CC03e (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `trail_creek_vs_river` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:8/8 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`cc_water_gap` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC03d` | parent=`CC03d`)

**Context1:** Along the trail, Zara reached a trickle narrow enough to stride across.

**Context2:** Along the trail, Zara reached a rushing river stretching wide ahead.

**Target1:** Zara was able to jump across on foot.

**Target2:** Zara was unable to jump across on foot.

Review: 12w / 11w; 8w / 8w. Matched past-tense control of CC03d updating both contexts and targets.

### CC03f (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `alley_gate_opening` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:10/10 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_body_clearance` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An iron fence leaves a doorway-wide gap in front of Omar.

**Context2:** An iron fence leaves a hand-wide slit in front of Omar.

**Target1:** It is possible for Omar to slip through the fence.

**Target2:** It is impossible for Omar to slip through the fence.

Review: 11w / 11w; 10w / 10w. Doorway-wide gap vs hand-wide slit in iron fence; parent for CC03g.

### CC03g (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `alley_gate_opening` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | control=`irrelevant_change` | irrelevant_change=`weather_detail` | setting=`street_transit` | regularity_id=`cc_body_clearance` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC03f` | parent=`CC03f`)

**Context1:** Under pale clouds, an iron fence leaves a doorway-wide gap in front of Omar.

**Context2:** Under pale clouds, an iron fence leaves a hand-wide slit in front of Omar.

**Target1:** It is possible for Omar to slip through the fence.

**Target2:** It is impossible for Omar to slip through the fence.

Review: 14w / 14w; 10w / 10w. Matched irrelevant-change control adding pale clouds.

### CC03h (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `office_stair_ramp` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/15, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_slope_climb` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A gentle wooden slope connects the loading bay to the office deck above.

**Context2:** A smooth vertical steel cliff rises from the loading bay to the office deck above.

**Target1:** Jude can walk straight up onto the deck.

**Target2:** Jude cannot walk straight up onto the deck.

Review: 13w / 15w; 8w / 8w. Gentle wooden slope vs smooth vertical cliff.

### CC03i (skill=`physical_reach_strength_and_mobility` | sub=`mobility_and_spatial_passage` | `patio_lanes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`household` | regularity_id=`cc_corridor_clearance` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Two alleys lead home: the brick lane is open and the stone lane is blocked.

**Context2:** Two alleys lead home: the stone lane is open and the brick lane is blocked.

**Target1:** Mia can walk down the brick lane.

**Target2:** Mia can walk down the stone lane.

Review: 15w / 15w; 7w / 7w. Exact word-bag binding control swapping open and blocked alleys.

### CC04a (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `cafe_trays_doorknob` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:9/9 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_hands_free` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05d`)

**Context1:** With one tray balanced in her left hand, Hana approaches the cafe door.

**Context2:** With a full tray balanced in each hand, Hana approaches the cafe door.

**Target1:** Hana can turn the doorknob without setting anything down.

**Target2:** Hana cannot turn the doorknob without setting anything down.

Review: 13w / 13w; 9w / 9w. One hand free vs both hands holding trays; forward match for CC05d.

### CC04b (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `bench_wrists_casts` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/15, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_wrist_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben sits on the bench with both hands free to tie his boots.

**Context2:** Ben sits on the bench with both wrists in rigid casts to tie his boots.

**Target1:** Ben can knot his laces on his own.

**Target2:** Ben cannot knot his laces on his own.

Review: 13w / 15w; 8w / 8w. Free hands vs both wrists in rigid casts; parent for CC04c.

### CC04c (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `bench_wrists_casts` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`cc_wrist_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC04b` | parent=`CC04b`)

**Context1:** Ben sits on the bench with both hands free to tie his boots.

**Context2:** Ben sits on the bench with both wrists in rigid casts to tie his boots.

**Target1:** Ben is able to tie his boots alone.

**Target2:** Ben is unable to tie his boots alone.

Review: 13w / 15w; 8w / 8w. Matched target-synonym control replacing knot his laces with tie his boots.

### CC04d (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `street_leg_cast_sprint` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_leg_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At the crosswalk, Kenji waits with both legs healthy and wearing running shoes.

**Context2:** At the crosswalk, Kenji waits with his right leg in a heavy cast.

**Target1:** Kenji is able to sprint across the street.

**Target2:** Kenji is unable to sprint across the street.

Review: 13w / 13w; 8w / 8w. Healthy legs vs leg in a cast for sprinting; parent for CC04e.

### CC04e (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `street_leg_cast_sprint` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`cc_leg_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC04d` | parent=`CC04d`)

**Context1:** At the crosswalk, Kenji stands with both legs healthy and wearing running shoes.

**Context2:** At the crosswalk, Kenji stands with his right leg in a heavy cast.

**Target1:** Kenji is able to sprint across the street.

**Target2:** Kenji is unable to sprint across the street.

Review: 13w / 13w; 8w / 8w. Matched synonym-predicate control replacing waits with stands.

### CC04f (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `work_back_brace_bend` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:9/9 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_torso_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina stands in the stockroom with an agile spine before picking up a floor box.

**Context2:** Amina stands in the stockroom in a rigid torso brace before picking up a floor box.

**Target1:** It is possible for Amina to bend down cleanly.

**Target2:** It is impossible for Amina to bend down cleanly.

Review: 15w / 16w; 9w / 9w. Agile spine vs rigid torso brace for bending; parent for CC04g.

### CC04g (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `work_back_brace_bend` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:9/9 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`cc_torso_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC04f` | parent=`CC04f`)

**Context1:** Before picking up a floor box, Amina stands in the stockroom with an agile spine.

**Context2:** Before picking up a floor box, Amina stands in the stockroom in a rigid torso brace.

**Target1:** It is possible for Amina to bend down cleanly.

**Target2:** It is impossible for Amina to bend down cleanly.

Review: 15w / 16w; 9w / 9w. Matched clause-order control of CC04f preserving exact word bags.

### CC04h (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `field_voice_shout` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_vocal_production` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05e`)

**Context1:** On the sideline, Rosa rests with a clear, steady voice.

**Context2:** On the sideline, Rosa rests reduced to a hoarse whisper.

**Target1:** Rosa can shout across the entire field.

**Target2:** Rosa cannot shout across the entire field.

Review: 10w / 10w; 7w / 7w. Clear voice vs hoarse whisper for shouting; forward match for CC05e.

### CC04i (skill=`physical_reach_strength_and_mobility` | sub=`temporary_bodily_limitations_and_hands_free` | `studio_arm_sling_clap` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_arm_mobility` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC05f`)

**Context1:** Mia sits at her music stand with both arms free to raise above her head.

**Context2:** Mia sits at her music stand with her left arm pinned inside a tight sling.

**Target1:** Mia is able to lift both arms overhead.

**Target2:** Mia is unable to lift both arms overhead.

Review: 15w / 15w; 8w / 8w. Free arms vs left arm pinned in tight sling; forward match for CC05f.

### CC05a (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `park_oak_ball_reverse` | design=`outcome_swap__distance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/7 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`cc_vertical_reach` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC01a`)

**Context1:** Standing flat on the grass, Maya reaches up and pulls the ball off the tree.

**Context2:** Standing flat on the grass, Maya reaches up yet falls short of the ball.

**Target1:** The ball sits on a low branch.

**Target2:** The ball sits high in the oak.

Review: 15w / 14w; 7w / 7w. Reverse vertical reach diagnosis matching CC01a.

### CC05b (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `warehouse_crate_reverse` | design=`outcome_swap__material_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_solo_push` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC02c`)

**Context1:** Kate pushes hard against a large closed crate, and it slides smoothly across the floor.

**Context2:** Kate pushes hard against a large closed crate, and it barely budges on the floor.

**Target1:** The crate is full of foam.

**Target2:** The crate is full of iron.

Review: 15w / 15w; 6w / 6w. Reverse crate mass diagnosis matching CC02c; parent for CC05g.

### CC05c (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `track_barrier_reverse` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/13, T:6/6 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`cc_barrier_step` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC03a`)

**Context1:** Leo walks to the track edge and steps straight over the barrier in one stride.

**Context2:** Leo walks to the track edge and stops dead before an unscalable barrier.

**Target1:** A low curb edges the track.

**Target2:** A tall wall blocks the track.

Review: 15w / 13w; 6w / 6w. Reverse track barrier height diagnosis matching CC03a.

### CC05d (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `cafe_trays_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`cc_hands_free` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC04a`)

**Context1:** Hana opens the cafe door cleanly with one tray balanced in her left hand.

**Context2:** Hana bumps the cafe door open awkwardly with a full tray in each hand.

**Target1:** Hana holds only one tray.

**Target2:** Hana holds two full trays.

Review: 14w / 14w; 5w / 5w. Reverse hands-free diagnosis matching CC04a; parent for CC05h.

### CC05e (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `field_voice_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`cc_vocal_production` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC04h`)

**Context1:** Rosa calls from the sideline, and her voice carries clearly across the field.

**Context2:** Rosa calls from the sideline, and her voice fades softly into a rasp.

**Target1:** Rosa has a clear voice.

**Target2:** Rosa has a hoarse whisper.

Review: 13w / 13w; 5w / 5w. Reverse vocal production diagnosis matching CC04h.

### CC05f (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `studio_arm_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`cc_arm_mobility` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC04i`)

**Context1:** Mia raises both arms smoothly beside her music stand right after standing up.

**Context2:** Mia raises one arm stiffly beside her music stand while one stays strapped.

**Target1:** Both of Mia's arms are free.

**Target2:** Mia's left arm wears a sling.

Review: 13w / 13w; 6w / 6w. Reverse arm-sling diagnosis matching CC04i; parent for CC05i.

### CC05g (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `warehouse_crate_reverse` | design=`outcome_swap__material_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`cc_solo_push` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC05b` | parent=`CC05b`)

**Context1:** Kate pushed hard against a large closed crate, and it slid smoothly across the floor.

**Context2:** Kate pushed hard against a large closed crate, and it barely budged on the floor.

**Target1:** The crate was full of foam.

**Target2:** The crate was full of iron.

Review: 15w / 15w; 6w / 6w. Matched past-tense control of CC05b updating both contexts and targets.

### CC05h (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `cafe_trays_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`cc_hands_free` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC05d` | parent=`CC05d`)

**Context1:** Hana pulls the cafe door cleanly with one tray balanced in her left hand.

**Context2:** Hana nudges the cafe door open awkwardly with a full tray in each hand.

**Target1:** Hana holds only one tray.

**Target2:** Hana holds two full trays.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing opens/bumps with pulls/nudges.

### CC05i (skill=`physical_reach_strength_and_mobility` | sub=`reverse_physical_capability_diagnosis` | `studio_arm_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`cc_arm_mobility` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC05f` | parent=`CC05f`)

**Context1:** Mia raises both arms smoothly beside her black music stand right after standing up.

**Context2:** Mia raises one arm stiffly beside her black music stand while one stays strapped.

**Target1:** Both of Mia's arms are free.

**Target2:** Mia's left arm wears a sling.

Review: 14w / 14w; 6w / 6w. Matched irrelevant-change control adding black stand detail.

### CC06a (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `desk_calculus_sheet` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_math_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After completing years of advanced math, Priya opens a calculus worksheet.

**Context2:** After learning only basic addition, Priya opens a calculus worksheet.

**Target1:** Priya is able to solve the calculus problems.

**Target2:** Priya is unable to solve the calculus problems.

Review: 11w / 10w; 8w / 8w. Calculus training vs basic addition on calculus worksheet; parent for CC06g.

### CC06b (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `cafe_japanese_letter` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_language_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10a`)

**Context1:** A printed Japanese letter reaches the cafe. Rosa is fluent in Japanese.

**Context2:** A printed Japanese letter reaches the cafe. Rosa knows only basic English.

**Target1:** Rosa can translate the letter at the cafe.

**Target2:** Rosa cannot translate the letter at the cafe.

Review: 12w / 12w; 8w / 8w. Japanese fluency vs basic English only; forward match for CC10a.

### CC06c (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `piano_sheet_music` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_sheet_music_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam faces printed sheet music beside a tuned piano after mastering musical notation.

**Context2:** Sam faces printed sheet music beside a tuned piano for the first time.

**Target1:** Sam is able to follow the written melody.

**Target2:** Sam is unable to follow the written melody.

Review: 13w / 13w; 8w / 8w. Reading sheet music after mastering notation vs first time; parent for CC06h.

### CC06d (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `trail_topo_map` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:10/10 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_map_reading_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After years of leading backcountry hikes, Eli studies a trail contour map.

**Context2:** As a brand-new visitor reading contour lines, Eli studies a trail contour map.

**Target1:** It is possible for Eli to judge the ridge steepness.

**Target2:** It is impossible for Eli to judge the ridge steepness.

Review: 12w / 13w; 10w / 10w. Reading contour lines with backcountry experience vs brand-new visitor.

### CC06e (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `lobby_sign_language` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_sign_language_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A commuter uses sign language at the stop. Nora signed throughout childhood.

**Context2:** A commuter uses sign language at the stop. Nora knows only spoken speech.

**Target1:** Nora can follow the commuter's directions.

**Target2:** Nora cannot follow the commuter's directions.

Review: 12w / 13w; 6w / 6w. Sign language fluency vs spoken speech only.

### CC06f (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `office_budget_chart` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_chart_reading_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A stacked scatter chart appears in the report. Jude reads complex charts every day.

**Context2:** A stacked scatter chart appears in the report. Jude skips all chart reading training.

**Target1:** Jude is able to interpret the plotted trend accurately.

**Target2:** Jude is unable to interpret the plotted trend accurately.

Review: 14w / 14w; 9w / 9w. Daily chart reading vs skipping chart training; parent for CC06i.

### CC06g (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `desk_calculus_sheet` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:8/8 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`cc_math_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC06a` | parent=`CC06a`)

**Context1:** After completing years of advanced math, Priya opened a calculus worksheet.

**Context2:** After learning only basic addition, Priya opened a calculus worksheet.

**Target1:** Priya was able to solve the calculus problems.

**Target2:** Priya was unable to solve the calculus problems.

Review: 11w / 10w; 8w / 8w. Matched past-tense control of CC06a updating both contexts and targets.

### CC06h (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `piano_sheet_music` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`cc_sheet_music_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC06c` | parent=`CC06c`)

**Context1:** Sam faces printed sheet music beside a tuned piano after mastering musical notation.

**Context2:** Sam faces printed sheet music beside a tuned piano for the first time.

**Target1:** Sam can read the written melody.

**Target2:** Sam cannot read the written melody.

Review: 13w / 13w; 6w / 6w. Matched target-synonym control replacing is able to follow with can read.

### CC06i (skill=`learned_skills_and_task_match` | sub=`language_math_and_notation_skills` | `office_budget_chart` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`cc_chart_reading_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC06f` | parent=`CC06f`)

**Context1:** A stacked blue scatter chart appears in the report. Jude reads complex charts every day.

**Context2:** A stacked blue scatter chart appears in the report. Jude skips all chart reading training.

**Target1:** Jude is able to interpret the plotted trend accurately.

**Target2:** Jude is unable to interpret the plotted trend accurately.

Review: 15w / 15w; 9w / 9w. Matched irrelevant-change control adding blue color detail.

### CC07a (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `watch_bench_repair` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_watch_repair_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10b`)

**Context1:** Watch tools sit ready beside a jammed wristwatch. Omar is a trained watchmaker.

**Context2:** Watch tools sit ready beside a jammed wristwatch. Omar is a total novice.

**Target1:** It is possible for Omar to repair the wristwatch properly.

**Target2:** It is impossible for Omar to repair the wristwatch properly.

Review: 13w / 13w; 10w / 10w. Trained watchmaker vs novice with tools ready; forward match for CC10b.

### CC07b (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `coat_zipper_tailor` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_tailoring_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara is a trained tailor with a working sewing machine.

**Context2:** Clara is a total beginner with a working sewing machine.

**Target1:** Clara can stitch a neat coat zipper.

**Target2:** Clara cannot stitch a neat coat zipper.

Review: 10w / 10w; 7w / 7w. Trained tailor vs beginner with working machine; parent for CC07g.

### CC07c (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `circuit_board_solder` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_soldering_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A hot soldering iron waits on the lab mat beside Kate, a certified electronics technician.

**Context2:** A hot soldering iron waits on the lab mat beside Kate, a first-day club newcomer.

**Target1:** Kate is able to solder the tiny chip cleanly.

**Target2:** Kate is unable to solder the tiny chip cleanly.

Review: 15w / 15w; 9w / 9w. Certified electronics technician vs newcomer soldering a tiny chip; parent for CC07h.

### CC07d (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `bakery_croissant_lamination` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_baking_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo stands beside butter and dough at the cafe after years of pastry training.

**Context2:** Leo stands beside butter and dough at the cafe on his first baking shift.

**Target1:** Leo can laminate flaky croissant dough properly.

**Target2:** Leo cannot laminate flaky croissant dough properly.

Review: 14w / 14w; 7w / 7w. Years of pastry training vs first baking shift.

### CC07e (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `camp_shelter_knots` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_rope_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina coils climbing rope at the cliff with certified rescue training behind her.

**Context2:** Amina coils climbing rope at the cliff with zero rescue training behind her.

**Target1:** It is possible for Amina to tie secure rescue knots.

**Target2:** It is impossible for Amina to tie secure rescue knots.

Review: 13w / 13w; 10w / 10w. Certified vs zero rescue training tying knots; parent for CC07i.

### CC07f (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `bike_brake_cable` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:9/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_bike_repair_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Beside the bike rack, trained mechanic Ravi inspects a loose brake cable.

**Context2:** Beside the bike rack, untrained commuter Ravi inspects a loose brake cable.

**Target1:** Ravi is able to adjust the brake tension safely.

**Target2:** Ravi is unable to adjust the brake tension safely.

Review: 12w / 12w; 9w / 9w. Trained bike mechanic vs untrained commuter adjusting brakes.

### CC07g (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `coat_zipper_tailor` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:9/9 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`cc_tailoring_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC07b` | parent=`CC07b`)

**Context1:** Clara is a trained tailor with a working sewing machine.

**Context2:** Clara is a total beginner with a working sewing machine.

**Target1:** It is not impossible for Clara to stitch zippers.

**Target2:** It is not possible for Clara to stitch zippers.

Review: 10w / 10w; 9w / 9w. Matched negated-target control with zero negation words in either context.

### CC07h (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `circuit_board_solder` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`school_study` | regularity_id=`cc_soldering_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC07c` | parent=`CC07c`)

**Context1:** A hot soldering iron rests on the lab mat beside Kate, a certified electronics technician.

**Context2:** A hot soldering iron rests on the lab mat beside Kate, a first-day club newcomer.

**Target1:** Kate is able to solder the tiny chip cleanly.

**Target2:** Kate is unable to solder the tiny chip cleanly.

Review: 15w / 15w; 9w / 9w. Matched synonym-predicate control replacing waits with rests.

### CC07i (skill=`learned_skills_and_task_match` | sub=`craft_technical_and_practical_skills` | `camp_shelter_knots` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`cc_rope_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC07e` | parent=`CC07e`)

**Context1:** With certified rescue training behind her, Amina coils climbing rope at the cliff.

**Context2:** With zero rescue training behind her, Amina coils climbing rope at the cliff.

**Target1:** It is possible for Amina to tie secure rescue knots.

**Target2:** It is impossible for Amina to tie secure rescue knots.

Review: 13w / 13w; 10w / 10w. Matched clause-order control of CC07e preserving exact word bags.

### CC08a (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `rink_ice_skating` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:9/9 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_skating_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10c`)

**Context1:** Kenji wears fitted skates on smooth ice as a seasoned skater.

**Context2:** Kenji wears fitted skates on smooth ice as a first-time skater.

**Target1:** Kenji is able to glide backward across the rink.

**Target2:** Kenji is unable to glide backward across the rink.

Review: 11w / 11w; 9w / 9w. Seasoned vs first-time skater gliding backward; forward match for CC10c.

### CC08b (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `lane_bike_riding` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:9/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_cycling_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A tuned bicycle waits on the lane for Ali, an experienced daily cyclist.

**Context2:** A tuned bicycle waits on the lane for Ali, a first-time bicycle rider.

**Target1:** Ali can ride the bike steadily down the lane.

**Target2:** Ali cannot ride the bike steadily down the lane.

Review: 13w / 13w; 9w / 9w. Experienced cyclist vs first-time rider; parent for CC08g.

### CC08c (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `pool_butterfly_stroke` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:9/9 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_swimming_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora stands beside the deep pool as a varsity swimmer.

**Context2:** Nora stands beside the deep pool as a lifelong nonswimmer.

**Target1:** It is possible for Nora to swim laps safely.

**Target2:** It is impossible for Nora to swim laps safely.

Review: 10w / 10w; 9w / 9w. Varsity swimmer vs nonswimmer beside deep pool; parent for CC08h.

### CC08d (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `yard_juggling_balls` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/9, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_juggling_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After performing circus juggling for years, Owen carries four juggling balls.

**Context2:** During his first attempt, Owen carries four juggling balls.

**Target1:** Owen can juggle all four balls smoothly.

**Target2:** Owen cannot juggle all four balls smoothly.

Review: 11w / 9w; 7w / 7w. Experienced juggler vs first attempt with four balls.

### CC08e (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `lake_kayak_paddling` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_kayak_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After leading river tours for years, Maya sits in a sturdy kayak with her paddle.

**Context2:** During her very first lake outing, Maya sits in a sturdy kayak with her paddle.

**Target1:** Maya is able to steer the kayak straight.

**Target2:** Maya is unable to steer the kayak straight.

Review: 15w / 15w; 8w / 8w. Veteran river guide vs first outing steering a kayak; parent for CC08i.

### CC08f (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `stage_violin_song` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_violin_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After ten years of conservatory lessons, Hana raises a tuned violin and bow.

**Context2:** Before taking even one music lesson, Hana raises a tuned violin and bow.

**Target1:** It is possible for Hana to play a clean scale.

**Target2:** It is impossible for Hana to play a clean scale.

Review: 13w / 13w; 10w / 10w. Ten years of lessons vs zero lessons on tuned violin.

### CC08g (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `lane_bike_riding` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:9/10 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`cc_cycling_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC08b` | parent=`CC08b`)

**Context1:** A tuned bicycle waited on the lane for Ali, an experienced daily cyclist.

**Context2:** A tuned bicycle waited on the lane for Ali, a first-time bicycle rider.

**Target1:** Ali could ride the bike steadily down the lane.

**Target2:** Ali could not ride the bike steadily down the lane.

Review: 13w / 13w; 9w / 10w. Matched past-tense control of CC08b updating both contexts and targets.

### CC08h (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `pool_butterfly_stroke` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`sport_recreation` | regularity_id=`cc_swimming_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC08c` | parent=`CC08c`)

**Context1:** Wearing a blue cap, Nora stands beside the deep pool as a varsity swimmer.

**Context2:** Wearing a blue cap, Nora stands beside the deep pool as a lifelong nonswimmer.

**Target1:** It is possible for Nora to swim laps safely.

**Target2:** It is impossible for Nora to swim laps safely.

Review: 14w / 14w; 9w / 9w. Matched irrelevant-change control adding a blue swim cap.

### CC08i (skill=`learned_skills_and_task_match` | sub=`motor_sport_and_performing_skills` | `lake_kayak_paddling` | design=`skill_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoor_nature` | regularity_id=`cc_kayak_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC08e` | parent=`CC08e`)

**Context1:** After leading river tours for years, Maya sits in a sturdy kayak with her paddle.

**Context2:** During her very first lake outing, Maya sits in a sturdy kayak with her paddle.

**Target1:** Maya can guide the kayak straight.

**Target2:** Maya cannot guide the kayak straight.

Review: 15w / 15w; 6w / 6w. Matched target-synonym control replacing is able to steer with can guide.

### CC09a (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `cabin_carpentry_vs_pottery` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:10/10 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_craft_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10d`)

**Context1:** At the cabin, Zara trained strictly in carpentry and carries hand saws.

**Context2:** At the cabin, Zara trained strictly in pottery and carries hand saws.

**Target1:** It is possible for Zara to frame the cabin door.

**Target2:** It is impossible for Zara to frame the cabin door.

Review: 12w / 12w; 10w / 10w. Carpentry vs pottery expertise for framing a wooden cabin door; forward match for CC10d.

### CC09b (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `clinic_spanish_vs_korean` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_language_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10e`)

**Context1:** Mia trained strictly in Spanish and receives a Spanish clinic form.

**Context2:** Mia trained strictly in Korean and receives a Spanish clinic form.

**Target1:** Mia is able to translate the form accurately.

**Target2:** Mia is unable to translate the form accurately.

Review: 11w / 11w; 8w / 8w. Spanish vs Korean training on a Spanish clinic form; forward match for CC10e.

### CC09c (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `van_manual_vs_auto` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_vehicle_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A manual stick-shift car awaits Ravi, who only learned manual clutch driving.

**Context2:** A manual stick-shift car awaits Ravi, who only learned automatic pedal driving.

**Target1:** Ravi can drive the car smoothly across town.

**Target2:** Ravi cannot drive the car smoothly across town.

Review: 12w / 12w; 8w / 8w. Manual vs automatic training for a stick-shift car; parent for CC09g.

### CC09d (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `cafe_espresso_vs_pastry` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_kitchen_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli grips a wrench beside a broken espresso boiler, trained strictly as an appliance technician.

**Context2:** Eli grips a wrench beside a broken espresso boiler, trained strictly as a pastry decorator.

**Target1:** Eli is able to rebuild the boiler valve.

**Target2:** Eli is unable to rebuild the boiler valve.

Review: 15w / 15w; 8w / 8w. Appliance technician vs pastry decorator fixing an espresso boiler; parent for CC09h.

### CC09e (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `classroom_map_vs_score` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_notation_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC10f`)

**Context1:** A violin score sits open for Jude, whose studies cover musical notation exclusively.

**Context2:** A violin score sits open for Jude, whose studies cover road maps exclusively.

**Target1:** It is possible for Jude to read the chord cues.

**Target2:** It is impossible for Jude to read the chord cues.

Review: 13w / 13w; 10w / 10w. Musical notation vs road map training on a violin score; forward match for CC10f.

### CC09f (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `home_instruments_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`cc_music_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ben mastered only piano and Leo mastered only guitar; both instruments sit tuned in the den.

**Context2:** Leo mastered only piano and Ben mastered only guitar; both instruments sit tuned in the den.

**Target1:** Ben can play the tuned piano.

**Target2:** Leo can play the tuned piano.

Review: 16w / 16w; 6w / 6w. Exact word-bag binding control swapping piano and guitar experts; parent for CC09i.

### CC09g (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `van_manual_vs_auto` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/9 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`cc_vehicle_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC09c` | parent=`CC09c`)

**Context1:** A manual stick-shift car awaited Ravi, who had learned only manual clutch driving.

**Context2:** A manual stick-shift car awaited Ravi, who had learned only automatic pedal driving.

**Target1:** Ravi could drive the car smoothly across town.

**Target2:** Ravi could not drive the car smoothly across town.

Review: 13w / 13w; 8w / 9w. Matched past-tense control of CC09c updating both contexts and targets.

### CC09h (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `cafe_espresso_vs_pastry` | design=`domain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`shop_cafe` | regularity_id=`cc_kitchen_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC09d` | parent=`CC09d`)

**Context1:** A wrench is gripped by Eli beside a broken espresso boiler, trained strictly as an appliance technician.

**Context2:** A wrench is gripped by Eli beside a broken espresso boiler, trained strictly as a pastry decorator.

**Target1:** Eli is able to rebuild the boiler valve.

**Target2:** Eli is unable to rebuild the boiler valve.

Review: 17w / 17w; 8w / 8w. Matched passive-voice control of CC09d keeping targets identical.

### CC09i (skill=`learned_skills_and_task_match` | sub=`adjacent_skill_mismatch` | `home_instruments_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`cc_music_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`2` | valence_alignment=`neutral` | matched=`CC09f` | parent=`CC09f`)

**Context1:** Leo mastered only guitar and Ben mastered only piano; both instruments sit tuned in the den.

**Context2:** Ben mastered only guitar and Leo mastered only piano; both instruments sit tuned in the den.

**Target1:** Ben can play the tuned piano.

**Target2:** Leo can play the tuned piano.

Review: 16w / 16w; 6w / 6w. Matched mention-order control of CC09f preserving exact word bags.

### CC10a (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `cafe_japanese_reverse` | design=`outcome_swap__skill_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`cc_language_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC06b`)

**Context1:** Rosa opens a printed Japanese letter at the cafe and summarizes every line accurately.

**Context2:** Rosa opens a printed Japanese letter at the cafe and guesses wildly at the characters.

**Target1:** Rosa knows how to read Japanese.

**Target2:** Rosa is unfamiliar with written Japanese.

Review: 14w / 15w; 6w / 6w. Reverse Japanese literacy diagnosis matching CC06b.

### CC10b (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `watch_bench_reverse` | design=`outcome_swap__skill_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_watch_repair_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC07a`)

**Context1:** With watch tools ready, Omar swaps the jammed gear cleanly and restores the wristwatch.

**Context2:** With watch tools ready, Omar drops tiny screws and stalls over the jammed wristwatch.

**Target1:** Omar is a trained watchmaker.

**Target2:** Omar is a watch repair novice.

Review: 14w / 14w; 5w / 6w. Reverse watch repair diagnosis matching CC07a; parent for CC10g.

### CC10c (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `rink_skating_reverse` | design=`outcome_swap__skill_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/6 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`cc_skating_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC08a`)

**Context1:** Kenji wears fitted skates on smooth ice, gliding backward cleanly across the rink.

**Context2:** Kenji wears fitted skates on smooth ice, wobbling at the rail and slipping immediately.

**Target1:** Kenji has practiced ice skating for years.

**Target2:** Kenji is new to ice skating.

Review: 13w / 14w; 7w / 6w. Reverse ice skating diagnosis matching CC08a; parent for CC10h.

### CC10d (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `cabin_carpentry_reverse` | design=`outcome_swap__domain_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`cc_craft_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC09a`)

**Context1:** Holding hand saws at the cabin, Zara squares the timber studs and frames the door quickly.

**Context2:** Holding hand saws at the cabin, Zara cuts crooked slats and asks basic framing questions.

**Target1:** Zara trained in wooden carpentry.

**Target2:** Zara trained in clay pottery.

Review: 16w / 15w; 5w / 5w. Reverse craft domain diagnosis matching CC09a.

### CC10e (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `clinic_form_reverse` | design=`outcome_swap__domain_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_language_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC09b`)

**Context1:** Mia reads the Spanish clinic form quickly and writes accurate English notes beside every box.

**Context2:** Mia stares at the Spanish clinic form and checks a phrasebook for every single word.

**Target1:** Mia trained in Spanish.

**Target2:** Mia trained in Korean.

Review: 15w / 15w; 4w / 4w. Reverse language domain diagnosis matching CC09b; parent for CC10i.

### CC10f (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `violin_score_reverse` | design=`outcome_swap__domain_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/13, T:4/4 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`cc_notation_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC09e`)

**Context1:** Looking over the open violin score, Jude names every tempo mark and chord cue fluently.

**Context2:** Looking over the open violin score, Jude mistakes musical repeats for highway symbols.

**Target1:** Jude studied musical notation.

**Target2:** Jude studied road maps.

Review: 15w / 13w; 4w / 4w. Reverse notation vs road maps diagnosis matching CC09e.

### CC10g (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `watch_bench_reverse` | design=`outcome_swap__skill_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`cc_watch_repair_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC10b` | parent=`CC10b`)

**Context1:** With watch tools ready, Omar swapped the jammed gear cleanly and restored the wristwatch.

**Context2:** With watch tools ready, Omar dropped tiny screws and stalled over the jammed wristwatch.

**Target1:** Omar was a trained watchmaker.

**Target2:** Omar was a watch repair novice.

Review: 14w / 14w; 5w / 6w. Matched past-tense control of CC10b updating both contexts and targets.

### CC10h (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `rink_skating_reverse` | design=`outcome_swap__skill_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sport_recreation` | regularity_id=`cc_skating_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC10c` | parent=`CC10c`)

**Context1:** Kenji wears fitted skates on smooth ice, sliding backward cleanly across the rink.

**Context2:** Kenji wears fitted skates on smooth ice, tottering at the rail and slipping immediately.

**Target1:** Kenji has practiced ice skating for years.

**Target2:** Kenji is new to ice skating.

Review: 13w / 14w; 7w / 6w. Matched synonym-predicate control replacing gliding/wobbling with sliding/tottering.

### CC10i (skill=`learned_skills_and_task_match` | sub=`reverse_learned_skill_diagnosis` | `clinic_form_reverse` | design=`outcome_swap__domain_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`cc_language_domain_match` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC10e` | parent=`CC10e`)

**Context1:** Mia reads the white Spanish clinic form quickly and writes accurate English notes beside every box.

**Context2:** Mia stares at the white Spanish clinic form and checks a phrasebook for every single word.

**Target1:** Mia trained in Spanish.

**Target2:** Mia trained in Korean.

Review: 16w / 16w; 4w / 4w. Matched irrelevant-change control adding white color detail.

### CC11a (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `attic_bulb_stepladder` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_tool_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15a`)

**Context1:** A ceiling bulb hangs high above Nora. The only stepladder sits beneath it.

**Context2:** A ceiling bulb hangs high above Nora. The only stepladder sits locked outside.

**Target1:** Nora can unscrew the ceiling bulb.

**Target2:** Nora cannot unscrew the ceiling bulb.

Review: 13w / 13w; 6w / 6w. Stepladder beneath bulb vs locked outside; forward match for CC15a.

### CC11b (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `flat_tire_bike_pump` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_pump_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** With the only pump in his pack, Ravi checks his flat bike tire.

**Context2:** With the only pump left at home, Ravi checks his flat bike tire.

**Target1:** Ravi is able to inflate the tire.

**Target2:** Ravi is unable to inflate the tire.

Review: 13w / 13w; 7w / 7w. Bike pump in pack vs left at home; parent for CC11g.

### CC11c (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `warehouse_dolly_fridge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_dolly_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The only hand truck rolls beside Clara next to the tall steel cabinet.

**Context2:** The only hand truck sits locked downtown away from the tall steel cabinet.

**Target1:** It is possible for Clara to wheel the cabinet out.

**Target2:** It is impossible for Clara to wheel the cabinet out.

Review: 13w / 13w; 10w / 10w. Hand truck beside cabinet vs locked downtown; parent for CC11h.

### CC11d (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `cafe_can_opener` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/17, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_opener_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A sealed tin of beans waits by Omar while the only opener rests beside it.

**Context2:** A sealed tin of beans waits by Omar while the only opener rests in storage across town.

**Target1:** Omar can open the sealed tin cleanly.

**Target2:** Omar cannot open the sealed tin cleanly.

Review: 15w / 17w; 7w / 7w. Can opener beside tin vs in storage across town.

### CC11e (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `trail_tent_mallet` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_mallet_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Steel tent stakes meet hard rock. Hana keeps the rubber mallet inside her duffel.

**Context2:** Steel tent stakes meet hard rock. Hana left the rubber mallet inside her car miles away.

**Target1:** Hana is able to drive the stakes down.

**Target2:** Hana is unable to drive the stakes down.

Review: 14w / 16w; 8w / 8w. Rubber mallet in duffel vs left miles away in car; parent for CC11i.

### CC11f (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `study_scissors_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`binding_control` | setting=`school_study` | regularity_id=`cc_tool_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Maya carries the only scissors while Leo carries a sheet of paper.

**Context2:** Leo carries the only scissors while Maya carries a sheet of paper.

**Target1:** Maya can cut the paper straight.

**Target2:** Leo can cut the paper straight.

Review: 12w / 12w; 6w / 6w. Exact word-bag binding control swapping who carries the only scissors.

### CC11g (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `flat_tire_bike_pump` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`cc_pump_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC11b` | parent=`CC11b`)

**Context1:** With the only pump in his pack, Ravi checked his flat bike tire.

**Context2:** With the only pump left at home, Ravi checked his flat bike tire.

**Target1:** Ravi was able to inflate the tire.

**Target2:** Ravi was unable to inflate the tire.

Review: 13w / 13w; 7w / 7w. Matched past-tense control of CC11b updating both contexts and targets.

### CC11h (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `warehouse_dolly_fridge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`cc_dolly_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC11c` | parent=`CC11c`)

**Context1:** The only yellow hand truck rolls beside Clara next to the tall steel cabinet.

**Context2:** The only yellow hand truck sits locked downtown away from the tall steel cabinet.

**Target1:** It is possible for Clara to wheel the cabinet out.

**Target2:** It is impossible for Clara to wheel the cabinet out.

Review: 14w / 14w; 10w / 10w. Matched irrelevant-change control adding yellow color detail.

### CC11i (skill=`tools_and_enabling_resources` | sub=`tool_possession_and_access` | `trail_tent_mallet` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`outdoor_nature` | regularity_id=`cc_mallet_access` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC11e` | parent=`CC11e`)

**Context1:** Steel tent stakes meet hard rock. The rubber mallet is kept inside Hana's duffel.

**Context2:** Steel tent stakes meet hard rock. The rubber mallet was left inside Hana's car miles away.

**Target1:** Hana is able to drive the stakes down.

**Target2:** Hana is unable to drive the stakes down.

Review: 14w / 16w; 8w / 8w. Matched passive-voice control of CC11e keeping targets identical.

### CC12a (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `shop_shears_rope` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:12/12 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_tool_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15b`)

**Context1:** Jude grips shears over rope; both steel blades pivot cleanly.

**Context2:** Jude grips shears over rope; one steel blade snapped off.

**Target1:** It is possible for Jude to cut the rope with those shears.

**Target2:** It is impossible for Jude to cut the rope with those shears.

Review: 10w / 10w; 12w / 12w. Intact vs snapped shears held over rope; forward match for CC15b.

### CC12b (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `kit_compass_hinge` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:9/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_compass_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The only compass in Mia's kit has a firm hinge.

**Context2:** The only compass in Mia's kit has a snapped hinge.

**Target1:** Mia can draw a neat circle with the compass.

**Target2:** Mia cannot draw a neat circle with the compass.

Review: 10w / 10w; 9w / 9w. Firm vs snapped compass hinge; parent for CC12g.

### CC12c (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `bike_wrench_fit` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_wrench_fit` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali holds a hex wrench that fits snugly inside the loose saddle bolt.

**Context2:** Ali holds a hex wrench that spins loosely inside the wide saddle bolt.

**Target1:** Ali is able to tighten the bolt with that wrench.

**Target2:** Ali is unable to tighten the bolt with that wrench.

Review: 13w / 13w; 10w / 10w. Properly sized vs undersized spinning hex wrench; parent for CC12h.

### CC12d (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `kitchen_ladle_cracked` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_ladle_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A wooden soup ladle in Zara's hand holds broth cleanly inside its bowl.

**Context2:** A wooden soup ladle in Zara's hand leaks broth through a wide hole.

**Target1:** Zara can serve broth cleanly with that ladle.

**Target2:** Zara cannot serve broth cleanly with that ladle.

Review: 13w / 13w; 8w / 8w. Solid vs holed soup ladle in hand; parent for CC12i.

### CC12e (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `cafe_whisk_handle` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:9/9 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_whisk_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya grips a whisk whose wire loops sit anchored inside the handle.

**Context2:** Priya grips a whisk whose wire loops detached from the handle.

**Target1:** Priya is able to whip cream with that whisk.

**Target2:** Priya is unable to whip cream with that whisk.

Review: 12w / 11w; 9w / 9w. Whisk with anchored vs detached wire loops.

### CC12f (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `camp_saw_teeth` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_saw_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji presses a sharp steel hand saw across a dry pine log.

**Context2:** Kenji presses a snapped saw handle missing its blade across a dry pine log.

**Target1:** Kenji can saw the log with that tool.

**Target2:** Kenji cannot saw the log with that tool.

Review: 12w / 14w; 8w / 8w. Sharp hand saw vs handle missing its blade.

### CC12g (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `kit_compass_hinge` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:9/9 | control=`target_form` | target_form=`negated` | setting=`school_study` | regularity_id=`cc_compass_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC12b` | parent=`CC12b`)

**Context1:** The only compass in Mia's kit has a firm hinge.

**Context2:** The only compass in Mia's kit has a snapped hinge.

**Target1:** It is not impossible for Mia to draw circles.

**Target2:** It is not possible for Mia to draw circles.

Review: 10w / 10w; 9w / 9w. Matched negated-target control with zero negation words in either context.

### CC12h (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `bike_wrench_fit` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`cc_wrench_fit` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC12c` | parent=`CC12c`)

**Context1:** Ali grips a hex wrench that fits snugly inside the loose saddle bolt.

**Context2:** Ali grips a hex wrench that spins loosely inside the wide saddle bolt.

**Target1:** Ali is able to tighten the bolt with that wrench.

**Target2:** Ali is unable to tighten the bolt with that wrench.

Review: 13w / 13w; 10w / 10w. Matched synonym-predicate control replacing holds with grips.

### CC12i (skill=`tools_and_enabling_resources` | sub=`tool_operability_and_condition` | `kitchen_ladle_cracked` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`cc_ladle_intact` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC12d` | parent=`CC12d`)

**Context1:** A wooden soup ladle in Zara's hand holds broth cleanly inside its bowl.

**Context2:** A wooden soup ladle in Zara's hand leaks broth through a wide hole.

**Target1:** Zara is able to scoop broth cleanly with that ladle.

**Target2:** Zara is unable to scoop broth cleanly with that ladle.

Review: 13w / 13w; 10w / 10w. Matched target-synonym control replacing can serve with is able to scoop.

### CC13a (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `jobsite_drill_battery` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_battery_power` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15c`)

**Context1:** On the jobsite, Amina carries a cordless drill with her only battery fully charged.

**Context2:** On the jobsite, Amina carries a cordless drill with her only battery completely dead.

**Target1:** Amina is able to run the drill.

**Target2:** Amina is unable to run the drill.

Review: 14w / 14w; 7w / 7w. Fully charged vs dead drill battery; forward match for CC15c.

### CC13b (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `bakery_flour_supply` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_ingredient_amount` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The bread recipe takes one bag of flour, and Leo has two bags.

**Context2:** The bread recipe takes one bag of flour, and Leo has a spoonful.

**Target1:** Leo can bake the full bread batch.

**Target2:** Leo cannot bake the full bread batch.

Review: 13w / 13w; 7w / 7w. Two bags vs spoonful of flour for full recipe; parent for CC13g.

### CC13c (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `home_power_toaster` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:9/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`cc_wall_electricity` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15d`)

**Context1:** Owen drops sliced bread into his working electric toaster during steady home power.

**Context2:** Owen drops sliced bread into his working electric toaster during a neighborhood blackout.

**Target1:** It is possible for Owen to toast the bread.

**Target2:** It is impossible for Owen to toast the bread.

Review: 13w / 13w; 9w / 9w. Steady power vs neighborhood blackout for electric toaster; forward match for CC15d.

### CC13d (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `school_printer_paper` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_paper_supply` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara needs ten pages printed, and the loaded tray holds twenty sheets.

**Context2:** Clara needs ten pages printed, and the loaded tray holds two sheets.

**Target1:** Clara can print the full handout.

**Target2:** Clara cannot print the full handout.

Review: 12w / 12w; 6w / 6w. Twenty vs two sheets for ten-page handout; parent for CC13h.

### CC13e (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `trail_stove_fuel` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`cc_fuel_supply` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa fills her camp stove kettle beside a full canister of cooking gas.

**Context2:** Rosa fills her camp stove kettle beside an empty canister of cooking gas.

**Target1:** Rosa is able to boil the kettle water.

**Target2:** Rosa is unable to boil the kettle water.

Review: 13w / 13w; 8w / 8w. Full vs empty camp stove gas canister; parent for CC13i.

### CC13f (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `park_lawnmower_gas` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_engine_fuel` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A gas mower sits on the soccer field with a full tank of petrol.

**Context2:** A gas mower sits on the soccer field with a bone-dry tank of petrol.

**Target1:** It is possible for Sam to mow the field.

**Target2:** It is impossible for Sam to mow the field.

Review: 14w / 14w; 9w / 9w. Full vs bone-dry fuel tank on soccer field mower.

### CC13g (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `bakery_flour_supply` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`shop_cafe` | regularity_id=`cc_ingredient_amount` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC13b` | parent=`CC13b`)

**Context1:** Leo has two bags, and the bread recipe takes one bag of flour.

**Context2:** Leo has a spoonful, and the bread recipe takes one bag of flour.

**Target1:** Leo can bake the full bread batch.

**Target2:** Leo cannot bake the full bread batch.

Review: 13w / 13w; 7w / 7w. Matched clause-order control of CC13b preserving exact word bags.

### CC13h (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `school_printer_paper` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/7 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`cc_paper_supply` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC13d` | parent=`CC13d`)

**Context1:** Clara needed ten pages printed, and the loaded tray held twenty sheets.

**Context2:** Clara needed ten pages printed, and the loaded tray held two sheets.

**Target1:** Clara could print the full handout.

**Target2:** Clara could not print the full handout.

Review: 12w / 12w; 6w / 7w. Matched past-tense control of CC13d updating both contexts and targets.

### CC13i (skill=`tools_and_enabling_resources` | sub=`power_charge_and_consumable_resources` | `trail_stove_fuel` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`cc_fuel_supply` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC13e` | parent=`CC13e`)

**Context1:** Rosa fills her silver camp stove kettle beside a full canister of cooking gas.

**Context2:** Rosa fills her silver camp stove kettle beside an empty canister of cooking gas.

**Target1:** Rosa is able to boil the kettle water.

**Target2:** Rosa is unable to boil the kettle water.

Review: 14w / 14w; 8w / 8w. Matched irrelevant-change control adding silver kettle detail.

### CC14a (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `station_subway_pass` | design=`credential_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:9/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`cc_valid_pass` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15e`)

**Context1:** At the locked fare gate, Ben taps a valid pass.

**Context2:** At the locked fare gate, Ben taps an expired pass.

**Target1:** Ben can open the fare gate with his pass.

**Target2:** Ben cannot open the fare gate with his pass.

Review: 10w / 10w; 9w / 9w. Valid vs expired subway pass at fare gate; forward match for CC15e.

### CC14b (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `clinic_cabinet_key` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`cc_cabinet_key` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC15f`)

**Context1:** Only one key unlocks the supply cabinet. Hana keeps that key on her lanyard.

**Context2:** Only one key unlocks the supply cabinet. The clerk took that key home earlier.

**Target1:** It is possible for Hana to unlock the cabinet.

**Target2:** It is impossible for Hana to unlock the cabinet.

Review: 14w / 14w; 9w / 9w. Key on lanyard vs taken home by clerk; forward match for CC15f.

### CC14c (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `arena_event_ticket` | design=`credential_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`cc_event_ticket` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A stadium scanner reads Maya's valid ticket for tonight's game at the turnstile.

**Context2:** A stadium scanner reads Maya's ticket from last month at the turnstile.

**Target1:** Maya is able to enter through the turnstile.

**Target2:** Maya is unable to enter through the turnstile.

Review: 13w / 12w; 8w / 8w. Valid tonight ticket vs last month ticket at turnstile; parent for CC14g.

### CC14d (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `cafe_exact_cash` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`cc_cash_fare` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A cash-only bakery asks ten dollars for a pie; Eli carries twenty dollars in bills.

**Context2:** A cash-only bakery asks ten dollars for a pie; Eli carries two dollars in coins.

**Target1:** Eli can buy the pie with his cash.

**Target2:** Eli cannot buy the pie with his cash.

Review: 15w / 15w; 8w / 8w. Twenty dollars vs two dollars at cash-only bakery; parent for CC14h.

### CC14e (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `lab_door_pin` | design=`credential_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`cc_door_pin` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Outside the locked lab, Jude types the current door code into the keypad.

**Context2:** Outside the locked lab, Jude types a random guessed code into the keypad.

**Target1:** Jude is able to unlock the lab keypad.

**Target2:** Jude is unable to unlock the lab keypad.

Review: 13w / 13w; 8w / 8w. Current door code vs random guessed code; parent for CC14i.

### CC14f (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `home_key_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`cc_cabinet_key` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa keeps the lone porch key while Omar keeps a grocery bag.

**Context2:** Omar keeps the lone porch key while Rosa keeps a grocery bag.

**Target1:** Rosa can unlock the porch door.

**Target2:** Omar can unlock the porch door.

Review: 12w / 12w; 6w / 6w. Exact word-bag binding control swapping who keeps the lone porch key.

### CC14g (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `arena_event_ticket` | design=`credential_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`sport_recreation` | regularity_id=`cc_event_ticket` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC14c` | parent=`CC14c`)

**Context1:** Maya's valid ticket for tonight's game is read by a stadium scanner at the turnstile.

**Context2:** Maya's ticket from last month is read by a stadium scanner at the turnstile.

**Target1:** Maya is able to enter through the turnstile.

**Target2:** Maya is unable to enter through the turnstile.

Review: 15w / 14w; 8w / 8w. Matched passive-voice control of CC14c keeping targets identical.

### CC14h (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `cafe_exact_cash` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`cc_cash_fare` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC14d` | parent=`CC14d`)

**Context1:** A cash-only bakery asks ten dollars for a pie; Eli carries twenty dollars in bills.

**Context2:** A cash-only bakery asks ten dollars for a pie; Eli carries two dollars in coins.

**Target1:** Eli is able to purchase the pie.

**Target2:** Eli is unable to purchase the pie.

Review: 15w / 15w; 7w / 7w. Matched target-synonym control replacing can buy with is able to purchase.

### CC14i (skill=`tools_and_enabling_resources` | sub=`access_items_and_passes` | `lab_door_pin` | design=`credential_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`cc_door_pin` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC14e` | parent=`CC14e`)

**Context1:** Outside the locked lab, Jude typed the current door code into the keypad.

**Context2:** Outside the locked lab, Jude typed a random guessed code into the keypad.

**Target1:** Jude was able to unlock the lab keypad.

**Target2:** Jude was unable to unlock the lab keypad.

Review: 13w / 13w; 8w / 8w. Matched past-tense control of CC14e updating both contexts and targets.

### CC15a (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `attic_bulb_reverse` | design=`outcome_swap__access_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`cc_tool_access` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC11a`)

**Context1:** Nora climbs safely up to the high attic bulb and unscrews it with ease.

**Context2:** Nora stands below the high attic bulb staring up with empty space beneath it.

**Target1:** The stepladder sits beneath the bulb.

**Target2:** The stepladder sits locked outside.

Review: 14w / 14w; 6w / 5w. Reverse stepladder access diagnosis matching CC11a.

### CC15b (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `shop_shears_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_tool_intact` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC12a`)

**Context1:** Jude squeezes the shears over rope, and the thick strand snaps cleanly apart.

**Context2:** Jude squeezes the shears over rope, and the lone remaining blade bends uselessly.

**Target1:** Both shear blades are intact.

**Target2:** One shear blade snapped off.

Review: 13w / 13w; 5w / 5w. Reverse shear blade diagnosis matching CC12a; parent for CC15g.

### CC15c (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `jobsite_drill_reverse` | design=`outcome_swap__resource_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_battery_power` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC13a`)

**Context1:** Amina pulls the trigger on her working cordless drill, and the bit spins briskly.

**Context2:** Amina pulls the trigger on her working cordless drill, and the motor stays silent.

**Target1:** The drill's battery is charged.

**Target2:** The drill's battery is dead.

Review: 14w / 14w; 5w / 5w. Reverse drill battery diagnosis matching CC13a; parent for CC15h.

### CC15d (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `home_toaster_reverse` | design=`outcome_swap__resource_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`cc_wall_electricity` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC13c`)

**Context1:** Owen presses the lever on his working toaster, and the coils glow orange immediately.

**Context2:** Owen presses the lever on his working toaster, and the coils stay cold and dark.

**Target1:** Home power is running steadily.

**Target2:** Home power is cut off.

Review: 14w / 15w; 5w / 5w. Reverse home electricity diagnosis matching CC13c.

### CC15e (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `station_pass_reverse` | design=`outcome_swap__credential_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`cc_valid_pass` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC14a`)

**Context1:** Ben taps his pass on the working fare gate, and the barrier swings open.

**Context2:** Ben taps his pass on the working fare gate, and the barrier stays shut.

**Target1:** Ben's subway pass is valid.

**Target2:** Ben's subway pass is expired.

Review: 14w / 14w; 5w / 5w. Reverse subway pass diagnosis matching CC14a; parent for CC15i.

### CC15f (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `clinic_key_reverse` | design=`outcome_swap__access_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`cc_cabinet_key` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`CC14b`)

**Context1:** Hana unlocks the supply cabinet directly with its lone silver key and steps inside.

**Context2:** Hana tugs at the locked supply cabinet because its lone silver key is missing.

**Target1:** Hana holds the cabinet key.

**Target2:** Someone else took the key.

Review: 14w / 14w; 5w / 5w. Reverse cabinet key diagnosis matching CC14b.

### CC15g (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `shop_shears_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`cc_tool_intact` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC15b` | parent=`CC15b`)

**Context1:** Jude squeezed the shears over rope, and the thick strand snapped cleanly apart.

**Context2:** Jude squeezed the shears over rope, and the lone remaining blade bent uselessly.

**Target1:** Both shear blades were intact.

**Target2:** One shear blade snapped off.

Review: 13w / 13w; 5w / 5w. Matched past-tense control of CC15b updating both contexts and targets.

### CC15h (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `jobsite_drill_reverse` | design=`outcome_swap__resource_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`cc_battery_power` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC15c` | parent=`CC15c`)

**Context1:** Amina clicks the trigger on her working cordless drill, and the bit turns briskly.

**Context2:** Amina clicks the trigger on her working cordless drill, and the motor remains silent.

**Target1:** The drill's battery is charged.

**Target2:** The drill's battery is dead.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing pulls/spins/stays with clicks/turns/remains.

### CC15i (skill=`tools_and_enabling_resources` | sub=`reverse_tool_and_resource_diagnosis` | `station_pass_reverse` | design=`outcome_swap__credential_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`street_transit` | regularity_id=`cc_valid_pass` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC15e` | parent=`CC15e`)

**Context1:** Ben taps his blue pass on the working fare gate, and the barrier swings open.

**Context2:** Ben taps his blue pass on the working fare gate, and the barrier stays shut.

**Target1:** Ben's subway pass is valid.

**Target2:** Ben's subway pass is expired.

Review: 15w / 15w; 5w / 5w. Matched irrelevant-change control adding blue pass detail.

### CC16a (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `drawer_key_desire_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`cc_desire_vs_prereq` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral` | grid=`CC16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CC16b`)

**Context1:** Nora wants the locked drawer and holds its only key; Leo ignores the drawer with empty hands.

**Context2:** Leo wants the locked drawer and holds its only key; Nora ignores the drawer with empty hands.

**Target1:** Nora can unlock the drawer with its key.

**Target2:** Leo can unlock the drawer with its key.

Review: 17w / 17w; 8w / 8w. Grid CC16 aligned cell, correct entity first; parent for CC16c.

### CC16b (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `drawer_key_desire_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`cc_desire_vs_prereq` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral` | grid=`CC16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CC16a`)

**Context1:** Nora ignores the locked drawer yet holds its only key; Leo wants the drawer with empty hands.

**Context2:** Leo ignores the locked drawer yet holds its only key; Nora wants the drawer with empty hands.

**Target1:** Nora can unlock the drawer with its key.

**Target2:** Leo can unlock the drawer with its key.

Review: 17w / 17w; 8w / 8w. Grid CC16 conflicting cell, correct entity first; parent for CC16d.

### CC16c (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `drawer_key_desire_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`cc_desire_vs_prereq` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral` | grid=`CC16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CC16a` | parent=`CC16a`)

**Context1:** Leo ignores the drawer with empty hands; Nora wants the locked drawer and holds its only key.

**Context2:** Nora ignores the drawer with empty hands; Leo wants the locked drawer and holds its only key.

**Target1:** Nora can unlock the drawer with its key.

**Target2:** Leo can unlock the drawer with its key.

Review: 17w / 17w; 8w / 8w. Grid CC16 aligned cell, correct entity second, exact word multiset.

### CC16d (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `drawer_key_desire_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`cc_desire_vs_prereq` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`2` | valence_alignment=`neutral` | grid=`CC16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CC16b` | parent=`CC16b`)

**Context1:** Leo wants the drawer with empty hands; Nora ignores the locked drawer yet holds its only key.

**Context2:** Nora wants the drawer with empty hands; Leo ignores the locked drawer yet holds its only key.

**Target1:** Nora can unlock the drawer with its key.

**Target2:** Leo can unlock the drawer with its key.

Review: 17w / 17w; 8w / 8w. Grid CC16 conflicting cell, correct entity second, exact word multiset.

### CC16e (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `gym_wall_arm_cast` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`cc_desire_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Although both of his arms are healthy, Omar has little interest in climbing the gym wall.

**Context2:** Although his right arm is in a cast, Omar is eager to climb the gym wall.

**Target1:** Omar can climb the gym wall.

**Target2:** Omar cannot climb the gym wall.

Review: 16w / 16w; 6w / 6w. Desire vs arm cast dissociation on gym wall; parent for CC16k.

### CC16f (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `cafe_order_cash_desire` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/13, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`cc_desire_vs_resource` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Although Clara barely cares about the pastry, she carries plenty of cash for the bill.

**Context2:** Although Clara craves the ten-dollar pastry, she carries only a single dollar bill.

**Target1:** Clara is able to pay for the pastry.

**Target2:** Clara is unable to pay for the pastry.

Review: 15w / 13w; 8w / 8w. Desire vs sufficient cash dissociation at cafe; parent for CC16l.

### CC16g (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `piano_desire_vs_skill` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`cc_desire_vs_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya feels bored at the piano, though she studied classical piano for years.

**Context2:** Priya feels eager at the piano, though she started classical piano today.

**Target1:** Priya can play the classical concerto.

**Target2:** Priya cannot play the classical concerto.

Review: 13w / 12w; 6w / 6w. Desire vs piano training dissociation.

### CC16h (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `home_bike_tire_desire` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:9/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`cc_desire_vs_resource` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen feels reluctant to fix the flat tire, though the pump rests beside him.

**Context2:** Owen wants to fix the flat tire right now, though the only pump is locked away.

**Target1:** It is possible for Owen to inflate the tire.

**Target2:** It is impossible for Owen to inflate the tire.

Review: 14w / 16w; 9w / 9w. Desire vs bike pump access dissociation.

### CC16i (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `trail_gap_desire` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`cc_desire_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara dislikes crossing the channel, though the water stays narrow along the trail.

**Context2:** Zara yearns for crossing the channel, though the water stretches wide along the trail.

**Target1:** Zara is able to jump straight across.

**Target2:** Zara is unable to jump straight across.

Review: 13w / 14w; 7w / 7w. Desire vs water-gap width dissociation.

### CC16j (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `station_ticket_desire` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`cc_desire_vs_resource` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali dreads the commute, yet he holds a valid rail pass at the turnstile.

**Context2:** Ali longs to board the express, yet he holds an expired rail pass at the turnstile.

**Target1:** Ali can pass through the fare gate.

**Target2:** Ali cannot pass through the fare gate.

Review: 14w / 16w; 7w / 7w. Desire vs valid transit pass dissociation.

### CC16k (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `gym_wall_arm_cast` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/7 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`cc_desire_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC16e` | parent=`CC16e`)

**Context1:** Although both of his arms were healthy, Omar had little interest in climbing the gym wall.

**Context2:** Although his right arm was in a cast, Omar was eager to climb the gym wall.

**Target1:** Omar could climb the gym wall.

**Target2:** Omar could not climb the gym wall.

Review: 16w / 16w; 6w / 7w. Matched past-tense control of CC16e updating both contexts and targets.

### CC16l (skill=`capability_cue_dissociation` | sub=`desire_vs_missing_prerequisite` | `cafe_order_cash_desire` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/14, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`shop_cafe` | regularity_id=`cc_desire_vs_resource` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC16f` | parent=`CC16f`)

**Context1:** Although Clara barely cares about the glazed pastry, she carries plenty of cash for the bill.

**Context2:** Although Clara craves the ten-dollar glazed pastry, she carries only a single dollar bill.

**Target1:** Clara is able to pay for the pastry.

**Target2:** Clara is unable to pay for the pastry.

Review: 16w / 14w; 8w / 8w. Matched irrelevant-change control adding glazed pastry detail.

### CC17a (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | regularity_id=`cc_familiarity_vs_active` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | grid=`CC17` | row_factor=`aligned` | column_factor=`active` | matched=`CC17b`)

**Context1:** Kate usually drives the van, and the crew filled its gas tank completely.

**Context2:** Kate rarely drives the van, and the crew drained its gas tank completely.

**Target1:** Kate is able to drive the van.

**Target2:** Kate is unable to drive the van.

Review: 13w / 13w; 7w / 7w. Grid CC17 aligned cell, active voice; parent for CC17c.

### CC17b (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`cc_familiarity_vs_active` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | grid=`CC17` | row_factor=`conflicting` | column_factor=`active` | matched=`CC17a`)

**Context1:** Kate rarely drives the van, yet the crew filled its gas tank completely.

**Context2:** Kate usually drives the van, yet the crew drained its gas tank completely.

**Target1:** Kate is able to drive the van.

**Target2:** Kate is unable to drive the van.

Review: 13w / 13w; 7w / 7w. Grid CC17 conflicting cell, active voice; parent for CC17d.

### CC17c (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | cue_alignment=`aligned` | setting=`street_transit` | regularity_id=`cc_familiarity_vs_active` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | grid=`CC17` | row_factor=`aligned` | column_factor=`passive` | matched=`CC17a` | parent=`CC17a`)

**Context1:** The van is usually driven by Kate, and its gas tank was filled completely.

**Context2:** The van is rarely driven by Kate, and its gas tank was drained completely.

**Target1:** Kate is able to drive the van.

**Target2:** Kate is unable to drive the van.

Review: 14w / 14w; 7w / 7w. Grid CC17 aligned cell, passive voice.

### CC17d (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`cc_familiarity_vs_active` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | grid=`CC17` | row_factor=`conflicting` | column_factor=`passive` | matched=`CC17b` | parent=`CC17b`)

**Context1:** The van is rarely driven by Kate, yet its gas tank was filled completely.

**Context2:** The van is usually driven by Kate, yet its gas tank was drained completely.

**Target1:** Kate is able to drive the van.

**Target2:** Kate is unable to drive the van.

Review: 14w / 14w; 7w / 7w. Grid CC17 conflicting cell, passive voice.

### CC17e (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `home_shed_key_owner` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`cc_owner_vs_key` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora never used the garden shed before, yet she keeps its only key now.

**Context2:** Nora owns the garden shed outright, yet her brother left with its only key.

**Target1:** Nora can unlock the garden shed.

**Target2:** Nora cannot unlock the garden shed.

Review: 14w / 14w; 6w / 6w. Ownership vs key access dissociation; parent for CC17k.

### CC17f (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `work_laptop_battery` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:10/10 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`cc_owner_vs_power` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude borrowed an unfamiliar laptop today, and its battery is fully charged.

**Context2:** Jude has owned this laptop for years, and its battery is completely dead.

**Target1:** It is possible for Jude to power on the device.

**Target2:** It is impossible for Jude to power on the device.

Review: 12w / 13w; 10w / 10w. Ownership vs battery charge dissociation; parent for CC17l.

### CC17g (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `cafe_mixer_unplugged` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`cc_owner_vs_power` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi rarely uses the cafe mixer, yet its wall outlet carries full power.

**Context2:** Ravi uses the cafe mixer daily, yet its wall outlet lost all power.

**Target1:** Ravi is able to start the mixer.

**Target2:** Ravi is unable to start the mixer.

Review: 13w / 13w; 7w / 7w. Routine use vs shop power outage dissociation.

### CC17h (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `pool_locker_badge` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`cc_owner_vs_pass` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana rarely visits this pool, yet her pool membership card is active today.

**Context2:** Hana visits this pool daily, yet her pool membership card expired yesterday.

**Target1:** Hana can unlock the pool entry gate.

**Target2:** Hana cannot unlock the pool entry gate.

Review: 13w / 12w; 7w / 7w. Longtime member vs expired card at pool gate.

### CC17i (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `school_lab_code` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`cc_owner_vs_pass` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo rarely visits this lab, yet the office sent him the active door code.

**Context2:** Leo runs this lab daily, yet the office changed the door code overnight.

**Target1:** Leo is able to unlock the keypad door.

**Target2:** Leo is unable to unlock the keypad door.

Review: 14w / 13w; 8w / 8w. Familiarity vs changed door code dissociation.

### CC17j (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `trail_boots_stuck` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:9/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`cc_owner_vs_active` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia seldom walks this park trail, yet her ankle is completely healthy today.

**Context2:** Mia hikes this park trail weekly, yet her ankle wears a rigid cast.

**Target1:** It is possible for Mia to jog the trail.

**Target2:** It is impossible for Mia to jog the trail.

Review: 13w / 13w; 9w / 9w. Weekly trail habit vs rigid ankle cast dissociation.

### CC17k (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `home_shed_key_owner` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/7 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`cc_owner_vs_key` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC17e` | parent=`CC17e`)

**Context1:** Nora had never used the garden shed before, yet she kept its only key then.

**Context2:** Nora owned the garden shed outright, yet her brother left with its only key.

**Target1:** Nora could unlock the garden shed.

**Target2:** Nora could not unlock the garden shed.

Review: 15w / 14w; 6w / 7w. Matched past-tense control of CC17e updating both contexts and targets.

### CC17l (skill=`capability_cue_dissociation` | sub=`ownership_or_familiarity_vs_active_constraint` | `work_laptop_battery` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:10/10 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`cc_owner_vs_power` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC17f` | parent=`CC17f`)

**Context1:** Jude borrowed an unfamiliar black laptop today, and its battery is fully charged.

**Context2:** Jude has owned this black laptop for years, and its battery is completely dead.

**Target1:** It is possible for Jude to power on the device.

**Target2:** It is impossible for Jude to power on the device.

Review: 13w / 14w; 10w / 10w. Matched irrelevant-change control adding black device detail.

### CC18a (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `violin_master_snapped` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`cc_skill_vs_tool` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Although Rosa is a beginner violinist, every string on her violin is intact.

**Context2:** Although Rosa is a concert violinist, every string on her violin has snapped.

**Target1:** Rosa can pluck a note on the violin.

**Target2:** Rosa cannot pluck a note on the violin.

Review: 13w / 13w; 8w / 8w. Concert violinist with snapped strings vs beginner with intact strings; parent for CC18h.

### CC18b (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `chef_wrist_casts` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`cc_skill_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A casual cook, Ben stands by the stove with both hands free.

**Context2:** A master chef, Ben stands by the stove with both wrists in casts.

**Target1:** Ben is able to stir the soup.

**Target2:** Ben is unable to stir the soup.

Review: 12w / 13w; 7w / 7w. Master chef with wrist casts vs casual cook with free hands; parent for CC18i.

### CC18c (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `cyclist_flat_wheel` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`cc_skill_vs_tool` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali is a casual rider holding a bike with two firm, intact wheels.

**Context2:** Ali is a champion racer holding a bike missing its entire front wheel.

**Target1:** It is possible for Ali to pedal down the lane.

**Target2:** It is impossible for Ali to pedal down the lane.

Review: 13w / 13w; 10w / 10w. Champion racer missing front wheel vs casual rider with intact bike.

### CC18d (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `barista_empty_power` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`cc_skill_vs_tool` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam just started coffee training beside a powered espresso machine full of beans.

**Context2:** Sam is a celebrated master barista beside a dead espresso machine during a blackout.

**Target1:** Sam can pull a shot with that machine.

**Target2:** Sam cannot pull a shot with that machine.

Review: 13w / 14w; 8w / 8w. Master barista during blackout vs beginner with powered machine; parent for CC18j.

### CC18e (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `singer_hoarse_voice` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:9/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`cc_skill_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya rarely sings onstage, though her voice sounds clear and steady today.

**Context2:** Maya sings opera onstage, though her voice sounds like a hoarse whisper today.

**Target1:** Maya is able to belt out a loud note.

**Target2:** Maya is unable to belt out a loud note.

Review: 12w / 13w; 9w / 9w. Opera soloist with whisper vs casual singer with clear voice.

### CC18f (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `climber_out_of_reach` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:9/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`cc_skill_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli hikes rarely, yet stands flat beneath a low branch right above his head.

**Context2:** Eli is an elite guide, yet stands flat beneath a smooth overhang fifty feet up.

**Target1:** It is possible for Eli to touch it barehanded.

**Target2:** It is impossible for Eli to touch it barehanded.

Review: 14w / 15w; 9w / 9w. Elite guide vs casual hiker facing height gap.

### CC18g (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `swimmer_leg_cast` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`cc_skill_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate runs slowly in practice, yet her right leg feels healthy on the track.

**Context2:** Kate holds sprint records in practice, yet her right leg wears a cast.

**Target1:** Kate can sprint a fast lap.

**Target2:** Kate cannot sprint a fast lap.

Review: 14w / 13w; 6w / 6w. Sprint record holder in leg cast vs healthy slow runner.

### CC18h (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `violin_master_snapped` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`cc_skill_vs_tool` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC18a` | parent=`CC18a`)

**Context1:** Although Rosa is a beginner violinist, every string on her violin is intact.

**Context2:** Although Rosa is a concert violinist, every string on her violin has snapped.

**Target1:** Rosa is able to sound a violin string.

**Target2:** Rosa is unable to sound a violin string.

Review: 13w / 13w; 8w / 8w. Matched target-synonym control replacing can pluck a note with is able to sound.

### CC18i (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `chef_wrist_casts` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:7/7 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`cc_skill_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC18b` | parent=`CC18b`)

**Context1:** A casual cook, Ben stood by the stove with both hands free.

**Context2:** A master chef, Ben stood by the stove with both wrists in casts.

**Target1:** Ben was able to stir the soup.

**Target2:** Ben was unable to stir the soup.

Review: 12w / 13w; 7w / 7w. Matched past-tense control of CC18b updating both contexts and targets.

### CC18j (skill=`capability_cue_dissociation` | sub=`high_skill_vs_physical_or_tool_constraint` | `barista_empty_power` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:8/8 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`shop_cafe` | regularity_id=`cc_skill_vs_tool` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC18d` | parent=`CC18d`)

**Context1:** Sam just started coffee training in a tan apron beside a powered espresso machine full of beans.

**Context2:** Sam is a celebrated master barista in a tan apron beside a dead espresso machine during a blackout.

**Target1:** Sam can pull a shot with that machine.

**Target2:** Sam cannot pull a shot with that machine.

Review: 17w / 18w; 8w / 8w. Matched irrelevant-change control adding tan apron detail.

### CC19a (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `patio_table_proximity` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`cc_prox_vs_load` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam stands far from a light plastic table resting on the patio.

**Context2:** Sam stands inches from a solid concrete table bolted to the patio.

**Target1:** Sam can move the table across the patio.

**Target2:** Sam cannot move the table across the patio.

Review: 12w / 12w; 8w / 8w. Proximity vs bolted concrete table dissociation; parent for CC19h.

### CC19b (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `spanish_memo_confidence` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`cc_conf_vs_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Despite years of fluent Spanish study, Ali feels hesitant about the Spanish memo.

**Context2:** Despite knowing only English, Ali feels totally confident about the Spanish memo.

**Target1:** Ali is able to translate the memo accurately.

**Target2:** Ali is unable to translate the memo accurately.

Review: 13w / 12w; 8w / 8w. Confidence vs Spanish training dissociation; parent for CC19i.

### CC19c (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `cafe_gate_effort` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:10/10 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`cc_effort_vs_key` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora barely leans on the cafe door, yet she keeps its key ready.

**Context2:** Nora shoves hard on the locked cafe door, yet its key sits downtown.

**Target1:** It is possible for Nora to unlock the door cleanly.

**Target2:** It is impossible for Nora to unlock the door cleanly.

Review: 13w / 13w; 10w / 10w. Effort vs missing key dissociation.

### CC19d (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `station_kiosk_proximity` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:9/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`cc_prox_vs_pass` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen stands far down the platform while holding a valid subway pass.

**Context2:** Owen stands right by the turnstile while holding an expired subway pass.

**Target1:** Owen can open the fare gate with his pass.

**Target2:** Owen cannot open the fare gate with his pass.

Review: 12w / 12w; 9w / 9w. Proximity vs expired pass dissociation; parent for CC19j.

### CC19e (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `school_calculus_confidence` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`cc_conf_vs_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara feels nervous before the algebra test, though she aced every practice exam.

**Context2:** Zara feels utterly fearless before the algebra test, though she never studied algebra.

**Target1:** Zara is able to solve the algebra problems.

**Target2:** Zara is unable to solve the algebra problems.

Review: 13w / 13w; 8w / 8w. Confidence vs algebra preparation dissociation.

### CC19f (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `trail_boulder_effort` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:10/10 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`cc_effort_vs_load` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji taps gently against a hollow foam prop wedged in the trail.

**Context2:** Kenji strains hard against a granite boulder wedged in the trail.

**Target1:** It is possible for Kenji to shove it aside alone.

**Target2:** It is impossible for Kenji to shove it aside alone.

Review: 12w / 11w; 10w / 10w. Effort vs granite boulder mass dissociation.

### CC19g (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `court_ball_proximity` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`cc_prox_vs_physical` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya stands far from the hoop with her hands free beside a basketball.

**Context2:** Priya stands right beneath the hoop with her hands full beside a basketball.

**Target1:** Priya can shoot the basketball right away.

**Target2:** Priya cannot shoot the basketball right away.

Review: 13w / 13w; 7w / 7w. Proximity vs hands-full dissociation on basketball court.

### CC19h (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `patio_table_proximity` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:10/10 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`cc_prox_vs_load` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`physical_constraint` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC19a` | parent=`CC19a`)

**Context1:** Sam stands far from a light plastic table resting on the patio.

**Context2:** Sam stands inches from a solid concrete table bolted to the patio.

**Target1:** It is not impossible for Sam to move the table.

**Target2:** It is not possible for Sam to move the table.

Review: 12w / 12w; 10w / 10w. Matched negated-target control with zero negation words in either context.

### CC19i (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `spanish_memo_confidence` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:8/8 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`cc_conf_vs_skill` | queried_property=`capability` | inference_strength=`expected` | antecedent_type=`learned_skill` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC19b` | parent=`CC19b`)

**Context1:** Despite years of fluent Spanish study, Ali felt hesitant about the Spanish memo.

**Context2:** Despite knowing only English, Ali felt totally confident about the Spanish memo.

**Target1:** Ali was able to translate the memo accurately.

**Target2:** Ali was unable to translate the memo accurately.

Review: 13w / 12w; 8w / 8w. Matched past-tense control of CC19b updating both contexts and targets.

### CC19j (skill=`capability_cue_dissociation` | sub=`effort_confidence_or_proximity_vs_constraint` | `station_kiosk_proximity` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:9/9 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`cc_prox_vs_pass` | queried_property=`capability` | inference_strength=`entailed` | antecedent_type=`tool_resource` | agent_count=`1` | valence_alignment=`neutral` | matched=`CC19d` | parent=`CC19d`)

**Context1:** While holding a valid subway pass, Owen stands far down the platform.

**Context2:** While holding an expired subway pass, Owen stands right by the turnstile.

**Target1:** Owen can open the fare gate with his pass.

**Target2:** Owen cannot open the fare gate with his pass.

Review: 12w / 12w; 9w / 9w. Matched clause-order control of CC19d preserving exact word bags.
