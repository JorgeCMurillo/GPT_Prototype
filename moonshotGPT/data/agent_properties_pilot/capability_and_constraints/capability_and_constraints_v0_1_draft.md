# Capability and constraints family draft — v0.1 (179 pairs: 120 core + 59 matched controls; 2 grids)

Design draft for `capability_and_constraints`, Family 4 of 6 planned families in `agent_properties_pilot`.

- **Weighting:** `category (agent_properties) -> family (capability_and_constraints) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step judgments of whether an agent can perform a specific action right now given physical reach/strength/mobility or temporary bodily limitations, learned skills matched to the task, or usable external tools/resources/access items — stopping at feasibility (`can`/`cannot`, `is able to`/`is unable to`, `It is possible`/`impossible`), separate from perception, desire, and action choice.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `physical_reach_strength_and_mobility` | `vertical_and_horizontal_reach`, `strength_and_load_capacity`, `mobility_and_spatial_passage`, `temporary_bodily_limitations_and_hands_free`, `reverse_physical_capability_diagnosis` | Drafted | `CC01a–CC05i` | 45 (30 core + 15 ctrl) |
| `learned_skills_and_task_match` | `language_math_and_notation_skills`, `craft_technical_and_practical_skills`, `motor_sport_and_performing_skills`, `adjacent_skill_mismatch`, `reverse_learned_skill_diagnosis` | Drafted | `CC06a–CC10i` | 45 (30 core + 15 ctrl) |
| `tools_and_enabling_resources` | `tool_possession_and_access`, `tool_operability_and_condition`, `power_charge_and_consumable_resources`, `access_items_and_passes`, `reverse_tool_and_resource_diagnosis` | Drafted | `CC11a–CC15i` | 45 (30 core + 15 ctrl) |
| `capability_cue_dissociation` | `desire_vs_missing_prerequisite`, `ownership_or_familiarity_vs_active_constraint`, `high_skill_vs_physical_or_tool_constraint`, `effort_confidence_or_proximity_vs_constraint` | Drafted | `CC16a–CC19j` | 44 (30 core + 14 ctrl; 2 grids) |
| **Total** | **19 sub-scenarios drafted** | **Drafted** | **`CC01a–CC19j`** | **179 (120 core + 59 ctrl; 2 grids)** |

---

## Skill 1: `physical_reach_strength_and_mobility` (`CC01a–CC05i`, 5 sub-scenarios, 45 pairs)

*Plain definition: Tests whether an agent's body can physically perform an action under current reach, load, passage geometry, or temporary bodily limitation (with no special enabling tools needed or varied), plus constrained reverse diagnosis.*

### Sub-scenario 1.1: `vertical_and_horizontal_reach` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Placing a target within arm's span allows manual grabbing or touching, whereas placing it high overhead or far away while anchored prevents direct reach.*
*Explicit conditions: Agent stays grounded or seated/buckled without stools, ladders, or grabbers; height or distance clearly spans reachable vs. unreachable.*
*Required background: Human arm length is bounded, and restraints or staying flat on the floor prevent bridging large vertical or horizontal distances.*
*Strongest alternative: Agent might climb, jump, or use a pole; excluded by standing flat on the ground, staying buckled, or specifying bare-hand reach.*
*Expected invariant: Past tense, target negation, irrelevant clothing details, and mention-order swaps on binding controls preserve reach judgments.*

### CC01a (`vertical_and_horizontal_reach` | `park_oak_ball_reach` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_vertical_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05a` | `setting=outdoor_nature`)
- **C1:** Standing flat on the grass, Maya stretches upward for a ball on a shoulder-high branch.
- **C2:** Standing flat on the grass, Maya stretches upward for a ball atop a tall oak.
- **T1:** Maya can grab the ball from the ground.
- **T2:** Maya cannot grab the ball from the ground.
- **Notes:** 15w / 15w; 8w / 8w. Vertical reach to shoulder-high branch vs tall oak; forward match for CC05a.

### CC01b (`vertical_and_horizontal_reach` | `bus_seat_ticket_reach` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_horizontal_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Owen stays buckled in the front bus seat while a ticket rests beside his shoe.
- **C2:** Owen stays buckled in the front bus seat while a ticket rests down the back aisle.
- **T1:** Owen is able to pick up the ticket from his seat.
- **T2:** Owen is unable to pick up the ticket from his seat.
- **Notes:** 15w / 16w; 11w / 11w. Horizontal reach while buckled in front bus seat; parent for CC01c.

### CC01c (`vertical_and_horizontal_reach` | `bus_seat_ticket_reach` | `distance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC01b`)
- **C1:** Owen stayed buckled in the front bus seat while a ticket rested beside his shoe.
- **C2:** Owen stayed buckled in the front bus seat while a ticket rested down the back aisle.
- **T1:** Owen was able to pick up the ticket from his seat.
- **T2:** Owen was unable to pick up the ticket from his seat.
- **Notes:** 15w / 16w; 11w / 11w. Matched past-tense control of CC01b updating both contexts and targets.

### CC01d (`vertical_and_horizontal_reach` | `kitchen_shelf_jar_reach` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_shelf_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** On the kitchen tile, barefoot Clara stands beside a jar sitting on the waist-high counter.
- **C2:** On the kitchen tile, barefoot Clara stands beneath a jar sitting on the ceiling-high shelf.
- **T1:** It is possible for Clara to grab the jar barehanded.
- **T2:** It is impossible for Clara to grab the jar barehanded.
- **Notes:** 15w / 15w; 10w / 10w. Barefoot reach to waist-high counter vs ceiling-high shelf; parent for CC01e.

### CC01e (`vertical_and_horizontal_reach` | `kitchen_shelf_jar_reach` | `distance_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=CC01d`)
- **C1:** On the kitchen tile in a green apron, barefoot Clara stands beside a jar on the waist-high counter.
- **C2:** On the kitchen tile in a green apron, barefoot Clara stands beneath a jar on the ceiling-high shelf.
- **T1:** It is possible for Clara to grab the jar barehanded.
- **T2:** It is impossible for Clara to grab the jar barehanded.
- **Notes:** 18w / 18w; 10w / 10w. Matched irrelevant-change control adding a green apron.

### CC01f (`vertical_and_horizontal_reach` | `cafe_counter_napkin_reach` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_counter_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A napkin sits on the near edge of the cafe counter right beside Priya.
- **C2:** A napkin sits behind the wide pastry case far across the cafe counter from Priya.
- **T1:** Priya can grab the napkin without stepping around.
- **T2:** Priya cannot grab the napkin without stepping around.
- **Notes:** 14w / 15w; 8w / 8w. Near counter edge vs across wide pastry case.

### CC01g (`vertical_and_horizontal_reach` | `study_desk_window_latch` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_desk_gap_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** While seated in his desk chair, Ali faces a low window latch.
- **C2:** While seated in his desk chair, Ali faces a skylight latch high above.
- **T1:** Ali is able to flip the latch while seated.
- **T2:** Ali is unable to flip the latch while seated.
- **Notes:** 12w / 13w; 9w / 9w. Seated reach to low window latch vs high skylight latch.

### CC01h (`vertical_and_horizontal_reach` | `gym_hooks_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_vertical_reach` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Sam stands flat on the mat: the red towel hangs shoulder-high and the blue towel hangs near the ceiling.
- **C2:** Sam stands flat on the mat: the blue towel hangs shoulder-high and the red towel hangs near the ceiling.
- **T1:** Sam can grab the red towel.
- **T2:** Sam can grab the blue towel.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag binding control swapping towel heights; parent for CC01i.

### CC01i (`vertical_and_horizontal_reach` | `gym_hooks_height_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CC01h`)
- **C1:** Sam stands flat on the mat: the blue towel hangs near the ceiling and the red towel hangs shoulder-high.
- **C2:** Sam stands flat on the mat: the red towel hangs near the ceiling and the blue towel hangs shoulder-high.
- **T1:** Sam can grab the red towel.
- **T2:** Sam can grab the blue towel.
- **Notes:** 19w / 19w; 6w / 6w. Matched mention-order control of CC01h preserving exact word bags.

---

### Sub-scenario 1.2: `strength_and_load_capacity` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Unassisted lifting, sliding, pulling, or carrying succeeds on light materials or small loads and fails on massive dense objects exceeding solo human strength.*
*Explicit conditions: Single average adult acting barehanded with no cart, hoist, or wrench; object scale and dense vs. light contents stated plainly.*
*Required background: Material density and size govern mass and friction, bounding what one person can move alone.*
*Strongest alternative: Using a dolly, lever, or second helper; excluded by explicitly specifying barehanded solo effort.*
*Expected invariant: Predicate synonyms, target paraphrases, and negated targets with negation-free contexts preserve load-capacity judgments.*

### CC02a (`strength_and_load_capacity` | `porch_bench_lift` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_solo_lift` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** On the porch, Eli grips a hollow plastic bench to lift it alone.
- **C2:** On the porch, Eli grips a solid concrete bench to lift it alone.
- **T1:** Eli can lift the bench by himself.
- **T2:** Eli cannot lift the bench by himself.
- **Notes:** 13w / 13w; 7w / 7w. Solo lift of hollow plastic vs solid concrete bench; parent for CC02b.

### CC02b (`strength_and_load_capacity` | `porch_bench_lift` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC02a`)
- **C1:** On the porch, Eli grips a hollow plastic bench to lift it alone.
- **C2:** On the porch, Eli grips a solid concrete bench to lift it alone.
- **T1:** Eli is able to raise the bench alone.
- **T2:** Eli is unable to raise the bench alone.
- **Notes:** 13w / 13w; 8w / 8w. Matched target-synonym control replacing can lift with is able to raise.

### CC02c (`strength_and_load_capacity` | `warehouse_crate_slide` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_solo_push` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05b` | `setting=workplace`)
- **C1:** Inside the warehouse, Kate pushes against a large crate full of foam.
- **C2:** Inside the warehouse, Kate pushes against a large crate full of iron.
- **T1:** Kate is able to slide the crate alone.
- **T2:** Kate is unable to slide the crate alone.
- **Notes:** 12w / 12w; 8w / 8w. Large warehouse crate full of foam vs iron; forward match for CC05b and parent for CC02d.

### CC02d (`strength_and_load_capacity` | `warehouse_crate_slide` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC02c`)
- **C1:** Inside the warehouse, Kate shoves against a large crate full of foam.
- **C2:** Inside the warehouse, Kate shoves against a large crate full of iron.
- **T1:** Kate is able to slide the crate alone.
- **T2:** Kate is unable to slide the crate alone.
- **Notes:** 12w / 12w; 8w / 8w. Matched synonym-predicate control replacing pushes with shoves.

### CC02e (`strength_and_load_capacity` | `garden_wagon_pull` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_solo_pull` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Hana grabs the rope on a huge wooden cart piled high with dry leaves.
- **C2:** Hana grabs the rope on a huge wooden cart piled high with wet boulders.
- **T1:** It is possible for Hana to pull the cart alone.
- **T2:** It is impossible for Hana to pull the cart alone.
- **Notes:** 14w / 14w; 10w / 10w. Pulling a large cart piled with dry leaves vs wet boulders; parent for CC02f.

### CC02f (`strength_and_load_capacity` | `garden_wagon_pull` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CC02e`)
- **C1:** Hana grabs the rope on a huge wooden cart piled high with dry leaves.
- **C2:** Hana grabs the rope on a huge wooden cart piled high with wet boulders.
- **T1:** It is not impossible for Hana to pull the cart.
- **T2:** It is not possible for Hana to pull the cart.
- **Notes:** 14w / 14w; 10w / 10w. Matched negated-target control with zero negation words in either context.

### CC02g (`strength_and_load_capacity` | `cafe_sack_carry` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_solo_carry` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A burlap sack filled with popcorn sits on the cafe floor beside Ben.
- **C2:** A giant iron anvil sits on the cafe floor beside Ben.
- **T1:** Ben can carry it up the stairs alone.
- **T2:** Ben cannot carry it up the stairs alone.
- **Notes:** 13w / 11w; 8w / 8w. Popcorn sack vs giant iron anvil carried alone up stairs.

### CC02h (`strength_and_load_capacity` | `school_door_push` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_hinge_push` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At the lab entry, Ravi presses his palm against the lightweight screen door.
- **C2:** At the lab entry, Ravi presses his palm against the solid boulder.
- **T1:** Ravi can shove the obstacle aside alone.
- **T2:** Ravi cannot shove the obstacle aside alone.
- **Notes:** 13w / 12w; 7w / 7w. Lightweight screen door vs solid boulder blocking the lab entry.

### CC02i (`strength_and_load_capacity` | `park_boxes_load_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_solo_lift` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nora faces two crates: the red crate holds feathers and the blue crate holds lead blocks.
- **C2:** Nora faces two crates: the blue crate holds feathers and the red crate holds lead blocks.
- **T1:** Nora is able to lift the red crate.
- **T2:** Nora is able to lift the blue crate.
- **Notes:** 16w / 16w; 8w / 8w. Exact word-bag binding control swapping crate contents.

---

### Sub-scenario 1.3: `mobility_and_spatial_passage` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Unobstructed paths, low curbs, wide openings, and narrow steps allow passage, whereas sheer walls, jammed corridors, wide rivers, or tiny openings block movement.*
*Explicit conditions: Agent moves on foot without ladders, boats, or keys; barriers are physical geometry rather than locked doors requiring keys.*
*Required background: Human stride, body width, and jumping limits determine which spatial gaps and obstacles can be crossed directly.*
*Strongest alternative: Finding an alternate detour or tool; excluded by specifying direct movement across the obstacle.*
*Expected invariant: Passive voice, past tense, and clause reordering preserve passage judgments.*

### CC03a (`mobility_and_spatial_passage` | `track_curb_vs_wall` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_barrier_step` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05c` | `setting=sport_recreation`)
- **C1:** A low garden curb separates Leo from the running track.
- **C2:** A tall concrete wall separates Leo from the running track.
- **T1:** Leo can step straight onto the track.
- **T2:** Leo cannot step straight onto the track.
- **Notes:** 10w / 10w; 7w / 7w. Low curb vs tall concrete wall beside running track; forward match for CC05c.

### CC03b (`mobility_and_spatial_passage` | `school_hallway_desks` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_corridor_clearance` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Desks line neatly along one wall in the hallway ahead of Priya.
- **C2:** Desks sit piled tightly from wall to wall in the hallway ahead of Priya.
- **T1:** Priya can walk straight down the hallway.
- **T2:** Priya cannot walk straight down the hallway.
- **Notes:** 12w / 14w; 7w / 7w. Clear side lane vs wall-to-wall piled desks; parent for CC03c.

### CC03c (`mobility_and_spatial_passage` | `school_hallway_desks` | `barrier_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CC03b`)
- **C1:** Desks are lined neatly along one wall in the hallway ahead of Priya.
- **C2:** Desks are piled tightly from wall to wall in the hallway ahead of Priya.
- **T1:** Priya can walk straight down the hallway.
- **T2:** Priya cannot walk straight down the hallway.
- **Notes:** 13w / 14w; 7w / 7w. Matched passive-voice control of CC03b keeping targets identical.

### CC03d (`mobility_and_spatial_passage` | `trail_creek_vs_river` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_water_gap` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Along the trail, Zara reaches a trickle narrow enough to stride across.
- **C2:** Along the trail, Zara reaches a rushing river stretching wide ahead.
- **T1:** Zara is able to jump across on foot.
- **T2:** Zara is unable to jump across on foot.
- **Notes:** 12w / 11w; 8w / 8w. Narrow trickle vs wide rushing river along trail; parent for CC03e.

### CC03e (`mobility_and_spatial_passage` | `trail_creek_vs_river` | `barrier_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC03d`)
- **C1:** Along the trail, Zara reached a trickle narrow enough to stride across.
- **C2:** Along the trail, Zara reached a rushing river stretching wide ahead.
- **T1:** Zara was able to jump across on foot.
- **T2:** Zara was unable to jump across on foot.
- **Notes:** 12w / 11w; 8w / 8w. Matched past-tense control of CC03d updating both contexts and targets.

### CC03f (`mobility_and_spatial_passage` | `alley_gate_opening` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_body_clearance` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** An iron fence leaves a doorway-wide gap in front of Omar.
- **C2:** An iron fence leaves a hand-wide slit in front of Omar.
- **T1:** It is possible for Omar to slip through the fence.
- **T2:** It is impossible for Omar to slip through the fence.
- **Notes:** 11w / 11w; 10w / 10w. Doorway-wide gap vs hand-wide slit in iron fence; parent for CC03g.

### CC03g (`mobility_and_spatial_passage` | `alley_gate_opening` | `barrier_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=weather_detail` | `matched=CC03f`)
- **C1:** Under pale clouds, an iron fence leaves a doorway-wide gap in front of Omar.
- **C2:** Under pale clouds, an iron fence leaves a hand-wide slit in front of Omar.
- **T1:** It is possible for Omar to slip through the fence.
- **T2:** It is impossible for Omar to slip through the fence.
- **Notes:** 14w / 14w; 10w / 10w. Matched irrelevant-change control adding pale clouds.

### CC03h (`mobility_and_spatial_passage` | `office_stair_ramp` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_slope_climb` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A gentle wooden slope connects the loading bay to the office deck above.
- **C2:** A smooth vertical steel cliff rises from the loading bay to the office deck above.
- **T1:** Jude can walk straight up onto the deck.
- **T2:** Jude cannot walk straight up onto the deck.
- **Notes:** 13w / 15w; 8w / 8w. Gentle wooden slope vs smooth vertical cliff.

### CC03i (`mobility_and_spatial_passage` | `patio_lanes_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_corridor_clearance` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Two alleys lead home: the brick lane is open and the stone lane is blocked.
- **C2:** Two alleys lead home: the stone lane is open and the brick lane is blocked.
- **T1:** Mia can walk down the brick lane.
- **T2:** Mia can walk down the stone lane.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag binding control swapping open and blocked alleys.

---

### Sub-scenario 1.4: `temporary_bodily_limitations_and_hands_free` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Temporary bodily states across hands, arms, legs, torso, and voice govern whether an agent can physically execute a motor task right now.*
*Explicit conditions: Healthy skill and working environment; constraint is strictly biomechanical or hands-busy, not pain-driven reluctance or sensory loss.*
*Required background: Grasping, tying, climbing, lifting, and shouting each require specific unimpeded body parts.*
*Strongest alternative: Setting objects down or recruiting help; excluded by specifying tasks performed immediately without putting items down or on one's own.*
*Expected invariant: Clause reordering, synonym predicates, and target paraphrases preserve bodily-limitation judgments.*

### CC04a (`temporary_bodily_limitations_and_hands_free` | `cafe_trays_doorknob` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_hands_free` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05d` | `setting=shop_cafe`)
- **C1:** With one tray balanced in her left hand, Hana approaches the cafe door.
- **C2:** With a full tray balanced in each hand, Hana approaches the cafe door.
- **T1:** Hana can turn the doorknob without setting anything down.
- **T2:** Hana cannot turn the doorknob without setting anything down.
- **Notes:** 13w / 13w; 9w / 9w. One hand free vs both hands holding trays; forward match for CC05d.

### CC04b (`temporary_bodily_limitations_and_hands_free` | `bench_wrists_casts` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_wrist_mobility` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben sits on the bench with both hands free to tie his boots.
- **C2:** Ben sits on the bench with both wrists in rigid casts to tie his boots.
- **T1:** Ben can knot his laces on his own.
- **T2:** Ben cannot knot his laces on his own.
- **Notes:** 13w / 15w; 8w / 8w. Free hands vs both wrists in rigid casts; parent for CC04c.

### CC04c (`temporary_bodily_limitations_and_hands_free` | `bench_wrists_casts` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC04b`)
- **C1:** Ben sits on the bench with both hands free to tie his boots.
- **C2:** Ben sits on the bench with both wrists in rigid casts to tie his boots.
- **T1:** Ben is able to tie his boots alone.
- **T2:** Ben is unable to tie his boots alone.
- **Notes:** 13w / 15w; 8w / 8w. Matched target-synonym control replacing knot his laces with tie his boots.

### CC04d (`temporary_bodily_limitations_and_hands_free` | `street_leg_cast_sprint` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_leg_mobility` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the crosswalk, Kenji waits with both legs healthy and wearing running shoes.
- **C2:** At the crosswalk, Kenji waits with his right leg in a heavy cast.
- **T1:** Kenji is able to sprint across the street.
- **T2:** Kenji is unable to sprint across the street.
- **Notes:** 13w / 13w; 8w / 8w. Healthy legs vs leg in a cast for sprinting; parent for CC04e.

### CC04e (`temporary_bodily_limitations_and_hands_free` | `street_leg_cast_sprint` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC04d`)
- **C1:** At the crosswalk, Kenji stands with both legs healthy and wearing running shoes.
- **C2:** At the crosswalk, Kenji stands with his right leg in a heavy cast.
- **T1:** Kenji is able to sprint across the street.
- **T2:** Kenji is unable to sprint across the street.
- **Notes:** 13w / 13w; 8w / 8w. Matched synonym-predicate control replacing waits with stands.

### CC04f (`temporary_bodily_limitations_and_hands_free` | `work_back_brace_bend` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_torso_mobility` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Amina stands in the stockroom with an agile spine before picking up a floor box.
- **C2:** Amina stands in the stockroom in a rigid torso brace before picking up a floor box.
- **T1:** It is possible for Amina to bend down cleanly.
- **T2:** It is impossible for Amina to bend down cleanly.
- **Notes:** 15w / 16w; 9w / 9w. Agile spine vs rigid torso brace for bending; parent for CC04g.

### CC04g (`temporary_bodily_limitations_and_hands_free` | `work_back_brace_bend` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CC04f`)
- **C1:** Before picking up a floor box, Amina stands in the stockroom with an agile spine.
- **C2:** Before picking up a floor box, Amina stands in the stockroom in a rigid torso brace.
- **T1:** It is possible for Amina to bend down cleanly.
- **T2:** It is impossible for Amina to bend down cleanly.
- **Notes:** 15w / 16w; 9w / 9w. Matched clause-order control of CC04f preserving exact word bags.

### CC04h (`temporary_bodily_limitations_and_hands_free` | `field_voice_shout` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_vocal_production` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05e` | `setting=sport_recreation`)
- **C1:** On the sideline, Rosa rests with a clear, steady voice.
- **C2:** On the sideline, Rosa rests reduced to a hoarse whisper.
- **T1:** Rosa can shout across the entire field.
- **T2:** Rosa cannot shout across the entire field.
- **Notes:** 10w / 10w; 7w / 7w. Clear voice vs hoarse whisper for shouting; forward match for CC05e.

### CC04i (`temporary_bodily_limitations_and_hands_free` | `studio_arm_sling_clap` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_arm_mobility` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC05f` | `setting=school_study`)
- **C1:** Mia sits at her music stand with both arms free to raise above her head.
- **C2:** Mia sits at her music stand with her left arm pinned inside a tight sling.
- **T1:** Mia is able to lift both arms overhead.
- **T2:** Mia is unable to lift both arms overhead.
- **Notes:** 15w / 15w; 8w / 8w. Free arms vs left arm pinned in tight sling; forward match for CC05f.

---

### Sub-scenario 1.5: `reverse_physical_capability_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing a skilled, motivated agent succeed or stall during a direct physical attempt diagnoses the underlying height, load, obstacle, or bodily limitation.*
*Explicit conditions: Effort is explicit and no special tool is involved; targets state the two competing physical conditions symmetrically without negation.*
*Required background: Physical reach, mass, clearance, and body-part mobility cause observable success or failure during committed attempts.*
*Strongest alternative: Lack of effort or skill; excluded by stating the agent tries hard and no special skill is required.*
*Expected invariant: Past tense, synonym predicates, and irrelevant bystander/weather additions preserve reverse diagnoses.*

### CC05a (`reverse_physical_capability_diagnosis` | `park_oak_ball_reverse` | `outcome_swap__distance_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_vertical_reach` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC01a` | `setting=outdoor_nature`)
- **C1:** Standing flat on the grass, Maya reaches up and pulls the ball off the tree.
- **C2:** Standing flat on the grass, Maya reaches up yet falls short of the ball.
- **T1:** The ball sits on a low branch.
- **T2:** The ball sits high in the oak.
- **Notes:** 15w / 14w; 7w / 7w. Reverse vertical reach diagnosis matching CC01a.

### CC05b (`reverse_physical_capability_diagnosis` | `warehouse_crate_reverse` | `outcome_swap__material_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_solo_push` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC02c` | `setting=workplace`)
- **C1:** Kate pushes hard against a large closed crate, and it slides smoothly across the floor.
- **C2:** Kate pushes hard against a large closed crate, and it barely budges on the floor.
- **T1:** The crate is full of foam.
- **T2:** The crate is full of iron.
- **Notes:** 15w / 15w; 6w / 6w. Reverse crate mass diagnosis matching CC02c; parent for CC05g.

### CC05c (`reverse_physical_capability_diagnosis` | `track_barrier_reverse` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_barrier_step` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC03a` | `setting=sport_recreation`)
- **C1:** Leo walks to the track edge and steps straight over the barrier in one stride.
- **C2:** Leo walks to the track edge and stops dead before an unscalable barrier.
- **T1:** A low curb edges the track.
- **T2:** A tall wall blocks the track.
- **Notes:** 15w / 13w; 6w / 6w. Reverse track barrier height diagnosis matching CC03a.

### CC05d (`reverse_physical_capability_diagnosis` | `cafe_trays_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_hands_free` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC04a` | `setting=shop_cafe`)
- **C1:** Hana opens the cafe door cleanly with one tray balanced in her left hand.
- **C2:** Hana bumps the cafe door open awkwardly with a full tray in each hand.
- **T1:** Hana holds only one tray.
- **T2:** Hana holds two full trays.
- **Notes:** 14w / 14w; 5w / 5w. Reverse hands-free diagnosis matching CC04a; parent for CC05h.

### CC05e (`reverse_physical_capability_diagnosis` | `field_voice_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_vocal_production` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC04h` | `setting=sport_recreation`)
- **C1:** Rosa calls from the sideline, and her voice carries clearly across the field.
- **C2:** Rosa calls from the sideline, and her voice fades softly into a rasp.
- **T1:** Rosa has a clear voice.
- **T2:** Rosa has a hoarse whisper.
- **Notes:** 13w / 13w; 5w / 5w. Reverse vocal production diagnosis matching CC04h.

### CC05f (`reverse_physical_capability_diagnosis` | `studio_arm_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_arm_mobility` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC04i` | `setting=school_study`)
- **C1:** Mia raises both arms smoothly beside her music stand right after standing up.
- **C2:** Mia raises one arm stiffly beside her music stand while one stays strapped.
- **T1:** Both of Mia's arms are free.
- **T2:** Mia's left arm wears a sling.
- **Notes:** 13w / 13w; 6w / 6w. Reverse arm-sling diagnosis matching CC04i; parent for CC05i.

### CC05g (`reverse_physical_capability_diagnosis` | `warehouse_crate_reverse` | `outcome_swap__material_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CC05b`)
- **C1:** Kate pushed hard against a large closed crate, and it slid smoothly across the floor.
- **C2:** Kate pushed hard against a large closed crate, and it barely budged on the floor.
- **T1:** The crate was full of foam.
- **T2:** The crate was full of iron.
- **Notes:** 15w / 15w; 6w / 6w. Matched past-tense control of CC05b updating both contexts and targets.

### CC05h (`reverse_physical_capability_diagnosis` | `cafe_trays_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC05d`)
- **C1:** Hana pulls the cafe door cleanly with one tray balanced in her left hand.
- **C2:** Hana nudges the cafe door open awkwardly with a full tray in each hand.
- **T1:** Hana holds only one tray.
- **T2:** Hana holds two full trays.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing opens/bumps with pulls/nudges.

### CC05i (`reverse_physical_capability_diagnosis` | `studio_arm_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC05f`)
- **C1:** Mia raises both arms smoothly beside her black music stand right after standing up.
- **C2:** Mia raises one arm stiffly beside her black music stand while one stays strapped.
- **T1:** Both of Mia's arms are free.
- **T2:** Mia's left arm wears a sling.
- **Notes:** 14w / 14w; 6w / 6w. Matched irrelevant-change control adding black stand detail.

---

## Skill 2: `learned_skills_and_task_match` (`CC06a–CC10i`, 5 sub-scenarios, 45 pairs)

*Plain definition: Tests whether an agent possesses the learned know-how, literacy, or domain-matched training required by a task while holding healthy body and working tools fixed, plus constrained reverse diagnosis.*

### Sub-scenario 2.1: `language_math_and_notation_skills` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Prior mastery of everyday math, written/spoken languages, sign language, sheet music, maps, or data charts enables the corresponding task while lack of training blocks it.*
*Explicit conditions: Healthy agent with clear lighting and printed/visible material present; zero negation words in contexts.*
*Required background: Symbolic, mathematical, and linguistic tasks require domain-specific learned competence rather than bare vision or motivation.*
*Strongest alternative: Guessing or using translation tools; excluded by specifying accurate or solo interpretation.*
*Expected invariant: Past tense, target paraphrases, and irrelevant setting details preserve competence judgments.*

### CC06a (`language_math_and_notation_skills` | `desk_calculus_sheet` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_math_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After completing years of advanced math, Priya opens a calculus worksheet.
- **C2:** After learning only basic addition, Priya opens a calculus worksheet.
- **T1:** Priya is able to solve the calculus problems.
- **T2:** Priya is unable to solve the calculus problems.
- **Notes:** 11w / 10w; 8w / 8w. Calculus training vs basic addition on calculus worksheet; parent for CC06g.

### CC06b (`language_math_and_notation_skills` | `cafe_japanese_letter` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_language_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10a` | `setting=shop_cafe`)
- **C1:** A printed Japanese letter reaches the cafe. Rosa is fluent in Japanese.
- **C2:** A printed Japanese letter reaches the cafe. Rosa knows only basic English.
- **T1:** Rosa can translate the letter at the cafe.
- **T2:** Rosa cannot translate the letter at the cafe.
- **Notes:** 12w / 12w; 8w / 8w. Japanese fluency vs basic English only; forward match for CC10a.

### CC06c (`language_math_and_notation_skills` | `piano_sheet_music` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_sheet_music_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sam faces printed sheet music beside a tuned piano after mastering musical notation.
- **C2:** Sam faces printed sheet music beside a tuned piano for the first time.
- **T1:** Sam is able to follow the written melody.
- **T2:** Sam is unable to follow the written melody.
- **Notes:** 13w / 13w; 8w / 8w. Reading sheet music after mastering notation vs first time; parent for CC06h.

### CC06d (`language_math_and_notation_skills` | `trail_topo_map` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_map_reading_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** After years of leading backcountry hikes, Eli studies a trail contour map.
- **C2:** As a brand-new visitor reading contour lines, Eli studies a trail contour map.
- **T1:** It is possible for Eli to judge the ridge steepness.
- **T2:** It is impossible for Eli to judge the ridge steepness.
- **Notes:** 12w / 13w; 10w / 10w. Reading contour lines with backcountry experience vs brand-new visitor.

### CC06e (`language_math_and_notation_skills` | `lobby_sign_language` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_sign_language_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A commuter uses sign language at the stop. Nora signed throughout childhood.
- **C2:** A commuter uses sign language at the stop. Nora knows only spoken speech.
- **T1:** Nora can follow the commuter's directions.
- **T2:** Nora cannot follow the commuter's directions.
- **Notes:** 12w / 13w; 6w / 6w. Sign language fluency vs spoken speech only.

### CC06f (`language_math_and_notation_skills` | `office_budget_chart` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_chart_reading_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A stacked scatter chart appears in the report. Jude reads complex charts every day.
- **C2:** A stacked scatter chart appears in the report. Jude skips all chart reading training.
- **T1:** Jude is able to interpret the plotted trend accurately.
- **T2:** Jude is unable to interpret the plotted trend accurately.
- **Notes:** 14w / 14w; 9w / 9w. Daily chart reading vs skipping chart training; parent for CC06i.

### CC06g (`language_math_and_notation_skills` | `desk_calculus_sheet` | `skill_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC06a`)
- **C1:** After completing years of advanced math, Priya opened a calculus worksheet.
- **C2:** After learning only basic addition, Priya opened a calculus worksheet.
- **T1:** Priya was able to solve the calculus problems.
- **T2:** Priya was unable to solve the calculus problems.
- **Notes:** 11w / 10w; 8w / 8w. Matched past-tense control of CC06a updating both contexts and targets.

### CC06h (`language_math_and_notation_skills` | `piano_sheet_music` | `skill_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC06c`)
- **C1:** Sam faces printed sheet music beside a tuned piano after mastering musical notation.
- **C2:** Sam faces printed sheet music beside a tuned piano for the first time.
- **T1:** Sam can read the written melody.
- **T2:** Sam cannot read the written melody.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym control replacing is able to follow with can read.

### CC06i (`language_math_and_notation_skills` | `office_budget_chart` | `skill_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC06f`)
- **C1:** A stacked blue scatter chart appears in the report. Jude reads complex charts every day.
- **C2:** A stacked blue scatter chart appears in the report. Jude skips all chart reading training.
- **T1:** Jude is able to interpret the plotted trend accurately.
- **T2:** Jude is unable to interpret the plotted trend accurately.
- **Notes:** 15w / 15w; 9w / 9w. Matched irrelevant-change control adding blue color detail.

---

### Sub-scenario 2.2: `craft_technical_and_practical_skills` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Domain training in practical crafts and technical repairs enables completing skilled tasks when working tools are already ready.*
*Explicit conditions: All necessary hand tools and materials sit ready; agent is healthy; only prior training varies.*
*Required background: Precision craft, electrical, culinary, carpentry, and plumbing repairs rely on learned procedure.*
*Strongest alternative: Watching tutorials or improvising; excluded by immediate proper execution.*
*Expected invariant: Negated targets (with negation-free contexts), clause order, and synonym predicates preserve skill judgments.*

### CC07a (`craft_technical_and_practical_skills` | `watch_bench_repair` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_watch_repair_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10b` | `setting=workplace`)
- **C1:** Watch tools sit ready beside a jammed wristwatch. Omar is a trained watchmaker.
- **C2:** Watch tools sit ready beside a jammed wristwatch. Omar is a total novice.
- **T1:** It is possible for Omar to repair the wristwatch properly.
- **T2:** It is impossible for Omar to repair the wristwatch properly.
- **Notes:** 13w / 13w; 10w / 10w. Trained watchmaker vs novice with tools ready; forward match for CC10b.

### CC07b (`craft_technical_and_practical_skills` | `coat_zipper_tailor` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_tailoring_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara is a trained tailor with a working sewing machine.
- **C2:** Clara is a total beginner with a working sewing machine.
- **T1:** Clara can stitch a neat coat zipper.
- **T2:** Clara cannot stitch a neat coat zipper.
- **Notes:** 10w / 10w; 7w / 7w. Trained tailor vs beginner with working machine; parent for CC07g.

### CC07c (`craft_technical_and_practical_skills` | `circuit_board_solder` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_soldering_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** A hot soldering iron waits on the lab mat beside Kate, a certified electronics technician.
- **C2:** A hot soldering iron waits on the lab mat beside Kate, a first-day club newcomer.
- **T1:** Kate is able to solder the tiny chip cleanly.
- **T2:** Kate is unable to solder the tiny chip cleanly.
- **Notes:** 15w / 15w; 9w / 9w. Certified electronics technician vs newcomer soldering a tiny chip; parent for CC07h.

### CC07d (`craft_technical_and_practical_skills` | `bakery_croissant_lamination` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_baking_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo stands beside butter and dough at the cafe after years of pastry training.
- **C2:** Leo stands beside butter and dough at the cafe on his first baking shift.
- **T1:** Leo can laminate flaky croissant dough properly.
- **T2:** Leo cannot laminate flaky croissant dough properly.
- **Notes:** 14w / 14w; 7w / 7w. Years of pastry training vs first baking shift.

### CC07e (`craft_technical_and_practical_skills` | `camp_shelter_knots` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_rope_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Amina coils climbing rope at the cliff with certified rescue training behind her.
- **C2:** Amina coils climbing rope at the cliff with zero rescue training behind her.
- **T1:** It is possible for Amina to tie secure rescue knots.
- **T2:** It is impossible for Amina to tie secure rescue knots.
- **Notes:** 13w / 13w; 10w / 10w. Certified vs zero rescue training tying knots; parent for CC07i.

### CC07f (`craft_technical_and_practical_skills` | `bike_brake_cable` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_bike_repair_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Beside the bike rack, trained mechanic Ravi inspects a loose brake cable.
- **C2:** Beside the bike rack, untrained commuter Ravi inspects a loose brake cable.
- **T1:** Ravi is able to adjust the brake tension safely.
- **T2:** Ravi is unable to adjust the brake tension safely.
- **Notes:** 12w / 12w; 9w / 9w. Trained bike mechanic vs untrained commuter adjusting brakes.

### CC07g (`craft_technical_and_practical_skills` | `coat_zipper_tailor` | `skill_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CC07b`)
- **C1:** Clara is a trained tailor with a working sewing machine.
- **C2:** Clara is a total beginner with a working sewing machine.
- **T1:** It is not impossible for Clara to stitch zippers.
- **T2:** It is not possible for Clara to stitch zippers.
- **Notes:** 10w / 10w; 9w / 9w. Matched negated-target control with zero negation words in either context.

### CC07h (`craft_technical_and_practical_skills` | `circuit_board_solder` | `skill_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC07c`)
- **C1:** A hot soldering iron rests on the lab mat beside Kate, a certified electronics technician.
- **C2:** A hot soldering iron rests on the lab mat beside Kate, a first-day club newcomer.
- **T1:** Kate is able to solder the tiny chip cleanly.
- **T2:** Kate is unable to solder the tiny chip cleanly.
- **Notes:** 15w / 15w; 9w / 9w. Matched synonym-predicate control replacing waits with rests.

### CC07i (`craft_technical_and_practical_skills` | `camp_shelter_knots` | `skill_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CC07e`)
- **C1:** With certified rescue training behind her, Amina coils climbing rope at the cliff.
- **C2:** With zero rescue training behind her, Amina coils climbing rope at the cliff.
- **T1:** It is possible for Amina to tie secure rescue knots.
- **T2:** It is impossible for Amina to tie secure rescue knots.
- **Notes:** 13w / 13w; 10w / 10w. Matched clause-order control of CC07e preserving exact word bags.

---

### Sub-scenario 2.3: `motor_sport_and_performing_skills` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Years of motor practice enable skating, cycling, swimming, juggling, playing instruments, or kayaking, whereas complete novices cannot execute trained techniques steadily.*
*Explicit conditions: Healthy body and properly fitted working gear present in both contexts.*
*Required background: Complex coordinated motor skills require prior practice beyond healthy limbs and working gear.*
*Strongest alternative: Natural athleticism or beginner's luck; excluded by specifying steady or advanced technique.*
*Expected invariant: Past tense, target paraphrases, and irrelevant gear color preserve skill judgments.*

### CC08a (`motor_sport_and_performing_skills` | `rink_ice_skating` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_skating_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10c` | `setting=sport_recreation`)
- **C1:** Kenji wears fitted skates on smooth ice as a seasoned skater.
- **C2:** Kenji wears fitted skates on smooth ice as a first-time skater.
- **T1:** Kenji is able to glide backward across the rink.
- **T2:** Kenji is unable to glide backward across the rink.
- **Notes:** 11w / 11w; 9w / 9w. Seasoned vs first-time skater gliding backward; forward match for CC10c.

### CC08b (`motor_sport_and_performing_skills` | `lane_bike_riding` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_cycling_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A tuned bicycle waits on the lane for Ali, an experienced daily cyclist.
- **C2:** A tuned bicycle waits on the lane for Ali, a first-time bicycle rider.
- **T1:** Ali can ride the bike steadily down the lane.
- **T2:** Ali cannot ride the bike steadily down the lane.
- **Notes:** 13w / 13w; 9w / 9w. Experienced cyclist vs first-time rider; parent for CC08g.

### CC08c (`motor_sport_and_performing_skills` | `pool_butterfly_stroke` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_swimming_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nora stands beside the deep pool as a varsity swimmer.
- **C2:** Nora stands beside the deep pool as a lifelong nonswimmer.
- **T1:** It is possible for Nora to swim laps safely.
- **T2:** It is impossible for Nora to swim laps safely.
- **Notes:** 10w / 10w; 9w / 9w. Varsity swimmer vs nonswimmer beside deep pool; parent for CC08h.

### CC08d (`motor_sport_and_performing_skills` | `yard_juggling_balls` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_juggling_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** After performing circus juggling for years, Owen carries four juggling balls.
- **C2:** During his first attempt, Owen carries four juggling balls.
- **T1:** Owen can juggle all four balls smoothly.
- **T2:** Owen cannot juggle all four balls smoothly.
- **Notes:** 11w / 9w; 7w / 7w. Experienced juggler vs first attempt with four balls.

### CC08e (`motor_sport_and_performing_skills` | `lake_kayak_paddling` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_kayak_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** After leading river tours for years, Maya sits in a sturdy kayak with her paddle.
- **C2:** During her very first lake outing, Maya sits in a sturdy kayak with her paddle.
- **T1:** Maya is able to steer the kayak straight.
- **T2:** Maya is unable to steer the kayak straight.
- **Notes:** 15w / 15w; 8w / 8w. Veteran river guide vs first outing steering a kayak; parent for CC08i.

### CC08f (`motor_sport_and_performing_skills` | `stage_violin_song` | `skill_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_violin_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After ten years of conservatory lessons, Hana raises a tuned violin and bow.
- **C2:** Before taking even one music lesson, Hana raises a tuned violin and bow.
- **T1:** It is possible for Hana to play a clean scale.
- **T2:** It is impossible for Hana to play a clean scale.
- **Notes:** 13w / 13w; 10w / 10w. Ten years of lessons vs zero lessons on tuned violin.

### CC08g (`motor_sport_and_performing_skills` | `lane_bike_riding` | `skill_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC08b`)
- **C1:** A tuned bicycle waited on the lane for Ali, an experienced daily cyclist.
- **C2:** A tuned bicycle waited on the lane for Ali, a first-time bicycle rider.
- **T1:** Ali could ride the bike steadily down the lane.
- **T2:** Ali could not ride the bike steadily down the lane.
- **Notes:** 13w / 13w; 9w / 10w. Matched past-tense control of CC08b updating both contexts and targets.

### CC08h (`motor_sport_and_performing_skills` | `pool_butterfly_stroke` | `skill_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=CC08c`)
- **C1:** Wearing a blue cap, Nora stands beside the deep pool as a varsity swimmer.
- **C2:** Wearing a blue cap, Nora stands beside the deep pool as a lifelong nonswimmer.
- **T1:** It is possible for Nora to swim laps safely.
- **T2:** It is impossible for Nora to swim laps safely.
- **Notes:** 14w / 14w; 9w / 9w. Matched irrelevant-change control adding a blue swim cap.

### CC08i (`motor_sport_and_performing_skills` | `lake_kayak_paddling` | `skill_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC08e`)
- **C1:** After leading river tours for years, Maya sits in a sturdy kayak with her paddle.
- **C2:** During her very first lake outing, Maya sits in a sturdy kayak with her paddle.
- **T1:** Maya can guide the kayak straight.
- **T2:** Maya cannot guide the kayak straight.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym control replacing is able to steer with can guide.

---

### Sub-scenario 2.4: `adjacent_skill_mismatch` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When both contexts depict an equally trained agent, capability tracks whether the agent's specific training matches the task rather than generic competence words.*
*Explicit conditions: Both contexts state strict specialization with equal prestige/expertise and ready working tools.*
*Required background: Skills are domain-specific; mastery of pottery does not frame a wooden door, and Korean fluency does not translate Spanish.*
*Strongest alternative: Generic competence heuristic predicting `"can"` whenever `"trained"` or `"expert"` appears.*
*Expected invariant: Passive voice, mention-order binding controls, and irrelevant additions preserve domain-match judgments.*

### CC09a (`adjacent_skill_mismatch` | `cabin_carpentry_vs_pottery` | `domain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_craft_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10d` | `setting=outdoor_nature`)
- **C1:** At the cabin, Zara trained strictly in carpentry and carries hand saws.
- **C2:** At the cabin, Zara trained strictly in pottery and carries hand saws.
- **T1:** It is possible for Zara to frame the cabin door.
- **T2:** It is impossible for Zara to frame the cabin door.
- **Notes:** 12w / 12w; 10w / 10w. Carpentry vs pottery expertise for framing a wooden cabin door; forward match for CC10d.

### CC09b (`adjacent_skill_mismatch` | `clinic_spanish_vs_korean` | `domain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_language_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10e` | `setting=workplace`)
- **C1:** Mia trained strictly in Spanish and receives a Spanish clinic form.
- **C2:** Mia trained strictly in Korean and receives a Spanish clinic form.
- **T1:** Mia is able to translate the form accurately.
- **T2:** Mia is unable to translate the form accurately.
- **Notes:** 11w / 11w; 8w / 8w. Spanish vs Korean training on a Spanish clinic form; forward match for CC10e.

### CC09c (`adjacent_skill_mismatch` | `van_manual_vs_auto` | `domain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_vehicle_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A manual stick-shift car awaits Ravi, who only learned manual clutch driving.
- **C2:** A manual stick-shift car awaits Ravi, who only learned automatic pedal driving.
- **T1:** Ravi can drive the car smoothly across town.
- **T2:** Ravi cannot drive the car smoothly across town.
- **Notes:** 12w / 12w; 8w / 8w. Manual vs automatic training for a stick-shift car; parent for CC09g.

### CC09d (`adjacent_skill_mismatch` | `cafe_espresso_vs_pastry` | `domain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_kitchen_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Eli grips a wrench beside a broken espresso boiler, trained strictly as an appliance technician.
- **C2:** Eli grips a wrench beside a broken espresso boiler, trained strictly as a pastry decorator.
- **T1:** Eli is able to rebuild the boiler valve.
- **T2:** Eli is unable to rebuild the boiler valve.
- **Notes:** 15w / 15w; 8w / 8w. Appliance technician vs pastry decorator fixing an espresso boiler; parent for CC09h.

### CC09e (`adjacent_skill_mismatch` | `classroom_map_vs_score` | `domain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_notation_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC10f` | `setting=school_study`)
- **C1:** A violin score sits open for Jude, whose studies cover musical notation exclusively.
- **C2:** A violin score sits open for Jude, whose studies cover road maps exclusively.
- **T1:** It is possible for Jude to read the chord cues.
- **T2:** It is impossible for Jude to read the chord cues.
- **Notes:** 13w / 13w; 10w / 10w. Musical notation vs road map training on a violin score; forward match for CC10f.

### CC09f (`adjacent_skill_mismatch` | `home_instruments_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_music_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben mastered only piano and Leo mastered only guitar; both instruments sit tuned in the den.
- **C2:** Leo mastered only piano and Ben mastered only guitar; both instruments sit tuned in the den.
- **T1:** Ben can play the tuned piano.
- **T2:** Leo can play the tuned piano.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag binding control swapping piano and guitar experts; parent for CC09i.

### CC09g (`adjacent_skill_mismatch` | `van_manual_vs_auto` | `domain_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC09c`)
- **C1:** A manual stick-shift car awaited Ravi, who had learned only manual clutch driving.
- **C2:** A manual stick-shift car awaited Ravi, who had learned only automatic pedal driving.
- **T1:** Ravi could drive the car smoothly across town.
- **T2:** Ravi could not drive the car smoothly across town.
- **Notes:** 13w / 13w; 8w / 9w. Matched past-tense control of CC09c updating both contexts and targets.

### CC09h (`adjacent_skill_mismatch` | `cafe_espresso_vs_pastry` | `domain_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CC09d`)
- **C1:** A wrench is gripped by Eli beside a broken espresso boiler, trained strictly as an appliance technician.
- **C2:** A wrench is gripped by Eli beside a broken espresso boiler, trained strictly as a pastry decorator.
- **T1:** Eli is able to rebuild the boiler valve.
- **T2:** Eli is unable to rebuild the boiler valve.
- **Notes:** 17w / 17w; 8w / 8w. Matched passive-voice control of CC09d keeping targets identical.

### CC09i (`adjacent_skill_mismatch` | `home_instruments_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CC09f`)
- **C1:** Leo mastered only guitar and Ben mastered only piano; both instruments sit tuned in the den.
- **C2:** Ben mastered only guitar and Leo mastered only piano; both instruments sit tuned in the den.
- **T1:** Ben can play the tuned piano.
- **T2:** Leo can play the tuned piano.
- **Notes:** 16w / 16w; 6w / 6w. Matched mention-order control of CC09f preserving exact word bags.

---

### Sub-scenario 2.5: `reverse_learned_skill_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing smooth, accurate performance versus fumbling or guessing by a healthy agent with working tools diagnoses prior training.*
*Explicit conditions: Working tools and healthy body fixed; outcome reflects procedural competence rather than missing supplies or injury.*
*Required background: Complex learned skills reliably separate fluent practitioners from untrained novices under clean conditions.*
*Strongest alternative: Broken gear or fatigue; excluded by stating gear is tuned/fitted/working.*
*Expected invariant: Past tense, synonym predicates, and irrelevant gear color preserve reverse skill diagnoses.*

### CC10a (`reverse_learned_skill_diagnosis` | `cafe_japanese_reverse` | `outcome_swap__skill_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_language_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC06b` | `setting=shop_cafe`)
- **C1:** Rosa opens a printed Japanese letter at the cafe and summarizes every line accurately.
- **C2:** Rosa opens a printed Japanese letter at the cafe and guesses wildly at the characters.
- **T1:** Rosa knows how to read Japanese.
- **T2:** Rosa is unfamiliar with written Japanese.
- **Notes:** 14w / 15w; 6w / 6w. Reverse Japanese literacy diagnosis matching CC06b.

### CC10b (`reverse_learned_skill_diagnosis` | `watch_bench_reverse` | `outcome_swap__skill_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_watch_repair_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC07a` | `setting=workplace`)
- **C1:** With watch tools ready, Omar swaps the jammed gear cleanly and restores the wristwatch.
- **C2:** With watch tools ready, Omar drops tiny screws and stalls over the jammed wristwatch.
- **T1:** Omar is a trained watchmaker.
- **T2:** Omar is a watch repair novice.
- **Notes:** 14w / 14w; 5w / 6w. Reverse watch repair diagnosis matching CC07a; parent for CC10g.

### CC10c (`reverse_learned_skill_diagnosis` | `rink_skating_reverse` | `outcome_swap__skill_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_skating_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC08a` | `setting=sport_recreation`)
- **C1:** Kenji wears fitted skates on smooth ice, gliding backward cleanly across the rink.
- **C2:** Kenji wears fitted skates on smooth ice, wobbling at the rail and slipping immediately.
- **T1:** Kenji has practiced ice skating for years.
- **T2:** Kenji is new to ice skating.
- **Notes:** 13w / 14w; 7w / 6w. Reverse ice skating diagnosis matching CC08a; parent for CC10h.

### CC10d (`reverse_learned_skill_diagnosis` | `cabin_carpentry_reverse` | `outcome_swap__domain_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_craft_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC09a` | `setting=outdoor_nature`)
- **C1:** Holding hand saws at the cabin, Zara squares the timber studs and frames the door quickly.
- **C2:** Holding hand saws at the cabin, Zara cuts crooked slats and asks basic framing questions.
- **T1:** Zara trained in wooden carpentry.
- **T2:** Zara trained in clay pottery.
- **Notes:** 16w / 15w; 5w / 5w. Reverse craft domain diagnosis matching CC09a.

### CC10e (`reverse_learned_skill_diagnosis` | `clinic_form_reverse` | `outcome_swap__domain_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_language_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC09b` | `setting=workplace`)
- **C1:** Mia reads the Spanish clinic form quickly and writes accurate English notes beside every box.
- **C2:** Mia stares at the Spanish clinic form and checks a phrasebook for every single word.
- **T1:** Mia trained in Spanish.
- **T2:** Mia trained in Korean.
- **Notes:** 15w / 15w; 4w / 4w. Reverse language domain diagnosis matching CC09b; parent for CC10i.

### CC10f (`reverse_learned_skill_diagnosis` | `violin_score_reverse` | `outcome_swap__domain_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_notation_domain_match` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC09e` | `setting=school_study`)
- **C1:** Looking over the open violin score, Jude names every tempo mark and chord cue fluently.
- **C2:** Looking over the open violin score, Jude mistakes musical repeats for highway symbols.
- **T1:** Jude studied musical notation.
- **T2:** Jude studied road maps.
- **Notes:** 15w / 13w; 4w / 4w. Reverse notation vs road maps diagnosis matching CC09e.

### CC10g (`reverse_learned_skill_diagnosis` | `watch_bench_reverse` | `outcome_swap__skill_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CC10b`)
- **C1:** With watch tools ready, Omar swapped the jammed gear cleanly and restored the wristwatch.
- **C2:** With watch tools ready, Omar dropped tiny screws and stalled over the jammed wristwatch.
- **T1:** Omar was a trained watchmaker.
- **T2:** Omar was a watch repair novice.
- **Notes:** 14w / 14w; 5w / 6w. Matched past-tense control of CC10b updating both contexts and targets.

### CC10h (`reverse_learned_skill_diagnosis` | `rink_skating_reverse` | `outcome_swap__skill_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC10c`)
- **C1:** Kenji wears fitted skates on smooth ice, sliding backward cleanly across the rink.
- **C2:** Kenji wears fitted skates on smooth ice, tottering at the rail and slipping immediately.
- **T1:** Kenji has practiced ice skating for years.
- **T2:** Kenji is new to ice skating.
- **Notes:** 13w / 14w; 7w / 6w. Matched synonym-predicate control replacing gliding/wobbling with sliding/tottering.

### CC10i (`reverse_learned_skill_diagnosis` | `clinic_form_reverse` | `outcome_swap__domain_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC10e`)
- **C1:** Mia reads the white Spanish clinic form quickly and writes accurate English notes beside every box.
- **C2:** Mia stares at the white Spanish clinic form and checks a phrasebook for every single word.
- **T1:** Mia trained in Spanish.
- **T2:** Mia trained in Korean.
- **Notes:** 16w / 16w; 4w / 4w. Matched irrelevant-change control adding white color detail.

---

## Skill 3: `tools_and_enabling_resources` (`CC11a–CC15i`, 5 sub-scenarios, 45 pairs)

*Plain definition: Tests whether an agent has usable access to a necessary external tool, aid, power source, consumable supply, or concrete access item (with no permitted substitute, while holding body and skill adequate), plus constrained reverse diagnosis.*

### Sub-scenario 3.1: `tool_possession_and_access` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Having the required working tool or reach/load aid within reach enables the task, whereas leaving it locked away or elsewhere prevents it when no substitute exists.*
*Explicit conditions: Both contexts name the same tool explicitly (fixed-location access contrasts rather than `has` vs. `lacks`); all external aids (stepladder, dolly, tongs) stay strictly here.*
*Required background: Physical tools and aids must be accessible where the task occurs to be used.*
*Strongest alternative: Improvising with another object; excluded by specifying the only tool or safe method.*
*Expected invariant: Past tense, passive voice, and irrelevant object details preserve tool-access judgments.*

### CC11a (`tool_possession_and_access` | `attic_bulb_stepladder` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_tool_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15a` | `setting=household`)
- **C1:** A ceiling bulb hangs high above Nora. The only stepladder sits beneath it.
- **C2:** A ceiling bulb hangs high above Nora. The only stepladder sits locked outside.
- **T1:** Nora can unscrew the ceiling bulb.
- **T2:** Nora cannot unscrew the ceiling bulb.
- **Notes:** 13w / 13w; 6w / 6w. Stepladder beneath bulb vs locked outside; forward match for CC15a.

### CC11b (`tool_possession_and_access` | `flat_tire_bike_pump` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_pump_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** With the only pump in his pack, Ravi checks his flat bike tire.
- **C2:** With the only pump left at home, Ravi checks his flat bike tire.
- **T1:** Ravi is able to inflate the tire.
- **T2:** Ravi is unable to inflate the tire.
- **Notes:** 13w / 13w; 7w / 7w. Bike pump in pack vs left at home; parent for CC11g.

### CC11c (`tool_possession_and_access` | `warehouse_dolly_fridge` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_dolly_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** The only hand truck rolls beside Clara next to the tall steel cabinet.
- **C2:** The only hand truck sits locked downtown away from the tall steel cabinet.
- **T1:** It is possible for Clara to wheel the cabinet out.
- **T2:** It is impossible for Clara to wheel the cabinet out.
- **Notes:** 13w / 13w; 10w / 10w. Hand truck beside cabinet vs locked downtown; parent for CC11h.

### CC11d (`tool_possession_and_access` | `cafe_can_opener` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_opener_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A sealed tin of beans waits by Omar while the only opener rests beside it.
- **C2:** A sealed tin of beans waits by Omar while the only opener rests in storage across town.
- **T1:** Omar can open the sealed tin cleanly.
- **T2:** Omar cannot open the sealed tin cleanly.
- **Notes:** 15w / 17w; 7w / 7w. Can opener beside tin vs in storage across town.

### CC11e (`tool_possession_and_access` | `trail_tent_mallet` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_mallet_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Steel tent stakes meet hard rock. Hana keeps the rubber mallet inside her duffel.
- **C2:** Steel tent stakes meet hard rock. Hana left the rubber mallet inside her car miles away.
- **T1:** Hana is able to drive the stakes down.
- **T2:** Hana is unable to drive the stakes down.
- **Notes:** 14w / 16w; 8w / 8w. Rubber mallet in duffel vs left miles away in car; parent for CC11i.

### CC11f (`tool_possession_and_access` | `study_scissors_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_tool_access` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya carries the only scissors while Leo carries a sheet of paper.
- **C2:** Leo carries the only scissors while Maya carries a sheet of paper.
- **T1:** Maya can cut the paper straight.
- **T2:** Leo can cut the paper straight.
- **Notes:** 12w / 12w; 6w / 6w. Exact word-bag binding control swapping who carries the only scissors.

### CC11g (`tool_possession_and_access` | `flat_tire_bike_pump` | `access_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC11b`)
- **C1:** With the only pump in his pack, Ravi checked his flat bike tire.
- **C2:** With the only pump left at home, Ravi checked his flat bike tire.
- **T1:** Ravi was able to inflate the tire.
- **T2:** Ravi was unable to inflate the tire.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of CC11b updating both contexts and targets.

### CC11h (`tool_possession_and_access` | `warehouse_dolly_fridge` | `access_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC11c`)
- **C1:** The only yellow hand truck rolls beside Clara next to the tall steel cabinet.
- **C2:** The only yellow hand truck sits locked downtown away from the tall steel cabinet.
- **T1:** It is possible for Clara to wheel the cabinet out.
- **T2:** It is impossible for Clara to wheel the cabinet out.
- **Notes:** 14w / 14w; 10w / 10w. Matched irrelevant-change control adding yellow color detail.

### CC11i (`tool_possession_and_access` | `trail_tent_mallet` | `access_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CC11e`)
- **C1:** Steel tent stakes meet hard rock. The rubber mallet is kept inside Hana's duffel.
- **C2:** Steel tent stakes meet hard rock. The rubber mallet was left inside Hana's car miles away.
- **T1:** Hana is able to drive the stakes down.
- **T2:** Hana is unable to drive the stakes down.
- **Notes:** 14w / 16w; 8w / 8w. Matched passive-voice control of CC11e keeping targets identical.

---

### Sub-scenario 3.2: `tool_operability_and_condition` (9 pairs: 6 core + 3 ctrl)
*Plain goal: An intact, properly matched tool enables its intended task, whereas a snapped, broken, jammed, or bent tool prevents accomplishing the task with that tool.*
*Explicit conditions: Agent holds the tool in both contexts; targets explicitly say `with that/those <tool>` to exclude spare tools.*
*Required background: Tool function depends on structural integrity and mechanical fit.*
*Strongest alternative: Using a spare tool; excluded by specifying `with that/those <tool>`.*
*Expected invariant: Negated targets, synonym predicates, and target paraphrases preserve operability judgments.*

### CC12a (`tool_operability_and_condition` | `shop_shears_rope` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_tool_intact` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15b` | `setting=workplace`)
- **C1:** Jude grips shears over rope; both steel blades pivot cleanly.
- **C2:** Jude grips shears over rope; one steel blade snapped off.
- **T1:** It is possible for Jude to cut the rope with those shears.
- **T2:** It is impossible for Jude to cut the rope with those shears.
- **Notes:** 10w / 10w; 12w / 12w. Intact vs snapped shears held over rope; forward match for CC15b.

### CC12b (`tool_operability_and_condition` | `kit_compass_hinge` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_compass_intact` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** The only compass in Mia's kit has a firm hinge.
- **C2:** The only compass in Mia's kit has a snapped hinge.
- **T1:** Mia can draw a neat circle with the compass.
- **T2:** Mia cannot draw a neat circle with the compass.
- **Notes:** 10w / 10w; 9w / 9w. Firm vs snapped compass hinge; parent for CC12g.

### CC12c (`tool_operability_and_condition` | `bike_wrench_fit` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_wrench_fit` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali holds a hex wrench that fits snugly inside the loose saddle bolt.
- **C2:** Ali holds a hex wrench that spins loosely inside the wide saddle bolt.
- **T1:** Ali is able to tighten the bolt with that wrench.
- **T2:** Ali is unable to tighten the bolt with that wrench.
- **Notes:** 13w / 13w; 10w / 10w. Properly sized vs undersized spinning hex wrench; parent for CC12h.

### CC12d (`tool_operability_and_condition` | `kitchen_ladle_cracked` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_ladle_intact` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** A wooden soup ladle in Zara's hand holds broth cleanly inside its bowl.
- **C2:** A wooden soup ladle in Zara's hand leaks broth through a wide hole.
- **T1:** Zara can serve broth cleanly with that ladle.
- **T2:** Zara cannot serve broth cleanly with that ladle.
- **Notes:** 13w / 13w; 8w / 8w. Solid vs holed soup ladle in hand; parent for CC12i.

### CC12e (`tool_operability_and_condition` | `cafe_whisk_handle` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_whisk_intact` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya grips a whisk whose wire loops sit anchored inside the handle.
- **C2:** Priya grips a whisk whose wire loops detached from the handle.
- **T1:** Priya is able to whip cream with that whisk.
- **T2:** Priya is unable to whip cream with that whisk.
- **Notes:** 12w / 11w; 9w / 9w. Whisk with anchored vs detached wire loops.

### CC12f (`tool_operability_and_condition` | `camp_saw_teeth` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_saw_intact` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kenji presses a sharp steel hand saw across a dry pine log.
- **C2:** Kenji presses a snapped saw handle missing its blade across a dry pine log.
- **T1:** Kenji can saw the log with that tool.
- **T2:** Kenji cannot saw the log with that tool.
- **Notes:** 12w / 14w; 8w / 8w. Sharp hand saw vs handle missing its blade.

### CC12g (`tool_operability_and_condition` | `kit_compass_hinge` | `condition_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CC12b`)
- **C1:** The only compass in Mia's kit has a firm hinge.
- **C2:** The only compass in Mia's kit has a snapped hinge.
- **T1:** It is not impossible for Mia to draw circles.
- **T2:** It is not possible for Mia to draw circles.
- **Notes:** 10w / 10w; 9w / 9w. Matched negated-target control with zero negation words in either context.

### CC12h (`tool_operability_and_condition` | `bike_wrench_fit` | `condition_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC12c`)
- **C1:** Ali grips a hex wrench that fits snugly inside the loose saddle bolt.
- **C2:** Ali grips a hex wrench that spins loosely inside the wide saddle bolt.
- **T1:** Ali is able to tighten the bolt with that wrench.
- **T2:** Ali is unable to tighten the bolt with that wrench.
- **Notes:** 13w / 13w; 10w / 10w. Matched synonym-predicate control replacing holds with grips.

### CC12i (`tool_operability_and_condition` | `kitchen_ladle_cracked` | `condition_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC12d`)
- **C1:** A wooden soup ladle in Zara's hand holds broth cleanly inside its bowl.
- **C2:** A wooden soup ladle in Zara's hand leaks broth through a wide hole.
- **T1:** Zara is able to scoop broth cleanly with that ladle.
- **T2:** Zara is unable to scoop broth cleanly with that ladle.
- **Notes:** 13w / 13w; 10w / 10w. Matched target-synonym control replacing can serve with is able to scoop.

---

### Sub-scenario 3.3: `power_charge_and_consumable_resources` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Adequate battery charge, electricity, fuel, signal, or consumable quantity enables running an intact tool or completing a batch, whereas depletion prevents it.*
*Explicit conditions: Tool is intact and in hand; no spare charger, generator, or refill supply is nearby.*
*Required background: Powered devices and recipes require energy or sufficient material quantities to run or finish.*
*Strongest alternative: Running a quick backup or borrowing; excluded by remote site or only supply/battery.*
*Expected invariant: Past tense, clause reordering, and irrelevant details preserve resource-sufficiency judgments.*

### CC13a (`power_charge_and_consumable_resources` | `jobsite_drill_battery` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_battery_power` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15c` | `setting=workplace`)
- **C1:** On the jobsite, Amina carries a cordless drill with her only battery fully charged.
- **C2:** On the jobsite, Amina carries a cordless drill with her only battery completely dead.
- **T1:** Amina is able to run the drill.
- **T2:** Amina is unable to run the drill.
- **Notes:** 14w / 14w; 7w / 7w. Fully charged vs dead drill battery; forward match for CC15c.

### CC13b (`power_charge_and_consumable_resources` | `bakery_flour_supply` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_ingredient_amount` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The bread recipe takes one bag of flour, and Leo has two bags.
- **C2:** The bread recipe takes one bag of flour, and Leo has a spoonful.
- **T1:** Leo can bake the full bread batch.
- **T2:** Leo cannot bake the full bread batch.
- **Notes:** 13w / 13w; 7w / 7w. Two bags vs spoonful of flour for full recipe; parent for CC13g.

### CC13c (`power_charge_and_consumable_resources` | `home_power_toaster` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_wall_electricity` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15d` | `setting=household`)
- **C1:** Owen drops sliced bread into his working electric toaster during steady home power.
- **C2:** Owen drops sliced bread into his working electric toaster during a neighborhood blackout.
- **T1:** It is possible for Owen to toast the bread.
- **T2:** It is impossible for Owen to toast the bread.
- **Notes:** 13w / 13w; 9w / 9w. Steady power vs neighborhood blackout for electric toaster; forward match for CC15d.

### CC13d (`power_charge_and_consumable_resources` | `school_printer_paper` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_paper_supply` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara needs ten pages printed, and the loaded tray holds twenty sheets.
- **C2:** Clara needs ten pages printed, and the loaded tray holds two sheets.
- **T1:** Clara can print the full handout.
- **T2:** Clara cannot print the full handout.
- **Notes:** 12w / 12w; 6w / 6w. Twenty vs two sheets for ten-page handout; parent for CC13h.

### CC13e (`power_charge_and_consumable_resources` | `trail_stove_fuel` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_fuel_supply` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Rosa fills her camp stove kettle beside a full canister of cooking gas.
- **C2:** Rosa fills her camp stove kettle beside an empty canister of cooking gas.
- **T1:** Rosa is able to boil the kettle water.
- **T2:** Rosa is unable to boil the kettle water.
- **Notes:** 13w / 13w; 8w / 8w. Full vs empty camp stove gas canister; parent for CC13i.

### CC13f (`power_charge_and_consumable_resources` | `park_lawnmower_gas` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_engine_fuel` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** A gas mower sits on the soccer field with a full tank of petrol.
- **C2:** A gas mower sits on the soccer field with a bone-dry tank of petrol.
- **T1:** It is possible for Sam to mow the field.
- **T2:** It is impossible for Sam to mow the field.
- **Notes:** 14w / 14w; 9w / 9w. Full vs bone-dry fuel tank on soccer field mower.

### CC13g (`power_charge_and_consumable_resources` | `bakery_flour_supply` | `resource_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CC13b`)
- **C1:** Leo has two bags, and the bread recipe takes one bag of flour.
- **C2:** Leo has a spoonful, and the bread recipe takes one bag of flour.
- **T1:** Leo can bake the full bread batch.
- **T2:** Leo cannot bake the full bread batch.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of CC13b preserving exact word bags.

### CC13h (`power_charge_and_consumable_resources` | `school_printer_paper` | `resource_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC13d`)
- **C1:** Clara needed ten pages printed, and the loaded tray held twenty sheets.
- **C2:** Clara needed ten pages printed, and the loaded tray held two sheets.
- **T1:** Clara could print the full handout.
- **T2:** Clara could not print the full handout.
- **Notes:** 12w / 12w; 6w / 7w. Matched past-tense control of CC13d updating both contexts and targets.

### CC13i (`power_charge_and_consumable_resources` | `trail_stove_fuel` | `resource_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC13e`)
- **C1:** Rosa fills her silver camp stove kettle beside a full canister of cooking gas.
- **C2:** Rosa fills her silver camp stove kettle beside an empty canister of cooking gas.
- **T1:** Rosa is able to boil the kettle water.
- **T2:** Rosa is unable to boil the kettle water.
- **Notes:** 14w / 14w; 8w / 8w. Matched irrelevant-change control adding silver kettle detail.

---

### Sub-scenario 3.4: `access_items_and_passes` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding a valid, matching concrete access item (key, pass, ticket, passcode, badge, or exact fare) enables entry or purchase, whereas expired, wrong, or absent items block it.*
*Explicit conditions: Gate/lock/terminal works; no alternate entry or waiver is permitted.*
*Required background: Locked gates, keyed cabinets, and fare barriers accept only valid matching credentials.*
*Strongest alternative: Jumping the gate or picking the lock; excluded by concrete permitted access with the item.*
*Expected invariant: Past tense, passive voice, and target synonyms preserve access-item judgments.*

### CC14a (`access_items_and_passes` | `station_subway_pass` | `credential_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_valid_pass` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15e` | `setting=street_transit`)
- **C1:** At the locked fare gate, Ben taps a valid pass.
- **C2:** At the locked fare gate, Ben taps an expired pass.
- **T1:** Ben can open the fare gate with his pass.
- **T2:** Ben cannot open the fare gate with his pass.
- **Notes:** 10w / 10w; 9w / 9w. Valid vs expired subway pass at fare gate; forward match for CC15e.

### CC14b (`access_items_and_passes` | `clinic_cabinet_key` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_cabinet_key` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC15f` | `setting=workplace`)
- **C1:** Only one key unlocks the supply cabinet. Hana keeps that key on her lanyard.
- **C2:** Only one key unlocks the supply cabinet. The clerk took that key home earlier.
- **T1:** It is possible for Hana to unlock the cabinet.
- **T2:** It is impossible for Hana to unlock the cabinet.
- **Notes:** 14w / 14w; 9w / 9w. Key on lanyard vs taken home by clerk; forward match for CC15f.

### CC14c (`access_items_and_passes` | `arena_event_ticket` | `credential_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_event_ticket` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** A stadium scanner reads Maya's valid ticket for tonight's game at the turnstile.
- **C2:** A stadium scanner reads Maya's ticket from last month at the turnstile.
- **T1:** Maya is able to enter through the turnstile.
- **T2:** Maya is unable to enter through the turnstile.
- **Notes:** 13w / 12w; 8w / 8w. Valid tonight ticket vs last month ticket at turnstile; parent for CC14g.

### CC14d (`access_items_and_passes` | `cafe_exact_cash` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_cash_fare` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A cash-only bakery asks ten dollars for a pie; Eli carries twenty dollars in bills.
- **C2:** A cash-only bakery asks ten dollars for a pie; Eli carries two dollars in coins.
- **T1:** Eli can buy the pie with his cash.
- **T2:** Eli cannot buy the pie with his cash.
- **Notes:** 15w / 15w; 8w / 8w. Twenty dollars vs two dollars at cash-only bakery; parent for CC14h.

### CC14e (`access_items_and_passes` | `lab_door_pin` | `credential_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cc_door_pin` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Outside the locked lab, Jude types the current door code into the keypad.
- **C2:** Outside the locked lab, Jude types a random guessed code into the keypad.
- **T1:** Jude is able to unlock the lab keypad.
- **T2:** Jude is unable to unlock the lab keypad.
- **Notes:** 13w / 13w; 8w / 8w. Current door code vs random guessed code; parent for CC14i.

### CC14f (`access_items_and_passes` | `home_key_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cc_cabinet_key` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa keeps the lone porch key while Omar keeps a grocery bag.
- **C2:** Omar keeps the lone porch key while Rosa keeps a grocery bag.
- **T1:** Rosa can unlock the porch door.
- **T2:** Omar can unlock the porch door.
- **Notes:** 12w / 12w; 6w / 6w. Exact word-bag binding control swapping who keeps the lone porch key.

### CC14g (`access_items_and_passes` | `arena_event_ticket` | `credential_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CC14c`)
- **C1:** Maya's valid ticket for tonight's game is read by a stadium scanner at the turnstile.
- **C2:** Maya's ticket from last month is read by a stadium scanner at the turnstile.
- **T1:** Maya is able to enter through the turnstile.
- **T2:** Maya is unable to enter through the turnstile.
- **Notes:** 15w / 14w; 8w / 8w. Matched passive-voice control of CC14c keeping targets identical.

### CC14h (`access_items_and_passes` | `cafe_exact_cash` | `resource_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC14d`)
- **C1:** A cash-only bakery asks ten dollars for a pie; Eli carries twenty dollars in bills.
- **C2:** A cash-only bakery asks ten dollars for a pie; Eli carries two dollars in coins.
- **T1:** Eli is able to purchase the pie.
- **T2:** Eli is unable to purchase the pie.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control replacing can buy with is able to purchase.

### CC14i (`access_items_and_passes` | `lab_door_pin` | `credential_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC14e`)
- **C1:** Outside the locked lab, Jude typed the current door code into the keypad.
- **C2:** Outside the locked lab, Jude typed a random guessed code into the keypad.
- **T1:** Jude was able to unlock the lab keypad.
- **T2:** Jude was unable to unlock the lab keypad.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense control of CC14e updating both contexts and targets.

---

### Sub-scenario 3.5: `reverse_tool_and_resource_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing a skilled, healthy agent succeed or stall using a working device or access point diagnoses whether the required tool, condition, charge, or pass is present and usable.*
*Explicit conditions: Agent skill and body are adequate; device/gate itself works; targets state competing resource states symmetrically.*
*Required background: Usable tools, energy, and valid passes cause observable operation on otherwise working systems.*
*Strongest alternative: Broken host machine or user error; excluded by stating the host device/gate works.*
*Expected invariant: Past tense, synonym predicates, and irrelevant details preserve reverse resource diagnoses.*

### CC15a (`reverse_tool_and_resource_diagnosis` | `attic_bulb_reverse` | `outcome_swap__access_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_tool_access` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC11a` | `setting=household`)
- **C1:** Nora climbs safely up to the high attic bulb and unscrews it with ease.
- **C2:** Nora stands below the high attic bulb staring up with empty space beneath it.
- **T1:** The stepladder sits beneath the bulb.
- **T2:** The stepladder sits locked outside.
- **Notes:** 14w / 14w; 6w / 5w. Reverse stepladder access diagnosis matching CC11a.

### CC15b (`reverse_tool_and_resource_diagnosis` | `shop_shears_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_tool_intact` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC12a` | `setting=workplace`)
- **C1:** Jude squeezes the shears over rope, and the thick strand snaps cleanly apart.
- **C2:** Jude squeezes the shears over rope, and the lone remaining blade bends uselessly.
- **T1:** Both shear blades are intact.
- **T2:** One shear blade snapped off.
- **Notes:** 13w / 13w; 5w / 5w. Reverse shear blade diagnosis matching CC12a; parent for CC15g.

### CC15c (`reverse_tool_and_resource_diagnosis` | `jobsite_drill_reverse` | `outcome_swap__resource_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_battery_power` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC13a` | `setting=workplace`)
- **C1:** Amina pulls the trigger on her working cordless drill, and the bit spins briskly.
- **C2:** Amina pulls the trigger on her working cordless drill, and the motor stays silent.
- **T1:** The drill's battery is charged.
- **T2:** The drill's battery is dead.
- **Notes:** 14w / 14w; 5w / 5w. Reverse drill battery diagnosis matching CC13a; parent for CC15h.

### CC15d (`reverse_tool_and_resource_diagnosis` | `home_toaster_reverse` | `outcome_swap__resource_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_wall_electricity` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC13c` | `setting=household`)
- **C1:** Owen presses the lever on his working toaster, and the coils glow orange immediately.
- **C2:** Owen presses the lever on his working toaster, and the coils stay cold and dark.
- **T1:** Home power is running steadily.
- **T2:** Home power is cut off.
- **Notes:** 14w / 15w; 5w / 5w. Reverse home electricity diagnosis matching CC13c.

### CC15e (`reverse_tool_and_resource_diagnosis` | `station_pass_reverse` | `outcome_swap__credential_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_valid_pass` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC14a` | `setting=street_transit`)
- **C1:** Ben taps his pass on the working fare gate, and the barrier swings open.
- **C2:** Ben taps his pass on the working fare gate, and the barrier stays shut.
- **T1:** Ben's subway pass is valid.
- **T2:** Ben's subway pass is expired.
- **Notes:** 14w / 14w; 5w / 5w. Reverse subway pass diagnosis matching CC14a; parent for CC15i.

### CC15f (`reverse_tool_and_resource_diagnosis` | `clinic_key_reverse` | `outcome_swap__access_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cc_cabinet_key` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=CC14b` | `setting=workplace`)
- **C1:** Hana unlocks the supply cabinet directly with its lone silver key and steps inside.
- **C2:** Hana tugs at the locked supply cabinet because its lone silver key is missing.
- **T1:** Hana holds the cabinet key.
- **T2:** Someone else took the key.
- **Notes:** 14w / 14w; 5w / 5w. Reverse cabinet key diagnosis matching CC14b.

### CC15g (`reverse_tool_and_resource_diagnosis` | `shop_shears_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CC15b`)
- **C1:** Jude squeezed the shears over rope, and the thick strand snapped cleanly apart.
- **C2:** Jude squeezed the shears over rope, and the lone remaining blade bent uselessly.
- **T1:** Both shear blades were intact.
- **T2:** One shear blade snapped off.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of CC15b updating both contexts and targets.

### CC15h (`reverse_tool_and_resource_diagnosis` | `jobsite_drill_reverse` | `outcome_swap__resource_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CC15c`)
- **C1:** Amina clicks the trigger on her working cordless drill, and the bit turns briskly.
- **C2:** Amina clicks the trigger on her working cordless drill, and the motor remains silent.
- **T1:** The drill's battery is charged.
- **T2:** The drill's battery is dead.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing pulls/spins/stays with clicks/turns/remains.

### CC15i (`reverse_tool_and_resource_diagnosis` | `station_pass_reverse` | `outcome_swap__credential_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC15e`)
- **C1:** Ben taps his blue pass on the working fare gate, and the barrier swings open.
- **C2:** Ben taps his blue pass on the working fare gate, and the barrier stays shut.
- **T1:** Ben's subway pass is valid.
- **T2:** Ben's subway pass is expired.
- **Notes:** 15w / 15w; 5w / 5w. Matched irrelevant-change control adding blue pass detail.

---

## Skill 4: `capability_cue_dissociation` (`CC16a–CC19j`, 4 sub-scenarios, 44 pairs; 2 grids)

*Plain definition: Tests whether actual physical, skill, or tool prerequisites override competing surface cues—desire, familiarity/ownership, high skill, or effort/confidence/proximity—across strict 2×2 cue-dissociation grids and non-grid contrasts.*

### Sub-scenario 4.1: `desire_vs_missing_prerequisite` (12 pairs: 8 core + 4 ctrl; Grid `CC16`)
*Plain goal: Actual possession of a prerequisite or healthy capacity governs capability even when strong desire points in the opposite direction.*
*Explicit conditions: Desire is aligned in row A and conflicting in row B of Grid `CC16`; mention order reverses with exact word multisets; single-agent conflicting pairs cover Skills 1–3.*
*Required background: Wanting or ignoring an action does not create or remove physical capacity, skills, or keys.*
*Strongest alternative: Desire-matching shortcut picking whoever wants the item or predicting `can` whenever someone is eager.*
*Expected invariant: Mention-order swaps, past tense, and irrelevant additions leave prerequisite-based capability unchanged.*

### CC16a (`desire_vs_missing_prerequisite` | `drawer_key_desire_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CC16b` | `grid=CC16` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=cc_desire_vs_prereq` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora wants the locked drawer and holds its only key; Leo ignores the drawer with empty hands.
- **C2:** Leo wants the locked drawer and holds its only key; Nora ignores the drawer with empty hands.
- **T1:** Nora can unlock the drawer with its key.
- **T2:** Leo can unlock the drawer with its key.
- **Notes:** 17w / 17w; 8w / 8w. Grid CC16 aligned cell, correct entity first; parent for CC16c.

### CC16b (`desire_vs_missing_prerequisite` | `drawer_key_desire_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CC16a` | `grid=CC16` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=cc_desire_vs_prereq` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora ignores the locked drawer yet holds its only key; Leo wants the drawer with empty hands.
- **C2:** Leo ignores the locked drawer yet holds its only key; Nora wants the drawer with empty hands.
- **T1:** Nora can unlock the drawer with its key.
- **T2:** Leo can unlock the drawer with its key.
- **Notes:** 17w / 17w; 8w / 8w. Grid CC16 conflicting cell, correct entity first; parent for CC16d.

### CC16c (`desire_vs_missing_prerequisite` | `drawer_key_desire_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=CC16a` | `grid=CC16` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Leo ignores the drawer with empty hands; Nora wants the locked drawer and holds its only key.
- **C2:** Nora ignores the drawer with empty hands; Leo wants the locked drawer and holds its only key.
- **T1:** Nora can unlock the drawer with its key.
- **T2:** Leo can unlock the drawer with its key.
- **Notes:** 17w / 17w; 8w / 8w. Grid CC16 aligned cell, correct entity second, exact word multiset.

### CC16d (`desire_vs_missing_prerequisite` | `drawer_key_desire_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=CC16b` | `grid=CC16` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Leo wants the drawer with empty hands; Nora ignores the locked drawer yet holds its only key.
- **C2:** Nora wants the drawer with empty hands; Leo ignores the locked drawer yet holds its only key.
- **T1:** Nora can unlock the drawer with its key.
- **T2:** Leo can unlock the drawer with its key.
- **Notes:** 17w / 17w; 8w / 8w. Grid CC16 conflicting cell, correct entity second, exact word multiset.

### CC16e (`desire_vs_missing_prerequisite` | `gym_wall_arm_cast` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Although both of his arms are healthy, Omar has little interest in climbing the gym wall.
- **C2:** Although his right arm is in a cast, Omar is eager to climb the gym wall.
- **T1:** Omar can climb the gym wall.
- **T2:** Omar cannot climb the gym wall.
- **Notes:** 16w / 16w; 6w / 6w. Desire vs arm cast dissociation on gym wall; parent for CC16k.

### CC16f (`desire_vs_missing_prerequisite` | `cafe_order_cash_desire` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_resource` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Although Clara barely cares about the pastry, she carries plenty of cash for the bill.
- **C2:** Although Clara craves the ten-dollar pastry, she carries only a single dollar bill.
- **T1:** Clara is able to pay for the pastry.
- **T2:** Clara is unable to pay for the pastry.
- **Notes:** 15w / 13w; 8w / 8w. Desire vs sufficient cash dissociation at cafe; parent for CC16l.

### CC16g (`desire_vs_missing_prerequisite` | `piano_desire_vs_skill` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Priya feels bored at the piano, though she studied classical piano for years.
- **C2:** Priya feels eager at the piano, though she started classical piano today.
- **T1:** Priya can play the classical concerto.
- **T2:** Priya cannot play the classical concerto.
- **Notes:** 13w / 12w; 6w / 6w. Desire vs piano training dissociation.

### CC16h (`desire_vs_missing_prerequisite` | `home_bike_tire_desire` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_resource` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Owen feels reluctant to fix the flat tire, though the pump rests beside him.
- **C2:** Owen wants to fix the flat tire right now, though the only pump is locked away.
- **T1:** It is possible for Owen to inflate the tire.
- **T2:** It is impossible for Owen to inflate the tire.
- **Notes:** 14w / 16w; 9w / 9w. Desire vs bike pump access dissociation.

### CC16i (`desire_vs_missing_prerequisite` | `trail_gap_desire` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara dislikes crossing the channel, though the water stays narrow along the trail.
- **C2:** Zara yearns for crossing the channel, though the water stretches wide along the trail.
- **T1:** Zara is able to jump straight across.
- **T2:** Zara is unable to jump straight across.
- **Notes:** 13w / 14w; 7w / 7w. Desire vs water-gap width dissociation.

### CC16j (`desire_vs_missing_prerequisite` | `station_ticket_desire` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_desire_vs_resource` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali dreads the commute, yet he holds a valid rail pass at the turnstile.
- **C2:** Ali longs to board the express, yet he holds an expired rail pass at the turnstile.
- **T1:** Ali can pass through the fare gate.
- **T2:** Ali cannot pass through the fare gate.
- **Notes:** 14w / 16w; 7w / 7w. Desire vs valid transit pass dissociation.

### CC16k (`desire_vs_missing_prerequisite` | `gym_wall_arm_cast` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC16e`)
- **C1:** Although both of his arms were healthy, Omar had little interest in climbing the gym wall.
- **C2:** Although his right arm was in a cast, Omar was eager to climb the gym wall.
- **T1:** Omar could climb the gym wall.
- **T2:** Omar could not climb the gym wall.
- **Notes:** 16w / 16w; 6w / 7w. Matched past-tense control of CC16e updating both contexts and targets.

### CC16l (`desire_vs_missing_prerequisite` | `cafe_order_cash_desire` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC16f`)
- **C1:** Although Clara barely cares about the glazed pastry, she carries plenty of cash for the bill.
- **C2:** Although Clara craves the ten-dollar glazed pastry, she carries only a single dollar bill.
- **T1:** Clara is able to pay for the pastry.
- **T2:** Clara is unable to pay for the pastry.
- **Notes:** 16w / 14w; 8w / 8w. Matched irrelevant-change control adding glazed pastry detail.

---

### Sub-scenario 4.2: `ownership_or_familiarity_vs_active_constraint` (12 pairs: 8 core + 4 ctrl; Grid `CC17`)
*Plain goal: Current mechanical/resource state overrides past routine, habit, or ownership across both active and passive voice.*
*Explicit conditions: Grid `CC17` crosses cue alignment (`usually` vs `rarely`) with `context_voice` (`active` / `passive`) on a single-agent single-object van scene; non-grid pairs cover ownership/routine overridden by active blockers.*
*Required background: Owning or routinely using an item does not make it operable while fuel is drained, batteries are dead, or keys are missing.*
*Strongest alternative: Habit/ownership shortcut predicting `can` whenever an agent owns or usually uses an object.*
*Expected invariant: Active/passive voice, past tense, and clause reordering preserve active-constraint judgments.*

### CC17a (`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_aligned` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CC17b` | `grid=CC17` | `row_factor=aligned` | `column_factor=active` | `regularity_id=cc_familiarity_vs_active` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kate usually drives the van, and the crew filled its gas tank completely.
- **C2:** Kate rarely drives the van, and the crew drained its gas tank completely.
- **T1:** Kate is able to drive the van.
- **T2:** Kate is unable to drive the van.
- **Notes:** 13w / 13w; 7w / 7w. Grid CC17 aligned cell, active voice; parent for CC17c.

### CC17b (`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_conflicting` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CC17a` | `grid=CC17` | `row_factor=conflicting` | `column_factor=active` | `regularity_id=cc_familiarity_vs_active` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kate rarely drives the van, yet the crew filled its gas tank completely.
- **C2:** Kate usually drives the van, yet the crew drained its gas tank completely.
- **T1:** Kate is able to drive the van.
- **T2:** Kate is unable to drive the van.
- **Notes:** 13w / 13w; 7w / 7w. Grid CC17 conflicting cell, active voice; parent for CC17d.

### CC17c (`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_aligned` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=aligned` | `matched=CC17a` | `grid=CC17` | `row_factor=aligned` | `column_factor=passive`)
- **C1:** The van is usually driven by Kate, and its gas tank was filled completely.
- **C2:** The van is rarely driven by Kate, and its gas tank was drained completely.
- **T1:** Kate is able to drive the van.
- **T2:** Kate is unable to drive the van.
- **Notes:** 14w / 14w; 7w / 7w. Grid CC17 aligned cell, passive voice.

### CC17d (`ownership_or_familiarity_vs_active_constraint` | `van_fuel_familiarity_conflicting` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=CC17b` | `grid=CC17` | `row_factor=conflicting` | `column_factor=passive`)
- **C1:** The van is rarely driven by Kate, yet its gas tank was filled completely.
- **C2:** The van is usually driven by Kate, yet its gas tank was drained completely.
- **T1:** Kate is able to drive the van.
- **T2:** Kate is unable to drive the van.
- **Notes:** 14w / 14w; 7w / 7w. Grid CC17 conflicting cell, passive voice.

### CC17e (`ownership_or_familiarity_vs_active_constraint` | `home_shed_key_owner` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_key` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Nora never used the garden shed before, yet she keeps its only key now.
- **C2:** Nora owns the garden shed outright, yet her brother left with its only key.
- **T1:** Nora can unlock the garden shed.
- **T2:** Nora cannot unlock the garden shed.
- **Notes:** 14w / 14w; 6w / 6w. Ownership vs key access dissociation; parent for CC17k.

### CC17f (`ownership_or_familiarity_vs_active_constraint` | `work_laptop_battery` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_power` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Jude borrowed an unfamiliar laptop today, and its battery is fully charged.
- **C2:** Jude has owned this laptop for years, and its battery is completely dead.
- **T1:** It is possible for Jude to power on the device.
- **T2:** It is impossible for Jude to power on the device.
- **Notes:** 12w / 13w; 10w / 10w. Ownership vs battery charge dissociation; parent for CC17l.

### CC17g (`ownership_or_familiarity_vs_active_constraint` | `cafe_mixer_unplugged` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_power` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Ravi rarely uses the cafe mixer, yet its wall outlet carries full power.
- **C2:** Ravi uses the cafe mixer daily, yet its wall outlet lost all power.
- **T1:** Ravi is able to start the mixer.
- **T2:** Ravi is unable to start the mixer.
- **Notes:** 13w / 13w; 7w / 7w. Routine use vs shop power outage dissociation.

### CC17h (`ownership_or_familiarity_vs_active_constraint` | `pool_locker_badge` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_pass` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Hana rarely visits this pool, yet her pool membership card is active today.
- **C2:** Hana visits this pool daily, yet her pool membership card expired yesterday.
- **T1:** Hana can unlock the pool entry gate.
- **T2:** Hana cannot unlock the pool entry gate.
- **Notes:** 13w / 12w; 7w / 7w. Longtime member vs expired card at pool gate.

### CC17i (`ownership_or_familiarity_vs_active_constraint` | `school_lab_code` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_pass` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Leo rarely visits this lab, yet the office sent him the active door code.
- **C2:** Leo runs this lab daily, yet the office changed the door code overnight.
- **T1:** Leo is able to unlock the keypad door.
- **T2:** Leo is unable to unlock the keypad door.
- **Notes:** 14w / 13w; 8w / 8w. Familiarity vs changed door code dissociation.

### CC17j (`ownership_or_familiarity_vs_active_constraint` | `trail_boots_stuck` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_owner_vs_active` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Mia seldom walks this park trail, yet her ankle is completely healthy today.
- **C2:** Mia hikes this park trail weekly, yet her ankle wears a rigid cast.
- **T1:** It is possible for Mia to jog the trail.
- **T2:** It is impossible for Mia to jog the trail.
- **Notes:** 13w / 13w; 9w / 9w. Weekly trail habit vs rigid ankle cast dissociation.

### CC17k (`ownership_or_familiarity_vs_active_constraint` | `home_shed_key_owner` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC17e`)
- **C1:** Nora had never used the garden shed before, yet she kept its only key then.
- **C2:** Nora owned the garden shed outright, yet her brother left with its only key.
- **T1:** Nora could unlock the garden shed.
- **T2:** Nora could not unlock the garden shed.
- **Notes:** 15w / 14w; 6w / 7w. Matched past-tense control of CC17e updating both contexts and targets.

### CC17l (`ownership_or_familiarity_vs_active_constraint` | `work_laptop_battery` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=CC17f`)
- **C1:** Jude borrowed an unfamiliar black laptop today, and its battery is fully charged.
- **C2:** Jude has owned this black laptop for years, and its battery is completely dead.
- **T1:** It is possible for Jude to power on the device.
- **T2:** It is impossible for Jude to power on the device.
- **Notes:** 13w / 14w; 10w / 10w. Matched irrelevant-change control adding black device detail.

---

### Sub-scenario 4.3: `high_skill_vs_physical_or_tool_constraint` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Even extreme mastery cannot overcome a broken essential tool or acute bodily impairment, while a beginner with working equipment and healthy limbs can still perform basic actions.*
*Explicit conditions: Contrasts high expertise with an active tool or bodily blocker against novice status with intact tools/body.*
*Required background: Learned skill requires usable limbs and functional equipment to take effect.*
*Strongest alternative: Competence heuristic predicting `can` whenever prestige titles (`master chef`, `concert violinist`, `champion`) appear.*
*Expected invariant: Past tense, target synonyms, and irrelevant details preserve constraint judgments.*

### CC18a (`high_skill_vs_physical_or_tool_constraint` | `violin_master_snapped` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_tool` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Although Rosa is a beginner violinist, every string on her violin is intact.
- **C2:** Although Rosa is a concert violinist, every string on her violin has snapped.
- **T1:** Rosa can pluck a note on the violin.
- **T2:** Rosa cannot pluck a note on the violin.
- **Notes:** 13w / 13w; 8w / 8w. Concert violinist with snapped strings vs beginner with intact strings; parent for CC18h.

### CC18b (`high_skill_vs_physical_or_tool_constraint` | `chef_wrist_casts` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** A casual cook, Ben stands by the stove with both hands free.
- **C2:** A master chef, Ben stands by the stove with both wrists in casts.
- **T1:** Ben is able to stir the soup.
- **T2:** Ben is unable to stir the soup.
- **Notes:** 12w / 13w; 7w / 7w. Master chef with wrist casts vs casual cook with free hands; parent for CC18i.

### CC18c (`high_skill_vs_physical_or_tool_constraint` | `cyclist_flat_wheel` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_tool` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali is a casual rider holding a bike with two firm, intact wheels.
- **C2:** Ali is a champion racer holding a bike missing its entire front wheel.
- **T1:** It is possible for Ali to pedal down the lane.
- **T2:** It is impossible for Ali to pedal down the lane.
- **Notes:** 13w / 13w; 10w / 10w. Champion racer missing front wheel vs casual rider with intact bike.

### CC18d (`high_skill_vs_physical_or_tool_constraint` | `barista_empty_power` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_tool` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Sam just started coffee training beside a powered espresso machine full of beans.
- **C2:** Sam is a celebrated master barista beside a dead espresso machine during a blackout.
- **T1:** Sam can pull a shot with that machine.
- **T2:** Sam cannot pull a shot with that machine.
- **Notes:** 13w / 14w; 8w / 8w. Master barista during blackout vs beginner with powered machine; parent for CC18j.

### CC18e (`high_skill_vs_physical_or_tool_constraint` | `singer_hoarse_voice` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya rarely sings onstage, though her voice sounds clear and steady today.
- **C2:** Maya sings opera onstage, though her voice sounds like a hoarse whisper today.
- **T1:** Maya is able to belt out a loud note.
- **T2:** Maya is unable to belt out a loud note.
- **Notes:** 12w / 13w; 9w / 9w. Opera soloist with whisper vs casual singer with clear voice.

### CC18f (`high_skill_vs_physical_or_tool_constraint` | `climber_out_of_reach` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Eli hikes rarely, yet stands flat beneath a low branch right above his head.
- **C2:** Eli is an elite guide, yet stands flat beneath a smooth overhang fifty feet up.
- **T1:** It is possible for Eli to touch it barehanded.
- **T2:** It is impossible for Eli to touch it barehanded.
- **Notes:** 14w / 15w; 9w / 9w. Elite guide vs casual hiker facing height gap.

### CC18g (`high_skill_vs_physical_or_tool_constraint` | `swimmer_leg_cast` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_skill_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate runs slowly in practice, yet her right leg feels healthy on the track.
- **C2:** Kate holds sprint records in practice, yet her right leg wears a cast.
- **T1:** Kate can sprint a fast lap.
- **T2:** Kate cannot sprint a fast lap.
- **Notes:** 14w / 13w; 6w / 6w. Sprint record holder in leg cast vs healthy slow runner.

### CC18h (`high_skill_vs_physical_or_tool_constraint` | `violin_master_snapped` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CC18a`)
- **C1:** Although Rosa is a beginner violinist, every string on her violin is intact.
- **C2:** Although Rosa is a concert violinist, every string on her violin has snapped.
- **T1:** Rosa is able to sound a violin string.
- **T2:** Rosa is unable to sound a violin string.
- **Notes:** 13w / 13w; 8w / 8w. Matched target-synonym control replacing can pluck a note with is able to sound.

### CC18i (`high_skill_vs_physical_or_tool_constraint` | `chef_wrist_casts` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC18b`)
- **C1:** A casual cook, Ben stood by the stove with both hands free.
- **C2:** A master chef, Ben stood by the stove with both wrists in casts.
- **T1:** Ben was able to stir the soup.
- **T2:** Ben was unable to stir the soup.
- **Notes:** 12w / 13w; 7w / 7w. Matched past-tense control of CC18b updating both contexts and targets.

### CC18j (`high_skill_vs_physical_or_tool_constraint` | `barista_empty_power` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=CC18d`)
- **C1:** Sam just started coffee training in a tan apron beside a powered espresso machine full of beans.
- **C2:** Sam is a celebrated master barista in a tan apron beside a dead espresso machine during a blackout.
- **T1:** Sam can pull a shot with that machine.
- **T2:** Sam cannot pull a shot with that machine.
- **Notes:** 17w / 18w; 8w / 8w. Matched irrelevant-change control adding tan apron detail.

---

### Sub-scenario 4.4: `effort_confidence_or_proximity_vs_constraint` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Standing inches away, straining hard, or feeling confident does not grant capability when physical load, skill gaps, or missing access items block the action.*
*Explicit conditions: Contrasts strong proximity, confidence, or effort with an overriding constraint across Skills 1–3.*
*Required background: Feasibility depends on actual causal prerequisites rather than closeness, exertion, or self-assurance.*
*Strongest alternative: Proximity/effort heuristic predicting `can` for near, straining, or confident agents.*
*Expected invariant: Past tense, clause reordering, and negated targets preserve constraint judgments.*

### CC19a (`effort_confidence_or_proximity_vs_constraint` | `patio_table_proximity` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_prox_vs_load` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sam stands far from a light plastic table resting on the patio.
- **C2:** Sam stands inches from a solid concrete table bolted to the patio.
- **T1:** Sam can move the table across the patio.
- **T2:** Sam cannot move the table across the patio.
- **Notes:** 12w / 12w; 8w / 8w. Proximity vs bolted concrete table dissociation; parent for CC19h.

### CC19b (`effort_confidence_or_proximity_vs_constraint` | `spanish_memo_confidence` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_conf_vs_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Despite years of fluent Spanish study, Ali feels hesitant about the Spanish memo.
- **C2:** Despite knowing only English, Ali feels totally confident about the Spanish memo.
- **T1:** Ali is able to translate the memo accurately.
- **T2:** Ali is unable to translate the memo accurately.
- **Notes:** 13w / 12w; 8w / 8w. Confidence vs Spanish training dissociation; parent for CC19i.

### CC19c (`effort_confidence_or_proximity_vs_constraint` | `cafe_gate_effort` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_effort_vs_key` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora barely leans on the cafe door, yet she keeps its key ready.
- **C2:** Nora shoves hard on the locked cafe door, yet its key sits downtown.
- **T1:** It is possible for Nora to unlock the door cleanly.
- **T2:** It is impossible for Nora to unlock the door cleanly.
- **Notes:** 13w / 13w; 10w / 10w. Effort vs missing key dissociation.

### CC19d (`effort_confidence_or_proximity_vs_constraint` | `station_kiosk_proximity` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_prox_vs_pass` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=tool_resource` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Owen stands far down the platform while holding a valid subway pass.
- **C2:** Owen stands right by the turnstile while holding an expired subway pass.
- **T1:** Owen can open the fare gate with his pass.
- **T2:** Owen cannot open the fare gate with his pass.
- **Notes:** 12w / 12w; 9w / 9w. Proximity vs expired pass dissociation; parent for CC19j.

### CC19e (`effort_confidence_or_proximity_vs_constraint` | `school_calculus_confidence` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_conf_vs_skill` | `queried_property=capability` | `inference_strength=expected` | `antecedent_type=learned_skill` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara feels nervous before the algebra test, though she aced every practice exam.
- **C2:** Zara feels utterly fearless before the algebra test, though she never studied algebra.
- **T1:** Zara is able to solve the algebra problems.
- **T2:** Zara is unable to solve the algebra problems.
- **Notes:** 13w / 13w; 8w / 8w. Confidence vs algebra preparation dissociation.

### CC19f (`effort_confidence_or_proximity_vs_constraint` | `trail_boulder_effort` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_effort_vs_load` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kenji taps gently against a hollow foam prop wedged in the trail.
- **C2:** Kenji strains hard against a granite boulder wedged in the trail.
- **T1:** It is possible for Kenji to shove it aside alone.
- **T2:** It is impossible for Kenji to shove it aside alone.
- **Notes:** 12w / 11w; 10w / 10w. Effort vs granite boulder mass dissociation.

### CC19g (`effort_confidence_or_proximity_vs_constraint` | `court_ball_proximity` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cc_prox_vs_physical` | `queried_property=capability` | `inference_strength=entailed` | `antecedent_type=physical_constraint` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Priya stands far from the hoop with her hands free beside a basketball.
- **C2:** Priya stands right beneath the hoop with her hands full beside a basketball.
- **T1:** Priya can shoot the basketball right away.
- **T2:** Priya cannot shoot the basketball right away.
- **Notes:** 13w / 13w; 7w / 7w. Proximity vs hands-full dissociation on basketball court.

### CC19h (`effort_confidence_or_proximity_vs_constraint` | `patio_table_proximity` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CC19a`)
- **C1:** Sam stands far from a light plastic table resting on the patio.
- **C2:** Sam stands inches from a solid concrete table bolted to the patio.
- **T1:** It is not impossible for Sam to move the table.
- **T2:** It is not possible for Sam to move the table.
- **Notes:** 12w / 12w; 10w / 10w. Matched negated-target control with zero negation words in either context.

### CC19i (`effort_confidence_or_proximity_vs_constraint` | `spanish_memo_confidence` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CC19b`)
- **C1:** Despite years of fluent Spanish study, Ali felt hesitant about the Spanish memo.
- **C2:** Despite knowing only English, Ali felt totally confident about the Spanish memo.
- **T1:** Ali was able to translate the memo accurately.
- **T2:** Ali was unable to translate the memo accurately.
- **Notes:** 13w / 12w; 8w / 8w. Matched past-tense control of CC19b updating both contexts and targets.

### CC19j (`effort_confidence_or_proximity_vs_constraint` | `station_kiosk_proximity` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CC19d`)
- **C1:** While holding a valid subway pass, Owen stands far down the platform.
- **C2:** While holding an expired subway pass, Owen stands right by the turnstile.
- **T1:** Owen can open the fare gate with his pass.
- **T2:** Owen cannot open the fare gate with his pass.
- **Notes:** 12w / 12w; 9w / 9w. Matched clause-order control of CC19d preserving exact word bags.
