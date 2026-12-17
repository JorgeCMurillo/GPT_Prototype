# Physical dynamics: rotation_rolling_and_pivots

Compiled release `physical_dynamics_v0_4` containing **208 pairs** across **1 family**, **5 skills**, **21 sub-scenarios**, and **128 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `rotation_rolling_and_pivots` | `pivots_hinges_and_leverage` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `rotation_rolling_and_pivots` | `rolling_geometry_and_wheel_motion` | 5 | 29 | 51 (34 + 17) | 20.00% |
| `rotation_rolling_and_pivots` | `spinning_rotational_inertia_and_stability` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `rotation_rolling_and_pivots` | `coupled_rotation_gears_belts_and_pulleys` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `rotation_rolling_and_pivots` | `rotation_rolling_and_pivots_dissociation` | 4 | 24 | 43 (24 + 19) | 20.00% |

## Family: `rotation_rolling_and_pivots` (128 scenes, 208 pairs)

### RP01a (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/11, T:5/4 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Maya pushes a heavy unlatched gate far from its hinges.

**Context2:** Maya pushes a heavy unlatched gate right next to its hinges.

**Target1:** The gate swings open easily.

**Target2:** The gate barely budges.

Review: 10w / 11w; 5w / 4w. Direct yard baseline testing explicit distance from hinges on a free-swinging gate.

### RP01b (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Sam grips a stiff garden valve around its outer rim and twists.

**Context2:** Sam grips a stiff garden valve around its center hub and twists.

**Target1:** The valve turns smoothly.

**Target2:** The valve resists tightly.

Review: 12w / 12w; 4w / 4w. Semi-mechanical valve baseline isolating outer-rim leverage vs. center-hub grip.

### RP01c (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `crowbar_long_vs_short_pry` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Using a sturdy pry bar over a rock, Ana presses near its far tip.

**Context2:** Using a sturdy pry bar over a rock, Ana presses close to the rock.

**Target1:** The buried boulder lifts with little strain.

**Target2:** The buried boulder stays stubbornly stuck.

Review: 14w / 14w; 7w / 6w. Lever-arm outdoor baseline contrasting pressing far from vs. close to the support rock.

### RP01d (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `cabinet_flap_edge_vs_hinge_passive` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A heavy unlatched oak shutter is nudged along its outer edge.

**Context2:** A heavy unlatched oak shutter is nudged right beside its hinge.

**Target1:** The shutter swings wide freely.

**Target2:** The shutter holds almost motionless.

Review: 11w / 11w; 5w / 5w. Passive object-first household baseline testing shutter leverage distance.

### RP01e (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Leo tries two wrenches on a tight bolt. The brown wrench is long while the gray wrench is short.

**Context2:** Leo tries two wrenches on a tight bolt. The gray wrench is long while the brown wrench is short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) testing wrench handle length on a tight bolt.

### RP01f (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `cranks_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two music boxes have stiff stems. The purple crank is long while the teal crank is short.

**Context2:** Two music boxes have stiff stems. The teal crank is long while the purple crank is short.

**Target1:** The teal crank takes heavier finger effort.

**Target2:** The purple crank takes heavier finger effort.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the harder-to-turn second-mentioned short crank.

### RP01g (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `wrenches_long_vs_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP01e` | parent=`RP01e`)

**Context1:** Leo tries two wrenches on a tight bolt. The gray wrench is short while the brown wrench is long.

**Context2:** Leo tries two wrenches on a tight bolt. The brown wrench is short while the gray wrench is long.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `RP01e`, preserving every word while naming the longer wrench second.

### RP01h (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `gate_far_vs_near_hinge` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:5/4 | control=`context_voice` | context_voice=`passive` | setting=`yard_outdoors` | matched=`RP01a` | parent=`RP01a`)

**Context1:** A heavy unlatched gate is pushed far from its hinges by Maya.

**Context2:** A heavy unlatched gate is pushed right next to its hinges by Maya.

**Target1:** The gate swings open easily.

**Target2:** The gate barely budges.

Review: 12w / 13w; 5w / 4w. Matched passive-voice twin of `RP01a`, holding targets fixed.

### RP01i (skill=`pivots_hinges_and_leverage` | sub=`leverage_distance_and_turning_ease` | `valve_rim_vs_hub_twist` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP01b` | parent=`RP01b`)

**Context1:** Sam grasps a stiff garden valve around its outer rim and turns.

**Context2:** Sam grasps a stiff garden valve around its center hub and turns.

**Target1:** The valve turns smoothly.

**Target2:** The valve resists tightly.

Review: 12w / 12w; 4w / 4w. Matched synonym-predicate twin of `RP01b`, holding targets fixed.

### RP02a (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Sam holds one end of a level playground seesaw and presses it down.

**Context2:** Sam holds one end of a level playground seesaw and lifts it up.

**Target1:** The opposite end rises into the air.

**Target2:** The opposite end drops toward the ground.

Review: 13w / 13w; 7w / 7w. Everyday playground baseline isolating opposite-end vertical motion across a center pivot.

### RP02b (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora pushes the left panel of a revolving door forward.

**Context2:** Nora pushes the right panel of a revolving door forward.

**Target1:** The door turns clockwise from above.

**Target2:** The door turns counterclockwise from above.

Review: 10w / 10w; 6w / 6w. Everyday revolving-door baseline contrasting which side of the center pivot is pushed forward.

### RP02c (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A yard pump handle pivots on a central pin. Eli pushes the grip downward.

**Context2:** A yard pump handle pivots on a central pin. Eli pulls the grip upward.

**Target1:** The inner rod climbs higher.

**Target2:** The inner rod sinks lower.

Review: 14w / 14w; 5w / 5w. Semi-mechanical yard pump baseline showing opposite-end motion across a central pin.

### RP02d (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `turnstile_left_vs_right_arm` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya shoves the left bar of a centered stadium turnstile ahead.

**Context2:** Maya shoves the right bar of a centered stadium turnstile ahead.

**Target1:** The turnstile rotates clockwise from above.

**Target2:** The turnstile rotates counterclockwise from above.

Review: 11w / 11w; 6w / 6w. Semi-mechanical stadium turnstile baseline testing push side across a central axis.

### RP02e (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `paddles_top_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Two canoe paddles pivot at their middles. The tan paddle tilts top forward while the pink paddle tilts top back.

**Context2:** Two canoe paddles pivot at their middles. The pink paddle tilts top forward while the tan paddle tilts top back.

**Target1:** The tan paddle swings its blade backward.

**Target2:** The pink paddle swings its blade backward.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) testing opposite-end blade swing on mid-pivoted paddles.

### RP02f (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `bars_left_push_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two bench levers pivot centrally. Leo lowers the maroon lever handle while raising the navy lever handle.

**Context2:** Two bench levers pivot centrally. Leo lowers the navy lever handle while raising the maroon lever handle.

**Target1:** The maroon lever lifts its far tip.

**Target2:** The navy lever lifts its far tip.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-end rise on central-pivot shop levers.

### RP02g (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `seesaw_end_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sports` | matched=`RP02a` | parent=`RP02a`)

**Context1:** Sam holds one end of a level playground seesaw and presses it down.

**Context2:** Sam holds one end of a level playground seesaw and lifts it up.

**Target1:** The far end climbs high aloft.

**Target2:** The far end plunges low below.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP02a`, holding contexts fixed.

### RP02h (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `revolving_door_left_vs_right` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:8/8 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP02b` | parent=`RP02b`)

**Context1:** Nora pushes the left panel of a revolving door forward.

**Context2:** Nora pushes the right panel of a revolving door forward.

**Target1:** The door does not turn counterclockwise from above.

**Target2:** The door does not turn clockwise from above.

Review: 10w / 10w; 8w / 8w. Matched negated-target twin of `RP02b`, holding negation-free contexts fixed.

### RP02i (skill=`pivots_hinges_and_leverage` | sub=`pivot_side_and_opposite_end_motion` | `pump_lever_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP02c` | parent=`RP02c`)

**Context1:** A yard pump handle pivoted on a central pin. Eli pushed the grip downward.

**Context2:** A yard pump handle pivoted on a central pin. Eli pulled the grip upward.

**Target1:** The inner rod climbed higher.

**Target2:** The inner rod sank lower.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `RP02c`.

### RP03a (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** A child sits near the outer railing of a spinning merry-go-round.

**Context2:** A child sits right beside the center pole of a spinning merry-go-round.

**Target1:** The child zips around a wide circle fast.

**Target2:** The child turns slowly in a tight loop.

Review: 11w / 12w; 8w / 8w. Everyday playground baseline isolating outer-rim speed and path length vs. center pole.

### RP03b (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `wiper_raindrop_tip_vs_base` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A raindrop clings near the far tip of a sweeping windshield wiper.

**Context2:** A raindrop clings right near the pivot joint of a sweeping windshield wiper.

**Target1:** The raindrop glides across a long curved track.

**Target2:** The raindrop shifts along a short tiny curve.

Review: 12w / 13w; 8w / 8w. Everyday car-wiper baseline contrasting arc length at blade tip vs. pivot joint.

### RP03c (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:8/8 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A beetle perches on the outer tip of a turning clock hand.

**Context2:** A beetle perches right beside the middle pin of a turning clock hand.

**Target1:** The beetle travels a wide path each hour.

**Target2:** The beetle traces a tiny ring each hour.

Review: 12w / 13w; 8w / 8w. Clock-hand baseline isolating swept path length at outer tip vs. middle pin.

### RP03d (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `revolving_door_outer_vs_inner_walk` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Passing through a revolving glass door, Ava walks near the outer wall.

**Context2:** Passing through a revolving glass door, Ava walks close to the central post.

**Target1:** Ava strides swiftly along a broad curve.

**Target2:** Ava steps slowly around a narrow bend.

Review: 12w / 13w; 7w / 7w. Everyday lobby scene contrasting outer-wall speed vs. inner-post pace inside a revolving door.

### RP03e (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.

**Context2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.

**Target1:** The crimson mug travels faster around the circle.

**Target2:** The violet mug travels faster around the circle.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing radial travel speed on a spinning turntable.

### RP03f (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `fan_stickers_tip_vs_hub_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** A ceiling fan turns. The dotted sticker rides a blade tip while the plain sticker rides near the hub.

**Context2:** A ceiling fan turns. The plain sticker rides a blade tip while the dotted sticker rides near the hub.

**Target1:** The plain sticker moves slower than the dotted sticker.

**Target2:** The dotted sticker moves slower than the plain sticker.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`dotted` ↔ `plain`) querying the slower hub sticker on a ceiling fan.

### RP03g (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `merry_go_round_rim_vs_pole` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP03a` | parent=`RP03a`)

**Context1:** A child rides along the outer railing of a whirling merry-go-round.

**Context2:** A child rides right beside the center pole of a whirling merry-go-round.

**Target1:** The child zips around a wide circle fast.

**Target2:** The child turns slowly in a tight loop.

Review: 11w / 12w; 8w / 8w. Matched synonym-predicate twin of `RP03a`, holding targets fixed.

### RP03h (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `clock_ant_tip_vs_center` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:10/10 | control=`target_form` | target_form=`negated` | setting=`craft_toys_recreation` | matched=`RP03c` | parent=`RP03c`)

**Context1:** A beetle perches on the outer tip of a turning clock hand.

**Context2:** A beetle perches right beside the middle pin of a turning clock hand.

**Target1:** The beetle does not trace a tiny ring each hour.

**Target2:** The beetle does not travel a wide path each hour.

Review: 12w / 13w; 10w / 10w. Matched negated-target twin of `RP03c`, holding negation-free contexts fixed.

### RP03i (skill=`pivots_hinges_and_leverage` | sub=`radius_and_arc_travel_on_pivot` | `turntable_mugs_rim_vs_center_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP03e` | parent=`RP03e`)

**Context1:** A turntable spins steadily. The crimson mug sits at its rim while the violet mug sits near its center.

**Context2:** A turntable spins steadily. The violet mug sits at its rim while the crimson mug sits near its center.

**Target1:** The violet mug travels slower around the circle.

**Target2:** The crimson mug travels slower around the circle.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP03e`, holding contexts fixed and querying the slower center mug.

### RP04a (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.

**Context2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.

**Target1:** Eli shoves far from the hinges.

**Target2:** Eli shoves right next to the hinges.

Review: 13w / 12w; 6w / 7w. Reverse diagnostic with explicit unlatched state inferring push distance from hinges.

### RP04b (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `valve_turn_grip_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Nora twists a stiff iron valve steadily. The ring turns open without struggle.

**Context2:** Nora twists a stiff iron valve steadily. The ring stays locked in place.

**Target1:** Nora holds the valve along its wide rim.

**Target2:** Nora holds the valve near its middle shaft.

Review: 13w / 13w; 8w / 8w. Semi-mechanical yard reverse diagnostic inferring outer-rim vs. center-shaft grip on a stiff valve.

### RP04c (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Leo moves one end of a level seesaw. The far seat climbs high.

**Context2:** Leo moves one end of a level seesaw. The far seat drops low.

**Target1:** Leo pushes his own end downward.

**Target2:** Leo lifts his own end upward.

Review: 13w / 13w; 6w / 6w. Everyday reverse diagnostic inferring near-end push direction from far-seat vertical travel.

### RP04d (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `revolving_door_direction_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya pushes forward on a revolving lobby door. From above it spins clockwise.

**Context2:** Maya pushes forward on a revolving lobby door. From above it spins counterclockwise.

**Target1:** Maya presses against the left glass wing.

**Target2:** Maya presses against the right glass wing.

Review: 13w / 13w; 7w / 7w. Reverse diagnostic inferring which side of a revolving door was pushed forward.

### RP04e (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.

**Context2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.

**Target1:** The striped horse stands near the outer edge.

**Target2:** The spotted horse stands near the outer edge.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring outer-rim position from path width.

### RP04f (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Sam tests two ratchets on a rusted nut. The red ratchet loosens it smoothly while the blue ratchet stalls.

**Context2:** Sam tests two ratchets on a rusted nut. The blue ratchet loosens it smoothly while the red ratchet stalls.

**Target1:** The red ratchet has the longer handle.

**Target2:** The blue ratchet has the longer handle.

Review: 19w / 19w; 7w / 7w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring longer ratchet handle from turning ease.

### RP04g (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `turntable_beads_speed_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two beads ride a spinning record. The green bead blurs past rapidly while the yellow bead creeps slowly.

**Context2:** Two beads ride a spinning record. The yellow bead blurs past rapidly while the green bead creeps slowly.

**Target1:** The yellow bead rests close to the middle.

**Target2:** The green bead rests close to the middle.

Review: 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) querying the slower inner bead.

### RP04h (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `ratchets_ease_length_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP04f` | parent=`RP04f`)

**Context1:** Sam tests two ratchets on a rusted nut. The blue ratchet stalls while the red ratchet loosens it smoothly.

**Context2:** Sam tests two ratchets on a rusted nut. The red ratchet stalls while the blue ratchet loosens it smoothly.

**Target1:** The red ratchet has the longer handle.

**Target2:** The blue ratchet has the longer handle.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `RP04f`, preserving every word while naming the queried ratchet second.

### RP04i (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `barn_gate_push_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP04a` | parent=`RP04a`)

**Context1:** Eli shoves an unlatched heavy barn gate steadily. The gate swings wide easily.

**Context2:** Eli shoves an unlatched heavy barn gate steadily. The gate barely budges.

**Target1:** Eli pushes near the outer edge.

**Target2:** Eli pushes close against the hinges.

Review: 13w / 12w; 6w / 6w. Matched target-synonym twin of `RP04a`, holding contexts fixed.

### RP04j (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `carousel_horses_arc_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sports` | matched=`RP04e` | parent=`RP04e`)

**Context1:** A carousel turns steadily. One striped horse sweeps a wide path while one spotted horse traces a narrow loop.

**Context2:** A carousel turns steadily. One spotted horse sweeps a wide path while one striped horse traces a narrow loop.

**Target1:** The spotted horse stands near the center pole.

**Target2:** The striped horse stands near the center pole.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP04e`, holding contexts fixed and querying the inner horse.

### RP04k (skill=`pivots_hinges_and_leverage` | sub=`reverse_pivot_and_leverage_inference` | `seesaw_far_end_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | setting=`playground_sports` | matched=`RP04c` | parent=`RP04c`)

**Context1:** Leo moved one end of a level seesaw. The far seat climbed high.

**Context2:** Leo moved one end of a level seesaw. The far seat dropped low.

**Target1:** Leo pushed his own end downward.

**Target2:** Leo lifted his own end upward.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `RP04c`.

### RP05a (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya sets a soup can on its curved side on a gently tilted board.

**Context2:** Maya sets a soup can upright on its flat bottom on a gently tilted board.

**Target1:** The can rolls down the board.

**Target2:** The can stays still in place.

Review: 14w / 15w; 6w / 6w. Household baseline isolating curved-side vs. flat-base orientation on a uniform gentle tilt.

### RP05b (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Leo lays a round dowel sideways on a gently sloped workbench.

**Context2:** Leo lays a flat square block on a gently sloped workbench.

**Target1:** The wooden object glides downward easily.

**Target2:** The wooden object sits completely motionless.

Review: 11w / 11w; 6w / 6w. Workshop baseline contrasting round dowel rolling vs. square block staying put.

### RP05c (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `barrel_side_vs_end_yard` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:7/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** On a slight grassy slope, Sam places a sturdy barrel onto its rounded belly.

**Context2:** On a slight grassy slope, Sam places a sturdy barrel upright on its flat lid.

**Target1:** The barrel tumbles away down the hill.

**Target2:** The barrel holds steady right there.

Review: 14w / 15w; 7w / 6w. Outdoor baseline testing curved belly vs. flat end of the same barrel on a slight slope.

### RP05d (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `marble_vs_die_passive` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A smooth round marble is released on a slightly tilted tray.

**Context2:** A flat square wooden block is released on a slightly tilted tray.

**Target1:** The toy moves briskly across the tray.

**Target2:** The toy stays resting in one spot.

Review: 11w / 12w; 7w / 7w. Passive craft baseline contrasting round sphere vs. flat square block on a gentle tray.

### RP05e (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two pieces sit on a gentle ramp. The tan piece is a ball while the pink piece is a cube.

**Context2:** Two pieces sit on a gentle ramp. The pink piece is a ball while the tan piece is a cube.

**Target1:** The tan piece rolls down the ramp.

**Target2:** The pink piece rolls down the ramp.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) contrasting round ball vs. flat-sided cube rolling.

### RP05f (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `jars_side_vs_upright_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two jars rest on a gentle board. The white jar lies sideways while the black jar stands upright.

**Context2:** Two jars rest on a gentle board. The black jar lies sideways while the white jar stands upright.

**Target1:** The black jar stays put without turning.

**Target2:** The white jar stays put without turning.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) querying the upright stationary jar.

### RP05g (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `pieces_ball_vs_cube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`craft_toys_recreation` | matched=`RP05e` | parent=`RP05e`)

**Context1:** Two pieces sit on a gentle ramp. The pink piece is a cube while the tan piece is a ball.

**Context2:** Two pieces sit on a gentle ramp. The tan piece is a cube while the pink piece is a ball.

**Target1:** The tan piece rolls down the ramp.

**Target2:** The pink piece rolls down the ramp.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP05e`, preserving every word while naming the rolling ball second.

### RP05h (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `soup_can_side_vs_upright` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`RP05a` | parent=`RP05a`)

**Context1:** A soup can is set on its curved side on a gently tilted board by Maya.

**Context2:** A soup can is set upright on its flat bottom on a gently tilted board by Maya.

**Target1:** The can rolls down the board.

**Target2:** The can stays still in place.

Review: 16w / 17w; 6w / 6w. Matched passive-voice twin of `RP05a`, holding targets fixed.

### RP05i (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_shape_and_orientation` | `dowel_vs_brick_gentle_ramp` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP05b` | parent=`RP05b`)

**Context1:** Leo sets a round dowel sideways on a slightly angled workbench.

**Context2:** Leo sets a flat square block on a slightly angled workbench.

**Target1:** The wooden object glides downward easily.

**Target2:** The wooden object sits completely motionless.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP05b`, holding targets fixed.

### RP06a (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Sam guides a large wagon wheel through one full turn across flat ground.

**Context2:** Sam guides a small wagon wheel through one full turn across flat ground.

**Target1:** The wheel covers a long stretch of ground.

**Target2:** The wheel covers a short stretch of ground.

Review: 13w / 13w; 8w / 8w. Yard baseline isolating wheel size and distance traveled per single full turn.

### RP06b (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Ana cranks a huge garden hose reel once all the way around.

**Context2:** Ana cranks a tiny garden hose reel once all the way around.

**Target1:** Plenty of hose winds onto the drum.

**Target2:** Barely any hose winds onto the drum.

Review: 12w / 12w; 7w / 7w. Outdoor hose-reel baseline contrasting drum size and length wound per turn.

### RP06c (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `paint_roller_wide_vs_slim_stroke` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Eli turns a thick round paint roller one full revolution down a wall.

**Context2:** Eli turns a thin round paint roller one full revolution down a wall.

**Target1:** The roller paints a tall stripe downward.

**Target2:** The roller paints a brief patch downward.

Review: 13w / 13w; 7w / 7w. Workshop baseline contrasting thick vs. thin roller diameter and painted track per turn.

### RP06d (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `bike_vs_scooter_turns_same_path` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya rides a tall bicycle rim from one driveway end to the other.

**Context2:** Maya rides a miniature scooter rim from one driveway end to the other.

**Target1:** The rim completes only a few turns.

**Target2:** The rim completes very many turns.

Review: 13w / 13w; 7w / 6w. Playground baseline contrasting turn count over a fixed driveway for tall vs. miniature rims.

### RP06e (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.

**Context2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.

**Target1:** The maroon spool winds up more thread.

**Target2:** The navy spool winds up more thread.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing spool size and cord wound per turn.

### RP06f (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `rollers_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two rolling pins cross a counter. One wide striped pin moves beside one slim spotted pin.

**Context2:** Two rolling pins cross a counter. One wide spotted pin moves beside one slim striped pin.

**Target1:** The spotted pin makes more full turns.

**Target2:** The striped pin makes more full turns.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slimmer rolling pin completing more turns.

### RP06g (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `wagon_wheel_large_vs_small_turn` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP06a` | parent=`RP06a`)

**Context1:** Sam guides a large wagon wheel through one full turn across flat ground.

**Context2:** Sam guides a small wagon wheel through one full turn across flat ground.

**Target1:** The wheel travels far forward.

**Target2:** The wheel moves only a short way.

Review: 13w / 13w; 5w / 7w. Matched target-synonym twin of `RP06a`, holding contexts fixed.

### RP06h (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `hose_reel_big_vs_small_crank` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:10/9 | control=`target_form` | target_form=`negated` | setting=`yard_outdoors` | matched=`RP06b` | parent=`RP06b`)

**Context1:** Ana cranks a huge garden hose reel once all the way around.

**Context2:** Ana cranks a tiny garden hose reel once all the way around.

**Target1:** The drum does not wind in just a small bit.

**Target2:** The drum does not wind in a long length.

Review: 12w / 12w; 10w / 9w. Matched negated-target twin of `RP06b`, holding negation-free contexts fixed.

### RP06i (skill=`rolling_geometry_and_wheel_motion` | sub=`wheel_size_and_distance_per_turn` | `spools_large_vs_small_wind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP06e` | parent=`RP06e`)

**Context1:** Nora turns two thread spools once around. The maroon spool is large while the navy spool is small.

**Context2:** Nora turns two thread spools once around. The navy spool is large while the maroon spool is small.

**Target1:** The navy spool winds up less thread.

**Target2:** The maroon spool winds up less thread.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP06e`, holding contexts fixed and querying the smaller spool.

### RP07a (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana nudges a plastic cup of even width sideways across a flat counter.

**Context2:** Ana nudges a plastic cup narrower at the base sideways across a flat counter.

**Target1:** The cup heads straight forward.

**Target2:** The cup veers into a curve.

Review: 13w / 14w; 5w / 6w. Kitchen baseline contrasting even-width straight travel vs. narrow-base curved path.

### RP07b (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `hoop_upright_vs_leaning_path` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/13, T:8/8 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Leo sends a hoop straight upright across a smooth flat courtyard.

**Context2:** Leo sends a hoop at a sideways angle across a smooth flat courtyard.

**Target1:** The hoop glides forward in a direct track.

**Target2:** The hoop bends off in a broad arc.

Review: 11w / 13w; 8w / 8w. Playground baseline contrasting upright straight coasting vs. angled curved path on a hoop.

### RP07c (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Sam taps a uniform tumbler sideways across a smooth dining table.

**Context2:** Sam taps a tapered tumbler sideways across a smooth dining table.

**Target1:** The tumbler moves straight across the table.

**Target2:** The tumbler swings around in a curve.

Review: 11w / 11w; 7w / 7w. Everyday table baseline using `tapered` lightly against `uniform` on a glass tumbler.

### RP07d (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Maya pushes a garden wagon forward with its front tires pointed straight.

**Context2:** Maya pushes a garden wagon forward with its front tires angled sideways.

**Target1:** The wagon travels down a direct line.

**Target2:** The wagon turns off in an arc.

Review: 12w / 12w; 7w / 7w. Yard wagon baseline isolating front-axle steering alignment vs. straight rolling.

### RP07e (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `pieces_cone_vs_tube_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Eli nudges two paper pieces sideways. The crimson piece is a cone while the violet piece is a tube.

**Context2:** Eli nudges two paper pieces sideways. The violet piece is a cone while the crimson piece is a tube.

**Target1:** The crimson piece curves around in an arc.

**Target2:** The violet piece curves around in an arc.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) contrasting cone curved travel vs. tube straight travel.

### RP07f (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `funnels_vs_pipes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two plastic parts roll on a bench. The purple part is tapered while the teal part has even ends.

**Context2:** Two plastic parts roll on a bench. The teal part is tapered while the purple part has even ends.

**Target1:** The teal part heads straight forward.

**Target2:** The purple part heads straight forward.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`purple` ↔ `teal`) querying the straight-rolling even-ended part.

### RP07g (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `cup_even_vs_narrow_base` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`RP07a` | parent=`RP07a`)

**Context1:** Ana taps a plastic cup of even width sideways along a smooth counter.

**Context2:** Ana taps a plastic cup narrower at the base sideways along a smooth counter.

**Target1:** The cup heads straight forward.

**Target2:** The cup veers into a curve.

Review: 13w / 14w; 5w / 6w. Matched synonym-predicate twin of `RP07a`, holding targets fixed.

### RP07h (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `glass_even_vs_tapered_table` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/7 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP07c` | parent=`RP07c`)

**Context1:** Sam taps a uniform tumbler sideways across a smooth dining table.

**Context2:** Sam taps a tapered tumbler sideways across a smooth dining table.

**Target1:** The tumbler does not veer into a curve.

**Target2:** The tumbler does not move straight across.

Review: 11w / 11w; 8w / 7w. Matched negated-target twin of `RP07c`, holding negation-free contexts fixed.

### RP07i (skill=`rolling_geometry_and_wheel_motion` | sub=`straight_vs_curved_rolling_path` | `wagon_axles_aligned_vs_angled` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP07d` | parent=`RP07d`)

**Context1:** Maya pushed a garden wagon forward with its front tires pointed straight.

**Context2:** Maya pushed a garden wagon forward with its front tires angled sideways.

**Target1:** The wagon traveled down a direct line.

**Target2:** The wagon turned off in an arc.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `RP07d`.

### RP08a (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.

**Context2:** Maya puts a soup can on a gently tilted board. The can stays completely still.

**Target1:** The can rests on its curved side.

**Target2:** The can stands on its flat base.

Review: 15w / 15w; 7w / 7w. Reverse diagnostic inferring cylinder orientation from rolling vs. staying put on a gentle tilt.

### RP08b (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `wooden_piece_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Leo sets a wooden piece on a slightly sloped bench. It rolls right away.

**Context2:** Leo sets a wooden piece on a slightly sloped bench. It never budges at all.

**Target1:** The wooden piece has a round shape.

**Target2:** The wooden piece has flat square faces.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring round vs. flat-sided shape from rolling behavior on a gentle slope.

### RP08c (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `hose_reel_size_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Sam turns a garden reel once around. A long stretch of twine winds up.

**Context2:** Sam turns a garden reel once around. Only a brief bit of twine winds up.

**Target1:** The garden reel has a wide drum.

**Target2:** The garden reel has a tiny drum.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring reel drum size from twine length wound in one turn.

### RP08d (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana nudges a plastic cup sideways across a flat counter. It travels straight ahead.

**Context2:** Ana nudges a plastic cup sideways across a flat counter. It curves sharply sideways.

**Target1:** Both ends of the cup match in width.

**Target2:** One end of the cup is narrower.

Review: 14w / 14w; 8w / 7w. Reverse diagnostic inferring even width vs. narrower end from straight vs. curved path.

### RP08e (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two tires cross a porch. The dotted tire makes many turns while the plain tire makes few turns.

**Context2:** Two tires cross a porch. The plain tire makes many turns while the dotted tire makes few turns.

**Target1:** The dotted tire is smaller than the plain tire.

**Target2:** The plain tire is smaller than the dotted tire.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring smaller tire from higher turn count.

### RP08f (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.

**Context2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.

**Target1:** The red toy is shaped like a ball.

**Target2:** The blue toy is shaped like a ball.

Review: 19w / 19w; 8w / 8w. Reverse diagnostic exact word-bag swap (`red` ↔ `blue`) inferring round ball shape from rolling.

### RP08g (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `hoops_lean_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Nora sends two hoops across a gym. The green hoop curves left while the yellow hoop goes straight.

**Context2:** Nora sends two hoops across a gym. The yellow hoop curves left while the green hoop goes straight.

**Target1:** The green hoop leans sideways as it moves.

**Target2:** The yellow hoop leans sideways as it moves.

Review: 18w / 18w; 8w / 8w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring sideways lean from curved path.

### RP08h (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `tires_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`yard_outdoors` | matched=`RP08e` | parent=`RP08e`)

**Context1:** Two tires cross a porch. The plain tire makes few turns while the dotted tire makes many turns.

**Context2:** Two tires cross a porch. The dotted tire makes few turns while the plain tire makes many turns.

**Target1:** The dotted tire is smaller than the plain tire.

**Target2:** The plain tire is smaller than the dotted tire.

Review: 18w / 18w; 9w / 9w. Strict mention-order twin of `RP08e`, preserving every word while naming the queried smaller tire second.

### RP08i (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `soup_can_orientation_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`RP08a` | parent=`RP08a`)

**Context1:** Maya puts a soup can on a gently tilted board. The can rolls down smoothly.

**Context2:** Maya puts a soup can on a gently tilted board. The can stays completely still.

**Target1:** The can lies sideways on its rounded body.

**Target2:** The can sits upright on its flat end.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP08a`, holding contexts fixed.

### RP08j (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `toys_shape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP08f` | parent=`RP08f`)

**Context1:** Two clay toys sit on a gentle tray. The red toy glides off while the blue toy sits still.

**Context2:** Two clay toys sit on a gentle tray. The blue toy glides off while the red toy sits still.

**Target1:** The blue toy is shaped like a cube.

**Target2:** The red toy is shaped like a cube.

Review: 19w / 19w; 8w / 8w. Matched converse-polarity twin of `RP08f`, holding contexts fixed and querying the stationary cube.

### RP08k (skill=`rolling_geometry_and_wheel_motion` | sub=`reverse_rolling_geometry_inference` | `cup_path_shape_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:8/7 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`RP08d` | parent=`RP08d`)

**Context1:** Ana nudged a plastic cup sideways across a flat counter. It traveled straight ahead.

**Context2:** Ana nudged a plastic cup sideways across a flat counter. It curved sharply sideways.

**Target1:** Both ends of the cup matched in width.

**Target2:** One end of the cup was narrower.

Review: 14w / 14w; 8w / 7w. Matched past-tense twin of `RP08d`.

### RP21a (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`ball_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A ball moves across the floor, turning over and over.

**Context2:** A ball moves across the floor without turning at all.

**Target1:** The ball rolls across the floor.

**Target2:** The ball slides across the floor.

Review: 10w / 10w; 6w / 6w. R01a. Ball rotation provides the direct baseline.

### RP21b (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`wheel_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A toy car moves along the floor. Its wheels turn as it goes.

**Context2:** A toy car moves along the floor. Its wheels never turn as it goes.

**Target1:** The wheels roll along the floor.

**Target2:** The wheels slide along the floor.

Review: 13w / 14w; 6w / 6w. R06a. Track the wheels of the moving car.

### RP21c (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_orientation` | design=`orientation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/14, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can moves across the counter. It stays upright on its base the whole way.

**Context2:** A can moves across the counter. It turns over and over on its side.

**Target1:** The can slides across the counter.

**Target2:** The can rolls across the counter.

Review: 15w / 14w; 6w / 6w. R02a. The can travels on its base or turns over on its side.

### RP21d (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_orientation` | design=`motion_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can slides across the counter on its flat bottom.

**Context2:** A can rolls across the counter on its curved side.

**Target1:** The can stays upright.

**Target2:** The can lies sideways.

Review: 10w / 10w; 4w / 4w. R02b. Predict orientation from the part supporting the can.

### RP21e (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`contact_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/19, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.

**Context2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.

**Target1:** The can rolls across the floor.

**Target2:** The can slides across the floor.

Review: 18w / 19w; 6w / 6w. R03a. The can lies on its side in both contexts.

### RP21f (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`motion_swap__concept_swap` | dir=`forward` | review=`A` | words=C:9/11, T:8/9 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A can rolls across the floor on its side.

**Context2:** A can slides across the floor on its side without turning.

**Target1:** Different parts of the can touch the floor.

**Target2:** The same part touches the floor the whole way.

Review: 9w / 11w; 8w / 9w. R03b. Predict whether the contact patch changes.

### RP21g (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A wheel has a red spot at the top. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the top. It slides forward without turning.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 15w / 14w; 7w / 7w. R04a. A half turn brings the spot to the opposite side.

### RP21h (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`bottom_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A wheel has a red spot at the bottom. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the bottom. It slides forward without turning.

**Target1:** The spot ends up at the top.

**Target2:** The spot ends up at the bottom.

Review: 15w / 14w; 7w / 7w. R04b. Reverse the starting position of the spot.

### RP21i (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`turn_amount` | turn_amount=`full_turn` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21g` | parent=`RP21g`)

**Context1:** A wheel has a red spot at the top. It rolls forward half a turn.

**Context2:** A wheel has a red spot at the top. It rolls forward one full turn.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 15w / 15w; 7w / 7w. R04c. A full turn returns the spot to its starting position.

### RP21j (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`star_path_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/19, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** A ball with a star on top moves across the floor. The star passes under the ball.

**Context2:** A ball with a star on top moves across the floor. The star stays on top the whole way.

**Target1:** The ball rolls across the floor.

**Target2:** The ball slides across the floor.

Review: 17w / 19w; 6w / 6w. R04d. Use the path of the star during the entire motion.

### RP21k (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_direct_motion` | design=`wheel_rotation_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:13/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21b` | parent=`RP21b`)

**Context1:** A toy car moves along the floor. Its wheels turn as it goes.

**Context2:** A toy car moves along the floor. Its wheels never turn as it goes.

**Target1:** The wheels roll along the floor.

**Target2:** The wheels skid along the floor.

Review: 13w / 14w; 6w / 6w. R06b. Replace slide with skid for the wheels.

### RP21l (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_can_contact` | design=`contact_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/19, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | supplement=`rolling` | matched=`RP21e` | parent=`RP21e`)

**Context1:** A can moves straight across the floor on its side. Different parts touch the floor as it goes.

**Context2:** A can moves straight across the floor on its side. The same part touches the floor the whole way.

**Target1:** The can turns over as it moves.

**Target2:** The can slides along without turning.

Review: 18w / 19w; 7w / 6w. R03c. Describe turning directly in the answers.

### RP21m (skill=`rolling_geometry_and_wheel_motion` | sub=`rolling_vs_sliding` | `rolling_visible_mark` | design=`top_start_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`craft_toys_recreation` | supplement=`rolling` | matched=`RP21g` | parent=`RP21g`)

**Context1:** A wheel has a red spot at the top. It makes half a turn while moving forward.

**Context2:** A wheel has a red spot at the top. It skids straight ahead without turning.

**Target1:** The spot ends up at the bottom.

**Target2:** The spot ends up at the top.

Review: 17w / 15w; 7w / 7w. R04e. Paraphrase the half turn and skid.

### RP09a (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Leo gives a light plastic pottery wheel a quick push at its rim.

**Context2:** Leo gives a heavy stone pottery wheel a quick push at its rim.

**Target1:** The wheel zips into a brisk whirl.

**Target2:** The wheel starts turning very sluggishly.

Review: 13w / 13w; 7w / 6w. Craft baseline contrasting rotational starting inertia of light plastic vs. heavy stone pottery wheels.

### RP09b (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Maya shoves an empty park carousel with a steady hand.

**Context2:** Maya shoves a crowded park carousel with a steady hand.

**Target1:** The platform speeds up right away.

**Target2:** The platform gets moving very slowly.

Review: 10w / 10w; 6w / 6w. Everyday playground baseline isolating loaded vs. empty carousel rotational inertia.

### RP09c (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheel_hub_vs_rim_weighted` | design=`position_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Sam flicks a metal flywheel with lead weights fixed near its center.

**Context2:** Sam flicks a metal flywheel with lead weights fixed around its outer rim.

**Target1:** The flywheel accelerates into spin easily.

**Target2:** The flywheel resists the twist heavily.

Review: 12w / 13w; 6w / 6w. Equal-mass rim-vs.-center rotational inertia contrast on a workshop flywheel.

### RP09d (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `lazy_susan_empty_vs_loaded_stop` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** An empty spinning lazy Susan is brushed lightly by Ana's palm.

**Context2:** A heavily loaded spinning lazy Susan is brushed lightly by Ana's palm.

**Target1:** The tray halts almost immediately.

**Target2:** The tray keeps turning past her hand.

Review: 11w / 12w; 5w / 7w. Passive household baseline contrasting stopping effort on an empty vs. loaded spinning tray.

### RP09e (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two flywheels spin equally fast. The red flywheel is heavy iron while the blue flywheel is light plastic.

**Context2:** Two flywheels spin equally fast. The blue flywheel is heavy iron while the red flywheel is light plastic.

**Target1:** The red flywheel takes more effort to halt.

**Target2:** The blue flywheel takes more effort to halt.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) contrasting stopping effort on heavy iron vs. light plastic flywheels.

### RP09f (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `disks_center_vs_rim_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two disks weigh alike. One white disk holds clay centrally while one black disk holds clay along its rim.

**Context2:** Two disks weigh alike. One black disk holds clay centrally while one white disk holds clay along its rim.

**Target1:** The white disk starts spinning more easily.

**Target2:** The black disk starts spinning more easily.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`) contrasting equal-mass center vs. rim clay placement.

### RP09g (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `flywheels_iron_vs_plastic_stop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP09e` | parent=`RP09e`)

**Context1:** Two flywheels spin equally fast. The blue flywheel is light plastic while the red flywheel is heavy iron.

**Context2:** Two flywheels spin equally fast. The red flywheel is light plastic while the blue flywheel is heavy iron.

**Target1:** The red flywheel takes more effort to halt.

**Target2:** The blue flywheel takes more effort to halt.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `RP09e`, preserving every word while naming the heavy flywheel second.

### RP09h (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `pottery_wheel_light_vs_heavy_start` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`craft_toys_recreation` | matched=`RP09a` | parent=`RP09a`)

**Context1:** A light plastic pottery wheel is given a quick rim push by Leo.

**Context2:** A heavy stone pottery wheel is given a quick rim push by Leo.

**Target1:** The wheel zips into a brisk whirl.

**Target2:** The wheel starts turning very sluggishly.

Review: 13w / 13w; 7w / 6w. Matched passive-voice twin of `RP09a`, holding targets fixed.

### RP09i (skill=`spinning_rotational_inertia_and_stability` | sub=`spin_inertia_starting_and_stopping` | `carousel_empty_vs_full_push` | design=`load_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP09b` | parent=`RP09b`)

**Context1:** Maya pushes an unloaded park carousel with a steady hand.

**Context2:** Maya pushes a packed park carousel with a steady hand.

**Target1:** The platform speeds up right away.

**Target2:** The platform gets moving very slowly.

Review: 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `RP09b`, holding targets fixed.

### RP10a (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Maya lets go of a pointed wooden top while it spins fast on a table.

**Context2:** Maya lets go of a pointed wooden top while it stands still on a table.

**Target1:** The top balances upright on its tip.

**Target2:** The top tumbles flat onto its side.

Review: 15w / 15w; 7w / 7w. Toy baseline isolating upright stability of a fast-spinning vs. stationary pointed top.

### RP10b (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.

**Context2:** Eli releases a brass coin standing still on its narrow edge across a desk.

**Target1:** The coin remains upright as it turns.

**Target2:** The coin tips flat onto the desk.

Review: 14w / 14w; 7w / 7w. Everyday coin baseline contrasting rapid edge spin vs. motionless edge release.

### RP10c (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `bike_tire_fast_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Sam lets go of a bicycle tire rolling briskly along a flat lane.

**Context2:** Sam lets go of a bicycle tire standing motionless along a flat lane.

**Target1:** The tire holds upright as it moves.

**Target2:** The tire flops flat onto the asphalt.

Review: 13w / 13w; 7w / 7w. Playground bicycle-tire baseline contrasting rolling upright balance vs. motionless flop.

### RP10d (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `hoop_spinning_vs_still_yard` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** Released on a patio, a wooden hoop spins rapidly on its narrow rim.

**Context2:** Released on a patio, a wooden hoop rests still on its narrow rim.

**Target1:** The hoop holds upright without tipping.

**Target2:** The hoop collapses flat right away.

Review: 13w / 13w; 6w / 6w. Fronted-clause outdoor baseline isolating spinning vs. still upright stability on a hoop.

### RP10e (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.

**Context2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.

**Target1:** The green disc stays balanced upright.

**Target2:** The yellow disc stays balanced upright.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) contrasting spinning vs. still upright balance on narrow discs.

### RP10f (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `tokens_fast_vs_stopped_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two metal tokens stand on a counter. The brown token spins fast while the gray token stays motionless.

**Context2:** Two metal tokens stand on a counter. The gray token spins fast while the brown token stays motionless.

**Target1:** The gray token topples onto its face.

**Target2:** The brown token topples onto its face.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) querying the stationary toppling token.

### RP10g (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `wooden_top_spinning_vs_still` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`craft_toys_recreation` | matched=`RP10a` | parent=`RP10a`)

**Context1:** Maya lets go of a pointed wooden top while it spins fast on a table.

**Context2:** Maya lets go of a pointed wooden top while it stands still on a table.

**Target1:** The top stays poised tall on its point.

**Target2:** The top falls over flat on the tabletop.

Review: 15w / 15w; 8w / 8w. Matched target-synonym twin of `RP10a`, holding contexts fixed.

### RP10h (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `coin_whirling_vs_stopped` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/8 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP10b` | parent=`RP10b`)

**Context1:** Eli releases a brass coin whirling briskly on its narrow edge across a desk.

**Context2:** Eli releases a brass coin standing still on its narrow edge across a desk.

**Target1:** The coin does not tip flat onto the desk.

**Target2:** The coin does not remain upright on edge.

Review: 14w / 14w; 9w / 8w. Matched negated-target twin of `RP10b`, holding negation-free contexts fixed.

### RP10i (skill=`spinning_rotational_inertia_and_stability` | sub=`spinning_upright_stability_vs_toppling` | `discs_whirling_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP10e` | parent=`RP10e`)

**Context1:** Two flat discs stand on edge. The green disc whirls rapidly while the yellow disc sits still.

**Context2:** Two flat discs stand on edge. The yellow disc whirls rapidly while the green disc sits still.

**Target1:** The yellow disc falls flat onto its side.

**Target2:** The green disc falls flat onto its side.

Review: 17w / 17w; 8w / 8w. Matched converse-polarity twin of `RP10e`, holding contexts fixed and querying the falling disc.

### RP11a (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** An ice skater spins smoothly and pulls both arms tightly against her chest.

**Context2:** An ice skater spins smoothly and spreads both arms wide out sideways.

**Target1:** The skater speeds up her spin.

**Target2:** The skater slows down her spin.

Review: 13w / 12w; 6w / 6w. Everyday skating baseline contrasting tucking arms inward vs. spreading arms wide during a spin.

### RP11b (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.

**Context2:** Nora spins freely on a swivel chair and stretches her legs far outward.

**Target1:** Her chair whirls around rapidly.

**Target2:** Her chair turns around sluggishly.

Review: 13w / 13w; 5w / 5w. Household swivel-chair baseline isolating leg tuck vs. leg extension spin change.

### RP11c (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Turning in midair above a pool, a diver curls his knees tightly inward.

**Context2:** Turning in midair above a pool, a diver opens his body straight outward.

**Target1:** The diver accelerates his somersault.

**Target2:** The diver brakes his somersault.

Review: 13w / 13w; 5w / 5w. Diving baseline contrasting tight midair tuck vs. open body extension.

### RP11d (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `stool_weights_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Spinning on a shop stool, Leo draws two hand weights close to his chest.

**Context2:** Spinning on a shop stool, Leo extends two hand weights out at arm's length.

**Target1:** Leo's rotation picks up briskly.

**Target2:** Leo's rotation drops off noticeably.

Review: 14w / 14w; 5w / 5w. Workshop stool baseline testing pulling hand weights inward vs. holding them far outward.

### RP11e (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `washers_inward_vs_outward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two washers whirl on cords. Sam pulls the white washer inward while letting the black washer swing outward.

**Context2:** Two washers whirl on cords. Sam pulls the black washer inward while letting the white washer swing outward.

**Target1:** The white washer circles faster than the black washer.

**Target2:** The black washer circles faster than the white washer.

Review: 18w / 18w; 9w / 9w. Exact word-bag swap (`white` ↔ `black`) testing radius reduction speeding up circular whirling.

### RP11f (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `stones_string_short_vs_long_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two stones orbit on strings. Ana reels the purple stone closer while feeding the teal stone farther out.

**Context2:** Two stones orbit on strings. Ana reels the teal stone closer while feeding the purple stone farther out.

**Target1:** The teal stone slows its circling pace.

**Target2:** The purple stone slows its circling pace.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) querying the outward-drifting slowing stone.

### RP11g (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `skater_arms_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP11a` | parent=`RP11a`)

**Context1:** An ice skater whirls smoothly and draws both arms closely against her chest.

**Context2:** An ice skater whirls smoothly and opens both arms wide out sideways.

**Target1:** The skater speeds up her spin.

**Target2:** The skater slows down her spin.

Review: 13w / 12w; 6w / 6w. Matched synonym-predicate twin of `RP11a`, holding targets fixed.

### RP11h (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `swivel_chair_legs_in_vs_out` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP11b` | parent=`RP11b`)

**Context1:** Nora spins freely on a swivel chair and tucks her legs tightly inward.

**Context2:** Nora spins freely on a swivel chair and stretches her legs far outward.

**Target1:** Her chair does not turn around sluggishly.

**Target2:** Her chair does not whirl around rapidly.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `RP11b`, holding negation-free contexts fixed.

### RP11i (skill=`spinning_rotational_inertia_and_stability` | sub=`mass_radius_and_spin_speed_change` | `diver_tuck_vs_open_flip` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sports` | matched=`RP11c` | parent=`RP11c`)

**Context1:** Turning in midair above a pool, a diver curled his knees tightly inward.

**Context2:** Turning in midair above a pool, a diver opened his body straight outward.

**Target1:** The diver accelerated his somersault.

**Target2:** The diver braked his somersault.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `RP11c`.

### RP12a (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.

**Context2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.

**Target1:** Eli pulls his arms and legs inward.

**Target2:** Eli stretches his arms and legs outward.

Review: 12w / 12w; 7w / 7w. Household reverse diagnostic inferring inward tuck vs. outward stretch from sudden spin change.

### RP12b (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `skater_spin_posture_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Spinning smoothly on ice, a figure skater abruptly accelerates into a blur.

**Context2:** Spinning smoothly on ice, a figure skater abruptly eases into a gentle turn.

**Target1:** The skater tucks her arms close in.

**Target2:** The skater opens her arms wide out.

Review: 12w / 13w; 7w / 7w. Skating reverse diagnostic inferring tucked vs. wide arms from abrupt spin rate change.

### RP12c (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya lets go of a coin on its narrow edge. The coin stays upright.

**Context2:** Maya lets go of a coin on its narrow edge. The coin flops flat.

**Target1:** The coin is whirling briskly.

**Target2:** The coin is standing still.

Review: 14w / 14w; 5w / 5w. Everyday coin reverse diagnostic inferring brisk spin vs. stillness from upright balance.

### RP12d (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `pottery_turntable_weight_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/14, T:5/5 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Leo gives a potter's disk a light flick. It jumps straight into a rapid spin.

**Context2:** Leo gives a potter's disk a light flick. It barely starts turning at all.

**Target1:** The disk is very light.

**Target2:** The disk is very heavy.

Review: 15w / 14w; 5w / 5w. Craft reverse diagnostic inferring disk weight from starting ease under a light flick.

### RP12e (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Nora releases two pointed tops on a table. The brown top is upright while the gray top falls flat.

**Context2:** Nora releases two pointed tops on a table. The gray top is upright while the brown top falls flat.

**Target1:** The brown top is spinning fast.

**Target2:** The gray top is spinning fast.

Review: 19w / 19w; 6w / 6w. Reverse diagnostic exact word-bag swap (`brown` ↔ `gray`) inferring fast spin from upright posture.

### RP12f (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.

**Context2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.

**Target1:** The pink drum is heavier than the tan drum.

**Target2:** The tan drum is heavier than the pink drum.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`tan` ↔ `pink`) inferring heavier drum from stopping resistance.

### RP12g (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `carousels_start_load_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** Two carousels get equal shoves. The maroon carousel starts briskly while the navy carousel barely moves.

**Context2:** Two carousels get equal shoves. The navy carousel starts briskly while the maroon carousel barely moves.

**Target1:** The navy carousel carries a heavy load.

**Target2:** The maroon carousel carries a heavy load.

Review: 16w / 16w; 7w / 7w. Reverse diagnostic exact word-bag swap (`maroon` ↔ `navy`) inferring heavier load from sluggish start.

### RP12h (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `tops_upright_vs_flat_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`craft_toys_recreation` | matched=`RP12e` | parent=`RP12e`)

**Context1:** Nora releases two pointed tops on a table. The gray top falls flat while the brown top is upright.

**Context2:** Nora releases two pointed tops on a table. The brown top falls flat while the gray top is upright.

**Target1:** The brown top is spinning fast.

**Target2:** The gray top is spinning fast.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `RP12e`, preserving every word while naming the upright spinning top second.

### RP12i (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `swivel_chair_speed_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`RP12a` | parent=`RP12a`)

**Context1:** Eli spins freely on a swivel chair. Suddenly he speeds up sharply.

**Context2:** Eli spins freely on a swivel chair. Suddenly he slows down sharply.

**Target1:** Eli tucks his limbs close to his body.

**Target2:** Eli spreads his limbs wide away from himself.

Review: 12w / 12w; 8w / 8w. Matched target-synonym twin of `RP12a`, holding contexts fixed.

### RP12j (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `drums_stop_effort_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`yard_outdoors` | matched=`RP12f` | parent=`RP12f`)

**Context1:** Two spinning drums turn equally fast. The tan drum stops easily while the pink drum resists Sam's palm.

**Context2:** Two spinning drums turn equally fast. The pink drum stops easily while the tan drum resists Sam's palm.

**Target1:** The tan drum is lighter than the pink drum.

**Target2:** The pink drum is lighter than the tan drum.

Review: 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP12f`, holding contexts fixed and querying the lighter drum.

### RP12k (skill=`spinning_rotational_inertia_and_stability` | sub=`reverse_spin_and_inertia_inference` | `coin_edge_spin_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`RP12c` | parent=`RP12c`)

**Context1:** Maya let go of a coin on its narrow edge. The coin stayed upright.

**Context2:** Maya let go of a coin on its narrow edge. The coin flopped flat.

**Target1:** The coin was whirling briskly.

**Target2:** The coin was standing still.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `RP12c`.

### RP13a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Two clockwork dials mesh in a row as Owen rotates the front dial.

**Context2:** Three clockwork dials mesh in a row as Owen rotates the front dial.

**Target1:** The final dial moves the opposite way.

**Target2:** The final dial moves the same way.

Review: 13w / 13w; 7w / 7w. Craft baseline testing odd vs. even meshed-dial direction alternation with fixed verbs.

### RP13b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `rollers_touching_vs_shared_axle` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Two pasta cylinders press rim to rim as Zoe cranks the near cylinder.

**Context2:** Two pasta cylinders sit joined on one rod as Zoe cranks the near cylinder.

**Target1:** The partner cylinder revolves in reverse.

**Target2:** The partner cylinder revolves in unison.

Review: 13w / 14w; 6w / 6w. Household roller baseline contrasting rim-to-rim reversal vs. shared-axle same-way motion.

### RP13c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** Four mill pinions interlock in a line while Ben twists the lead pinion.

**Context2:** Three mill pinions interlock in a line while Ben twists the lead pinion.

**Target1:** The tail pinion circles opposite the lead pinion.

**Target2:** The tail pinion circles matching the lead pinion.

Review: 13w / 13w; 8w / 8w. Workshop baseline extending meshed-gear alternation to four vs. three pinions in a line.

### RP13d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `beaters_gears_passive` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A pair of mixer beaters is driven together from one side.

**Context2:** A trio of mixer beaters is driven together from one side.

**Target1:** The far beater swings backward from the starter.

**Target2:** The far beater swings forward with the starter.

Review: 11w / 11w; 8w / 8w. Passive household mixer baseline testing two vs. three meshed beaters.

### RP13e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Three meshed cogs form a row. The purple cog sits middle while the teal cog sits last.

**Context2:** Three meshed cogs form a row. The teal cog sits middle while the purple cog sits last.

**Target1:** The purple cog opposes the opening cog.

**Target2:** The teal cog opposes the opening cog.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing alternating turn direction along a meshed gear chain.

### RP13f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `rollers_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Three rubber rollers meet edge to edge. The crimson roller comes second and the violet roller comes third.

**Context2:** Three rubber rollers meet edge to edge. The violet roller comes second and the crimson roller comes third.

**Target1:** The violet roller follows the opening roller's path.

**Target2:** The crimson roller follows the opening roller's path.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) querying the third roller matching the first roller's direction.

### RP13g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_second_vs_third_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_tools` | matched=`RP13e` | parent=`RP13e`)

**Context1:** Three meshed cogs form a row. The teal cog sits last while the purple cog sits middle.

**Context2:** Three meshed cogs form a row. The purple cog sits last while the teal cog sits middle.

**Target1:** The purple cog opposes the opening cog.

**Target2:** The teal cog opposes the opening cog.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `RP13e`, preserving every word while naming the opposing cog second.

### RP13h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `gears_two_vs_three_row` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`craft_toys_recreation` | matched=`RP13a` | parent=`RP13a`)

**Context1:** Two clockwork dials mesh in a row while the front dial is rotated by Owen.

**Context2:** Three clockwork dials mesh in a row while the front dial is rotated by Owen.

**Target1:** The final dial moves the opposite way.

**Target2:** The final dial moves the same way.

Review: 15w / 15w; 7w / 7w. Matched passive-voice twin of `RP13a`, holding targets fixed.

### RP13i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`meshed_gears_and_rollers_direction` | `cogs_pair_vs_trio_workshop` | design=`count_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`tense` | tense=`past` | setting=`workshop_tools` | matched=`RP13c` | parent=`RP13c`)

**Context1:** Four mill pinions interlocked in a line while Ben twisted the lead pinion.

**Context2:** Three mill pinions interlocked in a line while Ben twisted the lead pinion.

**Target1:** The tail pinion circled opposite the lead pinion.

**Target2:** The tail pinion circled matching the lead pinion.

Review: 13w / 13w; 8w / 8w. Matched past-tense twin of `RP13c`.

### RP14a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A straight strap connects two garage sheaves. Hana drives the left sheave.

**Context2:** A crossed strap connects two garage sheaves. Hana drives the left sheave.

**Target1:** The right sheave rotates the same way.

**Target2:** The right sheave rotates the opposite way.

Review: 12w / 12w; 7w / 7w. Workshop baseline contrasting open-strap same-way coupling vs. crossed-strap reversal.

### RP14b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.

**Context2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.

**Target1:** The hanging pail climbs higher.

**Target2:** The hanging pail drops lower.

Review: 18w / 18w; 5w / 5w. Yard baseline isolating fixed overhead hoist direction reversal between rope end and hanging pail.

### RP14c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `bike_chain_vs_crossed_band` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** An open chain joins two bicycle sprockets as Nora pedals the front ring.

**Context2:** A twisted band joins two bicycle sprockets as Nora pedals the front ring.

**Target1:** The rear sprocket spins in matching direction.

**Target2:** The rear sprocket spins in reverse direction.

Review: 13w / 13w; 7w / 7w. Playground baseline contrasting open chain same-direction drive vs. twisted band reversal.

### RP14d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.

**Context2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.

**Target1:** The cloth flag rises toward the peak.

**Target2:** The cloth flag descends toward the lawn.

Review: 14w / 14w; 7w / 7w. Everyday flagpole pulley scene isolating opposite vertical motion on the two cable sides.

### RP14e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `belts_open_vs_crossed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two loom pairs revolve. The dotted belt stays flat whereas the plain belt crosses over.

**Context2:** Two loom pairs revolve. The plain belt stays flat whereas the dotted belt crosses over.

**Target1:** The dotted belt drives both shafts alike.

**Target2:** The plain belt drives both shafts alike.

Review: 15w / 15w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) contrasting flat-loop vs. crossed-belt direction coupling.

### RP14f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `ropes_pulley_lift_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two baskets dangle over porch pulleys. Kai hauls the white rope down while lifting the black rope up.

**Context2:** Two baskets dangle over porch pulleys. Kai hauls the black rope down while lifting the white rope up.

**Target1:** The white rope elevates its basket.

**Target2:** The black rope elevates its basket.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`white` ↔ `black`) testing overhead pulley upward lift from downward pull.

### RP14g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `pulleys_straight_vs_crossed_belt` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_tools` | matched=`RP14a` | parent=`RP14a`)

**Context1:** An open strap links two garage sheaves. Hana turns the left sheave.

**Context2:** A twisted strap links two garage sheaves. Hana turns the left sheave.

**Target1:** The right sheave rotates the same way.

**Target2:** The right sheave rotates the opposite way.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP14a`, holding targets fixed.

### RP14h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `barn_pulley_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`yard_outdoors` | matched=`RP14b` | parent=`RP14b`)

**Context1:** A pail hangs on a cord over a barn hoist. Sam pulls the loose end toward the floor.

**Context2:** A pail hangs on a cord over a barn hoist. Sam raises the loose end toward the hoist.

**Target1:** The hanging pail rises upward.

**Target2:** The hanging pail sinks downward.

Review: 18w / 18w; 5w / 5w. Matched target-synonym twin of `RP14b`, holding contexts fixed.

### RP14i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`belt_chain_and_pulley_direction` | `flagpole_rope_down_vs_up` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`yard_outdoors` | matched=`RP14d` | parent=`RP14d`)

**Context1:** A flag hangs from a top pole pulley. Tessa tugs the free cable downward.

**Context2:** A flag hangs from a top pole pulley. Tessa feeds the free cable upward.

**Target1:** The cloth flag does not descend toward the lawn.

**Target2:** The cloth flag does not rise toward the peak.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `RP14d`, holding negation-free contexts fixed.

### RP15a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sports`)

**Context1:** Nora pedals a bicycle whose chain drives a tiny rear sprocket.

**Context2:** Nora pedals a bicycle whose chain drives a huge rear sprocket.

**Target1:** The rear sprocket whips around rapidly.

**Target2:** The rear sprocket creeps around slowly.

Review: 11w / 11w; 6w / 6w. Everyday bicycle baseline contrasting tiny vs. huge driven sprocket spin speed.

### RP15b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.

**Context2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.

**Target1:** The whisk pinion blurs through quick rotations.

**Target2:** The whisk pinion plods through lazy rotations.

Review: 12w / 12w; 7w / 7w. Kitchen eggbeater baseline isolating little vs. giant driven whisk pinion speed.

### RP15c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `belted_drum_small_vs_large` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A sewing band links a steady spindle to a narrow metal drum.

**Context2:** A sewing band links a steady spindle to a wide metal drum.

**Target1:** The drum completes brisk rapid cycles.

**Target2:** The drum completes slow gradual cycles.

Review: 12w / 12w; 6w / 6w. Workshop belted-drum baseline contrasting narrow vs. wide driven drum spin speed.

### RP15d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `toy_crank_big_vs_small_driver` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Sam steadily turns a giant windup gear meshed with a petite toy cog.

**Context2:** Sam steadily turns a tiny windup gear meshed with a giant toy cog.

**Target1:** The toy cog zips around briskly.

**Target2:** The toy cog drifts around sluggishly.

Review: 13w / 13w; 6w / 6w. Craft baseline contrasting big-driving-small speedup vs. small-driving-big slowdown.

### RP15e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`craft_toys_recreation`)

**Context1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.

**Context2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.

**Target1:** The maroon gear outpaces its partner.

**Target2:** The navy gear outpaces its partner.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`maroon` ↔ `navy`) testing compact meshed gear outpacing broad partner.

### RP15f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `pulleys_large_vs_small_speed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:8/8 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** A strap ties two shed reels. The red reel is miniature while the blue reel is oversized.

**Context2:** A strap ties two shed reels. The blue reel is miniature while the red reel is oversized.

**Target1:** The blue reel lags behind the red reel.

**Target2:** The red reel lags behind the blue reel.

Review: 17w / 17w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower oversized belted reel.

### RP15g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `bike_chain_tiny_vs_huge_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sports` | matched=`RP15a` | parent=`RP15a`)

**Context1:** Nora cranks a bicycle whose chain turns a little rear sprocket.

**Context2:** Nora cranks a bicycle whose chain turns a giant rear sprocket.

**Target1:** The rear sprocket whips around rapidly.

**Target2:** The rear sprocket creeps around slowly.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `RP15a`, holding targets fixed.

### RP15h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `mixer_crank_small_vs_big_gear` | design=`size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`RP15b` | parent=`RP15b`)

**Context1:** Ana cranks a broad eggbeater ring meshed with a little whisk pinion.

**Context2:** Ana cranks a broad eggbeater ring meshed with a giant whisk pinion.

**Target1:** The whisk pinion does not plod through lazy rotations.

**Target2:** The whisk pinion does not blur through quick rotations.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `RP15b`, holding negation-free contexts fixed.

### RP15i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`gear_and_pulley_size_speed_ratio` | `gears_small_vs_large_turns_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`craft_toys_recreation` | matched=`RP15e` | parent=`RP15e`)

**Context1:** Two gears interlock inside a clock. The maroon gear is compact while the navy gear is broad.

**Context2:** Two gears interlock inside a clock. The navy gear is compact while the maroon gear is broad.

**Target1:** The navy gear lags behind its partner.

**Target2:** The maroon gear lags behind its partner.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `RP15e`, holding contexts fixed and querying the slower broad gear.

### RP16a (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_tools`)

**Context1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.

**Context2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.

**Target1:** The loop runs open without twisting.

**Target2:** The loop crosses over at center.

Review: 13w / 13w; 6w / 6w. Reverse diagnostic inferring open vs. crossed loop routing from drill pulley turn directions.

### RP16b (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`yard_outdoors`)

**Context1:** A banner hangs over a tall yard hoist. The banner climbs steadily higher.

**Context2:** A banner hangs over a tall yard hoist. The banner drops steadily lower.

**Target1:** Someone pulls the free cord downward.

**Target2:** Someone lets the free cord rise upward.

Review: 13w / 13w; 6w / 7w. Yard reverse diagnostic inferring downward cord pull vs. upward release from banner motion.

### RP16c (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `gears_row_count_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`craft_toys_recreation`)

**Context1:** Meshed puzzle gears form a short row. The end gear turns opposite the lead gear.

**Context2:** Meshed puzzle gears form a short row. The end gear mirrors the lead gear's motion.

**Target1:** An even count of gears meshes together.

**Target2:** An odd count of gears meshes together.

Review: 15w / 15w; 7w / 7w. Reverse diagnostic inferring even vs. odd meshed-gear count from end-gear direction.

### RP16d (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `rollers_coupling_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya cranks one of two craft rollers. The partner roller swirls backward from it.

**Context2:** Maya cranks one of two craft rollers. The partner roller swirls along with it.

**Target1:** Their edges press directly against each other.

**Target2:** Both rollers share one straight band.

Review: 14w / 14w; 7w / 6w. Reverse diagnostic inferring direct edge contact vs. straight band coupling from spin directions.

### RP16e (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:9/9 | tier=`binding_control` | setting=`playground_sports`)

**Context1:** A chain binds two whirling rings. One striped ring zooms rapidly while one spotted ring crawls slowly.

**Context2:** A chain binds two whirling rings. One spotted ring zooms rapidly while one striped ring crawls slowly.

**Target1:** The striped ring is narrower than the spotted ring.

**Target2:** The spotted ring is narrower than the striped ring.

Review: 17w / 17w; 9w / 9w. Reverse diagnostic exact word-bag swap (`striped` ↔ `spotted`) inferring narrower ring from faster spin.

### RP16f (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:9/9 | tier=`binding_control` | setting=`workshop_tools`)

**Context1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.

**Context2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.

**Target1:** The green cog is broader than the yellow cog.

**Target2:** The yellow cog is broader than the green cog.

Review: 18w / 18w; 9w / 9w. Reverse diagnostic exact word-bag swap (`green` ↔ `yellow`) inferring broader cog from fewer revolutions.

### RP16g (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `belts_same_vs_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`yard_outdoors`)

**Context1:** Two strapped drum pairs move. One dotted strap drives drums alike while one plain strap drives drums oppositely.

**Context2:** Two strapped drum pairs move. One plain strap drives drums alike while one dotted strap drives drums oppositely.

**Target1:** The plain strap twists across its middle.

**Target2:** The dotted strap twists across its middle.

Review: 18w / 18w; 7w / 7w. Reverse diagnostic exact word-bag swap (`dotted` ↔ `plain`) inferring crossed strap from opposite drum spins.

### RP16h (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `chain_gears_speed_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sports` | matched=`RP16e` | parent=`RP16e`)

**Context1:** A chain binds two whirling rings. One spotted ring crawls slowly while one striped ring zooms rapidly.

**Context2:** A chain binds two whirling rings. One striped ring crawls slowly while one spotted ring zooms rapidly.

**Target1:** The striped ring is narrower than the spotted ring.

**Target2:** The spotted ring is narrower than the striped ring.

Review: 17w / 17w; 9w / 9w. Strict mention-order twin of `RP16e`, preserving every word while naming the faster narrow ring second.

### RP16i (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `pulleys_belt_layout_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_tools` | matched=`RP16a` | parent=`RP16a`)

**Context1:** A rubber loop joins two drill pulleys. Both pulleys revolve in matching direction.

**Context2:** A rubber loop joins two drill pulleys. Both pulleys revolve in opposing directions.

**Target1:** The loop stays straight and uncrossed.

**Target2:** The loop twists into a crossing shape.

Review: 13w / 13w; 6w / 7w. Matched target-synonym twin of `RP16a`, holding contexts fixed.

### RP16j (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `cogs_turns_size_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_tools` | matched=`RP16f` | parent=`RP16f`)

**Context1:** Two lathe cogs engage and spin. The green cog makes few revolutions while the yellow cog makes many.

**Context2:** Two lathe cogs engage and spin. The yellow cog makes few revolutions while the green cog makes many.

**Target1:** The yellow cog is narrower than the green cog.

**Target2:** The green cog is narrower than the yellow cog.

Review: 18w / 18w; 9w / 9w. Matched converse-polarity twin of `RP16f`, holding contexts fixed and querying the narrower cog.

### RP16k (skill=`coupled_rotation_gears_belts_and_pulleys` | sub=`reverse_coupled_rotation_inference` | `flag_pulley_rope_reverse` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/7 | control=`tense` | tense=`past` | setting=`yard_outdoors` | matched=`RP16b` | parent=`RP16b`)

**Context1:** A banner hung over a tall yard hoist. The banner climbed steadily higher.

**Context2:** A banner hung over a tall yard hoist. The banner dropped steadily lower.

**Target1:** Someone pulled the free cord downward.

**Target2:** Someone let the free cord rise upward.

Review: 13w / 13w; 6w / 7w. Matched past-tense twin of `RP16b`.

### RP17a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | cue_alignment=`aligned` | setting=`workshop_tools` | grid=`RP17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP17b`)

**Context1:** Two steel wrenches fit a stuck bolt. One thick brown wrench reaches far while one slim gray wrench stays short.

**Context2:** Two steel wrenches fit a stuck bolt. One thick gray wrench reaches far while one slim brown wrench stays short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Aligned-cue baseline paired with `RP17b` on identical targets (thick + far-reaching vs. slim + short).

### RP17b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | cue_alignment=`conflicting` | setting=`workshop_tools` | grid=`RP17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP17a`)

**Context1:** Two steel wrenches fit a stuck bolt. One slim brown wrench reaches far while one thick gray wrench stays short.

**Context2:** Two steel wrenches fit a stuck bolt. One slim gray wrench reaches far while one thick brown wrench stays short.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Conflicting-cue twin of `RP17a` on identical targets; defeats a chunky/thick-tool heuristic.

### RP17c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | design=`position_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** Maya presses a tiny knob far from a massive unlatched gate's hinges.

**Context2:** Maya presses a huge pad right next to a massive unlatched gate's hinges.

**Target1:** Gentle pressure swings the gate wide.

**Target2:** Intense strain barely budges the gate.

Review: 12w / 13w; 6w / 6w. Concise conflicting baseline opposing tiny far-edge knob against huge near-hinge pad.

### RP17d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | design=`shape_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** A nailed crate lid is pried upward using a long slender crowbar.

**Context2:** A nailed crate lid is pried upward using a brief chunky crowbar.

**Target1:** The lid pops loose smoothly.

**Target2:** The lid refuses to move.

Review: 12w / 12w; 5w / 5w. Passive conflicting baseline opposing long slender crowbar against brief chunky crowbar.

### RP17e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `cranks_slim_long_vs_thick_short_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:16/16, T:9/9 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** On a stiff well windlass, a narrow extended purple crank opposes a bulky stubby teal crank.

**Context2:** On a stiff well windlass, a narrow extended teal crank opposes a bulky stubby purple crank.

**Target1:** Winding the bucket feels smoother using the purple crank.

**Target2:** Winding the bucket feels smoother using the teal crank.

Review: 16w / 16w; 9w / 9w. Concise conflicting exact word-bag swap (`purple` ↔ `teal`) opposing narrow extended crank against bulky stubby crank.

### RP17f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `handles_gate_pad_vs_knob_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:11/11 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** An unlatched shed door carries two grips. A petite crimson grip perches outward beside a massive violet grip near hinges.

**Context2:** An unlatched shed door carries two grips. A petite violet grip perches outward beside a massive crimson grip near hinges.

**Target1:** Pushing open the shed requires lower effort at the crimson grip.

**Target2:** Pushing open the shed requires lower effort at the violet grip.

Review: 20w / 20w; 11w / 11w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing petite outward grip against massive near-hinge grip.

### RP17g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_tools` | grid=`RP17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP17a, RP17h` | parent=`RP17a`)

**Context1:** Two steel wrenches fit a stuck bolt. One slim gray wrench stays short while one thick brown wrench reaches far.

**Context2:** Two steel wrenches fit a stuck bolt. One slim brown wrench stays short while one thick gray wrench reaches far.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17a` (aligned, longer wrench second); completes 2×2 grid `RP17`.

### RP17h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `wrenches_length_vs_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_tools` | grid=`RP17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP17b, RP17g` | parent=`RP17b`)

**Context1:** Two steel wrenches fit a stuck bolt. One thick gray wrench stays short while one slim brown wrench reaches far.

**Context2:** Two steel wrenches fit a stuck bolt. One thick brown wrench stays short while one slim gray wrench reaches far.

**Target1:** The brown wrench turns the bolt more easily.

**Target2:** The gray wrench turns the bolt more easily.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `RP17b` (conflicting, longer wrench second); completes 2×2 grid `RP17`.

### RP17i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `gate_knob_far_vs_pad_near_conflict` | design=`position_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`yard_outdoors` | matched=`RP17c` | parent=`RP17c`)

**Context1:** A tiny knob far from a massive unlatched gate's hinges is pressed by Maya.

**Context2:** A huge pad right next to a massive unlatched gate's hinges is pressed by Maya.

**Target1:** Gentle pressure swings the gate wide.

**Target2:** Intense strain barely budges the gate.

Review: 14w / 15w; 6w / 6w. Matched passive-voice twin of `RP17c`, holding targets fixed.

### RP17j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`leverage_distance_vs_grip_size` | `pry_bar_long_slim_vs_short_thick` | design=`shape_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`yard_outdoors` | matched=`RP17d` | parent=`RP17d`)

**Context1:** A nailed crate lid is pried upward using a long slender crowbar.

**Context2:** A nailed crate lid is pried upward using a brief chunky crowbar.

**Target1:** The lid does not refuse to move.

**Target2:** The lid does not pop loose smoothly.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `RP17d`, holding negation-free contexts fixed.

### RP18a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | setting=`yard_outdoors` | grid=`RP18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP18b`)

**Context1:** Leo rolls two rollers once around. One weighty big crimson roller pairs with one airy tiny violet roller.

**Context2:** Leo rolls two rollers once around. One weighty big violet roller pairs with one airy tiny crimson roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `RP18b` on identical targets (weighty + big vs. airy + tiny).

### RP18b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | setting=`yard_outdoors` | grid=`RP18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP18a`)

**Context1:** Leo rolls two rollers once around. One airy big crimson roller pairs with one weighty tiny violet roller.

**Context2:** Leo rolls two rollers once around. One airy big violet roller pairs with one weighty tiny crimson roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `RP18a` on identical targets; defeats a heavier-covers-more heuristic.

### RP18c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** Nora rolls a hollow giant hoop one full cycle across a court.

**Context2:** Nora rolls a dense little hoop one full cycle across a court.

**Target1:** A lengthy stretch passes beneath the hoop.

**Target2:** A brief span passes beneath the hoop.

Review: 12w / 12w; 7w / 7w. Concise conflicting court baseline opposing hollow giant hoop against dense little hoop.

### RP18d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Eli cranks a lightweight wide foam spool once all the way around.

**Context2:** Eli cranks a hefty narrow iron spool once all the way around.

**Target1:** Plenty of ribbon coils onto the spool.

**Target2:** Scant ribbon coils onto the spool.

Review: 12w / 12w; 7w / 6w. Concise conflicting craft baseline opposing lightweight wide spool against hefty narrow iron spool.

### RP18e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.

**Context2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.

**Target1:** The tan reel takes in extra twine.

**Target2:** The pink reel takes in extra twine.

Review: 18w / 18w; 7w / 7w. Concise conflicting exact word-bag swap (`tan` ↔ `pink`) opposing light broad reel against heavy compact reel.

### RP18f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `tires_turns_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** Crossing a track, a light tall white tire races a weighted squat black tire.

**Context2:** Crossing a track, a light tall black tire races a weighted squat white tire.

**Target1:** Fewer rotations carry the white tire across.

**Target2:** Fewer rotations carry the black tire across.

Review: 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`white` ↔ `black`) testing fewer rotations for light tall tire.

### RP18g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `hoop_light_big_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP18c` | parent=`RP18c`)

**Context1:** Nora guides a hollow huge hoop one full rotation across a court.

**Context2:** Nora guides a dense tiny hoop one full rotation across a court.

**Target1:** A lengthy stretch passes beneath the hoop.

**Target2:** A brief span passes beneath the hoop.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `RP18c`, holding targets fixed.

### RP18h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `spool_light_large_vs_heavy_small` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP18d` | parent=`RP18d`)

**Context1:** Eli cranks a lightweight wide foam spool once all the way around.

**Context2:** Eli cranks a hefty narrow iron spool once all the way around.

**Target1:** A long strip wraps onto the spool.

**Target2:** A tiny bit wraps onto the spool.

Review: 12w / 12w; 7w / 7w. Matched target-synonym twin of `RP18d`, holding contexts fixed.

### RP18i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `reels_size_vs_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP18e` | parent=`RP18e`)

**Context1:** Ana winds two reels once. The light tan reel is broad while the heavy pink reel is compact.

**Context2:** Ana winds two reels once. The light pink reel is broad while the heavy tan reel is compact.

**Target1:** The pink reel takes in less twine.

**Target2:** The tan reel takes in less twine.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `RP18e`, holding contexts fixed and querying the smaller reel.

### RP18j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`yard_outdoors` | supplement=`dissociation` | grid=`RP18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP18a` | parent=`RP18a`)

**Context1:** Leo rolls two rollers once around. One airy tiny violet roller pairs with one weighty big crimson roller.

**Context2:** Leo rolls two rollers once around. One airy tiny crimson roller pairs with one weighty big violet roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18a` (aligned, bigger roller second); completes 2×2 grid `RP18`.

### RP18k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`wheel_size_vs_weight_per_turn` | `rollers_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`yard_outdoors` | supplement=`dissociation` | grid=`RP18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP18b` | parent=`RP18b`)

**Context1:** Leo rolls two rollers once around. One weighty tiny violet roller pairs with one airy big crimson roller.

**Context2:** Leo rolls two rollers once around. One weighty tiny crimson roller pairs with one airy big violet roller.

**Target1:** More ground passes beneath the crimson roller.

**Target2:** More ground passes beneath the violet roller.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `RP18b` (conflicting, bigger roller second); completes 2×2 grid `RP18`.

### RP19a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`aligned` | setting=`household_everyday` | grid=`RP19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP19b`)

**Context1:** A turntable spins. One light tan jar rests at the edge while one heavy pink jar rests near the middle.

**Context2:** A turntable spins. One light pink jar rests at the edge while one heavy tan jar rests near the middle.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Aligned-cue baseline paired with `RP19b` on identical targets (light + edge vs. heavy + middle).

### RP19b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | cue_alignment=`conflicting` | setting=`household_everyday` | grid=`RP19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP19a`)

**Context1:** A turntable spins. One heavy tan jar rests at the edge while one light pink jar rests near the middle.

**Context2:** A turntable spins. One heavy pink jar rests at the edge while one light tan jar rests near the middle.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Conflicting-cue twin of `RP19a` on identical targets; defeats a lighter-moves-faster heuristic.

### RP19c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** On a spinning carousel, a loaded trunk sits at the outer rail.

**Context2:** On a spinning carousel, a featherlight cup sits beside the middle post.

**Target1:** The cargo zips along a wide ring.

**Target2:** The cargo crawls around a tiny bend.

Review: 12w / 12w; 7w / 7w. Concise conflicting carousel baseline opposing loaded outer trunk against featherlight inner cup.

### RP19d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Glued near a turning potter's rim, a weighty pebble goes around once.

**Context2:** Glued near a turning potter's center, an airy cork goes around once.

**Target1:** A long curving loop carries it past.

**Target2:** A tight compact loop carries it past.

Review: 12w / 12w; 7w / 7w. Concise conflicting craft baseline opposing weighty outer pebble against airy center cork.

### RP19e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** A revolving merry-go-round carries a hefty red crate outside and a lightweight blue crate inside.

**Context2:** A revolving merry-go-round carries a hefty blue crate outside and a lightweight red crate inside.

**Target1:** Quicker speed belongs to the red crate.

**Target2:** Quicker speed belongs to the blue crate.

Review: 15w / 15w; 7w / 7w. Concise conflicting exact word-bag swap (`red` ↔ `blue`) opposing hefty outer crate against lightweight inner crate.

### RP19f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `bowls_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** A rotating kitchen tray holds a weighted striped bowl outward and an empty spotted bowl centrally.

**Context2:** A rotating kitchen tray holds a weighted spotted bowl outward and an empty striped bowl centrally.

**Target1:** Gentler pace guides the spotted bowl.

**Target2:** Gentler pace guides the striped bowl.

Review: 16w / 16w; 6w / 6w. Concise conflicting exact word-bag swap (`striped` ↔ `spotted`) querying slower center bowl on a turning tray.

### RP19g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `crate_rim_vs_cup_center_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP19c` | parent=`RP19c`)

**Context1:** On a turning carousel, a heavy chest perches at the outer rail.

**Context2:** On a turning carousel, a small light mug perches beside the middle post.

**Target1:** The cargo zips along a wide ring.

**Target2:** The cargo crawls around a tiny bend.

Review: 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `RP19c`, holding targets fixed.

### RP19h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `stone_tip_vs_cork_hub_conflict` | design=`position_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP19d` | parent=`RP19d`)

**Context1:** Glued near a turning potter's rim, a weighty pebble goes around once.

**Context2:** Glued near a turning potter's center, an airy cork goes around once.

**Target1:** A tight compact loop does not carry it past.

**Target2:** A long curving loop does not carry it past.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `RP19d`, holding negation-free contexts fixed.

### RP19i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `blocks_radius_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`playground_sports` | matched=`RP19e` | parent=`RP19e`)

**Context1:** A revolving merry-go-round carried a hefty red crate outside and a lightweight blue crate inside.

**Context2:** A revolving merry-go-round carried a hefty blue crate outside and a lightweight red crate inside.

**Target1:** Quicker speed belonged to the red crate.

**Target2:** Quicker speed belonged to the blue crate.

Review: 15w / 15w; 7w / 7w. Matched past-tense twin of `RP19e`.

### RP19j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household_everyday` | supplement=`dissociation` | grid=`RP19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP19a` | parent=`RP19a`)

**Context1:** A turntable spins. One heavy pink jar rests near the middle while one light tan jar rests at the edge.

**Context2:** A turntable spins. One heavy tan jar rests near the middle while one light pink jar rests at the edge.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19a` (aligned, outer jar second); completes 2×2 grid `RP19`.

### RP19k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`radial_distance_vs_weight_arc_speed` | `jars_radius_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household_everyday` | supplement=`dissociation` | grid=`RP19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP19b` | parent=`RP19b`)

**Context1:** A turntable spins. One light pink jar rests near the middle while one heavy tan jar rests at the edge.

**Context2:** A turntable spins. One light tan jar rests near the middle while one heavy pink jar rests at the edge.

**Target1:** The tan jar sweeps a broad path.

**Target2:** The pink jar sweeps a broad path.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `RP19b` (conflicting, outer jar second); completes 2×2 grid `RP19`.

### RP20a (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | setting=`playground_sports` | grid=`RP20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`RP20b`)

**Context1:** A bicycle chain drives a light small green sprocket and a heavy large yellow sprocket together.

**Context2:** A bicycle chain drives a light small yellow sprocket and a heavy large green sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `RP20b` on identical targets (light + small vs. heavy + large).

### RP20b (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | setting=`playground_sports` | grid=`RP20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`RP20a`)

**Context1:** A bicycle chain drives a heavy small green sprocket and a light large yellow sprocket together.

**Context2:** A bicycle chain drives a heavy small yellow sprocket and a light large green sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Conflicting-cue twin of `RP20a` on identical targets; defeats a lighter-spins-faster heuristic.

### RP20c (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`playground_sports`)

**Context1:** A bike chain links a pedal ring to a dense little steel cog.

**Context2:** A bike chain links a pedal ring to a hollow huge foam cog.

**Target1:** Rapid spinning drives the rear cog.

**Target2:** Sluggish turning drives the rear cog.

Review: 13w / 13w; 6w / 6w. Concise conflicting bicycle baseline opposing dense little cog against hollow huge cog.

### RP20d (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`yard_outdoors`)

**Context1:** Belted to a crank, a solid miniature iron drum spins on a shed post.

**Context2:** Belted to a crank, a hollow jumbo plastic drum spins on a shed post.

**Target1:** Brisk whirling carries the drum around.

**Target2:** Leisurely drifting carries the drum around.

Review: 14w / 14w; 6w / 6w. Concise conflicting shed baseline opposing solid miniature iron drum against hollow jumbo plastic drum.

### RP20e (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`craft_toys_recreation`)

**Context1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.

**Context2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.

**Target1:** Extra spins add up on the white pinion.

**Target2:** Extra spins add up on the black pinion.

Review: 14w / 14w; 8w / 8w. Concise conflicting exact word-bag swap (`white` ↔ `black`) opposing hefty compact pinion against featherweight oversized pinion.

### RP20f (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulleys_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_tools`)

**Context1:** One loop connects a weighty petite maroon sheave to an airy broad navy sheave.

**Context2:** One loop connects a weighty petite navy sheave to an airy broad maroon sheave.

**Target1:** Fewer cycles happen on the navy sheave.

**Target2:** Fewer cycles happen on the maroon sheave.

Review: 14w / 14w; 7w / 7w. Concise conflicting exact word-bag swap (`maroon` ↔ `navy`) querying fewer cycles on airy broad sheave.

### RP20g (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprocket_heavy_small_vs_light_big` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`playground_sports` | matched=`RP20c` | parent=`RP20c`)

**Context1:** A bike chain links a pedal ring to a dense little steel cog.

**Context2:** A bike chain links a pedal ring to a hollow huge foam cog.

**Target1:** The rear cog whirls around briskly.

**Target2:** The rear cog revolves very slowly.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `RP20c`, holding contexts fixed.

### RP20h (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `cogs_size_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`craft_toys_recreation` | matched=`RP20e` | parent=`RP20e`)

**Context1:** Meshing teeth couple a hefty compact white pinion with a featherweight oversized black pinion.

**Context2:** Meshing teeth couple a hefty compact black pinion with a featherweight oversized white pinion.

**Target1:** Fewer spins happen on the black pinion.

**Target2:** Fewer spins happen on the white pinion.

Review: 14w / 14w; 7w / 7w. Matched converse-polarity twin of `RP20e`, holding contexts fixed and querying the slower large pinion.

### RP20i (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `pulley_heavy_tiny_vs_light_wide` | design=`size_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`yard_outdoors` | matched=`RP20d` | parent=`RP20d`)

**Context1:** Belted to a crank, a solid miniature iron drum spun on a shed post.

**Context2:** Belted to a crank, a hollow jumbo plastic drum spun on a shed post.

**Target1:** Brisk whirling carried the drum around.

**Target2:** Leisurely drifting carried the drum around.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `RP20d`.

### RP20j (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`playground_sports` | supplement=`dissociation` | grid=`RP20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`RP20a` | parent=`RP20a`)

**Context1:** A bicycle chain drives a heavy large yellow sprocket and a light small green sprocket together.

**Context2:** A bicycle chain drives a heavy large green sprocket and a light small yellow sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20a` (aligned, small sprocket second); completes 2×2 grid `RP20`.

### RP20k (skill=`rotation_rolling_and_pivots_dissociation` | sub=`gear_size_vs_weight_spin_rate` | `sprockets_size_vs_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`playground_sports` | supplement=`dissociation` | grid=`RP20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`RP20b` | parent=`RP20b`)

**Context1:** A bicycle chain drives a light large yellow sprocket and a heavy small green sprocket together.

**Context2:** A bicycle chain drives a light large green sprocket and a heavy small yellow sprocket together.

**Target1:** The green sprocket completes more laps.

**Target2:** The yellow sprocket completes more laps.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `RP20b` (conflicting, small sprocket second); completes 2×2 grid `RP20`.
