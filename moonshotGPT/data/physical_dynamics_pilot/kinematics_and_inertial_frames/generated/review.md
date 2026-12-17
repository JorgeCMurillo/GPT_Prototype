# Physical dynamics: kinematics_and_inertial_frames

Compiled release `physical_dynamics_v0_4` containing **195 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **124 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `kinematics_and_inertial_frames` | `speed_distance_and_travel_time` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `kinematics_and_inertial_frames` | `inertia_and_velocity_changes` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `kinematics_and_inertial_frames` | `moving_frames_and_relative_motion` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `kinematics_and_inertial_frames` | `motion_inheritance_and_moving_release` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `kinematics_and_inertial_frames` | `kinematics_and_inertial_frames_dissociation` | 4 | 24 | 43 (24 + 19) | 20.00% |

## Family: `kinematics_and_inertial_frames` (124 scenes, 195 pairs)

### KI01a (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter ferry travels briskly across the calm harbor channel.

**Context2:** A commuter ferry travels slowly across the calm harbor channel.

**Target1:** The crossing takes very little time.

**Target2:** The crossing takes a long time.

Review: 10w / 10w; 6w / 6w. Harbor baseline contrasting brisk vs. slow steady ferry crossing duration.

### KI01b (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya guides a lawn mower swiftly down her straight backyard strip.

**Context2:** Maya guides a lawn mower sluggishly down her straight backyard strip.

**Target1:** She finishes mowing the strip early.

**Target2:** She spends much extra time mowing.

Review: 11w / 11w; 6w / 6w. Active household baseline contrasting swift vs. sluggish steady mowing speed.

### KI01c (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `conveyor_rapid_vs_lazy_parcels` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A sorting conveyor carries sealed cartons briskly down the straight hall.

**Context2:** A sorting conveyor carries sealed cartons lazily down the straight hall.

**Target1:** Each carton reaches the bay soon.

**Target2:** Each carton needs ages to arrive.

Review: 11w / 11w; 6w / 6w. Shipping baseline contrasting brisk vs. lazy conveyor speed over one hall.

### KI01d (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `sled_towed_fast_vs_slow_passive` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A wooden sled is towed swiftly across the flat snowfield for one minute.

**Context2:** A wooden sled is towed slowly across the flat snowfield for one minute.

**Target1:** Great distance passes beneath the runners.

**Target2:** Scant ground passes beneath the runners.

Review: 13w / 13w; 6w / 6w. Passive recreation baseline testing distance covered in equal time at swift vs. slow steady speed.

### KI01e (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two scooters leave for the gate together. The brown scooter rolls briskly while the gray scooter creeps slowly.

**Context2:** Two scooters leave for the gate together. The gray scooter rolls briskly while the brown scooter creeps slowly.

**Target1:** The brown scooter reaches the gate first.

**Target2:** The gray scooter reaches the gate first.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) contrasting brisk vs. slow scooters heading to one gate.

### KI01f (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `canoes_swift_vs_sluggish_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two canoes leave one dock for an island. The red canoe surges swiftly while the blue canoe drifts sluggishly.

**Context2:** Two canoes leave one dock for an island. The blue canoe surges swiftly while the red canoe drifts sluggishly.

**Target1:** The blue canoe arrives last at the island.

**Target2:** The red canoe arrives last at the island.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower second-mentioned canoe.

### KI01g (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `scooters_brisk_vs_slow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI01e` | parent=`KI01e`)

**Context1:** Two scooters leave for the gate together. The gray scooter creeps slowly while the brown scooter rolls briskly.

**Context2:** Two scooters leave for the gate together. The brown scooter creeps slowly while the gray scooter rolls briskly.

**Target1:** The brown scooter reaches the gate first.

**Target2:** The gray scooter reaches the gate first.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `KI01e`, preserving every word while naming the faster scooter second.

### KI01h (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `mower_swift_vs_sluggish_lawn` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI01b` | parent=`KI01b`)

**Context1:** A lawn mower is guided swiftly down her straight backyard strip by Maya.

**Context2:** A lawn mower is guided sluggishly down her straight backyard strip by Maya.

**Target1:** She finishes mowing the strip early.

**Target2:** She spends much extra time mowing.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `KI01b`, holding targets fixed.

### KI01i (skill=`speed_distance_and_travel_time` | sub=`steady_speed_and_travel_time` | `ferry_brisk_vs_slow_crossing` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI01a` | parent=`KI01a`)

**Context1:** A commuter ferry cruises rapidly over the calm harbor channel.

**Context2:** A commuter ferry cruises gently over the calm harbor channel.

**Target1:** The crossing takes very little time.

**Target2:** The crossing takes a long time.

Review: 10w / 10w; 6w / 6w. Matched synonym-predicate twin of `KI01a`, holding targets fixed.

### KI02a (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya jogs at a steady pace along the short inner loop around the field.

**Context2:** Maya jogs at a steady pace along the long outer loop around the field.

**Target1:** Her lap takes very little time.

**Target2:** Her lap takes quite a while.

Review: 14w / 14w; 6w / 6w. Track baseline isolating short inner vs. long outer loop at one steady jogging pace.

### KI02b (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.

**Context2:** Leo pedals evenly down a straight bike path to the distant highway bakery.

**Target1:** He gets to the shop in moments.

**Target2:** He rides for quite a while.

Review: 13w / 13w; 7w / 6w. Street baseline contrasting nearby vs. distant destination at constant pedaling rate.

### KI02c (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `hound_close_pond_vs_far_orchard` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A hound trots at one steady gait from the barn to the nearby pond.

**Context2:** A hound trots at one steady gait from the barn to the far orchard.

**Target1:** Brief moments complete the hound's outing.

**Target2:** Many minutes stretch out the hound's outing.

Review: 14w / 14w; 6w / 7w. Yard animal baseline contrasting nearby pond vs. far orchard at equal steady trot.

### KI02d (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `shuttle_adjacent_vs_whole_line` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter shuttle rolls evenly between two close stops on its straight line.

**Context2:** A commuter shuttle rolls evenly across the entire length of its straight line.

**Target1:** Riders step off very soon.

**Target2:** Riders wait a long while.

Review: 13w / 13w; 5w / 5w. Transit baseline contrasting two close stops vs. entire line at steady speed.

### KI02e (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.

**Context2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.

**Target1:** The purple trolley finishes its route first.

**Target2:** The teal trolley finishes its route first.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`purple` ↔ `teal`) testing short vs. long warehouse lane at equal speed.

### KI02f (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `sweepers_narrow_vs_vast_hall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two sweepers roll equally fast. The green sweeper clears a tiny bay while the yellow sweeper clears a vast aisle.

**Context2:** Two sweepers roll equally fast. The yellow sweeper clears a tiny bay while the green sweeper clears a vast aisle.

**Target1:** The yellow sweeper needs extra time.

**Target2:** The green sweeper needs extra time.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (`green` ↔ `yellow`) querying the longer-route second-mentioned warehouse sweeper.

### KI02g (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `jogger_short_vs_long_loop` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_track_recreation` | matched=`KI02a` | parent=`KI02a`)

**Context1:** Maya jogs at a steady pace along the short inner loop around the field.

**Context2:** Maya jogs at a steady pace along the long outer loop around the field.

**Target1:** She finishes the lap rapidly.

**Target2:** She spends much extra time jogging.

Review: 14w / 14w; 5w / 6w. Matched target-synonym twin of `KI02a`, holding contexts fixed.

### KI02h (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `cyclist_nearby_vs_distant_bakery` | design=`distance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`target_form` | target_form=`negated` | setting=`street_cycling_paths` | matched=`KI02b` | parent=`KI02b`)

**Context1:** Leo pedals evenly down a straight bike path to the nearby corner bakery.

**Context2:** Leo pedals evenly down a straight bike path to the distant highway bakery.

**Target1:** He does not ride for quite a while.

**Target2:** He does not get to the shop soon.

Review: 13w / 13w; 8w / 8w. Matched negated-target twin of `KI02b`, holding negation-free contexts fixed.

### KI02i (skill=`speed_distance_and_travel_time` | sub=`distance_and_elapsed_time` | `trolleys_short_vs_long_lane_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI02e` | parent=`KI02e`)

**Context1:** Two trolleys roll equally fast. The purple trolley takes a short lane while the teal trolley takes a long lane.

**Context2:** Two trolleys roll equally fast. The teal trolley takes a short lane while the purple trolley takes a long lane.

**Target1:** The teal trolley finishes its route later.

**Target2:** The purple trolley finishes its route later.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI02e`, holding contexts fixed and querying the longer-route trolley.

### KI03a (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Nora trails a milk pickup going forward and pedals faster than it.

**Context2:** Nora trails a milk pickup going forward and pedals slower than it.

**Target1:** The space between Nora and the pickup shrinks.

**Target2:** The space between Nora and the pickup grows.

Review: 12w / 12w; 8w / 8w. Street baseline contrasting faster vs. slower trailing cyclist behind a pickup.

### KI03b (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A rear streetcar follows a lead streetcar down one track at a brisker clip.

**Context2:** A rear streetcar follows a lead streetcar down one track at a gentler clip.

**Target1:** The rear streetcar closes in steadily.

**Target2:** The rear streetcar drops farther behind.

Review: 14w / 14w; 6w / 6w. Transit baseline contrasting brisker vs. gentler trailing streetcar along one track.

### KI03c (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.

**Context2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.

**Target1:** Sam catches up near the rear bumper.

**Target2:** Sam drops far behind the rolling forklift.

Review: 14w / 14w; 7w / 7w. Warehouse baseline testing catching up vs. falling behind a moving forklift.

### KI03d (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `terrier_swifter_vs_slower_rabbit` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A terrier chases a rabbit along a straight hedge and runs swifter than the rabbit.

**Context2:** A terrier chases a rabbit along a straight hedge and runs slower than the rabbit.

**Target1:** Every stride narrows the rabbit's lead.

**Target2:** Every stride widens the rabbit's lead.

Review: 15w / 15w; 6w / 6w. Yard animal baseline testing closing vs. widening separation during a chase.

### KI03e (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `skaters_faster_vs_slower_coach_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two skaters trail a coach. The tan skater moves faster than the coach while the pink skater moves slower.

**Context2:** Two skaters trail a coach. The pink skater moves faster than the coach while the tan skater moves slower.

**Target1:** The tan skater catches up to the coach.

**Target2:** The pink skater catches up to the coach.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`tan` ↔ `pink`) testing faster vs. slower trailing skater.

### KI03f (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `carts_faster_vs_slower_tug_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two supply carts follow a tug. The striped cart rolls faster than the tug while the spotted cart rolls slower.

**Context2:** Two supply carts follow a tug. The spotted cart rolls faster than the tug while the striped cart rolls slower.

**Target1:** The spotted cart lags farther behind the tug.

**Target2:** The striped cart lags farther behind the tug.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) querying the slower trailing cart.

### KI03g (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `streetcar_quicker_vs_slower_behind_leader` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI03b` | parent=`KI03b`)

**Context1:** A rear streetcar trails a lead streetcar down one track at a quicker rate.

**Context2:** A rear streetcar trails a lead streetcar down one track at a milder rate.

**Target1:** The rear streetcar closes in steadily.

**Target2:** The rear streetcar drops farther behind.

Review: 14w / 14w; 6w / 6w. Matched synonym-predicate twin of `KI03b`, holding targets fixed.

### KI03h (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `pallet_jack_faster_vs_slower_forklift` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/8 | control=`target_form` | target_form=`negated` | setting=`warehouse_factory_shipping` | matched=`KI03c` | parent=`KI03c`)

**Context1:** Sam walks behind a moving forklift going ahead and steps quicker than the forklift.

**Context2:** Sam walks behind a moving forklift going ahead and steps slower than the forklift.

**Target1:** Sam does not drop behind the forklift.

**Target2:** Sam does not catch up to the bumper.

Review: 14w / 14w; 7w / 8w. Matched negated-target twin of `KI03c`, holding negation-free contexts fixed.

### KI03i (skill=`speed_distance_and_travel_time` | sub=`closing_gap_and_overtaking` | `cyclist_faster_vs_slower_behind_pickup` | design=`speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | control=`tense` | tense=`past` | setting=`street_cycling_paths` | matched=`KI03a` | parent=`KI03a`)

**Context1:** Nora trailed a milk pickup going forward and pedaled faster than it.

**Context2:** Nora trailed a milk pickup going forward and pedaled slower than it.

**Target1:** The space between Nora and the pickup shrank.

**Target2:** The space between Nora and the pickup grew.

Review: 12w / 12w; 8w / 8w. Matched past-tense twin of `KI03a`.

### KI04a (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.

**Context2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.

**Target1:** Eli walks along the driveway briskly.

**Target2:** Eli walks along the driveway slowly.

Review: 15w / 16w; 6w / 6w. Household reverse diagnostic inferring walking speed from driveway trip duration.

### KI04b (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `kayak_quick_vs_long_cove_infer_distance` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Nora rows at one steady rhythm across a calm cove and lands on shore quickly.

**Context2:** Nora rows at one steady rhythm across a calm cove and spends hours crossing over.

**Target1:** A nearby cove beach was Nora's target.

**Target2:** A distant cove beach was Nora's target.

Review: 15w / 15w; 7w / 7w. Recreation reverse diagnostic inferring route distance from crossing duration at constant rhythm.

### KI04c (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `cyclist_closing_vs_losing_trolley_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Maya follows a city streetcar down one lane and steadily closes the open gap behind.

**Context2:** Maya follows a city streetcar down one lane and watches the streetcar pull far ahead.

**Target1:** Maya pedals quicker than the streetcar.

**Target2:** Maya pedals slower than the streetcar.

Review: 15w / 15w; 6w / 6w. Street reverse diagnostic inferring relative trailing speed from closing vs. widening gap.

### KI04d (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:6/6 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A forklift rolls at one fixed rate down the aisle and finishes its haul in moments.

**Context2:** A forklift rolls at one fixed rate down the aisle and takes quite a while.

**Target1:** Its assigned bay sits close by.

**Target2:** Its assigned bay sits far away.

Review: 16w / 15w; 6w / 6w. Warehouse reverse diagnostic inferring bay distance from haul time at fixed rate.

### KI04e (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `rail_fast_vs_slow_station_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A commuter rail leaves town for the harbor and pulls into the station right away.

**Context2:** A commuter rail leaves town for the harbor and takes forever to reach the station.

**Target1:** Rapid speed carries the rail downtown.

**Target2:** Sluggish speed drags the rail downtown.

Review: 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring steady rail speed from trip duration.

### KI04f (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.

**Context2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.

**Target1:** The maroon shuttle runs at a higher speed.

**Target2:** The navy shuttle runs at a higher speed.

Review: 18w / 18w; 8w / 8w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring faster shuttle from arrival order.

### KI04g (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two couriers cycle equally fast. The dotted bike finishes its errand early while the plain bike finishes much later.

**Context2:** Two couriers cycle equally fast. The plain bike finishes its errand early while the dotted bike finishes much later.

**Target1:** The dotted bike covers a shorter street route.

**Target2:** The plain bike covers a shorter street route.

Review: 19w / 19w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring shorter route at equal steady speed.

### KI04h (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `bikes_equal_pace_arrival_infer_route_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI04g` | parent=`KI04g`)

**Context1:** Two couriers cycle equally fast. The plain bike finishes much later while the dotted bike finishes its errand early.

**Context2:** Two couriers cycle equally fast. The dotted bike finishes much later while the plain bike finishes its errand early.

**Target1:** The dotted bike covers a shorter street route.

**Target2:** The plain bike covers a shorter street route.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `KI04g`, preserving every word while naming the shorter-route bike second.

### KI04i (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `wagon_quick_vs_slow_arrival_infer_speed` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI04a` | parent=`KI04a`)

**Context1:** Eli pulls a garden wagon down the straight driveway and reaches the gate in moments.

**Context2:** Eli pulls a garden wagon down the straight driveway and needs ages to reach the gate.

**Target1:** Eli strides down the drive swiftly.

**Target2:** Eli strolls down the drive sluggishly.

Review: 15w / 16w; 6w / 6w. Matched target-synonym twin of `KI04a`, holding contexts fixed.

### KI04j (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `shuttles_arrival_order_infer_speed_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`transit_commute` | matched=`KI04f` | parent=`KI04f`)

**Context1:** Two shuttles depart together steadily along one road. The maroon shuttle reaches the bridge before the navy shuttle.

**Context2:** Two shuttles depart together steadily along one road. The navy shuttle reaches the bridge before the maroon shuttle.

**Target1:** The navy shuttle runs at a lower speed.

**Target2:** The maroon shuttle runs at a lower speed.

Review: 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI04f`, holding contexts fixed and querying the slower shuttle.

### KI04k (skill=`speed_distance_and_travel_time` | sub=`reverse_kinematics_inference` | `forklift_brief_vs_long_haul_infer_bay` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:6/6 | control=`tense` | tense=`past` | setting=`warehouse_factory_shipping` | matched=`KI04d` | parent=`KI04d`)

**Context1:** A forklift rolled at one fixed rate down the aisle and finished its haul in moments.

**Context2:** A forklift rolled at one fixed rate down the aisle and took quite a while.

**Target1:** Its assigned bay sat close by.

**Target2:** Its assigned bay sat far away.

Review: 16w / 15w; 6w / 6w. Matched past-tense twin of `KI04d`.

### KI05a (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** The driver inside a moving commuter tram slams the brakes abruptly.

**Context2:** The driver inside a stopped commuter tram presses the throttle abruptly.

**Target1:** A hanging grab strap swings forward.

**Target2:** A hanging grab strap swings backward.

Review: 11w / 11w; 6w / 6w. Transit baseline contrasting braking vs. surging on a hanging tram strap.

### KI05b (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya carries a level tray with an upright cup and halts abruptly.

**Context2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.

**Target1:** The cup tips toward the front edge.

**Target2:** The cup tips back toward her chest.

Review: 12w / 13w; 7w / 7w. Non-vehicle household baseline testing cup inertia when a server halts vs. lunges.

### KI05c (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `pallet_jack_stop_vs_jerk_cartons` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A rolling pallet jack hits a floor bumper and stops dead.

**Context2:** A parked pallet jack is jerked ahead in a sudden rush.

**Target1:** Loose cartons slide toward the front lip.

**Target2:** Loose cartons slide toward the rear lip.

Review: 11w / 11w; 7w / 7w. Warehouse baseline testing loose cargo slide on abrupt stop vs. abrupt forward jerk.

### KI05d (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wheelbarrow_halt_vs_yank_water_passive` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/11, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A rolling garden wheelbarrow full of water is stopped abruptly against a curb.

**Context2:** A standing garden wheelbarrow full of water is yanked abruptly ahead.

**Target1:** Water splashes over the front rim.

**Target2:** Water splashes over the back rim.

Review: 13w / 11w; 6w / 6w. Passive yard baseline testing water slosh during abrupt wheelbarrow stop vs. yank.

### KI05e (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`household_yard_everyday`)

**Context1:** Loose marbles ride two rolling wagons. The white wagon brakes hard while the black wagon speeds up hard.

**Context2:** Loose marbles ride two rolling wagons. The black wagon brakes hard while the white wagon speeds up hard.

**Target1:** The marble on the white wagon rolls forward.

**Target2:** The marble on the black wagon rolls forward.

Review: 18w / 18w; 8w / 8w. Exact word-bag swap (`white` ↔ `black` on wagons) contrasting braking vs. accelerating rolling wagons.

### KI05f (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `sleds_halt_vs_jerk_rider_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Riders sit on two sliding sleds. The crimson sled halts suddenly while the violet sled jerks swiftly ahead.

**Context2:** Riders sit on two sliding sleds. The violet sled halts suddenly while the crimson sled jerks swiftly ahead.

**Target1:** The violet sled's rider leans backward.

**Target2:** The crimson sled's rider leans backward.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) querying backward lean on the surging sled.

### KI05g (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `wagons_brake_vs_surge_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`household_yard_everyday` | matched=`KI05e` | parent=`KI05e`)

**Context1:** Loose marbles ride two rolling wagons. The black wagon speeds up hard while the white wagon brakes hard.

**Context2:** Loose marbles ride two rolling wagons. The white wagon speeds up hard while the black wagon brakes hard.

**Target1:** The marble on the white wagon rolls forward.

**Target2:** The marble on the black wagon rolls forward.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI05e`, preserving every word while naming the braking wagon second.

### KI05h (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `tram_brake_vs_throttle_strap` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI05a` | parent=`KI05a`)

**Context1:** The operator inside a moving commuter tram hits the brakes suddenly.

**Context2:** The operator inside a stopped commuter tram pushes the throttle suddenly.

**Target1:** A hanging grab strap swings forward.

**Target2:** A hanging grab strap swings backward.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `KI05a`, holding targets fixed.

### KI05i (skill=`inertia_and_velocity_changes` | sub=`braking_and_surging_lurch` | `waiter_tray_halt_vs_lunge_mug` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI05b` | parent=`KI05b`)

**Context1:** Maya carries a level tray with an upright cup and halts abruptly.

**Context2:** Maya holds a level tray with an upright cup and lunges abruptly ahead.

**Target1:** The cup leans forward over the rim.

**Target2:** The cup leans rearward toward Maya.

Review: 12w / 13w; 7w / 6w. Matched target-synonym twin of `KI05b`, holding contexts fixed.

### KI06a (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:8/8 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli moves a lunch trolley smoothly straight down a hallway.

**Context2:** Eli moves a lunch trolley sharply around a tight corner.

**Target1:** The soup bowl stays centered on the tray.

**Target2:** The soup bowl slides toward the outer rim.

Review: 10w / 10w; 8w / 8w. Household baseline holding verb `moves` fixed while contrasting straight hall vs. tight corner.

### KI06b (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:5/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** A wide riverboat sails smoothly straight across the open channel.

**Context2:** A wide riverboat sails sharply around a narrow harbor corner.

**Target1:** Standing riders remain balanced upright.

**Target2:** Standing riders lean toward the outside rail.

Review: 10w / 10w; 5w / 7w. Transit baseline holding verb `sails` fixed while contrasting straight crossing vs. sharp turn.

### KI06c (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `skater_straight_vs_curve_satchel` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:7/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Nora glides smoothly straight down the rink carrying a loose satchel.

**Context2:** Nora glides swiftly around a banked corner carrying a loose satchel.

**Target1:** The satchel hangs calmly beside her hip.

**Target2:** The satchel swings wide toward the outer boards.

Review: 11w / 11w; 7w / 8w. Recreation baseline holding verbs fixed while contrasting straight glide vs. banked corner.

### KI06d (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `dolly_straight_vs_corner_toolbox` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/8 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Leo guides a loaded dolly smoothly straight down a flat warehouse aisle.

**Context2:** Leo guides a loaded dolly quickly past a sharp aisle corner.

**Target1:** An untied toolbox sits firmly in place.

**Target2:** An untied toolbox shifts toward the outside edge.

Review: 12w / 11w; 7w / 8w. Warehouse baseline holding verb `guides` fixed across straight aisle vs. sharp corner.

### KI06e (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.

**Context2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.

**Target1:** Boxes inside the maroon van slide right.

**Target2:** Boxes inside the navy van slide right.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`maroon` ↔ `navy`) testing opposite-side outward slide during left vs. right turns.

### KI06f (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `food_trucks_right_vs_left_swerve_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Loose pans ride two food trucks. The white truck swerves hard right while the black truck swerves hard left.

**Context2:** Loose pans ride two food trucks. The black truck swerves hard right while the white truck swerves hard left.

**Target1:** Pans inside the white truck slide left.

**Target2:** Pans inside the black truck slide left.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`white` ↔ `black` on food trucks) testing leftward outward slide on a sharp right swerve.

### KI06g (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `trolley_straight_vs_corner_bowl` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI06a` | parent=`KI06a`)

**Context1:** A lunch trolley is moved smoothly straight down a hallway by Eli.

**Context2:** A lunch trolley is moved sharply around a tight corner by Eli.

**Target1:** The soup bowl stays centered on the tray.

**Target2:** The soup bowl slides toward the outer rim.

Review: 12w / 12w; 8w / 8w. Matched passive-voice twin of `KI06a`, holding targets fixed.

### KI06h (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `riverboat_straight_vs_turn_riders` | design=`path_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`transit_commute` | matched=`KI06b` | parent=`KI06b`)

**Context1:** A wide riverboat sails smoothly straight across the open channel.

**Context2:** A wide riverboat sails sharply around a narrow harbor corner.

**Target1:** Standing riders do not lean outward.

**Target2:** Standing riders do not remain upright.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `KI06b`, holding negation-free contexts fixed.

### KI06i (skill=`inertia_and_velocity_changes` | sub=`turning_curve_outward_throw` | `vans_left_vs_right_turn_boxes_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_cycling_paths` | matched=`KI06e` | parent=`KI06e`)

**Context1:** Two cruising vans hold loose boxes. The maroon van steers sharply left while the navy van steers sharply right.

**Context2:** Two cruising vans hold loose boxes. The navy van steers sharply left while the maroon van steers sharply right.

**Target1:** Boxes inside the navy van slide left.

**Target2:** Boxes inside the maroon van slide left.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI06e`, holding contexts fixed and querying leftward slide.

### KI07a (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `beanbag_loop_vs_release` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya whirls a dense beanbag on a cord in a steady loop.

**Context2:** Maya whirls a dense beanbag on a cord and lets go suddenly.

**Target1:** The beanbag keeps curving around Maya.

**Target2:** The beanbag shoots away straight ahead.

Review: 12w / 12w; 6w / 6w. Recreation baseline contrasting continuous cord tether vs. sudden release.

### KI07b (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A glass marble rolls fast inside a closed circular tin on the floor.

**Context2:** A glass marble rolls fast out of a curved spout onto a flat floor.

**Target1:** The marble keeps tracing the inner wall.

**Target2:** The marble heads straight across the tile.

Review: 13w / 14w; 7w / 7w. Household baseline contrasting closed circular wall vs. open exit onto flat tile.

### KI07c (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A wet clump of mud sticks firmly to a fast spinning bike rim.

**Context2:** A wet clump of mud breaks free from a fast spinning bike rim.

**Target1:** The mud keeps circling with the wheel.

**Target2:** The mud flies off in a straight line.

Review: 13w / 13w; 7w / 8w. Street baseline contrasting clinging mud vs. mud released from a spinning tire.

### KI07d (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `washer_closed_ring_vs_open_guide_bench` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:6/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A steel washer slides rapidly around a closed circular groove on a bench.

**Context2:** A steel washer slides rapidly out of a curved chute onto a flat bench.

**Target1:** Continuous curves guide the spinning washer.

**Target2:** Straight motion carries the washer across wood.

Review: 13w / 14w; 6w / 7w. Warehouse baseline contrasting closed circular groove vs. open curved chute onto a flat bench.

### KI07e (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `keys_release_vs_hold_string_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Two kids whirl brass keys on strings. One releases the purple string while the other holds the teal string.

**Context2:** Two kids whirl brass keys on strings. One releases the teal string while the other holds the purple string.

**Target1:** The purple key flies off in a straight line.

**Target2:** The teal key flies off in a straight line.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing straight-line tangent flight upon string release.

### KI07f (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marbles_exit_rug_vs_closed_ring_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`household_yard_everyday`)

**Context1:** Two marbles roll in curved rails. The green marble exits onto a flat rug while the yellow marble stays enclosed.

**Context2:** Two marbles roll in curved rails. The yellow marble exits onto a flat rug while the green marble stays enclosed.

**Target1:** The green marble glides straight across the rug.

**Target2:** The yellow marble glides straight across the rug.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) contrasting open flat-rug exit vs. closed ring.

### KI07g (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `beanbag_loop_vs_release` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_track_recreation` | matched=`KI07a` | parent=`KI07a`)

**Context1:** Maya swings a dense beanbag on a cord in a smooth circle.

**Context2:** Maya swings a dense beanbag on a cord and releases it abruptly.

**Target1:** The beanbag keeps curving around Maya.

**Target2:** The beanbag shoots away straight ahead.

Review: 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `KI07a`, holding targets fixed.

### KI07h (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `mud_cling_vs_fling_spinning_tire` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_cycling_paths` | matched=`KI07c` | parent=`KI07c`)

**Context1:** A wet clump of mud sticks firmly to a fast spinning bike rim.

**Context2:** A wet clump of mud breaks free from a fast spinning bike rim.

**Target1:** The mud does not fly off straight.

**Target2:** The mud does not keep circling around.

Review: 13w / 13w; 7w / 7w. Matched negated-target twin of `KI07c`, holding negation-free contexts fixed.

### KI07i (skill=`inertia_and_velocity_changes` | sub=`curved_release_straight_path` | `marble_closed_pan_vs_open_curve_exit` | design=`shape_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | control=`tense` | tense=`past` | setting=`household_yard_everyday` | matched=`KI07b` | parent=`KI07b`)

**Context1:** A glass marble rolled fast inside a closed circular tin on the floor.

**Context2:** A glass marble rolled fast out of a curved spout onto a flat floor.

**Target1:** The marble kept tracing the inner wall.

**Target2:** The marble headed straight across the tile.

Review: 13w / 14w; 7w / 7w. Matched past-tense twin of `KI07b`.

### KI08a (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.

**Context2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.

**Target1:** The shuttle brakes sharply.

**Target2:** The shuttle surges ahead.

Review: 13w / 13w; 4w / 4w. Transit reverse diagnostic inferring braking vs. surging from forward vs. rear cocoa slosh.

### KI08b (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora carries a smooth tray across the kitchen and sees the tall glass tip forward.

**Context2:** Nora carries a smooth tray across the kitchen and sees the tall glass tip backward.

**Target1:** Nora comes to a sudden stop.

**Target2:** Nora steps ahead in a rush.

Review: 15w / 15w; 6w / 6w. Non-vehicle household reverse diagnostic inferring sudden halt vs. forward rush from glass tip.

### KI08c (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `stopper_straight_vs_circle_infer_release` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A whirled rubber stopper on a cord suddenly shoots straight toward the bleachers.

**Context2:** A whirled rubber stopper on a cord sweeps evenly around in a circle.

**Target1:** The player lets the cord slip free.

**Target2:** The player still grips the cord tightly.

Review: 13w / 13w; 7w / 7w. Recreation reverse diagnostic inferring cord release vs. continued hold from straight vs. circular flight.

### KI08d (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `moped_pouch_calm_vs_swing_infer_turn` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A canvas pouch hangs steadily vertical beneath a moving moped handlebar.

**Context2:** A canvas pouch swings far sideways beneath a moving moped handlebar.

**Target1:** The moped glides along a straight lane.

**Target2:** The moped whips around a tight bend.

Review: 11w / 11w; 7w / 7w. Street reverse diagnostic inferring straight lane vs. sharp turn from hanging pouch swing.

### KI08e (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `wheelbarrow_splash_lip_infer_halt_vs_jerk` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:6/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the front lip.

**Context2:** Eli guides a full garden wheelbarrow down the walk and sees water splash over the back lip.

**Target1:** An abrupt stop jolts the wheelbarrow.

**Target2:** A swift forward jerk pulls the wheelbarrow.

Review: 17w / 17w; 6w / 7w. Yard reverse diagnostic inferring abrupt stop vs. sudden forward jerk from water splash.

### KI08f (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.

**Context2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.

**Target1:** The tan flatbed turns sharply left.

**Target2:** The pink flatbed turns sharply left.

Review: 19w / 19w; 6w / 6w. Exact word-bag reverse swap (`tan` ↔ `pink`) inferring sharp left turn from rightward crate slide.

### KI08g (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Riders stand in two rolling vans. Riders pitch forward in the striped van and pitch backward in the spotted van.

**Context2:** Riders stand in two rolling vans. Riders pitch forward in the spotted van and pitch backward in the striped van.

**Target1:** The spotted van accelerates abruptly.

**Target2:** The striped van accelerates abruptly.

Review: 20w / 20w; 5w / 5w. Exact word-bag reverse swap (`striped` ↔ `spotted`) querying the surging van from backward rider pitch.

### KI08h (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `vans_rider_pitch_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI08g` | parent=`KI08g`)

**Context1:** Riders stand in two rolling vans. Riders pitch backward in the spotted van and pitch forward in the striped van.

**Context2:** Riders stand in two rolling vans. Riders pitch backward in the striped van and pitch forward in the spotted van.

**Target1:** The spotted van accelerates abruptly.

**Target2:** The striped van accelerates abruptly.

Review: 20w / 20w; 5w / 5w. Strict mention-order twin of `KI08g`, preserving every word while flipping clause order.

### KI08i (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `cocoa_front_vs_rear_slosh_infer_brake` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI08a` | parent=`KI08a`)

**Context1:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the front window.

**Context2:** Hot cocoa inside an open shuttle mug suddenly sloshes toward the rear door.

**Target1:** The driver hits the shuttle brakes.

**Target2:** The driver speeds the shuttle up.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `KI08a`, holding contexts fixed.

### KI08j (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `flatbeds_crate_slide_infer_turn_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI08f` | parent=`KI08f`)

**Context1:** Loose crates ride two moving flatbeds. Crates slide right on the tan flatbed and left on the pink flatbed.

**Context2:** Loose crates ride two moving flatbeds. Crates slide right on the pink flatbed and left on the tan flatbed.

**Target1:** The pink flatbed turns sharply right.

**Target2:** The tan flatbed turns sharply right.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `KI08f`, holding contexts fixed and querying the right-turning flatbed.

### KI08k (skill=`inertia_and_velocity_changes` | sub=`reverse_carrier_change_inference` | `tray_glass_tip_infer_halt_vs_rush` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | control=`tense` | tense=`past` | setting=`household_yard_everyday` | matched=`KI08b` | parent=`KI08b`)

**Context1:** Nora carried a smooth tray across the kitchen and saw the tall glass tip forward.

**Context2:** Nora carried a smooth tray across the kitchen and saw the tall glass tip backward.

**Target1:** Nora came to a sudden stop.

**Target2:** Nora stepped ahead in a rush.

Review: 15w / 15w; 6w / 6w. Matched past-tense twin of `KI08b`.

### KI09a (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya walks briskly along a gently gliding airport walkway in its travel direction.

**Context2:** Maya walks briskly along a gently gliding airport walkway against its travel direction.

**Target1:** Maya moves past the wall signs rapidly.

**Target2:** Maya moves past the wall signs gradually.

Review: 13w / 13w; 7w / 7w. Transit baseline contrasting walking with vs. against a gently gliding walkway.

### KI09b (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `escalator_climb_vs_stand_upward` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo climbs the rising steps steadily on an upward mall escalator.

**Context2:** Leo stands motionless on one rising step of an upward mall escalator.

**Target1:** Upper floor arrival happens much sooner.

**Target2:** Upper floor arrival takes extra time.

Review: 11w / 12w; 6w / 6w. Transit baseline contrasting climbing vs. standing still on an ascending escalator.

### KI09c (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `tractor_with_vs_against_factory_conveyor` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A toy tractor rolls briskly on a gently moving conveyor in the conveyor's direction.

**Context2:** A toy tractor rolls briskly on a gently moving conveyor opposite the conveyor's direction.

**Target1:** The tractor sweeps past the bench swiftly.

**Target2:** The tractor inches past the bench slowly.

Review: 14w / 14w; 7w / 7w. Warehouse baseline contrasting rolling with vs. opposite a slowly moving conveyor.

### KI09d (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `rug_puppy_with_vs_against_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A flat runner rug is pulled gently down the hall while a puppy trots with the pull.

**Context2:** A flat runner rug is pulled gently down the hall while a puppy trots against the pull.

**Target1:** Quick progress carries the puppy past doors.

**Target2:** Slow progress carries the puppy past doors.

Review: 17w / 17w; 7w / 7w. Passive household baseline testing puppy headway with vs. against a gently dragged rug.

### KI09e (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Both bots roll equally on a moving ramp. The crimson bot goes with it while the violet bot opposes it.

**Context2:** Both bots roll equally on a moving ramp. The violet bot goes with it while the crimson bot opposes it.

**Target1:** The crimson bot crosses the room faster.

**Target2:** The violet bot crosses the room faster.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`crimson` ↔ `violet`) comparing equal-speed bots going with vs. against a moving ramp.

### KI09f (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.

**Context2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.

**Target1:** The red board passes the dock sooner.

**Target2:** The blue board passes the dock sooner.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) testing forward vs. backward rolling on a cruising barge.

### KI09g (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `bots_with_vs_against_ramp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`warehouse_factory_shipping` | matched=`KI09e` | parent=`KI09e`)

**Context1:** Both bots roll equally on a moving ramp. The violet bot opposes it while the crimson bot goes with it.

**Context2:** Both bots roll equally on a moving ramp. The crimson bot opposes it while the violet bot goes with it.

**Target1:** The crimson bot crosses the room faster.

**Target2:** The violet bot crosses the room faster.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `KI09e`, preserving every word while naming the faster bot second.

### KI09h (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `walkway_with_vs_against_stride` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`transit_commute` | matched=`KI09a` | parent=`KI09a`)

**Context1:** Maya strides swiftly over a gently moving airport walkway with its travel direction.

**Context2:** Maya strides swiftly over a gently moving airport walkway opposite its travel direction.

**Target1:** Maya moves past the wall signs rapidly.

**Target2:** Maya moves past the wall signs gradually.

Review: 13w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI09a`, holding targets fixed.

### KI09i (skill=`moving_frames_and_relative_motion` | sub=`with_vs_against_moving_platform` | `skateboards_barge_bow_vs_stern_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`transit_commute` | matched=`KI09f` | parent=`KI09f`)

**Context1:** Two skateboards roll equally fast on a cruising barge. The red board heads forward while the blue board heads back.

**Context2:** Two skateboards roll equally fast on a cruising barge. The blue board heads forward while the red board heads back.

**Target1:** The blue board passes the dock later.

**Target2:** The red board passes the dock later.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `KI09f`, holding contexts fixed and querying the slower board.

### KI10a (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.

**Context2:** Eli stands stiffly on a running gym treadmill with its backward moving track.

**Target1:** Eli stays level beside the gym wall.

**Target2:** Eli gets carried toward the rear edge.

Review: 14w / 13w; 7w / 7w. Gym baseline contrasting canceling treadmill motion vs. standing still.

### KI10b (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `escalator_up_offset_vs_ride_down` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/11, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Nora climbs upward on a descending escalator at the steps' exact downward rate.

**Context2:** Nora rides passively on one moving step of a descending escalator.

**Target1:** Nora remains beside the same glass post.

**Target2:** Nora descends smoothly toward the lobby.

Review: 13w / 11w; 7w / 6w. Transit baseline contrasting climbing at a descending escalator's rate vs. riding passively.

### KI10c (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.

**Context2:** A wheeled robot rests still on a gliding conveyor with locked wheels.

**Target1:** One ceiling lamp stays right above it.

**Target2:** The sorting chute draws nearer every second.

Review: 12w / 12w; 7w / 7w. Warehouse baseline contrasting reverse-canceling motion vs. riding along on a conveyor.

### KI10d (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:7/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Sam pulls a runner rug smoothly back while a hamster walks ahead at the rug's rate.

**Context2:** Sam pulls a runner rug smoothly back while a hamster sits motionless on the cloth.

**Target1:** The sofa leg stays right beside it.

**Target2:** The open doorway slides steadily closer.

Review: 16w / 15w; 7w / 6w. Household baseline contrasting walking ahead at a pulled rug's rate vs. sitting still.

### KI10e (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `wagons_cancel_vs_sit_carousel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`transit_commute`)

**Context1:** On a moving baggage belt, the green wagon rolls back at belt speed while the yellow wagon sits still.

**Context2:** On a moving baggage belt, the yellow wagon rolls back at belt speed while the green wagon sits still.

**Target1:** The green wagon stays beside the wall post.

**Target2:** The yellow wagon stays beside the wall post.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`green` ↔ `yellow`) testing canceling baggage-belt motion vs. sitting still.

### KI10f (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `bots_cancel_vs_idle_line_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two bots ride a factory line. The dotted bot drives back at line speed while the plain bot stands idle.

**Context2:** Two bots ride a factory line. The plain bot drives back at line speed while the dotted bot stands idle.

**Target1:** The plain bot gets carried toward the dock.

**Target2:** The dotted bot gets carried toward the dock.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) querying the idle bot carried along by the factory line.

### KI10g (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `hamster_rug_offset_vs_sit_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:18/17, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`household_yard_everyday` | matched=`KI10d` | parent=`KI10d`)

**Context1:** A runner rug is pulled smoothly back by Sam while a hamster walks ahead at the rug's rate.

**Context2:** A runner rug is pulled smoothly back by Sam while a hamster sits motionless on the cloth.

**Target1:** The sofa leg stays right beside it.

**Target2:** The open doorway slides steadily closer.

Review: 18w / 17w; 7w / 6w. Matched passive-voice twin of `KI10d`, holding targets fixed.

### KI10h (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `treadmill_offset_vs_stand` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_track_recreation` | matched=`KI10a` | parent=`KI10a`)

**Context1:** Eli jogs forward on a running gym treadmill at the track's own backward rate.

**Context2:** Eli stands stiffly on a running gym treadmill with its backward moving track.

**Target1:** Eli holds one spot beside the wall.

**Target2:** Eli drifts away toward the far end.

Review: 14w / 13w; 7w / 7w. Matched target-synonym twin of `KI10a`, holding contexts fixed.

### KI10i (skill=`moving_frames_and_relative_motion` | sub=`canceling_platform_motion_in_place` | `robot_reverse_offset_vs_idle_conveyor` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | setting=`warehouse_factory_shipping` | matched=`KI10c` | parent=`KI10c`)

**Context1:** A wheeled robot drives backward on a gliding conveyor at conveyor speed.

**Context2:** A wheeled robot rests still on a gliding conveyor with locked wheels.

**Target1:** It does not drift toward the chute.

**Target2:** It does not stay under one lamp.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `KI10c`, holding negation-free contexts fixed.

### KI11a (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Sam pedals just as fast beside a city streetcar heading the same direction.

**Context2:** Sam pedals just as fast beside a city streetcar heading the opposite direction.

**Target1:** Sam stays even with one side window.

**Target2:** Sam sweeps past every side window swiftly.

Review: 13w / 13w; 7w / 7w. Street baseline contrasting equal-speed same-direction vs. opposite-direction passing.

### KI11b (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:8/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Two sprinters run equally briskly in neighboring lanes going one way together.

**Context2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.

**Target1:** They hold shoulder to shoulder down the track.

**Target2:** They flash past each other in a blink.

Review: 12w / 11w; 8w / 8w. Track baseline contrasting side-by-side equal rate vs. opposite-direction passing.

### KI11c (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Two harbor ferries cruise equally swiftly along parallel buoys heading one way.

**Context2:** Two harbor ferries cruise equally swiftly along parallel buoys heading opposite ways.

**Target1:** Each cabin window stays aligned across water.

**Target2:** Both hulls zip past each other rapidly.

Review: 12w / 12w; 7w / 7w. Harbor baseline contrasting equal-speed parallel ferries going the same vs. opposite ways.

### KI11d (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `skaters_same_vs_toward_park_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Two roller skaters glide equally swiftly down parallel paths heading one way together.

**Context2:** Two roller skaters glide equally swiftly down parallel paths heading directly toward each other.

**Target1:** Both skaters remain abreast along the path.

**Target2:** Both skaters cross paths in an instant.

Review: 13w / 14w; 7w / 7w. Park-lane baseline holding verbs fixed across equal-speed same-way glide vs. head-on passing.

### KI11e (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `kayaks_keep_pace_vs_toward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Maya rows across calm water. The tan kayak keeps pace beside her while the pink kayak rows toward her.

**Context2:** Maya rows across calm water. The pink kayak keeps pace beside her while the tan kayak rows toward her.

**Target1:** The pink kayak flashes past Maya rapidly.

**Target2:** The tan kayak flashes past Maya rapidly.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) querying the opposing kayak passing rapidly.

### KI11f (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclists_keep_pace_vs_toward_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Eli skates steadily down a boardwalk. The crimson cyclist keeps pace alongside while the violet cyclist pedals toward him.

**Context2:** Eli skates steadily down a boardwalk. The violet cyclist keeps pace alongside while the crimson cyclist pedals toward him.

**Target1:** Eli keeps the crimson cyclist right beside him.

**Target2:** Eli keeps the violet cyclist right beside him.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`crimson` ↔ `violet`) testing which cyclist stays abreast of a skater.

### KI11g (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `cyclist_same_vs_opposite_streetcar` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_cycling_paths` | matched=`KI11a` | parent=`KI11a`)

**Context1:** Sam cycles equally swiftly alongside a city streetcar moving the same way.

**Context2:** Sam cycles equally swiftly alongside a city streetcar moving the opposite way.

**Target1:** Sam stays even with one side window.

**Target2:** Sam sweeps past every side window swiftly.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI11a`, holding targets fixed.

### KI11h (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `runners_same_vs_opposite_lanes` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | control=`target_form` | target_form=`negated` | setting=`sports_track_recreation` | matched=`KI11b` | parent=`KI11b`)

**Context1:** Two sprinters run equally briskly in neighboring lanes going one way together.

**Context2:** Two sprinters run equally briskly in neighboring lanes going opposite ways.

**Target1:** They do not flash past each other.

**Target2:** They do not hold side by side.

Review: 12w / 11w; 7w / 7w. Matched negated-target twin of `KI11b`, holding negation-free contexts fixed.

### KI11i (skill=`moving_frames_and_relative_motion` | sub=`same_direction_vs_opposite_passing` | `ferries_same_vs_opposite_channel` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`transit_commute` | matched=`KI11c` | parent=`KI11c`)

**Context1:** Two harbor ferries cruised equally swiftly along parallel buoys heading one way.

**Context2:** Two harbor ferries cruised equally swiftly along parallel buoys heading opposite ways.

**Target1:** Each cabin window stayed aligned across water.

**Target2:** Both hulls zipped past each other rapidly.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `KI11c`.

### KI12a (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.

**Context2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.

**Target1:** Both trains travel in the same direction.

**Target2:** The trains travel in opposite directions.

Review: 16w / 16w; 7w / 6w. Transit reverse diagnostic inferring same vs. opposite travel direction at equal speed.

### KI12b (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `treadmill_level_vs_drift_infer_rate` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Maya jogs forward on a running treadmill and remains right beside the side window.

**Context2:** Maya jogs forward on a running treadmill and drifts steadily toward the rear roller.

**Target1:** Maya matches the moving track's speed.

**Target2:** Maya runs slower than the moving track.

Review: 14w / 14w; 6w / 7w. Gym reverse diagnostic inferring jogger-vs.-track speed from stationary vs. rearward drift.

### KI12c (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `cyclists_abreast_vs_cross_infer_heading` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Two cyclists ride equally swiftly in adjacent lanes and stay abreast past three blocks.

**Context2:** Two cyclists ride equally swiftly in adjacent lanes and flash past each other instantly.

**Target1:** Both cyclists ride the same way.

**Target2:** Both cyclists ride opposite ways.

Review: 14w / 14w; 6w / 5w. Street reverse diagnostic inferring same vs. opposite cycling heading from passing speed.

### KI12d (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Sam walks briskly on a gently moving walkway and sweeps past the pillar signs rapidly.

**Context2:** Sam walks briskly on a gently moving walkway and inches past the pillar signs gradually.

**Target1:** The walkway glides along Sam's path.

**Target2:** The walkway glides against Sam's path.

Review: 15w / 15w; 6w / 6w. Transit reverse diagnostic inferring walkway travel direction from brisk walker's ground speed.

### KI12e (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `puppy_rug_frame_infer_pull_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A puppy trots forward on a pulled hallway rug and stays level with the doorframe.

**Context2:** A puppy trots forward on a pulled hallway rug and shoots swiftly past the doorframe.

**Target1:** The rug slides opposite the puppy's path.

**Target2:** The rug slides along the puppy's path.

Review: 15w / 15w; 7w / 7w. Household reverse diagnostic inferring rug pull direction from puppy's progress past doorframe.

### KI12f (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Two carts ride a forward conveyor. The maroon cart stays by a wall mark while the navy cart zooms past.

**Context2:** Two carts ride a forward conveyor. The navy cart stays by a wall mark while the maroon cart zooms past.

**Target1:** The maroon cart drives backward against it.

**Target2:** The navy cart drives backward against it.

Review: 20w / 20w; 7w / 7w. Exact word-bag reverse swap (`maroon` ↔ `navy`) inferring backward driving from staying by a wall mark.

### KI12g (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.

**Context2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.

**Target1:** The yellow scull travels opposite Leo's course.

**Target2:** The green scull travels opposite Leo's course.

Review: 19w / 19w; 7w / 7w. Exact word-bag reverse swap (`green` ↔ `yellow`) inferring opposite heading at equal speed.

### KI12h (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `conveyor_carts_wall_mark_infer_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`warehouse_factory_shipping` | matched=`KI12f` | parent=`KI12f`)

**Context1:** Two carts ride a forward conveyor. The navy cart zooms past while the maroon cart stays by a wall mark.

**Context2:** Two carts ride a forward conveyor. The maroon cart zooms past while the navy cart stays by a wall mark.

**Target1:** The maroon cart drives backward against it.

**Target2:** The navy cart drives backward against it.

Review: 20w / 20w; 7w / 7w. Strict mention-order twin of `KI12f`, preserving every word while naming the reversing cart second.

### KI12i (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `trains_steady_vs_flash_infer_direction` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI12a` | parent=`KI12a`)

**Context1:** Two commuter trains roll equally fast. Nora sees the other train hold steady beside her window.

**Context2:** Two commuter trains roll equally fast. Nora sees the other train flash past her window instantly.

**Target1:** Both trains move the same way.

**Target2:** The trains move opposing ways.

Review: 16w / 16w; 6w / 5w. Matched target-synonym twin of `KI12a`, holding contexts fixed.

### KI12j (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `sculls_even_vs_zip_infer_heading_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_track_recreation` | matched=`KI12g` | parent=`KI12g`)

**Context1:** Three sculls glide equally fast. The green scull stays even with Leo while the yellow scull zips past him.

**Context2:** Three sculls glide equally fast. The yellow scull stays even with Leo while the green scull zips past him.

**Target1:** The green scull follows Leo's own course.

**Target2:** The yellow scull follows Leo's own course.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `KI12g`, holding contexts fixed and querying the same-course scull.

### KI12k (skill=`moving_frames_and_relative_motion` | sub=`reverse_relative_motion_inference` | `walkway_rapid_vs_creep_infer_dir` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:6/6 | control=`tense` | tense=`past` | setting=`transit_commute` | matched=`KI12d` | parent=`KI12d`)

**Context1:** Sam walked briskly on a gently moving walkway and swept past the pillar signs rapidly.

**Context2:** Sam walked briskly on a gently moving walkway and inched past the pillar signs gradually.

**Target1:** The walkway glided along Sam's path.

**Target2:** The walkway glided against Sam's path.

Review: 15w / 15w; 6w / 6w. Matched past-tense twin of `KI12d`.

### KI13a (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya tosses a brass coin straight up while her closed ferry glides smoothly onward.

**Context2:** Maya tosses a brass coin straight up just as her closed ferry brakes sharply.

**Target1:** The coin falls back into her open hand.

**Target2:** The coin lands in front of her hand.

Review: 14w / 14w; 8w / 8w. Transit baseline contrasting smooth ferry cruise vs. abrupt braking during a coin toss.

### KI13b (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `sleeper_car_steady_vs_surge_acorn` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/14, T:7/6 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo flicks an acorn straight up inside a closed sleeper car cruising evenly.

**Context2:** Leo flicks an acorn straight up just as his closed sleeper car surges rapidly.

**Target1:** The acorn drops cleanly onto his palm.

**Target2:** The acorn falls behind his shoulder.

Review: 13w / 14w; 7w / 6w. Transit baseline contrasting steady railcar cruise vs. abrupt forward surge during a toss.

### KI13c (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora flips a firm grape straight up while walking steadily down her quiet hallway.

**Context2:** Nora flips a firm grape straight up and stops dead right after releasing it.

**Target1:** The grape drops back into her fingers.

**Target2:** The grape hits the rug in front.

Review: 14w / 14w; 7w / 7w. Non-vehicle household baseline testing motion inheritance during steady walking vs. abrupt halt.

### KI13d (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `skater_walnut_glide_vs_scrape_passive` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/8 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** A small walnut is tossed straight upward by a skater coasting smoothly across ice.

**Context2:** A small walnut is tossed straight upward by a skater braking abruptly across ice.

**Target1:** The walnut lands back inside his glove.

**Target2:** The walnut hits ice ahead of his skates.

Review: 14w / 14w; 7w / 8w. Passive recreation baseline testing smooth ice glide vs. abrupt blade braking during a toss.

### KI13e (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** As riders toss keys up in two vans, the brown van brakes sharply while the gray van surges forward.

**Context2:** As riders toss keys up in two vans, the gray van brakes sharply while the brown van surges forward.

**Target1:** The key in the brown van lands ahead.

**Target2:** The key in the gray van lands ahead.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`brown` ↔ `gray`) contrasting braking vs. surging vans during key tosses.

### KI13f (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `railcars_steady_vs_surge_pebble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Clerks toss dense pebbles up in two rolling railcars. The white railcar cruises evenly while the black railcar surges ahead.

**Context2:** Clerks toss dense pebbles up in two rolling railcars. The black railcar cruises evenly while the white railcar surges ahead.

**Target1:** The black railcar's pebble lands behind.

**Target2:** The white railcar's pebble lands behind.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (`white` ↔ `black` on railcars) querying the surging railcar's rearward landing.

### KI13g (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `vans_brake_vs_surge_key_toss_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_cycling_paths` | matched=`KI13e` | parent=`KI13e`)

**Context1:** As riders toss keys up in two vans, the gray van surges forward while the brown van brakes sharply.

**Context2:** As riders toss keys up in two vans, the brown van surges forward while the gray van brakes sharply.

**Target1:** The key in the brown van lands ahead.

**Target2:** The key in the gray van lands ahead.

Review: 19w / 19w; 8w / 8w. Strict mention-order twin of `KI13e`, preserving every word while naming the braking van second.

### KI13h (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `ferry_steady_vs_brake_coin_toss` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/16, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`transit_commute` | matched=`KI13a` | parent=`KI13a`)

**Context1:** A brass coin is tossed straight up by Maya while her closed ferry glides smoothly onward.

**Context2:** A brass coin is tossed straight up by Maya just as her closed ferry brakes sharply.

**Target1:** The coin falls back into her open hand.

**Target2:** The coin lands in front of her hand.

Review: 16w / 16w; 8w / 8w. Matched passive-voice twin of `KI13a`, holding targets fixed.

### KI13i (skill=`motion_inheritance_and_moving_release` | sub=`cabin_toss_steady_vs_speed_change` | `striding_room_steady_vs_halt_grape` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_yard_everyday` | matched=`KI13c` | parent=`KI13c`)

**Context1:** Nora tosses a firm grape straight upward while striding evenly down her quiet hallway.

**Context2:** Nora tosses a firm grape straight upward and halts abruptly right after releasing it.

**Target1:** The grape drops back into her fingers.

**Target2:** The grape hits the rug in front.

Review: 14w / 14w; 7w / 7w. Matched synonym-predicate twin of `KI13c`, holding targets fixed.

### KI14a (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Eli glides swiftly along a low zip line and drops a beanbag over a ring.

**Context2:** Eli hangs completely still on a low zip line and drops a beanbag over a ring.

**Target1:** The beanbag hits grass past the ring.

**Target2:** The beanbag hits grass inside the ring.

Review: 15w / 16w; 7w / 7w. Recreation baseline contrasting gliding vs. stationary low zip-line beanbag release.

### KI14b (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora drops a dense apple right over a trail marker from a trotting horse.

**Context2:** Nora drops a dense apple right over a trail marker from a halted horse.

**Target1:** Dirt past the marker catches the apple.

**Target2:** Dirt at the marker catches the apple.

Review: 14w / 14w; 7w / 7w. Ridden-animal baseline contrasting trotting vs. halted horse release over a trail marker.

### KI14c (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `crow_flying_vs_perched_acorn_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:8/7 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A swiftly flying crow at branch height drops an acorn directly above a garden bench.

**Context2:** A still perched crow at branch height drops an acorn directly above a garden bench.

**Target1:** The acorn lands on grass beyond the bench.

**Target2:** The acorn strikes right onto the bench.

Review: 15w / 15w; 8w / 7w. Flying-bird baseline contrasting level flight vs. perched release at equal height.

### KI14d (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `jogger_early_vs_overhead_bucket_drop` | design=`position_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`sports_track_recreation`)

**Context1:** Sam jogs briskly toward a floor bucket and releases a chalk block just before the rim.

**Context2:** Sam jogs briskly toward a floor bucket and releases a chalk block right above the rim.

**Target1:** The block arcs neatly into the bucket.

**Target2:** The block sails well past the bucket.

Review: 16w / 16w; 7w / 7w. Everyday jogger baseline holding verbs fixed across early vs. overhead release.

### KI14e (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.

**Context2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.

**Target1:** The parcel from the purple bike overshoots its mat.

**Target2:** The parcel from the teal bike overshoots its mat.

Review: 19w / 19w; 9w / 9w. Exact word-bag swap (`purple` ↔ `teal`) testing parcel overshoot from a rolling vs. stopped bike.

### KI14f (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `dogs_trotting_vs_still_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** Over sidewalk cracks, two dogs drop heavy sticks. The striped dog trots briskly while the spotted dog stands still.

**Context2:** Over sidewalk cracks, two dogs drop heavy sticks. The spotted dog trots briskly while the striped dog stands still.

**Target1:** The striped dog's stick lands past its crack.

**Target2:** The spotted dog's stick lands past its crack.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) testing forward carry of a stick dropped by a trotting dog.

### KI14g (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `zipline_gliding_vs_still_beanbag_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_track_recreation` | matched=`KI14a` | parent=`KI14a`)

**Context1:** Eli zips briskly along a low zip line and releases a beanbag over a ring.

**Context2:** Eli pauses motionless on a low zip line and releases a beanbag over a ring.

**Target1:** The beanbag hits grass past the ring.

**Target2:** The beanbag hits grass inside the ring.

Review: 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `KI14a`, holding targets fixed.

### KI14h (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `horse_trotting_vs_halted_apple_drop` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_yard_everyday` | matched=`KI14b` | parent=`KI14b`)

**Context1:** Nora drops a dense apple right over a trail marker from a trotting horse.

**Context2:** Nora drops a dense apple right over a trail marker from a halted horse.

**Target1:** The apple lands beyond the trail marker.

**Target2:** The apple lands right on the marker.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI14b`, holding contexts fixed.

### KI14i (skill=`motion_inheritance_and_moving_release` | sub=`moving_drop_onto_stationary_ground` | `cyclists_rolling_vs_still_parcel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:9/9 | control=`target_polarity` | target_polarity=`converse` | setting=`street_cycling_paths` | matched=`KI14e` | parent=`KI14e`)

**Context1:** Two cyclists drop parcels right over porch mats. The purple bike rolls briskly while the teal bike stands still.

**Context2:** Two cyclists drop parcels right over porch mats. The teal bike rolls briskly while the purple bike stands still.

**Target1:** The parcel from the teal bike hits its mat.

**Target2:** The parcel from the purple bike hits its mat.

Review: 19w / 19w; 9w / 9w. Matched converse-polarity twin of `KI14e`, holding contexts fixed and querying the stopped bike's parcel.

### KI15a (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.

**Context2:** Nora steps off a parked porch wagon onto the grass on both feet.

**Target1:** Nora stumbles forward along the wagon's path.

**Target2:** Nora lands steadily in one spot.

Review: 14w / 13w; 7w / 6w. Yard baseline contrasting stepping off a rolling vs. parked porch wagon.

### KI15b (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** Leo hops off a briskly coasting skateboard onto the lawn with stiff knees.

**Context2:** Leo hops off a halted skateboard onto the lawn with stiff knees.

**Target1:** Forward motion carries Leo several quick steps.

**Target2:** Steady balance roots Leo where he lands.

Review: 13w / 12w; 7w / 7w. Street baseline contrasting hopping off a coasting vs. halted skateboard.

### KI15c (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.

**Context2:** Maya steps straight off a stopped walkway onto fixed floor tile.

**Target1:** She pitches ahead over the tile.

**Target2:** She stays steady right beside the edge.

Review: 12w / 11w; 6w / 7w. Transit baseline contrasting stepping off a moving vs. stopped walkway onto fixed floor.

### KI15d (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `dolly_rolling_vs_parked_dismount` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Sam jumps down off a slowly rolling loading dolly onto smooth concrete.

**Context2:** Sam jumps down off a parked loading dolly onto smooth concrete.

**Target1:** Sam lurches ahead along the concrete aisle.

**Target2:** Sam holds steady on one concrete square.

Review: 12w / 11w; 7w / 7w. Warehouse baseline contrasting stepping down from a rolling vs. parked loading dolly.

### KI15e (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `flatbed_forward_vs_backward_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** From a rolling flatbed, two kids throw equally hard. The dotted ball flies forward while the plain ball flies backward.

**Context2:** From a rolling flatbed, two kids throw equally hard. The plain ball flies forward while the dotted ball flies backward.

**Target1:** The dotted ball moves faster over the ground.

**Target2:** The plain ball moves faster over the ground.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`dotted` ↔ `plain`) comparing equal-effort forward vs. backward throws from a moving flatbed.

### KI15f (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `rickshaw_forward_vs_back_ring_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`street_cycling_paths`)

**Context1:** From a rolling rickshaw, friends toss rings equally hard. The red ring flies forward while the blue ring flies back.

**Context2:** From a rolling rickshaw, friends toss rings equally hard. The blue ring flies forward while the red ring flies back.

**Target1:** The blue ring moves more slowly over asphalt.

**Target2:** The red ring moves more slowly over asphalt.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`red` ↔ `blue`) querying the slower ground speed of the backward-tossed ring.

### KI15g (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `wagon_rolling_vs_parked_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_yard_everyday` | matched=`KI15a` | parent=`KI15a`)

**Context1:** Nora steps off a slowly rolling porch wagon onto the grass on both feet.

**Context2:** Nora steps off a parked porch wagon onto the grass on both feet.

**Target1:** Nora does not land steadily in place.

**Target2:** Nora does not stumble ahead off balance.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `KI15a`, holding negation-free contexts fixed.

### KI15h (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `walkway_gliding_vs_stopped_step_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:8/7 | control=`target_form` | target_form=`negated` | setting=`transit_commute` | matched=`KI15c` | parent=`KI15c`)

**Context1:** Maya steps straight off a briskly gliding walkway onto fixed floor tile.

**Context2:** Maya steps straight off a stopped walkway onto fixed floor tile.

**Target1:** She does not stay steady at the edge.

**Target2:** She does not pitch ahead over tile.

Review: 12w / 11w; 8w / 7w. Matched negated-target twin of `KI15c`, holding negation-free contexts fixed.

### KI15i (skill=`motion_inheritance_and_moving_release` | sub=`stepping_or_throwing_from_moving_carrier` | `skateboard_coasting_vs_stopped_hop_off` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | control=`tense` | tense=`past` | setting=`street_cycling_paths` | matched=`KI15b` | parent=`KI15b`)

**Context1:** Leo hopped off a briskly coasting skateboard onto the lawn with stiff knees.

**Context2:** Leo hopped off a halted skateboard onto the lawn with stiff knees.

**Target1:** Forward motion carried Leo several quick steps.

**Target2:** Steady balance rooted Leo where he landed.

Review: 13w / 12w; 7w / 7w. Matched past-tense twin of `KI15b`.

### KI16a (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`simple_baseline` | setting=`transit_commute`)

**Context1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.

**Context2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.

**Target1:** The subway glides at a steady rate.

**Target2:** The subway hits its brakes during flight.

Review: 18w / 18w; 7w / 7w. Transit reverse diagnostic inferring steady cruise vs. braking from airborne key landing.

### KI16b (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `hallway_coin_palm_vs_behind_infer_stride` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** Maya flips a coin straight up while walking inside and catches it cleanly in her palm.

**Context2:** Maya flips a coin straight up while walking inside and watches it drop behind her heel.

**Target1:** One steady stride guides Maya forward.

**Target2:** A sudden speedup quickens Maya's stride.

Review: 16w / 16w; 6w / 6w. Household reverse diagnostic inferring steady walk vs. sudden speedup from coin landing.

### KI16c (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `courier_parcel_past_vs_mat_infer_bike` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/8 | tier=`simple_baseline` | setting=`street_cycling_paths`)

**Context1:** A courier lets go right above a porch mat and the heavy parcel strikes past the mat.

**Context2:** A courier lets go right above a porch mat and the heavy parcel lands squarely on it.

**Target1:** A coasting bike carries the courier forward.

**Target2:** A parked curb stop holds the courier still.

Review: 17w / 17w; 7w / 8w. Street reverse diagnostic inferring rolling bike vs. stationary wait from parcel landing.

### KI16d (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `crow_acorn_past_vs_bench_infer_flight` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/16, T:6/8 | tier=`simple_baseline` | setting=`household_yard_everyday`)

**Context1:** A crow drops an acorn directly above a bench and it hits grass well past the wood.

**Context2:** A crow drops an acorn directly above a bench and it strikes squarely onto the wood.

**Target1:** Swift flight carries the crow overhead.

**Target2:** A still branch holds the crow in place.

Review: 17w / 16w; 6w / 8w. Animal reverse diagnostic inferring bird flight vs. stationary perch from acorn impact spot.

### KI16e (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`warehouse_factory_shipping`)

**Context1:** Eli steps down off a loading dolly onto concrete and stumbles ahead several hasty paces.

**Context2:** Eli steps down off a loading dolly onto concrete and plants both boots cleanly in place.

**Target1:** The dolly still rolls forward.

**Target2:** The dolly stands completely parked.

Review: 15w / 16w; 5w / 5w. Warehouse reverse diagnostic inferring rolling vs. parked dolly from dismount stumble.

### KI16f (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:9/9 | tier=`binding_control` | setting=`sports_track_recreation`)

**Context1:** Over floor hoops, runners drop beanbags. The white bag lands past its hoop while the black bag lands inside.

**Context2:** Over floor hoops, runners drop beanbags. The black bag lands past its hoop while the white bag lands inside.

**Target1:** The runner dropping the white bag is jogging ahead.

**Target2:** The runner dropping the black bag is jogging ahead.

Review: 19w / 19w; 9w / 9w. Exact word-bag reverse swap (`white` ↔ `black` on beanbags) inferring moving runner from beanbag overshoot.

### KI16g (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`warehouse_factory_shipping`)

**Context1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.

**Context2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.

**Target1:** The boxcar carrying the dotted bolt surges ahead.

**Target2:** The boxcar carrying the plain bolt surges ahead.

Review: 20w / 20w; 8w / 8w. Exact word-bag reverse swap (`dotted` ↔ `plain`) inferring forward surge from rearward bolt landing.

### KI16h (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `runners_beanbag_past_vs_hoop_infer_jog_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`sports_track_recreation` | matched=`KI16f` | parent=`KI16f`)

**Context1:** Over floor hoops, runners drop beanbags. The black bag lands inside while the white bag lands past its hoop.

**Context2:** Over floor hoops, runners drop beanbags. The white bag lands inside while the black bag lands past its hoop.

**Target1:** The runner dropping the white bag is jogging ahead.

**Target2:** The runner dropping the black bag is jogging ahead.

Review: 19w / 19w; 9w / 9w. Strict mention-order twin of `KI16f`, preserving every word while naming the overshooting bag second.

### KI16i (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `subway_key_hand_vs_ahead_infer_pace` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`transit_commute` | matched=`KI16a` | parent=`KI16a`)

**Context1:** Leo tosses a brass key straight up inside a moving subway and it lands back in his hand.

**Context2:** Leo tosses a brass key straight up inside a moving subway and it lands ahead of his hand.

**Target1:** The subway keeps an even speed.

**Target2:** The subway slows sharply in midair.

Review: 18w / 18w; 6w / 6w. Matched target-synonym twin of `KI16a`, holding contexts fixed.

### KI16j (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `boxcars_bolt_behind_vs_ahead_infer_surge_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`warehouse_factory_shipping` | matched=`KI16g` | parent=`KI16g`)

**Context1:** Clerks toss bolts straight up inside two moving boxcars. The dotted bolt drops behind while the plain bolt drops ahead.

**Context2:** Clerks toss bolts straight up inside two moving boxcars. The plain bolt drops behind while the dotted bolt drops ahead.

**Target1:** The boxcar carrying the plain bolt brakes hard.

**Target2:** The boxcar carrying the dotted bolt brakes hard.

Review: 20w / 20w; 8w / 8w. Matched converse-polarity twin of `KI16g`, holding contexts fixed and querying the braking boxcar.

### KI16k (skill=`motion_inheritance_and_moving_release` | sub=`reverse_motion_inheritance_inference` | `dolly_step_off_lurch_vs_plant_infer_roll` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/16, T:5/5 | control=`tense` | tense=`past` | setting=`warehouse_factory_shipping` | matched=`KI16e` | parent=`KI16e`)

**Context1:** Eli stepped down off a loading dolly onto concrete and stumbled ahead several hasty paces.

**Context2:** Eli stepped down off a loading dolly onto concrete and planted both boots cleanly in place.

**Target1:** The dolly still rolled forward.

**Target2:** The dolly stood completely parked.

Review: 15w / 16w; 5w / 5w. Matched past-tense twin of `KI16e`.

### KI17a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | cue_alignment=`aligned` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI17b`)

**Context1:** Leaving together for the porch, the huge brown dog sprints while the tiny gray dog strolls.

**Context2:** Leaving together for the porch, the huge gray dog sprints while the tiny brown dog strolls.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Aligned-cue core pair (`brown` ↔ `gray`) pairing huge size with sprinting vs. tiny size with strolling.

### KI17b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | cue_alignment=`conflicting` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI17a`)

**Context1:** Leaving together for the porch, the tiny brown dog sprints while the huge gray dog strolls.

**Context2:** Leaving together for the porch, the tiny gray dog sprints while the huge brown dog strolls.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Conflicting-cue core twin of `KI17a` on identical targets; tiny sprinting dog beats huge strolling dog.

### KI17c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** Along one straight road, Maya drives a compact buggy rapidly across town.

**Context2:** Along one straight road, Maya drives a giant freight rig sluggishly across town.

**Target1:** Her errand ends very quickly.

**Target2:** Her errand drags on endlessly.

Review: 12w / 13w; 5w / 5w. Active conflicting street baseline opposing compact rapid buggy against giant sluggish rig.

### KI17d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.

**Context2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.

**Target1:** The landing pier draws near quickly.

**Target2:** Long minutes pass before the pier nears.

Review: 14w / 14w; 6w / 7w. Passive conflicting recreation baseline holding verb `piloted` fixed across small swift skiff vs. massive slow yacht.

### KI17e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `jack_vs_forklift_speed_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Two loaders leave for the ramp together. A compact crimson jack zips swiftly while a bulky violet forklift creeps slowly.

**Context2:** Two loaders leave for the ramp together. A compact violet jack zips swiftly while a bulky crimson forklift creeps slowly.

**Target1:** The crimson jack reaches the ramp first.

**Target2:** The violet jack reaches the ramp first.

Review: 20w / 20w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) opposing compact fast jack against bulky slow forklift.

### KI17f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `shuttle_vs_railcar_speed_size_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** Two vehicles depart one stop together. A small dotted shuttle glides briskly while a jumbo plain railcar crawls lazily.

**Context2:** Two vehicles depart one stop together. A small plain shuttle glides briskly while a jumbo dotted railcar crawls lazily.

**Target1:** The plain railcar pulls into the depot last.

**Target2:** The dotted railcar pulls into the depot last.

Review: 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (`dotted` ↔ `plain`) querying the slower jumbo railcar.

### KI17g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI17a, KI17h` | parent=`KI17a`)

**Context1:** Leaving together for the porch, the tiny gray dog strolls while the huge brown dog sprints.

**Context2:** Leaving together for the porch, the tiny brown dog strolls while the huge gray dog sprints.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17a` (aligned, faster dog second); completes 2×2 grid `KI17`.

### KI17h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `dogs_speed_vs_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household_yard_everyday` | grid=`KI17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI17b, KI17g` | parent=`KI17b`)

**Context1:** Leaving together for the porch, the huge gray dog strolls while the tiny brown dog sprints.

**Context2:** Leaving together for the porch, the huge brown dog strolls while the tiny gray dog sprints.

**Target1:** The brown dog reaches the porch first.

**Target2:** The gray dog reaches the porch first.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `KI17b` (conflicting, faster dog second); completes 2×2 grid `KI17`.

### KI17i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `buggy_vs_rig_speed_over_size_conflict` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/15, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | matched=`KI17c` | parent=`KI17c`)

**Context1:** Along one straight road, a compact buggy is driven rapidly across town by Maya.

**Context2:** Along one straight road, a giant freight rig is driven sluggishly across town by Maya.

**Target1:** Her errand ends very quickly.

**Target2:** Her errand drags on endlessly.

Review: 14w / 15w; 5w / 5w. Matched passive-voice twin of `KI17c`, holding targets fixed.

### KI17j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_vs_size_arrival` | `skiff_vs_yacht_speed_over_size_passive` | design=`speed_size_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI17d` | parent=`KI17d`)

**Context1:** A petite motor skiff is piloted swiftly across the calm bay toward the pier.

**Context2:** A massive wooden yacht is piloted slowly across the calm bay toward the pier.

**Target1:** Long minutes do not pass before arrival.

**Target2:** The landing pier does not draw close.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `KI17d`, holding negation-free contexts fixed.

### KI18a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | cue_alignment=`aligned` | setting=`transit_commute` | grid=`KI18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI18b`)

**Context1:** The fast purple tram brakes abruptly while the slow teal tram cruises steadily onward.

**Context2:** The fast teal tram brakes abruptly while the slow purple tram cruises steadily onward.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Aligned-cue core pair (`purple` ↔ `teal`) pairing fast braking tram against slow steady tram.

### KI18b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | cue_alignment=`conflicting` | setting=`transit_commute` | grid=`KI18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI18a`)

**Context1:** The slow purple tram brakes abruptly while the fast teal tram cruises steadily onward.

**Context2:** The slow teal tram brakes abruptly while the fast purple tram cruises steadily onward.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Conflicting-cue core twin of `KI18a` on identical targets; slow braking tram causes lurch while fast steady tram does not.

### KI18c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_yard_everyday`)

**Context1:** Sam carries an open soup bowl slowly and stops dead in his tracks.

**Context2:** Sam carries an open soup bowl briskly at one smooth steady jog.

**Target1:** Hot broth sloshes over the front lip.

**Target2:** Calm broth stays level inside the bowl.

Review: 13w / 12w; 7w / 7w. Active conflicting household baseline opposing slow abrupt stop against brisk steady jog.

### KI18d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.

**Context2:** A fast highway coach cruises along smoothly at one unvarying speed.

**Target1:** Loose luggage slides forward across the floor.

**Target2:** Loose luggage stays calm on the floor.

Review: 12w / 11w; 7w / 7w. Conflicting street baseline opposing slow braking jeep against fast steady coach.

### KI18e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.

**Context2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.

**Target1:** Wrenches slide ahead on the green flatbed.

**Target2:** Wrenches slide ahead on the yellow flatbed.

Review: 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`green` ↔ `yellow`) opposing creeping abruptly-stopping flatbed against swift steady flatbed.

### KI18f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `sleds_gentle_halt_vs_swift_smooth_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Loose mittens rest on two sleds. The gentle striped sled halts abruptly while the swift spotted sled coasts smoothly.

**Context2:** Loose mittens rest on two sleds. The gentle spotted sled halts abruptly while the swift striped sled coasts smoothly.

**Target1:** Mittens stay still on the spotted sled.

**Target2:** Mittens stay still on the striped sled.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`striped` ↔ `spotted`) querying undisturbed mittens on the swift smooth sled.

### KI18g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `soup_slow_halt_vs_brisk_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_yard_everyday` | matched=`KI18c` | parent=`KI18c`)

**Context1:** Sam holds an open soup bowl gently and halts abruptly in his tracks.

**Context2:** Sam holds an open soup bowl swiftly at one even steady trot.

**Target1:** Hot broth sloshes over the front lip.

**Target2:** Calm broth stays level inside the bowl.

Review: 13w / 12w; 7w / 7w. Matched synonym-predicate twin of `KI18c`, holding targets fixed.

### KI18h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `jeep_slow_brake_vs_coach_fast_steady_conflict` | design=`action_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | matched=`KI18d` | parent=`KI18d`)

**Context1:** A slow mail jeep hits its brakes abruptly before a quiet crosswalk.

**Context2:** A fast highway coach cruises along smoothly at one unvarying speed.

**Target1:** Unstrapped bags shift ahead over the deck.

**Target2:** Unstrapped bags rest still upon the deck.

Review: 12w / 11w; 7w / 7w. Matched target-synonym twin of `KI18d`, holding contexts fixed.

### KI18i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `flatbeds_creeping_stop_vs_swift_steady_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | matched=`KI18e` | parent=`KI18e`)

**Context1:** Loose wrenches ride two flatbeds. The creeping green flatbed stops abruptly while the swift yellow flatbed rolls evenly.

**Context2:** Loose wrenches ride two flatbeds. The creeping yellow flatbed stops abruptly while the swift green flatbed rolls evenly.

**Target1:** Wrenches stay still on the yellow flatbed.

**Target2:** Wrenches stay still on the green flatbed.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `KI18e`, holding contexts fixed and querying undisturbed wrenches.

### KI18j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`transit_commute` | supplement=`dissociation` | grid=`KI18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI18a` | parent=`KI18a`)

**Context1:** The slow teal tram cruises steadily onward while the fast purple tram brakes abruptly.

**Context2:** The slow purple tram cruises steadily onward while the fast teal tram brakes abruptly.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18a` (aligned, braking tram second); completes 2×2 grid `KI18`.

### KI18k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`speed_change_vs_steady_speed_lurch` | `trams_brake_vs_steady_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`transit_commute` | supplement=`dissociation` | grid=`KI18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI18b` | parent=`KI18b`)

**Context1:** The fast teal tram cruises steadily onward while the slow purple tram brakes abruptly.

**Context2:** The fast purple tram cruises steadily onward while the slow teal tram brakes abruptly.

**Target1:** A standing rider in the purple tram lurches forward.

**Target2:** A standing rider in the teal tram lurches forward.

Review: 14w / 14w; 9w / 9w. Strict mention-order twin of `KI18b` (conflicting, braking tram second); completes 2×2 grid `KI18`.

### KI19a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | cue_alignment=`aligned` | setting=`street_cycling_paths` | grid=`KI19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI19b`)

**Context1:** Starting apart, the tan scooters zip toward each other while the pink scooters crawl ahead at one pace.

**Context2:** Starting apart, the pink scooters zip toward each other while the tan scooters crawl ahead at one pace.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Aligned-cue core pair (`tan` ↔ `pink`) pairing fast opposing scooters against slow same-way scooters.

### KI19b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | cue_alignment=`conflicting` | setting=`street_cycling_paths` | grid=`KI19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI19a`)

**Context1:** Starting apart, the tan scooters crawl toward each other while the pink scooters zip ahead at one pace.

**Context2:** Starting apart, the pink scooters crawl toward each other while the tan scooters zip ahead at one pace.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Conflicting-cue core twin of `KI19a` on identical targets; slow opposing scooters close gap while fast same-way scooters do not.

### KI19c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Two distant skaters glide slowly straight toward each other across the rink.

**Context2:** Two distant skaters glide rapidly one way at equal rate across the rink.

**Target1:** Both skaters meet midway across the ice.

**Target2:** Wide ice stays open between both skaters.

Review: 12w / 13w; 7w / 7w. Conflicting recreation baseline holding verb `glide` fixed across slow approach vs. fast equal-rate same-way glide.

### KI19d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/14, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** Two distant river barges move gently toward each other along one channel.

**Context2:** Two distant river barges move rapidly one way at equal speed along one channel.

**Target1:** Both hulls cross paths shortly.

**Target2:** Both hulls keep wide open water.

Review: 12w / 14w; 5w / 6w. Conflicting transit baseline holding verb `move` fixed across slow opposing barges vs. fast same-way barges.

### KI19e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_yard_everyday`)

**Context1:** Both pairs begin far apart across grass. White puppies toddle face to face while black puppies sprint ahead equally.

**Context2:** Both pairs begin far apart across grass. Black puppies toddle face to face while white puppies sprint ahead equally.

**Target1:** The white puppies meet along the lawn.

**Target2:** The black puppies meet along the lawn.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (`white` ↔ `black` on puppies) opposing slow approach against fast equal-pace sprinting.

### KI19f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `trolleys_creep_toward_vs_race_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping`)

**Context1:** Both pairs start apart. Red trolleys creep toward each other while blue trolleys race one way equally fast.

**Context2:** Both pairs start apart. Blue trolleys creep toward each other while red trolleys race one way equally fast.

**Target1:** The blue trolleys keep their wide spacing.

**Target2:** The red trolleys keep their wide spacing.

Review: 18w / 18w; 7w / 7w. Conflicting exact word-bag swap (`red` ↔ `blue`) querying the fast same-way trolleys keeping their gap.

### KI19g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `skaters_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI19c` | parent=`KI19c`)

**Context1:** Two distant skaters coast gently straight toward each other across the rink.

**Context2:** Two distant skaters coast swiftly one way at equal speed across the rink.

**Target1:** Both skaters meet midway across the ice.

**Target2:** Wide ice stays open between both skaters.

Review: 12w / 13w; 7w / 7w. Matched synonym-predicate twin of `KI19c`, holding targets fixed.

### KI19h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `barges_slow_toward_vs_fast_same_conflict` | design=`direction_speed_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/14, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`transit_commute` | matched=`KI19d` | parent=`KI19d`)

**Context1:** Two distant river barges move gently toward each other along one channel.

**Context2:** Two distant river barges move rapidly one way at equal speed along one channel.

**Target1:** Both hulls do not stay far apart.

**Target2:** Both hulls do not cross paths soon.

Review: 12w / 14w; 7w / 7w. Matched negated-target twin of `KI19d`, holding negation-free contexts fixed.

### KI19i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `puppies_slow_toward_vs_fast_same_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`household_yard_everyday` | matched=`KI19e` | parent=`KI19e`)

**Context1:** Both pairs began far apart across grass. White puppies toddled face to face while black puppies sprinted ahead equally.

**Context2:** Both pairs began far apart across grass. Black puppies toddled face to face while white puppies sprinted ahead equally.

**Target1:** The white puppies met along the lawn.

**Target2:** The black puppies met along the lawn.

Review: 19w / 19w; 7w / 7w. Matched past-tense twin of `KI19e`.

### KI19j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_cycling_paths` | supplement=`dissociation` | grid=`KI19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI19a` | parent=`KI19a`)

**Context1:** Starting apart, the pink scooters crawl ahead at one pace while the tan scooters zip toward each other.

**Context2:** Starting apart, the tan scooters crawl ahead at one pace while the pink scooters zip toward each other.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19a` (aligned, approaching scooters second); completes 2×2 grid `KI19`.

### KI19k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`relative_direction_vs_individual_speed` | `scooters_direction_vs_speed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_cycling_paths` | supplement=`dissociation` | grid=`KI19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI19b` | parent=`KI19b`)

**Context1:** Starting apart, the pink scooters zip ahead at one pace while the tan scooters crawl toward each other.

**Context2:** Starting apart, the tan scooters zip ahead at one pace while the pink scooters crawl toward each other.

**Target1:** The tan scooters close the gap between them.

**Target2:** The pink scooters close the gap between them.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `KI19b` (conflicting, approaching scooters second); completes 2×2 grid `KI19`.

### KI20a (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | setting=`warehouse_factory_shipping` | grid=`KI20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KI20b`)

**Context1:** At equal height, fast carts drop heavy maroon bolts while slow carts drop light navy bolts.

**Context2:** At equal height, fast carts drop heavy navy bolts while slow carts drop light maroon bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Aligned-cue core pair (`maroon` ↔ `navy`) pairing fast cart + heavy bolts against slow cart + light bolts.

### KI20b (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | grid=`KI20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KI20a`)

**Context1:** At equal height, fast carts drop light maroon bolts while slow carts drop heavy navy bolts.

**Context2:** At equal height, fast carts drop light navy bolts while slow carts drop heavy maroon bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Conflicting-cue core twin of `KI20a` on identical targets; light bolts from fast carts outdistance heavy bolts from slow carts.

### KI20c (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** A swift track runner drops a tiny brass ring from waist level over chalk.

**Context2:** A slow park walker drops a hefty iron block from waist level over chalk.

**Target1:** The falling metal strikes well past chalk.

**Target2:** The falling metal strikes right near chalk.

Review: 14w / 14w; 7w / 7w. Conflicting recreation baseline holding verb `drops` fixed across swift runner's tiny ring vs. slow walker's hefty block.

### KI20d (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/8 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`street_cycling_paths`)

**Context1:** A brisk cyclist releases a light steel coin from low bar height over a line.

**Context2:** A slow rider releases a heavy lead sinker from low bar height over a line.

**Target1:** Forward carry takes the metal far beyond.

**Target2:** A brief fall leaves the metal close by.

Review: 15w / 15w; 7w / 8w. Conflicting street baseline holding verb `releases` fixed across brisk cyclist's light coin vs. slow rider's heavy sinker.

### KI20e (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_track_recreation`)

**Context1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.

**Context2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.

**Target1:** The brown stones fly farther past their drop.

**Target2:** The gray stones fly farther past their drop.

Review: 18w / 18w; 8w / 8w. Conflicting exact word-bag swap (`brown` ↔ `gray`) on ridden ponies dissociating inherited speed from stone weight.

### KI20f (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cable_cars_brisk_light_vs_slow_heavy_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`transit_commute`)

**Context1:** At equal low clearance, brisk lifts drop light crimson washers while slow lifts drop heavy violet washers.

**Context2:** At equal low clearance, brisk lifts drop light violet washers while slow lifts drop heavy crimson washers.

**Target1:** The violet washers settle closer beneath release.

**Target2:** The crimson washers settle closer beneath release.

Review: 17w / 17w; 7w / 7w. Conflicting exact word-bag swap (`crimson` ↔ `violet`) querying heavy washers from slow lifts landing closer.

### KI20g (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `runner_light_ring_vs_walker_heavy_block` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI20c` | parent=`KI20c`)

**Context1:** A swift track runner drops a tiny brass ring from waist level over chalk.

**Context2:** A slow park walker drops a hefty iron block from waist level over chalk.

**Target1:** The released piece hits far beyond chalk.

**Target2:** The released piece hits close beside chalk.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `KI20c`, holding contexts fixed.

### KI20h (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `ponies_trot_light_vs_walk_heavy_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_track_recreation` | matched=`KI20e` | parent=`KI20e`)

**Context1:** Trotting ponies drop light brown stones while walking ponies drop heavy gray stones from equal low saddle height.

**Context2:** Trotting ponies drop light gray stones while walking ponies drop heavy brown stones from equal low saddle height.

**Target1:** The gray stones land closer to their drop.

**Target2:** The brown stones land closer to their drop.

Review: 18w / 18w; 8w / 8w. Matched converse-polarity twin of `KI20e`, holding contexts fixed and querying shorter carry.

### KI20i (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `cyclist_light_key_vs_slow_heavy_sinker` | design=`speed_weight_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/8 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_cycling_paths` | matched=`KI20d` | parent=`KI20d`)

**Context1:** A brisk cyclist released a light steel coin from low bar height over a line.

**Context2:** A slow rider released a heavy lead sinker from low bar height over a line.

**Target1:** Forward carry took the metal far beyond.

**Target2:** A brief fall left the metal close by.

Review: 15w / 15w; 7w / 8w. Matched past-tense twin of `KI20d`.

### KI20j (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`warehouse_factory_shipping` | supplement=`dissociation` | grid=`KI20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KI20a` | parent=`KI20a`)

**Context1:** At equal height, slow carts drop light navy bolts while fast carts drop heavy maroon bolts.

**Context2:** At equal height, slow carts drop light maroon bolts while fast carts drop heavy navy bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20a` (aligned, fast-cart bolts second); completes 2×2 grid `KI20`.

### KI20k (skill=`kinematics_and_inertial_frames_dissociation` | sub=`inherited_carrier_speed_vs_object_weight` | `carts_speed_vs_weight_drop_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`warehouse_factory_shipping` | supplement=`dissociation` | grid=`KI20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KI20b` | parent=`KI20b`)

**Context1:** At equal height, slow carts drop heavy navy bolts while fast carts drop light maroon bolts.

**Context2:** At equal height, slow carts drop heavy maroon bolts while fast carts drop light navy bolts.

**Target1:** The maroon bolts land farther ahead.

**Target2:** The navy bolts land farther ahead.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `KI20b` (conflicting, fast-cart bolts second); completes 2×2 grid `KI20`.
