# Agent properties: goal_directed_action

Compiled release `agent_properties_v0_1` containing **180 pairs** across **1 family**, **5 skills**, **18 sub-scenarios**, and **120 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `goal_directed_action` | `belief_guided_search` | 4 | 24 | 36 (24 + 12) | 20.00% |
| `goal_directed_action` | `choice_approach_and_avoidance` | 4 | 24 | 36 (24 + 12) | 20.00% |
| `goal_directed_action` | `effort_efficiency_and_cost_minimization` | 4 | 24 | 36 (24 + 12) | 20.00% |
| `goal_directed_action` | `enabling_actions_and_info_seeking` | 3 | 24 | 36 (24 + 12) | 20.00% |
| `goal_directed_action` | `action_cue_dissociation` | 3 | 24 | 36 (24 + 12) | 20.00% |

## Family: `goal_directed_action` (120 scenes, 180 pairs)

### GA01a (skill=`belief_guided_search` | sub=`believed_object_location_search` | `ali_key_drawer_cupboard` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`ga_search_obj_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA04a`)

**Context1:** Ali wants his key; he thinks the drawer holds it and the cupboard is empty.

**Context2:** Ali wants his key; he thinks the cupboard holds it and the drawer is empty.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap for key search; forward match for GA04a and parent for GA01g.

### GA01b (skill=`belief_guided_search` | sub=`believed_object_location_search` | `maya_locker_notebook` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_search_single_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya needs her notebook and thinks it sits inside her locker.

**Context2:** Maya needs her notebook and thinks her locker is completely empty.

**Target1:** Maya opens her locker first.

**Target2:** Maya leaves her locker closed.

Review: 11w / 11w; 5w / 5w. Single-location presence vs empty belief for locker; parent for GA01h.

### GA01c (skill=`belief_guided_search` | sub=`believed_object_location_search` | `rosa_coat_pocket_badge` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_search_pocket` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa needs her ID badge and believes it rests inside her coat pocket.

**Context2:** Rosa needs her ID badge and believes her coat pocket holds only lint.

**Target1:** Rosa checks her coat pocket first.

**Target2:** Rosa ignores her coat pocket first.

Review: 13w / 13w; 6w / 6w. Single-location belief for coat pocket; parent for GA01i.

### GA01d (skill=`belief_guided_search` | sub=`believed_object_location_search` | `kenji_jar_pantry_fridge` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ga_search_food_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because Kenji needs jam, he expects the pantry holds the jar and the fridge is bare.

**Context2:** Because Kenji needs jam, he expects the fridge holds the jar and the pantry is bare.

**Target1:** Kenji checks the pantry first.

**Target2:** Kenji checks the fridge first.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap for jam search in cafe.

### GA01e (skill=`belief_guided_search` | sub=`believed_object_location_search` | `priya_desk_gloves` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ga_search_desk` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because Priya needs her swim goggles, she assumes they lie inside her gym bag.

**Context2:** Because Priya needs her swim goggles, she assumes her gym bag holds only towels.

**Target1:** Priya unzips her gym bag first.

**Target2:** Priya leaves her gym bag zipped.

Review: 14w / 14w; 6w / 6w. Single-location belief for gym bag goggles.

### GA01f (skill=`belief_guided_search` | sub=`believed_object_location_search` | `sam_tent_pack_lantern` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_search_camp_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because Sam wants the lantern, he believes the tent holds it and the pack is empty.

**Context2:** Because Sam wants the lantern, he believes the pack holds it and the tent is empty.

**Target1:** Sam searches the tent first.

**Target2:** Sam searches the pack first.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap for lantern search at camp.

### GA01g (skill=`belief_guided_search` | sub=`believed_object_location_search` | `ali_key_drawer_cupboard` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ga_search_obj_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA01a` | parent=`GA01a`)

**Context1:** Ali wants his key; the cupboard is empty and he thinks the drawer holds it.

**Context2:** Ali wants his key; the drawer is empty and he thinks the cupboard holds it.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 15w / 15w; 5w / 5w. Matched mention-order control of GA01a preserving exact word bags.

### GA01h (skill=`belief_guided_search` | sub=`believed_object_location_search` | `maya_locker_notebook` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ga_search_single_loc` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA01b` | parent=`GA01b`)

**Context1:** Maya needed her notebook and thought it sat inside her locker.

**Context2:** Maya needed her notebook and thought her locker was completely empty.

**Target1:** Maya opened her locker first.

**Target2:** Maya left her locker closed.

Review: 11w / 11w; 5w / 5w. Matched past-tense control of GA01b updating both contexts and targets.

### GA01i (skill=`belief_guided_search` | sub=`believed_object_location_search` | `rosa_coat_pocket_badge` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ga_search_pocket` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA01c` | parent=`GA01c`)

**Context1:** Rosa needs her blue ID badge and believes it rests inside her coat pocket.

**Context2:** Rosa needs her blue ID badge and believes her coat pocket holds only lint.

**Target1:** Rosa checks her coat pocket first.

**Target2:** Rosa ignores her coat pocket first.

Review: 14w / 14w; 6w / 6w. Matched irrelevant-change control adding blue badge detail.

### GA02a (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `nora_friend_cafe` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_person_venue` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA04b`)

**Context1:** Nora plans to meet her friend and believes he is waiting at the cafe.

**Context2:** Nora plans to meet her friend and believes he already left the cafe.

**Target1:** Nora heads inside the cafe.

**Target2:** Nora walks past the cafe.

Review: 14w / 13w; 5w / 5w. Waiting vs already left cafe; forward match for GA04b and parent for GA02g.

### GA02b (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `owen_bus_timing` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ga_transit_timing` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen needs the express bus and assumes it arrives at the stop soon.

**Context2:** Owen needs the express bus and assumes it departed from the stop earlier.

**Target1:** Owen waits at the stop.

**Target2:** Owen leaves the stop quickly.

Review: 13w / 13w; 5w / 5w. Bus arriving soon vs departed earlier at stop; parent for GA02h.

### GA02c (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `hana_coach_court_pool` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_coach_venue` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While seeking her coach, Hana expects the court is busy and the pool is empty.

**Context2:** While seeking her coach, Hana expects the pool is busy and the court is empty.

**Target1:** Hana walks to the court.

**Target2:** Hana walks to the pool.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap for coach location between court and pool.

### GA02d (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `ben_lecture_hall` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_event_room` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben wants the history talk and believes it is starting in the hall.

**Context2:** Ben wants the history talk and believes it was canceled in the hall.

**Target1:** Ben steps into the hall.

**Target2:** Ben walks past the hall.

Review: 13w / 13w; 5w / 5w. Talk starting vs canceled in hall; parent for GA02i.

### GA02e (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `clara_manager_office` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_person_office` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because Clara needs a signature, she thinks her manager is working in her office.

**Context2:** Because Clara needs a signature, she thinks her manager traveled out of the office.

**Target1:** Clara knocks on her office.

**Target2:** Clara walks past her office.

Review: 14w / 14w; 5w / 5w. Manager in office vs traveled out.

### GA02f (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `jude_picnic_meadow_grove` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_event_spot` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude seeks the picnic; he believes the meadow hosts it and the grove is quiet.

**Context2:** Jude seeks the picnic; he believes the grove hosts it and the meadow is quiet.

**Target1:** Jude hikes toward the meadow.

**Target2:** Jude hikes toward the grove.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap for picnic venue between meadow and grove.

### GA02g (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `nora_friend_cafe` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`ga_person_venue` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA02a` | parent=`GA02a`)

**Context1:** Nora plans to meet her friend and thinks he is waiting at the cafe.

**Context2:** Nora plans to meet her friend and thinks he already left the cafe.

**Target1:** Nora heads inside the cafe.

**Target2:** Nora walks past the cafe.

Review: 14w / 13w; 5w / 5w. Matched synonym-predicate control replacing believes with thinks.

### GA02h (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `owen_bus_timing` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ga_transit_timing` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA02b` | parent=`GA02b`)

**Context1:** Owen needed the express bus and assumed it arrived at the stop soon.

**Context2:** Owen needed the express bus and assumed it departed from the stop earlier.

**Target1:** Owen waited at the stop.

**Target2:** Owen left the stop quickly.

Review: 13w / 13w; 5w / 5w. Matched past-tense control of GA02b updating both contexts and targets.

### GA02i (skill=`belief_guided_search` | sub=`believed_person_or_event_location` | `ben_lecture_hall` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`irrelevant_change` | irrelevant_change=`carried_item` | setting=`school_study` | regularity_id=`ga_event_room` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA02d` | parent=`GA02d`)

**Context1:** Holding a green pen, Ben wants the history talk and believes it is starting in the hall.

**Context2:** Holding a green pen, Ben wants the history talk and believes it was canceled in the hall.

**Target1:** Ben steps into the hall.

**Target2:** Ben walks past the hall.

Review: 17w / 17w; 5w / 5w. Matched irrelevant-change control adding a green pen.

### GA03a (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `leo_brass_switch_light` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_switch_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA04c`)

**Context1:** Leo wants the hall light on and thinks the brass switch controls it.

**Context2:** Leo wants the hall light on and thinks the brass switch is disconnected.

**Target1:** Leo flips the brass switch.

**Target2:** Leo ignores the brass switch.

Review: 13w / 13w; 5w / 5w. Brass switch working vs disconnected belief; forward match for GA04c and parent for GA03g.

### GA03b (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `priya_shed_keys_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_key_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA04d`)

**Context1:** Priya needs the shed open; she thinks the silver key fits it and the copper key jams.

**Context2:** Priya needs the shed open; she thinks the copper key fits it and the silver key jams.

**Target1:** Priya tries the silver key first.

**Target2:** Priya tries the copper key first.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap for shed keys; forward match for GA04d and parent for GA03h.

### GA03c (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `kate_hot_faucet_valve` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_valve_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate wants hot sink water and believes the brass valve supplies warm water.

**Context2:** Kate wants hot sink water and believes the brass valve stays shut off.

**Target1:** Kate turns the brass valve.

**Target2:** Kate leaves the brass valve alone.

Review: 13w / 13w; 5w / 6w. Brass valve supplying hot water vs shut off; parent for GA03i.

### GA03d (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `omar_bell_button_cafe` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_button_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** When Omar wants cafe service, he assumes the red button rings a bell.

**Context2:** When Omar wants cafe service, he assumes the red button is purely broken.

**Target1:** Omar presses the red button.

**Target2:** Omar leaves the red button.

Review: 13w / 13w; 5w / 5w. Working vs broken red service button at cafe.

### GA03e (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `ravi_crosswalk_signal` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ga_signal_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before crossing the street, Ravi thinks the crosswalk button triggers the signal.

**Context2:** Before crossing the street, Ravi thinks the crosswalk button is purely fake.

**Target1:** Ravi taps the crosswalk button.

**Target2:** Ravi ignores the crosswalk button.

Review: 12w / 12w; 5w / 5w. Triggering vs fake crosswalk button belief.

### GA03f (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `mia_court_dials_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_dial_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia wants court heat; she thinks the green dial works and the white dial fails.

**Context2:** Mia wants court heat; she thinks the white dial works and the green dial fails.

**Target1:** Mia turns the green dial first.

**Target2:** Mia turns the white dial first.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap for heater dials.

### GA03g (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `leo_brass_switch_light` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ga_switch_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA03a` | parent=`GA03a`)

**Context1:** Leo wants the hall light on and thinks the brass switch controls it.

**Context2:** Leo wants the hall light on and thinks the brass switch is disconnected.

**Target1:** Leo toggles the brass switch.

**Target2:** Leo avoids the brass switch.

Review: 13w / 13w; 5w / 5w. Matched target-synonym control replacing flips/ignores with toggles/avoids.

### GA03h (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `priya_shed_keys_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`outdoor_nature` | regularity_id=`ga_key_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA03b` | parent=`GA03b`)

**Context1:** Priya needs the shed open; the copper key jams and she thinks the silver key fits it.

**Context2:** Priya needs the shed open; the silver key jams and she thinks the copper key fits it.

**Target1:** Priya tries the silver key first.

**Target2:** Priya tries the copper key first.

Review: 17w / 17w; 6w / 6w. Matched mention-order control of GA03b preserving exact word bags.

### GA03i (skill=`belief_guided_search` | sub=`believed_action_effect_selection` | `kate_hot_faucet_valve` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ga_valve_effect` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA03c` | parent=`GA03c`)

**Context1:** Kate wanted hot sink water and believed the brass valve supplied warm water.

**Context2:** Kate wanted hot sink water and believed the brass valve stayed shut off.

**Target1:** Kate turned the brass valve.

**Target2:** Kate left the brass valve alone.

Review: 13w / 13w; 5w / 6w. Matched past-tense control of GA03c updating both contexts and targets.

### GA04a (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `ali_key_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`binding_control` | setting=`household` | regularity_id=`ga_search_obj_loc` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA01a`)

**Context1:** Looking for his key, Ali searches the drawer first and skips the cupboard.

**Context2:** Looking for his key, Ali searches the cupboard first and skips the drawer.

**Target1:** Ali believes his key sits in the drawer.

**Target2:** Ali believes his key sits in the cupboard.

Review: 13w / 13w; 8w / 8w. Exact word-bag reverse key search; matches GA01a and parent for GA04g.

### GA04b (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `nora_cafe_reverse` | design=`action_swap__belief_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ga_person_venue` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA02a`)

**Context1:** Planning to meet her friend, Nora walks straight inside the cafe.

**Context2:** Planning to meet her friend, Nora walks straight past the cafe.

**Target1:** Nora thinks her friend awaits inside.

**Target2:** Nora thinks her friend already left.

Review: 11w / 11w; 6w / 6w. Reverse cafe search diagnosis matching GA02a; parent for GA04h.

### GA04c (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `leo_switch_reverse` | design=`action_swap__belief_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ga_switch_effect` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA03a`)

**Context1:** Wanting the hall light on, Leo reaches straight for the brass switch.

**Context2:** Wanting the hall light on, Leo walks right past the brass switch.

**Target1:** Leo thinks the brass switch works.

**Target2:** Leo thinks the brass switch fails.

Review: 12w / 12w; 6w / 6w. Reverse brass switch diagnosis matching GA03a.

### GA04d (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `priya_keys_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_key_effect` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA03b`)

**Context1:** To open the shed, Priya tries the silver key and sets down the copper key.

**Context2:** To open the shed, Priya tries the copper key and sets down the silver key.

**Target1:** Priya expects the silver key fits.

**Target2:** Priya expects the copper key fits.

Review: 15w / 15w; 6w / 6w. Exact word-bag reverse shed key diagnosis; matches GA03b and parent for GA04i.

### GA04e (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `maya_locker_reverse` | design=`action_swap__belief_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ga_search_single_loc` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Needing her math notebook, Maya walks over and opens her locker immediately.

**Context2:** Needing her math notebook, Maya walks straight past her locker immediately.

**Target1:** Maya believes her notebook sits inside.

**Target2:** Maya believes her locker sits empty.

Review: 12w / 11w; 6w / 6w. Reverse locker search diagnosis.

### GA04f (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `owen_bus_reverse` | design=`action_swap__belief_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ga_transit_timing` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Needing the express bus, Owen sprints eagerly up to the bus stop.

**Context2:** Needing the express bus, Owen turns swiftly away from the bus stop.

**Target1:** Owen assumes the bus arrives soon.

**Target2:** Owen assumes the bus already left.

Review: 12w / 12w; 6w / 6w. Reverse bus stop timing diagnosis.

### GA04g (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `ali_key_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ga_search_obj_loc` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA04a` | parent=`GA04a`)

**Context1:** Looking for his key, Ali skips the cupboard and searches the drawer first.

**Context2:** Looking for his key, Ali skips the drawer and searches the cupboard first.

**Target1:** Ali believes his key sits in the drawer.

**Target2:** Ali believes his key sits in the cupboard.

Review: 13w / 13w; 8w / 8w. Matched mention-order control of GA04a preserving exact word bags.

### GA04h (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `nora_cafe_reverse` | design=`action_swap__belief_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ga_person_venue` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA04b` | parent=`GA04b`)

**Context1:** Planning to meet her friend, Nora walked straight inside the cafe.

**Context2:** Planning to meet her friend, Nora walked straight past the cafe.

**Target1:** Nora thought her friend awaited inside.

**Target2:** Nora thought her friend already left.

Review: 11w / 11w; 6w / 6w. Matched past-tense control of GA04b updating both contexts and targets.

### GA04i (skill=`belief_guided_search` | sub=`reverse_belief_from_search_diagnosis` | `priya_keys_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`outdoor_nature` | regularity_id=`ga_key_effect` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA04d` | parent=`GA04d`)

**Context1:** To open the shed, Priya tests the silver key and sets down the copper key.

**Context2:** To open the shed, Priya tests the copper key and sets down the silver key.

**Target1:** Priya expects the silver key fits.

**Target2:** Priya expects the copper key fits.

Review: 15w / 15w; 6w / 6w. Matched synonym-predicate control replacing tries with tests.

### GA05a (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `rosa_tea_coffee` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ga_pref_drink` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA07a`)

**Context1:** Both drinks cost the same at the cafe; Rosa prefers tea over coffee.

**Context2:** Both drinks cost the same at the cafe; Rosa prefers coffee over tea.

**Target1:** Rosa orders the tea.

**Target2:** Rosa orders the coffee.

Review: 13w / 13w; 4w / 4w. Equal-price drink choice; forward match for GA07a and parent for GA05g.

### GA05b (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `ben_window_aisle_less` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ga_pref_seat` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA07b`)

**Context1:** Both seats sit open on the bus; Ben enjoys the aisle less than the window.

**Context2:** Both seats sit open on the bus; Ben enjoys the window less than the aisle.

**Target1:** Ben takes the window seat.

**Target2:** Ben takes the aisle seat.

Review: 15w / 15w; 5w / 5w. Equal-availability bus seat using less than; forward match for GA07b and parent for GA05h.

### GA05c (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `eli_soup_salad` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`ga_pref_meal` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Soup and salad wait ready for dinner; Eli likes soup more than salad.

**Context2:** Soup and salad wait ready for dinner; Eli likes salad more than soup.

**Target1:** Eli serves the soup.

**Target2:** Eli serves the salad.

Review: 13w / 13w; 4w / 4w. Dinner choice using more than; exact word-bag swap.

### GA05d (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `zara_novel_journal` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`ga_pref_book` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both items lie free on the desk; Zara enjoys the novel more than the journal.

**Context2:** Both items lie free on the desk; Zara enjoys the journal more than the novel.

**Target1:** Zara reads the novel.

**Target2:** Zara reads the journal.

Review: 15w / 15w; 4w / 4w. Free reading choice using more than; parent for GA05i.

### GA05e (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `amina_tennis_chess` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_pref_game` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both games are open tonight; Amina enjoys tennis more than chess.

**Context2:** Both games are open tonight; Amina enjoys chess more than tennis.

**Target1:** Amina picks the tennis match.

**Target2:** Amina picks the chess match.

Review: 11w / 11w; 5w / 5w. Equal-access evening game choice using more than.

### GA05f (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `jude_bench_lawn` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_pref_spot` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both spots stay dry in the park; Jude likes the bench more than the lawn.

**Context2:** Both spots stay dry in the park; Jude likes the lawn more than the bench.

**Target1:** Jude rests on the bench.

**Target2:** Jude rests on the lawn.

Review: 15w / 15w; 5w / 5w. Equal park spot choice using more than.

### GA05g (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `rosa_tea_coffee` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ga_pref_drink` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA05a` | parent=`GA05a`)

**Context1:** Both drinks cost the same at the cafe; Rosa preferred tea over coffee.

**Context2:** Both drinks cost the same at the cafe; Rosa preferred coffee over tea.

**Target1:** Rosa ordered the tea.

**Target2:** Rosa ordered the coffee.

Review: 13w / 13w; 4w / 4w. Matched past-tense control of GA05a updating both contexts and targets.

### GA05h (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `ben_window_aisle_less` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ga_pref_seat` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA05b` | parent=`GA05b`)

**Context1:** Both seats sit open on the bus; Ben enjoys the aisle less than the window.

**Context2:** Both seats sit open on the bus; Ben enjoys the window less than the aisle.

**Target1:** Ben picks the window seat.

**Target2:** Ben picks the aisle seat.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control replacing takes with picks.

### GA05i (skill=`choice_approach_and_avoidance` | sub=`preference_to_free_choice` | `zara_novel_journal` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`ga_pref_book` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA05d` | parent=`GA05d`)

**Context1:** Both items lie free on the brown desk; Zara enjoys the novel more than the journal.

**Context2:** Both items lie free on the brown desk; Zara enjoys the journal more than the novel.

**Target1:** Zara reads the novel.

**Target2:** Zara reads the journal.

Review: 16w / 16w; 4w / 4w. Matched irrelevant-change control adding brown desk detail.

### GA06a (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `mia_park_dog` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ga_approach_dog` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A loose dog trots down the park path, and Mia loves dogs.

**Context2:** A loose dog trots down the park path, and Mia fears dogs.

**Target1:** Mia steps closer to the dog.

**Target2:** Mia steps away from the dog.

Review: 12w / 12w; 6w / 6w. Approach vs avoid loose dog; parent for GA06g.

### GA06b (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `sam_porch_crowd` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_approach_crowd` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Neighbors fill the porch with music, and Sam loves big crowds.

**Context2:** Neighbors fill the porch with music, and Sam dreads big crowds.

**Target1:** Sam walks out onto the porch.

**Target2:** Sam stays back from the porch.

Review: 11w / 11w; 6w / 6w. Approach vs avoid crowded porch; parent for GA06h.

### GA06c (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `nora_stage_spotlight` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_approach_stage` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An open mic runs on stage, and Nora loves public speaking.

**Context2:** An open mic runs on stage, and Nora dreads public speaking.

**Target1:** Nora walks toward the stage.

**Target2:** Nora walks past the stage.

Review: 11w / 11w; 5w / 5w. Approach vs avoid open mic stage.

### GA06d (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `kate_deep_pool` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ga_approach_water` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A clear diving pool awaits below, and Kate enjoys deep water.

**Context2:** A clear diving pool awaits below, and Kate fears deep water.

**Target1:** Kate steps toward the pool.

**Target2:** Kate steps back from the pool.

Review: 11w / 11w; 5w / 6w. Approach vs avoid deep diving pool; parent for GA06i.

### GA06e (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `omar_bakery_scent` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_approach_scent` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Fresh garlic bread cools on the counter, and Omar adores garlic.

**Context2:** Fresh garlic bread cools on the counter, and Omar hates garlic.

**Target1:** Omar moves closer to the counter.

**Target2:** Omar moves farther from the counter.

Review: 11w / 11w; 6w / 6w. Approach vs avoid garlic bread counter.

### GA06f (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `ravi_elevator_box` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_approach_space` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A tiny glass elevator opens nearby, and Ravi likes high views.

**Context2:** A tiny glass elevator opens nearby, and Ravi fears high views.

**Target1:** Ravi steps inside the elevator.

**Target2:** Ravi stays outside the elevator.

Review: 11w / 11w; 5w / 5w. Approach vs avoid glass elevator.

### GA06g (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `mia_park_dog` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`ga_approach_dog` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA06a` | parent=`GA06a`)

**Context1:** Mia loves dogs, and a loose dog trots down the park path.

**Context2:** Mia fears dogs, and a loose dog trots down the park path.

**Target1:** Mia steps closer to the dog.

**Target2:** Mia steps away from the dog.

Review: 12w / 12w; 6w / 6w. Matched clause-order control of GA06a preserving exact word bags.

### GA06h (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `sam_porch_crowd` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ga_approach_crowd` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA06b` | parent=`GA06b`)

**Context1:** Neighbors filled the porch with music, and Sam loved big crowds.

**Context2:** Neighbors filled the porch with music, and Sam dreaded big crowds.

**Target1:** Sam walked out onto the porch.

**Target2:** Sam stayed back from the porch.

Review: 11w / 11w; 6w / 6w. Matched past-tense control of GA06b updating both contexts and targets.

### GA06i (skill=`choice_approach_and_avoidance` | sub=`approach_and_avoidance_behavior` | `kate_deep_pool` | design=`attitude_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sport_recreation` | regularity_id=`ga_approach_water` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA06d` | parent=`GA06d`)

**Context1:** A clear diving pool waits below, and Kate enjoys deep water.

**Context2:** A clear diving pool waits below, and Kate fears deep water.

**Target1:** Kate steps toward the pool.

**Target2:** Kate steps back from the pool.

Review: 11w / 11w; 5w / 6w. Matched synonym-predicate control replacing awaits with waits.

### GA07a (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `rosa_tea_coffee_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ga_pref_drink` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA05a`)

**Context1:** Both drinks cost the same at the cafe; Rosa picks tea and skips coffee.

**Context2:** Both drinks cost the same at the cafe; Rosa picks coffee and skips tea.

**Target1:** Rosa prefers tea over coffee.

**Target2:** Rosa prefers coffee over tea.

Review: 14w / 14w; 5w / 5w. Exact word-bag reverse drink preference; matches GA05a and parent for GA07g.

### GA07b (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `ben_window_aisle_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ga_pref_seat` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA05b`)

**Context1:** Both seats sit open on the bus; Ben takes the window and skips the aisle.

**Context2:** Both seats sit open on the bus; Ben takes the aisle and skips the window.

**Target1:** Ben enjoys the aisle less than the window.

**Target2:** Ben enjoys the window less than the aisle.

Review: 15w / 15w; 8w / 8w. Reverse bus seat preference using less than; matches GA05b and parent for GA07h.

### GA07c (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `eli_soup_salad_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`ga_pref_meal` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Soup and salad wait ready at dinner; Eli takes soup and leaves salad.

**Context2:** Soup and salad wait ready at dinner; Eli takes salad and leaves soup.

**Target1:** Eli likes soup more than salad.

**Target2:** Eli likes salad more than soup.

Review: 13w / 13w; 6w / 6w. Exact word-bag reverse dinner preference using more than.

### GA07d (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `zara_novel_journal_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`binding_control` | setting=`school_study` | regularity_id=`ga_pref_book` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both items lie free on the desk; Zara picks the novel and skips the journal.

**Context2:** Both items lie free on the desk; Zara picks the journal and skips the novel.

**Target1:** Zara likes the novel more than the journal.

**Target2:** Zara likes the journal more than the novel.

Review: 15w / 15w; 8w / 8w. Exact word-bag reverse reading preference; parent for GA07i.

### GA07e (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `amina_tennis_chess_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_pref_game` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both games are open tonight; Amina chooses tennis and skips chess.

**Context2:** Both games are open tonight; Amina chooses chess and skips tennis.

**Target1:** Amina likes chess less than tennis.

**Target2:** Amina likes tennis less than chess.

Review: 11w / 11w; 6w / 6w. Reverse game preference using less than.

### GA07f (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `jude_bench_lawn_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_pref_spot` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Both spots stay dry in the park; Jude picks the bench and skips the lawn.

**Context2:** Both spots stay dry in the park; Jude picks the lawn and skips the bench.

**Target1:** Jude likes the bench more than the lawn.

**Target2:** Jude likes the lawn more than the bench.

Review: 15w / 15w; 8w / 8w. Exact word-bag reverse park spot preference using more than.

### GA07g (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `rosa_tea_coffee_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`shop_cafe` | regularity_id=`ga_pref_drink` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA07a` | parent=`GA07a`)

**Context1:** Both drinks cost the same at the cafe; Rosa skips coffee and picks tea.

**Context2:** Both drinks cost the same at the cafe; Rosa skips tea and picks coffee.

**Target1:** Rosa prefers tea over coffee.

**Target2:** Rosa prefers coffee over tea.

Review: 14w / 14w; 5w / 5w. Matched mention-order control of GA07a preserving exact word bags.

### GA07h (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `ben_window_aisle_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/8 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ga_pref_seat` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA07b` | parent=`GA07b`)

**Context1:** Both seats sat open on the bus; Ben took the window and skipped the aisle.

**Context2:** Both seats sat open on the bus; Ben took the aisle and skipped the window.

**Target1:** Ben enjoyed the aisle less than the window.

**Target2:** Ben enjoyed the window less than the aisle.

Review: 15w / 15w; 8w / 8w. Matched past-tense control of GA07b updating both contexts and targets.

### GA07i (skill=`choice_approach_and_avoidance` | sub=`reverse_preference_from_choice` | `zara_novel_journal_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`ga_pref_book` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA07d` | parent=`GA07d`)

**Context1:** Both items lie free on the tan desk; Zara picks the novel and skips the journal.

**Context2:** Both items lie free on the tan desk; Zara picks the journal and skips the novel.

**Target1:** Zara likes the novel more than the journal.

**Target2:** Zara likes the journal more than the novel.

Review: 16w / 16w; 8w / 8w. Matched irrelevant-change control adding tan desk detail.

### GA08a (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `ali_kick_ball_net` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/8 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ga_intent_kick` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali lines up his foot carefully and kicks the soccer ball into the net.

**Context2:** Ali trips over a loose shoelace and kicks the soccer ball into the net.

**Target1:** Ali intended to kick the ball.

**Target2:** Ali did not intend to kick the ball.

Review: 14w / 14w; 6w / 8w. Aiming vs tripping with identical ball outcome; parent for GA08g.

### GA08b (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `clara_drop_note_bin` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/11, T:6/8 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ga_intent_drop` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara aims a steady hand and drops the folded note into the bin.

**Context2:** Clara sneezes mid-stride and drops the folded note into the bin.

**Target1:** Clara meant to drop the note.

**Target2:** Clara did not mean to drop the note.

Review: 13w / 11w; 6w / 8w. Steady aiming vs sneezing with identical note drop; parent for GA08h.

### GA08c (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `leo_mug_table_floor` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ga_intent_knock` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo glares at the chipped mug and sweeps it off the kitchen table.

**Context2:** Leo turns around too fast and sweeps the chipped mug off the kitchen table.

**Target1:** Leo swept the mug on purpose.

**Target2:** Leo swept the mug by accident.

Review: 13w / 14w; 6w / 6w. Deliberate sweep vs turning too fast; parent for GA08i.

### GA08d (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `maya_door_slam_shut` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ga_intent_slam` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya pulls the heavy door hard to slam it shut during class.

**Context2:** Maya loses her grip and lets the heavy door slam shut during class.

**Target1:** Maya slammed the door deliberately.

**Target2:** Maya slammed the door by mistake.

Review: 12w / 13w; 5w / 6w. Hard pull vs lost grip with identical slammed door.

### GA08e (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `hana_coffee_button_press` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ga_intent_press` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana aims her index finger and presses the glowing cancel button at checkout.

**Context2:** Hana bumps her elbow while reaching and presses the glowing cancel button at checkout.

**Target1:** Hana pressed the button knowingly.

**Target2:** Hana pressed the button blindly.

Review: 13w / 14w; 5w / 5w. Aimed press vs elbow bump with identical cancel button press.

### GA08f (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `owen_splash_puddle_walk` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ga_intent_splash` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen grins at the puddle and stamps both boots flat in the muddy water.

**Context2:** Owen slips off the curb and stamps both boots flat in the muddy water.

**Target1:** Owen splashed the water on purpose.

**Target2:** Owen splashed the water by accident.

Review: 14w / 14w; 6w / 6w. Grinning stamp vs curb slip with identical puddle splash.

### GA08g (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `ali_kick_ball_net` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/8 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`ga_intent_kick` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA08a` | parent=`GA08a`)

**Context1:** Ali lined up his foot carefully and kicked the soccer ball into the net.

**Context2:** Ali tripped over a loose shoelace and kicked the soccer ball into the net.

**Target1:** Ali had intended to kick the ball.

**Target2:** Ali had not intended to kick the ball.

Review: 14w / 14w; 7w / 8w. Matched past-tense control of GA08a updating both contexts and targets.

### GA08h (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `clara_drop_note_bin` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ga_intent_drop` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA08b` | parent=`GA08b`)

**Context1:** Clara aims a steady hand and drops the folded note into the bin.

**Context2:** Clara sneezes mid-stride and drops the folded note into the bin.

**Target1:** Clara dropped the note purposefully.

**Target2:** Clara dropped the note accidentally.

Review: 13w / 11w; 5w / 5w. Matched target-synonym control replacing meant to with purposefully/accidentally.

### GA08i (skill=`choice_approach_and_avoidance` | sub=`reverse_deliberate_vs_accidental_intent` | `leo_mug_table_floor` | design=`manner_swap__intent_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`household` | regularity_id=`ga_intent_knock` | queried_property=`intention` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA08c` | parent=`GA08c`)

**Context1:** Leo glares at the blue chipped mug and sweeps it off the kitchen table.

**Context2:** Leo turns around too fast and sweeps the blue chipped mug off the kitchen table.

**Target1:** Leo swept the mug on purpose.

**Target2:** Leo swept the mug by accident.

Review: 14w / 15w; 6w / 6w. Matched irrelevant-change control adding blue mug detail.

### GA09a (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `kate_pine_ridge_trail` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_cost_distance` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA12a`)

**Context1:** Kate wants the lake quickly; the pine trail takes less walking than the ridge trail.

**Context2:** Kate wants the lake quickly; the ridge trail takes less walking than the pine trail.

**Target1:** Kate takes the pine trail.

**Target2:** Kate takes the ridge trail.

Review: 15w / 15w; 5w / 5w. Shorter pine vs ridge trail; forward match for GA12a and parent for GA09g.

### GA09b (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `jude_cedar_maple_road` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ga_cost_slope` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude wants an easy bike ride; the cedar road is flat and the maple road climbs steeply.

**Context2:** Jude wants an easy bike ride; the maple road is flat and the cedar road climbs steeply.

**Target1:** Jude bikes down the cedar road.

**Target2:** Jude bikes down the maple road.

Review: 17w / 17w; 6w / 6w. Flat vs steep bike road; parent for GA09h.

### GA09c (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `mia_stairs_ramp_cart` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`workplace` | regularity_id=`ga_cost_effort` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia rolls a loaded cart easily; the side ramp is smooth and the front stairs are bumpy.

**Context2:** Mia rolls a loaded cart easily; the front stairs are smooth and the side ramp is bumpy.

**Target1:** Mia uses the side ramp.

**Target2:** Mia uses the front stairs.

Review: 17w / 17w; 5w / 5w. Smooth ramp vs bumpy stairs with cart; parent for GA09i.

### GA09d (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `leo_bridge_detour_track` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_cost_detour` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before jogging to the gate, Leo sees the inner path is short and the outer loop is long.

**Context2:** Before jogging to the gate, Leo sees the outer loop is short and the inner path is long.

**Target1:** Leo jogs the inner path.

**Target2:** Leo jogs the outer loop.

Review: 18w / 18w; 5w / 5w. Short inner path vs long outer loop.

### GA09e (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `nora_hall_door_library` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`school_study` | regularity_id=`ga_cost_walk` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While carrying heavy books, Nora sees the main hall is nearby and the rear wing is far.

**Context2:** While carrying heavy books, Nora sees the rear wing is nearby and the main hall is far.

**Target1:** Nora enters the main hall.

**Target2:** Nora enters the rear wing.

Review: 17w / 17w; 5w / 5w. Nearby vs far wing for carrying heavy books.

### GA09f (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `sam_laundry_door` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`ga_cost_door` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam carries laundry inside quickly; the back door is closer and the front porch is farther.

**Context2:** Sam carries laundry inside quickly; the front porch is closer and the back door is farther.

**Target1:** Sam uses the back door.

**Target2:** Sam uses the front porch.

Review: 16w / 16w; 5w / 5w. Closer back door vs farther front porch.

### GA09g (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `kate_pine_ridge_trail` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ga_cost_distance` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA09a` | parent=`GA09a`)

**Context1:** Kate wanted the lake quickly; the pine trail took less walking than the ridge trail.

**Context2:** Kate wanted the lake quickly; the ridge trail took less walking than the pine trail.

**Target1:** Kate took the pine trail.

**Target2:** Kate took the ridge trail.

Review: 15w / 15w; 5w / 5w. Matched past-tense control of GA09a updating both contexts and targets.

### GA09h (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `jude_cedar_maple_road` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | regularity_id=`ga_cost_slope` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA09b` | parent=`GA09b`)

**Context1:** Jude wants an easy bike ride; the maple road climbs steeply and the cedar road is flat.

**Context2:** Jude wants an easy bike ride; the cedar road climbs steeply and the maple road is flat.

**Target1:** Jude bikes down the cedar road.

**Target2:** Jude bikes down the maple road.

Review: 17w / 17w; 6w / 6w. Matched mention-order control of GA09b preserving exact word bags.

### GA09i (skill=`effort_efficiency_and_cost_minimization` | sub=`distance_and_physical_effort_minimization` | `mia_stairs_ramp_cart` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ga_cost_effort` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA09c` | parent=`GA09c`)

**Context1:** Mia rolls a red loaded cart easily; the side ramp is smooth and the front stairs are bumpy.

**Context2:** Mia rolls a red loaded cart easily; the front stairs are smooth and the side ramp is bumpy.

**Target1:** Mia uses the side ramp.

**Target2:** Mia uses the front stairs.

Review: 18w / 18w; 5w / 5w. Matched irrelevant-change control adding red cart detail.

### GA10a (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `hana_oak_pine_apples` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ga_cost_price` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA12b`)

**Context1:** Hana wants to save money on apples; the oak stall costs less than the pine stall.

**Context2:** Hana wants to save money on apples; the pine stall costs less than the oak stall.

**Target1:** Hana buys at the oak stall.

**Target2:** Hana buys at the pine stall.

Review: 16w / 16w; 6w / 6w. Cheaper oak vs pine stall; forward match for GA12b and parent for GA10g.

### GA10b (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `omar_ticket_windows` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ga_cost_queue` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA12c`)

**Context1:** Omar rushes for tickets; the corner window is empty and the lobby window is packed.

**Context2:** Omar rushes for tickets; the lobby window is empty and the corner window is packed.

**Target1:** Omar joins the corner window.

**Target2:** Omar joins the lobby window.

Review: 15w / 15w; 5w / 5w. Empty vs packed ticket window; forward match for GA12c and parent for GA10h.

### GA10c (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `ravi_print_queues` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`workplace` | regularity_id=`ga_cost_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi needs copies fast; the front printer is idle and the back printer is busy.

**Context2:** Ravi needs copies fast; the back printer is idle and the front printer is busy.

**Target1:** Ravi uses the front printer.

**Target2:** Ravi uses the back printer.

Review: 15w / 15w; 5w / 5w. Idle vs busy office printer; parent for GA10i.

### GA10d (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `clara_book_stores` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`school_study` | regularity_id=`ga_cost_book_price` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara buys her textbook cheaply; the mall shop charges more than the campus shop.

**Context2:** Clara buys her textbook cheaply; the campus shop charges more than the mall shop.

**Target1:** Clara visits the campus shop.

**Target2:** Clara visits the mall shop.

Review: 14w / 14w; 5w / 5w. Higher-price mall vs campus bookshop using more than.

### GA10e (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `maya_stadium_gates` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ga_cost_entry` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** When entering the park quickly, Maya sees the main gate is clear and the side gate is crowded.

**Context2:** When entering the park quickly, Maya sees the side gate is clear and the main gate is crowded.

**Target1:** Maya walks through the main gate.

**Target2:** Maya walks through the side gate.

Review: 18w / 18w; 6w / 6w. Clear vs crowded entry gate.

### GA10f (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `ali_water_refill_cost` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`ga_cost_time` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali heats tea water quickly; the small kettle boils faster than the big pot.

**Context2:** Ali heats tea water quickly; the big pot boils faster than the small kettle.

**Target1:** Ali fills the small kettle.

**Target2:** Ali fills the big pot.

Review: 14w / 14w; 5w / 5w. Faster kettle vs big pot for tea water.

### GA10g (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `hana_oak_pine_apples` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ga_cost_price` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA10a` | parent=`GA10a`)

**Context1:** Hana wanted to save money on apples; the oak stall cost less than the pine stall.

**Context2:** Hana wanted to save money on apples; the pine stall cost less than the oak stall.

**Target1:** Hana bought at the oak stall.

**Target2:** Hana bought at the pine stall.

Review: 16w / 16w; 6w / 6w. Matched past-tense control of GA10a updating both contexts and targets.

### GA10h (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `omar_ticket_windows` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | regularity_id=`ga_cost_queue` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA10b` | parent=`GA10b`)

**Context1:** Omar rushes for tickets; the lobby window is packed and the corner window is empty.

**Context2:** Omar rushes for tickets; the corner window is packed and the lobby window is empty.

**Target1:** Omar joins the corner window.

**Target2:** Omar joins the lobby window.

Review: 15w / 15w; 5w / 5w. Matched mention-order control of GA10b preserving exact word bags.

### GA10i (skill=`effort_efficiency_and_cost_minimization` | sub=`time_and_monetary_cost_minimization` | `ravi_print_queues` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ga_cost_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA10c` | parent=`GA10c`)

**Context1:** Ravi needs copies fast; the front printer is idle and the back printer is busy.

**Context2:** Ravi needs copies fast; the back printer is idle and the front printer is busy.

**Target1:** Ravi picks the front printer.

**Target2:** Ravi picks the back printer.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control replacing uses with picks.

### GA11a (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `priya_lookout_climb` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ga_value_climb` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA12d`)

**Context1:** Reaching the lookout takes a steep climb, and Priya deeply treasures the rare view.

**Context2:** Reaching the lookout takes a steep climb, and Priya barely cares about the view.

**Target1:** Priya makes the steep climb.

**Target2:** Priya avoids the steep climb.

Review: 14w / 14w; 5w / 5w. Steep climb with high vs low view value; forward match for GA12d and parent for GA11g.

### GA11b (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `zara_bread_baking` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_value_bake` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Baking bread takes three hours of work, and Zara strongly wants fresh bread tonight.

**Context2:** Baking bread takes three hours of work, and Zara barely wants fresh bread tonight.

**Target1:** Zara starts baking the bread.

**Target2:** Zara passes up baking the bread.

Review: 14w / 14w; 5w / 6w. Three-hour bake with high vs low desire; parent for GA11h.

### GA11c (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `owen_cafe_line_pie` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_value_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The cafe tart requires a long wait, and Owen deeply loves that tart.

**Context2:** The cafe tart requires a long wait, and Owen barely likes that tart.

**Target1:** Owen waits in the line.

**Target2:** Owen leaves the line early.

Review: 13w / 13w; 5w / 5w. Long tart wait with high vs low liking; parent for GA11i.

### GA11d (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `rosa_mentor_commute` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_value_commute` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Attending the briefing takes an extra hour of travel, and Rosa values it highly.

**Context2:** Attending the briefing takes an extra hour of travel, and Rosa barely values it.

**Target1:** Rosa travels to the briefing.

**Target2:** Rosa passes on the briefing.

Review: 14w / 14w; 5w / 5w. Extra travel for high-value vs low-value briefing.

### GA11e (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `kenji_late_study_review` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_value_study` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Reviewing the lab notes takes two tired hours, and Kenji badly needs top marks.

**Context2:** Reviewing the lab notes takes two tired hours, and Kenji barely cares about marks.

**Target1:** Kenji reviews the lab notes.

**Target2:** Kenji closes the lab notes.

Review: 14w / 14w; 5w / 5w. Two-hour review with strong vs weak grade goal.

### GA11f (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `eli_cold_run_practice` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ga_value_practice` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Morning track drills require waking before sunrise, and Eli deeply wants a race win.

**Context2:** Morning track drills require waking before sunrise, and Eli barely cares about racing.

**Target1:** Eli joins the morning drills.

**Target2:** Eli sits out the morning drills.

Review: 14w / 13w; 5w / 6w. Early drills with strong vs weak race goal.

### GA11g (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `priya_lookout_climb` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`ga_value_climb` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA11a` | parent=`GA11a`)

**Context1:** Priya deeply treasures the rare view, and reaching the lookout takes a steep climb.

**Context2:** Priya barely cares about the view, and reaching the lookout takes a steep climb.

**Target1:** Priya makes the steep climb.

**Target2:** Priya avoids the steep climb.

Review: 14w / 14w; 5w / 5w. Matched clause-order control of GA11a preserving exact word bags.

### GA11h (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `zara_bread_baking` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ga_value_bake` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA11b` | parent=`GA11b`)

**Context1:** Baking bread took three hours of work, and Zara strongly wanted fresh bread tonight.

**Context2:** Baking bread took three hours of work, and Zara barely wanted fresh bread tonight.

**Target1:** Zara started baking the bread.

**Target2:** Zara passed up baking the bread.

Review: 14w / 14w; 5w / 6w. Matched past-tense control of GA11b updating both contexts and targets.

### GA11i (skill=`effort_efficiency_and_cost_minimization` | sub=`goal_value_and_willingness_to_exert_effort` | `owen_cafe_line_pie` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`ga_value_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA11c` | parent=`GA11c`)

**Context1:** The cafe tart demands a long wait, and Owen deeply loves that tart.

**Context2:** The cafe tart demands a long wait, and Owen barely likes that tart.

**Target1:** Owen waits in the line.

**Target2:** Owen leaves the line early.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate control replacing requires with demands.

### GA12a (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `kate_trail_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ga_cost_distance` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA09a`)

**Context1:** Wanting to save steps, Kate takes the pine trail and skips the ridge trail.

**Context2:** Wanting to save steps, Kate takes the ridge trail and skips the pine trail.

**Target1:** The pine trail is shorter than the ridge trail.

**Target2:** The ridge trail is shorter than the pine trail.

Review: 14w / 14w; 9w / 9w. Reverse trail distance diagnosis; matches GA09a and parent for GA12g.

### GA12b (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `hana_apples_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:9/9 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ga_cost_price` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA10a`)

**Context1:** Shopping for cheap apples, Hana buys at the oak stall and skips the pine stall.

**Context2:** Shopping for cheap apples, Hana buys at the pine stall and skips the oak stall.

**Target1:** The oak stall charges less than the pine stall.

**Target2:** The pine stall charges less than the oak stall.

Review: 15w / 15w; 9w / 9w. Reverse stall price diagnosis using less than; matches GA10a and parent for GA12h.

### GA12c (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `omar_windows_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:9/9 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ga_cost_queue` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA10b`)

**Context1:** Rushing for tickets, Omar joins the corner window and avoids the lobby window.

**Context2:** Rushing for tickets, Omar joins the lobby window and avoids the corner window.

**Target1:** The corner window moves faster than the lobby window.

**Target2:** The lobby window moves faster than the corner window.

Review: 13w / 13w; 9w / 9w. Reverse queue speed diagnosis matching GA10b.

### GA12d (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `priya_climb_reverse` | design=`action_swap__value_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ga_value_climb` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA11a`)

**Context1:** Knowing the lookout requires a steep climb, Priya happily climbs straight up anyway.

**Context2:** Knowing the lookout requires a steep climb, Priya turns back at the base.

**Target1:** Priya deeply values the lookout view.

**Target2:** Priya barely values the lookout view.

Review: 13w / 13w; 6w / 6w. Reverse goal value diagnosis matching GA11a; parent for GA12i.

### GA12e (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `zara_bread_reverse` | design=`action_swap__value_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ga_value_bake` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Knowing baking takes three full hours, Zara eagerly mixes dough for dinner anyway.

**Context2:** Knowing baking takes three full hours, Zara leaves the flour sealed on the shelf.

**Target1:** Zara strongly wants fresh bread tonight.

**Target2:** Zara barely wants fresh bread tonight.

Review: 13w / 14w; 6w / 6w. Reverse baking goal value diagnosis.

### GA12f (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `ravi_printers_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:10/10 | tier=`binding_control` | setting=`workplace` | regularity_id=`ga_cost_wait` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Needing fast copies, Ravi sends jobs to the front printer and skips the back printer.

**Context2:** Needing fast copies, Ravi sends jobs to the back printer and skips the front printer.

**Target1:** The front printer has less wait than the back printer.

**Target2:** The back printer has less wait than the front printer.

Review: 15w / 15w; 10w / 10w. Reverse printer queue diagnosis using less wait.

### GA12g (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `kate_trail_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:9/9 | control=`mention_order` | mention_order=`secondary_first` | setting=`outdoor_nature` | regularity_id=`ga_cost_distance` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA12a` | parent=`GA12a`)

**Context1:** Wanting to save steps, Kate skips the ridge trail and takes the pine trail.

**Context2:** Wanting to save steps, Kate skips the pine trail and takes the ridge trail.

**Target1:** The pine trail is shorter than the ridge trail.

**Target2:** The ridge trail is shorter than the pine trail.

Review: 14w / 14w; 9w / 9w. Matched mention-order control of GA12a preserving exact word bags.

### GA12h (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `hana_apples_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ga_cost_price` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA12b` | parent=`GA12b`)

**Context1:** Shopping for cheap apples, Hana bought at the oak stall and skipped the pine stall.

**Context2:** Shopping for cheap apples, Hana bought at the pine stall and skipped the oak stall.

**Target1:** The oak stall charged less than the pine stall.

**Target2:** The pine stall charged less than the oak stall.

Review: 15w / 15w; 9w / 9w. Matched past-tense control of GA12b updating both contexts and targets.

### GA12i (skill=`effort_efficiency_and_cost_minimization` | sub=`reverse_cost_or_value_diagnosis` | `priya_climb_reverse` | design=`action_swap__value_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:6/6 | control=`irrelevant_change` | irrelevant_change=`weather_detail` | setting=`outdoor_nature` | regularity_id=`ga_value_climb` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA12d` | parent=`GA12d`)

**Context1:** Under mild skies, knowing the lookout requires a steep climb, Priya happily climbs up anyway.

**Context2:** Under mild skies, knowing the lookout requires a steep climb, Priya turns back immediately.

**Target1:** Priya deeply values the lookout view.

**Target2:** Priya barely values the lookout view.

Review: 15w / 14w; 6w / 6w. Matched irrelevant-change control adding mild skies.

### GA13a (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `sam_shed_locked_open` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ga_enable_unlock` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA15a`)

**Context1:** Sam wants a broom from the shed, and the shed door sits locked shut.

**Context2:** Sam wants a broom from the shed, and the shed door sits wide open.

**Target1:** Sam fetches the shed key first.

**Target2:** Sam leaves the shed key behind.

Review: 14w / 14w; 6w / 6w. Locked vs open shed door; forward match for GA15a and parent for GA13i.

### GA13b (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `ravi_lamp_unplugged` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_enable_power` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA15b`)

**Context1:** Ravi wants desk light for reading, and the desk lamp rests unplugged.

**Context2:** Ravi wants desk light for reading, and the desk lamp shines brightly.

**Target1:** Ravi plugs in the lamp first.

**Target2:** Ravi leaves the lamp unplugged.

Review: 12w / 12w; 6w / 5w. Unplugged vs lit desk lamp; forward match for GA15b and parent for GA13j.

### GA13c (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `maya_rain_coat_walk` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ga_enable_rain` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya walks to the bus stop, and heavy rain pours outside the doorway.

**Context2:** Maya walks to the bus stop, and bright sun shines outside the doorway.

**Target1:** Maya grabs an umbrella first.

**Target2:** Maya leaves the umbrella behind.

Review: 13w / 13w; 5w / 5w. Pouring rain vs bright sun before bus walk; parent for GA13k.

### GA13d (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `clara_desk_cluttered` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_enable_clear` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara wants to unroll her big map, and the study desk stands piled high.

**Context2:** Clara wants to unroll her big map, and the study desk stands totally bare.

**Target1:** Clara clears the study desk first.

**Target2:** Clara leaves the study desk piled.

Review: 14w / 14w; 6w / 6w. Piled vs bare study desk before unrolling map; parent for GA13l.

### GA13e (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `ben_phone_dead_call` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_enable_charge` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before calling his sister, Ben sees his phone battery is completely dead.

**Context2:** Before calling his sister, Ben sees his phone battery is fully charged.

**Target1:** Ben charges his phone first.

**Target2:** Ben dials his phone right away.

Review: 12w / 12w; 5w / 6w. Dead vs charged phone before calling.

### GA13f (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `kate_bulb_ladder` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_enable_reach` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate plans to swap the cafe bulb, and it hangs high on the ceiling.

**Context2:** Kate plans to swap the cafe bulb, and it rests low on the table.

**Target1:** Kate fetches the stepladder first.

**Target2:** Kate leaves the stepladder behind.

Review: 14w / 14w; 5w / 5w. High ceiling bulb vs low table bulb.

### GA13g (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `ali_bike_chain_lock` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ga_enable_chain` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali wants to ride his bike home, and a thick chain locks the wheel.

**Context2:** Ali wants to ride his bike home, and the wheel spins completely unchained.

**Target1:** Ali unlocks the bike chain first.

**Target2:** Ali mounts the bike right away.

Review: 14w / 13w; 6w / 6w. Locked vs unchained bike wheel before ride.

### GA13h (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `hana_oven_preheat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_enable_heat` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana wants to bake cookies, and the kitchen oven is completely cold.

**Context2:** Hana wants to bake cookies, and the kitchen oven is fully preheated.

**Target1:** Hana warms up the oven first.

**Target2:** Hana leaves the oven cold.

Review: 12w / 12w; 6w / 5w. Cold vs preheated oven before baking.

### GA13i (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `sam_shed_locked_open` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ga_enable_unlock` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA13a` | parent=`GA13a`)

**Context1:** Sam wanted a broom from the shed, and the shed door sat locked shut.

**Context2:** Sam wanted a broom from the shed, and the shed door sat wide open.

**Target1:** Sam fetched the shed key first.

**Target2:** Sam left the shed key behind.

Review: 14w / 14w; 6w / 6w. Matched past-tense control of GA13a updating both contexts and targets.

### GA13j (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `ravi_lamp_unplugged` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`ga_enable_power` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA13b` | parent=`GA13b`)

**Context1:** The desk lamp rests unplugged, and Ravi wants desk light for reading.

**Context2:** The desk lamp shines brightly, and Ravi wants desk light for reading.

**Target1:** Ravi plugs in the lamp first.

**Target2:** Ravi leaves the lamp unplugged.

Review: 12w / 12w; 6w / 5w. Matched clause-order control of GA13b preserving exact word bags.

### GA13k (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `maya_rain_coat_walk` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`street_transit` | regularity_id=`ga_enable_rain` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA13c` | parent=`GA13c`)

**Context1:** Wearing boots, Maya walks to the bus stop, and heavy rain pours outside the doorway.

**Context2:** Wearing boots, Maya walks to the bus stop, and bright sun shines outside the doorway.

**Target1:** Maya grabs an umbrella first.

**Target2:** Maya leaves the umbrella behind.

Review: 15w / 15w; 5w / 5w. Matched irrelevant-change control adding boots.

### GA13l (skill=`enabling_actions_and_info_seeking` | sub=`instrumental_enabling_actions` | `clara_desk_cluttered` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`school_study` | regularity_id=`ga_enable_clear` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA13d` | parent=`GA13d`)

**Context1:** Her big map is wanted by Clara, and the study desk stands piled high.

**Context2:** Her big map is wanted by Clara, and the study desk stands totally bare.

**Target1:** Clara clears the study desk first.

**Target2:** Clara leaves the study desk piled.

Review: 14w / 14w; 6w / 6w. Matched passive-voice control of GA13d keeping targets identical.

### GA14a (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `jude_press_manual` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ga_info_manual` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA15c`)

**Context1:** Jude needs to operate the press and is unsure about its settings.

**Context2:** Jude needs to operate the press and already knows all its settings.

**Target1:** Jude reads the printed manual first.

**Target2:** Jude ignores the printed manual first.

Review: 12w / 12w; 6w / 6w. Learning/consulting press manual when unsure vs already knows; forward match for GA15c and parent for GA14i.

### GA14b (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `maya_bird_guidebook` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ga_info_guidebook` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA15d`)

**Context1:** Maya knows very little about local birds and feels curious about the birds outside.

**Context2:** Maya knows very little about local birds and barely cares about the birds outside.

**Target1:** Maya opens the bird guidebook.

**Target2:** Maya closes the bird guidebook.

Review: 14w / 14w; 5w / 5w. Ignorance fixed, curiosity varied for bird guidebook; forward match for GA15d and parent for GA14j.

### GA14c (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `priya_librarian_consult` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ga_info_ask` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya needs history sources for her essay and is unsure which shelf holds them.

**Context2:** Priya needs history sources for her essay and already knows which shelf holds them.

**Target1:** Priya asks the teacher first.

**Target2:** Priya avoids asking the teacher.

Review: 14w / 14w; 5w / 5w. Consulting teacher about essay sources when unsure vs sure; parent for GA14k.

### GA14d (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `rosa_recipe_book_bake` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ga_info_recipe` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa knows little about sourdough and wants to learn how yeast starters grow.

**Context2:** Rosa knows little about sourdough and barely cares how yeast starters grow.

**Target1:** Rosa studies the baking book.

**Target2:** Rosa ignores the baking book.

Review: 13w / 12w; 5w / 5w. Ignorance fixed, desire to learn varied for sourdough book.

### GA14e (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `nora_train_board` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ga_info_board` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA15e`)

**Context1:** Nora wants the express train and is unsure which track it uses tonight.

**Context2:** Nora wants the express train and already knows which track it uses tonight.

**Target1:** Nora checks the departure board first.

**Target2:** Nora walks past the departure board.

Review: 13w / 13w; 6w / 6w. Checking train board when unsure vs sure; forward match for GA15e and parent for GA14l.

### GA14f (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `ben_stew_salt_taste` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_info_taste` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before serving the stew, Ben is unsure whether it needs salt.

**Context2:** Before serving the stew, Ben already knows it has enough salt.

**Target1:** Ben tastes the stew first.

**Target2:** Ben serves the stew first.

Review: 11w / 11w; 5w / 5w. Tasting stew when unsure vs sure of seasoning.

### GA14g (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `omar_weather_window` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`ga_info_weather` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While dressing for a walk, Omar is unsure whether it is raining outside.

**Context2:** While dressing for a walk, Omar already sees bright sunshine outside.

**Target1:** Omar checks the window first.

**Target2:** Omar skips the window first.

Review: 13w / 11w; 5w / 5w. Checking window when unsure of rain vs already sees sunshine.

### GA14h (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `mia_court_schedule` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ga_info_schedule` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia wants to join pickup tennis and is unsure what time courts open.

**Context2:** Mia wants to join pickup tennis and already knows what time courts open.

**Target1:** Mia checks the posted schedule.

**Target2:** Mia skips the posted schedule.

Review: 13w / 13w; 5w / 5w. Checking posted tennis schedule when unsure vs sure.

### GA14i (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `jude_press_manual` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ga_info_manual` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA14a` | parent=`GA14a`)

**Context1:** Jude needed to operate the press and was unsure about its settings.

**Context2:** Jude needed to operate the press and already knew all its settings.

**Target1:** Jude read the printed manual first.

**Target2:** Jude ignored the printed manual first.

Review: 12w / 12w; 6w / 6w. Matched past-tense control of GA14a updating both contexts and targets.

### GA14j (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `maya_bird_guidebook` | design=`value_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ga_info_guidebook` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA14b` | parent=`GA14b`)

**Context1:** Maya knows very little about local birds and feels curious about the red birds outside.

**Context2:** Maya knows very little about local birds and barely cares about the red birds outside.

**Target1:** Maya opens the bird guidebook.

**Target2:** Maya closes the bird guidebook.

Review: 15w / 15w; 5w / 5w. Matched irrelevant-change control adding red bird detail.

### GA14k (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `priya_librarian_consult` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`school_study` | regularity_id=`ga_info_ask` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`2` | valence_alignment=`neutral` | matched=`GA14c` | parent=`GA14c`)

**Context1:** Priya seeks history sources for her essay and is unsure which shelf holds them.

**Context2:** Priya seeks history sources for her essay and already knows which shelf holds them.

**Target1:** Priya asks the teacher first.

**Target2:** Priya avoids asking the teacher.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing needs with seeks.

### GA14l (skill=`enabling_actions_and_info_seeking` | sub=`epistemic_information_seeking` | `nora_train_board` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`ga_info_board` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA14e` | parent=`GA14e`)

**Context1:** Nora is unsure which track it uses tonight and wants the express train.

**Context2:** Nora already knows which track it uses tonight and wants the express train.

**Target1:** Nora checks the departure board first.

**Target2:** Nora walks past the departure board.

Review: 13w / 13w; 6w / 6w. Matched clause-order control of GA14e preserving exact word bags.

### GA15a (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `sam_shed_key_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ga_enable_unlock` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA13a`)

**Context1:** Walking toward the shed for his broom, Sam grabs the padlock key first.

**Context2:** Walking toward the shed for his broom, Sam leaves the padlock key behind.

**Target1:** Sam believes the shed door is locked.

**Target2:** Sam believes the shed door is open.

Review: 13w / 13w; 7w / 7w. Reverse shed key action diagnosis matching GA13a; parent for GA15i.

### GA15b (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `ravi_lamp_cord_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ga_enable_power` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA13b`)

**Context1:** Sitting down to read, Ravi plugs in the desk lamp before opening his book.

**Context2:** Sitting down to read, Ravi leaves the desk lamp untouched before opening his book.

**Target1:** Ravi needs to turn on the lamp.

**Target2:** Ravi already has light from the lamp.

Review: 14w / 14w; 7w / 7w. Reverse desk lamp enabling diagnosis matching GA13b.

### GA15c (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `jude_manual_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:7/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ga_info_manual` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA14a`)

**Context1:** Before running the press, Jude opens the thick manual and reads its settings chapter.

**Context2:** Before running the press, Jude sets the thick manual aside and starts work.

**Target1:** Jude needs to learn the press settings.

**Target2:** Jude already knows the press settings.

Review: 14w / 13w; 7w / 6w. Reverse consulting manual diagnosis matching GA14a; parent for GA15j.

### GA15d (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `maya_guidebook_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ga_info_guidebook` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA14b`)

**Context1:** Spotting unfamiliar birds outside, Maya pulls down a field guide and turns the pages.

**Context2:** Spotting unfamiliar birds outside, Maya pushes the field guide aside and ignores them.

**Target1:** Maya feels curious about the birds.

**Target2:** Maya feels indifferent to the birds.

Review: 14w / 13w; 6w / 6w. Reverse curiosity/learning diagnosis matching GA14b; parent for GA15k.

### GA15e (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `nora_board_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ga_info_board` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`GA14e`)

**Context1:** Entering the station for her express train, Nora stops to study the departure board.

**Context2:** Entering the station for her express train, Nora walks straight past the departure board.

**Target1:** Nora wants to learn her track.

**Target2:** Nora already knows her track.

Review: 14w / 14w; 6w / 5w. Reverse train board diagnosis matching GA14e; parent for GA15l.

### GA15f (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `clara_umbrella_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ga_enable_rain` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heading out for a walk, Clara grabs her heavy raincoat off the rack.

**Context2:** Heading out for a walk, Clara leaves her heavy raincoat on the rack.

**Target1:** Clara expects rain outside today.

**Target2:** Clara expects dry weather today.

Review: 13w / 13w; 5w / 5w. Reverse raincoat enabling diagnosis.

### GA15g (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `leo_recipe_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ga_info_recipe` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before mixing dough, Leo opens the baking guide to read the yeast instructions.

**Context2:** Before mixing dough, Leo closes the baking guide without reading the yeast instructions.

**Target1:** Leo wants to check the yeast steps.

**Target2:** Leo already knows the yeast steps.

Review: 13w / 13w; 7w / 6w. Reverse recipe consulting diagnosis.

### GA15h (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `priya_teacher_ask_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:6/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ga_info_ask` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beginning her essay research, Priya walks over and asks the teacher where sources stay.

**Context2:** Beginning her essay research, Priya walks past the teacher straight to the shelf.

**Target1:** Priya needs to find the shelf.

**Target2:** Priya already knows the shelf.

Review: 14w / 13w; 6w / 5w. Reverse asking teacher diagnosis.

### GA15i (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `sam_shed_key_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ga_enable_unlock` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA15a` | parent=`GA15a`)

**Context1:** Walking toward the shed for his broom, Sam grabbed the padlock key first.

**Context2:** Walking toward the shed for his broom, Sam left the padlock key behind.

**Target1:** Sam believed the shed door was locked.

**Target2:** Sam believed the shed door was open.

Review: 13w / 13w; 7w / 7w. Matched past-tense control of GA15a updating both contexts and targets.

### GA15j (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `jude_manual_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ga_info_manual` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA15c` | parent=`GA15c`)

**Context1:** Before running the press, Jude opens the thick manual and checks its settings chapter.

**Context2:** Before running the press, Jude puts the thick manual aside and starts work.

**Target1:** Jude needs to learn the press settings.

**Target2:** Jude already knows the press settings.

Review: 14w / 13w; 7w / 6w. Matched synonym-predicate control replacing reads/sets with checks/puts.

### GA15k (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `maya_guidebook_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoor_nature` | regularity_id=`ga_info_guidebook` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA15d` | parent=`GA15d`)

**Context1:** Spotting unfamiliar birds outside, Maya pulls down a field guide and turns the pages.

**Context2:** Spotting unfamiliar birds outside, Maya pushes the field guide aside and ignores them.

**Target1:** Maya wants to learn about birds.

**Target2:** Maya cares little about birds.

Review: 14w / 13w; 6w / 5w. Matched target-synonym control replacing curious/indifferent.

### GA15l (skill=`enabling_actions_and_info_seeking` | sub=`reverse_goal_from_enabling_or_checking` | `nora_board_reverse` | design=`action_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:6/5 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`street_transit` | regularity_id=`ga_info_board` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA15e` | parent=`GA15e`)

**Context1:** Wearing a scarf, entering the station for her express train, Nora stops to study the board.

**Context2:** Wearing a scarf, entering the station for her express train, Nora walks past the board.

**Target1:** Nora wants to learn her track.

**Target2:** Nora already knows her track.

Review: 16w / 15w; 6w / 5w. Matched irrelevant-change control adding scarf detail.

### GA16a (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `ali_key_reality_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ga_actual_vs_belief` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`GA16b`)

**Context1:** Ali expects his key inside the drawer where it sits; the cupboard holds dust.

**Context2:** Ali expects his key inside the cupboard where it sits; the drawer holds dust.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 14w / 14w; 5w / 5w. Grid GA16 aligned cell, correct location first; parent for GA16c.

### GA16b (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `ali_key_reality_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ga_actual_vs_belief` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`GA16a`)

**Context1:** Ali expects his key inside the drawer holding dust; the cupboard actually holds it.

**Context2:** Ali expects his key inside the cupboard holding dust; the drawer actually holds it.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 14w / 14w; 5w / 5w. Grid GA16 conflicting cell, correct location first; parent for GA16d.

### GA16c (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `ali_key_reality_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ga_actual_vs_belief` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`GA16a` | parent=`GA16a`)

**Context1:** The cupboard holds dust; Ali expects his key inside the drawer where it sits.

**Context2:** The drawer holds dust; Ali expects his key inside the cupboard where it sits.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 14w / 14w; 5w / 5w. Grid GA16 aligned cell, correct location second, exact word multiset.

### GA16d (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `ali_key_reality_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ga_actual_vs_belief` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`GA16b` | parent=`GA16b`)

**Context1:** The cupboard actually holds it; Ali expects his key inside the drawer holding dust.

**Context2:** The drawer actually holds it; Ali expects his key inside the cupboard holding dust.

**Target1:** Ali searches the drawer first.

**Target2:** Ali searches the cupboard first.

Review: 14w / 14w; 5w / 5w. Grid GA16 conflicting cell, correct location second, exact word multiset.

### GA16e (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `omar_toolbox_belief` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The toolbox stands empty, yet Omar believes his wrench rests inside the toolbox.

**Context2:** The toolbox holds his wrench, yet Omar believes the toolbox stands completely empty.

**Target1:** Omar opens the toolbox first.

**Target2:** Omar leaves the toolbox closed.

Review: 13w / 13w; 5w / 5w. Reality vs belief on single toolbox; parent for GA16k.

### GA16f (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `rosa_locker_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The locker stands empty now, yet Rosa assumes her textbook rests inside the locker.

**Context2:** The locker holds her textbook, yet Rosa assumes the locker stands completely empty.

**Target1:** Rosa checks her locker first.

**Target2:** Rosa bypasses her locker first.

Review: 14w / 13w; 5w / 5w. Reality vs belief on school locker; parent for GA16l.

### GA16g (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `kenji_bus_stop_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The express bus canceled quietly, yet Kenji believes it pulls up to the stop soon.

**Context2:** The express bus arrives shortly, yet Kenji believes it left the stop hours ago.

**Target1:** Kenji waits at the stop.

**Target2:** Kenji leaves the stop now.

Review: 15w / 14w; 5w / 5w. Reality vs belief on bus schedule.

### GA16h (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `mia_cafe_friend_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Her friend walked out earlier, yet Mia thinks he still waits inside the cafe.

**Context2:** Her friend waits inside, yet Mia thinks he already left the cafe.

**Target1:** Mia walks into the cafe.

**Target2:** Mia walks past the cafe.

Review: 14w / 12w; 5w / 5w. Reality vs belief on friend waiting inside cafe.

### GA16i (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `ben_camp_tent_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** His flashlight sits outside the tent, yet Ben thinks it lies inside the tent.

**Context2:** His flashlight sits inside the tent, yet Ben thinks the tent sits totally bare.

**Target1:** Ben searches inside the tent.

**Target2:** Ben searches outside the tent.

Review: 14w / 14w; 5w / 5w. Reality vs belief on camp flashlight.

### GA16j (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `hana_court_ball_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Her racket moved off the bench, yet Hana expects it rests on the bench.

**Context2:** Her racket rests on the bench, yet Hana expects the bench lies bare.

**Target1:** Hana checks the bench first.

**Target2:** Hana skips the bench first.

Review: 14w / 13w; 5w / 5w. Reality vs belief on tennis bench racket.

### GA16k (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `omar_toolbox_belief` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA16e` | parent=`GA16e`)

**Context1:** The toolbox stood empty, yet Omar believed his wrench rested inside the toolbox.

**Context2:** The toolbox held his wrench, yet Omar believed the toolbox stood completely empty.

**Target1:** Omar opened the toolbox first.

**Target2:** Omar left the toolbox closed.

Review: 13w / 13w; 5w / 5w. Matched past-tense control of GA16e updating both contexts and targets.

### GA16l (skill=`action_cue_dissociation` | sub=`actual_location_vs_believed_location` | `rosa_locker_reality` | design=`belief_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`ga_actual_vs_belief_single` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`belief_and_goal` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA16f` | parent=`GA16f`)

**Context1:** The green locker stands empty now, yet Rosa assumes her textbook rests inside the locker.

**Context2:** The green locker holds her textbook, yet Rosa assumes the locker stands completely empty.

**Target1:** Rosa checks her locker first.

**Target2:** Rosa bypasses her locker first.

Review: 15w / 14w; 5w / 5w. Matched irrelevant-change control adding green locker detail.

### GA17a (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `leo_corner_counter_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ga_prox_vs_cost` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA17` | row_factor=`aligned` | column_factor=`active` | matched=`GA17b`)

**Context1:** Leo stands right beside the corner counter, and clerks cleared its short line quickly.

**Context2:** Leo stands far from the corner counter, and clerks slowed its packed line further.

**Target1:** Leo joins the corner line.

**Target2:** Leo skips the corner line.

Review: 14w / 14w; 5w / 5w. Grid GA17 aligned cell, active voice; parent for GA17c.

### GA17b (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `leo_corner_counter_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ga_prox_vs_cost` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA17` | row_factor=`conflicting` | column_factor=`active` | matched=`GA17a`)

**Context1:** Leo stands far from the corner counter, yet clerks cleared its short line quickly.

**Context2:** Leo stands right beside the corner counter, yet clerks slowed its packed line further.

**Target1:** Leo joins the corner line.

**Target2:** Leo skips the corner line.

Review: 14w / 14w; 5w / 5w. Grid GA17 conflicting cell, active voice; parent for GA17d.

### GA17c (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `leo_corner_counter_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ga_prox_vs_cost` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA17` | row_factor=`aligned` | column_factor=`passive` | matched=`GA17a` | parent=`GA17a`)

**Context1:** Leo stands right beside the corner counter, and its short line was cleared quickly.

**Context2:** Leo stands far from the corner counter, and its packed line was slowed further.

**Target1:** Leo joins the corner line.

**Target2:** Leo skips the corner line.

Review: 14w / 14w; 5w / 5w. Grid GA17 aligned cell, passive voice.

### GA17d (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `leo_corner_counter_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ga_prox_vs_cost` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | grid=`GA17` | row_factor=`conflicting` | column_factor=`passive` | matched=`GA17b` | parent=`GA17b`)

**Context1:** Leo stands far from the corner counter, yet its short line was cleared quickly.

**Context2:** Leo stands right beside the corner counter, yet its packed line was slowed further.

**Target1:** Leo joins the corner line.

**Target2:** Leo skips the corner line.

Review: 14w / 14w; 5w / 5w. Grid GA17 conflicting cell, passive voice.

### GA17e (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `nora_coffee_stall_price` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ga_prox_vs_price` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora walks farther to the stall selling the same coffee for two dollars.

**Context2:** Nora stands beside the stall selling the same coffee for nine dollars.

**Target1:** Nora buys coffee at that stall.

**Target2:** Nora forgoes coffee at that stall.

Review: 13w / 12w; 6w / 6w. Proximity vs price saving; parent for GA17k.

### GA17f (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `sam_printer_floor` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ga_prox_vs_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam stands far from the printer that waits idle with zero queue.

**Context2:** Sam stands inches from the printer stuck behind forty queued reports.

**Target1:** Sam sends jobs to that printer.

**Target2:** Sam avoids sending to that printer.

Review: 12w / 11w; 6w / 6w. Proximity vs printer queue; parent for GA17l.

### GA17g (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `zara_trail_steep_prox` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ga_prox_vs_effort` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara walks farther to reach the flat trail climbing gently toward camp.

**Context2:** Zara stands right beside the steep trail climbing sharply toward camp.

**Target1:** Zara takes that trail to camp.

**Target2:** Zara bypasses that trail to camp.

Review: 12w / 11w; 6w / 6w. Proximity vs steep trail climb.

### GA17h (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `eli_library_desk_prox` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ga_prox_vs_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli stands far from the empty table filled with quiet study chairs.

**Context2:** Eli stands beside the crowded table filled with noisy study groups.

**Target1:** Eli studies at that table.

**Target2:** Eli leaves that table alone.

Review: 12w / 11w; 5w / 5w. Proximity vs noisy crowded study table.

### GA17i (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `kate_gym_locker_prox` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ga_prox_vs_effort` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate stands far from the bench rack with zero lifters waiting ahead.

**Context2:** Kate stands beside the bench rack with five lifters waiting ahead.

**Target1:** Kate uses that bench rack.

**Target2:** Kate passes up that bench rack.

Review: 12w / 11w; 5w / 6w. Proximity vs crowded gym bench rack.

### GA17j (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `owen_kitchen_sink_prox` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ga_prox_vs_effort` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen stands far from the empty stove burner heating a clean small pot.

**Context2:** Owen stands inches from the slow stove burner crowded under three big pots.

**Target1:** Owen cooks on that burner.

**Target2:** Owen avoids cooking on that burner.

Review: 13w / 13w; 5w / 6w. Proximity vs crowded stove burner.

### GA17k (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `nora_coffee_stall_price` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ga_prox_vs_price` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA17e` | parent=`GA17e`)

**Context1:** Nora walked farther to the stall selling the same coffee for two dollars.

**Context2:** Nora stood beside the stall selling the same coffee for nine dollars.

**Target1:** Nora bought coffee at that stall.

**Target2:** Nora forwent coffee at that stall.

Review: 13w / 12w; 6w / 6w. Matched past-tense control of GA17e updating both contexts and targets.

### GA17l (skill=`action_cue_dissociation` | sub=`proximity_vs_cost_and_efficiency` | `sam_printer_floor` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ga_prox_vs_wait` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`cost_comparison` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA17f` | parent=`GA17f`)

**Context1:** Sam stands far from the grey printer that waits idle with zero queue.

**Context2:** Sam stands inches from the grey printer stuck behind forty queued reports.

**Target1:** Sam sends jobs to that printer.

**Target2:** Sam avoids sending to that printer.

Review: 13w / 12w; 6w / 6w. Matched irrelevant-change control adding grey printer detail.

### GA18a (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `kate_counter_cake_aversion` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ga_appeal_vs_pref` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate hates sugary desserts, and the counter offers a plain oat scone.

**Context2:** Kate hates sugary desserts, and the counter offers a frosted chocolate cake.

**Target1:** Kate buys the counter treat.

**Target2:** Kate passes on the counter treat.

Review: 12w / 12w; 5w / 6w. Default dessert appeal vs stated aversion; parent for GA18i.

### GA18b (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `eli_soup_bowls_dusty` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ga_immediate_vs_enable` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hot soup steams in the pot, and the bowls sit clean on the table.

**Context2:** Hot soup steams in the pot, yet the bowls sit dusty in the sink.

**Target1:** Eli skips washing the bowls.

**Target2:** Eli washes the bowls first.

Review: 14w / 14w; 5w / 5w. Immediate serving vs washing dusty bowls; parent for GA18j.

### GA18c (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `ravi_machine_manual_gap` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ga_immediate_vs_info` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A green start light glows ready, and Ravi already knows the press rules.

**Context2:** A green start light glows ready, yet Ravi is unsure of the press rules.

**Target1:** Ravi starts the press immediately.

**Target2:** Ravi reads the press rules first.

Review: 13w / 14w; 5w / 6w. Glowing start light vs unread press rules; parent for GA18k.

### GA18d (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `maya_track_shoes_untied` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ga_immediate_vs_enable` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The race horn sounds soon, and both of Maya's shoes sit tightly laced.

**Context2:** The race horn sounds soon, yet both of Maya's shoes sit wide untied.

**Target1:** Maya skips tying her shoes.

**Target2:** Maya ties her shoes first.

Review: 13w / 13w; 5w / 5w. Immediate race start vs tying untied laces; parent for GA18l.

### GA18e (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `owen_bus_route_check` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ga_immediate_vs_info` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The shiny bus doors swing open, and Owen knows it runs downtown.

**Context2:** The shiny bus doors swing open, yet Owen doubts where it runs.

**Target1:** Owen boards the bus immediately.

**Target2:** Owen checks the bus sign first.

Review: 12w / 12w; 5w / 6w. Open bus doors vs checking unknown route.

### GA18f (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `clara_lab_goggles_step` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ga_immediate_vs_enable` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Flasks wait ready for mixing, and Clara already wears thick safety goggles.

**Context2:** Flasks wait ready for mixing, yet Clara holds her safety goggles aside.

**Target1:** Clara keeps her goggles on.

**Target2:** Clara puts her goggles on.

Review: 12w / 12w; 5w / 5w. Ready lab flasks vs putting on goggles first.

### GA18g (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `jude_hike_map_gap` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ga_immediate_vs_info` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A sunny trail fork looks inviting, and Jude already knows the correct turn.

**Context2:** A sunny trail fork looks inviting, yet Jude is unsure of the turn.

**Target1:** Jude skips the trail map.

**Target2:** Jude checks the trail map.

Review: 13w / 13w; 5w / 5w. Inviting trail fork vs checking map first.

### GA18h (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `priya_movie_popular_pref` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ga_appeal_vs_pref` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya dislikes loud horror films, and tonight's screening plays a calm comedy.

**Context2:** Priya dislikes loud horror films, and tonight's screening plays a hit horror film.

**Target1:** Priya watches tonight's movie.

**Target2:** Priya turns down tonight's movie.

Review: 12w / 13w; 4w / 5w. Popular hit film vs stated aversion.

### GA18i (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `kate_counter_cake_aversion` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ga_appeal_vs_pref` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA18a` | parent=`GA18a`)

**Context1:** Kate hated sugary desserts, and the counter offered a plain oat scone.

**Context2:** Kate hated sugary desserts, and the counter offered a frosted chocolate cake.

**Target1:** Kate bought the counter treat.

**Target2:** Kate passed on the counter treat.

Review: 12w / 12w; 5w / 6w. Matched past-tense control of GA18a updating both contexts and targets.

### GA18j (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `eli_soup_bowls_dusty` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`ga_immediate_vs_enable` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA18b` | parent=`GA18b`)

**Context1:** The bowls sit clean on the table, and hot soup steams in the pot.

**Context2:** The bowls sit dusty in the sink, yet hot soup steams in the pot.

**Target1:** Eli skips washing the bowls.

**Target2:** Eli washes the bowls first.

Review: 14w / 14w; 5w / 5w. Matched clause-order control of GA18b preserving exact word bags.

### GA18k (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `ravi_machine_manual_gap` | design=`epistemic_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ga_immediate_vs_info` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA18c` | parent=`GA18c`)

**Context1:** A green start light glows ready, and Ravi already knows the press rules.

**Context2:** A green start light glows ready, yet Ravi is unsure of the press rules.

**Target1:** Ravi runs the press immediately.

**Target2:** Ravi checks the press rules first.

Review: 13w / 14w; 5w / 6w. Matched target-synonym control replacing starts/reads with runs/checks.

### GA18l (skill=`action_cue_dissociation` | sub=`immediate_action_vs_prerequisite_or_info_step` | `maya_track_shoes_untied` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ga_immediate_vs_enable` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`means_end` | agent_count=`1` | valence_alignment=`neutral` | matched=`GA18d` | parent=`GA18d`)

**Context1:** The race horn sounds soon, and both of Maya's white shoes sit tightly laced.

**Context2:** The race horn sounds soon, yet both of Maya's white shoes sit wide untied.

**Target1:** Maya skips tying her shoes.

**Target2:** Maya ties her shoes first.

Review: 14w / 14w; 5w / 5w. Matched irrelevant-change control adding white shoe detail.
