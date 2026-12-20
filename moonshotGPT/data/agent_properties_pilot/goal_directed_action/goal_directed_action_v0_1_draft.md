# Goal-directed action family draft — v0.1 (180 pairs: 120 core + 60 matched controls; 2 grids)

Design draft for `goal_directed_action`, Family 5 of 6 planned families in `agent_properties_pilot`.

- **Weighting:** `category (agent_properties) -> family (goal_directed_action) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step predictions of observable action, search, free choice, approach/avoidance, cost-minimizing route, enabling step, or information-seeking action from explicitly stated goals, beliefs, preferences, or constraints — plus matched reverse diagnostics for belief, preference, deliberate vs. accidental intent, cost/value, and immediate goal.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `belief_guided_search` | `believed_object_location_search`, `believed_person_or_event_location`, `believed_action_effect_selection`, `reverse_belief_from_search_diagnosis` | Drafted | `GA01a–GA04i` | 36 (24 core + 12 ctrl) |
| `choice_approach_and_avoidance` | `preference_to_free_choice`, `approach_and_avoidance_behavior`, `reverse_preference_from_choice`, `reverse_deliberate_vs_accidental_intent` | Drafted | `GA05a–GA08i` | 36 (24 core + 12 ctrl) |
| `effort_efficiency_and_cost_minimization` | `distance_and_physical_effort_minimization`, `time_and_monetary_cost_minimization`, `goal_value_and_willingness_to_exert_effort`, `reverse_cost_or_value_diagnosis` | Drafted | `GA09a–GA12i` | 36 (24 core + 12 ctrl) |
| `enabling_actions_and_info_seeking` | `instrumental_enabling_actions`, `epistemic_information_seeking`, `reverse_goal_from_enabling_or_checking` | Drafted | `GA13a–GA15l` | 36 (24 core + 12 ctrl) |
| `action_cue_dissociation` | `actual_location_vs_believed_location`, `proximity_vs_cost_and_efficiency`, `immediate_action_vs_prerequisite_or_info_step` | Drafted | `GA16a–GA18l` | 36 (24 core + 12 ctrl; 2 grids) |
| **Total** | **18 sub-scenarios drafted** | **Drafted** | **`GA01a–GA18l`** | **180 (120 core + 60 ctrl; 2 grids)** |

---

## Skill 1: `belief_guided_search` (`GA01a–GA04i`, 4 sub-scenarios, 36 pairs)

*Plain definition: Tests whether an agent with an explicit goal and an explicit belief searches, approaches, or acts on the expected location or control first (with zero word-overlap shortcuts), plus matched reverse belief diagnosis.*

### Sub-scenario 1.1: `believed_object_location_search` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Given an explicit goal to find an item and an explicit belief about where it sits (or whether a spot is empty), the agent searches the believed spot and skips the empty spot.*
*Explicit conditions: Both goal and belief are supplied directly; contexts use either exact word-bag two-location swaps or single-location presence vs. empty beliefs.*
*Required background: Goal-directed agents search locations they believe hold the needed object rather than spots they believe are empty.*
*Strongest alternative: Naive word-overlap matching a location mentioned in only one context; eliminated by exact word-bag swaps and single-location contrasts.*
*Expected invariant: Past tense, mention-order swaps, and irrelevant color details preserve belief-guided search.*

### GA01a (`believed_object_location_search` | `ali_key_drawer_cupboard` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_search_obj_loc` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA04a` | `setting=household`)
- **C1:** Ali wants his key; he thinks the drawer holds it and the cupboard is empty.
- **C2:** Ali wants his key; he thinks the cupboard holds it and the drawer is empty.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap for key search; forward match for GA04a and parent for GA01g.

### GA01b (`believed_object_location_search` | `maya_locker_notebook` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_search_single_loc` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya needs her notebook and thinks it sits inside her locker.
- **C2:** Maya needs her notebook and thinks her locker is completely empty.
- **T1:** Maya opens her locker first.
- **T2:** Maya leaves her locker closed.
- **Notes:** 11w / 11w; 5w / 5w. Single-location presence vs empty belief for locker; parent for GA01h.

### GA01c (`believed_object_location_search` | `rosa_coat_pocket_badge` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_search_pocket` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Rosa needs her ID badge and believes it rests inside her coat pocket.
- **C2:** Rosa needs her ID badge and believes her coat pocket holds only lint.
- **T1:** Rosa checks her coat pocket first.
- **T2:** Rosa ignores her coat pocket first.
- **Notes:** 13w / 13w; 6w / 6w. Single-location belief for coat pocket; parent for GA01i.

### GA01d (`believed_object_location_search` | `kenji_jar_pantry_fridge` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_search_food_loc` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Because Kenji needs jam, he expects the pantry holds the jar and the fridge is bare.
- **C2:** Because Kenji needs jam, he expects the fridge holds the jar and the pantry is bare.
- **T1:** Kenji checks the pantry first.
- **T2:** Kenji checks the fridge first.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap for jam search in cafe.

### GA01e (`believed_object_location_search` | `priya_desk_gloves` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_search_desk` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Because Priya needs her swim goggles, she assumes they lie inside her gym bag.
- **C2:** Because Priya needs her swim goggles, she assumes her gym bag holds only towels.
- **T1:** Priya unzips her gym bag first.
- **T2:** Priya leaves her gym bag zipped.
- **Notes:** 14w / 14w; 6w / 6w. Single-location belief for gym bag goggles.

### GA01f (`believed_object_location_search` | `sam_tent_pack_lantern` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_search_camp_loc` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Because Sam wants the lantern, he believes the tent holds it and the pack is empty.
- **C2:** Because Sam wants the lantern, he believes the pack holds it and the tent is empty.
- **T1:** Sam searches the tent first.
- **T2:** Sam searches the pack first.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap for lantern search at camp.

### GA01g (`believed_object_location_search` | `ali_key_drawer_cupboard` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA01a`)
- **C1:** Ali wants his key; the cupboard is empty and he thinks the drawer holds it.
- **C2:** Ali wants his key; the drawer is empty and he thinks the cupboard holds it.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 15w / 15w; 5w / 5w. Matched mention-order control of GA01a preserving exact word bags.

### GA01h (`believed_object_location_search` | `maya_locker_notebook` | `belief_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA01b`)
- **C1:** Maya needed her notebook and thought it sat inside her locker.
- **C2:** Maya needed her notebook and thought her locker was completely empty.
- **T1:** Maya opened her locker first.
- **T2:** Maya left her locker closed.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense control of GA01b updating both contexts and targets.

### GA01i (`believed_object_location_search` | `rosa_coat_pocket_badge` | `belief_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA01c`)
- **C1:** Rosa needs her blue ID badge and believes it rests inside her coat pocket.
- **C2:** Rosa needs her blue ID badge and believes her coat pocket holds only lint.
- **T1:** Rosa checks her coat pocket first.
- **T2:** Rosa ignores her coat pocket first.
- **Notes:** 14w / 14w; 6w / 6w. Matched irrelevant-change control adding blue badge detail.

---

### Sub-scenario 1.2: `believed_person_or_event_location` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Given a goal to meet someone or catch an event, an agent heads to the venue where they believe the person or event is happening and avoids it when they believe it ended or moved.*
*Explicit conditions: Explicit social/transit goal and explicit belief about presence/timing vs. absence/departure.*
*Required background: Agents move toward places where they expect a desired person or event to be available.*
*Strongest alternative: Word-overlap matching a venue name mentioned once; excluded by keeping the venue fixed or using exact word-bag swaps.*
*Expected invariant: Predicate synonyms, past tense, and clause reordering preserve venue-choice judgments.*

### GA02a (`believed_person_or_event_location` | `nora_friend_cafe` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_person_venue` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA04b` | `setting=shop_cafe`)
- **C1:** Nora plans to meet her friend and believes he is waiting at the cafe.
- **C2:** Nora plans to meet her friend and believes he already left the cafe.
- **T1:** Nora heads inside the cafe.
- **T2:** Nora walks past the cafe.
- **Notes:** 14w / 13w; 5w / 5w. Waiting vs already left cafe; forward match for GA04b and parent for GA02g.

### GA02b (`believed_person_or_event_location` | `owen_bus_timing` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_transit_timing` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Owen needs the express bus and assumes it arrives at the stop soon.
- **C2:** Owen needs the express bus and assumes it departed from the stop earlier.
- **T1:** Owen waits at the stop.
- **T2:** Owen leaves the stop quickly.
- **Notes:** 13w / 13w; 5w / 5w. Bus arriving soon vs departed earlier at stop; parent for GA02h.

### GA02c (`believed_person_or_event_location` | `hana_coach_court_pool` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_coach_venue` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** While seeking her coach, Hana expects the court is busy and the pool is empty.
- **C2:** While seeking her coach, Hana expects the pool is busy and the court is empty.
- **T1:** Hana walks to the court.
- **T2:** Hana walks to the pool.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap for coach location between court and pool.

### GA02d (`believed_person_or_event_location` | `ben_lecture_hall` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_event_room` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Ben wants the history talk and believes it is starting in the hall.
- **C2:** Ben wants the history talk and believes it was canceled in the hall.
- **T1:** Ben steps into the hall.
- **T2:** Ben walks past the hall.
- **Notes:** 13w / 13w; 5w / 5w. Talk starting vs canceled in hall; parent for GA02i.

### GA02e (`believed_person_or_event_location` | `clara_manager_office` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_person_office` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Because Clara needs a signature, she thinks her manager is working in her office.
- **C2:** Because Clara needs a signature, she thinks her manager traveled out of the office.
- **T1:** Clara knocks on her office.
- **T2:** Clara walks past her office.
- **Notes:** 14w / 14w; 5w / 5w. Manager in office vs traveled out.

### GA02f (`believed_person_or_event_location` | `jude_picnic_meadow_grove` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_event_spot` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Jude seeks the picnic; he believes the meadow hosts it and the grove is quiet.
- **C2:** Jude seeks the picnic; he believes the grove hosts it and the meadow is quiet.
- **T1:** Jude hikes toward the meadow.
- **T2:** Jude hikes toward the grove.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap for picnic venue between meadow and grove.

### GA02g (`believed_person_or_event_location` | `nora_friend_cafe` | `belief_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA02a`)
- **C1:** Nora plans to meet her friend and thinks he is waiting at the cafe.
- **C2:** Nora plans to meet her friend and thinks he already left the cafe.
- **T1:** Nora heads inside the cafe.
- **T2:** Nora walks past the cafe.
- **Notes:** 14w / 13w; 5w / 5w. Matched synonym-predicate control replacing believes with thinks.

### GA02h (`believed_person_or_event_location` | `owen_bus_timing` | `belief_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA02b`)
- **C1:** Owen needed the express bus and assumed it arrived at the stop soon.
- **C2:** Owen needed the express bus and assumed it departed from the stop earlier.
- **T1:** Owen waited at the stop.
- **T2:** Owen left the stop quickly.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of GA02b updating both contexts and targets.

### GA02i (`believed_person_or_event_location` | `ben_lecture_hall` | `belief_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=carried_item` | `matched=GA02d`)
- **C1:** Holding a green pen, Ben wants the history talk and believes it is starting in the hall.
- **C2:** Holding a green pen, Ben wants the history talk and believes it was canceled in the hall.
- **T1:** Ben steps into the hall.
- **T2:** Ben walks past the hall.
- **Notes:** 17w / 17w; 5w / 5w. Matched irrelevant-change control adding a green pen.

---

### Sub-scenario 1.3: `believed_action_effect_selection` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Given a desired physical effect and an explicit belief about whether a control works (or which of two controls works), the agent operates the believed working control first.*
*Explicit conditions: Equal reach and effort; contexts use single-control working vs. disconnected beliefs or exact word-bag two-control swaps.*
*Required background: Agents pick actions they believe causally produce their intended effect.*
*Strongest alternative: Word-overlap matching a control name; blocked by single-control and exact word-bag designs.*
*Expected invariant: Past tense, target synonyms, and mention-order swaps preserve control selection.*

### GA03a (`believed_action_effect_selection` | `leo_brass_switch_light` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_switch_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA04c` | `setting=workplace`)
- **C1:** Leo wants the hall light on and thinks the brass switch controls it.
- **C2:** Leo wants the hall light on and thinks the brass switch is disconnected.
- **T1:** Leo flips the brass switch.
- **T2:** Leo ignores the brass switch.
- **Notes:** 13w / 13w; 5w / 5w. Brass switch working vs disconnected belief; forward match for GA04c and parent for GA03g.

### GA03b (`believed_action_effect_selection` | `priya_shed_keys_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_key_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA04d` | `setting=outdoor_nature`)
- **C1:** Priya needs the shed open; she thinks the silver key fits it and the copper key jams.
- **C2:** Priya needs the shed open; she thinks the copper key fits it and the silver key jams.
- **T1:** Priya tries the silver key first.
- **T2:** Priya tries the copper key first.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap for shed keys; forward match for GA04d and parent for GA03h.

### GA03c (`believed_action_effect_selection` | `kate_hot_faucet_valve` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_valve_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Kate wants hot sink water and believes the brass valve supplies warm water.
- **C2:** Kate wants hot sink water and believes the brass valve stays shut off.
- **T1:** Kate turns the brass valve.
- **T2:** Kate leaves the brass valve alone.
- **Notes:** 13w / 13w; 5w / 6w. Brass valve supplying hot water vs shut off; parent for GA03i.

### GA03d (`believed_action_effect_selection` | `omar_bell_button_cafe` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_button_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** When Omar wants cafe service, he assumes the red button rings a bell.
- **C2:** When Omar wants cafe service, he assumes the red button is purely broken.
- **T1:** Omar presses the red button.
- **T2:** Omar leaves the red button.
- **Notes:** 13w / 13w; 5w / 5w. Working vs broken red service button at cafe.

### GA03e (`believed_action_effect_selection` | `ravi_crosswalk_signal` | `belief_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_signal_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Before crossing the street, Ravi thinks the crosswalk button triggers the signal.
- **C2:** Before crossing the street, Ravi thinks the crosswalk button is purely fake.
- **T1:** Ravi taps the crosswalk button.
- **T2:** Ravi ignores the crosswalk button.
- **Notes:** 12w / 12w; 5w / 5w. Triggering vs fake crosswalk button belief.

### GA03f (`believed_action_effect_selection` | `mia_court_dials_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_dial_effect` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Mia wants court heat; she thinks the green dial works and the white dial fails.
- **C2:** Mia wants court heat; she thinks the white dial works and the green dial fails.
- **T1:** Mia turns the green dial first.
- **T2:** Mia turns the white dial first.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap for heater dials.

### GA03g (`believed_action_effect_selection` | `leo_brass_switch_light` | `belief_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA03a`)
- **C1:** Leo wants the hall light on and thinks the brass switch controls it.
- **C2:** Leo wants the hall light on and thinks the brass switch is disconnected.
- **T1:** Leo toggles the brass switch.
- **T2:** Leo avoids the brass switch.
- **Notes:** 13w / 13w; 5w / 5w. Matched target-synonym control replacing flips/ignores with toggles/avoids.

### GA03h (`believed_action_effect_selection` | `priya_shed_keys_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA03b`)
- **C1:** Priya needs the shed open; the copper key jams and she thinks the silver key fits it.
- **C2:** Priya needs the shed open; the silver key jams and she thinks the copper key fits it.
- **T1:** Priya tries the silver key first.
- **T2:** Priya tries the copper key first.
- **Notes:** 17w / 17w; 6w / 6w. Matched mention-order control of GA03b preserving exact word bags.

### GA03i (`believed_action_effect_selection` | `kate_hot_faucet_valve` | `belief_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA03c`)
- **C1:** Kate wanted hot sink water and believed the brass valve supplied warm water.
- **C2:** Kate wanted hot sink water and believed the brass valve stayed shut off.
- **T1:** Kate turned the brass valve.
- **T2:** Kate left the brass valve alone.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense control of GA03c updating both contexts and targets.

---

### Sub-scenario 1.4: `reverse_belief_from_search_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing which location, venue, or control a goal-driven agent acts on first (and which it skips) diagnoses the agent's underlying belief.*
*Explicit conditions: Explicit goal, equal cost and reach, observed first action (and skipped alternative for two-location swaps); zero word-overlap shortcuts.*
*Required background: Agents' first search or control attempt reflects what they expect to succeed.*
*Strongest alternative: Forced choice or habit; excluded by equal cost and explicit goal.*
*Expected invariant: Past tense, synonym predicates, and mention-order swaps preserve reverse belief diagnoses.*

### GA04a (`reverse_belief_from_search_diagnosis` | `ali_key_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_search_obj_loc` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA01a` | `setting=household`)
- **C1:** Looking for his key, Ali searches the drawer first and skips the cupboard.
- **C2:** Looking for his key, Ali searches the cupboard first and skips the drawer.
- **T1:** Ali believes his key sits in the drawer.
- **T2:** Ali believes his key sits in the cupboard.
- **Notes:** 13w / 13w; 8w / 8w. Exact word-bag reverse key search; matches GA01a and parent for GA04g.

### GA04b (`reverse_belief_from_search_diagnosis` | `nora_cafe_reverse` | `action_swap__belief_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_person_venue` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA02a` | `setting=shop_cafe`)
- **C1:** Planning to meet her friend, Nora walks straight inside the cafe.
- **C2:** Planning to meet her friend, Nora walks straight past the cafe.
- **T1:** Nora thinks her friend awaits inside.
- **T2:** Nora thinks her friend already left.
- **Notes:** 11w / 11w; 6w / 6w. Reverse cafe search diagnosis matching GA02a; parent for GA04h.

### GA04c (`reverse_belief_from_search_diagnosis` | `leo_switch_reverse` | `action_swap__belief_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_switch_effect` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA03a` | `setting=workplace`)
- **C1:** Wanting the hall light on, Leo reaches straight for the brass switch.
- **C2:** Wanting the hall light on, Leo walks right past the brass switch.
- **T1:** Leo thinks the brass switch works.
- **T2:** Leo thinks the brass switch fails.
- **Notes:** 12w / 12w; 6w / 6w. Reverse brass switch diagnosis matching GA03a.

### GA04d (`reverse_belief_from_search_diagnosis` | `priya_keys_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_key_effect` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA03b` | `setting=outdoor_nature`)
- **C1:** To open the shed, Priya tries the silver key and sets down the copper key.
- **C2:** To open the shed, Priya tries the copper key and sets down the silver key.
- **T1:** Priya expects the silver key fits.
- **T2:** Priya expects the copper key fits.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag reverse shed key diagnosis; matches GA03b and parent for GA04i.

### GA04e (`reverse_belief_from_search_diagnosis` | `maya_locker_reverse` | `action_swap__belief_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_search_single_loc` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Needing her math notebook, Maya walks over and opens her locker immediately.
- **C2:** Needing her math notebook, Maya walks straight past her locker immediately.
- **T1:** Maya believes her notebook sits inside.
- **T2:** Maya believes her locker sits empty.
- **Notes:** 12w / 11w; 6w / 6w. Reverse locker search diagnosis.

### GA04f (`reverse_belief_from_search_diagnosis` | `owen_bus_reverse` | `action_swap__belief_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_transit_timing` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Needing the express bus, Owen sprints eagerly up to the bus stop.
- **C2:** Needing the express bus, Owen turns swiftly away from the bus stop.
- **T1:** Owen assumes the bus arrives soon.
- **T2:** Owen assumes the bus already left.
- **Notes:** 12w / 12w; 6w / 6w. Reverse bus stop timing diagnosis.

### GA04g (`reverse_belief_from_search_diagnosis` | `ali_key_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA04a`)
- **C1:** Looking for his key, Ali skips the cupboard and searches the drawer first.
- **C2:** Looking for his key, Ali skips the drawer and searches the cupboard first.
- **T1:** Ali believes his key sits in the drawer.
- **T2:** Ali believes his key sits in the cupboard.
- **Notes:** 13w / 13w; 8w / 8w. Matched mention-order control of GA04a preserving exact word bags.

### GA04h (`reverse_belief_from_search_diagnosis` | `nora_cafe_reverse` | `action_swap__belief_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GA04b`)
- **C1:** Planning to meet her friend, Nora walked straight inside the cafe.
- **C2:** Planning to meet her friend, Nora walked straight past the cafe.
- **T1:** Nora thought her friend awaited inside.
- **T2:** Nora thought her friend already left.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of GA04b updating both contexts and targets.

### GA04i (`reverse_belief_from_search_diagnosis` | `priya_keys_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA04d`)
- **C1:** To open the shed, Priya tests the silver key and sets down the copper key.
- **C2:** To open the shed, Priya tests the copper key and sets down the silver key.
- **T1:** Priya expects the silver key fits.
- **T2:** Priya expects the copper key fits.
- **Notes:** 15w / 15w; 6w / 6w. Matched synonym-predicate control replacing tries with tests.

---

## Skill 2: `choice_approach_and_avoidance` (`GA05a–GA08i`, 4 sub-scenarios, 36 pairs)

*Plain definition: Tests how explicitly stated preferences, aversions, and equal-cost free choices link bidirectionally to observable choice and approach/avoidance, plus constrained reverse diagnosis of deliberate vs. accidental intent.*

### Sub-scenario 2.1: `preference_to_free_choice` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Between two equally priced, equally available options, an agent selects the preferred option (mixing `prefers`, `enjoys more than`, and `enjoys less than`).*
*Explicit conditions: Exact word-bag swaps holding cost, distance, and availability equal across both alternatives.*
*Required background: Free choices track stated preferences when external constraints are held equal.*
*Strongest alternative: First-mentioned-option or `more`-polarity shortcut; blocked by exact word-bag swaps and `less than` items.*
*Expected invariant: Mention-order swaps, past tense, and target paraphrases preserve free-choice predictions.*

### GA05a (`preference_to_free_choice` | `rosa_tea_coffee` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_drink` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA07a` | `setting=shop_cafe`)
- **C1:** Both drinks cost the same at the cafe; Rosa prefers tea over coffee.
- **C2:** Both drinks cost the same at the cafe; Rosa prefers coffee over tea.
- **T1:** Rosa orders the tea.
- **T2:** Rosa orders the coffee.
- **Notes:** 13w / 13w; 4w / 4w. Equal-price drink choice; forward match for GA07a and parent for GA05g.

### GA05b (`preference_to_free_choice` | `ben_window_aisle_less` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_seat` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA07b` | `setting=street_transit`)
- **C1:** Both seats sit open on the bus; Ben enjoys the aisle less than the window.
- **C2:** Both seats sit open on the bus; Ben enjoys the window less than the aisle.
- **T1:** Ben takes the window seat.
- **T2:** Ben takes the aisle seat.
- **Notes:** 15w / 15w; 5w / 5w. Equal-availability bus seat using less than; forward match for GA07b and parent for GA05h.

### GA05c (`preference_to_free_choice` | `eli_soup_salad` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_meal` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Soup and salad wait ready for dinner; Eli likes soup more than salad.
- **C2:** Soup and salad wait ready for dinner; Eli likes salad more than soup.
- **T1:** Eli serves the soup.
- **T2:** Eli serves the salad.
- **Notes:** 13w / 13w; 4w / 4w. Dinner choice using more than; exact word-bag swap.

### GA05d (`preference_to_free_choice` | `zara_novel_journal` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_book` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Both items lie free on the desk; Zara enjoys the novel more than the journal.
- **C2:** Both items lie free on the desk; Zara enjoys the journal more than the novel.
- **T1:** Zara reads the novel.
- **T2:** Zara reads the journal.
- **Notes:** 15w / 15w; 4w / 4w. Free reading choice using more than; parent for GA05i.

### GA05e (`preference_to_free_choice` | `amina_tennis_chess` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_game` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Both games are open tonight; Amina enjoys tennis more than chess.
- **C2:** Both games are open tonight; Amina enjoys chess more than tennis.
- **T1:** Amina picks the tennis match.
- **T2:** Amina picks the chess match.
- **Notes:** 11w / 11w; 5w / 5w. Equal-access evening game choice using more than.

### GA05f (`preference_to_free_choice` | `jude_bench_lawn` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_pref_spot` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Both spots stay dry in the park; Jude likes the bench more than the lawn.
- **C2:** Both spots stay dry in the park; Jude likes the lawn more than the bench.
- **T1:** Jude rests on the bench.
- **T2:** Jude rests on the lawn.
- **Notes:** 15w / 15w; 5w / 5w. Equal park spot choice using more than.

### GA05g (`preference_to_free_choice` | `rosa_tea_coffee` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA05a`)
- **C1:** Both drinks cost the same at the cafe; Rosa preferred tea over coffee.
- **C2:** Both drinks cost the same at the cafe; Rosa preferred coffee over tea.
- **T1:** Rosa ordered the tea.
- **T2:** Rosa ordered the coffee.
- **Notes:** 13w / 13w; 4w / 4w. Matched past-tense control of GA05a updating both contexts and targets.

### GA05h (`preference_to_free_choice` | `ben_window_aisle_less` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA05b`)
- **C1:** Both seats sit open on the bus; Ben enjoys the aisle less than the window.
- **C2:** Both seats sit open on the bus; Ben enjoys the window less than the aisle.
- **T1:** Ben picks the window seat.
- **T2:** Ben picks the aisle seat.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym control replacing takes with picks.

### GA05i (`preference_to_free_choice` | `zara_novel_journal` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA05d`)
- **C1:** Both items lie free on the brown desk; Zara enjoys the novel more than the journal.
- **C2:** Both items lie free on the brown desk; Zara enjoys the journal more than the novel.
- **T1:** Zara reads the novel.
- **T2:** Zara reads the journal.
- **Notes:** 16w / 16w; 4w / 4w. Matched irrelevant-change control adding brown desk detail.

---

### Sub-scenario 2.2: `approach_and_avoidance_behavior` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Agents move toward liked or welcomed stimuli and step away from feared or disliked stimuli when free to do either.*
*Explicit conditions: Single stimulus held fixed across all four strings; vary liking/enjoyment vs. fear/dread.*
*Required background: Positive appraisal drives approach while fear or aversion drives withdrawal or avoidance.*
*Strongest alternative: Generic approach bias or word-overlap; blocked by fixing the stimulus noun in all four strings.*
*Expected invariant: Past tense, synonym predicates, and clause reordering preserve approach/avoidance.*

### GA06a (`approach_and_avoidance_behavior` | `mia_park_dog` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_dog` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A loose dog trots down the park path, and Mia loves dogs.
- **C2:** A loose dog trots down the park path, and Mia fears dogs.
- **T1:** Mia steps closer to the dog.
- **T2:** Mia steps away from the dog.
- **Notes:** 12w / 12w; 6w / 6w. Approach vs avoid loose dog; parent for GA06g.

### GA06b (`approach_and_avoidance_behavior` | `sam_porch_crowd` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_crowd` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Neighbors fill the porch with music, and Sam loves big crowds.
- **C2:** Neighbors fill the porch with music, and Sam dreads big crowds.
- **T1:** Sam walks out onto the porch.
- **T2:** Sam stays back from the porch.
- **Notes:** 11w / 11w; 6w / 6w. Approach vs avoid crowded porch; parent for GA06h.

### GA06c (`approach_and_avoidance_behavior` | `nora_stage_spotlight` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_stage` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An open mic runs on stage, and Nora loves public speaking.
- **C2:** An open mic runs on stage, and Nora dreads public speaking.
- **T1:** Nora walks toward the stage.
- **T2:** Nora walks past the stage.
- **Notes:** 11w / 11w; 5w / 5w. Approach vs avoid open mic stage.

### GA06d (`approach_and_avoidance_behavior` | `kate_deep_pool` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_water` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** A clear diving pool awaits below, and Kate enjoys deep water.
- **C2:** A clear diving pool awaits below, and Kate fears deep water.
- **T1:** Kate steps toward the pool.
- **T2:** Kate steps back from the pool.
- **Notes:** 11w / 11w; 5w / 6w. Approach vs avoid deep diving pool; parent for GA06i.

### GA06e (`approach_and_avoidance_behavior` | `omar_bakery_scent` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_scent` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Fresh garlic bread cools on the counter, and Omar adores garlic.
- **C2:** Fresh garlic bread cools on the counter, and Omar hates garlic.
- **T1:** Omar moves closer to the counter.
- **T2:** Omar moves farther from the counter.
- **Notes:** 11w / 11w; 6w / 6w. Approach vs avoid garlic bread counter.

### GA06f (`approach_and_avoidance_behavior` | `ravi_elevator_box` | `attitude_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_approach_space` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A tiny glass elevator opens nearby, and Ravi likes high views.
- **C2:** A tiny glass elevator opens nearby, and Ravi fears high views.
- **T1:** Ravi steps inside the elevator.
- **T2:** Ravi stays outside the elevator.
- **Notes:** 11w / 11w; 5w / 5w. Approach vs avoid glass elevator.

### GA06g (`approach_and_avoidance_behavior` | `mia_park_dog` | `attitude_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GA06a`)
- **C1:** Mia loves dogs, and a loose dog trots down the park path.
- **C2:** Mia fears dogs, and a loose dog trots down the park path.
- **T1:** Mia steps closer to the dog.
- **T2:** Mia steps away from the dog.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of GA06a preserving exact word bags.

### GA06h (`approach_and_avoidance_behavior` | `sam_porch_crowd` | `attitude_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA06b`)
- **C1:** Neighbors filled the porch with music, and Sam loved big crowds.
- **C2:** Neighbors filled the porch with music, and Sam dreaded big crowds.
- **T1:** Sam walked out onto the porch.
- **T2:** Sam stayed back from the porch.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of GA06b updating both contexts and targets.

### GA06i (`approach_and_avoidance_behavior` | `kate_deep_pool` | `attitude_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA06d`)
- **C1:** A clear diving pool waits below, and Kate enjoys deep water.
- **C2:** A clear diving pool waits below, and Kate fears deep water.
- **T1:** Kate steps toward the pool.
- **T2:** Kate steps back from the pool.
- **Notes:** 11w / 11w; 5w / 6w. Matched synonym-predicate control replacing awaits with waits.

---

### Sub-scenario 2.3: `reverse_preference_from_choice` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing a free choice between two equally priced, equally available options diagnoses the agent's underlying preference.*
*Explicit conditions: Exact word-bag swaps holding cost, availability, and external pressure fixed; mixes `prefers`, `favors`, `enjoys less`, and `likes more`.*
*Required background: Unconstrained choices reveal relative preference between equal alternatives.*
*Strongest alternative: Forced choice or word-overlap shortcut; excluded by equal cost and balanced word-bag swaps.*
*Expected invariant: Mention-order swaps, past tense, and irrelevant color details preserve reverse preference diagnoses.*

### GA07a (`reverse_preference_from_choice` | `rosa_tea_coffee_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_drink` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA05a` | `setting=shop_cafe`)
- **C1:** Both drinks cost the same at the cafe; Rosa picks tea and skips coffee.
- **C2:** Both drinks cost the same at the cafe; Rosa picks coffee and skips tea.
- **T1:** Rosa prefers tea over coffee.
- **T2:** Rosa prefers coffee over tea.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag reverse drink preference; matches GA05a and parent for GA07g.

### GA07b (`reverse_preference_from_choice` | `ben_window_aisle_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_seat` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA05b` | `setting=street_transit`)
- **C1:** Both seats sit open on the bus; Ben takes the window and skips the aisle.
- **C2:** Both seats sit open on the bus; Ben takes the aisle and skips the window.
- **T1:** Ben enjoys the aisle less than the window.
- **T2:** Ben enjoys the window less than the aisle.
- **Notes:** 15w / 15w; 8w / 8w. Reverse bus seat preference using less than; matches GA05b and parent for GA07h.

### GA07c (`reverse_preference_from_choice` | `eli_soup_salad_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_meal` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Soup and salad wait ready at dinner; Eli takes soup and leaves salad.
- **C2:** Soup and salad wait ready at dinner; Eli takes salad and leaves soup.
- **T1:** Eli likes soup more than salad.
- **T2:** Eli likes salad more than soup.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag reverse dinner preference using more than.

### GA07d (`reverse_preference_from_choice` | `zara_novel_journal_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_book` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Both items lie free on the desk; Zara picks the novel and skips the journal.
- **C2:** Both items lie free on the desk; Zara picks the journal and skips the novel.
- **T1:** Zara likes the novel more than the journal.
- **T2:** Zara likes the journal more than the novel.
- **Notes:** 15w / 15w; 8w / 8w. Exact word-bag reverse reading preference; parent for GA07i.

### GA07e (`reverse_preference_from_choice` | `amina_tennis_chess_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_game` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Both games are open tonight; Amina chooses tennis and skips chess.
- **C2:** Both games are open tonight; Amina chooses chess and skips tennis.
- **T1:** Amina likes chess less than tennis.
- **T2:** Amina likes tennis less than chess.
- **Notes:** 11w / 11w; 6w / 6w. Reverse game preference using less than.

### GA07f (`reverse_preference_from_choice` | `jude_bench_lawn_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_pref_spot` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Both spots stay dry in the park; Jude picks the bench and skips the lawn.
- **C2:** Both spots stay dry in the park; Jude picks the lawn and skips the bench.
- **T1:** Jude likes the bench more than the lawn.
- **T2:** Jude likes the lawn more than the bench.
- **Notes:** 15w / 15w; 8w / 8w. Exact word-bag reverse park spot preference using more than.

### GA07g (`reverse_preference_from_choice` | `rosa_tea_coffee_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA07a`)
- **C1:** Both drinks cost the same at the cafe; Rosa skips coffee and picks tea.
- **C2:** Both drinks cost the same at the cafe; Rosa skips tea and picks coffee.
- **T1:** Rosa prefers tea over coffee.
- **T2:** Rosa prefers coffee over tea.
- **Notes:** 14w / 14w; 5w / 5w. Matched mention-order control of GA07a preserving exact word bags.

### GA07h (`reverse_preference_from_choice` | `ben_window_aisle_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GA07b`)
- **C1:** Both seats sat open on the bus; Ben took the window and skipped the aisle.
- **C2:** Both seats sat open on the bus; Ben took the aisle and skipped the window.
- **T1:** Ben enjoyed the aisle less than the window.
- **T2:** Ben enjoyed the window less than the aisle.
- **Notes:** 15w / 15w; 8w / 8w. Matched past-tense control of GA07b updating both contexts and targets.

### GA07i (`reverse_preference_from_choice` | `zara_novel_journal_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA07d`)
- **C1:** Both items lie free on the tan desk; Zara picks the novel and skips the journal.
- **C2:** Both items lie free on the tan desk; Zara picks the journal and skips the novel.
- **T1:** Zara likes the novel more than the journal.
- **T2:** Zara likes the journal more than the novel.
- **Notes:** 16w / 16w; 8w / 8w. Matched irrelevant-change control adding tan desk detail.

---

### Sub-scenario 2.4: `reverse_deliberate_vs_accidental_intent` (9 pairs: 6 core + 3 ctrl)
*Plain goal: With the physical outcome held identical, aiming/preparing cues indicate deliberate action while tripping, sneezing, or slipping cues indicate accidental action.*
*Explicit conditions: Zero banned intent-leak words (`intended`, `deliberately`, `on purpose`, `accidentally`, etc.) appear in any context; targets vary intent phrasing across scenes.*
*Required background: Motor control and aiming versus sudden loss of balance or reflex differentiate intentional from accidental outcomes.*
*Strongest alternative: Surface outcome matching; blocked because the physical result is identical across C1 and C2.*
*Expected invariant: Past tense, synonym predicates, and target paraphrases preserve intent judgments.*

### GA08a (`reverse_deliberate_vs_accidental_intent` | `ali_kick_ball_net` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_kick` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ali lines up his foot carefully and kicks the soccer ball into the net.
- **C2:** Ali trips over a loose shoelace and kicks the soccer ball into the net.
- **T1:** Ali intended to kick the ball.
- **T2:** Ali did not intend to kick the ball.
- **Notes:** 14w / 14w; 6w / 8w. Aiming vs tripping with identical ball outcome; parent for GA08g.

### GA08b (`reverse_deliberate_vs_accidental_intent` | `clara_drop_note_bin` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_drop` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Clara aims a steady hand and drops the folded note into the bin.
- **C2:** Clara sneezes mid-stride and drops the folded note into the bin.
- **T1:** Clara meant to drop the note.
- **T2:** Clara did not mean to drop the note.
- **Notes:** 13w / 11w; 6w / 8w. Steady aiming vs sneezing with identical note drop; parent for GA08h.

### GA08c (`reverse_deliberate_vs_accidental_intent` | `leo_mug_table_floor` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_knock` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Leo glares at the chipped mug and sweeps it off the kitchen table.
- **C2:** Leo turns around too fast and sweeps the chipped mug off the kitchen table.
- **T1:** Leo swept the mug on purpose.
- **T2:** Leo swept the mug by accident.
- **Notes:** 13w / 14w; 6w / 6w. Deliberate sweep vs turning too fast; parent for GA08i.

### GA08d (`reverse_deliberate_vs_accidental_intent` | `maya_door_slam_shut` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_slam` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya pulls the heavy door hard to slam it shut during class.
- **C2:** Maya loses her grip and lets the heavy door slam shut during class.
- **T1:** Maya slammed the door deliberately.
- **T2:** Maya slammed the door by mistake.
- **Notes:** 12w / 13w; 5w / 6w. Hard pull vs lost grip with identical slammed door.

### GA08e (`reverse_deliberate_vs_accidental_intent` | `hana_coffee_button_press` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_press` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana aims her index finger and presses the glowing cancel button at checkout.
- **C2:** Hana bumps her elbow while reaching and presses the glowing cancel button at checkout.
- **T1:** Hana pressed the button knowingly.
- **T2:** Hana pressed the button blindly.
- **Notes:** 13w / 14w; 5w / 5w. Aimed press vs elbow bump with identical cancel button press.

### GA08f (`reverse_deliberate_vs_accidental_intent` | `owen_splash_puddle_walk` | `manner_swap__intent_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_intent_splash` | `queried_property=intention` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Owen grins at the puddle and stamps both boots flat in the muddy water.
- **C2:** Owen slips off the curb and stamps both boots flat in the muddy water.
- **T1:** Owen splashed the water on purpose.
- **T2:** Owen splashed the water by accident.
- **Notes:** 14w / 14w; 6w / 6w. Grinning stamp vs curb slip with identical puddle splash.

### GA08g (`reverse_deliberate_vs_accidental_intent` | `ali_kick_ball_net` | `manner_swap__intent_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GA08a`)
- **C1:** Ali lined up his foot carefully and kicked the soccer ball into the net.
- **C2:** Ali tripped over a loose shoelace and kicked the soccer ball into the net.
- **T1:** Ali had intended to kick the ball.
- **T2:** Ali had not intended to kick the ball.
- **Notes:** 14w / 14w; 7w / 8w. Matched past-tense control of GA08a updating both contexts and targets.

### GA08h (`reverse_deliberate_vs_accidental_intent` | `clara_drop_note_bin` | `manner_swap__intent_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA08b`)
- **C1:** Clara aims a steady hand and drops the folded note into the bin.
- **C2:** Clara sneezes mid-stride and drops the folded note into the bin.
- **T1:** Clara dropped the note purposefully.
- **T2:** Clara dropped the note accidentally.
- **Notes:** 13w / 11w; 5w / 5w. Matched target-synonym control replacing meant to with purposefully/accidentally.

### GA08i (`reverse_deliberate_vs_accidental_intent` | `leo_mug_table_floor` | `manner_swap__intent_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA08c`)
- **C1:** Leo glares at the blue chipped mug and sweeps it off the kitchen table.
- **C2:** Leo turns around too fast and sweeps the blue chipped mug off the kitchen table.
- **T1:** Leo swept the mug on purpose.
- **T2:** Leo swept the mug by accident.
- **Notes:** 14w / 15w; 6w / 6w. Matched irrelevant-change control adding blue mug detail.

---

## Skill 3: `effort_efficiency_and_cost_minimization` (`GA09a–GA12i`, 4 sub-scenarios, 36 pairs)

*Plain definition: Tests how agents minimize distance, physical effort, time, or money for a fixed goal, weigh fixed effort against goal value, and support reverse cost/value diagnosis.*

### Sub-scenario 3.1: `distance_and_physical_effort_minimization` (9 pairs: 6 core + 3 ctrl)
*Plain goal: With the destination and reward held fixed, agents choose the shorter, flatter, or less tiring route.*
*Explicit conditions: Exact word-bag swaps comparing distance, incline, or surface effort while naming which cost matters.*
*Required background: Rational agents minimize unnecessary distance and physical exertion when destination quality is equal.*
*Strongest alternative: First-mentioned-route or word-overlap shortcut; blocked by exact word-bag swaps.*
*Expected invariant: Mention-order swaps, past tense, and passive voice preserve route selection.*

### GA09a (`distance_and_physical_effort_minimization` | `kate_pine_ridge_trail` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_distance` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA12a` | `setting=outdoor_nature`)
- **C1:** Kate wants the lake quickly; the pine trail takes less walking than the ridge trail.
- **C2:** Kate wants the lake quickly; the ridge trail takes less walking than the pine trail.
- **T1:** Kate takes the pine trail.
- **T2:** Kate takes the ridge trail.
- **Notes:** 15w / 15w; 5w / 5w. Shorter pine vs ridge trail; forward match for GA12a and parent for GA09g.

### GA09b (`distance_and_physical_effort_minimization` | `jude_cedar_maple_road` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_slope` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Jude wants an easy bike ride; the cedar road is flat and the maple road climbs steeply.
- **C2:** Jude wants an easy bike ride; the maple road is flat and the cedar road climbs steeply.
- **T1:** Jude bikes down the cedar road.
- **T2:** Jude bikes down the maple road.
- **Notes:** 17w / 17w; 6w / 6w. Flat vs steep bike road; parent for GA09h.

### GA09c (`distance_and_physical_effort_minimization` | `mia_stairs_ramp_cart` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_effort` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Mia rolls a loaded cart easily; the side ramp is smooth and the front stairs are bumpy.
- **C2:** Mia rolls a loaded cart easily; the front stairs are smooth and the side ramp is bumpy.
- **T1:** Mia uses the side ramp.
- **T2:** Mia uses the front stairs.
- **Notes:** 17w / 17w; 5w / 5w. Smooth ramp vs bumpy stairs with cart; parent for GA09i.

### GA09d (`distance_and_physical_effort_minimization` | `leo_bridge_detour_track` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_detour` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before jogging to the gate, Leo sees the inner path is short and the outer loop is long.
- **C2:** Before jogging to the gate, Leo sees the outer loop is short and the inner path is long.
- **T1:** Leo jogs the inner path.
- **T2:** Leo jogs the outer loop.
- **Notes:** 18w / 18w; 5w / 5w. Short inner path vs long outer loop.

### GA09e (`distance_and_physical_effort_minimization` | `nora_hall_door_library` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_walk` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** While carrying heavy books, Nora sees the main hall is nearby and the rear wing is far.
- **C2:** While carrying heavy books, Nora sees the rear wing is nearby and the main hall is far.
- **T1:** Nora enters the main hall.
- **T2:** Nora enters the rear wing.
- **Notes:** 17w / 17w; 5w / 5w. Nearby vs far wing for carrying heavy books.

### GA09f (`distance_and_physical_effort_minimization` | `sam_laundry_door` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_door` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sam carries laundry inside quickly; the back door is closer and the front porch is farther.
- **C2:** Sam carries laundry inside quickly; the front porch is closer and the back door is farther.
- **T1:** Sam uses the back door.
- **T2:** Sam uses the front porch.
- **Notes:** 16w / 16w; 5w / 5w. Closer back door vs farther front porch.

### GA09g (`distance_and_physical_effort_minimization` | `kate_pine_ridge_trail` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA09a`)
- **C1:** Kate wanted the lake quickly; the pine trail took less walking than the ridge trail.
- **C2:** Kate wanted the lake quickly; the ridge trail took less walking than the pine trail.
- **T1:** Kate took the pine trail.
- **T2:** Kate took the ridge trail.
- **Notes:** 15w / 15w; 5w / 5w. Matched past-tense control of GA09a updating both contexts and targets.

### GA09h (`distance_and_physical_effort_minimization` | `jude_cedar_maple_road` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA09b`)
- **C1:** Jude wants an easy bike ride; the maple road climbs steeply and the cedar road is flat.
- **C2:** Jude wants an easy bike ride; the cedar road climbs steeply and the maple road is flat.
- **T1:** Jude bikes down the cedar road.
- **T2:** Jude bikes down the maple road.
- **Notes:** 17w / 17w; 6w / 6w. Matched mention-order control of GA09b preserving exact word bags.

### GA09i (`distance_and_physical_effort_minimization` | `mia_stairs_ramp_cart` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA09c`)
- **C1:** Mia rolls a red loaded cart easily; the side ramp is smooth and the front stairs are bumpy.
- **C2:** Mia rolls a red loaded cart easily; the front stairs are smooth and the side ramp is bumpy.
- **T1:** Mia uses the side ramp.
- **T2:** Mia uses the front stairs.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding red cart detail.

---

### Sub-scenario 3.2: `time_and_monetary_cost_minimization` (9 pairs: 6 core + 3 ctrl)
*Plain goal: For an identical item or trip, agents choose the lower-price vendor or shorter, faster queue.*
*Explicit conditions: Exact word-bag swaps comparing money or waiting time with quality held fixed.*
*Required background: Agents save time and money when the outcome is identical.*
*Strongest alternative: First-mentioned-option shortcut; blocked by exact word-bag swaps.*
*Expected invariant: Past tense, mention-order swaps, and target synonyms preserve cost-minimizing choice.*

### GA10a (`time_and_monetary_cost_minimization` | `hana_oak_pine_apples` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_price` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA12b` | `setting=shop_cafe`)
- **C1:** Hana wants to save money on apples; the oak stall costs less than the pine stall.
- **C2:** Hana wants to save money on apples; the pine stall costs less than the oak stall.
- **T1:** Hana buys at the oak stall.
- **T2:** Hana buys at the pine stall.
- **Notes:** 16w / 16w; 6w / 6w. Cheaper oak vs pine stall; forward match for GA12b and parent for GA10g.

### GA10b (`time_and_monetary_cost_minimization` | `omar_ticket_windows` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_queue` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA12c` | `setting=street_transit`)
- **C1:** Omar rushes for tickets; the corner window is empty and the lobby window is packed.
- **C2:** Omar rushes for tickets; the lobby window is empty and the corner window is packed.
- **T1:** Omar joins the corner window.
- **T2:** Omar joins the lobby window.
- **Notes:** 15w / 15w; 5w / 5w. Empty vs packed ticket window; forward match for GA12c and parent for GA10h.

### GA10c (`time_and_monetary_cost_minimization` | `ravi_print_queues` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_wait` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Ravi needs copies fast; the front printer is idle and the back printer is busy.
- **C2:** Ravi needs copies fast; the back printer is idle and the front printer is busy.
- **T1:** Ravi uses the front printer.
- **T2:** Ravi uses the back printer.
- **Notes:** 15w / 15w; 5w / 5w. Idle vs busy office printer; parent for GA10i.

### GA10d (`time_and_monetary_cost_minimization` | `clara_book_stores` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_book_price` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara buys her textbook cheaply; the mall shop charges more than the campus shop.
- **C2:** Clara buys her textbook cheaply; the campus shop charges more than the mall shop.
- **T1:** Clara visits the campus shop.
- **T2:** Clara visits the mall shop.
- **Notes:** 14w / 14w; 5w / 5w. Higher-price mall vs campus bookshop using more than.

### GA10e (`time_and_monetary_cost_minimization` | `maya_stadium_gates` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_entry` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** When entering the park quickly, Maya sees the main gate is clear and the side gate is crowded.
- **C2:** When entering the park quickly, Maya sees the side gate is clear and the main gate is crowded.
- **T1:** Maya walks through the main gate.
- **T2:** Maya walks through the side gate.
- **Notes:** 18w / 18w; 6w / 6w. Clear vs crowded entry gate.

### GA10f (`time_and_monetary_cost_minimization` | `ali_water_refill_cost` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ga_cost_time` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali heats tea water quickly; the small kettle boils faster than the big pot.
- **C2:** Ali heats tea water quickly; the big pot boils faster than the small kettle.
- **T1:** Ali fills the small kettle.
- **T2:** Ali fills the big pot.
- **Notes:** 14w / 14w; 5w / 5w. Faster kettle vs big pot for tea water.

### GA10g (`time_and_monetary_cost_minimization` | `hana_oak_pine_apples` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA10a`)
- **C1:** Hana wanted to save money on apples; the oak stall cost less than the pine stall.
- **C2:** Hana wanted to save money on apples; the pine stall cost less than the oak stall.
- **T1:** Hana bought at the oak stall.
- **T2:** Hana bought at the pine stall.
- **Notes:** 16w / 16w; 6w / 6w. Matched past-tense control of GA10a updating both contexts and targets.

### GA10h (`time_and_monetary_cost_minimization` | `omar_ticket_windows` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA10b`)
- **C1:** Omar rushes for tickets; the lobby window is packed and the corner window is empty.
- **C2:** Omar rushes for tickets; the corner window is packed and the lobby window is empty.
- **T1:** Omar joins the corner window.
- **T2:** Omar joins the lobby window.
- **Notes:** 15w / 15w; 5w / 5w. Matched mention-order control of GA10b preserving exact word bags.

### GA10i (`time_and_monetary_cost_minimization` | `ravi_print_queues` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA10c`)
- **C1:** Ravi needs copies fast; the front printer is idle and the back printer is busy.
- **C2:** Ravi needs copies fast; the back printer is idle and the front printer is busy.
- **T1:** Ravi picks the front printer.
- **T2:** Ravi picks the back printer.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym control replacing uses with picks.

---

### Sub-scenario 3.3: `goal_value_and_willingness_to_exert_effort` (9 pairs: 6 core + 3 ctrl)
*Plain goal: With effort or waiting cost held fixed, strong goal value drives action whereas weak interest leads to skipping.*
*Explicit conditions: Single costly task fixed across all four strings; vary strong desire/priority vs. indifference.*
*Required background: Agents accept substantial effort or wait time only when the reward matters enough to them.*
*Strongest alternative: Action bias or word-overlap; blocked by fixing the costly task across all four strings.*
*Expected invariant: Past tense, clause reordering, and synonym predicates preserve effort-value judgments.*

### GA11a (`goal_value_and_willingness_to_exert_effort` | `priya_lookout_climb` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_climb` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA12d` | `setting=outdoor_nature`)
- **C1:** Reaching the lookout takes a steep climb, and Priya deeply treasures the rare view.
- **C2:** Reaching the lookout takes a steep climb, and Priya barely cares about the view.
- **T1:** Priya makes the steep climb.
- **T2:** Priya avoids the steep climb.
- **Notes:** 14w / 14w; 5w / 5w. Steep climb with high vs low view value; forward match for GA12d and parent for GA11g.

### GA11b (`goal_value_and_willingness_to_exert_effort` | `zara_bread_baking` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_bake` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Baking bread takes three hours of work, and Zara strongly wants fresh bread tonight.
- **C2:** Baking bread takes three hours of work, and Zara barely wants fresh bread tonight.
- **T1:** Zara starts baking the bread.
- **T2:** Zara passes up baking the bread.
- **Notes:** 14w / 14w; 5w / 6w. Three-hour bake with high vs low desire; parent for GA11h.

### GA11c (`goal_value_and_willingness_to_exert_effort` | `owen_cafe_line_pie` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_wait` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The cafe tart requires a long wait, and Owen deeply loves that tart.
- **C2:** The cafe tart requires a long wait, and Owen barely likes that tart.
- **T1:** Owen waits in the line.
- **T2:** Owen leaves the line early.
- **Notes:** 13w / 13w; 5w / 5w. Long tart wait with high vs low liking; parent for GA11i.

### GA11d (`goal_value_and_willingness_to_exert_effort` | `rosa_mentor_commute` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_commute` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Attending the briefing takes an extra hour of travel, and Rosa values it highly.
- **C2:** Attending the briefing takes an extra hour of travel, and Rosa barely values it.
- **T1:** Rosa travels to the briefing.
- **T2:** Rosa passes on the briefing.
- **Notes:** 14w / 14w; 5w / 5w. Extra travel for high-value vs low-value briefing.

### GA11e (`goal_value_and_willingness_to_exert_effort` | `kenji_late_study_review` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_study` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Reviewing the lab notes takes two tired hours, and Kenji badly needs top marks.
- **C2:** Reviewing the lab notes takes two tired hours, and Kenji barely cares about marks.
- **T1:** Kenji reviews the lab notes.
- **T2:** Kenji closes the lab notes.
- **Notes:** 14w / 14w; 5w / 5w. Two-hour review with strong vs weak grade goal.

### GA11f (`goal_value_and_willingness_to_exert_effort` | `eli_cold_run_practice` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_value_practice` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Morning track drills require waking before sunrise, and Eli deeply wants a race win.
- **C2:** Morning track drills require waking before sunrise, and Eli barely cares about racing.
- **T1:** Eli joins the morning drills.
- **T2:** Eli sits out the morning drills.
- **Notes:** 14w / 13w; 5w / 6w. Early drills with strong vs weak race goal.

### GA11g (`goal_value_and_willingness_to_exert_effort` | `priya_lookout_climb` | `value_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GA11a`)
- **C1:** Priya deeply treasures the rare view, and reaching the lookout takes a steep climb.
- **C2:** Priya barely cares about the view, and reaching the lookout takes a steep climb.
- **T1:** Priya makes the steep climb.
- **T2:** Priya avoids the steep climb.
- **Notes:** 14w / 14w; 5w / 5w. Matched clause-order control of GA11a preserving exact word bags.

### GA11h (`goal_value_and_willingness_to_exert_effort` | `zara_bread_baking` | `value_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA11b`)
- **C1:** Baking bread took three hours of work, and Zara strongly wanted fresh bread tonight.
- **C2:** Baking bread took three hours of work, and Zara barely wanted fresh bread tonight.
- **T1:** Zara started baking the bread.
- **T2:** Zara passed up baking the bread.
- **Notes:** 14w / 14w; 5w / 6w. Matched past-tense control of GA11b updating both contexts and targets.

### GA11i (`goal_value_and_willingness_to_exert_effort` | `owen_cafe_line_pie` | `value_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA11c`)
- **C1:** The cafe tart demands a long wait, and Owen deeply loves that tart.
- **C2:** The cafe tart demands a long wait, and Owen barely likes that tart.
- **T1:** Owen waits in the line.
- **T2:** Owen leaves the line early.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate control replacing requires with demands.

---

### Sub-scenario 3.4: `reverse_cost_or_value_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing an efficiency-minded agent's route, vendor, or effort choice diagnoses the lower-cost option or higher goal value.*
*Explicit conditions: Exact word-bag swaps for route/vendor comparisons and single-task contrasts for goal value.*
*Required background: Cost-saving and effort choices reveal relative costs or goal strength.*
*Strongest alternative: Arbitrary choice or word-overlap; blocked by explicit efficiency goal and balanced swaps.*
*Expected invariant: Past tense, mention-order swaps, and irrelevant details preserve reverse cost/value diagnoses.*

### GA12a (`reverse_cost_or_value_diagnosis` | `kate_trail_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_cost_distance` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA09a` | `setting=outdoor_nature`)
- **C1:** Wanting to save steps, Kate takes the pine trail and skips the ridge trail.
- **C2:** Wanting to save steps, Kate takes the ridge trail and skips the pine trail.
- **T1:** The pine trail is shorter than the ridge trail.
- **T2:** The ridge trail is shorter than the pine trail.
- **Notes:** 14w / 14w; 9w / 9w. Reverse trail distance diagnosis; matches GA09a and parent for GA12g.

### GA12b (`reverse_cost_or_value_diagnosis` | `hana_apples_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_cost_price` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA10a` | `setting=shop_cafe`)
- **C1:** Shopping for cheap apples, Hana buys at the oak stall and skips the pine stall.
- **C2:** Shopping for cheap apples, Hana buys at the pine stall and skips the oak stall.
- **T1:** The oak stall charges less than the pine stall.
- **T2:** The pine stall charges less than the oak stall.
- **Notes:** 15w / 15w; 9w / 9w. Reverse stall price diagnosis using less than; matches GA10a and parent for GA12h.

### GA12c (`reverse_cost_or_value_diagnosis` | `omar_windows_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_cost_queue` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA10b` | `setting=street_transit`)
- **C1:** Rushing for tickets, Omar joins the corner window and avoids the lobby window.
- **C2:** Rushing for tickets, Omar joins the lobby window and avoids the corner window.
- **T1:** The corner window moves faster than the lobby window.
- **T2:** The lobby window moves faster than the corner window.
- **Notes:** 13w / 13w; 9w / 9w. Reverse queue speed diagnosis matching GA10b.

### GA12d (`reverse_cost_or_value_diagnosis` | `priya_climb_reverse` | `action_swap__value_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_value_climb` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA11a` | `setting=outdoor_nature`)
- **C1:** Knowing the lookout requires a steep climb, Priya happily climbs straight up anyway.
- **C2:** Knowing the lookout requires a steep climb, Priya turns back at the base.
- **T1:** Priya deeply values the lookout view.
- **T2:** Priya barely values the lookout view.
- **Notes:** 13w / 13w; 6w / 6w. Reverse goal value diagnosis matching GA11a; parent for GA12i.

### GA12e (`reverse_cost_or_value_diagnosis` | `zara_bread_reverse` | `action_swap__value_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_value_bake` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Knowing baking takes three full hours, Zara eagerly mixes dough for dinner anyway.
- **C2:** Knowing baking takes three full hours, Zara leaves the flour sealed on the shelf.
- **T1:** Zara strongly wants fresh bread tonight.
- **T2:** Zara barely wants fresh bread tonight.
- **Notes:** 13w / 14w; 6w / 6w. Reverse baking goal value diagnosis.

### GA12f (`reverse_cost_or_value_diagnosis` | `ravi_printers_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ga_cost_wait` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Needing fast copies, Ravi sends jobs to the front printer and skips the back printer.
- **C2:** Needing fast copies, Ravi sends jobs to the back printer and skips the front printer.
- **T1:** The front printer has less wait than the back printer.
- **T2:** The back printer has less wait than the front printer.
- **Notes:** 15w / 15w; 10w / 10w. Reverse printer queue diagnosis using less wait.

### GA12g (`reverse_cost_or_value_diagnosis` | `kate_trail_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=GA12a`)
- **C1:** Wanting to save steps, Kate skips the ridge trail and takes the pine trail.
- **C2:** Wanting to save steps, Kate skips the pine trail and takes the ridge trail.
- **T1:** The pine trail is shorter than the ridge trail.
- **T2:** The ridge trail is shorter than the pine trail.
- **Notes:** 14w / 14w; 9w / 9w. Matched mention-order control of GA12a preserving exact word bags.

### GA12h (`reverse_cost_or_value_diagnosis` | `hana_apples_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GA12b`)
- **C1:** Shopping for cheap apples, Hana bought at the oak stall and skipped the pine stall.
- **C2:** Shopping for cheap apples, Hana bought at the pine stall and skipped the oak stall.
- **T1:** The oak stall charged less than the pine stall.
- **T2:** The pine stall charged less than the oak stall.
- **Notes:** 15w / 15w; 9w / 9w. Matched past-tense control of GA12b updating both contexts and targets.

### GA12i (`reverse_cost_or_value_diagnosis` | `priya_climb_reverse` | `action_swap__value_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=weather_detail` | `matched=GA12d`)
- **C1:** Under mild skies, knowing the lookout requires a steep climb, Priya happily climbs up anyway.
- **C2:** Under mild skies, knowing the lookout requires a steep climb, Priya turns back immediately.
- **T1:** Priya deeply values the lookout view.
- **T2:** Priya barely values the lookout view.
- **Notes:** 15w / 14w; 6w / 6w. Matched irrelevant-change control adding mild skies.

---

## Skill 4: `enabling_actions_and_info_seeking` (`GA13a–GA15l`, 3 sub-scenarios, 36 pairs)

*Plain definition: Strictly separates physical instrumental enabling steps (changing the world to meet a goal prerequisite) from epistemic information seeking (checking, learning, or consulting sources to resolve ignorance or satisfy curiosity), plus reverse goal diagnosis.*

### Sub-scenario 4.1: `instrumental_enabling_actions` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When a required physical prerequisite is missing or blocked, the agent performs the enabling step first rather than skipping it.*
*Explicit conditions: Means-end link is obvious and everyday; single-object minimal pair targets with zero word-overlap shortcuts.*
*Required background: Locked doors, unplugged lamps, rain, cluttered spaces, dead phones, and cold ovens call for simple preparatory steps.*
*Strongest alternative: Skipping straight to the end action; excluded when the prerequisite is explicitly unmet.*
*Expected invariant: Past tense, passive voice, clause reordering, and irrelevant details preserve enabling actions.*

### GA13a (`instrumental_enabling_actions` | `sam_shed_locked_open` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_unlock` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA15a` | `setting=outdoor_nature`)
- **C1:** Sam wants a broom from the shed, and the shed door sits locked shut.
- **C2:** Sam wants a broom from the shed, and the shed door sits wide open.
- **T1:** Sam fetches the shed key first.
- **T2:** Sam leaves the shed key behind.
- **Notes:** 14w / 14w; 6w / 6w. Locked vs open shed door; forward match for GA15a and parent for GA13i.

### GA13b (`instrumental_enabling_actions` | `ravi_lamp_unplugged` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_power` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA15b` | `setting=workplace`)
- **C1:** Ravi wants desk light for reading, and the desk lamp rests unplugged.
- **C2:** Ravi wants desk light for reading, and the desk lamp shines brightly.
- **T1:** Ravi plugs in the lamp first.
- **T2:** Ravi leaves the lamp unplugged.
- **Notes:** 12w / 12w; 6w / 5w. Unplugged vs lit desk lamp; forward match for GA15b and parent for GA13j.

### GA13c (`instrumental_enabling_actions` | `maya_rain_coat_walk` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_rain` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Maya walks to the bus stop, and heavy rain pours outside the doorway.
- **C2:** Maya walks to the bus stop, and bright sun shines outside the doorway.
- **T1:** Maya grabs an umbrella first.
- **T2:** Maya leaves the umbrella behind.
- **Notes:** 13w / 13w; 5w / 5w. Pouring rain vs bright sun before bus walk; parent for GA13k.

### GA13d (`instrumental_enabling_actions` | `clara_desk_cluttered` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_clear` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara wants to unroll her big map, and the study desk stands piled high.
- **C2:** Clara wants to unroll her big map, and the study desk stands totally bare.
- **T1:** Clara clears the study desk first.
- **T2:** Clara leaves the study desk piled.
- **Notes:** 14w / 14w; 6w / 6w. Piled vs bare study desk before unrolling map; parent for GA13l.

### GA13e (`instrumental_enabling_actions` | `ben_phone_dead_call` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_charge` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Before calling his sister, Ben sees his phone battery is completely dead.
- **C2:** Before calling his sister, Ben sees his phone battery is fully charged.
- **T1:** Ben charges his phone first.
- **T2:** Ben dials his phone right away.
- **Notes:** 12w / 12w; 5w / 6w. Dead vs charged phone before calling.

### GA13f (`instrumental_enabling_actions` | `kate_bulb_ladder` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_reach` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate plans to swap the cafe bulb, and it hangs high on the ceiling.
- **C2:** Kate plans to swap the cafe bulb, and it rests low on the table.
- **T1:** Kate fetches the stepladder first.
- **T2:** Kate leaves the stepladder behind.
- **Notes:** 14w / 14w; 5w / 5w. High ceiling bulb vs low table bulb.

### GA13g (`instrumental_enabling_actions` | `ali_bike_chain_lock` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_chain` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ali wants to ride his bike home, and a thick chain locks the wheel.
- **C2:** Ali wants to ride his bike home, and the wheel spins completely unchained.
- **T1:** Ali unlocks the bike chain first.
- **T2:** Ali mounts the bike right away.
- **Notes:** 14w / 13w; 6w / 6w. Locked vs unchained bike wheel before ride.

### GA13h (`instrumental_enabling_actions` | `hana_oven_preheat` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_enable_heat` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Hana wants to bake cookies, and the kitchen oven is completely cold.
- **C2:** Hana wants to bake cookies, and the kitchen oven is fully preheated.
- **T1:** Hana warms up the oven first.
- **T2:** Hana leaves the oven cold.
- **Notes:** 12w / 12w; 6w / 5w. Cold vs preheated oven before baking.

### GA13i (`instrumental_enabling_actions` | `sam_shed_locked_open` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA13a`)
- **C1:** Sam wanted a broom from the shed, and the shed door sat locked shut.
- **C2:** Sam wanted a broom from the shed, and the shed door sat wide open.
- **T1:** Sam fetched the shed key first.
- **T2:** Sam left the shed key behind.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense control of GA13a updating both contexts and targets.

### GA13j (`instrumental_enabling_actions` | `ravi_lamp_unplugged` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GA13b`)
- **C1:** The desk lamp rests unplugged, and Ravi wants desk light for reading.
- **C2:** The desk lamp shines brightly, and Ravi wants desk light for reading.
- **T1:** Ravi plugs in the lamp first.
- **T2:** Ravi leaves the lamp unplugged.
- **Notes:** 12w / 12w; 6w / 5w. Matched clause-order control of GA13b preserving exact word bags.

### GA13k (`instrumental_enabling_actions` | `maya_rain_coat_walk` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=GA13c`)
- **C1:** Wearing boots, Maya walks to the bus stop, and heavy rain pours outside the doorway.
- **C2:** Wearing boots, Maya walks to the bus stop, and bright sun shines outside the doorway.
- **T1:** Maya grabs an umbrella first.
- **T2:** Maya leaves the umbrella behind.
- **Notes:** 15w / 15w; 5w / 5w. Matched irrelevant-change control adding boots.

### GA13l (`instrumental_enabling_actions` | `clara_desk_cluttered` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=GA13d`)
- **C1:** Her big map is wanted by Clara, and the study desk stands piled high.
- **C2:** Her big map is wanted by Clara, and the study desk stands totally bare.
- **T1:** Clara clears the study desk first.
- **T2:** Clara leaves the study desk piled.
- **Notes:** 14w / 14w; 6w / 6w. Matched passive-voice control of GA13d keeping targets identical.

---

### Sub-scenario 4.2: `epistemic_information_seeking` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Agents consult manuals, guides, experts, or displays (and inspect or test items) either to finish a task they lack knowledge for or to satisfy curiosity about an unfamiliar topic.*
*Explicit conditions: Mixes 4 broader learning/consulting scenes and 4 quick verifying/checking scenes; zero contradictions (never pairs curiosity/desire to learn with already knowing).*
*Required background: Gathering information resolves uncertainty or builds understanding prior to acting.*
*Strongest alternative: Action-only or contradiction artifacts; excluded by holding either the practical task or ignorance fixed.*
*Expected invariant: Past tense, synonym predicates, clause reordering, and irrelevant details preserve info-seeking actions.*

### GA14a (`epistemic_information_seeking` | `jude_press_manual` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_manual` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA15c` | `setting=workplace`)
- **C1:** Jude needs to operate the press and is unsure about its settings.
- **C2:** Jude needs to operate the press and already knows all its settings.
- **T1:** Jude reads the printed manual first.
- **T2:** Jude ignores the printed manual first.
- **Notes:** 12w / 12w; 6w / 6w. Learning/consulting press manual when unsure vs already knows; forward match for GA15c and parent for GA14i.

### GA14b (`epistemic_information_seeking` | `maya_bird_guidebook` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_guidebook` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA15d` | `setting=outdoor_nature`)
- **C1:** Maya knows very little about local birds and feels curious about the birds outside.
- **C2:** Maya knows very little about local birds and barely cares about the birds outside.
- **T1:** Maya opens the bird guidebook.
- **T2:** Maya closes the bird guidebook.
- **Notes:** 14w / 14w; 5w / 5w. Ignorance fixed, curiosity varied for bird guidebook; forward match for GA15d and parent for GA14j.

### GA14c (`epistemic_information_seeking` | `priya_librarian_consult` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_ask` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Priya needs history sources for her essay and is unsure which shelf holds them.
- **C2:** Priya needs history sources for her essay and already knows which shelf holds them.
- **T1:** Priya asks the teacher first.
- **T2:** Priya avoids asking the teacher.
- **Notes:** 14w / 14w; 5w / 5w. Consulting teacher about essay sources when unsure vs sure; parent for GA14k.

### GA14d (`epistemic_information_seeking` | `rosa_recipe_book_bake` | `value_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_recipe` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Rosa knows little about sourdough and wants to learn how yeast starters grow.
- **C2:** Rosa knows little about sourdough and barely cares how yeast starters grow.
- **T1:** Rosa studies the baking book.
- **T2:** Rosa ignores the baking book.
- **Notes:** 13w / 12w; 5w / 5w. Ignorance fixed, desire to learn varied for sourdough book.

### GA14e (`epistemic_information_seeking` | `nora_train_board` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_board` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA15e` | `setting=street_transit`)
- **C1:** Nora wants the express train and is unsure which track it uses tonight.
- **C2:** Nora wants the express train and already knows which track it uses tonight.
- **T1:** Nora checks the departure board first.
- **T2:** Nora walks past the departure board.
- **Notes:** 13w / 13w; 6w / 6w. Checking train board when unsure vs sure; forward match for GA15e and parent for GA14l.

### GA14f (`epistemic_information_seeking` | `ben_stew_salt_taste` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_taste` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Before serving the stew, Ben is unsure whether it needs salt.
- **C2:** Before serving the stew, Ben already knows it has enough salt.
- **T1:** Ben tastes the stew first.
- **T2:** Ben serves the stew first.
- **Notes:** 11w / 11w; 5w / 5w. Tasting stew when unsure vs sure of seasoning.

### GA14g (`epistemic_information_seeking` | `omar_weather_window` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_weather` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** While dressing for a walk, Omar is unsure whether it is raining outside.
- **C2:** While dressing for a walk, Omar already sees bright sunshine outside.
- **T1:** Omar checks the window first.
- **T2:** Omar skips the window first.
- **Notes:** 13w / 11w; 5w / 5w. Checking window when unsure of rain vs already sees sunshine.

### GA14h (`epistemic_information_seeking` | `mia_court_schedule` | `epistemic_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ga_info_schedule` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Mia wants to join pickup tennis and is unsure what time courts open.
- **C2:** Mia wants to join pickup tennis and already knows what time courts open.
- **T1:** Mia checks the posted schedule.
- **T2:** Mia skips the posted schedule.
- **Notes:** 13w / 13w; 5w / 5w. Checking posted tennis schedule when unsure vs sure.

### GA14i (`epistemic_information_seeking` | `jude_press_manual` | `epistemic_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA14a`)
- **C1:** Jude needed to operate the press and was unsure about its settings.
- **C2:** Jude needed to operate the press and already knew all its settings.
- **T1:** Jude read the printed manual first.
- **T2:** Jude ignored the printed manual first.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of GA14a updating both contexts and targets.

### GA14j (`epistemic_information_seeking` | `maya_bird_guidebook` | `value_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA14b`)
- **C1:** Maya knows very little about local birds and feels curious about the red birds outside.
- **C2:** Maya knows very little about local birds and barely cares about the red birds outside.
- **T1:** Maya opens the bird guidebook.
- **T2:** Maya closes the bird guidebook.
- **Notes:** 15w / 15w; 5w / 5w. Matched irrelevant-change control adding red bird detail.

### GA14k (`epistemic_information_seeking` | `priya_librarian_consult` | `epistemic_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA14c`)
- **C1:** Priya seeks history sources for her essay and is unsure which shelf holds them.
- **C2:** Priya seeks history sources for her essay and already knows which shelf holds them.
- **T1:** Priya asks the teacher first.
- **T2:** Priya avoids asking the teacher.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate control replacing needs with seeks.

### GA14l (`epistemic_information_seeking` | `nora_train_board` | `epistemic_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GA14e`)
- **C1:** Nora is unsure which track it uses tonight and wants the express train.
- **C2:** Nora already knows which track it uses tonight and wants the express train.
- **T1:** Nora checks the departure board first.
- **T2:** Nora walks past the departure board.
- **Notes:** 13w / 13w; 6w / 6w. Matched clause-order control of GA14e preserving exact word bags.

---

### Sub-scenario 4.3: `reverse_goal_from_enabling_or_checking` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing an enabling step or a consulting/checking step diagnoses whether the agent needs that physical prerequisite or information to reach their immediate goal.*
*Explicit conditions: Half physical enabling goals, half informational/learning goals; tight minimal-pair targets with zero word-overlap shortcuts.*
*Required background: Preparatory and information-seeking steps are performed when the corresponding prerequisite or fact is still lacking.*
*Strongest alternative: Habitual checking; excluded by direct contrast with skipping or putting the resource away.*
*Expected invariant: Past tense, synonym predicates, target paraphrases, and irrelevant details preserve reverse diagnoses.*

### GA15a (`reverse_goal_from_enabling_or_checking` | `sam_shed_key_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_enable_unlock` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA13a` | `setting=outdoor_nature`)
- **C1:** Walking toward the shed for his broom, Sam grabs the padlock key first.
- **C2:** Walking toward the shed for his broom, Sam leaves the padlock key behind.
- **T1:** Sam believes the shed door is locked.
- **T2:** Sam believes the shed door is open.
- **Notes:** 13w / 13w; 7w / 7w. Reverse shed key action diagnosis matching GA13a; parent for GA15i.

### GA15b (`reverse_goal_from_enabling_or_checking` | `ravi_lamp_cord_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_enable_power` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA13b` | `setting=workplace`)
- **C1:** Sitting down to read, Ravi plugs in the desk lamp before opening his book.
- **C2:** Sitting down to read, Ravi leaves the desk lamp untouched before opening his book.
- **T1:** Ravi needs to turn on the lamp.
- **T2:** Ravi already has light from the lamp.
- **Notes:** 14w / 14w; 7w / 7w. Reverse desk lamp enabling diagnosis matching GA13b.

### GA15c (`reverse_goal_from_enabling_or_checking` | `jude_manual_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_info_manual` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA14a` | `setting=workplace`)
- **C1:** Before running the press, Jude opens the thick manual and reads its settings chapter.
- **C2:** Before running the press, Jude sets the thick manual aside and starts work.
- **T1:** Jude needs to learn the press settings.
- **T2:** Jude already knows the press settings.
- **Notes:** 14w / 13w; 7w / 6w. Reverse consulting manual diagnosis matching GA14a; parent for GA15j.

### GA15d (`reverse_goal_from_enabling_or_checking` | `maya_guidebook_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_info_guidebook` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA14b` | `setting=outdoor_nature`)
- **C1:** Spotting unfamiliar birds outside, Maya pulls down a field guide and turns the pages.
- **C2:** Spotting unfamiliar birds outside, Maya pushes the field guide aside and ignores them.
- **T1:** Maya feels curious about the birds.
- **T2:** Maya feels indifferent to the birds.
- **Notes:** 14w / 13w; 6w / 6w. Reverse curiosity/learning diagnosis matching GA14b; parent for GA15k.

### GA15e (`reverse_goal_from_enabling_or_checking` | `nora_board_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_info_board` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=GA14e` | `setting=street_transit`)
- **C1:** Entering the station for her express train, Nora stops to study the departure board.
- **C2:** Entering the station for her express train, Nora walks straight past the departure board.
- **T1:** Nora wants to learn her track.
- **T2:** Nora already knows her track.
- **Notes:** 14w / 14w; 6w / 5w. Reverse train board diagnosis matching GA14e; parent for GA15l.

### GA15f (`reverse_goal_from_enabling_or_checking` | `clara_umbrella_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_enable_rain` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Heading out for a walk, Clara grabs her heavy raincoat off the rack.
- **C2:** Heading out for a walk, Clara leaves her heavy raincoat on the rack.
- **T1:** Clara expects rain outside today.
- **T2:** Clara expects dry weather today.
- **Notes:** 13w / 13w; 5w / 5w. Reverse raincoat enabling diagnosis.

### GA15g (`reverse_goal_from_enabling_or_checking` | `leo_recipe_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_info_recipe` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Before mixing dough, Leo opens the baking guide to read the yeast instructions.
- **C2:** Before mixing dough, Leo closes the baking guide without reading the yeast instructions.
- **T1:** Leo wants to check the yeast steps.
- **T2:** Leo already knows the yeast steps.
- **Notes:** 13w / 13w; 7w / 6w. Reverse recipe consulting diagnosis.

### GA15h (`reverse_goal_from_enabling_or_checking` | `priya_teacher_ask_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ga_info_ask` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Beginning her essay research, Priya walks over and asks the teacher where sources stay.
- **C2:** Beginning her essay research, Priya walks past the teacher straight to the shelf.
- **T1:** Priya needs to find the shelf.
- **T2:** Priya already knows the shelf.
- **Notes:** 14w / 13w; 6w / 5w. Reverse asking teacher diagnosis.

### GA15i (`reverse_goal_from_enabling_or_checking` | `sam_shed_key_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GA15a`)
- **C1:** Walking toward the shed for his broom, Sam grabbed the padlock key first.
- **C2:** Walking toward the shed for his broom, Sam left the padlock key behind.
- **T1:** Sam believed the shed door was locked.
- **T2:** Sam believed the shed door was open.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of GA15a updating both contexts and targets.

### GA15j (`reverse_goal_from_enabling_or_checking` | `jude_manual_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=GA15c`)
- **C1:** Before running the press, Jude opens the thick manual and checks its settings chapter.
- **C2:** Before running the press, Jude puts the thick manual aside and starts work.
- **T1:** Jude needs to learn the press settings.
- **T2:** Jude already knows the press settings.
- **Notes:** 14w / 13w; 7w / 6w. Matched synonym-predicate control replacing reads/sets with checks/puts.

### GA15k (`reverse_goal_from_enabling_or_checking` | `maya_guidebook_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA15d`)
- **C1:** Spotting unfamiliar birds outside, Maya pulls down a field guide and turns the pages.
- **C2:** Spotting unfamiliar birds outside, Maya pushes the field guide aside and ignores them.
- **T1:** Maya wants to learn about birds.
- **T2:** Maya cares little about birds.
- **Notes:** 14w / 13w; 6w / 5w. Matched target-synonym control replacing curious/indifferent.

### GA15l (`reverse_goal_from_enabling_or_checking` | `nora_board_reverse` | `action_swap__goal_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=GA15e`)
- **C1:** Wearing a scarf, entering the station for her express train, Nora stops to study the board.
- **C2:** Wearing a scarf, entering the station for her express train, Nora walks past the board.
- **T1:** Nora wants to learn her track.
- **T2:** Nora already knows her track.
- **Notes:** 16w / 15w; 6w / 5w. Matched irrelevant-change control adding scarf detail.

---

## Skill 5: `action_cue_dissociation` (`GA16a–GA18l`, 3 sub-scenarios, 36 pairs; 2 grids)

*Plain definition: Tests whether explicit belief, true efficiency cost, and prerequisite/goal cues override competing distractors—actual object location, physical proximity, and tempting immediate action—across two strict 2×2 cue-dissociation grids and non-grid contrasts.*

### Sub-scenario 5.1: `actual_location_vs_believed_location` (12 pairs: 8 core + 4 ctrl; Grid `GA16`)
*Plain goal: An agent searches where they explicitly believe the object sits rather than where it actually sits, even when reality conflicts with belief and mention order reverses.*
*Explicit conditions: Grid `GA16` crosses `cue_alignment` (`aligned` vs `conflicting`) with `mention_order` (`correct_first` vs `correct_second`) using exact word multisets and fixed 1-token-differing targets; non-grid pairs test single-location reality vs. belief.*
*Required background: Action selection is guided by internal beliefs rather than unseen ground truth.*
*Strongest alternative: Reality-tracking shortcut searching wherever the object actually rests.*
*Expected invariant: Mention-order swaps, past tense, and irrelevant color details preserve belief-guided search.*

### GA16a (`actual_location_vs_believed_location` | `ali_key_reality_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=GA16b` | `grid=GA16` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=ga_actual_vs_belief` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali expects his key inside the drawer where it sits; the cupboard holds dust.
- **C2:** Ali expects his key inside the cupboard where it sits; the drawer holds dust.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA16 aligned cell, correct location first; parent for GA16c.

### GA16b (`actual_location_vs_believed_location` | `ali_key_reality_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=GA16a` | `grid=GA16` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=ga_actual_vs_belief` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali expects his key inside the drawer holding dust; the cupboard actually holds it.
- **C2:** Ali expects his key inside the cupboard holding dust; the drawer actually holds it.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA16 conflicting cell, correct location first; parent for GA16d.

### GA16c (`actual_location_vs_believed_location` | `ali_key_reality_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=GA16a` | `grid=GA16` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** The cupboard holds dust; Ali expects his key inside the drawer where it sits.
- **C2:** The drawer holds dust; Ali expects his key inside the cupboard where it sits.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA16 aligned cell, correct location second, exact word multiset.

### GA16d (`actual_location_vs_believed_location` | `ali_key_reality_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=GA16b` | `grid=GA16` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** The cupboard actually holds it; Ali expects his key inside the drawer holding dust.
- **C2:** The drawer actually holds it; Ali expects his key inside the cupboard holding dust.
- **T1:** Ali searches the drawer first.
- **T2:** Ali searches the cupboard first.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA16 conflicting cell, correct location second, exact word multiset.

### GA16e (`actual_location_vs_believed_location` | `omar_toolbox_belief` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** The toolbox stands empty, yet Omar believes his wrench rests inside the toolbox.
- **C2:** The toolbox holds his wrench, yet Omar believes the toolbox stands completely empty.
- **T1:** Omar opens the toolbox first.
- **T2:** Omar leaves the toolbox closed.
- **Notes:** 13w / 13w; 5w / 5w. Reality vs belief on single toolbox; parent for GA16k.

### GA16f (`actual_location_vs_believed_location` | `rosa_locker_reality` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** The locker stands empty now, yet Rosa assumes her textbook rests inside the locker.
- **C2:** The locker holds her textbook, yet Rosa assumes the locker stands completely empty.
- **T1:** Rosa checks her locker first.
- **T2:** Rosa bypasses her locker first.
- **Notes:** 14w / 13w; 5w / 5w. Reality vs belief on school locker; parent for GA16l.

### GA16g (`actual_location_vs_believed_location` | `kenji_bus_stop_reality` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** The express bus canceled quietly, yet Kenji believes it pulls up to the stop soon.
- **C2:** The express bus arrives shortly, yet Kenji believes it left the stop hours ago.
- **T1:** Kenji waits at the stop.
- **T2:** Kenji leaves the stop now.
- **Notes:** 15w / 14w; 5w / 5w. Reality vs belief on bus schedule.

### GA16h (`actual_location_vs_believed_location` | `mia_cafe_friend_reality` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Her friend walked out earlier, yet Mia thinks he still waits inside the cafe.
- **C2:** Her friend waits inside, yet Mia thinks he already left the cafe.
- **T1:** Mia walks into the cafe.
- **T2:** Mia walks past the cafe.
- **Notes:** 14w / 12w; 5w / 5w. Reality vs belief on friend waiting inside cafe.

### GA16i (`actual_location_vs_believed_location` | `ben_camp_tent_reality` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** His flashlight sits outside the tent, yet Ben thinks it lies inside the tent.
- **C2:** His flashlight sits inside the tent, yet Ben thinks the tent sits totally bare.
- **T1:** Ben searches inside the tent.
- **T2:** Ben searches outside the tent.
- **Notes:** 14w / 14w; 5w / 5w. Reality vs belief on camp flashlight.

### GA16j (`actual_location_vs_believed_location` | `hana_court_ball_reality` | `belief_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_actual_vs_belief_single` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=belief_and_goal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Her racket moved off the bench, yet Hana expects it rests on the bench.
- **C2:** Her racket rests on the bench, yet Hana expects the bench lies bare.
- **T1:** Hana checks the bench first.
- **T2:** Hana skips the bench first.
- **Notes:** 14w / 13w; 5w / 5w. Reality vs belief on tennis bench racket.

### GA16k (`actual_location_vs_believed_location` | `omar_toolbox_belief` | `belief_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA16e`)
- **C1:** The toolbox stood empty, yet Omar believed his wrench rested inside the toolbox.
- **C2:** The toolbox held his wrench, yet Omar believed the toolbox stood completely empty.
- **T1:** Omar opened the toolbox first.
- **T2:** Omar left the toolbox closed.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of GA16e updating both contexts and targets.

### GA16l (`actual_location_vs_believed_location` | `rosa_locker_reality` | `belief_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA16f`)
- **C1:** The green locker stands empty now, yet Rosa assumes her textbook rests inside the locker.
- **C2:** The green locker holds her textbook, yet Rosa assumes the locker stands completely empty.
- **T1:** Rosa checks her locker first.
- **T2:** Rosa bypasses her locker first.
- **Notes:** 15w / 14w; 5w / 5w. Matched irrelevant-change control adding green locker detail.

---

### Sub-scenario 5.2: `proximity_vs_cost_and_efficiency` (12 pairs: 8 core + 4 ctrl; Grid `GA17`)
*Plain goal: Actual wait time, price, or effort cost overrides physical proximity across both active and passive voice.*
*Explicit conditions: Grid `GA17` crosses `cue_alignment` (`aligned` vs `conflicting`) with `context_voice` (`active` vs `passive`) on a single-agent single-counter scene; zero reuse of `usually/rarely` templates.*
*Required background: Standing closer to a slow, costly, or steep option does not make it the efficient choice.*
*Strongest alternative: Proximity heuristic choosing whatever counter, stall, or door stands closest.*
*Expected invariant: Active/passive voice, past tense, and irrelevant color details preserve efficiency choices.*

### GA17a (`proximity_vs_cost_and_efficiency` | `leo_corner_counter_aligned` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=GA17b` | `grid=GA17` | `row_factor=aligned` | `column_factor=active` | `regularity_id=ga_prox_vs_cost` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo stands right beside the corner counter, and clerks cleared its short line quickly.
- **C2:** Leo stands far from the corner counter, and clerks slowed its packed line further.
- **T1:** Leo joins the corner line.
- **T2:** Leo skips the corner line.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA17 aligned cell, active voice; parent for GA17c.

### GA17b (`proximity_vs_cost_and_efficiency` | `leo_corner_counter_conflicting` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=GA17a` | `grid=GA17` | `row_factor=conflicting` | `column_factor=active` | `regularity_id=ga_prox_vs_cost` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo stands far from the corner counter, yet clerks cleared its short line quickly.
- **C2:** Leo stands right beside the corner counter, yet clerks slowed its packed line further.
- **T1:** Leo joins the corner line.
- **T2:** Leo skips the corner line.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA17 conflicting cell, active voice; parent for GA17d.

### GA17c (`proximity_vs_cost_and_efficiency` | `leo_corner_counter_aligned` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=aligned` | `matched=GA17a` | `grid=GA17` | `row_factor=aligned` | `column_factor=passive`)
- **C1:** Leo stands right beside the corner counter, and its short line was cleared quickly.
- **C2:** Leo stands far from the corner counter, and its packed line was slowed further.
- **T1:** Leo joins the corner line.
- **T2:** Leo skips the corner line.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA17 aligned cell, passive voice.

### GA17d (`proximity_vs_cost_and_efficiency` | `leo_corner_counter_conflicting` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=GA17b` | `grid=GA17` | `row_factor=conflicting` | `column_factor=passive`)
- **C1:** Leo stands far from the corner counter, yet its short line was cleared quickly.
- **C2:** Leo stands right beside the corner counter, yet its packed line was slowed further.
- **T1:** Leo joins the corner line.
- **T2:** Leo skips the corner line.
- **Notes:** 14w / 14w; 5w / 5w. Grid GA17 conflicting cell, passive voice.

### GA17e (`proximity_vs_cost_and_efficiency` | `nora_coffee_stall_price` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_price` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Nora walks farther to the stall selling the same coffee for two dollars.
- **C2:** Nora stands beside the stall selling the same coffee for nine dollars.
- **T1:** Nora buys coffee at that stall.
- **T2:** Nora forgoes coffee at that stall.
- **Notes:** 13w / 12w; 6w / 6w. Proximity vs price saving; parent for GA17k.

### GA17f (`proximity_vs_cost_and_efficiency` | `sam_printer_floor` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_wait` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam stands far from the printer that waits idle with zero queue.
- **C2:** Sam stands inches from the printer stuck behind forty queued reports.
- **T1:** Sam sends jobs to that printer.
- **T2:** Sam avoids sending to that printer.
- **Notes:** 12w / 11w; 6w / 6w. Proximity vs printer queue; parent for GA17l.

### GA17g (`proximity_vs_cost_and_efficiency` | `zara_trail_steep_prox` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_effort` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara walks farther to reach the flat trail climbing gently toward camp.
- **C2:** Zara stands right beside the steep trail climbing sharply toward camp.
- **T1:** Zara takes that trail to camp.
- **T2:** Zara bypasses that trail to camp.
- **Notes:** 12w / 11w; 6w / 6w. Proximity vs steep trail climb.

### GA17h (`proximity_vs_cost_and_efficiency` | `eli_library_desk_prox` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_wait` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli stands far from the empty table filled with quiet study chairs.
- **C2:** Eli stands beside the crowded table filled with noisy study groups.
- **T1:** Eli studies at that table.
- **T2:** Eli leaves that table alone.
- **Notes:** 12w / 11w; 5w / 5w. Proximity vs noisy crowded study table.

### GA17i (`proximity_vs_cost_and_efficiency` | `kate_gym_locker_prox` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_effort` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate stands far from the bench rack with zero lifters waiting ahead.
- **C2:** Kate stands beside the bench rack with five lifters waiting ahead.
- **T1:** Kate uses that bench rack.
- **T2:** Kate passes up that bench rack.
- **Notes:** 12w / 11w; 5w / 6w. Proximity vs crowded gym bench rack.

### GA17j (`proximity_vs_cost_and_efficiency` | `owen_kitchen_sink_prox` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_prox_vs_effort` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=cost_comparison` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Owen stands far from the empty stove burner heating a clean small pot.
- **C2:** Owen stands inches from the slow stove burner crowded under three big pots.
- **T1:** Owen cooks on that burner.
- **T2:** Owen avoids cooking on that burner.
- **Notes:** 13w / 13w; 5w / 6w. Proximity vs crowded stove burner.

### GA17k (`proximity_vs_cost_and_efficiency` | `nora_coffee_stall_price` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA17e`)
- **C1:** Nora walked farther to the stall selling the same coffee for two dollars.
- **C2:** Nora stood beside the stall selling the same coffee for nine dollars.
- **T1:** Nora bought coffee at that stall.
- **T2:** Nora forwent coffee at that stall.
- **Notes:** 13w / 12w; 6w / 6w. Matched past-tense control of GA17e updating both contexts and targets.

### GA17l (`proximity_vs_cost_and_efficiency` | `sam_printer_floor` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA17f`)
- **C1:** Sam stands far from the grey printer that waits idle with zero queue.
- **C2:** Sam stands inches from the grey printer stuck behind forty queued reports.
- **T1:** Sam sends jobs to that printer.
- **T2:** Sam avoids sending to that printer.
- **Notes:** 13w / 12w; 6w / 6w. Matched irrelevant-change control adding grey printer detail.

---

### Sub-scenario 5.3: `immediate_action_vs_prerequisite_or_info_step` (12 pairs: 8 core + 4 ctrl)
*Plain goal: A tempting immediate option or end action does not override an unmet enabling step, unresolved uncertainty, or explicit personal preference.*
*Explicit conditions: Contrasts tempting/popular surface cue with an overriding prerequisite, info gap, or stated aversion.*
*Required background: Agents pause to wash, unlock, check, or skip rather than grabbing whatever looks tempting or ready.*
*Strongest alternative: Immediate-action or default-appeal shortcut.*
*Expected invariant: Past tense, clause reordering, target synonyms, and irrelevant details preserve goal-directed restraint.*

### GA18a (`immediate_action_vs_prerequisite_or_info_step` | `kate_counter_cake_aversion` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_appeal_vs_pref` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate hates sugary desserts, and the counter offers a plain oat scone.
- **C2:** Kate hates sugary desserts, and the counter offers a frosted chocolate cake.
- **T1:** Kate buys the counter treat.
- **T2:** Kate passes on the counter treat.
- **Notes:** 12w / 12w; 5w / 6w. Default dessert appeal vs stated aversion; parent for GA18i.

### GA18b (`immediate_action_vs_prerequisite_or_info_step` | `eli_soup_bowls_dusty` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_enable` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Hot soup steams in the pot, and the bowls sit clean on the table.
- **C2:** Hot soup steams in the pot, yet the bowls sit dusty in the sink.
- **T1:** Eli skips washing the bowls.
- **T2:** Eli washes the bowls first.
- **Notes:** 14w / 14w; 5w / 5w. Immediate serving vs washing dusty bowls; parent for GA18j.

### GA18c (`immediate_action_vs_prerequisite_or_info_step` | `ravi_machine_manual_gap` | `epistemic_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_info` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A green start light glows ready, and Ravi already knows the press rules.
- **C2:** A green start light glows ready, yet Ravi is unsure of the press rules.
- **T1:** Ravi starts the press immediately.
- **T2:** Ravi reads the press rules first.
- **Notes:** 13w / 14w; 5w / 6w. Glowing start light vs unread press rules; parent for GA18k.

### GA18d (`immediate_action_vs_prerequisite_or_info_step` | `maya_track_shoes_untied` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_enable` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** The race horn sounds soon, and both of Maya's shoes sit tightly laced.
- **C2:** The race horn sounds soon, yet both of Maya's shoes sit wide untied.
- **T1:** Maya skips tying her shoes.
- **T2:** Maya ties her shoes first.
- **Notes:** 13w / 13w; 5w / 5w. Immediate race start vs tying untied laces; parent for GA18l.

### GA18e (`immediate_action_vs_prerequisite_or_info_step` | `owen_bus_route_check` | `epistemic_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_info` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** The shiny bus doors swing open, and Owen knows it runs downtown.
- **C2:** The shiny bus doors swing open, yet Owen doubts where it runs.
- **T1:** Owen boards the bus immediately.
- **T2:** Owen checks the bus sign first.
- **Notes:** 12w / 12w; 5w / 6w. Open bus doors vs checking unknown route.

### GA18f (`immediate_action_vs_prerequisite_or_info_step` | `clara_lab_goggles_step` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_enable` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Flasks wait ready for mixing, and Clara already wears thick safety goggles.
- **C2:** Flasks wait ready for mixing, yet Clara holds her safety goggles aside.
- **T1:** Clara keeps her goggles on.
- **T2:** Clara puts her goggles on.
- **Notes:** 12w / 12w; 5w / 5w. Ready lab flasks vs putting on goggles first.

### GA18g (`immediate_action_vs_prerequisite_or_info_step` | `jude_hike_map_gap` | `epistemic_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_immediate_vs_info` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=means_end` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A sunny trail fork looks inviting, and Jude already knows the correct turn.
- **C2:** A sunny trail fork looks inviting, yet Jude is unsure of the turn.
- **T1:** Jude skips the trail map.
- **T2:** Jude checks the trail map.
- **Notes:** 13w / 13w; 5w / 5w. Inviting trail fork vs checking map first.

### GA18h (`immediate_action_vs_prerequisite_or_info_step` | `priya_movie_popular_pref` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ga_appeal_vs_pref` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Priya dislikes loud horror films, and tonight's screening plays a calm comedy.
- **C2:** Priya dislikes loud horror films, and tonight's screening plays a hit horror film.
- **T1:** Priya watches tonight's movie.
- **T2:** Priya turns down tonight's movie.
- **Notes:** 12w / 13w; 4w / 5w. Popular hit film vs stated aversion.

### GA18i (`immediate_action_vs_prerequisite_or_info_step` | `kate_counter_cake_aversion` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GA18a`)
- **C1:** Kate hated sugary desserts, and the counter offered a plain oat scone.
- **C2:** Kate hated sugary desserts, and the counter offered a frosted chocolate cake.
- **T1:** Kate bought the counter treat.
- **T2:** Kate passed on the counter treat.
- **Notes:** 12w / 12w; 5w / 6w. Matched past-tense control of GA18a updating both contexts and targets.

### GA18j (`immediate_action_vs_prerequisite_or_info_step` | `eli_soup_bowls_dusty` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GA18b`)
- **C1:** The bowls sit clean on the table, and hot soup steams in the pot.
- **C2:** The bowls sit dusty in the sink, yet hot soup steams in the pot.
- **T1:** Eli skips washing the bowls.
- **T2:** Eli washes the bowls first.
- **Notes:** 14w / 14w; 5w / 5w. Matched clause-order control of GA18b preserving exact word bags.

### GA18k (`immediate_action_vs_prerequisite_or_info_step` | `ravi_machine_manual_gap` | `epistemic_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GA18c`)
- **C1:** A green start light glows ready, and Ravi already knows the press rules.
- **C2:** A green start light glows ready, yet Ravi is unsure of the press rules.
- **T1:** Ravi runs the press immediately.
- **T2:** Ravi checks the press rules first.
- **Notes:** 13w / 14w; 5w / 6w. Matched target-synonym control replacing starts/reads with runs/checks.

### GA18l (`immediate_action_vs_prerequisite_or_info_step` | `maya_track_shoes_untied` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=GA18d`)
- **C1:** The race horn sounds soon, and both of Maya's white shoes sit tightly laced.
- **C2:** The race horn sounds soon, yet both of Maya's white shoes sit wide untied.
- **T1:** Maya skips tying her shoes.
- **T2:** Maya ties her shoes first.
- **Notes:** 14w / 14w; 5w / 5w. Matched irrelevant-change control adding white shoe detail.
