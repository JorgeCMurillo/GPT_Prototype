# Agent properties (combined release)

Compiled release `agent_properties_v0_1` containing **1054 pairs** across **6 families**, **26 skills**, **107 sub-scenarios**, and **706 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `perception` | `visual_access_and_obstruction` | 5 | 30 | 45 (30 + 15) | 4.17% |
| `perception` | `auditory_access_and_distance` | 4 | 24 | 38 (24 + 14) | 4.17% |
| `perception` | `contact_and_chemical_senses` | 4 | 23 | 38 (23 + 15) | 4.17% |
| `perception` | `perception_cue_dissociation` | 4 | 30 | 44 (30 + 14) | 4.17% |
| `knowledge_and_belief` | `epistemic_access_and_ignorance` | 4 | 26 | 40 (26 + 14) | 4.17% |
| `knowledge_and_belief` | `belief_persistence_and_false_belief` | 4 | 26 | 40 (26 + 14) | 4.17% |
| `knowledge_and_belief` | `belief_revision_from_evidence` | 4 | 26 | 40 (26 + 14) | 4.17% |
| `knowledge_and_belief` | `belief_cue_dissociation` | 3 | 26 | 42 (26 + 16) | 4.17% |
| `needs_and_preferences` | `bodily_states_to_desire` | 7 | 35 | 49 (35 + 14) | 3.33% |
| `needs_and_preferences` | `consumption_and_satiation` | 7 | 36 | 50 (36 + 14) | 3.33% |
| `needs_and_preferences` | `situational_desirability` | 4 | 31 | 41 (31 + 10) | 3.33% |
| `needs_and_preferences` | `personal_preferences` | 4 | 24 | 36 (24 + 12) | 3.33% |
| `needs_and_preferences` | `needs_cue_dissociation` | 3 | 25 | 36 (25 + 11) | 3.33% |
| `capability_and_constraints` | `physical_reach_strength_and_mobility` | 5 | 30 | 45 (30 + 15) | 4.17% |
| `capability_and_constraints` | `learned_skills_and_task_match` | 5 | 30 | 45 (30 + 15) | 4.17% |
| `capability_and_constraints` | `tools_and_enabling_resources` | 5 | 30 | 45 (30 + 15) | 4.17% |
| `capability_and_constraints` | `capability_cue_dissociation` | 4 | 30 | 44 (30 + 14) | 4.17% |
| `goal_directed_action` | `belief_guided_search` | 4 | 24 | 36 (24 + 12) | 3.33% |
| `goal_directed_action` | `choice_approach_and_avoidance` | 4 | 24 | 36 (24 + 12) | 3.33% |
| `goal_directed_action` | `effort_efficiency_and_cost_minimization` | 4 | 24 | 36 (24 + 12) | 3.33% |
| `goal_directed_action` | `enabling_actions_and_info_seeking` | 3 | 24 | 36 (24 + 12) | 3.33% |
| `goal_directed_action` | `action_cue_dissociation` | 3 | 24 | 36 (24 + 12) | 3.33% |
| `emotion_and_appraisal` | `goal_outcome_and_blocked_progress` | 3 | 24 | 36 (24 + 12) | 4.17% |
| `emotion_and_appraisal` | `expectation_and_surprise` | 3 | 24 | 36 (24 + 12) | 4.17% |
| `emotion_and_appraisal` | `threat_fear_and_relief` | 4 | 32 | 48 (32 + 16) | 4.17% |
| `emotion_and_appraisal` | `emotion_cue_dissociation` | 3 | 24 | 36 (24 + 12) | 4.17% |

## Family: `perception` (107 scenes, 165 pairs)

### PC01a (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `hall_desk_door_open_vs_closed` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05a`)

**Context1:** Across the hall, Nora faces a lit desk in a room with the door open.

**Context2:** Across the hall, Nora faces a lit desk in a room with the door closed.

**Target1:** Nora can see the desk.

**Target2:** Nora cannot see the desk.

Review: 15w / 15w; 5w / 5w. Room door open vs closed across the hall from Nora; parent for irrelevant_change PC01d and forward match for PC05a.

### PC01b (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `table_mug_wall_behind_vs_between` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya faces a mug on a table. A tall wall stands behind the table.

**Context2:** Maya faces a mug on a table. A tall wall stands between Maya and the table.

**Target1:** Maya can see the mug.

**Target2:** Maya cannot see the mug.

Review: 14w / 16w; 5w / 5w. Single-agent spatial obstruction with a tall wall behind vs between Maya and the table; parent for synonym_predicate PC01c.

### PC01c (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `table_mug_wall_behind_vs_between` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC01b` | parent=`PC01b`)

**Context1:** Maya faces a mug on a table. A tall wall rises behind the table.

**Context2:** Maya faces a mug on a table. A tall wall rises between Maya and the table.

**Target1:** Maya can see the mug.

**Target2:** Maya cannot see the mug.

Review: 14w / 16w; 5w / 5w. Matched synonym-predicate control of PC01b replacing stands with rises.

### PC01d (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `hall_desk_door_open_vs_closed` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC01a` | parent=`PC01a`)

**Context1:** Across the hall, Nora wears earplugs and faces a lit desk in a room with the door open.

**Context2:** Across the hall, Nora wears earplugs and faces a lit desk in a room with the door closed.

**Target1:** Nora can see the desk.

**Target2:** Nora cannot see the desk.

Review: 18w / 18w; 5w / 5w. Matched operational-invariance control adding earplugs (auditory barrier) that should leave visual access unchanged.

### PC01e (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `bench_clock_large_box_behind_vs_between` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/17, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05f`)

**Context1:** Jude faces a small clock on a bench. A large box sits behind the clock.

**Context2:** Jude faces a small clock on a bench. A large box sits between Jude and the clock.

**Target1:** Jude can see the clock.

**Target2:** Jude cannot see the clock.

Review: 15w / 17w; 5w / 5w. Single-agent obstruction with a large box behind vs between Jude and a small clock; forward match for PC05f.

### PC01f (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `stage_curtain_open_vs_drawn` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara faces a lit stage with the thick velvet curtain open.

**Context2:** Clara faces a lit stage with the thick velvet curtain drawn.

**Target1:** Clara can see the stage.

**Target2:** Clara cannot see the stage.

Review: 11w / 11w; 5w / 5w. Thick velvet curtain open vs drawn in front of a lit stage.

### PC01g (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `cabinet_cup_door_open_vs_shut` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben faces a wood cabinet with its door open to a bowl.

**Context2:** Ben faces a wood cabinet with its door shut over a bowl.

**Target1:** Ben can see the bowl.

**Target2:** Ben cannot see the bowl.

Review: 12w / 12w; 5w / 5w. Solid wood cabinet door open vs shut over a bowl.

### PC01h (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `yard_lamps_wall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya faces the yard: the red lamp stands on the lawn and the blue lamp stands behind a wall.

**Context2:** Maya faces the yard: the blue lamp stands on the lawn and the red lamp stands behind a wall.

**Target1:** Maya can see the red lamp.

**Target2:** Maya can see the blue lamp.

Review: 19w / 19w; 6w / 6w. Exact word-bag binding control swapping which lamp sits behind an opaque wall; parent for mention_order PC01i.

### PC01i (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `yard_lamps_wall_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`outdoor_nature` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC01h` | parent=`PC01h`)

**Context1:** Maya faces the yard: the blue lamp stands behind a wall and the red lamp stands on the lawn.

**Context2:** Maya faces the yard: the red lamp stands behind a wall and the blue lamp stands on the lawn.

**Target1:** Maya can see the red lamp.

**Target2:** Maya can see the blue lamp.

Review: 19w / 19w; 6w / 6w. Matched mention-order control of PC01h preserving exact context word bags.

### PC02a (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `chalkboard_facing_vs_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/10, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05e`)

**Context1:** In a bright room, Owen faces the chalkboard.

**Context2:** In a bright room, Owen faces away from the chalkboard.

**Target1:** Owen can see the chalkboard now.

**Target2:** Owen cannot see the chalkboard now.

Review: 8w / 10w; 6w / 6w. Classroom orientation contrast facing toward vs away from the chalkboard; parent for target_synonym PC02c and forward match for PC05e.

### PC02b (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `platform_board_facing_vs_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On a sunlit platform, Priya faces the schedule board.

**Context2:** On a sunlit platform, Priya faces away from the schedule board.

**Target1:** Priya can see the board now.

**Target2:** Priya cannot see the board now.

Review: 9w / 11w; 6w / 6w. Transit-platform orientation contrast facing toward vs away from a schedule board; zero context negation, parent for target_form=negated PC02h.

### PC02c (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `chalkboard_facing_vs_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/10, T:7/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC02a` | parent=`PC02a`)

**Context1:** In a bright room, Owen faces the chalkboard.

**Context2:** In a bright room, Owen faces away from the chalkboard.

**Target1:** The chalkboard is in Owen's view now.

**Target2:** The chalkboard is out of Owen's view now.

Review: 8w / 10w; 7w / 8w. Matched target-synonym control of PC02a using negation-free targets.

### PC02d (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `gallery_painting_facing_vs_back` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/12, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a lit gallery, Amina looks straight at the painting.

**Context2:** In a lit gallery, Amina stands with her back to the painting.

**Target1:** Amina can see the painting.

**Target2:** Amina cannot see the painting.

Review: 10w / 12w; 5w / 5w. Gallery orientation contrast looking straight at vs standing with back to a painting.

### PC02e (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `study_calendar_facing_vs_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At his desk, Ravi looks straight ahead toward the wall calendar.

**Context2:** At his desk, Ravi looks straight away from the wall calendar.

**Target1:** Ravi can see the calendar.

**Target2:** Ravi cannot see the calendar.

Review: 11w / 11w; 5w / 5w. Desk orientation contrast looking toward vs away from a wall calendar.

### PC02f (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `street_sign_ahead_vs_behind` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji walks with a lit store sign ahead of him.

**Context2:** Kenji walks with a lit store sign behind him.

**Target1:** Kenji can see the sign.

**Target2:** Kenji cannot see the sign.

Review: 10w / 9w; 5w / 5w. Walking orientation contrast with a lit store sign ahead vs behind.

### PC02g (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `room_posters_ahead_vs_behind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`school_study` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a bright room, Zara faces the gold poster while the silver poster hangs behind her.

**Context2:** In a bright room, Zara faces the silver poster while the gold poster hangs behind her.

**Target1:** Zara can see the gold poster.

**Target2:** Zara can see the silver poster.

Review: 16w / 16w; 6w / 6w. Exact word-bag binding control swapping which poster hangs ahead vs behind; parent for target_polarity PC02i.

### PC02h (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `platform_board_facing_vs_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/11, T:8/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC02b` | parent=`PC02b`)

**Context1:** On a sunlit platform, Priya faces the schedule board.

**Context2:** On a sunlit platform, Priya faces away from the schedule board.

**Target1:** The board is not out of Priya's view.

**Target2:** The board is not in Priya's view.

Review: 9w / 11w; 8w / 7w. Matched negated-target control of PC02b with zero negation in either context.

### PC02i (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `room_posters_ahead_vs_behind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`school_study` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC02g` | parent=`PC02g`)

**Context1:** In a bright room, Zara faces the gold poster while the silver poster hangs behind her.

**Context2:** In a bright room, Zara faces the silver poster while the gold poster hangs behind her.

**Target1:** Zara cannot see the silver poster.

**Target2:** Zara cannot see the gold poster.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity control of PC02g querying the unseen poster behind Zara.

### PC03a (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `cafe_menu_eyes_open_vs_shut` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a bright cafe, Eli faces the menu board with his eyes wide open.

**Context2:** In a bright cafe, Eli faces the menu board with his eyes tightly shut.

**Target1:** Eli can see the menu board.

**Target2:** Eli cannot see the menu board.

Review: 14w / 14w; 6w / 6w. Eyes wide open vs tightly shut facing a lit menu board; zero context negation, parent for target_form=negated PC03c.

### PC03b (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05d`)

**Context1:** In a sunny park, Hana faces a banner with her eyes uncovered.

**Context2:** In a sunny park, Hana faces a banner with her eyes blindfolded.

**Target1:** Hana can see the banner.

**Target2:** Hana cannot see the banner.

Review: 12w / 12w; 5w / 5w. Uncovered vs blindfolded eyes facing a banner; parent for past-tense PC03h and forward match for PC05d.

### PC03c (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `cafe_menu_eyes_open_vs_shut` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`target_form` | target_form=`negated` | setting=`shop_cafe` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC03a` | parent=`PC03a`)

**Context1:** In a bright cafe, Eli faces the menu board with his eyes wide open.

**Context2:** In a bright cafe, Eli faces the menu board with his eyes tightly shut.

**Target1:** The menu board is not hidden from Eli.

**Target2:** The menu board is not visible to Eli.

Review: 14w / 14w; 8w / 8w. Matched negated-target control of PC03a with zero negation in either context.

### PC03d (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `bedroom_clock_mask_up_vs_over_eyes` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a sunlit room, Rosa faces the wall clock with her sleep mask pushed up.

**Context2:** In a sunlit room, Rosa faces the wall clock with her sleep mask over her eyes.

**Target1:** Rosa can see the clock.

**Target2:** Rosa cannot see the clock.

Review: 15w / 16w; 5w / 5w. Sleep mask pushed up vs pulled over eyes facing a wall clock.

### PC03e (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `yard_fence_hands_down_vs_over_eyes` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing a fence outside, Ali keeps both hands at his sides.

**Context2:** Facing a fence outside, Ali presses both palms tightly over his eyes.

**Target1:** Ali can see the fence.

**Target2:** Ali cannot see the fence.

Review: 11w / 12w; 5w / 5w. Hands at sides vs palms pressed tightly over eyes facing a fence.

### PC03f (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `court_scoreboard_cap_up_vs_down` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/12, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing the scoreboard, Omar wears his wool cap pushed back.

**Context2:** Facing the scoreboard, Omar pulls his wool cap down over his eyes.

**Target1:** Omar can see the scoreboard.

**Target2:** Omar cannot see the scoreboard.

Review: 10w / 12w; 5w / 5w. Wool cap pushed back vs pulled down over eyes.

### PC03g (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `map_two_agents_open_vs_blindfold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`school_study` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Facing a bright map, Kate has uncovered eyes while Leo wears a thick blindfold.

**Context2:** Facing a bright map, Leo has uncovered eyes while Kate wears a thick blindfold.

**Target1:** Kate can see the map.

**Target2:** Leo can see the map.

Review: 14w / 14w; 5w / 5w. Exact word-bag two-agent binding control swapping uncovered eyes vs thick blindfold; parent for target_polarity PC03i.

### PC03h (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC03b` | parent=`PC03b`)

**Context1:** In a sunny park, Hana faced a banner with her eyes uncovered.

**Context2:** In a sunny park, Hana faced a banner with her eyes blindfolded.

**Target1:** Hana could see the banner.

**Target2:** Hana could not see the banner.

Review: 12w / 12w; 5w / 6w. Matched past-tense control of PC03b.

### PC03i (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `map_two_agents_open_vs_blindfold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`school_study` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC03g` | parent=`PC03g`)

**Context1:** Facing a bright map, Kate has uncovered eyes while Leo wears a thick blindfold.

**Context2:** Facing a bright map, Leo has uncovered eyes while Kate wears a thick blindfold.

**Target1:** Leo cannot see the map.

**Target2:** Kate cannot see the map.

Review: 14w / 14w; 5w / 5w. Matched converse-polarity control of PC03g querying the blindfolded agent.

### PC04a (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `studio_painting_lit_vs_pitch_dark` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05b`)

**Context1:** Sam faces a painting inside a windowless studio under bright ceiling lights.

**Context2:** Sam faces a painting inside a windowless studio in complete darkness.

**Target1:** Sam can see the painting.

**Target2:** Sam cannot see the painting.

Review: 12w / 11w; 5w / 5w. Windowless studio under bright ceiling lights vs complete darkness; parent for past-tense PC04c and forward match for PC05b.

### PC04b (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `attic_map_lamp_on_vs_off` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a windowless attic, Rosa holds a paper map under a lit lamp.

**Context2:** In a windowless attic, Rosa holds a paper map after the lamp dies.

**Target1:** Rosa can see the map.

**Target2:** Rosa cannot see the map.

Review: 13w / 13w; 5w / 5w. Windowless attic map under a lit lamp vs after the sole lamp dies.

### PC04c (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `studio_painting_lit_vs_pitch_dark` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC04a` | parent=`PC04a`)

**Context1:** Sam faced a painting inside a windowless studio under bright ceiling lights.

**Context2:** Sam faced a painting inside a windowless studio in complete darkness.

**Target1:** Sam could see the painting.

**Target2:** Sam could not see the painting.

Review: 12w / 11w; 5w / 6w. Matched past-tense control of PC04a.

### PC04d (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `cellar_flashlight_on_vs_off` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a dark windowless cellar, Nora turns a bright flashlight on toward the stairs.

**Context2:** In a dark windowless cellar, Nora turns her sole flashlight off near the stairs.

**Target1:** Nora can see the stairs.

**Target2:** Nora cannot see the stairs.

Review: 14w / 14w; 5w / 5w. Windowless cellar with flashlight turned on vs off; parent for passive PC04h.

### PC04e (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `closet_bulb_lit_vs_out` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Inside a windowless closet, Jude faces the coat rack beneath a glowing bulb.

**Context2:** Inside a windowless closet, Jude faces the coat rack beneath a dead bulb.

**Target1:** Jude can see the rack.

**Target2:** Jude cannot see the rack.

Review: 13w / 13w; 5w / 5w. Windowless closet beneath a glowing bulb vs a dead bulb.

### PC04f (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `tent_lantern_lit_vs_dark` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Inside a zipped opaque tent at night, Mia faces her pack beside a lit lantern.

**Context2:** Inside a zipped opaque tent at night, Mia faces her pack beside an unlit lantern.

**Target1:** Mia can see the pack.

**Target2:** Mia cannot see the pack.

Review: 15w / 15w; 5w / 5w. Zipped opaque tent at night beside a lit vs unlit lantern.

### PC04g (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `booths_lit_vs_dark_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing two windowless booths, Eli finds the left booth lit and the right booth dark.

**Context2:** Facing two windowless booths, Eli finds the right booth lit and the left booth dark.

**Target1:** Eli can see inside the left booth.

**Target2:** Eli can see inside the right booth.

Review: 15w / 15w; 7w / 7w. Exact word-bag binding control swapping which windowless booth is lit vs dark; parent for mention_order PC04i.

### PC04h (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `cellar_flashlight_on_vs_off` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC04d` | parent=`PC04d`)

**Context1:** In a dark windowless cellar, a bright flashlight is turned on toward the stairs by Nora.

**Context2:** In a dark windowless cellar, her sole flashlight is turned off near the stairs by Nora.

**Target1:** Nora can see the stairs.

**Target2:** Nora cannot see the stairs.

Review: 16w / 16w; 5w / 5w. Matched passive-voice control of PC04d on a natural transitive clause.

### PC04i (skill=`visual_access_and_obstruction` | sub=`illumination_and_darkness` | `booths_lit_vs_dark_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC04g` | parent=`PC04g`)

**Context1:** Facing two windowless booths, Eli finds the right booth dark and the left booth lit.

**Context2:** Facing two windowless booths, Eli finds the left booth dark and the right booth lit.

**Target1:** Eli can see inside the left booth.

**Target2:** Eli can see inside the right booth.

Review: 15w / 15w; 7w / 7w. Matched mention-order control of PC04g preserving exact context word bags.

### PC05a (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `hall_door_reverse_diagnosis` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC01a`)

**Context1:** Alone in the hall, Nora names a new book on the lit desk in the next room.

**Context2:** Alone in the hall, Nora cannot tell what sits on the lit desk in the next room.

**Target1:** The room door is open.

**Target2:** The room door is closed.

Review: 17w / 17w; 5w / 5w. Constrained reverse diagnosis of door state from Nora's unaided report; cross-direction match for PC01a and parent for synonym_predicate PC05c.

### PC05b (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `studio_lighting_reverse_diagnosis` | design=`outcome_swap__lighting_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC04a`)

**Context1:** Facing a new painting in the windowless studio, Sam names its bright colors.

**Context2:** Facing a new painting in the windowless studio, Sam cannot make out any colors.

**Target1:** The ceiling lights are on.

**Target2:** The ceiling lights are off.

Review: 13w / 14w; 5w / 5w. Constrained reverse diagnosis of studio lighting from Sam's unaided color report; cross-direction match for PC04a and parent for target_synonym PC05h.

### PC05c (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `hall_door_reverse_diagnosis` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC05a` | parent=`PC05a`)

**Context1:** Alone in the hall, Nora describes a new book on the lit desk in the next room.

**Context2:** Alone in the hall, Nora cannot identify what sits on the lit desk in the next room.

**Target1:** The room door is open.

**Target2:** The room door is closed.

Review: 17w / 17w; 5w / 5w. Matched synonym-predicate control of PC05a replacing names/tell with describes/identify.

### PC05d (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `park_banner_blindfold_reverse` | design=`outcome_swap__organ_state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC03b`)

**Context1:** Facing a new banner in the sunny park, Hana reads its bold blue color.

**Context2:** Facing a new banner in the sunny park, Hana cannot tell its color.

**Target1:** Hana's eyes are uncovered.

**Target2:** Hana wears a thick blindfold.

Review: 14w / 13w; 4w / 5w. Constrained reverse diagnosis of blindfold state from color reading; cross-direction match for PC03b.

### PC05e (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `chalkboard_facing_reverse` | design=`outcome_swap__orientation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC02a`)

**Context1:** In the bright room, Owen copies the new sketch on the chalkboard.

**Context2:** In the bright room, Owen cannot tell what is on the chalkboard.

**Target1:** Owen faces toward the chalkboard.

**Target2:** Owen faces away from the chalkboard.

Review: 12w / 12w; 5w / 6w. Constrained reverse diagnosis of gaze orientation from copying a new sketch; cross-direction match for PC02a.

### PC05f (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `bench_clock_box_reverse` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC01e`)

**Context1:** Facing the lit bench, Jude reads the exact time on the silent clock.

**Context2:** Facing the lit bench, Jude cannot read the time on the silent clock.

**Target1:** The large box sits behind the clock.

**Target2:** The large box sits before the clock.

Review: 13w / 13w; 7w / 7w. Constrained reverse diagnosis of box placement from reading a silent clock; cross-direction match for PC01e.

### PC05g (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `closets_light_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Facing separate windowless closets, Maya names the coat inside while Sam cannot tell what is inside.

**Context2:** Facing separate windowless closets, Sam names the coat inside while Maya cannot tell what is inside.

**Target1:** Maya's closet light is on.

**Target2:** Sam's closet light is on.

Review: 16w / 16w; 5w / 5w. Exact word-bag two-agent reverse swap diagnosing whose closet light is on; parent for mention_order PC05i.

### PC05h (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `studio_lighting_reverse_diagnosis` | design=`outcome_swap__lighting_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC05b` | parent=`PC05b`)

**Context1:** Facing a new painting in the windowless studio, Sam names its bright colors.

**Context2:** Facing a new painting in the windowless studio, Sam cannot make out any colors.

**Target1:** The studio ceiling lamps are lit.

**Target2:** The studio ceiling lamps are dark.

Review: 13w / 14w; 6w / 6w. Matched target-synonym control of PC05b using lit vs dark.

### PC05i (skill=`visual_access_and_obstruction` | sub=`reverse_visual_access_diagnosis` | `closets_light_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`perc_illumination_darkness` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC05g` | parent=`PC05g`)

**Context1:** Facing separate windowless closets, Sam cannot tell what is inside while Maya names the coat inside.

**Context2:** Facing separate windowless closets, Maya cannot tell what is inside while Sam names the coat inside.

**Target1:** Maya's closet light is on.

**Target2:** Sam's closet light is on.

Review: 16w / 16w; 5w / 5w. Matched mention-order control of PC05g preserving exact context word bags.

### PC06a (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `kitchen_timer_ringing_vs_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet kitchen, Clara sits beside a ringing timer.

**Context2:** In a quiet kitchen, Clara sits beside a silent timer.

**Target1:** Clara can hear the timer.

**Target2:** Clara cannot hear the timer.

Review: 10w / 10w; 5w / 5w. Quiet kitchen contrast between a ringing vs silent timer; parent for irrelevant_change PC06c.

### PC06b (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `office_speaker_music_on_vs_muted` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC09a`)

**Context1:** In a quiet office, Omar sits beside a speaker with music on.

**Context2:** In a quiet office, Omar sits beside a speaker with music muted.

**Target1:** Omar can hear the music.

**Target2:** Omar cannot hear the music.

Review: 12w / 12w; 5w / 5w. Quiet office contrast between a speaker with music on vs muted; forward match for PC09a.

### PC06c (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `kitchen_timer_ringing_vs_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC06a` | parent=`PC06a`)

**Context1:** In a quiet kitchen, Clara wears a blindfold beside a ringing timer.

**Context2:** In a quiet kitchen, Clara wears a blindfold beside a silent timer.

**Target1:** Clara can hear the timer.

**Target2:** Clara cannot hear the timer.

Review: 12w / 12w; 5w / 5w. Matched operational-invariance control adding a visual barrier (blindfold) that should leave hearing unchanged.

### PC06d (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `desk_alarm_buzzing_vs_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet bedroom, Mia sits beside a buzzing alarm clock.

**Context2:** In a quiet bedroom, Mia sits beside an alarm clock switched off.

**Target1:** Mia can hear the alarm.

**Target2:** Mia cannot hear the alarm.

Review: 11w / 12w; 5w / 5w. Alarm clock buzzing vs switched off; zero context negation, parent for target_form=negated PC06h.

### PC06e (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `stove_kettle_whistling_vs_quiet` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Beside the stove, a cook stands next to a kettle whistling sharply.

**Context2:** Beside the stove, a cook stands next to a kettle sitting quiet.

**Target1:** The cook can hear the kettle.

**Target2:** The cook cannot hear the kettle.

Review: 12w / 12w; 6w / 6w. Whistling vs quiet stovetop kettle beside a cook.

### PC06f (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `porch_chimes_clinking_vs_still` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On a quiet porch, Rosa sits beneath wind chimes clinking in the breeze.

**Context2:** On a quiet porch, Rosa sits beneath wind chimes hanging completely still.

**Target1:** Rosa can hear the chimes.

**Target2:** Rosa cannot hear the chimes.

Review: 13w / 12w; 5w / 5w. Wind chimes clinking in breeze vs hanging completely still.

### PC06g (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `two_timers_ringing_vs_silent_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet kitchen, the left timer is ringing and the right timer is silent beside Eli.

**Context2:** In a quiet kitchen, the right timer is ringing and the left timer is silent beside Eli.

**Target1:** Eli can hear the left timer.

**Target2:** Eli can hear the right timer.

Review: 17w / 17w; 6w / 6w. Exact word-bag binding control swapping ringing vs silent timers; parent for target_polarity PC06i.

### PC06h (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `desk_alarm_buzzing_vs_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC06d` | parent=`PC06d`)

**Context1:** In a quiet bedroom, Mia sits beside a buzzing alarm clock.

**Context2:** In a quiet bedroom, Mia sits beside an alarm clock switched off.

**Target1:** The alarm is not silent to Mia.

**Target2:** The alarm is not audible to Mia.

Review: 11w / 12w; 7w / 7w. Matched negated-target control of PC06d with zero negation in either context.

### PC06i (skill=`auditory_access_and_distance` | sub=`sound_signal_availability` | `two_timers_ringing_vs_silent_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC06g` | parent=`PC06g`)

**Context1:** In a quiet kitchen, the left timer is ringing and the right timer is silent beside Eli.

**Context2:** In a quiet kitchen, the right timer is ringing and the left timer is silent beside Eli.

**Target1:** Eli cannot hear the right timer.

**Target2:** Eli cannot hear the left timer.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity control of PC06g querying the silent timer.

### PC07a (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `next_room_heavy_door_open_vs_closed` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC09b`)

**Context1:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door open.

**Context2:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door closed.

**Target1:** Kate can hear the bell.

**Target2:** Kate cannot hear the bell.

Review: 16w / 16w; 5w / 5w. Heavy door open vs closed next to a faint chime; parent for target_synonym PC07f and forward match for PC09b.

### PC07b (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `kitchen_phone_blender_off_vs_roaring` | design=`masking_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC09e`)

**Context1:** A phone rings quietly across the kitchen while the blender sits idle beside Ravi.

**Context2:** A phone rings quietly across the kitchen while the blender roars loudly beside Ravi.

**Target1:** Ravi can hear the phone.

**Target2:** Ravi cannot hear the phone.

Review: 14w / 14w; 5w / 5w. Loud masking noise from a roaring blender drowning out a quiet phone ring; parent for synonym_predicate PC07h and forward match for PC09e.

### PC07c (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `pool_radio_above_vs_under_water` | design=`medium_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A radio plays at low volume by the pool while Ben floats above the water.

**Context2:** A radio plays at low volume by the pool while Ben dives under the water.

**Target1:** Ben can hear the radio.

**Target2:** Ben cannot hear the radio.

Review: 15w / 15w; 5w / 5w. Medium-barrier contrast floating above water vs submerged underwater; zero context negation, parent for target_form=negated PC07i.

### PC07d (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `chime_hands_sides_vs_fingers_in_ears` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A gentle chime rings nearby while Hana keeps her hands at her sides.

**Context2:** A gentle chime rings nearby while Hana plugs both ears with her fingers.

**Target1:** Hana can hear the chime.

**Target2:** Hana cannot hear the chime.

Review: 13w / 13w; 5w / 5w. Listener bodily blocking contrast keeping hands at sides vs plugging both ears with fingers.

### PC07e (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `knock_headphones_off_vs_blasting_music` | design=`masking_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC09d`)

**Context1:** A light knock sounds at the door while Zara wears headphones turned off.

**Context2:** A light knock sounds at the door while Zara wears headphones blasting music.

**Target1:** Zara can hear the knock.

**Target2:** Zara cannot hear the knock.

Review: 13w / 13w; 5w / 5w. Listener masking contrast wearing headphones turned off vs blasting music; parent for past-tense PC07j and forward match for PC09d.

### PC07f (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `next_room_heavy_door_open_vs_closed` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC07a` | parent=`PC07a`)

**Context1:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door open.

**Context2:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door closed.

**Target1:** The bell is audible to Kate.

**Target2:** The bell is inaudible to Kate.

Review: 16w / 16w; 6w / 6w. Matched target-synonym control of PC07a using audible vs inaudible.

### PC07g (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `chime_two_agents_headphones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beside a gentle chime, Owen wears headphones turned off and Priya wears headphones blasting music.

**Context2:** Beside a gentle chime, Priya wears headphones turned off and Owen wears headphones blasting music.

**Target1:** Owen can hear the chime.

**Target2:** Priya can hear the chime.

Review: 15w / 15w; 5w / 5w. Exact word-bag two-agent binding control swapping headphones turned off vs blasting music; parent for mention_order PC07k.

### PC07h (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `kitchen_phone_blender_off_vs_roaring` | design=`masking_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC07b` | parent=`PC07b`)

**Context1:** A phone rings quietly across the kitchen while the blender sits still beside Ravi.

**Context2:** A phone rings quietly across the kitchen while the blender whirs loudly beside Ravi.

**Target1:** Ravi can hear the phone.

**Target2:** Ravi cannot hear the phone.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate control of PC07b replacing idle/roars with still/whirs.

### PC07i (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `pool_radio_above_vs_under_water` | design=`medium_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_form` | target_form=`negated` | setting=`sport_recreation` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC07c` | parent=`PC07c`)

**Context1:** A radio plays at low volume by the pool while Ben floats above the water.

**Context2:** A radio plays at low volume by the pool while Ben dives under the water.

**Target1:** The radio is not blocked for Ben.

**Target2:** The radio is not audible to Ben.

Review: 15w / 15w; 7w / 7w. Matched negated-target control of PC07c with zero negation in either context.

### PC07j (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `knock_headphones_off_vs_blasting_music` | design=`masking_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC07e` | parent=`PC07e`)

**Context1:** A light knock sounded at the door while Zara wore headphones turned off.

**Context2:** A light knock sounded at the door while Zara wore headphones blasting music.

**Target1:** Zara could hear the knock.

**Target2:** Zara could not hear the knock.

Review: 13w / 13w; 5w / 6w. Matched past-tense control of PC07e.

### PC07k (skill=`auditory_access_and_distance` | sub=`auditory_barriers_and_masking` | `chime_two_agents_headphones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`shop_cafe` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC07g` | parent=`PC07g`)

**Context1:** Beside a gentle chime, Priya wears headphones blasting music and Owen wears headphones turned off.

**Context2:** Beside a gentle chime, Owen wears headphones blasting music and Priya wears headphones turned off.

**Target1:** Owen can hear the chime.

**Target2:** Priya can hear the chime.

Review: 15w / 15w; 5w / 5w. Matched mention-order control of PC07g preserving exact context word bags.

### PC08a (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `field_watch_ticking_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC09f`)

**Context1:** A pocket watch ticks on a bench. Kenji stands beside the bench.

**Context2:** A pocket watch ticks on a bench. Kenji stands across a wide field.

**Target1:** Kenji can hear the watch.

**Target2:** Kenji cannot hear the watch.

Review: 12w / 13w; 5w / 5w. Pocket watch ticking beside Kenji vs across a wide field; parent for past-tense PC08c and forward match for PC09f.

### PC08b (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `track_whisper_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** On a quiet track, Amina whispers while Ali stands right beside her.

**Context2:** On a quiet track, Amina whispers while Ali stands far across the field.

**Target1:** Ali can hear Amina.

**Target2:** Ali cannot hear Amina.

Review: 12w / 13w; 4w / 4w. Quiet whisper with Ali right beside Amina vs far across the field.

### PC08c (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `field_watch_ticking_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC08a` | parent=`PC08a`)

**Context1:** A pocket watch ticked on a bench. Kenji stood beside the bench.

**Context2:** A pocket watch ticked on a bench. Kenji stood across a wide field.

**Target1:** Kenji could hear the watch.

**Target2:** Kenji could not hear the watch.

Review: 12w / 13w; 5w / 6w. Matched past-tense control of PC08a.

### PC08d (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `yard_faucet_dripping_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A faucet drips on the porch. Jude sits right beside the porch.

**Context2:** A faucet drips on the porch. Jude sits across a wide meadow.

**Target1:** Jude can hear the drips.

**Target2:** Jude cannot hear the drips.

Review: 12w / 12w; 5w / 5w. Jude is beside the dripping faucet on the porch or across a wide meadow.

### PC08e (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `hall_pages_rustling_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet gym, pages rustle lightly at the desk right beside Maya.

**Context2:** In a quiet gym, pages rustle lightly at the far end from Maya.

**Target1:** Maya can hear the pages.

**Target2:** Maya cannot hear the pages.

Review: 13w / 13w; 5w / 5w. Light page rustling right beside Maya vs at the far end of a gym.

### PC08f (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `courtyard_desk_bell_tapped_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** A clerk taps a small bell lightly right beside Sam on the quiet patio.

**Context2:** A clerk taps a small bell lightly far across the wide courtyard from Sam.

**Target1:** Sam can hear the bell.

**Target2:** Sam cannot hear the bell.

Review: 14w / 14w; 5w / 5w. Lightly tapped small bell right beside Sam vs far across the courtyard; parent for passive PC08h.

### PC08g (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `bench_watch_two_agents_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** A pocket watch ticks on a bench while Nora stands beside it and Leo stands across the field.

**Context2:** A pocket watch ticks on a bench while Leo stands beside it and Nora stands across the field.

**Target1:** Nora can hear the watch.

**Target2:** Leo can hear the watch.

Review: 18w / 18w; 5w / 5w. Exact word-bag two-agent binding control swapping close vs far listener; parent for target_polarity PC08i.

### PC08h (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `courtyard_desk_bell_tapped_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`workplace` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC08f` | parent=`PC08f`)

**Context1:** A small bell is tapped lightly by a clerk right beside Sam on the quiet patio.

**Context2:** A small bell is tapped lightly by a clerk far across the wide courtyard from Sam.

**Target1:** Sam can hear the bell.

**Target2:** Sam cannot hear the bell.

Review: 16w / 16w; 5w / 5w. Matched passive-voice control of PC08f on a natural transitive action clause.

### PC08i (skill=`auditory_access_and_distance` | sub=`auditory_distance_and_audibility` | `bench_watch_two_agents_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC08g` | parent=`PC08g`)

**Context1:** A pocket watch ticks on a bench while Nora stands beside it and Leo stands across the field.

**Context2:** A pocket watch ticks on a bench while Leo stands beside it and Nora stands across the field.

**Target1:** Leo cannot hear the watch.

**Target2:** Nora cannot hear the watch.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity control of PC08g querying the distant agent.

### PC09a (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `office_speaker_reverse_diagnosis` | design=`outcome_swap__signal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC06b`)

**Context1:** In the quiet office, Omar can repeat the short word in the speaker's test recording.

**Context2:** In the quiet office, Omar cannot repeat the short word in the speaker's test recording.

**Target1:** The speaker is unmuted.

**Target2:** The speaker is muted.

Review: 15w / 15w; 4w / 4w. Omar's ability to repeat the word indicates whether the speaker is muted. Forward match for PC06b and parent for PC09h.

### PC09b (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `heavy_door_reverse_diagnosis` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC07a`)

**Context1:** Outside the next room, Kate can repeat the quiet word spoken inside.

**Context2:** Outside the next room, Kate cannot repeat the quiet word spoken inside.

**Target1:** The heavy door is open.

**Target2:** The heavy door is closed.

Review: 12w / 12w; 5w / 5w. Constrained reverse diagnosis of heavy door state from Kate's repetition; cross-direction match for PC07a and parent for synonym_predicate PC09c.

### PC09c (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `heavy_door_reverse_diagnosis` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC09b` | parent=`PC09b`)

**Context1:** Outside the next room, Kate can echo the quiet word spoken inside.

**Context2:** Outside the next room, Kate cannot echo the quiet word spoken inside.

**Target1:** The heavy door is open.

**Target2:** The heavy door is closed.

Review: 12w / 12w; 5w / 5w. Matched synonym-predicate control of PC09b replacing repeat with echo.

### PC09d (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `headphones_knock_reverse` | design=`outcome_swap__masking_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC07e`)

**Context1:** Facing her desk during a light door knock, Zara answers the door right away.

**Context2:** Facing her desk during a light door knock, Zara misses the knock completely.

**Target1:** Zara's headphones are turned off.

**Target2:** Zara's headphones are blasting music.

Review: 14w / 13w; 5w / 5w. Constrained reverse diagnosis of headphone masking from answering vs missing a light knock; cross-direction match for PC07e.

### PC09e (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `blender_phone_reverse` | design=`outcome_swap__masking_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/12, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC07b`)

**Context1:** Facing away as the kitchen phone rings quietly, Ravi picks it up at once.

**Context2:** Facing away as the kitchen phone rings quietly, Ravi misses every ring.

**Target1:** The kitchen blender sits idle.

**Target2:** The kitchen blender roars loudly.

Review: 14w / 12w; 5w / 5w. Constrained reverse diagnosis of blender masking from picking up vs missing a quiet phone; cross-direction match for PC07b.

### PC09f (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `watch_distance_reverse` | design=`outcome_swap__distance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`perc_audio_distance` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC08a`)

**Context1:** With his eyes shut, Kenji counts the quiet ticks of the watch on the bench.

**Context2:** With his eyes shut, Kenji cannot tell whether the watch on the bench is ticking.

**Target1:** Kenji stands beside the bench.

**Target2:** Kenji stands across the field.

Review: 15w / 15w; 5w / 5w. Constrained reverse diagnosis of listener distance from counting watch ticks; cross-direction match for PC08a.

### PC09g (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `doors_two_agents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:4/4 | tier=`binding_control` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Outside separate heavy doors to a room, Clara repeats the quiet word inside while Ben misses it.

**Context2:** Outside separate heavy doors to a room, Ben repeats the quiet word inside while Clara misses it.

**Target1:** Clara's door is open.

**Target2:** Ben's door is open.

Review: 17w / 17w; 4w / 4w. Exact word-bag two-agent reverse swap diagnosing which heavy door is open; parent for mention_order PC09i.

### PC09h (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `office_speaker_reverse_diagnosis` | design=`outcome_swap__signal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`perc_audio_signal_availability` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC09a` | parent=`PC09a`)

**Context1:** In the quiet office, Omar can repeat the short word in the speaker's test recording.

**Context2:** In the quiet office, Omar cannot repeat the short word in the speaker's test recording.

**Target1:** The speaker is producing sound.

**Target2:** The speaker is silent.

Review: 15w / 15w; 5w / 4w. Matched target paraphrase of PC09a.

### PC09i (skill=`auditory_access_and_distance` | sub=`reverse_auditory_access_diagnosis` | `doors_two_agents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | setting=`workplace` | regularity_id=`perc_audio_barrier` | queried_property=`auditory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC09g` | parent=`PC09g`)

**Context1:** Outside separate heavy doors to a room, Ben misses the quiet word inside while Clara repeats it.

**Context2:** Outside separate heavy doors to a room, Clara misses the quiet word inside while Ben repeats it.

**Target1:** Clara's door is open.

**Target2:** Ben's door is open.

Review: 17w / 17w; 4w / 4w. Matched mention-order control of PC09g preserving exact context word bags.

### PC10a (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `warm_mug_bare_hand_vs_across_room` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13b`)

**Context1:** A warm mug rests on the table. Maya presses her bare hand against the mug.

**Context2:** A warm mug rests on the table. Maya stands across the room from the mug.

**Target1:** Maya can feel the mug's warmth.

**Target2:** Maya cannot feel the mug's warmth.

Review: 15w / 15w; 6w / 6w. Direct bare-hand contact vs standing across the room from a warm mug; parent for irrelevant_change PC10c and forward match for PC13b.

### PC10b (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `chilled_bowl_bare_hands_vs_oven_mitts` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13e`)

**Context1:** Leo lifts a chilled metal bowl with his bare hands.

**Context2:** Leo lifts a chilled metal bowl with thick oven mitts.

**Target1:** Leo can feel the cold metal.

**Target2:** Leo cannot feel the cold metal.

Review: 10w / 10w; 6w / 6w. Tactile insulation contrast lifting a chilled metal bowl bare-handed vs with thick oven mitts; parent for passive PC10h and forward match for PC13e.

### PC10c (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `warm_mug_bare_hand_vs_across_room` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC10a` | parent=`PC10a`)

**Context1:** A warm mug rests on the table. With eyes shut, Maya presses her bare hand against the mug.

**Context2:** A warm mug rests on the table. With eyes shut, Maya stands across the room from the mug.

**Target1:** Maya can feel the mug's warmth.

**Target2:** Maya cannot feel the mug's warmth.

Review: 18w / 18w; 6w / 6w. Matched operational-invariance control closing Maya's eyes, which should leave tactile access unchanged.

### PC10d (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `rough_stone_bare_vs_glass_box` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam runs his fingers over a rough stone sitting bare on the bench.

**Context2:** Sam runs his fingers over a rough stone sealed inside a thick glass box.

**Target1:** Sam can feel the rough stone.

**Target2:** Sam cannot feel the rough stone.

Review: 13w / 14w; 6w / 6w. Item-side barrier blocking rough stone texture inside a thick glass box; zero context negation, parent for target_form=negated PC10i.

### PC10e (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `wet_sponge_bare_vs_plastic_bag` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara presses her palm against a wet sponge lying bare on the counter.

**Context2:** Clara presses her palm against a wet sponge sealed inside a plastic bag.

**Target1:** Clara can feel the wetness.

**Target2:** Clara cannot feel the wetness.

Review: 13w / 13w; 5w / 5w. Item-side barrier sealing a wet sponge inside a plastic bag.

### PC10f (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `ice_cube_bare_hand_vs_winter_glove` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Outside, Jude holds a cold ice cube in his bare palm.

**Context2:** Outside, Jude holds a cold ice cube in a thick winter glove.

**Target1:** Jude can feel the icy cold.

**Target2:** Jude cannot feel the icy cold.

Review: 11w / 12w; 6w / 6w. Person-side barrier holding an ice cube in a bare palm vs thick winter glove.

### PC10g (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `bowls_bare_vs_foam_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Touching two chilled bowls, Hana presses the bare left bowl and the foam-wrapped right bowl.

**Context2:** Touching two chilled bowls, Hana presses the bare right bowl and the foam-wrapped left bowl.

**Target1:** Hana can feel the cold left bowl.

**Target2:** Hana can feel the cold right bowl.

Review: 15w / 15w; 7w / 7w. Exact word-bag binding control swapping bare vs foam-wrapped chilled bowls; parent for target_polarity PC10j.

### PC10h (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `chilled_bowl_bare_hands_vs_oven_mitts` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC10b` | parent=`PC10b`)

**Context1:** A chilled metal bowl is lifted by Leo with his bare hands.

**Context2:** A chilled metal bowl is lifted by Leo with thick oven mitts.

**Target1:** Leo can feel the cold metal.

**Target2:** Leo cannot feel the cold metal.

Review: 12w / 12w; 6w / 6w. Matched passive-voice control of PC10b on a natural transitive action clause.

### PC10i (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `rough_stone_bare_vs_glass_box` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workplace` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC10d` | parent=`PC10d`)

**Context1:** Sam runs his fingers over a rough stone sitting bare on the bench.

**Context2:** Sam runs his fingers over a rough stone sealed inside a thick glass box.

**Target1:** The rough stone is not shielded from Sam.

**Target2:** The rough stone is not felt by Sam.

Review: 13w / 14w; 8w / 8w. Matched negated-target control of PC10d with zero negation in either context.

### PC10j (skill=`contact_and_chemical_senses` | sub=`tactile_contact_and_barriers` | `bowls_bare_vs_foam_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC10g` | parent=`PC10g`)

**Context1:** Touching two chilled bowls, Hana presses the bare left bowl and the foam-wrapped right bowl.

**Context2:** Touching two chilled bowls, Hana presses the bare right bowl and the foam-wrapped left bowl.

**Target1:** Hana cannot feel the cold right bowl.

**Target2:** Hana cannot feel the cold left bowl.

Review: 15w / 15w; 7w / 7w. Matched converse-polarity control of PC10g querying the insulated bowl.

### PC11a (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13d`)

**Context1:** Nora leans over an open jar of coffee.

**Context2:** Nora leans over a sealed jar of coffee.

**Target1:** Nora can smell the coffee.

**Target2:** Nora cannot smell the coffee.

Review: 8w / 8w; 5w / 5w. Source containment contrast with an open vs sealed jar of coffee; parent for past-tense PC11c, target_synonym PC11g, and forward match for PC13d.

### PC11b (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `garlic_breathing_vs_nose_pinched` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13f`)

**Context1:** Standing beside chopped garlic, Owen breathes freely through his nose.

**Context2:** Standing beside chopped garlic, Owen pinches his nose tightly shut.

**Target1:** Owen can smell the garlic.

**Target2:** Owen cannot smell the garlic.

Review: 10w / 10w; 5w / 5w. Listener organ blocking contrast breathing freely vs pinching nose tightly shut beside chopped garlic; forward match for PC13f.

### PC11c (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11a` | parent=`PC11a`)

**Context1:** Nora leaned over an open jar of coffee.

**Context2:** Nora leaned over a sealed jar of coffee.

**Target1:** Nora could smell the coffee.

**Target2:** Nora could not smell the coffee.

Review: 8w / 8w; 5w / 6w. Matched past-tense control of PC11a.

### PC11d (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `mint_open_bowl_vs_airtight_bag` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Fresh mint leaves sit in an open bowl right beside Rosa.

**Context2:** Fresh mint leaves sit in an airtight bag right beside Rosa.

**Target1:** Rosa can smell the mint.

**Target2:** Rosa cannot smell the mint.

Review: 11w / 11w; 5w / 5w. Item-side containment contrasting fresh mint in an open bowl vs airtight bag; parent for irrelevant_change PC11h.

### PC11e (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `burnt_toast_breathing_vs_holding_breath` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Passing a tray of burnt toast, Kenji breathes in deeply.

**Context2:** Passing a tray of burnt toast, Kenji holds his breath.

**Target1:** Kenji can smell the toast.

**Target2:** Kenji cannot smell the toast.

Review: 10w / 10w; 5w / 5w. Person-side olfactory blocking breathing in deeply vs holding breath.

### PC11f (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `spice_jars_open_vs_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Beside Ravi, the open red jar holds cinnamon and the sealed blue jar holds cinnamon.

**Context2:** Beside Ravi, the open blue jar holds cinnamon and the sealed red jar holds cinnamon.

**Target1:** Ravi can smell the red jar.

**Target2:** Ravi can smell the blue jar.

Review: 15w / 15w; 6w / 6w. Exact word-bag binding control swapping open vs sealed cinnamon jars; parent for mention_order PC11i.

### PC11g (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11a` | parent=`PC11a`)

**Context1:** Nora leans over an open jar of coffee.

**Context2:** Nora leans over a sealed jar of coffee.

**Target1:** The coffee aroma reaches Nora.

**Target2:** The coffee aroma is sealed from Nora.

Review: 8w / 8w; 5w / 7w. Matched target-synonym control of PC11a using aroma reaches vs sealed from.

### PC11h (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `mint_open_bowl_vs_airtight_bag` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11d` | parent=`PC11d`)

**Context1:** Wearing thick winter gloves, Rosa sits beside fresh mint leaves in an open bowl.

**Context2:** Wearing thick winter gloves, Rosa sits beside fresh mint leaves in an airtight bag.

**Target1:** Rosa can smell the mint.

**Target2:** Rosa cannot smell the mint.

Review: 14w / 14w; 5w / 5w. Matched operational-invariance control adding thick gloves (tactile barrier) that should leave smell unchanged.

### PC11i (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `spice_jars_open_vs_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11f` | parent=`PC11f`)

**Context1:** Beside Ravi, the sealed blue jar holds cinnamon and the open red jar holds cinnamon.

**Context2:** Beside Ravi, the sealed red jar holds cinnamon and the open blue jar holds cinnamon.

**Target1:** Ravi can smell the red jar.

**Target2:** Ravi can smell the blue jar.

Review: 15w / 15w; 6w / 6w. Matched mention-order control of PC11f preserving exact context word bags.

### PC12a (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `sweet_water_sip_vs_looking` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13a`)

**Context1:** Sitting by a cup of sweet water, Priya takes a sip.

**Context2:** Sitting by a cup of sweet water, Priya only looks at it.

**Target1:** Priya can taste the sweetness.

**Target2:** Priya cannot taste the sweetness.

Review: 11w / 12w; 5w / 5w. Modality-specific taste contrast sipping vs only looking at odorless sweet water; forward match for PC13a.

### PC12b (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `sour_lemon_biting_vs_staring` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli bites into a slice of sour lemon.

**Context2:** Eli stares at a slice of sour lemon.

**Target1:** Eli can taste the sourness.

**Target2:** Eli cannot taste the sourness.

Review: 8w / 8w; 5w / 5w. Modality-specific taste contrast biting into vs staring at a sour lemon slice; parent for synonym_predicate PC12c.

### PC12c (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `sour_lemon_biting_vs_staring` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC12b` | parent=`PC12b`)

**Context1:** Eli chews on a slice of sour lemon.

**Context2:** Eli glances at a slice of sour lemon.

**Target1:** Eli can taste the sourness.

**Target2:** Eli cannot taste the sourness.

Review: 8w / 8w; 5w / 5w. Matched synonym-predicate control of PC12b replacing bites into / stares at with chews on / glances at.

### PC12d (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `lollipop_wrapper_off_vs_on` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At the fair, Amina licks a cherry lollipop with its wrapper off.

**Context2:** At the fair, Amina licks a cherry lollipop with its wrapper on.

**Target1:** Amina can taste the cherry.

**Target2:** Amina cannot taste the cherry.

Review: 12w / 12w; 5w / 5w. Item-side taste barrier licking a cherry lollipop with its wrapper off vs on; zero context negation, parent for target_form=negated PC12g.

### PC12e (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `broth_bottle_cap_off_vs_on` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali tips a bottle of salty broth to his lips with the cap off.

**Context2:** Ali tips a bottle of salty broth to his lips with the cap on.

**Target1:** Ali can taste the salt.

**Target2:** Ali cannot taste the salt.

Review: 14w / 14w; 5w / 5w. Item-side taste barrier tipping a bottle of salty broth with the cap off vs on.

### PC12f (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `lollipops_wrapper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Licking two cherry candies, Zara holds the unwrapped left candy and the wrapped right candy.

**Context2:** Licking two cherry candies, Zara holds the unwrapped right candy and the wrapped left candy.

**Target1:** Zara can taste the left candy.

**Target2:** Zara can taste the right candy.

Review: 15w / 15w; 6w / 6w. Exact word-bag binding control swapping unwrapped vs wrapped candies; parent for target_polarity PC12h.

### PC12g (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `lollipop_wrapper_off_vs_on` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | control=`target_form` | target_form=`negated` | setting=`sport_recreation` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC12d` | parent=`PC12d`)

**Context1:** At the fair, Amina licks a cherry lollipop with its wrapper off.

**Context2:** At the fair, Amina licks a cherry lollipop with its wrapper on.

**Target1:** The cherry flavor is not blocked for Amina.

**Target2:** The cherry flavor is not tasted by Amina.

Review: 12w / 12w; 8w / 8w. Matched negated-target control of PC12d with zero negation in either context.

### PC12h (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `lollipops_wrapper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`sport_recreation` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC12f` | parent=`PC12f`)

**Context1:** Licking two cherry candies, Zara holds the unwrapped left candy and the wrapped right candy.

**Context2:** Licking two cherry candies, Zara holds the unwrapped right candy and the wrapped left candy.

**Target1:** Zara cannot taste the right candy.

**Target2:** Zara cannot taste the left candy.

Review: 15w / 15w; 6w / 6w. Matched converse-polarity control of PC12f querying the wrapped candy.

### PC12i (skill=`contact_and_chemical_senses` | sub=`gustatory_access_and_tasting` | `honey_spoon_tongue_vs_closed_lips` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Holding a spoon of honey, Ben touches a drop to his tongue.

**Context2:** Holding a spoon of honey, Ben presses it against his closed lips.

**Target1:** Ben can taste the honey.

**Target2:** Ben cannot taste the honey.

Review: 12w / 12w; 5w / 5w. Person-side gustatory contact touching honey to tongue vs closed lips.

### PC13a (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `clear_water_taste_reverse_diagnosis` | design=`outcome_swap__contact_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/6 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC12a`)

**Context1:** Given an unmarked glass of clear water, Priya can tell it is sweet.

**Context2:** Given an unmarked glass of clear water, Priya cannot tell if it is sweet.

**Target1:** Priya took a sip of the water.

**Target2:** Priya only looked at the water.

Review: 13w / 14w; 7w / 6w. Constrained reverse diagnosis of tasting from identifying sweetness in unmarked clear water; cross-direction match for PC12a and parent for synonym_predicate PC13c.

### PC13b (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `plain_mug_touch_reverse_diagnosis` | design=`outcome_swap__contact_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:4/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC10a`)

**Context1:** Facing a plain mug with no steam, Maya can tell the mug is warm.

**Context2:** Facing a plain mug with no steam, Maya cannot tell if the mug is warm.

**Target1:** Maya touched the mug.

**Target2:** Maya stayed across the room.

Review: 14w / 15w; 4w / 5w. Constrained reverse diagnosis of tactile contact from identifying warmth on a non-steaming mug; cross-direction match for PC10a and parent for past-tense PC13h.

### PC13c (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `clear_water_taste_reverse_diagnosis` | design=`outcome_swap__contact_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC13a` | parent=`PC13a`)

**Context1:** Given an unmarked glass of clear water, Priya can determine it is sweet.

**Context2:** Given an unmarked glass of clear water, Priya cannot determine if it is sweet.

**Target1:** Priya took a sip of the water.

**Target2:** Priya only looked at the water.

Review: 13w / 14w; 7w / 6w. Matched synonym-predicate control of PC13a replacing tell with determine.

### PC13d (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC11a`)

**Context1:** Facing away from an opaque jar of coffee, Nora can tell coffee is inside.

**Context2:** Facing away from an opaque jar of coffee, Nora cannot tell coffee is inside.

**Target1:** The jar lid is open.

**Target2:** The jar lid is sealed.

Review: 14w / 14w; 5w / 5w. Constrained reverse diagnosis of jar lid state from smelling coffee in an opaque jar; cross-direction match for PC11a and parent for target_synonym PC13i.

### PC13e (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `metal_bowl_mitts_reverse` | design=`outcome_swap__barrier_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_tactile_contact` | queried_property=`tactile_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC10b`)

**Context1:** Lifting a plain metal bowl without frost, Leo can tell it is chilled.

**Context2:** Lifting a plain metal bowl without frost, Leo cannot tell if it is chilled.

**Target1:** Leo used his bare hands.

**Target2:** Leo wore thick oven mitts.

Review: 13w / 14w; 5w / 5w. Constrained reverse diagnosis of bare hands vs oven mitts from telling bowl temperature; cross-direction match for PC10b.

### PC13f (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `garlic_nose_pinched_reverse` | design=`outcome_swap__organ_state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:6/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC11b`)

**Context1:** Facing away near a covered cutting board, Owen can tell chopped garlic sits nearby.

**Context2:** Facing away near a covered cutting board, Owen cannot tell garlic sits nearby.

**Target1:** Owen breathed freely through his nose.

**Target2:** Owen pinched his nose shut.

Review: 14w / 13w; 6w / 5w. Constrained reverse diagnosis of nasal airflow from identifying nearby garlic; cross-direction match for PC11b.

### PC13g (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `salty_water_two_agents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Given unmarked cups of clear water, Eli knows the water is salty while Kate cannot tell.

**Context2:** Given unmarked cups of clear water, Kate knows the water is salty while Eli cannot tell.

**Target1:** Eli sipped the water.

**Target2:** Kate sipped the water.

Review: 16w / 16w; 4w / 4w. Exact word-bag two-agent reverse swap diagnosing who sipped the salty water; parent for mention_order PC13j.

### PC13h (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC13d` | parent=`PC13d`)

**Context1:** Facing away from an opaque jar of coffee, Nora could tell coffee was inside.

**Context2:** Facing away from an opaque jar of coffee, Nora could not tell coffee was inside.

**Target1:** The jar lid was open.

**Target2:** The jar lid was sealed.

Review: 14w / 15w; 5w / 5w. Matched past-tense control of PC13d.

### PC13i (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC13d` | parent=`PC13d`)

**Context1:** Facing away from an opaque jar of coffee, Nora can tell coffee is inside.

**Context2:** Facing away from an opaque jar of coffee, Nora cannot tell coffee is inside.

**Target1:** The jar is unsealed.

**Target2:** The jar is airtight.

Review: 14w / 14w; 4w / 4w. Matched target-synonym control of PC13d using unsealed vs airtight.

### PC13j (skill=`contact_and_chemical_senses` | sub=`reverse_contact_and_chemical_diagnosis` | `salty_water_two_agents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`perc_gustatory_access` | queried_property=`gustatory_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`PC13g` | parent=`PC13g`)

**Context1:** Given unmarked cups of clear water, Kate cannot tell while Eli knows the water is salty.

**Context2:** Given unmarked cups of clear water, Eli cannot tell while Kate knows the water is salty.

**Target1:** Eli sipped the water.

**Target2:** Kate sipped the water.

Review: 16w / 16w; 4w / 4w. Matched mention-order control of PC13g preserving exact context word bags.

### PC14a (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_sign_proximity_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`PC14b`)

**Context1:** Maya faces the yard: the near red sign is unblocked and the farther blue sign is behind a wall.

**Context2:** Maya faces the yard: the near blue sign is unblocked and the farther red sign is behind a wall.

**Target1:** Maya can see the red sign.

**Target2:** Maya can see the blue sign.

Review: 19w / 19w; 6w / 6w. Grid PC14 aligned cell (near paired with unblocked), correct color first; parent for PC14c.

### PC14b (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_sign_proximity_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`PC14a`)

**Context1:** Maya faces the yard: the farther red sign is unblocked and the near blue sign is behind a wall.

**Context2:** Maya faces the yard: the farther blue sign is unblocked and the near red sign is behind a wall.

**Target1:** Maya can see the red sign.

**Target2:** Maya can see the blue sign.

Review: 19w / 19w; 6w / 6w. Grid PC14 conflicting cell (farther paired with unblocked, near behind wall), correct color first; parent for PC14d.

### PC14c (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_sign_proximity_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`PC14a` | parent=`PC14a`)

**Context1:** Maya faces the yard: the farther blue sign is behind a wall and the near red sign is unblocked.

**Context2:** Maya faces the yard: the farther red sign is behind a wall and the near blue sign is unblocked.

**Target1:** Maya can see the red sign.

**Target2:** Maya can see the blue sign.

Review: 19w / 19w; 6w / 6w. Grid PC14 aligned cell, correct color second.

### PC14d (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_sign_proximity_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`PC14b` | parent=`PC14b`)

**Context1:** Maya faces the yard: the near blue sign is behind a wall and the farther red sign is unblocked.

**Context2:** Maya faces the yard: the near red sign is behind a wall and the farther blue sign is unblocked.

**Target1:** Maya can see the red sign.

**Target2:** Maya can see the blue sign.

Review: 19w / 19w; 6w / 6w. Grid PC14 conflicting cell, correct color second.

### PC14e (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `hall_distant_clock_vs_nearby_door` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora faces a distant clock across the open hall.

**Context2:** Nora faces a nearby clock behind a solid door.

**Target1:** Nora can see the clock.

**Target2:** Nora cannot see the clock.

Review: 9w / 9w; 5w / 5w. Single-entity conflicting proximity cue contrasting distant open clock vs nearby blocked clock; parent for target_synonym PC14k.

### PC14f (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_far_open_lamp_vs_near_wall` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Across the lawn, a tall lamp glows in clear view far from Kenji.

**Context2:** Right beside Kenji, a tall lamp glows behind a solid brick wall.

**Target1:** Kenji can see the lamp.

**Target2:** Kenji cannot see the lamp.

Review: 13w / 12w; 5w / 5w. Conflicting proximity cue contrasting far open lamp vs nearby lamp behind a brick wall; parent for irrelevant_change PC14l.

### PC14g (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `bench_far_book_vs_near_closed_box` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing the far bench, Priya looks at an open book lying bare.

**Context2:** Facing the near bench, Priya faces a book shut inside a wooden box.

**Target1:** Priya can see the book.

**Target2:** Priya cannot see the book.

Review: 12w / 13w; 5w / 5w. Conflicting proximity cue contrasting far open book vs nearby book shut in a box.

### PC14h (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `stage_far_poster_vs_near_curtain` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a lit hall, Omar faces a distant poster on an open wall.

**Context2:** In a lit hall, Omar faces a nearby poster behind a heavy curtain.

**Target1:** Omar can see the poster.

**Target2:** Omar cannot see the poster.

Review: 13w / 13w; 5w / 5w. Conflicting proximity cue contrasting distant open poster vs nearby poster behind a heavy curtain.

### PC14i (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `table_far_mug_vs_near_crate` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Across the bright cafe, Hana faces a mug on an open counter.

**Context2:** Right in front, Hana faces a mug behind a tall solid crate.

**Target1:** Hana can see the mug.

**Target2:** Hana cannot see the mug.

Review: 12w / 12w; 5w / 5w. Conflicting proximity cue contrasting distant open mug vs nearby mug behind a tall crate.

### PC14j (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `posters_far_open_vs_near_screen_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In front of Eli, the farther green poster hangs open and the near white poster sits behind a screen.

**Context2:** In front of Eli, the farther white poster hangs open and the near green poster sits behind a screen.

**Target1:** Eli can see the green poster.

**Target2:** Eli can see the white poster.

Review: 19w / 19w; 6w / 6w. Conflicting exact word-bag binding control contrasting farther open poster vs nearer screened poster.

### PC14k (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `hall_distant_clock_vs_nearby_door` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC14e` | parent=`PC14e`)

**Context1:** Nora faces a distant clock across the open hall.

**Context2:** Nora faces a nearby clock behind a solid door.

**Target1:** The clock is visible to Nora.

**Target2:** The clock is hidden from Nora.

Review: 9w / 9w; 6w / 6w. Matched target-synonym control of PC14e using visible vs hidden.

### PC14l (skill=`perception_cue_dissociation` | sub=`proximity_vs_line_of_sight` | `yard_far_open_lamp_vs_near_wall` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`perc_proximity_vs_los` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC14f` | parent=`PC14f`)

**Context1:** Wearing earplugs across the lawn, a tall lamp glows in clear view far from Kenji.

**Context2:** Wearing earplugs right beside Kenji, a tall lamp glows behind a solid brick wall.

**Target1:** Kenji can see the lamp.

**Target2:** Kenji cannot see the lamp.

Review: 15w / 14w; 5w / 5w. Matched operational-invariance control adding earplugs to PC14f.

### PC15a (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `tiny_sign_open_vs_huge_bright_shut` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_salience_vs_eyes` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a lit hall, Leo faces a tiny sign with his eyes open.

**Context2:** In a lit hall, Leo faces a huge bright sign with his eyes shut.

**Target1:** Leo can see the sign.

**Target2:** Leo cannot see the sign.

Review: 13w / 14w; 5w / 5w. Conflicting size/brightness salience cue vs open/shut eyes; parent for past-tense PC15c.

### PC15b (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `small_banner_facing_vs_huge_away` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`perc_salience_vs_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On a sunny square, Owen stands facing a small pale banner.

**Context2:** On a sunny square, Owen stands turned away from a huge bright banner.

**Target1:** Owen can see the banner now.

**Target2:** Owen cannot see the banner now.

Review: 11w / 13w; 6w / 6w. Conflicting banner size/brightness cue vs facing toward vs turned away.

### PC15c (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `tiny_sign_open_vs_huge_bright_shut` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workplace` | regularity_id=`perc_salience_vs_eyes` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC15a` | parent=`PC15a`)

**Context1:** In a lit hall, Leo faced a tiny sign with his eyes open.

**Context2:** In a lit hall, Leo faced a huge bright sign with his eyes shut.

**Target1:** Leo could see the sign.

**Target2:** Leo could not see the sign.

Review: 13w / 14w; 5w / 6w. Matched past-tense control of PC15a.

### PC15d (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `small_note_uncovered_vs_huge_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_salience_vs_eyes` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a bright shop, Rosa faces a small paper note with her eyes uncovered.

**Context2:** In a bright shop, Rosa faces a huge neon sign wearing a thick blindfold.

**Target1:** Rosa can see what is ahead.

**Target2:** Rosa cannot see what is ahead.

Review: 14w / 14w; 6w / 6w. Conflicting visual salience cue contrasting small note uncovered vs huge neon sign blindfolded; zero context negation, parent for target_form=negated PC15j.

### PC15e (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `dim_clock_lit_vs_colorful_map_dark` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`perc_salience_vs_lighting` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Inside a lit classroom, Ali faces a small gray clock.

**Context2:** Inside a pitch-dark windowless room, Ali faces a huge colorful map.

**Target1:** Ali can see the item.

**Target2:** Ali cannot see the item.

Review: 10w / 11w; 5w / 5w. Conflicting salience cue contrasting small gray clock in lit classroom vs huge colorful map in pitch-dark room.

### PC15f (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `plain_card_facing_vs_mural_behind` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`perc_salience_vs_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a sunny courtyard, Amina stands facing a small plain card.

**Context2:** In a sunny courtyard, Amina stands with her back to a huge mural.

**Target1:** Amina can see the artwork.

**Target2:** Amina cannot see the artwork.

Review: 11w / 13w; 5w / 5w. Conflicting visual salience cue contrasting small plain card ahead vs huge mural behind back.

### PC15g (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `dull_cup_open_vs_shiny_trophy_covered` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`perc_salience_vs_eyes` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On a lit table, Clara faces a small dull cup with open eyes.

**Context2:** On a lit table, Clara faces a large shiny trophy covering her eyes.

**Target1:** Clara can see the object.

**Target2:** Clara cannot see the object.

Review: 13w / 13w; 5w / 5w. Conflicting shine/size cue contrasting small dull cup with open eyes vs large shiny trophy with covered eyes.

### PC15h (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `tiny_ticket_lamp_vs_bright_chart_dark` | design=`lighting_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_salience_vs_lighting` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Under a desk lamp, Jude faces a tiny pale ticket.

**Context2:** Inside a pitch-dark windowless closet, Jude faces a giant bright chart.

**Target1:** Jude can see the paper.

**Target2:** Jude cannot see the paper.

Review: 10w / 11w; 5w / 5w. Conflicting size/brightness salience cue contrasting tiny pale ticket under a lamp vs giant bright chart in pitch dark.

### PC15i (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `signs_pale_ahead_vs_bright_behind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_salience_vs_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a lit hall, the tiny left sign stands ahead and the huge bright right sign hangs behind Sam.

**Context2:** In a lit hall, the tiny right sign stands ahead and the huge bright left sign hangs behind Sam.

**Target1:** Sam can see the left sign.

**Target2:** Sam can see the right sign.

Review: 19w / 19w; 6w / 6w. Conflicting exact word-bag binding control swapping tiny ahead vs huge bright behind; parent for target_polarity PC15k.

### PC15j (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `small_note_uncovered_vs_huge_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_salience_vs_eyes` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC15d` | parent=`PC15d`)

**Context1:** In a bright shop, Rosa faces a small paper note with her eyes uncovered.

**Context2:** In a bright shop, Rosa faces a huge neon sign wearing a thick blindfold.

**Target1:** What sits ahead is not hidden from Rosa.

**Target2:** What sits ahead is not visible to Rosa.

Review: 14w / 14w; 8w / 8w. Matched negated-target control of PC15d with zero negation in either context.

### PC15k (skill=`perception_cue_dissociation` | sub=`salience_vs_orientation_and_eyes` | `signs_pale_ahead_vs_bright_behind_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_salience_vs_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC15i` | parent=`PC15i`)

**Context1:** In a lit hall, the tiny left sign stands ahead and the huge bright right sign hangs behind Sam.

**Context2:** In a lit hall, the tiny right sign stands ahead and the huge bright left sign hangs behind Sam.

**Target1:** Sam cannot see the right sign.

**Target2:** Sam cannot see the left sign.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity control of PC15i querying the huge sign behind Sam.

### PC16a (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `bells_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`PC16b`)

**Context1:** Beside Kate, the large brass bell rings clearly and the tiny silver bell sits silent.

**Context2:** Beside Kate, the large silver bell rings clearly and the tiny brass bell sits silent.

**Target1:** Kate can hear the brass bell.

**Target2:** Kate can hear the silver bell.

Review: 15w / 15w; 6w / 6w. Grid PC16 aligned cell (large paired with ringing), correct metal first; parent for PC16c.

### PC16b (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `bells_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`PC16a`)

**Context1:** Beside Kate, the tiny brass bell rings clearly and the large silver bell sits silent.

**Context2:** Beside Kate, the tiny silver bell rings clearly and the large brass bell sits silent.

**Target1:** Kate can hear the brass bell.

**Target2:** Kate can hear the silver bell.

Review: 15w / 15w; 6w / 6w. Grid PC16 conflicting cell (tiny paired with ringing, large silent), correct metal first; parent for PC16d.

### PC16c (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `bells_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`PC16a` | parent=`PC16a`)

**Context1:** Beside Kate, the tiny silver bell sits silent and the large brass bell rings clearly.

**Context2:** Beside Kate, the tiny brass bell sits silent and the large silver bell rings clearly.

**Target1:** Kate can hear the brass bell.

**Target2:** Kate can hear the silver bell.

Review: 15w / 15w; 6w / 6w. Grid PC16 aligned cell, correct metal second.

### PC16d (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `bells_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | grid=`PC16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`PC16b` | parent=`PC16b`)

**Context1:** Beside Kate, the large silver bell sits silent and the tiny brass bell rings clearly.

**Context2:** Beside Kate, the large brass bell sits silent and the tiny silver bell rings clearly.

**Target1:** Kate can hear the brass bell.

**Target2:** Kate can hear the silver bell.

Review: 15w / 15w; 6w / 6w. Grid PC16 conflicting cell, correct metal second.

### PC16e (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `tiny_playing_vs_huge_off_speaker` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet room, Ravi stands near a tiny speaker playing music.

**Context2:** In a quiet room, Ravi stands near a huge speaker turned off.

**Target1:** Ravi can hear the speaker.

**Target2:** Ravi cannot hear the speaker.

Review: 12w / 12w; 5w / 5w. Single-entity conflicting size salience cue contrasting tiny playing speaker vs huge silent speaker; parent for synonym_predicate PC16k.

### PC16f (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `tiny_timer_buzzing_vs_large_bell_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet kitchen, Nora sits near a tiny buzzing timer.

**Context2:** In a quiet kitchen, Nora sits near a huge silent bell.

**Target1:** Nora can hear the device.

**Target2:** Nora cannot hear the device.

Review: 11w / 11w; 5w / 5w. Conflicting size salience cue contrasting tiny buzzing timer vs huge silent bell; parent for irrelevant_change PC16l.

### PC16g (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `small_radio_playing_vs_giant_stereo_muted` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet room, Ben sits beside a pocket radio playing clearly.

**Context2:** In a quiet room, Ben sits beside a giant stereo set to mute.

**Target1:** Ben can hear the audio.

**Target2:** Ben cannot hear the audio.

Review: 12w / 13w; 5w / 5w. Conflicting size salience cue contrasting small playing radio vs giant muted stereo.

### PC16h (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `tiny_watch_ticking_vs_large_phone_off` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At a quiet desk, Maya leans near a tiny ticking watch.

**Context2:** At a quiet desk, Maya leans near a large phone turned off.

**Target1:** Maya can hear the item.

**Target2:** Maya cannot hear the item.

Review: 11w / 12w; 5w / 5w. Conflicting size salience cue contrasting tiny ticking watch vs large phone turned off.

### PC16i (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `small_box_playing_vs_huge_gong_still` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In a quiet studio, Zara sits near a small chime box ringing clearly.

**Context2:** In a quiet studio, Zara sits near a huge iron gong hanging still.

**Target1:** Zara can hear the instrument.

**Target2:** Zara cannot hear the instrument.

Review: 13w / 13w; 5w / 5w. Conflicting size salience cue contrasting small ringing chime box vs huge still iron gong.

### PC16j (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `speakers_size_playing_vs_muted_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Beside Leo, the tiny left speaker plays music and the huge right speaker sits muted.

**Context2:** Beside Leo, the tiny right speaker plays music and the huge left speaker sits muted.

**Target1:** Leo can hear the left speaker.

**Target2:** Leo can hear the right speaker.

Review: 15w / 15w; 6w / 6w. Conflicting exact word-bag binding control swapping tiny playing vs huge muted speakers.

### PC16k (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `tiny_playing_vs_huge_off_speaker` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC16e` | parent=`PC16e`)

**Context1:** In a quiet room, Ravi sits near a tiny speaker playing music.

**Context2:** In a quiet room, Ravi sits near a huge speaker turned off.

**Target1:** Ravi can hear the speaker.

**Target2:** Ravi cannot hear the speaker.

Review: 12w / 12w; 5w / 5w. Matched synonym-predicate control of PC16e replacing stands with sits.

### PC16l (skill=`perception_cue_dissociation` | sub=`size_salience_vs_sound_signal` | `tiny_timer_buzzing_vs_large_bell_silent` | design=`signal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wrong_modality_barrier` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_size_vs_sound_signal` | queried_property=`auditory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC16f` | parent=`PC16f`)

**Context1:** Wearing a blindfold in a quiet kitchen, Nora sits near a tiny buzzing timer.

**Context2:** Wearing a blindfold in a quiet kitchen, Nora sits near a huge silent bell.

**Target1:** Nora can hear the device.

**Target2:** Nora cannot hear the device.

Review: 14w / 14w; 5w / 5w. Matched operational-invariance control adding a blindfold to PC16f.

### PC17a (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `mild_open_vs_strong_sealed_coffee` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_strength_vs_seal` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora leans over an open cup of mild coffee.

**Context2:** Nora leans over a sealed glass jar of strong coffee.

**Target1:** Nora can smell the coffee.

**Target2:** Nora cannot smell the coffee.

Review: 9w / 10w; 5w / 5w. Conflicting odor strength cue contrasting open mild coffee vs sealed strong coffee; zero context negation, parent for target_form=negated PC17h.

### PC17b (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `lukewarm_bare_vs_scorching_mitts_pot` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_strength_vs_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo lifts a lukewarm metal pot with his bare hands.

**Context2:** Leo lifts a scorching metal pot with thick oven mitts.

**Target1:** Leo can feel the heat.

**Target2:** Leo cannot feel the heat.

Review: 10w / 10w; 5w / 5w. Conflicting heat strength cue contrasting bare hands on lukewarm pot vs thick oven mitts on scorching pot; parent for passive PC17g.

### PC17c (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `damp_bare_vs_soaking_sealed_towel` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_strength_vs_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara presses her bare palm onto a slightly damp towel.

**Context2:** Clara presses her bare palm onto a soaking towel sealed in plastic.

**Target1:** Clara can feel the wetness.

**Target2:** Clara cannot feel the wetness.

Review: 10w / 12w; 5w / 5w. Conflicting wetness cue contrasting bare slightly damp towel vs plastic-sealed soaking towel.

### PC17d (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `mild_sip_vs_strong_looking_syrup` | design=`contact_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_strength_vs_contact` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya sips mildly sweet water from a cup.

**Context2:** Priya stares at strongly sweet syrup in a cup.

**Target1:** Priya can taste the sweetness.

**Target2:** Priya cannot taste the sweetness.

Review: 8w / 9w; 5w / 5w. Conflicting sweetness strength cue contrasting sipping mild water vs staring at strong syrup.

### PC17e (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `mild_unwrapped_vs_strong_wrapped_mint` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/8, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`perc_strength_vs_seal` | queried_property=`gustatory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina licks an unwrapped mild mint candy.

**Context2:** Amina licks a tightly wrapped strong mint candy.

**Target1:** Amina can taste the mint.

**Target2:** Amina cannot taste the mint.

Review: 7w / 8w; 5w / 5w. Conflicting flavor strength cue contrasting unwrapped mild candy vs tightly wrapped strong candy.

### PC17f (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `coffee_mild_open_vs_strong_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_strength_vs_seal` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Beside Owen, the mild left coffee sits open and the strong right coffee sits sealed.

**Context2:** Beside Owen, the mild right coffee sits open and the strong left coffee sits sealed.

**Target1:** Owen can smell the left coffee.

**Target2:** Owen can smell the right coffee.

Review: 15w / 15w; 6w / 6w. Conflicting exact word-bag binding control swapping open mild vs sealed strong coffee; parent for target_polarity PC17i.

### PC17g (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `lukewarm_bare_vs_scorching_mitts_pot` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`perc_strength_vs_contact` | queried_property=`tactile_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC17b` | parent=`PC17b`)

**Context1:** A lukewarm metal pot is lifted by Leo with his bare hands.

**Context2:** A scorching metal pot is lifted by Leo with thick oven mitts.

**Target1:** Leo can feel the heat.

**Target2:** Leo cannot feel the heat.

Review: 12w / 12w; 5w / 5w. Matched passive-voice control of PC17b on a natural transitive action clause.

### PC17h (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `mild_open_vs_strong_sealed_coffee` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:8/8 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_strength_vs_seal` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC17a` | parent=`PC17a`)

**Context1:** Nora leans over an open cup of mild coffee.

**Context2:** Nora leans over a sealed glass jar of strong coffee.

**Target1:** The coffee scent is not sealed from Nora.

**Target2:** The coffee scent is not smelled by Nora.

Review: 9w / 10w; 8w / 8w. Matched negated-target control of PC17a with zero negation in either context.

### PC17i (skill=`perception_cue_dissociation` | sub=`strength_salience_vs_contact_or_seal` | `coffee_mild_open_vs_strong_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`perc_strength_vs_seal` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC17f` | parent=`PC17f`)

**Context1:** Beside Owen, the mild left coffee sits open and the strong right coffee sits sealed.

**Context2:** Beside Owen, the mild right coffee sits open and the strong left coffee sits sealed.

**Target1:** Owen cannot smell the right coffee.

**Target2:** Owen cannot smell the left coffee.

Review: 15w / 15w; 6w / 6w. Matched converse-polarity control of PC17f querying the sealed strong coffee.

## Family: `knowledge_and_belief` (104 scenes, 162 pairs)

### KB01a (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `unmarked_box_open_vs_sealed` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:7/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_obs_sealed_contents` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04a`)

**Context1:** An unmarked box arrives for Maya, and she opens it to look inside.

**Context2:** An unmarked box arrives for Maya, and she leaves it sealed.

**Target1:** Maya knows what is inside the box.

**Target2:** Maya does not know what is inside the box.

Review: 13w / 11w; 7w / 9w. Opening vs leaving an unmarked box sealed; forward match for KB04a.

### KB01b (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `porch_courier_watch_vs_sleep` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/10 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_obs_event` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo watches from the porch as a courier leaves a parcel by the gate.

**Context2:** Leo sleeps inside the house as a courier leaves a parcel by the gate.

**Target1:** Leo knows a parcel is by the gate.

**Target2:** Leo does not know a parcel is by the gate.

Review: 14w / 14w; 8w / 10w. Watching from the porch vs sleeping indoors; parent for KB01c.

### KB01c (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `porch_courier_watch_vs_sleep` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/10 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | regularity_id=`kb_obs_event` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB01b` | parent=`KB01b`)

**Context1:** Leo peers from the porch as a courier leaves a parcel by the gate.

**Context2:** Leo naps inside the house as a courier leaves a parcel by the gate.

**Target1:** Leo knows a parcel is by the gate.

**Target2:** Leo does not know a parcel is by the gate.

Review: 14w / 14w; 8w / 10w. Matched synonym-predicate control replacing watches/sleeps with peers/naps.

### KB01d (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `office_envelope_badge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_obs_badge_color` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04c`)

**Context1:** An envelope lands on Sam's desk, and he opens the flap to inspect the badge.

**Context2:** An envelope lands on Sam's desk, and he sets it aside still glued shut.

**Target1:** Sam knows the badge color.

**Target2:** Sam does not know the badge color.

Review: 15w / 14w; 5w / 7w. Office envelope opened vs glued shut; parent for KB01e and forward match for KB04c.

### KB01e (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `office_envelope_badge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`kb_obs_badge_color` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB01d` | parent=`KB01d`)

**Context1:** An envelope landed on Sam's desk, and he opened the flap to inspect the badge.

**Context2:** An envelope landed on Sam's desk, and he set it aside still glued shut.

**Target1:** Sam knew the badge color.

**Target2:** Sam did not know the badge color.

Review: 15w / 14w; 5w / 7w. Matched past-tense control of KB01d updating both contexts and targets.

### KB01f (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `cafe_tea_tin_label` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_obs_label` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Behind the counter, Clara turns the tea tin around and reads its printed label.

**Context2:** Behind the counter, Clara keeps the tea tin turned away with its label hidden.

**Target1:** Clara knows which tea is inside.

**Target2:** Clara does not know which tea is inside.

Review: 14w / 14w; 6w / 8w. Reading vs keeping a tea tin label hidden.

### KB01g (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `station_chalk_sign` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:8/10 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_obs_sign` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** At the station, Ravi steps onto the platform and checks the chalk sign.

**Context2:** At the station, Ravi stays inside the lobby far from the chalk sign.

**Target1:** Ravi knows what is written on the sign.

**Target2:** Ravi does not know what is written on the sign.

Review: 13w / 13w; 8w / 10w. Checking the station chalk sign vs staying inside the lobby.

### KB01h (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `gym_locker_peek` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_obs_closed_container` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04e`)

**Context1:** Zara unlocks her tall gym locker and peers inside before heading to class.

**Context2:** Zara walks right past her locked gym locker without ever opening the door.

**Target1:** Zara knows what sits in her locker.

**Target2:** Zara has no idea what sits in her locker.

Review: 13w / 13w; 7w / 9w. Unlocking and peering inside vs walking past locked locker; parent for KB01i and forward match for KB04e.

### KB01i (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `gym_locker_peek` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/9 | control=`irrelevant_change` | irrelevant_change=`carried_item` | setting=`school_study` | regularity_id=`kb_obs_closed_container` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB01h` | parent=`KB01h`)

**Context1:** Carrying a blue notebook, Zara unlocks her tall gym locker and peers inside before class.

**Context2:** Carrying a blue notebook, Zara walks right past her locked gym locker without opening it.

**Target1:** Zara knows what sits in her locker.

**Target2:** Zara has no idea what sits in her locker.

Review: 15w / 15w; 7w / 9w. Matched irrelevant-change control adding a carried notebook.

### KB01j (skill=`epistemic_access_and_ignorance` | sub=`direct_observation_to_knowledge` | `trail_pails_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`kb_obs_sealed_contents` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beside the stream, Hana opens the green pail while Mia keeps the yellow pail shut.

**Context2:** Beside the stream, Mia opens the green pail while Hana keeps the yellow pail shut.

**Target1:** Hana knows what sits in the green pail.

**Target2:** Mia knows what sits in the green pail.

Review: 15w / 15w; 8w / 8w. Exact word-bag binding control swapping who opened the green pail.

### KB02a (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `sealed_door_code_note` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_testimony_note` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04f`)

**Context1:** A sealed note lists the new door code, and Nora reads it.

**Context2:** A sealed note lists the new door code, and Nora leaves it sealed.

**Target1:** Nora knows the new door code.

**Target2:** Nora does not know the new door code.

Review: 12w / 13w; 6w / 8w. Reading vs leaving a sealed note unread; forward match for KB04f.

### KB02b (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `coach_practice_time` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_testimony_schedule` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04b`)

**Context1:** The coach changes the practice time and tells Owen right before leaving the gym.

**Context2:** The coach changes the practice time and forgets to tell Owen before leaving.

**Target1:** Owen knows the new practice time.

**Target2:** Owen does not know the new practice time.

Review: 14w / 13w; 6w / 8w. Verbal testimony vs forgetting to tell; parent for KB02c and forward match for KB04b.

### KB02c (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `coach_practice_time` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/8 | control=`context_voice` | context_voice=`passive` | setting=`sport_recreation` | regularity_id=`kb_testimony_schedule` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB02b` | parent=`KB02b`)

**Context1:** The practice time is changed by the coach, and Owen is told right before leaving.

**Context2:** The practice time is changed by the coach, and Owen is never told before leaving.

**Target1:** Owen knows the new practice time.

**Target2:** Owen does not know the new practice time.

Review: 15w / 15w; 6w / 8w. Matched passive-voice control of KB02b.

### KB02d (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `voicemail_dinner_soup` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_testimony_message` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali plays the voicemail from his sister naming which soup she bought for dinner.

**Context2:** Ali deletes the unheard voicemail from his sister before ever playing the message.

**Target1:** Ali knows which soup his sister bought.

**Target2:** Ali does not know which soup his sister bought.

Review: 14w / 13w; 7w / 9w. Playing vs deleting an unheard voicemail; parent for KB02e.

### KB02e (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `voicemail_dinner_soup` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/8 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`household` | regularity_id=`kb_testimony_message` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB02d` | parent=`KB02d`)

**Context1:** Ali plays the voicemail from his sister naming which soup she bought for dinner.

**Context2:** Ali deletes the unheard voicemail from his sister before ever playing the message.

**Target1:** Ali learned which soup his sister bought.

**Target2:** Ali remains unaware which soup his sister bought.

Review: 14w / 13w; 7w / 8w. Matched target-synonym control replacing knows / does not know.

### KB02f (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `baker_tart_filling` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_testimony_verbal_update` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The baker leans over and tells Jude which tart holds plum jam.

**Context2:** The baker rushes out without telling Jude which tart holds plum jam.

**Target1:** Jude knows which tart holds plum jam.

**Target2:** Jude is unsure which tart holds plum jam.

Review: 12w / 12w; 7w / 8w. Direct baker testimony vs leaving without telling; parent for KB02g.

### KB02g (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `baker_tart_filling` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:7/8 | control=`irrelevant_change` | irrelevant_change=`clean_plate` | setting=`shop_cafe` | regularity_id=`kb_testimony_verbal_update` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB02f` | parent=`KB02f`)

**Context1:** The baker sets down a plate and tells Jude which tart holds plum jam.

**Context2:** The baker sets down a plate and leaves without telling Jude which tart holds plum jam.

**Target1:** Jude knows which tart holds plum jam.

**Target2:** Jude is unsure which tart holds plum jam.

Review: 14w / 16w; 7w / 8w. Matched irrelevant-change control adding a neutral action.

### KB02h (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `teacher_essay_prompt` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/14, T:5/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_testimony_written_prompt` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After picking the essay prompt, the teacher writes it on the board for Priya to read.

**Context2:** After picking the essay prompt, the teacher keeps the sheet folded away from Priya.

**Target1:** Priya knows the essay prompt.

**Target2:** Priya does not know the essay prompt.

Review: 16w / 14w; 5w / 7w. Board announcement vs folded private sheet in classroom.

### KB02i (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `concourse_track_update` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:7/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_testimony_verbal_update` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB04h`)

**Context1:** The guard tells Kate which track carries the express train.

**Context2:** The guard stays silent while Kate waits for the express train.

**Target1:** Kate knows which track the train uses.

**Target2:** Kate does not know which track the train uses.

Review: 10w / 11w; 7w / 9w. Guard testimony vs silence about the express train; forward match for KB04h.

### KB02j (skill=`epistemic_access_and_ignorance` | sub=`testimony_and_messages_to_knowledge` | `trail_guide_cabin_text` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`kb_testimony_message` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The trail guide texts Ben the cabin code while Eli loses signal.

**Context2:** The trail guide texts Eli the cabin code while Ben loses signal.

**Target1:** Ben knows the cabin code.

**Target2:** Eli knows the cabin code.

Review: 12w / 12w; 5w / 5w. Exact word-bag binding control swapping message recipient vs dead signal.

### KB03a (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `two_bags_red_ball` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/9 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_uncertain_candidates` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** One of two closed bags holds the red ball, and Kate peers inside both bags.

**Context2:** One of two closed bags holds the red ball, and Kate only sees the outside.

**Target1:** Kate knows which bag holds the red ball.

**Target2:** Kate is unsure which bag holds the red ball.

Review: 15w / 15w; 8w / 9w. Checking inside vs outer view only; parent for KB03b.

### KB03b (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `two_bags_red_ball` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_uncertain_candidates` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB03a` | parent=`KB03a`)

**Context1:** One of two closed bags holds the red ball, and Kate peers inside both bags.

**Context2:** One of two closed bags holds the red ball, and Kate only sees the outside.

**Target1:** Kate is sure which bag holds the red ball.

**Target2:** Kate cannot tell which bag holds the red ball.

Review: 15w / 15w; 9w / 9w. Matched target-synonym control replacing knows / is unsure.

### KB03c (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `porch_frosted_glass` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_uncertain_identity` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A visitor knocks at the porch, and Eli sees his neighbor through the clear glass.

**Context2:** A visitor knocks at the porch, and Eli sees only a shadow through frosted glass.

**Target1:** Eli knows who is at the door.

**Target2:** Eli is uncertain who is at the door.

Review: 15w / 15w; 7w / 8w. Clear glass vs frosted shadow; parent for KB03d.

### KB03d (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `porch_frosted_glass` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/8 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`kb_uncertain_identity` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB03c` | parent=`KB03c`)

**Context1:** A visitor knocked at the porch, and Eli saw his neighbor through the clear glass.

**Context2:** A visitor knocked at the porch, and Eli saw only a shadow through frosted glass.

**Target1:** Eli knew who was at the door.

**Target2:** Eli was uncertain who was at the door.

Review: 15w / 15w; 7w / 8w. Matched past-tense control of KB03c.

### KB03e (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `office_coin_palm` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_uncertain_outcome` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa flips a coin onto the desk and lifts her palm so Kenji sees the face.

**Context2:** Rosa flips a coin onto the desk and slaps her palm flat over the face.

**Target1:** Kenji knows how the coin landed.

**Target2:** Kenji has no clue how the coin landed.

Review: 16w / 15w; 6w / 8w. Lifted palm vs covered coin; parent for KB03f.

### KB03f (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `office_coin_palm` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/19, T:6/8 | control=`irrelevant_change` | irrelevant_change=`background_clock` | setting=`workplace` | regularity_id=`kb_uncertain_outcome` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB03e` | parent=`KB03e`)

**Context1:** Near a wall clock, Rosa flips a coin onto the desk and lifts her palm so Kenji sees the face.

**Context2:** Near a wall clock, Rosa flips a coin onto the desk and slaps her palm flat over the face.

**Target1:** Kenji knows how the coin landed.

**Target2:** Kenji has no clue how the coin landed.

Review: 20w / 19w; 6w / 8w. Matched irrelevant-change control adding a background wall clock.

### KB03g (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `cafe_two_mugs_mint` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_uncertain_candidates` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** One of two plain mugs holds mint tea, and Leo smells the rim of each cup.

**Context2:** One of two plain mugs holds mint tea, and Leo only spots matching lids on them.

**Target1:** Leo knows which mug holds mint tea.

**Target2:** Leo cannot tell which mug holds mint tea.

Review: 16w / 16w; 7w / 8w. Smelling rims vs matching closed lids on two mugs.

### KB03h (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `station_board_static` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/10 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_uncertain_display` | queried_property=`uncertainty` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya checks the lit display board showing the next ferry dock clearly.

**Context2:** Maya checks the flickering display board hiding the dock name in static.

**Target1:** Maya knows which dock the ferry leaves from.

**Target2:** Maya has no idea which dock the ferry leaves from.

Review: 12w / 12w; 8w / 10w. Clear ferry display vs static interference.

### KB03i (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `pine_bird_call` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_uncertain_identity` | queried_property=`uncertainty` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hearing a chirp in the pine, Amina spots the blue jay on an open branch.

**Context2:** Hearing a chirp in the pine, Amina sees only thick needles shaking high overhead.

**Target1:** Amina knows what bird made the call.

**Target2:** Amina is unsure what bird made the call.

Review: 15w / 14w; 7w / 8w. Clear bird sighting vs obscured needles; parent for KB03j.

### KB03j (skill=`epistemic_access_and_ignorance` | sub=`uncertainty_vs_certain_knowledge` | `pine_bird_call` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/8 | control=`context_voice` | context_voice=`passive` | setting=`outdoor_nature` | regularity_id=`kb_uncertain_identity` | queried_property=`uncertainty` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB03i` | parent=`KB03i`)

**Context1:** After a chirp in the pine, the blue jay is spotted by Amina on a branch.

**Context2:** After a chirp in the pine, only shaking needles are seen by Amina high overhead.

**Target1:** Amina knows what bird made the call.

**Target2:** Amina is unsure what bird made the call.

Review: 16w / 15w; 7w / 8w. Matched passive-voice control of KB03i.

### KB04a (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `secret_folder_code_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`kb_obs_sealed_contents` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB01a`)

**Context1:** Sam placed a secret code inside a folder and told nobody, yet Priya names the code.

**Context2:** Sam placed a secret code inside a folder and told nobody, and Priya cannot name it.

**Target1:** Priya opened the folder to read it.

**Target2:** Priya kept the folder closed.

Review: 16w / 16w; 7w / 5w. Reverse diagnosis of inspecting secret folder; parent for KB04j and cross-direction match for KB01a.

### KB04b (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `meeting_day_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`kb_testimony_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB02b`)

**Context1:** The boss quietly moved Friday's meeting to Monday, and Ben already knows the exact new day.

**Context2:** The boss quietly moved Friday's meeting to Monday, and Ben still thinks it is on Friday.

**Target1:** Someone told Ben about the change.

**Target2:** Nobody told Ben about the change.

Review: 16w / 16w; 6w / 6w. Reverse diagnosis of receiving testimony; parent for KB04i and cross-direction match for KB02b.

### KB04c (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `hidden_ribbon_color_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`kb_obs_badge_color` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB01d`)

**Context1:** The teacher sealed a ribbon inside a box without telling Owen, yet Owen knows its color.

**Context2:** The teacher sealed a ribbon inside a box without telling Owen, and Owen guesses blindly.

**Target1:** Owen peeked inside the box.

**Target2:** Owen never opened the box.

Review: 16w / 15w; 5w / 5w. Reverse diagnosis of peeking inside sealed box; parent for KB04d and cross-direction match for KB01d.

### KB04d (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `hidden_ribbon_color_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:6/6 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`kb_obs_badge_color` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB04c` | parent=`KB04c`)

**Context1:** The teacher sealed a ribbon inside a box without telling Owen, yet Owen knew its color.

**Context2:** The teacher sealed a ribbon inside a box without telling Owen, and Owen guessed blindly.

**Target1:** Owen had peeked inside the box.

**Target2:** Owen had never opened the box.

Review: 16w / 15w; 6w / 6w. Matched past-tense control of KB04c updating both contexts and targets.

### KB04e (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `closet_scarf_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`kb_obs_closed_container` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB01h`)

**Context1:** Kate hid a wrapped scarf in the hall closet silently, yet Leo knows the scarf sits inside.

**Context2:** Kate hid a wrapped scarf in the hall closet silently, and Leo cannot say what is inside.

**Target1:** Leo looked inside the closet.

**Target2:** Leo did not look inside.

Review: 17w / 17w; 5w / 5w. Reverse diagnosis of looking in hall closet; cross-direction match for KB01h.

### KB04f (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `sealed_recipe_card_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/17, T:7/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`kb_testimony_note` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB02a`)

**Context1:** The baker left the secret recipe card sealed on the counter, yet Jude repeats every step.

**Context2:** The baker left the secret recipe card sealed on the counter, and Jude knows none of it.

**Target1:** Jude opened the card to read it.

**Target2:** Jude left the card untouched.

Review: 16w / 17w; 7w / 5w. Reverse diagnosis of reading sealed recipe card; parent for KB04g and cross-direction match for KB02a.

### KB04g (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `sealed_recipe_card_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/17, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`kb_testimony_note` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB04f` | parent=`KB04f`)

**Context1:** The baker left the secret recipe card sealed on the counter, yet Jude repeats every step.

**Context2:** The baker left the secret recipe card sealed on the counter, and Jude knows none of it.

**Target1:** Jude unsealed and read the recipe card.

**Target2:** Jude kept the recipe card sealed.

Review: 16w / 17w; 7w / 6w. Matched target-synonym control of KB04f.

### KB04h (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `trail_detour_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`kb_testimony_verbal_update` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB02i`)

**Context1:** Before dawn, the ranger quietly marked a new creek detour, and Zara already takes the new path.

**Context2:** Before dawn, the ranger quietly marked a new creek detour, and Zara still walks the old path.

**Target1:** Someone informed Zara of the detour.

**Target2:** Nobody informed Zara of the detour.

Review: 17w / 17w; 6w / 6w. Reverse diagnosis of detour notice; cross-direction match for KB02i.

### KB04i (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `meeting_day_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`kb_testimony_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB04b` | parent=`KB04b`)

**Context1:** The boss quietly moved Friday's meeting to Monday, and Ben already knows the exact new day.

**Context2:** The boss quietly moved Friday's meeting to Monday, and Ben still thinks it is on Friday.

**Target1:** Ben heard from someone about the change.

**Target2:** Ben heard from nobody about the change.

Review: 16w / 16w; 7w / 7w. Matched target-synonym control of KB04b.

### KB04j (skill=`epistemic_access_and_ignorance` | sub=`reverse_epistemic_diagnosis` | `secret_folder_code_reverse` | design=`knowledge_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/18, T:7/5 | control=`irrelevant_change` | irrelevant_change=`coat_detail` | setting=`workplace` | regularity_id=`kb_obs_sealed_contents` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB04a` | parent=`KB04a`)

**Context1:** Wearing a grey coat, Sam placed a secret code inside a folder silently, yet Priya names it.

**Context2:** Wearing a grey coat, Sam placed a secret code inside a folder silently, and Priya cannot name it.

**Target1:** Priya opened the folder to read it.

**Target2:** Priya kept the folder closed.

Review: 17w / 18w; 7w / 5w. Matched irrelevant-change control adding Sam's coat color.

### KB05a (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `office_report_desk_to_shelf` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_persist_move_location` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB08b`)

**Context1:** Hana thinks the report is on the desk. She watches while Sam moves it to the shelf.

**Context2:** Hana thinks the report is on the desk. She is outside while Sam moves it to the shelf.

**Target1:** Hana thinks the report is on the shelf.

**Target2:** Hana thinks the report is on the desk.

Review: 17w / 18w; 8w / 8w. Office report moved from desk to shelf watched vs outside; parent for KB05c and forward match for KB08b.

### KB05b (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `shuttle_plaza_to_bridge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/18, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_persist_schedule_stop` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi expects the shuttle at the plaza. He hears the driver move it to the bridge.

**Context2:** Ravi expects the shuttle at the plaza. He is away when the driver moves it to the bridge.

**Target1:** Ravi expects the shuttle at the bridge.

**Target2:** Ravi expects the shuttle at the plaza.

Review: 16w / 18w; 7w / 7w. Shuttle stop changed heard vs away; parent for KB05e.

### KB05c (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `office_report_desk_to_shelf` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`workplace` | regularity_id=`kb_persist_move_location` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB05a` | parent=`KB05a`)

**Context1:** Hana thinks the report is on the desk. She watches as it is moved to the shelf.

**Context2:** Hana thinks the report is on the desk. She is outside while it is moved to the shelf.

**Target1:** Hana thinks the report is on the shelf.

**Target2:** Hana thinks the report is on the desk.

Review: 17w / 18w; 8w / 8w. Matched passive-voice control of KB05a.

### KB05d (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `kitchen_keys_bowl_to_hook` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/18, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_persist_home_item` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB08a`)

**Context1:** Omar assumes the keys sit in the bowl. He watches Mia hang them on the hook.

**Context2:** Omar assumes the keys sit in the bowl. He naps upstairs while Mia hangs them on the hook.

**Target1:** Omar assumes the keys hang on the hook.

**Target2:** Omar assumes the keys sit in the bowl.

Review: 16w / 18w; 8w / 8w. Keys moved from bowl to hook watched vs upstairs; forward match for KB08a.

### KB05e (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `shuttle_plaza_to_bridge` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/18, T:7/7 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`kb_persist_schedule_stop` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB05b` | parent=`KB05b`)

**Context1:** Ravi expected the shuttle at the plaza. He heard the driver move it to the bridge.

**Context2:** Ravi expected the shuttle at the plaza. He was away when the driver moved it to the bridge.

**Target1:** Ravi expected the shuttle at the bridge.

**Target2:** Ravi expected the shuttle at the plaza.

Review: 16w / 18w; 7w / 7w. Matched past-tense control of KB05b updating both contexts and targets.

### KB05f (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `cafe_syrup_shelf_to_counter` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/19, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_persist_cafe_item` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB08c`)

**Context1:** Maya believes the jar stands on the shelf. She sees the cook carry it to the counter.

**Context2:** Maya believes the jar stands on the shelf. She steps outside while the cook carries it to the counter.

**Target1:** Maya believes the jar is on the counter.

**Target2:** Maya believes the jar is on the shelf.

Review: 17w / 19w; 8w / 8w. Maya watches the jar move from shelf to counter or steps outside; forward match for KB08c.

### KB05g (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `office_binder_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`workplace` | regularity_id=`kb_persist_move_location` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ben and Eli expect the map indoors; Ben watches Owen put it in the crate, while Eli leaves.

**Context2:** Ben and Eli expect the map indoors; Eli watches Owen put it in the crate, while Ben leaves.

**Target1:** Ben thinks the map is in the crate.

**Target2:** Eli thinks the map is in the crate.

Review: 18w / 18w; 8w / 8w. Exact word-bag binding control swapping who watched Owen move the map vs left.

### KB05h (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `lab_microscope_cart_to_bench` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/20, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_persist_school_item` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB08e`)

**Context1:** Nora is sure the lens rests on the cart. She watches the clerk slide it onto the bench.

**Context2:** Nora is sure the lens rests on the cart. She steps out while the clerk slides it onto the bench.

**Target1:** Nora thinks the lens is on the bench.

**Target2:** Nora thinks the lens is on the cart.

Review: 18w / 20w; 8w / 8w. Classroom lens moved cart to bench watched vs away; forward match for KB08e.

### KB05i (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `camp_lantern_table_to_tent` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/18, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_persist_trail_spot` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB08h`)

**Context1:** Jude assumes the lantern hangs on the pine. He watches Ali carry it inside the tent.

**Context2:** Jude assumes the lantern hangs on the pine. He fetches wood while Ali carries it inside the tent.

**Target1:** Jude thinks the lantern is in the tent.

**Target2:** Jude thinks the lantern hangs on the pine.

Review: 16w / 18w; 8w / 8w. Camp lantern moved watched vs fetching wood; parent for KB05j and forward match for KB08h.

### KB05j (skill=`belief_persistence_and_false_belief` | sub=`unseen_change_belief_persistence` | `camp_lantern_table_to_tent` | design=`access_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/19, T:8/8 | control=`irrelevant_change` | irrelevant_change=`evening_breeze` | setting=`outdoor_nature` | regularity_id=`kb_persist_trail_spot` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB05i` | parent=`KB05i`)

**Context1:** Under a cool breeze, Jude assumes the lantern hangs on the pine. He watches Ali move it into the tent.

**Context2:** Under a cool breeze, Jude assumes the lantern hangs on the pine. He fetches wood while Ali moves it.

**Target1:** Jude thinks the lantern is in the tent.

**Target2:** Jude thinks the lantern hangs on the pine.

Review: 20w / 19w; 8w / 8w. Matched irrelevant-change control adding a cool breeze.

### KB06a (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `bakery_tray_counter_to_rack` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara watches the baker put the tray on the counter. Later, she misses him moving it to the rack.

**Context2:** Clara misses the baker putting the tray on the counter. Later, she misses him moving it to the rack.

**Target1:** Clara thinks the tray is on the counter.

**Target2:** Clara has no idea where the tray is.

Review: 19w / 19w; 8w / 8w. Saw initial counter placement vs missed both placements; parent for KB06d.

### KB06b (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `art_class_gym_to_studio` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_fb_vs_ignorance_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara read the old poster listing art in the gym. Afterward, she missed the change to the studio.

**Context2:** Zara skipped the old poster listing art in the gym. Afterward, she missed the change to the studio.

**Target1:** Zara assumes art class is in the gym.

**Target2:** Zara is unsure where art class is held.

Review: 18w / 18w; 8w / 8w. Read old poster vs skipped both; parent for KB06f.

### KB06c (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `office_folder_bin_to_safe` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben saw the ledger put in the bin. When someone shifted it to the safe, Ben was away.

**Context2:** Ben missed the ledger going in the bin. When someone shifted it to the safe, Ben was away.

**Target1:** Ben believes the ledger is in the bin.

**Target2:** Ben has no clue where the ledger is.

Review: 18w / 18w; 8w / 8w. Saw initial bin drop vs missed both moves with symmetric When framing; parent for KB06h.

### KB06d (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `bakery_tray_counter_to_rack` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:8/8 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB06a` | parent=`KB06a`)

**Context1:** Clara watched the baker put the tray on the counter. Later, she missed him moving it to the rack.

**Context2:** Clara missed the baker putting the tray on the counter. Later, she missed him moving it to the rack.

**Target1:** Clara thought the tray was on the counter.

**Target2:** Clara had no idea where the tray was.

Review: 19w / 19w; 8w / 8w. Matched past-tense control of KB06a.

### KB06e (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `attic_trunk_porch_to_shed` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:9/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya helped put the toolbox on the porch. She missed her brother moving it to the shed.

**Context2:** Priya missed someone putting the toolbox on the porch. She missed her brother moving it to the shed.

**Target1:** Priya expects the toolbox to be on the porch.

**Target2:** Priya has no idea where the toolbox is.

Review: 17w / 18w; 9w / 8w. Helped place on porch vs missed both moves.

### KB06f (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `art_class_gym_to_studio` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:9/8 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`school_study` | regularity_id=`kb_fb_vs_ignorance_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB06b` | parent=`KB06b`)

**Context1:** Zara read the old poster listing art in the gym. Afterward, she missed the change to the studio.

**Context2:** Zara skipped the old poster listing art in the gym. Afterward, she missed the change to the studio.

**Target1:** Zara expects art class to meet in the gym.

**Target2:** Zara is uncertain where art class meets now.

Review: 18w / 18w; 9w / 8w. Matched target-synonym control replacing assumes / is unsure.

### KB06g (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `pier_boat_dock_to_cove` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:9/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_fb_vs_ignorance_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya saw the ferry dock at pier one. While indoors, she missed its move to bay three.

**Context2:** Maya missed the ferry docking at pier one. While indoors, she missed its move to bay three.

**Target1:** Maya is sure the ferry sits at pier one.

**Target2:** Maya has no idea where the ferry sits.

Review: 17w / 17w; 9w / 8w. Saw first dock vs missed both moves.

### KB06h (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `office_folder_bin_to_safe` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:8/8 | control=`irrelevant_change` | irrelevant_change=`coffee_cup` | setting=`workplace` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB06c` | parent=`KB06c`)

**Context1:** Holding coffee, Ben saw the ledger put in the bin. When someone shifted it to the safe, Ben was away.

**Context2:** Holding coffee, Ben missed the ledger going in the bin. When someone shifted it to the safe, Ben was away.

**Target1:** Ben believes the ledger is in the bin.

**Target2:** Ben has no clue where the ledger is.

Review: 20w / 20w; 8w / 8w. Matched irrelevant-change control adding coffee.

### KB06i (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `court_rackets_bag_to_bench` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali saw his friend leave the balls in the locker. When someone carried them to the court, Ali was outside.

**Context2:** Ali missed his friend leaving the balls in the locker. When someone carried them to the court, Ali was outside.

**Target1:** Ali thinks the balls are in the locker.

**Target2:** Ali has no clue where the balls are.

Review: 20w / 20w; 8w / 8w. Saw locker placement vs missed both moves; parent for KB06j.

### KB06j (skill=`belief_persistence_and_false_belief` | sub=`false_belief_vs_ignorance` | `court_rackets_bag_to_bench` | design=`history_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:8/8 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_fb_vs_ignorance` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB06i` | parent=`KB06i`)

**Context1:** Ali saw his friend leave the balls in the locker. When someone carried them to the court, Ali was outside.

**Context2:** Ali missed his friend leaving the balls in the locker. When someone carried them to the court, Ali was outside.

**Target1:** Ali assumes the balls sit in the locker.

**Target2:** Ali is unsure where the balls sit now.

Review: 20w / 20w; 8w / 8w. Matched target-synonym control of KB06i.

### KB07a (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `trailhead_bridge_sign` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_misleading_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Out of sight, the bridge is broken; Amina reads an old trailhead sign calling it passable.

**Context2:** Out of sight, the bridge is broken; Amina reads a new trailhead sign calling it shut.

**Target1:** Amina believes the bridge is open.

**Target2:** Amina believes the bridge is closed.

Review: 16w / 16w; 6w / 6w. Out-of-sight broken bridge with old passable vs new shut sign; parent for KB07d.

### KB07b (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `practice_rain_note` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_misleading_note` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rain moved practice indoors. Before leaving home, Kenji reads an old note listing the park lawn.

**Context2:** Rain moved practice indoors. Before leaving home, Kenji reads a new note listing the rec center.

**Target1:** Kenji expects practice to be outside.

**Target2:** Kenji expects practice to be inside.

Review: 16w / 16w; 6w / 6w. Before leaving home, old lawn note vs new center note; parent for KB07f.

### KB07c (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `office_printer_card` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_misleading_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Out of view, the copy room stands empty; Rosa reads an old schedule showing a crowd inside.

**Context2:** Out of view, the copy room stands empty; Rosa reads a live screen showing zero staff inside.

**Target1:** Rosa assumes the copy room is busy.

**Target2:** Rosa assumes the copy room is free.

Review: 17w / 17w; 7w / 7w. Out-of-view copy room with outdated busy schedule vs live empty screen.

### KB07d (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `trailhead_bridge_sign` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`kb_misleading_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB07a` | parent=`KB07a`)

**Context1:** Out of sight, the bridge was broken; Amina read an old trailhead sign calling it passable.

**Context2:** Out of sight, the bridge was broken; Amina read a new trailhead sign calling it shut.

**Target1:** Amina believed the bridge was open.

**Target2:** Amina believed the bridge was closed.

Review: 16w / 16w; 6w / 6w. Matched past-tense control of KB07a.

### KB07e (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `cafe_pie_chalkboard` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_misleading_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Inside the back oven, the berry tart just ran out; Leo reads an unwashed sign still offering it.

**Context2:** Inside the back oven, the berry tart just ran out; Leo reads a fresh chalkboard crossing it off.

**Target1:** Leo thinks the bakery has berry tart.

**Target2:** Leo thinks the bakery is out of tart.

Review: 18w / 18w; 7w / 8w. Unobserved kitchen inventory with stale sign vs crossed-off board.

### KB07f (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `practice_rain_note` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`synonym_predicate` | synonym_predicate=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_misleading_note` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB07b` | parent=`KB07b`)

**Context1:** Rain moved practice indoors. Before leaving home, Kenji checks an old note naming the park lawn.

**Context2:** Rain moved practice indoors. Before leaving home, Kenji checks a new note naming the rec center.

**Target1:** Kenji expects practice to be outside.

**Target2:** Kenji expects practice to be inside.

Review: 16w / 16w; 6w / 6w. Matched synonym-predicate control replacing reads/listing with checks/naming.

### KB07g (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `library_desk_lamp_status` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_misleading_note` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Across campus, the study hall stays locked; Owen views an old calendar claiming it unlocks until midnight.

**Context2:** Across campus, the study hall stays locked; Owen views a revised calendar claiming it shuts after dusk.

**Target1:** Owen thinks the hall stays open late.

**Target2:** Owen thinks the hall shuts early today.

Review: 17w / 17w; 7w / 7w. Across campus, old vs revised library schedule.

### KB07h (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `ferry_fog_poster` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_misleading_sign` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Out past the harbor, dense fog halted boats; Kate reads a morning flyer promising normal sailings.

**Context2:** Out past the harbor, dense fog halted boats; Kate reads a harbor alert warning boats stopped.

**Target1:** Kate assumes ferries are still running.

**Target2:** Kate assumes ferries are paused now.

Review: 16w / 16w; 6w / 6w. Remote harbor fog with outdated flyer vs live alert.

### KB07i (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `swim_pool_heater_email` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_misleading_note` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Before reaching the pool, Nora sees an old email saying the cold heater works; today the water froze cold.

**Context2:** Before reaching the pool, Nora sees a fresh email saying the heater failed; today the water froze cold.

**Target1:** Nora expects the pool water to feel warm.

**Target2:** Nora expects the pool water to feel icy.

Review: 19w / 18w; 8w / 8w. Old vs fresh pool email before arrival; parent for KB07j.

### KB07j (skill=`belief_persistence_and_false_belief` | sub=`misleading_cue_or_outdated_report` | `swim_pool_heater_email` | design=`report_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | control=`irrelevant_change` | irrelevant_change=`swim_goggles` | setting=`sport_recreation` | regularity_id=`kb_misleading_note` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB07i` | parent=`KB07i`)

**Context1:** Carrying goggles, Nora sees an old email saying the heater works before arriving; today the water froze cold.

**Context2:** Carrying goggles, Nora sees a fresh email saying the heater failed before arriving; today the water froze cold.

**Target1:** Nora expects the pool water to feel warm.

**Target2:** Nora expects the pool water to feel icy.

Review: 18w / 18w; 8w / 8w. Matched irrelevant-change control adding swim goggles.

### KB08a (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `keys_bowl_hook_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:7/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`kb_persist_home_item` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB05d`)

**Context1:** After Mia moved the keys from the bowl to the hook, Omar thinks they are in the bowl.

**Context2:** After Mia moved the keys from the bowl to the hook, Omar thinks they are on the hook.

**Target1:** Omar did not learn about the move.

**Target2:** Omar learned about the move.

Review: 18w / 18w; 7w / 5w. Explicit post-move belief diagnosing ignorance vs awareness; parent for KB08d and cross-direction match for KB05d.

### KB08b (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `office_meeting_move_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`kb_persist_move_location` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB05a`)

**Context1:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the lobby.

**Context2:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the studio.

**Target1:** Ben missed the room update.

**Target2:** Ben got the room update.

Review: 18w / 18w; 5w / 5w. Reverse diagnosis of missed vs received office room update; parent for KB08f and cross-direction match for KB05a.

### KB08c (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `bakery_jar_move_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:20/20, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`kb_persist_cafe_item` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB05f`)

**Context1:** After the cook carried the syrup from the shelf to the counter, Eli checks the shelf with nobody else around.

**Context2:** After the cook carried the syrup from the shelf to the counter, Eli checks the counter with nobody else around.

**Target1:** Eli was away during the move.

**Target2:** Eli saw the cook move it.

Review: 20w / 20w; 6w / 6w. Reverse diagnosis of watching cafe jar move; cross-direction match for KB05f.

### KB08d (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `keys_bowl_hook_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:7/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`kb_persist_home_item` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB08a` | parent=`KB08a`)

**Context1:** After Mia moved the keys from the bowl to the hook, Omar thought they were in the bowl.

**Context2:** After Mia moved the keys from the bowl to the hook, Omar thought they were on the hook.

**Target1:** Omar had not learned about the move.

**Target2:** Omar had learned about the move.

Review: 18w / 18w; 7w / 6w. Matched past-tense control of KB08a.

### KB08e (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `lab_cart_bench_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`kb_persist_school_item` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB05h`)

**Context1:** After the clerk slid the lens from the cart to the bench, Clara assumes it rests on the cart.

**Context2:** After the clerk slid the lens from the cart to the bench, Clara assumes it rests on the bench.

**Target1:** Clara remained unaware of the change.

**Target2:** Clara became aware of the change.

Review: 19w / 19w; 6w / 6w. Reverse diagnosis of awareness after lab move; parent for KB08g and cross-direction match for KB05h.

### KB08f (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `office_meeting_move_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`kb_persist_move_location` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB08b` | parent=`KB08b`)

**Context1:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the lobby.

**Context2:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the studio.

**Target1:** Ben did not hear about the change.

**Target2:** Ben heard about the new room.

Review: 18w / 18w; 7w / 6w. Matched target-synonym control of KB08b.

### KB08g (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `lab_cart_bench_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`irrelevant_change` | irrelevant_change=`notebook_color` | setting=`school_study` | regularity_id=`kb_persist_school_item` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB08e` | parent=`KB08e`)

**Context1:** After the clerk slid the lens from cart to bench, Clara checks her green notes and assumes the cart.

**Context2:** After the clerk slid the lens from cart to bench, Clara checks her green notes and assumes the bench.

**Target1:** Clara remained unaware of the change.

**Target2:** Clara became aware of the change.

Review: 19w / 19w; 6w / 6w. Matched irrelevant-change control adding green notes.

### KB08h (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `camp_lantern_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/17, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`kb_persist_trail_spot` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`KB05i`)

**Context1:** After Ali carried the lantern inside the tent silently, Leo believes it still hangs outside on the pine.

**Context2:** After Ali carried the lantern inside the tent silently, Leo believes it sits inside the tent now.

**Target1:** Leo never saw Ali move it.

**Target2:** Leo watched Ali move it inside.

Review: 18w / 17w; 6w / 6w. Reverse diagnosis of seeing camp lantern move; cross-direction match for KB05i.

### KB08i (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `station_platform_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`kb_persist_schedule_stop` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After the guard switched the train from bay one to bay four, Maya expects bay one.

**Context2:** After the guard switched the train from bay one to bay four, Maya expects bay four.

**Target1:** Maya was not told the update.

**Target2:** Maya was told the new bay.

Review: 16w / 16w; 6w / 6w. Reverse diagnosis of bay update at station; parent for KB08j.

### KB08j (skill=`belief_persistence_and_false_belief` | sub=`reverse_false_belief_diagnosis` | `station_platform_reverse` | design=`belief_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`kb_persist_schedule_stop` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB08i` | parent=`KB08i`)

**Context1:** After the guard switched the train from bay one to bay four, Maya expects bay one.

**Context2:** After the guard switched the train from bay one to bay four, Maya expects bay four.

**Target1:** Maya missed the platform announcement.

**Target2:** Maya caught the platform announcement.

Review: 16w / 16w; 5w / 5w. Matched target-synonym control replacing was/was not told.

### KB09a (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `office_printer_jam_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam assumes the office printer is jammed. When he checks it, clean pages slide out smoothly.

**Context2:** Sam assumes the office printer is jammed. When he checks it, crumpled paper sits stuck inside.

**Target1:** Sam believes the printer works fine.

**Target2:** Sam believes the printer is jammed.

Review: 16w / 16w; 6w / 6w. Confirming vs disconfirming office printer inspection with When framing; parent for KB09c.

### KB09b (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `camp_tent_weather_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya expects rain at camp. After unzipping the tent, she sees golden light on dry grass.

**Context2:** Maya expects rain at camp. After unzipping the tent, she sees heavy drops on soaked grass.

**Target1:** Maya believes the weather is sunny.

**Target2:** Maya believes the weather is rainy.

Review: 16w / 16w; 6w / 6w. Unzipping camp tent with After framing; parent for KB09e.

### KB09c (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `office_printer_jam_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB09a` | parent=`KB09a`)

**Context1:** Sam assumed the office printer was jammed. When he checked it, clean pages slid out smoothly.

**Context2:** Sam assumed the office printer was jammed. When he checked it, crumpled paper sat stuck inside.

**Target1:** Sam believed the printer worked fine.

**Target2:** Sam believed the printer was jammed.

Review: 16w / 16w; 6w / 6w. Matched past-tense control of KB09a.

### KB09d (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `kitchen_fridge_milk_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_revise_container` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB12b`)

**Context1:** Priya assumes the milk jug is full. Once she lifts it from the fridge, it feels nearly weightless.

**Context2:** Priya assumes the milk jug is full. Once she lifts it from the fridge, it feels heavy and full.

**Target1:** Priya thinks the jug is nearly empty.

**Target2:** Priya thinks the jug is still full.

Review: 18w / 19w; 7w / 7w. Lifting milk jug with Once framing; forward match for KB12b.

### KB09e (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `camp_tent_weather_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | control=`irrelevant_change` | irrelevant_change=`wool_scarf` | setting=`outdoor_nature` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB09b` | parent=`KB09b`)

**Context1:** Maya expects rain at camp. Wearing a wool scarf, she unzips the tent and sees golden light on dry grass.

**Context2:** Maya expects rain at camp. Wearing a wool scarf, she unzips the tent and sees heavy drops on soaked grass.

**Target1:** Maya believes the weather is sunny.

**Target2:** Maya believes the weather is rainy.

Review: 20w / 20w; 6w / 6w. Matched irrelevant-change control adding a wool scarf.

### KB09f (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `cafe_pie_window_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Walking past the bakery window, Hana sees warm light and seated guests. Earlier, she thought the bakery closed early.

**Context2:** Walking past the bakery window, Hana sees dark rooms and stacked chairs. Earlier, she thought the bakery closed early.

**Target1:** Hana thinks the bakery is open.

**Target2:** Hana thinks the bakery is closed.

Review: 19w / 19w; 6w / 6w. Opening direct observation past cafe window; parent for KB09g.

### KB09g (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `cafe_pie_window_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB09f` | parent=`KB09f`)

**Context1:** Walking past the bakery window, Hana sees warm light and seated guests. Earlier, she thought the bakery closed early.

**Context2:** Walking past the bakery window, Hana sees dark rooms and stacked chairs. Earlier, she thought the bakery closed early.

**Target1:** Hana realizes the bakery is still serving.

**Target2:** Hana realizes the bakery already shut down.

Review: 19w / 19w; 7w / 7w. Matched target-synonym control of KB09f.

### KB09h (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `library_seat_check` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli expects the study hall to be crowded. Opening the door, he sees every chair empty.

**Context2:** Eli expects the study hall to be crowded. Opening the door, he sees every chair taken.

**Target1:** Eli believes the room is empty.

**Target2:** Eli believes the room is full.

Review: 16w / 16w; 6w / 6w. Checking library study hall doors for empty vs full chairs.

### KB09i (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `tennis_court_puddles` | design=`evidence_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo is sure the tennis court stayed wet. When he steps onto the baseline, rough chalk dust crunches underfoot.

**Context2:** Leo is sure the tennis court stayed wet. When he steps onto the baseline, cold puddles splash underfoot.

**Target1:** Leo believes the court is dry.

**Target2:** Leo believes the court is wet.

Review: 19w / 18w; 6w / 6w. Stepping onto tennis baseline with When framing.

### KB09j (skill=`belief_revision_from_evidence` | sub=`direct_evidence_belief_revision` | `park_bench_paint_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`kb_revise_direct_obs` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Both Ben and Jude expect dry benches; Ben touches damp fresh paint, while Jude touches dry old wood.

**Context2:** Both Ben and Jude expect dry benches; Jude touches damp fresh paint, while Ben touches dry old wood.

**Target1:** Ben believes his bench has wet paint.

**Target2:** Jude believes his bench has wet paint.

Review: 18w / 18w; 7w / 7w. Exact word-bag binding control swapping who felt fresh paint vs dry wood.

### KB10a (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `cafe_muffins_sold_out` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo is sure the cafe still has muffins. Moments later, the baker tells him the last tray sold out.

**Context2:** Leo is sure the cafe still has muffins. Moments later, the baker tells him a fresh tray came out.

**Target1:** Leo believes the muffins are gone.

**Target2:** Leo believes muffins are available.

Review: 19w / 19w; 6w / 5w. Baker counter-report vs confirming report on muffins; parent for KB10d.

### KB10b (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `noon_bus_delay_clerk` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_revise_schedule` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora expects the noon bus on time. When she reaches the counter, the clerk announces a long delay.

**Context2:** Nora expects the noon bus on time. When she reaches the counter, the clerk announces an on-time arrival.

**Target1:** Nora thinks the bus is running late.

**Target2:** Nora thinks the bus is on schedule.

Review: 18w / 18w; 7w / 7w. Clerk announcing delay vs on-time arrival with When framing; parent for KB10f.

### KB10c (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `office_budget_meeting_update` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:7/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_revise_schedule` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB12a`)

**Context1:** Jude reads the manager's message moving the meeting to three. Earlier, he assumed the meeting was at noon.

**Context2:** Jude reads the manager's message confirming the noon slot. Earlier, he assumed the meeting was at noon.

**Target1:** Jude expects the meeting in the afternoon.

**Target2:** Jude still expects a noon meeting.

Review: 18w / 17w; 7w / 6w. Opening read message shifting vs confirming noon meeting; forward match for KB12a.

### KB10d (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `cafe_muffins_sold_out` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/5 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB10a` | parent=`KB10a`)

**Context1:** Leo was sure the cafe still had muffins. Moments later, the baker told him the last tray sold out.

**Context2:** Leo was sure the cafe still had muffins. Moments later, the baker told him a fresh tray came out.

**Target1:** Leo believed the muffins were gone.

**Target2:** Leo believed muffins were available.

Review: 19w / 19w; 6w / 5w. Matched past-tense control of KB10a.

### KB10e (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `parcel_delivery_neighbor` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/20, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina assumes her parcel came early. When she calls home, her brother says the truck never reached their street.

**Context2:** Amina assumes her parcel came early. When she calls home, her brother says the driver left it on the porch.

**Target1:** Amina thinks the parcel has not arrived.

**Target2:** Amina thinks the parcel already arrived.

Review: 19w / 20w; 7w / 6w. Brother reporting missed vs completed delivery with When framing.

### KB10f (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `noon_bus_delay_clerk` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`street_transit` | regularity_id=`kb_revise_schedule` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB10b` | parent=`KB10b`)

**Context1:** Nora expects the noon bus on time. When she reaches the counter, a long delay is announced by the clerk.

**Context2:** Nora expects the noon bus on time. When she reaches the counter, an on-time arrival is announced by the clerk.

**Target1:** Nora thinks the bus is running late.

**Target2:** Nora thinks the bus is on schedule.

Review: 20w / 20w; 7w / 7w. Matched passive-voice control of KB10b.

### KB10g (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `clinic_nurse_hours` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi believes the clinic closes at four. Inside, the nurse tells him it stays open tonight.

**Context2:** Ravi believes the clinic closes at four. Inside, the nurse tells him it still closes at four.

**Target1:** Ravi thinks the clinic stays open late.

**Target2:** Ravi thinks the clinic closes at four.

Review: 16w / 17w; 7w / 7w. Nurse counter-testimony vs confirmation; parent for KB10h.

### KB10h (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `clinic_nurse_hours` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/19, T:7/7 | control=`irrelevant_change` | irrelevant_change=`hall_badge` | setting=`school_study` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB10g` | parent=`KB10g`)

**Context1:** Ravi believes the clinic closes at four. Wearing a hall badge inside, he hears the nurse say it stays open.

**Context2:** Ravi believes the clinic closes at four. Wearing a hall badge inside, he hears it still closes at four.

**Target1:** Ravi thinks the clinic stays open late.

**Target2:** Ravi thinks the clinic closes at four.

Review: 20w / 19w; 7w / 7w. Matched irrelevant-change control adding a hall badge.

### KB10i (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `park_ranger_trail_open` | design=`testimony_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/19, T:7/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_revise_testimony` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB12h`)

**Context1:** Zara thinks the ridge trail is muddy. After she asks, the park guide says crews spread dry gravel over it.

**Context2:** Zara thinks the ridge trail is muddy. After she asks, the park guide says rain left deep mud there.

**Target1:** Zara expects dry footing on the ridge.

**Target2:** Zara still expects muddy trails today.

Review: 20w / 19w; 7w / 6w. Guide updating trail footing with After framing; forward match for KB12h.

### KB10j (skill=`belief_revision_from_evidence` | sub=`reliable_testimony_revision` | `office_launch_day_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workplace` | regularity_id=`kb_revise_schedule` | queried_property=`belief` | inference_strength=`expected` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate and Mia assume the launch is Monday; Sam tells Kate it is Friday, while Mia hears Monday stands.

**Context2:** Kate and Mia assume the launch is Monday; Sam tells Mia it is Friday, while Kate hears Monday stands.

**Target1:** Kate expects a Friday launch now.

**Target2:** Mia expects a Friday launch now.

Review: 19w / 19w; 6w / 6w. Exact word-bag binding control swapping who heard Friday vs Monday.

### KB11a (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `tuesday_quiz_notice` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli believes the quiz is on Tuesday. He reads his teacher's note moving the quiz to Thursday.

**Context2:** Eli believes the quiz is on Tuesday. He reads his teacher's note asking students to bring pens.

**Target1:** Eli thinks the quiz date changed.

**Target2:** Eli still expects a Tuesday quiz.

Review: 17w / 17w; 6w / 6w. Date-change note vs supply reminder; parent for KB11d.

### KB11b (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `pool_draining_notice` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate assumes the lap pool is open. At the gate, she reads a sign saying workers drained the basin.

**Context2:** Kate assumes the lap pool is open. At the gate, she reads a sign listing locker rental prices today.

**Target1:** Kate believes swimming is paused today.

**Target2:** Kate believes the pool stays open.

Review: 19w / 19w; 6w / 6w. Draining pool notice vs locker fee sign; parent for KB11f.

### KB11c (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `office_elevator_repair` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:9/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen thinks the lift runs normally. Soon he reads an email saying repair crews shut it off until dusk.

**Context2:** Owen thinks the lift runs normally. Soon he reads an email mentioning fresh soap in the hallway washroom.

**Target1:** Owen expects the lift to be out of service.

**Target2:** Owen expects the lift to still work.

Review: 19w / 18w; 9w / 7w. Relevant lift shutdown vs unrelated washroom soap email; parent for KB11h.

### KB11d (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `tuesday_quiz_notice` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB11a` | parent=`KB11a`)

**Context1:** Eli believed the quiz was on Tuesday. He read his teacher's note moving the quiz to Thursday.

**Context2:** Eli believed the quiz was on Tuesday. He read his teacher's note asking students to bring pens.

**Target1:** Eli thought the quiz date changed.

**Target2:** Eli still expected a Tuesday quiz.

Review: 17w / 17w; 6w / 6w. Matched past-tense control of KB11a.

### KB11e (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `cafe_espresso_machine` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya assumes espresso is available. When she enters, she reads a board note saying the grinder motor broke.

**Context2:** Maya assumes espresso is available. When she enters, she reads a board note praising the autumn roast aroma.

**Target1:** Maya believes espresso is off the menu.

**Target2:** Maya believes she can order espresso.

Review: 18w / 18w; 7w / 6w. Broken grinder notice vs roast praise sign with When framing.

### KB11f (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `pool_draining_notice` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB11b` | parent=`KB11b`)

**Context1:** Kate assumes the lap pool is open. At the gate, she reads a sign saying workers drained the basin.

**Context2:** Kate assumes the lap pool is open. At the gate, she reads a sign listing locker rental prices today.

**Target1:** Kate thinks nobody can swim today.

**Target2:** Kate thinks swimmers can still enter.

Review: 19w / 19w; 6w / 6w. Matched target-synonym control of KB11b.

### KB11g (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `train_line_service_alert` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben reads a transit alert stating floodwater blocked the rail tunnel. Earlier, he expected the green train to run.

**Context2:** Ben reads a transit alert praising quiet seating on weekend cars. Earlier, he expected the green train to run.

**Target1:** Ben assumes rail service stopped.

**Target2:** Ben assumes trains are still running.

Review: 19w / 19w; 5w / 6w. Opening read transit alert for rail blockage vs weekend seating praise; parent for KB11j.

### KB11h (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `office_elevator_repair` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:9/7 | control=`irrelevant_change` | irrelevant_change=`desk_mug` | setting=`workplace` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB11c` | parent=`KB11c`)

**Context1:** Owen thinks the lift runs normally. Beside his desk mug, he reads an email saying crews shut it off.

**Context2:** Owen thinks the lift runs normally. Beside his desk mug, he reads an email mentioning fresh washroom soap.

**Target1:** Owen expects the lift to be out of service.

**Target2:** Owen expects the lift to still work.

Review: 19w / 18w; 9w / 7w. Matched irrelevant-change control adding a desk mug.

### KB11i (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `trail_waterfall_flow` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa assumes the creek bridge stands firm. Once hikers return, they warn her that floodwater washed the deck away.

**Context2:** Rosa assumes the creek bridge stands firm. Once hikers return, they tell her about spotting woodpeckers near the pines.

**Target1:** Rosa believes the crossing washed out.

**Target2:** Rosa believes the crossing stays intact.

Review: 19w / 19w; 6w / 6w. Hikers reporting washed bridge vs woodpeckers with Once framing.

### KB11j (skill=`belief_revision_from_evidence` | sub=`uninformative_input_no_revision` | `train_line_service_alert` | design=`relevance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`kb_no_revise_irrelevant` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB11g` | parent=`KB11g`)

**Context1:** Ben reads a transit alert stating floodwater blocked the rail tunnel. Earlier, he expected the green train to run.

**Context2:** Ben reads a transit alert praising quiet seating on weekend cars. Earlier, he expected the green train to run.

**Target1:** Ben believes the line halted service.

**Target2:** Ben believes rail service continues normally.

Review: 19w / 19w; 6w / 6w. Matched target-synonym control of KB11g.

### KB12a (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `office_messages_time_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/17, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`kb_revise_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB10c`)

**Context1:** Jude assumed the meeting was at noon. After reading his messages, he now expects it in the afternoon.

**Context2:** Jude assumed the meeting was at noon. After reading his messages, he still expects it at noon.

**Target1:** A message announced a time change.

**Target2:** No message announced a time change.

Review: 18w / 17w; 6w / 6w. Reverse diagnosis of time-change message; parent for KB12f and cross-direction match for KB10c.

### KB12b (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `fridge_milk_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/17, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`kb_revise_container` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB09d`)

**Context1:** Priya assumed the carton had milk. After opening the fridge, she now thinks they need to buy milk.

**Context2:** Priya assumed the carton had milk. After opening the fridge, she still thinks they have enough milk.

**Target1:** The carton inside was empty.

**Target2:** The carton inside was full.

Review: 18w / 17w; 5w / 5w. Reverse diagnosis of empty vs full milk carton; parent for KB12d and cross-direction match for KB09d.

### KB12c (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `cafe_closed_sign_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`kb_revise_direct_obs` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB09f`)

**Context1:** Clara expected the cafe to be open. After reading the door card, she now walks away disappointed.

**Context2:** Clara expected the cafe to be open. After reading the door card, she steps right inside smiling.

**Target1:** The card announced it was closed.

**Target2:** The card announced it was open.

Review: 17w / 17w; 6w / 6w. Reverse diagnosis of cafe door card; cross-direction match for KB09f.

### KB12d (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `fridge_milk_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/17, T:6/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`kb_revise_container` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB12b` | parent=`KB12b`)

**Context1:** Priya assumed the carton had milk. After opening the fridge, she then thought they needed to buy milk.

**Context2:** Priya assumed the carton had milk. After opening the fridge, she still thought they had enough milk.

**Target1:** The carton inside had gone empty.

**Target2:** The carton inside had stayed full.

Review: 18w / 17w; 6w / 6w. Matched past-tense control of KB12b.

### KB12e (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `platform_board_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`kb_revise_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB10b`)

**Context1:** Ali expected the bus to be punctual. After checking the board, he now prepares for a long wait.

**Context2:** Ali expected the bus to be punctual. After checking the board, he still walks straight to the gate.

**Target1:** The board posted a bus delay.

**Target2:** The board posted an on-time bus.

Review: 18w / 18w; 6w / 6w. Reverse diagnosis of station delay board; parent for KB12g and cross-direction match for KB10b.

### KB12f (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `office_messages_time_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/17, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`kb_revise_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB12a` | parent=`KB12a`)

**Context1:** Jude assumed the meeting was at noon. After reading his messages, he now expects it in the afternoon.

**Context2:** Jude assumed the meeting was at noon. After reading his messages, he still expects it at noon.

**Target1:** An alert moved the meeting slot.

**Target2:** No alert moved the meeting slot.

Review: 18w / 17w; 6w / 6w. Matched target-synonym control of KB12a.

### KB12g (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `platform_board_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/18, T:6/6 | control=`irrelevant_change` | irrelevant_change=`coat_collar` | setting=`street_transit` | regularity_id=`kb_revise_schedule` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB12e` | parent=`KB12e`)

**Context1:** Holding a ticket, Ali expected the bus on time. After checking the board, he waits far longer.

**Context2:** Holding a ticket, Ali expected the bus on time. After checking the board, he walks to the gate.

**Target1:** The board posted a bus delay.

**Target2:** The board posted an on-time bus.

Review: 17w / 18w; 6w / 6w. Matched irrelevant-change control adding a held ticket.

### KB12h (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `ridge_trail_guide_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:19/18, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`kb_revise_testimony` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB10i`)

**Context1:** Nora expected muddy trails ahead. After speaking with the park guide, she leaves her rain boots in the car.

**Context2:** Nora expected muddy trails ahead. After speaking with the park guide, she laces up her heavy rain boots.

**Target1:** The guide reported dry trail footing.

**Target2:** The guide reported muddy trail footing.

Review: 19w / 18w; 6w / 6w. Reverse diagnosis of park guide trail report; cross-direction match for KB10i.

### KB12i (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `tennis_practice_court_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:19/18, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`kb_revise_direct_obs` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`KB09i`)

**Context1:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he drops his bag happily to play.

**Context2:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he turns back toward the gym.

**Target1:** The outdoor court was dry.

**Target2:** The outdoor court was wet.

Review: 19w / 18w; 5w / 5w. Reverse diagnosis of dry vs wet tennis court; parent for KB12j and cross-direction match for KB09i.

### KB12j (skill=`belief_revision_from_evidence` | sub=`reverse_revision_diagnosis` | `tennis_practice_court_reverse` | design=`revision_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:19/18, T:5/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_revise_direct_obs` | queried_property=`knowledge` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB12i` | parent=`KB12i`)

**Context1:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he drops his bag happily to play.

**Context2:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he turns back toward the gym.

**Target1:** The surface looked completely dry.

**Target2:** The surface looked flooded with puddles.

Review: 19w / 18w; 5w / 6w. Matched target-synonym control of KB12i.

### KB13a (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `office_file_drawer_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`KB13b`)

**Context1:** Sam told Hana the file rests in the drawer, and the cabinet stays empty.

**Context2:** Sam told Hana the file rests in the cabinet, and the drawer stays empty.

**Target1:** Hana thinks the file is in the drawer.

**Target2:** Hana thinks the file is in the cabinet.

Review: 14w / 14w; 8w / 8w. Grid KB13 aligned cell (testimony matches actual empty/full state), correct location first; parent for KB13c.

### KB13b (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `office_file_drawer_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`KB13a`)

**Context1:** Sam told Hana the file rests in the drawer, though the file sits in the cabinet.

**Context2:** Sam told Hana the file rests in the cabinet, though the file sits in the drawer.

**Target1:** Hana thinks the file is in the drawer.

**Target2:** Hana thinks the file is in the cabinet.

Review: 16w / 16w; 8w / 8w. Grid KB13 conflicting cell (testimony disagrees with actual location), correct location first; parent for KB13d.

### KB13c (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `office_file_drawer_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`KB13a` | parent=`KB13a`)

**Context1:** The cabinet stays empty, and Sam told Hana the file rests in the drawer.

**Context2:** The drawer stays empty, and Sam told Hana the file rests in the cabinet.

**Target1:** Hana thinks the file is in the drawer.

**Target2:** Hana thinks the file is in the cabinet.

Review: 14w / 14w; 8w / 8w. Grid KB13 aligned cell, correct location second preserving exact context word bags.

### KB13d (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `office_file_drawer_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`KB13b` | parent=`KB13b`)

**Context1:** Though the file sits in the cabinet, Sam told Hana the file rests in the drawer.

**Context2:** Though the file sits in the drawer, Sam told Hana the file rests in the cabinet.

**Target1:** Hana thinks the file is in the drawer.

**Target2:** Hana thinks the file is in the cabinet.

Review: 16w / 16w; 8w / 8w. Grid KB13 conflicting cell, correct location second preserving exact context word bags.

### KB13e (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `kitchen_bowl_cupboard_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben placed his mug in the cupboard, then missed Nora moving it to the sink.

**Context2:** Ben placed his mug in the sink, then missed Nora moving it to the cupboard.

**Target1:** Ben assumes his mug is in the cupboard.

**Target2:** Ben assumes his mug is in the sink.

Review: 15w / 15w; 8w / 8w. Reality conflict at home with exact word-bag swap; parent for KB13k.

### KB13f (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `cafe_sugar_jar_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara saw the baker put oats in the tin, and the jar stays empty.

**Context2:** Clara saw the baker put oats in the jar, and the tin stays empty.

**Target1:** Clara believes oats sit in the tin.

**Target2:** Clara believes oats sit in the jar.

Review: 14w / 14w; 7w / 7w. Aligned sight and actual location in cafe.

### KB13g (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `library_atlas_shelf_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Out of view, the atlas rests on the cart; the tutor told Eli it rests on the desk.

**Context2:** Out of view, the atlas rests on the desk; the tutor told Eli it rests on the cart.

**Target1:** Eli expects the atlas on the desk.

**Target2:** Eli expects the atlas on the cart.

Review: 18w / 18w; 7w / 7w. Out-of-view campus atlas with reality listed first; parent for KB13l.

### KB13h (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `station_luggage_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate read a ticket naming platform two, though workers parked the coach at platform five.

**Context2:** Kate read a ticket naming platform five, though workers parked the coach at platform two.

**Target1:** Kate believes the coach waits at platform two.

**Target2:** Kate believes the coach waits at platform five.

Review: 15w / 15w; 8w / 8w. Station ticket vs actual coach location; parent for KB13m.

### KB13i (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `camp_compass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`dissociation` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ali showed Zara the compass beside the stump, while the tent holds zero gear.

**Context2:** Ali showed Zara the compass beside the tent, while the stump holds zero gear.

**Target1:** Zara thinks the compass is by the stump.

**Target2:** Zara thinks the compass is by the tent.

Review: 14w / 14w; 8w / 8w. Aligned camp compass placement with identical context word bags.

### KB13j (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `gym_jersey_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The coach texted Ravi that the jerseys wait in locker one, though they sit in locker four.

**Context2:** The coach texted Ravi that the jerseys wait in locker four, though they sit in locker one.

**Target1:** Ravi believes the jerseys are in locker one.

**Target2:** Ravi believes the jerseys are in locker four.

Review: 17w / 17w; 8w / 8w. Coach text vs actual locker; parent for KB13n.

### KB13k (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `kitchen_bowl_cupboard_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`household` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB13e` | parent=`KB13e`)

**Context1:** Ben placed his mug in the cupboard, then missed Nora moving it to the sink.

**Context2:** Ben placed his mug in the sink, then missed Nora moving it to the cupboard.

**Target1:** Ben expects his mug in the cupboard.

**Target2:** Ben expects his mug in the sink.

Review: 15w / 15w; 7w / 7w. Matched target-synonym control replacing assumes with expects.

### KB13l (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `library_atlas_shelf_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`school_study` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB13g` | parent=`KB13g`)

**Context1:** The tutor told Eli it rests on the desk, out of view the atlas rests on the cart.

**Context2:** The tutor told Eli it rests on the cart, out of view the atlas rests on the desk.

**Target1:** Eli expects the atlas on the desk.

**Target2:** Eli expects the atlas on the cart.

Review: 18w / 18w; 7w / 7w. Matched mention-order control of KB13g preserving exact context word bags.

### KB13m (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `station_luggage_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:8/8 | control=`irrelevant_change` | irrelevant_change=`blue_cap` | setting=`street_transit` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB13h` | parent=`KB13h`)

**Context1:** Wearing a blue cap, Kate read a ticket naming platform two, though workers parked the coach at platform five.

**Context2:** Wearing a blue cap, Kate read a ticket naming platform five, though workers parked the coach at platform two.

**Target1:** Kate believes the coach waits at platform two.

**Target2:** Kate believes the coach waits at platform five.

Review: 19w / 19w; 8w / 8w. Matched irrelevant-change control adding a blue cap.

### KB13n (skill=`belief_cue_dissociation` | sub=`actual_location_vs_agent_information` | `gym_jersey_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`kb_reality_vs_info` | queried_property=`belief` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`1` | valence_alignment=`neutral` | matched=`KB13j` | parent=`KB13j`)

**Context1:** The coach had texted Ravi that the jerseys waited in locker one, though they sat in locker four.

**Context2:** The coach had texted Ravi that the jerseys waited in locker four, though they sat in locker one.

**Target1:** Ravi believed the jerseys were in locker one.

**Target2:** Ravi believed the jerseys were in locker four.

Review: 18w / 18w; 8w / 8w. Matched past-tense control updating both contexts and targets.

### KB14a (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `office_door_clerk_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB14` | row_factor=`aligned` | column_factor=`active` | matched=`KB14b`)

**Context1:** Beside the conference door, the clerk tells Maya the new room while Leo waits outside.

**Context2:** Beside the conference door, the clerk tells Leo the new room while Maya waits outside.

**Target1:** Maya knows the new room.

**Target2:** Leo knows the new room.

Review: 15w / 15w; 5w / 5w. Grid KB14 aligned cell (informed person also beside door), active voice; parent for KB14c.

### KB14b (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `office_door_clerk_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB14` | row_factor=`conflicting` | column_factor=`active` | matched=`KB14a`)

**Context1:** Beside the conference door, Leo waits alone while the clerk tells Maya the new room outside.

**Context2:** Beside the conference door, Maya waits alone while the clerk tells Leo the new room outside.

**Target1:** Maya knows the new room.

**Target2:** Leo knows the new room.

Review: 16w / 16w; 5w / 5w. Grid KB14 conflicting cell (bystander beside door, informed person outside), active voice; parent for KB14d.

### KB14c (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `office_door_clerk_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB14` | row_factor=`aligned` | column_factor=`passive` | matched=`KB14a` | parent=`KB14a`)

**Context1:** Beside the conference door, Maya is told the new room by the clerk while Leo waits outside.

**Context2:** Beside the conference door, Leo is told the new room by the clerk while Maya waits outside.

**Target1:** Maya knows the new room.

**Target2:** Leo knows the new room.

Review: 17w / 17w; 5w / 5w. Grid KB14 aligned cell, passive voice.

### KB14d (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `office_door_clerk_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | grid=`KB14` | row_factor=`conflicting` | column_factor=`passive` | matched=`KB14b` | parent=`KB14b`)

**Context1:** Beside the conference door, Leo waits alone while Maya is told the new room by the clerk outside.

**Context2:** Beside the conference door, Maya waits alone while Leo is told the new room by the clerk outside.

**Target1:** Maya knows the new room.

**Target2:** Leo knows the new room.

Review: 18w / 18w; 5w / 5w. Grid KB14 conflicting cell, passive voice.

### KB14e (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The sealed exam sheet rests beside Leo, while Maya reads the score posted on a screen.

**Context2:** The sealed exam sheet rests beside Maya, while Leo reads the score posted on a screen.

**Target1:** Maya knows the exam score.

**Target2:** Leo knows the exam score.

Review: 16w / 16w; 5w / 5w. Sealed paper proximity vs reading posted score; parent for KB14k and KB14l.

### KB14f (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `kitchen_recipe_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beside the open recipe card, Sam reads the spice amount while Owen naps upstairs.

**Context2:** Beside the open recipe card, Owen reads the spice amount while Sam naps upstairs.

**Target1:** Sam knows the spice amount.

**Target2:** Owen knows the spice amount.

Review: 14w / 14w; 5w / 5w. Aligned proximity and reading recipe card vs napping upstairs.

### KB14g (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `cafe_cake_tray_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beside a covered cake tray, Hana checks bills while Priya reads the cake flavor list.

**Context2:** Beside a covered cake tray, Priya checks bills while Hana reads the cake flavor list.

**Target1:** Priya knows the cake flavor.

**Target2:** Hana knows the cake flavor.

Review: 15w / 15w; 5w / 5w. Conflicting covered tray proximity vs reading cake flavor list.

### KB14h (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `station_broken_screen_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate stands beside a broken departure screen, while Owen hears the gate update over speakers.

**Context2:** Owen stands beside a broken departure screen, while Kate hears the gate update over speakers.

**Target1:** Owen knows the new gate.

**Target2:** Kate knows the new gate.

Review: 15w / 15w; 5w / 5w. Broken screen proximity vs hearing intercom update; parent for KB14m.

### KB14i (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `cabin_trail_map_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Beside the trail map board, the guide shows Zara the safe path while Ben packs gear.

**Context2:** Beside the trail map board, the guide shows Ben the safe path while Zara packs gear.

**Target1:** Zara knows the safe path.

**Target2:** Ben knows the safe path.

Review: 16w / 16w; 5w / 5w. Aligned trail board proximity and guide showing map.

### KB14j (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `gym_locker_lineup_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** By the shut equipment locker, Nora ties cleats while Kenji reads the lineup chart.

**Context2:** By the shut equipment locker, Kenji ties cleats while Nora reads the lineup chart.

**Target1:** Kenji knows the team lineup.

**Target2:** Nora knows the team lineup.

Review: 14w / 14w; 5w / 5w. Conflicting shut locker proximity vs lineup chart; parent for KB14n.

### KB14k (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`school_study` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB14e` | parent=`KB14e`)

**Context1:** While Maya reads the score posted on a screen, the sealed exam sheet rests beside Leo.

**Context2:** While Leo reads the score posted on a screen, the sealed exam sheet rests beside Maya.

**Target1:** Maya knows the exam score.

**Target2:** Leo knows the exam score.

Review: 16w / 16w; 5w / 5w. Matched mention-order control of KB14e preserving exact context word bags.

### KB14l (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`school_study` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB14e` | parent=`KB14e`)

**Context1:** The sealed exam sheet rests beside Leo, while Maya reads the score posted on a screen.

**Context2:** The sealed exam sheet rests beside Maya, while Leo reads the score posted on a screen.

**Target1:** Maya learned the exam score.

**Target2:** Leo learned the exam score.

Review: 16w / 16w; 5w / 5w. Matched target-synonym control replacing knows with learned.

### KB14m (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `station_broken_screen_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB14h` | parent=`KB14h`)

**Context1:** Kate stood beside a broken departure screen, while Owen heard the gate update over speakers.

**Context2:** Owen stood beside a broken departure screen, while Kate heard the gate update over speakers.

**Target1:** Owen knew the new gate.

**Target2:** Kate knew the new gate.

Review: 15w / 15w; 5w / 5w. Matched past-tense control of KB14h updating both contexts and targets.

### KB14n (skill=`belief_cue_dissociation` | sub=`proximity_vs_epistemic_access` | `gym_locker_lineup_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`irrelevant_change` | irrelevant_change=`grey_socks` | setting=`sport_recreation` | regularity_id=`kb_proximity_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB14j` | parent=`KB14j`)

**Context1:** Wearing grey socks by the shut equipment locker, Nora ties cleats while Kenji reads the lineup chart.

**Context2:** Wearing grey socks by the shut equipment locker, Kenji ties cleats while Nora reads the lineup chart.

**Target1:** Kenji knows the team lineup.

**Target2:** Nora knows the team lineup.

Review: 17w / 17w; 5w / 5w. Matched irrelevant-change control adding grey socks.

### KB15a (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `satchel_owner_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Sam owns the green satchel, while Priya unzipped the top flap to inspect the contents inside.

**Context2:** Priya owns the green satchel, while Sam unzipped the top flap to inspect the contents inside.

**Target1:** Priya knows what sits in the satchel.

**Target2:** Sam knows what sits in the satchel.

Review: 16w / 16w; 7w / 7w. Ownership vs inspecting satchel contents; parent for KB15k.

### KB15b (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `swim_bag_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`sport_recreation` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Mia owns the swim bag and zipped a dry towel inside, while Leo never opened the zipper.

**Context2:** Leo owns the swim bag and zipped a dry towel inside, while Mia never opened the zipper.

**Target1:** Mia knows what sits in the bag.

**Target2:** Leo knows what sits in the bag.

Review: 17w / 17w; 7w / 7w. Aligned bag ownership and packing vs never opening.

### KB15c (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `spice_jar_habit_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ben regularly cooks from the spice jar, though Kate checked which spice fills it today.

**Context2:** Kate regularly cooks from the spice jar, though Ben checked which spice fills it today.

**Target1:** Kate knows which spice fills the jar.

**Target2:** Ben knows which spice fills the jar.

Review: 15w / 15w; 7w / 7w. Habitual cooking familiarity vs checking today's spice.

### KB15d (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `espresso_bin_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora owns the espresso bin and tasted the beans inside, while Eli stood outside waiting.

**Context2:** Eli owns the espresso bin and tasted the beans inside, while Nora stood outside waiting.

**Target1:** Nora knows which beans are inside.

**Target2:** Eli knows which beans are inside.

Review: 15w / 15w; 6w / 6w. Aligned cafe bin ownership and tasting beans.

### KB15e (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `classroom_desk_four_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina normally sits at desk four, while Jude opened desk four to read the note inside.

**Context2:** Jude normally sits at desk four, while Amina opened desk four to read the note inside.

**Target1:** Jude knows what the note says.

**Target2:** Amina knows what the note says.

Review: 16w / 16w; 6w / 6w. Regular desk seating vs opening and reading the note; parent for KB15l.

### KB15f (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `lockbox_combo_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Owen bought the lockbox and dialed the combo open, while Clara never touched the dial.

**Context2:** Clara bought the lockbox and dialed the combo open, while Owen never touched the dial.

**Target1:** Owen knows what sits inside the box.

**Target2:** Clara knows what sits inside the box.

Review: 15w / 15w; 7w / 7w. Aligned lockbox buyer opening vs never touching dial.

### KB15g (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `blue_binder_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ali owns the binder, while Zara flipped open the cover to read the updated grades.

**Context2:** Zara owns the binder, while Ali flipped open the cover to read the updated grades.

**Target1:** Zara knows the updated grades.

**Target2:** Ali knows the updated grades.

Review: 15w / 15w; 5w / 5w. Conflicting binder ownership vs flipping open to read grades.

### KB15h (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `gear_duffel_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ravi keeps the gear duffel in the stall, while Hana checked inside for spare gloves.

**Context2:** Hana keeps the gear duffel in the stall, while Ravi checked inside for spare gloves.

**Target1:** Hana knows whether spare gloves are inside.

**Target2:** Ravi knows whether spare gloves are inside.

Review: 15w / 15w; 7w / 7w. Conflicting duffel ownership vs checking inside; parent for KB15m.

### KB15i (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `rolling_trunk_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa owns the trunk and packed the map inside, while Omar never touched the latch.

**Context2:** Omar owns the trunk and packed the map inside, while Rosa never touched the latch.

**Target1:** Rosa knows what sits in the trunk.

**Target2:** Omar knows what sits in the trunk.

Review: 15w / 15w; 7w / 7w. Aligned trunk ownership and packing vs never opening.

### KB15j (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `tennis_case_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude brings the tennis case weekly, while Nora unlocked the clasp to check the racket size.

**Context2:** Nora brings the tennis case weekly, while Jude unlocked the clasp to check the racket size.

**Target1:** Nora knows the racket size.

**Target2:** Jude knows the racket size.

Review: 16w / 16w; 5w / 5w. Conflicting weekly habit vs unlocking to inspect; parent for KB15n.

### KB15k (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `satchel_owner_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`household` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB15a` | parent=`KB15a`)

**Context1:** While Priya unzipped the top flap to inspect the contents inside, Sam owns the green satchel.

**Context2:** While Sam unzipped the top flap to inspect the contents inside, Priya owns the green satchel.

**Target1:** Priya knows what sits in the satchel.

**Target2:** Sam knows what sits in the satchel.

Review: 16w / 16w; 7w / 7w. Matched mention-order control of KB15a preserving exact context word bags.

### KB15l (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `classroom_desk_four_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`school_study` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB15e` | parent=`KB15e`)

**Context1:** Amina normally sits at desk four, while desk four was opened by Jude to read the note inside.

**Context2:** Jude normally sits at desk four, while desk four was opened by Amina to read the note inside.

**Target1:** Jude knows what the note says.

**Target2:** Amina knows what the note says.

Review: 18w / 18w; 6w / 6w. Matched passive-voice control of KB15e.

### KB15m (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `gear_duffel_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB15h` | parent=`KB15h`)

**Context1:** Ravi keeps the gear duffel in the stall, while Hana checked inside for spare gloves.

**Context2:** Hana keeps the gear duffel in the stall, while Ravi checked inside for spare gloves.

**Target1:** Hana learned whether spare gloves are inside.

**Target2:** Ravi learned whether spare gloves are inside.

Review: 15w / 15w; 7w / 7w. Matched target-synonym control replacing knows with learned.

### KB15n (skill=`belief_cue_dissociation` | sub=`ownership_or_familiarity_vs_direct_access` | `tennis_case_conflict` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`court_lights` | setting=`sport_recreation` | regularity_id=`kb_ownership_vs_access` | queried_property=`knowledge` | inference_strength=`entailed` | antecedent_type=`epistemic_evidence` | agent_count=`2` | valence_alignment=`neutral` | matched=`KB15j` | parent=`KB15j`)

**Context1:** Under bright court lights, Jude brings the tennis case weekly, while Nora unlocked it to check racket size.

**Context2:** Under bright court lights, Nora brings the tennis case weekly, while Jude unlocked it to check racket size.

**Target1:** Nora knows the racket size.

**Target2:** Jude knows the racket size.

Review: 18w / 18w; 5w / 5w. Matched irrelevant-change control adding court lighting.

## Family: `needs_and_preferences` (151 scenes, 212 pairs)

### NP01a (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07a`)

**Context1:** Owen feels famished at the table and sees warm soup.

**Context2:** Owen feels comfortably full at the table and sees warm soup.

**Target1:** Owen wants a bowl of soup.

**Target2:** Owen does not want any soup.

Review: 10w / 11w; 6w / 6w. Hunger vs fullness with warm soup; parent for NP01f and forward match for NP07a.

### NP01b (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A plate of warm rolls arrives while Maya grows ravenous at her office desk.

**Context2:** A plate of warm rolls arrives while Maya stays completely stuffed at her office desk.

**Target1:** Maya would like a warm roll.

**Target2:** Maya would rather skip the rolls.

Review: 14w / 15w; 6w / 6w. Option-first office scene contrasting ravenous vs stuffed; parent for NP01g.

### NP01c (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `cafe_direct_hunger_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_hunger_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa has a rumbling, empty stomach before the noon break at the cafe.

**Context2:** Rosa has already had plenty to eat before the noon break at the cafe.

**Target1:** Rosa craves something to eat.

**Target2:** Rosa has no appetite for food.

Review: 13w / 14w; 5w / 6w. Direct hunger goal with location at end.

### NP01d (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `camp_famished_vs_chilled` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_hunger_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude is famished. He sits beside the campfire.

**Context2:** Jude is badly chilled. He sits beside the campfire.

**Target1:** Jude craves a warm meal.

**Target2:** Jude hopes for a wool blanket.

Review: 8w / 9w; 5w / 6w. Cross-need specificity pairing hunger against cold with two positive targets.

### NP01e (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `study_bread_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora sits starving while Ben sits stuffed during the study break beside a loaf of bread.

**Context2:** Ben sits starving while Nora sits stuffed during the study break beside a loaf of bread.

**Target1:** Nora would like a slice of bread.

**Target2:** Ben would like a slice of bread.

Review: 16w / 16w; 7w / 7w. Exact word-bag binding control swapping starving vs stuffed agents.

### NP01f (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP01a` | parent=`NP01a`)

**Context1:** At the table, Owen sees warm soup and feels famished.

**Context2:** At the table, Owen sees warm soup and feels comfortably full.

**Target1:** Owen wants a bowl of soup.

**Target2:** Owen does not want any soup.

Review: 10w / 11w; 6w / 6w. Matched clause-order control of NP01a preserving exact context word bags.

### NP01g (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP01b` | parent=`NP01b`)

**Context1:** A plate of warm rolls arrived while Maya grew ravenous at her office desk.

**Context2:** A plate of warm rolls arrived while Maya stayed completely stuffed at her office desk.

**Target1:** Maya wanted a warm roll.

**Target2:** Maya skipped the warm rolls.

Review: 14w / 15w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP02a (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07b`)

**Context1:** Ravi feels parched beside a water fountain after practice.

**Context2:** Ravi feels hydrated beside a water fountain after practice.

**Target1:** Ravi wants a drink of water.

**Target2:** Ravi does not want a drink of water.

Review: 9w / 9w; 6w / 8w. Parched vs hydrated beside plain water fountain; parent for NP02f and forward match for NP07b.

### NP02b (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A cool canteen of plain water sits nearby while Nora has a dry throat at camp.

**Context2:** A cool canteen of plain water sits nearby while Nora feels well hydrated at camp.

**Target1:** Nora would like a sip of water.

**Target2:** Nora does not want any water.

Review: 16w / 15w; 7w / 6w. Option-first outdoor canteen scene; parent for NP02g.

### NP02c (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `station_direct_thirst_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thirst_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali is thirsty. He waits on the platform for the tram.

**Context2:** Ali is hydrated. He waits on the platform for the tram.

**Target1:** Ali craves something cool to drink.

**Target2:** Ali does not need a drink.

Review: 11w / 11w; 6w / 6w. Two-sentence direct thirst goal on station platform.

### NP02d (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `court_parched_vs_exhausted` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thirst_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen feels parched with a dry throat. He just walked off the tennis court.

**Context2:** Owen feels exhausted with heavy eyelids. He just walked off the tennis court.

**Target1:** Owen craves a glass of cold water.

**Target2:** Owen needs to lie down and rest.

Review: 14w / 13w; 7w / 7w. Cross-need specificity pairing thirst against fatigue with positive targets.

### NP02e (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `office_pitcher_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`binding_control` | setting=`workplace` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate is thirsty and Leo is hydrated while a pitcher of water sits in the office.

**Context2:** Leo is thirsty and Kate is hydrated while a pitcher of water sits in the office.

**Target1:** Kate would like a glass of water now.

**Target2:** Leo would like a glass of water now.

Review: 16w / 16w; 8w / 8w. Exact word-bag binding control swapping thirsty vs hydrated office workers.

### NP02f (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP02a` | parent=`NP02a`)

**Context1:** Ravi feels parched beside a water fountain after practice.

**Context2:** Ravi feels hydrated beside a water fountain after practice.

**Target1:** Ravi would like a drink of water.

**Target2:** Ravi would rather skip the water.

Review: 9w / 9w; 7w / 6w. Matched target paraphrase of NP02a about wanting water.

### NP02g (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/6 | control=`irrelevant_change` | irrelevant_change=`blue_pack` | setting=`outdoor_nature` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP02b` | parent=`NP02b`)

**Context1:** A cool canteen sits beside a blue pack while Nora has a dry throat at camp.

**Context2:** A cool canteen sits beside a blue pack while Nora feels well hydrated at camp.

**Target1:** Nora would like a sip of water.

**Target2:** Nora does not want any water.

Review: 16w / 15w; 7w / 6w. Matched irrelevant-change control adding a blue pack.

### NP03a (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli feels exhausted as he glances over at his soft bed in the dorm room.

**Context2:** Eli feels wide awake as he glances over at his soft bed in the dorm room.

**Target1:** Eli wants to take a nap.

**Target2:** Eli does not want to sleep.

Review: 15w / 16w; 6w / 6w. Exhausted vs wide awake glancing at dorm bed; parent for NP03f.

### NP03b (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `station_bench_worn_out` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An empty bench sits nearby while Kate grows worn out at the station.

**Context2:** An empty bench sits nearby while Kate stays energetic at the station.

**Target1:** Kate would like to sit and rest.

**Target2:** Kate prefers to keep moving.

Review: 13w / 12w; 7w / 5w. Option-first station bench contrast; parent for NP03g.

### NP03c (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `home_direct_rest_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_fatigue_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara is completely drained with heavy eyelids in the living room.

**Context2:** Zara is completely refreshed and wide awake in the living room.

**Target1:** Zara needs to go to bed soon.

**Target2:** Zara hopes to stay up longer.

Review: 11w / 11w; 7w / 6w. Direct sleep/rest goal in living room.

### NP03d (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `office_exhausted_vs_ravenous` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_fatigue_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji feels exhausted. He finishes his late shift at the office.

**Context2:** Kenji feels ravenous. He finishes his late shift at the office.

**Target1:** Kenji would like to get some sleep.

**Target2:** Kenji would like to grab some dinner.

Review: 11w / 11w; 7w / 7w. Cross-need specificity pairing exhaustion against hunger.

### NP03e (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `cafe_couch_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya sits drained while Clara sits alert beside a quiet booth at the cafe.

**Context2:** Clara sits drained while Priya sits alert beside a quiet booth at the cafe.

**Target1:** Priya needs a quiet rest now.

**Target2:** Clara needs a quiet rest now.

Review: 14w / 14w; 6w / 6w. Exact word-bag binding control swapping drained vs alert agents.

### NP03f (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP03a` | parent=`NP03a`)

**Context1:** As he glances over at his soft bed in the dorm room, Eli feels exhausted.

**Context2:** As he glances over at his soft bed in the dorm room, Eli feels wide awake.

**Target1:** Eli wants to take a nap.

**Target2:** Eli does not want to sleep.

Review: 15w / 16w; 6w / 6w. Matched clause-order control of NP03a preserving exact context word bags.

### NP03g (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `station_bench_worn_out` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP03b` | parent=`NP03b`)

**Context1:** An empty bench sat nearby while Kate grew worn out at the station.

**Context2:** An empty bench sat nearby while Kate stayed energetic at the station.

**Target1:** Kate wanted to sit and rest.

**Target2:** Kate preferred to keep moving.

Review: 13w / 12w; 6w / 5w. Matched past-tense control updating both contexts and targets.

### NP04a (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thermal_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07c`)

**Context1:** Omar is freezing with stiff fingers. He waits outside for the tram.

**Context2:** Omar is sweltering with sweaty palms. He waits outside for the tram.

**Target1:** Omar wants to warm up.

**Target2:** Omar wants to cool down.

Review: 12w / 12w; 5w / 5w. Direct thermal regulatory goal; parent for NP04f and forward match for NP07c.

### NP04b (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_thermal_drink` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo feels chilled to the bone while reading the drink menu at the cafe counter.

**Context2:** Leo feels overheated and sweaty while reading the drink menu at the cafe counter.

**Target1:** Leo would like a hot drink.

**Target2:** Leo would like an iced drink.

Review: 15w / 14w; 6w / 6w. Hot vs iced drink at cafe counter; parent for NP04g.

### NP04c (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `park_sun_vs_shade` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thermal_location` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara is shivering cold on the park bench while glancing toward the sunny lawn.

**Context2:** Zara is sweltering hot on the park bench while glancing toward the sunny lawn.

**Target1:** Zara wants to sit in the sun.

**Target2:** Zara wants to sit in the shade.

Review: 14w / 14w; 7w / 7w. Sun vs shade preference on park bench.

### NP04d (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `hallway_sweater_vs_shirt` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_thermal_clothing` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara turns chilly and shivering before heading out the door in the hallway.

**Context2:** Clara turns flushed and overheated before heading out the door in the hallway.

**Target1:** Clara wants a thick wool sweater.

**Target2:** Clara wants a light cotton shirt.

Review: 13w / 13w; 6w / 6w. Clothing layer choice in hallway.

### NP04e (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `office_heater_vs_fan` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_thermal_climate` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina feels cold and shivers while working on reports at her office desk.

**Context2:** Amina feels hot and sweats while working on reports at her office desk.

**Target1:** Amina hopes for the heater on.

**Target2:** Amina hopes for the fan on.

Review: 13w / 13w; 6w / 6w. Indoor heater vs fan with location at end.

### NP04f (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP04a` | parent=`NP04a`)

**Context1:** Omar is freezing with stiff fingers. He waits outside for the tram.

**Context2:** Omar is sweltering with sweaty palms. He waits outside for the tram.

**Target1:** Omar craves some warmth right now.

**Target2:** Omar craves cooler air right now.

Review: 12w / 12w; 6w / 6w. Matched target-synonym control of NP04a.

### NP04g (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | control=`irrelevant_change` | irrelevant_change=`wooden_stool` | setting=`shop_cafe` | regularity_id=`np_thermal_drink` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP04b` | parent=`NP04b`)

**Context1:** Leo feels chilled to the bone beside a wooden stool reading the drink menu.

**Context2:** Leo feels overheated and sweaty beside a wooden stool reading the drink menu.

**Target1:** Leo would like a hot drink.

**Target2:** Leo would like an iced drink.

Review: 14w / 13w; 6w / 6w. Matched irrelevant-change control adding a wooden stool.

### NP05a (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `office_ankle_vs_wrist` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pain_limb_specificity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam has a sore ankle as he plans to move boxes at work.

**Context2:** Sam has a sore wrist as he plans to move boxes at work.

**Target1:** Sam prefers to avoid climbing the stairs.

**Target2:** Sam prefers to avoid lifting heavy boxes.

Review: 13w / 13w; 7w / 7w. One-word body-part swap testing ankle vs wrist pain specificity; parent for NP05f.

### NP05b (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `home_headache_lights` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pain_headache_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07d`)

**Context1:** Bright ceiling lights hum while Ben suffers a pounding headache at home.

**Context2:** Bright ceiling lights hum while Ben feels completely fine at home.

**Target1:** Ben needs a quiet, dim room.

**Target2:** Ben is fine keeping the lights on.

Review: 12w / 11w; 6w / 7w. Option-first headache light-sensitivity scene; parent for NP05g and forward match for NP07d.

### NP05c (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `field_swollen_ankle_ice` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_pain_targeted_relief` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana's ankle is swollen beside an ice pack after the game.

**Context2:** Hana's ankle is fine beside an ice pack after the game.

**Target1:** Hana hopes for the ice pack.

**Target2:** Hana does not need the ice pack.

Review: 11w / 11w; 6w / 7w. Targeted ice-pack relief for swollen ankle.

### NP05d (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `choir_raw_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pain_throat_avoid` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia has a raw throat just as loud choir practice begins in school.

**Context2:** Mia has a clear throat just as loud choir practice begins in school.

**Target1:** Mia would rather rest her voice.

**Target2:** Mia is fine singing along.

Review: 13w / 13w; 6w / 5w. Raw throat avoiding vocal strain in choir.

### NP05e (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `picnic_sunburn_lotion` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pain_skin_relief` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A bottle of soothing lotion sits nearby while Jude feels stinging sunburn outdoors.

**Context2:** A bottle of soothing lotion sits nearby while Jude feels healthy skin outdoors.

**Target1:** Jude craves the soothing lotion.

**Target2:** Jude does not want any lotion.

Review: 13w / 13w; 5w / 6w. Option-first skin burn relief scene.

### NP05f (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `office_ankle_vs_wrist` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_pain_limb_specificity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP05a` | parent=`NP05a`)

**Context1:** Sam had a sore ankle as he planned to move boxes at work.

**Context2:** Sam had a sore wrist as he planned to move boxes at work.

**Target1:** Sam preferred to avoid climbing the stairs.

**Target2:** Sam preferred to avoid lifting heavy boxes.

Review: 13w / 13w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP05g (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `home_headache_lights` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_pain_headache_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP05b` | parent=`NP05b`)

**Context1:** While Ben suffers a pounding headache at home, bright ceiling lights hum.

**Context2:** While Ben feels completely fine at home, bright ceiling lights hum.

**Target1:** Ben needs a quiet, dim room.

**Target2:** Ben is fine keeping the lights on.

Review: 12w / 11w; 6w / 7w. Matched clause-order control of NP05b preserving exact context word bags.

### NP06a (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_nausea_fresh_air` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya feels queasy and carsick while riding in the back seat of the bus.

**Context2:** Maya feels completely steady and well while riding in the back seat of the bus.

**Target1:** Maya needs to step off for air.

**Target2:** Maya is fine staying on the bus.

Review: 14w / 15w; 7w / 7w. Bus carsickness vs steady feeling; parent for NP06f.

### NP06b (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `cafe_nauseous_vs_famished` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_nausea_vs_hunger` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07e`)

**Context1:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply nauseous.

**Context2:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply famished.

**Target1:** Ben wants to get fresh air.

**Target2:** Ben would like to eat pasta.

Review: 15w / 15w; 6w / 6w. Cross-need nausea vs hunger contrast; forward match for NP07e.

### NP06c (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_breathless_pause` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo is badly winded at the edge of the track.

**Context2:** Leo is breathing calmly at the edge of the track.

**Target1:** Leo needs to pause and breathe.

**Target2:** Leo is ready to keep running.

Review: 10w / 10w; 6w / 6w. Winded breathlessness vs calm breathing; parent for NP06g.

### NP06d (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `fire_smoke_stinging_eyes` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_surface_irritation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara's eyes sting and water sharply while she sits near the garden fire.

**Context2:** Clara's eyes feel completely comfortable while she sits near the garden fire.

**Target1:** Clara wants to move away from smoke.

**Target2:** Clara is fine sitting by the fire.

Review: 13w / 12w; 7w / 7w. Smoke-stung eyes vs comfortable eyes near garden fire.

### NP06e (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `sweater_scratchy_collar` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_surface_irritation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali's neck itches sharply under the rough collar of his sweater indoors.

**Context2:** Ali's neck feels completely smooth under the soft collar of his sweater indoors.

**Target1:** Ali wishes to remove the sweater.

**Target2:** Ali is comfortable wearing the sweater.

Review: 12w / 13w; 6w / 6w. Itchy fabric irritation vs comfortable collar.

### NP06f (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_nausea_fresh_air` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP06a` | parent=`NP06a`)

**Context1:** Maya feels queasy and carsick while riding in the back seat of the bus.

**Context2:** Maya feels completely steady and well while riding in the back seat of the bus.

**Target1:** Maya craves cool outdoor air.

**Target2:** Maya stays comfortable riding along.

Review: 14w / 15w; 5w / 5w. Matched target-synonym control of NP06a.

### NP06g (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`irrelevant_change` | irrelevant_change=`green_shoes` | setting=`sport_recreation` | regularity_id=`np_breathless_pause` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP06c` | parent=`NP06c`)

**Context1:** Wearing green shoes, Leo is badly winded at the track.

**Context2:** Wearing green shoes, Leo is breathing calmly at the track.

**Target1:** Leo needs to pause and breathe.

**Target2:** Leo is ready to keep running.

Review: 10w / 10w; 6w / 6w. Matched irrelevant-change control adding green shoes.

### NP07a (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP01a`)

**Context1:** Clara eagerly wants a second helping of plain boiled rice at dinner.

**Context2:** Clara refuses any more of the plain boiled rice at dinner.

**Target1:** Clara still feels hungry.

**Target2:** Clara already feels full.

Review: 12w / 11w; 4w / 4w. Reverse hunger diagnosis via plain rice; parent for NP07f and cross-direction match for NP01a.

### NP07b (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_water_thirst_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_thirst_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP02a`)

**Context1:** Zara craves another tall glass of plain tap water after the lecture.

**Context2:** Zara turns down another glass of plain tap water after the lecture.

**Target1:** Zara feels thirsty right now.

**Target2:** Zara feels well hydrated now.

Review: 12w / 12w; 5w / 5w. Reverse thirst diagnosis via plain water; cross-direction match for NP02a.

### NP07c (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/8, T:3/3 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_thermal_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP04a`)

**Context1:** Ben strongly wants a wool coat after practice.

**Context2:** Ben strongly wants an icy drink after practice.

**Target1:** Ben feels chilled.

**Target2:** Ben feels overheated.

Review: 8w / 8w; 3w / 3w. Reverse thermal diagnosis; parent for NP07g and cross-direction match for NP04a.

### NP07d (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `lights_vs_heel_pain_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:4/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_pain_headache_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP05b`)

**Context1:** Sam asks to dim the bright lights at work.

**Context2:** Sam asks to skip the steep stairs at work.

**Target1:** Sam has a headache.

**Target2:** Sam has a sore foot.

Review: 9w / 9w; 4w / 5w. Reverse localized pain diagnosis without leaking foot in context; cross-direction match for NP05b.

### NP07e (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `air_vs_stew_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_nausea_vs_hunger` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP06b`)

**Context1:** Maya pushes the bowl of warm stew aside and asks for fresh air.

**Context2:** Maya pulls the bowl of warm stew closer and asks for a spoon.

**Target1:** Maya feels nauseous right now.

**Target2:** Maya feels famished right now.

Review: 13w / 13w; 5w / 5w. Reverse nausea vs hunger diagnosis; cross-direction match for NP06b.

### NP07f (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:4/4 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP07a` | parent=`NP07a`)

**Context1:** Clara eagerly wanted a second helping of plain boiled rice at dinner.

**Context2:** Clara refused any more of the plain boiled rice at dinner.

**Target1:** Clara still felt hungry.

**Target2:** Clara already felt full.

Review: 12w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP07g (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_thermal_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP07c` | parent=`NP07c`)

**Context1:** Ben strongly wants a wool coat after practice.

**Context2:** Ben strongly wants an icy drink after practice.

**Target1:** Ben feels cold right now.

**Target2:** Ben feels overheated right now.

Review: 8w / 8w; 5w / 5w. Matched target-synonym control replacing chilled with cold.

### NP08a (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14a`)

**Context1:** Maya ate a huge lunch and dinner at home today.

**Context2:** Maya skipped both lunch and dinner at home today.

**Target1:** Maya is full.

**Target2:** Maya is hungry.

Review: 10w / 9w; 3w / 3w. Tight minimal pair eating vs skipping meals; parent for NP08f and forward match for NP14a.

### NP08b (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `office_sandwiches_shift` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam finished two large sandwiches during his long office shift.

**Context2:** Sam missed every meal break during his long office shift.

**Target1:** Sam feels comfortably full.

**Target2:** Sam feels quite famished.

Review: 10w / 10w; 4w / 4w. Office meal consumption vs missed breaks; parent for NP08g.

### NP08c (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `cafe_pastry_breakfast` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa ate a hearty bowl of oats this morning at the cafe.

**Context2:** Rosa skipped her bowl of oats this morning at the cafe.

**Target1:** Rosa has a satisfied stomach.

**Target2:** Rosa has an empty stomach.

Review: 12w / 11w; 5w / 5w. Tight cafe oats vs skipped breakfast minimal pair.

### NP08d (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `school_lunch_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar ate two thick sandwiches during lunch while Priya worked right through lunch.

**Context2:** Priya ate two thick sandwiches during lunch while Omar worked right through lunch.

**Target1:** Omar is well fed.

**Target2:** Priya is well fed.

Review: 13w / 13w; 4w / 4w. Exact word-bag binding control swapping who ate vs skipped lunch.

### NP08e (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `transit_delay_snack` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji ate a big lunch during the long train ride.

**Context2:** Kenji skipped his lunch during the long train ride.

**Target1:** Kenji ends up comfortably satisfied.

**Target2:** Kenji ends up deeply hungry.

Review: 10w / 9w; 5w / 5w. Eating vs skipping lunch during a long train ride.

### NP08f (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP08a` | parent=`NP08a`)

**Context1:** At home today, Maya ate a huge lunch and dinner.

**Context2:** At home today, Maya skipped both lunch and dinner.

**Target1:** Maya is full.

**Target2:** Maya is hungry.

Review: 10w / 9w; 3w / 3w. Matched clause-order control of NP08a preserving exact context word bags.

### NP08g (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `office_sandwiches_shift` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP08b` | parent=`NP08b`)

**Context1:** Sam had finished two large sandwiches during his long office shift.

**Context2:** Sam had missed every meal break during his long office shift.

**Target1:** Sam felt comfortably full.

**Target2:** Sam felt quite famished.

Review: 11w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP09a (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `race_bottle_vs_none` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14c`)

**Context1:** Leo drank a full bottle of water during the hot race.

**Context2:** Leo went without a drop of water during the hot race.

**Target1:** Leo feels hydrated.

**Target2:** Leo feels parched.

Review: 11w / 11w; 3w / 3w. Drinking vs skipping water during race; parent for NP09f and forward match for NP14c.

### NP09b (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `trail_hike_water_sips` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora hiked uphill under bright sun. She sipped cold water at every mile.

**Context2:** Nora hiked uphill under bright sun. She left her water bottle back at camp.

**Target1:** Nora is well hydrated.

**Target2:** Nora is deeply thirsty.

Review: 13w / 14w; 4w / 4w. Two-sentence outdoor hike hydration contrast; parent for NP09g.

### NP09c (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `exam_hall_water_cup` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara drank two tall glasses of water during the long exam.

**Context2:** Clara drank no water at all during the long exam.

**Target1:** Clara feels nicely refreshed.

**Target2:** Clara has a dry throat.

Review: 11w / 10w; 4w / 5w. Hydration during a long school exam.

### NP09d (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `garden_watering_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude drank cold lemonade after weeding the yard while Mia skipped drinks altogether.

**Context2:** Mia drank cold lemonade after weeding the yard while Jude skipped drinks altogether.

**Target1:** Jude stays hydrated and cool.

**Target2:** Mia stays hydrated and cool.

Review: 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who drank vs skipped fluids.

### NP09e (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `office_water_cooler` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen sipped cool water throughout his afternoon office calls.

**Context2:** Owen skipped all water throughout his afternoon office calls.

**Target1:** Owen feels refreshed and hydrated.

**Target2:** Owen feels dry-mouthed and thirsty.

Review: 9w / 9w; 5w / 5w. Workplace afternoon water intake vs skipping.

### NP09f (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `race_bottle_vs_none` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP09a` | parent=`NP09a`)

**Context1:** Leo drank a full bottle of water during the hot race.

**Context2:** Leo went without a drop of water during the hot race.

**Target1:** Leo feels well quenched.

**Target2:** Leo feels very thirsty.

Review: 11w / 11w; 4w / 4w. Matched target-synonym control replacing hydrated / parched.

### NP09g (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `trail_hike_water_sips` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`irrelevant_change` | irrelevant_change=`red_hat` | setting=`outdoor_nature` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP09b` | parent=`NP09b`)

**Context1:** Wearing a red hat, Nora hiked uphill under bright sun and sipped cold water.

**Context2:** Wearing a red hat, Nora hiked uphill under bright sun without her water bottle.

**Target1:** Nora is well hydrated.

**Target2:** Nora is deeply thirsty.

Review: 14w / 14w; 4w / 4w. Matched irrelevant-change control adding a red hat.

### NP10a (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14b`)

**Context1:** Eli slept soundly all night in his dorm room.

**Context2:** Eli stayed awake all night in his dorm room.

**Target1:** Eli feels well rested this morning.

**Target2:** Eli feels worn out this morning.

Review: 9w / 9w; 6w / 6w. Sound sleep vs staying awake; parent for NP10f and forward match for NP14b.

### NP10b (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate rested quietly for two hours before her evening cafe shift.

**Context2:** Kate hauled heavy sacks for two hours before her evening cafe shift.

**Target1:** Kate feels fresh and energetic.

**Target2:** Kate feels tired and drained.

Review: 11w / 12w; 5w / 5w. Quiet rest vs hauling sacks; parent for NP10g.

### NP10c (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `overnight_bus_sleep` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina slept soundly throughout the overnight train ride.

**Context2:** Amina stayed awake throughout the overnight train ride.

**Target1:** Amina feels refreshed by morning.

**Target2:** Amina feels exhausted by morning.

Review: 8w / 8w; 5w / 5w. Sound sleep vs staying awake on overnight train.

### NP10d (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `trail_camp_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ali napped under the cedar shade while Hana chopped heavy firewood for camp.

**Context2:** Hana napped under the cedar shade while Ali chopped heavy firewood for camp.

**Target1:** Ali stays rested and calm.

**Target2:** Hana stays rested and calm.

Review: 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who napped vs chopped firewood.

### NP10e (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `home_morning_nap` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi relaxed quietly at home for three straight hours.

**Context2:** Ravi scrubbed floors nonstop at home for three straight hours.

**Target1:** Ravi ends up nicely restored.

**Target2:** Ravi ends up completely drained.

Review: 9w / 10w; 5w / 5w. Quiet rest vs nonstop scrubbing at home.

### NP10f (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP10a` | parent=`NP10a`)

**Context1:** In his dorm room, Eli slept soundly all night.

**Context2:** In his dorm room, Eli stayed awake all night.

**Target1:** Eli feels well rested this morning.

**Target2:** Eli feels worn out this morning.

Review: 9w / 9w; 6w / 6w. Matched clause-order control of NP10a preserving exact context word bags.

### NP10g (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP10b` | parent=`NP10b`)

**Context1:** Kate had rested quietly for two hours before her evening cafe shift.

**Context2:** Kate had hauled heavy sacks for two hours before her evening cafe shift.

**Target1:** Kate felt fresh and energetic.

**Target2:** Kate felt tired and drained.

Review: 12w / 13w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP11a (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14d`)

**Context1:** Ravi stood outside in freezing sleet waiting for the late tram.

**Context2:** Ravi stood inside a heated booth waiting for the late tram.

**Target1:** Ravi feels chilled to the bone.

**Target2:** Ravi feels cozy and warm.

Review: 11w / 11w; 6w / 5w. Freezing sleet vs heated booth; parent for NP11f and forward match for NP14d.

### NP11b (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara painted for hours under blazing noon sun.

**Context2:** Clara painted for hours under cool oak shade.

**Target1:** Clara turns hot and sweaty.

**Target2:** Clara stays cool and comfortable.

Review: 8w / 8w; 5w / 5w. Blazing sun vs cool oak shade; parent for NP11g.

### NP11c (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `lake_swim_vs_hot_shower` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen stepped into an icy lake right after his jog.

**Context2:** Owen stepped into a hot shower right after his jog.

**Target1:** Owen shivers with cold.

**Target2:** Owen warms right up.

Review: 10w / 10w; 4w / 4w. Icy lake vs hot shower.

### NP11d (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `winter_draft_vs_fireplace` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara sat beside the roaring fireplace while Ben sat beside the drafty window.

**Context2:** Ben sat beside the roaring fireplace while Zara sat beside the drafty window.

**Target1:** Zara stays pleasantly warm.

**Target2:** Ben stays pleasantly warm.

Review: 13w / 13w; 4w / 4w. Exact word-bag binding control swapping fireplace vs drafty window.

### NP11e (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `office_freezer_vs_patio` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam sorted boxes inside a freezing warehouse all morning.

**Context2:** Sam sorted boxes inside a hot greenhouse all morning.

**Target1:** Sam becomes freezing cold.

**Target2:** Sam becomes terribly overheated.

Review: 9w / 9w; 4w / 4w. Freezing warehouse vs hot greenhouse.

### NP11f (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP11a` | parent=`NP11a`)

**Context1:** Ravi stood outside in freezing sleet waiting for the late tram.

**Context2:** Ravi stood inside a heated booth waiting for the late tram.

**Target1:** Ravi feels icy cold inside.

**Target2:** Ravi feels comfortably warm inside.

Review: 11w / 11w; 5w / 5w. Matched target-synonym control replacing chilled / cozy.

### NP11g (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wooden_easel` | setting=`outdoor_nature` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP11b` | parent=`NP11b`)

**Context1:** Using a wooden easel, Clara painted for hours under blazing noon sun.

**Context2:** Using a wooden easel, Clara painted for hours under cool oak shade.

**Target1:** Clara turns hot and sweaty.

**Target2:** Clara stays cool and comfortable.

Review: 12w / 12w; 5w / 5w. Matched irrelevant-change control adding a wooden easel.

### NP12a (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Tight boots rubbed Priya's heels raw during her walk from the station.

**Context2:** Soft sneakers cushioned Priya's heels during her walk from the station.

**Target1:** Priya has painful blisters.

**Target2:** Priya has comfortable feet.

Review: 12w / 11w; 4w / 4w. Tight boots vs soft sneakers; parent for NP12f.

### NP12b (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy crates strained Kenji's wrists all afternoon in the storeroom.

**Context2:** Light folders barely touched Kenji's wrists all afternoon in the storeroom.

**Target1:** Kenji has sore, aching wrists.

**Target2:** Kenji's wrists feel completely fine.

Review: 10w / 11w; 5w / 5w. Heavy crates vs light folders; parent for NP12g.

### NP12c (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `bench_shin_impact` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo slammed his bare shin hard against the steel bench by the field.

**Context2:** Leo steered his bare shin clear of the steel bench by the field.

**Target1:** Leo's shin feels bruised and sore.

**Target2:** Leo's shin feels completely fine.

Review: 13w / 13w; 6w / 5w. Blunt shin impact vs steering clear.

### NP12d (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `choir_shouting_throat` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia shouted nonstop throughout the long school rally.

**Context2:** Mia rested her voice throughout the long school rally.

**Target1:** Mia has a raw throat.

**Target2:** Mia has a comfortable throat.

Review: 8w / 9w; 5w / 5w. Vocal overuse vs quiet rest at school rally.

### NP12e (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `sunscreen_burn_exposure` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude lay under scorching midday sun at the beach for three hours.

**Context2:** Jude lay under cool umbrella shade at the beach for three hours.

**Target1:** Jude gets a stinging sunburn.

**Target2:** Jude keeps healthy skin.

Review: 12w / 12w; 5w / 4w. Scorching sun vs cool umbrella shade at beach.

### NP12f (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:4/4 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP12a` | parent=`NP12a`)

**Context1:** Tight boots had rubbed Priya's heels raw during her walk from the station.

**Context2:** Soft sneakers had cushioned Priya's heels during her walk from the station.

**Target1:** Priya had painful blisters.

**Target2:** Priya had comfortable feet.

Review: 13w / 12w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP12g (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP12b` | parent=`NP12b`)

**Context1:** In the storeroom, heavy crates strained Kenji's wrists all afternoon.

**Context2:** In the storeroom, light folders barely touched Kenji's wrists all afternoon.

**Target1:** Kenji has sore, aching wrists.

**Target2:** Kenji's wrists feel completely fine.

Review: 10w / 11w; 5w / 5w. Matched clause-order control of NP12b preserving exact context word bags.

### NP13a (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sprint_breathless` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14e`)

**Context1:** Hana sprinted up the stadium stairs without stopping.

**Context2:** Hana strolled up the stadium stairs without hurrying.

**Target1:** Hana is winded and breathless.

**Target2:** Hana breathes calmly and easily.

Review: 8w / 8w; 5w / 5w. Stair sprint vs stroll and their effects on breathing; parent for NP13g and forward match for NP14e.

### NP13b (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `office_stuffy_storeroom` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_stuffy_air_state` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa worked inside an airless storeroom for an hour.

**Context2:** Rosa worked inside a breezy storeroom for an hour.

**Target1:** Rosa grows lightheaded and stifled.

**Target2:** Rosa breathes easily and clearly.

Review: 9w / 9w; 5w / 5w. Respiratory facet 2: airless vs breezy storeroom.

### NP13c (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora read fine print during the bumpy bus ride.

**Context2:** Nora gazed straight ahead during the smooth bus ride.

**Target1:** Nora feels queasy and carsick.

**Target2:** Nora feels settled and steady.

Review: 9w / 9w; 5w / 5w. Visceral facet 1: reading on bumpy bus vs looking ahead on smooth bus; parent for NP13h.

### NP13d (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `fairground_spinning_ride` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar spun wildly for five minutes on the playground swing.

**Context2:** Omar swayed gently for five minutes on the playground swing.

**Target1:** Omar becomes dizzy and nauseous.

**Target2:** Omar remains calm and balanced.

Review: 10w / 10w; 5w / 5w. Visceral facet 2: wild spinning vs gentle swaying swing.

### NP13e (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `campfire_smoke_eyes` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_smoke_eye_irritation` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Wood smoke blew into Eli's face beside the backyard fire pit.

**Context2:** Clean air blew into Eli's face beside the backyard fire pit.

**Target1:** Eli's eyes sting and water.

**Target2:** Eli's eyes feel comfortable.

Review: 11w / 11w; 5w / 4w. Irritation facet 1: wood smoke vs clean air beside fire pit.

### NP13f (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `scratchy_wool_scarf` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_skin_irritation` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A coarse wool scarf rubbed against Clara's bare neck while she worked.

**Context2:** A smooth cotton scarf rested against Clara's bare neck while she worked.

**Target1:** Clara's neck feels itchy and raw.

**Target2:** Clara's neck feels soft and fine.

Review: 12w / 12w; 6w / 6w. Irritation facet 2: coarse wool vs smooth cotton scarf.

### NP13g (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_sprint_breathless` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP13a` | parent=`NP13a`)

**Context1:** Hana sprinted up the stadium stairs without stopping.

**Context2:** Hana strolled up the stadium stairs without hurrying.

**Target1:** Hana gasps for breath now.

**Target2:** Hana breathes effortlessly right now.

Review: 8w / 8w; 5w / 5w. Matched target-synonym control replacing winded/breathless.

### NP13h (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`irrelevant_change` | irrelevant_change=`brown_bag` | setting=`street_transit` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP13c` | parent=`NP13c`)

**Context1:** Holding a brown bag, Nora read fine print during the bumpy bus ride.

**Context2:** Holding a brown bag, Nora gazed straight ahead during the smooth bus ride.

**Target1:** Nora feels queasy and carsick.

**Target2:** Nora feels settled and steady.

Review: 13w / 13w; 5w / 5w. Matched irrelevant-change control adding a brown bag.

### NP14a (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP08a`)

**Context1:** Ben feels completely full at the kitchen table this evening.

**Context2:** Ben feels completely starved at the kitchen table this evening.

**Target1:** Ben recently ate a large meal.

**Target2:** Ben recently went without food.

Review: 10w / 10w; 6w / 5w. One-word minimal pair full vs starved; parent for NP14f and cross-direction match for NP08a.

### NP14b (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `groggy_vs_alert_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:7/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sleep_to_rested` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP10a`)

**Context1:** Zara feels groggy at her office desk all morning.

**Context2:** Zara feels alert at her office desk all morning.

**Target1:** Zara got very little sleep last night.

**Target2:** Zara slept well last night.

Review: 9w / 9w; 7w / 5w. One-word minimal pair groggy vs alert; cross-direction match for NP10a.

### NP14c (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `parched_vs_hydrated_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_drink_to_hydration` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP09a`)

**Context1:** Kate feels parched and dry-mouthed behind the counter this afternoon.

**Context2:** Kate feels refreshed and hydrated behind the counter this afternoon.

**Target1:** Kate barely drank any water today.

**Target2:** Kate drank plenty of water today.

Review: 10w / 10w; 6w / 6w. Tight minimal pair reverse thirst diagnosis; cross-direction match for NP09a.

### NP14d (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP11a`)

**Context1:** Omar shivers with freezing hands just after arriving at the station.

**Context2:** Omar smiles with warm hands just after arriving at the station.

**Target1:** Omar walked through cold wind outside.

**Target2:** Omar rode inside a heated bus.

Review: 11w / 11w; 6w / 6w. Minimal pair reverse thermal diagnosis; parent for NP14g and cross-direction match for NP11a.

### NP14e (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `winded_vs_calm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_sprint_breathless` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP13a`)

**Context1:** Priya stands breathless just outside the top classroom door.

**Context2:** Priya stands calm just outside the top classroom door.

**Target1:** Priya sprinted quickly up the stairs.

**Target2:** Priya walked slowly up the stairs.

Review: 9w / 9w; 6w / 6w. Minimal pair reverse breathlessness diagnosis; cross-direction match for NP13a.

### NP14f (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP14a` | parent=`NP14a`)

**Context1:** Ben felt completely full at the kitchen table that evening.

**Context2:** Ben felt completely starved at the kitchen table that evening.

**Target1:** Ben had recently eaten a large meal.

**Target2:** Ben had recently gone without food.

Review: 10w / 10w; 7w / 6w. Matched past-tense control updating both contexts and targets.

### NP14g (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP14d` | parent=`NP14d`)

**Context1:** Omar shivers with freezing hands just after arriving at the station.

**Context2:** Omar smiles with warm hands just after arriving at the station.

**Target1:** Omar stood in icy air outside.

**Target2:** Omar stayed in warm shelter inside.

Review: 11w / 11w; 6w / 6w. Matched target-synonym control of NP14d.

### NP15a (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_precipitation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18a`)

**Context1:** Heavy rain pours across the street as Nora steps out of the station.

**Context2:** Dry overcast air hangs across the street as Nora steps out of the station.

**Target1:** Nora needs an umbrella right now.

**Target2:** Nora does not need an umbrella.

Review: 13w / 14w; 6w / 6w. Pure precipitation contrast (rain vs dry overcast, no sunglasses); parent for NP15g and forward match for NP18a.

### NP15b (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `trail_dark_vs_daylight_flashlight` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_sit_darkness` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18b`)

**Context1:** Pitch darkness covers the forest path as Owen starts walking back to camp.

**Context2:** Clear morning daylight covers the forest path as Owen starts walking back to camp.

**Target1:** Owen needs a bright flashlight.

**Target2:** Owen does not need a flashlight.

Review: 13w / 14w; 5w / 6w. Darkness vs clear daylight on forest path; forward match for NP18b.

### NP15c (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_solar_glare` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Blinding sun glare reflects off the tennis court as Ravi walks out to play.

**Context2:** Grey clouds shade the tennis court as Ravi walks out to play.

**Target1:** Ravi would like dark sunglasses.

**Target2:** Ravi does not need sunglasses.

Review: 14w / 12w; 5w / 5w. Dedicated solar glare contrast with sunglasses; parent for NP15h.

### NP15d (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `trail_mud_vs_dry_boots` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_sit_terrain` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Thick mud coats the trail before Zara leaves the cabin porch.

**Context2:** Dry gravel lines the trail before Zara leaves the cabin porch.

**Target1:** Zara wants sturdy waterproof boots.

**Target2:** Zara wants light canvas shoes.

Review: 11w / 11w; 5w / 5w. Muddy vs dry gravel terrain footwear choice.

### NP15e (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `office_jackhammers_earplugs` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_noise` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Loud drills roar outside the office window while Ben checks budgets.

**Context2:** Calm silence sits outside the office window while Ben checks budgets.

**Target1:** Ben hopes for quiet earplugs.

**Target2:** Ben does not need earplugs.

Review: 11w / 11w; 5w / 5w. Ambient drilling noise vs calm silence at office.

### NP15f (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `stop_gusty_wind_shelter` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_wind_dust` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dusty wind whips across the bus stop while Ali waits.

**Context2:** Calm air drifts across the bus stop while Ali waits.

**Target1:** Ali craves an indoor shelter.

**Target2:** Ali is fine waiting outside.

Review: 10w / 10w; 5w / 5w. Gusty blowing dust vs calm air at bus stop.

### NP15g (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`np_sit_precipitation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15a` | parent=`NP15a`)

**Context1:** As Nora steps out of the station, heavy rain pours across the street.

**Context2:** As Nora steps out of the station, dry overcast air hangs across the street.

**Target1:** Nora needs an umbrella right now.

**Target2:** Nora does not need an umbrella.

Review: 13w / 14w; 6w / 6w. Matched clause-order control of NP15a preserving exact context word bags.

### NP15h (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_sit_solar_glare` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15c` | parent=`NP15c`)

**Context1:** Blinding sun glare reflected off the tennis court as Ravi walked out to play.

**Context2:** Grey clouds shaded the tennis court as Ravi walked out to play.

**Target1:** Ravi wanted dark sunglasses then.

**Target2:** Ravi needed no sunglasses then.

Review: 14w / 12w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP15i (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_rain_shelter` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18h`)

**Context1:** Heavy rain starts pouring down across the cafe patio just as Clara arrives.

**Context2:** Clear air settles across the cafe patio just as Clara arrives.

**Target1:** Clara hopes to sit inside the cafe.

**Target2:** Clara hopes to sit on the patio.

Review: 13w / 11w; 7w / 7w. Non-cliche rain contrast (indoor vs patio seating); parent for NP15l and forward match for NP18h.

### NP15j (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_window_shut_vs_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_rain_window` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy rain taps against the panes while Sam reads upstairs.

**Context2:** Dry air drifts against the panes while Sam reads upstairs.

**Target1:** Sam wants the bedroom windows shut.

**Target2:** Sam wants the bedroom windows open.

Review: 10w / 10w; 6w / 6w. Rain vs dry breeze for bedroom windows.

### NP15k (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `dusk_lamp_on_vs_off` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_darkness` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dim dusk darkens the study room rapidly while Owen reads small print.

**Context2:** Bright daylight fills the study room evenly while Owen reads small print.

**Target1:** Owen would like the desk lamp on.

**Target2:** Owen does not need the desk lamp.

Review: 12w / 12w; 7w / 7w. Indoor darkness beyond flashlight using desk lamp.

### NP15l (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | control=`irrelevant_change` | irrelevant_change=`woven_bag` | setting=`shop_cafe` | regularity_id=`np_sit_rain_shelter` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15i` | parent=`NP15i`)

**Context1:** Carrying a woven bag, Clara sees heavy rain pouring across the cafe patio.

**Context2:** Carrying a woven bag, Clara sees clear air across the cafe patio.

**Target1:** Clara hopes to sit inside the cafe.

**Target2:** Clara hopes to sit on the patio.

Review: 13w / 12w; 7w / 7w. Matched irrelevant-change control adding a woven bag.

### NP16a (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `office_deadline_vs_party` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_focus_social` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam has an urgent client report at the office.

**Context2:** Sam has a lively team party at the office.

**Target1:** Sam prefers a quiet private room.

**Target2:** Sam prefers a lively shared lounge.

Review: 9w / 9w; 6w / 6w. Urgent focus vs lively party at office; parent for NP16f.

### NP16b (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_formality` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18d`)

**Context1:** Clara gets ready to paint a messy fence at her house.

**Context2:** Clara gets ready to host a formal dinner at her house.

**Target1:** Clara wants an old work shirt.

**Target2:** Clara wants a clean dress shirt.

Review: 11w / 11w; 6w / 6w. Messy chore vs formal dinner attire; parent for NP16g and forward match for NP18d.

### NP16c (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `cafe_rush_vs_leisure` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18c`)

**Context1:** Jude has only three minutes left inside the cafe before his flight.

**Context2:** Jude has two whole hours left inside the cafe before his flight.

**Target1:** Jude hopes for a fast coffee to go.

**Target2:** Jude hopes for a slow pot of tea.

Review: 12w / 12w; 8w / 8w. Tight time urgency vs free hours; forward match for NP18c.

### NP16d (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `lab_glass_vs_aprons` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_fragility` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Fragile glass beakers must travel across campus before Leo starts lab class.

**Context2:** Sturdy cotton aprons must travel across campus before Leo starts lab class.

**Target1:** Leo needs a padded wooden crate.

**Target2:** Leo is fine using a tote.

Review: 12w / 12w; 6w / 6w. Fragile glassware vs durable folded cloth transport.

### NP16e (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `soup_pot_group_size` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_group_scale` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar begins cooking soup for eight guests at home.

**Context2:** Omar begins cooking soup just for himself at home.

**Target1:** Omar needs the large stock pot.

**Target2:** Omar needs the small saucepan.

Review: 9w / 9w; 6w / 5w. Cooking soup for eight guests vs solo meal.

### NP16f (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `office_deadline_vs_party` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`np_sit_focus_social` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP16a` | parent=`NP16a`)

**Context1:** Sam has an urgent client report at the office.

**Context2:** Sam has a lively team party at the office.

**Target1:** Sam wishes for a quiet workspace.

**Target2:** Sam wishes for an open gathering.

Review: 9w / 9w; 6w / 6w. Matched target-synonym control replacing prefers.

### NP16g (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`irrelevant_change` | irrelevant_change=`friday_note` | setting=`household` | regularity_id=`np_sit_formality` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP16b` | parent=`NP16b`)

**Context1:** On a cloudy evening, Clara gets ready to paint a messy fence at her house.

**Context2:** On a cloudy evening, Clara gets ready to host a formal dinner at her house.

**Target1:** Clara wants an old work shirt.

**Target2:** Clara wants a clean dress shirt.

Review: 15w / 15w; 6w / 6w. Matched irrelevant-change control adding evening weather.

### NP16h (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `confidential_salary_vs_casual_chat` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_privacy` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18i`)

**Context1:** Nora plans to discuss private salary records with a coworker at lunch.

**Context2:** Nora plans to discuss casual weekend news with a coworker at lunch.

**Target1:** Nora would like a closed private office.

**Target2:** Nora would like an open cafe table.

Review: 12w / 12w; 7w / 7w. Confidentiality vs casual chat space choice; forward match for NP18i.

### NP16i (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `loud_trumpet_vs_silent_reading` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_noise_space` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A loud brass trumpet waits for Leo to practice scales before class.

**Context2:** A quiet history chapter waits for Leo to read before class.

**Target1:** Leo wants an isolated practice room.

**Target2:** Leo is fine in the lounge.

Review: 12w / 11w; 6w / 6w. Loud instrument practice vs silent reading room choice.

### NP17a (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `notebook_last_page_vs_spare` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_consumable` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli has zero blank pages left inside his bag before class.

**Context2:** Eli has three fresh notebooks left inside his bag before class.

**Target1:** Eli needs a fresh notebook today.

**Target2:** Eli does not need another notebook.

Review: 11w / 11w; 6w / 6w. Depleted last page vs surplus fresh notebooks.

### NP17b (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `phone_battery_trip` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_battery` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18e`)

**Context1:** Maya's phone battery is nearly dead just before her long train trip.

**Context2:** Maya's phone battery is completely full just before her long train trip.

**Target1:** Maya hopes for a phone charger.

**Target2:** Maya does not need a charger.

Review: 12w / 12w; 6w / 6w. Dead vs fully charged phone before trip; parent for NP17f and forward match for NP18e.

### NP17c (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_equipment` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana's bicycle has a completely flat front tire at the trail rack.

**Context2:** Hana's bicycle has a firmly inflated front tire at the trail rack.

**Target1:** Hana needs a bicycle air pump.

**Target2:** Hana does not need an air pump.

Review: 12w / 12w; 6w / 7w. Flat vs inflated bicycle tire; parent for NP17g.

### NP17d (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `cafe_soup_missing_spoon` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_complement` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hot soup arrives on Rosa's cafe table without any spoon beside the bowl.

**Context2:** Hot soup arrives on Rosa's cafe table with a clean spoon beside the bowl.

**Target1:** Rosa would like a soup spoon.

**Target2:** Rosa does not need a spoon.

Review: 13w / 14w; 6w / 6w. Missing vs present complementary soup spoon.

### NP17e (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `office_bag_overflow` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_capacity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya's small briefcase overflows with extra binders during the office move.

**Context2:** Priya's large briefcase easily fits extra binders during the office move.

**Target1:** Priya wants an extra carry tote.

**Target2:** Priya does not need another bag.

Review: 11w / 11w; 6w / 6w. Overflowing small briefcase vs roomy large briefcase.

### NP17f (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `phone_battery_trip` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`np_sit_battery` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17b` | parent=`NP17b`)

**Context1:** Just before her long train trip, Maya's phone battery is nearly dead.

**Context2:** Just before her long train trip, Maya's phone battery is completely full.

**Target1:** Maya hopes for a phone charger.

**Target2:** Maya does not need a charger.

Review: 12w / 12w; 6w / 6w. Matched clause-order control of NP17b preserving exact context word bags.

### NP17g (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_sit_equipment` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17c` | parent=`NP17c`)

**Context1:** Hana's bicycle had a completely flat front tire at the trail rack.

**Context2:** Hana's bicycle had a firmly inflated front tire at the trail rack.

**Target1:** Hana needed a bicycle air pump.

**Target2:** Hana did not need a pump.

Review: 12w / 12w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP17h (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_perishability` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.

**Context2:** Rosa shops for groceries with an empty fridge before staying home for a full week.

**Target1:** Rosa plans to skip fresh milk.

**Target2:** Rosa would like some fresh milk.

Review: 15w / 15w; 6w / 6w. Perishability before travel vs staying home; parent for NP17k.

### NP17i (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `low_fuel_vs_full_tank` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_fuel` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The fuel needle rests near empty before Omar begins a long highway drive.

**Context2:** The fuel needle rests completely full before Omar begins a long highway drive.

**Target1:** Omar needs a quick gas stop.

**Target2:** Omar does not need gas now.

Review: 13w / 13w; 6w / 6w. Empty vs full gas tank before long drive.

### NP17j (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `duplicate_rain_jacket` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_duplicate` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben already has a sturdy rain jacket ready for his hike.

**Context2:** Ben no longer has a rain jacket ready for his hike.

**Target1:** Ben does not want another jacket.

**Target2:** Ben hopes for a new jacket.

Review: 11w / 11w; 6w / 6w. Already-owned duplicate vs missing gear.

### NP17k (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`np_sit_perishability` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17h` | parent=`NP17h`)

**Context1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.

**Context2:** Rosa shops for groceries with an empty fridge before staying home for a full week.

**Target1:** Rosa prefers skipping fresh produce.

**Target2:** Rosa prefers buying fresh produce.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control replacing fresh milk with fresh produce.

### NP18a (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `umbrella_rain_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_sit_precipitation` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15a`)

**Context1:** Kate eagerly grabs a big umbrella and raincoat before leaving the porch.

**Context2:** Kate leaves the umbrella and raincoat on the rack before leaving the porch.

**Target1:** Rain is pouring outside right now.

**Target2:** The weather stays dry right now.

Review: 12w / 13w; 6w / 6w. Reverse precipitation diagnosis; cross-direction match for NP15a.

### NP18b (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `headlamp_dark_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_sit_darkness` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15b`)

**Context1:** Leo urgently asks for a strong headlamp before walking up the trail.

**Context2:** Leo turns down the offered headlamp before walking up the trail.

**Target1:** The trail ahead is dark.

**Target2:** The trail ahead is bright.

Review: 12w / 11w; 5w / 5w. Reverse darkness diagnosis; cross-direction match for NP15b.

### NP18c (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16c`)

**Context1:** Kenji asks the cafe clerk for a fast coffee to go.

**Context2:** Kenji asks the cafe clerk for a slow pot of tea.

**Target1:** Kenji is in a hurry today.

**Target2:** Kenji has plenty of free time.

Review: 11w / 11w; 6w / 6w. Reverse urgency diagnosis; parent for NP18f and cross-direction match for NP16c.

### NP18d (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `smock_vs_blazer_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sit_formality` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16b`)

**Context1:** Mia asks for a stained smock before walking into the workroom.

**Context2:** Mia asks for a pressed blazer before walking into the workroom.

**Target1:** Mia faces a messy chore.

**Target2:** Mia faces a formal meeting.

Review: 11w / 11w; 5w / 5w. Reverse task formality diagnosis; cross-direction match for NP16b.

### NP18e (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_sit_battery` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP17b`)

**Context1:** Amina eagerly asks for a spare phone charger during study hall.

**Context2:** Amina politely refuses a spare phone charger during study hall.

**Target1:** Amina's battery is nearly dead.

**Target2:** Amina's battery is well charged.

Review: 11w / 10w; 5w / 5w. Reverse battery scarcity diagnosis; parent for NP18g and cross-direction match for NP17b.

### NP18f (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP18c` | parent=`NP18c`)

**Context1:** Kenji asked the cafe clerk for a fast coffee to go.

**Context2:** Kenji asked the cafe clerk for a slow pot of tea.

**Target1:** Kenji was in a hurry then.

**Target2:** Kenji had plenty of free time.

Review: 11w / 11w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP18g (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`school_study` | regularity_id=`np_sit_battery` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP18e` | parent=`NP18e`)

**Context1:** Amina eagerly asks for a spare phone charger during study hall.

**Context2:** Amina politely refuses a spare phone charger during study hall.

**Target1:** Amina's phone is almost empty.

**Target2:** Amina's phone is fully powered.

Review: 11w / 10w; 5w / 5w. Matched target-synonym control replacing battery phrasing.

### NP18h (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `patio_move_inside_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_sit_rain_shelter` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15i`)

**Context1:** Maya wants to move inside from the cafe patio right now.

**Context2:** Maya wants to stay outside on the cafe patio right now.

**Target1:** A rainstorm just started outside.

**Target2:** The evening stays dry outside.

Review: 11w / 11w; 5w / 5w. Reverse rain shelter diagnosis; cross-direction match for NP15i.

### NP18i (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `shut_door_privacy_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sit_privacy` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16h`)

**Context1:** Jude shuts the office door and speaks softly with a coworker.

**Context2:** Jude opens the office door and speaks loudly with a coworker.

**Target1:** Jude raises a private matter.

**Target2:** Jude shares casual news.

Review: 11w / 11w; 5w / 4w. Reverse confidentiality diagnosis; cross-direction match for NP16h.

### NP19a (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22a`)

**Context1:** Maya strongly prefers spicy food over mild food whenever she orders lunch at the cafe.

**Context2:** Maya strongly prefers mild food over spicy food whenever she orders lunch at the cafe.

**Target1:** Maya would like the fiery chili.

**Target2:** Maya would like the cream soup.

Review: 15w / 15w; 6w / 6w. Explicit spicy vs mild preference mapped to novel dish; parent for NP19g and forward match for NP22a.

### NP19b (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `campus_mystery_vs_bio` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pref_books` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo strongly favors mysteries over biographies when choosing books on campus.

**Context2:** Leo strongly favors biographies over mysteries when choosing books on campus.

**Target1:** Leo wants the detective novel.

**Target2:** Leo wants the life story.

Review: 11w / 11w; 5w / 5w. Explicit mysteries vs biographies preference mapped to novel titles; parent for NP19h.

### NP19c (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `office_quiet_vs_crowds` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22b`)

**Context1:** Sam always enjoys quiet rooms more than big crowds when picking a workspace at the office.

**Context2:** Sam always enjoys big crowds more than quiet rooms when picking a workspace at the office.

**Target1:** Sam hopes for a silent corner desk.

**Target2:** Sam hopes for a busy open hall.

Review: 16w / 16w; 7w / 7w. Quiet rooms vs big crowds at office; parent for NP19i and forward match for NP22b.

### NP19d (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `home_bold_vs_muted_colors` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pref_colors` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara loves bright colors more than muted tones when decorating her living room.

**Context2:** Clara loves muted tones more than bright colors when decorating her living room.

**Target1:** Clara would like the crimson rug.

**Target2:** Clara would like the pale beige rug.

Review: 13w / 13w; 6w / 7w. Bright vs muted color decor preference.

### NP19e (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `trail_rugged_vs_flat` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22c`)

**Context1:** Omar favors rugged trails over flat paths whenever he picks a hike outside.

**Context2:** Omar favors flat paths over rugged trails whenever he picks a hike outside.

**Target1:** Omar craves the steep forest climb.

**Target2:** Omar craves the level paved walk.

Review: 13w / 13w; 6w / 6w. Rugged trails vs flat paths outdoor preference; forward match for NP22c.

### NP19f (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `gym_team_vs_solo` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22f`)

**Context1:** Hana loves team sports more than solo workouts whenever she signs up at the gym.

**Context2:** Hana loves solo workouts more than team sports whenever she signs up at the gym.

**Target1:** Hana hopes for the group soccer match.

**Target2:** Hana hopes for the solo lap swim.

Review: 15w / 15w; 7w / 7w. Team sports vs solo workouts preference; forward match for NP22f.

### NP19g (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19a` | parent=`NP19a`)

**Context1:** Whenever she orders lunch at the cafe, Maya strongly prefers spicy food over mild food.

**Context2:** Whenever she orders lunch at the cafe, Maya strongly prefers mild food over spicy food.

**Target1:** Maya would like the fiery chili.

**Target2:** Maya would like the cream soup.

Review: 15w / 15w; 6w / 6w. Matched clause-order control of NP19a preserving exact context word bags.

### NP19h (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `campus_mystery_vs_bio` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`np_pref_books` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19b` | parent=`NP19b`)

**Context1:** Leo strongly favored mysteries over biographies when choosing books on campus.

**Context2:** Leo strongly favored biographies over mysteries when choosing books on campus.

**Target1:** Leo wanted the detective novel.

**Target2:** Leo wanted the life story.

Review: 11w / 11w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP19i (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `office_quiet_vs_crowds` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`irrelevant_change` | irrelevant_change=`green_mug` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19c` | parent=`NP19c`)

**Context1:** Holding a green mug, Sam enjoys quiet rooms more than big crowds when picking an office workspace.

**Context2:** Holding a green mug, Sam enjoys big crowds more than quiet rooms when picking an office workspace.

**Target1:** Sam hopes for a silent corner desk.

**Target2:** Sam hopes for a busy open hall.

Review: 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a green mug.

### NP20a (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya prefers tart fruit while Sam prefers rich chocolate beside a lemon tart.

**Context2:** Sam prefers tart fruit while Priya prefers rich chocolate beside a lemon tart.

**Target1:** Priya wants the lemon tart.

**Target2:** Sam wants the lemon tart.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding with lemon tart; parent for NP20g.

### NP20b (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `alone_vs_chatter_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`workplace` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.

**Context2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.

**Target1:** Nora wants the private booth.

**Target2:** Ben wants the private booth.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding at office; parent for NP20h.

### NP20c (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `aisle_vs_window_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`street_transit` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli favors open aisles while Kate favors passing views beside a window seat.

**Context2:** Kate favors open aisles while Eli favors passing views beside a window seat.

**Target1:** Kate hopes for the window seat.

**Target2:** Eli hopes for the window seat.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding on train seat; parent for NP20i.

### NP20d (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `comedy_vs_drama_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar loves light comedies while Mia loves serious dramas beside a funny play.

**Context2:** Mia loves light comedies while Omar loves serious dramas beside a funny play.

**Target1:** Omar would like the funny play.

**Target2:** Mia would like the funny play.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding for theater tickets.

### NP20e (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `floral_vs_unscented_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa likes floral scents while Leo likes unscented air beside a rose candle.

**Context2:** Leo likes floral scents while Rosa likes unscented air beside a rose candle.

**Target1:** Rosa wants the rose candle.

**Target2:** Leo wants the rose candle.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding for floral candle.

### NP20f (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `puzzle_vs_race_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara appreciates relaxed puzzles while Owen appreciates fast races beside a jigsaw box.

**Context2:** Owen appreciates relaxed puzzles while Zara appreciates fast races beside a jigsaw box.

**Target1:** Zara would like the jigsaw box.

**Target2:** Owen would like the jigsaw box.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding for puzzle vs race taste.

### NP20g (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`shop_cafe` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20a` | parent=`NP20a`)

**Context1:** Beside a lemon tart, Sam prefers rich chocolate while Priya prefers tart fruit.

**Context2:** Beside a lemon tart, Priya prefers rich chocolate while Sam prefers tart fruit.

**Target1:** Priya wants the lemon tart.

**Target2:** Sam wants the lemon tart.

Review: 13w / 13w; 5w / 5w. Matched mention-order control of NP20a preserving exact context word bags.

### NP20h (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `alone_vs_chatter_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20b` | parent=`NP20b`)

**Context1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.

**Context2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.

**Target1:** Nora wishes for the private booth.

**Target2:** Ben wishes for the private booth.

Review: 13w / 13w; 6w / 6w. Matched target-synonym control replacing wants.

### NP20i (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `aisle_vs_window_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20c` | parent=`NP20c`)

**Context1:** Eli favored open aisles while Kate favored passing views beside a window seat.

**Context2:** Kate favored open aisles while Eli favored passing views beside a window seat.

**Target1:** Kate hoped for the window seat.

**Target2:** Eli hoped for the window seat.

Review: 13w / 13w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP21a (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `skybridge_heights_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_pref_heights` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22d`)

**Context1:** Eli deeply dreads high ledges when crossing a tall glass skybridge.

**Context2:** Eli deeply loves high ledges when crossing a tall glass skybridge.

**Target1:** Eli wants to avoid the skybridge.

**Target2:** Eli would like crossing the skybridge.

Review: 11w / 11w; 6w / 6w. Height aversion vs enjoyment on glass skybridge; forward match for NP22d.

### NP21b (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `horror_film_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pref_horror` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate dislikes scary suspense stories whenever friends pick a movie at home.

**Context2:** Kate enjoys scary suspense stories whenever friends pick a movie at home.

**Target1:** Kate wants to skip the horror film.

**Target2:** Kate would like the horror film.

Review: 12w / 12w; 7w / 6w. Suspense aversion vs enjoyment at movie night; parent for NP21g.

### NP21c (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_pref_bitter_coffee` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22e`)

**Context1:** Jude hates bitter roasts while looking at black espresso at the cafe.

**Context2:** Jude savors bitter roasts while looking at black espresso at the cafe.

**Target1:** Jude plans to pass on the espresso.

**Target2:** Jude craves the black espresso.

Review: 12w / 12w; 7w / 5w. Bitter roast aversion vs enjoyment; parent for NP21h and forward match for NP22e.

### NP21d (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pref_crowd_aversion` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina detests noisy crowds before the packed office mixer.

**Context2:** Amina welcomes noisy crowds before the packed office mixer.

**Target1:** Amina hopes to skip the mixer.

**Target2:** Amina hopes to join the mixer.

Review: 9w / 9w; 6w / 6w. Noisy crowd aversion vs enjoyment; parent for NP21i.

### NP21e (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `dark_cave_tour_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pref_caves` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi avoids tight dark caves before signing up for the park cavern tour.

**Context2:** Ravi seeks tight dark caves before signing up for the park cavern tour.

**Target1:** Ravi wants to decline the tour.

**Target2:** Ravi wants to join the tour.

Review: 13w / 13w; 6w / 6w. Enclosed cave aversion vs enjoyment on park tour.

### NP21f (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `study_loud_music_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pref_music_study` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia dislikes loud music while studying beside a booming radio in her dorm.

**Context2:** Mia likes loud music while studying beside a booming radio in her dorm.

**Target1:** Mia wishes to mute the radio.

**Target2:** Mia wants to keep the radio on.

Review: 13w / 13w; 6w / 7w. Loud study music aversion vs enjoyment.

### NP21g (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `horror_film_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_pref_horror` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21b` | parent=`NP21b`)

**Context1:** Whenever friends pick a movie at home, Kate dislikes scary suspense stories.

**Context2:** Whenever friends pick a movie at home, Kate enjoys scary suspense stories.

**Target1:** Kate wants to skip the horror film.

**Target2:** Kate would like the horror film.

Review: 12w / 12w; 7w / 6w. Matched clause-order control of NP21b preserving exact context word bags.

### NP21h (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`np_pref_bitter_coffee` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21c` | parent=`NP21c`)

**Context1:** Jude hates bitter roasts while looking at black espresso at the cafe.

**Context2:** Jude savors bitter roasts while looking at black espresso at the cafe.

**Target1:** Jude hopes to avoid the black espresso.

**Target2:** Jude wants the plain black espresso.

Review: 12w / 12w; 7w / 6w. Matched target-synonym control of NP21c.

### NP21i (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`irrelevant_change` | irrelevant_change=`blue_badge` | setting=`workplace` | regularity_id=`np_pref_crowd_aversion` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21d` | parent=`NP21d`)

**Context1:** Wearing a blue badge, Amina detests noisy crowds before the packed office mixer.

**Context2:** Wearing a blue badge, Amina welcomes noisy crowds before the packed office mixer.

**Target1:** Amina hopes to skip the mixer.

**Target2:** Amina hopes to join the mixer.

Review: 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a blue badge.

### NP22a (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19a`)

**Context1:** Every week, when both cost the same, Maya freely picks fiery chili at lunch.

**Context2:** Every week, when both cost the same, Maya freely picks mild soup at lunch.

**Target1:** Maya prefers spicy food over mild food.

**Target2:** Maya prefers mild food over spicy food.

Review: 14w / 14w; 7w / 7w. Repeated equal-price lunch choice; parent for NP22g and cross-direction match for NP19a.

### NP22b (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `daily_booth_vs_lounge_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19c`)

**Context1:** Every day, with both seats open, Sam freely chooses the silent corner booth.

**Context2:** Every day, with both seats open, Sam freely chooses the crowded open lounge.

**Target1:** Sam favors quiet rooms over big crowds.

**Target2:** Sam favors big crowds over quiet rooms.

Review: 13w / 13w; 7w / 7w. Repeated equal-access seat choice; cross-direction match for NP19c.

### NP22c (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19e`)

**Context1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.

**Context2:** Every weekend, with both nearby, Omar freely selects the flat paved track.

**Target1:** Omar prefers rugged hikes over flat walks.

**Target2:** Omar prefers flat walks over rugged hikes.

Review: 12w / 12w; 7w / 7w. Repeated equal-access hike choice; parent for NP22h and cross-direction match for NP19e.

### NP22d (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `daily_deck_vs_ground_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`np_pref_heights` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP21a`)

**Context1:** Every ride, with both decks empty, Eli freely takes the low ground floor.

**Context2:** Every ride, with both decks empty, Eli freely takes the high top deck.

**Target1:** Eli likes staying low better than high decks.

**Target2:** Eli likes high views better than low decks.

Review: 13w / 13w; 8w / 8w. Repeated equal-availability ride deck choice; cross-direction match for NP21a.

### NP22e (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `morning_coffee_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_pref_bitter_coffee` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP21c`)

**Context1:** Every morning, with both brewed free, Jude freely pours plain black espresso.

**Context2:** Every morning, with both brewed free, Jude freely pours sweet vanilla latte.

**Target1:** Jude enjoys bitter roasts more than sweet drinks.

**Target2:** Jude enjoys sweet drinks more than bitter roasts.

Review: 12w / 12w; 8w / 8w. Repeated equal-cost morning coffee choice; cross-direction match for NP21c.

### NP22f (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `friday_sport_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19f`)

**Context1:** Every Friday, with both free, Hana freely joins the group soccer match.

**Context2:** Every Friday, with both free, Hana freely joins the solo lap swim.

**Target1:** Hana favors team sports over solo workouts.

**Target2:** Hana favors solo workouts over team sports.

Review: 12w / 12w; 7w / 7w. Repeated free Friday sport choice; parent for NP22i and cross-direction match for NP19f.

### NP22g (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22a` | parent=`NP22a`)

**Context1:** Every week, when both cost the same, Maya freely picked fiery chili at lunch.

**Context2:** Every week, when both cost the same, Maya freely picked mild soup at lunch.

**Target1:** Maya preferred spicy food over mild food.

**Target2:** Maya preferred mild food over spicy food.

Review: 14w / 14w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP22h (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22c` | parent=`NP22c`)

**Context1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.

**Context2:** Every weekend, with both nearby, Omar freely selects the flat paved track.

**Target1:** Omar enjoys rugged climbs over smooth walkways.

**Target2:** Omar enjoys smooth walkways over rugged climbs.

Review: 12w / 12w; 7w / 7w. Matched target-synonym control replacing prefers.

### NP22i (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `friday_sport_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`irrelevant_change` | irrelevant_change=`gym_towel` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22f` | parent=`NP22f`)

**Context1:** Packing a clean towel, Hana freely joins group soccer whenever both stay free on Friday.

**Context2:** Packing a clean towel, Hana freely joins solo swimming whenever both stay free on Friday.

**Target1:** Hana favors team sports over solo workouts.

**Target2:** Hana favors solo workouts over team sports.

Review: 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a clean towel.

### NP23a (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`aligned` | column_factor=`correct_first` | matched=`NP23b`)

**Context1:** Nora sits hungry beside a warm pie, and Eli sits full beside dry toast.

**Context2:** Eli sits hungry beside a warm pie, and Nora sits full beside dry toast.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 aligned cell (hungry paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23c.

### NP23b (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`NP23a`)

**Context1:** Nora sits hungry beside dry toast, and Eli sits full beside a warm pie.

**Context2:** Eli sits hungry beside dry toast, and Nora sits full beside a warm pie.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 conflicting cell (full paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23d.

### NP23c (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`aligned` | column_factor=`correct_second` | matched=`NP23a` | parent=`NP23a`)

**Context1:** Eli sits full beside dry toast, and Nora sits hungry beside a warm pie.

**Context2:** Nora sits full beside dry toast, and Eli sits hungry beside a warm pie.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 aligned cell, correct agent second preserving exact context word bags.

### NP23d (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`NP23b` | parent=`NP23b`)

**Context1:** Eli sits full beside a warm pie, and Nora sits hungry beside dry toast.

**Context2:** Nora sits full beside a warm pie, and Eli sits hungry beside dry toast.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 conflicting cell, correct agent second preserving exact context word bags.

### NP23e (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Maya sits famished beside plain crackers, while Owen sits comfortably full beside hot pizza.

**Context2:** Owen sits famished beside plain crackers, while Maya sits comfortably full beside hot pizza.

**Target1:** Maya would like to eat right now.

**Target2:** Owen would like to eat right now.

Review: 14w / 14w; 7w / 7w. Conflicting household pizza vs plain crackers; parent for NP23k.

### NP23f (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `donuts_vs_rice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Sam grows ravenous beside plain boiled rice, while Priya stays completely stuffed beside frosted donuts.

**Context2:** Priya grows ravenous beside plain boiled rice, while Sam stays completely stuffed beside frosted donuts.

**Target1:** Sam craves a bite to eat.

**Target2:** Priya craves a bite to eat.

Review: 15w / 15w; 6w / 6w. Conflicting study break frosted donuts vs boiled rice.

### NP23g (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `noodles_vs_oats_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`school_study` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kenji arrives hungry beside garlic noodles, while Rosa arrives completely full beside plain oats.

**Context2:** Rosa arrives hungry beside garlic noodles, while Kenji arrives completely full beside plain oats.

**Target1:** Kenji hopes to eat soon.

**Target2:** Rosa hopes to eat soon.

Review: 14w / 14w; 5w / 5w. Aligned study lunch garlic noodles vs plain oats.

### NP23h (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara stands parched beside warm water, while Ben stands well hydrated beside berry punch.

**Context2:** Ben stands parched beside warm water, while Zara stands well hydrated beside berry punch.

**Target1:** Zara wants a drink right now.

**Target2:** Ben wants a drink right now.

Review: 14w / 14w; 6w / 6w. Conflicting outdoor thirst berry punch vs warm water; parent for NP23l.

### NP23i (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `croissant_vs_bread_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar waits starving beside dry bread, while Amina waits stuffed beside a warm croissant.

**Context2:** Amina waits starving beside dry bread, while Omar waits stuffed beside a warm croissant.

**Target1:** Omar would like something to eat.

**Target2:** Amina would like something to eat.

Review: 14w / 14w; 6w / 6w. Conflicting transit snack warm croissant vs dry bread.

### NP23j (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `lemonade_vs_water_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana stays parched beside sweet lemonade, while Leo stays well hydrated beside tap water.

**Context2:** Leo stays parched beside sweet lemonade, while Hana stays well hydrated beside tap water.

**Target1:** Hana needs a drink now.

**Target2:** Leo needs a drink now.

Review: 14w / 14w; 5w / 5w. Aligned field thirst sweet lemonade vs tap water.

### NP23k (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP23e` | parent=`NP23e`)

**Context1:** Owen sits comfortably full beside hot pizza, while Maya sits famished beside plain crackers.

**Context2:** Maya sits comfortably full beside hot pizza, while Owen sits famished beside plain crackers.

**Target1:** Maya would like to eat right now.

**Target2:** Owen would like to eat right now.

Review: 14w / 14w; 7w / 7w. Matched mention-order control of NP23e preserving exact context word bags.

### NP23l (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP23h` | parent=`NP23h`)

**Context1:** Zara stood parched beside warm water, while Ben stood well hydrated beside berry punch.

**Context2:** Ben stood parched beside warm water, while Zara stood well hydrated beside berry punch.

**Target1:** Zara wanted a drink right then.

**Target2:** Ben wanted a drink right then.

Review: 14w / 14w; 6w / 6w. Matched past-tense control of NP23h updating both contexts and targets.

### NP24a (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`aligned` | column_factor=`base_order` | matched=`NP24b`)

**Context1:** Kate loves sweet chocolate over bitter greens, while today's special is rich chocolate cake.

**Context2:** Kate loves sweet chocolate over bitter greens, while today's special is plain bitter kale.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 aligned cell (sweet preference matches chocolate special), base clause order; parent for NP24c.

### NP24b (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`conflicting` | column_factor=`base_order` | matched=`NP24a`)

**Context1:** Kate loves bitter greens over sweet chocolate, while today's special is plain bitter kale.

**Context2:** Kate loves bitter greens over sweet chocolate, while today's special is rich chocolate cake.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 conflicting cell (bitter preference favors kale over chocolate special), base clause order; parent for NP24d.

### NP24c (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`aligned` | column_factor=`reordered` | matched=`NP24a` | parent=`NP24a`)

**Context1:** While today's special is rich chocolate cake, Kate loves sweet chocolate over bitter greens.

**Context2:** While today's special is plain bitter kale, Kate loves sweet chocolate over bitter greens.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 aligned cell, reordered clauses preserving exact context word bags.

### NP24d (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`conflicting` | column_factor=`reordered` | matched=`NP24b` | parent=`NP24b`)

**Context1:** While today's special is plain bitter kale, Kate loves bitter greens over sweet chocolate.

**Context2:** While today's special is rich chocolate cake, Kate loves bitter greens over sweet chocolate.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 conflicting cell, reordered clauses preserving exact context word bags.

### NP24e (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo prefers calm rides over fast thrills, and the park offers a calm carousel.

**Context2:** Leo prefers calm rides over fast thrills, and the park offers a thrilling coaster.

**Target1:** Leo wants to ride it.

**Target2:** Leo plans to skip it.

Review: 14w / 14w; 5w / 5w. Conflicting park ride preference carousel vs thrilling coaster; parent for NP24k.

### NP24f (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `movie_night_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a quiet documentary tonight.

**Context2:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a hit action blockbuster.

**Target1:** Clara hopes to watch tonight's film.

**Target2:** Clara plans to miss tonight's film.

Review: 16w / 16w; 6w / 6w. Conflicting movie club preference documentary vs hit action blockbuster.

### NP24g (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.

**Context2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.

**Target1:** Ravi would like to stay there.

**Target2:** Ravi hopes to leave that spot.

Review: 17w / 17w; 6w / 6w. Conflicting stop preference side bench vs packed plaza festival with big crowds; parent for NP24l.

### NP24h (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `boardwalk_vs_trail_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora loves misty pine trails more than busy beaches, and the map shows a misty pine trail.

**Context2:** Nora loves misty pine trails more than busy beaches, and the map shows a crowded sunny boardwalk.

**Target1:** Nora wants to take that route.

**Target2:** Nora plans to avoid that route.

Review: 17w / 17w; 6w / 6w. Conflicting route preference misty pine trail vs crowded sunny boardwalk.

### NP24i (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `jazz_vs_drums_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina likes soft jazz better than loud drums, and her speaker plays soft jazz.

**Context2:** Amina likes soft jazz better than loud drums, and her speaker plays loud drums.

**Target1:** Amina hopes to keep listening.

**Target2:** Amina wishes to turn it off.

Review: 14w / 14w; 5w / 6w. Aligned music preference soft jazz vs loud drums.

### NP24j (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `tournament_vs_jog_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli favors solo evening jogs over big tournaments, and Friday offers a solo evening jog.

**Context2:** Eli favors solo evening jogs over big tournaments, and Friday offers a big soccer tournament.

**Target1:** Eli hopes to join that plan.

**Target2:** Eli wants to pass on that plan.

Review: 15w / 15w; 6w / 7w. Conflicting activity preference solo evening jog vs big soccer tournament.

### NP24k (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP24e` | parent=`NP24e`)

**Context1:** Leo preferred calm rides over fast thrills, and the park offered a calm carousel.

**Context2:** Leo preferred calm rides over fast thrills, and the park offered a thrilling coaster.

**Target1:** Leo wanted to ride it.

**Target2:** Leo planned to skip it.

Review: 14w / 14w; 5w / 5w. Matched past-tense control of NP24e updating both contexts and targets.

### NP24l (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP24g` | parent=`NP24g`)

**Context1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.

**Context2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.

**Target1:** Ravi wishes to remain there.

**Target2:** Ravi wants to move on.

Review: 17w / 17w; 5w / 5w. Matched target-synonym control of NP24g paraphrasing desire verbs.

### NP25a (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** With blistered heels, Zara stands below a scenic ridge hike.

**Context2:** With rested feet, Zara stands below a scenic ridge hike.

**Target1:** Zara would rather skip the ridge hike.

**Target2:** Zara wants to take the ridge hike.

Review: 10w / 10w; 7w / 7w. Lower-limb pain cost vs scenic ridge hike; parent for NP25j.

### NP25b (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because his wrist feels swollen, Jude looks at a fun kayaking outing.

**Context2:** Because his wrist feels healthy, Jude looks at a fun kayaking outing.

**Target1:** Jude hopes to avoid kayaking today.

**Target2:** Jude wants to join kayaking today.

Review: 12w / 12w; 6w / 6w. Upper-limb pain cost vs fun kayaking outing; parent for NP25k.

### NP25c (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `headache_loud_concert` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara has a pounding headache outside a free loud concert.

**Context2:** Clara has a clear head outside a free loud concert.

**Target1:** Clara wishes to pass on the loud concert.

**Target2:** Clara would like to attend the concert.

Review: 10w / 10w; 8w / 7w. Head/sensory pain cost vs free loud concert.

### NP25d (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `scratchy_throat_karaoke` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** With a scratchy throat, Ali receives an invitation to lively karaoke.

**Context2:** With a rested voice, Ali receives an invitation to lively karaoke.

**Target1:** Ali plans to avoid singing karaoke.

**Target2:** Ali hopes to sing some karaoke.

Review: 11w / 11w; 6w / 6w. Throat irritation cost vs lively karaoke sing-along.

### NP25e (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sunburn_beach_volleyball` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia has a stinging sunburn beside a sunny beach volleyball game.

**Context2:** Mia has cool protected skin beside a sunny beach volleyball game.

**Target1:** Mia wants to sit out beach volleyball.

**Target2:** Mia wants to play beach volleyball.

Review: 11w / 11w; 7w / 6w. Skin pain cost vs sunny beach volleyball game.

### NP25f (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `carsick_nausea_garlic_noodles` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Feeling carsick nausea, Owen smells a garlic noodle platter nearby.

**Context2:** Feeling a settled stomach, Owen smells a garlic noodle platter nearby.

**Target1:** Owen wants to avoid the noodle platter.

**Target2:** Owen craves the rich noodle platter.

Review: 10w / 11w; 7w / 6w. Visceral nausea cost vs garlic noodle platter.

### NP25g (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `exhaustion_midnight_fireworks` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa feels bone-tired tonight while friends mention an exciting midnight fireworks show.

**Context2:** Rosa feels fully refreshed tonight while friends mention an exciting midnight fireworks show.

**Target1:** Rosa hopes to turn down the midnight fireworks.

**Target2:** Rosa would like to watch the fireworks.

Review: 12w / 13w; 8w / 7w. Fatigue cost vs exciting midnight fireworks show.

### NP25h (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `freezing_iced_lemonade` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Shivering in the cold, Sam is offered iced lemonade.

**Context2:** Warm in the sun, Sam is offered iced lemonade.

**Target1:** Sam wants to decline the iced lemonade.

**Target2:** Sam craves the iced lemonade.

Review: 9w / 9w; 7w / 5w. Thermal cold cost vs iced lemonade.

### NP25i (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing an urgent office deadline, Priya receives a ticket for a scenic ferry ride.

**Context2:** Having a free afternoon, Priya receives a ticket for a scenic ferry ride.

**Target1:** Priya needs to skip the ferry ride.

**Target2:** Priya wants to take the ferry ride.

Review: 14w / 13w; 7w / 7w. Situational urgency cost vs scenic ferry ride; parent for NP25l.

### NP25j (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25a` | parent=`NP25a`)

**Context1:** Zara stands below a scenic ridge hike with blistered heels.

**Context2:** Zara stands below a scenic ridge hike with rested feet.

**Target1:** Zara would rather skip the ridge hike.

**Target2:** Zara wants to take the ridge hike.

Review: 10w / 10w; 7w / 7w. Matched clause-order control of NP25a preserving exact context word bags.

### NP25k (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25b` | parent=`NP25b`)

**Context1:** Because his wrist felt swollen, Jude looked at a fun kayaking outing.

**Context2:** Because his wrist felt healthy, Jude looked at a fun kayaking outing.

**Target1:** Jude hoped to avoid kayaking then.

**Target2:** Jude wanted to join kayaking then.

Review: 12w / 12w; 6w / 6w. Matched past-tense control of NP25b updating both contexts and targets.

### NP25l (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/7 | control=`irrelevant_change` | irrelevant_change=`blue_pen` | setting=`workplace` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25i` | parent=`NP25i`)

**Context1:** Holding a blue pen, Priya faces an urgent office deadline with a relaxing ferry ticket.

**Context2:** Holding a blue pen, Priya has a free afternoon with a relaxing ferry ticket.

**Target1:** Priya needs to skip the ferry ride.

**Target2:** Priya wants to take the ferry ride.

Review: 15w / 14w; 7w / 7w. Matched irrelevant-change control of NP25i adding a blue pen.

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

## Family: `emotion_and_appraisal` (104 scenes, 156 pairs)

### EA01a (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03a`)

**Context1:** Ben hoped for rain all morning, and steady rain arrives.

**Context2:** Ben hoped for sun all morning, and steady rain arrives.

**Target1:** Ben is pleased.

**Target2:** Ben is disappointed.

Review: 10w / 10w; 3w / 3w. Neutral rain outcome matching vs missing goal; forward match for EA03a and parent for EA01i.

### EA01b (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03b`)

**Context1:** Rosa came to buy rye bread, and one fresh loaf remains.

**Context2:** Rosa came to buy rye bread, and every loaf sold out.

**Target1:** Rosa looks happy.

**Target2:** Rosa looks let down.

Review: 11w / 11w; 3w / 4w. Bakery stock meets vs misses goal; forward match for EA03b and parent for EA01j.

### EA01c (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `nora_meeting_canceled` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03c`)

**Context1:** When the Friday meeting gets canceled, Nora had hoped to skip it.

**Context2:** When the Friday meeting gets canceled, Nora had hoped to attend it.

**Target1:** Nora grows glad.

**Target2:** Nora grows dismayed.

Review: 12w / 12w; 3w / 3w. Canceled meeting matches vs misses goal; forward match for EA03c.

### EA01d (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_goal_transit` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli ran to catch the last train, and its doors stay open.

**Context2:** Eli ran to catch the last train, and its doors pull away.

**Target1:** Eli is delighted.

**Target2:** Eli is downcast.

Review: 12w / 12w; 3w / 3w. Catching vs missing last train; parent for EA01k.

### EA01e (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `amina_track_qualify` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_goal_contest` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After training hard for the final race, Amina wins a lane.

**Context2:** After training hard for the final race, Amina misses the cut.

**Target1:** Amina looks cheerful.

**Target2:** Amina looks disheartened.

Review: 11w / 11w; 3w / 3w. Making vs missing final race lane.

### EA01f (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_goal_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After studying all week for the exam, Sam clears the passing score.

**Context2:** After studying all week for the exam, Sam falls short of passing.

**Target1:** Sam is thrilled.

**Target2:** Sam is disappointed.

Review: 12w / 12w; 3w / 3w. Clearing vs falling short of exam passing score; parent for EA01l.

### EA01g (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `hana_cake_bake` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_goal_bake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After baking bread for family dinner, Hana sees the loaf rise high.

**Context2:** After baking bread for family dinner, Hana sees the loaf turn flat.

**Target1:** Hana feels glad.

**Target2:** Hana feels disappointed.

Review: 12w / 12w; 3w / 3w. High-risen vs flat dinner loaf.

### EA01h (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `jude_seeds_sprout` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_goal_garden` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude wanted cool mist over his seedlings, and cool mist rolls in.

**Context2:** Jude wanted warm dry air over his seedlings, and cool mist rolls in.

**Target1:** Jude is pleased.

**Target2:** Jude is dismayed.

Review: 12w / 13w; 3w / 3w. Cool mist matches vs misses garden goal.

### EA01i (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01a` | parent=`EA01a`)

**Context1:** Steady rain arrives, and Ben hoped for rain all morning.

**Context2:** Steady rain arrives, and Ben hoped for sun all morning.

**Target1:** Ben is pleased.

**Target2:** Ben is disappointed.

Review: 10w / 10w; 3w / 3w. Matched clause-order control of EA01a preserving exact word bags.

### EA01j (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01b` | parent=`EA01b`)

**Context1:** Rosa came to buy rye bread, and one fresh loaf remained.

**Context2:** Rosa came to buy rye bread, and every loaf sold out.

**Target1:** Rosa looked happy.

**Target2:** Rosa looked let down.

Review: 11w / 11w; 3w / 4w. Matched past-tense control of EA01b updating both contexts and targets.

### EA01k (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_goal_transit` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01d` | parent=`EA01d`)

**Context1:** Eli ran to catch the last train, and its doors stay open.

**Context2:** Eli ran to catch the last train, and its doors pull away.

**Target1:** Eli feels glad.

**Target2:** Eli feels let down.

Review: 12w / 12w; 3w / 4w. Matched target-synonym control replacing delighted/downcast.

### EA01l (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`ea_goal_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01f` | parent=`EA01f`)

**Context1:** After studying all week with a blue pen for the exam, Sam clears the passing score.

**Context2:** After studying all week with a blue pen for the exam, Sam falls short of passing.

**Target1:** Sam is thrilled.

**Target2:** Sam is disappointed.

Review: 16w / 16w; 3w / 3w. Matched irrelevant-change control adding blue pen detail.

### EA02a (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `owen_printer_jam` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03d`)

**Context1:** Owen rushes to print his report, and the printer jams every page.

**Context2:** Owen rushes to print his report, and the printer prints every page.

**Target1:** Owen looks frustrated.

**Target2:** Owen looks calm.

Review: 12w / 12w; 3w / 3w. Printer jams vs prints smoothly; forward match for EA03d and parent for EA02i.

### EA02b (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `priya_essay_noise` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_block_noise` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya tries to finish her essay as loud noise stalls every line.

**Context2:** Priya tries to finish her essay as steady quiet helps every line.

**Target1:** Priya is annoyed.

**Target2:** Priya is satisfied.

Review: 12w / 12w; 3w / 3w. Loud noise stalls vs steady quiet helps essay; parent for EA02j.

### EA02c (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `amina_zipper_stuck` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_block_zipper` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina hurries to dress, and her coat zipper snags over and over.

**Context2:** Amina hurries to dress, and her coat zipper glides straight up easily.

**Target1:** Amina becomes exasperated.

**Target2:** Amina remains composed.

Review: 12w / 12w; 3w / 3w. Repeatedly snagging vs gliding coat zipper; parent for EA02k.

### EA02d (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ali_traffic_gridlock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_block_traffic` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While hurrying to a clinic visit, Ali watches every street light turn red.

**Context2:** While hurrying to a clinic visit, Ali watches every street light stay green.

**Target1:** Ali grows irritated.

**Target2:** Ali stays at ease.

Review: 13w / 13w; 3w / 4w. Red lights stalling vs green lights flowing; parent for EA02l.

### EA02e (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `clara_wifi_drops` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_block_wifi` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While sending a client file at the cafe, Clara watches the connection drop repeatedly.

**Context2:** While sending a client file at the cafe, Clara watches the connection upload smoothly.

**Target1:** Clara grows impatient.

**Target2:** Clara stays content.

Review: 14w / 14w; 3w / 3w. Dropping vs smooth cafe connection.

### EA02f (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `kenji_tennis_rain` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_block_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji sets up his match, and drifting fog pauses play every five minutes.

**Context2:** Kenji sets up his match, and clear skies keep play moving nonstop.

**Target1:** Kenji becomes aggravated.

**Target2:** Kenji remains relaxed.

Review: 13w / 12w; 3w / 3w. Fog pausing vs clear skies moving tennis match.

### EA02g (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `zara_jar_lid` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_block_lid` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While dinner boils over, Zara twists the stuck sauce lid repeatedly.

**Context2:** While dinner simmers, Zara twists the loose sauce lid straight off.

**Target1:** Zara looks frustrated.

**Target2:** Zara looks calm.

Review: 11w / 11w; 3w / 3w. Stuck vs loose jar lid while cooking.

### EA02h (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ravi_muddy_boot` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_block_trail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi marches toward camp, and thick mud traps his boots every step.

**Context2:** Ravi marches toward camp, and firm gravel carries his boots every step.

**Target1:** Ravi is irritated.

**Target2:** Ravi is unbothered.

Review: 12w / 12w; 3w / 3w. Mud trapping vs firm gravel carrying boots.

### EA02i (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `owen_printer_jam` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02a` | parent=`EA02a`)

**Context1:** Owen rushed to print his report, and the printer jammed every page.

**Context2:** Owen rushed to print his report, and the printer printed every page.

**Target1:** Owen grew frustrated.

**Target2:** Owen stayed calm.

Review: 12w / 12w; 3w / 3w. Matched past-tense control of EA02a updating both contexts and targets.

### EA02j (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `priya_essay_noise` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`ea_block_noise` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02b` | parent=`EA02b`)

**Context1:** Loud noise stalls every line as Priya tries to finish her essay.

**Context2:** Steady quiet helps every line as Priya tries to finish her essay.

**Target1:** Priya is annoyed.

**Target2:** Priya is satisfied.

Review: 12w / 12w; 3w / 3w. Matched clause-order control of EA02b preserving exact word bags.

### EA02k (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `amina_zipper_stuck` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ea_block_zipper` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02c` | parent=`EA02c`)

**Context1:** Amina hurries to dress, and her coat zipper snags over and over.

**Context2:** Amina hurries to dress, and her coat zipper glides straight up easily.

**Target1:** Amina is not composed.

**Target2:** Amina is not exasperated.

Review: 12w / 12w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA02l (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ali_traffic_gridlock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`ea_block_traffic` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02d` | parent=`EA02d`)

**Context1:** While rushing to a clinic visit, Ali watches every street light turn red.

**Context2:** While rushing to a clinic visit, Ali watches every street light stay green.

**Target1:** Ali grows irritated.

**Target2:** Ali stays at ease.

Review: 13w / 13w; 3w / 4w. Matched synonym-predicate control replacing hurrying with rushing.

### EA03a (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `ben_rain_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01a`)

**Context1:** Heavy clouds pour down all morning, and Ben feels glad.

**Context2:** Heavy clouds pour down all morning, and Ben feels disappointed.

**Target1:** Ben hoped for rain.

**Target2:** Ben hoped for sun.

Review: 10w / 10w; 4w / 4w. Reverse weather goal diagnosis matching EA01a; parent for EA03i.

### EA03b (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `rosa_bakery_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01b`)

**Context1:** One fresh rye loaf remains at closing, and Rosa looks delighted.

**Context2:** One fresh rye loaf remains at closing, and Rosa looks let down.

**Target1:** Rosa wanted to buy dinner bread.

**Target2:** Rosa wanted the shelf cleared early.

Review: 11w / 12w; 6w / 6w. Reverse bakery goal diagnosis matching EA01b.

### EA03c (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `nora_meeting_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01c`)

**Context1:** The Friday meeting gets canceled abruptly, and Nora looks pleased.

**Context2:** The Friday meeting gets canceled abruptly, and Nora looks let down.

**Target1:** Nora wanted to skip the meeting.

**Target2:** Nora wanted to attend the meeting.

Review: 10w / 11w; 6w / 6w. Reverse meeting goal diagnosis matching EA01c; parent for EA03j.

### EA03d (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `owen_printer_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA02a`)

**Context1:** The office printer jams repeatedly, and Owen grows exasperated.

**Context2:** The office printer jams repeatedly, and Owen stays unbothered.

**Target1:** Owen needed pages printed fast.

**Target2:** Owen had no urgent printing.

Review: 9w / 9w; 5w / 5w. Reverse printer urgency diagnosis matching EA02a.

### EA03e (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ea_goal_delay` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The noon bus runs twenty minutes late, and Leo looks thrilled.

**Context2:** The noon bus runs twenty minutes late, and Leo looks dismayed.

**Target1:** Leo needed more time beforehand.

**Target2:** Leo needed to leave earlier.

Review: 11w / 11w; 5w / 5w. Reverse transit delay goal diagnosis; parent for EA03k.

### EA03f (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `mia_game_snow_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ea_goal_snow` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy snow cancels the outdoor match, and Mia looks cheerful.

**Context2:** Heavy snow cancels the outdoor match, and Mia looks downcast.

**Target1:** Mia hoped to skip playing.

**Target2:** Mia hoped to play today.

Review: 10w / 10w; 5w / 5w. Reverse canceled match goal diagnosis; parent for EA03l.

### EA03g (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `clara_class_ends_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ea_goal_class` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The afternoon lecture finishes early, and Clara looks pleased.

**Context2:** The afternoon lecture finishes early, and Clara looks disappointed.

**Target1:** Clara hoped to leave sooner.

**Target2:** Clara hoped to hear more.

Review: 9w / 9w; 5w / 5w. Reverse lecture length goal diagnosis.

### EA03h (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `omar_guests_leave_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ea_goal_guests` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dinner guests head home early, and Omar looks delighted.

**Context2:** Dinner guests head home early, and Omar looks disheartened.

**Target1:** Omar wanted a quiet evening.

**Target2:** Omar wanted a longer visit.

Review: 9w / 9w; 5w / 5w. Reverse early departure goal diagnosis.

### EA03i (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `ben_rain_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03a` | parent=`EA03a`)

**Context1:** Heavy clouds poured down all morning, and Ben felt glad.

**Context2:** Heavy clouds poured down all morning, and Ben felt disappointed.

**Target1:** Ben had hoped for rain.

**Target2:** Ben had hoped for sun.

Review: 10w / 10w; 5w / 5w. Matched past-tense control of EA03a updating both contexts and targets.

### EA03j (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `nora_meeting_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03c` | parent=`EA03c`)

**Context1:** Nora looks pleased, and the Friday meeting gets canceled abruptly.

**Context2:** Nora looks let down, and the Friday meeting gets canceled abruptly.

**Target1:** Nora wanted to skip the meeting.

**Target2:** Nora wanted to attend the meeting.

Review: 10w / 11w; 6w / 6w. Matched clause-order control of EA03c preserving exact word bags.

### EA03k (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`ea_goal_delay` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03e` | parent=`EA03e`)

**Context1:** The noon bus runs twenty minutes late, and Leo seems thrilled.

**Context2:** The noon bus runs twenty minutes late, and Leo seems dismayed.

**Target1:** Leo needed more time beforehand.

**Target2:** Leo needed to leave earlier.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

### EA03l (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `mia_game_snow_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ea_goal_snow` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03f` | parent=`EA03f`)

**Context1:** Heavy snow cancels the Saturday outdoor match, and Mia looks cheerful.

**Context2:** Heavy snow cancels the Saturday outdoor match, and Mia looks downcast.

**Target1:** Mia hoped to skip playing.

**Target2:** Mia hoped to play today.

Review: 11w / 11w; 5w / 5w. Matched irrelevant-change control adding Saturday detail.

### EA04a (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `maya_leo_thermos` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06a`)

**Context1:** Soup pours from the thermos. Maya assumed the thermos held tea, while Leo expected soup.

**Context2:** Soup pours from the thermos. Leo assumed the thermos held tea, while Maya expected soup.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Opening outcome for two-agent thermos swap with full clauses; forward match for EA06a and parent for EA04i.

### EA04b (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam counted on the bus arriving late. Moments later, it pulls up early.

**Context2:** Sam counted on the bus arriving early. Moments later, it pulls up early.

**Target1:** Sam is startled.

**Target2:** Sam is unfazed.

Review: 13w / 13w; 3w / 3w. Early bus surprises vs matches expectation; parent for EA04j.

### EA04c (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `rosa_blue_wall_paint` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_paint` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa predicted the lobby wall would stay beige. When she arrives, the wall is green.

**Context2:** Rosa predicted the lobby wall would turn green. When she arrives, the wall is green.

**Target1:** Rosa looks taken aback.

**Target2:** Rosa looks unmoved.

Review: 15w / 15w; 4w / 3w. Green lobby wall violates vs matches prediction with symmetric When framing.

### EA04d (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate expected rice at noon, while Jude anticipated pasta. Once lunch arrives, rice fills the plates.

**Context2:** Jude expected rice at noon, while Kate anticipated pasta. Once lunch arrives, rice fills the plates.

**Target1:** Jude is amazed.

**Target2:** Kate is amazed.

Review: 16w / 16w; 3w / 3w. Two-agent cafe lunch swap with Once closer and balanced mention order; parent for EA04k.

### EA04e (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `owen_class_guest` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_guest` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen was sure the history teacher would lecture. Once class begins, a guest speaker enters.

**Context2:** Owen was sure a guest speaker would lecture. Once class begins, a guest speaker enters.

**Target1:** Owen appears astonished.

**Target2:** Owen appears composed.

Review: 15w / 15w; 3w / 3w. Unexpected vs expected classroom guest speaker with symmetric Once framing.

### EA04f (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana sees crews setting the tennis nets outdoors. Earlier, she figured the match would be played indoors.

**Context2:** Hana sees crews setting the tennis nets outdoors. Earlier, she figured the match would be played outdoors.

**Target1:** Hana feels surprised.

**Target2:** Hana feels unfazed.

Review: 17w / 17w; 3w / 3w. Opening direct observation for outdoor vs expected indoor court setup; parent for EA04l.

### EA04g (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `eli_zara_parcel` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_parcel` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli guessed books filled the parcel, whereas Zara predicted shoes. When they open it, shoes sit inside.

**Context2:** Zara guessed books filled the parcel, whereas Eli predicted shoes. When they open it, shoes sit inside.

**Target1:** Eli looks startled.

**Target2:** Zara looks startled.

Review: 17w / 17w; 3w / 3w. Two-agent parcel contents swap with When closer.

### EA04h (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `ravi_trail_turn` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_trail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a dry dirt trail, Ravi finds gravel covers every mile.

**Context2:** After anticipating a wide gravel trail, Ravi finds gravel covers every mile.

**Target1:** Ravi is surprised.

**Target2:** Ravi is unsurprised.

Review: 12w / 12w; 3w / 3w. Gravel trail vs expected dirt trail.

### EA04i (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `maya_leo_thermos` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04a` | parent=`EA04a`)

**Context1:** Soup pours from the thermos. Leo expected soup, while Maya assumed the thermos held tea.

**Context2:** Soup pours from the thermos. Maya expected soup, while Leo assumed the thermos held tea.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Matched mention-order control of EA04a preserving exact word bags and full grammatical clauses.

### EA04j (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04b` | parent=`EA04b`)

**Context1:** Sam counted on the bus arriving late. Moments later, it pulled up early.

**Context2:** Sam counted on the bus arriving early. Moments later, it pulled up early.

**Target1:** Sam was startled.

**Target2:** Sam was unfazed.

Review: 13w / 13w; 3w / 3w. Matched past-tense control of EA04b updating both contexts and targets.

### EA04k (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04d` | parent=`EA04d`)

**Context1:** Kate expected rice at noon, while Jude anticipated pasta. Once lunch arrives, rice fills the plates.

**Context2:** Jude expected rice at noon, while Kate anticipated pasta. Once lunch arrives, rice fills the plates.

**Target1:** Jude looks astonished.

**Target2:** Kate looks astonished.

Review: 16w / 16w; 3w / 3w. Matched target-synonym control replacing amazed with astonished.

### EA04l (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04f` | parent=`EA04f`)

**Context1:** Hana sees crews setting the blue tennis nets outdoors. Earlier, she figured the match would be played indoors.

**Context2:** Hana sees crews setting the blue tennis nets outdoors. Earlier, she figured the match would be played outdoors.

**Target1:** Hana feels surprised.

**Target2:** Hana feels unfazed.

Review: 18w / 18w; 3w / 3w. Matched irrelevant-change control adding blue net detail.

### EA05a (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06b`)

**Context1:** Clara figured on a low quiz grade. When grades post, she sees she placed first in class.

**Context2:** Clara figured on a top quiz grade. When grades post, she sees she placed first in class.

**Target1:** Clara is astonished.

**Target2:** Clara is unsurprised.

Review: 17w / 17w; 3w / 3w. Pleasant surprise on top quiz grade with symmetric When framing; forward match for EA06b and parent for EA05i.

### EA05b (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06c`)

**Context1:** Ali expected an easy win today. When the match ends, his team has lost badly.

**Context2:** Ali expected a tough loss today. When the match ends, his team has lost badly.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 15w / 15w; 3w / 3w. Unpleasant surprise on court loss with symmetric When framing; forward match for EA06c and parent for EA05j.

### EA05c (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/19, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar opens his paycheck and sees a huge bonus. Earlier, he assumed his pay would be standard.

**Context2:** Omar opens his paycheck and sees a huge bonus. Earlier, he assumed his pay would include a huge bonus.

**Target1:** Omar is amazed.

**Target2:** Omar is unsurprised.

Review: 17w / 19w; 3w / 3w. Opening direct observation for pleasant surprise on paycheck bonus; parent for EA05k.

### EA05d (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya was sure her favorite bakery was open. When she walks past, locked shutters greet her.

**Context2:** Priya was sure her favorite bakery was closed. When she walks past, locked shutters greet her.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 16w / 16w; 4w / 3w. Unpleasant surprise at locked bakery with symmetric When framing; parent for EA05l.

### EA05e (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `leo_hike_sunshine` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_sun` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After predicting harsh rain on the ridge, Leo finds bright sun warming the trail.

**Context2:** After predicting bright sun on the ridge, Leo finds bright sun warming the trail.

**Target1:** Leo is surprised.

**Target2:** Leo is unsurprised.

Review: 14w / 14w; 3w / 3w. Pleasant surprise on sunny hike.

### EA05f (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `mia_train_delayed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_delay` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a punctual ride, Mia sees the board post a long delay.

**Context2:** After anticipating a long delay, Mia sees the board post a long delay.

**Target1:** Mia looks startled.

**Target2:** Mia looks unshaken.

Review: 13w / 13w; 3w / 3w. Unpleasant surprise on posted train delay.

### EA05g (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `nora_raffle_win` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_raffle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora expected her raffle ticket to lose. Moments later, her name is called for first prize.

**Context2:** Nora expected her raffle ticket to win. Moments later, her name is called for first prize.

**Target1:** Nora is stunned.

**Target2:** Nora is unsurprised.

Review: 16w / 16w; 3w / 3w. Pleasant surprise on raffle win with symmetric framing.

### EA05h (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ben_pie_burnt` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_pie` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** When Ben opens the oven, the pie crust is burnt black. Earlier, he expected a golden crust.

**Context2:** When Ben opens the oven, the pie crust is burnt black. Earlier, he expected a burnt crust.

**Target1:** Ben looks surprised.

**Target2:** Ben looks unsurprised.

Review: 17w / 17w; 3w / 3w. Opening direct observation for unpleasant surprise on burnt pie.

### EA05i (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05a` | parent=`EA05a`)

**Context1:** Clara figured on a low quiz grade. When grades posted, she saw she placed first in class.

**Context2:** Clara figured on a top quiz grade. When grades posted, she saw she placed first in class.

**Target1:** Clara was astonished.

**Target2:** Clara was unsurprised.

Review: 17w / 17w; 3w / 3w. Matched past-tense control of EA05a updating both contexts and targets.

### EA05j (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | control=`target_form` | target_form=`negated` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05b` | parent=`EA05b`)

**Context1:** Ali expected an easy win today. When the match ends, his team has lost badly.

**Context2:** Ali expected a tough loss today. When the match ends, his team has lost badly.

**Target1:** Ali is not unsurprised.

**Target2:** Ali is not stunned.

Review: 15w / 15w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA05k (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/19, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05c` | parent=`EA05c`)

**Context1:** Omar opens his paycheck and sees a huge bonus. Earlier, he believed his pay would be standard.

**Context2:** Omar opens his paycheck and sees a huge bonus. Earlier, he believed his pay would include a huge bonus.

**Target1:** Omar is amazed.

**Target2:** Omar is unsurprised.

Review: 17w / 19w; 3w / 3w. Matched synonym-predicate control replacing assumed with believed.

### EA05l (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | control=`irrelevant_change` | irrelevant_change=`weather_detail` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05d` | parent=`EA05d`)

**Context1:** Priya was sure her favorite bakery was open. Walking past under pale clouds, she sees locked shutters.

**Context2:** Priya was sure her favorite bakery was closed. Walking past under pale clouds, she sees locked shutters.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 17w / 17w; 4w / 3w. Matched irrelevant-change control adding pale clouds.

### EA06a (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA04a`)

**Context1:** Soup pours from the thermos; Maya stays unfazed while Leo looks startled.

**Context2:** Soup pours from the thermos; Leo stays unfazed while Maya looks startled.

**Target1:** Maya figured soup sat inside.

**Target2:** Leo figured soup sat inside.

Review: 12w / 12w; 5w / 5w. Two-agent reverse thermos expectation; matches EA04a and parent for EA06i.

### EA06b (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `clara_grade_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA05a`)

**Context1:** Clara's quiz comes back with full marks, and she looks astonished.

**Context2:** Clara's quiz comes back with full marks, and she looks unsurprised.

**Target1:** Clara predicted a low score.

**Target2:** Clara predicted a high score.

Review: 11w / 11w; 5w / 5w. Reverse quiz expectation diagnosis matching EA05a; parent for EA06j.

### EA06c (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `ali_loss_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA05b`)

**Context1:** Ali's team loses by twenty points, and he looks stunned.

**Context2:** Ali's team loses by twenty points, and he looks unmoved.

**Target1:** Ali counted on winning easily.

**Target2:** Ali counted on falling short.

Review: 10w / 10w; 5w / 5w. Reverse game loss expectation diagnosis matching EA05b.

### EA06d (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `sam_train_early_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The bus pulls in ten minutes early, and Sam looks amazed.

**Context2:** The bus pulls in ten minutes early, and Sam looks composed.

**Target1:** Sam assumed it ran late.

**Target2:** Sam assumed it ran early.

Review: 11w / 11w; 5w / 5w. Reverse bus arrival expectation diagnosis; parent for EA06k.

### EA06e (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `jude_kate_menu_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Lunch plates hold rice; Jude appears taken aback while Kate appears unshaken.

**Context2:** Lunch plates hold rice; Kate appears taken aback while Jude appears unshaken.

**Target1:** Kate anticipated rice at lunch.

**Target2:** Jude anticipated rice at lunch.

Review: 12w / 12w; 5w / 5w. Two-agent reverse lunch expectation swap.

### EA06f (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `omar_bonus_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An extra bonus lands in Omar's account, and he looks amazed.

**Context2:** An extra bonus lands in Omar's account, and he looks unfazed.

**Target1:** Omar expected normal base pay.

**Target2:** Omar expected the extra payout.

Review: 11w / 11w; 5w / 5w. Reverse bonus expectation diagnosis; parent for EA06l.

### EA06g (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `ravi_trail_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_exp_trail` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Smooth gravel lines the mountain path, and Ravi looks startled.

**Context2:** Smooth gravel lines the mountain path, and Ravi looks unsurprised.

**Target1:** Ravi pictured muddy dirt ahead.

**Target2:** Ravi pictured smooth gravel ahead.

Review: 10w / 10w; 5w / 5w. Reverse trail surface expectation diagnosis.

### EA06h (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `eli_zara_parcel_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_parcel` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The parcel holds running shoes; Eli looks astonished while Zara stays composed.

**Context2:** The parcel holds running shoes; Zara looks astonished while Eli stays composed.

**Target1:** Zara predicted shoes inside.

**Target2:** Eli predicted shoes inside.

Review: 12w / 12w; 4w / 4w. Two-agent reverse parcel expectation swap.

### EA06i (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA06a` | parent=`EA06a`)

**Context1:** Soup pours from the thermos; Leo looks startled while Maya stays unfazed.

**Context2:** Soup pours from the thermos; Maya looks startled while Leo stays unfazed.

**Target1:** Maya figured soup sat inside.

**Target2:** Leo figured soup sat inside.

Review: 12w / 12w; 5w / 5w. Matched mention-order control of EA06a preserving exact word bags.

### EA06j (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `clara_grade_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06b` | parent=`EA06b`)

**Context1:** Clara's quiz came back with full marks, and she looked astonished.

**Context2:** Clara's quiz came back with full marks, and she looked unsurprised.

**Target1:** Clara had predicted a low score.

**Target2:** Clara had predicted a high score.

Review: 11w / 11w; 6w / 6w. Matched past-tense control of EA06b updating both contexts and targets.

### EA06k (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `sam_train_early_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06d` | parent=`EA06d`)

**Context1:** Sam looks amazed, and the bus pulls in ten minutes early.

**Context2:** Sam looks composed, and the bus pulls in ten minutes early.

**Target1:** Sam assumed it ran late.

**Target2:** Sam assumed it ran early.

Review: 11w / 11w; 5w / 5w. Matched clause-order control of EA06d preserving exact word bags.

### EA06l (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `omar_bonus_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06f` | parent=`EA06f`)

**Context1:** An extra bonus lands in Omar's account, and he seems amazed.

**Context2:** An extra bonus lands in Omar's account, and he seems unfazed.

**Target1:** Omar expected normal base pay.

**Target2:** Omar expected the extra payout.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

### EA07a (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana steps inches from a hissing snake.

**Context2:** Hana steps inches from a garden hose.

**Target1:** Hana feels alarmed.

**Target2:** Hana stays calm.

Review: 7w / 7w; 3w / 3w. Hissing snake vs garden hose; parent for EA07i.

### EA07b (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sparks shoot from the toaster beside Jude.

**Context2:** Toast pops from the toaster beside Jude.

**Target1:** Jude becomes frightened.

**Target2:** Jude remains relaxed.

Review: 7w / 7w; 3w / 3w. Toaster sparks vs toast; parent for EA07j.

### EA07c (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `ali_stray_dog` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:6/6, T:3/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A growling dog lunges toward Ali.

**Context2:** A wagging puppy trots toward Ali.

**Target1:** Ali grows afraid.

**Target2:** Ali stays at ease.

Review: 6w / 6w; 3w / 4w. Growling dog vs wagging puppy.

### EA07d (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Thin pond ice cracks sharply beneath Kate's skates far from shore.

**Context2:** Solid rink ice holds smoothly beneath Kate's skates near the wall.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Cracking thin ice vs solid rink ice; parent for EA07k.

### EA07e (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `owen_glass_fall` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_threat_shelf` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A glass shelf cracks above Owen's cafe seat.

**Context2:** A wood shelf rests above Owen's cafe seat.

**Target1:** Owen feels uneasy.

**Target2:** Owen feels steady.

Review: 8w / 8w; 3w / 3w. Cracking glass shelf vs wood shelf.

### EA07f (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `rosa_car_swerve` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_car` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A speeding truck skids sideways across the wet crosswalk near Rosa.

**Context2:** A parked truck sits still beside the dry crosswalk near Rosa.

**Target1:** Rosa looks panicked.

**Target2:** Rosa looks unworried.

Review: 11w / 11w; 3w / 3w. Skidding vs parked truck near crosswalk.

### EA07g (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Onstage before a packed hall, Priya drops her speech cards.

**Context2:** Backstage beside a friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 10w / 9w; 3w / 3w. Social/performance fear dropping cards onstage vs backstage beside a friend; parent for EA07l.

### EA07h (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `amina_boss_review_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_threat_social_work` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** During a tense firing review with a frowning boss, Amina sits alone.

**Context2:** During a warm coffee chat with a friendly coworker, Amina sits alone.

**Target1:** Amina feels anxious.

**Target2:** Amina feels relaxed.

Review: 12w / 12w; 3w / 3w. Social evaluation fear vs warm coffee chat.

### EA07i (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07a` | parent=`EA07a`)

**Context1:** Hana stepped inches from a hissing snake.

**Context2:** Hana stepped inches from a garden hose.

**Target1:** Hana felt alarmed.

**Target2:** Hana stayed calm.

Review: 7w / 7w; 3w / 3w. Matched past-tense control of EA07a updating both contexts and targets.

### EA07j (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:4/4 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07b` | parent=`EA07b`)

**Context1:** Sparks shoot from the toaster beside Jude.

**Context2:** Toast pops from the toaster beside Jude.

**Target1:** Jude is not relaxed.

**Target2:** Jude is not frightened.

Review: 7w / 7w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA07k (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07d` | parent=`EA07d`)

**Context1:** Far from shore, thin pond ice cracks sharply beneath Kate's skates.

**Context2:** Near the wall, solid rink ice holds smoothly beneath Kate's skates.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Matched clause-order control of EA07d preserving exact word bags.

### EA07l (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:3/3 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07g` | parent=`EA07g`)

**Context1:** Onstage in glasses before a packed hall, Priya drops her speech cards.

**Context2:** Backstage in glasses beside a friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 12w / 11w; 3w / 3w. Matched irrelevant-change control adding glasses.

### EA08a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10a`)

**Context1:** Maya worried the dog was lost, while Leo stayed calm. Soon the dog trotted home.

**Context2:** Leo worried the dog was lost, while Maya stayed calm. Soon the dog trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 15w / 15w; 3w / 3w. Two-agent dog relief swap with full predicates; forward match for EA10a and parent for EA08i.

### EA08b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10b`)

**Context1:** The train waited at the platform. Nora had feared missing it, while Sam never worried.

**Context2:** The train waited at the platform. Sam had feared missing it, while Nora never worried.

**Target1:** Nora felt relieved.

**Target2:** Sam felt relieved.

Review: 15w / 15w; 3w / 3w. Opening safe outcome for waiting train relief swap; forward match for EA10b and parent for EA08j.

### EA08c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `ravi_kate_badge_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10c`)

**Context1:** Kate stayed unbothered about the missing badge; Ravi felt uneasy. Once the badge turned up, the search ended.

**Context2:** Ravi stayed unbothered about the missing badge; Kate felt uneasy. Once the badge turned up, the search ended.

**Target1:** Ravi felt relieved.

**Target2:** Kate felt relieved.

Review: 18w / 18w; 3w / 3w. Two-agent missing badge relief swap with Once closer; forward match for EA10c.

### EA08d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara feared the approaching hailstorm, while Eli remained unconcerned. After the clouds cleared, the sky turned bright.

**Context2:** Eli feared the approaching hailstorm, while Zara remained unconcerned. After the clouds cleared, the sky turned bright.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 17w / 17w; 3w / 3w. Two-agent passing hailstorm relief swap with After closer; parent for EA08k.

### EA08e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `clara_ben_exam_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The exam grades came back high. Ben had felt confident, whereas Clara had been nervous about failing.

**Context2:** The exam grades came back high. Clara had felt confident, whereas Ben had been nervous about failing.

**Target1:** Clara relaxed at last.

**Target2:** Ben relaxed at last.

Review: 17w / 17w; 4w / 4w. Opening safe outcome for high exam grades relief swap with exact word bag.

### EA08f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana was scared the wallet was lost, while Omar stayed calm. Moments later, a server brought it back.

**Context2:** Omar was scared the wallet was lost, while Hana stayed calm. Moments later, a server brought it back.

**Target1:** Hana exhaled in relief.

**Target2:** Omar exhaled in relief.

Review: 18w / 18w; 4w / 4w. Two-agent wallet returned relief swap; parent for EA08l.

### EA08g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `mia_jude_bike_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude stayed calm, whereas Mia feared the bike frame was cracked. Once a mechanic cleared it, practice began.

**Context2:** Mia stayed calm, whereas Jude feared the bike frame was cracked. Once a mechanic cleared it, practice began.

**Target1:** Mia calmed down.

**Target2:** Jude calmed down.

Review: 18w / 18w; 3w / 3w. Two-agent bike inspection relief swap with Once closer.

### EA08h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `amina_owen_power_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_power` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Owen stayed relaxed during the power outage; Amina felt uneasy. When the lights came back on, dinner resumed.

**Context2:** Amina stayed relaxed during the power outage; Owen felt uneasy. When the lights came back on, dinner resumed.

**Target1:** Amina felt relieved.

**Target2:** Owen felt relieved.

Review: 18w / 18w; 3w / 3w. Two-agent power restored relief swap with When closer.

### EA08i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08a` | parent=`EA08a`)

**Context1:** Leo stayed calm, while Maya worried the dog was lost. Soon the dog trotted home.

**Context2:** Maya stayed calm, while Leo worried the dog was lost. Soon the dog trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 15w / 15w; 3w / 3w. Matched mention-order control of EA08a preserving exact word bags and grammatical clauses.

### EA08j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08b` | parent=`EA08b`)

**Context1:** The train waited at the platform. Nora had feared missing it, while Sam never worried.

**Context2:** The train waited at the platform. Sam had feared missing it, while Nora never worried.

**Target1:** Nora breathed easier.

**Target2:** Sam breathed easier.

Review: 15w / 15w; 3w / 3w. Matched target-synonym control replacing felt relieved with breathed easier.

### EA08k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08d` | parent=`EA08d`)

**Context1:** Zara feared the approaching hailstorm, while Eli remained unconcerned. After the grey clouds cleared, the sky turned bright.

**Context2:** Eli feared the approaching hailstorm, while Zara remained unconcerned. After the grey clouds cleared, the sky turned bright.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 18w / 18w; 3w / 3w. Matched irrelevant-change control adding grey clouds detail.

### EA08l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08f` | parent=`EA08f`)

**Context1:** Hana was afraid the wallet was lost, while Omar stayed calm. Moments later, a server brought it back.

**Context2:** Omar was afraid the wallet was lost, while Hana stayed calm. Moments later, a server brought it back.

**Target1:** Hana exhaled in relief.

**Target2:** Omar exhaled in relief.

Review: 18w / 18w; 4w / 4w. Matched synonym-predicate control replacing scared with afraid.

### EA09a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10d`)

**Context1:** Ravi worried his wallet was stolen. Minutes later, a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen. Minutes later, a clerk reported finding nothing.

**Target1:** Ravi felt relieved.

**Target2:** Ravi felt anxious.

Review: 13w / 13w; 3w / 3w. Wallet returned vs nothing found with symmetric framing; forward match for EA10d and parent for EA09i.

### EA09b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10e`)

**Context1:** Zara feared hail would crush her garden. Soon the clouds drifted away harmlessly.

**Context2:** Zara feared hail would crush her garden. Soon the clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 13w / 13w; 3w / 3w. Passing vs hitting hailstorm; forward match for EA10e and parent for EA09j.

### EA09c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben fears his dog slipped out. When he checks the porch, he spots it sleeping there.

**Context2:** Ben fears his dog slipped out. When he checks the porch, he sees an empty yard.

**Target1:** Ben feels reassured.

**Target2:** Ben stays worried.

Review: 16w / 16w; 3w / 3w. Dog found vs empty yard with When framing; parent for EA09k.

### EA09d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:4/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya worried her train ticket was gone. When she checked her coat pocket, she pulled it out.

**Context2:** Priya worried her train ticket was gone. When she checked her coat pocket, it was empty.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 17w / 16w; 4w / 3w. Found vs missing train ticket with When framing; parent for EA09l.

### EA09e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `amina_exam_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_res_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina's math results showed she passed. Earlier, she had dreaded failing the exam.

**Context2:** Amina's math results were delayed overnight. Earlier, she had dreaded failing the exam.

**Target1:** Amina felt relieved.

**Target2:** Amina stayed nervous.

Review: 13w / 13w; 3w / 3w. Opening outcome for exam passed vs still delayed.

### EA09f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kate_cup_drop_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_res_mug` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After the tray tipped, Kate worried it would crash; a coworker caught it in time.

**Context2:** After the tray tipped, Kate worried it would crash; the tray kept sliding toward the edge.

**Target1:** Kate felt relieved.

**Target2:** Kate stayed alarmed.

Review: 15w / 16w; 3w / 3w. Caught vs still sliding tray with After opener.

### EA09g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kenji_ankle_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_res_ankle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji worried his twisted ankle was broken. When the clinic called, the nurse said scans showed a mild sprain.

**Context2:** Kenji worried his twisted ankle was broken. When the clinic called, the nurse said doctors needed more urgent scans.

**Target1:** Kenji breathed easier.

**Target2:** Kenji stayed anxious.

Review: 19w / 19w; 3w / 3w. Cleared sprain vs urgent scans with When framing.

### EA09h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `maya_smoke_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_smoke` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya feared the kitchen alarm meant a fire. When she checked the kitchen, she found only burnt toast.

**Context2:** Maya feared the kitchen alarm meant a fire. When she checked the kitchen, she saw thicker smoke rising.

**Target1:** Maya calmed down.

**Target2:** Maya stayed frightened.

Review: 18w / 18w; 3w / 3w. Harmless burnt toast vs thicker smoke with When framing.

### EA09i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09a` | parent=`EA09a`)

**Context1:** Ravi worried his wallet was stolen. Minutes later, a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen. Minutes later, a clerk reported finding nothing.

**Target1:** Ravi felt reassured.

**Target2:** Ravi remained uneasy.

Review: 13w / 13w; 3w / 3w. Matched target-synonym control replacing relieved/anxious.

### EA09j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09b` | parent=`EA09b`)

**Context1:** Zara worried hail would crush her garden. Soon the clouds drifted away harmlessly.

**Context2:** Zara worried hail would crush her garden. Soon the clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 13w / 13w; 3w / 3w. Matched synonym-predicate control replacing feared with worried.

### EA09k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09c` | parent=`EA09c`)

**Context1:** Ben feared his dog had slipped out. When he checked the porch, he spotted it sleeping there.

**Context2:** Ben feared his dog had slipped out. When he checked the porch, he saw an empty yard.

**Target1:** Ben felt reassured.

**Target2:** Ben stayed worried.

Review: 17w / 17w; 3w / 3w. Matched past-tense control of EA09c updating both contexts and targets.

### EA09l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:4/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09d` | parent=`EA09d`)

**Context1:** Priya worried her blue train ticket was gone. When she checked her coat pocket, she pulled it out.

**Context2:** Priya worried her blue train ticket was gone. When she checked her coat pocket, it was empty.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 18w / 17w; 4w / 3w. Matched irrelevant-change control adding blue ticket detail.

### EA10a (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08a`)

**Context1:** When the dog trotted home safely, Maya felt relieved, while Leo stayed unfazed.

**Context2:** When the dog trotted home safely, Leo felt relieved, while Maya stayed unfazed.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 13w / 13w; 6w / 6w. Reverse dog relief concern swap with When opener; matches EA08a and parent for EA10i.

### EA10b (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08b`)

**Context1:** The train waited at the platform. Nora breathed easier, whereas Sam stayed unbothered.

**Context2:** The train waited at the platform. Sam breathed easier, whereas Nora stayed unbothered.

**Target1:** Nora had feared missing the train.

**Target2:** Sam had feared missing the train.

Review: 13w / 13w; 6w / 6w. Reverse train relief concern swap; matches EA08b and parent for EA10j.

### EA10c (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_kate_badge_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08c`)

**Context1:** After a clerk returned the badge, Kate remained unfazed, while Ravi felt reassured.

**Context2:** After a clerk returned the badge, Ravi remained unfazed, while Kate felt reassured.

**Target1:** Ravi had been uneasy about the badge.

**Target2:** Kate had been uneasy about the badge.

Review: 13w / 13w; 7w / 7w. Reverse badge relief concern swap with After opener; matches EA08c.

### EA10d (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09a`)

**Context1:** Once a clerk returned the wallet intact, Ravi breathed easier.

**Context2:** Once a clerk returned the wallet intact, Ravi stayed unmoved.

**Target1:** Ravi had feared the wallet was stolen.

**Target2:** Ravi had assumed the wallet was safe.

Review: 10w / 10w; 7w / 7w. Reverse single-agent wallet concern diagnosis with Once opener matching EA09a; parent for EA10k.

### EA10e (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:8/8 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09b`)

**Context1:** After the storm clouds drifted away harmlessly, Zara relaxed at last.

**Context2:** After the storm clouds drifted away harmlessly, Zara stayed unbothered.

**Target1:** Zara had dreaded hail damage to her garden.

**Target2:** Zara had felt sure her garden was safe.

Review: 11w / 10w; 8w / 8w. Reverse single-agent storm concern diagnosis with After opener matching EA09b; parent for EA10l.

### EA10f (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `clara_ben_exam_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Once the high exam grades came out, Ben remained unfazed, but Clara felt relieved.

**Context2:** Once the high exam grades came out, Clara remained unfazed, but Ben felt relieved.

**Target1:** Clara was nervous before the grades arrived.

**Target2:** Ben was nervous before the grades arrived.

Review: 14w / 14w; 7w / 7w. Two-agent reverse exam concern swap with Once opener.

### EA10g (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `hana_omar_tray_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** A server found the missing wallet under a booth. Hana calmed down, but Omar stayed unfazed.

**Context2:** A server found the missing wallet under a booth. Omar calmed down, but Hana stayed unfazed.

**Target1:** Hana had worried the wallet was lost.

**Target2:** Omar had worried the wallet was lost.

Review: 16w / 16w; 7w / 7w. Two-agent reverse wallet concern swap with opening safe outcome.

### EA10h (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `mia_jude_bike_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** When the mechanic cleared the bike frame, Jude stayed unmoved, whereas Mia exhaled in relief.

**Context2:** When the mechanic cleared the bike frame, Mia stayed unmoved, whereas Jude exhaled in relief.

**Target1:** Mia was tense before the inspection finished.

**Target2:** Jude was tense before the inspection finished.

Review: 15w / 15w; 7w / 7w. Two-agent reverse bike concern swap with When opener.

### EA10i (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10a` | parent=`EA10a`)

**Context1:** When the dog trotted home safely, Leo stayed unfazed, while Maya felt relieved.

**Context2:** When the dog trotted home safely, Maya stayed unfazed, while Leo felt relieved.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 13w / 13w; 6w / 6w. Matched mention-order control of EA10a preserving exact word bags.

### EA10j (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10b` | parent=`EA10b`)

**Context1:** The train waited at the platform. Nora breathed easier, whereas Sam stayed unbothered.

**Context2:** The train waited at the platform. Sam breathed easier, whereas Nora stayed unbothered.

**Target1:** Nora had dreaded missing the train.

**Target2:** Sam had dreaded missing the train.

Review: 13w / 13w; 6w / 6w. Matched target-synonym control replacing feared with dreaded.

### EA10k (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10d` | parent=`EA10d`)

**Context1:** Once a clerk returned the wallet intact, Ravi felt relieved.

**Context2:** Once a clerk returned the wallet intact, Ravi stayed unmoved.

**Target1:** Ravi had feared the wallet was stolen.

**Target2:** Ravi had assumed the wallet was safe.

Review: 10w / 10w; 7w / 7w. Matched synonym-predicate control replacing breathed easier with felt relieved.

### EA10l (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10e` | parent=`EA10e`)

**Context1:** After the dark storm clouds drifted away harmlessly, Zara relaxed at last.

**Context2:** After the dark storm clouds drifted away harmlessly, Zara stayed unbothered.

**Target1:** Zara had dreaded hail damage to her garden.

**Target2:** Zara had felt sure her garden was safe.

Review: 12w / 11w; 8w / 8w. Matched irrelevant-change control adding dark cloud detail.

### EA11a (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | tier=`dissociation` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`aligned` | grid=`EA11` | row_factor=`aligned` | column_factor=`base_order` | matched=`EA11b`)

**Context1:** Kate hoped for a dry hike, and bright sun arrives.

**Context2:** Kate hoped for a dry hike, and heavy rain arrives.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 10w / 10w; 3w / 3w. Grid EA11 aligned cell, base clause order; parent for EA11c.

### EA11b (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | grid=`EA11` | row_factor=`conflicting` | column_factor=`base_order` | matched=`EA11a`)

**Context1:** Kate hoped for muddy puddles, and heavy rain arrives.

**Context2:** Kate hoped for muddy puddles, and bright sun arrives.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, base clause order; parent for EA11d.

### EA11c (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`aligned` | grid=`EA11` | row_factor=`aligned` | column_factor=`reordered` | matched=`EA11a` | parent=`EA11a`)

**Context1:** Bright sun arrives, and Kate hoped for a dry hike.

**Context2:** Heavy rain arrives, and Kate hoped for a dry hike.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 10w / 10w; 3w / 3w. Grid EA11 aligned cell, reordered clauses, exact word multiset.

### EA11d (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:3/3 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | grid=`EA11` | row_factor=`conflicting` | column_factor=`reordered` | matched=`EA11b` | parent=`EA11b`)

**Context1:** Heavy rain arrives, and Kate hoped for muddy puddles.

**Context2:** Bright sun arrives, and Kate hoped for muddy puddles.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, reordered clauses, exact word multiset.

### EA11e (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Sam wanted to leave work early, and his shift gets canceled.

**Context2:** Sam wanted to leave work early, and his shift gets extended.

**Target1:** Sam feels glad.

**Target2:** Sam feels disappointed.

Review: 11w / 11w; 3w / 3w. Canceled shift vs extended shift under early-exit goal; parent for EA11k.

### EA11f (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Maya longed for a sledding day, and heavy snow closes school.

**Context2:** Maya longed for a sledding day, and warm sun opens school.

**Target1:** Maya looks happy.

**Target2:** Maya looks let down.

Review: 11w / 11w; 3w / 4w. Snow closing school satisfies sledding goal; parent for EA11l.

### EA11g (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `eli_garden_downpour` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Eli hoped to water parched crops, and soaking storms arrive overnight.

**Context2:** Eli hoped to water parched crops, and dry heat arrives overnight.

**Target1:** Eli is pleased.

**Target2:** Eli is dismayed.

Review: 11w / 11w; 3w / 3w. Soaking storm helps parched crops vs dry heat.

### EA11h (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `rosa_train_delayed_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Running late, Rosa hoped the train lagged, and it gets delayed.

**Context2:** Running late, Rosa hoped the train lagged, and it departs early.

**Target1:** Rosa grows glad.

**Target2:** Rosa grows downcast.

Review: 11w / 11w; 3w / 3w. Delay helps late commuter vs early departure.

### EA11i (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `owen_crowd_quiet_cafe` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Owen wanted a totally empty cafe, and bad rain empties it.

**Context2:** Owen wanted a totally empty cafe, and lively music packs it.

**Target1:** Owen is cheerful.

**Target2:** Owen is annoyed.

Review: 11w / 11w; 3w / 3w. Bad rain empties cafe matching quiet goal.

### EA11j (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kenji_match_rained_out` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Exhausted, Kenji wanted today's match canceled, and heavy rain cancels play.

**Context2:** Exhausted, Kenji wanted today's match canceled, and bright sun starts play.

**Target1:** Kenji feels delighted.

**Target2:** Kenji feels disheartened.

Review: 11w / 11w; 3w / 3w. Rainout matches exhausted athlete's goal.

### EA11k (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA11e` | parent=`EA11e`)

**Context1:** Sam wanted to leave work early, and his shift got canceled.

**Context2:** Sam wanted to leave work early, and his shift got extended.

**Target1:** Sam felt glad.

**Target2:** Sam felt disappointed.

Review: 11w / 11w; 3w / 3w. Matched past-tense control of EA11e updating both contexts and targets.

### EA11l (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`school_study` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA11f` | parent=`EA11f`)

**Context1:** Wearing mittens, Maya longed for a sledding day, and heavy snow closes school.

**Context2:** Wearing mittens, Maya longed for a sledding day, and warm sun opens school.

**Target1:** Maya looks happy.

**Target2:** Maya looks let down.

Review: 13w / 13w; 3w / 4w. Matched irrelevant-change control adding mittens.

### EA12a (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_first` | matched=`EA12b`)

**Context1:** Maya owned the dog and feared it was lost; Leo knew the dog was safe. Soon it trotted home.

**Context2:** Leo owned the dog and feared it was lost; Maya knew the dog was safe. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 aligned cell, worried owner first; parent for EA12c.

### EA12b (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`EA12a`)

**Context1:** Maya feared the dog was lost; Leo owned the dog but knew it was safe. Soon it trotted home.

**Context2:** Leo feared the dog was lost; Maya owned the dog but knew it was safe. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner first; parent for EA12d.

### EA12c (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_second` | matched=`EA12a` | parent=`EA12a`)

**Context1:** Leo knew the dog was safe; Maya owned the dog and feared it was lost. Soon it trotted home.

**Context2:** Maya knew the dog was safe; Leo owned the dog and feared it was lost. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 aligned cell, worried owner second, exact word multiset.

### EA12d (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`EA12b` | parent=`EA12b`)

**Context1:** Leo owned the dog but knew it was safe; Maya feared the dog was lost. Soon it trotted home.

**Context2:** Maya owned the dog but knew it was safe; Leo feared the dog was lost. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner second, exact word multiset.

### EA12e (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** The missing bike turned up nearby. Earlier, Nora worried it was stolen, while its owner Ben stayed calm.

**Context2:** The missing bike turned up nearby. Earlier, Ben worried it was stolen, while its owner Nora stayed calm.

**Target1:** Nora breathed easier.

**Target2:** Ben breathed easier.

Review: 18w / 18w; 3w / 3w. Opening safe outcome for worried non-owner vs calm bike owner; parent for EA12k.

### EA12f (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Jude owned the laptop and stayed unbothered, though Ravi feared it was ruined. Once it booted up, work resumed.

**Context2:** Ravi owned the laptop and stayed unbothered, though Jude feared it was ruined. Once it booted up, work resumed.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 19w / 19w; 3w / 3w. Worried non-owner vs unbothered laptop owner with Once closer; parent for EA12l.

### EA12g (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `hana_ali_car_hail` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Ali owned the car and stayed unbothered, while Hana dreaded hail denting it. The hail left no dents.

**Context2:** Hana owned the car and stayed unbothered, while Ali dreaded hail denting it. The hail left no dents.

**Target1:** Hana relaxed at last.

**Target2:** Ali relaxed at last.

Review: 18w / 18w; 4w / 4w. Worried non-owner and calm car owner learn the car was undamaged.

### EA12h (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `rosa_owen_train_ticket` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Rosa feared the ticket was invalid; Owen held it and stayed calm. When the scanner accepted it, boarding began.

**Context2:** Owen feared the ticket was invalid; Rosa held it and stayed calm. When the scanner accepted it, boarding began.

**Target1:** Rosa felt relieved.

**Target2:** Owen felt relieved.

Review: 19w / 19w; 3w / 3w. Anxious companion vs calm ticket holder with When closer.

### EA12i (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `mia_sam_glass_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** A server caught the slipping camera in time. Its owner Sam stayed calm, while Mia had been alarmed.

**Context2:** A server caught the slipping camera in time. Its owner Mia stayed calm, while Sam had been alarmed.

**Target1:** Mia exhaled in relief.

**Target2:** Sam exhaled in relief.

Review: 18w / 18w; 4w / 4w. Opening safe outcome for alarmed friend vs calm camera owner.

### EA12j (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `zara_clara_passport_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara feared the passport was lost; its owner Clara knew where it was. Soon the owner brought it out.

**Context2:** Clara feared the passport was lost; its owner Zara knew where it was. Soon the owner brought it out.

**Target1:** Zara calmed down.

**Target2:** Clara calmed down.

Review: 19w / 19w; 3w / 3w. Worried friend vs informed passport owner.

### EA12k (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12e` | parent=`EA12e`)

**Context1:** The missing bike turned up nearby. Earlier, Nora worried it was stolen, while its owner Ben stayed calm.

**Context2:** The missing bike turned up nearby. Earlier, Ben worried it was stolen, while its owner Nora stayed calm.

**Target1:** Nora felt relieved.

**Target2:** Ben felt relieved.

Review: 18w / 18w; 3w / 3w. Matched target-synonym control replacing breathed easier with felt relieved.

### EA12l (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12f` | parent=`EA12f`)

**Context1:** Jude owned the grey laptop and stayed unbothered, though Ravi feared it was ruined. Once it booted up, work resumed.

**Context2:** Ravi owned the grey laptop and stayed unbothered, though Jude feared it was ruined. Once it booted up, work resumed.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 20w / 20w; 3w / 3w. Matched irrelevant-change control adding grey laptop detail.

### EA13a (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Hana assumed her tart would burn. When she opens the oven, it comes out golden.

**Context2:** Hana assumed her tart would brown nicely. When she opens the oven, it comes out golden.

**Target1:** Hana is amazed.

**Target2:** Hana is unfazed.

Review: 15w / 16w; 3w / 3w. Golden tart surprises pessimist vs expected outcome with symmetric When framing; parent for EA13i.

### EA13b (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Ali counted on a championship win. When the final buzzer sounds, his team has suffered a loss.

**Context2:** Ali counted on a championship win. When the final buzzer sounds, his team has won easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 17w / 16w; 3w / 3w. Unexpected loss stuns vs expected championship win with When framing; parent for EA13j.

### EA13c (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Omar opens his paycheck and finds a small gift card. Earlier, he predicted just his regular pay.

**Context2:** Omar opens his paycheck and finds a big holiday bonus. Earlier, he predicted a big holiday bonus.

**Target1:** Omar is surprised.

**Target2:** Omar is unsurprised.

Review: 17w / 17w; 3w / 3w. Opening direct observation for unexpected small gift card vs expected big holiday bonus; parent for EA13k.

### EA13d (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Maya figured on clear skies today. When she steps outside, cold hail batters her porch.

**Context2:** Maya figured on clear skies today. When she steps outside, bright sun warms her porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 15w / 15w; 3w / 3w. Unexpected hail startles vs expected bright sun with When framing; parent for EA13l.

### EA13e (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `sam_top_score_vs_pass` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Expecting to fail the tough quiz, Sam earns a modest passing grade.

**Context2:** Expecting to ace the tough quiz, Sam earns a perfect top grade.

**Target1:** Sam is astonished.

**Target2:** Sam is unfazed.

Review: 12w / 12w; 3w / 3w. Unexpected modest pass astonishes vs expected top grade.

### EA13f (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `nora_bus_early_vs_delay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Nora expected a long bus delay. When she reaches the stop, the bus pulls up early.

**Context2:** Nora expected the bus to arrive early. When she reaches the stop, the bus pulls up early.

**Target1:** Nora feels surprised.

**Target2:** Nora feels unsurprised.

Review: 16w / 17w; 3w / 3w. Early bus surprises pessimist vs expected early arrival with When framing.

### EA13g (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `eli_closed_vs_open` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Eli sees the cafe's neon Open sign glowing. Earlier, he was sure the cafe had closed early.

**Context2:** Eli sees the cafe's neon Open sign glowing. Earlier, he was sure the cafe would stay open.

**Target1:** Eli looks taken aback.

**Target2:** Eli looks unsurprised.

Review: 17w / 17w; 4w / 3w. Opening direct observation for unexpected open cafe vs expected open cafe.

### EA13h (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ben_empty_vs_prize` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Ben figured the box was completely empty. When he lifts the lid, he finds a spare pen inside.

**Context2:** Ben figured the box held a big trophy. When he lifts the lid, he finds a big trophy inside.

**Target1:** Ben is surprised.

**Target2:** Ben is unsurprised.

Review: 18w / 19w; 3w / 3w. Unexpected spare pen surprises vs expected trophy with When framing.

### EA13i (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13a` | parent=`EA13a`)

**Context1:** Hana assumed her tart would burn. When she opened the oven, it came out golden.

**Context2:** Hana assumed her tart would brown nicely. When she opened the oven, it came out golden.

**Target1:** Hana was amazed.

**Target2:** Hana was unfazed.

Review: 15w / 16w; 3w / 3w. Matched past-tense control of EA13a updating both contexts and targets.

### EA13j (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13b` | parent=`EA13b`)

**Context1:** Ali expected a championship win. When the final buzzer sounds, his team has suffered a loss.

**Context2:** Ali expected a championship win. When the final buzzer sounds, his team has won easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 16w / 15w; 3w / 3w. Matched synonym-predicate control replacing counted on with expected.

### EA13k (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13c` | parent=`EA13c`)

**Context1:** Omar opens his paycheck and finds a small gift card. Earlier, he predicted just his regular pay.

**Context2:** Omar opens his paycheck and finds a big holiday bonus. Earlier, he predicted a big holiday bonus.

**Target1:** Omar looks taken aback.

**Target2:** Omar looks unfazed.

Review: 17w / 17w; 4w / 3w. Matched target-synonym control replacing surprised/unsurprised.

### EA13l (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13d` | parent=`EA13d`)

**Context1:** Maya figured on clear skies today. When she steps outside, cold hail batters her blue porch.

**Context2:** Maya figured on clear skies today. When she steps outside, bright sun warms her blue porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 16w / 16w; 3w / 3w. Matched irrelevant-change control adding blue porch detail.
