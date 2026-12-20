# Agent properties: perception

Compiled release `agent_properties_v0_1` containing **165 pairs** across **1 family**, **4 skills**, **17 sub-scenarios**, and **107 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `perception` | `visual_access_and_obstruction` | 5 | 30 | 45 (30 + 15) | 25.00% |
| `perception` | `auditory_access_and_distance` | 4 | 24 | 38 (24 + 14) | 25.00% |
| `perception` | `contact_and_chemical_senses` | 4 | 23 | 38 (23 + 15) | 25.00% |
| `perception` | `perception_cue_dissociation` | 4 | 30 | 44 (30 + 14) | 25.00% |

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

### PC01g (skill=`visual_access_and_obstruction` | sub=`opaque_obstruction_and_line_of_sight` | `cabinet_cup_door_open_vs_shut` | design=`barrier_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_los_opaque_barrier` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** In the kitchen, Ben faces a wooden cabinet with the door open to a blue bowl.

**Context2:** In the kitchen, Ben faces a wooden cabinet with the door shut over a blue bowl.

**Target1:** Ben can see the bowl.

**Target2:** Ben cannot see the bowl.

Review: 16w / 16w; 5w / 5w. Solid wooden cabinet door open vs shut over a blue bowl.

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

### PC02f (skill=`visual_access_and_obstruction` | sub=`gaze_orientation_and_facing` | `street_sign_ahead_vs_behind` | design=`orientation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`perc_gaze_orientation` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On a bright street, Kenji walks with a store sign directly ahead of him.

**Context2:** On a bright street, Kenji walks with a store sign directly behind him.

**Target1:** Kenji can see the sign.

**Target2:** Kenji cannot see the sign.

Review: 14w / 13w; 5w / 5w. Walking orientation contrast with a store sign directly ahead vs directly behind.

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

### PC03b (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC05d`)

**Context1:** In a sunny park, Hana faces a bright banner with her eyes uncovered.

**Context2:** In a sunny park, Hana faces a bright banner wearing a thick blindfold.

**Target1:** Hana can see the banner.

**Target2:** Hana cannot see the banner.

Review: 13w / 13w; 5w / 5w. Uncovered eyes vs thick blindfold facing a bright banner; parent for past-tense PC03h and forward match for PC05d.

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

### PC03f (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `court_scoreboard_cap_up_vs_down` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`expected` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing the bright scoreboard, Omar wears a wool cap pushed back on his forehead.

**Context2:** Facing the bright scoreboard, Omar pulls a thick wool hat down over his eyes.

**Target1:** Omar can see the scoreboard.

**Target2:** Omar cannot see the scoreboard.

Review: 14w / 14w; 5w / 5w. Wool hat pushed back on forehead vs pulled completely down over eyes.

### PC03g (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `map_two_agents_open_vs_blindfold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`school_study` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Facing a bright map, Kate has uncovered eyes while Leo wears a thick blindfold.

**Context2:** Facing a bright map, Leo has uncovered eyes while Kate wears a thick blindfold.

**Target1:** Kate can see the map.

**Target2:** Leo can see the map.

Review: 14w / 14w; 5w / 5w. Exact word-bag two-agent binding control swapping uncovered eyes vs thick blindfold; parent for target_polarity PC03i.

### PC03h (skill=`visual_access_and_obstruction` | sub=`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`perc_eyes_open_vs_closed` | queried_property=`visual_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC03b` | parent=`PC03b`)

**Context1:** In a sunny park, Hana faced a bright banner with her eyes uncovered.

**Context2:** In a sunny park, Hana faced a bright banner wearing a thick blindfold.

**Target1:** Hana could see the banner.

**Target2:** Hana could not see the banner.

Review: 13w / 13w; 5w / 6w. Matched past-tense control of PC03b.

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

### PC11a (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13d`)

**Context1:** Nora leans over a jar of fresh ground coffee with the lid open.

**Context2:** Nora leans over a jar of fresh ground coffee with the lid sealed.

**Target1:** Nora can smell the coffee.

**Target2:** Nora cannot smell the coffee.

Review: 13w / 13w; 5w / 5w. Source containment contrast with an open vs sealed jar of ground coffee; parent for past-tense PC11c, target_synonym PC11g, and forward match for PC13d.

### PC11b (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `garlic_breathing_vs_nose_pinched` | design=`organ_state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`PC13f`)

**Context1:** Standing beside chopped garlic, Owen breathes freely through his nose.

**Context2:** Standing beside chopped garlic, Owen pinches his nose tightly shut.

**Target1:** Owen can smell the garlic.

**Target2:** Owen cannot smell the garlic.

Review: 10w / 10w; 5w / 5w. Listener organ blocking contrast breathing freely vs pinching nose tightly shut beside chopped garlic; forward match for PC13f.

### PC11c (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11a` | parent=`PC11a`)

**Context1:** Nora leaned over a jar of fresh ground coffee with the lid open.

**Context2:** Nora leaned over a jar of fresh ground coffee with the lid sealed.

**Target1:** Nora could smell the coffee.

**Target2:** Nora could not smell the coffee.

Review: 13w / 13w; 5w / 6w. Matched past-tense control of PC11a.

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

### PC11g (skill=`contact_and_chemical_senses` | sub=`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`perc_olfactory_access` | queried_property=`olfactory_access` | inference_strength=`entailed` | antecedent_type=`perceptual_access` | agent_count=`1` | valence_alignment=`neutral` | matched=`PC11a` | parent=`PC11a`)

**Context1:** Nora leans over a jar of fresh ground coffee with the lid open.

**Context2:** Nora leans over a jar of fresh ground coffee with the lid sealed.

**Target1:** The coffee aroma reaches Nora.

**Target2:** The coffee aroma is sealed from Nora.

Review: 13w / 13w; 5w / 7w. Matched target-synonym control of PC11a using aroma reaches vs sealed from.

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
