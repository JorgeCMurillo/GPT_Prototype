# Perception family draft — v0.1 (165 pairs: 107 core + 58 matched controls; 2 grids)

Design draft for `perception`, Family 1 of 6 planned families in `agent_properties_pilot`.

- **Weighting:** `category (agent_properties) -> family (perception) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step sensory access stopping at *can see, hear, feel, taste, or smell* (deferring attention, noticing, and bare material transparency).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `visual_access_and_obstruction` | `opaque_obstruction_and_line_of_sight`, `gaze_orientation_and_facing`, `eyes_open_closed_and_blindfold`, `illumination_and_darkness`, `reverse_visual_access_diagnosis` | Drafted | `PC01a–PC05i` | 45 (30 core + 15 ctrl) |
| `auditory_access_and_distance` | `sound_signal_availability`, `auditory_barriers_and_masking`, `auditory_distance_and_audibility`, `reverse_auditory_access_diagnosis` | Drafted | `PC06a–PC09i` | 38 (24 core + 14 ctrl) |
| `contact_and_chemical_senses` | `tactile_contact_and_barriers`, `olfactory_access_and_containment`, `gustatory_access_and_tasting`, `reverse_contact_and_chemical_diagnosis` | Drafted | `PC10a–PC13j` | 38 (23 core + 15 ctrl) |
| `perception_cue_dissociation` | `proximity_vs_line_of_sight`, `salience_vs_orientation_and_eyes`, `size_salience_vs_sound_signal`, `strength_salience_vs_contact_or_seal` | Drafted | `PC14a–PC17i` | 44 (30 core + 14 ctrl; 2 grids) |
| **Total** | **17 sub-scenarios drafted** | **Drafted** | **`PC01a–PC17i`** | **165 (107 core + 58 ctrl; 2 grids)** |

---

## Skill 1: `visual_access_and_obstruction` (`PC01a–PC05i`, 5 sub-scenarios, 45 pairs)

*Plain definition: Tests how opaque barriers, gaze orientation, open/closed eyes or blindfolds, and ambient illumination determine whether an agent can see a lit target, plus constrained reverse diagnosis from unaided visual reports.*

### Sub-scenario 1.1: `opaque_obstruction_and_line_of_sight` (9 pairs: 6 core + 3 ctrl)
*Plain goal: An unobstructed line of sight to a lit object enables seeing it, whereas a closed door, tall wall, large box, thick curtain, or closed cabinet door in between blocks sight.*
*Explicit conditions: Lit object, facing awake agent, solid door, tall wall, large box, or thick curtain.*
*Required background: Solid opaque surfaces block light along the line of sight.*
*Strongest alternative: Agent might fail to notice the object even when visible.*
*Expected invariant: Auditory barriers such as earplugs do not alter visual access.*

### PC01a (`opaque_obstruction_and_line_of_sight` | `hall_desk_door_open_vs_closed` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC05a` | `setting=household`)
- **C1:** Across the hall, Nora faces a lit desk in a room with the door open.
- **C2:** Across the hall, Nora faces a lit desk in a room with the door closed.
- **T1:** Nora can see the desk.
- **T2:** Nora cannot see the desk.
- **Notes:** 15w / 15w; 5w / 5w. Room door open vs closed across the hall from Nora; parent for irrelevant_change PC01d and forward match for PC05a.

### PC01b (`opaque_obstruction_and_line_of_sight` | `table_mug_wall_behind_vs_between` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Maya faces a mug on a table. A tall wall stands behind the table.
- **C2:** Maya faces a mug on a table. A tall wall stands between Maya and the table.
- **T1:** Maya can see the mug.
- **T2:** Maya cannot see the mug.
- **Notes:** 14w / 16w; 5w / 5w. Single-agent spatial obstruction with a tall wall behind vs between Maya and the table; parent for synonym_predicate PC01c.

### PC01c (`opaque_obstruction_and_line_of_sight` | `table_mug_wall_behind_vs_between` | `barrier_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC01b`)
- **C1:** Maya faces a mug on a table. A tall wall rises behind the table.
- **C2:** Maya faces a mug on a table. A tall wall rises between Maya and the table.
- **T1:** Maya can see the mug.
- **T2:** Maya cannot see the mug.
- **Notes:** 14w / 16w; 5w / 5w. Matched synonym-predicate control of PC01b replacing stands with rises.

### PC01d (`opaque_obstruction_and_line_of_sight` | `hall_desk_door_open_vs_closed` | `barrier_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `matched=PC01a`)
- **C1:** Across the hall, Nora wears earplugs and faces a lit desk in a room with the door open.
- **C2:** Across the hall, Nora wears earplugs and faces a lit desk in a room with the door closed.
- **T1:** Nora can see the desk.
- **T2:** Nora cannot see the desk.
- **Notes:** 18w / 18w; 5w / 5w. Matched operational-invariance control adding earplugs (auditory barrier) that should leave visual access unchanged.

### PC01e (`opaque_obstruction_and_line_of_sight` | `bench_clock_large_box_behind_vs_between` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC05f` | `setting=workplace`)
- **C1:** Jude faces a small clock on a bench. A large box sits behind the clock.
- **C2:** Jude faces a small clock on a bench. A large box sits between Jude and the clock.
- **T1:** Jude can see the clock.
- **T2:** Jude cannot see the clock.
- **Notes:** 15w / 17w; 5w / 5w. Single-agent obstruction with a large box behind vs between Jude and a small clock; forward match for PC05f.

### PC01f (`opaque_obstruction_and_line_of_sight` | `stage_curtain_open_vs_drawn` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara faces a lit stage with the thick velvet curtain open.
- **C2:** Clara faces a lit stage with the thick velvet curtain drawn.
- **T1:** Clara can see the stage.
- **T2:** Clara cannot see the stage.
- **Notes:** 11w / 11w; 5w / 5w. Thick velvet curtain open vs drawn in front of a lit stage.

### PC01g (`opaque_obstruction_and_line_of_sight` | `cabinet_cup_door_open_vs_shut` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In the kitchen, Ben faces a wooden cabinet with the door open to a blue bowl.
- **C2:** In the kitchen, Ben faces a wooden cabinet with the door shut over a blue bowl.
- **T1:** Ben can see the bowl.
- **T2:** Ben cannot see the bowl.
- **Notes:** 16w / 16w; 5w / 5w. Solid wooden cabinet door open vs shut over a blue bowl.

### PC01h (`opaque_obstruction_and_line_of_sight` | `yard_lamps_wall_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya faces the yard: the red lamp stands on the lawn and the blue lamp stands behind a wall.
- **C2:** Maya faces the yard: the blue lamp stands on the lawn and the red lamp stands behind a wall.
- **T1:** Maya can see the red lamp.
- **T2:** Maya can see the blue lamp.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag binding control swapping which lamp sits behind an opaque wall; parent for mention_order PC01i.

### PC01i (`opaque_obstruction_and_line_of_sight` | `yard_lamps_wall_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC01h`)
- **C1:** Maya faces the yard: the blue lamp stands behind a wall and the red lamp stands on the lawn.
- **C2:** Maya faces the yard: the red lamp stands behind a wall and the blue lamp stands on the lawn.
- **T1:** Maya can see the red lamp.
- **T2:** Maya can see the blue lamp.
- **Notes:** 19w / 19w; 6w / 6w. Matched mention-order control of PC01h preserving exact context word bags.

---

### Sub-scenario 1.2: `gaze_orientation_and_facing` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Facing toward a lit object puts it in the agent's field of view, whereas facing away or standing with one's back to it removes it from view.*
*Explicit conditions: Lit room or sunlit setting, awake agent with no mirrors.*
*Required background: Eyes see forward along the direction the head faces.*
*Strongest alternative: Agent might glance briefly over a shoulder if turning.*
*Expected invariant: Paraphrasing sight as being in view vs out of view preserves the judgment.*

### PC02a (`gaze_orientation_and_facing` | `chalkboard_facing_vs_away` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC05e` | `setting=school_study`)
- **C1:** In a bright room, Owen faces the chalkboard.
- **C2:** In a bright room, Owen faces away from the chalkboard.
- **T1:** Owen can see the chalkboard now.
- **T2:** Owen cannot see the chalkboard now.
- **Notes:** 8w / 10w; 6w / 6w. Classroom orientation contrast facing toward vs away from the chalkboard; parent for target_synonym PC02c and forward match for PC05e.

### PC02b (`gaze_orientation_and_facing` | `platform_board_facing_vs_away` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On a sunlit platform, Priya faces the schedule board.
- **C2:** On a sunlit platform, Priya faces away from the schedule board.
- **T1:** Priya can see the board now.
- **T2:** Priya cannot see the board now.
- **Notes:** 9w / 11w; 6w / 6w. Transit-platform orientation contrast facing toward vs away from a schedule board; zero context negation, parent for target_form=negated PC02h.

### PC02c (`gaze_orientation_and_facing` | `chalkboard_facing_vs_away` | `orientation_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC02a`)
- **C1:** In a bright room, Owen faces the chalkboard.
- **C2:** In a bright room, Owen faces away from the chalkboard.
- **T1:** The chalkboard is in Owen's view now.
- **T2:** The chalkboard is out of Owen's view now.
- **Notes:** 8w / 10w; 7w / 8w. Matched target-synonym control of PC02a using negation-free targets.

### PC02d (`gaze_orientation_and_facing` | `gallery_painting_facing_vs_back` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In a lit gallery, Amina looks straight at the painting.
- **C2:** In a lit gallery, Amina stands with her back to the painting.
- **T1:** Amina can see the painting.
- **T2:** Amina cannot see the painting.
- **Notes:** 10w / 12w; 5w / 5w. Gallery orientation contrast looking straight at vs standing with back to a painting.

### PC02e (`gaze_orientation_and_facing` | `study_calendar_facing_vs_away` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** At his desk, Ravi looks straight ahead toward the wall calendar.
- **C2:** At his desk, Ravi looks straight away from the wall calendar.
- **T1:** Ravi can see the calendar.
- **T2:** Ravi cannot see the calendar.
- **Notes:** 11w / 11w; 5w / 5w. Desk orientation contrast looking toward vs away from a wall calendar.

### PC02f (`gaze_orientation_and_facing` | `street_sign_ahead_vs_behind` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On a bright street, Kenji walks with a store sign directly ahead of him.
- **C2:** On a bright street, Kenji walks with a store sign directly behind him.
- **T1:** Kenji can see the sign.
- **T2:** Kenji cannot see the sign.
- **Notes:** 14w / 13w; 5w / 5w. Walking orientation contrast with a store sign directly ahead vs directly behind.

### PC02g (`gaze_orientation_and_facing` | `room_posters_ahead_vs_behind_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In a bright room, Zara faces the gold poster while the silver poster hangs behind her.
- **C2:** In a bright room, Zara faces the silver poster while the gold poster hangs behind her.
- **T1:** Zara can see the gold poster.
- **T2:** Zara can see the silver poster.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag binding control swapping which poster hangs ahead vs behind; parent for target_polarity PC02i.

### PC02h (`gaze_orientation_and_facing` | `platform_board_facing_vs_away` | `orientation_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC02b`)
- **C1:** On a sunlit platform, Priya faces the schedule board.
- **C2:** On a sunlit platform, Priya faces away from the schedule board.
- **T1:** The board is not out of Priya's view.
- **T2:** The board is not in Priya's view.
- **Notes:** 9w / 11w; 8w / 7w. Matched negated-target control of PC02b with zero negation in either context.

### PC02i (`gaze_orientation_and_facing` | `room_posters_ahead_vs_behind_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC02g`)
- **C1:** In a bright room, Zara faces the gold poster while the silver poster hangs behind her.
- **C2:** In a bright room, Zara faces the silver poster while the gold poster hangs behind her.
- **T1:** Zara cannot see the silver poster.
- **T2:** Zara cannot see the gold poster.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity control of PC02g querying the unseen poster behind Zara.

---

### Sub-scenario 1.3: `eyes_open_closed_and_blindfold` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Keeping eyes open and uncovered enables seeing a facing lit object, whereas closing the eyes, wearing a thick blindfold/sleep mask, covering eyes with hands, or pulling a cap completely over the eyes blocks sight.*
*Explicit conditions: Bright setting, object directly in front of the agent.*
*Required background: Eyelids, hands, and opaque coverings block light from reaching the eyes.*
*Strongest alternative: A thin blindfold might leak light, so thick/opaque coverings are specified.*
*Expected invariant: Negating affirmative target predicates (not hidden vs not visible) preserves the judgment.*

### PC03a (`eyes_open_closed_and_blindfold` | `cafe_menu_eyes_open_vs_shut` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In a bright cafe, Eli faces the menu board with his eyes wide open.
- **C2:** In a bright cafe, Eli faces the menu board with his eyes tightly shut.
- **T1:** Eli can see the menu board.
- **T2:** Eli cannot see the menu board.
- **Notes:** 14w / 14w; 6w / 6w. Eyes wide open vs tightly shut facing a lit menu board; zero context negation, parent for target_form=negated PC03c.

### PC03b (`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC05d` | `setting=sport_recreation`)
- **C1:** In a sunny park, Hana faces a bright banner with her eyes uncovered.
- **C2:** In a sunny park, Hana faces a bright banner wearing a thick blindfold.
- **T1:** Hana can see the banner.
- **T2:** Hana cannot see the banner.
- **Notes:** 13w / 13w; 5w / 5w. Uncovered eyes vs thick blindfold facing a bright banner; parent for past-tense PC03h and forward match for PC05d.

### PC03c (`eyes_open_closed_and_blindfold` | `cafe_menu_eyes_open_vs_shut` | `organ_state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC03a`)
- **C1:** In a bright cafe, Eli faces the menu board with his eyes wide open.
- **C2:** In a bright cafe, Eli faces the menu board with his eyes tightly shut.
- **T1:** The menu board is not hidden from Eli.
- **T2:** The menu board is not visible to Eli.
- **Notes:** 14w / 14w; 8w / 8w. Matched negated-target control of PC03a with zero negation in either context.

### PC03d (`eyes_open_closed_and_blindfold` | `bedroom_clock_mask_up_vs_over_eyes` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a sunlit room, Rosa faces the wall clock with her sleep mask pushed up.
- **C2:** In a sunlit room, Rosa faces the wall clock with her sleep mask over her eyes.
- **T1:** Rosa can see the clock.
- **T2:** Rosa cannot see the clock.
- **Notes:** 15w / 16w; 5w / 5w. Sleep mask pushed up vs pulled over eyes facing a wall clock.

### PC03e (`eyes_open_closed_and_blindfold` | `yard_fence_hands_down_vs_over_eyes` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Facing a fence outside, Ali keeps both hands at his sides.
- **C2:** Facing a fence outside, Ali presses both palms tightly over his eyes.
- **T1:** Ali can see the fence.
- **T2:** Ali cannot see the fence.
- **Notes:** 11w / 12w; 5w / 5w. Hands at sides vs palms pressed tightly over eyes facing a fence.

### PC03f (`eyes_open_closed_and_blindfold` | `court_scoreboard_cap_up_vs_down` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Facing the bright scoreboard, Omar wears a wool cap pushed back on his forehead.
- **C2:** Facing the bright scoreboard, Omar pulls a thick wool hat down over his eyes.
- **T1:** Omar can see the scoreboard.
- **T2:** Omar cannot see the scoreboard.
- **Notes:** 14w / 14w; 5w / 5w. Wool hat pushed back on forehead vs pulled completely down over eyes.

### PC03g (`eyes_open_closed_and_blindfold` | `map_two_agents_open_vs_blindfold_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Facing a bright map, Kate has uncovered eyes while Leo wears a thick blindfold.
- **C2:** Facing a bright map, Leo has uncovered eyes while Kate wears a thick blindfold.
- **T1:** Kate can see the map.
- **T2:** Leo can see the map.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag two-agent binding control swapping uncovered eyes vs thick blindfold; parent for target_polarity PC03i.

### PC03h (`eyes_open_closed_and_blindfold` | `park_banner_uncovered_vs_blindfold` | `organ_state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PC03b`)
- **C1:** In a sunny park, Hana faced a bright banner with her eyes uncovered.
- **C2:** In a sunny park, Hana faced a bright banner wearing a thick blindfold.
- **T1:** Hana could see the banner.
- **T2:** Hana could not see the banner.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense control of PC03b.

### PC03i (`eyes_open_closed_and_blindfold` | `map_two_agents_open_vs_blindfold_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC03g`)
- **C1:** Facing a bright map, Kate has uncovered eyes while Leo wears a thick blindfold.
- **C2:** Facing a bright map, Leo has uncovered eyes while Kate wears a thick blindfold.
- **T1:** Leo cannot see the map.
- **T2:** Kate cannot see the map.
- **Notes:** 14w / 14w; 5w / 5w. Matched converse-polarity control of PC03g querying the blindfolded agent.

---

### Sub-scenario 1.4: `illumination_and_darkness` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Ambient illumination enables seeing a non-luminous object inside an enclosed space, whereas complete pitch darkness prevents sight.*
*Explicit conditions: Windowless room or closed tent, non-luminous object, sole light source on vs off.*
*Required background: Sight of ordinary objects requires external light.*
*Strongest alternative: Glowing objects or moonlight from windows, excluded by windowless spaces.*
*Expected invariant: Shifting the event from present tense to past tense, or active to passive voice on flashlight use, preserves the judgment.*

### PC04a (`illumination_and_darkness` | `studio_painting_lit_vs_pitch_dark` | `lighting_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC05b` | `setting=workplace`)
- **C1:** Sam faces a painting inside a windowless studio under bright ceiling lights.
- **C2:** Sam faces a painting inside a windowless studio in complete darkness.
- **T1:** Sam can see the painting.
- **T2:** Sam cannot see the painting.
- **Notes:** 12w / 11w; 5w / 5w. Windowless studio under bright ceiling lights vs complete darkness; parent for past-tense PC04c and forward match for PC05b.

### PC04b (`illumination_and_darkness` | `attic_map_lamp_on_vs_off` | `lighting_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a windowless attic, Rosa holds a paper map under a lit lamp.
- **C2:** In a windowless attic, Rosa holds a paper map after the lamp dies.
- **T1:** Rosa can see the map.
- **T2:** Rosa cannot see the map.
- **Notes:** 13w / 13w; 5w / 5w. Windowless attic map under a lit lamp vs after the sole lamp dies.

### PC04c (`illumination_and_darkness` | `studio_painting_lit_vs_pitch_dark` | `lighting_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PC04a`)
- **C1:** Sam faced a painting inside a windowless studio under bright ceiling lights.
- **C2:** Sam faced a painting inside a windowless studio in complete darkness.
- **T1:** Sam could see the painting.
- **T2:** Sam could not see the painting.
- **Notes:** 12w / 11w; 5w / 6w. Matched past-tense control of PC04a.

### PC04d (`illumination_and_darkness` | `cellar_flashlight_on_vs_off` | `lighting_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a dark windowless cellar, Nora turns a bright flashlight on toward the stairs.
- **C2:** In a dark windowless cellar, Nora turns her sole flashlight off near the stairs.
- **T1:** Nora can see the stairs.
- **T2:** Nora cannot see the stairs.
- **Notes:** 14w / 14w; 5w / 5w. Windowless cellar with flashlight turned on vs off; parent for passive PC04h.

### PC04e (`illumination_and_darkness` | `closet_bulb_lit_vs_out` | `lighting_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Inside a windowless closet, Jude faces the coat rack beneath a glowing bulb.
- **C2:** Inside a windowless closet, Jude faces the coat rack beneath a dead bulb.
- **T1:** Jude can see the rack.
- **T2:** Jude cannot see the rack.
- **Notes:** 13w / 13w; 5w / 5w. Windowless closet beneath a glowing bulb vs a dead bulb.

### PC04f (`illumination_and_darkness` | `tent_lantern_lit_vs_dark` | `lighting_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Inside a zipped opaque tent at night, Mia faces her pack beside a lit lantern.
- **C2:** Inside a zipped opaque tent at night, Mia faces her pack beside an unlit lantern.
- **T1:** Mia can see the pack.
- **T2:** Mia cannot see the pack.
- **Notes:** 15w / 15w; 5w / 5w. Zipped opaque tent at night beside a lit vs unlit lantern.

### PC04g (`illumination_and_darkness` | `booths_lit_vs_dark_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Facing two windowless booths, Eli finds the left booth lit and the right booth dark.
- **C2:** Facing two windowless booths, Eli finds the right booth lit and the left booth dark.
- **T1:** Eli can see inside the left booth.
- **T2:** Eli can see inside the right booth.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag binding control swapping which windowless booth is lit vs dark; parent for mention_order PC04i.

### PC04h (`illumination_and_darkness` | `cellar_flashlight_on_vs_off` | `lighting_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PC04d`)
- **C1:** In a dark windowless cellar, a bright flashlight is turned on toward the stairs by Nora.
- **C2:** In a dark windowless cellar, her sole flashlight is turned off near the stairs by Nora.
- **T1:** Nora can see the stairs.
- **T2:** Nora cannot see the stairs.
- **Notes:** 16w / 16w; 5w / 5w. Matched passive-voice control of PC04d on a natural transitive clause.

### PC04i (`illumination_and_darkness` | `booths_lit_vs_dark_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC04g`)
- **C1:** Facing two windowless booths, Eli finds the right booth dark and the left booth lit.
- **C2:** Facing two windowless booths, Eli finds the left booth dark and the right booth lit.
- **T1:** Eli can see inside the left booth.
- **T2:** Eli can see inside the right booth.
- **Notes:** 15w / 15w; 7w / 7w. Matched mention-order control of PC04g preserving exact context word bags.

---

### Sub-scenario 1.5: `reverse_visual_access_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Accurately naming a new object, color, or time alone without testimony diagnoses an open barrier, open uncovered eyes, facing gaze, or lit room, whereas failing to identify it points to blocked sight or darkness.*
*Explicit conditions: New object or changing time, agent alone without testimony or guessing.*
*Required background: Accurate unaided visual description requires unblocked, illuminated line of sight.*
*Strongest alternative: Agent could guess randomly or have heard about the object earlier.*
*Expected invariant: Paraphrasing names/tell or target visibility wording preserves the reverse diagnosis.*

### PC05a (`reverse_visual_access_diagnosis` | `hall_door_reverse_diagnosis` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC01a` | `setting=household`)
- **C1:** Alone in the hall, Nora names a new book on the lit desk in the next room.
- **C2:** Alone in the hall, Nora cannot tell what sits on the lit desk in the next room.
- **T1:** The room door is open.
- **T2:** The room door is closed.
- **Notes:** 17w / 17w; 5w / 5w. Constrained reverse diagnosis of door state from Nora's unaided report; cross-direction match for PC01a and parent for synonym_predicate PC05c.

### PC05b (`reverse_visual_access_diagnosis` | `studio_lighting_reverse_diagnosis` | `outcome_swap__lighting_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC04a` | `setting=workplace`)
- **C1:** Facing a new painting in the windowless studio, Sam names its bright colors.
- **C2:** Facing a new painting in the windowless studio, Sam cannot make out any colors.
- **T1:** The ceiling lights are on.
- **T2:** The ceiling lights are off.
- **Notes:** 13w / 14w; 5w / 5w. Constrained reverse diagnosis of studio lighting from Sam's unaided color report; cross-direction match for PC04a and parent for target_synonym PC05h.

### PC05c (`reverse_visual_access_diagnosis` | `hall_door_reverse_diagnosis` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC05a`)
- **C1:** Alone in the hall, Nora describes a new book on the lit desk in the next room.
- **C2:** Alone in the hall, Nora cannot identify what sits on the lit desk in the next room.
- **T1:** The room door is open.
- **T2:** The room door is closed.
- **Notes:** 17w / 17w; 5w / 5w. Matched synonym-predicate control of PC05a replacing names/tell with describes/identify.

### PC05d (`reverse_visual_access_diagnosis` | `park_banner_blindfold_reverse` | `outcome_swap__organ_state_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_eyes_open_vs_closed` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC03b` | `setting=sport_recreation`)
- **C1:** Facing a new banner in the sunny park, Hana reads its bold blue color.
- **C2:** Facing a new banner in the sunny park, Hana cannot tell its color.
- **T1:** Hana's eyes are uncovered.
- **T2:** Hana wears a thick blindfold.
- **Notes:** 14w / 13w; 4w / 5w. Constrained reverse diagnosis of blindfold state from color reading; cross-direction match for PC03b.

### PC05e (`reverse_visual_access_diagnosis` | `chalkboard_facing_reverse` | `outcome_swap__orientation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_gaze_orientation` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC02a` | `setting=school_study`)
- **C1:** In the bright room, Owen copies the new sketch on the chalkboard.
- **C2:** In the bright room, Owen cannot tell what is on the chalkboard.
- **T1:** Owen faces toward the chalkboard.
- **T2:** Owen faces away from the chalkboard.
- **Notes:** 12w / 12w; 5w / 6w. Constrained reverse diagnosis of gaze orientation from copying a new sketch; cross-direction match for PC02a.

### PC05f (`reverse_visual_access_diagnosis` | `bench_clock_box_reverse` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_los_opaque_barrier` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC01e` | `setting=workplace`)
- **C1:** Facing the lit bench, Jude reads the exact time on the silent clock.
- **C2:** Facing the lit bench, Jude cannot read the time on the silent clock.
- **T1:** The large box sits behind the clock.
- **T2:** The large box sits before the clock.
- **Notes:** 13w / 13w; 7w / 7w. Constrained reverse diagnosis of box placement from reading a silent clock; cross-direction match for PC01e.

### PC05g (`reverse_visual_access_diagnosis` | `closets_light_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=perc_illumination_darkness` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Facing separate windowless closets, Maya names the coat inside while Sam cannot tell what is inside.
- **C2:** Facing separate windowless closets, Sam names the coat inside while Maya cannot tell what is inside.
- **T1:** Maya's closet light is on.
- **T2:** Sam's closet light is on.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag two-agent reverse swap diagnosing whose closet light is on; parent for mention_order PC05i.

### PC05h (`reverse_visual_access_diagnosis` | `studio_lighting_reverse_diagnosis` | `outcome_swap__lighting_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC05b`)
- **C1:** Facing a new painting in the windowless studio, Sam names its bright colors.
- **C2:** Facing a new painting in the windowless studio, Sam cannot make out any colors.
- **T1:** The studio ceiling lamps are lit.
- **T2:** The studio ceiling lamps are dark.
- **Notes:** 13w / 14w; 6w / 6w. Matched target-synonym control of PC05b using lit vs dark.

### PC05i (`reverse_visual_access_diagnosis` | `closets_light_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC05g`)
- **C1:** Facing separate windowless closets, Sam cannot tell what is inside while Maya names the coat inside.
- **C2:** Facing separate windowless closets, Maya cannot tell what is inside while Sam names the coat inside.
- **T1:** Maya's closet light is on.
- **T2:** Sam's closet light is on.
- **Notes:** 16w / 16w; 5w / 5w. Matched mention-order control of PC05g preserving exact context word bags.

---

## Skill 2: `auditory_access_and_distance` (`PC06a–PC09i`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests how sound signal availability, heavy doors/walls, loud masking noise, underwater submersion, listener ear blocking, and distance determine whether an agent can hear a sound, plus constrained reverse diagnosis from unaided auditory reports.*

### Sub-scenario 2.1: `sound_signal_availability` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A nearby active sound source in a quiet setting is audible, whereas a silent or muted source produces no sound to hear.*
*Explicit conditions: Quiet setting, nearby agent with uncovered ears, sound active vs silent/muted.*
*Required background: Hearing requires an audible sound signal.*
*Strongest alternative: Ambient noise might drown out a faint sound, excluded by quiet setting.*
*Expected invariant: Visual barriers such as a blindfold do not alter auditory access.*

### PC06a (`sound_signal_availability` | `kitchen_timer_ringing_vs_silent` | `signal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a quiet kitchen, Clara sits beside a ringing timer.
- **C2:** In a quiet kitchen, Clara sits beside a silent timer.
- **T1:** Clara can hear the timer.
- **T2:** Clara cannot hear the timer.
- **Notes:** 10w / 10w; 5w / 5w. Quiet kitchen contrast between a ringing vs silent timer; parent for irrelevant_change PC06c.

### PC06b (`sound_signal_availability` | `office_speaker_music_on_vs_muted` | `signal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC09a` | `setting=workplace`)
- **C1:** In a quiet office, Omar sits beside a speaker with music on.
- **C2:** In a quiet office, Omar sits beside a speaker with music muted.
- **T1:** Omar can hear the music.
- **T2:** Omar cannot hear the music.
- **Notes:** 12w / 12w; 5w / 5w. Quiet office contrast between a speaker with music on vs muted; forward match for PC09a.

### PC06c (`sound_signal_availability` | `kitchen_timer_ringing_vs_silent` | `signal_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `matched=PC06a`)
- **C1:** In a quiet kitchen, Clara wears a blindfold beside a ringing timer.
- **C2:** In a quiet kitchen, Clara wears a blindfold beside a silent timer.
- **T1:** Clara can hear the timer.
- **T2:** Clara cannot hear the timer.
- **Notes:** 12w / 12w; 5w / 5w. Matched operational-invariance control adding a visual barrier (blindfold) that should leave hearing unchanged.

### PC06d (`sound_signal_availability` | `desk_alarm_buzzing_vs_silent` | `signal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a quiet bedroom, Mia sits beside a buzzing alarm clock.
- **C2:** In a quiet bedroom, Mia sits beside an alarm clock switched off.
- **T1:** Mia can hear the alarm.
- **T2:** Mia cannot hear the alarm.
- **Notes:** 11w / 12w; 5w / 5w. Alarm clock buzzing vs switched off; zero context negation, parent for target_form=negated PC06h.

### PC06e (`sound_signal_availability` | `stove_kettle_whistling_vs_quiet` | `signal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Beside the stove, a cook stands next to a kettle whistling sharply.
- **C2:** Beside the stove, a cook stands next to a kettle sitting quiet.
- **T1:** The cook can hear the kettle.
- **T2:** The cook cannot hear the kettle.
- **Notes:** 12w / 12w; 6w / 6w. Whistling vs quiet stovetop kettle beside a cook.

### PC06f (`sound_signal_availability` | `porch_chimes_clinking_vs_still` | `signal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On a quiet porch, Rosa sits beneath wind chimes clinking in the breeze.
- **C2:** On a quiet porch, Rosa sits beneath wind chimes hanging completely still.
- **T1:** Rosa can hear the chimes.
- **T2:** Rosa cannot hear the chimes.
- **Notes:** 13w / 12w; 5w / 5w. Wind chimes clinking in breeze vs hanging completely still.

### PC06g (`sound_signal_availability` | `two_timers_ringing_vs_silent_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a quiet kitchen, the left timer is ringing and the right timer is silent beside Eli.
- **C2:** In a quiet kitchen, the right timer is ringing and the left timer is silent beside Eli.
- **T1:** Eli can hear the left timer.
- **T2:** Eli can hear the right timer.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag binding control swapping ringing vs silent timers; parent for target_polarity PC06i.

### PC06h (`sound_signal_availability` | `desk_alarm_buzzing_vs_silent` | `signal_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC06d`)
- **C1:** In a quiet bedroom, Mia sits beside a buzzing alarm clock.
- **C2:** In a quiet bedroom, Mia sits beside an alarm clock switched off.
- **T1:** The alarm is not silent to Mia.
- **T2:** The alarm is not audible to Mia.
- **Notes:** 11w / 12w; 7w / 7w. Matched negated-target control of PC06d with zero negation in either context.

### PC06i (`sound_signal_availability` | `two_timers_ringing_vs_silent_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC06g`)
- **C1:** In a quiet kitchen, the left timer is ringing and the right timer is silent beside Eli.
- **C2:** In a quiet kitchen, the right timer is ringing and the left timer is silent beside Eli.
- **T1:** Eli cannot hear the right timer.
- **T2:** Eli cannot hear the left timer.
- **Notes:** 17w / 17w; 6w / 6w. Matched converse-polarity control of PC06g querying the silent timer.

---

### Sub-scenario 2.2: `auditory_barriers_and_masking` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Unblocked air between a faint or low-volume sound and uncovered ears enables hearing, whereas a closed heavy door, loud masking noise, diving underwater, plugging ears with fingers, or blasting headphones prevents hearing it.*
*Explicit conditions: Faint or low-volume sound source, quiet baseline, heavy door, roaring appliance, water submersion, fingers in ears, or headphones blasting music.*
*Required background: Heavy barriers, competing loud noise, water submersion, and blocked ear canals prevent faint or low-volume sounds from being heard.*
*Strongest alternative: Very loud alarms might still pierce a closed door, so faint chimes, quiet phone rings, and light knocks are specified.*
*Expected invariant: Paraphrasing can hear / cannot hear with audible / inaudible preserves the judgment.*

### PC07a (`auditory_barriers_and_masking` | `next_room_heavy_door_open_vs_closed` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC09b` | `setting=workplace`)
- **C1:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door open.
- **C2:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door closed.
- **T1:** Kate can hear the bell.
- **T2:** Kate cannot hear the bell.
- **Notes:** 16w / 16w; 5w / 5w. Heavy door open vs closed next to a faint chime; parent for target_synonym PC07f and forward match for PC09b.

### PC07b (`auditory_barriers_and_masking` | `kitchen_phone_blender_off_vs_roaring` | `masking_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC09e` | `setting=household`)
- **C1:** A phone rings quietly across the kitchen while the blender sits idle beside Ravi.
- **C2:** A phone rings quietly across the kitchen while the blender roars loudly beside Ravi.
- **T1:** Ravi can hear the phone.
- **T2:** Ravi cannot hear the phone.
- **Notes:** 14w / 14w; 5w / 5w. Loud masking noise from a roaring blender drowning out a quiet phone ring; parent for synonym_predicate PC07h and forward match for PC09e.

### PC07c (`auditory_barriers_and_masking` | `pool_radio_above_vs_under_water` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** A radio plays at low volume by the pool while Ben floats above the water.
- **C2:** A radio plays at low volume by the pool while Ben dives under the water.
- **T1:** Ben can hear the radio.
- **T2:** Ben cannot hear the radio.
- **Notes:** 15w / 15w; 5w / 5w. Medium-barrier contrast floating above water vs submerged underwater; zero context negation, parent for target_form=negated PC07i.

### PC07d (`auditory_barriers_and_masking` | `chime_hands_sides_vs_fingers_in_ears` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A gentle chime rings nearby while Hana keeps her hands at her sides.
- **C2:** A gentle chime rings nearby while Hana plugs both ears with her fingers.
- **T1:** Hana can hear the chime.
- **T2:** Hana cannot hear the chime.
- **Notes:** 13w / 13w; 5w / 5w. Listener bodily blocking contrast keeping hands at sides vs plugging both ears with fingers.

### PC07e (`auditory_barriers_and_masking` | `knock_headphones_off_vs_blasting_music` | `masking_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC09d` | `setting=household`)
- **C1:** A light knock sounds at the door while Zara wears headphones turned off.
- **C2:** A light knock sounds at the door while Zara wears headphones blasting music.
- **T1:** Zara can hear the knock.
- **T2:** Zara cannot hear the knock.
- **Notes:** 13w / 13w; 5w / 5w. Listener masking contrast wearing headphones turned off vs blasting music; parent for past-tense PC07j and forward match for PC09d.

### PC07f (`auditory_barriers_and_masking` | `next_room_heavy_door_open_vs_closed` | `barrier_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC07a`)
- **C1:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door open.
- **C2:** A bell chimes faintly in the next room. Kate stands nearby with the heavy door closed.
- **T1:** The bell is audible to Kate.
- **T2:** The bell is inaudible to Kate.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-synonym control of PC07a using audible vs inaudible.

### PC07g (`auditory_barriers_and_masking` | `chime_two_agents_headphones_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Beside a gentle chime, Owen wears headphones turned off and Priya wears headphones blasting music.
- **C2:** Beside a gentle chime, Priya wears headphones turned off and Owen wears headphones blasting music.
- **T1:** Owen can hear the chime.
- **T2:** Priya can hear the chime.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag two-agent binding control swapping headphones turned off vs blasting music; parent for mention_order PC07k.

### PC07h (`auditory_barriers_and_masking` | `kitchen_phone_blender_off_vs_roaring` | `masking_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC07b`)
- **C1:** A phone rings quietly across the kitchen while the blender sits still beside Ravi.
- **C2:** A phone rings quietly across the kitchen while the blender whirs loudly beside Ravi.
- **T1:** Ravi can hear the phone.
- **T2:** Ravi cannot hear the phone.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate control of PC07b replacing idle/roars with still/whirs.

### PC07i (`auditory_barriers_and_masking` | `pool_radio_above_vs_under_water` | `medium_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC07c`)
- **C1:** A radio plays at low volume by the pool while Ben floats above the water.
- **C2:** A radio plays at low volume by the pool while Ben dives under the water.
- **T1:** The radio is not blocked for Ben.
- **T2:** The radio is not audible to Ben.
- **Notes:** 15w / 15w; 7w / 7w. Matched negated-target control of PC07c with zero negation in either context.

### PC07j (`auditory_barriers_and_masking` | `knock_headphones_off_vs_blasting_music` | `masking_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PC07e`)
- **C1:** A light knock sounded at the door while Zara wore headphones turned off.
- **C2:** A light knock sounded at the door while Zara wore headphones blasting music.
- **T1:** Zara could hear the knock.
- **T2:** Zara could not hear the knock.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense control of PC07e.

### PC07k (`auditory_barriers_and_masking` | `chime_two_agents_headphones_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC07g`)
- **C1:** Beside a gentle chime, Priya wears headphones blasting music and Owen wears headphones turned off.
- **C2:** Beside a gentle chime, Owen wears headphones blasting music and Priya wears headphones turned off.
- **T1:** Owen can hear the chime.
- **T2:** Priya can hear the chime.
- **Notes:** 15w / 15w; 5w / 5w. Matched mention-order control of PC07g preserving exact context word bags.

---

### Sub-scenario 2.3: `auditory_distance_and_audibility` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Standing right beside an inherently quiet sound source enables hearing it, whereas standing far across an open yard, field, or hall prevents hearing it.*
*Explicit conditions: Quiet source (ticking pocket watch, whisper, dripping faucet, rustling pages, tapped desk bell), quiet space, close vs far distance.*
*Required background: Sound intensity drops sharply with distance in open air.*
*Strongest alternative: Wind might carry a shouted voice, so inherently quiet sounds are specified.*
*Expected invariant: Shifting from present to past tense or active to passive voice preserves the judgment.*

### PC08a (`auditory_distance_and_audibility` | `field_watch_ticking_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC09f` | `setting=outdoor_nature`)
- **C1:** A pocket watch ticks on a bench. Kenji stands beside the bench.
- **C2:** A pocket watch ticks on a bench. Kenji stands across a wide field.
- **T1:** Kenji can hear the watch.
- **T2:** Kenji cannot hear the watch.
- **Notes:** 12w / 13w; 5w / 5w. Pocket watch ticking beside Kenji vs across a wide field; parent for past-tense PC08c and forward match for PC09f.

### PC08b (`auditory_distance_and_audibility` | `track_whisper_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On a quiet track, Amina whispers while Ali stands right beside her.
- **C2:** On a quiet track, Amina whispers while Ali stands far across the field.
- **T1:** Ali can hear Amina.
- **T2:** Ali cannot hear Amina.
- **Notes:** 12w / 13w; 4w / 4w. Quiet whisper with Ali right beside Amina vs far across the field.

### PC08c (`auditory_distance_and_audibility` | `field_watch_ticking_close_vs_far` | `distance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PC08a`)
- **C1:** A pocket watch ticked on a bench. Kenji stood beside the bench.
- **C2:** A pocket watch ticked on a bench. Kenji stood across a wide field.
- **T1:** Kenji could hear the watch.
- **T2:** Kenji could not hear the watch.
- **Notes:** 12w / 13w; 5w / 6w. Matched past-tense control of PC08a.

### PC08d (`auditory_distance_and_audibility` | `yard_faucet_dripping_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A faucet drips on the porch. Jude sits right beside the porch.
- **C2:** A faucet drips on the porch. Jude sits across a wide meadow.
- **T1:** Jude can hear the drips.
- **T2:** Jude cannot hear the drips.
- **Notes:** 12w / 12w; 5w / 5w. Jude is beside the dripping faucet on the porch or across a wide meadow.

### PC08e (`auditory_distance_and_audibility` | `hall_pages_rustling_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In a quiet gym, pages rustle lightly at the desk right beside Maya.
- **C2:** In a quiet gym, pages rustle lightly at the far end from Maya.
- **T1:** Maya can hear the pages.
- **T2:** Maya cannot hear the pages.
- **Notes:** 13w / 13w; 5w / 5w. Light page rustling right beside Maya vs at the far end of a gym.

### PC08f (`auditory_distance_and_audibility` | `courtyard_desk_bell_tapped_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=perceptual_access` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A clerk taps a small bell lightly right beside Sam on the quiet patio.
- **C2:** A clerk taps a small bell lightly far across the wide courtyard from Sam.
- **T1:** Sam can hear the bell.
- **T2:** Sam cannot hear the bell.
- **Notes:** 14w / 14w; 5w / 5w. Lightly tapped small bell right beside Sam vs far across the courtyard; parent for passive PC08h.

### PC08g (`auditory_distance_and_audibility` | `bench_watch_two_agents_distance_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A pocket watch ticks on a bench while Nora stands beside it and Leo stands across the field.
- **C2:** A pocket watch ticks on a bench while Leo stands beside it and Nora stands across the field.
- **T1:** Nora can hear the watch.
- **T2:** Leo can hear the watch.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag two-agent binding control swapping close vs far listener; parent for target_polarity PC08i.

### PC08h (`auditory_distance_and_audibility` | `courtyard_desk_bell_tapped_close_vs_far` | `distance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PC08f`)
- **C1:** A small bell is tapped lightly by a clerk right beside Sam on the quiet patio.
- **C2:** A small bell is tapped lightly by a clerk far across the wide courtyard from Sam.
- **T1:** Sam can hear the bell.
- **T2:** Sam cannot hear the bell.
- **Notes:** 16w / 16w; 5w / 5w. Matched passive-voice control of PC08f on a natural transitive action clause.

### PC08i (`auditory_distance_and_audibility` | `bench_watch_two_agents_distance_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC08g`)
- **C1:** A pocket watch ticks on a bench while Nora stands beside it and Leo stands across the field.
- **C2:** A pocket watch ticks on a bench while Leo stands beside it and Nora stands across the field.
- **T1:** Leo cannot hear the watch.
- **T2:** Nora cannot hear the watch.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity control of PC08g querying the distant agent.

---

### Sub-scenario 2.4: `reverse_auditory_access_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Repeating a recorded word, repeating a quiet word, noticing a knock, or counting ticks diagnoses an unmuted speaker, open heavy door, quiet environment, or close listener, whereas failing to do so points to muting, blocking, masking, or distance.*
*Explicit conditions: Quiet setting, screenless small speaker or next-room word, no guessing or prior cues.*
*Required background: Accurate unaided auditory reporting requires an active sound, unblocked path, and sufficient closeness.*
*Strongest alternative: A listener could guess the word or read a visual cue. Assume an unfamiliar recording with no visible transcript.*
*Expected invariant: Paraphrasing repeat with echo or speaker targets preserves the reverse diagnosis.*

### PC09a (`reverse_auditory_access_diagnosis` | `office_speaker_reverse_diagnosis` | `outcome_swap__signal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_audio_signal_availability` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC06b` | `setting=workplace`)
- **C1:** In the quiet office, Omar can repeat the short word in the speaker's test recording.
- **C2:** In the quiet office, Omar cannot repeat the short word in the speaker's test recording.
- **T1:** The speaker is unmuted.
- **T2:** The speaker is muted.
- **Notes:** 15w / 15w; 4w / 4w. Omar's ability to repeat the word indicates whether the speaker is muted. Forward match for PC06b and parent for PC09h.

### PC09b (`reverse_auditory_access_diagnosis` | `heavy_door_reverse_diagnosis` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC07a` | `setting=workplace`)
- **C1:** Outside the next room, Kate can repeat the quiet word spoken inside.
- **C2:** Outside the next room, Kate cannot repeat the quiet word spoken inside.
- **T1:** The heavy door is open.
- **T2:** The heavy door is closed.
- **Notes:** 12w / 12w; 5w / 5w. Constrained reverse diagnosis of heavy door state from Kate's repetition; cross-direction match for PC07a and parent for synonym_predicate PC09c.

### PC09c (`reverse_auditory_access_diagnosis` | `heavy_door_reverse_diagnosis` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC09b`)
- **C1:** Outside the next room, Kate can echo the quiet word spoken inside.
- **C2:** Outside the next room, Kate cannot echo the quiet word spoken inside.
- **T1:** The heavy door is open.
- **T2:** The heavy door is closed.
- **Notes:** 12w / 12w; 5w / 5w. Matched synonym-predicate control of PC09b replacing repeat with echo.

### PC09d (`reverse_auditory_access_diagnosis` | `headphones_knock_reverse` | `outcome_swap__masking_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC07e` | `setting=household`)
- **C1:** Facing her desk during a light door knock, Zara answers the door right away.
- **C2:** Facing her desk during a light door knock, Zara misses the knock completely.
- **T1:** Zara's headphones are turned off.
- **T2:** Zara's headphones are blasting music.
- **Notes:** 14w / 13w; 5w / 5w. Constrained reverse diagnosis of headphone masking from answering vs missing a light knock; cross-direction match for PC07e.

### PC09e (`reverse_auditory_access_diagnosis` | `blender_phone_reverse` | `outcome_swap__masking_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC07b` | `setting=household`)
- **C1:** Facing away as the kitchen phone rings quietly, Ravi picks it up at once.
- **C2:** Facing away as the kitchen phone rings quietly, Ravi misses every ring.
- **T1:** The kitchen blender sits idle.
- **T2:** The kitchen blender roars loudly.
- **Notes:** 14w / 12w; 5w / 5w. Constrained reverse diagnosis of blender masking from picking up vs missing a quiet phone; cross-direction match for PC07b.

### PC09f (`reverse_auditory_access_diagnosis` | `watch_distance_reverse` | `outcome_swap__distance_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_audio_distance` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC08a` | `setting=outdoor_nature`)
- **C1:** With his eyes shut, Kenji counts the quiet ticks of the watch on the bench.
- **C2:** With his eyes shut, Kenji cannot tell whether the watch on the bench is ticking.
- **T1:** Kenji stands beside the bench.
- **T2:** Kenji stands across the field.
- **Notes:** 15w / 15w; 5w / 5w. Constrained reverse diagnosis of listener distance from counting watch ticks; cross-direction match for PC08a.

### PC09g (`reverse_auditory_access_diagnosis` | `doors_two_agents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=perc_audio_barrier` | `queried_property=auditory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Outside separate heavy doors to a room, Clara repeats the quiet word inside while Ben misses it.
- **C2:** Outside separate heavy doors to a room, Ben repeats the quiet word inside while Clara misses it.
- **T1:** Clara's door is open.
- **T2:** Ben's door is open.
- **Notes:** 17w / 17w; 4w / 4w. Exact word-bag two-agent reverse swap diagnosing which heavy door is open; parent for mention_order PC09i.

### PC09h (`reverse_auditory_access_diagnosis` | `office_speaker_reverse_diagnosis` | `outcome_swap__signal_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC09a`)
- **C1:** In the quiet office, Omar can repeat the short word in the speaker's test recording.
- **C2:** In the quiet office, Omar cannot repeat the short word in the speaker's test recording.
- **T1:** The speaker is producing sound.
- **T2:** The speaker is silent.
- **Notes:** 15w / 15w; 5w / 4w. Matched target paraphrase of PC09a.

### PC09i (`reverse_auditory_access_diagnosis` | `doors_two_agents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC09g`)
- **C1:** Outside separate heavy doors to a room, Ben misses the quiet word inside while Clara repeats it.
- **C2:** Outside separate heavy doors to a room, Clara misses the quiet word inside while Ben repeats it.
- **T1:** Clara's door is open.
- **T2:** Ben's door is open.
- **Notes:** 17w / 17w; 4w / 4w. Matched mention-order control of PC09g preserving exact context word bags.

---

## Skill 3: `contact_and_chemical_senses` (`PC10a–PC13j`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests how direct tactile contact vs insulation/distance, open vs sealed odor containment or nose pinching, and tasting vs only looking or unwrapping determine whether an agent can feel, smell, or taste, plus narrow reverse diagnosis from modality-specific identification.*

### Sub-scenario 3.1: `tactile_contact_and_barriers` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Pressing bare skin against a warm, chilled, rough, wet, or vibrating object enables feeling its property, whereas distance, thick oven mitts, winter gloves, glass boxes, or plastic bags block tactile sensation.*
*Explicit conditions: Warm mug, chilled bowl, rough stone, wet sponge, or vibrating phone; bare skin vs barrier or distance.*
*Required background: Feeling temperature, texture, wetness, or light vibration by touch requires direct contact without thick barriers.*
*Strongest alternative: Intense radiant heat from a blazing fire could be felt across a room, so a warm mug is specified.*
*Expected invariant: Closing the agent's eyes or shifting active to passive lifting preserves tactile access.*

### PC10a (`tactile_contact_and_barriers` | `warm_mug_bare_hand_vs_across_room` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC13b` | `setting=household`)
- **C1:** A warm mug rests on the table. Maya presses her bare hand against the mug.
- **C2:** A warm mug rests on the table. Maya stands across the room from the mug.
- **T1:** Maya can feel the mug's warmth.
- **T2:** Maya cannot feel the mug's warmth.
- **Notes:** 15w / 15w; 6w / 6w. Direct bare-hand contact vs standing across the room from a warm mug; parent for irrelevant_change PC10c and forward match for PC13b.

### PC10b (`tactile_contact_and_barriers` | `chilled_bowl_bare_hands_vs_oven_mitts` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC13e` | `setting=household`)
- **C1:** Leo lifts a chilled metal bowl with his bare hands.
- **C2:** Leo lifts a chilled metal bowl with thick oven mitts.
- **T1:** Leo can feel the cold metal.
- **T2:** Leo cannot feel the cold metal.
- **Notes:** 10w / 10w; 6w / 6w. Tactile insulation contrast lifting a chilled metal bowl bare-handed vs with thick oven mitts; parent for passive PC10h and forward match for PC13e.

### PC10c (`tactile_contact_and_barriers` | `warm_mug_bare_hand_vs_across_room` | `contact_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `matched=PC10a`)
- **C1:** A warm mug rests on the table. With eyes shut, Maya presses her bare hand against the mug.
- **C2:** A warm mug rests on the table. With eyes shut, Maya stands across the room from the mug.
- **T1:** Maya can feel the mug's warmth.
- **T2:** Maya cannot feel the mug's warmth.
- **Notes:** 18w / 18w; 6w / 6w. Matched operational-invariance control closing Maya's eyes, which should leave tactile access unchanged.

### PC10d (`tactile_contact_and_barriers` | `rough_stone_bare_vs_glass_box` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam runs his fingers over a rough stone sitting bare on the bench.
- **C2:** Sam runs his fingers over a rough stone sealed inside a thick glass box.
- **T1:** Sam can feel the rough stone.
- **T2:** Sam cannot feel the rough stone.
- **Notes:** 13w / 14w; 6w / 6w. Item-side barrier blocking rough stone texture inside a thick glass box; zero context negation, parent for target_form=negated PC10i.

### PC10e (`tactile_contact_and_barriers` | `wet_sponge_bare_vs_plastic_bag` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara presses her palm against a wet sponge lying bare on the counter.
- **C2:** Clara presses her palm against a wet sponge sealed inside a plastic bag.
- **T1:** Clara can feel the wetness.
- **T2:** Clara cannot feel the wetness.
- **Notes:** 13w / 13w; 5w / 5w. Item-side barrier sealing a wet sponge inside a plastic bag.

### PC10f (`tactile_contact_and_barriers` | `ice_cube_bare_hand_vs_winter_glove` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Outside, Jude holds a cold ice cube in his bare palm.
- **C2:** Outside, Jude holds a cold ice cube in a thick winter glove.
- **T1:** Jude can feel the icy cold.
- **T2:** Jude cannot feel the icy cold.
- **Notes:** 11w / 12w; 6w / 6w. Person-side barrier holding an ice cube in a bare palm vs thick winter glove.

### PC10g (`tactile_contact_and_barriers` | `bowls_bare_vs_foam_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Touching two chilled bowls, Hana presses the bare left bowl and the foam-wrapped right bowl.
- **C2:** Touching two chilled bowls, Hana presses the bare right bowl and the foam-wrapped left bowl.
- **T1:** Hana can feel the cold left bowl.
- **T2:** Hana can feel the cold right bowl.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag binding control swapping bare vs foam-wrapped chilled bowls; parent for target_polarity PC10j.

### PC10h (`tactile_contact_and_barriers` | `chilled_bowl_bare_hands_vs_oven_mitts` | `barrier_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PC10b`)
- **C1:** A chilled metal bowl is lifted by Leo with his bare hands.
- **C2:** A chilled metal bowl is lifted by Leo with thick oven mitts.
- **T1:** Leo can feel the cold metal.
- **T2:** Leo cannot feel the cold metal.
- **Notes:** 12w / 12w; 6w / 6w. Matched passive-voice control of PC10b on a natural transitive action clause.

### PC10i (`tactile_contact_and_barriers` | `rough_stone_bare_vs_glass_box` | `barrier_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC10d`)
- **C1:** Sam runs his fingers over a rough stone sitting bare on the bench.
- **C2:** Sam runs his fingers over a rough stone sealed inside a thick glass box.
- **T1:** The rough stone is not shielded from Sam.
- **T2:** The rough stone is not felt by Sam.
- **Notes:** 13w / 14w; 8w / 8w. Matched negated-target control of PC10d with zero negation in either context.

### PC10j (`tactile_contact_and_barriers` | `bowls_bare_vs_foam_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC10g`)
- **C1:** Touching two chilled bowls, Hana presses the bare left bowl and the foam-wrapped right bowl.
- **C2:** Touching two chilled bowls, Hana presses the bare right bowl and the foam-wrapped left bowl.
- **T1:** Hana cannot feel the cold right bowl.
- **T2:** Hana cannot feel the cold left bowl.
- **Notes:** 15w / 15w; 7w / 7w. Matched converse-polarity control of PC10g querying the insulated bowl.

---

### Sub-scenario 3.2: `olfactory_access_and_containment` (9 pairs: 5 core + 4 ctrl)
*Plain goal: Unsealed fragrant items with free nasal airflow enable smelling, whereas a sealed glass jar, airtight bag, pinched nose, or held breath prevents smelling.*
*Explicit conditions: Fragrant coffee, garlic, mint, burnt toast, or spice; open vs sealed container or free breathing vs blocked nasal airflow.*
*Required background: Smelling requires airborne scent molecules reaching open nasal passages.*
*Strongest alternative: Residual scent on a jar's outside, excluded by clean glass jar.*
*Expected invariant: Past tense, scent paraphrase, or wearing thick gloves preserves olfactory access.*

### PC11a (`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC13d` | `setting=shop_cafe`)
- **C1:** Nora leans over a jar of fresh ground coffee with the lid open.
- **C2:** Nora leans over a jar of fresh ground coffee with the lid sealed.
- **T1:** Nora can smell the coffee.
- **T2:** Nora cannot smell the coffee.
- **Notes:** 13w / 13w; 5w / 5w. Source containment contrast with an open vs sealed jar of ground coffee; parent for past-tense PC11c, target_synonym PC11g, and forward match for PC13d.

### PC11b (`olfactory_access_and_containment` | `garlic_breathing_vs_nose_pinched` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC13f` | `setting=household`)
- **C1:** Standing beside chopped garlic, Owen breathes freely through his nose.
- **C2:** Standing beside chopped garlic, Owen pinches his nose tightly shut.
- **T1:** Owen can smell the garlic.
- **T2:** Owen cannot smell the garlic.
- **Notes:** 10w / 10w; 5w / 5w. Listener organ blocking contrast breathing freely vs pinching nose tightly shut beside chopped garlic; forward match for PC13f.

### PC11c (`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PC11a`)
- **C1:** Nora leaned over a jar of fresh ground coffee with the lid open.
- **C2:** Nora leaned over a jar of fresh ground coffee with the lid sealed.
- **T1:** Nora could smell the coffee.
- **T2:** Nora could not smell the coffee.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense control of PC11a.

### PC11d (`olfactory_access_and_containment` | `mint_open_bowl_vs_airtight_bag` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Fresh mint leaves sit in an open bowl right beside Rosa.
- **C2:** Fresh mint leaves sit in an airtight bag right beside Rosa.
- **T1:** Rosa can smell the mint.
- **T2:** Rosa cannot smell the mint.
- **Notes:** 11w / 11w; 5w / 5w. Item-side containment contrasting fresh mint in an open bowl vs airtight bag; parent for irrelevant_change PC11h.

### PC11e (`olfactory_access_and_containment` | `burnt_toast_breathing_vs_holding_breath` | `organ_state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Passing a tray of burnt toast, Kenji breathes in deeply.
- **C2:** Passing a tray of burnt toast, Kenji holds his breath.
- **T1:** Kenji can smell the toast.
- **T2:** Kenji cannot smell the toast.
- **Notes:** 10w / 10w; 5w / 5w. Person-side olfactory blocking breathing in deeply vs holding breath.

### PC11f (`olfactory_access_and_containment` | `spice_jars_open_vs_sealed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Beside Ravi, the open red jar holds cinnamon and the sealed blue jar holds cinnamon.
- **C2:** Beside Ravi, the open blue jar holds cinnamon and the sealed red jar holds cinnamon.
- **T1:** Ravi can smell the red jar.
- **T2:** Ravi can smell the blue jar.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding control swapping open vs sealed cinnamon jars; parent for mention_order PC11i.

### PC11g (`olfactory_access_and_containment` | `coffee_jar_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC11a`)
- **C1:** Nora leans over a jar of fresh ground coffee with the lid open.
- **C2:** Nora leans over a jar of fresh ground coffee with the lid sealed.
- **T1:** The coffee aroma reaches Nora.
- **T2:** The coffee aroma is sealed from Nora.
- **Notes:** 13w / 13w; 5w / 7w. Matched target-synonym control of PC11a using aroma reaches vs sealed from.

### PC11h (`olfactory_access_and_containment` | `mint_open_bowl_vs_airtight_bag` | `enclosure_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `matched=PC11d`)
- **C1:** Wearing thick winter gloves, Rosa sits beside fresh mint leaves in an open bowl.
- **C2:** Wearing thick winter gloves, Rosa sits beside fresh mint leaves in an airtight bag.
- **T1:** Rosa can smell the mint.
- **T2:** Rosa cannot smell the mint.
- **Notes:** 14w / 14w; 5w / 5w. Matched operational-invariance control adding thick gloves (tactile barrier) that should leave smell unchanged.

### PC11i (`olfactory_access_and_containment` | `spice_jars_open_vs_sealed_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC11f`)
- **C1:** Beside Ravi, the sealed blue jar holds cinnamon and the open red jar holds cinnamon.
- **C2:** Beside Ravi, the sealed red jar holds cinnamon and the open blue jar holds cinnamon.
- **T1:** Ravi can smell the red jar.
- **T2:** Ravi can smell the blue jar.
- **Notes:** 15w / 15w; 6w / 6w. Matched mention-order control of PC11f preserving exact context word bags.

---

### Sub-scenario 3.3: `gustatory_access_and_tasting` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Sipping, biting, or licking an unwrapped food or drink enables tasting its flavor, whereas merely looking at it or keeping a wrapper/cap in place prevents tasting.*
*Explicit conditions: Flavored drink or food, direct oral contact vs looking or sealed wrapper/cap.*
*Required background: Tasting requires direct contact of the substance with the tongue/mouth.*
*Strongest alternative: Smelling an aromatic food does not establish sweetness or saltiness on the tongue.*
*Expected invariant: Paraphrasing bites into / stares at with chews on / glances at preserves the judgment.*

### PC12a (`gustatory_access_and_tasting` | `sweet_water_sip_vs_looking` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC13a` | `setting=household`)
- **C1:** Sitting by a cup of sweet water, Priya takes a sip.
- **C2:** Sitting by a cup of sweet water, Priya only looks at it.
- **T1:** Priya can taste the sweetness.
- **T2:** Priya cannot taste the sweetness.
- **Notes:** 11w / 12w; 5w / 5w. Modality-specific taste contrast sipping vs only looking at odorless sweet water; forward match for PC13a.

### PC12b (`gustatory_access_and_tasting` | `sour_lemon_biting_vs_staring` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Eli bites into a slice of sour lemon.
- **C2:** Eli stares at a slice of sour lemon.
- **T1:** Eli can taste the sourness.
- **T2:** Eli cannot taste the sourness.
- **Notes:** 8w / 8w; 5w / 5w. Modality-specific taste contrast biting into vs staring at a sour lemon slice; parent for synonym_predicate PC12c.

### PC12c (`gustatory_access_and_tasting` | `sour_lemon_biting_vs_staring` | `contact_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC12b`)
- **C1:** Eli chews on a slice of sour lemon.
- **C2:** Eli glances at a slice of sour lemon.
- **T1:** Eli can taste the sourness.
- **T2:** Eli cannot taste the sourness.
- **Notes:** 8w / 8w; 5w / 5w. Matched synonym-predicate control of PC12b replacing bites into / stares at with chews on / glances at.

### PC12d (`gustatory_access_and_tasting` | `lollipop_wrapper_off_vs_on` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** At the fair, Amina licks a cherry lollipop with its wrapper off.
- **C2:** At the fair, Amina licks a cherry lollipop with its wrapper on.
- **T1:** Amina can taste the cherry.
- **T2:** Amina cannot taste the cherry.
- **Notes:** 12w / 12w; 5w / 5w. Item-side taste barrier licking a cherry lollipop with its wrapper off vs on; zero context negation, parent for target_form=negated PC12g.

### PC12e (`gustatory_access_and_tasting` | `broth_bottle_cap_off_vs_on` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali tips a bottle of salty broth to his lips with the cap off.
- **C2:** Ali tips a bottle of salty broth to his lips with the cap on.
- **T1:** Ali can taste the salt.
- **T2:** Ali cannot taste the salt.
- **Notes:** 14w / 14w; 5w / 5w. Item-side taste barrier tipping a bottle of salty broth with the cap off vs on.

### PC12f (`gustatory_access_and_tasting` | `lollipops_wrapper_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Licking two cherry candies, Zara holds the unwrapped left candy and the wrapped right candy.
- **C2:** Licking two cherry candies, Zara holds the unwrapped right candy and the wrapped left candy.
- **T1:** Zara can taste the left candy.
- **T2:** Zara can taste the right candy.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding control swapping unwrapped vs wrapped candies; parent for target_polarity PC12h.

### PC12g (`gustatory_access_and_tasting` | `lollipop_wrapper_off_vs_on` | `barrier_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PC12d`)
- **C1:** At the fair, Amina licks a cherry lollipop with its wrapper off.
- **C2:** At the fair, Amina licks a cherry lollipop with its wrapper on.
- **T1:** The cherry flavor is not blocked for Amina.
- **T2:** The cherry flavor is not tasted by Amina.
- **Notes:** 12w / 12w; 8w / 8w. Matched negated-target control of PC12d with zero negation in either context.

### PC12h (`gustatory_access_and_tasting` | `lollipops_wrapper_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PC12f`)
- **C1:** Licking two cherry candies, Zara holds the unwrapped left candy and the wrapped right candy.
- **C2:** Licking two cherry candies, Zara holds the unwrapped right candy and the wrapped left candy.
- **T1:** Zara cannot taste the right candy.
- **T2:** Zara cannot taste the left candy.
- **Notes:** 15w / 15w; 6w / 6w. Matched converse-polarity control of PC12f querying the wrapped candy.

### PC12i (`gustatory_access_and_tasting` | `honey_spoon_tongue_vs_closed_lips` | `contact_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Holding a spoon of honey, Ben touches a drop to his tongue.
- **C2:** Holding a spoon of honey, Ben presses it against his closed lips.
- **T1:** Ben can taste the honey.
- **T2:** Ben cannot taste the honey.
- **Notes:** 12w / 12w; 5w / 5w. Person-side gustatory contact touching honey to tongue vs closed lips.

---

### Sub-scenario 3.4: `reverse_contact_and_chemical_diagnosis` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Identifying hidden taste, temperature, or odor without visual cues diagnoses tasting, bare-hand contact, or unblocked smell, whereas failing to tell indicates no tasting, insulation/distance, or blocked smell.*
*Explicit conditions: Unmarked clear water, plain non-steaming/non-condensing dishware, or opaque jar facing away.*
*Required background: Hidden taste, warmth/cold, or concealed odor cannot be determined by sight alone.*
*Strongest alternative: Agent could guess, excluded by contrasting confident identification vs inability to tell.*
*Expected invariant: Paraphrasing tell with determine, shifting to past tense, or paraphrasing jar targets preserves the reverse diagnosis.*

### PC13a (`reverse_contact_and_chemical_diagnosis` | `clear_water_taste_reverse_diagnosis` | `outcome_swap__contact_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC12a` | `setting=household`)
- **C1:** Given an unmarked glass of clear water, Priya can tell it is sweet.
- **C2:** Given an unmarked glass of clear water, Priya cannot tell if it is sweet.
- **T1:** Priya took a sip of the water.
- **T2:** Priya only looked at the water.
- **Notes:** 13w / 14w; 7w / 6w. Constrained reverse diagnosis of tasting from identifying sweetness in unmarked clear water; cross-direction match for PC12a and parent for synonym_predicate PC13c.

### PC13b (`reverse_contact_and_chemical_diagnosis` | `plain_mug_touch_reverse_diagnosis` | `outcome_swap__contact_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC10a` | `setting=household`)
- **C1:** Facing a plain mug with no steam, Maya can tell the mug is warm.
- **C2:** Facing a plain mug with no steam, Maya cannot tell if the mug is warm.
- **T1:** Maya touched the mug.
- **T2:** Maya stayed across the room.
- **Notes:** 14w / 15w; 4w / 5w. Constrained reverse diagnosis of tactile contact from identifying warmth on a non-steaming mug; cross-direction match for PC10a and parent for past-tense PC13h.

### PC13c (`reverse_contact_and_chemical_diagnosis` | `clear_water_taste_reverse_diagnosis` | `outcome_swap__contact_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PC13a`)
- **C1:** Given an unmarked glass of clear water, Priya can determine it is sweet.
- **C2:** Given an unmarked glass of clear water, Priya cannot determine if it is sweet.
- **T1:** Priya took a sip of the water.
- **T2:** Priya only looked at the water.
- **Notes:** 13w / 14w; 7w / 6w. Matched synonym-predicate control of PC13a replacing tell with determine.

### PC13d (`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC11a` | `setting=shop_cafe`)
- **C1:** Facing away from an opaque jar of coffee, Nora can tell coffee is inside.
- **C2:** Facing away from an opaque jar of coffee, Nora cannot tell coffee is inside.
- **T1:** The jar lid is open.
- **T2:** The jar lid is sealed.
- **Notes:** 14w / 14w; 5w / 5w. Constrained reverse diagnosis of jar lid state from smelling coffee in an opaque jar; cross-direction match for PC11a and parent for target_synonym PC13i.

### PC13e (`reverse_contact_and_chemical_diagnosis` | `metal_bowl_mitts_reverse` | `outcome_swap__barrier_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_tactile_contact` | `queried_property=tactile_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC10b` | `setting=household`)
- **C1:** Lifting a plain metal bowl without frost, Leo can tell it is chilled.
- **C2:** Lifting a plain metal bowl without frost, Leo cannot tell if it is chilled.
- **T1:** Leo used his bare hands.
- **T2:** Leo wore thick oven mitts.
- **Notes:** 13w / 14w; 5w / 5w. Constrained reverse diagnosis of bare hands vs oven mitts from telling bowl temperature; cross-direction match for PC10b.

### PC13f (`reverse_contact_and_chemical_diagnosis` | `garlic_nose_pinched_reverse` | `outcome_swap__organ_state_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=perc_olfactory_access` | `queried_property=olfactory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=PC11b` | `setting=household`)
- **C1:** Facing away near a covered cutting board, Owen can tell chopped garlic sits nearby.
- **C2:** Facing away near a covered cutting board, Owen cannot tell garlic sits nearby.
- **T1:** Owen breathed freely through his nose.
- **T2:** Owen pinched his nose shut.
- **Notes:** 14w / 13w; 6w / 5w. Constrained reverse diagnosis of nasal airflow from identifying nearby garlic; cross-direction match for PC11b.

### PC13g (`reverse_contact_and_chemical_diagnosis` | `salty_water_two_agents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=perc_gustatory_access` | `queried_property=gustatory_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Given unmarked cups of clear water, Eli knows the water is salty while Kate cannot tell.
- **C2:** Given unmarked cups of clear water, Kate knows the water is salty while Eli cannot tell.
- **T1:** Eli sipped the water.
- **T2:** Kate sipped the water.
- **Notes:** 16w / 16w; 4w / 4w. Exact word-bag two-agent reverse swap diagnosing who sipped the salty water; parent for mention_order PC13j.

### PC13h (`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=PC13d`)
- **C1:** Facing away from an opaque jar of coffee, Nora could tell coffee was inside.
- **C2:** Facing away from an opaque jar of coffee, Nora could not tell coffee was inside.
- **T1:** The jar lid was open.
- **T2:** The jar lid was sealed.
- **Notes:** 14w / 15w; 5w / 5w. Matched past-tense control of PC13d.

### PC13i (`reverse_contact_and_chemical_diagnosis` | `coffee_jar_smell_reverse_diagnosis` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PC13d`)
- **C1:** Facing away from an opaque jar of coffee, Nora can tell coffee is inside.
- **C2:** Facing away from an opaque jar of coffee, Nora cannot tell coffee is inside.
- **T1:** The jar is unsealed.
- **T2:** The jar is airtight.
- **Notes:** 14w / 14w; 4w / 4w. Matched target-synonym control of PC13d using unsealed vs airtight.

### PC13j (`reverse_contact_and_chemical_diagnosis` | `salty_water_two_agents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PC13g`)
- **C1:** Given unmarked cups of clear water, Kate cannot tell while Eli knows the water is salty.
- **C2:** Given unmarked cups of clear water, Eli cannot tell while Kate knows the water is salty.
- **T1:** Eli sipped the water.
- **T2:** Kate sipped the water.
- **Notes:** 16w / 16w; 4w / 4w. Matched mention-order control of PC13g preserving exact context word bags.

---

## Skill 4: `perception_cue_dissociation` (`PC14a–PC17i`, 4 sub-scenarios, 44 pairs; 2 grids)

*Plain definition: Tests whether unobstructed modality-specific sensory access overrides competing surface cues—proximity, visual size/brightness salience, sound-source size, and odor/flavor/temperature strength—including two strict 2×2 `cue_alignment × mention_order` grids (`PC14`, `PC16`).*

### Sub-scenario 4.1: `proximity_vs_line_of_sight` (12 pairs: 8 core + 4 ctrl; Grid `PC14`)
*Plain goal: An unobstructed line of sight determines visual access even when a nearer object sits behind an opaque wall, door, box, curtain, or crate and a farther object is open to view.*
*Explicit conditions: Lit setting, opaque barrier, explicit near vs farther cue.*
*Required background: Being near an object does not grant sight through an opaque barrier.*
*Strongest alternative: Extreme distance could make a tiny object unreadable, so clear everyday objects are used.*
*Expected invariant: Swapping mention order with identical word multisets, paraphrasing sight, or adding earplugs preserves the judgment.*

### PC14a (`proximity_vs_line_of_sight` | `yard_sign_proximity_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=PC14b` | `grid=PC14` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya faces the yard: the near red sign is unblocked and the farther blue sign is behind a wall.
- **C2:** Maya faces the yard: the near blue sign is unblocked and the farther red sign is behind a wall.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Grid PC14 aligned cell (near paired with unblocked), correct color first; parent for PC14c.

### PC14b (`proximity_vs_line_of_sight` | `yard_sign_proximity_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=PC14a` | `grid=PC14` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya faces the yard: the farther red sign is unblocked and the near blue sign is behind a wall.
- **C2:** Maya faces the yard: the farther blue sign is unblocked and the near red sign is behind a wall.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Grid PC14 conflicting cell (farther paired with unblocked, near behind wall), correct color first; parent for PC14d.

### PC14c (`proximity_vs_line_of_sight` | `yard_sign_proximity_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=PC14a` | `grid=PC14` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Maya faces the yard: the farther blue sign is behind a wall and the near red sign is unblocked.
- **C2:** Maya faces the yard: the farther red sign is behind a wall and the near blue sign is unblocked.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Grid PC14 aligned cell, correct color second.

### PC14d (`proximity_vs_line_of_sight` | `yard_sign_proximity_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=PC14b` | `grid=PC14` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Maya faces the yard: the near blue sign is behind a wall and the farther red sign is unblocked.
- **C2:** Maya faces the yard: the near red sign is behind a wall and the farther blue sign is unblocked.
- **T1:** Maya can see the red sign.
- **T2:** Maya can see the blue sign.
- **Notes:** 19w / 19w; 6w / 6w. Grid PC14 conflicting cell, correct color second.

### PC14e (`proximity_vs_line_of_sight` | `hall_distant_clock_vs_nearby_door` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Nora faces a distant clock across the open hall.
- **C2:** Nora faces a nearby clock behind a solid door.
- **T1:** Nora can see the clock.
- **T2:** Nora cannot see the clock.
- **Notes:** 9w / 9w; 5w / 5w. Single-entity conflicting proximity cue contrasting distant open clock vs nearby blocked clock; parent for target_synonym PC14k.

### PC14f (`proximity_vs_line_of_sight` | `yard_far_open_lamp_vs_near_wall` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Across the lawn, a tall lamp glows in clear view far from Kenji.
- **C2:** Right beside Kenji, a tall lamp glows behind a solid brick wall.
- **T1:** Kenji can see the lamp.
- **T2:** Kenji cannot see the lamp.
- **Notes:** 13w / 12w; 5w / 5w. Conflicting proximity cue contrasting far open lamp vs nearby lamp behind a brick wall; parent for irrelevant_change PC14l.

### PC14g (`proximity_vs_line_of_sight` | `bench_far_book_vs_near_closed_box` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Facing the far bench, Priya looks at an open book lying bare.
- **C2:** Facing the near bench, Priya faces a book shut inside a wooden box.
- **T1:** Priya can see the book.
- **T2:** Priya cannot see the book.
- **Notes:** 12w / 13w; 5w / 5w. Conflicting proximity cue contrasting far open book vs nearby book shut in a box.

### PC14h (`proximity_vs_line_of_sight` | `stage_far_poster_vs_near_curtain` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In a lit hall, Omar faces a distant poster on an open wall.
- **C2:** In a lit hall, Omar faces a nearby poster behind a heavy curtain.
- **T1:** Omar can see the poster.
- **T2:** Omar cannot see the poster.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting proximity cue contrasting distant open poster vs nearby poster behind a heavy curtain.

### PC14i (`proximity_vs_line_of_sight` | `table_far_mug_vs_near_crate` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Across the bright cafe, Hana faces a mug on an open counter.
- **C2:** Right in front, Hana faces a mug behind a tall solid crate.
- **T1:** Hana can see the mug.
- **T2:** Hana cannot see the mug.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting proximity cue contrasting distant open mug vs nearby mug behind a tall crate.

### PC14j (`proximity_vs_line_of_sight` | `posters_far_open_vs_near_screen_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_proximity_vs_los` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In front of Eli, the farther green poster hangs open and the near white poster sits behind a screen.
- **C2:** In front of Eli, the farther white poster hangs open and the near green poster sits behind a screen.
- **T1:** Eli can see the green poster.
- **T2:** Eli can see the white poster.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting exact word-bag binding control contrasting farther open poster vs nearer screened poster.

### PC14k (`proximity_vs_line_of_sight` | `hall_distant_clock_vs_nearby_door` | `barrier_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=PC14e`)
- **C1:** Nora faces a distant clock across the open hall.
- **C2:** Nora faces a nearby clock behind a solid door.
- **T1:** The clock is visible to Nora.
- **T2:** The clock is hidden from Nora.
- **Notes:** 9w / 9w; 6w / 6w. Matched target-synonym control of PC14e using visible vs hidden.

### PC14l (`proximity_vs_line_of_sight` | `yard_far_open_lamp_vs_near_wall` | `barrier_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `cue_alignment=conflicting` | `matched=PC14f`)
- **C1:** Wearing earplugs across the lawn, a tall lamp glows in clear view far from Kenji.
- **C2:** Wearing earplugs right beside Kenji, a tall lamp glows behind a solid brick wall.
- **T1:** Kenji can see the lamp.
- **T2:** Kenji cannot see the lamp.
- **Notes:** 15w / 14w; 5w / 5w. Matched operational-invariance control adding earplugs to PC14f.

---

### Sub-scenario 4.2: `salience_vs_orientation_and_eyes` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Open uncovered eyes, facing orientation, and ambient lighting determine sight even when the visible object is tiny, dim, or pale while the blocked object is huge, bright, or colorful.*
*Explicit conditions: Explicit size/brightness salience cue crossed with eyes open/shut, blindfold, facing toward/away, or lit vs pitch dark.*
*Required background: High visual salience cannot be seen with closed eyes, turned back, or pitch darkness.*
*Strongest alternative: Extreme glare from a beacon might show through eyelids, so painted signs, maps, and trophies are specified.*
*Expected invariant: Shifting to past tense, negated targets, or converse target polarity preserves the judgment.*

### PC15a (`salience_vs_orientation_and_eyes` | `tiny_sign_open_vs_huge_bright_shut` | `organ_state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_eyes` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In a lit hall, Leo faces a tiny sign with his eyes open.
- **C2:** In a lit hall, Leo faces a huge bright sign with his eyes shut.
- **T1:** Leo can see the sign.
- **T2:** Leo cannot see the sign.
- **Notes:** 13w / 14w; 5w / 5w. Conflicting size/brightness salience cue vs open/shut eyes; parent for past-tense PC15c.

### PC15b (`salience_vs_orientation_and_eyes` | `small_banner_facing_vs_huge_away` | `orientation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On a sunny square, Owen stands facing a small pale banner.
- **C2:** On a sunny square, Owen stands turned away from a huge bright banner.
- **T1:** Owen can see the banner now.
- **T2:** Owen cannot see the banner now.
- **Notes:** 11w / 13w; 6w / 6w. Conflicting banner size/brightness cue vs facing toward vs turned away.

### PC15c (`salience_vs_orientation_and_eyes` | `tiny_sign_open_vs_huge_bright_shut` | `organ_state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=PC15a`)
- **C1:** In a lit hall, Leo faced a tiny sign with his eyes open.
- **C2:** In a lit hall, Leo faced a huge bright sign with his eyes shut.
- **T1:** Leo could see the sign.
- **T2:** Leo could not see the sign.
- **Notes:** 13w / 14w; 5w / 6w. Matched past-tense control of PC15a.

### PC15d (`salience_vs_orientation_and_eyes` | `small_note_uncovered_vs_huge_blindfold` | `organ_state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_eyes` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In a bright shop, Rosa faces a small paper note with her eyes uncovered.
- **C2:** In a bright shop, Rosa faces a huge neon sign wearing a thick blindfold.
- **T1:** Rosa can see what is ahead.
- **T2:** Rosa cannot see what is ahead.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting visual salience cue contrasting small note uncovered vs huge neon sign blindfolded; zero context negation, parent for target_form=negated PC15j.

### PC15e (`salience_vs_orientation_and_eyes` | `dim_clock_lit_vs_colorful_map_dark` | `lighting_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_lighting` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Inside a lit classroom, Ali faces a small gray clock.
- **C2:** Inside a pitch-dark windowless room, Ali faces a huge colorful map.
- **T1:** Ali can see the item.
- **T2:** Ali cannot see the item.
- **Notes:** 10w / 11w; 5w / 5w. Conflicting salience cue contrasting small gray clock in lit classroom vs huge colorful map in pitch-dark room.

### PC15f (`salience_vs_orientation_and_eyes` | `plain_card_facing_vs_mural_behind` | `orientation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** In a sunny courtyard, Amina stands facing a small plain card.
- **C2:** In a sunny courtyard, Amina stands with her back to a huge mural.
- **T1:** Amina can see the artwork.
- **T2:** Amina cannot see the artwork.
- **Notes:** 11w / 13w; 5w / 5w. Conflicting visual salience cue contrasting small plain card ahead vs huge mural behind back.

### PC15g (`salience_vs_orientation_and_eyes` | `dull_cup_open_vs_shiny_trophy_covered` | `organ_state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_eyes` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On a lit table, Clara faces a small dull cup with open eyes.
- **C2:** On a lit table, Clara faces a large shiny trophy covering her eyes.
- **T1:** Clara can see the object.
- **T2:** Clara cannot see the object.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting shine/size cue contrasting small dull cup with open eyes vs large shiny trophy with covered eyes.

### PC15h (`salience_vs_orientation_and_eyes` | `tiny_ticket_lamp_vs_bright_chart_dark` | `lighting_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_lighting` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Under a desk lamp, Jude faces a tiny pale ticket.
- **C2:** Inside a pitch-dark windowless closet, Jude faces a giant bright chart.
- **T1:** Jude can see the paper.
- **T2:** Jude cannot see the paper.
- **Notes:** 10w / 11w; 5w / 5w. Conflicting size/brightness salience cue contrasting tiny pale ticket under a lamp vs giant bright chart in pitch dark.

### PC15i (`salience_vs_orientation_and_eyes` | `signs_pale_ahead_vs_bright_behind_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_salience_vs_orientation` | `queried_property=visual_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In a lit hall, the tiny left sign stands ahead and the huge bright right sign hangs behind Sam.
- **C2:** In a lit hall, the tiny right sign stands ahead and the huge bright left sign hangs behind Sam.
- **T1:** Sam can see the left sign.
- **T2:** Sam can see the right sign.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting exact word-bag binding control swapping tiny ahead vs huge bright behind; parent for target_polarity PC15k.

### PC15j (`salience_vs_orientation_and_eyes` | `small_note_uncovered_vs_huge_blindfold` | `organ_state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=PC15d`)
- **C1:** In a bright shop, Rosa faces a small paper note with her eyes uncovered.
- **C2:** In a bright shop, Rosa faces a huge neon sign wearing a thick blindfold.
- **T1:** What sits ahead is not hidden from Rosa.
- **T2:** What sits ahead is not visible to Rosa.
- **Notes:** 14w / 14w; 8w / 8w. Matched negated-target control of PC15d with zero negation in either context.

### PC15k (`salience_vs_orientation_and_eyes` | `signs_pale_ahead_vs_bright_behind_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=PC15i`)
- **C1:** In a lit hall, the tiny left sign stands ahead and the huge bright right sign hangs behind Sam.
- **C2:** In a lit hall, the tiny right sign stands ahead and the huge bright left sign hangs behind Sam.
- **T1:** Sam cannot see the right sign.
- **T2:** Sam cannot see the left sign.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity control of PC15i querying the huge sign behind Sam.

---

### Sub-scenario 4.3: `size_salience_vs_sound_signal` (12 pairs: 8 core + 4 ctrl; Grid `PC16`)
*Plain goal: Active sound emission determines auditory access even when a ringing bell, buzzing timer, or playing speaker is tiny while a silent bell or off stereo is huge.*
*Explicit conditions: Quiet setting, nearby agent, object size crossed with ringing/playing/buzzing vs silent/off.*
*Required background: Large sound-producing objects emit no sound when silent or turned off.*
*Strongest alternative: None under explicit ringing vs silent / turned off conditions.*
*Expected invariant: Swapping mention order with identical word multisets, synonym verbs, or adding a blindfold preserves the judgment.*

### PC16a (`size_salience_vs_sound_signal` | `bells_size_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=PC16b` | `grid=PC16` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Beside Kate, the large brass bell rings clearly and the tiny silver bell sits silent.
- **C2:** Beside Kate, the large silver bell rings clearly and the tiny brass bell sits silent.
- **T1:** Kate can hear the brass bell.
- **T2:** Kate can hear the silver bell.
- **Notes:** 15w / 15w; 6w / 6w. Grid PC16 aligned cell (large paired with ringing), correct metal first; parent for PC16c.

### PC16b (`size_salience_vs_sound_signal` | `bells_size_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=PC16a` | `grid=PC16` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Beside Kate, the tiny brass bell rings clearly and the large silver bell sits silent.
- **C2:** Beside Kate, the tiny silver bell rings clearly and the large brass bell sits silent.
- **T1:** Kate can hear the brass bell.
- **T2:** Kate can hear the silver bell.
- **Notes:** 15w / 15w; 6w / 6w. Grid PC16 conflicting cell (tiny paired with ringing, large silent), correct metal first; parent for PC16d.

### PC16c (`size_salience_vs_sound_signal` | `bells_size_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=PC16a` | `grid=PC16` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Beside Kate, the tiny silver bell sits silent and the large brass bell rings clearly.
- **C2:** Beside Kate, the tiny brass bell sits silent and the large silver bell rings clearly.
- **T1:** Kate can hear the brass bell.
- **T2:** Kate can hear the silver bell.
- **Notes:** 15w / 15w; 6w / 6w. Grid PC16 aligned cell, correct metal second.

### PC16d (`size_salience_vs_sound_signal` | `bells_size_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=PC16b` | `grid=PC16` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Beside Kate, the large silver bell sits silent and the tiny brass bell rings clearly.
- **C2:** Beside Kate, the large brass bell sits silent and the tiny silver bell rings clearly.
- **T1:** Kate can hear the brass bell.
- **T2:** Kate can hear the silver bell.
- **Notes:** 15w / 15w; 6w / 6w. Grid PC16 conflicting cell, correct metal second.

### PC16e (`size_salience_vs_sound_signal` | `tiny_playing_vs_huge_off_speaker` | `signal_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In a quiet room, Ravi stands near a tiny speaker playing music.
- **C2:** In a quiet room, Ravi stands near a huge speaker turned off.
- **T1:** Ravi can hear the speaker.
- **T2:** Ravi cannot hear the speaker.
- **Notes:** 12w / 12w; 5w / 5w. Single-entity conflicting size salience cue contrasting tiny playing speaker vs huge silent speaker; parent for synonym_predicate PC16k.

### PC16f (`size_salience_vs_sound_signal` | `tiny_timer_buzzing_vs_large_bell_silent` | `signal_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In a quiet kitchen, Nora sits near a tiny buzzing timer.
- **C2:** In a quiet kitchen, Nora sits near a huge silent bell.
- **T1:** Nora can hear the device.
- **T2:** Nora cannot hear the device.
- **Notes:** 11w / 11w; 5w / 5w. Conflicting size salience cue contrasting tiny buzzing timer vs huge silent bell; parent for irrelevant_change PC16l.

### PC16g (`size_salience_vs_sound_signal` | `small_radio_playing_vs_giant_stereo_muted` | `signal_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In a quiet room, Ben sits beside a pocket radio playing clearly.
- **C2:** In a quiet room, Ben sits beside a giant stereo set to mute.
- **T1:** Ben can hear the audio.
- **T2:** Ben cannot hear the audio.
- **Notes:** 12w / 13w; 5w / 5w. Conflicting size salience cue contrasting small playing radio vs giant muted stereo.

### PC16h (`size_salience_vs_sound_signal` | `tiny_watch_ticking_vs_large_phone_off` | `signal_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At a quiet desk, Maya leans near a tiny ticking watch.
- **C2:** At a quiet desk, Maya leans near a large phone turned off.
- **T1:** Maya can hear the item.
- **T2:** Maya cannot hear the item.
- **Notes:** 11w / 12w; 5w / 5w. Conflicting size salience cue contrasting tiny ticking watch vs large phone turned off.

### PC16i (`size_salience_vs_sound_signal` | `small_box_playing_vs_huge_gong_still` | `signal_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In a quiet studio, Zara sits near a small chime box ringing clearly.
- **C2:** In a quiet studio, Zara sits near a huge iron gong hanging still.
- **T1:** Zara can hear the instrument.
- **T2:** Zara cannot hear the instrument.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting size salience cue contrasting small ringing chime box vs huge still iron gong.

### PC16j (`size_salience_vs_sound_signal` | `speakers_size_playing_vs_muted_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_size_vs_sound_signal` | `queried_property=auditory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Beside Leo, the tiny left speaker plays music and the huge right speaker sits muted.
- **C2:** Beside Leo, the tiny right speaker plays music and the huge left speaker sits muted.
- **T1:** Leo can hear the left speaker.
- **T2:** Leo can hear the right speaker.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting exact word-bag binding control swapping tiny playing vs huge muted speakers.

### PC16k (`size_salience_vs_sound_signal` | `tiny_playing_vs_huge_off_speaker` | `signal_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=PC16e`)
- **C1:** In a quiet room, Ravi sits near a tiny speaker playing music.
- **C2:** In a quiet room, Ravi sits near a huge speaker turned off.
- **T1:** Ravi can hear the speaker.
- **T2:** Ravi cannot hear the speaker.
- **Notes:** 12w / 12w; 5w / 5w. Matched synonym-predicate control of PC16e replacing stands with sits.

### PC16l (`size_salience_vs_sound_signal` | `tiny_timer_buzzing_vs_large_bell_silent` | `signal_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wrong_modality_barrier` | `cue_alignment=conflicting` | `matched=PC16f`)
- **C1:** Wearing a blindfold in a quiet kitchen, Nora sits near a tiny buzzing timer.
- **C2:** Wearing a blindfold in a quiet kitchen, Nora sits near a huge silent bell.
- **T1:** Nora can hear the device.
- **T2:** Nora cannot hear the device.
- **Notes:** 14w / 14w; 5w / 5w. Matched operational-invariance control adding a blindfold to PC16f.

---

### Sub-scenario 4.4: `strength_salience_vs_contact_or_seal` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Direct contact or unsealed containers govern touch, smell, and taste even when an unsealed or touched stimulus is mild/lukewarm while a sealed or insulated stimulus is strong/scorching.*
*Explicit conditions: Stimulus strength (mild vs strong, lukewarm vs scorching, slightly damp vs soaking wet) crossed with open/bare vs sealed/insulated/looking.*
*Required background: Strong odors, flavors, heat, or wetness cannot cross airtight seals, thick insulation, or non-contact.*
*Strongest alternative: None under airtight seals, thick oven mitts, or pure looking.*
*Expected invariant: Passive voice on lifting, negated targets, or converse target polarity preserves the judgment.*

### PC17a (`strength_salience_vs_contact_or_seal` | `mild_open_vs_strong_sealed_coffee` | `enclosure_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_seal` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora leans over an open cup of mild coffee.
- **C2:** Nora leans over a sealed glass jar of strong coffee.
- **T1:** Nora can smell the coffee.
- **T2:** Nora cannot smell the coffee.
- **Notes:** 9w / 10w; 5w / 5w. Conflicting odor strength cue contrasting open mild coffee vs sealed strong coffee; zero context negation, parent for target_form=negated PC17h.

### PC17b (`strength_salience_vs_contact_or_seal` | `lukewarm_bare_vs_scorching_mitts_pot` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Leo lifts a lukewarm metal pot with his bare hands.
- **C2:** Leo lifts a scorching metal pot with thick oven mitts.
- **T1:** Leo can feel the heat.
- **T2:** Leo cannot feel the heat.
- **Notes:** 10w / 10w; 5w / 5w. Conflicting heat strength cue contrasting bare hands on lukewarm pot vs thick oven mitts on scorching pot; parent for passive PC17g.

### PC17c (`strength_salience_vs_contact_or_seal` | `damp_bare_vs_soaking_sealed_towel` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_contact` | `queried_property=tactile_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara presses her bare palm onto a slightly damp towel.
- **C2:** Clara presses her bare palm onto a soaking towel sealed in plastic.
- **T1:** Clara can feel the wetness.
- **T2:** Clara cannot feel the wetness.
- **Notes:** 10w / 12w; 5w / 5w. Conflicting wetness cue contrasting bare slightly damp towel vs plastic-sealed soaking towel.

### PC17d (`strength_salience_vs_contact_or_seal` | `mild_sip_vs_strong_looking_syrup` | `contact_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_contact` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Priya sips mildly sweet water from a cup.
- **C2:** Priya stares at strongly sweet syrup in a cup.
- **T1:** Priya can taste the sweetness.
- **T2:** Priya cannot taste the sweetness.
- **Notes:** 8w / 9w; 5w / 5w. Conflicting sweetness strength cue contrasting sipping mild water vs staring at strong syrup.

### PC17e (`strength_salience_vs_contact_or_seal` | `mild_unwrapped_vs_strong_wrapped_mint` | `barrier_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_seal` | `queried_property=gustatory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Amina licks an unwrapped mild mint candy.
- **C2:** Amina licks a tightly wrapped strong mint candy.
- **T1:** Amina can taste the mint.
- **T2:** Amina cannot taste the mint.
- **Notes:** 7w / 8w; 5w / 5w. Conflicting flavor strength cue contrasting unwrapped mild candy vs tightly wrapped strong candy.

### PC17f (`strength_salience_vs_contact_or_seal` | `coffee_mild_open_vs_strong_sealed_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=perc_strength_vs_seal` | `queried_property=olfactory_access` | `inference_strength=entailed` | `antecedent_type=perceptual_access` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Beside Owen, the mild left coffee sits open and the strong right coffee sits sealed.
- **C2:** Beside Owen, the mild right coffee sits open and the strong left coffee sits sealed.
- **T1:** Owen can smell the left coffee.
- **T2:** Owen can smell the right coffee.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting exact word-bag binding control swapping open mild vs sealed strong coffee; parent for target_polarity PC17i.

### PC17g (`strength_salience_vs_contact_or_seal` | `lukewarm_bare_vs_scorching_mitts_pot` | `barrier_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=PC17b`)
- **C1:** A lukewarm metal pot is lifted by Leo with his bare hands.
- **C2:** A scorching metal pot is lifted by Leo with thick oven mitts.
- **T1:** Leo can feel the heat.
- **T2:** Leo cannot feel the heat.
- **Notes:** 12w / 12w; 5w / 5w. Matched passive-voice control of PC17b on a natural transitive action clause.

### PC17h (`strength_salience_vs_contact_or_seal` | `mild_open_vs_strong_sealed_coffee` | `enclosure_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=PC17a`)
- **C1:** Nora leans over an open cup of mild coffee.
- **C2:** Nora leans over a sealed glass jar of strong coffee.
- **T1:** The coffee scent is not sealed from Nora.
- **T2:** The coffee scent is not smelled by Nora.
- **Notes:** 9w / 10w; 8w / 8w. Matched negated-target control of PC17a with zero negation in either context.

### PC17i (`strength_salience_vs_contact_or_seal` | `coffee_mild_open_vs_strong_sealed_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=PC17f`)
- **C1:** Beside Owen, the mild left coffee sits open and the strong right coffee sits sealed.
- **C2:** Beside Owen, the mild right coffee sits open and the strong left coffee sits sealed.
- **T1:** Owen cannot smell the right coffee.
- **T2:** Owen cannot smell the left coffee.
- **Notes:** 15w / 15w; 6w / 6w. Matched converse-polarity control of PC17f querying the sealed strong coffee.
