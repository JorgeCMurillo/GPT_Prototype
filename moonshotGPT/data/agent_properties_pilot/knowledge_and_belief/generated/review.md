# Agent properties: knowledge_and_belief

Compiled release `agent_properties_v0_1` containing **162 pairs** across **1 family**, **4 skills**, **15 sub-scenarios**, and **104 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `knowledge_and_belief` | `epistemic_access_and_ignorance` | 4 | 26 | 40 (26 + 14) | 25.00% |
| `knowledge_and_belief` | `belief_persistence_and_false_belief` | 4 | 26 | 40 (26 + 14) | 25.00% |
| `knowledge_and_belief` | `belief_revision_from_evidence` | 4 | 26 | 40 (26 + 14) | 25.00% |
| `knowledge_and_belief` | `belief_cue_dissociation` | 3 | 26 | 42 (26 + 16) | 25.00% |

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
