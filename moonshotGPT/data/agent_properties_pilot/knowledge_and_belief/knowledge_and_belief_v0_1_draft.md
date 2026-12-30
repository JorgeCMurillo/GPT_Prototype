# Knowledge and belief family draft — v0.1 (162 pairs: 104 core + 58 matched controls; 2 grids)

Design draft for `knowledge_and_belief`, Family 2 of 6 planned families in `agent_properties_pilot`.

- **Weighting:** `category (agent_properties) -> family (knowledge_and_belief) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step epistemic states stopping at what the agent knows, believes, assumes, or remains uncertain about (direct observation, reliable testimony, uncertainty vs. knowledge, belief persistence, false belief, belief revision, and cue dissociation; without requiring a search decision or time-induced forgetting).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `epistemic_access_and_ignorance` | `direct_observation_to_knowledge`, `testimony_and_messages_to_knowledge`, `uncertainty_vs_certain_knowledge`, `reverse_epistemic_diagnosis` | Drafted | `KB01a–KB04j` | 40 (26 core + 14 ctrl) |
| `belief_persistence_and_false_belief` | `unseen_change_belief_persistence`, `false_belief_vs_ignorance`, `misleading_cue_or_outdated_report`, `reverse_false_belief_diagnosis` | Drafted | `KB05a–KB08j` | 40 (26 core + 14 ctrl) |
| `belief_revision_from_evidence` | `direct_evidence_belief_revision`, `reliable_testimony_revision`, `uninformative_input_no_revision`, `reverse_revision_diagnosis` | Drafted | `KB09a–KB12j` | 40 (26 core + 14 ctrl) |
| `belief_cue_dissociation` | `actual_location_vs_agent_information`, `proximity_vs_epistemic_access`, `ownership_or_familiarity_vs_direct_access` | Drafted | `KB13a–KB15n` | 42 (26 core + 16 ctrl; 2 grids) |
| **Total** | **15 sub-scenarios drafted** | **Drafted** | **`KB01a–KB15n`** | **162 (104 core + 58 ctrl; 2 grids)** |

---

## Skill 1: `epistemic_access_and_ignorance` (`KB01a–KB04j`, 4 sub-scenarios, 40 pairs)

*Plain definition: Tests how direct observation, reading or receiving reliable testimony, and clear vs. ambiguous evidence govern whether an agent gains knowledge or stays ignorant/unsure, plus constrained reverse diagnosis.*

### Sub-scenario 1.1: `direct_observation_to_knowledge` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Looking inside, opening, or directly observing a clear event gives the agent knowledge of what is there or occurred, whereas leaving a container shut or sleeping prevents knowledge.*
*Explicit conditions: Hidden contents or discrete event, clear observation vs. sealed barrier or absence, no outside testimony.*
*Required background: Agents learn hidden facts through direct inspection or observation when testimony is absent.*
*Strongest alternative: Someone might already have told the agent beforehand; excluded by unmarked or newly arrived items.*
*Expected invariant: Past tense, predicate synonyms, or irrelevant clothing/object details preserve the epistemic judgment.*

### KB01a (`direct_observation_to_knowledge` | `unmarked_box_open_vs_sealed` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_sealed_contents` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04a` | `setting=household`)
- **C1:** An unmarked box arrives for Maya, and she opens it to look inside.
- **C2:** An unmarked box arrives for Maya, and she leaves it sealed.
- **T1:** Maya knows what is inside the box.
- **T2:** Maya does not know what is inside the box.
- **Notes:** 13w / 11w; 7w / 9w. Opening vs leaving an unmarked box sealed; forward match for KB04a.

### KB01b (`direct_observation_to_knowledge` | `porch_courier_watch_vs_sleep` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_event` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Leo watches from the porch as a courier leaves a parcel by the gate.
- **C2:** Leo sleeps inside the house as a courier leaves a parcel by the gate.
- **T1:** Leo knows a parcel is by the gate.
- **T2:** Leo does not know a parcel is by the gate.
- **Notes:** 14w / 14w; 8w / 10w. Watching from the porch vs sleeping indoors; parent for KB01c.

### KB01c (`direct_observation_to_knowledge` | `porch_courier_watch_vs_sleep` | `access_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=KB01b`)
- **C1:** Leo peers from the porch as a courier leaves a parcel by the gate.
- **C2:** Leo naps inside the house as a courier leaves a parcel by the gate.
- **T1:** Leo knows a parcel is by the gate.
- **T2:** Leo does not know a parcel is by the gate.
- **Notes:** 14w / 14w; 8w / 10w. Matched synonym-predicate control replacing watches/sleeps with peers/naps.

### KB01d (`direct_observation_to_knowledge` | `office_envelope_badge` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_badge_color` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04c` | `setting=workplace`)
- **C1:** An envelope lands on Sam's desk, and he opens the flap to inspect the badge.
- **C2:** An envelope lands on Sam's desk, and he sets it aside still glued shut.
- **T1:** Sam knows the badge color.
- **T2:** Sam does not know the badge color.
- **Notes:** 15w / 14w; 5w / 7w. Office envelope opened vs glued shut; parent for KB01e and forward match for KB04c.

### KB01e (`direct_observation_to_knowledge` | `office_envelope_badge` | `access_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB01d`)
- **C1:** An envelope landed on Sam's desk, and he opened the flap to inspect the badge.
- **C2:** An envelope landed on Sam's desk, and he set it aside still glued shut.
- **T1:** Sam knew the badge color.
- **T2:** Sam did not know the badge color.
- **Notes:** 15w / 14w; 5w / 7w. Matched past-tense control of KB01d updating both contexts and targets.

### KB01f (`direct_observation_to_knowledge` | `cafe_tea_tin_label` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_label` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Behind the counter, Clara turns the tea tin around and reads its printed label.
- **C2:** Behind the counter, Clara keeps the tea tin turned away with its label hidden.
- **T1:** Clara knows which tea is inside.
- **T2:** Clara does not know which tea is inside.
- **Notes:** 14w / 14w; 6w / 8w. Reading vs keeping a tea tin label hidden.

### KB01g (`direct_observation_to_knowledge` | `station_chalk_sign` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_sign` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the station, Ravi steps onto the platform and checks the chalk sign.
- **C2:** At the station, Ravi stays inside the lobby far from the chalk sign.
- **T1:** Ravi knows what is written on the sign.
- **T2:** Ravi does not know what is written on the sign.
- **Notes:** 13w / 13w; 8w / 10w. Checking the station chalk sign vs staying inside the lobby.

### KB01h (`direct_observation_to_knowledge` | `gym_locker_peek` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_obs_closed_container` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04e` | `setting=school_study`)
- **C1:** Zara unlocks her tall gym locker and peers inside before heading to class.
- **C2:** Zara walks right past her locked gym locker without ever opening the door.
- **T1:** Zara knows what sits in her locker.
- **T2:** Zara has no idea what sits in her locker.
- **Notes:** 13w / 13w; 7w / 9w. Unlocking and peering inside vs walking past locked locker; parent for KB01i and forward match for KB04e.

### KB01i (`direct_observation_to_knowledge` | `gym_locker_peek` | `access_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=carried_item` | `matched=KB01h`)
- **C1:** Carrying a blue notebook, Zara unlocks her tall gym locker and peers inside before class.
- **C2:** Carrying a blue notebook, Zara walks right past her locked gym locker without opening it.
- **T1:** Zara knows what sits in her locker.
- **T2:** Zara has no idea what sits in her locker.
- **Notes:** 15w / 15w; 7w / 9w. Matched irrelevant-change control adding a carried notebook.

### KB01j (`direct_observation_to_knowledge` | `trail_pails_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=kb_obs_sealed_contents` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Beside the stream, Hana opens the green pail while Mia keeps the yellow pail shut.
- **C2:** Beside the stream, Mia opens the green pail while Hana keeps the yellow pail shut.
- **T1:** Hana knows what sits in the green pail.
- **T2:** Mia knows what sits in the green pail.
- **Notes:** 15w / 15w; 8w / 8w. Exact word-bag binding control swapping who opened the green pail.

### Sub-scenario 1.2: `testimony_and_messages_to_knowledge` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Reading an informative message or hearing reliable testimony confers knowledge, whereas leaving a message unopened or receiving no message leaves the agent ignorant.*
*Explicit conditions: Private update or secret fact, clear delivery vs. withheld or unread message.*
*Required background: Agents acquire facts from reliable written or spoken testimony they actually receive.*
*Strongest alternative: Agent might observe the change directly; excluded by private office/schedule/off-site facts.*
*Expected invariant: Passive voice, target wording variants, or neutral object additions preserve testimony transfer.*

### KB02a (`testimony_and_messages_to_knowledge` | `sealed_door_code_note` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_note` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04f` | `setting=workplace`)
- **C1:** A sealed note lists the new door code, and Nora reads it.
- **C2:** A sealed note lists the new door code, and Nora leaves it sealed.
- **T1:** Nora knows the new door code.
- **T2:** Nora does not know the new door code.
- **Notes:** 12w / 13w; 6w / 8w. Reading vs leaving a sealed note unread; forward match for KB04f.

### KB02b (`testimony_and_messages_to_knowledge` | `coach_practice_time` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_schedule` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04b` | `setting=sport_recreation`)
- **C1:** The coach changes the practice time and tells Owen right before leaving the gym.
- **C2:** The coach changes the practice time and forgets to tell Owen before leaving.
- **T1:** Owen knows the new practice time.
- **T2:** Owen does not know the new practice time.
- **Notes:** 14w / 13w; 6w / 8w. Verbal testimony vs forgetting to tell; parent for KB02c and forward match for KB04b.

### KB02c (`testimony_and_messages_to_knowledge` | `coach_practice_time` | `access_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KB02b`)
- **C1:** The practice time is changed by the coach, and Owen is told right before leaving.
- **C2:** The practice time is changed by the coach, and Owen is never told before leaving.
- **T1:** Owen knows the new practice time.
- **T2:** Owen does not know the new practice time.
- **Notes:** 15w / 15w; 6w / 8w. Matched passive-voice control of KB02b.

### KB02d (`testimony_and_messages_to_knowledge` | `voicemail_dinner_soup` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_message` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali plays the voicemail from his sister naming which soup she bought for dinner.
- **C2:** Ali deletes the unheard voicemail from his sister before ever playing the message.
- **T1:** Ali knows which soup his sister bought.
- **T2:** Ali does not know which soup his sister bought.
- **Notes:** 14w / 13w; 7w / 9w. Playing vs deleting an unheard voicemail; parent for KB02e.

### KB02e (`testimony_and_messages_to_knowledge` | `voicemail_dinner_soup` | `access_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB02d`)
- **C1:** Ali plays the voicemail from his sister naming which soup she bought for dinner.
- **C2:** Ali deletes the unheard voicemail from his sister before ever playing the message.
- **T1:** Ali learned which soup his sister bought.
- **T2:** Ali remains unaware which soup his sister bought.
- **Notes:** 14w / 13w; 7w / 8w. Matched target-synonym control replacing knows / does not know.

### KB02f (`testimony_and_messages_to_knowledge` | `baker_tart_filling` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_verbal_update` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The baker leans over and tells Jude which tart holds plum jam.
- **C2:** The baker rushes out without telling Jude which tart holds plum jam.
- **T1:** Jude knows which tart holds plum jam.
- **T2:** Jude is unsure which tart holds plum jam.
- **Notes:** 12w / 12w; 7w / 8w. Direct baker testimony vs leaving without telling; parent for KB02g.

### KB02g (`testimony_and_messages_to_knowledge` | `baker_tart_filling` | `access_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clean_plate` | `matched=KB02f`)
- **C1:** The baker sets down a plate and tells Jude which tart holds plum jam.
- **C2:** The baker sets down a plate and leaves without telling Jude which tart holds plum jam.
- **T1:** Jude knows which tart holds plum jam.
- **T2:** Jude is unsure which tart holds plum jam.
- **Notes:** 14w / 16w; 7w / 8w. Matched irrelevant-change control adding a neutral action.

### KB02h (`testimony_and_messages_to_knowledge` | `teacher_essay_prompt` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_written_prompt` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After picking the essay prompt, the teacher writes it on the board for Priya to read.
- **C2:** After picking the essay prompt, the teacher keeps the sheet folded away from Priya.
- **T1:** Priya knows the essay prompt.
- **T2:** Priya does not know the essay prompt.
- **Notes:** 16w / 14w; 5w / 7w. Board announcement vs folded private sheet in classroom.

### KB02i (`testimony_and_messages_to_knowledge` | `concourse_track_update` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_testimony_verbal_update` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB04h` | `setting=street_transit`)
- **C1:** The guard tells Kate which track carries the express train.
- **C2:** The guard stays silent while Kate waits for the express train.
- **T1:** Kate knows which track the train uses.
- **T2:** Kate does not know which track the train uses.
- **Notes:** 10w / 11w; 7w / 9w. Guard testimony vs silence about the express train; forward match for KB04h.

### KB02j (`testimony_and_messages_to_knowledge` | `trail_guide_cabin_text` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=kb_testimony_message` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** The trail guide texts Ben the cabin code while Eli loses signal.
- **C2:** The trail guide texts Eli the cabin code while Ben loses signal.
- **T1:** Ben knows the cabin code.
- **T2:** Eli knows the cabin code.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control swapping message recipient vs dead signal.

### Sub-scenario 1.3: `uncertainty_vs_certain_knowledge` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Inspecting all candidates or viewing clear identifying features yields certain knowledge, whereas partial cues, silhouettes, or obscured displays leave the agent unsure or unable to tell.*
*Explicit conditions: Small candidate set or occluded identity, unambiguous vs. ambiguous visual or sensory cue.*
*Required background: Partial or blocked identification supports awareness of possibilities without resolving which candidate holds.*
*Strongest alternative: Agent might guess; targets contrast certain knowledge with explicit uncertainty.*
*Expected invariant: Target synonyms, past tense, passive voice, or neutral scene additions preserve the uncertainty contrast.*

### KB03a (`uncertainty_vs_certain_knowledge` | `two_bags_red_ball` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_candidates` | `queried_property=uncertainty` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** One of two closed bags holds the red ball, and Kate peers inside both bags.
- **C2:** One of two closed bags holds the red ball, and Kate only sees the outside.
- **T1:** Kate knows which bag holds the red ball.
- **T2:** Kate is unsure which bag holds the red ball.
- **Notes:** 15w / 15w; 8w / 9w. Checking inside vs outer view only; parent for KB03b.

### KB03b (`uncertainty_vs_certain_knowledge` | `two_bags_red_ball` | `evidence_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB03a`)
- **C1:** One of two closed bags holds the red ball, and Kate peers inside both bags.
- **C2:** One of two closed bags holds the red ball, and Kate only sees the outside.
- **T1:** Kate is sure which bag holds the red ball.
- **T2:** Kate cannot tell which bag holds the red ball.
- **Notes:** 15w / 15w; 9w / 9w. Matched target-synonym control replacing knows / is unsure.

### KB03c (`uncertainty_vs_certain_knowledge` | `porch_frosted_glass` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_identity` | `queried_property=uncertainty` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** A visitor knocks at the porch, and Eli sees his neighbor through the clear glass.
- **C2:** A visitor knocks at the porch, and Eli sees only a shadow through frosted glass.
- **T1:** Eli knows who is at the door.
- **T2:** Eli is uncertain who is at the door.
- **Notes:** 15w / 15w; 7w / 8w. Clear glass vs frosted shadow; parent for KB03d.

### KB03d (`uncertainty_vs_certain_knowledge` | `porch_frosted_glass` | `evidence_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB03c`)
- **C1:** A visitor knocked at the porch, and Eli saw his neighbor through the clear glass.
- **C2:** A visitor knocked at the porch, and Eli saw only a shadow through frosted glass.
- **T1:** Eli knew who was at the door.
- **T2:** Eli was uncertain who was at the door.
- **Notes:** 15w / 15w; 7w / 8w. Matched past-tense control of KB03c.

### KB03e (`uncertainty_vs_certain_knowledge` | `office_coin_palm` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_outcome` | `queried_property=uncertainty` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Rosa flips a coin onto the desk and lifts her palm so Kenji sees the face.
- **C2:** Rosa flips a coin onto the desk and slaps her palm flat over the face.
- **T1:** Kenji knows how the coin landed.
- **T2:** Kenji has no clue how the coin landed.
- **Notes:** 16w / 15w; 6w / 8w. Lifted palm vs covered coin; parent for KB03f.

### KB03f (`uncertainty_vs_certain_knowledge` | `office_coin_palm` | `evidence_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=background_clock` | `matched=KB03e`)
- **C1:** Near a wall clock, Rosa flips a coin onto the desk and lifts her palm so Kenji sees the face.
- **C2:** Near a wall clock, Rosa flips a coin onto the desk and slaps her palm flat over the face.
- **T1:** Kenji knows how the coin landed.
- **T2:** Kenji has no clue how the coin landed.
- **Notes:** 20w / 19w; 6w / 8w. Matched irrelevant-change control adding a background wall clock.

### KB03g (`uncertainty_vs_certain_knowledge` | `cafe_two_mugs_mint` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_candidates` | `queried_property=uncertainty` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** One of two plain mugs holds mint tea, and Leo smells the rim of each cup.
- **C2:** One of two plain mugs holds mint tea, and Leo only spots matching lids on them.
- **T1:** Leo knows which mug holds mint tea.
- **T2:** Leo cannot tell which mug holds mint tea.
- **Notes:** 16w / 16w; 7w / 8w. Smelling rims vs matching closed lids on two mugs.

### KB03h (`uncertainty_vs_certain_knowledge` | `station_board_static` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_display` | `queried_property=uncertainty` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Maya checks the lit display board showing the next ferry dock clearly.
- **C2:** Maya checks the flickering display board hiding the dock name in static.
- **T1:** Maya knows which dock the ferry leaves from.
- **T2:** Maya has no idea which dock the ferry leaves from.
- **Notes:** 12w / 12w; 8w / 10w. Clear ferry display vs static interference.

### KB03i (`uncertainty_vs_certain_knowledge` | `pine_bird_call` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_uncertain_identity` | `queried_property=uncertainty` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Hearing a chirp in the pine, Amina spots the blue jay on an open branch.
- **C2:** Hearing a chirp in the pine, Amina sees only thick needles shaking high overhead.
- **T1:** Amina knows what bird made the call.
- **T2:** Amina is unsure what bird made the call.
- **Notes:** 15w / 14w; 7w / 8w. Clear bird sighting vs obscured needles; parent for KB03j.

### KB03j (`uncertainty_vs_certain_knowledge` | `pine_bird_call` | `evidence_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KB03i`)
- **C1:** After a chirp in the pine, the blue jay is spotted by Amina on a branch.
- **C2:** After a chirp in the pine, only shaking needles are seen by Amina high overhead.
- **T1:** Amina knows what bird made the call.
- **T2:** Amina is unsure what bird made the call.
- **Notes:** 16w / 15w; 7w / 8w. Matched passive-voice control of KB03i.

### Sub-scenario 1.4: `reverse_epistemic_diagnosis` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Observing whether an agent accurately states a hidden fact vs. fails to know it diagnoses whether they inspected the private source or received testimony when other channels are ruled out.*
*Explicit conditions: Secret placement or quiet schedule change, explicit absence of testimony or visible clue, accurate naming vs. ignorance.*
*Required background: Accurate report of an unannounced hidden fact requires inspecting the source or being informed.*
*Strongest alternative: Agent could guess by luck; excluded by exact arbitrary codes, days, or items.*
*Expected invariant: Past tense, target paraphrase, or irrelevant clothing details preserve the reverse diagnosis.*

### KB04a (`reverse_epistemic_diagnosis` | `secret_folder_code_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_obs_sealed_contents` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB01a` | `setting=workplace`)
- **C1:** Sam placed a secret code inside a folder and told nobody, yet Priya names the code.
- **C2:** Sam placed a secret code inside a folder and told nobody, and Priya cannot name it.
- **T1:** Priya opened the folder to read it.
- **T2:** Priya kept the folder closed.
- **Notes:** 16w / 16w; 7w / 5w. Reverse diagnosis of inspecting secret folder; parent for KB04j and cross-direction match for KB01a.

### KB04b (`reverse_epistemic_diagnosis` | `meeting_day_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_testimony_schedule` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB02b` | `setting=workplace`)
- **C1:** The boss quietly moved Friday's meeting to Monday, and Ben already knows the exact new day.
- **C2:** The boss quietly moved Friday's meeting to Monday, and Ben still thinks it is on Friday.
- **T1:** Someone told Ben about the change.
- **T2:** Nobody told Ben about the change.
- **Notes:** 16w / 16w; 6w / 6w. Reverse diagnosis of receiving testimony; parent for KB04i and cross-direction match for KB02b.

### KB04c (`reverse_epistemic_diagnosis` | `hidden_ribbon_color_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_obs_badge_color` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB01d` | `setting=school_study`)
- **C1:** The teacher sealed a ribbon inside a box without telling Owen, yet Owen knows its color.
- **C2:** The teacher sealed a ribbon inside a box without telling Owen, and Owen guesses blindly.
- **T1:** Owen peeked inside the box.
- **T2:** Owen never opened the box.
- **Notes:** 16w / 15w; 5w / 5w. Reverse diagnosis of peeking inside sealed box; parent for KB04d and cross-direction match for KB01d.

### KB04d (`reverse_epistemic_diagnosis` | `hidden_ribbon_color_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KB04c`)
- **C1:** The teacher sealed a ribbon inside a box without telling Owen, yet Owen knew its color.
- **C2:** The teacher sealed a ribbon inside a box without telling Owen, and Owen guessed blindly.
- **T1:** Owen had peeked inside the box.
- **T2:** Owen had never opened the box.
- **Notes:** 16w / 15w; 6w / 6w. Matched past-tense control of KB04c updating both contexts and targets.

### KB04e (`reverse_epistemic_diagnosis` | `closet_scarf_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_obs_closed_container` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB01h` | `setting=household`)
- **C1:** Kate hid a wrapped scarf in the hall closet silently, yet Leo knows the scarf sits inside.
- **C2:** Kate hid a wrapped scarf in the hall closet silently, and Leo cannot say what is inside.
- **T1:** Leo looked inside the closet.
- **T2:** Leo did not look inside.
- **Notes:** 17w / 17w; 5w / 5w. Reverse diagnosis of looking in hall closet; cross-direction match for KB01h.

### KB04f (`reverse_epistemic_diagnosis` | `sealed_recipe_card_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_testimony_note` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB02a` | `setting=shop_cafe`)
- **C1:** The baker left the secret recipe card sealed on the counter, yet Jude repeats every step.
- **C2:** The baker left the secret recipe card sealed on the counter, and Jude knows none of it.
- **T1:** Jude opened the card to read it.
- **T2:** Jude left the card untouched.
- **Notes:** 16w / 17w; 7w / 5w. Reverse diagnosis of reading sealed recipe card; parent for KB04g and cross-direction match for KB02a.

### KB04g (`reverse_epistemic_diagnosis` | `sealed_recipe_card_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB04f`)
- **C1:** The baker left the secret recipe card sealed on the counter, yet Jude repeats every step.
- **C2:** The baker left the secret recipe card sealed on the counter, and Jude knows none of it.
- **T1:** Jude unsealed and read the recipe card.
- **T2:** Jude kept the recipe card sealed.
- **Notes:** 16w / 17w; 7w / 6w. Matched target-synonym control of KB04f.

### KB04h (`reverse_epistemic_diagnosis` | `trail_detour_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_testimony_verbal_update` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB02i` | `setting=outdoor_nature`)
- **C1:** Before dawn, the ranger quietly marked a new creek detour, and Zara already takes the new path.
- **C2:** Before dawn, the ranger quietly marked a new creek detour, and Zara still walks the old path.
- **T1:** Someone informed Zara of the detour.
- **T2:** Nobody informed Zara of the detour.
- **Notes:** 17w / 17w; 6w / 6w. Reverse diagnosis of detour notice; cross-direction match for KB02i.

### KB04i (`reverse_epistemic_diagnosis` | `meeting_day_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB04b`)
- **C1:** The boss quietly moved Friday's meeting to Monday, and Ben already knows the exact new day.
- **C2:** The boss quietly moved Friday's meeting to Monday, and Ben still thinks it is on Friday.
- **T1:** Ben heard from someone about the change.
- **T2:** Ben heard from nobody about the change.
- **Notes:** 16w / 16w; 7w / 7w. Matched target-synonym control of KB04b.

### KB04j (`reverse_epistemic_diagnosis` | `secret_folder_code_reverse` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=coat_detail` | `matched=KB04a`)
- **C1:** Wearing a grey coat, Sam placed a secret code inside a folder silently, yet Priya names it.
- **C2:** Wearing a grey coat, Sam placed a secret code inside a folder silently, and Priya cannot name it.
- **T1:** Priya opened the folder to read it.
- **T2:** Priya kept the folder closed.
- **Notes:** 17w / 18w; 7w / 5w. Matched irrelevant-change control adding Sam's coat color.

---

## Skill 2: `belief_persistence_and_false_belief` (`KB05a–KB08j`, 4 sub-scenarios, 40 pairs)

*Plain definition: Tests how an explicit prior belief updates when a change is observed yet persists as a false belief when the change goes unseen, how false belief differs from simple ignorance, and how outdated reports mislead remote agents.*

### Sub-scenario 2.1: `unseen_change_belief_persistence` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Given an explicit prior belief, observing a relocation updates the agent's belief to the new location, whereas being away or unable to watch leaves the prior false belief intact.*
*Explicit conditions: Explicit initial belief, relocation from A to B, watched vs. unseen relocation, no outside testimony.*
*Required background: Unseen physical or schedule changes leave an agent's prior mental state unchanged.*
*Strongest alternative: Someone else might notify the agent later; excluded by isolating the move and immediate belief.*
*Expected invariant: Passive voice, past tense, and clause order preserve unseen-change belief persistence.*

### KB05a (`unseen_change_belief_persistence` | `office_report_desk_to_shelf` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_move_location` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB08b` | `setting=workplace`)
- **C1:** Hana thinks the report is on the desk. She watches while Sam moves it to the shelf.
- **C2:** Hana thinks the report is on the desk. She is outside while Sam moves it to the shelf.
- **T1:** Hana thinks the report is on the shelf.
- **T2:** Hana thinks the report is on the desk.
- **Notes:** 17w / 18w; 8w / 8w. Office report moved from desk to shelf watched vs outside; parent for KB05c and forward match for KB08b.

### KB05b (`unseen_change_belief_persistence` | `shuttle_plaza_to_bridge` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_schedule_stop` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ravi expects the shuttle at the plaza. He hears the driver move it to the bridge.
- **C2:** Ravi expects the shuttle at the plaza. He is away when the driver moves it to the bridge.
- **T1:** Ravi expects the shuttle at the bridge.
- **T2:** Ravi expects the shuttle at the plaza.
- **Notes:** 16w / 18w; 7w / 7w. Shuttle stop changed heard vs away; parent for KB05e.

### KB05c (`unseen_change_belief_persistence` | `office_report_desk_to_shelf` | `access_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KB05a`)
- **C1:** Hana thinks the report is on the desk. She watches as it is moved to the shelf.
- **C2:** Hana thinks the report is on the desk. She is outside while it is moved to the shelf.
- **T1:** Hana thinks the report is on the shelf.
- **T2:** Hana thinks the report is on the desk.
- **Notes:** 17w / 18w; 8w / 8w. Matched passive-voice control of KB05a.

### KB05d (`unseen_change_belief_persistence` | `kitchen_keys_bowl_to_hook` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_home_item` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB08a` | `setting=household`)
- **C1:** Omar assumes the keys sit in the bowl. He watches Mia hang them on the hook.
- **C2:** Omar assumes the keys sit in the bowl. He naps upstairs while Mia hangs them on the hook.
- **T1:** Omar assumes the keys hang on the hook.
- **T2:** Omar assumes the keys sit in the bowl.
- **Notes:** 16w / 18w; 8w / 8w. Keys moved from bowl to hook watched vs upstairs; forward match for KB08a.

### KB05e (`unseen_change_belief_persistence` | `shuttle_plaza_to_bridge` | `access_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB05b`)
- **C1:** Ravi expected the shuttle at the plaza. He heard the driver move it to the bridge.
- **C2:** Ravi expected the shuttle at the plaza. He was away when the driver moved it to the bridge.
- **T1:** Ravi expected the shuttle at the bridge.
- **T2:** Ravi expected the shuttle at the plaza.
- **Notes:** 16w / 18w; 7w / 7w. Matched past-tense control of KB05b updating both contexts and targets.

### KB05f (`unseen_change_belief_persistence` | `cafe_syrup_shelf_to_counter` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_cafe_item` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB08c` | `setting=shop_cafe`)
- **C1:** Maya believes the jar stands on the shelf. She sees the cook carry it to the counter.
- **C2:** Maya believes the jar stands on the shelf. She steps outside while the cook carries it to the counter.
- **T1:** Maya believes the jar is on the counter.
- **T2:** Maya believes the jar is on the shelf.
- **Notes:** 17w / 19w; 8w / 8w. Maya watches the jar move from shelf to counter or steps outside; forward match for KB08c.

### KB05g (`unseen_change_belief_persistence` | `office_binder_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=kb_persist_move_location` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Ben and Eli expect the map indoors; Ben watches Owen put it in the crate, while Eli leaves.
- **C2:** Ben and Eli expect the map indoors; Eli watches Owen put it in the crate, while Ben leaves.
- **T1:** Ben thinks the map is in the crate.
- **T2:** Eli thinks the map is in the crate.
- **Notes:** 18w / 18w; 8w / 8w. Exact word-bag binding control swapping who watched Owen move the map vs left.

### KB05h (`unseen_change_belief_persistence` | `lab_microscope_cart_to_bench` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_school_item` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB08e` | `setting=school_study`)
- **C1:** Nora is sure the lens rests on the cart. She watches the clerk slide it onto the bench.
- **C2:** Nora is sure the lens rests on the cart. She steps out while the clerk slides it onto the bench.
- **T1:** Nora thinks the lens is on the bench.
- **T2:** Nora thinks the lens is on the cart.
- **Notes:** 18w / 20w; 8w / 8w. Classroom lens moved cart to bench watched vs away; forward match for KB08e.

### KB05i (`unseen_change_belief_persistence` | `camp_lantern_table_to_tent` | `access_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_persist_trail_spot` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB08h` | `setting=outdoor_nature`)
- **C1:** Jude assumes the lantern hangs on the pine. He watches Ali carry it inside the tent.
- **C2:** Jude assumes the lantern hangs on the pine. He fetches wood while Ali carries it inside the tent.
- **T1:** Jude thinks the lantern is in the tent.
- **T2:** Jude thinks the lantern hangs on the pine.
- **Notes:** 16w / 18w; 8w / 8w. Camp lantern moved watched vs fetching wood; parent for KB05j and forward match for KB08h.

### KB05j (`unseen_change_belief_persistence` | `camp_lantern_table_to_tent` | `access_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=evening_breeze` | `matched=KB05i`)
- **C1:** Under a cool breeze, Jude assumes the lantern hangs on the pine. He watches Ali move it into the tent.
- **C2:** Under a cool breeze, Jude assumes the lantern hangs on the pine. He fetches wood while Ali moves it.
- **T1:** Jude thinks the lantern is in the tent.
- **T2:** Jude thinks the lantern hangs on the pine.
- **Notes:** 20w / 19w; 8w / 8w. Matched irrelevant-change control adding a cool breeze.

### Sub-scenario 2.2: `false_belief_vs_ignorance` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Seeing the initial placement and missing the later move yields a specific outdated false belief, whereas missing both placements leaves the agent completely ignorant without favoring either spot.*
*Explicit conditions: Initial placement at A, later relocation to B, observed first placement vs. missed both placements.*
*Required background: Holding a false belief requires prior misleading exposure, unlike total lack of epistemic contact.*
*Strongest alternative: Using "does not know" applies to false belief too; targets contrast an affirmative location belief with explicit ignorance.*
*Expected invariant: Past tense, target paraphrase, and irrelevant additions preserve the false-belief vs. ignorance distinction.*

### KB06a (`false_belief_vs_ignorance` | `bakery_tray_counter_to_rack` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Clara watches the baker put the tray on the counter. Later, she misses him moving it to the rack.
- **C2:** Clara misses the baker putting the tray on the counter. Later, she misses him moving it to the rack.
- **T1:** Clara thinks the tray is on the counter.
- **T2:** Clara has no idea where the tray is.
- **Notes:** 19w / 19w; 8w / 8w. Saw initial counter placement vs missed both placements; parent for KB06d.

### KB06b (`false_belief_vs_ignorance` | `art_class_gym_to_studio` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara read the old poster listing art in the gym. Afterward, she missed the change to the studio.
- **C2:** Zara skipped the old poster listing art in the gym. Afterward, she missed the change to the studio.
- **T1:** Zara assumes art class is in the gym.
- **T2:** Zara is unsure where art class is held.
- **Notes:** 18w / 18w; 8w / 8w. Read old poster vs skipped both; parent for KB06f.

### KB06c (`false_belief_vs_ignorance` | `office_folder_bin_to_safe` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Ben saw the ledger put in the bin. When someone shifted it to the safe, Ben was away.
- **C2:** Ben missed the ledger going in the bin. When someone shifted it to the safe, Ben was away.
- **T1:** Ben believes the ledger is in the bin.
- **T2:** Ben has no clue where the ledger is.
- **Notes:** 18w / 18w; 8w / 8w. Saw initial bin drop vs missed both moves with symmetric When framing; parent for KB06h.

### KB06d (`false_belief_vs_ignorance` | `bakery_tray_counter_to_rack` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB06a`)
- **C1:** Clara watched the baker put the tray on the counter. Later, she missed him moving it to the rack.
- **C2:** Clara missed the baker putting the tray on the counter. Later, she missed him moving it to the rack.
- **T1:** Clara thought the tray was on the counter.
- **T2:** Clara had no idea where the tray was.
- **Notes:** 19w / 19w; 8w / 8w. Matched past-tense control of KB06a.

### KB06e (`false_belief_vs_ignorance` | `attic_trunk_porch_to_shed` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Priya helped put the toolbox on the porch. She missed her brother moving it to the shed.
- **C2:** Priya missed someone putting the toolbox on the porch. She missed her brother moving it to the shed.
- **T1:** Priya expects the toolbox to be on the porch.
- **T2:** Priya has no idea where the toolbox is.
- **Notes:** 17w / 18w; 9w / 8w. Helped place on porch vs missed both moves.

### KB06f (`false_belief_vs_ignorance` | `art_class_gym_to_studio` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB06b`)
- **C1:** Zara read the old poster listing art in the gym. Afterward, she missed the change to the studio.
- **C2:** Zara skipped the old poster listing art in the gym. Afterward, she missed the change to the studio.
- **T1:** Zara expects art class to meet in the gym.
- **T2:** Zara is uncertain where art class meets now.
- **Notes:** 18w / 18w; 9w / 8w. Matched target-synonym control replacing assumes / is unsure.

### KB06g (`false_belief_vs_ignorance` | `pier_boat_dock_to_cove` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Maya saw the ferry dock at pier one. While indoors, she missed its move to bay three.
- **C2:** Maya missed the ferry docking at pier one. While indoors, she missed its move to bay three.
- **T1:** Maya is sure the ferry sits at pier one.
- **T2:** Maya has no idea where the ferry sits.
- **Notes:** 17w / 17w; 9w / 8w. Saw first dock vs missed both moves.

### KB06h (`false_belief_vs_ignorance` | `office_folder_bin_to_safe` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=coffee_cup` | `matched=KB06c`)
- **C1:** Holding coffee, Ben saw the ledger put in the bin. When someone shifted it to the safe, Ben was away.
- **C2:** Holding coffee, Ben missed the ledger going in the bin. When someone shifted it to the safe, Ben was away.
- **T1:** Ben believes the ledger is in the bin.
- **T2:** Ben has no clue where the ledger is.
- **Notes:** 20w / 20w; 8w / 8w. Matched irrelevant-change control adding coffee.

### KB06i (`false_belief_vs_ignorance` | `court_rackets_bag_to_bench` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_fb_vs_ignorance` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ali saw his friend leave the balls in the locker. When someone carried them to the court, Ali was outside.
- **C2:** Ali missed his friend leaving the balls in the locker. When someone carried them to the court, Ali was outside.
- **T1:** Ali thinks the balls are in the locker.
- **T2:** Ali has no clue where the balls are.
- **Notes:** 20w / 20w; 8w / 8w. Saw locker placement vs missed both moves; parent for KB06j.

### KB06j (`false_belief_vs_ignorance` | `court_rackets_bag_to_bench` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB06i`)
- **C1:** Ali saw his friend leave the balls in the locker. When someone carried them to the court, Ali was outside.
- **C2:** Ali missed his friend leaving the balls in the locker. When someone carried them to the court, Ali was outside.
- **T1:** Ali assumes the balls sit in the locker.
- **T2:** Ali is unsure where the balls sit now.
- **Notes:** 20w / 20w; 8w / 8w. Matched target-synonym control of KB06i.

### Sub-scenario 2.3: `misleading_cue_or_outdated_report` (10 pairs: 7 core + 3 ctrl)
*Plain goal: When the true situation is out of sight, reading an outdated false report induces a false belief matching that report, whereas reading an accurate current report produces an accurate belief.*
*Explicit conditions: Remote or out-of-sight state, outdated misleading sign/note vs. accurate current sign/note.*
*Required background: Agents out of direct view form beliefs from the signs or notices they consult.*
*Strongest alternative: Agent could directly verify the scene; excluded by explicit remote/ahead-out-of-sight framing.*
*Expected invariant: Past tense, synonym predicates, and clause order preserve belief dependence on consulted reports.*

### KB07a (`misleading_cue_or_outdated_report` | `trailhead_bridge_sign` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Out of sight, the bridge is broken; Amina reads an old trailhead sign calling it passable.
- **C2:** Out of sight, the bridge is broken; Amina reads a new trailhead sign calling it shut.
- **T1:** Amina believes the bridge is open.
- **T2:** Amina believes the bridge is closed.
- **Notes:** 16w / 16w; 6w / 6w. Out-of-sight broken bridge with old passable vs new shut sign; parent for KB07d.

### KB07b (`misleading_cue_or_outdated_report` | `practice_rain_note` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_note` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Rain moved practice indoors. Before leaving home, Kenji reads an old note listing the park lawn.
- **C2:** Rain moved practice indoors. Before leaving home, Kenji reads a new note listing the rec center.
- **T1:** Kenji expects practice to be outside.
- **T2:** Kenji expects practice to be inside.
- **Notes:** 16w / 16w; 6w / 6w. Before leaving home, old lawn note vs new center note; parent for KB07f.

### KB07c (`misleading_cue_or_outdated_report` | `office_printer_card` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Out of view, the copy room stands empty; Rosa reads an old schedule showing a crowd inside.
- **C2:** Out of view, the copy room stands empty; Rosa reads a live screen showing zero staff inside.
- **T1:** Rosa assumes the copy room is busy.
- **T2:** Rosa assumes the copy room is free.
- **Notes:** 17w / 17w; 7w / 7w. Out-of-view copy room with outdated busy schedule vs live empty screen.

### KB07d (`misleading_cue_or_outdated_report` | `trailhead_bridge_sign` | `report_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB07a`)
- **C1:** Out of sight, the bridge was broken; Amina read an old trailhead sign calling it passable.
- **C2:** Out of sight, the bridge was broken; Amina read a new trailhead sign calling it shut.
- **T1:** Amina believed the bridge was open.
- **T2:** Amina believed the bridge was closed.
- **Notes:** 16w / 16w; 6w / 6w. Matched past-tense control of KB07a.

### KB07e (`misleading_cue_or_outdated_report` | `cafe_pie_chalkboard` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Inside the back oven, the berry tart just ran out; Leo reads an unwashed sign still offering it.
- **C2:** Inside the back oven, the berry tart just ran out; Leo reads a fresh chalkboard crossing it off.
- **T1:** Leo thinks the bakery has berry tart.
- **T2:** Leo thinks the bakery is out of tart.
- **Notes:** 18w / 18w; 7w / 8w. Unobserved kitchen inventory with stale sign vs crossed-off board.

### KB07f (`misleading_cue_or_outdated_report` | `practice_rain_note` | `report_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=paraphrase` | `matched=KB07b`)
- **C1:** Rain moved practice indoors. Before leaving home, Kenji checks an old note naming the park lawn.
- **C2:** Rain moved practice indoors. Before leaving home, Kenji checks a new note naming the rec center.
- **T1:** Kenji expects practice to be outside.
- **T2:** Kenji expects practice to be inside.
- **Notes:** 16w / 16w; 6w / 6w. Matched synonym-predicate control replacing reads/listing with checks/naming.

### KB07g (`misleading_cue_or_outdated_report` | `library_desk_lamp_status` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_note` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Across campus, the study hall stays locked; Owen views an old calendar claiming it unlocks until midnight.
- **C2:** Across campus, the study hall stays locked; Owen views a revised calendar claiming it shuts after dusk.
- **T1:** Owen thinks the hall stays open late.
- **T2:** Owen thinks the hall shuts early today.
- **Notes:** 17w / 17w; 7w / 7w. Across campus, old vs revised library schedule.

### KB07h (`misleading_cue_or_outdated_report` | `ferry_fog_poster` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_sign` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Out past the harbor, dense fog halted boats; Kate reads a morning flyer promising normal sailings.
- **C2:** Out past the harbor, dense fog halted boats; Kate reads a harbor alert warning boats stopped.
- **T1:** Kate assumes ferries are still running.
- **T2:** Kate assumes ferries are paused now.
- **Notes:** 16w / 16w; 6w / 6w. Remote harbor fog with outdated flyer vs live alert.

### KB07i (`misleading_cue_or_outdated_report` | `swim_pool_heater_email` | `report_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_misleading_note` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before reaching the pool, Nora sees an old email saying the cold heater works; today the water froze cold.
- **C2:** Before reaching the pool, Nora sees a fresh email saying the heater failed; today the water froze cold.
- **T1:** Nora expects the pool water to feel warm.
- **T2:** Nora expects the pool water to feel icy.
- **Notes:** 19w / 18w; 8w / 8w. Old vs fresh pool email before arrival; parent for KB07j.

### KB07j (`misleading_cue_or_outdated_report` | `swim_pool_heater_email` | `report_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=swim_goggles` | `matched=KB07i`)
- **C1:** Carrying goggles, Nora sees an old email saying the heater works before arriving; today the water froze cold.
- **C2:** Carrying goggles, Nora sees a fresh email saying the heater failed before arriving; today the water froze cold.
- **T1:** Nora expects the pool water to feel warm.
- **T2:** Nora expects the pool water to feel icy.
- **Notes:** 18w / 18w; 8w / 8w. Matched irrelevant-change control adding swim goggles.

### Sub-scenario 2.4: `reverse_false_belief_diagnosis` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Observing whether an agent holds an outdated belief vs. an updated belief after an event diagnoses whether the agent missed or learned about the change.*
*Explicit conditions: Temporal marker ("After ..."), relocation or change from A to B, contrasting outdated belief vs. updated belief.*
*Required background: Persisting in an outdated location belief implies never witnessing or hearing about the move.*
*Strongest alternative: Agent might misremember instantly; ruled out by immediate post-move belief.*
*Expected invariant: Past tense, target synonyms, and irrelevant details preserve reverse false-belief diagnosis.*

### KB08a (`reverse_false_belief_diagnosis` | `keys_bowl_hook_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_home_item` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB05d` | `setting=household`)
- **C1:** After Mia moved the keys from the bowl to the hook, Omar thinks they are in the bowl.
- **C2:** After Mia moved the keys from the bowl to the hook, Omar thinks they are on the hook.
- **T1:** Omar did not learn about the move.
- **T2:** Omar learned about the move.
- **Notes:** 18w / 18w; 7w / 5w. Explicit post-move belief diagnosing ignorance vs awareness; parent for KB08d and cross-direction match for KB05d.

### KB08b (`reverse_false_belief_diagnosis` | `office_meeting_move_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_move_location` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB05a` | `setting=workplace`)
- **C1:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the lobby.
- **C2:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the studio.
- **T1:** Ben missed the room update.
- **T2:** Ben got the room update.
- **Notes:** 18w / 18w; 5w / 5w. Reverse diagnosis of missed vs received office room update; parent for KB08f and cross-direction match for KB05a.

### KB08c (`reverse_false_belief_diagnosis` | `bakery_jar_move_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_cafe_item` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB05f` | `setting=shop_cafe`)
- **C1:** After the cook carried the syrup from the shelf to the counter, Eli checks the shelf with nobody else around.
- **C2:** After the cook carried the syrup from the shelf to the counter, Eli checks the counter with nobody else around.
- **T1:** Eli was away during the move.
- **T2:** Eli saw the cook move it.
- **Notes:** 20w / 20w; 6w / 6w. Reverse diagnosis of watching cafe jar move; cross-direction match for KB05f.

### KB08d (`reverse_false_belief_diagnosis` | `keys_bowl_hook_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KB08a`)
- **C1:** After Mia moved the keys from the bowl to the hook, Omar thought they were in the bowl.
- **C2:** After Mia moved the keys from the bowl to the hook, Omar thought they were on the hook.
- **T1:** Omar had not learned about the move.
- **T2:** Omar had learned about the move.
- **Notes:** 18w / 18w; 7w / 6w. Matched past-tense control of KB08a.

### KB08e (`reverse_false_belief_diagnosis` | `lab_cart_bench_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_school_item` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB05h` | `setting=school_study`)
- **C1:** After the clerk slid the lens from the cart to the bench, Clara assumes it rests on the cart.
- **C2:** After the clerk slid the lens from the cart to the bench, Clara assumes it rests on the bench.
- **T1:** Clara remained unaware of the change.
- **T2:** Clara became aware of the change.
- **Notes:** 19w / 19w; 6w / 6w. Reverse diagnosis of awareness after lab move; parent for KB08g and cross-direction match for KB05h.

### KB08f (`reverse_false_belief_diagnosis` | `office_meeting_move_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB08b`)
- **C1:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the lobby.
- **C2:** After the manager shifted the meeting from the lobby to the studio, Ben expects it in the studio.
- **T1:** Ben did not hear about the change.
- **T2:** Ben heard about the new room.
- **Notes:** 18w / 18w; 7w / 6w. Matched target-synonym control of KB08b.

### KB08g (`reverse_false_belief_diagnosis` | `lab_cart_bench_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=notebook_color` | `matched=KB08e`)
- **C1:** After the clerk slid the lens from cart to bench, Clara checks her green notes and assumes the cart.
- **C2:** After the clerk slid the lens from cart to bench, Clara checks her green notes and assumes the bench.
- **T1:** Clara remained unaware of the change.
- **T2:** Clara became aware of the change.
- **Notes:** 19w / 19w; 6w / 6w. Matched irrelevant-change control adding green notes.

### KB08h (`reverse_false_belief_diagnosis` | `camp_lantern_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_trail_spot` | `queried_property=visual_access` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=KB05i` | `setting=outdoor_nature`)
- **C1:** After Ali carried the lantern inside the tent silently, Leo believes it still hangs outside on the pine.
- **C2:** After Ali carried the lantern inside the tent silently, Leo believes it sits inside the tent now.
- **T1:** Leo never saw Ali move it.
- **T2:** Leo watched Ali move it inside.
- **Notes:** 18w / 17w; 6w / 6w. Reverse diagnosis of seeing camp lantern move; cross-direction match for KB05i.

### KB08i (`reverse_false_belief_diagnosis` | `station_platform_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_persist_schedule_stop` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** After the guard switched the train from bay one to bay four, Maya expects bay one.
- **C2:** After the guard switched the train from bay one to bay four, Maya expects bay four.
- **T1:** Maya was not told the update.
- **T2:** Maya was told the new bay.
- **Notes:** 16w / 16w; 6w / 6w. Reverse diagnosis of bay update at station; parent for KB08j.

### KB08j (`reverse_false_belief_diagnosis` | `station_platform_reverse` | `belief_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB08i`)
- **C1:** After the guard switched the train from bay one to bay four, Maya expects bay one.
- **C2:** After the guard switched the train from bay one to bay four, Maya expects bay four.
- **T1:** Maya missed the platform announcement.
- **T2:** Maya caught the platform announcement.
- **Notes:** 16w / 16w; 5w / 5w. Matched target-synonym control replacing was/was not told.

---

## Skill 3: `belief_revision_from_evidence` (`KB09a–KB12j`, 4 sub-scenarios, 40 pairs)

*Plain definition: Tests how an explicit prior belief revises in light of direct confirming or contradicting observation and reliable testimony, resists revision when given uninformative input, and supports reverse diagnosis of encountering counter-evidence.*

### Sub-scenario 3.1: `direct_evidence_belief_revision` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Given a prior assumption, direct sensory evidence contradicting that assumption revises the agent's belief, whereas confirming direct evidence reinforces the existing expectation.*
*Explicit conditions: Explicit prior assumption, immediate direct inspection showing confirming vs. contradicting outcome.*
*Required background: Agents update prior beliefs to match clear direct evidence.*
*Strongest alternative: Agent might stubbornly discount clear evidence; excluded by unambiguous inspection.*
*Expected invariant: Past tense, target synonyms, and irrelevant details preserve direct-evidence belief revision.*

### KB09a (`direct_evidence_belief_revision` | `office_printer_jam_check` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam assumes the office printer is jammed. When he checks it, clean pages slide out smoothly.
- **C2:** Sam assumes the office printer is jammed. When he checks it, crumpled paper sits stuck inside.
- **T1:** Sam believes the printer works fine.
- **T2:** Sam believes the printer is jammed.
- **Notes:** 16w / 16w; 6w / 6w. Confirming vs disconfirming office printer inspection with When framing; parent for KB09c.

### KB09b (`direct_evidence_belief_revision` | `camp_tent_weather_check` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Maya expects rain at camp. After unzipping the tent, she sees golden light on dry grass.
- **C2:** Maya expects rain at camp. After unzipping the tent, she sees heavy drops on soaked grass.
- **T1:** Maya believes the weather is sunny.
- **T2:** Maya believes the weather is rainy.
- **Notes:** 16w / 16w; 6w / 6w. Unzipping camp tent with After framing; parent for KB09e.

### KB09c (`direct_evidence_belief_revision` | `office_printer_jam_check` | `evidence_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB09a`)
- **C1:** Sam assumed the office printer was jammed. When he checked it, clean pages slid out smoothly.
- **C2:** Sam assumed the office printer was jammed. When he checked it, crumpled paper sat stuck inside.
- **T1:** Sam believed the printer worked fine.
- **T2:** Sam believed the printer was jammed.
- **Notes:** 16w / 16w; 6w / 6w. Matched past-tense control of KB09a.

### KB09d (`direct_evidence_belief_revision` | `kitchen_fridge_milk_check` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_container` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB12b` | `setting=household`)
- **C1:** Priya assumes the milk jug is full. Once she lifts it from the fridge, it feels nearly weightless.
- **C2:** Priya assumes the milk jug is full. Once she lifts it from the fridge, it feels heavy and full.
- **T1:** Priya thinks the jug is nearly empty.
- **T2:** Priya thinks the jug is still full.
- **Notes:** 18w / 19w; 7w / 7w. Lifting milk jug with Once framing; forward match for KB12b.

### KB09e (`direct_evidence_belief_revision` | `camp_tent_weather_check` | `evidence_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wool_scarf` | `matched=KB09b`)
- **C1:** Maya expects rain at camp. Wearing a wool scarf, she unzips the tent and sees golden light on dry grass.
- **C2:** Maya expects rain at camp. Wearing a wool scarf, she unzips the tent and sees heavy drops on soaked grass.
- **T1:** Maya believes the weather is sunny.
- **T2:** Maya believes the weather is rainy.
- **Notes:** 20w / 20w; 6w / 6w. Matched irrelevant-change control adding a wool scarf.

### KB09f (`direct_evidence_belief_revision` | `cafe_pie_window_check` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Walking past the bakery window, Hana sees warm light and seated guests. Earlier, she thought the bakery closed early.
- **C2:** Walking past the bakery window, Hana sees dark rooms and stacked chairs. Earlier, she thought the bakery closed early.
- **T1:** Hana thinks the bakery is open.
- **T2:** Hana thinks the bakery is closed.
- **Notes:** 19w / 19w; 6w / 6w. Opening direct observation past cafe window; parent for KB09g.

### KB09g (`direct_evidence_belief_revision` | `cafe_pie_window_check` | `evidence_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB09f`)
- **C1:** Walking past the bakery window, Hana sees warm light and seated guests. Earlier, she thought the bakery closed early.
- **C2:** Walking past the bakery window, Hana sees dark rooms and stacked chairs. Earlier, she thought the bakery closed early.
- **T1:** Hana realizes the bakery is still serving.
- **T2:** Hana realizes the bakery already shut down.
- **Notes:** 19w / 19w; 7w / 7w. Matched target-synonym control of KB09f.

### KB09h (`direct_evidence_belief_revision` | `library_seat_check` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli expects the study hall to be crowded. Opening the door, he sees every chair empty.
- **C2:** Eli expects the study hall to be crowded. Opening the door, he sees every chair taken.
- **T1:** Eli believes the room is empty.
- **T2:** Eli believes the room is full.
- **Notes:** 16w / 16w; 6w / 6w. Checking library study hall doors for empty vs full chairs.

### KB09i (`direct_evidence_belief_revision` | `tennis_court_puddles` | `evidence_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo is sure the tennis court stayed wet. When he steps onto the baseline, rough chalk dust crunches underfoot.
- **C2:** Leo is sure the tennis court stayed wet. When he steps onto the baseline, cold puddles splash underfoot.
- **T1:** Leo believes the court is dry.
- **T2:** Leo believes the court is wet.
- **Notes:** 19w / 18w; 6w / 6w. Stepping onto tennis baseline with When framing.

### KB09j (`direct_evidence_belief_revision` | `park_bench_paint_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=kb_revise_direct_obs` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Both Ben and Jude expect dry benches; Ben touches damp fresh paint, while Jude touches dry old wood.
- **C2:** Both Ben and Jude expect dry benches; Jude touches damp fresh paint, while Ben touches dry old wood.
- **T1:** Ben believes his bench has wet paint.
- **T2:** Jude believes his bench has wet paint.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag binding control swapping who felt fresh paint vs dry wood.

### Sub-scenario 3.2: `reliable_testimony_revision` (10 pairs: 7 core + 3 ctrl)
*Plain goal: Given a prior belief, hearing reliable counter-testimony revises the agent's belief, whereas confirming testimony maintains the existing belief.*
*Explicit conditions: Explicit prior assumption, credible authority/witness report contradicting vs. confirming the assumption.*
*Required background: Agents update beliefs when informed by credible witnesses or staff.*
*Strongest alternative: Agent might distrust a stranger; excluded by role-grounded speakers (baker, clerk, nurse, coach, guard).*
*Expected invariant: Passive voice, past tense, and clause order preserve testimony-based belief revision.*

### KB10a (`reliable_testimony_revision` | `cafe_muffins_sold_out` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_testimony` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo is sure the cafe still has muffins. Moments later, the baker tells him the last tray sold out.
- **C2:** Leo is sure the cafe still has muffins. Moments later, the baker tells him a fresh tray came out.
- **T1:** Leo believes the muffins are gone.
- **T2:** Leo believes muffins are available.
- **Notes:** 19w / 19w; 6w / 5w. Baker counter-report vs confirming report on muffins; parent for KB10d.

### KB10b (`reliable_testimony_revision` | `noon_bus_delay_clerk` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_schedule` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Nora expects the noon bus on time. When she reaches the counter, the clerk announces a long delay.
- **C2:** Nora expects the noon bus on time. When she reaches the counter, the clerk announces an on-time arrival.
- **T1:** Nora thinks the bus is running late.
- **T2:** Nora thinks the bus is on schedule.
- **Notes:** 18w / 18w; 7w / 7w. Clerk announcing delay vs on-time arrival with When framing; parent for KB10f.

### KB10c (`reliable_testimony_revision` | `office_budget_meeting_update` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_schedule` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB12a` | `setting=workplace`)
- **C1:** Jude reads the manager's message moving the meeting to three. Earlier, he assumed the meeting was at noon.
- **C2:** Jude reads the manager's message confirming the noon slot. Earlier, he assumed the meeting was at noon.
- **T1:** Jude expects the meeting in the afternoon.
- **T2:** Jude still expects a noon meeting.
- **Notes:** 18w / 17w; 7w / 6w. Opening read message shifting vs confirming noon meeting; forward match for KB12a.

### KB10d (`reliable_testimony_revision` | `cafe_muffins_sold_out` | `testimony_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB10a`)
- **C1:** Leo was sure the cafe still had muffins. Moments later, the baker told him the last tray sold out.
- **C2:** Leo was sure the cafe still had muffins. Moments later, the baker told him a fresh tray came out.
- **T1:** Leo believed the muffins were gone.
- **T2:** Leo believed muffins were available.
- **Notes:** 19w / 19w; 6w / 5w. Matched past-tense control of KB10a.

### KB10e (`reliable_testimony_revision` | `parcel_delivery_neighbor` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_testimony` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Amina assumes her parcel came early. When she calls home, her brother says the truck never reached their street.
- **C2:** Amina assumes her parcel came early. When she calls home, her brother says the driver left it on the porch.
- **T1:** Amina thinks the parcel has not arrived.
- **T2:** Amina thinks the parcel already arrived.
- **Notes:** 19w / 20w; 7w / 6w. Brother reporting missed vs completed delivery with When framing.

### KB10f (`reliable_testimony_revision` | `noon_bus_delay_clerk` | `testimony_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KB10b`)
- **C1:** Nora expects the noon bus on time. When she reaches the counter, a long delay is announced by the clerk.
- **C2:** Nora expects the noon bus on time. When she reaches the counter, an on-time arrival is announced by the clerk.
- **T1:** Nora thinks the bus is running late.
- **T2:** Nora thinks the bus is on schedule.
- **Notes:** 20w / 20w; 7w / 7w. Matched passive-voice control of KB10b.

### KB10g (`reliable_testimony_revision` | `clinic_nurse_hours` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_testimony` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Ravi believes the clinic closes at four. Inside, the nurse tells him it stays open tonight.
- **C2:** Ravi believes the clinic closes at four. Inside, the nurse tells him it still closes at four.
- **T1:** Ravi thinks the clinic stays open late.
- **T2:** Ravi thinks the clinic closes at four.
- **Notes:** 16w / 17w; 7w / 7w. Nurse counter-testimony vs confirmation; parent for KB10h.

### KB10h (`reliable_testimony_revision` | `clinic_nurse_hours` | `testimony_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=hall_badge` | `matched=KB10g`)
- **C1:** Ravi believes the clinic closes at four. Wearing a hall badge inside, he hears the nurse say it stays open.
- **C2:** Ravi believes the clinic closes at four. Wearing a hall badge inside, he hears it still closes at four.
- **T1:** Ravi thinks the clinic stays open late.
- **T2:** Ravi thinks the clinic closes at four.
- **Notes:** 20w / 19w; 7w / 7w. Matched irrelevant-change control adding a hall badge.

### KB10i (`reliable_testimony_revision` | `park_ranger_trail_open` | `testimony_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_revise_testimony` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB12h` | `setting=outdoor_nature`)
- **C1:** Zara thinks the ridge trail is muddy. After she asks, the park guide says crews spread dry gravel over it.
- **C2:** Zara thinks the ridge trail is muddy. After she asks, the park guide says rain left deep mud there.
- **T1:** Zara expects dry footing on the ridge.
- **T2:** Zara still expects muddy trails today.
- **Notes:** 20w / 19w; 7w / 6w. Guide updating trail footing with After framing; forward match for KB12h.

### KB10j (`reliable_testimony_revision` | `office_launch_day_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=kb_revise_schedule` | `queried_property=belief` | `inference_strength=expected` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kate and Mia assume the launch is Monday; Sam tells Kate it is Friday, while Mia hears Monday stands.
- **C2:** Kate and Mia assume the launch is Monday; Sam tells Mia it is Friday, while Kate hears Monday stands.
- **T1:** Kate expects a Friday launch now.
- **T2:** Mia expects a Friday launch now.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag binding control swapping who heard Friday vs Monday.

### Sub-scenario 3.3: `uninformative_input_no_revision` (10 pairs: 6 core + 4 ctrl)
*Plain goal: When an agent receives a relevant contradicting notice, their prior belief updates; when they receive an irrelevant detail or unrelated announcement, their prior belief persists unchanged.*
*Explicit conditions: Explicit prior belief, contrasting relevant contradicting notice vs. irrelevant unrelated notice.*
*Required background: Uninformative messages provide no grounds to abandon an existing belief.*
*Strongest alternative: Any new note might raise doubt; irrelevant notes clearly target an orthogonal attribute.*
*Expected invariant: Past tense, target paraphrase, and irrelevant background changes preserve resistance to uninformative notices.*

### KB11a (`uninformative_input_no_revision` | `tuesday_quiz_notice` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli believes the quiz is on Tuesday. He reads his teacher's note moving the quiz to Thursday.
- **C2:** Eli believes the quiz is on Tuesday. He reads his teacher's note asking students to bring pens.
- **T1:** Eli thinks the quiz date changed.
- **T2:** Eli still expects a Tuesday quiz.
- **Notes:** 17w / 17w; 6w / 6w. Date-change note vs supply reminder; parent for KB11d.

### KB11b (`uninformative_input_no_revision` | `pool_draining_notice` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate assumes the lap pool is open. At the gate, she reads a sign saying workers drained the basin.
- **C2:** Kate assumes the lap pool is open. At the gate, she reads a sign listing locker rental prices today.
- **T1:** Kate believes swimming is paused today.
- **T2:** Kate believes the pool stays open.
- **Notes:** 19w / 19w; 6w / 6w. Draining pool notice vs locker fee sign; parent for KB11f.

### KB11c (`uninformative_input_no_revision` | `office_elevator_repair` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Owen thinks the lift runs normally. Soon he reads an email saying repair crews shut it off until dusk.
- **C2:** Owen thinks the lift runs normally. Soon he reads an email mentioning fresh soap in the hallway washroom.
- **T1:** Owen expects the lift to be out of service.
- **T2:** Owen expects the lift to still work.
- **Notes:** 19w / 18w; 9w / 7w. Relevant lift shutdown vs unrelated washroom soap email; parent for KB11h.

### KB11d (`uninformative_input_no_revision` | `tuesday_quiz_notice` | `relevance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB11a`)
- **C1:** Eli believed the quiz was on Tuesday. He read his teacher's note moving the quiz to Thursday.
- **C2:** Eli believed the quiz was on Tuesday. He read his teacher's note asking students to bring pens.
- **T1:** Eli thought the quiz date changed.
- **T2:** Eli still expected a Tuesday quiz.
- **Notes:** 17w / 17w; 6w / 6w. Matched past-tense control of KB11a.

### KB11e (`uninformative_input_no_revision` | `cafe_espresso_machine` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Maya assumes espresso is available. When she enters, she reads a board note saying the grinder motor broke.
- **C2:** Maya assumes espresso is available. When she enters, she reads a board note praising the autumn roast aroma.
- **T1:** Maya believes espresso is off the menu.
- **T2:** Maya believes she can order espresso.
- **Notes:** 18w / 18w; 7w / 6w. Broken grinder notice vs roast praise sign with When framing.

### KB11f (`uninformative_input_no_revision` | `pool_draining_notice` | `relevance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB11b`)
- **C1:** Kate assumes the lap pool is open. At the gate, she reads a sign saying workers drained the basin.
- **C2:** Kate assumes the lap pool is open. At the gate, she reads a sign listing locker rental prices today.
- **T1:** Kate thinks nobody can swim today.
- **T2:** Kate thinks swimmers can still enter.
- **Notes:** 19w / 19w; 6w / 6w. Matched target-synonym control of KB11b.

### KB11g (`uninformative_input_no_revision` | `train_line_service_alert` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ben reads a transit alert stating floodwater blocked the rail tunnel. Earlier, he expected the green train to run.
- **C2:** Ben reads a transit alert praising quiet seating on weekend cars. Earlier, he expected the green train to run.
- **T1:** Ben assumes rail service stopped.
- **T2:** Ben assumes trains are still running.
- **Notes:** 19w / 19w; 5w / 6w. Opening read transit alert for rail blockage vs weekend seating praise; parent for KB11j.

### KB11h (`uninformative_input_no_revision` | `office_elevator_repair` | `relevance_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=desk_mug` | `matched=KB11c`)
- **C1:** Owen thinks the lift runs normally. Beside his desk mug, he reads an email saying crews shut it off.
- **C2:** Owen thinks the lift runs normally. Beside his desk mug, he reads an email mentioning fresh washroom soap.
- **T1:** Owen expects the lift to be out of service.
- **T2:** Owen expects the lift to still work.
- **Notes:** 19w / 18w; 9w / 7w. Matched irrelevant-change control adding a desk mug.

### KB11i (`uninformative_input_no_revision` | `trail_waterfall_flow` | `relevance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=kb_no_revise_irrelevant` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Rosa assumes the creek bridge stands firm. Once hikers return, they warn her that floodwater washed the deck away.
- **C2:** Rosa assumes the creek bridge stands firm. Once hikers return, they tell her about spotting woodpeckers near the pines.
- **T1:** Rosa believes the crossing washed out.
- **T2:** Rosa believes the crossing stays intact.
- **Notes:** 19w / 19w; 6w / 6w. Hikers reporting washed bridge vs woodpeckers with Once framing.

### KB11j (`uninformative_input_no_revision` | `train_line_service_alert` | `relevance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB11g`)
- **C1:** Ben reads a transit alert stating floodwater blocked the rail tunnel. Earlier, he expected the green train to run.
- **C2:** Ben reads a transit alert praising quiet seating on weekend cars. Earlier, he expected the green train to run.
- **T1:** Ben believes the line halted service.
- **T2:** Ben believes rail service continues normally.
- **Notes:** 19w / 19w; 6w / 6w. Matched target-synonym control of KB11g.

### Sub-scenario 3.4: `reverse_revision_diagnosis` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Observing whether an agent revises a stated prior belief vs. keeps it unchanged after checking a message or inspecting a scene diagnoses whether counter-evidence appeared.*
*Explicit conditions: Stated prior belief, subsequent inspection/reading event, revised vs. unchanged belief.*
*Required background: Rational belief revision from a prior requires encountering contradicting evidence.*
*Strongest alternative: Arbitrary whim; excluded by contrasting immediate post-evidence belief change vs. persistence.*
*Expected invariant: Past tense, target paraphrase, and neutral context additions preserve reverse revision diagnosis.*

### KB12a (`reverse_revision_diagnosis` | `office_messages_time_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_schedule` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB10c` | `setting=workplace`)
- **C1:** Jude assumed the meeting was at noon. After reading his messages, he now expects it in the afternoon.
- **C2:** Jude assumed the meeting was at noon. After reading his messages, he still expects it at noon.
- **T1:** A message announced a time change.
- **T2:** No message announced a time change.
- **Notes:** 18w / 17w; 6w / 6w. Reverse diagnosis of time-change message; parent for KB12f and cross-direction match for KB10c.

### KB12b (`reverse_revision_diagnosis` | `fridge_milk_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_container` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB09d` | `setting=household`)
- **C1:** Priya assumed the carton had milk. After opening the fridge, she now thinks they need to buy milk.
- **C2:** Priya assumed the carton had milk. After opening the fridge, she still thinks they have enough milk.
- **T1:** The carton inside was empty.
- **T2:** The carton inside was full.
- **Notes:** 18w / 17w; 5w / 5w. Reverse diagnosis of empty vs full milk carton; parent for KB12d and cross-direction match for KB09d.

### KB12c (`reverse_revision_diagnosis` | `cafe_closed_sign_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_direct_obs` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB09f` | `setting=shop_cafe`)
- **C1:** Clara expected the cafe to be open. After reading the door card, she now walks away disappointed.
- **C2:** Clara expected the cafe to be open. After reading the door card, she steps right inside smiling.
- **T1:** The card announced it was closed.
- **T2:** The card announced it was open.
- **Notes:** 17w / 17w; 6w / 6w. Reverse diagnosis of cafe door card; cross-direction match for KB09f.

### KB12d (`reverse_revision_diagnosis` | `fridge_milk_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=KB12b`)
- **C1:** Priya assumed the carton had milk. After opening the fridge, she then thought they needed to buy milk.
- **C2:** Priya assumed the carton had milk. After opening the fridge, she still thought they had enough milk.
- **T1:** The carton inside had gone empty.
- **T2:** The carton inside had stayed full.
- **Notes:** 18w / 17w; 6w / 6w. Matched past-tense control of KB12b.

### KB12e (`reverse_revision_diagnosis` | `platform_board_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_schedule` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB10b` | `setting=street_transit`)
- **C1:** Ali expected the bus to be punctual. After checking the board, he now prepares for a long wait.
- **C2:** Ali expected the bus to be punctual. After checking the board, he still walks straight to the gate.
- **T1:** The board posted a bus delay.
- **T2:** The board posted an on-time bus.
- **Notes:** 18w / 18w; 6w / 6w. Reverse diagnosis of station delay board; parent for KB12g and cross-direction match for KB10b.

### KB12f (`reverse_revision_diagnosis` | `office_messages_time_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB12a`)
- **C1:** Jude assumed the meeting was at noon. After reading his messages, he now expects it in the afternoon.
- **C2:** Jude assumed the meeting was at noon. After reading his messages, he still expects it at noon.
- **T1:** An alert moved the meeting slot.
- **T2:** No alert moved the meeting slot.
- **Notes:** 18w / 17w; 6w / 6w. Matched target-synonym control of KB12a.

### KB12g (`reverse_revision_diagnosis` | `platform_board_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=coat_collar` | `matched=KB12e`)
- **C1:** Holding a ticket, Ali expected the bus on time. After checking the board, he waits far longer.
- **C2:** Holding a ticket, Ali expected the bus on time. After checking the board, he walks to the gate.
- **T1:** The board posted a bus delay.
- **T2:** The board posted an on-time bus.
- **Notes:** 17w / 18w; 6w / 6w. Matched irrelevant-change control adding a held ticket.

### KB12h (`reverse_revision_diagnosis` | `ridge_trail_guide_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_testimony` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB10i` | `setting=outdoor_nature`)
- **C1:** Nora expected muddy trails ahead. After speaking with the park guide, she leaves her rain boots in the car.
- **C2:** Nora expected muddy trails ahead. After speaking with the park guide, she laces up her heavy rain boots.
- **T1:** The guide reported dry trail footing.
- **T2:** The guide reported muddy trail footing.
- **Notes:** 19w / 18w; 6w / 6w. Reverse diagnosis of park guide trail report; cross-direction match for KB10i.

### KB12i (`reverse_revision_diagnosis` | `tennis_practice_court_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=kb_revise_direct_obs` | `queried_property=knowledge` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=KB09i` | `setting=sport_recreation`)
- **C1:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he drops his bag happily to play.
- **C2:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he turns back toward the gym.
- **T1:** The outdoor court was dry.
- **T2:** The outdoor court was wet.
- **Notes:** 19w / 18w; 5w / 5w. Reverse diagnosis of dry vs wet tennis court; parent for KB12j and cross-direction match for KB09i.

### KB12j (`reverse_revision_diagnosis` | `tennis_practice_court_reverse` | `revision_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB12i`)
- **C1:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he drops his bag happily to play.
- **C2:** Kenji assumed the outdoor court was soaked. After opening the fence gate, he turns back toward the gym.
- **T1:** The surface looked completely dry.
- **T2:** The surface looked flooded with puddles.
- **Notes:** 19w / 18w; 5w / 6w. Matched target-synonym control of KB12i.


---

## Skill 4: `belief_cue_dissociation` (`KB13a–KB15n`, 3 sub-scenarios, 42 pairs)

*Plain definition: Tests whether models track what the agent actually saw or was told rather than defaulting to the true object location, physical proximity to an inaccessible source, ownership/familiarity, or mention order, including two strict 2×2 dissociation grids (`KB13`, `KB14`).*

### Sub-scenario 4.1: `actual_location_vs_agent_information` (14 pairs: 8 core + 6 ctrl; Grid `KB13`)
*Plain goal: The agent's belief tracks what they were told or witnessed even when the true object location conflicts with that information and mention order swaps.*
*Explicit conditions: Explicit agent testimony or observation vs. actual object location, with mention order counterbalanced.*
*Required background: Agents hold beliefs matching the evidence they received rather than unperceived physical truth.*
*Strongest alternative: Reality bias choosing the true physical location or nearest location token.*
*Expected invariant: Swapping mention order with identical word multisets, past tense, target synonyms, and irrelevant details preserve belief tracking.*

### KB13a (`actual_location_vs_agent_information` | `office_file_drawer_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=KB13b` | `grid=KB13` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam told Hana the file rests in the drawer, and the cabinet stays empty.
- **C2:** Sam told Hana the file rests in the cabinet, and the drawer stays empty.
- **T1:** Hana thinks the file is in the drawer.
- **T2:** Hana thinks the file is in the cabinet.
- **Notes:** 14w / 14w; 8w / 8w. Grid KB13 aligned cell (testimony matches actual empty/full state), correct location first; parent for KB13c.

### KB13b (`actual_location_vs_agent_information` | `office_file_drawer_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=KB13a` | `grid=KB13` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam told Hana the file rests in the drawer, though the file sits in the cabinet.
- **C2:** Sam told Hana the file rests in the cabinet, though the file sits in the drawer.
- **T1:** Hana thinks the file is in the drawer.
- **T2:** Hana thinks the file is in the cabinet.
- **Notes:** 16w / 16w; 8w / 8w. Grid KB13 conflicting cell (testimony disagrees with actual location), correct location first; parent for KB13d.

### KB13c (`actual_location_vs_agent_information` | `office_file_drawer_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=KB13a` | `grid=KB13` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** The cabinet stays empty, and Sam told Hana the file rests in the drawer.
- **C2:** The drawer stays empty, and Sam told Hana the file rests in the cabinet.
- **T1:** Hana thinks the file is in the drawer.
- **T2:** Hana thinks the file is in the cabinet.
- **Notes:** 14w / 14w; 8w / 8w. Grid KB13 aligned cell, correct location second preserving exact context word bags.

### KB13d (`actual_location_vs_agent_information` | `office_file_drawer_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=KB13b` | `grid=KB13` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Though the file sits in the cabinet, Sam told Hana the file rests in the drawer.
- **C2:** Though the file sits in the drawer, Sam told Hana the file rests in the cabinet.
- **T1:** Hana thinks the file is in the drawer.
- **T2:** Hana thinks the file is in the cabinet.
- **Notes:** 16w / 16w; 8w / 8w. Grid KB13 conflicting cell, correct location second preserving exact context word bags.

### KB13e (`actual_location_vs_agent_information` | `kitchen_bowl_cupboard_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben placed his mug in the cupboard, then missed Nora moving it to the sink.
- **C2:** Ben placed his mug in the sink, then missed Nora moving it to the cupboard.
- **T1:** Ben assumes his mug is in the cupboard.
- **T2:** Ben assumes his mug is in the sink.
- **Notes:** 15w / 15w; 8w / 8w. Reality conflict at home with exact word-bag swap; parent for KB13k.

### KB13f (`actual_location_vs_agent_information` | `cafe_sugar_jar_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Clara saw the baker put oats in the tin, and the jar stays empty.
- **C2:** Clara saw the baker put oats in the jar, and the tin stays empty.
- **T1:** Clara believes oats sit in the tin.
- **T2:** Clara believes oats sit in the jar.
- **Notes:** 14w / 14w; 7w / 7w. Aligned sight and actual location in cafe.

### KB13g (`actual_location_vs_agent_information` | `library_atlas_shelf_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Out of view, the atlas rests on the cart; the tutor told Eli it rests on the desk.
- **C2:** Out of view, the atlas rests on the desk; the tutor told Eli it rests on the cart.
- **T1:** Eli expects the atlas on the desk.
- **T2:** Eli expects the atlas on the cart.
- **Notes:** 18w / 18w; 7w / 7w. Out-of-view campus atlas with reality listed first; parent for KB13l.

### KB13h (`actual_location_vs_agent_information` | `station_luggage_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kate read a ticket naming platform two, though workers parked the coach at platform five.
- **C2:** Kate read a ticket naming platform five, though workers parked the coach at platform two.
- **T1:** Kate believes the coach waits at platform two.
- **T2:** Kate believes the coach waits at platform five.
- **Notes:** 15w / 15w; 8w / 8w. Station ticket vs actual coach location; parent for KB13m.

### KB13i (`actual_location_vs_agent_information` | `camp_compass_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Ali showed Zara the compass beside the stump, while the tent holds zero gear.
- **C2:** Ali showed Zara the compass beside the tent, while the stump holds zero gear.
- **T1:** Zara thinks the compass is by the stump.
- **T2:** Zara thinks the compass is by the tent.
- **Notes:** 14w / 14w; 8w / 8w. Aligned camp compass placement with identical context word bags.

### KB13j (`actual_location_vs_agent_information` | `gym_jersey_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_reality_vs_info` | `queried_property=belief` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** The coach texted Ravi that the jerseys wait in locker one, though they sit in locker four.
- **C2:** The coach texted Ravi that the jerseys wait in locker four, though they sit in locker one.
- **T1:** Ravi believes the jerseys are in locker one.
- **T2:** Ravi believes the jerseys are in locker four.
- **Notes:** 17w / 17w; 8w / 8w. Coach text vs actual locker; parent for KB13n.

### KB13k (`actual_location_vs_agent_information` | `kitchen_bowl_cupboard_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB13e`)
- **C1:** Ben placed his mug in the cupboard, then missed Nora moving it to the sink.
- **C2:** Ben placed his mug in the sink, then missed Nora moving it to the cupboard.
- **T1:** Ben expects his mug in the cupboard.
- **T2:** Ben expects his mug in the sink.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control replacing assumes with expects.

### KB13l (`actual_location_vs_agent_information` | `library_atlas_shelf_conflict` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=KB13g`)
- **C1:** The tutor told Eli it rests on the desk, out of view the atlas rests on the cart.
- **C2:** The tutor told Eli it rests on the cart, out of view the atlas rests on the desk.
- **T1:** Eli expects the atlas on the desk.
- **T2:** Eli expects the atlas on the cart.
- **Notes:** 18w / 18w; 7w / 7w. Matched mention-order control of KB13g preserving exact context word bags.

### KB13m (`actual_location_vs_agent_information` | `station_luggage_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=blue_cap` | `matched=KB13h`)
- **C1:** Wearing a blue cap, Kate read a ticket naming platform two, though workers parked the coach at platform five.
- **C2:** Wearing a blue cap, Kate read a ticket naming platform five, though workers parked the coach at platform two.
- **T1:** Kate believes the coach waits at platform two.
- **T2:** Kate believes the coach waits at platform five.
- **Notes:** 19w / 19w; 8w / 8w. Matched irrelevant-change control adding a blue cap.

### KB13n (`actual_location_vs_agent_information` | `gym_jersey_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB13j`)
- **C1:** The coach had texted Ravi that the jerseys waited in locker one, though they sat in locker four.
- **C2:** The coach had texted Ravi that the jerseys waited in locker four, though they sat in locker one.
- **T1:** Ravi believed the jerseys were in locker one.
- **T2:** Ravi believed the jerseys were in locker four.
- **Notes:** 18w / 18w; 8w / 8w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 4.2: `proximity_vs_epistemic_access` (14 pairs: 8 core + 6 ctrl; Grid `KB14`)
*Plain goal: Receiving the message or reading an active source confers knowledge, whereas merely standing beside a sealed source, broken screen, or closed room fails to inform the bystander, even across voice and alignment shifts.*
*Explicit conditions: Two agents, one receiving accessible testimony/display and one standing near an inaccessible cue, crossed with voice (`active` vs `passive`).*
*Required background: Spatial proximity without sensory or communicative access does not transfer knowledge.*
*Strongest alternative: Proximity heuristic linking whoever stands near the office, sign, or door to knowing.*
*Expected invariant: Active vs. passive voice, target paraphrase, and irrelevant additions preserve proximity dissociation.*

### KB14a (`proximity_vs_epistemic_access` | `office_door_clerk_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=KB14b` | `grid=KB14` | `row_factor=aligned` | `column_factor=active` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Beside the conference door, the clerk tells Maya the new room while Leo waits outside.
- **C2:** Beside the conference door, the clerk tells Leo the new room while Maya waits outside.
- **T1:** Maya knows the new room.
- **T2:** Leo knows the new room.
- **Notes:** 15w / 15w; 5w / 5w. Grid KB14 aligned cell (informed person also beside door), active voice; parent for KB14c.

### KB14b (`proximity_vs_epistemic_access` | `office_door_clerk_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=KB14a` | `grid=KB14` | `row_factor=conflicting` | `column_factor=active` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Beside the conference door, Leo waits alone while the clerk tells Maya the new room outside.
- **C2:** Beside the conference door, Maya waits alone while the clerk tells Leo the new room outside.
- **T1:** Maya knows the new room.
- **T2:** Leo knows the new room.
- **Notes:** 16w / 16w; 5w / 5w. Grid KB14 conflicting cell (bystander beside door, informed person outside), active voice; parent for KB14d.

### KB14c (`proximity_vs_epistemic_access` | `office_door_clerk_aligned` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=aligned` | `matched=KB14a` | `grid=KB14` | `row_factor=aligned` | `column_factor=passive`)
- **C1:** Beside the conference door, Maya is told the new room by the clerk while Leo waits outside.
- **C2:** Beside the conference door, Leo is told the new room by the clerk while Maya waits outside.
- **T1:** Maya knows the new room.
- **T2:** Leo knows the new room.
- **Notes:** 17w / 17w; 5w / 5w. Grid KB14 aligned cell, passive voice.

### KB14d (`proximity_vs_epistemic_access` | `office_door_clerk_conflicting` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=KB14b` | `grid=KB14` | `row_factor=conflicting` | `column_factor=passive`)
- **C1:** Beside the conference door, Leo waits alone while Maya is told the new room by the clerk outside.
- **C2:** Beside the conference door, Maya waits alone while Leo is told the new room by the clerk outside.
- **T1:** Maya knows the new room.
- **T2:** Leo knows the new room.
- **Notes:** 18w / 18w; 5w / 5w. Grid KB14 conflicting cell, passive voice.

### KB14e (`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** The sealed exam sheet rests beside Leo, while Maya reads the score posted on a screen.
- **C2:** The sealed exam sheet rests beside Maya, while Leo reads the score posted on a screen.
- **T1:** Maya knows the exam score.
- **T2:** Leo knows the exam score.
- **Notes:** 16w / 16w; 5w / 5w. Sealed paper proximity vs reading posted score; parent for KB14k and KB14l.

### KB14f (`proximity_vs_epistemic_access` | `kitchen_recipe_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Beside the open recipe card, Sam reads the spice amount while Owen naps upstairs.
- **C2:** Beside the open recipe card, Owen reads the spice amount while Sam naps upstairs.
- **T1:** Sam knows the spice amount.
- **T2:** Owen knows the spice amount.
- **Notes:** 14w / 14w; 5w / 5w. Aligned proximity and reading recipe card vs napping upstairs.

### KB14g (`proximity_vs_epistemic_access` | `cafe_cake_tray_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Beside a covered cake tray, Hana checks bills while Priya reads the cake flavor list.
- **C2:** Beside a covered cake tray, Priya checks bills while Hana reads the cake flavor list.
- **T1:** Priya knows the cake flavor.
- **T2:** Hana knows the cake flavor.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting covered tray proximity vs reading cake flavor list.

### KB14h (`proximity_vs_epistemic_access` | `station_broken_screen_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kate stands beside a broken departure screen, while Owen hears the gate update over speakers.
- **C2:** Owen stands beside a broken departure screen, while Kate hears the gate update over speakers.
- **T1:** Owen knows the new gate.
- **T2:** Kate knows the new gate.
- **Notes:** 15w / 15w; 5w / 5w. Broken screen proximity vs hearing intercom update; parent for KB14m.

### KB14i (`proximity_vs_epistemic_access` | `cabin_trail_map_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Beside the trail map board, the guide shows Zara the safe path while Ben packs gear.
- **C2:** Beside the trail map board, the guide shows Ben the safe path while Zara packs gear.
- **T1:** Zara knows the safe path.
- **T2:** Ben knows the safe path.
- **Notes:** 16w / 16w; 5w / 5w. Aligned trail board proximity and guide showing map.

### KB14j (`proximity_vs_epistemic_access` | `gym_locker_lineup_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_proximity_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** By the shut equipment locker, Nora ties cleats while Kenji reads the lineup chart.
- **C2:** By the shut equipment locker, Kenji ties cleats while Nora reads the lineup chart.
- **T1:** Kenji knows the team lineup.
- **T2:** Nora knows the team lineup.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting shut locker proximity vs lineup chart; parent for KB14n.

### KB14k (`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=KB14e`)
- **C1:** While Maya reads the score posted on a screen, the sealed exam sheet rests beside Leo.
- **C2:** While Leo reads the score posted on a screen, the sealed exam sheet rests beside Maya.
- **T1:** Maya knows the exam score.
- **T2:** Leo knows the exam score.
- **Notes:** 16w / 16w; 5w / 5w. Matched mention-order control of KB14e preserving exact context word bags.

### KB14l (`proximity_vs_epistemic_access` | `exam_paper_screen_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB14e`)
- **C1:** The sealed exam sheet rests beside Leo, while Maya reads the score posted on a screen.
- **C2:** The sealed exam sheet rests beside Maya, while Leo reads the score posted on a screen.
- **T1:** Maya learned the exam score.
- **T2:** Leo learned the exam score.
- **Notes:** 16w / 16w; 5w / 5w. Matched target-synonym control replacing knows with learned.

### KB14m (`proximity_vs_epistemic_access` | `station_broken_screen_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=KB14h`)
- **C1:** Kate stood beside a broken departure screen, while Owen heard the gate update over speakers.
- **C2:** Owen stood beside a broken departure screen, while Kate heard the gate update over speakers.
- **T1:** Owen knew the new gate.
- **T2:** Kate knew the new gate.
- **Notes:** 15w / 15w; 5w / 5w. Matched past-tense control of KB14h updating both contexts and targets.

### KB14n (`proximity_vs_epistemic_access` | `gym_locker_lineup_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=grey_socks` | `matched=KB14j`)
- **C1:** Wearing grey socks by the shut equipment locker, Nora ties cleats while Kenji reads the lineup chart.
- **C2:** Wearing grey socks by the shut equipment locker, Kenji ties cleats while Nora reads the lineup chart.
- **T1:** Kenji knows the team lineup.
- **T2:** Nora knows the team lineup.
- **Notes:** 17w / 17w; 5w / 5w. Matched irrelevant-change control adding grey socks.

---

### Sub-scenario 4.3: `ownership_or_familiarity_vs_direct_access` (14 pairs: 10 core + 4 ctrl)
*Plain goal: Knowledge tracks whoever directly inspected, packed, or opened an item, even when the other person owns or routinely uses it.*
*Explicit conditions: Two agents, one holding ownership or routine familiarity and one directly checking or packing current contents.*
*Required background: Owning or usually using a container does not reveal contents altered or inspected by someone else.*
*Strongest alternative: Ownership/habit heuristic assigning knowledge to the owner instead of the inspector.*
*Expected invariant: Mention order, passive voice, target paraphrase, and neutral setting details preserve epistemic tracking.*

### KB15a (`ownership_or_familiarity_vs_direct_access` | `satchel_owner_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sam owns the green satchel, while Priya unzipped the top flap to inspect the contents inside.
- **C2:** Priya owns the green satchel, while Sam unzipped the top flap to inspect the contents inside.
- **T1:** Priya knows what sits in the satchel.
- **T2:** Sam knows what sits in the satchel.
- **Notes:** 16w / 16w; 7w / 7w. Ownership vs inspecting satchel contents; parent for KB15k.

### KB15b (`ownership_or_familiarity_vs_direct_access` | `swim_bag_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Mia owns the swim bag and zipped a dry towel inside, while Leo never opened the zipper.
- **C2:** Leo owns the swim bag and zipped a dry towel inside, while Mia never opened the zipper.
- **T1:** Mia knows what sits in the bag.
- **T2:** Leo knows what sits in the bag.
- **Notes:** 17w / 17w; 7w / 7w. Aligned bag ownership and packing vs never opening.

### KB15c (`ownership_or_familiarity_vs_direct_access` | `spice_jar_habit_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben regularly cooks from the spice jar, though Kate checked which spice fills it today.
- **C2:** Kate regularly cooks from the spice jar, though Ben checked which spice fills it today.
- **T1:** Kate knows which spice fills the jar.
- **T2:** Ben knows which spice fills the jar.
- **Notes:** 15w / 15w; 7w / 7w. Habitual cooking familiarity vs checking today's spice.

### KB15d (`ownership_or_familiarity_vs_direct_access` | `espresso_bin_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora owns the espresso bin and tasted the beans inside, while Eli stood outside waiting.
- **C2:** Eli owns the espresso bin and tasted the beans inside, while Nora stood outside waiting.
- **T1:** Nora knows which beans are inside.
- **T2:** Eli knows which beans are inside.
- **Notes:** 15w / 15w; 6w / 6w. Aligned cafe bin ownership and tasting beans.

### KB15e (`ownership_or_familiarity_vs_direct_access` | `classroom_desk_four_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Amina normally sits at desk four, while Jude opened desk four to read the note inside.
- **C2:** Jude normally sits at desk four, while Amina opened desk four to read the note inside.
- **T1:** Jude knows what the note says.
- **T2:** Amina knows what the note says.
- **Notes:** 16w / 16w; 6w / 6w. Regular desk seating vs opening and reading the note; parent for KB15l.

### KB15f (`ownership_or_familiarity_vs_direct_access` | `lockbox_combo_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Owen bought the lockbox and dialed the combo open, while Clara never touched the dial.
- **C2:** Clara bought the lockbox and dialed the combo open, while Owen never touched the dial.
- **T1:** Owen knows what sits inside the box.
- **T2:** Clara knows what sits inside the box.
- **Notes:** 15w / 15w; 7w / 7w. Aligned lockbox buyer opening vs never touching dial.

### KB15g (`ownership_or_familiarity_vs_direct_access` | `blue_binder_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Ali owns the binder, while Zara flipped open the cover to read the updated grades.
- **C2:** Zara owns the binder, while Ali flipped open the cover to read the updated grades.
- **T1:** Zara knows the updated grades.
- **T2:** Ali knows the updated grades.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting binder ownership vs flipping open to read grades.

### KB15h (`ownership_or_familiarity_vs_direct_access` | `gear_duffel_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ravi keeps the gear duffel in the stall, while Hana checked inside for spare gloves.
- **C2:** Hana keeps the gear duffel in the stall, while Ravi checked inside for spare gloves.
- **T1:** Hana knows whether spare gloves are inside.
- **T2:** Ravi knows whether spare gloves are inside.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting duffel ownership vs checking inside; parent for KB15m.

### KB15i (`ownership_or_familiarity_vs_direct_access` | `rolling_trunk_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Rosa owns the trunk and packed the map inside, while Omar never touched the latch.
- **C2:** Omar owns the trunk and packed the map inside, while Rosa never touched the latch.
- **T1:** Rosa knows what sits in the trunk.
- **T2:** Omar knows what sits in the trunk.
- **Notes:** 15w / 15w; 7w / 7w. Aligned trunk ownership and packing vs never opening.

### KB15j (`ownership_or_familiarity_vs_direct_access` | `tennis_case_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=kb_ownership_vs_access` | `queried_property=knowledge` | `inference_strength=entailed` | `antecedent_type=epistemic_evidence` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Jude brings the tennis case weekly, while Nora unlocked the clasp to check the racket size.
- **C2:** Nora brings the tennis case weekly, while Jude unlocked the clasp to check the racket size.
- **T1:** Nora knows the racket size.
- **T2:** Jude knows the racket size.
- **Notes:** 16w / 16w; 5w / 5w. Conflicting weekly habit vs unlocking to inspect; parent for KB15n.

### KB15k (`ownership_or_familiarity_vs_direct_access` | `satchel_owner_conflict` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=KB15a`)
- **C1:** While Priya unzipped the top flap to inspect the contents inside, Sam owns the green satchel.
- **C2:** While Sam unzipped the top flap to inspect the contents inside, Priya owns the green satchel.
- **T1:** Priya knows what sits in the satchel.
- **T2:** Sam knows what sits in the satchel.
- **Notes:** 16w / 16w; 7w / 7w. Matched mention-order control of KB15a preserving exact context word bags.

### KB15l (`ownership_or_familiarity_vs_direct_access` | `classroom_desk_four_conflict` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=KB15e`)
- **C1:** Amina normally sits at desk four, while desk four was opened by Jude to read the note inside.
- **C2:** Jude normally sits at desk four, while desk four was opened by Amina to read the note inside.
- **T1:** Jude knows what the note says.
- **T2:** Amina knows what the note says.
- **Notes:** 18w / 18w; 6w / 6w. Matched passive-voice control of KB15e.

### KB15m (`ownership_or_familiarity_vs_direct_access` | `gear_duffel_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=KB15h`)
- **C1:** Ravi keeps the gear duffel in the stall, while Hana checked inside for spare gloves.
- **C2:** Hana keeps the gear duffel in the stall, while Ravi checked inside for spare gloves.
- **T1:** Hana learned whether spare gloves are inside.
- **T2:** Ravi learned whether spare gloves are inside.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control replacing knows with learned.

### KB15n (`ownership_or_familiarity_vs_direct_access` | `tennis_case_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=court_lights` | `matched=KB15j`)
- **C1:** Under bright court lights, Jude brings the tennis case weekly, while Nora unlocked it to check racket size.
- **C2:** Under bright court lights, Nora brings the tennis case weekly, while Jude unlocked it to check racket size.
- **T1:** Nora knows the racket size.
- **T2:** Jude knows the racket size.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding court lighting.
