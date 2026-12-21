# Familiarity family draft — v0.1 (170 pairs: 108 core + 62 matched controls; 2 grids)

Design draft for `familiarity`, Family 1 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (familiarity) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step epistemic inferences grounded in history and modality of social contact (recognizing face, voice, handwriting, or name; knowing everyday routines, tastes, reactions, and life history; needing introductions or shared conversational common ground; and two-cue dissociations separating familiarity from affiliation, status/proximity, and channel access). All 4 skills drafted (`FM01a–FM12p`, 2 strict 2×2 grids, including two-agent directional variable-swap binding controls with matched clause-order controls).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `sensory_recognition_and_identity` | `face_voice_and_name_recognition`, `channel_specific_access`, `reverse_recognition_diagnosis` | Drafted | `FM01a–FM03p` | 47 (30 core + 17 ctrl) |
| `habits_tastes_and_personal_history` | `everyday_routines_and_tastes`, `typical_reactions_and_life_history`, `reverse_personal_knowledge_diagnosis` | Drafted | `FM04a–FM06l` | 45 (28 core + 17 ctrl) |
| `introductions_and_common_ground` | `introductions_and_greeting_norms`, `shared_references_and_context`, `reverse_common_ground_diagnosis` | Drafted | `FM07a–FM09l` | 37 (24 core + 13 ctrl) |
| `familiarity_cue_dissociation` | `familiarity_vs_affiliation`, `familiarity_vs_status_or_proximity`, `contact_modality_vs_duration` | Drafted | `FM10a–FM12p` | 41 (26 core + 15 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`FM01a–FM12p`** | **170 (108 core + 62 ctrl; 2 grids)** |

---

## Skill 1: `sensory_recognition_and_identity` (`FM01a–FM03p`, 3 sub-scenarios, 47 pairs)

*Plain definition: Tests whether history and modality of prior contact enable recognizing a person's face, voice, handwriting, or name without a prompt, plus reverse diagnosis of prior contact from recognition behavior.*

### Sub-scenario 1.1: `face_voice_and_name_recognition` (15 pairs: 10 core + 5 ctrl)
*Plain goal: Repeated prior contact enables recognizing someone's face, voice, or name without a prompt, whereas having never met requires asking or wondering who they are.*
*Explicit conditions: Shared encounter with no name tag, explicit introduction, or prior warning; strictly two people except binding controls; neutral personal regard.*
*Required background: Sustained social contact builds perceptual memory of a person's face, voice, and name.*
*Strongest alternative: Generic warmth or politeness heuristic mapping friendly interactions to greeting by name regardless of contact history.*
*Expected invariant: Clause reordering, name order in mutual histories, past tense, target paraphrases, and irrelevant details preserve recognition predictions.*

### FM01a (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_greet_by_name` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM03a` | `setting=workplace`)
- **C1:** Leo stops by Maya's desk. They have shared an office for years.
- **C2:** Leo stops by Maya's desk. They have never met each other before.
- **T1:** Maya greets Leo by name.
- **T2:** Maya asks Leo for his name.
- **Notes:** 12w / 12w; 5w / 6w. Office desk greeting by name vs asking name; forward match for FM03a and parent for FM01i.

### FM01b (`face_voice_and_name_recognition` | `nora_ben_gym_hallway` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_voice_recognition` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM03b` | `setting=sport_recreation`)
- **C1:** When Ben shouts down the gym hallway, longtime co-coach Nora turns around.
- **C2:** When Ben shouts down the gym hallway, first-day coach Nora turns around.
- **T1:** Nora immediately recognizes Ben's voice.
- **T2:** Nora fails to recognize Ben's voice.
- **Notes:** 12w / 12w; 5w / 6w. Fronted temporal clause for gym voice recognition; forward match for FM03b and parent for FM01j.

### FM01c (`face_voice_and_name_recognition` | `clara_omar_train_platform` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_station_face` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Longtime neighbors Clara and Omar step onto the same train car.
- **C2:** Unacquainted commuters Clara and Omar step onto the same train car.
- **T1:** Clara finds Omar's face familiar across the car.
- **T2:** Clara finds Omar's face unfamiliar across the car.
- **Notes:** 11w / 11w; 8w / 8w. Appositive framing for neighbors and unacquainted commuters on a train; parent for FM01k.

### FM01d (`face_voice_and_name_recognition` | `hana_ravi_coffee_counter` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_cafe_face` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Every weekday morning, Ravi buys coffee at Hana's shop counter.
- **C2:** For the first time, Ravi buys coffee at Hana's shop counter.
- **T1:** Hana is already familiar with Ravi's face.
- **T2:** Hana is still unfamiliar with Ravi's face.
- **Notes:** 10w / 11w; 7w / 7w. Fronted frequency phrase for regular cafe customer vs first-time visitor; parent for FM01l.

### FM01e (`face_voice_and_name_recognition` | `kate_mia_zara_lecture` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_classmate_face` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Kate studied with Mia for months while just meeting Zara in the lecture hall.
- **C2:** Kate studied with Zara for months while just meeting Mia in the lecture hall.
- **T1:** Kate recognizes Mia across the hall.
- **T2:** Kate recognizes Zara across the hall.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag binding control swapping longtime classmate vs new acquaintance.

### FM01f (`face_voice_and_name_recognition` | `rosa_ali_door_intercom` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_door_voice` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM03c` | `setting=household`)
- **C1:** Having lived next door for years, Ali buzzes Rosa on the intercom.
- **C2:** Arriving for his very first visit, Ali buzzes Rosa on the intercom.
- **T1:** Rosa opens the door immediately upon hearing Ali.
- **T2:** Rosa asks who is calling upon hearing Ali.
- **Notes:** 12w / 12w; 8w / 8w. Participial opener for neighbor intercom voice; forward match for FM03c and parent for FM01m.

### FM01g (`face_voice_and_name_recognition` | `jude_owen_trailhead` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_trail_face` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** As Owen approaches the trailhead, longtime trail partner Jude looks up.
- **C2:** As Owen approaches the trailhead, visiting hiker Jude looks up.
- **T1:** Jude greets Owen as a familiar face.
- **T2:** Jude passes Owen as an unfamiliar face.
- **Notes:** 11w / 10w; 7w / 7w. Subordinate As-clause contrasting longtime hiking partner vs visiting hiker.

### FM01h (`face_voice_and_name_recognition` | `priya_sam_kenji_lobby` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_lobby_coworker` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya has shared a lab with Sam for a long time while welcoming Kenji today.
- **C2:** Priya has shared a lab with Kenji for a long time while welcoming Sam today.
- **T1:** Priya greets Sam by name first.
- **T2:** Priya greets Kenji by name first.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding control swapping veteran coworker vs first-day colleague.

### FM01i (`face_voice_and_name_recognition` | `maya_leo_office_desk` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM01a`)
- **C1:** They have shared an office for years. Leo stops by Maya's desk.
- **C2:** They have never met each other before. Leo stops by Maya's desk.
- **T1:** Maya greets Leo by name.
- **T2:** Maya asks Leo for his name.
- **Notes:** 12w / 12w; 5w / 6w. Matched clause-order control of FM01a preserving exact word bags.

### FM01j (`face_voice_and_name_recognition` | `nora_ben_gym_hallway` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM01b`)
- **C1:** When Ben shouted down the gym hallway, longtime co-coach Nora turned around.
- **C2:** When Ben shouted down the gym hallway, first-day coach Nora turned around.
- **T1:** Nora immediately recognized Ben's voice.
- **T2:** Nora failed to recognize Ben's voice.
- **Notes:** 12w / 12w; 5w / 6w. Matched past-tense control of FM01b updating both contexts and targets.

### FM01k (`face_voice_and_name_recognition` | `clara_omar_train_platform` | `history_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=FM01c`)
- **C1:** Longtime neighbors Omar and Clara step onto the same train car.
- **C2:** Unacquainted commuters Omar and Clara step onto the same train car.
- **T1:** Clara finds Omar's face familiar across the car.
- **T2:** Clara finds Omar's face unfamiliar across the car.
- **Notes:** 11w / 11w; 8w / 8w. Matched name-order control of FM01c swapping mutual pair order.

### FM01l (`face_voice_and_name_recognition` | `hana_ravi_coffee_counter` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM01d`)
- **C1:** Every weekday morning, Ravi buys coffee at Hana's shop counter.
- **C2:** For the first time, Ravi buys coffee at Hana's shop counter.
- **T1:** Hana recognizes Ravi right on sight.
- **T2:** Hana fails to recognize Ravi on sight.
- **Notes:** 10w / 11w; 6w / 7w. Matched target-synonym control of FM01d.

### FM01m (`face_voice_and_name_recognition` | `rosa_ali_door_intercom` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM01f`)
- **C1:** Carrying a yellow umbrella, having lived next door for years, Ali buzzes Rosa on the intercom.
- **C2:** Carrying a yellow umbrella, arriving for his very first visit, Ali buzzes Rosa on the intercom.
- **T1:** Rosa opens the door immediately upon hearing Ali.
- **T2:** Rosa asks who is calling upon hearing Ali.
- **Notes:** 16w / 16w; 8w / 8w. Matched irrelevant-change control adding a yellow umbrella.

### FM01n (`face_voice_and_name_recognition` | `maya_leo_stadium_oneway` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_oneway_face` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** From the stadium stands, Maya has watched Leo race every weekend, though they have never met.
- **C2:** From the stadium stands, Leo has watched Maya race every weekend, though they have never met.
- **T1:** Maya recognizes Leo at the track gate.
- **T2:** Leo recognizes Maya at the track gate.
- **Notes:** 16w / 16w; 7w / 7w. Two-agent directional variable swap for one-way visual exposure; target subject first in C1.

### FM01o (`face_voice_and_name_recognition` | `maya_leo_radio_oneway` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_oneway_voice` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo hosts a radio show that Maya listens to daily, though they have never met.
- **C2:** Maya hosts a radio show that Leo listens to daily, though they have never met.
- **T1:** Maya recognizes Leo's voice at the cafe.
- **T2:** Leo recognizes Maya's voice at the cafe.
- **Notes:** 15w / 15w; 7w / 7w. Two-agent directional variable swap for one-way auditory exposure; target subject second in C1.

---

### Sub-scenario 1.2: `channel_specific_access` (16 pairs: 10 core + 6 ctrl)
*Plain goal: With equal contact duration, a communication medium grants recognition only for the sensory cue it actually carries (voice via audio, face via video/in-person, handwriting via paper notes).*
*Explicit conditions: Both contexts share the same ongoing contact history while differing only in communication channel; strictly two people except binding controls; target tests one specific modality.*
*Required background: People cannot recognize a face from text alone, a voice from written letters alone, or handwriting from typed messages alone.*
*Strongest alternative: Duration-only familiarity heuristic predicting full recognition whenever two people have interacted for a long time.*
*Expected invariant: Mutual name order, past tense, target paraphrases, and irrelevant details preserve channel-specific recognition.*

### FM02a (`channel_specific_access` | `nora_eli_radio_voice` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_phone_vs_letters` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Nora and Eli have only communicated through phone calls.
- **C2:** Nora and Eli have only communicated through written letters.
- **T1:** Nora identifies Eli on the radio before the introduction.
- **T2:** Nora identifies Eli on the radio after the introduction.
- **Notes:** 9w / 9w; 9w / 9w. Phone calls vs written letters for radio voice recognition; parent for FM02i.

### FM02b (`channel_specific_access` | `priya_owen_conference_booth` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_video_vs_email` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Following months of video calls only, Owen arrives at Priya's conference booth.
- **C2:** Following months of typed emails only, Owen arrives at Priya's conference booth.
- **T1:** Priya spots Owen directly by sight.
- **T2:** Priya spots Owen only by badge.
- **Notes:** 12w / 12w; 6w / 6w. Fronted Following-phrase contrasting video calls vs typed emails; parent for FM02j.

### FM02c (`channel_specific_access` | `amina_jude_study_handwriting` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_notes_vs_slides` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An unsigned paper lies nearby. Amina and Jude shared only handwritten notes all term.
- **C2:** An unsigned paper lies nearby. Amina and Jude shared only typed slides all term.
- **T1:** Amina recognizes Jude's handwriting on the sheet.
- **T2:** Amina cannot recognize Jude's handwriting on the sheet.
- **Notes:** 14w / 14w; 7w / 8w. Object-first two-sentence split for handwritten notes vs typed slides; parent for FM02k.

### FM02d (`channel_specific_access` | `mia_sam_bakery_voice` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_voicenote_vs_text` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** When Sam speaks behind the bakery counter, Mia has only heard his voice notes.
- **C2:** When Sam speaks behind the bakery counter, Mia has only read his text messages.
- **T1:** Mia immediately recognizes Sam's voice at the counter.
- **T2:** Mia does not recognize Sam's voice at the counter.
- **Notes:** 14w / 14w; 8w / 9w. Subordinate When-clause for voice notes vs text messages; parent for FM02l.

### FM02e (`channel_specific_access` | `leo_rosa_bus_stop` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_waves_vs_calls` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the bus stop, Leo sees Rosa, whom he only waved to across the street.
- **C2:** At the bus stop, Leo sees Rosa, whom he only talked to on the phone.
- **T1:** Leo recognizes Rosa as soon as he sees her.
- **T2:** Leo recognizes Rosa as soon as he hears her.
- **Notes:** 15w / 15w; 9w / 9w. Fronted setting for silent visual waves vs phone-only chats.

### FM02f (`channel_specific_access` | `ben_ali_chess_league` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_voicechat_vs_textchat` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During online chess, Ben and Ali used voice chat exclusively. Ali calls across the hall.
- **C2:** During online chess, Ben and Ali used text chat exclusively. Ali calls across the hall.
- **T1:** Ben immediately recognizes Ali's voice across the hall.
- **T2:** Ben fails to recognize Ali's voice across the hall.
- **Notes:** 15w / 15w; 8w / 9w. Fronted event framing for voice chat vs text chat in online chess league.

### FM02g (`channel_specific_access` | `zara_kate_cabin_guestbook` | `channel_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_postcards_vs_calls` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Opening an unsigned cabin logbook, Zara recalls years of mailed postcards from Kate.
- **C2:** Opening an unsigned cabin logbook, Zara recalls years of phone calls from Kate.
- **T1:** Zara spots Kate's familiar handwriting in the logbook.
- **T2:** Zara overlooks Kate's unfamiliar handwriting in the logbook.
- **Notes:** 13w / 13w; 8w / 8w. Participial opener contrasting mailed postcards vs phone calls for logbook handwriting.

### FM02h (`channel_specific_access` | `clara_ravi_kenji_lobby` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_video_vs_email_bind` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Clara holds video calls with Ravi and emails with Kenji before both enter the lobby.
- **C2:** Clara holds video calls with Kenji and emails with Ravi before both enter the lobby.
- **T1:** Clara recognizes Ravi's face first.
- **T2:** Clara recognizes Kenji's face first.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag binding control swapping video-call vs email partner.

### FM02i (`channel_specific_access` | `nora_eli_radio_voice` | `channel_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=FM02a`)
- **C1:** Eli and Nora have only communicated through phone calls.
- **C2:** Eli and Nora have only communicated through written letters.
- **T1:** Nora identifies Eli on the radio before the introduction.
- **T2:** Nora identifies Eli on the radio after the introduction.
- **Notes:** 9w / 9w; 9w / 9w. Matched name-order control of FM02a swapping mutual pair order.

### FM02j (`channel_specific_access` | `priya_owen_conference_booth` | `channel_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM02b`)
- **C1:** Following months of video calls only, Owen arrived at Priya's conference booth.
- **C2:** Following months of typed emails only, Owen arrived at Priya's conference booth.
- **T1:** Priya spotted Owen directly by sight.
- **T2:** Priya spotted Owen only by badge.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of FM02b updating both contexts and targets.

### FM02k (`channel_specific_access` | `amina_jude_study_handwriting` | `channel_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM02c`)
- **C1:** An unsigned paper lies nearby. Amina and Jude shared only handwritten notes all term.
- **C2:** An unsigned paper lies nearby. Amina and Jude shared only typed slides all term.
- **T1:** Amina knows Jude wrote the paper.
- **T2:** Amina is unsure who wrote the paper.
- **Notes:** 14w / 14w; 6w / 7w. Matched target-synonym control of FM02c.

### FM02l (`channel_specific_access` | `mia_sam_bakery_voice` | `channel_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM02d`)
- **C1:** Holding a paper bag when Sam speaks behind the bakery counter, Mia has only heard his voice notes.
- **C2:** Holding a paper bag when Sam speaks behind the bakery counter, Mia has only read his text messages.
- **T1:** Mia immediately recognizes Sam's voice at the counter.
- **T2:** Mia does not recognize Sam's voice at the counter.
- **Notes:** 18w / 18w; 8w / 9w. Matched irrelevant-change control adding a paper bag.

### FM02m (`channel_specific_access` | `maya_leo_audio_text_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_audio_text` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Messaging online, Maya sends spoken audio clips and Leo sends typed replies.
- **C2:** Messaging online, Leo sends spoken audio clips and Maya sends typed replies.
- **T1:** Leo recognizes Maya's voice on the phone.
- **T2:** Maya recognizes Leo's voice on the phone.
- **Notes:** 12w / 12w; 7w / 7w. Two-agent directional variable swap for asymmetric audio vs text channels; parent for FM02o.

### FM02n (`channel_specific_access` | `nora_eli_ink_email_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_ink_email` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=communication_channel` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Exchanging weekly feedback, Nora emails typed drafts and Eli mails letters written in pen.
- **C2:** Exchanging weekly feedback, Eli emails typed drafts and Nora mails letters written in pen.
- **T1:** Nora recognizes Eli's handwriting on an unsigned note.
- **T2:** Eli recognizes Nora's handwriting on an unsigned note.
- **Notes:** 14w / 14w; 8w / 8w. Two-agent directional variable swap for asymmetric email vs pen-written letters; parent for FM02p.

### FM02o (`channel_specific_access` | `maya_leo_audio_text_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM02m`)
- **C1:** Messaging online, Leo sends typed replies and Maya sends spoken audio clips.
- **C2:** Messaging online, Maya sends typed replies and Leo sends spoken audio clips.
- **T1:** Leo recognizes Maya's voice on the phone.
- **T2:** Maya recognizes Leo's voice on the phone.
- **Notes:** 12w / 12w; 7w / 7w. Matched clause-order control of FM02m flipping first-mentioned entity with exact word bags.

### FM02p (`channel_specific_access` | `nora_eli_ink_email_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM02n`)
- **C1:** Exchanging weekly feedback, Eli mails letters written in pen and Nora emails typed drafts.
- **C2:** Exchanging weekly feedback, Nora mails letters written in pen and Eli emails typed drafts.
- **T1:** Nora recognizes Eli's handwriting on an unsigned note.
- **T2:** Eli recognizes Nora's handwriting on an unsigned note.
- **Notes:** 14w / 14w; 8w / 8w. Matched clause-order control of FM02n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.3: `reverse_recognition_diagnosis` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Unprompted recognition of a person's face, voice, or handwriting diagnoses prior contact, whereas needing a name or introduction diagnoses meeting without prior contact.*
*Explicit conditions: Observed recognition vs. failure to identify in an ordinary setting with no explicit relational label in the context; strictly two people except binding controls.*
*Required background: Spontaneous perceptual recognition requires prior exposure to the person.*
*Strongest alternative: Generic friendliness or politeness heuristic rather than epistemic familiarity.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse familiarity diagnoses.*

### FM03a (`reverse_recognition_diagnosis` | `hana_jude_cafe_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_greet_by_name` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM01a` | `setting=shop_cafe`)
- **C1:** At the cafe, Hana greets Jude by name the moment he walks in.
- **C2:** At the cafe, Hana asks Jude for his name when he walks in.
- **T1:** Hana and Jude have met before today.
- **T2:** Hana and Jude have never met before.
- **Notes:** 13w / 13w; 7w / 7w. Reverse familiarity diagnosis from cafe greeting; reverse match for FM01a and parent for FM03i.

### FM03b (`reverse_recognition_diagnosis` | `clara_sam_lab_phone_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_voice_recognition` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM01b` | `setting=school_study`)
- **C1:** Sam phones the lab. Clara knows it is Sam on his first word.
- **C2:** Sam phones the lab. Clara asks who is calling on his first word.
- **T1:** Clara has spoken with Sam before.
- **T2:** Clara has never spoken with Sam.
- **Notes:** 13w / 13w; 6w / 6w. Reverse familiarity diagnosis from phone voice; reverse match for FM01b and parent for FM03j.

### FM03c (`reverse_recognition_diagnosis` | `rosa_ali_door_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_door_voice` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM01f` | `setting=household`)
- **C1:** Hearing Ali through the doorway, Rosa unlocks the door immediately for him.
- **C2:** Hearing Ali through the doorway, Rosa asks who is standing outside first.
- **T1:** Rosa has spoken with Ali many times.
- **T2:** Rosa has never spoken with Ali before.
- **Notes:** 12w / 12w; 7w / 7w. Participial opener for reverse diagnosis from door voice; reverse match for FM01f.

### FM03d (`reverse_recognition_diagnosis` | `omar_mia_staff_photo_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_photo_face_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Looking at an unlabeled team photo, Omar points straight to Mia at once.
- **C2:** Looking at an unlabeled team photo, Omar asks which person is Mia.
- **T1:** Omar has seen Mia in person before.
- **T2:** Omar has never seen Mia in person.
- **Notes:** 13w / 12w; 7w / 7w. Reverse diagnosis from unlabeled office photo; parent for FM03k.

### FM03e (`reverse_recognition_diagnosis` | `zara_kenji_station_gate_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_station_pickup_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the train gate, Zara spots Kenji directly instead of holding a name sign.
- **C2:** At the train gate, Zara waits for Kenji while holding up a name sign.
- **T1:** Zara has seen Kenji in person before.
- **T2:** Zara has never seen Kenji in person.
- **Notes:** 14w / 14w; 7w / 7w. Tightened minimal pair for station pickup sign; parent for FM03l.

### FM03f (`reverse_recognition_diagnosis` | `amina_owen_track_voice_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_track_voice_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** When Owen shouts behind her on the track, Amina calls back to Owen immediately.
- **C2:** When Owen shouts behind her on the track, Amina turns and asks who spoke.
- **T1:** Amina has trained with Owen before.
- **T2:** Amina has never trained with Owen.
- **Notes:** 14w / 14w; 6w / 6w. Subordinate When-clause for reverse voice diagnosis on running track.

### FM03g (`reverse_recognition_diagnosis` | `jude_kate_trail_note_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_handwriting_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kate leaves an unsigned note at camp. Jude identifies Kate's handwriting at once.
- **C2:** Kate leaves an unsigned note at camp. Jude asks whose handwriting is on it.
- **T1:** Jude has seen Kate's writing before.
- **T2:** Jude has never seen Kate's writing.
- **Notes:** 13w / 14w; 6w / 6w. Reverse diagnosis from identifying unsigned camp note.

### FM03h (`reverse_recognition_diagnosis` | `maya_leo_eli_doorway_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=fm_doorway_bind_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Maya greets Leo by name while asking Eli for his name.
- **C2:** Maya greets Eli by name while asking Leo for his name.
- **T1:** Maya is acquainted with Leo.
- **T2:** Maya is acquainted with Eli.
- **Notes:** 11w / 11w; 5w / 5w. Exact word-bag reverse binding control swapping greeted vs asked guest.

### FM03i (`reverse_recognition_diagnosis` | `hana_jude_cafe_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=FM03a`)
- **C1:** Hana greets Jude by name the moment he walks in at the cafe.
- **C2:** Hana asks Jude for his name when he walks in at the cafe.
- **T1:** Hana and Jude have met before today.
- **T2:** Hana and Jude have never met before.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of FM03a preserving exact word bags.

### FM03j (`reverse_recognition_diagnosis` | `clara_sam_lab_phone_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FM03b`)
- **C1:** Sam phoned the lab. Clara knew it was Sam on his first word.
- **C2:** Sam phoned the lab. Clara asked who was calling on his first word.
- **T1:** Clara had spoken with Sam before.
- **T2:** Clara had never spoken with Sam.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense control of FM03b updating both contexts and targets.

### FM03k (`reverse_recognition_diagnosis` | `omar_mia_staff_photo_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM03d`)
- **C1:** Looking at an unlabeled team photo, Omar points straight to Mia at once.
- **C2:** Looking at an unlabeled team photo, Omar asks which person is Mia.
- **T1:** Omar already knows Mia by sight.
- **T2:** Omar does not know Mia by sight.
- **Notes:** 13w / 12w; 6w / 7w. Matched target-synonym control of FM03d.

### FM03l (`reverse_recognition_diagnosis` | `zara_kenji_station_gate_rev` | `recognition_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=FM03e`)
- **C1:** Wearing a red scarf at the train gate, Zara spots Kenji directly instead of holding a name sign.
- **C2:** Wearing a red scarf at the train gate, Zara waits for Kenji while holding up a name sign.
- **T1:** Zara has seen Kenji in person before.
- **T2:** Zara has never seen Kenji in person.
- **Notes:** 18w / 18w; 7w / 7w. Matched irrelevant-change control adding a red scarf.

### FM03m (`reverse_recognition_diagnosis` | `ravi_hana_cafe_voice_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=fm_asym_voice_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Ravi asks for Hana's name and Hana immediately identifies Ravi's voice.
- **C2:** Hana asks for Ravi's name and Ravi immediately identifies Hana's voice.
- **T1:** Hana had heard Ravi speak before today.
- **T2:** Ravi had heard Hana speak before today.
- **Notes:** 11w / 11w; 7w / 7w. Two-agent reverse directional binding control for asymmetric voice recognition; parent for FM03o.

### FM03n (`reverse_recognition_diagnosis` | `clara_ben_gate_face_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=fm_asym_face_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the train gate, Clara asks who Ben is and Ben greets Clara by name.
- **C2:** At the train gate, Ben asks who Clara is and Clara greets Ben by name.
- **T1:** Clara had never seen Ben before today.
- **T2:** Ben had never seen Clara before today.
- **Notes:** 15w / 15w; 7w / 7w. Two-agent reverse directional binding control querying unfamiliarity; parent for FM03p.

### FM03o (`reverse_recognition_diagnosis` | `ravi_hana_cafe_voice_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=FM03m`)
- **C1:** Hana immediately identifies Ravi's voice and Ravi asks for Hana's name.
- **C2:** Ravi immediately identifies Hana's voice and Hana asks for Ravi's name.
- **T1:** Hana had heard Ravi speak before today.
- **T2:** Ravi had heard Hana speak before today.
- **Notes:** 11w / 11w; 7w / 7w. Matched clause-order control of FM03m flipping first-mentioned entity with exact word bags.

### FM03p (`reverse_recognition_diagnosis` | `clara_ben_gate_face_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=FM03n`)
- **C1:** At the train gate, Ben greets Clara by name and Clara asks who Ben is.
- **C2:** At the train gate, Clara greets Ben by name and Ben asks who Clara is.
- **T1:** Clara had never seen Ben before today.
- **T2:** Ben had never seen Clara before today.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order control of FM03n flipping first-mentioned entity with exact word bags.

---

## Skill 2: `habits_tastes_and_personal_history` (`FM04a–FM06l`, 3 sub-scenarios, 45 pairs)

*Plain definition: Tests epistemic knowledge about what another person is like—their everyday routines, tastes, typical situational reactions, and personal background—acquired through sustained shared experience, plus reverse diagnosis from anticipating preferences from memory.*

### Sub-scenario 2.1: `everyday_routines_and_tastes` (17 pairs: 10 core + 7 ctrl)
*Plain goal: Repeated shared routines and meals enable knowing another person's stable everyday habits and tastes, whereas a first shared occasion requires asking or guessing.*
*Explicit conditions: Strictly two people except binding controls; neutral personal regard; shared everyday activity explicitly connects both people.*
*Required background: Observing someone repeatedly across daily routines teaches their stable preferences.*
*Strongest alternative: Generic helpfulness or mind-reading heuristic independent of shared routine history.*
*Expected invariant: Clause order, name order, past tense, target paraphrases, and irrelevant details preserve routine-knowledge predictions.*

### FM04a (`everyday_routines_and_tastes` | `kate_sam_tea_sugar` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_tea_sugar` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM06a` | `setting=shop_cafe`)
- **C1:** Every weekday morning, Kate shares a tea break with Sam at the shop.
- **C2:** This weekday morning, Kate first shares a tea break with Sam at the shop.
- **T1:** Kate remembers whether Sam takes sugar.
- **T2:** Kate asks whether Sam takes sugar.
- **Notes:** 13w / 14w; 6w / 6w. Fronted frequency phrase for morning tea habit; forward match for FM06a and parent for FM04i.

### FM04b (`everyday_routines_and_tastes` | `ben_maya_sunday_pasta` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_food_dislike` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM06b` | `setting=household`)
- **C1:** Following years of Sunday dinners, Ben cooks pasta for Maya.
- **C2:** During their first Sunday dinner, Ben cooks pasta for Maya.
- **T1:** Ben remembers whether Maya dislikes onions.
- **T2:** Ben asks whether Maya dislikes onions.
- **Notes:** 10w / 10w; 6w / 6w. Fronted Following/During phrase for food preference; forward match for FM06b and parent for FM04j.

### FM04c (`everyday_routines_and_tastes` | `clara_omar_carpool_radio` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_carpool_radio` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Longtime carpool partners Clara and Omar pull onto the highway ramp.
- **C2:** First-time carpool partners Clara and Omar pull onto the highway ramp.
- **T1:** Clara recalls which radio station Omar prefers.
- **T2:** Clara wonders which radio station Omar prefers.
- **Notes:** 11w / 11w; 7w / 7w. Appositive framing for carpool radio preference; parent for FM04k.

### FM04d (`everyday_routines_and_tastes` | `zara_eli_office_soup` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_office_lunch` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Zara picks up lunch for the office. She has eaten lunch with Eli every weekday.
- **C2:** Zara picks up lunch for the office. She has never eaten lunch with Eli before.
- **T1:** Zara recalls which lunch soup Eli wants.
- **T2:** Zara asks which lunch soup Eli wants.
- **Notes:** 15w / 15w; 7w / 7w. Event-first two-sentence split for office lunch order; parent for FM04l.

### FM04e (`everyday_routines_and_tastes` | `hana_mia_rosa_study_lamp` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_study_lighting` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Hana has studied with Mia for months while sharing a desk with Rosa today.
- **C2:** Hana has studied with Rosa for months while sharing a desk with Mia today.
- **T1:** Hana remembers how Mia likes the lighting.
- **T2:** Hana remembers how Rosa likes the lighting.
- **Notes:** 14w / 14w; 7w / 7w. Exact word-bag binding control swapping veteran study partner vs first-day deskmate.

### FM04f (`everyday_routines_and_tastes` | `nora_owen_tennis_water` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_tennis_water` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Packing water bottles before tennis, Nora and Owen have played weekly for seasons.
- **C2:** Packing water bottles before tennis, Nora and Owen are playing for the first time.
- **T1:** Nora remembers whether Owen likes ice water.
- **T2:** Nora checks whether Owen likes ice water.
- **Notes:** 13w / 14w; 7w / 7w. Participial opener for weekly tennis partner vs first-time match.

### FM04g (`everyday_routines_and_tastes` | `jude_ali_trail_snacks` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_trail_snacks` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Packing trail snacks, veteran hiking partners Jude and Ali prepare for the ridge walk.
- **C2:** Packing trail snacks, first-time hiking partners Jude and Ali prepare for the ridge walk.
- **T1:** Jude brings the exact trail mix Ali enjoys.
- **T2:** Jude asks which trail mix Ali enjoys.
- **Notes:** 14w / 14w; 8w / 7w. Appositive hiking-partner contrast for snack preference; parent for FM04m.

### FM04h (`everyday_routines_and_tastes` | `priya_kenji_leo_bakery` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_bakery_pastry` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya visits the bakery with Kenji every Friday and brings Leo for the first time.
- **C2:** Priya visits the bakery with Leo every Friday and brings Kenji for the first time.
- **T1:** Priya recalls Kenji's usual pastry.
- **T2:** Priya recalls Leo's usual pastry.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag binding control swapping regular bakery companion vs first-time guest.

### FM04i (`everyday_routines_and_tastes` | `kate_sam_tea_sugar` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM04a`)
- **C1:** Kate shares a tea break with Sam at the shop every weekday morning.
- **C2:** Kate first shares a tea break with Sam at the shop this weekday morning.
- **T1:** Kate remembers whether Sam takes sugar.
- **T2:** Kate asks whether Sam takes sugar.
- **Notes:** 13w / 14w; 6w / 6w. Matched clause-order control of FM04a preserving exact word bags.

### FM04j (`everyday_routines_and_tastes` | `ben_maya_sunday_pasta` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM04b`)
- **C1:** Following years of Sunday dinners, Ben cooked pasta for Maya.
- **C2:** During their first Sunday dinner, Ben cooked pasta for Maya.
- **T1:** Ben remembered whether Maya disliked onions.
- **T2:** Ben asked whether Maya disliked onions.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense control of FM04b updating both contexts and targets.

### FM04k (`everyday_routines_and_tastes` | `clara_omar_carpool_radio` | `history_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=FM04c`)
- **C1:** Longtime carpool partners Omar and Clara pull onto the highway ramp.
- **C2:** First-time carpool partners Omar and Clara pull onto the highway ramp.
- **T1:** Clara recalls which radio station Omar prefers.
- **T2:** Clara wonders which radio station Omar prefers.
- **Notes:** 11w / 11w; 7w / 7w. Matched name-order control of FM04c swapping mutual pair order.

### FM04l (`everyday_routines_and_tastes` | `zara_eli_office_soup` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM04d`)
- **C1:** Zara picks up lunch for the office. She has eaten lunch with Eli every weekday.
- **C2:** Zara picks up lunch for the office. She has never eaten lunch with Eli before.
- **T1:** Zara remembers which soup Eli usually orders.
- **T2:** Zara checks which soup Eli usually orders.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of FM04d.

### FM04m (`everyday_routines_and_tastes` | `jude_ali_trail_snacks` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM04g`)
- **C1:** Wearing boots and packing trail snacks, veteran hiking partners Jude and Ali prepare for the ridge walk.
- **C2:** Wearing boots and packing trail snacks, first-time hiking partners Jude and Ali prepare for the ridge walk.
- **T1:** Jude brings the exact trail mix Ali enjoys.
- **T2:** Jude asks which trail mix Ali enjoys.
- **Notes:** 17w / 17w; 8w / 7w. Matched irrelevant-change control adding hiking boots.

### FM04n (`everyday_routines_and_tastes` | `kate_sam_lunch_dishes_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_cooking` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Every weekday, Kate cooks lunch for Sam and Sam washes dishes for Kate.
- **C2:** Every weekday, Sam cooks lunch for Kate and Kate washes dishes for Sam.
- **T1:** Kate remembers which foods Sam dislikes.
- **T2:** Sam remembers which foods Kate dislikes.
- **Notes:** 13w / 13w; 6w / 6w. Two-agent directional variable swap for asymmetric meal prep vs dishwashing; parent for FM04p.

### FM04o (`everyday_routines_and_tastes` | `ben_nora_commute_bakery_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_bakery` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On weekly commutes, Ben drives the car for Nora and Nora picks up bakery orders for Ben.
- **C2:** On weekly commutes, Nora drives the car for Ben and Ben picks up bakery orders for Nora.
- **T1:** Nora remembers which pastries Ben prefers.
- **T2:** Ben remembers which pastries Nora prefers.
- **Notes:** 17w / 17w; 6w / 6w. Two-agent directional variable swap for asymmetric driving vs bakery pickup; parent for FM04q.

### FM04p (`everyday_routines_and_tastes` | `kate_sam_lunch_dishes_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM04n`)
- **C1:** Every weekday, Sam washes dishes for Kate and Kate cooks lunch for Sam.
- **C2:** Every weekday, Kate washes dishes for Sam and Sam cooks lunch for Kate.
- **T1:** Kate remembers which foods Sam dislikes.
- **T2:** Sam remembers which foods Kate dislikes.
- **Notes:** 13w / 13w; 6w / 6w. Matched clause-order control of FM04n flipping first-mentioned entity with exact word bags.

### FM04q (`everyday_routines_and_tastes` | `ben_nora_commute_bakery_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM04o`)
- **C1:** On weekly commutes, Nora picks up bakery orders for Ben and Ben drives the car for Nora.
- **C2:** On weekly commutes, Ben picks up bakery orders for Nora and Nora drives the car for Ben.
- **T1:** Nora remembers which pastries Ben prefers.
- **T2:** Ben remembers which pastries Nora prefers.
- **Notes:** 17w / 17w; 6w / 6w. Matched clause-order control of FM04o flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `typical_reactions_and_life_history` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Sustained shared challenges or recurring conversations enable predicting how the other person typically reacts under pressure or knowing basic biographical facts, whereas first-time pairings leave those unknown.*
*Explicit conditions: Strictly two people except binding controls; neutral personal regard; shared situation explicitly involves both named people with no dispositional trait labels.*
*Required background: Repeated joint experiences reveal behavioral patterns and biographical background.*
*Strongest alternative: Dispositional trait attribution rather than epistemic access from shared history.*
*Expected invariant: Mutual name order, past tense, target paraphrases, and irrelevant details preserve reaction and background knowledge predictions.*

### FM05a (`typical_reactions_and_life_history` | `leo_priya_studio_deadline` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_deadline_reaction` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM06c` | `setting=workplace`)
- **C1:** Longtime coworkers Leo and Priya face a sudden project deadline.
- **C2:** Unacquainted coworkers Leo and Priya face a sudden project deadline.
- **T1:** Leo anticipates how Priya handles tight deadlines.
- **T2:** Leo is unsure how Priya handles tight deadlines.
- **Notes:** 10w / 10w; 7w / 8w. Appositive workplace pairing for deadline reaction; forward match for FM06c and parent for FM05i.

### FM05b (`typical_reactions_and_life_history` | `hana_ravi_lunch_hometown` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_hometown_history` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana and Ravi have traded stories over weekly lunches for several seasons.
- **C2:** Hana and Ravi are trading stories over lunch for the first time.
- **T1:** Hana remembers where Ravi grew up.
- **T2:** Hana wonders where Ravi grew up.
- **Notes:** 12w / 12w; 6w / 6w. Present perfect vs progressive for biographical hometown knowledge; parent for FM05j.

### FM05c (`typical_reactions_and_life_history` | `nora_owen_chess_endgame` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_chess_habits` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nora pauses over a tricky chess move. She and Owen have competed every Friday for many months.
- **C2:** Nora pauses over a tricky chess move. She and Owen are competing for the first time.
- **T1:** Owen reads Nora's endgame habits easily.
- **T2:** Owen finds Nora's endgame habits unpredictable.
- **Notes:** 17w / 16w; 6w / 6w. Event-first two-sentence split for chess play style; parent for FM05k.

### FM05d (`typical_reactions_and_life_history` | `mia_sam_porch_family` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_family_background` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Having lived next door for years, Mia chats on the porch with Sam.
- **C2:** Having moved next door just today, Mia chats on the porch with Sam.
- **T1:** Mia recalls whether Sam has older sisters.
- **T2:** Mia asks whether Sam has older sisters.
- **Notes:** 13w / 13w; 7w / 7w. Participial opener for knowing sibling background.

### FM05e (`typical_reactions_and_life_history` | `amina_ben_exam_nerves` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_exam_reaction` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before the final exam begins, longtime study partners Amina and Ben sit quietly.
- **C2:** Before the final exam begins, first-time study partners Amina and Ben sit quietly.
- **T1:** Amina predicts how Ben handles exam nerves.
- **T2:** Amina can only guess how Ben handles exam nerves.
- **Notes:** 13w / 13w; 7w / 9w. Subordinate Before-clause for predicting exam-stress reaction.

### FM05f (`typical_reactions_and_life_history` | `rosa_kenji_train_career` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_prior_career` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Rosa and Kenji have ridden the commuter train side by side for months.
- **C2:** Rosa and Kenji are sharing the commuter train for the first time.
- **T1:** Rosa remembers what job Kenji held previously.
- **T2:** Rosa asks what job Kenji held previously.
- **Notes:** 13w / 12w; 7w / 7w. Commuter history for knowing prior career; parent for FM05l.

### FM05g (`typical_reactions_and_life_history` | `kate_eli_trail_rain` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_trail_setback` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When sudden rain hits the trail, veteran camping partners Kate and Eli set up shelter.
- **C2:** When sudden rain hits the trail, first-time camping partners Kate and Eli set up shelter.
- **T1:** Kate expects how Eli reacts to sudden delays.
- **T2:** Kate cannot tell how Eli reacts to sudden delays.
- **Notes:** 15w / 15w; 8w / 9w. Subordinate When-clause for predicting reaction to trail delays.

### FM05h (`typical_reactions_and_life_history` | `omar_jude_maya_hometown` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_hometown_bind` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Omar has shared weekly lunches with Jude for months while just meeting Maya today.
- **C2:** Omar has shared weekly lunches with Maya for months while just meeting Jude today.
- **T1:** Omar remembers which city Jude grew up in.
- **T2:** Omar remembers which city Maya grew up in.
- **Notes:** 14w / 14w; 8w / 8w. Exact word-bag binding control swapping longtime lunch partner vs first-day colleague.

### FM05i (`typical_reactions_and_life_history` | `leo_priya_studio_deadline` | `history_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=FM05a`)
- **C1:** Longtime coworkers Priya and Leo face a sudden project deadline.
- **C2:** Unacquainted coworkers Priya and Leo face a sudden project deadline.
- **T1:** Leo anticipates how Priya handles tight deadlines.
- **T2:** Leo is unsure how Priya handles tight deadlines.
- **Notes:** 10w / 10w; 7w / 8w. Matched name-order control of FM05a swapping mutual pair order.

### FM05j (`typical_reactions_and_life_history` | `hana_ravi_lunch_hometown` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM05b`)
- **C1:** Hana and Ravi had traded stories over weekly lunches for several seasons.
- **C2:** Hana and Ravi were trading stories over lunch for the first time.
- **T1:** Hana remembered where Ravi grew up.
- **T2:** Hana wondered where Ravi grew up.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of FM05b updating both contexts and targets.

### FM05k (`typical_reactions_and_life_history` | `nora_owen_chess_endgame` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM05c`)
- **C1:** Nora pauses over a tricky chess move. She and Owen have competed every Friday for many months.
- **C2:** Nora pauses over a tricky chess move. She and Owen are competing for the first time.
- **T1:** Owen already knows Nora's usual chess strategy.
- **T2:** Owen is still guessing Nora's chess strategy.
- **Notes:** 17w / 16w; 7w / 7w. Matched target-synonym control of FM05c.

### FM05l (`typical_reactions_and_life_history` | `rosa_kenji_train_career` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM05f`)
- **C1:** Carrying canvas bags, Rosa and Kenji have ridden the commuter train side by side for months.
- **C2:** Carrying canvas bags, Rosa and Kenji are sharing the commuter train for the first time.
- **T1:** Rosa remembers what job Kenji held previously.
- **T2:** Rosa asks what job Kenji held previously.
- **Notes:** 16w / 15w; 7w / 7w. Matched irrelevant-change control adding canvas bags.

### FM05m (`typical_reactions_and_life_history` | `leo_priya_hometown_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_hometown` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Over weekly lunches, Leo shares hometown stories with Priya and Priya asks questions about Leo.
- **C2:** Over weekly lunches, Priya shares hometown stories with Leo and Leo asks questions about Priya.
- **T1:** Priya remembers where Leo grew up.
- **T2:** Leo remembers where Priya grew up.
- **Notes:** 15w / 15w; 6w / 6w. Two-agent directional variable swap for one-way biographical disclosure; parent for FM05o.

### FM05n (`typical_reactions_and_life_history` | `hana_ravi_seminar_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_asym_seminar` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During weekly seminars, Hana watches Ravi field tough questions and Ravi rarely sees Hana present.
- **C2:** During weekly seminars, Ravi watches Hana field tough questions and Hana rarely sees Ravi present.
- **T1:** Hana predicts how Ravi handles sharp pushback.
- **T2:** Ravi predicts how Hana handles sharp pushback.
- **Notes:** 15w / 15w; 7w / 7w. Two-agent directional variable swap for asymmetric seminar observation; parent for FM05p.

### FM05o (`typical_reactions_and_life_history` | `leo_priya_hometown_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM05m`)
- **C1:** Over weekly lunches, Priya asks questions about Leo and Leo shares hometown stories with Priya.
- **C2:** Over weekly lunches, Leo asks questions about Priya and Priya shares hometown stories with Leo.
- **T1:** Priya remembers where Leo grew up.
- **T2:** Leo remembers where Priya grew up.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order control of FM05m flipping first-mentioned entity with exact word bags.

### FM05p (`typical_reactions_and_life_history` | `hana_ravi_seminar_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM05n`)
- **C1:** During weekly seminars, Ravi rarely sees Hana present and Hana watches Ravi field tough questions.
- **C2:** During weekly seminars, Hana rarely sees Ravi present and Ravi watches Hana field tough questions.
- **T1:** Hana predicts how Ravi handles sharp pushback.
- **T2:** Ravi predicts how Hana handles sharp pushback.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order control of FM05n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.3: `reverse_personal_knowledge_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Performing the same everyday helpful act from memory or without asking diagnoses sustained prior familiarity, whereas asking or checking first diagnoses limited prior contact.*
*Explicit conditions: Strictly two people except binding controls; zero explicit relational labels in contexts; both C1 and C2 perform the same considerate act to hold warmth constant.*
*Required background: Acting accurately on another person's unstated habits or background requires prior shared experience.*
*Strongest alternative: Generic warmth or generosity heuristic, ruled out by keeping the helpful act identical across C1 and C2.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse familiarity diagnoses.*

### FM06a (`reverse_personal_knowledge_diagnosis` | `zara_eli_cafe_order_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_tea_sugar` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM04a` | `setting=shop_cafe`)
- **C1:** Zara buys coffee for Eli at the cafe without asking what he drinks.
- **C2:** Zara buys coffee for Eli at the cafe after asking what he drinks.
- **T1:** Zara and Eli have known each other for years.
- **T2:** Zara and Eli have only just met each other.
- **Notes:** 13w / 13w; 9w / 9w. Single-word without/after flip for cafe drink memory; reverse match for FM04a and parent for FM06i.

### FM06b (`reverse_personal_knowledge_diagnosis` | `ravi_rosa_rice_memory_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_food_dislike` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM04b` | `setting=household`)
- **C1:** Ravi serves Rosa plain rice, recalling her preference from past meals.
- **C2:** Ravi serves Rosa plain rice, learning her preference from her note.
- **T1:** Ravi has spent lots of time with Rosa.
- **T2:** Ravi has spent little time with Rosa.
- **Notes:** 11w / 11w; 8w / 7w. Same meal served from prior experience versus a newly learned preference; reverse match for FM04b and parent for FM06j.

### FM06c (`reverse_personal_knowledge_diagnosis` | `mia_leo_quiet_room_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_deadline_reaction` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM05a` | `setting=workplace`)
- **C1:** Before the deadline, Mia books a quiet room for Leo unprompted.
- **C2:** Before the deadline, Mia books a quiet room for Leo when asked.
- **T1:** Mia has worked alongside Leo for months.
- **T2:** Mia has barely worked alongside Leo before.
- **Notes:** 11w / 12w; 7w / 7w. Office work-preference memory contrast; reverse match for FM05a.

### FM06d (`reverse_personal_knowledge_diagnosis` | `owen_kate_library_corner_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_study_corner_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At the library, Owen picks a sunny corner table for Kate from habit.
- **C2:** At the library, Owen picks a sunny corner table for Kate once told.
- **T1:** Owen and Kate have shared many study sessions.
- **T2:** Owen and Kate have shared few study sessions.
- **Notes:** 13w / 13w; 8w / 8w. Fronted setting for study-seat memory vs once told.

### FM06e (`reverse_personal_knowledge_diagnosis` | `nora_ben_bus_seat_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_bus_seat_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Boarding the bus, Nora saves an aisle seat for Ben unprompted.
- **C2:** Boarding the bus, Nora asks whether Ben wants an aisle seat.
- **T1:** Nora has commuted with Ben many times.
- **T2:** Nora has rarely commuted with Ben before.
- **Notes:** 11w / 11w; 7w / 7w. Participial opener for unprompted commuter seat preference; parent for FM06k.

### FM06f (`reverse_personal_knowledge_diagnosis` | `priya_sam_ball_machine_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_tennis_drill_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Priya sets the tennis ball machine pace for Sam from past practice.
- **C2:** Priya sets the tennis ball machine pace for Sam by asking him.
- **T1:** Priya has practiced tennis with Sam often.
- **T2:** Priya has barely practiced tennis with Sam.
- **Notes:** 12w / 12w; 7w / 7w. Subject-first clause for athletic routine memory vs asking.

### FM06g (`reverse_personal_knowledge_diagnosis` | `clara_jude_trail_hometown_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_trail_hometown_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During the hike, Clara brings up Jude's hometown naturally.
- **C2:** During the hike, Clara asks where Jude grew up.
- **T1:** Clara is well acquainted with Jude.
- **T2:** Clara is barely acquainted with Jude.
- **Notes:** 9w / 9w; 6w / 6w. Fronted event for recalling vs asking biographical hometown; parent for FM06l.

### FM06h (`reverse_personal_knowledge_diagnosis` | `leo_maya_hana_lunch_tea_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=fm_lunch_tea_bind_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo orders Maya's usual tea from memory while asking Hana for hers.
- **C2:** Leo orders Hana's usual tea from memory while asking Maya for hers.
- **T1:** Leo has met Maya many times.
- **T2:** Leo has met Hana many times.
- **Notes:** 12w / 12w; 6w / 6w. Exact word-bag reverse binding control swapping remembered vs asked companion.

### FM06i (`reverse_personal_knowledge_diagnosis` | `zara_eli_cafe_order_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=FM06a`)
- **C1:** At the cafe, Zara buys coffee for Eli without asking what he drinks.
- **C2:** At the cafe, Zara buys coffee for Eli after asking what he drinks.
- **T1:** Zara and Eli have known each other for years.
- **T2:** Zara and Eli have only just met each other.
- **Notes:** 13w / 13w; 9w / 9w. Matched clause-order control of FM06a preserving exact word bags.

### FM06j (`reverse_personal_knowledge_diagnosis` | `ravi_rosa_rice_memory_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FM06b`)
- **C1:** Ravi served Rosa plain rice, recalling her preference from past meals.
- **C2:** Ravi served Rosa plain rice, learning her preference from her note.
- **T1:** Ravi had spent lots of time with Rosa.
- **T2:** Ravi had spent little time with Rosa.
- **Notes:** 11w / 11w; 8w / 7w. Matched past-tense control of FM06b updating both contexts and targets.

### FM06k (`reverse_personal_knowledge_diagnosis` | `nora_ben_bus_seat_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM06e`)
- **C1:** Boarding the bus, Nora saves an aisle seat for Ben unprompted.
- **C2:** Boarding the bus, Nora asks whether Ben wants an aisle seat.
- **T1:** Nora and Ben have shared many bus rides.
- **T2:** Nora and Ben have rarely shared bus rides.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of FM06e.

### FM06l (`reverse_personal_knowledge_diagnosis` | `clara_jude_trail_hometown_rev` | `knowledge_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=FM06g`)
- **C1:** Wearing a sun hat during the hike, Clara brings up Jude's hometown naturally.
- **C2:** Wearing a sun hat during the hike, Clara asks where Jude grew up.
- **T1:** Clara is well acquainted with Jude.
- **T2:** Clara is barely acquainted with Jude.
- **Notes:** 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a sun hat.

---

## Skill 3: `introductions_and_common_ground` (`FM07a–FM09l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests interactive common ground—whether established familiarity allows skipping formal self-introductions and following brief recalled shorthand references without explanation, plus reverse diagnosis of shared history from those conversational cues.*

### Sub-scenario 3.1: `introductions_and_greeting_norms` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Established prior acquaintance lets two people skip self-introductions and jump into conversation or shared tasks, whereas meeting without prior contact prompts introducing oneself first.*
*Explicit conditions: Strictly two people except binding controls; polite, neutral personal regard; C2 explicitly rules out prior acquaintance.*
*Required background: People introduce themselves when meeting for the first time and skip introductions with familiar peers.*
*Strongest alternative: Politeness or social boldness heuristic independent of whether the pair has met before.*
*Expected invariant: Name order, clause order, past tense, target paraphrases, and irrelevant details preserve introduction expectations.*

### FM07a (`introductions_and_greeting_norms` | `maya_leo_elevator_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_intro_norms` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM09a` | `setting=workplace`)
- **C1:** Longtime coworkers Maya and Leo step into the office elevator.
- **C2:** Unacquainted coworkers Maya and Leo step into the office elevator.
- **T1:** Maya skips introducing herself to Leo.
- **T2:** Maya begins by introducing herself to Leo.
- **Notes:** 10w / 10w; 6w / 7w. Appositive coworker framing for elevator introduction; forward match for FM09a and parent for FM07i.

### FM07b (`introductions_and_greeting_norms` | `nora_ben_study_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_study_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before the study session, Nora sits across from Ben, her classmate all term.
- **C2:** Before the study session, Nora sits across from Ben, a classmate she just met.
- **T1:** Nora skips introductions and opens her notes.
- **T2:** Nora makes introductions and opens her notes.
- **Notes:** 13w / 14w; 7w / 7w. Fronted temporal clause for study session introduction; parent for FM07j.

### FM07c (`introductions_and_greeting_norms` | `rosa_ali_porch_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_porch_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sharing the same residential block for years, Rosa chats outside with Ali.
- **C2:** Greeting a neighbor moving in just today, Rosa chats outside with Ali.
- **T1:** Rosa skips giving her name to Ali.
- **T2:** Rosa starts by giving her name to Ali.
- **Notes:** 12w / 12w; 7w / 8w. Participial opener for neighbor porch introduction.

### FM07d (`introductions_and_greeting_norms` | `clara_kenji_carpool_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_carpool_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kenji climbs into Clara's carpool van. They have shared this commute every week for years.
- **C2:** Kenji climbs into Clara's carpool van. They are meeting each other for the first time.
- **T1:** Clara skips exchanging names with Kenji.
- **T2:** Clara starts by exchanging names with Kenji.
- **Notes:** 15w / 15w; 6w / 7w. Event-first two-sentence split for carpool introduction; parent for FM07k.

### FM07e (`introductions_and_greeting_norms` | `hana_ravi_bakery_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_bakery_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Every Saturday, Ravi orders sourdough directly from baker Hana.
- **C2:** For the first time, Ravi orders sourdough directly from baker Hana.
- **T1:** Hana chats with Ravi already knowing his name.
- **T2:** Hana chats with Ravi first asking his name.
- **Notes:** 9w / 11w; 8w / 8w. Fronted frequency phrase for bakery pickup greeting; parent for FM07l.

### FM07f (`introductions_and_greeting_norms` | `kate_sam_tennis_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_tennis_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** When Sam walks onto the tennis court, he and Kate have played doubles all summer.
- **C2:** When Sam walks onto the tennis court, he and Kate are meeting for the first time.
- **T1:** Kate starts warming up skipping introductions.
- **T2:** Kate starts warming up exchanging introductions.
- **Notes:** 15w / 16w; 6w / 6w. Subordinate When-clause for doubles warm-up introduction.

### FM07g (`introductions_and_greeting_norms` | `omar_mia_trailhead_intro` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_trail_intro` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Gathering at the trailhead, Omar greets Mia, whom he hiked with for seasons.
- **C2:** Gathering at the trailhead, Omar greets Mia, whom he is meeting right now.
- **T1:** Omar skips stating his name to Mia.
- **T2:** Omar starts by stating his name to Mia.
- **Notes:** 13w / 13w; 7w / 8w. Participial opener for trailhead meetup introduction; parent for FM07m.

### FM07h (`introductions_and_greeting_norms` | `priya_jude_owen_meeting_intro` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_meeting_intro_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At the meeting table, Priya knows Jude well while just meeting Owen today.
- **C2:** At the meeting table, Priya knows Owen well while just meeting Jude today.
- **T1:** Priya introduces herself to Owen first.
- **T2:** Priya introduces herself to Jude first.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control swapping familiar colleague vs first-time attendee.

### FM07i (`introductions_and_greeting_norms` | `maya_leo_elevator_intro` | `history_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=FM07a`)
- **C1:** Longtime coworkers Leo and Maya step into the office elevator.
- **C2:** Unacquainted coworkers Leo and Maya step into the office elevator.
- **T1:** Maya skips introducing herself to Leo.
- **T2:** Maya begins by introducing herself to Leo.
- **Notes:** 10w / 10w; 6w / 7w. Matched name-order control of FM07a swapping mutual pair order.

### FM07j (`introductions_and_greeting_norms` | `nora_ben_study_intro` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM07b`)
- **C1:** Before the study session, Nora sat across from Ben, her classmate all term.
- **C2:** Before the study session, Nora sat across from Ben, a classmate she had just met.
- **T1:** Nora skipped introductions and opened her notes.
- **T2:** Nora made introductions and opened her notes.
- **Notes:** 13w / 15w; 7w / 7w. Matched past-tense control of FM07b updating both contexts and targets.

### FM07k (`introductions_and_greeting_norms` | `clara_kenji_carpool_intro` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM07d`)
- **C1:** They have shared this commute every week for years. Kenji climbs into Clara's carpool van.
- **C2:** They are meeting each other for the first time. Kenji climbs into Clara's carpool van.
- **T1:** Clara skips exchanging names with Kenji.
- **T2:** Clara starts by exchanging names with Kenji.
- **Notes:** 15w / 15w; 6w / 7w. Matched clause-order control of FM07d preserving exact word bags.

### FM07l (`introductions_and_greeting_norms` | `hana_ravi_bakery_intro` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM07e`)
- **C1:** Every Saturday, Ravi orders sourdough directly from baker Hana.
- **C2:** For the first time, Ravi orders sourdough directly from baker Hana.
- **T1:** Hana serves Ravi already knowing his name.
- **T2:** Hana serves Ravi first asking his name.
- **Notes:** 9w / 11w; 7w / 7w. Matched target-synonym control of FM07e.

### FM07m (`introductions_and_greeting_norms` | `omar_mia_trailhead_intro` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM07g`)
- **C1:** Carrying a green pack at the trailhead, Omar greets Mia, whom he hiked with for seasons.
- **C2:** Carrying a green pack at the trailhead, Omar greets Mia, whom he is meeting right now.
- **T1:** Omar skips stating his name to Mia.
- **T2:** Omar starts by stating his name to Mia.
- **Notes:** 16w / 16w; 7w / 8w. Matched irrelevant-change control adding a green pack.

---

### Sub-scenario 3.2: `shared_references_and_context` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Having shared a past event lets a listener immediately follow a brief recalled reference to it, whereas meeting someone for the first time requires background explanation.*
*Explicit conditions: Strictly two people except binding controls; C1 explicitly places both people at the recalled incident while C2 rules out prior contact; neutral regard.*
*Required background: Unexplained shorthand for private past incidents relies on shared episodic common ground.*
*Strongest alternative: General world knowledge heuristic; excluded by referring to private, specific past incidents.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve common-ground comprehension.*

### FM08a (`shared_references_and_context` | `hana_ravi_ferry_breakdown` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_shared_ferry` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM09b` | `setting=household`)
- **C1:** Hana recalls last summer's ferry breakdown to Ravi, who was stranded with her.
- **C2:** Hana recalls last summer's ferry breakdown to Ravi, who only just met her.
- **T1:** Ravi immediately remembers the ferry breakdown Hana means.
- **T2:** Ravi asks about the ferry breakdown Hana means.
- **Notes:** 13w / 13w; 8w / 8w. Relative clause contrasting co-present companion vs newly met guest; forward match for FM09b and parent for FM08j.

### FM08b (`shared_references_and_context` | `priya_eli_rain_delay` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_rain_delay` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Priya recalls last autumn's rain delay. She and Eli played that tournament together.
- **C2:** Priya recalls last autumn's rain delay. She and Eli are meeting for the first time.
- **T1:** Eli follows Priya's brief reference without background.
- **T2:** Eli follows Priya's brief reference with background.
- **Notes:** 13w / 15w; 7w / 7w. Event-first two-sentence split for tournament rain delay; parent for FM08i.

### FM08c (`shared_references_and_context` | `leo_maya_server_outage` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_shared_outage` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM09c` | `setting=workplace`)
- **C1:** Leo recalls the midnight server outage to Maya, who fixed it alongside him.
- **C2:** Leo recalls the midnight server outage to Maya, who only met him today.
- **T1:** Maya already understands Leo's shorthand about the outage.
- **T2:** Maya needs help understanding Leo's shorthand about the outage.
- **Notes:** 13w / 13w; 8w / 9w. Shared repair of a server outage versus first contact today; forward match for FM09c and parent for FM08k.

### FM08d (`shared_references_and_context` | `nora_ben_flooded_lab` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_lab_flood` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** When Nora recalls the flooded chemistry lab, classmate Ben stood right next to her then.
- **C2:** When Nora recalls the flooded chemistry lab, classmate Ben is meeting her for the first time.
- **T1:** Ben recalls the lab flood Nora describes.
- **T2:** Ben asks about the lab flood Nora describes.
- **Notes:** 15w / 16w; 7w / 8w. Subordinate When-clause for shared lab incident vs first meeting.

### FM08e (`shared_references_and_context` | `zara_jude_cafe_powercut` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_cafe_powercut` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Zara recalls the winter power cut to Jude, who waited with her then.
- **C2:** Zara recalls the winter power cut to Jude, who met her only today.
- **T1:** Jude remembers the winter power cut Zara means.
- **T2:** Jude asks about the winter power cut Zara means.
- **Notes:** 13w / 13w; 8w / 9w. Shared memory of a power cut versus a first meeting.

### FM08f (`shared_references_and_context` | `owen_amina_snowed_train` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_snowed_train` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Having shared the snowed-in train ride last year, Owen recalls the stranded car to Amina.
- **C2:** Taking their very first train ride today, Owen recalls the stranded car to Amina.
- **T1:** Amina recognizes the stranded car Owen recalls.
- **T2:** Amina asks about the stranded car Owen recalls.
- **Notes:** 15w / 14w; 7w / 8w. Participial opener for shared winter transit memory; parent for FM08l.

### FM08g (`shared_references_and_context` | `kate_rosa_washed_footbridge` | `history_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=fm_trail_footbridge` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kate recalls the washed-out footbridge to Rosa, who crossed the river with her that autumn.
- **C2:** Kate recalls the washed-out footbridge to Rosa, who is meeting her at the trail today.
- **T1:** Rosa immediately follows Kate's brief story.
- **T2:** Rosa asks about Kate's brief story.
- **Notes:** 15w / 15w; 6w / 6w. Subject-first relative clause for shared trail crossing vs first meeting.

### FM08h (`shared_references_and_context` | `kenji_ali_omar_fire_drill` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=fm_fire_drill_bind` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=contact_history` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kenji recalls the office fire drill to Ali, who waited alongside him, and new hire Omar.
- **C2:** Kenji recalls the office fire drill to Omar, who waited alongside him, and new hire Ali.
- **T1:** Ali immediately recalls the drill Kenji means.
- **T2:** Omar immediately recalls the drill Kenji means.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag binding control swapping co-present coworker vs new hire.

### FM08i (`shared_references_and_context` | `priya_eli_rain_delay` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM08b`)
- **C1:** She and Eli played that tournament together. Priya recalls last autumn's rain delay.
- **C2:** She and Eli are meeting for the first time. Priya recalls last autumn's rain delay.
- **T1:** Eli follows Priya's brief reference without background.
- **T2:** Eli follows Priya's brief reference with background.
- **Notes:** 13w / 15w; 7w / 7w. Matched clause-order control of FM08b preserving exact word bags.

### FM08j (`shared_references_and_context` | `hana_ravi_ferry_breakdown` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM08a`)
- **C1:** Hana recalled last summer's ferry breakdown to Ravi, who was stranded with her.
- **C2:** Hana recalled last summer's ferry breakdown to Ravi, who only just met her.
- **T1:** Ravi immediately remembered the ferry breakdown Hana meant.
- **T2:** Ravi asked about the ferry breakdown Hana meant.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense control of FM08a updating both contexts and targets.

### FM08k (`shared_references_and_context` | `leo_maya_server_outage` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM08c`)
- **C1:** Leo recalls the midnight server outage to Maya, who fixed it alongside him.
- **C2:** Leo recalls the midnight server outage to Maya, who only met him today.
- **T1:** Maya immediately remembers the outage Leo describes.
- **T2:** Maya asks about the outage Leo describes.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of FM08c.

### FM08l (`shared_references_and_context` | `owen_amina_snowed_train` | `history_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=FM08f`)
- **C1:** In a wool coat, having shared the snowed-in train ride last year, Owen recalls the stranded car to Amina.
- **C2:** In a wool coat, taking their very first train ride today, Owen recalls the stranded car to Amina.
- **T1:** Amina recognizes the stranded car Owen recalls.
- **T2:** Amina asks about the stranded car Owen recalls.
- **Notes:** 19w / 18w; 7w / 8w. Matched irrelevant-change control adding a wool coat.

---

### Sub-scenario 3.3: `reverse_common_ground_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Skipping introductions at a planned meeting or finishing a recalled private story diagnoses shared prior history, whereas giving one's name or asking what happened diagnoses meeting without shared history.*
*Explicit conditions: Strictly two people except binding controls; zero explicit relational labels in contexts; C1 shows unmistakable proof of shared memory rather than polite nodding.*
*Required background: Finishing someone's recalled story or acting on unexplained private shorthand requires prior shared experience.*
*Strongest alternative: Generic warmth or politeness; excluded because both contexts depict cooperative everyday conversation.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse common-ground diagnoses.*

### FM09a (`reverse_common_ground_diagnosis` | `clara_owen_cafe_intro_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_intro_norms` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM07a` | `setting=shop_cafe`)
- **C1:** Arriving for coffee, Clara greets Owen and skips introductions.
- **C2:** Arriving for coffee, Clara greets Owen and introduces herself.
- **T1:** Clara and Owen have met before today.
- **T2:** Clara and Owen are meeting for the first time.
- **Notes:** 9w / 9w; 7w / 9w. Prior contact inferred from skipping or giving an introduction on arrival; reverse match for FM07a and parent for FM09k.

### FM09b (`reverse_common_ground_diagnosis` | `jude_zara_bridge_story_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_shared_ferry` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM08a` | `setting=outdoor_nature`)
- **C1:** On the trail, Jude recalls the autumn bridge washout and Zara finishes the story.
- **C2:** On the trail, Jude recalls the autumn bridge washout and Zara asks what happened.
- **T1:** Jude and Zara have hiked together before.
- **T2:** Jude and Zara have never hiked together.
- **Notes:** 14w / 14w; 7w / 7w. Reverse diagnosis from finishing recalled story vs asking; reverse match for FM08a and parent for FM09i.

### FM09c (`reverse_common_ground_diagnosis` | `ravi_mia_server_crash_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_shared_outage` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=FM08c` | `setting=workplace`)
- **C1:** Ravi recalls the midnight server crash and Mia immediately adds a detail.
- **C2:** Ravi recalls the midnight server crash and Mia asks when that happened.
- **T1:** Ravi and Mia are longtime colleagues.
- **T2:** Ravi and Mia are brand-new colleagues.
- **Notes:** 12w / 12w; 6w / 6w. Reverse diagnosis from adding detail to recalled crash; reverse match for FM08c and parent for FM09j.

### FM09d (`reverse_common_ground_diagnosis` | `hana_ben_burnt_pie_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_burnt_pie_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Washing dishes, Hana recalls the burnt holiday pie and Ben laughs and remembers the smoke.
- **C2:** Washing dishes, Hana recalls the burnt holiday pie and Ben asks when that pie burned.
- **T1:** Hana and Ben have shared past family dinners.
- **T2:** Hana and Ben have never shared family dinners.
- **Notes:** 15w / 15w; 8w / 8w. Participial opener for recalling shared dinner mishap vs asking when it happened.

### FM09e (`reverse_common_ground_diagnosis` | `leo_priya_library_carrel_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_carrel_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before class, Leo tells Priya to meet at the old carrel and she heads right there.
- **C2:** Before class, Leo tells Priya to meet at the old carrel and she asks where it is.
- **T1:** Leo and Priya have shared past study sessions.
- **T2:** Leo and Priya have never shared study sessions.
- **Notes:** 16w / 17w; 8w / 8w. Fronted Before-phrase for unexplained shared study spot vs asking directions.

### FM09f (`reverse_common_ground_diagnosis` | `nora_eli_flooded_underpass_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_underpass_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** When Nora recalls the flooded train underpass, Eli chimes in about the long detour.
- **C2:** When Nora recalls the flooded train underpass, Eli asks where the flooding took place.
- **T1:** Nora and Eli are regular commuting partners.
- **T2:** Nora and Eli are first-time commuting partners.
- **Notes:** 14w / 14w; 7w / 7w. Subordinate When-clause for chiming in on recalled commute detour; parent for FM09l.

### FM09g (`reverse_common_ground_diagnosis` | `sam_kate_corner_play_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=fm_corner_play_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Sam calls out the quick corner play and Kate immediately moves into position.
- **C2:** Sam calls out the quick corner play and Kate stops to ask what it means.
- **T1:** Sam and Kate have trained on this court before.
- **T2:** Sam and Kate have never trained on this court.
- **Notes:** 13w / 15w; 9w / 9w. Subject-first clause for acting on shared play call vs asking what it means.

### FM09h (`reverse_common_ground_diagnosis` | `rosa_maya_amina_tent_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=fm_tent_bind_rev` | `queried_property=familiarity` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** At dinner, Rosa recalls the flooded tent as Maya finishes the story while Amina asks.
- **C2:** At dinner, Rosa recalls the flooded tent as Amina finishes the story while Maya asks.
- **T1:** Rosa has camped with Maya before.
- **T2:** Rosa has camped with Amina before.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag reverse binding control swapping who finishes the recalled story.

### FM09i (`reverse_common_ground_diagnosis` | `jude_zara_bridge_story_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=FM09b`)
- **C1:** Jude recalls the autumn bridge washout on the trail and Zara finishes the story.
- **C2:** Jude recalls the autumn bridge washout on the trail and Zara asks what happened.
- **T1:** Jude and Zara have hiked together before.
- **T2:** Jude and Zara have never hiked together.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of FM09b preserving exact word bags.

### FM09j (`reverse_common_ground_diagnosis` | `ravi_mia_server_crash_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FM09c`)
- **C1:** Ravi recalled the midnight server crash and Mia immediately added a detail.
- **C2:** Ravi recalled the midnight server crash and Mia asked when that happened.
- **T1:** Ravi and Mia were longtime colleagues.
- **T2:** Ravi and Mia were brand-new colleagues.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of FM09c updating both contexts and targets.

### FM09k (`reverse_common_ground_diagnosis` | `clara_owen_cafe_intro_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM09a`)
- **C1:** Arriving for coffee, Clara greets Owen and skips introductions.
- **C2:** Arriving for coffee, Clara greets Owen and introduces herself.
- **T1:** Clara already knew Owen when she arrived.
- **T2:** Clara first met Owen when she arrived.
- **Notes:** 9w / 9w; 7w / 7w. Matched target-synonym control of FM09a.

### FM09l (`reverse_common_ground_diagnosis` | `nora_eli_flooded_underpass_rev` | `common_ground_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM09f`)
- **C1:** Holding a coffee mug when Nora recalls the flooded train underpass, Eli chimes in about the long detour.
- **C2:** Holding a coffee mug when Nora recalls the flooded train underpass, Eli asks where the flooding took place.
- **T1:** Nora and Eli are regular commuting partners.
- **T2:** Nora and Eli are first-time commuting partners.
- **Notes:** 18w / 18w; 7w / 7w. Matched irrelevant-change control adding a coffee mug.

---

## Skill 4: `familiarity_cue_dissociation` (`FM10a–FM12p`, 3 sub-scenarios, 41 pairs; 2 grids)

*Plain definition: Tests whether epistemic familiarity judgments track actual history and sensory modality of contact under two-cue conflicts—separating familiarity from personal regard (`FM10` grid), formal rank or physical proximity (`FM11` grid), and raw duration without matching sensory access.*

### Sub-scenario 4.1: `familiarity_vs_affiliation` (12 pairs: 8 core + 4 ctrl; Grid `FM10`)
*Plain goal: Epistemic knowledge of someone's reactions, habits, or voice follows contact history even when longtime acquaintances strongly dislike each other and newly met people genuinely like each other.*
*Explicit conditions: Two-cue scenes crossing duration of contact against positive vs. negative personal regard across varied contrastive frames.*
*Required background: Familiarity is epistemic while affiliation is evaluative; disliked longtime peers still know each other far better than warm strangers.*
*Strongest alternative: Valence/warmth heuristic predicting epistemic knowledge whenever two people like each other.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target synonyms preserve familiarity predictions.*

### FM10a (`familiarity_vs_affiliation` | `maya_leo_grid_aligned` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FM10b` | `grid=FM10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=fm_fam_vs_aff` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya and Leo shared a studio over several seasons and genuinely like each other.
- **C2:** Maya and Leo met at orientation this morning and strongly dislike each other.
- **T1:** Maya anticipates how Leo responds under pressure.
- **T2:** Maya wonders how Leo responds under pressure.
- **Notes:** 14w / 13w; 7w / 7w. Grid FM10 aligned cell, familiarity first; parent for FM10c.

### FM10b (`familiarity_vs_affiliation` | `maya_leo_grid_conflicting` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FM10a` | `grid=FM10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=fm_fam_vs_aff` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya and Leo shared a studio over several seasons and strongly dislike each other.
- **C2:** Maya and Leo met at orientation this morning and genuinely like each other.
- **T1:** Maya anticipates how Leo responds under pressure.
- **T2:** Maya wonders how Leo responds under pressure.
- **Notes:** 14w / 13w; 7w / 7w. Grid FM10 conflicting cell, familiarity first; parent for FM10d.

### FM10c (`familiarity_vs_affiliation` | `maya_leo_grid_aligned` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=FM10a` | `grid=FM10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo genuinely like each other and shared a studio over several seasons.
- **C2:** Maya and Leo strongly dislike each other and met at orientation this morning.
- **T1:** Maya anticipates how Leo responds under pressure.
- **T2:** Maya wonders how Leo responds under pressure.
- **Notes:** 14w / 13w; 7w / 7w. Grid FM10 aligned cell, regard first preserving exact word bags.

### FM10d (`familiarity_vs_affiliation` | `maya_leo_grid_conflicting` | `history_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=FM10b` | `grid=FM10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo strongly dislike each other and shared a studio over several seasons.
- **C2:** Maya and Leo genuinely like each other and met at orientation this morning.
- **T1:** Maya anticipates how Leo responds under pressure.
- **T2:** Maya wonders how Leo responds under pressure.
- **Notes:** 14w / 13w; 7w / 7w. Grid FM10 conflicting cell, regard first preserving exact word bags.

### FM10e (`familiarity_vs_affiliation` | `ben_ali_rival_voice` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_rival_voice` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Though Ben resents Ali, they have competed in the same league for many seasons.
- **C2:** Though Ben admires Ali, they are competing in the same league for the first time.
- **T1:** Ben recognizes Ali's voice across the court.
- **T2:** Ben wonders whose voice calls across the court.
- **Notes:** 14w / 15w; 7w / 8w. Conflicting dislike-veteran vs warm-newcomer voice recognition; parent for FM10k.

### FM10f (`familiarity_vs_affiliation` | `rosa_clara_feuding_neighbor` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_feuding_routine` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Rosa argues constantly with Clara, yet they have lived in the duplex for months.
- **C2:** Rosa chats warmly with Clara, yet they first met in the duplex this morning.
- **T1:** Rosa anticipates Clara's morning routine.
- **T2:** Rosa guesses Clara's morning routine.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting feuding longtime neighbor vs warm new neighbor.

### FM10g (`familiarity_vs_affiliation` | `kate_priya_study_clash` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_clash_study` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Kate clashes with Priya, but they have shared a chemistry bench for several months.
- **C2:** Kate gets along warmly with Priya, but they first met at the bench today.
- **T1:** Kate remembers how Priya organizes lab notes.
- **T2:** Kate asks how Priya organizes lab notes.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting clashing labmates vs warm first-day classmates; parent for FM10l.

### FM10h (`familiarity_vs_affiliation` | `hana_omar_grumpy_regular` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_grumpy_regular` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Omar is always rude to barista Hana, while ordering at her cafe every morning.
- **C2:** Omar is remarkably kind to barista Hana, while visiting her cafe for the first time.
- **T1:** Hana remembers Omar's usual coffee order.
- **T2:** Hana asks Omar for his coffee order.
- **Notes:** 14w / 15w; 6w / 7w. Conflicting rude regular vs kind first-time cafe customer.

### FM10i (`familiarity_vs_affiliation` | `zara_sam_commute_grudge` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_commute_grudge` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Zara and Sam dislike each other. Still, they have ridden the same bus for months.
- **C2:** Zara and Sam like each other. Still, they are sharing the bus for the first time.
- **T1:** Zara finds Sam's face familiar at the stop.
- **T2:** Zara finds Sam's face unfamiliar at the stop.
- **Notes:** 15w / 16w; 8w / 8w. Two-sentence conflict contrasting disliked regular rider vs liked newcomer.

### FM10j (`familiarity_vs_affiliation` | `jude_owen_trail_rivals` | `history_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_trail_rivals` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Even though Jude dislikes Owen, they have hiked the ridge trail for several seasons.
- **C2:** Even though Jude admires Owen, they are hiking the ridge trail for the first time.
- **T1:** Jude predicts Owen's usual hiking pace.
- **T2:** Jude guesses Owen's usual hiking pace.
- **Notes:** 14w / 15w; 6w / 6w. Conflicting disliked veteran hiker vs admired first-time hiking partner.

### FM10k (`familiarity_vs_affiliation` | `ben_ali_rival_voice` | `history_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM10e`)
- **C1:** Though Ben resented Ali, they had competed in the same league for many seasons.
- **C2:** Though Ben admired Ali, they were competing in the same league for the first time.
- **T1:** Ben recognized Ali's voice across the court.
- **T2:** Ben wondered whose voice called across the court.
- **Notes:** 14w / 15w; 7w / 8w. Matched past-tense control of FM10e updating both contexts and targets.

### FM10l (`familiarity_vs_affiliation` | `kate_priya_study_clash` | `history_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM10g`)
- **C1:** Kate clashes with Priya, but they have shared a chemistry bench for several months.
- **C2:** Kate gets along warmly with Priya, but they first met at the bench today.
- **T1:** Kate already understands Priya's note system.
- **T2:** Kate asks about Priya's note system.
- **Notes:** 14w / 14w; 6w / 6w. Matched target-synonym control of FM10g.

---

### Sub-scenario 4.2: `familiarity_vs_status_or_proximity` (13 pairs: 8 core + 5 ctrl; Grid `FM11`)
*Plain goal: Knowing another person's habits, voice, or tastes tracks prior contact history rather than formal rank, seniority, or immediate physical proximity.*
*Explicit conditions: High-rank or nearby newcomers paired symmetrically against lower-rank or more distant longtime acquaintances.*
*Required background: Seniority and current seating distance do not create epistemic familiarity without shared history.*
*Strongest alternative: Status or proximity shortcut assuming a manager or nearby seatmate is better known.*
*Expected invariant: Swapping mention order with exact word multisets, past tense, target synonyms, and irrelevant details preserve familiarity judgments.*

### FM11a (`familiarity_vs_status_or_proximity` | `nora_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FM11b` | `grid=FM11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=fm_fam_vs_rank` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Director Maya trained with Nora for several months, while intern Leo joined Nora today.
- **C2:** Director Leo trained with Nora for several months, while intern Maya joined Nora today.
- **T1:** Nora knows Maya's work habits.
- **T2:** Nora knows Leo's work habits.
- **Notes:** 14w / 14w; 5w / 5w. Grid FM11 aligned cell, correct first; parent for FM11c.

### FM11b (`familiarity_vs_status_or_proximity` | `nora_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FM11a` | `grid=FM11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=fm_fam_vs_rank` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Intern Maya trained with Nora for several months, while director Leo joined Nora today.
- **C2:** Intern Leo trained with Nora for several months, while director Maya joined Nora today.
- **T1:** Nora knows Maya's work habits.
- **T2:** Nora knows Leo's work habits.
- **Notes:** 14w / 14w; 5w / 5w. Grid FM11 conflicting cell, correct first; parent for FM11d.

### FM11c (`familiarity_vs_status_or_proximity` | `nora_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=FM11a` | `grid=FM11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Intern Leo joined Nora today, while director Maya trained with Nora for several months.
- **C2:** Intern Maya joined Nora today, while director Leo trained with Nora for several months.
- **T1:** Nora knows Maya's work habits.
- **T2:** Nora knows Leo's work habits.
- **Notes:** 14w / 14w; 5w / 5w. Grid FM11 aligned cell, correct second preserving exact word bags.

### FM11d (`familiarity_vs_status_or_proximity` | `nora_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=FM11b` | `grid=FM11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Director Leo joined Nora today, while intern Maya trained with Nora for several months.
- **C2:** Director Maya joined Nora today, while intern Leo trained with Nora for several months.
- **T1:** Nora knows Maya's work habits.
- **T2:** Nora knows Leo's work habits.
- **Notes:** 14w / 14w; 5w / 5w. Grid FM11 conflicting cell, correct second preserving exact word bags.

### FM11e (`familiarity_vs_status_or_proximity` | `sam_captain_vs_reserve` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_captain_vs_reserve` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Reserve player Ben practiced with Sam all season, while new captain Eli arrived today.
- **C2:** Reserve player Eli practiced with Sam all season, while new captain Ben arrived today.
- **T1:** Sam recognizes Ben's voice immediately.
- **T2:** Sam recognizes Eli's voice immediately.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting reserve veteran vs new captain voice recognition; parent for FM11k.

### FM11f (`familiarity_vs_status_or_proximity` | `amina_dean_vs_junior` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_dean_vs_junior` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Freshman Mia studied with Amina for months, while new dean Clara arrived today.
- **C2:** Freshman Clara studied with Amina for months, while new dean Mia arrived today.
- **T1:** Amina remembers Mia's study schedule.
- **T2:** Amina remembers Clara's study schedule.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting junior study partner vs newly arrived dean.

### FM11g (`familiarity_vs_status_or_proximity` | `ravi_bus_seatmate_proximity` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_bus_proximity` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** First-time rider Omar sits right next to Ravi, while longtime commuter Kenji stands farther back.
- **C2:** First-time rider Kenji sits right next to Ravi, while longtime commuter Omar stands farther back.
- **T1:** Ravi greets Kenji by name first.
- **T2:** Ravi greets Omar by name first.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting immediate bus seatmate vs longtime commuter farther back; parent for FM11l.

### FM11h (`familiarity_vs_status_or_proximity` | `hana_manager_vs_regular` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_cafe_rank_conflict` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** New manager Jude just started at the cafe, while regular Kate has visited Hana for months.
- **C2:** New manager Kate just started at the cafe, while regular Jude has visited Hana for months.
- **T1:** Hana remembers Kate's favorite tea.
- **T2:** Hana remembers Jude's favorite tea.
- **Notes:** 16w / 16w; 5w / 5w. Conflicting new cafe manager vs regular customer.

### FM11i (`familiarity_vs_status_or_proximity` | `rosa_guest_vs_housemate` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_home_proximity` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** First-time visitor Priya sits right across from Rosa, while longtime housemate Zara calls from upstairs.
- **C2:** First-time visitor Zara sits right across from Rosa, while longtime housemate Priya calls from upstairs.
- **T1:** Rosa remembers Zara's food dislikes.
- **T2:** Rosa remembers Priya's food dislikes.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting nearby first-time guest vs longtime housemate upstairs; parent for FM11m.

### FM11j (`familiarity_vs_status_or_proximity` | `owen_guide_vs_hiker` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_guide_vs_hiker` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** New guide Ali leads ahead of Owen today, while longtime hiker Leo has walked with Owen for seasons.
- **C2:** New guide Leo leads ahead of Owen today, while longtime hiker Ali has walked with Owen for seasons.
- **T1:** Owen anticipates Leo's usual trail pace.
- **T2:** Owen anticipates Ali's usual trail pace.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting newly assigned trail guide vs longtime hiking companion.

### FM11k (`familiarity_vs_status_or_proximity` | `sam_captain_vs_reserve` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM11e`)
- **C1:** Reserve player Ben had practiced with Sam all season, while new captain Eli arrived that day.
- **C2:** Reserve player Eli had practiced with Sam all season, while new captain Ben arrived that day.
- **T1:** Sam recognized Ben's voice immediately.
- **T2:** Sam recognized Eli's voice immediately.
- **Notes:** 16w / 16w; 5w / 5w. Matched past-tense control of FM11e updating both contexts and targets.

### FM11l (`familiarity_vs_status_or_proximity` | `ravi_bus_seatmate_proximity` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM11g`)
- **C1:** First-time rider Omar sits right next to Ravi, while longtime commuter Kenji stands farther back.
- **C2:** First-time rider Kenji sits right next to Ravi, while longtime commuter Omar stands farther back.
- **T1:** Ravi recognizes Kenji across the bus.
- **T2:** Ravi recognizes Omar across the bus.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym control of FM11g.

### FM11m (`familiarity_vs_status_or_proximity` | `rosa_guest_vs_housemate` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM11i`)
- **C1:** Pouring tea, first-time visitor Priya sits right across from Rosa, while longtime housemate Zara calls from upstairs.
- **C2:** Pouring tea, first-time visitor Zara sits right across from Rosa, while longtime housemate Priya calls from upstairs.
- **T1:** Rosa remembers Zara's food dislikes.
- **T2:** Rosa remembers Priya's food dislikes.
- **Notes:** 17w / 17w; 5w / 5w. Matched irrelevant-change control adding pouring tea.

---

### Sub-scenario 4.3: `contact_modality_vs_duration` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Shorter contact through the matching sensory channel enables recognizing a person's face, voice, or handwriting better than years of contact through a non-matching medium.*
*Explicit conditions: Longer duration paired with a mismatched channel vs. shorter duration paired with the target modality.*
*Required background: Sensory recognition requires exposure to the specific perceptual cue, not merely long correspondence.*
*Strongest alternative: Raw-duration shortcut favoring whoever has been known longer regardless of medium.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve modality-over-duration judgments.*

### FM12a (`contact_modality_vs_duration` | `ravi_clara_mia_email_video` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_email_vs_video_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Ravi emailed Clara for years and joined daily video calls with Mia this month.
- **C2:** Ravi emailed Mia for years and joined daily video calls with Clara this month.
- **T1:** Ravi recognizes Mia's face first.
- **T2:** Ravi recognizes Clara's face first.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting years of email vs recent daily video calls; parent for FM12i.

### FM12b (`contact_modality_vs_duration` | `kate_sam_phone_vs_email` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_phone_vs_email_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate stayed in touch with Sam only by phone calls this week.
- **C2:** Kate stayed in touch with Sam only by typed emails for years.
- **T1:** Kate recognizes Sam's voice on the line.
- **T2:** Kate asks whose voice is on the line.
- **Notes:** 12w / 12w; 7w / 8w. Conflicting one week of phone calls vs years of typed emails; parent for FM12j.

### FM12c (`contact_modality_vs_duration` | `nora_ben_notes_vs_chat` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_handwriting_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora shared only handwritten study notes with Ben this week.
- **C2:** Nora shared only typed study notes with Ben for several semesters.
- **T1:** Nora recognizes Ben's handwriting on the page.
- **T2:** Nora asks whose handwriting is on the page.
- **Notes:** 10w / 11w; 7w / 8w. Conflicting recent handwritten notes vs semesters of typed notes; parent for FM12k.

### FM12d (`contact_modality_vs_duration` | `hana_eli_memos_vs_letters` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_bakery_memo_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana swapped voice memos with Eli this month before he ordered at her bakery counter.
- **C2:** Hana swapped mailed letters with Eli for years before he ordered at her bakery counter.
- **T1:** Hana immediately recognizes Eli's voice at the counter.
- **T2:** Hana does not recognize Eli's voice at the counter.
- **Notes:** 15w / 15w; 8w / 9w. Conflicting recent voice memos vs years of mailed letters; parent for FM12l.

### FM12e (`contact_modality_vs_duration` | `leo_zara_bus_vs_phone` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_bus_face_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Leo shared the morning bus with Zara all week instead of calling her.
- **C2:** Leo spoke by phone with Zara for many seasons instead of seeing her.
- **T1:** Leo recognizes Zara's face on the platform.
- **T2:** Leo walks past Zara on the platform.
- **Notes:** 13w / 13w; 7w / 7w. Conflicting one week on the bus vs seasons of phone calls.

### FM12f (`contact_modality_vs_duration` | `priya_kenji_voice_vs_text_chess` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_chess_voice_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Priya played online chess with Kenji over voice chat all week before meeting him.
- **C2:** Priya played online chess with Kenji over text chat for years before meeting him.
- **T1:** Priya finds Kenji's voice familiar at the tournament.
- **T2:** Priya finds Kenji's voice unfamiliar at the tournament.
- **Notes:** 14w / 14w; 8w / 8w. Conflicting recent voice-chat matches vs years of text-only chess.

### FM12g (`contact_modality_vs_duration` | `jude_rosa_trail_vs_phone` | `channel_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_trail_face_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Jude spent time with Rosa only on weekend hikes this month before meeting at the trailhead.
- **C2:** Jude spent time with Rosa only on phone calls for months before meeting at the trailhead.
- **T1:** Jude spots Rosa's face at the trailhead.
- **T2:** Jude misses Rosa's face at the trailhead.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting weekend hikes in person vs months of phone calls.

### FM12h (`contact_modality_vs_duration` | `omar_maya_amina_penpal_shift` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=fm_penpal_shift_bind` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Omar exchanged emails with Maya for years while sharing in-person shifts with Amina this week.
- **C2:** Omar exchanged emails with Amina for years while sharing in-person shifts with Maya this week.
- **T1:** Omar recognizes Amina in the lobby.
- **T2:** Omar recognizes Maya in the lobby.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding conflict swapping longtime email contact vs recent in-person coworker.

### FM12i (`contact_modality_vs_duration` | `ravi_clara_mia_email_video` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=FM12a`)
- **C1:** Ravi joined daily video calls with Mia this month and emailed Clara for years.
- **C2:** Ravi joined daily video calls with Clara this month and emailed Mia for years.
- **T1:** Ravi recognizes Mia's face first.
- **T2:** Ravi recognizes Clara's face first.
- **Notes:** 14w / 14w; 5w / 5w. Matched clause-order control of FM12a preserving exact word bags.

### FM12j (`contact_modality_vs_duration` | `kate_sam_phone_vs_email` | `channel_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FM12b`)
- **C1:** Kate had stayed in touch with Sam only by phone calls that week.
- **C2:** Kate had stayed in touch with Sam only by typed emails for years.
- **T1:** Kate recognized Sam's voice on the line.
- **T2:** Kate asked whose voice was on the line.
- **Notes:** 13w / 13w; 7w / 8w. Matched past-tense control of FM12b updating both contexts and targets.

### FM12k (`contact_modality_vs_duration` | `nora_ben_notes_vs_chat` | `channel_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FM12c`)
- **C1:** Nora shared only handwritten study notes with Ben this week.
- **C2:** Nora shared only typed study notes with Ben for several semesters.
- **T1:** Nora recognizes Ben's script right away.
- **T2:** Nora fails to recognize Ben's script.
- **Notes:** 10w / 11w; 6w / 6w. Matched target-synonym control of FM12c.

### FM12l (`contact_modality_vs_duration` | `hana_eli_memos_vs_letters` | `channel_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=FM12d`)
- **C1:** Wearing a linen apron, Hana swapped voice memos with Eli this month before he ordered at her bakery counter.
- **C2:** Wearing a linen apron, Hana swapped mailed letters with Eli for years before he ordered at her bakery counter.
- **T1:** Hana immediately recognizes Eli's voice at the counter.
- **T2:** Hana does not recognize Eli's voice at the counter.
- **Notes:** 19w / 19w; 8w / 9w. Matched irrelevant-change control adding a linen apron.

### FM12m (`contact_modality_vs_duration` | `zara_ali_workshops_reports_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `regularity_id=fm_asym_workshop_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** For one week, Zara attended Ali's live workshops, and for years, Ali read Zara's typed reports.
- **C2:** For one week, Ali attended Zara's live workshops, and for years, Zara read Ali's typed reports.
- **T1:** Zara recognizes Ali's face in the lobby.
- **T2:** Ali recognizes Zara's face in the lobby.
- **Notes:** 16w / 16w; 7w / 7w. Two-agent directional modality-vs-duration binding control; parent for FM12o.

### FM12n (`contact_modality_vs_duration` | `kate_owen_ink_email_dur_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `regularity_id=fm_asym_ink_dur` | `queried_property=epistemic_access` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** For one week, Kate mailed ink letters to Owen, and for years, Owen emailed typed drafts to Kate.
- **C2:** For one week, Owen mailed ink letters to Kate, and for years, Kate emailed typed drafts to Owen.
- **T1:** Owen recognizes Kate's handwriting on an unsigned note.
- **T2:** Kate recognizes Owen's handwriting on an unsigned note.
- **Notes:** 18w / 18w; 8w / 8w. Two-agent directional modality-vs-duration binding control; parent for FM12p.

### FM12o (`contact_modality_vs_duration` | `zara_ali_workshops_reports_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=FM12m`)
- **C1:** For years, Ali read Zara's typed reports, and for one week, Zara attended Ali's live workshops.
- **C2:** For years, Zara read Ali's typed reports, and for one week, Ali attended Zara's live workshops.
- **T1:** Zara recognizes Ali's face in the lobby.
- **T2:** Ali recognizes Zara's face in the lobby.
- **Notes:** 16w / 16w; 7w / 7w. Matched clause-order control of FM12m flipping first-mentioned entity with exact word bags.

### FM12p (`contact_modality_vs_duration` | `kate_owen_ink_email_dur_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=FM12n`)
- **C1:** For years, Owen emailed typed drafts to Kate, and for one week, Kate mailed ink letters to Owen.
- **C2:** For years, Kate emailed typed drafts to Owen, and for one week, Owen mailed ink letters to Kate.
- **T1:** Owen recognizes Kate's handwriting on an unsigned note.
- **T2:** Kate recognizes Owen's handwriting on an unsigned note.
- **Notes:** 18w / 18w; 8w / 8w. Matched clause-order control of FM12n flipping first-mentioned entity with exact word bags.
