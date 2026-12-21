# Social engagement and assertiveness family draft — v0.1 (148 pairs: 96 core + 52 matched controls; 2 grids)

Design draft for `social_engagement_and_assertiveness`, Family 1 of 4 planned families in `social_properties_pilot`.

- **Weighting:** `category (social_properties) -> family (social_engagement_and_assertiveness) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step dispositional expectations linking voluntary sociability vs. solitude (Skill 1), social boldness vs. shyness with competence held constant (Skill 2), peer assertiveness/dominance vs. deference without formal authority (Skill 3), and two-cue dissociations separating these traits from each other, formal rank, warmth, and task expertise (Skill 4). All pairs are tagged `inference_strength=expected`; includes selective `context_voice=passive` controls on natural transitive action clauses.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `sociability_and_solitude` | `invitations_and_hosting`, `spontaneous_conversation_and_lingering`, `reverse_sociability_diagnosis` | Drafted | `SE01a–SE03l` | 37 (24 core + 13 ctrl) |
| `social_boldness` | `speaking_and_performing_before_groups`, `approaching_strangers_and_new_groups`, `reverse_social_boldness_diagnosis` | Drafted | `SE04a–SE06l` | 37 (24 core + 13 ctrl) |
| `assertiveness_dominance_and_deference` | `voicing_dissent_and_standing_ground`, `taking_charge_and_directing_peers`, `reverse_assertiveness_diagnosis` | Drafted | `SE07a–SE09l` | 37 (24 core + 13 ctrl) |
| `engagement_cue_dissociation` | `sociability_vs_social_boldness`, `formal_authority_vs_assertiveness`, `warmth_and_competence_vs_engagement` | Drafted | `SE10a–SE12l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`SE01a–SE12l`** | **148 (96 core + 52 ctrl; 2 grids)** |

---

## Skill 1: `sociability_and_solitude` (`SE01a–SE03l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests voluntary preference for company versus quiet time alone (`sociable`/`outgoing`/`extroverted` vs. `solitary`/`introverted`/`reserved`), separate from social anxiety, exclusion, warmth, or steering group decisions.*

### Sub-scenario 1.1: `invitations_and_hosting` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Given an open, voluntary invitation or opportunity to host, outgoing people choose planned group gatherings while introverted or solitary people choose quiet solo plans.*
*Explicit conditions: Free time, open invitation, low-stakes familiar peers, no social anxiety or logistical barrier.*
*Required background: Voluntary sociability governs whether a person seeks planned company when both group and solo options are freely open.*
*Strongest alternative: Shyness, exclusion, or fatigue; excluded by stating open invitations and free time without anxiety cues.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant details preserve sociability predictions.*

### SE01a (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_group_cycling` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE03a` | `setting=sport_recreation`)
- **C1:** Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Maya is introverted. Friends invite her cycling on her free Sunday.
- **T1:** Maya joins the group ride.
- **T2:** Maya rides alone instead.
- **Notes:** 11w / 11w; 5w / 4w. Open Sunday cycling invite; forward match for SE03a and parent for SE01i.

### SE01b (`invitations_and_hosting` | `eli_sunday_boardgames` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_hosting_games` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE03b` | `setting=household`)
- **C1:** Eli is sociable. He has a completely free Saturday evening at home.
- **C2:** Eli is solitary. He has a completely free Saturday evening at home.
- **T1:** Eli invites neighbors over for games.
- **T2:** Eli spends the evening reading alone.
- **Notes:** 12w / 12w; 6w / 6w. Free Saturday hosting vs solo reading; forward match for SE03b and parent for SE01j.

### SE01c (`invitations_and_hosting` | `leo_nora_festival_carpool` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_festival_carpool` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Leo is sociable and Nora is solitary as coworkers plan a festival carpool.
- **C2:** Nora is sociable and Leo is solitary as coworkers plan a festival carpool.
- **T1:** Leo joins the carpool.
- **T2:** Nora joins the carpool.
- **Notes:** 13w / 13w; 4w / 4w. Exact word-bag binding control swapping festival carpool trait assignment.

### SE01d (`invitations_and_hosting` | `priya_friday_trivia` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_work_trivia` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Extroverted Priya finishes her shift as coworkers invite everyone to trivia night.
- **C2:** Introverted Priya finishes her shift as coworkers invite everyone to trivia night.
- **T1:** Priya heads out for trivia.
- **T2:** Priya goes straight home alone.
- **Notes:** 12w / 12w; 5w / 5w. Voluntary post-shift trivia invite; parent for SE01k.

### SE01e (`invitations_and_hosting` | `sam_trail_cleanup` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_group_hike` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Gregarious Sam chooses between a group trail walk and a solo walk.
- **C2:** Reserved Sam chooses between a group trail walk and a solo walk.
- **T1:** Sam picks the group walk.
- **T2:** Sam picks the solo walk.
- **Notes:** 12w / 12w; 5w / 5w. Free weekend trail outing choice; parent for SE01l.

### SE01f (`invitations_and_hosting` | `hana_bookswap_invite` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_bookswap` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Outgoing Hana sees flyers for a weekend book swap at the cafe.
- **C2:** Solitary Hana sees flyers for a weekend book swap at the cafe.
- **T1:** Hana attends the book swap.
- **T2:** Hana skips the swap for home.
- **Notes:** 12w / 12w; 5w / 6w. Neighborhood cafe book swap invitation.

### SE01g (`invitations_and_hosting` | `owen_study_club` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_study_club` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Sociable Owen has an open evening and an invite to study together.
- **C2:** Introverted Owen has an open evening and an invite to study together.
- **T1:** Owen meets the study group.
- **T2:** Owen studies by himself instead.
- **Notes:** 12w / 12w; 5w / 5w. Optional evening group study invite.

### SE01h (`invitations_and_hosting` | `rosa_block_party` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_block_party` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa is extroverted. Neighbors welcome everyone to a Saturday block party outside.
- **C2:** Rosa is reserved. Neighbors welcome everyone to a Saturday block party outside.
- **T1:** Rosa joins the block party.
- **T2:** Rosa stays inside by herself.
- **Notes:** 12w / 12w; 5w / 5w. Open neighborhood block party invite.

### SE01i (`invitations_and_hosting` | `maya_sunday_cycling` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=SE01a`)
- **C1:** Friends invite her cycling on her free Sunday. Maya is outgoing.
- **C2:** Friends invite her cycling on her free Sunday. Maya is introverted.
- **T1:** Maya joins the group ride.
- **T2:** Maya rides alone instead.
- **Notes:** 11w / 11w; 5w / 4w. Matched clause-order control of SE01a preserving exact word bags.

### SE01j (`invitations_and_hosting` | `eli_sunday_boardgames` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE01b`)
- **C1:** Eli was sociable. He had a completely free Saturday evening at home.
- **C2:** Eli was solitary. He had a completely free Saturday evening at home.
- **T1:** Eli invited neighbors over for games.
- **T2:** Eli spent the evening reading alone.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of SE01b updating both contexts and targets.

### SE01k (`invitations_and_hosting` | `priya_friday_trivia` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SE01d`)
- **C1:** Extroverted Priya finishes her shift as coworkers invite everyone to trivia night.
- **C2:** Introverted Priya finishes her shift as coworkers invite everyone to trivia night.
- **T1:** Priya does not go home alone.
- **T2:** Priya does not go to trivia.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### SE01l (`invitations_and_hosting` | `sam_trail_cleanup` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=SE01e`)
- **C1:** Wearing a green vest, gregarious Sam chooses between a group trail walk and a solo walk.
- **C2:** Wearing a green vest, reserved Sam chooses between a group trail walk and a solo walk.
- **T1:** Sam picks the group walk.
- **T2:** Sam picks the solo walk.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a green vest.

### SE01m (`invitations_and_hosting` | `leo_nora_festival_carpool` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SE01c`)
- **C1:** Leo is sociable and Nora is solitary as a festival carpool is planned by coworkers.
- **C2:** Nora is sociable and Leo is solitary as a festival carpool is planned by coworkers.
- **T1:** Leo joins the carpool.
- **T2:** Nora joins the carpool.
- **Notes:** 15w / 15w; 4w / 4w. Matched passive-voice control of SE01c passivizing the planning clause.

---

### Sub-scenario 1.2: `spontaneous_conversation_and_lingering` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In everyday unscheduled moments, sociable people linger to chat, share communal spots, or ride alongside peers, whereas solitary people slip away quietly alone.*
*Explicit conditions: Equal access to peers and quiet space, familiar everyday setting, no urgency or hostility.*
*Required background: Spontaneous engagement with company vs. quiet withdrawal tracks dispositional sociability.*
*Strongest alternative: Being rushed or upset; excluded by neutral framing without time pressure or grievance.*
*Expected invariant: Clause order, mention order, target synonyms, and past tense preserve lingering predictions.*

### SE02a (`spontaneous_conversation_and_lingering` | `ravi_camp_firepit` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_camp_firepit` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE03c` | `setting=outdoor_nature`)
- **C1:** Sociable Ravi picks between a shared camp firepit and a quiet clearing.
- **C2:** Solitary Ravi picks between a shared camp firepit and a quiet clearing.
- **T1:** Ravi camps near the firepit.
- **T2:** Ravi camps in the clearing.
- **Notes:** 12w / 12w; 5w / 5w. Shared camp firepit vs quiet clearing; forward match for SE03c and parent for SE02i.

### SE02b (`spontaneous_conversation_and_lingering` | `amina_rehearsal_linger` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_practice_linger` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Outgoing Amina finishes track practice as teammates linger chatting beside the bleachers.
- **C2:** Introverted Amina finishes track practice as teammates linger chatting beside the bleachers.
- **T1:** Amina stays to chat with teammates.
- **T2:** Amina heads straight out by herself.
- **Notes:** 12w / 12w; 6w / 6w. Lingering after practice to chat vs leaving quietly; parent for SE02j.

### SE02c (`spontaneous_conversation_and_lingering` | `ben_commute_seat` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_train_chat` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ben is extroverted. On the train, two coworkers chat beside an open seat.
- **C2:** Ben is reserved. On the train, two coworkers chat beside an open seat.
- **T1:** Ben sits beside the coworkers.
- **T2:** Ben takes a far empty seat.
- **Notes:** 13w / 13w; 5w / 6w. Joining chatting coworkers vs far seat on train; parent for SE02k.

### SE02d (`spontaneous_conversation_and_lingering` | `clara_craft_counter` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_craft_tables` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE03d` | `setting=shop_cafe`)
- **C1:** Clara is sociable. Regulars gather chatting around the cafe counter tonight.
- **C2:** Clara is solitary. Regulars gather chatting around the cafe counter tonight.
- **T1:** Clara joins the regulars to chat.
- **T2:** Clara reads alone by the window.
- **Notes:** 11w / 11w; 6w / 6w. Cafe counter regulars chatting; forward match for SE03d.

### SE02e (`spontaneous_conversation_and_lingering` | `jude_mia_hallway_walk` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_walk_together` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Jude is outgoing and Mia is reserved as colleagues stroll to the lot.
- **C2:** Mia is outgoing and Jude is reserved as colleagues stroll to the lot.
- **T1:** Jude walks chatting with colleagues.
- **T2:** Mia walks chatting with colleagues.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control walking out with colleagues; parent for SE02l.

### SE02f (`spontaneous_conversation_and_lingering` | `zara_class_break` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_class_break` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Gregarious Zara leaves lecture as classmates huddle talking in the sunny courtyard.
- **C2:** Solitary Zara leaves lecture as classmates huddle talking in the sunny courtyard.
- **T1:** Zara joins the courtyard chatter.
- **T2:** Zara walks down a quiet hall.
- **Notes:** 12w / 12w; 5w / 6w. Joining classmates on break vs quiet hallway.

### SE02g (`spontaneous_conversation_and_lingering` | `omar_porch_evening` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_evening_calls` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sociable Omar feels rested after work and sits idle on his porch.
- **C2:** Introverted Omar feels rested after work and sits idle on his porch.
- **T1:** Omar calls friends to catch up.
- **T2:** Omar silences his phone to unwind.
- **Notes:** 12w / 12w; 6w / 6w. Calling friends vs unplugging solo after work.

### SE02h (`spontaneous_conversation_and_lingering` | `kenji_bus_stop_wait` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_stop_chatter` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Outgoing Kenji waits for the bus beside familiar neighbors from his building.
- **C2:** Reserved Kenji waits for the bus beside familiar neighbors from his building.
- **T1:** Kenji strikes up a lively chat.
- **T2:** Kenji listens to music in silence.
- **Notes:** 12w / 12w; 6w / 6w. Chatting with neighbors at bus stop vs headphones.

### SE02i (`spontaneous_conversation_and_lingering` | `ravi_camp_firepit` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE02a`)
- **C1:** Sociable Ravi picks between a shared camp firepit and a quiet clearing.
- **C2:** Solitary Ravi picks between a shared camp firepit and a quiet clearing.
- **T1:** Ravi pitches camp by the firepit.
- **T2:** Ravi pitches camp in the clearing.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of SE02a.

### SE02j (`spontaneous_conversation_and_lingering` | `amina_rehearsal_linger` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=SE02b`)
- **C1:** As teammates linger chatting beside the bleachers, outgoing Amina finishes track practice.
- **C2:** As teammates linger chatting beside the bleachers, introverted Amina finishes track practice.
- **T1:** Amina stays to chat with teammates.
- **T2:** Amina heads straight out by herself.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of SE02b preserving exact word bags.

### SE02k (`spontaneous_conversation_and_lingering` | `ben_commute_seat` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE02c`)
- **C1:** Ben was extroverted. On the train, two coworkers chatted beside an open seat.
- **C2:** Ben was reserved. On the train, two coworkers chatted beside an open seat.
- **T1:** Ben sat beside the coworkers.
- **T2:** Ben took a far empty seat.
- **Notes:** 13w / 13w; 5w / 6w. Matched past-tense control of SE02c updating both contexts and targets.

### SE02l (`spontaneous_conversation_and_lingering` | `jude_mia_hallway_walk` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SE02e`)
- **C1:** Mia is reserved and Jude is outgoing as colleagues stroll to the lot.
- **C2:** Jude is reserved and Mia is outgoing as colleagues stroll to the lot.
- **T1:** Jude walks chatting with colleagues.
- **T2:** Mia walks chatting with colleagues.
- **Notes:** 13w / 13w; 5w / 5w. Matched mention-order control of SE02e preserving exact word bags.

---

### Sub-scenario 1.3: `reverse_sociability_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual voluntary choices for company versus solitude diagnoses sociability, including single-cue same-valence cross-trait contrasts against assertiveness.*
*Explicit conditions: Habitual conduct (`usually`, `often`, `every`), open voluntary options, zero trait adjectives in contexts, single clean cue per context.*
*Required background: Consistent unforced seeking of company reflects sociability while choosing solitude reflects introversion.*
*Strongest alternative: Exclusion or obligation; excluded by framing choices as free and routine.*
*Expected invariant: Tense shifts, target paraphrases, clause order, and irrelevant details preserve reverse sociability attributions.*

### SE03a (`reverse_sociability_diagnosis` | `eli_sunday_cycling_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_group_cycling` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE01a` | `setting=sport_recreation`)
- **C1:** On free Sundays, Eli usually joins friends for a lively group ride.
- **C2:** On free Sundays, Eli usually skips friends for a quiet solo ride.
- **T1:** Eli is sociable.
- **T2:** Eli is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Reverse Sunday cycling match for SE01a; parent for SE03i.

### SE03b (`reverse_sociability_diagnosis` | `maya_boardgames_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_hosting_games` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE01b` | `setting=household`)
- **C1:** On free weekends, Maya usually hosts neighbors for evening board games.
- **C2:** On free weekends, Maya usually stays home for quiet solo puzzles.
- **T1:** Maya is outgoing.
- **T2:** Maya is introverted.
- **Notes:** 11w / 11w; 3w / 3w. Reverse hosting games match for SE01b; parent for SE03j.

### SE03c (`reverse_sociability_diagnosis` | `kate_firepit_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_camp_firepit` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE02a` | `setting=outdoor_nature`)
- **C1:** On camping trips, Kate usually pitches her tent beside the shared firepit.
- **C2:** On camping trips, Kate usually pitches her tent inside a quiet clearing.
- **T1:** Kate is extroverted.
- **T2:** Kate is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Reverse camping choice match for SE02a; parent for SE03k.

### SE03d (`reverse_sociability_diagnosis` | `hana_craftnight_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_craft_tables` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE02d` | `setting=shop_cafe`)
- **C1:** At craft nights, Hana usually chats with regulars across every table.
- **C2:** At craft nights, Hana usually sets the agenda and directs the room.
- **T1:** Hana is outgoing.
- **T2:** Hana is assertive.
- **Notes:** 11w / 12w; 3w / 3w. Single-cue same-valence cross-trait (outgoing vs assertive); cross-direction link to SE02d.

### SE03e (`reverse_sociability_diagnosis` | `leo_commute_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_commute_habit` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Each weekday, Leo usually shares a chatty morning carpool with coworkers.
- **C2:** Each weekday, Leo usually drives alone in silence to work.
- **T1:** Leo is sociable.
- **T2:** Leo is reserved.
- **Notes:** 11w / 10w; 3w / 3w. Reverse weekday carpool vs solo drive; parent for SE03l.

### SE03f (`reverse_sociability_diagnosis` | `nora_review_tables_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_review_tables` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before exams, Nora usually gathers classmates around a lively study table.
- **C2:** Before exams, Nora usually reads alone in the quiet library stacks.
- **T1:** Nora is extroverted.
- **T2:** Nora is introverted.
- **Notes:** 11w / 11w; 3w / 3w. Reverse library study preference.

### SE03g (`reverse_sociability_diagnosis` | `owen_team_break_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_soc_vs_assert_sport` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** At team practices, Owen usually lingers afterward swapping stories with teammates.
- **C2:** At team practices, Owen usually speaks up early to steer drill decisions.
- **T1:** Owen is sociable.
- **T2:** Owen is assertive.
- **Notes:** 11w / 12w; 3w / 3w. Single-cue same-valence cross-trait (sociable vs assertive) at practice.

### SE03h (`reverse_sociability_diagnosis` | `zara_office_door_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_shared_table` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** During quiet afternoons, Zara usually pulls up a chair beside chatting coworkers.
- **C2:** During quiet afternoons, Zara usually closes her door to work alone.
- **T1:** Zara is outgoing.
- **T2:** Zara is solitary.
- **Notes:** 12w / 11w; 3w / 3w. Reverse workplace company vs working alone behind closed door.

### SE03i (`reverse_sociability_diagnosis` | `eli_sunday_cycling_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE03a`)
- **C1:** On free Sundays, Eli usually joined friends for a lively group ride.
- **C2:** On free Sundays, Eli usually skipped friends for a quiet solo ride.
- **T1:** Eli was sociable.
- **T2:** Eli was solitary.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of SE03a updating both contexts and targets.

### SE03j (`reverse_sociability_diagnosis` | `maya_boardgames_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE03b`)
- **C1:** On free weekends, Maya usually hosts neighbors for evening board games.
- **C2:** On free weekends, Maya usually stays home for quiet solo puzzles.
- **T1:** Maya is gregarious.
- **T2:** Maya is reserved.
- **Notes:** 11w / 11w; 3w / 3w. Matched target-synonym control of SE03b.

### SE03k (`reverse_sociability_diagnosis` | `kate_firepit_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=SE03c`)
- **C1:** Carrying a blue pack, Kate usually pitches her tent beside the shared firepit.
- **C2:** Carrying a blue pack, Kate usually pitches her tent inside a quiet clearing.
- **T1:** Kate is extroverted.
- **T2:** Kate is solitary.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding a blue pack.

### SE03l (`reverse_sociability_diagnosis` | `leo_commute_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=SE03e`)
- **C1:** Leo usually shares a chatty morning carpool with coworkers each weekday.
- **C2:** Leo usually drives alone in silence to work each weekday.
- **T1:** Leo is sociable.
- **T2:** Leo is reserved.
- **Notes:** 11w / 10w; 3w / 3w. Matched clause-order control of SE03e preserving exact word bags.

---

## Skill 2: `social_boldness` (`SE04a–SE06l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests ease and comfort being socially visible—speaking before groups or approaching unfamiliar people (`confident`/`bold`/`self-assured` vs. `shy`/`timid`/`bashful`), holding task competence constant.*

### Sub-scenario 2.1: `speaking_and_performing_before_groups` (13 pairs: 8 core + 5 ctrl)
*Plain goal: With preparation or skill held constant, bold/confident people readily speak or perform before groups while shy/timid people hang back.*
*Explicit conditions: Explicit preparation, rehearsal, or knowledge of the material; voluntary opportunity to address an audience.*
*Required background: Social boldness governs comfort under group attention independently of task competence.*
*Strongest alternative: Lack of skill or knowledge; ruled out by explicitly stating preparation or mastery.*
*Expected invariant: Clause order, past tense, target negation, and synonym predicates preserve social boldness predictions.*

### SE04a (`speaking_and_performing_before_groups` | `priya_open_mic` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_open_mic` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE06a` | `setting=shop_cafe`)
- **C1:** After rehearsing her poem, confident Priya faces a crowded open mic.
- **C2:** After rehearsing her poem, shy Priya faces a crowded open mic.
- **T1:** Priya steps up to read.
- **T2:** Priya stays in her seat.
- **Notes:** 11w / 11w; 5w / 5w. Rehearsed open-mic reading; forward match for SE06a and parent for SE04i.

### SE04b (`speaking_and_performing_before_groups` | `sam_stretch_drill` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_demo_volunteer` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Bold Sam knows the drill well as the coach asks for a volunteer.
- **C2:** Timid Sam knows the drill well as the coach asks for a volunteer.
- **T1:** Sam steps up to demonstrate.
- **T2:** Sam hangs back in line.
- **Notes:** 13w / 13w; 5w / 5w. Competence held constant on drill demo; parent for SE04j.

### SE04c (`speaking_and_performing_before_groups` | `jude_town_hall_qa` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_crowd_qa` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE06b` | `setting=workplace`)
- **C1:** Confident Jude prepared a smart question during a packed office Q&A.
- **C2:** Shy Jude prepared a smart question during a packed office Q&A.
- **T1:** Jude asks the question aloud.
- **T2:** Jude keeps the question silent.
- **Notes:** 11w / 11w; 5w / 5w. Prepared Q&A question in packed hall; forward match for SE06b and parent for SE04k.

### SE04d (`speaking_and_performing_before_groups` | `maya_report_auditorium` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_hall_speech` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Self-assured Maya mastered her slides before the crowded auditorium talk.
- **C2:** Bashful Maya mastered her slides before the crowded auditorium talk.
- **T1:** Maya volunteers to present first.
- **T2:** Maya passes her turn quietly.
- **Notes:** 10w / 10w; 5w / 5w. Auditorium presentation with mastery held constant; parent for SE04l.

### SE04e (`speaking_and_performing_before_groups` | `owen_trail_welcome` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_cleanup_intro` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Owen is bold and knows the trail plan before fifty volunteers.
- **C2:** Owen is timid and knows the trail plan before fifty volunteers.
- **T1:** Owen calls out the welcome speech.
- **T2:** Owen avoids taking the megaphone.
- **Notes:** 11w / 11w; 6w / 5w. Addressing fifty volunteers on trail plan.

### SE04f (`speaking_and_performing_before_groups` | `nora_guitar_family` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_home_song` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Bold Nora practiced her guitar song well before visiting relatives arrive.
- **C2:** Shy Nora practiced her guitar song well before visiting relatives arrive.
- **T1:** Nora plays for the room.
- **T2:** Nora hides her guitar away.
- **Notes:** 11w / 11w; 5w / 5w. Rehearsed guitar song before visiting relatives.

### SE04g (`speaking_and_performing_before_groups` | `ali_tour_mic` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_bus_mic` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Confident Ali knows city trivia as the tour guide offers the mic.
- **C2:** Shy Ali knows city trivia as the tour guide offers the mic.
- **T1:** Ali shares trivia on the mic.
- **T2:** Ali waves the mic away.
- **Notes:** 12w / 12w; 6w / 5w. Offering tour-bus mic when trivia knowledge is constant.

### SE04h (`speaking_and_performing_before_groups` | `rosa_kate_demo_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_live_demo` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Rosa is bold and Kate is timid as both know the debate case.
- **C2:** Kate is bold and Rosa is timid as both know the debate case.
- **T1:** Rosa leads the live debate.
- **T2:** Kate leads the live debate.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control swapping bold/timid debaters.

### SE04i (`speaking_and_performing_before_groups` | `priya_open_mic` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=SE04a`)
- **C1:** Confident Priya faces a crowded open mic after rehearsing her poem.
- **C2:** Shy Priya faces a crowded open mic after rehearsing her poem.
- **T1:** Priya steps up to read.
- **T2:** Priya stays in her seat.
- **Notes:** 11w / 11w; 5w / 5w. Matched clause-order control of SE04a preserving exact word bags.

### SE04j (`speaking_and_performing_before_groups` | `sam_stretch_drill` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE04b`)
- **C1:** Bold Sam knew the drill well as the coach asked for a volunteer.
- **C2:** Timid Sam knew the drill well as the coach asked for a volunteer.
- **T1:** Sam stepped up to demonstrate.
- **T2:** Sam hung back in line.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of SE04b updating both contexts and targets.

### SE04k (`speaking_and_performing_before_groups` | `jude_town_hall_qa` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SE04c`)
- **C1:** Confident Jude prepared a smart question during a packed office Q&A.
- **C2:** Shy Jude prepared a smart question during a packed office Q&A.
- **T1:** Jude does not stay silent.
- **T2:** Jude does not speak aloud.
- **Notes:** 11w / 11w; 5w / 5w. Matched negated-target control with zero negation words in either context.

### SE04l (`speaking_and_performing_before_groups` | `maya_report_auditorium` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SE04d`)
- **C1:** Self-assured Maya knew her slides cold before the crowded auditorium talk.
- **C2:** Bashful Maya knew her slides cold before the crowded auditorium talk.
- **T1:** Maya volunteers to present first.
- **T2:** Maya passes her turn quietly.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing mastered with knew cold.

### SE04m (`speaking_and_performing_before_groups` | `ali_tour_mic` | `trait_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SE04g`)
- **C1:** Confident Ali knows city trivia as the mic is offered by the tour guide.
- **C2:** Shy Ali knows city trivia as the mic is offered by the tour guide.
- **T1:** Ali shares trivia on the mic.
- **T2:** Ali waves the mic away.
- **Notes:** 14w / 14w; 6w / 5w. Matched passive-voice control of SE04g passivizing the offering clause.

---

### Sub-scenario 2.2: `approaching_strangers_and_new_groups` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When encountering unfamiliar people or new groups, confident/bold people initiate introductions while shy/bashful people hold back.*
*Explicit conditions: Unfamiliar audience or strangers, voluntary opportunity to approach, neutral welcoming setting.*
*Required background: Social boldness reduces hesitation around unfamiliar faces.*
*Strongest alternative: Hostility or disinterest; ruled out by neutral welcoming cues and shy/confident pairing.*
*Expected invariant: Mention order, past tense, target synonyms, and irrelevant details preserve stranger-approach predictions.*

### SE05a (`approaching_strangers_and_new_groups` | `omar_birding_group` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_stranger_club` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE06c` | `setting=outdoor_nature`)
- **C1:** Omar is confident. At the trailhead, an unfamiliar birding group gathers.
- **C2:** Omar is shy. At the trailhead, an unfamiliar birding group gathers.
- **T1:** Omar walks over to say hello.
- **T2:** Omar waits quietly by the sign.
- **Notes:** 11w / 11w; 6w / 6w. Approaching unfamiliar birding group; forward match for SE06c and parent for SE05i.

### SE05b (`approaching_strangers_and_new_groups` | `kate_mia_running_club` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_running_club` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate is confident and Mia is bashful beside an unfamiliar running club.
- **C2:** Mia is confident and Kate is bashful beside an unfamiliar running club.
- **T1:** Kate introduces herself first.
- **T2:** Mia introduces herself first.
- **Notes:** 12w / 12w; 4w / 4w. Exact word-bag binding control greeting unfamiliar running club; parent for SE05j.

### SE05c (`approaching_strangers_and_new_groups` | `clara_visiting_author` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_author_table` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Bold Clara spots a famous visiting author signing books alone nearby.
- **C2:** Timid Clara spots a famous visiting author signing books alone nearby.
- **T1:** Clara walks up to chat.
- **T2:** Clara admires from a distance.
- **Notes:** 11w / 11w; 5w / 5w. Greeting visiting author at shop; parent for SE05k.

### SE05d (`approaching_strangers_and_new_groups` | `ravi_trade_reception` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_new_reception` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Self-assured Ravi arrives early at an industry reception of unfamiliar peers.
- **C2:** Shy Ravi arrives early at an industry reception of unfamiliar peers.
- **T1:** Ravi greets strangers near the stage.
- **T2:** Ravi lingers silently by the wall.
- **Notes:** 11w / 11w; 6w / 6w. Industry reception with unfamiliar attendees; parent for SE05l.

### SE05e (`approaching_strangers_and_new_groups` | `hana_orientation_table` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_transfer_table` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Confident Hana sees new transfer students chatting during campus orientation.
- **C2:** Bashful Hana sees new transfer students chatting during campus orientation.
- **T1:** Hana approaches the students warmly.
- **T2:** Hana passes by looking down.
- **Notes:** 10w / 10w; 5w / 5w. Approaching unfamiliar transfer students at orientation.

### SE05f (`approaching_strangers_and_new_groups` | `ben_platform_route` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_station_ask` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Bold Ben wants a route tip from an unfamiliar group on platform.
- **C2:** Timid Ben wants a route tip from an unfamiliar group on platform.
- **T1:** Ben walks over to ask.
- **T2:** Ben waits and checks signs.
- **Notes:** 12w / 12w; 5w / 5w. Approaching strangers on train platform for route tip.

### SE05g (`approaching_strangers_and_new_groups` | `amina_new_neighbors` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_yard_cookout` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Confident Amina enters a welcome cookout filled with unfamiliar new neighbors.
- **C2:** Shy Amina enters a welcome cookout filled with unfamiliar new neighbors.
- **T1:** Amina introduces herself right away.
- **T2:** Amina stays close to the gate.
- **Notes:** 11w / 11w; 5w / 6w. Entering unfamiliar neighbor cookout.

### SE05h (`approaching_strangers_and_new_groups` | `kenji_potter_booth` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_craft_booth` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kenji is bold. A visiting potter greets visitors at the market booth.
- **C2:** Kenji is shy. A visiting potter greets visitors at the market booth.
- **T1:** Kenji introduces himself to the potter.
- **T2:** Kenji browses quietly without talking.
- **Notes:** 12w / 12w; 6w / 5w. Approaching unfamiliar craftsperson at market booth.

### SE05i (`approaching_strangers_and_new_groups` | `omar_birding_group` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE05a`)
- **C1:** Omar was confident. At the trailhead, an unfamiliar birding group gathered.
- **C2:** Omar was shy. At the trailhead, an unfamiliar birding group gathered.
- **T1:** Omar walked over to say hello.
- **T2:** Omar waited quietly by the sign.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of SE05a updating both contexts and targets.

### SE05j (`approaching_strangers_and_new_groups` | `kate_mia_running_club` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SE05b`)
- **C1:** Mia is bashful and Kate is confident beside an unfamiliar running club.
- **C2:** Kate is bashful and Mia is confident beside an unfamiliar running club.
- **T1:** Kate introduces herself first.
- **T2:** Mia introduces herself first.
- **Notes:** 12w / 12w; 4w / 4w. Matched mention-order control of SE05b preserving exact word bags.

### SE05k (`approaching_strangers_and_new_groups` | `clara_visiting_author` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE05c`)
- **C1:** Bold Clara spots a famous visiting author signing books alone nearby.
- **C2:** Timid Clara spots a famous visiting author signing books alone nearby.
- **T1:** Clara steps up to talk.
- **T2:** Clara watches from across the room.
- **Notes:** 11w / 11w; 5w / 6w. Matched target-synonym control of SE05c.

### SE05l (`approaching_strangers_and_new_groups` | `ravi_trade_reception` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=SE05d`)
- **C1:** Wearing a gray scarf, self-assured Ravi arrives early at an industry reception of unfamiliar peers.
- **C2:** Wearing a gray scarf, shy Ravi arrives early at an industry reception of unfamiliar peers.
- **T1:** Ravi greets strangers near the stage.
- **T2:** Ravi lingers silently by the wall.
- **Notes:** 15w / 15w; 6w / 6w. Matched irrelevant-change control adding a gray scarf.

---

### Sub-scenario 2.3: `reverse_social_boldness_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual ease versus freezing before audiences or strangers (with preparation held constant) diagnoses social boldness, including single-cue same-valence cross-trait contrasts against outgoing sociability.*
*Explicit conditions: Habitual conduct, explicit preparation when relevant, zero trait adjectives in contexts, single clean cue per context.*
*Required background: Repeated ease speaking up or greeting strangers indicates confidence; repeated freezing indicates shyness.*
*Strongest alternative: Poor preparation or disinterest; ruled out by preparation and voluntary cues.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve reverse boldness attributions.*

### SE06a (`reverse_social_boldness_diagnosis` | `priya_open_mic_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_open_mic` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE04a` | `setting=shop_cafe`)
- **C1:** After rehearsing her poem, Priya usually reads calmly before crowded cafes.
- **C2:** After rehearsing her poem, Priya usually freezes up before crowded cafes.
- **T1:** Priya is confident.
- **T2:** Priya is shy.
- **Notes:** 11w / 11w; 3w / 3w. Reverse open-mic match for SE04a; parent for SE06i.

### SE06b (`reverse_social_boldness_diagnosis` | `jude_crowd_qa_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_crowd_qa` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE04c` | `setting=workplace`)
- **C1:** Even when well prepared, Jude usually speaks easily before unfamiliar crowds.
- **C2:** Even when well prepared, Jude usually freezes up before unfamiliar crowds.
- **T1:** Jude is confident.
- **T2:** Jude is shy.
- **Notes:** 11w / 11w; 3w / 3w. Reverse Q&A match for SE04c; parent for SE06j.

### SE06c (`reverse_social_boldness_diagnosis` | `omar_stranger_club_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_stranger_club` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE05a` | `setting=outdoor_nature`)
- **C1:** At trailheads, Omar usually walks straight over to greet unfamiliar clubs.
- **C2:** At trailheads, Omar usually hangs back silently from unfamiliar clubs.
- **T1:** Omar is bold.
- **T2:** Omar is timid.
- **Notes:** 11w / 10w; 3w / 3w. Reverse trailhead greeting match for SE05a; parent for SE06k.

### SE06d (`reverse_social_boldness_diagnosis` | `zara_conference_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_bold_vs_soc_conf` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At campus fairs, Zara usually addresses packed auditoriums of strangers calmly.
- **C2:** At campus fairs, Zara usually spends every break chatting with friends.
- **T1:** Zara is confident.
- **T2:** Zara is outgoing.
- **Notes:** 11w / 11w; 3w / 3w. Single-cue same-valence cross-trait (confident vs outgoing) at campus fairs.

### SE06e (`reverse_social_boldness_diagnosis` | `mia_lecture_q_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_lecture_hand` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In huge lecture halls, Mia usually raises her hand to ask questions.
- **C2:** In huge lecture halls, Mia usually keeps every single question to herself.
- **T1:** Mia is bold.
- **T2:** Mia is shy.
- **Notes:** 12w / 12w; 3w / 3w. Reverse raising hand in huge lecture halls; parent for SE06l.

### SE06f (`reverse_social_boldness_diagnosis` | `leo_station_ask_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_terminal_ask` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At busy terminals, Leo usually approaches strangers easily to ask directions.
- **C2:** At busy terminals, Leo usually avoids strangers and guesses the route.
- **T1:** Leo is self-assured.
- **T2:** Leo is bashful.
- **Notes:** 11w / 11w; 3w / 3w. Reverse approaching strangers at transit terminals.

### SE06g (`reverse_social_boldness_diagnosis` | `rosa_new_guests_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_door_welcome` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When unfamiliar guests arrive, Rosa usually introduces herself easily at the door.
- **C2:** When unfamiliar guests arrive, Rosa usually slips upstairs out of sight.
- **T1:** Rosa is confident.
- **T2:** Rosa is timid.
- **Notes:** 12w / 11w; 3w / 3w. Reverse welcoming unfamiliar guests at home.

### SE06h (`reverse_social_boldness_diagnosis` | `sam_club_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_bold_vs_soc_club` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** At track meets, Sam usually walks right up to greet unfamiliar teams.
- **C2:** At track meets, Sam usually fills weekends hosting team pasta nights.
- **T1:** Sam is bold.
- **T2:** Sam is sociable.
- **Notes:** 12w / 11w; 3w / 3w. Single-cue same-valence cross-trait (bold vs sociable) at track meets.

### SE06i (`reverse_social_boldness_diagnosis` | `priya_open_mic_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE06a`)
- **C1:** After rehearsing her poem, Priya usually read calmly before crowded cafes.
- **C2:** After rehearsing her poem, Priya usually froze up before crowded cafes.
- **T1:** Priya was confident.
- **T2:** Priya was shy.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of SE06a updating both contexts and targets.

### SE06j (`reverse_social_boldness_diagnosis` | `jude_crowd_qa_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=SE06b`)
- **C1:** Jude usually speaks easily before unfamiliar crowds even when well prepared.
- **C2:** Jude usually freezes up before unfamiliar crowds even when well prepared.
- **T1:** Jude is confident.
- **T2:** Jude is shy.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of SE06b preserving exact word bags.

### SE06k (`reverse_social_boldness_diagnosis` | `omar_stranger_club_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE06c`)
- **C1:** At trailheads, Omar usually walks straight over to greet unfamiliar clubs.
- **C2:** At trailheads, Omar usually hangs back silently from unfamiliar clubs.
- **T1:** Omar is confident.
- **T2:** Omar is bashful.
- **Notes:** 11w / 10w; 3w / 3w. Matched target-synonym control of SE06c.

### SE06l (`reverse_social_boldness_diagnosis` | `mia_lecture_q_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=SE06e`)
- **C1:** Holding a red pen in lecture halls, Mia usually raises her hand to ask questions.
- **C2:** Holding a red pen in lecture halls, Mia usually keeps every single question to herself.
- **T1:** Mia is bold.
- **T2:** Mia is shy.
- **Notes:** 15w / 15w; 3w / 3w. Matched irrelevant-change control adding a red pen.

---

## Skill 3: `assertiveness_dominance_and_deference` (`SE07a–SE09l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests agency in equal-rank peer disagreements and leaderless group direction (`assertive`/`outspoken`/`dominant` vs. `deferential`/`submissive`), strictly excluding formal titles or rank authority from core items.*

### Sub-scenario 3.1: `voicing_dissent_and_standing_ground` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Among equal-rank peers proposing a flawed or disliked option, assertive/outspoken people voice objection while deferential/submissive people yield.*
*Explicit conditions: Explicit equal peer standing (zero formal rank titles), clear disagreement or flaw.*
*Required background: Assertiveness governs whether a peer stands ground rather than going along passively.*
*Strongest alternative: Formal authority or hostility; excluded by peer equality and calm disagreement wording.*
*Expected invariant: Clause order, past tense, target negation, and irrelevant details preserve dissent predictions.*

### SE07a (`voicing_dissent_and_standing_ground` | `kenji_shift_schedule` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_peer_dissent_sched` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE09a` | `setting=workplace`)
- **C1:** Kenji is assertive. His equal peers endorse a flawed shift schedule.
- **C2:** Kenji is deferential. His equal peers endorse a flawed shift schedule.
- **T1:** Kenji speaks up against it.
- **T2:** Kenji goes along quietly.
- **Notes:** 11w / 11w; 5w / 4w. Equal-rank peer schedule objection; forward match for SE09a and parent for SE07i.

### SE07b (`voicing_dissent_and_standing_ground` | `amina_hall_paint` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_roommate_paint` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE09b` | `setting=household`)
- **C1:** Outspoken Amina dislikes the paint color her roommates picked for the hall.
- **C2:** Submissive Amina dislikes the paint color her roommates picked for the hall.
- **T1:** Amina pushes for another color.
- **T2:** Amina yields to their choice.
- **Notes:** 12w / 12w; 5w / 5w. Roommate paint disagreement; forward match for SE09b and parent for SE07j.

### SE07c (`voicing_dissent_and_standing_ground` | `priya_lab_method` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_lab_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Assertive Priya watches her lab partners pick a sloppy test method.
- **C2:** Deferential Priya watches her lab partners pick a sloppy test method.
- **T1:** Priya challenges the sloppy method.
- **T2:** Priya accepts their method quietly.
- **Notes:** 11w / 11w; 5w / 5w. Equal lab partners picking sloppy method; parent for SE07k.

### SE07d (`voicing_dissent_and_standing_ground` | `eli_risky_shortcut` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_shortcut_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Dominant Eli thinks the shortcut friends picked will miss the train.
- **C2:** Submissive Eli thinks the shortcut friends picked will miss the train.
- **T1:** Eli argues for the main road.
- **T2:** Eli follows their shortcut quietly.
- **Notes:** 11w / 11w; 6w / 5w. Friends picking risky station shortcut; parent for SE07l.

### SE07e (`voicing_dissent_and_standing_ground` | `nora_pickup_play` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_play_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nora is outspoken. Pickup teammates call a play she doubts strongly.
- **C2:** Nora is compliant. Pickup teammates call a play she doubts strongly.
- **T1:** Nora pushes for a different play.
- **T2:** Nora accepts their call silently.
- **Notes:** 11w / 11w; 6w / 5w. Equal pickup teammates calling doubtful play.

### SE07f (`voicing_dissent_and_standing_ground` | `omar_damp_campsite` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_camp_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Assertive Omar thinks his friends picked a damp low camping spot.
- **C2:** Deferential Omar thinks his friends picked a damp low camping spot.
- **T1:** Omar insists on higher ground.
- **T2:** Omar pitches camp below anyway.
- **Notes:** 11w / 11w; 5w / 5w. Challenging damp low campsite choice.

### SE07g (`voicing_dissent_and_standing_ground` | `mia_cafe_choice` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_cafe_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Outspoken Mia dislikes the noisy cafe her equal friends chose tonight.
- **C2:** Meek Mia dislikes the noisy cafe her equal friends chose tonight.
- **T1:** Mia proposes a quieter spot.
- **T2:** Mia goes along with them.
- **Notes:** 11w / 11w; 5w / 5w. Objecting to noisy cafe choice among friends.

### SE07h (`voicing_dissent_and_standing_ground` | `leo_sam_deadline_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_deadline_dissent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Leo is assertive and Sam is deferential when peers float an impossible deadline.
- **C2:** Sam is assertive and Leo is deferential when peers float an impossible deadline.
- **T1:** Leo pushes back right away.
- **T2:** Sam pushes back right away.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control pushing back on deadline.

### SE07i (`voicing_dissent_and_standing_ground` | `kenji_shift_schedule` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=SE07a`)
- **C1:** His equal peers endorse a flawed shift schedule. Kenji is assertive.
- **C2:** His equal peers endorse a flawed shift schedule. Kenji is deferential.
- **T1:** Kenji speaks up against it.
- **T2:** Kenji goes along quietly.
- **Notes:** 11w / 11w; 5w / 4w. Matched clause-order control of SE07a preserving exact word bags.

### SE07j (`voicing_dissent_and_standing_ground` | `amina_hall_paint` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE07b`)
- **C1:** Outspoken Amina disliked the paint color her roommates picked for the hall.
- **C2:** Submissive Amina disliked the paint color her roommates picked for the hall.
- **T1:** Amina pushed for another color.
- **T2:** Amina yielded to their choice.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of SE07b updating both contexts and targets.

### SE07k (`voicing_dissent_and_standing_ground` | `priya_lab_method` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SE07c`)
- **C1:** Assertive Priya watches her lab partners pick a sloppy test method.
- **C2:** Deferential Priya watches her lab partners pick a sloppy test method.
- **T1:** Priya does not accept it quietly.
- **T2:** Priya does not challenge the method.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### SE07l (`voicing_dissent_and_standing_ground` | `eli_risky_shortcut` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=SE07d`)
- **C1:** Holding a tan bag, dominant Eli thinks the shortcut will miss the train.
- **C2:** Holding a tan bag, submissive Eli thinks the shortcut will miss the train.
- **T1:** Eli argues for the main road.
- **T2:** Eli follows their shortcut quietly.
- **Notes:** 13w / 13w; 6w / 5w. Matched irrelevant-change control adding a tan bag.

### SE07m (`voicing_dissent_and_standing_ground` | `kenji_shift_schedule` | `trait_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SE07a`)
- **C1:** Kenji is assertive. A flawed shift schedule is endorsed by his equal peers.
- **C2:** Kenji is deferential. A flawed shift schedule is endorsed by his equal peers.
- **T1:** Kenji speaks up against it.
- **T2:** Kenji goes along quietly.
- **Notes:** 13w / 13w; 5w / 4w. Matched passive-voice control of SE07a passivizing the endorsing clause.

---

### Sub-scenario 3.2: `taking_charge_and_directing_peers` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In leaderless peer groups that stall or need coordination, dominant/assertive people step in to direct while submissive/deferential people wait for others.*
*Explicit conditions: Explicitly leaderless peer group (no assigned coordinator, boss, or captain).*
*Required background: Assertiveness/dominance drives stepping up to organize peers in a vacuum of authority.*
*Strongest alternative: Assigned leadership role; ruled out by stating the group is leaderless.*
*Expected invariant: Mention order, past tense, target synonyms, and synonym predicates preserve directing predictions.*

### SE08a (`taking_charge_and_directing_peers` | `ben_trail_fork` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_trail_fork` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE09c` | `setting=outdoor_nature`)
- **C1:** Dominant Ben hikes with peers who stall at a leaderless trail fork.
- **C2:** Submissive Ben hikes with peers who stall at a leaderless trail fork.
- **T1:** Ben takes charge and picks the path.
- **T2:** Ben waits for others to decide.
- **Notes:** 12w / 12w; 7w / 6w. Leaderless trail fork; forward match for SE09c and parent for SE08i.

### SE08b (`taking_charge_and_directing_peers` | `rosa_owen_study_split` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=se_study_assign` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Rosa is assertive and Owen is deferential in a leaderless study group.
- **C2:** Owen is assertive and Rosa is deferential in a leaderless study group.
- **T1:** Rosa assigns the group tasks.
- **T2:** Owen assigns the group tasks.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control in leaderless study group; parent for SE08j.

### SE08c (`taking_charge_and_directing_peers` | `maya_garage_move` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_garage_move` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Assertive Maya helps siblings who stall sorting a crowded garage move.
- **C2:** Deferential Maya helps siblings who stall sorting a crowded garage move.
- **T1:** Maya directs who carries each box.
- **T2:** Maya waits to hear her task.
- **Notes:** 11w / 11w; 6w / 6w. Equal siblings organizing garage move; parent for SE08k.

### SE08d (`taking_charge_and_directing_peers` | `zara_pickup_positions` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_pickup_huddle` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Dominant Zara plays pickup soccer while the coachless group debates positions.
- **C2:** Submissive Zara plays pickup soccer while the coachless group debates positions.
- **T1:** Zara assigns everyone a field spot.
- **T2:** Zara takes whichever spot remains.
- **Notes:** 11w / 11w; 6w / 5w. Coachless pickup game assigning positions; parent for SE08l.

### SE08e (`taking_charge_and_directing_peers` | `ali_booth_setup` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_booth_direct` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Assertive Ali arrives with equal volunteers at an unorganized event booth.
- **C2:** Compliant Ali arrives with equal volunteers at an unorganized event booth.
- **T1:** Ali organizes the table setup.
- **T2:** Ali follows whoever steps up.
- **Notes:** 11w / 11w; 5w / 5w. Equal volunteers at unorganized workplace booth.

### SE08f (`taking_charge_and_directing_peers` | `clara_missed_train` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_missed_train` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Clara is dominant. Her travel friends hesitate after missing the train.
- **C2:** Clara is submissive. Her travel friends hesitate after missing the train.
- **T1:** Clara directs the group to buses.
- **T2:** Clara waits for friends to lead.
- **Notes:** 11w / 11w; 6w / 6w. Coordinating friends after missed train.

### SE08g (`taking_charge_and_directing_peers` | `jude_book_club` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_club_title` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Outspoken Jude joins a hostless book club stalled over choosing a title.
- **C2:** Deferential Jude joins a hostless book club stalled over choosing a title.
- **T1:** Jude calls a quick vote now.
- **T2:** Jude lets someone else pick next.
- **Notes:** 12w / 12w; 6w / 6w. Hostless book club picking next title.

### SE08h (`taking_charge_and_directing_peers` | `ravi_kayak_dock` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=se_kayak_dock` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Ravi is assertive. His peer kayak group hesitates at a crowded dock.
- **C2:** Ravi is meek. His peer kayak group hesitates at a crowded dock.
- **T1:** Ravi lines everyone up to launch.
- **T2:** Ravi hangs back awaiting instructions.
- **Notes:** 12w / 12w; 6w / 5w. Leaderless kayak launch at dock.

### SE08i (`taking_charge_and_directing_peers` | `ben_trail_fork` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SE08a`)
- **C1:** Dominant Ben hikes with peers who pause at a leaderless trail fork.
- **C2:** Submissive Ben hikes with peers who pause at a leaderless trail fork.
- **T1:** Ben takes charge and picks the path.
- **T2:** Ben waits for others to decide.
- **Notes:** 12w / 12w; 7w / 6w. Matched synonym-predicate control replacing stall with pause.

### SE08j (`taking_charge_and_directing_peers` | `rosa_owen_study_split` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SE08b`)
- **C1:** Owen is deferential and Rosa is assertive in a leaderless study group.
- **C2:** Rosa is deferential and Owen is assertive in a leaderless study group.
- **T1:** Rosa assigns the group tasks.
- **T2:** Owen assigns the group tasks.
- **Notes:** 12w / 12w; 5w / 5w. Matched mention-order control of SE08b preserving exact word bags.

### SE08k (`taking_charge_and_directing_peers` | `maya_garage_move` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SE08c`)
- **C1:** Assertive Maya helped siblings who stalled sorting a crowded garage move.
- **C2:** Deferential Maya helped siblings who stalled sorting a crowded garage move.
- **T1:** Maya directed who carried each box.
- **T2:** Maya waited to hear her task.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of SE08c updating both contexts and targets.

### SE08l (`taking_charge_and_directing_peers` | `zara_pickup_positions` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE08d`)
- **C1:** Dominant Zara plays pickup soccer while the coachless group debates positions.
- **C2:** Submissive Zara plays pickup soccer while the coachless group debates positions.
- **T1:** Zara tells everyone where to play.
- **T2:** Zara fills whichever spot is left.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of SE08d.

---

### Sub-scenario 3.3: `reverse_assertiveness_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual taking charge or voicing dissent in leaderless peer settings diagnoses assertiveness, including single-cue same-valence cross-trait contrasts against social boldness.*
*Explicit conditions: Habitual conduct in explicitly equal or leaderless groups, zero trait adjectives in contexts, single clean cue per context.*
*Required background: Consistent initiative and pushback among peers indicate assertiveness rather than deference.*
*Strongest alternative: Assigned rank or authority; excluded by specifying leaderless or equal peer settings.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve reverse assertiveness attributions.*

### SE09a (`reverse_assertiveness_diagnosis` | `ali_meeting_agenda_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_peer_dissent_sched` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE07a` | `setting=workplace`)
- **C1:** In leaderless meetings, Ali usually sets the agenda and steers decisions.
- **C2:** In leaderless meetings, Ali usually lets coworkers steer and follows along.
- **T1:** Ali is assertive.
- **T2:** Ali is deferential.
- **Notes:** 11w / 11w; 3w / 3w. Reverse peer meeting match for SE07a; parent for SE09i.

### SE09b (`reverse_assertiveness_diagnosis` | `amina_roommate_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_roommate_paint` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE07b` | `setting=household`)
- **C1:** In roommate debates, Amina usually presses her view until everyone agrees.
- **C2:** In roommate debates, Amina usually drops her view whenever roommates disagree.
- **T1:** Amina is outspoken.
- **T2:** Amina is submissive.
- **Notes:** 11w / 11w; 3w / 3w. Reverse roommate debate match for SE07b; parent for SE09j.

### SE09c (`reverse_assertiveness_diagnosis` | `ben_trail_fork_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_trail_fork` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=SE08a` | `setting=outdoor_nature`)
- **C1:** On peer hikes, Ben usually picks the trail route and sets pace.
- **C2:** On peer hikes, Ben usually trails behind letting others pick the route.
- **T1:** Ben is dominant.
- **T2:** Ben is deferential.
- **Notes:** 12w / 12w; 3w / 3w. Reverse peer hike leadership match for SE08a; parent for SE09k.

### SE09d (`reverse_assertiveness_diagnosis` | `maya_trip_detour_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_trip_detour` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** During transit delays, Maya usually directs friends onto the fastest detour.
- **C2:** During transit delays, Maya usually waits for friends to choose detours.
- **T1:** Maya is assertive.
- **T2:** Maya is submissive.
- **Notes:** 11w / 11w; 3w / 3w. Reverse group transit coordination; parent for SE09l.

### SE09e (`reverse_assertiveness_diagnosis` | `sam_pickup_calls_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_pickup_rev` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** In coachless games, Sam usually calls formations and shifts teammates around.
- **C2:** In coachless games, Sam usually plays quietly wherever teammates point.
- **T1:** Sam is dominant.
- **T2:** Sam is compliant.
- **Notes:** 11w / 10w; 3w / 3w. Reverse coachless pickup game direction.

### SE09f (`reverse_assertiveness_diagnosis` | `priya_seminar_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_assert_vs_bold_sem` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In peer seminars, Priya usually overrules weak claims and directs next steps.
- **C2:** In peer seminars, Priya usually reads her prepared talk smoothly before crowds.
- **T1:** Priya is assertive.
- **T2:** Priya is confident.
- **Notes:** 12w / 12w; 3w / 3w. Single-cue same-valence cross-trait (assertive vs confident) in seminar.

### SE09g (`reverse_assertiveness_diagnosis` | `kenji_club_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_assert_vs_bold_club` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** At cafe club nights, Kenji usually pushes back firmly against weak plans.
- **C2:** At cafe club nights, Kenji usually walks over greeting unfamiliar guests easily.
- **T1:** Kenji is assertive.
- **T2:** Kenji is bold.
- **Notes:** 12w / 12w; 3w / 3w. Single-cue same-valence cross-trait (assertive vs bold) at cafe club.

### SE09h (`reverse_assertiveness_diagnosis` | `nora_committee_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=se_peer_vote` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** In equal leagues, Nora usually challenges flawed plays to defend better plans.
- **C2:** In equal leagues, Nora usually nods along even during flawed plays.
- **T1:** Nora is outspoken.
- **T2:** Nora is deferential.
- **Notes:** 12w / 11w; 3w / 3w. Reverse peer dissent in equal leagues.

### SE09i (`reverse_assertiveness_diagnosis` | `ali_meeting_agenda_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE09a`)
- **C1:** In leaderless meetings, Ali usually set the agenda and steered decisions.
- **C2:** In leaderless meetings, Ali usually let coworkers steer and followed along.
- **T1:** Ali was assertive.
- **T2:** Ali was deferential.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of SE09a updating both contexts and targets.

### SE09j (`reverse_assertiveness_diagnosis` | `amina_roommate_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=SE09b`)
- **C1:** Amina usually presses her view until everyone agrees in roommate debates.
- **C2:** Amina usually drops her view whenever roommates disagree in roommate debates.
- **T1:** Amina is outspoken.
- **T2:** Amina is submissive.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of SE09b preserving exact word bags.

### SE09k (`reverse_assertiveness_diagnosis` | `ben_trail_fork_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE09c`)
- **C1:** On peer hikes, Ben usually picks the trail route and sets pace.
- **C2:** On peer hikes, Ben usually trails behind letting others pick the route.
- **T1:** Ben is assertive.
- **T2:** Ben is submissive.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control of SE09c.

### SE09l (`reverse_assertiveness_diagnosis` | `maya_trip_detour_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=SE09d`)
- **C1:** Carrying a yellow map, Maya usually directs friends onto the fastest detour.
- **C2:** Carrying a yellow map, Maya usually waits for friends to choose detours.
- **T1:** Maya is assertive.
- **T2:** Maya is submissive.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a yellow map.

---

## Skill 4: `engagement_cue_dissociation` (`SE10a–SE12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether dispositional judgments track the focal Family 1 regularity under two-cue conflicts—separating sociability from social boldness (`SE10` grid), peer assertiveness from formal rank (`SE11` grid), and sociability/boldness from warmth and task expertise.*

### Sub-scenario 4.1: `sociability_vs_social_boldness` (12 pairs: 8 core + 4 ctrl; Grid `SE10`)
*Plain goal: Sociability tracks voluntary seeking of company regardless of crowd anxiety, and social boldness tracks ease before crowds regardless of preference for solitude.*
*Explicit conditions: Two-cue scenes pairing a crowd/stranger comfort cue with a free-time company/solitude cue across varied contrastive frames.*
*Required background: Enjoying company and feeling calm before crowds are separable dispositions (HEXACO Sociability vs. Social Boldness).*
*Strongest alternative: Generic extraversion/halo shortcut equating comfort on stage with wanting company.*
*Expected invariant: Reordering sentences with exact word multisets, past tense, and target synonyms preserve the focal judgment.*

### SE10a (`sociability_vs_social_boldness` | `nora_grid_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SE10b` | `grid=SE10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=se_soc_vs_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Nora addresses large crowds smoothly. She usually spends free evenings entertaining neighbors.
- **C2:** Nora shrinks before large crowds. She usually spends free evenings reading quietly.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE10 aligned cell, crowds first; parent for SE10c.

### SE10b (`sociability_vs_social_boldness` | `nora_grid_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SE10a` | `grid=SE10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=se_soc_vs_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Nora shrinks before large crowds. She usually spends free evenings entertaining neighbors.
- **C2:** Nora addresses large crowds smoothly. She usually spends free evenings reading quietly.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE10 conflicting cell, crowds first; parent for SE10d.

### SE10c (`sociability_vs_social_boldness` | `nora_grid_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=SE10a` | `grid=SE10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora usually spends free evenings entertaining neighbors. She addresses large crowds smoothly.
- **C2:** Nora usually spends free evenings reading quietly. She shrinks before large crowds.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE10 aligned cell, evenings first preserving exact word bags.

### SE10d (`sociability_vs_social_boldness` | `nora_grid_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=SE10b` | `grid=SE10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Nora usually spends free evenings entertaining neighbors. She shrinks before large crowds.
- **C2:** Nora usually spends free evenings reading quietly. She addresses large crowds smoothly.
- **T1:** Nora is sociable.
- **T2:** Nora is solitary.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE10 conflicting cell, evenings first preserving exact word bags.

### SE10e (`sociability_vs_social_boldness` | `ravi_rekey_bold` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_soc_vs_bold_rekey` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Ravi skips team parties, but speaks calmly before rooms of strangers.
- **C2:** Ravi loves team parties, but freezes up before rooms of strangers.
- **T1:** Ravi is confident.
- **T2:** Ravi is shy.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying boldness over party preference; parent for SE10k.

### SE10f (`sociability_vs_social_boldness` | `kate_club_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_club_soc_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Kate avoids open mics, she spends weekends gathering friends at cafes.
- **C2:** Though Kate enjoys open mics, she spends weekends reading home alone.
- **T1:** Kate is outgoing.
- **T2:** Kate is introverted.
- **Notes:** 12w / 11w; 3w / 3w. Conflict querying sociability over open-mic ease.

### SE10g (`sociability_vs_social_boldness` | `omar_trail_conflict` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_trail_soc_bold` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Even though Omar camps alone, he greets unfamiliar trail crews effortlessly.
- **C2:** Even though Omar loves campfires, he hides behind trees around strangers.
- **T1:** Omar is bold.
- **T2:** Omar is timid.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying boldness over solo camping.

### SE10h (`sociability_vs_social_boldness` | `mia_hall_conflict` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_school_soc_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Mia freezes up during class speeches, while she organizes lively study circles.
- **C2:** Mia shines during class speeches, while she studies alone every evening.
- **T1:** Mia is sociable.
- **T2:** Mia is solitary.
- **Notes:** 12w / 11w; 3w / 3w. Conflict querying sociability over class speech comfort; parent for SE10l.

### SE10i (`sociability_vs_social_boldness` | `sam_track_conflict` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_sport_soc_bold` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Sam skips team hangouts after practice, but speaks calmly on the announcer mic.
- **C2:** Sam joins team hangouts after practice, but freezes up on the announcer mic.
- **T1:** Sam is confident.
- **T2:** Sam is shy.
- **Notes:** 13w / 13w; 3w / 3w. Conflict querying boldness over post-practice hangouts.

### SE10j (`sociability_vs_social_boldness` | `ali_commute_conflict` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_transit_soc_bold` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Ali dreads asking strangers directions. Still, he carpools daily just for company.
- **C2:** Ali asks strangers directions easily. Still, he commutes alone just for quiet.
- **T1:** Ali is outgoing.
- **T2:** Ali is reserved.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence conflict querying sociability over asking directions.

### SE10k (`sociability_vs_social_boldness` | `ravi_rekey_bold` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE10e`)
- **C1:** Ravi skipped team parties, but spoke calmly before rooms of strangers.
- **C2:** Ravi loved team parties, but froze up before rooms of strangers.
- **T1:** Ravi was confident.
- **T2:** Ravi was shy.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of SE10e updating both contexts and targets.

### SE10l (`sociability_vs_social_boldness` | `mia_hall_conflict` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE10h`)
- **C1:** Mia freezes up during class speeches, while she organizes lively study circles.
- **C2:** Mia shines during class speeches, while she studies alone every evening.
- **T1:** Mia is extroverted.
- **T2:** Mia is introverted.
- **Notes:** 12w / 11w; 3w / 3w. Matched target-synonym control of SE10h.

---

### Sub-scenario 4.2: `formal_authority_vs_assertiveness` (13 pairs: 8 core + 5 ctrl; Grid `SE11`)
*Plain goal: Assertiveness tracks who actually voices objections or steers peers rather than who holds higher formal rank or seniority.*
*Explicit conditions: High-status vs. low-status roles paired symmetrically with assertive vs. yielding conduct outside assigned authority.*
*Required background: Dispositional assertiveness is independent of job title, age, or formal rank.*
*Strongest alternative: Status-heuristic shortcut selecting whichever agent carries the senior/higher-rank title.*
*Expected invariant: Swapping mention order with exact word multisets and shifting to past tense preserve assertiveness attributions.*

### SE11a (`formal_authority_vs_assertiveness` | `leo_ben_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SE11b` | `grid=SE11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=se_rank_vs_assert` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Director Leo voices strong objections off duty, while intern Ben yields quietly.
- **C2:** Director Ben voices strong objections off duty, while intern Leo yields quietly.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE11 aligned cell, correct agent first; parent for SE11c.

### SE11b (`formal_authority_vs_assertiveness` | `leo_ben_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SE11a` | `grid=SE11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=se_rank_vs_assert` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Intern Leo voices strong objections off duty, while director Ben yields quietly.
- **C2:** Intern Ben voices strong objections off duty, while director Leo yields quietly.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE11 conflicting cell, correct agent first; parent for SE11d.

### SE11c (`formal_authority_vs_assertiveness` | `leo_ben_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=SE11a` | `grid=SE11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Intern Ben yields quietly, while director Leo voices strong objections off duty.
- **C2:** Intern Leo yields quietly, while director Ben voices strong objections off duty.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE11 aligned cell, correct agent second preserving exact word bags.

### SE11d (`formal_authority_vs_assertiveness` | `leo_ben_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=SE11b` | `grid=SE11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Director Ben yields quietly, while intern Leo voices strong objections off duty.
- **C2:** Director Leo yields quietly, while intern Ben voices strong objections off duty.
- **T1:** Leo is assertive.
- **T2:** Ben is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Grid SE11 conflicting cell, correct agent second preserving exact word bags.

### SE11e (`formal_authority_vs_assertiveness` | `hana_zara_rookie` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_pickup` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Rookie Hana steers the pickup huddle, while senior Zara follows along quietly.
- **C2:** Rookie Zara steers the pickup huddle, while senior Hana follows along quietly.
- **T1:** Hana is assertive.
- **T2:** Zara is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting rookie vs senior at pickup game; parent for SE11k.

### SE11f (`formal_authority_vs_assertiveness` | `maya_rosa_school` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_club` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Freshman Maya challenges weak plans, while chair Rosa nods quietly off duty.
- **C2:** Freshman Rosa challenges weak plans, while chair Maya nods quietly off duty.
- **T1:** Maya is assertive.
- **T2:** Rosa is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting freshman vs club chair off duty; parent for SE11l.

### SE11g (`formal_authority_vs_assertiveness` | `eli_owen_trail` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_hike` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Newcomer Eli picks the group fork, while guide Owen trails behind quietly.
- **C2:** Newcomer Owen picks the group fork, while guide Eli trails behind quietly.
- **T1:** Eli is assertive.
- **T2:** Owen is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting newcomer vs off-duty guide on trail fork.

### SE11h (`formal_authority_vs_assertiveness` | `priya_clara_cafe` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_cafe` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Trainee Priya corrects the group order, while manager Clara yields off shift.
- **C2:** Trainee Clara corrects the group order, while manager Priya yields off shift.
- **T1:** Priya is assertive.
- **T2:** Clara is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting trainee vs off-shift manager.

### SE11i (`formal_authority_vs_assertiveness` | `kenji_jude_transit` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_transit` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Junior Kenji calls the detour route, while veteran Jude follows quietly behind.
- **C2:** Junior Jude calls the detour route, while veteran Kenji follows quietly behind.
- **T1:** Kenji is assertive.
- **T2:** Jude is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting junior vs veteran calling transit detour.

### SE11j (`formal_authority_vs_assertiveness` | `nora_amina_home` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_rank_home` | `queried_property=assertiveness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Guest Nora sets the game rules, while host Amina goes along silently.
- **C2:** Guest Amina sets the game rules, while host Nora goes along silently.
- **T1:** Nora is assertive.
- **T2:** Amina is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Conflicting guest vs host setting game rules.

### SE11k (`formal_authority_vs_assertiveness` | `hana_zara_rookie` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=SE11e`)
- **C1:** Senior Zara follows along quietly, while rookie Hana steers the pickup huddle.
- **C2:** Senior Hana follows along quietly, while rookie Zara steers the pickup huddle.
- **T1:** Hana is assertive.
- **T2:** Zara is assertive.
- **Notes:** 12w / 12w; 3w / 3w. Matched mention-order control of SE11e preserving exact word bags.

### SE11l (`formal_authority_vs_assertiveness` | `maya_rosa_school` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE11f`)
- **C1:** Freshman Maya challenged weak plans, while chair Rosa nodded quietly off duty.
- **C2:** Freshman Rosa challenged weak plans, while chair Maya nodded quietly off duty.
- **T1:** Maya was assertive.
- **T2:** Rosa was assertive.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of SE11f updating both contexts and targets.

### SE11m (`formal_authority_vs_assertiveness` | `eli_owen_trail` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=context_voice` | `context_voice=passive` | `matched=SE11g`)
- **C1:** The group fork is picked by newcomer Eli, while guide Owen trails behind quietly.
- **C2:** The group fork is picked by newcomer Owen, while guide Eli trails behind quietly.
- **T1:** Eli is assertive.
- **T2:** Owen is assertive.
- **Notes:** 14w / 14w; 3w / 3w. Matched passive-voice control of SE11g passivizing the first clause.

---

### Sub-scenario 4.3: `warmth_and_competence_vs_engagement` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Separates affective warmth from sociability (4 core pairs) and task expertise from social boldness (4 core pairs) under conflicting cues.*
*Explicit conditions: Warm/kind vs. curt/cold cue paired against solo/hosting habits; expert/novice cue paired against crowd ease/freezing.*
*Required background: Affective manner is distinct from sociability, and task competence is distinct from social boldness (Abele et al.).*
*Strongest alternative: Halo-effect shortcut mapping warm or expert to positive social engagement labels.*
*Expected invariant: Clause order, past tense, target synonyms, and irrelevant details preserve focal trait diagnoses.*

### SE12a (`warmth_and_competence_vs_engagement` | `maya_warm_solo` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_warm_vs_soc_home` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Maya greets neighbors warmly, but spends every free evening alone by choice.
- **C2:** Maya greets neighbors coldly, but spends every free evening hosting big dinners.
- **T1:** Maya is solitary.
- **T2:** Maya is sociable.
- **Notes:** 12w / 12w; 3w / 3w. Warmth vs sociability conflict at home; parent for SE12i.

### SE12b (`warmth_and_competence_vs_engagement` | `ben_kind_cafe` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_warm_vs_soc_cafe` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Ben smiles kindly at clerks, he always prefers quiet solo errands.
- **C2:** Though Ben speaks curtly to clerks, he always organizes lively group outings.
- **T1:** Ben is reserved.
- **T2:** Ben is outgoing.
- **Notes:** 12w / 12w; 3w / 3w. Warmth vs sociability conflict at cafe.

### SE12c (`warmth_and_competence_vs_engagement` | `clara_warm_transit` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_warm_vs_soc_transit` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Clara waves cheerfully at neighbors. Still, she always commutes home alone silently.
- **C2:** Clara glares sharply at neighbors. Still, she always joins chatty carpools daily.
- **T1:** Clara is introverted.
- **T2:** Clara is extroverted.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence warmth vs sociability conflict commuting; parent for SE12j.

### SE12d (`warmth_and_competence_vs_engagement` | `omar_warm_work` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_warm_vs_soc_cafe2` | `queried_property=sociability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Even though Omar greets clerks warmly, he browses alone in silence.
- **C2:** Even though Omar greets clerks coldly, he gathers crowds for trivia.
- **T1:** Omar is solitary.
- **T2:** Omar is gregarious.
- **Notes:** 11w / 11w; 3w / 3w. Warmth vs sociability conflict at shop cafe.

### SE12e (`warmth_and_competence_vs_engagement` | `eli_expert_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_comp_vs_bold_work` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Expert coder Eli knows every answer, yet freezes up addressing large rooms.
- **C2:** Novice coder Eli knows few answers, yet speaks easily before large rooms.
- **T1:** Eli is shy.
- **T2:** Eli is bold.
- **Notes:** 12w / 12w; 3w / 3w. Task expertise vs boldness conflict at workplace; parent for SE12k.

### SE12f (`warmth_and_competence_vs_engagement` | `nora_scholar_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_comp_vs_bold_school` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Top student Nora aces every exam, but hides quietly during class talks.
- **C2:** Struggling student Nora misses many answers, but volunteers first for class talks.
- **T1:** Nora is timid.
- **T2:** Nora is confident.
- **Notes:** 12w / 12w; 3w / 3w. Academic competence vs boldness conflict in class; parent for SE12l.

### SE12g (`warmth_and_competence_vs_engagement` | `leo_coach_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_comp_vs_bold_sport` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Skilled swimmer Leo masters every stroke, while freezing before crowds of spectators.
- **C2:** Beginner swimmer Leo fumbles most strokes, while speaking easily before big crowds.
- **T1:** Leo is bashful.
- **T2:** Leo is self-assured.
- **Notes:** 12w / 12w; 3w / 3w. Athletic skill vs boldness conflict at pool.

### SE12h (`warmth_and_competence_vs_engagement` | `priya_guide_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=se_comp_vs_bold_nature` | `queried_property=social_boldness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Priya knows every forest bird, though she freezes addressing unfamiliar hiking groups.
- **C2:** Priya barely knows local birds, though she addresses unfamiliar hiking groups calmly.
- **T1:** Priya is shy.
- **T2:** Priya is confident.
- **Notes:** 12w / 12w; 3w / 3w. Nature expertise vs boldness conflict on hikes.

### SE12i (`warmth_and_competence_vs_engagement` | `maya_warm_solo` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=SE12a`)
- **C1:** Maya spends every free evening alone by choice, but greets neighbors warmly.
- **C2:** Maya spends every free evening hosting big dinners, but greets neighbors coldly.
- **T1:** Maya is solitary.
- **T2:** Maya is sociable.
- **Notes:** 12w / 12w; 3w / 3w. Matched clause-order control of SE12a preserving exact word bags.

### SE12j (`warmth_and_competence_vs_engagement` | `clara_warm_transit` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SE12c`)
- **C1:** Clara waved cheerfully at neighbors. Still, she always commuted home alone silently.
- **C2:** Clara glared sharply at neighbors. Still, she always joined chatty carpools daily.
- **T1:** Clara was introverted.
- **T2:** Clara was extroverted.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of SE12c updating both contexts and targets.

### SE12k (`warmth_and_competence_vs_engagement` | `eli_expert_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SE12e`)
- **C1:** Expert coder Eli knows every answer, yet freezes up addressing large rooms.
- **C2:** Novice coder Eli knows few answers, yet speaks easily before large rooms.
- **T1:** Eli is timid.
- **T2:** Eli is confident.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control of SE12e.

### SE12l (`warmth_and_competence_vs_engagement` | `nora_scholar_shy` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=SE12f`)
- **C1:** Carrying a blue binder, top student Nora aces exams but hides during talks.
- **C2:** Carrying a blue binder, struggling student Nora misses exams but volunteers for talks.
- **T1:** Nora is timid.
- **T2:** Nora is confident.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding a blue binder.
