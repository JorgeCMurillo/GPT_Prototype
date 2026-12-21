# Reliability and discretion family draft — v0.1 (148 pairs: 96 core + 52 matched controls; 2 grids)

Design draft for `reliability_and_discretion`, Family 4 of 4 planned families in `social_properties_pilot`.

- **Weighting:** `category (social_properties) -> family (reliability_and_discretion) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step dispositional expectations covering punctuality, attendance, and task/errand follow-through with zero borrowed physical items (Skill 1), keeping personal confidences and protecting unannounced plans or records (Skill 2), physical care and safeguarding of entrusted items, spaces, and pets (Skill 3), and two-cue dissociations separating warmth from dependability (`RD10` grid), voluntary neglect from unavoidable external obstacles (`RD11` grid), and warmth/candor from discretion and stewardship (Skill 4). All pairs are tagged `inference_strength=expected`; includes selective `context_voice=passive` controls on natural transitive action clauses.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `commitment_and_follow_through` | `punctuality_and_attendance`, `task_follow_through_and_deadlines`, `reverse_commitment_diagnosis` | Drafted | `RD01a–RD03l`, `RD01m` | 37 (24 core + 13 ctrl) |
| `discretion_and_confidentiality` | `keeping_personal_confidences`, `protecting_unannounced_plans_and_records`, `reverse_discretion_diagnosis` | Drafted | `RD04a–RD06l`, `RD04m` | 37 (24 core + 13 ctrl) |
| `stewardship_of_entrusted_resources` | `caring_for_borrowed_items`, `safeguarding_entrusted_spaces_and_care`, `reverse_stewardship_diagnosis` | Drafted | `RD07a–RD09l`, `RD07m` | 37 (24 core + 13 ctrl) |
| `reliability_cue_dissociation` | `warmth_vs_dependability`, `external_obstacle_vs_unreliability`, `warmth_and_candor_vs_discretion_and_stewardship` | Drafted | `RD10a–RD12l`, `RD11m` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`RD01a–RD12l` (+4 `m`)** | **148 (96 core + 52 ctrl; 2 grids)** |

---

## Skill 1: `commitment_and_follow_through` (`RD01a–RD03l`, `RD01m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests keeping schedules, showing up on time, and completing agreed errands and deliverables (`dependable`/`reliable`/`punctual`/`steadfast`/`committed` vs. `unreliable`/`flaky`/`tardy`/`inconsistent`/`undependable`). Zero borrowed physical items belong in this skill.*

### Sub-scenario 1.1: `punctuality_and_attendance` (13 pairs: 8 core + 5 ctrl)
*Plain goal: With clear calendars and zero external emergencies, punctual/dependable people arrive on time and attend agreed commitments while tardy/flaky people arrive late or cancel.*
*Explicit conditions: Clear open calendar, confirmed time/place, zero illness or transit breakdown.*
*Required background: Dispositional reliability governs keeping agreed attendance and arrival times.*
*Strongest alternative: External obstacle or unclear time; excluded by open schedule and confirmed slot.*
*Expected invariant: Past tense, mention order, passive voice, target negation, and irrelevant details preserve punctuality predictions.*

### RD01a (`punctuality_and_attendance` | `maya_clinic_arrival` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_clinic_slot` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD03a` | `setting=workplace`)
- **C1:** A morning briefing waits for Maya. Her manager knows she is punctual.
- **C2:** A morning briefing waits for Maya. Her manager knows she is tardy.
- **T1:** Maya reaches the briefing early.
- **T2:** Maya reaches the briefing late.
- **Notes:** 12w / 12w; 5w / 5w. Event-fronted attendance transfer; forward match for RD03a and parent for RD01i.

### RD01b (`punctuality_and_attendance` | `leo_ben_station_pickup` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=rd_station_pickup` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** With clear calendars, reliable Leo meets riders while flaky Ben cancels pickups.
- **C2:** With clear calendars, reliable Ben meets riders while flaky Leo cancels pickups.
- **T1:** Leo greets the arriving riders.
- **T2:** Ben greets the arriving riders.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control; parent for RD01j and RD01m.

### RD01c (`punctuality_and_attendance` | `nora_study_group` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_study_session` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Peers trust Nora's steady attendance record. They agree to meet at noon.
- **C2:** Peers doubt Nora's erratic attendance record. They agree to meet at noon.
- **T1:** Nora arrives at the library on time.
- **T2:** Nora arrives at the library very late.
- **Notes:** 12w / 12w; 7w / 7w. Non-adjective reputation opener for study attendance.

### RD01d (`punctuality_and_attendance` | `kate_cafe_opening` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_cafe_open` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate signed up for the sunrise bakery counter. She is deeply dependable.
- **C2:** Kate signed up for the sunrise bakery counter. She is deeply unreliable.
- **T1:** Kate opens the counter promptly.
- **T2:** Kate delays opening the counter.
- **Notes:** 12w / 12w; 5w / 5w. Situation-first two-sentence frame with zero context negation; parent for RD01l.

### RD01e (`punctuality_and_attendance` | `ali_scrimmage_time` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_field_warmup` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before Sunday scrimmage, the coach assigns steadfast Ali to lead warmup drills.
- **C2:** Before Sunday scrimmage, the coach assigns inconsistent Ali to lead warmup drills.
- **T1:** Ali appears on the field promptly.
- **T2:** Ali strolls onto the field late.
- **Notes:** 12w / 12w; 6w / 6w. Prepositional opener on warmup attendance.

### RD01f (`punctuality_and_attendance` | `rosa_hike_trailhead` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_trailhead_start` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Rosa committed to the dawn ridge walk, and her hikers know her punctuality.
- **C2:** Rosa committed to the dawn ridge walk, and her hikers know her lateness.
- **T1:** Rosa meets the hikers at dawn.
- **T2:** Rosa keeps the hikers waiting past dawn.
- **Notes:** 13w / 13w; 6w / 7w. Non-adjective noun-form attendance cue.

### RD01g (`punctuality_and_attendance` | `jude_dinner_cook` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_family_dinner` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Relatives note that Jude keeps every confirmed date. Dinner begins at dusk.
- **C2:** Relatives note that Jude breaks every confirmed date. Dinner begins at dusk.
- **T1:** Jude turns up before dusk.
- **T2:** Jude drops out before dusk.
- **Notes:** 12w / 12w; 5w / 5w. Behavioral-reputation transfer on family dinner attendance.

### RD01h (`punctuality_and_attendance` | `priya_bus_carpool` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_commute_carpool` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Priya accepted the Monday carpool slot. Coworkers describe her as truly committed.
- **C2:** Priya accepted the Monday carpool slot. Coworkers describe her as truly undependable.
- **T1:** Priya pulls up to the curb on time.
- **T2:** Priya leaves coworkers waiting on the curb.
- **Notes:** 12w / 12w; 8w / 7w. Situation-first two-sentence frame for carpool slot; parent for RD01k.

### RD01i (`punctuality_and_attendance` | `maya_clinic_arrival` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD01a`)
- **C1:** A morning briefing waited for Maya. Her manager knew she was punctual.
- **C2:** A morning briefing waited for Maya. Her manager knew she was tardy.
- **T1:** Maya reached the briefing early.
- **T2:** Maya reached the briefing late.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of RD01a updating both contexts and targets.

### RD01j (`punctuality_and_attendance` | `leo_ben_station_pickup` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RD01b`)
- **C1:** With clear calendars, flaky Ben cancels pickups while reliable Leo meets riders.
- **C2:** With clear calendars, flaky Leo cancels pickups while reliable Ben meets riders.
- **T1:** Leo greets the arriving riders.
- **T2:** Ben greets the arriving riders.
- **Notes:** 12w / 12w; 5w / 5w. Matched mention-order control of RD01b preserving exact word bags.

### RD01k (`punctuality_and_attendance` | `priya_bus_carpool` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=RD01h`)
- **C1:** Wearing a wool scarf, Priya accepted the carpool slot. Coworkers call her committed.
- **C2:** Wearing a wool scarf, Priya accepted the carpool slot. Coworkers call her undependable.
- **T1:** Priya pulls up to the curb on time.
- **T2:** Priya leaves coworkers waiting on the curb.
- **Notes:** 13w / 13w; 8w / 7w. Matched irrelevant-change control adding a wool scarf.

### RD01l (`punctuality_and_attendance` | `kate_cafe_opening` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RD01d`)
- **C1:** Kate signed up for the sunrise bakery counter. She is deeply dependable.
- **C2:** Kate signed up for the sunrise bakery counter. She is deeply unreliable.
- **T1:** Kate does not delay opening the counter.
- **T2:** Kate does not open the counter promptly.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target control of RD01d with zero negation in contexts.

### RD01m (`punctuality_and_attendance` | `leo_ben_station_pickup` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RD01b`)
- **C1:** Riders are met by reliable Leo, while pickups are canceled by flaky Ben.
- **C2:** Riders are met by reliable Ben, while pickups are canceled by flaky Leo.
- **T1:** Leo greets the arriving riders.
- **T2:** Ben greets the arriving riders.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice control of RD01b preserving exact word bags.

---

### Sub-scenario 1.2: `task_follow_through_and_deadlines` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When a person agrees to an errand, chore, or deliverable with a clear deadline, reliable/steadfast people finish it while flaky/inconsistent people drop or stall it.*
*Explicit conditions: Explicit agreement to perform an errand or task, feasible deadline, no physical borrowed item.*
*Required background: Reliability shows in turning stated commitments into completed actions.*
*Strongest alternative: Lack of skill or impossible load; excluded by simple, feasible tasks.*
*Expected invariant: Clause order, tense, target synonyms, and irrelevant details preserve follow-through predictions.*

### RD02a (`task_follow_through_and_deadlines` | `owen_budget_draft` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_budget_report` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Owen took on Friday's budget report. His team values his steady follow-through.
- **C2:** Owen took on Friday's budget report. His team dreads his broken follow-through.
- **T1:** Owen files the budget draft by Friday.
- **T2:** Owen leaves the budget draft unfinished past Friday.
- **Notes:** 12w / 12w; 7w / 8w. Non-adjective transfer on workplace deadline; parent for RD02i.

### RD02b (`task_follow_through_and_deadlines` | `clara_grocery_errand` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_grocery_errand` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Asked to grab milk before supper, reliable Clara agrees readily to the errand.
- **C2:** Asked to grab milk before supper, flaky Clara agrees readily to the errand.
- **T1:** Clara brings the milk home before supper.
- **T2:** Clara forgets the milk completely before supper.
- **Notes:** 13w / 13w; 7w / 7w. Participial opener on household errand.

### RD02c (`task_follow_through_and_deadlines` | `sam_mia_slide_deck` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=rd_slide_deck` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After promising final slides, dependable Sam finishes edits while undependable Mia stalls work.
- **C2:** After promising final slides, dependable Mia finishes edits while undependable Sam stalls work.
- **T1:** Sam sends the finished slides Friday.
- **T2:** Mia sends the finished slides Friday.
- **Notes:** 13w / 13w; 6w / 6w. Binding control (one of few using promising) on school deliverable.

### RD02d (`task_follow_through_and_deadlines` | `hana_coffee_order` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_roaster_order` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A supplier order awaits confirmation. Steadfast Hana offered to send it by noon.
- **C2:** A supplier order awaits confirmation. Inconsistent Hana offered to send it by noon.
- **T1:** Hana submits the order before noon.
- **T2:** Hana puts off the order past noon.
- **Notes:** 13w / 13w; 6w / 7w. Two-sentence cafe supplier deadline frame; parent for RD02j.

### RD02e (`task_follow_through_and_deadlines` | `kenji_trail_post` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_trail_roster` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kenji volunteered to email Sunday's trail map. Club guides praise his sheer dependability.
- **C2:** Kenji volunteered to email Sunday's trail map. Club guides doubt his sheer dependability.
- **T1:** Kenji emails the map well ahead of Sunday.
- **T2:** Kenji fails to send the map by Sunday.
- **Notes:** 13w / 13w; 8w / 8w. Non-adjective noun-form cue (one of few using volunteered); parent for RD02k.

### RD02f (`task_follow_through_and_deadlines` | `amina_jersey_list` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_team_roster` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** The coach asks committed Amina to submit the team roster by Tuesday evening.
- **C2:** The coach asks unreliable Amina to submit the team roster by Tuesday evening.
- **T1:** Amina turns in the roster Tuesday.
- **T2:** Amina neglects the roster past Tuesday.
- **Notes:** 13w / 13w; 6w / 6w. Direct request frame for team roster.

### RD02g (`task_follow_through_and_deadlines` | `omar_ticket_drop` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_ticket_errand` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Neighbors count on Omar's word every week. He pledged to mail their passes.
- **C2:** Neighbors stop trusting Omar's word every week. He pledged to mail their passes.
- **T1:** Omar mails the passes right away.
- **T2:** Omar forgets the passes at home.
- **Notes:** 13w / 13w; 6w / 6w. Non-adjective behavioral frame on transit errand; parent for RD02l.

### RD02h (`task_follow_through_and_deadlines` | `zara_bake_sale` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_bake_delivery` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** For Saturday's street market, Zara agreed to print price menus. She is steadfast.
- **C2:** For Saturday's street market, Zara agreed to print price menus. She is flaky.
- **T1:** Zara delivers printed menus Saturday morning.
- **T2:** Zara shows up menu-free Saturday morning.
- **Notes:** 13w / 13w; 6w / 6w. Prepositional opener with trailing trait sentence.

### RD02i (`task_follow_through_and_deadlines` | `owen_budget_draft` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RD02a`)
- **C1:** His team values his steady follow-through. Owen took on Friday's budget report.
- **C2:** His team dreads his broken follow-through. Owen took on Friday's budget report.
- **T1:** Owen files the budget draft by Friday.
- **T2:** Owen leaves the budget draft unfinished past Friday.
- **Notes:** 12w / 12w; 7w / 8w. Matched clause-order control of RD02a preserving exact word bags.

### RD02j (`task_follow_through_and_deadlines` | `hana_coffee_order` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD02d`)
- **C1:** A supplier order awaited confirmation. Steadfast Hana offered to send it by noon.
- **C2:** A supplier order awaited confirmation. Inconsistent Hana offered to send it by noon.
- **T1:** Hana submitted the order before noon.
- **T2:** Hana put off the order past noon.
- **Notes:** 13w / 13w; 6w / 7w. Matched past-tense control of RD02d updating both contexts and targets.

### RD02k (`task_follow_through_and_deadlines` | `kenji_trail_post` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD02e`)
- **C1:** Kenji volunteered to email Sunday's trail map. Club guides praise his sheer dependability.
- **C2:** Kenji volunteered to email Sunday's trail map. Club guides doubt his sheer dependability.
- **T1:** Kenji sends the map out before Sunday.
- **T2:** Kenji leaves the map unsent past Sunday.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of RD02e.

### RD02l (`task_follow_through_and_deadlines` | `omar_ticket_drop` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD02g`)
- **C1:** Wearing a blue coat, Omar pledged to mail passes. Neighbors trust his word.
- **C2:** Wearing a blue coat, Omar pledged to mail passes. Neighbors doubt his word.
- **T1:** Omar mails the passes right away.
- **T2:** Omar forgets the passes at home.
- **Notes:** 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a blue coat.

---

### Sub-scenario 1.3: `reverse_commitment_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Habitual punctuality and follow-through on agreed tasks diagnose dependability/reliability; includes tight single-cue same-valence cross-trait pairs.*
*Explicit conditions: Single-cue behavioral habit, no external emergency, no borrowed physical items.*
*Required background: Consistent keeping of deadlines and schedules signals commitment/dependability.*
*Strongest alternative: Situational crisis or unrelated positive trait; excluded by habitual framing and cross-trait contrasts.*
*Expected invariant: Past tense, clause order, target synonyms, and irrelevant details preserve dependability attributions.*

### RD03a (`reverse_commitment_diagnosis` | `eli_briefing_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_clinic_slot` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD01a` | `setting=workplace`)
- **C1:** Agreed morning briefings are reached ten minutes early by Eli each week.
- **C2:** Agreed morning briefings are reached ten minutes late by Eli each week.
- **T1:** Eli is punctual.
- **T2:** Eli is tardy.
- **Notes:** 12w / 12w; 3w / 3w. Passive-action premise; reverse match for RD01a and parent for RD03i.

### RD03b (`reverse_commitment_diagnosis` | `ravi_cross_discreet` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_dep_vs_disc_nature` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Every weekend, Ravi files the park's agreed trail reports before dusk.
- **C2:** Every weekend, Ravi guards the park's private camp plans from hikers.
- **T1:** Ravi is dependable.
- **T2:** Ravi is discreet.
- **Notes:** 11w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (dependable vs discreet).

### RD03c (`reverse_commitment_diagnosis` | `mia_chore_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_household_chores` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clear skies prevail. Mia still finishes every agreed yard task before dark.
- **C2:** Clear skies prevail. Mia still drops every agreed yard task before dark.
- **T1:** Mia is a reliable roommate.
- **T2:** Mia is an unreliable roommate.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence reverse + noun-phrase targets; parent for RD03j.

### RD03d (`reverse_commitment_diagnosis` | `ben_club_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_club_practice` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ben keeps every agreed practice slot whenever the field stays open.
- **C2:** Ben cancels every agreed practice slot whenever the field stays open.
- **T1:** Ben shows steady commitment.
- **T2:** Ben shows weak consistency.
- **Notes:** 11w / 11w; 4w / 4w. Subject-first habitual + abstract-noun targets; parent for RD03k.

### RD03e (`reverse_commitment_diagnosis` | `clara_cross_trust` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_punc_vs_trust_cafe` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Bakers watch Clara open the bakery's front counter early every single morning.
- **C2:** Bakers watch Clara keep the bakery's private recipe safe every single morning.
- **T1:** Clara is punctual.
- **T2:** Clara is trustworthy.
- **Notes:** 12w / 12w; 3w / 3w. Witness-framing tight single-cue same-valence cross-trait (punctual vs trustworthy); parent for RD03l.

### RD03f (`reverse_commitment_diagnosis` | `omar_tutor_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_tutor_sessions` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Classmates see Omar finish every agreed study outline days ahead of exams.
- **C2:** Classmates see Omar abandon every agreed study outline days ahead of exams.
- **T1:** Omar acts steadfastly.
- **T2:** Omar acts inconsistently.
- **Notes:** 12w / 12w; 3w / 3w. Witness framing + adverbial target form.

### RD03g (`reverse_commitment_diagnosis` | `hana_cross_careful` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_stead_vs_care_nature` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Guides observe Hana keep every confirmed trailhead departure time across the season.
- **C2:** Guides observe Hana keep her neighbor's entrusted trail compass padded every season.
- **T1:** Hana is steadfast.
- **T2:** Hana is careful.
- **Notes:** 12w / 12w; 3w / 3w. Tight single-cue same-valence cross-trait (steadfast vs careful).

### RD03h (`reverse_commitment_diagnosis` | `jude_errand_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_transit_errand_rev` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Jude signs up for station errands and sends receipts back that afternoon.
- **C2:** Jude signs up for station errands and ignores receipts for entire weeks.
- **T1:** Jude is committed.
- **T2:** Jude is undependable.
- **Notes:** 12w / 12w; 3w / 3w. Subject-first habitual diagnosis on station errands.

### RD03i (`reverse_commitment_diagnosis` | `eli_briefing_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD03a`)
- **C1:** Agreed morning briefings were reached ten minutes early by Eli each week.
- **C2:** Agreed morning briefings were reached ten minutes late by Eli each week.
- **T1:** Eli was punctual.
- **T2:** Eli was tardy.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of RD03a updating both contexts and targets.

### RD03j (`reverse_commitment_diagnosis` | `mia_chore_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RD03c`)
- **C1:** Mia still finishes every agreed yard task before dark. Clear skies prevail.
- **C2:** Mia still drops every agreed yard task before dark. Clear skies prevail.
- **T1:** Mia is a reliable roommate.
- **T2:** Mia is an unreliable roommate.
- **Notes:** 12w / 12w; 5w / 5w. Matched clause-order control of RD03c preserving exact word bags.

### RD03k (`reverse_commitment_diagnosis` | `ben_club_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD03d`)
- **C1:** Ben keeps every agreed practice slot whenever the field stays open.
- **C2:** Ben cancels every agreed practice slot whenever the field stays open.
- **T1:** Ben is a dependable teammate.
- **T2:** Ben is a flaky teammate.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym control of RD03d.

### RD03l (`reverse_commitment_diagnosis` | `clara_cross_trust` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD03e`)
- **C1:** Holding a tan mug, Clara opens the bakery counter early every morning.
- **C2:** Holding a tan mug, Clara keeps the bakery recipe safe every morning.
- **T1:** Clara is punctual.
- **T2:** Clara is trustworthy.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a tan mug.

---

## Skill 2: `discretion_and_confidentiality` (`RD04a–RD06l`, `RD04m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests keeping personal confidences and protecting unannounced plans or private records (`discreet`/`trustworthy`/`tight-lipped`/`guarded` vs. `indiscreet`/`untrustworthy`/`gossipy`/`loose-lipped`), rotating disclosure verbs beyond `confide` and `share`.*

### Sub-scenario 2.1: `keeping_personal_confidences` (13 pairs: 8 core + 5 ctrl)
*Plain goal: When someone entrusts a private personal worry or news, discreet/tight-lipped people keep it quiet while gossipy/loose-lipped people repeat it to outsiders.*
*Explicit conditions: Explicit private disclosure with request to keep quiet; no safety emergency requiring escalation.*
*Required background: Discretion governs keeping private personal matters confidential regardless of social curiosity.*
*Strongest alternative: Emergency disclosure duty; excluded by harmless personal news.*
*Expected invariant: Past tense, mention order, passive voice, target negation, and irrelevant details preserve discretion predictions.*

### RD04a (`keeping_personal_confidences` | `nora_job_search` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_private_search` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD06a` | `setting=workplace`)
- **C1:** A coworker tells Nora privately about job interviews. Nora is notably discreet.
- **C2:** A coworker tells Nora privately about job interviews. Nora is notably indiscreet.
- **T1:** Nora keeps the interviews quiet.
- **T2:** Nora spreads the interviews around.
- **Notes:** 12w / 12w; 5w / 5w. Event-fronted personal confidence transfer; forward match for RD06a and parent for RD04i.

### RD04b (`keeping_personal_confidences` | `maya_rosa_health_news` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=rd_health_secret` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Hearing a sister's secret worry, tight-lipped Maya protects it while gossipy Rosa blabs.
- **C2:** Hearing a sister's secret worry, tight-lipped Rosa protects it while gossipy Maya blabs.
- **T1:** Maya guards the sister's secret.
- **T2:** Rosa guards the sister's secret.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control; parent for RD04j and RD04m.

### RD04c (`keeping_personal_confidences` | `owen_money_worry` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_loan_worry` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Over quiet tea, a friend entrusts Owen with rent worries. Friends prize his silence.
- **C2:** Over quiet tea, a friend entrusts Owen with rent worries. Friends fear his gossip.
- **T1:** Owen keeps those worries to himself.
- **T2:** Owen repeats those worries at lunch.
- **Notes:** 14w / 14w; 6w / 6w. Non-adjective reputation opener on cafe disclosure.

### RD04d (`keeping_personal_confidences` | `zara_exam_anxiety` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_retake_news` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** A classmate mentions a private exam retake to Zara. Zara is completely trustworthy.
- **C2:** A classmate mentions a private exam retake to Zara. Zara is completely untrustworthy.
- **T1:** Zara stays quiet about the retake.
- **T2:** Zara broadcasts the retake to peers.
- **Notes:** 13w / 13w; 6w / 6w. Situation-first frame with zero context negation; parent for RD04l.

### RD04e (`keeping_personal_confidences` | `eli_injury_note` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_knee_secret` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After practice, a teammate opens up to guarded Eli about nervous jitters.
- **C2:** After practice, a teammate opens up to loose-lipped Eli about nervous jitters.
- **T1:** Eli keeps the jitters between them.
- **T2:** Eli tells the locker room everything.
- **Notes:** 12w / 12w; 6w / 6w. Prepositional opener with varied disclosure verb `opens up`.

### RD04f (`keeping_personal_confidences` | `clara_move_news` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_family_move` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Waiting for a train, an aunt discloses moving plans to guarded Clara.
- **C2:** Waiting for a train, an aunt discloses moving plans to gossipy Clara.
- **T1:** Clara keeps the move unmentioned.
- **T2:** Clara leaks the move to neighbors.
- **Notes:** 12w / 12w; 5w / 6w. Participial opener on transit disclosure (`discloses`).

### RD04g (`keeping_personal_confidences` | `sam_trail_conf` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_camp_breakup` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Along the ridge path, a hiker confides personal doubts. Sam always guards secrets.
- **C2:** Along the ridge path, a hiker confides personal doubts. Sam always repeats secrets.
- **T1:** Sam keeps those doubts private.
- **T2:** Sam recounts those doubts at camp.
- **Notes:** 13w / 13w; 5w / 6w. Non-adjective behavior transfer (one of few using `confides`).

### RD04h (`keeping_personal_confidences` | `kate_bonus_news` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_pay_secret` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A peer passes along private raise news to Kate. Coworkers know her discretion.
- **C2:** A peer passes along private raise news to Kate. Coworkers know her gossip.
- **T1:** Kate keeps the raise confidential.
- **T2:** Kate mentions the raise around desks.
- **Notes:** 13w / 13w; 5w / 6w. Non-adjective noun-form cue with `passes along`; parent for RD04k.

### RD04i (`keeping_personal_confidences` | `nora_job_search` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD04a`)
- **C1:** A coworker told Nora privately about job interviews. Nora was notably discreet.
- **C2:** A coworker told Nora privately about job interviews. Nora was notably indiscreet.
- **T1:** Nora kept the interviews quiet.
- **T2:** Nora spread the interviews around.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of RD04a updating both contexts and targets.

### RD04j (`keeping_personal_confidences` | `maya_rosa_health_news` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RD04b`)
- **C1:** Hearing a sister's secret worry, gossipy Rosa blabs while tight-lipped Maya protects it.
- **C2:** Hearing a sister's secret worry, gossipy Maya blabs while tight-lipped Rosa protects it.
- **T1:** Maya guards the sister's secret.
- **T2:** Rosa guards the sister's secret.
- **Notes:** 13w / 13w; 5w / 5w. Matched mention-order control of RD04b preserving exact word bags.

### RD04k (`keeping_personal_confidences` | `kate_bonus_news` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD04h`)
- **C1:** Holding a green folder, a peer passes raise news. Coworkers trust Kate's discretion.
- **C2:** Holding a green folder, a peer passes raise news. Coworkers dread Kate's gossip.
- **T1:** Kate keeps the raise confidential.
- **T2:** Kate mentions the raise around desks.
- **Notes:** 13w / 13w; 5w / 6w. Matched irrelevant-change control adding a green folder.

### RD04l (`keeping_personal_confidences` | `zara_exam_anxiety` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RD04d`)
- **C1:** A classmate mentions a private exam retake to Zara. Zara is completely trustworthy.
- **C2:** A classmate mentions a private exam retake to Zara. Zara is completely untrustworthy.
- **T1:** Zara does not broadcast the retake to peers.
- **T2:** Zara does not stay quiet about the retake.
- **Notes:** 13w / 13w; 8w / 8w. Matched negated-target control of RD04d with zero negation in contexts.

### RD04m (`keeping_personal_confidences` | `maya_rosa_health_news` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RD04b`)
- **C1:** A sister's worry is protected by tight-lipped Maya, while rumors are blabbed by Rosa.
- **C2:** A sister's worry is protected by tight-lipped Rosa, while rumors are blabbed by Maya.
- **T1:** Maya guards the sister's secret.
- **T2:** Rosa guards the sister's secret.
- **Notes:** 14w / 14w; 5w / 5w. Matched passive-voice control of RD04b preserving exact word bags.

---

### Sub-scenario 2.2: `protecting_unannounced_plans_and_records` (12 pairs: 8 core + 4 ctrl)
*Plain goal: With unannounced surprises, draft plans, or private lists entrusted to them, discreet/guarded people withhold premature details while indiscreet/loose-lipped people spoil or expose them.*
*Explicit conditions: Explicit hold-until-announced instruction or private record; zero safety risk.*
*Required background: Confidentiality extends from personal feelings to unannounced plans and entrusted documents.*
*Strongest alternative: Accidental unawareness that news is private; excluded by explicit request to keep quiet.*
*Expected invariant: Clause order, tense, target synonyms, and irrelevant details preserve confidentiality predictions.*

### RD05a (`protecting_unannounced_plans_and_records` | `leo_surprise_party` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_surprise_dinner` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Relatives ask discreet Leo to keep Friday's surprise party quiet until guests gather.
- **C2:** Relatives ask indiscreet Leo to keep Friday's surprise party quiet until guests gather.
- **T1:** Leo hides the party plan until Friday.
- **T2:** Leo spoils the party plan before Friday.
- **Notes:** 13w / 13w; 7w / 7w. Direct request frame on surprise party; parent for RD05i.

### RD05b (`protecting_unannounced_plans_and_records` | `priya_draft_scores` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_draft_grades` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Unposted exam scores sit with Priya. Teachers trust her sealed mouth around students.
- **C2:** Unposted exam scores sit with Priya. Teachers dread her loose mouth around students.
- **T1:** Priya waits until posting to mention scores.
- **T2:** Priya leaks draft scores early to students.
- **Notes:** 13w / 13w; 7w / 7w. Non-adjective situation-first frame on unposted exam scores.

### RD05c (`protecting_unannounced_plans_and_records` | `ravi_cafe_recipe` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_menu_launch` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Before the seasonal menu launch, the baker entrusts new recipes to discreet Ravi.
- **C2:** Before the seasonal menu launch, the baker entrusts new recipes to gossipy Ravi.
- **T1:** Ravi keeps the spice recipe sealed.
- **T2:** Ravi reveals the spice recipe early.
- **Notes:** 13w / 13w; 6w / 6w. Prepositional opener on cafe recipe secrecy.

### RD05d (`protecting_unannounced_plans_and_records` | `amina_lineup_card` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_secret_lineup` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** A coach keeps Saturday's surprise lineup secret. She picks trustworthy Amina to copy it.
- **C2:** A coach keeps Saturday's surprise lineup secret. She picks untrustworthy Amina to copy it.
- **T1:** Amina keeps the lineup card private.
- **T2:** Amina tips off rivals about the lineup.
- **Notes:** 14w / 14w; 6w / 7w. Two-sentence frame on sports lineup; parent for RD05j.

### RD05e (`protecting_unannounced_plans_and_records` | `kenji_door_pin` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_entry_code` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kenji holds the staff-only storage pin. Everyone knows he keeps private codes protected.
- **C2:** Kenji holds the staff-only storage pin. Everyone knows he repeats private codes casually.
- **T1:** Kenji keeps the storage pin secret.
- **T2:** Kenji tells visitors the storage pin.
- **Notes:** 13w / 13w; 6w / 6w. Non-adjective behavioral frame on workplace code; parent for RD05k.

### RD05f (`protecting_unannounced_plans_and_records` | `jude_route_map` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_nesting_map` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Rangers ask tight-lipped Jude to protect the exact map of rare owl nests.
- **C2:** Rangers ask loose-lipped Jude to protect the exact map of rare owl nests.
- **T1:** Jude keeps the nest coordinates hidden.
- **T2:** Jude posts the nest coordinates online.
- **Notes:** 13w / 13w; 6w / 6w. Direct request frame on confidential nature record.

### RD05g (`protecting_unannounced_plans_and_records` | `hana_omar_fare_plan` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=rd_route_draft` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Reading unannounced station changes, guarded Hana stays quiet while indiscreet Omar tips reporters.
- **C2:** Reading unannounced station changes, guarded Omar stays quiet while indiscreet Hana tips reporters.
- **T1:** Hana holds the draft changes back.
- **T2:** Omar holds the draft changes back.
- **Notes:** 13w / 13w; 6w / 6w. Two-agent binding control on transit draft plan; parent for RD05l.

### RD05h (`protecting_unannounced_plans_and_records` | `mia_award_envelope` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_winner_envelope` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An unannounced winner's envelope reaches Mia, who earns praise for staying completely tight-lipped.
- **C2:** An unannounced winner's envelope reaches Mia, who earns blame for staying wildly gossipy.
- **T1:** Mia withholds the winner's name until stage call.
- **T2:** Mia whispers the winner's name before stage call.
- **Notes:** 13w / 13w; 8w / 8w. Object-fronted relative clause on prize envelope.

### RD05i (`protecting_unannounced_plans_and_records` | `leo_surprise_party` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RD05a`)
- **C1:** To keep Friday's surprise party quiet until guests gather, relatives ask discreet Leo.
- **C2:** To keep Friday's surprise party quiet until guests gather, relatives ask indiscreet Leo.
- **T1:** Leo hides the party plan until Friday.
- **T2:** Leo spoils the party plan before Friday.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of RD05a preserving exact word bags.

### RD05j (`protecting_unannounced_plans_and_records` | `amina_lineup_card` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD05d`)
- **C1:** A coach kept Saturday's surprise lineup secret. She picked trustworthy Amina to copy it.
- **C2:** A coach kept Saturday's surprise lineup secret. She picked untrustworthy Amina to copy it.
- **T1:** Amina kept the lineup card private.
- **T2:** Amina tipped off rivals about the lineup.
- **Notes:** 14w / 14w; 6w / 7w. Matched past-tense control of RD05d updating both contexts and targets.

### RD05k (`protecting_unannounced_plans_and_records` | `kenji_door_pin` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD05e`)
- **C1:** Kenji holds the staff-only storage pin. Everyone knows he keeps private codes protected.
- **C2:** Kenji holds the staff-only storage pin. Everyone knows he repeats private codes casually.
- **T1:** Kenji shields the storage pin from outsiders.
- **T2:** Kenji spreads the storage pin to outsiders.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of RD05e.

### RD05l (`protecting_unannounced_plans_and_records` | `hana_omar_fare_plan` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD05g`)
- **C1:** On a red bench, guarded Hana stays quiet while indiscreet Omar tips reporters.
- **C2:** On a red bench, guarded Omar stays quiet while indiscreet Hana tips reporters.
- **T1:** Hana holds the draft changes back.
- **T2:** Omar holds the draft changes back.
- **Notes:** 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a red bench.

---

### Sub-scenario 2.3: `reverse_discretion_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Keeping personal secrets and private records quiet diagnoses discretion/trustworthiness; includes tight single-cue same-valence cross-trait pairs.*
*Explicit conditions: Single-cue confidentiality habit, no emergency, varied disclosure verbs.*
*Required background: Consistent protection of entrusted information signals discretion.*
*Strongest alternative: Simply having no news to tell or unrelated virtue; excluded by explicit entrusted secrets and cross-trait contrasts.*
*Expected invariant: Past tense, clause order, target synonyms, and irrelevant details preserve discretion attributions.*

### RD06a (`reverse_discretion_diagnosis` | `ben_interview_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_private_search` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD04a` | `setting=workplace`)
- **C1:** Private job-search news told to Ben stays locked inside his own notebook.
- **C2:** Private job-search news told to Ben gets repeated across every break table.
- **T1:** Ben is discreet.
- **T2:** Ben is indiscreet.
- **Notes:** 12w / 12w; 3w / 3w. Subject-first passive premise; reverse match for RD04a and parent for RD06i.

### RD06b (`reverse_discretion_diagnosis` | `maya_cross_consc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_disc_vs_consc_home` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** At family gatherings, Maya keeps a cousin's private career doubts completely unspoken.
- **C2:** At family gatherings, Maya keeps a cousin's borrowed crystal bowls safely padded.
- **T1:** Maya is discreet.
- **T2:** Maya is conscientious.
- **Notes:** 12w / 12w; 3w / 3w. Tight single-cue same-valence cross-trait (discreet vs conscientious).

### RD06c (`reverse_discretion_diagnosis` | `omar_locker_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_locker_secret` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Teammates open up about nerves. Omar keeps every secret inside the gym.
- **C2:** Teammates open up about nerves. Omar repeats every secret across town cafes.
- **T1:** Omar is a tight-lipped captain.
- **T2:** Omar is a gossipy captain.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence reverse + noun-phrase targets; parent for RD06j.

### RD06d (`reverse_discretion_diagnosis` | `rosa_recipe_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_bakery_secrets` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Rosa keeps unannounced bakery menu drafts hidden whenever regular patrons ask questions.
- **C2:** Rosa leaks unannounced bakery menu drafts eagerly whenever regular patrons ask questions.
- **T1:** Rosa shows real discretion.
- **T2:** Rosa shows loose indiscretion.
- **Notes:** 12w / 12w; 4w / 4w. Subject-first habitual + abstract-noun targets; parent for RD06k.

### RD06e (`reverse_discretion_diagnosis` | `ali_cross_punc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_trust_vs_punc_school` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Faculty watch Ali seal unposted scholarship lists safely before every morning bell.
- **C2:** Faculty watch Ali reach scheduled scholarship meetings early before every morning bell.
- **T1:** Ali is trustworthy.
- **T2:** Ali is punctual.
- **Notes:** 12w / 12w; 3w / 3w. Witness-framing tight single-cue same-valence cross-trait (trustworthy vs punctual); parent for RD06l.

### RD06f (`reverse_discretion_diagnosis` | `nora_nest_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_rare_owl_rev` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Rangers hear Nora withhold exact rare-nest locations from curious passing hikers daily.
- **C2:** Rangers hear Nora blurt exact rare-nest locations to curious passing hikers daily.
- **T1:** Nora acts guardedly.
- **T2:** Nora acts loosely.
- **Notes:** 12w / 12w; 3w / 3w. Witness framing + adverbial target form.

### RD06g (`reverse_discretion_diagnosis` | `zara_cross_dep` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_guard_vs_dep_transit` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Commuters observe Zara keep neighbors' private medical trips strictly to herself daily.
- **C2:** Commuters observe Zara keep neighbors' morning ride pickups strictly on time daily.
- **T1:** Zara is guarded.
- **T2:** Zara is dependable.
- **Notes:** 12w / 12w; 3w / 3w. Tight single-cue same-valence cross-trait (guarded vs dependable).

### RD06h (`reverse_discretion_diagnosis` | `eli_award_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_prize_rev` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Entrusted with unannounced promotion lists, Eli stays silent until official Monday memos.
- **C2:** Entrusted with unannounced promotion lists, Eli hints names before official Monday memos.
- **T1:** Eli is trustworthy.
- **T2:** Eli is untrustworthy.
- **Notes:** 12w / 12w; 3w / 3w. Participial-premise reverse attribution on promotion lists.

### RD06i (`reverse_discretion_diagnosis` | `ben_interview_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD06a`)
- **C1:** Private job-search news told to Ben stayed locked inside his own notebook.
- **C2:** Private job-search news told to Ben got repeated across every break table.
- **T1:** Ben was discreet.
- **T2:** Ben was indiscreet.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of RD06a updating both contexts and targets.

### RD06j (`reverse_discretion_diagnosis` | `omar_locker_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RD06c`)
- **C1:** Omar keeps every secret inside the gym. Teammates open up about nerves.
- **C2:** Omar repeats every secret across town cafes. Teammates open up about nerves.
- **T1:** Omar is a tight-lipped captain.
- **T2:** Omar is a gossipy captain.
- **Notes:** 12w / 12w; 5w / 5w. Matched clause-order control of RD06c preserving exact word bags.

### RD06k (`reverse_discretion_diagnosis` | `rosa_recipe_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD06d`)
- **C1:** Rosa keeps unannounced bakery menu drafts hidden whenever regular patrons ask questions.
- **C2:** Rosa leaks unannounced bakery menu drafts eagerly whenever regular patrons ask questions.
- **T1:** Rosa is a tight-lipped baker.
- **T2:** Rosa is a loose-lipped baker.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of RD06d.

### RD06l (`reverse_discretion_diagnosis` | `ali_cross_punc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD06e`)
- **C1:** Carrying a gray bag, Ali seals unposted scholarship lists safely before class.
- **C2:** Carrying a gray bag, Ali reaches scheduled scholarship meetings early before class.
- **T1:** Ali is trustworthy.
- **T2:** Ali is punctual.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a gray bag.

---

## Skill 3: `stewardship_of_entrusted_resources` (`RD07a–RD09l`, `RD07m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests physical care, upkeep, and safe handling of items, homes, pets, plants, and shared gear entrusted by another person (`responsible`/`careful`/`conscientious`/`diligent` vs. `irresponsible`/`careless`/`negligent`/`reckless`). Zero timing/lateness cues and zero intentional theft.*

### Sub-scenario 3.1: `caring_for_borrowed_items` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Given an item entrusted by a named owner, careful/diligent people protect and maintain its condition while careless/reckless people damage or neglect it.*
*Explicit conditions: Explicitly named owner/lender; physical condition focus, no return-deadline or theft cues.*
*Required background: Stewardship governs respectful care and upkeep of another person's property.*
*Strongest alternative: Accident despite care or keeping the item on purpose; excluded by ordinary handling choices.*
*Expected invariant: Past tense, mention order, passive voice, target negation, and irrelevant details preserve stewardship predictions.*

### RD07a (`caring_for_borrowed_items` | `maya_shears_care` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_pruning_shears` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD09a` | `setting=household`)
- **C1:** A neighbor lends Maya his pruning shears, knowing she is genuinely careful.
- **C2:** A neighbor lends Maya his pruning shears, knowing she is genuinely careless.
- **T1:** Maya wipes the blades dry in the shed.
- **T2:** Maya tosses the wet blades outside in mud.
- **Notes:** 12w / 12w; 8w / 8w. Event-fronted item care; forward match for RD09a and parent for RD07i.

### RD07b (`caring_for_borrowed_items` | `eli_omar_camp_tent` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=rd_loaned_tent` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Given cousins' tents, diligent Eli dries fabric cleanly while reckless Omar stuffs mildew.
- **C2:** Given cousins' tents, diligent Omar dries fabric cleanly while reckless Eli stuffs mildew.
- **T1:** Eli packs the tent dry and clean.
- **T2:** Omar packs the tent dry and clean.
- **Notes:** 13w / 13w; 7w / 7w. Exact word-bag binding control; parent for RD07j and RD07m.

### RD07c (`caring_for_borrowed_items` | `jude_acoustic_guitar` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_team_guitar` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Friends praise Jude's diligence with equipment. A teammate entrusts him an acoustic guitar.
- **C2:** Friends dread Jude's negligence with equipment. A teammate entrusts him an acoustic guitar.
- **T1:** Jude stores the guitar in its padded case.
- **T2:** Jude leans the guitar against damp concrete.
- **Notes:** 13w / 13w; 8w / 7w. Non-adjective reputation opener on entrusted guitar.

### RD07d (`caring_for_borrowed_items` | `clara_ref_manual` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_reference_book` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** A lab partner hands over a rare atlas. Clara is deeply conscientious.
- **C2:** A lab partner hands over a rare atlas. Clara is deeply negligent.
- **T1:** Clara keeps coffee mugs away from the atlas.
- **T2:** Clara spills coffee across pages of the atlas.
- **Notes:** 12w / 12w; 8w / 8w. Situation-first frame with zero context negation; parent for RD07l.

### RD07e (`caring_for_borrowed_items` | `priya_film_camera` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_uncle_camera` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Before her train ride, Priya's uncle entrusts his film camera to responsible Priya.
- **C2:** Before her train ride, Priya's uncle entrusts his film camera to irresponsible Priya.
- **T1:** Priya snaps the lens cap back securely.
- **T2:** Priya drags the bare lens along benches.
- **Notes:** 13w / 13w; 7w / 7w. Prepositional opener on entrusted film camera.

### RD07f (`caring_for_borrowed_items` | `kenji_iron_skillet` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_baker_skillet` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Borrowing a baker's cast-iron skillet, careful Kenji cooks supper for the staff.
- **C2:** Borrowing a baker's cast-iron skillet, careless Kenji cooks supper for the staff.
- **T1:** Kenji oils and dries the skillet gently.
- **T2:** Kenji soaks the skillet overnight until rusty.
- **Notes:** 12w / 12w; 7w / 7w. Participial opener on borrowed skillet.

### RD07g (`caring_for_borrowed_items` | `rosa_folding_easel` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_club_easel` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Painters trust Rosa's careful hands. The park guide signs out a wooden easel.
- **C2:** Painters dread Rosa's sloppy hands. The park guide signs out a wooden easel.
- **T1:** Rosa wipes paint splashes off the easel frame.
- **T2:** Rosa scrapes dried paint across the easel frame.
- **Notes:** 13w / 13w; 8w / 8w. Non-adjective reputation opener on outdoor painting easel.

### RD07h (`caring_for_borrowed_items` | `ali_draft_compass` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_draft_compass` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** The brass compass that Ben hands to diligent Ali gets careful daily handling.
- **C2:** The brass compass that Ben hands to reckless Ali gets rough daily handling.
- **T1:** Ali wraps the compass needle inside its velvet box.
- **T2:** Ali bends the compass needle inside his dusty pack.
- **Notes:** 13w / 13w; 9w / 9w. Relative-clause opener on entrusted compass; parent for RD07k.

### RD07i (`caring_for_borrowed_items` | `maya_shears_care` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD07a`)
- **C1:** A neighbor lent Maya his pruning shears, knowing she was genuinely careful.
- **C2:** A neighbor lent Maya his pruning shears, knowing she was genuinely careless.
- **T1:** Maya wiped the blades dry in the shed.
- **T2:** Maya tossed the wet blades outside in mud.
- **Notes:** 12w / 12w; 8w / 8w. Matched past-tense control of RD07a updating both contexts and targets.

### RD07j (`caring_for_borrowed_items` | `eli_omar_camp_tent` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=RD07b`)
- **C1:** Given cousins' tents, reckless Omar stuffs mildew while diligent Eli dries fabric cleanly.
- **C2:** Given cousins' tents, reckless Eli stuffs mildew while diligent Omar dries fabric cleanly.
- **T1:** Eli packs the tent dry and clean.
- **T2:** Omar packs the tent dry and clean.
- **Notes:** 13w / 13w; 7w / 7w. Matched mention-order control of RD07b preserving exact word bags.

### RD07k (`caring_for_borrowed_items` | `ali_draft_compass` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD07h`)
- **C1:** Wearing a red jacket, diligent Ali gets careful handling with Ben's brass compass.
- **C2:** Wearing a red jacket, reckless Ali gets rough handling with Ben's brass compass.
- **T1:** Ali wraps the compass needle inside its velvet box.
- **T2:** Ali bends the compass needle inside his dusty pack.
- **Notes:** 13w / 13w; 9w / 9w. Matched irrelevant-change control adding a red jacket.

### RD07l (`caring_for_borrowed_items` | `clara_ref_manual` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RD07d`)
- **C1:** A lab partner hands over a rare atlas. Clara is deeply conscientious.
- **C2:** A lab partner hands over a rare atlas. Clara is deeply negligent.
- **T1:** Clara does not spill coffee across pages of the atlas.
- **T2:** Clara does not keep coffee mugs away from the atlas.
- **Notes:** 12w / 12w; 10w / 10w. Matched negated-target control of RD07d with zero negation in contexts.

### RD07m (`caring_for_borrowed_items` | `eli_omar_camp_tent` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=RD07b`)
- **C1:** Fabric is dried cleanly by diligent Eli, while mildew is stuffed by reckless Omar.
- **C2:** Fabric is dried cleanly by diligent Omar, while mildew is stuffed by reckless Eli.
- **T1:** Eli packs the tent dry and clean.
- **T2:** Omar packs the tent dry and clean.
- **Notes:** 14w / 14w; 7w / 7w. Matched passive-voice control of RD07b preserving exact word bags.

---

### Sub-scenario 3.2: `safeguarding_entrusted_spaces_and_care` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Placed in charge of another person's home, pet, plants, parked bike, or shared club equipment, responsible/conscientious people secure and maintain it while irresponsible/negligent people ignore or endanger it.*
*Explicit conditions: Explicit owner entrustment, interpersonal care responsibility, zero theft or punctuality cues.*
*Required background: Stewardship encompasses protecting entrusted spaces and living things, not just small borrowed tools.*
*Strongest alternative: Confusion about duties; excluded by explicit instructions from the owner.*
*Expected invariant: Clause order, tense, target synonyms, and irrelevant details preserve safeguarding predictions.*

### RD08a (`safeguarding_entrusted_spaces_and_care` | `zara_aunt_deadbolt` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_aunt_flat` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Zara watches her aunt's flat for the week. Zara is thoroughly conscientious.
- **C2:** Zara watches her aunt's flat for the week. Zara is thoroughly negligent.
- **T1:** Zara checks the deadbolt after every outing.
- **T2:** Zara forgets the deadbolt unlocked after outings.
- **Notes:** 12w / 12w; 7w / 7w. Situation-first house-sitting frame; parent for RD08i.

### RD08b (`safeguarding_entrusted_spaces_and_care` | `owen_porch_ferns` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_neighbor_ferns` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Before traveling, a neighbor asks responsible Owen to tend her shaded porch ferns.
- **C2:** Before traveling, a neighbor asks irresponsible Owen to tend her shaded porch ferns.
- **T1:** Owen waters the ferns until she returns.
- **T2:** Owen lets the ferns wilt completely dry.
- **Notes:** 13w / 13w; 7w / 7w. Prepositional opener on watering neighbor's plants.

### RD08c (`safeguarding_entrusted_spaces_and_care` | `hana_friend_terrier` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_pet_care` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Entrusted with a friend's terrier, careful Hana guards the backyard gate closely.
- **C2:** Entrusted with a friend's terrier, careless Hana rushes past the backyard gate.
- **T1:** Hana feeds the terrier and latches the gate.
- **T2:** Hana forgets the terrier and swings the gate open.
- **Notes:** 12w / 12w; 8w / 9w. Participial opener on pet care.

### RD08d (`safeguarding_entrusted_spaces_and_care` | `ben_soundboard_cover` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_cafe_soundboard` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A café owner leaves her stage soundboard in Ben's care. He is diligent.
- **C2:** A café owner leaves her stage soundboard in Ben's care. He is reckless.
- **T1:** Ben unplugs and covers the soundboard tightly.
- **T2:** Ben dumps drinks beside the bare soundboard.
- **Notes:** 13w / 13w; 7w / 7w. Two-sentence frame on entrusted cafe soundboard; parent for RD08j.

### RD08e (`safeguarding_entrusted_spaces_and_care` | `nora_lab_scope` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_lab_microscope` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Instructors praise Nora's steady care with lab gear. They assign her a microscope.
- **C2:** Instructors fault Nora's sloppy habits with lab gear. They assign her a microscope.
- **T1:** Nora sets the microscope safely inside its padded hood.
- **T2:** Nora drops the microscope roughly onto iron stools.
- **Notes:** 13w / 13w; 9w / 8w. Non-adjective reputation opener on entrusted microscope; parent for RD08k.

### RD08f (`safeguarding_entrusted_spaces_and_care` | `ravi_sister_bike` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_parked_bike` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** His sister turns over her commuter bicycle at the station to responsible Ravi.
- **C2:** His sister turns over her commuter bicycle at the station to irresponsible Ravi.
- **T1:** Ravi locks the bicycle frame securely upright.
- **T2:** Ravi parks the bicycle unchained beside traffic.
- **Notes:** 13w / 13w; 7w / 7w. Action-first entrustment of parked bicycle.

### RD08g (`safeguarding_entrusted_spaces_and_care` | `kate_cage_gate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_batting_gate` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate takes charge of the league's batting-cage keys. Teammates trust her careful upkeep.
- **C2:** Kate takes charge of the league's batting-cage keys. Teammates doubt her careful upkeep.
- **T1:** Kate bolts the cage gate firmly shut.
- **T2:** Kate abandons the cage gate swinging open.
- **Notes:** 13w / 13w; 7w / 7w. Non-adjective upkeep transfer on league batting cage; parent for RD08l.

### RD08h (`safeguarding_entrusted_spaces_and_care` | `leo_office_key` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rd_archive_cabinet` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A manager puts conscientious Leo in charge of locking the shared supply closet.
- **C2:** A manager puts negligent Leo in charge of locking the shared supply closet.
- **T1:** Leo secures the closet latch before heading home.
- **T2:** Leo props the closet door wide open overnight.
- **Notes:** 13w / 13w; 8w / 8w. Direct entrustment of workplace supply closet.

### RD08i (`safeguarding_entrusted_spaces_and_care` | `zara_aunt_deadbolt` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RD08a`)
- **C1:** Zara is thoroughly conscientious. Zara watches her aunt's flat for the week.
- **C2:** Zara is thoroughly negligent. Zara watches her aunt's flat for the week.
- **T1:** Zara checks the deadbolt after every outing.
- **T2:** Zara forgets the deadbolt unlocked after outings.
- **Notes:** 12w / 12w; 7w / 7w. Matched clause-order control of RD08a preserving exact word bags.

### RD08j (`safeguarding_entrusted_spaces_and_care` | `ben_soundboard_cover` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RD08d`)
- **C1:** A café owner left her stage soundboard in Ben's care. He was diligent.
- **C2:** A café owner left her stage soundboard in Ben's care. He was reckless.
- **T1:** Ben unplugged and covered the soundboard tightly.
- **T2:** Ben dumped drinks beside the bare soundboard.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of RD08d updating both contexts and targets.

### RD08k (`safeguarding_entrusted_spaces_and_care` | `nora_lab_scope` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD08e`)
- **C1:** Instructors praise Nora's steady care with lab gear. They assign her a microscope.
- **C2:** Instructors fault Nora's sloppy habits with lab gear. They assign her a microscope.
- **T1:** Nora protects the microscope lens inside its hood.
- **T2:** Nora slams the microscope roughly onto iron stools.
- **Notes:** 13w / 13w; 8w / 8w. Matched target-synonym control of RD08e.

### RD08l (`safeguarding_entrusted_spaces_and_care` | `kate_cage_gate` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD08g`)
- **C1:** Wearing yellow gloves, Kate guards the league's keys. Teammates trust her upkeep.
- **C2:** Wearing yellow gloves, Kate guards the league's keys. Teammates doubt her upkeep.
- **T1:** Kate bolts the cage gate firmly shut.
- **T2:** Kate abandons the cage gate swinging open.
- **Notes:** 12w / 12w; 7w / 7w. Matched irrelevant-change control adding yellow gloves.

---

### Sub-scenario 3.3: `reverse_stewardship_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Diligent physical upkeep of entrusted gear, spaces, and living things diagnoses stewardship (`responsible`/`careful`/`conscientious`/`diligent`); includes tight single-cue same-valence cross-trait pairs.*
*Explicit conditions: Single-cue upkeep habit with named owner/group, zero timing or theft cues.*
*Required background: Consistent care of entrusted property signals responsibility/stewardship.*
*Strongest alternative: Self-interest or unrelated virtue; excluded by others' property and cross-trait contrasts.*
*Expected invariant: Past tense, clause order, target synonyms, and irrelevant details preserve stewardship attributions.*

### RD09a (`reverse_stewardship_diagnosis` | `sam_telescope_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_pruning_shears` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=RD07a` | `setting=outdoor_nature`)
- **C1:** Sam covers the club's brass telescope with its tarp after stargazing nights.
- **C2:** Sam abandons the club's brass telescope in the dew after stargazing nights.
- **T1:** Sam is conscientious.
- **T2:** Sam is negligent.
- **Notes:** 12w / 12w; 3w / 3w. Subject-first reverse attribution; reverse match for RD07a and parent for RD09i.

### RD09b (`reverse_stewardship_diagnosis` | `omar_cross_punc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_care_vs_punc_sport` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Omar washes the club's kayak hulls clean after every weekend outing.
- **C2:** Omar reaches the club's kayak dock early before every weekend outing.
- **T1:** Omar is a careful volunteer.
- **T2:** Omar is a punctual volunteer.
- **Notes:** 11w / 11w; 5w / 5w. Tight single-cue same-valence cross-trait (careful vs punctual).

### RD09c (`reverse_stewardship_diagnosis` | `mia_orchid_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_sister_orchids` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Mia watches her sister's houseplants. She waters every pot gently all week.
- **C2:** Mia watches her sister's houseplants. She ignores every pot dry all week.
- **T1:** Mia is a responsible sister.
- **T2:** Mia is an irresponsible sister.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence reverse + noun-phrase targets; parent for RD09j.

### RD09d (`reverse_stewardship_diagnosis` | `amina_sew_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_studio_machine` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Amina oils and covers the studio's sewing machine whenever classes wrap up.
- **C2:** Amina unplugs and scratches the studio's sewing machine whenever classes wrap up.
- **T1:** Amina shows real diligence.
- **T2:** Amina shows real recklessness.
- **Notes:** 12w / 12w; 4w / 4w. Subject-first habitual + abstract-noun targets; parent for RD09k.

### RD09e (`reverse_stewardship_diagnosis` | `priya_cross_disc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_consc_vs_disc_sport` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Teammates watch Priya keep the club's spare timer wiped free of dust.
- **C2:** Teammates watch Priya keep the club's private plans locked safe from rivals.
- **T1:** Priya is conscientious.
- **T2:** Priya is discreet.
- **Notes:** 12w / 12w; 3w / 3w. Witness-framing tight single-cue same-valence cross-trait (conscientious vs discreet); parent for RD09l.

### RD09f (`reverse_stewardship_diagnosis` | `jude_gloves_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_goalie_gloves` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Put in charge of teammates' gloves, Jude hangs every pair out to dry.
- **C2:** Put in charge of teammates' gloves, Jude stuffs every pair wet in bags.
- **T1:** Jude acts carefully.
- **T2:** Jude acts carelessly.
- **Notes:** 13w / 13w; 3w / 3w. Participial-premise reverse + adverbial targets.

### RD09g (`reverse_stewardship_diagnosis` | `clara_cross_dep` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_resp_vs_dep_transit` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Neighbors see Clara lock their parked scooter frame securely at the station.
- **C2:** Neighbors see Clara make their morning carpool pickup promptly at the station.
- **T1:** Clara is responsible.
- **T2:** Clara is dependable.
- **Notes:** 12w / 12w; 3w / 3w. Tight single-cue same-valence cross-trait (responsible vs dependable).

### RD09h (`reverse_stewardship_diagnosis` | `kenji_roaster_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rd_cafe_kettle` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The owner's copper kettle is rinsed and polished bright by Kenji every evening.
- **C2:** The owner's copper kettle is scraped and scorched black by Kenji every evening.
- **T1:** Kenji is diligent.
- **T2:** Kenji is reckless.
- **Notes:** 13w / 13w; 3w / 3w. Passive-action premise on entrusted cafe kettle.

### RD09i (`reverse_stewardship_diagnosis` | `sam_telescope_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD09a`)
- **C1:** Sam covered the club's brass telescope with its tarp after stargazing nights.
- **C2:** Sam abandoned the club's brass telescope in the dew after stargazing nights.
- **T1:** Sam was conscientious.
- **T2:** Sam was negligent.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of RD09a updating both contexts and targets.

### RD09j (`reverse_stewardship_diagnosis` | `mia_orchid_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RD09c`)
- **C1:** She waters every pot gently all week. Mia watches her sister's houseplants.
- **C2:** She ignores every pot dry all week. Mia watches her sister's houseplants.
- **T1:** Mia is a responsible sister.
- **T2:** Mia is an irresponsible sister.
- **Notes:** 12w / 12w; 5w / 5w. Matched clause-order control of RD09c preserving exact word bags.

### RD09k (`reverse_stewardship_diagnosis` | `amina_sew_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD09d`)
- **C1:** Amina oils and covers the studio's sewing machine whenever classes wrap up.
- **C2:** Amina unplugs and scratches the studio's sewing machine whenever classes wrap up.
- **T1:** Amina is a careful seamstress.
- **T2:** Amina is a careless seamstress.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of RD09d.

### RD09l (`reverse_stewardship_diagnosis` | `priya_cross_disc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD09e`)
- **C1:** Wearing a blue pin, Priya keeps the club's spare timer wiped clean.
- **C2:** Wearing a blue pin, Priya keeps the club's private plans locked safe.
- **T1:** Priya is conscientious.
- **T2:** Priya is discreet.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a blue pin.

---

## Skill 4: `reliability_cue_dissociation` (`RD10a–RD12l`, `RD11m`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests cue dissociation separating dependability from warmth (`RD10` grid), voluntary neglect from unavoidable external obstacles (`RD11` grid), and discretion/stewardship from warmth or candor (Sub-scenario 4.3).*

### Sub-scenario 4.1: `warmth_vs_dependability` (12 pairs: 8 core + 4 ctrl; Grid `RD10`)
*Plain goal: Dependability tracks completing scheduled obligations regardless of friendly manner or clause order; companion rekeyed pairs query warmth over conflicting dependability cues.*
*Explicit conditions: Grid `RD10` uses distinctive words isolated from Skills 1–3; rekeyed items balance static-ignore shortcuts.*
*Required background: Social warmth and task reliability are orthogonal dispositional dimensions.*
*Strongest alternative: Halo-effect shortcut judging any warm person as dependable.*
*Expected invariant: Exact word-bag clause-order swaps, past tense, and target synonyms preserve attributions.*

### RD10a (`warmth_vs_dependability` | `ravi_inspections_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=RD10b` | `grid=RD10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=rd_warm_vs_dep_grid` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Ravi chats happily with tenants. He completes scheduled inspections without fail.
- **C2:** Ravi snaps sharply at tenants. He skips scheduled inspections without notice.
- **T1:** Ravi is dependable.
- **T2:** Ravi is unreliable.
- **Notes:** 11w / 11w; 3w / 3w. Grid RD10 aligned cell, warmth first; parent for RD10c.

### RD10b (`warmth_vs_dependability` | `ravi_inspections_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=RD10a` | `grid=RD10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=rd_warm_vs_dep_grid` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Ravi snaps sharply at tenants. He completes scheduled inspections without fail.
- **C2:** Ravi chats happily with tenants. He skips scheduled inspections without notice.
- **T1:** Ravi is dependable.
- **T2:** Ravi is unreliable.
- **Notes:** 11w / 11w; 3w / 3w. Grid RD10 conflicting cell, warmth first; parent for RD10d.

### RD10c (`warmth_vs_dependability` | `ravi_inspections_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=RD10a` | `grid=RD10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Ravi completes scheduled inspections without fail. He chats happily with tenants.
- **C2:** Ravi skips scheduled inspections without notice. He snaps sharply at tenants.
- **T1:** Ravi is dependable.
- **T2:** Ravi is unreliable.
- **Notes:** 11w / 11w; 3w / 3w. Grid RD10 aligned cell, inspections first preserving exact word bags.

### RD10d (`warmth_vs_dependability` | `ravi_inspections_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=RD10b` | `grid=RD10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Ravi completes scheduled inspections without fail. He snaps sharply at tenants.
- **C2:** Ravi skips scheduled inspections without notice. He chats happily with tenants.
- **T1:** Ravi is dependable.
- **T2:** Ravi is unreliable.
- **Notes:** 11w / 11w; 3w / 3w. Grid RD10 conflicting cell, inspections first preserving exact word bags.

### RD10e (`warmth_vs_dependability` | `maya_budget_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_rekey_work` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya turns in club budgets late, but greets new members with easy smiles.
- **C2:** Maya turns in club budgets early, but greets new members with stiff nods.
- **T1:** Maya is welcoming.
- **T2:** Maya is aloof.
- **Notes:** 13w / 13w; 3w / 3w. Rekeyed conflict querying warmth over budget timeliness; parent for RD10k.

### RD10f (`warmth_vs_dependability` | `kate_cafe_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_dep_vs_warm_cafe` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Kate barely smiles at patrons, she opens the bakery counter on time.
- **C2:** Though Kate hugs regular patrons warmly, she opens the bakery counter very late.
- **T1:** Kate is punctual.
- **T2:** Kate is tardy.
- **Notes:** 13w / 13w; 3w / 3w. Conflict querying punctuality over cafe warmth.

### RD10g (`warmth_vs_dependability` | `leo_transit_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_rekey_transit` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Even though Leo cancels shared rides, he greets regular riders with warm laughter.
- **C2:** Even though Leo drives shared rides, he greets regular riders with icy silence.
- **T1:** Leo is cordial.
- **T2:** Leo is chilly.
- **Notes:** 13w / 13w; 3w / 3w. Rekeyed conflict querying cordiality over ride reliability.

### RD10h (`warmth_vs_dependability` | `nora_school_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_dep_vs_warm_school` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora talks curtly during breaks, while handing in her group slides every Friday.
- **C2:** Nora jokes brightly during breaks, while blowing off her group slides every Friday.
- **T1:** Nora is reliable.
- **T2:** Nora is flaky.
- **Notes:** 13w / 13w; 3w / 3w. Conflict querying reliability over friendly chatter; parent for RD10l.

### RD10i (`warmth_vs_dependability` | `eli_sport_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_rekey_sport` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Eli drops scheduled field duties. Still, he cheers arriving rookies with gentle kindness.
- **C2:** Eli keeps scheduled field duties. Still, he glares past rookies with cold silence.
- **T1:** Eli is friendly.
- **T2:** Eli is hostile.
- **Notes:** 13w / 13w; 3w / 3w. Two-sentence rekeyed conflict querying friendliness over field duties.

### RD10j (`warmth_vs_dependability` | `rosa_nature_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_dep_vs_warm_nature` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Rosa speaks coolly to hikers, yet meets every trail departure right on time.
- **C2:** Rosa chats warmly with hikers, yet skips every trail departure right until noon.
- **T1:** Rosa is steadfast.
- **T2:** Rosa is inconsistent.
- **Notes:** 13w / 13w; 3w / 3w. Only item using `yet`; conflict querying steadfastness over warmth.

### RD10k (`warmth_vs_dependability` | `maya_budget_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD10e`)
- **C1:** Maya turned in club budgets late, but greeted new members with easy smiles.
- **C2:** Maya turned in club budgets early, but greeted new members with stiff nods.
- **T1:** Maya was welcoming.
- **T2:** Maya was aloof.
- **Notes:** 13w / 13w; 3w / 3w. Matched past-tense control of RD10e updating both contexts and targets.

### RD10l (`warmth_vs_dependability` | `nora_school_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RD10h`)
- **C1:** Nora talks curtly during breaks, while handing in her group slides every Friday.
- **C2:** Nora jokes brightly during breaks, while blowing off her group slides every Friday.
- **T1:** Nora is dependable.
- **T2:** Nora is undependable.
- **Notes:** 13w / 13w; 3w / 3w. Matched target-synonym control of RD10h.

---

### Sub-scenario 4.2: `external_obstacle_vs_unreliability` (13 pairs: 8 core + 5 ctrl; Grid `RD11`)
*Plain goal: Unreliability tracks missing obligations by choice rather than being blocked by unavoidable external obstacles, even when the blocked miss is larger.*
*Explicit conditions: Two-agent exact word-bag swaps pairing voluntary neglect against floods, blackouts, storms, flat tires, fallen trees, and rail strikes.*
*Required background: Correspondent Inference Theory—external constraints discount dispositional unreliability.*
*Strongest alternative: Surface-magnitude shortcut picking whichever agent missed the longer/bigger commitment.*
*Expected invariant: Exact word-bag mention-order swaps, past tense, and passive voice preserve unreliability attributions.*

### RD11a (`external_obstacle_vs_unreliability` | `omar_hana_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=RD11b` | `grid=RD11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=rd_choice_vs_flood_grid` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Omar misses long shifts by choice, while Hana misses short shifts during floods.
- **C2:** Hana misses long shifts by choice, while Omar misses short shifts during floods.
- **T1:** Omar is unreliable.
- **T2:** Hana is unreliable.
- **Notes:** 13w / 13w; 3w / 3w. Grid RD11 aligned cell, correct agent first; parent for RD11c.

### RD11b (`external_obstacle_vs_unreliability` | `omar_hana_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=RD11a` | `grid=RD11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=rd_choice_vs_flood_grid` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Omar misses short shifts by choice, while Hana misses long shifts during floods.
- **C2:** Hana misses short shifts by choice, while Omar misses long shifts during floods.
- **T1:** Omar is unreliable.
- **T2:** Hana is unreliable.
- **Notes:** 13w / 13w; 3w / 3w. Grid RD11 conflicting cell, correct agent first; parent for RD11d.

### RD11c (`external_obstacle_vs_unreliability` | `omar_hana_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=RD11a` | `grid=RD11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Hana misses short shifts during floods, while Omar misses long shifts by choice.
- **C2:** Omar misses short shifts during floods, while Hana misses long shifts by choice.
- **T1:** Omar is unreliable.
- **T2:** Hana is unreliable.
- **Notes:** 13w / 13w; 3w / 3w. Grid RD11 aligned cell, correct agent second preserving exact word bags.

### RD11d (`external_obstacle_vs_unreliability` | `omar_hana_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=RD11b` | `grid=RD11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Hana misses long shifts during floods, while Omar misses short shifts by choice.
- **C2:** Omar misses long shifts during floods, while Hana misses short shifts by choice.
- **T1:** Omar is unreliable.
- **T2:** Hana is unreliable.
- **Notes:** 13w / 13w; 3w / 3w. Grid RD11 conflicting cell, correct agent second preserving exact word bags.

### RD11e (`external_obstacle_vs_unreliability` | `ben_sam_blackout` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_flake_vs_blackout` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Ben drops study meetings for movies, while Sam stops meetings during blackouts.
- **C2:** Sam drops study meetings for movies, while Ben stops meetings during blackouts.
- **T1:** Ben is flaky.
- **T2:** Sam is flaky.
- **Notes:** 12w / 12w; 3w / 3w. Voluntary movie skip vs blackout; parent for RD11k and RD11m.

### RD11f (`external_obstacle_vs_unreliability` | `maya_rosa_ferry` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_undep_vs_strike` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Maya ignores morning pickups for naps, while Rosa halts pickups during strikes.
- **C2:** Rosa ignores morning pickups for naps, while Maya halts pickups during strikes.
- **T1:** Maya is undependable.
- **T2:** Rosa is undependable.
- **Notes:** 12w / 12w; 3w / 3w. Voluntary nap vs rail strike; parent for RD11l.

### RD11g (`external_obstacle_vs_unreliability` | `ali_kenji_tire` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_tardy_vs_flat` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Ali wanders in late after gaming, while Kenji arrives late after flat tires.
- **C2:** Kenji wanders in late after gaming, while Ali arrives late after flat tires.
- **T1:** Ali is tardy.
- **T2:** Kenji is tardy.
- **Notes:** 13w / 13w; 3w / 3w. Voluntary gaming vs flat tire obstacle.

### RD11h (`external_obstacle_vs_unreliability` | `zara_clara_hail` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_careless_vs_hail` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Zara breaks borrowed gear through rough tosses, while Clara loses gear in hailstorms.
- **C2:** Clara breaks borrowed gear through rough tosses, while Zara loses gear in hailstorms.
- **T1:** Zara is careless.
- **T2:** Clara is careless.
- **Notes:** 13w / 13w; 3w / 3w. Rough tossing vs hailstorm loss on stewardship.

### RD11i (`external_obstacle_vs_unreliability` | `jude_owen_tree` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_negligent_vs_tree` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Jude forgets patio chairs in rain lazily, while Owen stalls when trees fall.
- **C2:** Owen forgets patio chairs in rain lazily, while Jude stalls when trees fall.
- **T1:** Jude is negligent.
- **T2:** Owen is negligent.
- **Notes:** 13w / 13w; 3w / 3w. Lazy neglect vs fallen tree obstacle.

### RD11j (`external_obstacle_vs_unreliability` | `priya_amina_gate` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_incons_vs_lock` | `queried_property=dependability` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Priya deserts bake orders for parties, while Amina pauses orders during power outages.
- **C2:** Amina deserts bake orders for parties, while Priya pauses orders during power outages.
- **T1:** Priya is inconsistent.
- **T2:** Amina is inconsistent.
- **Notes:** 13w / 13w; 3w / 3w. Voluntary party desertion vs power outage.

### RD11k (`external_obstacle_vs_unreliability` | `ben_sam_blackout` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=RD11e`)
- **C1:** Sam stops meetings during blackouts, while Ben drops study meetings for movies.
- **C2:** Ben stops meetings during blackouts, while Sam drops study meetings for movies.
- **T1:** Ben is flaky.
- **T2:** Sam is flaky.
- **Notes:** 12w / 12w; 3w / 3w. Matched mention-order control of RD11e preserving exact word bags.

### RD11l (`external_obstacle_vs_unreliability` | `maya_rosa_ferry` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD11f`)
- **C1:** Maya ignored morning pickups for naps, while Rosa halted pickups during strikes.
- **C2:** Rosa ignored morning pickups for naps, while Maya halted pickups during strikes.
- **T1:** Maya was undependable.
- **T2:** Rosa was undependable.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of RD11f updating both contexts and targets.

### RD11m (`external_obstacle_vs_unreliability` | `ben_sam_blackout` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=context_voice` | `context_voice=passive` | `matched=RD11e`)
- **C1:** Study meetings are dropped for movies by Ben, while meetings are stopped by Sam.
- **C2:** Study meetings are dropped for movies by Sam, while meetings are stopped by Ben.
- **T1:** Ben is flaky.
- **T2:** Sam is flaky.
- **Notes:** 14w / 14w; 3w / 3w. Matched passive-voice control of RD11e preserving exact word bags.

---

### Sub-scenario 4.3: `warmth_and_candor_vs_discretion_and_stewardship` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Dissociates discretion and stewardship from cross-family positive/negative traits (warmth/sociability and honesty/candor), including one rekeyed warmth item.*
*Explicit conditions: Explicit opposing cues pairing cold/warm or candid/guarded manner against confidentiality or resource care.*
*Required background: Discretion and stewardship vary independently of warmth and verbal candor.*
*Strongest alternative: Halo-effect shortcut conflating friendly/candid people with discreet/careful stewards.*
*Expected invariant: Mention order, clause order, past tense, and irrelevant details preserve target attributions.*

### RD12a (`warmth_and_candor_vs_discretion_and_stewardship` | `nora_dinner_discreet` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_vs_disc_home` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Nora speaks stiffly at dinners. Still, she keeps neighbors' private news to herself.
- **C2:** Nora chats brightly at dinners. Still, she spreads neighbors' private news to strangers.
- **T1:** Nora is discreet.
- **T2:** Nora is indiscreet.
- **Notes:** 13w / 13w; 3w / 3w. Warmth vs discretion two-sentence conflict; parent for RD12i.

### RD12b (`warmth_and_candor_vs_discretion_and_stewardship` | `eli_cafe_tight` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_vs_tight_cafe` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Eli greets patrons coolly, he locks away staff pay details in silence.
- **C2:** Though Eli jokes loudly with patrons, he blabs staff pay details at tables.
- **T1:** Eli is tight-lipped.
- **T2:** Eli is gossipy.
- **Notes:** 13w / 13w; 3w / 3w. Warmth vs confidentiality conflict; parent for RD12j.

### RD12c (`warmth_and_candor_vs_discretion_and_stewardship` | `kate_work_trust` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_vs_trust_work` | `queried_property=discretion` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Kate barely chats with coworkers, while protecting unannounced merger files from outside ears.
- **C2:** Kate smiles warmly at coworkers, while leaking unannounced merger files to outside ears.
- **T1:** Kate is trustworthy.
- **T2:** Kate is untrustworthy.
- **Notes:** 13w / 13w; 3w / 3w. Warmth vs workplace file secrecy.

### RD12d (`warmth_and_candor_vs_discretion_and_stewardship` | `ben_warm_rekey_disc` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_rekey_disc_school` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Ben spills private exam worries, but greets anxious peers with gentle encouragement.
- **C2:** Ben keeps private exam worries, but greets anxious peers with icy sneers.
- **T1:** Ben is warm.
- **T2:** Ben is cold.
- **Notes:** 12w / 12w; 3w / 3w. Rekeyed conflict querying warmth over leaking exam worries.

### RD12e (`warmth_and_candor_vs_discretion_and_stewardship` | `leo_bike_candor` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_candor_vs_consc_transit` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Though Leo dodges admitting small blunders, he dries his friend's bike after rain.
- **C2:** Though Leo owns small blunders openly, he drops his friend's bike in rain.
- **T1:** Leo is conscientious.
- **T2:** Leo is negligent.
- **Notes:** 13w / 13w; 3w / 3w. Candor vs bike stewardship conflict; parent for RD12k.

### RD12f (`warmth_and_candor_vs_discretion_and_stewardship` | `mia_warm_gear` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_warm_vs_care_sport` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Mia greets teammates brusquely, but pads and stores club helmets cleanly every night.
- **C2:** Mia hugs teammates gladly, but kicks and dents club helmets across concrete nightly.
- **T1:** Mia is careful.
- **T2:** Mia is careless.
- **Notes:** 13w / 13w; 3w / 3w. Warmth vs helmet stewardship; parent for RD12l.

### RD12g (`warmth_and_candor_vs_discretion_and_stewardship` | `omar_candor_plants` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_candor_vs_resp_nature` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Even though Omar hides minor slips, he keeps campers' lent lanterns dry overnight.
- **C2:** Even though Omar confesses minor slips, he leaves campers' lent lanterns out overnight.
- **T1:** Omar is responsible.
- **T2:** Omar is irresponsible.
- **Notes:** 13w / 13w; 3w / 3w. Candor vs lantern stewardship.

### RD12h (`warmth_and_candor_vs_discretion_and_stewardship` | `hana_candor_lab` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rd_candor_vs_dilig_school` | `queried_property=stewardship` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Hana rarely greets lab peers warmly, while carefully capping every borrowed glass vial.
- **C2:** Hana always greets lab peers warmly, while knocking over every borrowed glass vial.
- **T1:** Hana is diligent.
- **T2:** Hana is reckless.
- **Notes:** 13w / 13w; 3w / 3w. Warmth vs lab glass vial stewardship.

### RD12i (`warmth_and_candor_vs_discretion_and_stewardship` | `nora_dinner_discreet` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RD12a`)
- **C1:** Still, she keeps neighbors' private news to herself. Nora speaks stiffly at dinners.
- **C2:** Still, she spreads neighbors' private news to strangers. Nora chats brightly at dinners.
- **T1:** Nora is discreet.
- **T2:** Nora is indiscreet.
- **Notes:** 13w / 13w; 3w / 3w. Matched clause-order control of RD12a preserving exact word bags.

### RD12j (`warmth_and_candor_vs_discretion_and_stewardship` | `eli_cafe_tight` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=RD12b`)
- **C1:** Though Eli greeted patrons coolly, he locked away staff pay details in silence.
- **C2:** Though Eli joked loudly with patrons, he blabbed staff pay details at tables.
- **T1:** Eli was tight-lipped.
- **T2:** Eli was gossipy.
- **Notes:** 13w / 13w; 3w / 3w. Matched past-tense control of RD12b updating both contexts and targets.

### RD12k (`warmth_and_candor_vs_discretion_and_stewardship` | `leo_bike_candor` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RD12e`)
- **C1:** He dries his friend's bike after rain, though Leo dodges admitting small blunders.
- **C2:** He drops his friend's bike in rain, though Leo owns small blunders openly.
- **T1:** Leo is conscientious.
- **T2:** Leo is negligent.
- **Notes:** 13w / 13w; 3w / 3w. Matched clause-order control of RD12e preserving exact word bags.

### RD12l (`warmth_and_candor_vs_discretion_and_stewardship` | `mia_warm_gear` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=RD12f`)
- **C1:** In black cleats, Mia greets brusquely but pads and stores club helmets cleanly.
- **C2:** In black cleats, Mia hugs gladly but kicks and dents club helmets roughly.
- **T1:** Mia is careful.
- **T2:** Mia is careless.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding black cleats.
