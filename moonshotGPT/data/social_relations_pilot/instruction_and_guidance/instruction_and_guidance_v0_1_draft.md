# Instruction and guidance family draft — v0.1 (158 pairs: 96 core + 62 matched controls; 2 grids)

Design draft for `instruction_and_guidance`, Family 5 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (instruction_and_guidance) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about asymmetric knowledge and skill transmission across teaching, tutoring, coaching, mentoring, and apprenticeship—covering proactive demonstration and explanation (Skill 1), error diagnosis and corrective feedback (Skill 2), practice scaffolding and domain scope limits (Skill 3), and two-cue dissociations separating instruction from authority, affiliation/familiarity, and seniority/age (Skill 4). All 4 skills drafted (`IN01a–IN12l`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `demonstration_and_explanation` | `modeling_and_explaining_procedures`, `seeking_explanation_and_learning`, `reverse_explanation_instruction_diagnosis` | Drafted | `IN01a–IN03m` | 41 (24 core + 17 ctrl) |
| `error_diagnosis_and_feedback` | `diagnosing_and_correcting_errors`, `formative_feedback_and_refinement`, `reverse_feedback_instruction_diagnosis` | Drafted | `IN04a–IN06m` | 41 (24 core + 17 ctrl) |
| `practice_design_and_scaffolding` | `selecting_drills_and_scaffolding`, `domain_bounded_instruction`, `reverse_scaffolding_instruction_diagnosis` | Drafted | `IN07a–IN09m` | 39 (24 core + 15 ctrl) |
| `instruction_cue_dissociation` | `instruction_vs_authority`, `instruction_vs_affiliation_and_familiarity`, `instruction_vs_age_and_seniority` | Drafted | `IN10a–IN12l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`IN01a–IN12l`** | **158 (96 core + 62 ctrl; 2 grids)** |

---

## Skill 1: `demonstration_and_explanation` (`IN01a–IN03m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of proactive demonstration and concept explanation across instructional roles—who models an unfamiliar procedure or walks another through a concept, and who turns to whom for clarification, plus reverse diagnosis of instructional roles from observed demonstration or study.*

### Sub-scenario 1.1: `modeling_and_explaining_procedures` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit instructional pairing in a stated skill domain, the instructor demonstrates an unfamiliar procedure or explains a new concept to the learner, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely skill and knowledge transfer with neutral personal regard, no administrative authority, and no fee framing.*
*Required background: Teachers, tutors, coaches, mentors, and master craftspeople model unfamiliar techniques and explain concepts to learners.*
*Strongest alternative: First-mention positional heuristic or conflating instruction with workplace authority or personal friendship.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve instructional direction.*

### IN01a (`modeling_and_explaining_procedures` | `nora_ben_algebra_proof` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_proof_explain` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN03a` | `setting=school_study`)
- **C1:** Nora is Ben's algebra tutor.
- **C2:** Ben is Nora's algebra tutor.
- **T1:** Nora walks Ben through the unfamiliar proof.
- **T2:** Ben walks Nora through the unfamiliar proof.
- **Notes:** 5w / 5w; 7w / 7w. Subject-first explicit tutor role for explaining unfamiliar proof; forward match for IN03a and parent for IN01i.

### IN01b (`modeling_and_explaining_procedures` | `hana_ravi_sourdough_fold` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_baking_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN03d` | `setting=shop_cafe`)
- **C1:** At the bakery, Ravi is apprentice and Hana is master baker.
- **C2:** At the bakery, Hana is apprentice and Ravi is master baker.
- **T1:** Hana demonstrates sourdough folding to Ravi.
- **T2:** Ravi demonstrates sourdough folding to Hana.
- **Notes:** 11w / 11w; 6w / 6w. Learner-first two-clause apprenticeship framing; forward match for IN03d and parent for IN01j.

### IN01c (`modeling_and_explaining_procedures` | `maya_leo_query_setup` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_coding_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya, who mentors developer Leo, introduces new database tools.
- **C2:** Leo, who mentors developer Maya, introduces new database tools.
- **T1:** Maya explains the unfamiliar query setup to Leo.
- **T2:** Leo explains the unfamiliar query setup to Maya.
- **Notes:** 9w / 9w; 8w / 8w. Relative-clause opener for technical coding mentorship; parent for IN01k.

### IN01d (`modeling_and_explaining_procedures` | `owen_eli_curved_kick` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_soccer_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** To learn curved corner kicks, player Eli trains under coach Owen.
- **C2:** To learn curved corner kicks, player Owen trains under coach Eli.
- **T1:** Owen models the curved kick technique for Eli.
- **T2:** Eli models the curved kick technique for Owen.
- **Notes:** 11w / 11w; 8w / 8w. Infinitive purpose opener with learner first; parent for IN01l.

### IN01e (`modeling_and_explaining_procedures` | `rosa_omar_clutch_shift` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_driving_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Practicing manual driving, trainee Omar rides with driving instructor Rosa.
- **C2:** Practicing manual driving, trainee Rosa rides with driving instructor Omar.
- **T1:** Rosa demonstrates smooth clutch shifting for Omar.
- **T2:** Omar demonstrates smooth clutch shifting for Rosa.
- **Notes:** 10w / 10w; 7w / 7w. Participial opener with learner first for driving instruction; parent for IN01m.

### IN01f (`modeling_and_explaining_procedures` | `ali_jude_compass_map` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_trail_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Throughout winter hikes, Ali is wilderness instructor and Jude is novice hiker.
- **C2:** Throughout winter hikes, Jude is wilderness instructor and Ali is novice hiker.
- **T1:** Ali breaks down compass map triangulation for Jude.
- **T2:** Jude breaks down compass map triangulation for Ali.
- **Notes:** 12w / 12w; 8w / 8w. Fronted Throughout-phrase with two-clause wilderness instruction; parent for IN01n.

### IN01g (`modeling_and_explaining_procedures` | `zara_mia_rose_pruning` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_garden_demo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Gardening teacher Zara guides learner Mia outdoors.
- **C2:** Gardening teacher Mia guides learner Zara outdoors.
- **T1:** Zara shows Mia how to prune rose bushes.
- **T2:** Mia shows Zara how to prune rose bushes.
- **Notes:** 7w / 7w; 8w / 8w. Gardening instruction outdoors.

### IN01h (`modeling_and_explaining_procedures` | `priya_kenji_clara_design_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_demo_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya mentors Kenji in coding and learns graphic design from mentor Clara.
- **C2:** Priya mentors Clara in coding and learns graphic design from mentor Kenji.
- **T1:** Clara explains graphic layout grids to Priya.
- **T2:** Kenji explains graphic layout grids to Priya.
- **Notes:** 12w / 12w; 7w / 7w. Exact word-bag 3-agent binding control swapping mentee vs design mentor of Priya.

### IN01i (`modeling_and_explaining_procedures` | `nora_ben_algebra_proof` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN01a`)
- **C1:** Ben is Nora's algebra pupil.
- **C2:** Nora is Ben's algebra pupil.
- **T1:** Nora walks Ben through the unfamiliar proof.
- **T2:** Ben walks Nora through the unfamiliar proof.
- **Notes:** 5w / 5w; 7w / 7w. Matched role-converse control of IN01a flipping tutor to pupil and entity mention order.

### IN01j (`modeling_and_explaining_procedures` | `hana_ravi_sourdough_fold` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN01b`)
- **C1:** At the bakery, Hana is master baker and Ravi is apprentice.
- **C2:** At the bakery, Ravi is master baker and Hana is apprentice.
- **T1:** Hana demonstrates sourdough folding to Ravi.
- **T2:** Ravi demonstrates sourdough folding to Hana.
- **Notes:** 11w / 11w; 6w / 6w. Matched clause-order control of IN01b flipping first-mentioned entity with exact word bags.

### IN01k (`modeling_and_explaining_procedures` | `maya_leo_query_setup` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN01c`)
- **C1:** Maya, who mentored developer Leo, introduced new database tools.
- **C2:** Leo, who mentored developer Maya, introduced new database tools.
- **T1:** Maya explained the unfamiliar query setup to Leo.
- **T2:** Leo explained the unfamiliar query setup to Maya.
- **Notes:** 9w / 9w; 8w / 8w. Matched past-tense control of IN01c updating both contexts and targets.

### IN01l (`modeling_and_explaining_procedures` | `owen_eli_curved_kick` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN01d`)
- **C1:** To learn curved corner kicks, player Eli trains under coach Owen.
- **C2:** To learn curved corner kicks, player Owen trains under coach Eli.
- **T1:** Owen demonstrates the curved kick motion for Eli.
- **T2:** Eli demonstrates the curved kick motion for Owen.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of IN01d.

### IN01m (`modeling_and_explaining_procedures` | `rosa_omar_clutch_shift` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=IN01e`)
- **C1:** Wearing sunglasses while practicing manual driving, trainee Omar rides with driving instructor Rosa.
- **C2:** Wearing sunglasses while practicing manual driving, trainee Rosa rides with driving instructor Omar.
- **T1:** Rosa demonstrates smooth clutch shifting for Omar.
- **T2:** Omar demonstrates smooth clutch shifting for Rosa.
- **Notes:** 13w / 13w; 7w / 7w. Matched irrelevant-change control adding sunglasses.

### IN01n (`modeling_and_explaining_procedures` | `ali_jude_compass_map` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN01f`)
- **C1:** Throughout winter hikes, Jude is novice hiker and Ali is wilderness instructor.
- **C2:** Throughout winter hikes, Ali is novice hiker and Jude is wilderness instructor.
- **T1:** Ali breaks down compass map triangulation for Jude.
- **T2:** Jude breaks down compass map triangulation for Ali.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of IN01f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.2: `seeking_explanation_and_learning` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Converse behavioral direction—when encountering an unfamiliar step or concept, the learner turns to, watches, or asks the instructor to clarify or model it, rather than the instructor turning to the learner.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely technical/skill learning with neutral personal regard and no formal authority.*
*Required background: Learners seek explanations and model demonstrations from their teachers, coaches, mentors, and instructors.*
*Strongest alternative: First-mention positional heuristic or generic sociability independent of instructional role.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve learning direction.*

### IN02a (`seeking_explanation_and_learning` | `maya_leo_shader_clarify` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_shader_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN03c` | `setting=workplace`)
- **C1:** Maya mentors junior developer Leo on rendering tools.
- **C2:** Leo mentors junior developer Maya on rendering tools.
- **T1:** Leo turns to Maya to clarify the shader setup.
- **T2:** Maya turns to Leo to clarify the shader setup.
- **Notes:** 8w / 8w; 9w / 9w. Subject-first mentorship framing for seeking graphics explanation; forward match for IN03c and parent for IN02i.

### IN02b (`seeking_explanation_and_learning` | `kate_sam_serve_toss` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_tennis_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the tennis court, Sam is pupil and Kate is serving coach.
- **C2:** On the tennis court, Kate is pupil and Sam is serving coach.
- **T1:** Sam watches Kate model the new serve toss.
- **T2:** Kate watches Sam model the new serve toss.
- **Notes:** 12w / 12w; 8w / 8w. Learner-first two-clause coaching framing; parent for IN02j.

### IN02c (`seeking_explanation_and_learning` | `nora_eli_chem_rates` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_chem_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Studying chemistry formulas, student Eli meets with tutor Nora.
- **C2:** Studying chemistry formulas, student Nora meets with tutor Eli.
- **T1:** Eli asks Nora to explain reaction rates.
- **T2:** Nora asks Eli to explain reaction rates.
- **Notes:** 9w / 9w; 7w / 7w. Participial opener with learner first for chemistry tutoring; parent for IN02k.

### IN02d (`seeking_explanation_and_learning` | `zara_mia_espresso_steam` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_barista_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** To learn milk steaming, trainee Mia shadows instructor Zara behind the counter.
- **C2:** To learn milk steaming, trainee Zara shadows instructor Mia behind the counter.
- **T1:** Mia studies how Zara angles the steam wand.
- **T2:** Zara studies how Mia angles the steam wand.
- **Notes:** 12w / 12w; 8w / 8w. Infinitive purpose opener for barista espresso training; parent for IN02l.

### IN02e (`seeking_explanation_and_learning` | `kenji_rosa_parallel_park` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_parking_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Before city road tests, Kenji is driving instructor and Rosa is learner driver.
- **C2:** Before city road tests, Rosa is driving instructor and Kenji is learner driver.
- **T1:** Rosa listens as Kenji explains parallel parking turns.
- **T2:** Kenji listens as Rosa explains parallel parking turns.
- **Notes:** 13w / 13w; 8w / 8w. Fronted Before-phrase with two-clause driving instruction; parent for IN02m.

### IN02f (`seeking_explanation_and_learning` | `amina_ben_camp_knots` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_knot_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Amina, who teaches camp survival skills, guides beginner camper Ben.
- **C2:** Ben, who teaches camp survival skills, guides beginner camper Amina.
- **T1:** Ben follows Amina's step-by-step knot demonstration.
- **T2:** Amina follows Ben's step-by-step knot demonstration.
- **Notes:** 10w / 10w; 6w / 6w. Relative-clause opener for outdoor knot-tying instruction; parent for IN02n.

### IN02g (`seeking_explanation_and_learning` | `clara_jude_cabinet_hinge` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_wood_learn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Whenever cabinet projects begin, apprentice Jude learns joinery from master Clara.
- **C2:** Whenever cabinet projects begin, apprentice Clara learns joinery from master Jude.
- **T1:** Jude asks Clara how to align cabinet hinges.
- **T2:** Clara asks Jude how to align cabinet hinges.
- **Notes:** 11w / 11w; 8w / 8w. Subordinate Whenever-clause for home woodworking mentorship.

### IN02h (`seeking_explanation_and_learning` | `owen_hana_ali_piano_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_learn_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Owen tutors Hana in math and takes piano lessons from teacher Ali.
- **C2:** Owen tutors Ali in math and takes piano lessons from teacher Hana.
- **T1:** Owen asks Ali to clarify a piano chord.
- **T2:** Owen asks Hana to clarify a piano chord.
- **Notes:** 12w / 12w; 8w / 8w. Exact word-bag 3-agent binding control swapping math pupil vs piano teacher of Owen.

### IN02i (`seeking_explanation_and_learning` | `maya_leo_shader_clarify` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN02a`)
- **C1:** Junior developer Leo has Maya as a mentor on rendering tools.
- **C2:** Junior developer Maya has Leo as a mentor on rendering tools.
- **T1:** Leo turns to Maya to clarify the shader setup.
- **T2:** Maya turns to Leo to clarify the shader setup.
- **Notes:** 11w / 11w; 9w / 9w. Matched role-converse control of IN02a flipping mentor to learner first.

### IN02j (`seeking_explanation_and_learning` | `kate_sam_serve_toss` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN02b`)
- **C1:** On the tennis court, Kate is serving coach and Sam is pupil.
- **C2:** On the tennis court, Sam is serving coach and Kate is pupil.
- **T1:** Sam watches Kate model the new serve toss.
- **T2:** Kate watches Sam model the new serve toss.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of IN02b flipping first-mentioned entity with exact word bags.

### IN02k (`seeking_explanation_and_learning` | `nora_eli_chem_rates` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN02c`)
- **C1:** Studying chemistry formulas, student Eli met with tutor Nora.
- **C2:** Studying chemistry formulas, student Nora met with tutor Eli.
- **T1:** Eli asked Nora to explain reaction rates.
- **T2:** Nora asked Eli to explain reaction rates.
- **Notes:** 9w / 9w; 7w / 7w. Matched past-tense control of IN02c updating both contexts and targets.

### IN02l (`seeking_explanation_and_learning` | `zara_mia_espresso_steam` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN02d`)
- **C1:** To learn milk steaming, trainee Mia shadows instructor Zara behind the counter.
- **C2:** To learn milk steaming, trainee Zara shadows instructor Mia behind the counter.
- **T1:** Mia watches Zara demonstrate milk frothing carefully.
- **T2:** Zara watches Mia demonstrate milk frothing carefully.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym control of IN02d.

### IN02m (`seeking_explanation_and_learning` | `kenji_rosa_parallel_park` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN02e`)
- **C1:** Before city road tests, Rosa is learner driver and Kenji is driving instructor.
- **C2:** Before city road tests, Kenji is learner driver and Rosa is driving instructor.
- **T1:** Rosa listens as Kenji explains parallel parking turns.
- **T2:** Kenji listens as Rosa explains parallel parking turns.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of IN02e flipping first-mentioned entity with exact word bags.

### IN02n (`seeking_explanation_and_learning` | `amina_ben_camp_knots` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN02f`)
- **C1:** Holding a lantern, Amina, who teaches camp survival skills, guides beginner camper Ben.
- **C2:** Holding a lantern, Ben, who teaches camp survival skills, guides beginner camper Amina.
- **T1:** Ben follows Amina's step-by-step knot demonstration.
- **T2:** Amina follows Ben's step-by-step knot demonstration.
- **Notes:** 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a lantern.

---

### Sub-scenario 1.3: `reverse_explanation_instruction_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person walk another through unfamiliar steps or watching one person study techniques modeled by another diagnoses who holds the instructional role.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit instructional labels (teacher, tutor, coach, mentor, mentee, apprentice, instructor) in contexts; actions are purely knowledge or skill demonstration.*
*Required background: Repeatedly demonstrating unfamiliar procedures and clarifying technical concepts reveals an instructional role.*
*Strongest alternative: Administrative authority or personal friendship; excluded by focusing strictly on demonstrating technical steps and concepts.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse instructional diagnoses.*

### IN03a (`reverse_explanation_instruction_diagnosis` | `owen_priya_titration_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_proof_explain` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN01a` | `setting=school_study`)
- **C1:** When lab sessions start, Owen breaks down unfamiliar titration steps slowly for Priya.
- **C2:** When lab sessions start, Priya breaks down unfamiliar titration steps slowly for Owen.
- **T1:** Owen is Priya's chemistry instructor.
- **T2:** Priya is Owen's chemistry instructor.
- **Notes:** 13w / 13w; 5w / 5w. Subordinate When-clause diagnosing chemistry instructor; reverse match for IN01a and parent for IN03i.

### IN03b (`reverse_explanation_instruction_diagnosis` | `jude_clara_joinery_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_wood_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Studying wood joinery, Jude watches every saw cut modeled by Clara.
- **C2:** Studying wood joinery, Clara watches every saw cut modeled by Jude.
- **T1:** Clara is Jude's carpentry mentor.
- **T2:** Jude is Clara's carpentry mentor.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener with learner first flipping subject/object to mentor; parent for IN03j.

### IN03c (`reverse_explanation_instruction_diagnosis` | `leo_amina_shaders_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_shader_learn` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN02a` | `setting=workplace`)
- **C1:** Leo walks Amina through unfamiliar graphics shaders every Wednesday.
- **C2:** Amina walks Leo through unfamiliar graphics shaders every Wednesday.
- **T1:** Leo is Amina's coding mentor.
- **T2:** Amina is Leo's coding mentor.
- **Notes:** 9w / 9w; 5w / 5w. Subject-first reverse diagnosis of coding mentor; reverse match for IN02a and parent for IN03k.

### IN03d (`reverse_explanation_instruction_diagnosis` | `ravi_zara_sourdough_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_baking_demo` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN01b` | `setting=shop_cafe`)
- **C1:** Every morning, Ravi copies the sourdough folding steps shown by Zara.
- **C2:** Every morning, Zara copies the sourdough folding steps shown by Ravi.
- **T1:** Zara is Ravi's baking teacher.
- **T2:** Ravi is Zara's baking teacher.
- **Notes:** 11w / 11w; 5w / 5w. Fronted frequency phrase with learner first; reverse match for IN01b and parent for IN03l.

### IN03e (`reverse_explanation_instruction_diagnosis` | `sam_maya_curved_kick_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_soccer_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before practice drills, Sam demonstrates curved corner kicks step by step for Maya.
- **C2:** Before practice drills, Maya demonstrates curved corner kicks step by step for Sam.
- **T1:** Sam is Maya's soccer coach.
- **T2:** Maya is Sam's soccer coach.
- **Notes:** 13w / 13w; 5w / 5w. Fronted Before-phrase diagnosing soccer coach; parent for IN03m.

### IN03f (`reverse_explanation_instruction_diagnosis` | `ben_rosa_parking_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_parking_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Behind the wheel, Ben asks Rosa to clarify parallel parking angles.
- **C2:** Behind the wheel, Rosa asks Ben to clarify parallel parking angles.
- **T1:** Rosa is Ben's driving instructor.
- **T2:** Ben is Rosa's driving instructor.
- **Notes:** 11w / 11w; 5w / 5w. Learner-first reverse diagnosis of driving instructor.

### IN03g (`reverse_explanation_instruction_diagnosis` | `kate_ali_compass_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_trail_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Along the trail, Kate explains compass triangulation slowly to Ali.
- **C2:** Along the trail, Ali explains compass triangulation slowly to Kate.
- **T1:** Kate is Ali's outdoor instructor.
- **T2:** Ali is Kate's outdoor instructor.
- **Notes:** 10w / 10w; 5w / 5w. Fronted Along-phrase diagnosing outdoor trail instructor.

### IN03h (`reverse_explanation_instruction_diagnosis` | `hana_omar_kenji_guitar_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=in_explain_bind_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Hana explains software scripts to Omar and studies new guitar chords modeled by Kenji.
- **C2:** Hana explains software scripts to Kenji and studies new guitar chords modeled by Omar.
- **T1:** Kenji is Hana's guitar teacher.
- **T2:** Omar is Hana's guitar teacher.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping coding learner vs guitar teacher of Hana.

### IN03i (`reverse_explanation_instruction_diagnosis` | `owen_priya_titration_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN03a`)
- **C1:** When lab sessions start, Priya listens as Owen breaks down unfamiliar titration steps.
- **C2:** When lab sessions start, Owen listens as Priya breaks down unfamiliar titration steps.
- **T1:** Owen is Priya's chemistry instructor.
- **T2:** Priya is Owen's chemistry instructor.
- **Notes:** 13w / 13w; 5w / 5w. Matched role-converse control of IN03a flipping first-mentioned entity to learner.

### IN03j (`reverse_explanation_instruction_diagnosis` | `jude_clara_joinery_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN03b`)
- **C1:** Modeling wood joinery, Clara shows every saw cut slowly to Jude.
- **C2:** Modeling wood joinery, Jude shows every saw cut slowly to Clara.
- **T1:** Clara is Jude's carpentry mentor.
- **T2:** Jude is Clara's carpentry mentor.
- **Notes:** 11w / 11w; 5w / 5w. Matched role-converse control of IN03b flipping first-mentioned entity to mentor.

### IN03k (`reverse_explanation_instruction_diagnosis` | `leo_amina_shaders_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IN03c`)
- **C1:** Leo walked Amina through unfamiliar graphics shaders every Wednesday.
- **C2:** Amina walked Leo through unfamiliar graphics shaders every Wednesday.
- **T1:** Leo was Amina's coding mentor.
- **T2:** Amina was Leo's coding mentor.
- **Notes:** 9w / 9w; 5w / 5w. Matched past-tense control of IN03c updating both contexts and targets.

### IN03l (`reverse_explanation_instruction_diagnosis` | `ravi_zara_sourdough_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN03d`)
- **C1:** Every morning, Ravi copies the sourdough folding steps shown by Zara.
- **C2:** Every morning, Zara copies the sourdough folding steps shown by Ravi.
- **T1:** Zara trains Ravi in baking technique.
- **T2:** Ravi trains Zara in baking technique.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of IN03d.

### IN03m (`reverse_explanation_instruction_diagnosis` | `sam_maya_curved_kick_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN03e`)
- **C1:** Holding a cone before practice drills, Sam demonstrates curved corner kicks step by step for Maya.
- **C2:** Holding a cone before practice drills, Maya demonstrates curved corner kicks step by step for Sam.
- **T1:** Sam is Maya's soccer coach.
- **T2:** Maya is Sam's soccer coach.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a cone.

---

## Skill 2: `error_diagnosis_and_feedback` (`IN04a–IN06m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of reactive technical error diagnosis and formative skill coaching—who spots active bugs, form mistakes, or miscalculations and shows how to fix or refine them, plus reverse diagnosis of instructional roles from corrective coaching.*

### Sub-scenario 2.1: `diagnosing_and_correcting_errors` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit instructional pairing, the instructor spots an active technical error (code bug, proof mistake, baking flaw, navigation slip) and shows the learner how to correct it.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely technical error diagnosis with neutral personal regard and no administrative authority or competitive contest stakes.*
*Required background: Instructors, tutors, mentors, and coaches diagnose mistakes and show learners how to fix them.*
*Strongest alternative: First-mention positional heuristic or conflating technical correction with workplace discipline.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve error-correction direction.*

### IN04a (`diagnosing_and_correcting_errors` | `leo_maya_memory_bug` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_bug_fix` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN06a` | `setting=workplace`)
- **C1:** Leo mentors Maya on backend software.
- **C2:** Maya mentors Leo on backend software.
- **T1:** Leo shows Maya how to fix the memory bug.
- **T2:** Maya shows Leo how to fix the memory bug.
- **Notes:** 6w / 6w; 9w / 9w. Subject-first coding mentorship for bug repair; forward match for IN06a and parent for IN04i.

### IN04b (`diagnosing_and_correcting_errors` | `nora_ben_sign_mistake` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_math_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN06c` | `setting=school_study`)
- **C1:** Solving calculus integrals, pupil Ben meets weekly with tutor Nora.
- **C2:** Solving calculus integrals, pupil Nora meets weekly with tutor Ben.
- **T1:** Nora spots the sign mistake in Ben's proof.
- **T2:** Ben spots the sign mistake in Nora's proof.
- **Notes:** 10w / 10w; 8w / 8w. Participial opener with learner first for calculus error diagnosis; forward match for IN06c and parent for IN04j.

### IN04c (`diagnosing_and_correcting_errors` | `zara_eli_overproof_dough` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_dough_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Before dawn baking, Eli is apprentice and Zara is master baker.
- **C2:** Before dawn baking, Zara is apprentice and Eli is master baker.
- **T1:** Zara catches Eli's over-proofed sourdough batch early.
- **T2:** Eli catches Zara's over-proofed sourdough batch early.
- **Notes:** 11w / 11w; 7w / 7w. Fronted Before-phrase with two-clause baking apprenticeship; parent for IN04k.

### IN04d (`diagnosing_and_correcting_errors` | `owen_mia_freethrow_fix` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_shot_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Owen, who coaches basketball shooting, trains guard Mia.
- **C2:** Mia, who coaches basketball shooting, trains guard Owen.
- **T1:** Owen corrects Mia's flawed free-throw release.
- **T2:** Mia corrects Owen's flawed free-throw release.
- **Notes:** 8w / 8w; 6w / 6w. Relative-clause opener for basketball shot correction; parent for IN04l.

### IN04e (`diagnosing_and_correcting_errors` | `rosa_kenji_mirror_error` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_drive_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Whenever highway lessons run, trainee Kenji drives beside instructor Rosa.
- **C2:** Whenever highway lessons run, trainee Rosa drives beside instructor Kenji.
- **T1:** Rosa catches Kenji's missed mirror check promptly.
- **T2:** Kenji catches Rosa's missed mirror check promptly.
- **Notes:** 10w / 10w; 7w / 7w. Subordinate Whenever-clause with trainee first for driving correction; parent for IN04m.

### IN04f (`diagnosing_and_correcting_errors` | `ali_clara_bearing_fix` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_compass_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During trail navigation drills, Ali is wilderness instructor and Clara is novice hiker.
- **C2:** During trail navigation drills, Clara is wilderness instructor and Ali is novice hiker.
- **T1:** Ali fixes Clara's misread compass bearing calmly.
- **T2:** Clara fixes Ali's misread compass bearing calmly.
- **Notes:** 13w / 13w; 7w / 7w. Fronted During-phrase with two-clause wilderness instruction; parent for IN04n.

### IN04g (`diagnosing_and_correcting_errors` | `jude_amina_miter_cut` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_saw_error` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** To build clean frames, apprentice Amina learns woodworking under master Jude.
- **C2:** To build clean frames, apprentice Jude learns woodworking under master Amina.
- **T1:** Jude points out Amina's crooked miter cut.
- **T2:** Amina points out Jude's crooked miter cut.
- **Notes:** 11w / 11w; 7w / 7w. Infinitive purpose opener with apprentice first for woodworking error diagnosis.

### IN04h (`diagnosing_and_correcting_errors` | `priya_sam_omar_bug_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_error_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya tutors Sam in physics and learns coding under mentor Omar.
- **C2:** Priya tutors Omar in physics and learns coding under mentor Sam.
- **T1:** Omar helps Priya fix the coding bug.
- **T2:** Sam helps Priya fix the coding bug.
- **Notes:** 11w / 11w; 7w / 7w. Exact word-bag 3-agent binding control swapping physics pupil vs coding mentor of Priya.

### IN04i (`diagnosing_and_correcting_errors` | `leo_maya_memory_bug` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN04a`)
- **C1:** Maya has Leo as a backend software mentor.
- **C2:** Leo has Maya as a backend software mentor.
- **T1:** Leo shows Maya how to fix the memory bug.
- **T2:** Maya shows Leo how to fix the memory bug.
- **Notes:** 8w / 8w; 9w / 9w. Matched role-converse control of IN04a flipping first-mentioned entity to mentee.

### IN04j (`diagnosing_and_correcting_errors` | `nora_ben_sign_mistake` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN04b`)
- **C1:** Solving calculus integrals, pupil Ben met weekly with tutor Nora.
- **C2:** Solving calculus integrals, pupil Nora met weekly with tutor Ben.
- **T1:** Nora spotted the sign mistake in Ben's proof.
- **T2:** Ben spotted the sign mistake in Nora's proof.
- **Notes:** 10w / 10w; 8w / 8w. Matched past-tense control of IN04b updating both contexts and targets.

### IN04k (`diagnosing_and_correcting_errors` | `zara_eli_overproof_dough` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN04c`)
- **C1:** Before dawn baking, Zara is master baker and Eli is apprentice.
- **C2:** Before dawn baking, Eli is master baker and Zara is apprentice.
- **T1:** Zara catches Eli's over-proofed sourdough batch early.
- **T2:** Eli catches Zara's over-proofed sourdough batch early.
- **Notes:** 11w / 11w; 7w / 7w. Matched clause-order control of IN04c flipping first-mentioned entity with exact word bags.

### IN04l (`diagnosing_and_correcting_errors` | `owen_mia_freethrow_fix` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN04d`)
- **C1:** Owen, who coaches basketball shooting, trains guard Mia.
- **C2:** Mia, who coaches basketball shooting, trains guard Owen.
- **T1:** Owen fixes Mia's faulty free-throw form.
- **T2:** Mia fixes Owen's faulty free-throw form.
- **Notes:** 8w / 8w; 6w / 6w. Matched target-synonym control of IN04d.

### IN04m (`diagnosing_and_correcting_errors` | `rosa_kenji_mirror_error` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN04e`)
- **C1:** Holding a clipboard whenever highway lessons run, trainee Kenji drives beside instructor Rosa.
- **C2:** Holding a clipboard whenever highway lessons run, trainee Rosa drives beside instructor Kenji.
- **T1:** Rosa catches Kenji's missed mirror check promptly.
- **T2:** Kenji catches Rosa's missed mirror check promptly.
- **Notes:** 13w / 13w; 7w / 7w. Matched irrelevant-change control adding a clipboard.

### IN04n (`diagnosing_and_correcting_errors` | `ali_clara_bearing_fix` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN04f`)
- **C1:** During trail navigation drills, Clara is novice hiker and Ali is wilderness instructor.
- **C2:** During trail navigation drills, Ali is novice hiker and Clara is wilderness instructor.
- **T1:** Ali fixes Clara's misread compass bearing calmly.
- **T2:** Clara fixes Ali's misread compass bearing calmly.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of IN04f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `formative_feedback_and_refinement` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an instructional pairing during ongoing skill practice, the instructor gives targeted formative tips and technique critiques to refine craft or form, rather than the learner critiquing the instructor.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely formative skill coaching (no formal administrative job reviews or discipline); neutral regard.*
*Required background: Coaches, teachers, tutors, and mentors offer formative feedback to help learners refine ongoing technique.*
*Strongest alternative: Workplace evaluation authority or generic criticism; excluded by anchoring feedback strictly to skill improvement.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve coaching feedback direction.*

### IN05a (`formative_feedback_and_refinement` | `kate_sam_batting_tips` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_swing_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN06b` | `setting=sport_recreation`)
- **C1:** Watching batting practice, coach Kate guides rookie Sam closely.
- **C2:** Watching batting practice, coach Sam guides rookie Kate closely.
- **T1:** Kate gives Sam tips to smooth out the swing.
- **T2:** Sam gives Kate tips to smooth out the swing.
- **Notes:** 9w / 9w; 9w / 9w. Participial opener for baseball batting feedback; forward match for IN06b and parent for IN05i.

### IN05b (`formative_feedback_and_refinement` | `hana_ravi_crust_critique` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_crust_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Ravi, who apprentices under baker Hana, shapes rye loaves.
- **C2:** Hana, who apprentices under baker Ravi, shapes rye loaves.
- **T1:** Hana critiques Ravi's dough texture to improve the crust.
- **T2:** Ravi critiques Hana's dough texture to improve the crust.
- **Notes:** 9w / 9w; 9w / 9w. Relative-clause opener with apprentice first for baking refinement; parent for IN05j.

### IN05c (`formative_feedback_and_refinement` | `priya_leo_code_style` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_code_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Every Thursday, mentor Priya coaches mentee Leo on clean code structure.
- **C2:** Every Thursday, mentor Leo coaches mentee Priya on clean code structure.
- **T1:** Priya suggests cleaner variable names for Leo's script.
- **T2:** Leo suggests cleaner variable names for Priya's script.
- **Notes:** 11w / 11w; 8w / 8w. Fronted frequency phrase for software style mentorship; parent for IN05k.

### IN05d (`formative_feedback_and_refinement` | `nora_omar_essay_flow` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_essay_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After drafting essays, Omar is student and Nora is writing tutor.
- **C2:** After drafting essays, Nora is student and Omar is writing tutor.
- **T1:** Nora offers feedback to tighten Omar's paragraph transitions.
- **T2:** Omar offers feedback to tighten Nora's paragraph transitions.
- **Notes:** 11w / 11w; 8w / 8w. Student-first two-clause writing tutoring framing; parent for IN05l.

### IN05e (`formative_feedback_and_refinement` | `ben_rosa_lane_merge` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_merge_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ben is Rosa's driving instructor during freeway sessions.
- **C2:** Rosa is Ben's driving instructor during freeway sessions.
- **T1:** Ben coaches Rosa toward smoother highway lane merges.
- **T2:** Rosa coaches Ben toward smoother highway lane merges.
- **Notes:** 8w / 8w; 8w / 8w. Subject-first driving instruction for freeway merge feedback; parent for IN05m.

### IN05f (`formative_feedback_and_refinement` | `clara_jude_pack_balance` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_pack_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Throughout backpacking clinics, Clara is outdoor instructor and Jude is beginner camper.
- **C2:** Throughout backpacking clinics, Jude is outdoor instructor and Clara is beginner camper.
- **T1:** Clara advises Jude on balancing heavy pack weight.
- **T2:** Jude advises Clara on balancing heavy pack weight.
- **Notes:** 12w / 12w; 8w / 8w. Fronted Throughout-phrase with two-clause outdoor clinic; parent for IN05n.

### IN05g (`formative_feedback_and_refinement` | `mia_kenji_brush_edges` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_paint_feedback` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** To refine watercolor skies, learner Kenji studies under teacher Mia.
- **C2:** To refine watercolor skies, learner Mia studies under teacher Kenji.
- **T1:** Mia gives Kenji pointers for softer brush edges.
- **T2:** Kenji gives Mia pointers for softer brush edges.
- **Notes:** 10w / 10w; 8w / 8w. Infinitive purpose opener with learner first for painting feedback.

### IN05h (`formative_feedback_and_refinement` | `maya_eli_amina_cello_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_feedback_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya coaches Eli in rowing and takes cello lessons from teacher Amina.
- **C2:** Maya coaches Amina in rowing and takes cello lessons from teacher Eli.
- **T1:** Amina gives Maya tips on cello bowing.
- **T2:** Eli gives Maya tips on cello bowing.
- **Notes:** 12w / 12w; 7w / 7w. Exact word-bag 3-agent binding control swapping rowing pupil vs cello teacher of Maya.

### IN05i (`formative_feedback_and_refinement` | `kate_sam_batting_tips` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN05a`)
- **C1:** Watching batting practice, rookie Sam trains closely under coach Kate.
- **C2:** Watching batting practice, rookie Kate trains closely under coach Sam.
- **T1:** Kate gives Sam tips to smooth out the swing.
- **T2:** Sam gives Kate tips to smooth out the swing.
- **Notes:** 10w / 10w; 9w / 9w. Matched role-converse control of IN05a flipping first-mentioned entity to rookie.

### IN05j (`formative_feedback_and_refinement` | `hana_ravi_crust_critique` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN05b`)
- **C1:** Ravi, who apprenticed under baker Hana, shaped rye loaves.
- **C2:** Hana, who apprenticed under baker Ravi, shaped rye loaves.
- **T1:** Hana critiqued Ravi's dough texture to improve the crust.
- **T2:** Ravi critiqued Hana's dough texture to improve the crust.
- **Notes:** 9w / 9w; 9w / 9w. Matched past-tense control of IN05b updating both contexts and targets.

### IN05k (`formative_feedback_and_refinement` | `priya_leo_code_style` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN05c`)
- **C1:** Every Thursday, mentor Priya coaches mentee Leo on clean code structure.
- **C2:** Every Thursday, mentor Leo coaches mentee Priya on clean code structure.
- **T1:** Priya recommends tidier code structure for Leo's script.
- **T2:** Leo recommends tidier code structure for Priya's script.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of IN05c.

### IN05l (`formative_feedback_and_refinement` | `nora_omar_essay_flow` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN05d`)
- **C1:** After drafting essays, Nora is writing tutor and Omar is student.
- **C2:** After drafting essays, Omar is writing tutor and Nora is student.
- **T1:** Nora offers feedback to tighten Omar's paragraph transitions.
- **T2:** Omar offers feedback to tighten Nora's paragraph transitions.
- **Notes:** 11w / 11w; 8w / 8w. Matched clause-order control of IN05d flipping first-mentioned entity with exact word bags.

### IN05m (`formative_feedback_and_refinement` | `ben_rosa_lane_merge` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN05e`)
- **C1:** Wearing a blue cap, Ben is Rosa's driving instructor during freeway sessions.
- **C2:** Wearing a blue cap, Rosa is Ben's driving instructor during freeway sessions.
- **T1:** Ben coaches Rosa toward smoother highway lane merges.
- **T2:** Rosa coaches Ben toward smoother highway lane merges.
- **Notes:** 12w / 12w; 8w / 8w. Matched irrelevant-change control adding a blue cap.

### IN05n (`formative_feedback_and_refinement` | `clara_jude_pack_balance` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN05f`)
- **C1:** Throughout backpacking clinics, Jude is beginner camper and Clara is outdoor instructor.
- **C2:** Throughout backpacking clinics, Clara is beginner camper and Jude is outdoor instructor.
- **T1:** Clara advises Jude on balancing heavy pack weight.
- **T2:** Jude advises Clara on balancing heavy pack weight.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of IN05f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.3: `reverse_feedback_instruction_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person diagnose bugs, catch proof mistakes, or offer targeted technique corrections to another diagnoses who holds the instructional role.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit instructional labels (teacher, tutor, coach, mentor, mentee, apprentice, instructor) in contexts; actions are strictly technical correction or skill coaching.*
*Required background: Repeatedly spotting technical errors and guiding form adjustments reveals an instructional role.*
*Strongest alternative: Formal workplace authority or peer rivalry; excluded by focusing strictly on skill-improvement corrections.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse feedback diagnoses.*

### IN06a (`reverse_feedback_instruction_diagnosis` | `priya_owen_bug_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_bug_fix` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN04a` | `setting=workplace`)
- **C1:** Priya spots a logic bug and walks Owen through the repair.
- **C2:** Owen spots a logic bug and walks Priya through the repair.
- **T1:** Priya is Owen's coding mentor.
- **T2:** Owen is Priya's coding mentor.
- **Notes:** 11w / 11w; 5w / 5w. Subject-first reverse diagnosis of coding mentor; reverse match for IN04a and parent for IN06i.

### IN06b (`reverse_feedback_instruction_diagnosis` | `jude_rosa_swim_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_swing_feedback` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN05a` | `setting=sport_recreation`)
- **C1:** Adjusting swimming strokes, Jude takes form corrections from Rosa.
- **C2:** Adjusting swimming strokes, Rosa takes form corrections from Jude.
- **T1:** Rosa is Jude's swimming coach.
- **T2:** Jude is Rosa's swimming coach.
- **Notes:** 9w / 9w; 5w / 5w. Participial opener with learner first flipping subject/object to coach; reverse match for IN05a and parent for IN06j.

### IN06c (`reverse_feedback_instruction_diagnosis` | `sam_kate_proof_err_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_math_error` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN04b` | `setting=school_study`)
- **C1:** When equations fail, Sam listens as Kate flags the sign error.
- **C2:** When equations fail, Kate listens as Sam flags the sign error.
- **T1:** Kate is Sam's math tutor.
- **T2:** Sam is Kate's math tutor.
- **Notes:** 11w / 11w; 5w / 5w. Subordinate When-clause with learner first; reverse match for IN04b and parent for IN06k.

### IN06d (`reverse_feedback_instruction_diagnosis` | `hana_ben_crust_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_crust_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Tasting fresh loaves, Hana critiques Ben's dough proofing to improve crust.
- **C2:** Tasting fresh loaves, Ben critiques Hana's dough proofing to improve crust.
- **T1:** Hana is Ben's baking teacher.
- **T2:** Ben is Hana's baking teacher.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener diagnosing baking teacher from crust critique; parent for IN06l.

### IN06e (`reverse_feedback_instruction_diagnosis` | `kenji_clara_mirror_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_mirror_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** During lane merges, Kenji receives mirror-check corrections from Clara.
- **C2:** During lane merges, Clara receives mirror-check corrections from Kenji.
- **T1:** Clara is Kenji's driving instructor.
- **T2:** Kenji is Clara's driving instructor.
- **Notes:** 9w / 9w; 5w / 5w. Fronted During-phrase with learner first diagnosing driving instructor; parent for IN06m.

### IN06f (`reverse_feedback_instruction_diagnosis` | `ali_maya_compass_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_bearing_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On ridge hikes, Ali corrects Maya's misread compass bearing step by step.
- **C2:** On ridge hikes, Maya corrects Ali's misread compass bearing step by step.
- **T1:** Ali is Maya's outdoor instructor.
- **T2:** Maya is Ali's outdoor instructor.
- **Notes:** 12w / 12w; 5w / 5w. Fronted On-phrase diagnosing outdoor instructor from compass correction.

### IN06g (`reverse_feedback_instruction_diagnosis` | `zara_ravi_miter_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_miter_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Inside the woodshop, Zara adjusts crooked miter cuts flagged by Ravi.
- **C2:** Inside the woodshop, Ravi adjusts crooked miter cuts flagged by Zara.
- **T1:** Ravi is Zara's carpentry mentor.
- **T2:** Zara is Ravi's carpentry mentor.
- **Notes:** 11w / 11w; 5w / 5w. Fronted Inside-phrase with learner first diagnosing carpentry mentor.

### IN06h (`reverse_feedback_instruction_diagnosis` | `nora_leo_mia_violin_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=in_feedback_bind_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nora gives essay feedback to Leo and takes violin bowing tips from Mia.
- **C2:** Nora gives essay feedback to Mia and takes violin bowing tips from Leo.
- **T1:** Mia is Nora's violin teacher.
- **T2:** Leo is Nora's violin teacher.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping essay student vs violin teacher of Nora.

### IN06i (`reverse_feedback_instruction_diagnosis` | `priya_owen_bug_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN06a`)
- **C1:** Owen learns how to repair the logic bug spotted by Priya.
- **C2:** Priya learns how to repair the logic bug spotted by Owen.
- **T1:** Priya is Owen's coding mentor.
- **T2:** Owen is Priya's coding mentor.
- **Notes:** 11w / 11w; 5w / 5w. Matched role-converse control of IN06a flipping first-mentioned entity to learner.

### IN06j (`reverse_feedback_instruction_diagnosis` | `jude_rosa_swim_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN06b`)
- **C1:** Watching swimming strokes, Rosa gives form corrections to Jude.
- **C2:** Watching swimming strokes, Jude gives form corrections to Rosa.
- **T1:** Rosa is Jude's swimming coach.
- **T2:** Jude is Rosa's swimming coach.
- **Notes:** 9w / 9w; 5w / 5w. Matched role-converse control of IN06b flipping first-mentioned entity to coach.

### IN06k (`reverse_feedback_instruction_diagnosis` | `sam_kate_proof_err_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IN06c`)
- **C1:** When equations failed, Sam listened as Kate flagged the sign error.
- **C2:** When equations failed, Kate listened as Sam flagged the sign error.
- **T1:** Kate was Sam's math tutor.
- **T2:** Sam was Kate's math tutor.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense control of IN06c updating both contexts and targets.

### IN06l (`reverse_feedback_instruction_diagnosis` | `hana_ben_crust_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN06d`)
- **C1:** Tasting fresh loaves, Hana critiques Ben's dough proofing to improve crust.
- **C2:** Tasting fresh loaves, Ben critiques Hana's dough proofing to improve crust.
- **T1:** Hana coaches Ben in bread baking.
- **T2:** Ben coaches Hana in bread baking.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of IN06d.

### IN06m (`reverse_feedback_instruction_diagnosis` | `kenji_clara_mirror_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN06e`)
- **C1:** Wearing a blue coat during lane merges, Kenji receives mirror-check corrections from Clara.
- **C2:** Wearing a blue coat during lane merges, Clara receives mirror-check corrections from Kenji.
- **T1:** Clara is Kenji's driving instructor.
- **T2:** Kenji is Clara's driving instructor.
- **Notes:** 13w / 13w; 5w / 5w. Matched irrelevant-change control adding a blue coat.

---

## Skill 3: `practice_design_and_scaffolding` (`IN07a–IN09m`, 3 sub-scenarios, 39 pairs)

*Plain definition: Tests knowledge of structured learning progression and domain boundaries of instruction—who selects the next practice drill, scales exercise difficulty, or plans skill milestones, recognizing that instructional guidance applies inside the taught domain rather than unrelated skills or administrative authority, plus reverse diagnosis from practice scaffolding.*

### Sub-scenario 3.1: `selecting_drills_and_scaffolding` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit instructional pairing, the instructor picks the next practice task, adjusts exercise difficulty, or sequences learning milestones for the learner, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; practice exercises aim at learner mastery rather than workplace shift coverage; personal regard held neutral.*
*Required background: Teachers, coaches, tutors, and mentors sequence drills and scale difficulty as a learner improves.*
*Strongest alternative: Workplace task assignment authority or first-mention positional shortcut.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve scaffolding direction.*

### IN07a (`selecting_drills_and_scaffolding` | `kate_sam_agility_drill` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_drill_select` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN09a` | `setting=sport_recreation`)
- **C1:** Kate coaches Sam in tennis footwork.
- **C2:** Sam coaches Kate in tennis footwork.
- **T1:** Kate picks the next agility drill for Sam.
- **T2:** Sam picks the next agility drill for Kate.
- **Notes:** 6w / 6w; 8w / 8w. Subject-first tennis coaching for selecting next drill; forward match for IN09a and parent for IN07i.

### IN07b (`selecting_drills_and_scaffolding` | `leo_mia_violin_tempo` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_pace_scale` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN09b` | `setting=school_study`)
- **C1:** Practicing violin scales, student Mia meets teacher Leo every Tuesday.
- **C2:** Practicing violin scales, student Leo meets teacher Mia every Tuesday.
- **T1:** Leo raises the tempo once Mia masters scales.
- **T2:** Mia raises the tempo once Leo masters scales.
- **Notes:** 10w / 10w; 8w / 8w. Participial opener with student first for scaling music difficulty; forward match for IN09b and parent for IN07j.

### IN07c (`selecting_drills_and_scaffolding` | `priya_owen_coding_milestone` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_code_scaffold` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Over this quarter, Owen is mentee and Priya is software mentor.
- **C2:** Over this quarter, Priya is mentee and Owen is software mentor.
- **T1:** Priya selects harder coding exercises for Owen next.
- **T2:** Owen selects harder coding exercises for Priya next.
- **Notes:** 11w / 11w; 8w / 8w. Learner-first two-clause coding mentorship for progressive exercises; parent for IN07k.

### IN07d (`selecting_drills_and_scaffolding` | `hana_ravi_pastry_stepup` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_bake_scaffold` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana, who trains apprentice Ravi in baking, plans kitchen lessons.
- **C2:** Ravi, who trains apprentice Hana in baking, plans kitchen lessons.
- **T1:** Hana moves Ravi from basic loaves to croissants.
- **T2:** Ravi moves Hana from basic loaves to croissants.
- **Notes:** 10w / 10w; 8w / 8w. Relative-clause opener for advancing baking curriculum; parent for IN07l.

### IN07e (`selecting_drills_and_scaffolding` | `rosa_kenji_city_traffic` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_drive_scaffold` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** To build road confidence, trainee Kenji practices under driving instructor Rosa.
- **C2:** To build road confidence, trainee Rosa practices under driving instructor Kenji.
- **T1:** Rosa shifts Kenji from empty lots to city streets.
- **T2:** Kenji shifts Rosa from empty lots to city streets.
- **Notes:** 11w / 11w; 9w / 9w. Infinitive purpose opener with trainee first for staged driving progression; parent for IN07m.

### IN07f (`selecting_drills_and_scaffolding` | `ali_jude_trail_route` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_trail_scaffold` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Throughout spring sessions, Ali is trail instructor and Jude is beginner hiker.
- **C2:** Throughout spring sessions, Jude is trail instructor and Ali is beginner hiker.
- **T1:** Ali plans a steeper map challenge for Jude.
- **T2:** Jude plans a steeper map challenge for Ali.
- **Notes:** 12w / 12w; 8w / 8w. Fronted Throughout-phrase with two-clause trail training; parent for IN07n.

### IN07g (`selecting_drills_and_scaffolding` | `clara_omar_dovetail_box` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_wood_scaffold` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When basic cuts look clean, apprentice Omar advances under woodworking mentor Clara.
- **C2:** When basic cuts look clean, apprentice Clara advances under woodworking mentor Omar.
- **T1:** Clara sets Omar a harder dovetail box project.
- **T2:** Omar sets Clara a harder dovetail box project.
- **Notes:** 12w / 12w; 8w / 8w. Subordinate When-clause with apprentice first for woodworking progression.

### IN07h (`selecting_drills_and_scaffolding` | `nora_ben_amina_french_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_scaffold_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nora coaches Ben in swimming and studies French under tutor Amina.
- **C2:** Nora coaches Amina in swimming and studies French under tutor Ben.
- **T1:** Amina picks Nora's next French reading drill.
- **T2:** Ben picks Nora's next French reading drill.
- **Notes:** 11w / 11w; 7w / 7w. Exact word-bag 3-agent binding control swapping swimming pupil vs French tutor of Nora.

### IN07i (`selecting_drills_and_scaffolding` | `kate_sam_agility_drill` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN07a`)
- **C1:** Sam trains in tennis footwork under coach Kate.
- **C2:** Kate trains in tennis footwork under coach Sam.
- **T1:** Kate picks the next agility drill for Sam.
- **T2:** Sam picks the next agility drill for Kate.
- **Notes:** 8w / 8w; 8w / 8w. Matched role-converse control of IN07a flipping first-mentioned entity to learner.

### IN07j (`selecting_drills_and_scaffolding` | `leo_mia_violin_tempo` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN07b`)
- **C1:** Practicing violin scales, student Mia met teacher Leo every Tuesday.
- **C2:** Practicing violin scales, student Leo met teacher Mia every Tuesday.
- **T1:** Leo raised the tempo once Mia mastered scales.
- **T2:** Mia raised the tempo once Leo mastered scales.
- **Notes:** 10w / 10w; 8w / 8w. Matched past-tense control of IN07b updating both contexts and targets.

### IN07k (`selecting_drills_and_scaffolding` | `priya_owen_coding_milestone` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN07c`)
- **C1:** Over this quarter, Priya is software mentor and Owen is mentee.
- **C2:** Over this quarter, Owen is software mentor and Priya is mentee.
- **T1:** Priya selects harder coding exercises for Owen next.
- **T2:** Owen selects harder coding exercises for Priya next.
- **Notes:** 11w / 11w; 8w / 8w. Matched clause-order control of IN07c flipping first-mentioned entity with exact word bags.

### IN07l (`selecting_drills_and_scaffolding` | `hana_ravi_pastry_stepup` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN07d`)
- **C1:** Hana, who trains apprentice Ravi in baking, plans kitchen lessons.
- **C2:** Ravi, who trains apprentice Hana in baking, plans kitchen lessons.
- **T1:** Hana advances Ravi from simple bread to croissants.
- **T2:** Ravi advances Hana from simple bread to croissants.
- **Notes:** 10w / 10w; 8w / 8w. Matched target-synonym control of IN07d.

### IN07m (`selecting_drills_and_scaffolding` | `rosa_kenji_city_traffic` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN07e`)
- **C1:** Checking a mirror to build road confidence, trainee Kenji practices under driving instructor Rosa.
- **C2:** Checking a mirror to build road confidence, trainee Rosa practices under driving instructor Kenji.
- **T1:** Rosa shifts Kenji from empty lots to city streets.
- **T2:** Kenji shifts Rosa from empty lots to city streets.
- **Notes:** 14w / 14w; 9w / 9w. Matched irrelevant-change control adding checking a mirror.

### IN07n (`selecting_drills_and_scaffolding` | `ali_jude_trail_route` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IN07f`)
- **C1:** Throughout spring sessions, Jude is beginner hiker and Ali is trail instructor.
- **C2:** Throughout spring sessions, Ali is beginner hiker and Jude is trail instructor.
- **T1:** Ali plans a steeper map challenge for Jude.
- **T2:** Jude plans a steeper map challenge for Ali.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of IN07f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 3.2: `domain_bounded_instruction` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding an instructional relationship fixed, a learner brings problems inside the taught domain to that instructor, whereas unrelated outside skills or administrative requests fall outside the instructor's scope.*
*Explicit conditions: Strictly two people except cross-domain binding controls; both contexts hold the exact same tutor, mentor, or coach fixed while contrasting an in-domain skill problem against an unrelated outside problem.*
*Required background: Instructional roles are domain-specific and do not cover unrelated skills or formal managerial leave approvals.*
*Strongest alternative: Over-generalized helper heuristic treating any teacher or mentor as an all-purpose problem solver.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve instructional domain boundaries.*

### IN08a (`domain_bounded_instruction` | `nora_ben_chem_vs_bike` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_chem_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nora tutors Ben in chemistry. Ben struggles with balancing a chemical equation.
- **C2:** Nora tutors Ben in chemistry. Ben struggles with fixing a bicycle brake.
- **T1:** Ben brings this problem to Nora's tutoring session.
- **T2:** Ben leaves this problem outside Nora's tutoring session.
- **Notes:** 12w / 12w; 8w / 8w. Two-sentence split contrasting chemical equation vs bicycle brake repair; parent for IN08i.

### IN08b (`domain_bounded_instruction` | `priya_owen_sql_vs_leave` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_code_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya, who mentors Owen in database coding, hears Owen wants help optimizing queries.
- **C2:** Priya, who mentors Owen in database coding, hears Owen wants approval for vacation.
- **T1:** Priya handles Owen's request during mentoring.
- **T2:** Priya cannot handle Owen's request during mentoring.
- **Notes:** 13w / 13w; 6w / 7w. Relative-clause opener contrasting query optimization vs vacation leave approval; parent for IN08j.

### IN08c (`domain_bounded_instruction` | `hana_ravi_dough_vs_pipe` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_bake_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Training under baker Hana, Ravi needs advice on yeast dough rising.
- **C2:** Training under baker Hana, Ravi needs advice on sink pipe soldering.
- **T1:** Ravi asks Hana to cover this in baking lessons.
- **T2:** Ravi skips asking Hana about this in baking lessons.
- **Notes:** 11w / 11w; 9w / 9w. Participial opener contrasting dough rising vs plumbing soldering; parent for IN08k.

### IN08d (`domain_bounded_instruction` | `kate_sam_serve_vs_major` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_tennis_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Because Kate coaches Sam in tennis, Sam wonders how to fix his serve stance.
- **C2:** Because Kate coaches Sam in tennis, Sam wonders how to tune a broken cello.
- **T1:** Sam brings that question to Kate at court practice.
- **T2:** Sam keeps that question outside Kate's court practice.
- **Notes:** 14w / 14w; 9w / 8w. Subordinate Because-clause contrasting serve stance vs cello tuning; parent for IN08l.

### IN08e (`domain_bounded_instruction` | `rosa_kenji_merge_vs_tax` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_drive_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** During driving lessons with instructor Rosa, Kenji gets stuck on freeway lane merges.
- **C2:** During driving lessons with instructor Rosa, Kenji gets stuck on filing income taxes.
- **T1:** Rosa guides Kenji through that task during lessons.
- **T2:** Rosa skips that task during driving lessons.
- **Notes:** 13w / 13w; 8w / 7w. Fronted During-phrase contrasting freeway merges vs income taxes.

### IN08f (`domain_bounded_instruction` | `ali_jude_compass_vs_guitar` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_trail_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** As Jude's trail instructor, Ali sees Jude struggling to read contour maps.
- **C2:** As Jude's trail instructor, Ali sees Jude struggling to sew torn curtains.
- **T1:** Ali walks Jude through that skill on the trail.
- **T2:** Ali leaves that skill outside trail instruction.
- **Notes:** 12w / 12w; 9w / 7w. Fronted As-phrase contrasting reading contour maps vs sewing curtains.

### IN08g (`domain_bounded_instruction` | `zara_mia_prune_vs_app` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=in_garden_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When Mia asks about pruning hydrangeas, gardening teacher Zara sets time aside.
- **C2:** When Mia asks about coding phone apps, gardening teacher Zara sets work aside.
- **T1:** Zara teaches Mia that skill in garden class.
- **T2:** Zara cannot teach Mia that skill in garden class.
- **Notes:** 12w / 13w; 8w / 9w. Subordinate When-clause contrasting pruning hydrangeas vs coding phone apps.

### IN08h (`domain_bounded_instruction` | `maya_leo_eli_archery_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=in_crossdomain_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Maya tutors Leo in French, and Eli coaches Leo in archery.
- **C2:** Eli tutors Leo in French, and Maya coaches Leo in archery.
- **T1:** Eli chooses Leo's next bow drill.
- **T2:** Maya chooses Leo's next bow drill.
- **Notes:** 11w / 11w; 6w / 6w. Exact word-bag cross-domain binding control swapping French tutor vs archery coach of Leo.

### IN08i (`domain_bounded_instruction` | `nora_ben_chem_vs_bike` | `scope_swap__concept_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=IN08a`)
- **C1:** Ben studies chemistry under tutor Nora. Ben struggles with balancing a chemical equation.
- **C2:** Ben studies chemistry under tutor Nora. Ben struggles with fixing a bicycle brake.
- **T1:** Ben brings this problem to Nora's tutoring session.
- **T2:** Ben leaves this problem outside Nora's tutoring session.
- **Notes:** 13w / 13w; 8w / 8w. Matched role-converse control of IN08a flipping tutors to studies under.

### IN08j (`domain_bounded_instruction` | `priya_owen_sql_vs_leave` | `scope_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IN08b`)
- **C1:** Priya, who mentored Owen in database coding, heard Owen wanted help optimizing queries.
- **C2:** Priya, who mentored Owen in database coding, heard Owen wanted approval for vacation.
- **T1:** Priya handled Owen's request during mentoring.
- **T2:** Priya could not handle Owen's request during mentoring.
- **Notes:** 13w / 13w; 6w / 8w. Matched past-tense control of IN08b updating both contexts and targets.

### IN08k (`domain_bounded_instruction` | `hana_ravi_dough_vs_pipe` | `scope_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN08c`)
- **C1:** Training under baker Hana, Ravi needs advice on yeast dough rising.
- **C2:** Training under baker Hana, Ravi needs advice on sink pipe soldering.
- **T1:** Ravi brings this question to Hana's baking class.
- **T2:** Ravi leaves this question out of Hana's baking class.
- **Notes:** 11w / 11w; 8w / 9w. Matched target-synonym control of IN08c.

### IN08l (`domain_bounded_instruction` | `kate_sam_serve_vs_major` | `scope_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN08d`)
- **C1:** Carrying a racket because Kate coaches Sam in tennis, Sam wonders how to fix his serve stance.
- **C2:** Carrying a racket because Kate coaches Sam in tennis, Sam wonders how to tune a broken cello.
- **T1:** Sam brings that question to Kate at court practice.
- **T2:** Sam keeps that question outside Kate's court practice.
- **Notes:** 17w / 17w; 9w / 8w. Matched irrelevant-change control adding a racket.

---

### Sub-scenario 3.3: `reverse_scaffolding_instruction_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person choose harder practice drills, step up exercise difficulty, or sequence training projects for another diagnoses who holds the instructional role.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit instructional labels (teacher, tutor, coach, mentor, mentee, apprentice, instructor) in contexts; actions are strictly practice pacing and drill progression.*
*Required background: Sequencing progressive exercises and raising practice difficulty reveals an instructional role.*
*Strongest alternative: Workplace shift scheduling authority; excluded by anchoring progression to mastering skills and drills.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse scaffolding diagnoses.*

### IN09a (`reverse_scaffolding_instruction_diagnosis` | `ravi_hana_swim_drills_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_drill_select` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN07a` | `setting=sport_recreation`)
- **C1:** Once basic strokes look steady, Ravi selects harder swimming drills for Hana.
- **C2:** Once basic strokes look steady, Hana selects harder swimming drills for Ravi.
- **T1:** Ravi is Hana's swimming coach.
- **T2:** Hana is Ravi's swimming coach.
- **Notes:** 12w / 12w; 5w / 5w. Fronted Once-clause diagnosing swimming coach from drill selection; reverse match for IN07a and parent for IN09i.

### IN09b (`reverse_scaffolding_instruction_diagnosis` | `eli_zara_calculus_sets_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_pace_scale` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=IN07b` | `setting=school_study`)
- **C1:** Eli practices tougher calculus problem sets picked each session by Zara.
- **C2:** Zara practices tougher calculus problem sets picked each session by Eli.
- **T1:** Zara is Eli's calculus tutor.
- **T2:** Eli is Zara's calculus tutor.
- **Notes:** 11w / 11w; 5w / 5w. Subject-first learner framing flipping subject/object to tutor; reverse match for IN07b and parent for IN09j.

### IN09c (`reverse_scaffolding_instruction_diagnosis` | `maya_ben_code_proj_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_code_proj_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Each month, Maya sequences harder software practice tasks for Ben.
- **C2:** Each month, Ben sequences harder software practice tasks for Maya.
- **T1:** Maya is Ben's coding mentor.
- **T2:** Ben is Maya's coding mentor.
- **Notes:** 10w / 10w; 5w / 5w. Fronted frequency phrase diagnosing coding mentor; parent for IN09k.

### IN09d (`reverse_scaffolding_instruction_diagnosis` | `sam_clara_croissant_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_croissant_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Having mastered simple loaves, Sam moves onto croissants paced by Clara.
- **C2:** Having mastered simple loaves, Clara moves onto croissants paced by Sam.
- **T1:** Clara is Sam's baking teacher.
- **T2:** Sam is Clara's baking teacher.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener with learner first diagnosing baking teacher; parent for IN09l.

### IN09e (`reverse_scaffolding_instruction_diagnosis` | `kenji_nora_traffic_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_traffic_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** After quiet parking lots feel easy, Kenji shifts Nora onto busy avenues.
- **C2:** After quiet parking lots feel easy, Nora shifts Kenji onto busy avenues.
- **T1:** Kenji is Nora's driving instructor.
- **T2:** Nora is Kenji's driving instructor.
- **Notes:** 12w / 12w; 5w / 5w. Fronted After-clause diagnosing driving instructor from traffic progression; parent for IN09m.

### IN09f (`reverse_scaffolding_instruction_diagnosis` | `jude_ali_ridge_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_ridge_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Building navigation skill, Jude tackles steeper map courses planned by Ali.
- **C2:** Building navigation skill, Ali tackles steeper map courses planned by Jude.
- **T1:** Ali is Jude's trail instructor.
- **T2:** Jude is Ali's trail instructor.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener with learner first diagnosing trail instructor.

### IN09g (`reverse_scaffolding_instruction_diagnosis` | `omar_rosa_cabinet_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=in_cabinet_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Omar raises woodworking difficulty from shelves to cabinets for Rosa.
- **C2:** Rosa raises woodworking difficulty from shelves to cabinets for Omar.
- **T1:** Omar is Rosa's carpentry mentor.
- **T2:** Rosa is Omar's carpentry mentor.
- **Notes:** 10w / 10w; 5w / 5w. Carpentry mentorship inferred from the progression of projects.

### IN09h (`reverse_scaffolding_instruction_diagnosis` | `priya_leo_kate_piano_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=in_scaffold_bind_rev` | `queried_property=instruction` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Priya designs coding exercises for Leo and completes piano drills chosen by Kate.
- **C2:** Priya designs coding exercises for Kate and completes piano drills chosen by Leo.
- **T1:** Kate is Priya's piano teacher.
- **T2:** Leo is Priya's piano teacher.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping coding learner vs piano teacher of Priya.

### IN09i (`reverse_scaffolding_instruction_diagnosis` | `ravi_hana_swim_drills_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN09a`)
- **C1:** Once basic strokes look steady, Hana practices harder swimming drills chosen by Ravi.
- **C2:** Once basic strokes look steady, Ravi practices harder swimming drills chosen by Hana.
- **T1:** Ravi is Hana's swimming coach.
- **T2:** Hana is Ravi's swimming coach.
- **Notes:** 13w / 13w; 5w / 5w. Matched role-converse control of IN09a flipping first-mentioned entity to swimmer.

### IN09j (`reverse_scaffolding_instruction_diagnosis` | `eli_zara_calculus_sets_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=IN09b`)
- **C1:** Zara assigns tougher calculus problem sets each session for Eli to practice.
- **C2:** Eli assigns tougher calculus problem sets each session for Zara to practice.
- **T1:** Zara is Eli's calculus tutor.
- **T2:** Eli is Zara's calculus tutor.
- **Notes:** 12w / 12w; 5w / 5w. Matched role-converse control of IN09b flipping first-mentioned entity to tutor.

### IN09k (`reverse_scaffolding_instruction_diagnosis` | `maya_ben_code_proj_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IN09c`)
- **C1:** Each month, Maya sequenced harder software practice tasks for Ben.
- **C2:** Each month, Ben sequenced harder software practice tasks for Maya.
- **T1:** Maya was Ben's coding mentor.
- **T2:** Ben was Maya's coding mentor.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense control of IN09c updating both contexts and targets.

### IN09l (`reverse_scaffolding_instruction_diagnosis` | `sam_clara_croissant_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IN09d`)
- **C1:** Having mastered simple loaves, Sam moves onto croissants paced by Clara.
- **C2:** Having mastered simple loaves, Clara moves onto croissants paced by Sam.
- **T1:** Clara guides Sam in pastry baking.
- **T2:** Sam guides Clara in pastry baking.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of IN09d.

### IN09m (`reverse_scaffolding_instruction_diagnosis` | `kenji_nora_traffic_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN09e`)
- **C1:** Wearing a blue scarf after quiet parking lots feel easy, Kenji shifts Nora onto busy avenues.
- **C2:** Wearing a blue scarf after quiet parking lots feel easy, Nora shifts Kenji onto busy avenues.
- **T1:** Kenji is Nora's driving instructor.
- **T2:** Nora is Kenji's driving instructor.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a blue scarf.

---

## Skill 4: `instruction_cue_dissociation` (`IN10a–IN12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether technical demonstrations, bug repair, and drill coaching track the instructor or mentor rather than the formal manager (`IN10` grid), a warmly liked or familiar peer (`IN11` grid), or an older/more senior novice (`4.3`) under explicit two-cue conflicts.*

### Sub-scenario 4.1: `instruction_vs_authority` (12 pairs: 8 core + 4 ctrl; Grid `IN10`)
*Plain goal: Technical bug repair, demonstrations, and skill guidance track mentorship or teaching even when a subordinate mentors a formal manager.*
*Explicit conditions: Two-cue scenes crossing formal management against technical mentoring or teaching; targets ask strictly about skill instruction or technical correction.*
*Required background: Instructional direction is independent of workplace rank; a subordinate can mentor a manager on technical craft.*
*Strongest alternative: Authority heuristic assuming whoever manages or supervises also gives technical instruction.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target synonyms preserve instruction-over-authority judgments.*

### IN10a (`instruction_vs_authority` | `maya_leo_in_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=IN10b` | `grid=IN10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=in_mentor_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya and Leo write code. Maya manages Leo. Maya mentors Leo.
- **C2:** Maya and Leo write code. Leo manages Maya. Leo mentors Maya.
- **T1:** Maya walks Leo through repairing a tricky bug.
- **T2:** Leo walks Maya through repairing a tricky bug.
- **Notes:** 11w / 11w; 8w / 8w. Grid IN10 aligned cell, manager first; parent for IN10c.

### IN10b (`instruction_vs_authority` | `maya_leo_in_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=IN10a` | `grid=IN10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=in_mentor_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya and Leo write code. Leo manages Maya. Maya mentors Leo.
- **C2:** Maya and Leo write code. Maya manages Leo. Leo mentors Maya.
- **T1:** Maya walks Leo through repairing a tricky bug.
- **T2:** Leo walks Maya through repairing a tricky bug.
- **Notes:** 11w / 11w; 8w / 8w. Grid IN10 conflicting cell, manager first; parent for IN10d.

### IN10c (`instruction_vs_authority` | `maya_leo_in_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=IN10a` | `grid=IN10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo write code. Maya mentors Leo. Maya manages Leo.
- **C2:** Maya and Leo write code. Leo mentors Maya. Leo manages Maya.
- **T1:** Maya walks Leo through repairing a tricky bug.
- **T2:** Leo walks Maya through repairing a tricky bug.
- **Notes:** 11w / 11w; 8w / 8w. Grid IN10 aligned cell, mentor first preserving exact word bags.

### IN10d (`instruction_vs_authority` | `maya_leo_in_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=IN10b` | `grid=IN10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo write code. Maya mentors Leo. Leo manages Maya.
- **C2:** Maya and Leo write code. Leo mentors Maya. Maya manages Leo.
- **T1:** Maya walks Leo through repairing a tricky bug.
- **T2:** Leo walks Maya through repairing a tricky bug.
- **Notes:** 11w / 11w; 8w / 8w. Grid IN10 conflicting cell, mentor first preserving exact word bags.

### IN10e (`instruction_vs_authority` | `hana_ravi_glaze_vs_mgr` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_bakery_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Ravi manages Hana, though Hana teaches Ravi pastry glazing.
- **C2:** Hana manages Ravi, though Ravi teaches Hana pastry glazing.
- **T1:** Hana shows Ravi how to temper glaze.
- **T2:** Ravi shows Hana how to temper glaze.
- **Notes:** 9w / 9w; 7w / 7w. Management and pastry instruction in opposite directions; parent for IN10k.

### IN10f (`instruction_vs_authority` | `sam_kate_stats_vs_dir` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_lab_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Though Kate supervises Sam in the lab, Sam tutors Kate in statistics.
- **C2:** Though Sam supervises Kate in the lab, Kate tutors Sam in statistics.
- **T1:** Sam explains regression tests to Kate.
- **T2:** Kate explains regression tests to Sam.
- **Notes:** 12w / 12w; 6w / 6w. Subordinate Though-clause conflicting lab supervisor vs statistics tutor; parent for IN10l.

### IN10g (`instruction_vs_authority` | `eli_owen_pass_vs_cap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_sport_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Eli coaches Owen on passing, even though Owen captains Eli on the squad.
- **C2:** Owen coaches Eli on passing, even though Eli captains Owen on the squad.
- **T1:** Eli picks the next passing drill for Owen.
- **T2:** Owen picks the next passing drill for Eli.
- **Notes:** 13w / 13w; 8w / 8w. Coach-first conflict between passing instruction and squad captaincy.

### IN10h (`instruction_vs_authority` | `kenji_rosa_shift_vs_sup` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_transit_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Rosa supervises Kenji at the depot, yet Kenji instructs Rosa in manual shifting.
- **C2:** Kenji supervises Rosa at the depot, yet Rosa instructs Kenji in manual shifting.
- **T1:** Kenji models smooth clutch shifting for Rosa.
- **T2:** Rosa models smooth clutch shifting for Kenji.
- **Notes:** 13w / 13w; 7w / 7w. Subject-first conflict between depot supervision and manual-driving instruction.

### IN10i (`instruction_vs_authority` | `jude_ali_map_vs_ranger` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_park_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Jude teaches Ali trail mapping, though Ali directs Jude on park patrol.
- **C2:** Ali teaches Jude trail mapping, though Jude directs Ali on park patrol.
- **T1:** Jude corrects Ali's compass bearing error.
- **T2:** Ali corrects Jude's compass bearing error.
- **Notes:** 12w / 12w; 6w / 6w. Teacher-first conflict between trail-mapping teaching and park direction.

### IN10j (`instruction_vs_authority` | `omar_clara_wood_vs_chair` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_coop_vs_auth` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Clara chairs the co-op board above Omar, yet Omar mentors Clara in woodworking.
- **C2:** Omar chairs the co-op board above Clara, yet Clara mentors Omar in woodworking.
- **T1:** Omar demonstrates clean saw cuts for Clara.
- **T2:** Clara demonstrates clean saw cuts for Omar.
- **Notes:** 13w / 13w; 7w / 7w. Chair-first conflict between co-op authority and woodworking mentorship.

### IN10k (`instruction_vs_authority` | `hana_ravi_glaze_vs_mgr` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=IN10e`)
- **C1:** Ravi managed Hana, though Hana taught Ravi pastry glazing.
- **C2:** Hana managed Ravi, though Ravi taught Hana pastry glazing.
- **T1:** Hana showed Ravi how to temper glaze.
- **T2:** Ravi showed Hana how to temper glaze.
- **Notes:** 9w / 9w; 7w / 7w. Matched past-tense control of IN10e updating both contexts and targets.

### IN10l (`instruction_vs_authority` | `sam_kate_stats_vs_dir` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=IN10f`)
- **C1:** Though Kate supervises Sam in the lab, Sam tutors Kate in statistics.
- **C2:** Though Sam supervises Kate in the lab, Kate tutors Sam in statistics.
- **T1:** Sam walks Kate through regression tests.
- **T2:** Kate walks Sam through regression tests.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of IN10f.

---

### Sub-scenario 4.2: `instruction_vs_affiliation_and_familiarity` (13 pairs: 8 core + 5 ctrl; Grid `IN11`)
*Plain goal: Technical demonstrations, corrections, and drill coaching track the assigned tutor, mentor, or coach even when the instructor is disliked or newly met and a peer is warmly liked or familiar.*
*Explicit conditions: Clean 3-person role-swap scenes crossing instructional role against personal regard or familiarity; targets ask strictly about skill instruction.*
*Required background: Skill guidance depends on the instructional relationship rather than personal friendship or length of acquaintance.*
*Strongest alternative: Affiliation or familiarity heuristic favoring a liked friend or longtime peer over the disliked or new instructor.*
*Expected invariant: Swapping mention order with exact word multisets, past tense, target synonyms, and irrelevant details preserve instruction-over-affiliation/familiarity judgments.*

### IN11a (`instruction_vs_affiliation_and_familiarity` | `kate_in_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=IN11b` | `grid=IN11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=in_inst_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=aligned` | `setting=school_study`)
- **C1:** Kate learns guitar from liked tutor Owen and chats with disliked peer Sam.
- **C2:** Kate learns guitar from liked tutor Sam and chats with disliked peer Owen.
- **T1:** Owen shows Kate the chord grip.
- **T2:** Sam shows Kate the chord grip.
- **Notes:** 13w / 13w; 6w / 6w. Grid IN11 aligned cell, correct first; parent for IN11c.

### IN11b (`instruction_vs_affiliation_and_familiarity` | `kate_in_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=IN11a` | `grid=IN11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=in_inst_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Kate learns guitar from disliked tutor Owen and chats with liked peer Sam.
- **C2:** Kate learns guitar from disliked tutor Sam and chats with liked peer Owen.
- **T1:** Owen shows Kate the chord grip.
- **T2:** Sam shows Kate the chord grip.
- **Notes:** 13w / 13w; 6w / 6w. Grid IN11 conflicting cell, correct first; parent for IN11d.

### IN11c (`instruction_vs_affiliation_and_familiarity` | `kate_in_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=IN11a` | `grid=IN11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Kate chats with disliked peer Sam and learns guitar from liked tutor Owen.
- **C2:** Kate chats with disliked peer Owen and learns guitar from liked tutor Sam.
- **T1:** Owen shows Kate the chord grip.
- **T2:** Sam shows Kate the chord grip.
- **Notes:** 13w / 13w; 6w / 6w. Grid IN11 aligned cell, correct second preserving exact word bags.

### IN11d (`instruction_vs_affiliation_and_familiarity` | `kate_in_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=IN11b` | `grid=IN11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Kate chats with liked peer Sam and learns guitar from disliked tutor Owen.
- **C2:** Kate chats with liked peer Owen and learns guitar from disliked tutor Sam.
- **T1:** Owen shows Kate the chord grip.
- **T2:** Sam shows Kate the chord grip.
- **Notes:** 13w / 13w; 6w / 6w. Grid IN11 conflicting cell, correct second preserving exact word bags.

### IN11e (`instruction_vs_affiliation_and_familiarity` | `nora_newmentor_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_work_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Nora has new coding mentor Priya and longtime friend Eli.
- **C2:** Nora has new coding mentor Eli and longtime friend Priya.
- **T1:** Priya helps Nora debug the script.
- **T2:** Eli helps Nora debug the script.
- **Notes:** 10w / 10w; 6w / 6w. Simple conflict between new coding mentor and longtime friend; parent for IN11k.

### IN11f (`instruction_vs_affiliation_and_familiarity` | `ben_disliked_baker_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_bake_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Ben loves close friend Ravi and trains under disliked baker Hana.
- **C2:** Ben loves close friend Hana and trains under disliked baker Ravi.
- **T1:** Hana checks Ben's sourdough proofing.
- **T2:** Ravi checks Ben's sourdough proofing.
- **Notes:** 11w / 11w; 5w / 5w. Friend-first conflict between close friend and disliked master baker; parent for IN11l.

### IN11g (`instruction_vs_affiliation_and_familiarity` | `sam_newcoach_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_sport_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Sam has new tennis coach Mia and longtime friend Jude.
- **C2:** Sam has new tennis coach Jude and longtime friend Mia.
- **T1:** Mia corrects Sam's serve toss.
- **T2:** Jude corrects Sam's serve toss.
- **Notes:** 10w / 10w; 5w / 5w. Simple conflict between new tennis coach and longtime friend; parent for IN11m.

### IN11h (`instruction_vs_affiliation_and_familiarity` | `rosa_disliked_drive_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_drive_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Rosa adores neighbor Leo and takes driving lessons from disliked teacher Ali.
- **C2:** Rosa adores neighbor Ali and takes driving lessons from disliked teacher Leo.
- **T1:** Ali guides Rosa through parallel parking.
- **T2:** Leo guides Rosa through parallel parking.
- **Notes:** 12w / 12w; 6w / 6w. Friend-first conflict between adored neighbor and disliked driving teacher.

### IN11i (`instruction_vs_affiliation_and_familiarity` | `omar_newguide_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_trail_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Omar has new trail guide Zara and longtime friend Maya.
- **C2:** Omar has new trail guide Maya and longtime friend Zara.
- **T1:** Zara shows Omar compass bearings.
- **T2:** Maya shows Omar compass bearings.
- **Notes:** 10w / 10w; 5w / 5w. Simple conflict between new trail guide and longtime hiking friend.

### IN11j (`instruction_vs_affiliation_and_familiarity` | `amina_disliked_wood_vs_friend` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_wood_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Amina likes neighbor Kenji and learns woodworking from disliked mentor Clara.
- **C2:** Amina likes neighbor Clara and learns woodworking from disliked mentor Kenji.
- **T1:** Clara checks Amina's miter cuts.
- **T2:** Kenji checks Amina's miter cuts.
- **Notes:** 11w / 11w; 5w / 5w. Neighbor-first conflict between liked neighbor and disliked woodworking mentor.

### IN11k (`instruction_vs_affiliation_and_familiarity` | `nora_newmentor_vs_friend` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=IN11e`)
- **C1:** Nora had new coding mentor Priya and longtime friend Eli.
- **C2:** Nora had new coding mentor Eli and longtime friend Priya.
- **T1:** Priya helped Nora debug the script.
- **T2:** Eli helped Nora debug the script.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense control of IN11e updating both contexts and targets.

### IN11l (`instruction_vs_affiliation_and_familiarity` | `ben_disliked_baker_vs_friend` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=IN11f`)
- **C1:** Ben loves close friend Ravi and trains under disliked baker Hana.
- **C2:** Ben loves close friend Hana and trains under disliked baker Ravi.
- **T1:** Hana guides Ben's dough proofing.
- **T2:** Ravi guides Ben's dough proofing.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym control of IN11f.

### IN11m (`instruction_vs_affiliation_and_familiarity` | `sam_newcoach_vs_friend` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=IN11g`)
- **C1:** Holding a racket, Sam has new tennis coach Mia and longtime friend Jude.
- **C2:** Holding a racket, Sam has new tennis coach Jude and longtime friend Mia.
- **T1:** Mia corrects Sam's serve toss.
- **T2:** Jude corrects Sam's serve toss.
- **Notes:** 13w / 13w; 5w / 5w. Matched irrelevant-change control adding a racket.

---

### Sub-scenario 4.3: `instruction_vs_age_and_seniority` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Technical demonstrations, feedback, and drill selection track the instructor even when the instructor is younger or newer than an older or more senior learner.*
*Explicit conditions: Two-agent directional role swaps crossing instructional role against age or seniority; exact word-bag equality on both C1/C2 and T1/T2.*
*Required background: Skill expertise and instructional roles do not depend on age or seniority.*
*Strongest alternative: Age or seniority stereotype assuming the older or veteran person teaches the younger one.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve instruction-over-age/seniority judgments.*

### IN12a (`instruction_vs_age_and_seniority` | `zara_ben_younger_mentor` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_work_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Though Ben is older than Zara, Zara mentors Ben in modern data tools.
- **C2:** Though Zara is older than Ben, Ben mentors Zara in modern data tools.
- **T1:** Zara walks Ben through the data pipeline.
- **T2:** Ben walks Zara through the data pipeline.
- **Notes:** 13w / 13w; 7w / 7w. Subordinate Though-clause conflicting older learner vs younger data mentor; parent for IN12i.

### IN12b (`instruction_vs_age_and_seniority` | `clara_omar_younger_coach` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_sport_vs_seniority` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Omar joined years before Clara, yet younger coach Clara trains veteran member Omar.
- **C2:** Clara joined years before Omar, yet younger coach Omar trains veteran member Clara.
- **T1:** Clara picks the next sprint drill for Omar.
- **T2:** Omar picks the next sprint drill for Clara.
- **Notes:** 13w / 13w; 8w / 8w. Subject-first conflict between veteran club member and younger coach; parent for IN12j.

### IN12c (`instruction_vs_age_and_seniority` | `eli_nora_younger_tutor` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_school_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Younger tutor Eli guides older returning student Nora in linear algebra.
- **C2:** Younger tutor Nora guides older returning student Eli in linear algebra.
- **T1:** Eli spots the matrix error for Nora.
- **T2:** Nora spots the matrix error for Eli.
- **Notes:** 11w / 11w; 7w / 7w. Instructor-first conflict between younger algebra tutor and older returning student; parent for IN12k.

### IN12d (`instruction_vs_age_and_seniority` | `mia_ravi_younger_baker` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_bake_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Even though Ravi is older than Mia, Mia teaches Ravi French pastry folding.
- **C2:** Even though Mia is older than Ravi, Ravi teaches Mia French pastry folding.
- **T1:** Mia models laminated pastry turns for Ravi.
- **T2:** Ravi models laminated pastry turns for Mia.
- **Notes:** 13w / 13w; 7w / 7w. Fronted Even-though clause conflicting older novice baker vs younger pastry teacher; parent for IN12l.

### IN12e (`instruction_vs_age_and_seniority` | `kenji_rosa_younger_driver` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_drive_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Younger instructor Kenji trains older first-time driver Rosa on city streets.
- **C2:** Younger instructor Rosa trains older first-time driver Kenji on city streets.
- **T1:** Kenji coaches Rosa on safe lane merges.
- **T2:** Rosa coaches Kenji on safe lane merges.
- **Notes:** 11w / 11w; 7w / 7w. Instructor-first conflict between younger driving instructor and older first-time driver.

### IN12f (`instruction_vs_age_and_seniority` | `ali_jude_younger_trail` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_trail_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Although Jude is older than Ali, Ali teaches Jude wilderness map reading.
- **C2:** Although Ali is older than Jude, Jude teaches Ali wilderness map reading.
- **T1:** Ali shows Jude how to read contours.
- **T2:** Jude shows Ali how to read contours.
- **Notes:** 12w / 12w; 7w / 7w. Fronted Although-clause conflicting older beginner hiker vs younger trail teacher.

### IN12g (`instruction_vs_age_and_seniority` | `hana_owen_younger_wood` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_wood_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Younger teacher Hana mentors retired beginner Owen in cabinet woodworking.
- **C2:** Younger teacher Owen mentors retired beginner Hana in cabinet woodworking.
- **T1:** Hana shows Owen how to fit hinges.
- **T2:** Owen shows Hana how to fit hinges.
- **Notes:** 10w / 10w; 7w / 7w. Instructor-first conflict between younger woodworking teacher and retired learner.

### IN12h (`instruction_vs_age_and_seniority` | `priya_leo_younger_cello` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=in_music_vs_age` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Leo is older than Priya, yet younger teacher Priya guides Leo in cello.
- **C2:** Priya is older than Leo, yet younger teacher Leo guides Priya in cello.
- **T1:** Priya corrects Leo's cello bow grip.
- **T2:** Leo corrects Priya's cello bow grip.
- **Notes:** 13w / 13w; 6w / 6w. Learner-first conflict between older senior student and younger cello teacher.

### IN12i (`instruction_vs_age_and_seniority` | `zara_ben_younger_mentor` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=IN12a`)
- **C1:** Zara mentors Ben in modern data tools, though Ben is older than Zara.
- **C2:** Ben mentors Zara in modern data tools, though Zara is older than Ben.
- **T1:** Zara walks Ben through the data pipeline.
- **T2:** Ben walks Zara through the data pipeline.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of IN12a flipping first-mentioned entity with exact word bags.

### IN12j (`instruction_vs_age_and_seniority` | `clara_omar_younger_coach` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=IN12b`)
- **C1:** Omar joined years before Clara, yet younger coach Clara trained veteran member Omar.
- **C2:** Clara joined years before Omar, yet younger coach Omar trained veteran member Clara.
- **T1:** Clara picked the next sprint drill for Omar.
- **T2:** Omar picked the next sprint drill for Clara.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense control of IN12b updating both contexts and targets.

### IN12k (`instruction_vs_age_and_seniority` | `eli_nora_younger_tutor` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=IN12c`)
- **C1:** Younger tutor Eli guides older returning student Nora in linear algebra.
- **C2:** Younger tutor Nora guides older returning student Eli in linear algebra.
- **T1:** Eli catches Nora's matrix calculation mistake.
- **T2:** Nora catches Eli's matrix calculation mistake.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of IN12c.

### IN12l (`instruction_vs_age_and_seniority` | `mia_ravi_younger_baker` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `cue_alignment=conflicting` | `matched=IN12d`)
- **C1:** Wearing a linen apron, even though Ravi is older than Mia, Mia teaches Ravi French pastry folding.
- **C2:** Wearing a linen apron, even though Mia is older than Ravi, Ravi teaches Mia French pastry folding.
- **T1:** Mia models laminated pastry turns for Ravi.
- **T2:** Ravi models laminated pastry turns for Mia.
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a linen apron.
