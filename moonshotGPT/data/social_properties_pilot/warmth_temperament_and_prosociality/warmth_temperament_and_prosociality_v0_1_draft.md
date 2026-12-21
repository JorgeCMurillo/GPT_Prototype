# Warmth, temperament, and prosociality family draft — v0.1 (148 pairs: 96 core + 52 matched controls; 2 grids)

Design draft for `warmth_temperament_and_prosociality`, Family 2 of 4 planned families in `social_properties_pilot`.

- **Weighting:** `category (social_properties) -> family (warmth_temperament_and_prosociality) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step dispositional expectations covering low-stakes affective warmth vs. aloofness and friendliness vs. hostility (Skill 1), interpersonal patience and forgiveness under slowness, clumsiness, or remorse (Skill 2), voluntary costly sharing and helping with real personal cost (Skill 3), and two-cue dissociations separating warmth from costly generosity (`WP10` grid), voluntary from obligated giving (`WP11` grid), and temperament from warmth or provoked one-off anger (Skill 4). All pairs are tagged `inference_strength=expected`; includes selective `context_voice=passive` controls on natural transitive action clauses.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `warmth_and_friendliness` | `warmth_and_aloofness`, `friendliness_and_hostility`, `reverse_warmth_and_friendliness_diagnosis` | Drafted | `WP01a–WP03l` | 37 (24 core + 13 ctrl) |
| `patience_and_forgiveness` | `patience_with_others`, `forgiveness_and_grudges`, `reverse_patience_and_forgiveness_diagnosis` | Drafted | `WP04a–WP06l` | 37 (24 core + 13 ctrl) |
| `generosity_and_helping` | `generosity_and_sharing`, `costly_helping_and_effort`, `reverse_generosity_and_helping_diagnosis` | Drafted | `WP07a–WP09l` | 37 (24 core + 13 ctrl) |
| `warmth_prosociality_cue_dissociation` | `warmth_vs_costly_generosity`, `voluntary_vs_obligated_giving`, `temperament_vs_warmth_and_grievance` | Drafted | `WP10a–WP12l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`WP01a–WP12l`** | **148 (96 core + 52 ctrl; 2 grids)** |

---

## Skill 1: `warmth_and_friendliness` (`WP01a–WP03l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests affective manner in ordinary low-stakes encounters—separating emotional warmth versus aloofness (`warm`/`welcoming`/`affectionate`/`cordial` vs. `cold`/`aloof`/`distant`/`chilly`) and active friendliness versus antagonism (`friendly`/`kind`/`gentle`/`good-natured` vs. `hostile`/`abrasive`/`harsh`/`mean`)—without friction, grievance, or costly labor.*

### Sub-scenario 1.1: `warmth_and_aloofness` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In ordinary low-stakes contact, warm/welcoming people offer affectionate or cordial greetings while cold/aloof people keep emotional distance without active hostility.*
*Explicit conditions: Zero prior grievance, zero request for costly help, everyday low-stakes encounter.*
*Required background: Affective warmth governs emotional openness and approachability in everyday greetings.*
*Strongest alternative: Introversion or active hostility; excluded by framing brief greetings with chilly distance rather than solitude choice or insults.*
*Expected invariant: Clause order, past tense, target negation, and irrelevant details preserve warmth/aloofness predictions.*

### WP01a (`warmth_and_aloofness` | `maya_new_neighbor` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_neighbor_greet` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP03a` | `setting=household`)
- **C1:** Warm Maya passes a new neighbor standing by the porch.
- **C2:** Cold Maya passes a new neighbor standing by the porch.
- **T1:** Maya offers a bright smile.
- **T2:** Maya walks past blankly.
- **Notes:** 10w / 10w; 5w / 4w. Greeting new neighbor on porch; forward match for WP03a and parent for WP01i.

### WP01b (`warmth_and_aloofness` | `leo_nora_new_clerk` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_new_clerk` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Leo is welcoming and Nora is aloof as a new clerk arrives Monday.
- **C2:** Nora is welcoming and Leo is aloof as a new clerk arrives Monday.
- **T1:** Leo greets the clerk warmly.
- **T2:** Nora greets the clerk warmly.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control welcoming new clerk; parent for WP01j.

### WP01c (`warmth_and_aloofness` | `hana_florist_hello` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_florist_greet` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Cordial Hana enters the corner cafe as the barista waves happily.
- **C2:** Chilly Hana enters the corner cafe as the barista waves happily.
- **T1:** Hana waves back cheerfully.
- **T2:** Hana gives a stiff nod.
- **Notes:** 11w / 11w; 4w / 5w. Responding to barista wave at cafe; parent for WP01k.

### WP01d (`warmth_and_aloofness` | `sam_nervous_classmate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_quiz_seat` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Sam is warm. He sits beside a nervous classmate before a quiz.
- **C2:** Sam is distant. He sits beside a nervous classmate before a quiz.
- **T1:** Sam greets him with reassuring ease.
- **T2:** Sam stares ahead without speaking.
- **Notes:** 12w / 12w; 6w / 5w. Low-stakes warmth beside nervous classmate; parent for WP01l.

### WP01e (`warmth_and_aloofness` | `omar_ferry_deck` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_ferry_wave` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Affectionate Omar spots an old school friend across the ferry deck.
- **C2:** Aloof Omar spots an old school friend across the ferry deck.
- **T1:** Omar hugs his friend warmly.
- **T2:** Omar nods from ten feet away.
- **Notes:** 11w / 11w; 5w / 6w. Spotting old friend on ferry deck.

### WP01f (`warmth_and_aloofness` | `priya_post_match` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_match_shake` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Welcoming Priya walks up to shake hands after a close match.
- **C2:** Cold Priya walks up to shake hands after a close match.
- **T1:** Priya offers a broad smile.
- **T2:** Priya barely glances up.
- **Notes:** 11w / 11w; 5w / 4w. Post-match handshake manner.

### WP01g (`warmth_and_aloofness` | `jude_trail_pass` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_trail_nod` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Cordial Jude passes fellow hikers resting on a sunny park path.
- **C2:** Distant Jude passes fellow hikers resting on a sunny park path.
- **T1:** Jude calls out a cheery greeting.
- **T2:** Jude hikes past in icy silence.
- **Notes:** 11w / 11w; 6w / 6w. Passing fellow hikers on park path.

### WP01h (`warmth_and_aloofness` | `rosa_visiting_cousin` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_cousin_door` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Rosa is affectionate. Her young cousin steps off the evening train.
- **C2:** Rosa is chilly. Her young cousin steps off the evening train.
- **T1:** Rosa wraps her cousin in hugs.
- **T2:** Rosa gives a brief cool nod.
- **Notes:** 11w / 11w; 6w / 6w. Greeting arriving cousin off evening train.

### WP01i (`warmth_and_aloofness` | `maya_new_neighbor` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP01a`)
- **C1:** Warm Maya passed a new neighbor standing by the porch.
- **C2:** Cold Maya passed a new neighbor standing by the porch.
- **T1:** Maya offered a bright smile.
- **T2:** Maya walked past blankly.
- **Notes:** 10w / 10w; 5w / 4w. Matched past-tense control of WP01a updating both contexts and targets.

### WP01j (`warmth_and_aloofness` | `leo_nora_new_clerk` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP01b`)
- **C1:** Nora is aloof and Leo is welcoming as a new clerk arrives Monday.
- **C2:** Leo is aloof and Nora is welcoming as a new clerk arrives Monday.
- **T1:** Leo greets the clerk warmly.
- **T2:** Nora greets the clerk warmly.
- **Notes:** 13w / 13w; 5w / 5w. Matched mention-order control of WP01b preserving exact word bags.

### WP01k (`warmth_and_aloofness` | `hana_florist_hello` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=WP01c`)
- **C1:** Cordial Hana enters the corner cafe as the barista waves happily.
- **C2:** Chilly Hana enters the corner cafe as the barista waves happily.
- **T1:** Hana does not give a stiff nod.
- **T2:** Hana does not wave back cheerfully.
- **Notes:** 11w / 11w; 7w / 6w. Matched negated-target control with zero negation words in either context.

### WP01l (`warmth_and_aloofness` | `sam_nervous_classmate` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP01d`)
- **C1:** Carrying a blue notebook, Sam is warm beside a nervous classmate.
- **C2:** Carrying a blue notebook, Sam is distant beside a nervous classmate.
- **T1:** Sam greets him with reassuring ease.
- **T2:** Sam stares ahead without speaking.
- **Notes:** 11w / 11w; 6w / 5w. Matched irrelevant-change control adding a blue notebook.

---

### Sub-scenario 1.2: `friendliness_and_hostility` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In ordinary encounters with zero prior provocation, friendly/kind people respond with goodwill while hostile/abrasive people respond with antagonism or spite.*
*Explicit conditions: Neutral low-stakes moment, no prior insult or conflict, active positive vs. antagonistic behavioral targets.*
*Required background: Friendliness and hostility govern active goodwill versus active antagonism independently of aloofness.*
*Strongest alternative: Justified anger at a provocation; excluded by making the other person's action innocent or polite.*
*Expected invariant: Clause order, past tense, target synonyms, and irrelevant details preserve friendliness/hostility predictions.*

### WP02a (`friendliness_and_hostility` | `ravi_lost_tourist` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_tourist_dir` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP03b` | `setting=street_transit`)
- **C1:** Friendly Ravi hears a lost tourist ask directions at the bus stop.
- **C2:** Hostile Ravi hears a lost tourist ask directions at the bus stop.
- **T1:** Ravi points the route out kindly.
- **T2:** Ravi snaps at them to leave.
- **Notes:** 12w / 12w; 6w / 6w. Tourist asking directions; forward match for WP03b and parent for WP02i.

### WP02b (`friendliness_and_hostility` | `clara_tennis_beginner` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_court_begin` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Clara is gentle. A beginner misses easy shots on the next court.
- **C2:** Clara is harsh. A beginner misses easy shots on the next court.
- **T1:** Clara gives an encouraging wave.
- **T2:** Clara scowls and mocks their swing.
- **Notes:** 12w / 12w; 5w / 6w. Beginner missing easy tennis shots; parent for WP02j.

### WP02c (`friendliness_and_hostility` | `ben_bookshop_reach` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_book_reach` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kind Ben reaches for the same paperback as another shopper.
- **C2:** Abrasive Ben reaches for the same paperback as another shopper.
- **T1:** Ben chuckles and speaks pleasantly.
- **T2:** Ben glares and barks sharply.
- **Notes:** 10w / 10w; 5w / 5w. Two shoppers reaching for same paperback; parent for WP02k.

### WP02d (`friendliness_and_hostility` | `zara_neighbor_puppy` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_porch_puppy` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Good-natured Zara watches a neighbor puppy trot onto her front porch.
- **C2:** Mean Zara watches a neighbor puppy trot onto her front porch.
- **T1:** Zara pats the playful pup softly.
- **T2:** Zara shoos the pup away yelling.
- **Notes:** 11w / 11w; 6w / 6w. Neighbor puppy visiting front porch; parent for WP02l.

### WP02e (`friendliness_and_hostility` | `eli_rough_idea` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_brainstorm_tone` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Friendly Eli hears a junior teammate float a rough idea.
- **C2:** Hostile Eli hears a junior teammate float a rough idea.
- **T1:** Eli replies with encouraging words.
- **T2:** Eli belittles the idea harshly.
- **Notes:** 10w / 10w; 5w / 5w. Junior teammate pitching rough idea.

### WP02f (`friendliness_and_hostility` | `mia_chem_room` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_chem_ask` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Mia is kind. A new transfer student asks where room four is.
- **C2:** Mia is harsh. A new transfer student asks where room four is.
- **T1:** Mia answers with bright cheer.
- **T2:** Mia sneers and walks off.
- **Notes:** 12w / 12w; 5w / 5w. New student asking classroom location.

### WP02g (`friendliness_and_hostility` | `kenji_camp_morning` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_camp_hello` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Good-natured Kenji hears a nearby camper shout cheerful morning greetings.
- **C2:** Hostile Kenji hears a nearby camper shout cheerful morning greetings.
- **T1:** Kenji calls back warmly across camp.
- **T2:** Kenji tells them to shut up.
- **Notes:** 10w / 10w; 6w / 6w. Camper greeting across campground.

### WP02h (`friendliness_and_hostility` | `amina_kate_barista_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_barista_taste` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Amina is friendly and Kate is abrasive when a barista asks feedback.
- **C2:** Kate is friendly and Amina is abrasive when a barista asks feedback.
- **T1:** Amina offers a cheerful compliment.
- **T2:** Kate offers a cheerful compliment.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control answering barista feedback.

### WP02i (`friendliness_and_hostility` | `ravi_lost_tourist` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP02a`)
- **C1:** Friendly Ravi heard a lost tourist ask directions at the bus stop.
- **C2:** Hostile Ravi heard a lost tourist ask directions at the bus stop.
- **T1:** Ravi pointed the route out kindly.
- **T2:** Ravi snapped at them to leave.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of WP02a updating both contexts and targets.

### WP02j (`friendliness_and_hostility` | `clara_tennis_beginner` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=WP02b`)
- **C1:** A beginner misses easy shots on the next court. Clara is gentle.
- **C2:** A beginner misses easy shots on the next court. Clara is harsh.
- **T1:** Clara gives an encouraging wave.
- **T2:** Clara scowls and mocks their swing.
- **Notes:** 12w / 12w; 5w / 6w. Matched clause-order control of WP02b preserving exact word bags.

### WP02k (`friendliness_and_hostility` | `ben_bookshop_reach` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP02c`)
- **C1:** Kind Ben reaches for the same paperback as another shopper.
- **C2:** Abrasive Ben reaches for the same paperback as another shopper.
- **T1:** Ben smiles and chats warmly.
- **T2:** Ben scowls and snaps angrily.
- **Notes:** 10w / 10w; 5w / 5w. Matched target-synonym control of WP02c.

### WP02l (`friendliness_and_hostility` | `zara_neighbor_puppy` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP02d`)
- **C1:** Wearing yellow boots, good-natured Zara watches a neighbor puppy on her porch.
- **C2:** Wearing yellow boots, mean Zara watches a neighbor puppy on her porch.
- **T1:** Zara pats the playful pup softly.
- **T2:** Zara shoos the pup away yelling.
- **Notes:** 12w / 12w; 6w / 6w. Matched irrelevant-change control adding yellow boots.

---

### Sub-scenario 1.3: `reverse_warmth_and_friendliness_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing habitual low-stakes greetings and tone diagnoses warmth/aloofness and friendliness/hostility, including single-cue same-valence cross-trait contrasts against patience.*
*Explicit conditions: Routine everyday manner, varied habitual markers (rarely `"usually"`), zero target trait adjectives in contexts.*
*Required background: Consistent welcoming vs. icy manner reveals warmth; consistent gentle vs. insulting manner reveals friendliness.*
*Strongest alternative: Temporary mood or prior grievance; excluded by habitual framing.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve warmth/friendliness attributions.*

### WP03a (`reverse_warmth_and_friendliness_diagnosis` | `maya_neighbor_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_neighbor_greet` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP01a` | `setting=household`)
- **C1:** Every evening, Maya greets neighbors on the porch with bright smiles.
- **C2:** Every evening, Maya walks past neighbors on the porch expressionless.
- **T1:** Maya is welcoming.
- **T2:** Maya is aloof.
- **Notes:** 11w / 10w; 3w / 3w. Reverse porch greeting match for WP01a; parent for WP03i.

### WP03b (`reverse_warmth_and_friendliness_diagnosis` | `ravi_tourist_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_tourist_dir` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP02a` | `setting=street_transit`)
- **C1:** Whenever lost riders ask routes, Ravi answers gently with encouraging tone.
- **C2:** Whenever lost riders ask routes, Ravi snaps insults and glares darkly.
- **T1:** Ravi is friendly.
- **T2:** Ravi is hostile.
- **Notes:** 11w / 11w; 3w / 3w. Reverse transit directions match for WP02a; parent for WP03j.

### WP03c (`reverse_warmth_and_friendliness_diagnosis` | `eli_morning_office_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_office_morning` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Each morning, Eli routinely greets coworkers by name with easy smiles.
- **C2:** Each morning, Eli routinely passes coworkers wearing a blank stare.
- **T1:** Eli is warm.
- **T2:** Eli is cold.
- **Notes:** 11w / 10w; 3w / 3w. Reverse workplace morning greetings; parent for WP03k.

### WP03d (`reverse_warmth_and_friendliness_diagnosis` | `hana_bakery_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_warm_vs_patient_cafe` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** At the bakery, Hana often chats warmly with every regular customer.
- **C2:** At the bakery, Hana often waits calmly through long slow lines.
- **T1:** Hana is cordial.
- **T2:** Hana is patient.
- **Notes:** 11w / 11w; 3w / 3w. Single-cue same-valence cross-trait (cordial vs patient) at bakery.

### WP03e (`reverse_warmth_and_friendliness_diagnosis` | `nora_trail_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_trail_pass_rev` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On morning hikes, Nora readily offers passing strangers cheerful waves.
- **C2:** On morning hikes, Nora readily keeps her eyes fixed straight ahead.
- **T1:** Nora is affectionate.
- **T2:** Nora is distant.
- **Notes:** 10w / 11w; 3w / 3w. Reverse park trail passing manner; parent for WP03l.

### WP03f (`reverse_warmth_and_friendliness_diagnosis` | `owen_rookie_mock_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_field_tone_rev` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During pickup scrimmages, Owen regularly cheers clumsier rookies on loudly.
- **C2:** During pickup scrimmages, Owen regularly ridicules clumsier rookies with sneers.
- **T1:** Owen is kind.
- **T2:** Owen is abrasive.
- **Notes:** 10w / 10w; 3w / 3w. Reverse scrimmage goodwill vs ridicule.

### WP03g (`reverse_warmth_and_friendliness_diagnosis` | `kate_hall_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_warm_vs_patient_school` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Between classes, Kate often welcomes nervous freshmen with bright laughter.
- **C2:** Between classes, Kate often lets struggling freshmen pause and finish slowly.
- **T1:** Kate is good-natured.
- **T2:** Kate is even-tempered.
- **Notes:** 10w / 11w; 3w / 3w. Single-cue same-valence cross-trait (good-natured vs even-tempered).

### WP03h (`reverse_warmth_and_friendliness_diagnosis` | `leo_dinner_tone_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_family_tone_rev` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Around young swimmers, Leo always speaks softly with reassuring words.
- **C2:** Around young swimmers, Leo always yells insults over tiny splashes.
- **T1:** Leo is gentle.
- **T2:** Leo is harsh.
- **Notes:** 10w / 10w; 3w / 3w. Reverse pool tone around young swimmers.

### WP03i (`reverse_warmth_and_friendliness_diagnosis` | `maya_neighbor_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP03a`)
- **C1:** Every evening, Maya greeted neighbors on the porch with bright smiles.
- **C2:** Every evening, Maya walked past neighbors on the porch expressionless.
- **T1:** Maya was welcoming.
- **T2:** Maya was aloof.
- **Notes:** 11w / 10w; 3w / 3w. Matched past-tense control of WP03a updating both contexts and targets.

### WP03j (`reverse_warmth_and_friendliness_diagnosis` | `ravi_tourist_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=WP03b`)
- **C1:** Ravi answers gently with encouraging tone whenever lost riders ask routes.
- **C2:** Ravi snaps insults and glares darkly whenever lost riders ask routes.
- **T1:** Ravi is friendly.
- **T2:** Ravi is hostile.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of WP03b preserving exact word bags.

### WP03k (`reverse_warmth_and_friendliness_diagnosis` | `eli_morning_office_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP03c`)
- **C1:** Each morning, Eli routinely greets coworkers by name with easy smiles.
- **C2:** Each morning, Eli routinely passes coworkers wearing a blank stare.
- **T1:** Eli is cordial.
- **T2:** Eli is chilly.
- **Notes:** 11w / 10w; 3w / 3w. Matched target-synonym control of WP03c.

### WP03l (`reverse_warmth_and_friendliness_diagnosis` | `nora_trail_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP03e`)
- **C1:** Wearing a green cap, Nora readily offers passing strangers cheerful waves.
- **C2:** Wearing a green cap, Nora readily keeps her eyes fixed ahead.
- **T1:** Nora is affectionate.
- **T2:** Nora is distant.
- **Notes:** 11w / 11w; 3w / 3w. Matched irrelevant-change control adding a green cap.

### WP03m (`reverse_warmth_and_friendliness_diagnosis` | `owen_rookie_mock_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=context_voice` | `context_voice=passive` | `matched=WP03f`)
- **C1:** During pickup scrimmages, clumsier rookies are cheered on loudly by Owen.
- **C2:** During pickup scrimmages, clumsier rookies are ridiculed with sneers by Owen.
- **T1:** Owen is kind.
- **T2:** Owen is abrasive.
- **Notes:** 11w / 11w; 3w / 3w. Matched passive-voice control of WP03f passivizing the cheering/ridiculing clause.

---

## Skill 2: `patience_and_forgiveness` (`WP04a–WP06l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests interpersonal composure toward another person's slowness or repeated mistakes (`patient`/`even-tempered`/`tolerant`/`unhurried` vs. `impatient`/`short-tempered`/`irritable`/`hot-tempered`) and response to unintentional minor harms followed by remorse (`forgiving`/`gracious`/`understanding`/`merciful` vs. `resentful`/`vindictive`/`unforgiving`/`bitter`).*

### Sub-scenario 2.1: `patience_with_others` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When another person moves slowly or needs repeated tries, patient/even-tempered people stay calm while impatient/short-tempered people snap or rush them.*
*Explicit conditions: Slowness or learning error caused by another person (never an inanimate object), no real danger or emergency.*
*Required background: Agreeable patience governs composure under minor interpersonal delays.*
*Strongest alternative: Inanimate task frustration (`emotion_and_appraisal`); kept strictly interpersonal toward another person.*
*Expected invariant: Tense, mention order, target negation, and synonym predicates preserve patience predictions.*

### WP04a (`patience_with_others` | `sam_trainee_repeat` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_trainee_steps` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP06a` | `setting=workplace`)
- **C1:** Patient Sam teaches a new trainee asking the same step twice.
- **C2:** Short-tempered Sam teaches a new trainee asking the same step twice.
- **T1:** Sam explains the step calmly again.
- **T2:** Sam snaps and cuts them off.
- **Notes:** 11w / 11w; 6w / 6w. Repeating steps for trainee; forward match for WP06a and parent for WP04i.

### WP04b (`patience_with_others` | `priya_omar_slow_line` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_change_line` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya is patient and Omar is irritable behind a slow shopper counting coins.
- **C2:** Omar is patient and Priya is irritable behind a slow shopper counting coins.
- **T1:** Priya waits calmly without sighing.
- **T2:** Omar waits calmly without sighing.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control behind slow shopper; parent for WP04j.

### WP04c (`patience_with_others` | `jude_math_tutor` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_math_retry` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Even-tempered Jude coaches a younger pupil missing simple math steps repeatedly.
- **C2:** Impatient Jude coaches a younger pupil missing simple math steps repeatedly.
- **T1:** Jude waits for the pupil to try.
- **T2:** Jude groans and grabs the pencil.
- **Notes:** 11w / 11w; 7w / 6w. Tutoring struggling younger pupil; parent for WP04k.

### WP04d (`patience_with_others` | `amina_shoelaces` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_slow_laces` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Unhurried Amina watches a small child slowly tie tangled shoelaces indoors.
- **C2:** Hot-tempered Amina watches a small child slowly tie tangled shoelaces indoors.
- **T1:** Amina lets the child finish peacefully.
- **T2:** Amina scolds the child for dawdling.
- **Notes:** 11w / 11w; 6w / 6w. Child tying tangled shoelaces slowly; parent for WP04l.

### WP04e (`patience_with_others` | `leo_turnstile_pass` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_gate_fumble` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Leo is tolerant. A commuter ahead fumbles slowly searching for a pass.
- **C2:** Leo is impatient. A commuter ahead fumbles slowly searching for a pass.
- **T1:** Leo stands back quietly unbothered.
- **T2:** Leo taps his foot shouting.
- **Notes:** 12w / 12w; 5w / 5w. Commuter fumbling at subway turnstile.

### WP04f (`patience_with_others` | `zara_rookie_serve` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_serve_delay` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Tolerant Zara plays doubles with a novice taking ages every serve.
- **C2:** Short-tempered Zara plays doubles with a novice taking ages every serve.
- **T1:** Zara stays relaxed between points.
- **T2:** Zara yells at them to hurry.
- **Notes:** 11w / 11w; 5w / 6w. Slow novice partner in doubles match.

### WP04g (`patience_with_others` | `owen_slower_hiker` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_slow_climb` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Owen is unhurried. His hiking buddy pauses often catching breath uphill.
- **C2:** Owen is irritable. His hiking buddy pauses often catching breath uphill.
- **T1:** Owen slows his pace calmly.
- **T2:** Owen complains loudly and storms ahead.
- **Notes:** 11w / 11w; 5w / 6w. Slower hiking buddy pausing uphill.

### WP04h (`patience_with_others` | `clara_rambling_update` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_slow_story` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Even-tempered Clara listens while a regular customer tells a long story.
- **C2:** Hot-tempered Clara listens while a regular customer tells a long story.
- **T1:** Clara lets them finish every detail.
- **T2:** Clara interrupts sharply telling them stop.
- **Notes:** 11w / 11w; 6w / 6w. Winding cafe customer story.

### WP04i (`patience_with_others` | `sam_trainee_repeat` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP04a`)
- **C1:** Patient Sam taught a new trainee asking the same step twice.
- **C2:** Short-tempered Sam taught a new trainee asking the same step twice.
- **T1:** Sam explained the step calmly again.
- **T2:** Sam snapped and cut them off.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of WP04a updating both contexts and targets.

### WP04j (`patience_with_others` | `priya_omar_slow_line` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP04b`)
- **C1:** Omar is irritable and Priya is patient behind a slow shopper counting coins.
- **C2:** Priya is irritable and Omar is patient behind a slow shopper counting coins.
- **T1:** Priya waits calmly without sighing.
- **T2:** Omar waits calmly without sighing.
- **Notes:** 13w / 13w; 5w / 5w. Matched mention-order control of WP04b preserving exact word bags.

### WP04k (`patience_with_others` | `jude_math_tutor` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=WP04c`)
- **C1:** Even-tempered Jude coaches a younger pupil missing simple math steps repeatedly.
- **C2:** Impatient Jude coaches a younger pupil missing simple math steps repeatedly.
- **T1:** Jude does not grab the pencil.
- **T2:** Jude does not wait calmly.
- **Notes:** 11w / 11w; 6w / 5w. Matched negated-target control with zero negation words in either context.

### WP04l (`patience_with_others` | `amina_shoelaces` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=WP04d`)
- **C1:** Unhurried Amina observes a small child slowly tie tangled shoelaces indoors.
- **C2:** Hot-tempered Amina observes a small child slowly tie tangled shoelaces indoors.
- **T1:** Amina lets the child finish peacefully.
- **T2:** Amina scolds the child for dawdling.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate control replacing watches with observes.

---

### Sub-scenario 2.2: `forgiveness_and_grudges` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Following an unintentional minor harm and genuine remorse, forgiving/gracious people let it go while resentful/vindictive people hold grudges or seek payback.*
*Explicit conditions: Accidental low-stakes error plus sincere remorse (varied phrasing, minimal `"apologize"`).*
*Required background: Forgiveness tracks moving past honest mistakes rather than nursing grievances.*
*Strongest alternative: Justified reaction to malicious betrayal; ruled out by accidental framing and sincere regret.*
*Expected invariant: Clause order, past tense, target synonyms, and irrelevant details preserve forgiveness predictions.*

### WP05a (`forgiveness_and_grudges` | `zara_chipped_mug` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_chipped_mug` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP06b` | `setting=household`)
- **C1:** Forgiving Zara hears her roommate say sorry for chipping a mug.
- **C2:** Resentful Zara hears her roommate say sorry for chipping a mug.
- **T1:** Zara lets the accident go.
- **T2:** Zara holds a lasting grudge.
- **Notes:** 11w / 11w; 5w / 5w. Chipped mug with sincere sorry; forward match for WP06b and parent for WP05i.

### WP05b (`forgiveness_and_grudges` | `ben_missed_note` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_missed_note` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Gracious Ben hears a coworker admit forgetting to pass along notes.
- **C2:** Vindictive Ben hears a coworker admit forgetting to pass along notes.
- **T1:** Ben moves past the slip quickly.
- **T2:** Ben plots ways to get even.
- **Notes:** 11w / 11w; 6w / 6w. Forgotten note admitted openly; parent for WP05j.

### WP05c (`forgiveness_and_grudges` | `maya_spilled_notes` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_wet_notes` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Understanding Maya sees her partner feel awful after wetting lab notes.
- **C2:** Unforgiving Maya sees her partner feel awful after wetting lab notes.
- **T1:** Maya accepts the regret smoothly.
- **T2:** Maya keeps bringing it up angrily.
- **Notes:** 11w / 11w; 5w / 6w. Partner feeling awful after spilling water on notes; parent for WP05k.

### WP05d (`forgiveness_and_grudges` | `kenji_bad_pass` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_bad_pass` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Merciful Kenji hears a teammate own up to a wild pass.
- **C2:** Bitter Kenji hears a teammate own up to a wild pass.
- **T1:** Kenji shakes it off immediately.
- **T2:** Kenji sulks about it all season.
- **Notes:** 11w / 11w; 5w / 6w. Teammate owning up to wild pass; parent for WP05l.

### WP05e (`forgiveness_and_grudges` | `nora_bumped_cup` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_bumped_cup` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora is forgiving. A friend expresses regret after bumping her cup.
- **C2:** Nora is resentful. A friend expresses regret after bumping her cup.
- **T1:** Nora laughs it off warmly.
- **T2:** Nora stays cold toward her friend.
- **Notes:** 11w / 11w; 5w / 6w. Friend expressing regret after bumping cup.

### WP05f (`forgiveness_and_grudges` | `ali_scuffed_shoe` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_shoe_scuff` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Gracious Ali hears a rider apologize sincerely for scuffing his shoe.
- **C2:** Unforgiving Ali hears a rider apologize sincerely for scuffing his shoe.
- **T1:** Ali forgives the rider right away.
- **T2:** Ali glares bitterly the whole ride.
- **Notes:** 11w / 11w; 6w / 6w. One of few items using apologize; commuter scuffing shoe.

### WP05g (`forgiveness_and_grudges` | `kate_camp_lantern` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_forgot_lantern` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kate is understanding. Her friend owns up to forgetting the lantern.
- **C2:** Kate is vindictive. Her friend owns up to forgetting the lantern.
- **T1:** Kate drops the blunder easily.
- **T2:** Kate waits to retaliate later.
- **Notes:** 11w / 11w; 5w / 5w. Friend owning up to forgetting camp lantern.

### WP05h (`forgiveness_and_grudges` | `eli_omar_game_piece` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_broken_piece` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Eli is merciful and Omar is bitter after their cousin offers replacements.
- **C2:** Omar is merciful and Eli is bitter after their cousin offers replacements.
- **T1:** Eli accepts the peace offering.
- **T2:** Omar accepts the peace offering.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control accepting cousin's replacement offer.

### WP05i (`forgiveness_and_grudges` | `zara_chipped_mug` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP05a`)
- **C1:** Forgiving Zara heard her roommate say sorry for chipping a mug.
- **C2:** Resentful Zara heard her roommate say sorry for chipping a mug.
- **T1:** Zara let the accident go.
- **T2:** Zara held a lasting grudge.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense control of WP05a updating both contexts and targets.

### WP05j (`forgiveness_and_grudges` | `ben_missed_note` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP05b`)
- **C1:** Gracious Ben hears a coworker admit forgetting to pass along notes.
- **C2:** Vindictive Ben hears a coworker admit forgetting to pass along notes.
- **T1:** Ben brushes off the mistake quickly.
- **T2:** Ben looks for chances to retaliate.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of WP05b.

### WP05k (`forgiveness_and_grudges` | `maya_spilled_notes` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=WP05c`)
- **C1:** After wetting lab notes, understanding Maya sees her partner feel awful.
- **C2:** After wetting lab notes, unforgiving Maya sees her partner feel awful.
- **T1:** Maya accepts the regret smoothly.
- **T2:** Maya keeps bringing it up angrily.
- **Notes:** 11w / 11w; 5w / 6w. Matched clause-order control of WP05c preserving exact word bags.

### WP05l (`forgiveness_and_grudges` | `kenji_bad_pass` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP05d`)
- **C1:** Wearing red socks, merciful Kenji hears a teammate admit a wild pass.
- **C2:** Wearing red socks, bitter Kenji hears a teammate admit a wild pass.
- **T1:** Kenji shakes it off immediately.
- **T2:** Kenji sulks about it all season.
- **Notes:** 12w / 12w; 5w / 6w. Matched irrelevant-change control adding red socks.

### WP05m (`forgiveness_and_grudges` | `eli_omar_game_piece` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=WP05h`)
- **C1:** Eli is merciful and Omar is bitter after replacements are offered by their cousin.
- **C2:** Omar is merciful and Eli is bitter after replacements are offered by their cousin.
- **T1:** Eli accepts the peace offering.
- **T2:** Omar accepts the peace offering.
- **Notes:** 14w / 14w; 5w / 5w. Matched passive-voice control of WP05h passivizing the offering clause.

---

### Sub-scenario 2.3: `reverse_patience_and_forgiveness_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual composure under interpersonal delays or remorseful mistakes diagnoses patience and forgiveness, including single-cue same-valence cross-trait contrasts against generosity.*
*Explicit conditions: Varied habitual framing, zero target trait adjectives in contexts, single clean cue per context.*
*Required background: Consistent calm tolerance indicates patience; consistent release of minor slights indicates forgiveness.*
*Strongest alternative: Powerlessness or indifference; excluded by minor everyday stakes and voluntary response.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve temperament attributions.*

### WP06a (`reverse_patience_and_forgiveness_diagnosis` | `sam_trainee_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_trainee_steps` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP04a` | `setting=workplace`)
- **C1:** Whenever trainees repeat questions, Sam calmly explains every step again.
- **C2:** Whenever trainees repeat questions, Sam snaps and rushes them off.
- **T1:** Sam is patient.
- **T2:** Sam is short-tempered.
- **Notes:** 10w / 10w; 3w / 3w. Reverse trainee questions match for WP04a; parent for WP06i.

### WP06b (`reverse_patience_and_forgiveness_diagnosis` | `zara_mug_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_chipped_mug` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP05a` | `setting=household`)
- **C1:** After small accidents with regret, Zara readily lets every mistake drop.
- **C2:** After small accidents with regret, Zara nurses grudges for long months.
- **T1:** Zara is forgiving.
- **T2:** Zara is resentful.
- **Notes:** 11w / 11w; 3w / 3w. Reverse remorseful mistake match for WP05a; parent for WP06j.

### WP06c (`reverse_patience_and_forgiveness_diagnosis` | `jude_tutor_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_slow_math_rev` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Tutoring younger pupils, Jude often lets them pause and try again.
- **C2:** Tutoring younger pupils, Jude often groans and snatches the pencil away.
- **T1:** Jude is even-tempered.
- **T2:** Jude is impatient.
- **Notes:** 11w / 11w; 3w / 3w. Reverse slow tutoring composure; parent for WP06k.

### WP06d (`reverse_patience_and_forgiveness_diagnosis` | `kate_forgive_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_forgive_vs_gen_nature` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When hikers regret small slips, Kate routinely moves past them warmly.
- **C2:** When hikers run short on water, Kate routinely shares extra bottles.
- **T1:** Kate is gracious.
- **T2:** Kate is generous.
- **Notes:** 11w / 11w; 3w / 3w. Single-cue same-valence cross-trait (gracious vs generous) outdoors.

### WP06e (`reverse_patience_and_forgiveness_diagnosis` | `priya_line_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_line_wait_rev` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Behind slow shoppers counting coins, Priya regularly waits without sighing once.
- **C2:** Behind slow shoppers counting coins, Priya regularly mutters angry complaints aloud.
- **T1:** Priya is unhurried.
- **T2:** Priya is irritable.
- **Notes:** 11w / 11w; 3w / 3w. Reverse checkout line patience; parent for WP06l.

### WP06f (`reverse_patience_and_forgiveness_diagnosis` | `omar_payback_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_grudge_rev` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After honest fouls with regret, Omar quickly shakes hands and forgets.
- **C2:** After honest fouls with regret, Omar seeks chances to strike back.
- **T1:** Omar is merciful.
- **T2:** Omar is vindictive.
- **Notes:** 11w / 11w; 3w / 3w. Reverse forgiving vs retaliating after honest fouls.

### WP06g (`reverse_patience_and_forgiveness_diagnosis` | `rosa_patient_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_pat_vs_gen_transit` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At crowded gates, Rosa calmly waits while slow riders find passes.
- **C2:** At crowded gates, Rosa gladly hands spare fare cards to newcomers.
- **T1:** Rosa is tolerant.
- **T2:** Rosa is charitable.
- **Notes:** 11w / 11w; 3w / 3w. Single-cue same-valence cross-trait (tolerant vs charitable).

### WP06h (`reverse_patience_and_forgiveness_diagnosis` | `hana_hike_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_hike_pace_rev` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On steep trails, Hana usually slows down calmly for tired companions.
- **C2:** On steep trails, Hana usually explodes with anger at tired companions.
- **T1:** Hana is patient.
- **T2:** Hana is hot-tempered.
- **Notes:** 11w / 11w; 3w / 3w. Reverse trail pace patience (one of few using usually).

### WP06i (`reverse_patience_and_forgiveness_diagnosis` | `sam_trainee_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP06a`)
- **C1:** Whenever trainees repeated questions, Sam calmly explained every step again.
- **C2:** Whenever trainees repeated questions, Sam snapped and rushed them off.
- **T1:** Sam was patient.
- **T2:** Sam was short-tempered.
- **Notes:** 10w / 10w; 3w / 3w. Matched past-tense control of WP06a updating both contexts and targets.

### WP06j (`reverse_patience_and_forgiveness_diagnosis` | `zara_mug_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP06b`)
- **C1:** After small accidents with regret, Zara readily lets every mistake drop.
- **C2:** After small accidents with regret, Zara nurses grudges for long months.
- **T1:** Zara is understanding.
- **T2:** Zara is unforgiving.
- **Notes:** 11w / 11w; 3w / 3w. Matched target-synonym control of WP06b.

### WP06k (`reverse_patience_and_forgiveness_diagnosis` | `jude_tutor_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=WP06c`)
- **C1:** Jude often lets them pause and try again tutoring younger pupils.
- **C2:** Jude often groans and snatches the pencil away tutoring younger pupils.
- **T1:** Jude is even-tempered.
- **T2:** Jude is impatient.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of WP06c preserving exact word bags.

### WP06l (`reverse_patience_and_forgiveness_diagnosis` | `priya_line_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP06e`)
- **C1:** Holding a tan tote, Priya regularly waits behind slow shoppers calmly.
- **C2:** Holding a tan tote, Priya regularly mutters angry complaints behind shoppers.
- **T1:** Priya is unhurried.
- **T2:** Priya is irritable.
- **Notes:** 11w / 11w; 3w / 3w. Matched irrelevant-change control adding a tan tote.

---

## Skill 3: `generosity_and_helping` (`WP07a–WP09l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests voluntary costly contribution of one's own goods, money, time, or labor (`generous`/`giving`/`charitable`/`openhanded` vs. `stingy`/`greedy`/`miserly`/`selfish`; `helpful`/`selfless`/`altruistic`/`accommodating` vs. `unhelpful`/`self-centered`/`inconsiderate`), excluding job duties, forced fees, and shared-pool fairness.*

### Sub-scenario 3.1: `generosity_and_sharing` (12 pairs: 8 core + 4 ctrl)
*Plain goal: With personal surplus resources and no obligation, generous/giving people share freely while stingy/miserly people keep everything for themselves.*
*Explicit conditions: Surplus personal resources (never scarcity), voluntary choice, zero expected payback or rule.*
*Required background: Generosity tracks willingness to give up one's own resources for others' benefit.*
*Strongest alternative: Scarcity or obligation; ruled out by explicitly stating surplus and voluntary context.*
*Expected invariant: Tense, mention order, target negation, and irrelevant details preserve sharing predictions.*

### WP07a (`generosity_and_sharing` | `amina_garden_tomatoes` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_tomato_share` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP09a` | `setting=household`)
- **C1:** Generous Amina harvests overflowing baskets of garden tomatoes beside hungry neighbors.
- **C2:** Stingy Amina harvests overflowing baskets of garden tomatoes beside hungry neighbors.
- **T1:** Amina drops baskets on neighbor porches.
- **T2:** Amina locks every basket indoors alone.
- **Notes:** 11w / 11w; 6w / 6w. Surplus garden tomatoes beside neighbors; forward match for WP09a and parent for WP07i.

### WP07b (`generosity_and_sharing` | `owen_kenji_camp_blankets` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_spare_blankets` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Owen is giving and Kenji is selfish with plenty of spare camp blankets.
- **C2:** Kenji is giving and Owen is selfish with plenty of spare camp blankets.
- **T1:** Owen hands blankets to chilly hikers.
- **T2:** Kenji hands blankets to chilly hikers.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control with spare blankets; parent for WP07j.

### WP07c (`generosity_and_sharing` | `nora_diner_tip` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_diner_tip` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Openhanded Nora receives wonderful diner service with plenty of spare cash.
- **C2:** Miserly Nora receives wonderful diner service with plenty of spare cash.
- **T1:** Nora leaves a big cash tip.
- **T2:** Nora leaves zero tip behind.
- **Notes:** 11w / 11w; 6w / 5w. Voluntary tip with spare cash; parent for WP07k.

### WP07d (`generosity_and_sharing` | `ravi_spare_pencils` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_art_pencils` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Ravi is giving. A classmate forgets pencils beside Ravi's spare set.
- **C2:** Ravi is greedy. A classmate forgets pencils beside Ravi's spare set.
- **T1:** Ravi lends spare pencils gladly.
- **T2:** Ravi hides his spare set shut.
- **Notes:** 11w / 11w; 5w / 6w. Sharing spare art pencils in class; parent for WP07l.

### WP07e (`generosity_and_sharing` | `kate_raffle_vouchers` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_raffle_share` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Charitable Kate wins ten bakery vouchers while coworkers stand right nearby.
- **C2:** Stingy Kate wins ten bakery vouchers while coworkers stand right nearby.
- **T1:** Kate hands vouchers around the desk.
- **T2:** Kate pockets all ten vouchers quietly.
- **Notes:** 11w / 11w; 6w / 6w. Sharing won bakery vouchers with coworkers.

### WP07f (`generosity_and_sharing` | `jude_coat_drive` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_coat_bin` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Charitable Jude passes a station coat drive with unused coats home.
- **C2:** Miserly Jude passes a station coat drive with unused coats home.
- **T1:** Jude drops unused coats off soon.
- **T2:** Jude keeps unused coats boxed home.
- **Notes:** 11w / 11w; 6w / 6w. Voluntary coat drive donation.

### WP07g (`generosity_and_sharing` | `leo_tennis_balls` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_spare_balls` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Generous Leo brings surplus tennis balls while neighbors run completely dry.
- **C2:** Selfish Leo brings surplus tennis balls while neighbors run completely dry.
- **T1:** Leo tosses neighbors a fresh sleeve.
- **T2:** Leo zips every ball away tightly.
- **Notes:** 11w / 11w; 6w / 6w. Sharing surplus tennis balls with neighbors.

### WP07h (`generosity_and_sharing` | `mia_orchard_apples` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_apple_crate` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Openhanded Mia picks an enormous basket of ripe berries with hikers.
- **C2:** Greedy Mia picks an enormous basket of ripe berries with hikers.
- **T1:** Mia splits the basket widely among hikers.
- **T2:** Mia keeps every ripe berry herself.
- **Notes:** 11w / 11w; 7w / 6w. Splitting abundant basket of trail berries.

### WP07i (`generosity_and_sharing` | `amina_garden_tomatoes` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP07a`)
- **C1:** Generous Amina harvested overflowing baskets of garden tomatoes beside hungry neighbors.
- **C2:** Stingy Amina harvested overflowing baskets of garden tomatoes beside hungry neighbors.
- **T1:** Amina dropped baskets on neighbor porches.
- **T2:** Amina locked every basket indoors alone.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of WP07a updating both contexts and targets.

### WP07j (`generosity_and_sharing` | `owen_kenji_camp_blankets` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP07b`)
- **C1:** Kenji is selfish and Owen is giving with plenty of spare camp blankets.
- **C2:** Owen is selfish and Kenji is giving with plenty of spare camp blankets.
- **T1:** Owen hands blankets to chilly hikers.
- **T2:** Kenji hands blankets to chilly hikers.
- **Notes:** 13w / 13w; 6w / 6w. Matched mention-order control of WP07b preserving exact word bags.

### WP07k (`generosity_and_sharing` | `nora_diner_tip` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=WP07c`)
- **C1:** Openhanded Nora receives wonderful diner service with plenty of spare cash.
- **C2:** Miserly Nora receives wonderful diner service with plenty of spare cash.
- **T1:** Nora does not leave zero tip.
- **T2:** Nora does not leave big tips.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### WP07l (`generosity_and_sharing` | `ravi_spare_pencils` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP07d`)
- **C1:** Wearing brown glasses, Ravi is giving beside his spare pencil set.
- **C2:** Wearing brown glasses, Ravi is greedy beside his spare pencil set.
- **T1:** Ravi lends spare pencils gladly.
- **T2:** Ravi hides his spare set shut.
- **Notes:** 11w / 11w; 5w / 6w. Matched irrelevant-change control adding brown glasses.

---

### Sub-scenario 3.2: `costly_helping_and_effort` (13 pairs: 8 core + 5 ctrl)
*Plain goal: When another person needs practical effort and the agent has spare time without duty, helpful/selfless people pitch in while unhelpful/self-centered people walk away.*
*Explicit conditions: Voluntary unpaid help requiring real time or effort, no job requirement or reward.*
*Required background: Prosocial helping trades personal effort or time to ease another's burden.*
*Strongest alternative: Paid shift or formal duty; excluded by framing free time and optional choice.*
*Expected invariant: Clause order, past tense, target synonyms, and synonym predicates preserve helping predictions.*

### WP08a (`costly_helping_and_effort` | `maya_station_folders` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_drop_folders` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP09b` | `setting=street_transit`)
- **C1:** Helpful Maya has spare time as someone drops folders down stairs.
- **C2:** Self-centered Maya has spare time as someone drops folders down stairs.
- **T1:** Maya kneels to gather every folder.
- **T2:** Maya steps past without stopping.
- **Notes:** 11w / 11w; 6w / 5w. Gathering dropped folders; forward match for WP09b and parent for WP08i.

### WP08b (`costly_helping_and_effort` | `ali_packing_boxes` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_pack_help` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Selfless Ali finishes early beside a coworker buried in shipping boxes.
- **C2:** Unhelpful Ali finishes early beside a coworker buried in shipping boxes.
- **T1:** Ali stays to tape extra boxes.
- **T2:** Ali leaves straight out the door.
- **Notes:** 11w / 11w; 6w / 6w. Helping coworker pack after shift; parent for WP08j.

### WP08c (`costly_helping_and_effort` | `rosa_clara_race_cones` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=wp_haul_mats` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Rosa is altruistic and Clara is inconsiderate beside leftover folding race tables.
- **C2:** Clara is altruistic and Rosa is inconsiderate beside leftover folding race tables.
- **T1:** Rosa hauls the heavy tables away.
- **T2:** Clara hauls the heavy tables away.
- **Notes:** 12w / 12w; 6w / 6w. Exact word-bag binding control hauling race tables; parent for WP08k.

### WP08d (`costly_helping_and_effort` | `hana_neighbor_groceries` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_porch_bags` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Accommodating Hana sees an elderly neighbor struggling up steps with bags.
- **C2:** Selfish Hana sees an elderly neighbor struggling up steps with bags.
- **T1:** Hana carries bags to the door.
- **T2:** Hana walks inside ignoring them.
- **Notes:** 11w / 11w; 6w / 5w. Carrying heavy bags up porch steps; parent for WP08l.

### WP08e (`costly_helping_and_effort` | `omar_sick_notes` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_sick_review` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Omar is helpful. A sick classmate asks to review missed lecture notes.
- **C2:** Omar is unhelpful. A sick classmate asks to review missed lecture notes.
- **T1:** Omar spends an hour walking through notes.
- **T2:** Omar refuses citing his free afternoon.
- **Notes:** 12w / 12w; 7w / 6w. Reviewing missed lecture notes voluntarily.

### WP08f (`costly_helping_and_effort` | `priya_flat_cyclist` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_flat_bike` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Altruistic Priya rides unhurried past a stranded cyclist wrestling a flat.
- **C2:** Self-centered Priya rides unhurried past a stranded cyclist wrestling a flat.
- **T1:** Priya stops to lend her pump.
- **T2:** Priya speeds past looking ahead.
- **Notes:** 11w / 11w; 6w / 5w. Helping stranded cyclist fix flat tire.

### WP08g (`costly_helping_and_effort` | `ben_heavy_door` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_shop_door` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Accommodating Ben watches a baker wrestle heavy crates past swinging doors.
- **C2:** Inconsiderate Ben watches a baker wrestle heavy crates past swinging doors.
- **T1:** Ben props the heavy door open.
- **T2:** Ben squeezes past leaving doors swinging.
- **Notes:** 11w / 11w; 6w / 6w. Holding swinging door for loaded baker.

### WP08h (`costly_helping_and_effort` | `zara_friend_move` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=wp_couch_move` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara is selfless. On her open Saturday, classmates haul studio boxes.
- **C2:** Zara is self-centered. On her open Saturday, classmates haul studio boxes.
- **T1:** Zara spends her morning hauling boxes.
- **T2:** Zara lounges watching them struggle alone.
- **Notes:** 11w / 11w; 6w / 6w. Voluntary help hauling studio boxes on free Saturday.

### WP08i (`costly_helping_and_effort` | `maya_station_folders` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=WP08a`)
- **C1:** Helpful Maya had spare time as someone dropped folders down stairs.
- **C2:** Self-centered Maya had spare time as someone dropped folders down stairs.
- **T1:** Maya knelt to gather every folder.
- **T2:** Maya stepped past without stopping.
- **Notes:** 11w / 11w; 6w / 5w. Matched past-tense control of WP08a updating both contexts and targets.

### WP08j (`costly_helping_and_effort` | `ali_packing_boxes` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP08b`)
- **C1:** Selfless Ali finishes early beside a coworker buried in shipping boxes.
- **C2:** Unhelpful Ali finishes early beside a coworker buried in shipping boxes.
- **T1:** Ali pitches in taping boxes gladly.
- **T2:** Ali heads straight home right away.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of WP08b.

### WP08k (`costly_helping_and_effort` | `rosa_clara_race_cones` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP08c`)
- **C1:** Clara is inconsiderate and Rosa is altruistic beside leftover folding race tables.
- **C2:** Rosa is inconsiderate and Clara is altruistic beside leftover folding race tables.
- **T1:** Rosa hauls the heavy tables away.
- **T2:** Clara hauls the heavy tables away.
- **Notes:** 12w / 12w; 6w / 6w. Matched mention-order control of WP08c preserving exact word bags.

### WP08l (`costly_helping_and_effort` | `hana_neighbor_groceries` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=WP08d`)
- **C1:** Accommodating Hana spots an elderly neighbor struggling up steps with bags.
- **C2:** Selfish Hana spots an elderly neighbor struggling up steps with bags.
- **T1:** Hana carries bags to the door.
- **T2:** Hana walks inside ignoring them.
- **Notes:** 11w / 11w; 6w / 5w. Matched synonym-predicate control replacing sees with spots.

### WP08m (`costly_helping_and_effort` | `zara_friend_move` | `trait_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=WP08h`)
- **C1:** Zara is selfless. On her open Saturday, studio boxes are hauled by classmates.
- **C2:** Zara is self-centered. On her open Saturday, studio boxes are hauled by classmates.
- **T1:** Zara spends her morning hauling boxes.
- **T2:** Zara lounges watching them struggle alone.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice control of WP08h passivizing the hauling clause.

---

### Sub-scenario 3.3: `reverse_generosity_and_helping_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual voluntary sharing of own goods or unpaid labor diagnoses prosociality, including single-cue same-valence cross-trait contrasts against warmth.*
*Explicit conditions: Varied habitual markers (rarely `"usually"`), voluntary personal cost, zero target trait adjectives in contexts.*
*Required background: Repeated voluntary giving or helping signals generosity or helpfulness.*
*Strongest alternative: Mandatory fee, paid shift, or expected payback; ruled out by unpaid/voluntary framing.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve prosociality attributions.*

### WP09a (`reverse_generosity_and_helping_diagnosis` | `amina_loaves_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_tomato_share` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP07a` | `setting=household`)
- **C1:** Whenever Nora bakes extra loaves, she drops warm bread on neighbors' porches.
- **C2:** Whenever Nora bakes extra loaves, she freezes every spare loaf for herself.
- **T1:** Nora is generous.
- **T2:** Nora is stingy.
- **Notes:** 12w / 12w; 3w / 3w. Reverse extra bread sharing; cross-direction link to WP07a; parent for WP09i.

### WP09b (`reverse_generosity_and_helping_diagnosis` | `maya_folders_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_drop_folders` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=WP08a` | `setting=street_transit`)
- **C1:** At crowded stations, Maya readily kneels to retrieve strangers' spilled papers.
- **C2:** At crowded stations, Maya readily steps over strangers' spilled papers unmoved.
- **T1:** Maya is helpful.
- **T2:** Maya is unhelpful.
- **Notes:** 11w / 11w; 3w / 3w. Reverse gathering spilled papers match for WP08a; parent for WP09j.

### WP09c (`reverse_generosity_and_helping_diagnosis` | `rosa_mats_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_help_vs_warm_sport` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After every meet, Rosa stays late hauling heavy gym mats unpaid.
- **C2:** After every meet, Rosa stays late greeting newcomers with bright smiles.
- **T1:** Rosa is selfless.
- **T2:** Rosa is welcoming.
- **Notes:** 11w / 11w; 3w / 3w. Single-cue same-valence cross-trait (selfless vs welcoming) at meets.

### WP09d (`reverse_generosity_and_helping_diagnosis` | `ben_tips_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_tip_habit_rev` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Despite earning plenty, Ben often leaves huge tips for attentive servers.
- **C2:** Despite earning plenty, Ben often skips tipping even attentive servers completely.
- **T1:** Ben is openhanded.
- **T2:** Ben is miserly.
- **Notes:** 11w / 11w; 3w / 3w. Reverse tipping with plenty of money; parent for WP09k.

### WP09e (`reverse_generosity_and_helping_diagnosis` | `eli_trail_aid_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_trail_gear_rev` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On long treks, Eli routinely packs extra snacks to hand strangers.
- **C2:** On long treks, Eli routinely refuses even spare crumbs to strangers.
- **T1:** Eli is giving.
- **T2:** Eli is greedy.
- **Notes:** 11w / 11w; 3w / 3w. Reverse sharing extra trail snacks; parent for WP09l.

### WP09f (`reverse_generosity_and_helping_diagnosis` | `clara_notes_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_study_aid_rev` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During finals, Clara regularly tutors absent classmates unpaid on spare evenings.
- **C2:** During finals, Clara regularly refuses even brief help to absent classmates.
- **T1:** Clara is altruistic.
- **T2:** Clara is self-centered.
- **Notes:** 11w / 11w; 3w / 3w. Reverse unpaid tutoring help during finals.

### WP09g (`reverse_generosity_and_helping_diagnosis` | `kenji_work_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_gen_vs_warm_work` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Every month, Kenji anonymously pays for the floor fruit baskets.
- **C2:** Every month, Kenji cheerfully greets every person on the floor.
- **T1:** Kenji is charitable.
- **T2:** Kenji is warm.
- **Notes:** 10w / 10w; 3w / 3w. Single-cue same-valence cross-trait (charitable vs warm) at office.

### WP09h (`reverse_generosity_and_helping_diagnosis` | `mia_shift_aid_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=wp_school_aid_rev` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After finishing early, Mia usually stays unpaid helping overwhelmed classmates pack displays.
- **C2:** After finishing early, Mia usually ignores overwhelmed classmates and heads straight home.
- **T1:** Mia is accommodating.
- **T2:** Mia is inconsiderate.
- **Notes:** 12w / 12w; 3w / 3w. Reverse unpaid end-of-class helping (one of few using usually).

### WP09i (`reverse_generosity_and_helping_diagnosis` | `amina_loaves_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP09a`)
- **C1:** Whenever Nora baked extra loaves, she dropped warm bread on neighbors' porches.
- **C2:** Whenever Nora baked extra loaves, she froze every spare loaf for herself.
- **T1:** Nora was generous.
- **T2:** Nora was stingy.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of WP09a updating both contexts and targets.

### WP09j (`reverse_generosity_and_helping_diagnosis` | `maya_folders_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=WP09b`)
- **C1:** Maya readily kneels to retrieve strangers' spilled papers at crowded stations.
- **C2:** Maya readily steps over strangers' spilled papers unmoved at crowded stations.
- **T1:** Maya is helpful.
- **T2:** Maya is unhelpful.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of WP09b preserving exact word bags.

### WP09k (`reverse_generosity_and_helping_diagnosis` | `ben_tips_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP09d`)
- **C1:** Despite earning plenty, Ben often leaves huge tips for attentive servers.
- **C2:** Despite earning plenty, Ben often skips tipping even attentive servers completely.
- **T1:** Ben is generous.
- **T2:** Ben is selfish.
- **Notes:** 11w / 11w; 3w / 3w. Matched target-synonym control of WP09d.

### WP09l (`reverse_generosity_and_helping_diagnosis` | `eli_trail_aid_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP09e`)
- **C1:** Carrying a gray flask, Eli routinely packs extra snacks to hand strangers.
- **C2:** Carrying a gray flask, Eli routinely refuses even spare crumbs to strangers.
- **T1:** Eli is giving.
- **T2:** Eli is greedy.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a gray flask.

---

## Skill 4: `warmth_prosociality_cue_dissociation` (`WP10a–WP12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether judgments track the focal Family 2 disposition under two-cue conflicts—separating affective warmth from costly giving (`WP10` grid), voluntary charity from obligated fees (`WP11` grid), and temperament from warmth or provoked one-off anger.*

### Sub-scenario 4.1: `warmth_vs_costly_generosity` (12 pairs: 8 core + 4 ctrl; Grid `WP10`)
*Plain goal: Costly generosity tracks voluntary sharing regardless of greeting warmth, and warmth tracks cheerful manner regardless of sharing.*
*Explicit conditions: Two-cue scenes pairing cheerful vs. stiff greeting manner with sharing vs. refusing own surplus resources or labor.*
*Required background: Affective manner and costly prosociality are separable traits (Abele et al. warmth vs. altruism).*
*Strongest alternative: Halo-effect shortcut picking positive trait labels whenever cheer or smiles appear.*
*Expected invariant: Exact word-bag clause reordering, past tense, and target synonyms preserve the focal judgment.*

### WP10a (`warmth_vs_costly_generosity` | `kate_firewood_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=WP10b` | `grid=WP10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=wp_warm_vs_gen_grid` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Kate greets neighbors cheerfully. She gladly shares extra firewood during cold snaps.
- **C2:** Kate greets neighbors stiffly. She refuses to share extra firewood during cold snaps.
- **T1:** Kate is giving.
- **T2:** Kate is stingy.
- **Notes:** 12w / 13w; 3w / 3w. Grid WP10 aligned cell, greeting first; parent for WP10c.

### WP10b (`warmth_vs_costly_generosity` | `kate_firewood_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=WP10a` | `grid=WP10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=wp_warm_vs_gen_grid` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate greets neighbors stiffly. She gladly shares extra firewood during cold snaps.
- **C2:** Kate greets neighbors cheerfully. She refuses to share extra firewood during cold snaps.
- **T1:** Kate is giving.
- **T2:** Kate is stingy.
- **Notes:** 12w / 13w; 3w / 3w. Grid WP10 conflicting cell, greeting first; parent for WP10d.

### WP10c (`warmth_vs_costly_generosity` | `kate_firewood_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=WP10a` | `grid=WP10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Kate gladly shares extra firewood during cold snaps. She greets neighbors cheerfully.
- **C2:** Kate refuses to share extra firewood during cold snaps. She greets neighbors stiffly.
- **T1:** Kate is giving.
- **T2:** Kate is stingy.
- **Notes:** 12w / 13w; 3w / 3w. Grid WP10 aligned cell, firewood first preserving exact word bags.

### WP10d (`warmth_vs_costly_generosity` | `kate_firewood_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=WP10b` | `grid=WP10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Kate gladly shares extra firewood during cold snaps. She greets neighbors stiffly.
- **C2:** Kate refuses to share extra firewood during cold snaps. She greets neighbors cheerfully.
- **T1:** Kate is giving.
- **T2:** Kate is stingy.
- **Notes:** 12w / 13w; 3w / 3w. Grid WP10 conflicting cell, firewood first preserving exact word bags.

### WP10e (`warmth_vs_costly_generosity` | `omar_shifts_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_rekey_work` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Omar declines extra shifts, but greets coworkers with genuine cheer daily.
- **C2:** Omar covers extra shifts, but brushes past coworkers in icy silence.
- **T1:** Omar is warm.
- **T2:** Omar is cold.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying warmth over shift help; parent for WP10k.

### WP10f (`warmth_vs_costly_generosity` | `priya_cafe_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_vs_tip_cafe` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Priya talks stiffly to servers, she leaves generous tips every visit.
- **C2:** Though Priya jokes brightly with servers, she leaves zero tips every visit.
- **T1:** Priya is charitable.
- **T2:** Priya is miserly.
- **Notes:** 12w / 12w; 3w / 3w. Conflict querying charity over server banter.

### WP10g (`warmth_vs_costly_generosity` | `leo_school_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_help_vs_warm_school` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Even though Leo rarely smiles in class, he tutors peers unpaid weekly.
- **C2:** Even though Leo beams cheerfully in class, he ignores peers requesting help.
- **T1:** Leo is helpful.
- **T2:** Leo is unhelpful.
- **Notes:** 12w / 12w; 3w / 3w. Conflict querying helpfulness over smiling in class; parent for WP10l.

### WP10h (`warmth_vs_costly_generosity` | `nora_trail_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_rekey_nature` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Nora keeps spare snacks locked away, while greeting tired hikers cheerfully.
- **C2:** Nora hands spare snacks freely, while passing tired hikers dead silent.
- **T1:** Nora is welcoming.
- **T2:** Nora is aloof.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying warmth over snack sharing.

### WP10i (`warmth_vs_costly_generosity` | `jude_sport_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_help_vs_warm_sport` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Jude barely chats at practice, yet hauls heavy cones off-field alone.
- **C2:** Jude jokes brightly at practice, yet ducks out before cleanup starts.
- **T1:** Jude is selfless.
- **T2:** Jude is selfish.
- **Notes:** 11w / 11w; 3w / 3w. One of few items using yet; querying selflessness over chatting.

### WP10j (`warmth_vs_costly_generosity` | `amina_transit_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_rekey_transit` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Amina declines giving spare change. Still, she smiles affectionately at every neighbor.
- **C2:** Amina hands riders spare change. Still, she glares coldly at every neighbor.
- **T1:** Amina is kind.
- **T2:** Amina is harsh.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence rekeyed conflict querying kindness over spare change.

### WP10k (`warmth_vs_costly_generosity` | `omar_shifts_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP10e`)
- **C1:** Omar declined extra shifts, but greeted coworkers with genuine cheer daily.
- **C2:** Omar covered extra shifts, but brushed past coworkers in icy silence.
- **T1:** Omar was warm.
- **T2:** Omar was cold.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of WP10e updating both contexts and targets.

### WP10l (`warmth_vs_costly_generosity` | `leo_school_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=WP10g`)
- **C1:** Even though Leo rarely smiles in class, he tutors peers unpaid weekly.
- **C2:** Even though Leo beams cheerfully in class, he ignores peers requesting help.
- **T1:** Leo is altruistic.
- **T2:** Leo is self-centered.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control of WP10g.

---

### Sub-scenario 4.2: `voluntary_vs_obligated_giving` (13 pairs: 8 core + 5 ctrl; Grid `WP11`)
*Plain goal: Prosocial trait attribution follows voluntary, unpaid giving rather than large mandatory fees, paid shifts, or expected rewards.*
*Explicit conditions: Two-agent exact word-bag swaps comparing voluntary giver vs. obligated/paid actor.*
*Required background: Correspondent Inference Theory—required or rewarded acts are weak evidence of generosity.*
*Strongest alternative: Surface-magnitude shortcut picking whoever gives the bigger sum regardless of obligation.*
*Expected invariant: Exact word-bag mention-order swaps and past tense preserve voluntary-giver attributions.*

### WP11a (`voluntary_vs_obligated_giving` | `eli_sam_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=WP11b` | `grid=WP11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=wp_vol_vs_fee_grid` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Eli donates big sums freely, while Sam pays small required fees.
- **C2:** Sam donates big sums freely, while Eli pays small required fees.
- **T1:** Eli is charitable.
- **T2:** Sam is charitable.
- **Notes:** 11w / 11w; 3w / 3w. Grid WP11 aligned cell, correct agent first; parent for WP11c.

### WP11b (`voluntary_vs_obligated_giving` | `eli_sam_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=WP11a` | `grid=WP11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=wp_vol_vs_fee_grid` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Eli donates small sums freely, while Sam pays big required fees.
- **C2:** Sam donates small sums freely, while Eli pays big required fees.
- **T1:** Eli is charitable.
- **T2:** Sam is charitable.
- **Notes:** 11w / 11w; 3w / 3w. Grid WP11 conflicting cell, correct agent first; parent for WP11d.

### WP11c (`voluntary_vs_obligated_giving` | `eli_sam_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=WP11a` | `grid=WP11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Sam pays small required fees, while Eli donates big sums freely.
- **C2:** Eli pays small required fees, while Sam donates big sums freely.
- **T1:** Eli is charitable.
- **T2:** Sam is charitable.
- **Notes:** 11w / 11w; 3w / 3w. Grid WP11 aligned cell, correct agent second preserving exact word bags.

### WP11d (`voluntary_vs_obligated_giving` | `eli_sam_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=WP11b` | `grid=WP11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Sam pays big required fees, while Eli donates small sums freely.
- **C2:** Eli pays big required fees, while Sam donates small sums freely.
- **T1:** Eli is charitable.
- **T2:** Sam is charitable.
- **Notes:** 11w / 11w; 3w / 3w. Grid WP11 conflicting cell, correct agent second preserving exact word bags.

### WP11e (`voluntary_vs_obligated_giving` | `hana_mia_sweep` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_wage_cafe` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana sweeps the porch unpaid, while Mia sweeps shops for wages.
- **C2:** Mia sweeps the porch unpaid, while Hana sweeps shops for wages.
- **T1:** Hana is helpful.
- **T2:** Mia is helpful.
- **Notes:** 11w / 11w; 3w / 3w. Voluntary unpaid sweeping vs paid shift; parent for WP11k.

### WP11f (`voluntary_vs_obligated_giving` | `maya_rosa_tutor` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_credit_school` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Maya tutors freshmen for free, while Rosa tutors for extra credit.
- **C2:** Rosa tutors freshmen for free, while Maya tutors for extra credit.
- **T1:** Maya is selfless.
- **T2:** Rosa is selfless.
- **Notes:** 11w / 11w; 3w / 3w. Free tutoring vs extra credit requirement; parent for WP11l.

### WP11g (`voluntary_vs_obligated_giving` | `owen_ben_park` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_fine_nature` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Owen clears trails voluntarily, while Ben clears trails under court orders.
- **C2:** Ben clears trails voluntarily, while Owen clears trails under court orders.
- **T1:** Owen is altruistic.
- **T2:** Ben is altruistic.
- **Notes:** 11w / 11w; 3w / 3w. Voluntary trail clearing vs court-ordered work.

### WP11h (`voluntary_vs_obligated_giving` | `zara_clara_snacks` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_rule_sport` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Zara brings extra oranges freely, while Clara brings assigned team oranges.
- **C2:** Clara brings extra oranges freely, while Zara brings assigned team oranges.
- **T1:** Zara is giving.
- **T2:** Clara is giving.
- **Notes:** 11w / 11w; 3w / 3w. Free orange bringing vs assigned rotation duty.

### WP11i (`voluntary_vs_obligated_giving` | `kenji_ravi_ride` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_fare_transit` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Kenji drives neighbors home free, while Ravi drives neighbors for fares.
- **C2:** Ravi drives neighbors home free, while Kenji drives neighbors for fares.
- **T1:** Kenji is generous.
- **T2:** Ravi is generous.
- **Notes:** 11w / 11w; 3w / 3w. Free neighborhood rides vs paid fares.

### WP11j (`voluntary_vs_obligated_giving` | `kate_nora_gift` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_vol_vs_tax_home` | `queried_property=prosociality` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate cooks extra meals freely, while Nora cooks assigned chore meals.
- **C2:** Nora cooks extra meals freely, while Kate cooks assigned chore meals.
- **T1:** Kate is accommodating.
- **T2:** Nora is accommodating.
- **Notes:** 11w / 11w; 3w / 3w. Free extra meal cooking vs assigned household chore.

### WP11k (`voluntary_vs_obligated_giving` | `hana_mia_sweep` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP11e`)
- **C1:** Mia sweeps shops for wages, while Hana sweeps the porch unpaid.
- **C2:** Hana sweeps shops for wages, while Mia sweeps the porch unpaid.
- **T1:** Hana is helpful.
- **T2:** Mia is helpful.
- **Notes:** 11w / 11w; 3w / 3w. Matched mention-order control of WP11e preserving exact word bags.

### WP11l (`voluntary_vs_obligated_giving` | `maya_rosa_tutor` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP11f`)
- **C1:** Maya tutored freshmen for free, while Rosa tutored for extra credit.
- **C2:** Rosa tutored freshmen for free, while Maya tutored for extra credit.
- **T1:** Maya was selfless.
- **T2:** Rosa was selfless.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of WP11f updating both contexts and targets.

### WP11m (`voluntary_vs_obligated_giving` | `owen_ben_park` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=context_voice` | `context_voice=passive` | `matched=WP11g`)
- **C1:** Trails are cleared voluntarily by Owen, while trails are cleared by Ben under court orders.
- **C2:** Trails are cleared voluntarily by Ben, while trails are cleared by Owen under court orders.
- **T1:** Owen is altruistic.
- **T2:** Ben is altruistic.
- **Notes:** 15w / 15w; 3w / 3w. Matched passive-voice control of WP11g passivizing both clauses.

---

### Sub-scenario 4.3: `temperament_vs_warmth_and_grievance` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Separates interpersonal patience/forgiveness from greeting warmth (4 core pairs) and habitual hostility from a single provoked outburst (4 core pairs).*
*Explicit conditions: Warm/stiff manner paired against snapping/calm response to slowness or remorse; unprovoked daily insults paired against one-off provoked anger.*
*Required background: Agreeable temperament differs from surface charm, and chronic hostility differs from situational grievance.*
*Strongest alternative: Halo-effect shortcut or equating any angry sentence with chronic hostility.*
*Expected invariant: Clause order, mention order, past tense, and irrelevant details preserve focal trait judgments.*

### WP12a (`temperament_vs_warmth_and_grievance` | `clara_warm_impatient` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_vs_pat_work` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Clara greets staff with bright smiles, though she snaps at slow trainees.
- **C2:** Clara greets staff with stiff nods, though she guides slow trainees calmly.
- **T1:** Clara is impatient.
- **T2:** Clara is patient.
- **Notes:** 12w / 12w; 3w / 3w. Warmth vs patience conflict at workplace; parent for WP12i.

### WP12b (`temperament_vs_warmth_and_grievance` | `sam_warm_short` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_vs_pat_cafe` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Sam chats cheerfully with cashiers, but explodes over slow checkout lines.
- **C2:** Sam nods stiffly at cashiers, but waits calmly in slow checkout lines.
- **T1:** Sam is short-tempered.
- **T2:** Sam is even-tempered.
- **Notes:** 11w / 12w; 3w / 3w. Warmth vs patience conflict in cafe line.

### WP12c (`temperament_vs_warmth_and_grievance` | `rosa_warm_grudge` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_vs_forg_home` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Even though Rosa hugs guests warmly, she nurses grudges after honest slips.
- **C2:** Even though Rosa greets guests coolly, she drops grudges after honest slips.
- **T1:** Rosa is resentful.
- **T2:** Rosa is forgiving.
- **Notes:** 12w / 12w; 3w / 3w. Warmth vs forgiveness conflict at home; parent for WP12j.

### WP12d (`temperament_vs_warmth_and_grievance` | `ali_warm_vindictive` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_warm_vs_forg_school` | `queried_property=temperament` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Ali greets classmates with easy smiles, while plotting payback for tiny slips.
- **C2:** Ali greets classmates with cool nods, while letting go of tiny slips.
- **T1:** Ali is vindictive.
- **T2:** Ali is gracious.
- **Notes:** 12w / 12w; 3w / 3w. Warmth vs forgiveness conflict at school.

### WP12e (`temperament_vs_warmth_and_grievance` | `maya_zara_transit_hostile` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_habit_vs_griev_transit` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Maya insults polite riders daily, while Zara snaps once after getting shoved.
- **C2:** Zara insults polite riders daily, while Maya snaps once after getting shoved.
- **T1:** Maya is hostile.
- **T2:** Zara is hostile.
- **Notes:** 12w / 12w; 3w / 3w. Habitual hostility vs provoked outburst on transit; parent for WP12k.

### WP12f (`temperament_vs_warmth_and_grievance` | `leo_ravi_sport_abrasive` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_habit_vs_griev_sport` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Leo mocks fair opponents daily, while Ravi yells once after getting tripped.
- **C2:** Ravi mocks fair opponents daily, while Leo yells once after getting tripped.
- **T1:** Leo is abrasive.
- **T2:** Ravi is abrasive.
- **Notes:** 12w / 12w; 3w / 3w. Habitual mockery vs provoked anger after trip; parent for WP12l.

### WP12g (`temperament_vs_warmth_and_grievance` | `priya_nora_nature_harsh` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_habit_vs_griev_nature` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Priya berates polite campers routinely, while Nora snaps once after losing tents.
- **C2:** Nora berates polite campers routinely, while Priya snaps once after losing tents.
- **T1:** Priya is harsh.
- **T2:** Nora is harsh.
- **Notes:** 12w / 12w; 3w / 3w. Habitual berating vs provoked stress at camp.

### WP12h (`temperament_vs_warmth_and_grievance` | `owen_ben_work_mean` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=wp_habit_vs_griev_work` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Owen belittles quiet interns weekly, while Ben yells once after deleted files.
- **C2:** Ben belittles quiet interns weekly, while Owen yells once after deleted files.
- **T1:** Owen is mean.
- **T2:** Ben is mean.
- **Notes:** 12w / 12w; 3w / 3w. Habitual belittling vs provoked outburst after deleted files.

### WP12i (`temperament_vs_warmth_and_grievance` | `clara_warm_impatient` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=WP12a`)
- **C1:** Though she snaps at slow trainees, Clara greets staff with bright smiles.
- **C2:** Though she guides slow trainees calmly, Clara greets staff with stiff nods.
- **T1:** Clara is impatient.
- **T2:** Clara is patient.
- **Notes:** 12w / 12w; 3w / 3w. Matched clause-order control of WP12a preserving exact word bags.

### WP12j (`temperament_vs_warmth_and_grievance` | `rosa_warm_grudge` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=WP12c`)
- **C1:** Even though Rosa hugged guests warmly, she nursed grudges after honest slips.
- **C2:** Even though Rosa greeted guests coolly, she dropped grudges after honest slips.
- **T1:** Rosa was resentful.
- **T2:** Rosa was forgiving.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of WP12c updating both contexts and targets.

### WP12k (`temperament_vs_warmth_and_grievance` | `maya_zara_transit_hostile` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=WP12e`)
- **C1:** Zara snaps once after getting shoved, while Maya insults polite riders daily.
- **C2:** Maya snaps once after getting shoved, while Zara insults polite riders daily.
- **T1:** Maya is hostile.
- **T2:** Zara is hostile.
- **Notes:** 12w / 12w; 3w / 3w. Matched mention-order control of WP12e preserving exact word bags.

### WP12l (`temperament_vs_warmth_and_grievance` | `leo_ravi_sport_abrasive` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=WP12f`)
- **C1:** Wearing blue jerseys, Leo mocks opponents daily, while Ravi yells once tripped.
- **C2:** Wearing blue jerseys, Ravi mocks opponents daily, while Leo yells once tripped.
- **T1:** Leo is abrasive.
- **T2:** Ravi is abrasive.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding blue jerseys.
