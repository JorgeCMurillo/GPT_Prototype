# Caregiving family draft — v0.1 (160 pairs: 96 core + 64 matched controls; 2 grids)

Design draft for `caregiving`, Family 6 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (caregiving) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about designated responsibility for another person's immediate physical welfare, safety, and daily needs during a specified period—covering safety and supervision (Skill 1), daily needs and comfort (Skill 2), temporary duty handoffs and active-duty boundaries (Skill 3), and two-cue dissociations separating caregiving from exchange/debt, kinship/payment, and affiliation/familiarity (Skill 4). All 4 skills drafted and audited.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `safety_and_supervision` | `monitoring_and_checking_welfare`, `protecting_and_keeping_safe`, `reverse_supervision_caregiving_diagnosis` | Drafted | `CG01a–CG03m` | 41 (24 core + 17 ctrl) |
| `daily_needs_and_comfort` | `meals_warmth_and_routine_care`, `illness_and_emotional_comfort`, `reverse_nurturing_caregiving_diagnosis` | Drafted | `CG04a–CG06m` | 41 (24 core + 17 ctrl) |
| `duty_handoffs_and_scope` | `temporary_duty_handoff`, `on_duty_vs_off_duty_responsibility`, `reverse_duty_handoff_diagnosis` | Drafted | `CG07a–CG09m` | 41 (24 core + 17 ctrl) |
| `caregiving_cue_dissociation` | `caregiving_vs_exchange_and_debt`, `caregiving_vs_kinship_and_payment`, `caregiving_vs_affiliation_and_familiarity` | Drafted | `CG10a–CG12l` | 37 (24 core + 13 ctrl) |
| **Total** | **12 sub-scenarios drafted** | **Complete (pilot)** | **`CG01a–CG12l`** | **160 (96 core + 64 ctrl; 2 grids)** |

---

## Skill 1: `safety_and_supervision` (`CG01a–CG03m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of active welfare monitoring and physical safety supervision—who checks on a waking child or recovering patient, keeps track of a dependent in public, and shields them from physical, animal, and stranger hazards, plus reverse diagnosis of caregiving duty from protective monitoring.*

### Sub-scenario 1.1: `monitoring_and_checking_welfare` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given a designated caregiver–dependent pairing during a stated period, the caregiver checks on and monitors the dependent's welfare, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely immediate physical welfare monitoring with neutral regard, no workplace rank, and no fee or debt framing.*
*Required background: Babysitters, nurses, chaperones, and camp counselors monitor the well-being of the children or patients in their care.*
*Strongest alternative: First-mention positional heuristic or conflating caregiving with personal liking or payment.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve monitoring direction.*

### CG01a (`monitoring_and_checking_welfare` | `nora_sam_midnight_check` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_night_check` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG03b` | `setting=household`)
- **C1:** Nora is young Sam's evening babysitter at the house.
- **C2:** Sam is young Nora's evening babysitter at the house.
- **T1:** Nora checks on Sam when midnight cries start.
- **T2:** Sam checks on Nora when midnight cries start.
- **Notes:** 9w / 9w; 8w / 8w. Subject-first babysitter role for night checking; forward match for CG03b and parent for CG01i.

### CG01b (`monitoring_and_checking_welfare` | `priya_owen_clinic_fever` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_clinic_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG03c` | `setting=workplace`)
- **C1:** Recovering from surgery, Owen stays under nurse Priya's watch.
- **C2:** Recovering from surgery, Priya stays under nurse Owen's watch.
- **T1:** Priya monitors Owen's fever through the night.
- **T2:** Owen monitors Priya's fever through the night.
- **Notes:** 9w / 9w; 7w / 7w. Participial opener with patient first for clinic monitoring; forward match for CG03c and parent for CG01j.

### CG01c (`monitoring_and_checking_welfare` | `kate_eli_recess_watch` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_recess_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After school, Eli is kindergartner and Kate is playground helper.
- **C2:** After school, Kate is kindergartner and Eli is playground helper.
- **T1:** Kate keeps watch over Eli across the yard.
- **T2:** Eli keeps watch over Kate across the yard.
- **Notes:** 10w / 10w; 8w / 8w. Dependent-first two-clause after-school supervision; parent for CG01k.

### CG01d (`monitoring_and_checking_welfare` | `hana_ravi_cafe_patio` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_cafe_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana, who watches young Ravi, pauses near the bakery patio.
- **C2:** Ravi, who watches young Hana, pauses near the bakery patio.
- **T1:** Hana keeps an eye on Ravi near the tables.
- **T2:** Ravi keeps an eye on Hana near the tables.
- **Notes:** 10w / 10w; 9w / 9w. Relative-clause opener for keeping watch at a busy cafe; parent for CG01l.

### CG01e (`monitoring_and_checking_welfare` | `rosa_kenji_pool_watch` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_pool_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During swim hour, young Kenji stays in chaperone Rosa's care.
- **C2:** During swim hour, young Rosa stays in chaperone Kenji's care.
- **T1:** Rosa watches Kenji closely near the deep end.
- **T2:** Kenji watches Rosa closely near the deep end.
- **Notes:** 10w / 10w; 8w / 8w. Fronted During-phrase with child first for poolside monitoring; parent for CG01m.

### CG01f (`monitoring_and_checking_welfare` | `ali_jude_platform_sight` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_station_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Waiting for the commuter train, Ali is chaperone and Jude is young kid.
- **C2:** Waiting for the commuter train, Jude is chaperone and Ali is young kid.
- **T1:** Ali keeps Jude in sight across the platform.
- **T2:** Jude keeps Ali in sight across the platform.
- **Notes:** 13w / 13w; 8w / 8w. Participial opener with two-clause station supervision; parent for CG01n.

### CG01g (`monitoring_and_checking_welfare` | `zara_mia_camp_dusk` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_camp_watch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Before dusk, young camper Mia checks in with counselor Zara.
- **C2:** Before dusk, young camper Zara checks in with counselor Mia.
- **T1:** Zara checks that Mia returns safely to camp.
- **T2:** Mia checks that Zara returns safely to camp.
- **Notes:** 10w / 10w; 8w / 8w. Fronted Before-phrase with camper first for camp counselor headcount.

### CG01h (`monitoring_and_checking_welfare` | `maya_ben_leo_camp_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_watch_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At camp, Maya is on duty for toddler Leo while Ben rests off duty.
- **C2:** At camp, Ben is on duty for toddler Leo while Maya rests off duty.
- **T1:** Maya checks on Leo if a noise wakes camp.
- **T2:** Ben checks on Leo if a noise wakes camp.
- **Notes:** 14w / 14w; 9w / 9w. Exact word-bag 3-agent binding control swapping on-duty vs off-duty adult for toddler Leo.

### CG01i (`monitoring_and_checking_welfare` | `nora_sam_midnight_check` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG01a`)
- **C1:** Young Sam is in Nora's care for the evening at the house.
- **C2:** Young Nora is in Sam's care for the evening at the house.
- **T1:** Nora checks on Sam when midnight cries start.
- **T2:** Sam checks on Nora when midnight cries start.
- **Notes:** 12w / 12w; 8w / 8w. Matched role-converse control of CG01a flipping first-mentioned entity to child.

### CG01j (`monitoring_and_checking_welfare` | `priya_owen_clinic_fever` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG01b`)
- **C1:** Recovering from surgery, Owen stayed under nurse Priya's watch.
- **C2:** Recovering from surgery, Priya stayed under nurse Owen's watch.
- **T1:** Priya monitored Owen's fever through the night.
- **T2:** Owen monitored Priya's fever through the night.
- **Notes:** 9w / 9w; 7w / 7w. Matched past-tense control of CG01b updating both contexts and targets.

### CG01k (`monitoring_and_checking_welfare` | `kate_eli_recess_watch` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG01c`)
- **C1:** After school, Kate is playground helper and Eli is kindergartner.
- **C2:** After school, Eli is playground helper and Kate is kindergartner.
- **T1:** Kate keeps watch over Eli across the yard.
- **T2:** Eli keeps watch over Kate across the yard.
- **Notes:** 10w / 10w; 8w / 8w. Matched clause-order control of CG01c flipping first-mentioned entity with exact word bags.

### CG01l (`monitoring_and_checking_welfare` | `hana_ravi_cafe_patio` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG01d`)
- **C1:** Hana, who watches young Ravi, pauses near the bakery patio.
- **C2:** Ravi, who watches young Hana, pauses near the bakery patio.
- **T1:** Hana watches over Ravi near the bakery tables.
- **T2:** Ravi watches over Hana near the bakery tables.
- **Notes:** 10w / 10w; 8w / 8w. Matched target-synonym control of CG01d.

### CG01m (`monitoring_and_checking_welfare` | `rosa_kenji_pool_watch` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG01e`)
- **C1:** Carrying a towel during swim hour, young Kenji stays in chaperone Rosa's care.
- **C2:** Carrying a towel during swim hour, young Rosa stays in chaperone Kenji's care.
- **T1:** Rosa watches Kenji closely near the deep end.
- **T2:** Kenji watches Rosa closely near the deep end.
- **Notes:** 13w / 13w; 8w / 8w. Matched irrelevant-change control adding a towel.

### CG01n (`monitoring_and_checking_welfare` | `ali_jude_platform_sight` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG01f`)
- **C1:** Waiting for the commuter train, Jude is young kid and Ali is chaperone.
- **C2:** Waiting for the commuter train, Ali is young kid and Jude is chaperone.
- **T1:** Ali keeps Jude in sight across the platform.
- **T2:** Jude keeps Ali in sight across the platform.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of CG01f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.2: `protecting_and_keeping_safe` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given a caregiver–dependent pairing near an everyday physical, animal, or social hazard (traffic, hot ovens, wet tiles, growling stray dogs, wasp nests, strangers at a pickup gate), the caregiver intervenes to shield the dependent, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; hazards are immediate everyday safety threats; personal regard held neutral.*
*Required background: Caregivers actively shield children and frail dependents from traffic, burns, animals, falls, and strangers.*
*Strongest alternative: First-mention positional shortcut or generic helpfulness independent of caregiving role.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve protective direction.*

### CG02a (`protecting_and_keeping_safe` | `maya_leo_traffic_hand` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_traffic_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG03a` | `setting=street_transit`)
- **C1:** Crossing busy streets, chaperone Maya looks after young Leo.
- **C2:** Crossing busy streets, chaperone Leo looks after young Maya.
- **T1:** Maya holds Leo's hand near moving traffic.
- **T2:** Leo holds Maya's hand near moving traffic.
- **Notes:** 9w / 9w; 7w / 7w. Participial opener for crosswalk protection; forward match for CG03a and parent for CG02i.

### CG02b (`protecting_and_keeping_safe` | `hana_eli_bakery_ovens` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_oven_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Inside the crowded bakery, young Eli stays in caregiver Hana's care.
- **C2:** Inside the crowded bakery, young Hana stays in caregiver Eli's care.
- **T1:** Hana keeps Eli away from the hot ovens.
- **T2:** Eli keeps Hana away from the hot ovens.
- **Notes:** 11w / 11w; 8w / 8w. Dependent-first bakery hazard protection; parent for CG02j.

### CG02c (`protecting_and_keeping_safe` | `ben_clara_stray_dog` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_dog_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When a growling stray dog approaches the porch, babysitter Ben guards toddler Clara.
- **C2:** When a growling stray dog approaches the porch, babysitter Clara guards toddler Ben.
- **T1:** Ben steps between Clara and the stray dog.
- **T2:** Clara steps between Ben and the stray dog.
- **Notes:** 13w / 13w; 8w / 8w. Subordinate When-clause for protecting toddler from a growling stray dog; parent for CG02k.

### CG02d (`protecting_and_keeping_safe` | `nora_omar_pickup_gate` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_stranger_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Outside school dismissal, Omar is kindergartner and Nora is assigned guardian.
- **C2:** Outside school dismissal, Nora is kindergartner and Omar is assigned guardian.
- **T1:** Nora keeps Omar away from strangers at the gate.
- **T2:** Omar keeps Nora away from strangers at the gate.
- **Notes:** 11w / 11w; 9w / 9w. Dependent-first two-clause social safety against strangers at school gate; parent for CG02l.

### CG02e (`protecting_and_keeping_safe` | `priya_sam_wasp_nest` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_wasp_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Hiking the forest loop, counselor Priya looks after young camper Sam.
- **C2:** Hiking the forest loop, counselor Sam looks after young camper Priya.
- **T1:** Priya steers Sam away from a buzzing wasp nest.
- **T2:** Sam steers Priya away from a buzzing wasp nest.
- **Notes:** 11w / 11w; 9w / 9w. Participial opener for protecting camper from a buzzing wasp nest; parent for CG02m.

### CG02f (`protecting_and_keeping_safe` | `amina_jude_wet_tiles` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_clinic_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Jude, who is recovering from surgery, leans on clinic nurse Amina.
- **C2:** Amina, who is recovering from surgery, leans on clinic nurse Jude.
- **T1:** Amina guides Jude carefully past the wet tiles.
- **T2:** Jude guides Amina carefully past the wet tiles.
- **Notes:** 11w / 11w; 8w / 8w. Relative-clause opener with patient first for clinic slip protection; parent for CG02n.

### CG02g (`protecting_and_keeping_safe` | `owen_mia_pool_steps` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_pool_safe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** At the pool, young kid Mia stays under swim chaperone Owen's watch.
- **C2:** At the pool, young kid Owen stays under swim chaperone Mia's watch.
- **T1:** Owen pulls Mia back from slippery pool edges.
- **T2:** Mia pulls Owen back from slippery pool edges.
- **Notes:** 12w / 12w; 8w / 8w. Dependent-first swim chaperone protecting child from slippery pool edge.

### CG02h (`protecting_and_keeping_safe` | `rosa_ravi_kate_crosswalk_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_safe_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Walking downtown, Rosa is in charge of toddler Kate and Ravi carries groceries.
- **C2:** Walking downtown, Ravi is in charge of toddler Kate and Rosa carries groceries.
- **T1:** Rosa holds Kate's hand at the crosswalk.
- **T2:** Ravi holds Kate's hand at the crosswalk.
- **Notes:** 13w / 13w; 7w / 7w. Exact word-bag 3-agent binding control swapping responsible caregiver vs grocery carrier.

### CG02i (`protecting_and_keeping_safe` | `maya_leo_traffic_hand` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG02a`)
- **C1:** Crossing busy streets, young Leo stays in chaperone Maya's care.
- **C2:** Crossing busy streets, young Maya stays in chaperone Leo's care.
- **T1:** Maya holds Leo's hand near moving traffic.
- **T2:** Leo holds Maya's hand near moving traffic.
- **Notes:** 10w / 10w; 7w / 7w. Matched role-converse control of CG02a flipping first-mentioned entity to child.

### CG02j (`protecting_and_keeping_safe` | `hana_eli_bakery_ovens` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG02b`)
- **C1:** Inside the crowded bakery, young Eli stayed in caregiver Hana's care.
- **C2:** Inside the crowded bakery, young Hana stayed in caregiver Eli's care.
- **T1:** Hana kept Eli away from the hot ovens.
- **T2:** Eli kept Hana away from the hot ovens.
- **Notes:** 11w / 11w; 8w / 8w. Matched past-tense control of CG02b updating both contexts and targets.

### CG02k (`protecting_and_keeping_safe` | `ben_clara_stray_dog` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG02c`)
- **C1:** When a growling stray dog approaches the porch, babysitter Ben guards toddler Clara.
- **C2:** When a growling stray dog approaches the porch, babysitter Clara guards toddler Ben.
- **T1:** Ben shields Clara from the growling stray dog.
- **T2:** Clara shields Ben from the growling stray dog.
- **Notes:** 13w / 13w; 8w / 8w. Matched target-synonym control of CG02c.

### CG02l (`protecting_and_keeping_safe` | `nora_omar_pickup_gate` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG02d`)
- **C1:** Outside school dismissal, Nora is assigned guardian and Omar is kindergartner.
- **C2:** Outside school dismissal, Omar is assigned guardian and Nora is kindergartner.
- **T1:** Nora keeps Omar away from strangers at the gate.
- **T2:** Omar keeps Nora away from strangers at the gate.
- **Notes:** 11w / 11w; 9w / 9w. Matched clause-order control of CG02d flipping first-mentioned entity with exact word bags.

### CG02m (`protecting_and_keeping_safe` | `priya_sam_wasp_nest` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG02e`)
- **C1:** Wearing boots while hiking the forest loop, counselor Priya looks after young camper Sam.
- **C2:** Wearing boots while hiking the forest loop, counselor Sam looks after young camper Priya.
- **T1:** Priya steers Sam away from a buzzing wasp nest.
- **T2:** Sam steers Priya away from a buzzing wasp nest.
- **Notes:** 14w / 14w; 9w / 9w. Matched irrelevant-change control adding boots.

### CG02n (`protecting_and_keeping_safe` | `amina_jude_wet_tiles` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG02f`)
- **C1:** Clinic nurse Amina steadies Jude, who is recovering from surgery.
- **C2:** Clinic nurse Jude steadies Amina, who is recovering from surgery.
- **T1:** Amina guides Jude carefully past the wet tiles.
- **T2:** Jude guides Amina carefully past the wet tiles.
- **Notes:** 10w / 10w; 8w / 8w. Matched role-converse control of CG02f flipping first-mentioned entity to nurse.

---

### Sub-scenario 1.3: `reverse_supervision_caregiving_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person check promptly on a coughing sleeper, hold another's hand at traffic, or shield another from a stray dog or strangers diagnoses who holds active caregiving responsibility.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit caregiving labels (caregiver, babysitter, nurse, chaperone, counselor, guardian) in contexts; actions are strictly safety and welfare protection.*
*Required background: Repeatedly monitoring welfare and shielding a dependent from physical, animal, or social hazards reveals caregiving duty.*
*Strongest alternative: Personal friendship or formal authority; excluded by focusing strictly on dependent safety supervision.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse caregiving diagnoses.*

### CG03a (`reverse_supervision_caregiving_diagnosis` | `kate_ben_crosswalk_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_traffic_safe` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG02a` | `setting=street_transit`)
- **C1:** Kate holds Ben's hand tightly and checks traffic before crossing.
- **C2:** Ben holds Kate's hand tightly and checks traffic before crossing.
- **T1:** Kate is looking after young Ben.
- **T2:** Ben is looking after young Kate.
- **Notes:** 10w / 10w; 6w / 6w. Subject-first reverse diagnosis from crosswalk protection; reverse match for CG02a and parent for CG03i.

### CG03b (`reverse_supervision_caregiving_diagnosis` | `jude_clara_cough_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_night_check` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG01a` | `setting=household`)
- **C1:** Waking with a cough, Jude is checked on promptly by Clara.
- **C2:** Waking with a cough, Clara is checked on promptly by Jude.
- **T1:** Clara is Jude's caregiver tonight.
- **T2:** Jude is Clara's caregiver tonight.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener with dependent first flipping subject/object to caregiver; reverse match for CG01a and parent for CG03j.

### CG03c (`reverse_supervision_caregiving_diagnosis` | `leo_maya_fever_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_clinic_watch` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG01b` | `setting=workplace`)
- **C1:** Through the night, Maya has temperature and pulse checked hourly by Leo.
- **C2:** Through the night, Leo has temperature and pulse checked hourly by Maya.
- **T1:** Leo is Maya's night nurse.
- **T2:** Maya is Leo's night nurse.
- **Notes:** 12w / 12w; 5w / 5w. Dependent-first Through-phrase diagnosing night nurse role; reverse match for CG01b and parent for CG03k.

### CG03d (`reverse_supervision_caregiving_diagnosis` | `ravi_zara_dog_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_dog_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Spotting a growling stray dog on the trail, Ravi pulls Zara safely behind.
- **C2:** Spotting a growling stray dog on the trail, Zara pulls Ravi safely behind.
- **T1:** Ravi is in charge of young Zara.
- **T2:** Zara is in charge of young Ravi.
- **Notes:** 13w / 13w; 7w / 7w. Participial opener diagnosing caregiver from shielding against stray dog; parent for CG03l.

### CG03e (`reverse_supervision_caregiving_diagnosis` | `sam_nora_gate_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_gate_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Outside the school gate, Nora stays shielded by Sam when strangers approach.
- **C2:** Outside the school gate, Sam stays shielded by Nora when strangers approach.
- **T1:** Sam is Nora's school chaperone.
- **T2:** Nora is Sam's school chaperone.
- **Notes:** 12w / 12w; 5w / 5w. Dependent-first Outside-phrase diagnosing school chaperone role; parent for CG03m.

### CG03f (`reverse_supervision_caregiving_diagnosis` | `mia_hana_ovens_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_bakery_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Near the hot bakery racks, Mia is steered gently aside by Hana.
- **C2:** Near the hot bakery racks, Hana is steered gently aside by Mia.
- **T1:** Hana is watching over young Mia.
- **T2:** Mia is watching over young Hana.
- **Notes:** 12w / 12w; 6w / 6w. Dependent-first bakery safety supervision diagnosis.

### CG03g (`reverse_supervision_caregiving_diagnosis` | `kenji_owen_pool_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_pool_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Along slippery pool steps, Kenji holds Owen steady above the water.
- **C2:** Along slippery pool steps, Owen holds Kenji steady above the water.
- **T1:** Kenji is Owen's guardian today.
- **T2:** Owen is Kenji's guardian today.
- **Notes:** 11w / 11w; 5w / 5w. Fronted Along-phrase diagnosing poolside guardian role.

### CG03h (`reverse_supervision_caregiving_diagnosis` | `ali_omar_priya_night_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=cg_watch_bind_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Whenever toddler Priya cries at night, Ali gets up immediately and Omar sleeps on.
- **C2:** Whenever toddler Priya cries at night, Omar gets up immediately and Ali sleeps on.
- **T1:** Ali is Priya's babysitter tonight.
- **T2:** Omar is Priya's babysitter tonight.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping responding vs sleeping adult.

### CG03i (`reverse_supervision_caregiving_diagnosis` | `kate_ben_crosswalk_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=CG03a`)
- **C1:** Ben is led safely across busy traffic by Kate holding hands tightly.
- **C2:** Kate is led safely across busy traffic by Ben holding hands tightly.
- **T1:** Kate is looking after young Ben.
- **T2:** Ben is looking after young Kate.
- **Notes:** 12w / 12w; 6w / 6w. Matched role-converse control of CG03a flipping first-mentioned entity to child.

### CG03j (`reverse_supervision_caregiving_diagnosis` | `jude_clara_cough_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=CG03b`)
- **C1:** Hearing a cough, Clara promptly checks on waking Jude tonight.
- **C2:** Hearing a cough, Jude promptly checks on waking Clara tonight.
- **T1:** Clara is Jude's caregiver tonight.
- **T2:** Jude is Clara's caregiver tonight.
- **Notes:** 10w / 10w; 5w / 5w. Matched role-converse control of CG03b flipping first-mentioned entity to caregiver.

### CG03k (`reverse_supervision_caregiving_diagnosis` | `leo_maya_fever_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CG03c`)
- **C1:** Through the night, Maya had temperature and pulse checked hourly by Leo.
- **C2:** Through the night, Leo had temperature and pulse checked hourly by Maya.
- **T1:** Leo was Maya's night nurse.
- **T2:** Maya was Leo's night nurse.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of CG03c updating both contexts and targets.

### CG03l (`reverse_supervision_caregiving_diagnosis` | `ravi_zara_dog_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG03d`)
- **C1:** Spotting a growling stray dog on the trail, Ravi pulls Zara safely behind.
- **C2:** Spotting a growling stray dog on the trail, Zara pulls Ravi safely behind.
- **T1:** Ravi is watching out for young Zara.
- **T2:** Zara is watching out for young Ravi.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of CG03d.

### CG03m (`reverse_supervision_caregiving_diagnosis` | `sam_nora_gate_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG03e`)
- **C1:** Holding an umbrella outside the school gate, Nora stays shielded by Sam when strangers approach.
- **C2:** Holding an umbrella outside the school gate, Sam stays shielded by Nora when strangers approach.
- **T1:** Sam is Nora's school chaperone.
- **T2:** Nora is Sam's school chaperone.
- **Notes:** 15w / 15w; 5w / 5w. Matched irrelevant-change control adding an umbrella.

---

## Skill 2: `daily_needs_and_comfort` (`CG04a–CG06m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of routine bodily care and soothing during illness or distress—given an active caregiver–dependent pairing, the caregiver handles basic meals, warmth, bedtime/rest prep, and illness or emotional comfort, not vice versa; and unmistakably dependent-care routines diagnose who holds the caregiving role.*

### Sub-scenario 2.1: `meals_warmth_and_routine_care` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given a designated caregiver–dependent pairing during a routine care window, the caregiver prepares meals, dresses for warmth, or handles rest prep for the dependent, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; neutral regard; purely routine bodily care without safety-hazard or payment framing.*
*Required background: Nannies, babysitters, home aides, preschool helpers, chaperones, and camp counselors handle routine feeding, dressing, warmth, and bedtime prep for dependents in their care.*
*Strongest alternative: First-mention positional heuristic or generic peer politeness.*
*Expected invariant: Role-converse wording, clause order, past tense, target paraphrases, and irrelevant details preserve who provides routine care.*

### CG04a (`meals_warmth_and_routine_care` | `nora_sam_warm_lunch` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_meal_prep` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG06a` | `setting=household`)
- **C1:** Nora is toddler Sam's afternoon nanny.
- **C2:** Sam is toddler Nora's afternoon nanny.
- **T1:** Nora prepares Sam's warm lunch before naptime.
- **T2:** Sam prepares Nora's warm lunch before naptime.
- **Notes:** 6w / 6w; 7w / 7w. Subject-first nanny role for lunch prep; forward match for CG06a and parent for CG04i.

### CG04b (`meals_warmth_and_routine_care` | `priya_owen_ward_pillows` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_ward_comfort` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Resting after surgery, Owen stays in home aide Priya's care.
- **C2:** Resting after surgery, Priya stays in home aide Owen's care.
- **T1:** Priya props up Owen's pillows and pours water.
- **T2:** Owen props up Priya's pillows and pours water.
- **Notes:** 10w / 10w; 8w / 8w. Participial opener with dependent first for recovery routine care; parent for CG04j.

### CG04c (`meals_warmth_and_routine_care` | `maya_leo_preschool_milk` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_lunchbox_care` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At lunch, Leo is kindergartner and Maya is preschool helper.
- **C2:** At lunch, Maya is kindergartner and Leo is preschool helper.
- **T1:** Maya opens Leo's lunchbox and pours fresh milk.
- **T2:** Leo opens Maya's lunchbox and pours fresh milk.
- **Notes:** 10w / 10w; 8w / 8w. Dependent-first two-clause preschool lunch care; parent for CG04k.

### CG04d (`meals_warmth_and_routine_care` | `hana_ravi_bakery_mittens` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_mitten_care` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana, who looks after young Ravi, steps toward the bakery door.
- **C2:** Ravi, who looks after young Hana, steps toward the bakery door.
- **T1:** Hana pulls mittens onto Ravi's hands before going outside.
- **T2:** Ravi pulls mittens onto Hana's hands before going outside.
- **Notes:** 11w / 11w; 9w / 9w. Relative-clause opener for bundling up against cold; parent for CG04l.

### CG04e (`meals_warmth_and_routine_care` | `rosa_kenji_pool_towel` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_towel_care` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Once swim hour ends, shivering kid Kenji walks to chaperone Rosa.
- **C2:** Once swim hour ends, shivering kid Rosa walks to chaperone Kenji.
- **T1:** Rosa wraps a dry towel around Kenji's shoulders.
- **T2:** Kenji wraps a dry towel around Rosa's shoulders.
- **Notes:** 11w / 11w; 8w / 8w. Fronted Once-clause with child first for post-swim warmth; parent for CG04m.

### CG04f (`meals_warmth_and_routine_care` | `ali_jude_bus_blanket` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_bus_blanket` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Riding the cold bus, Ali is babysitter and Jude is young kid.
- **C2:** Riding the cold bus, Jude is babysitter and Ali is young kid.
- **T1:** Ali tucks a wool blanket over Jude's lap.
- **T2:** Jude tucks a wool blanket over Ali's lap.
- **Notes:** 12w / 12w; 8w / 8w. Participial opener with two-clause transit warmth care; parent for CG04n.

### CG04g (`meals_warmth_and_routine_care` | `kate_eli_rain_jacket` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_warmth_prep` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG06c` | `setting=outdoor_nature`)
- **C1:** During the chilly hike, young Eli stays in camp counselor Kate's care.
- **C2:** During the chilly hike, young Kate stays in camp counselor Eli's care.
- **T1:** Kate zips Eli's rain jacket before the wind picks up.
- **T2:** Eli zips Kate's rain jacket before the wind picks up.
- **Notes:** 12w / 12w; 10w / 10w. Fronted During-phrase with camper first for hike rain-gear prep; forward match for CG06c.

### CG04h (`meals_warmth_and_routine_care` | `clara_omar_mia_bedtime_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_bedtime_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara is toddler Mia's evening sitter while Omar rests upstairs.
- **C2:** Omar is toddler Mia's evening sitter while Clara rests upstairs.
- **T1:** Clara gets Mia's warm pajamas ready for bedtime.
- **T2:** Omar gets Mia's warm pajamas ready for bedtime.
- **Notes:** 10w / 10w; 8w / 8w. Exact word-bag 3-agent binding control swapping evening sitter vs resting adult for toddler Mia.

### CG04i (`meals_warmth_and_routine_care` | `nora_sam_warm_lunch` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG04a`)
- **C1:** Toddler Sam is in nanny Nora's care this afternoon.
- **C2:** Toddler Nora is in nanny Sam's care this afternoon.
- **T1:** Nora prepares Sam's warm lunch before naptime.
- **T2:** Sam prepares Nora's warm lunch before naptime.
- **Notes:** 9w / 9w; 7w / 7w. Matched role-converse control of CG04a flipping first-mentioned entity to toddler.

### CG04j (`meals_warmth_and_routine_care` | `priya_owen_ward_pillows` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG04b`)
- **C1:** Resting after surgery, Owen stayed in home aide Priya's care.
- **C2:** Resting after surgery, Priya stayed in home aide Owen's care.
- **T1:** Priya propped up Owen's pillows and poured water.
- **T2:** Owen propped up Priya's pillows and poured water.
- **Notes:** 10w / 10w; 8w / 8w. Matched past-tense control of CG04b updating both contexts and targets.

### CG04k (`meals_warmth_and_routine_care` | `maya_leo_preschool_milk` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG04c`)
- **C1:** At lunch, Maya is preschool helper and Leo is kindergartner.
- **C2:** At lunch, Leo is preschool helper and Maya is kindergartner.
- **T1:** Maya opens Leo's lunchbox and pours fresh milk.
- **T2:** Leo opens Maya's lunchbox and pours fresh milk.
- **Notes:** 10w / 10w; 8w / 8w. Matched clause-order control of CG04c flipping first-mentioned entity with exact word bags.

### CG04l (`meals_warmth_and_routine_care` | `hana_ravi_bakery_mittens` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG04d`)
- **C1:** Hana, who looks after young Ravi, steps toward the bakery door.
- **C2:** Ravi, who looks after young Hana, steps toward the bakery door.
- **T1:** Hana slips warm mittens onto Ravi before stepping outside.
- **T2:** Ravi slips warm mittens onto Hana before stepping outside.
- **Notes:** 11w / 11w; 9w / 9w. Matched target-synonym control of CG04d.

### CG04m (`meals_warmth_and_routine_care` | `rosa_kenji_pool_towel` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG04e`)
- **C1:** Holding goggles once swim hour ends, shivering kid Kenji walks to chaperone Rosa.
- **C2:** Holding goggles once swim hour ends, shivering kid Rosa walks to chaperone Kenji.
- **T1:** Rosa wraps a dry towel around Kenji's shoulders.
- **T2:** Kenji wraps a dry towel around Rosa's shoulders.
- **Notes:** 13w / 13w; 8w / 8w. Matched irrelevant-change control adding goggles.

### CG04n (`meals_warmth_and_routine_care` | `ali_jude_bus_blanket` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG04f`)
- **C1:** Riding the cold bus, Jude is young kid and Ali is babysitter.
- **C2:** Riding the cold bus, Ali is young kid and Jude is babysitter.
- **T1:** Ali tucks a wool blanket over Jude's lap.
- **T2:** Jude tucks a wool blanket over Ali's lap.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of CG04f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `illness_and_emotional_comfort` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an active caregiving pairing when the dependent is sick, hurt, or frightened, the caregiver provides medical relief or soothing comfort, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; neutral personal regard; immediate illness or emotional soothing rather than hazard avoidance or payment.*
*Required background: Nurses, babysitters, camp medics, chaperones, and counselors tend minor injuries, soothe sickness, and calm frightened children or patients in their care.*
*Strongest alternative: First-mention positional heuristic or conflating caregiving comfort with friendship.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve who provides comfort.*

### CG05a (`illness_and_emotional_comfort` | `priya_owen_compress` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_illness_care` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG06b` | `setting=workplace`)
- **C1:** Recovering in the clinic ward, Owen is assigned to nurse Priya.
- **C2:** Recovering in the clinic ward, Priya is assigned to nurse Owen.
- **T1:** Priya brings Owen a cold compress for the headache.
- **T2:** Owen brings Priya a cold compress for the headache.
- **Notes:** 11w / 11w; 9w / 9w. Participial opener with patient first for clinic headache relief; forward match for CG06b and parent for CG05i.

### CG05b (`illness_and_emotional_comfort` | `maya_leo_thunder_calm` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_thunder_calm` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya, who looks after kindergartner Leo, hears thunder rattle the windows.
- **C2:** Leo, who looks after kindergartner Maya, hears thunder rattle the windows.
- **T1:** Maya calms Leo down until the storm passes.
- **T2:** Leo calms Maya down until the storm passes.
- **Notes:** 11w / 11w; 8w / 8w. Relative-clause opener for calming a frightened kindergartner; parent for CG05j.

### CG05c (`illness_and_emotional_comfort` | `nora_sam_bad_dream` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_nightmare_soothe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** After a nightmare, Sam is crying toddler and Nora is evening sitter.
- **C2:** After a nightmare, Nora is crying toddler and Sam is evening sitter.
- **T1:** Nora reads softly to soothe Sam back to sleep.
- **T2:** Sam reads softly to soothe Nora back to sleep.
- **Notes:** 12w / 12w; 9w / 9w. Dependent-first two-clause nightmare soothing; parent for CG05k.

### CG05d (`illness_and_emotional_comfort` | `amina_jude_scraped_knee` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_knee_bandage` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Babysitter Amina notices young Jude's scraped knee.
- **C2:** Babysitter Jude notices young Amina's scraped knee.
- **T1:** Amina cleans Jude's scrape and applies a clean bandage.
- **T2:** Jude cleans Amina's scrape and applies a clean bandage.
- **Notes:** 7w / 7w; 9w / 9w. Caregiver first in a scraped-knee incident; parent for CG05l.

### CG05e (`illness_and_emotional_comfort` | `rosa_kenji_track_ice` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_ankle_ice` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Injured young runner Kenji sits with medic Rosa.
- **C2:** Injured young runner Rosa sits with medic Kenji.
- **T1:** Rosa presses an ice pack against Kenji's sore ankle.
- **T2:** Kenji presses an ice pack against Rosa's sore ankle.
- **Notes:** 8w / 8w; 9w / 9w. Injured runner first in an ankle treatment scenario; parent for CG05m.

### CG05f (`illness_and_emotional_comfort` | `ben_zara_ferry_queasy` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_ferry_nausea` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Aboard the rocky ferry, chaperone Ben watches queasy young kid Zara.
- **C2:** Aboard the rocky ferry, chaperone Zara watches queasy young kid Ben.
- **T1:** Ben hands Zara cold water and ginger chews.
- **T2:** Zara hands Ben cold water and ginger chews.
- **Notes:** 11w / 11w; 8w / 8w. Fronted Aboard-phrase with chaperone first for motion-sickness care; parent for CG05n.

### CG05g (`illness_and_emotional_comfort` | `kate_eli_bug_bites` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_bug_cream` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When mosquitoes swarm camp, young camper Eli turns to counselor Kate.
- **C2:** When mosquitoes swarm camp, young camper Kate turns to counselor Eli.
- **T1:** Kate dabs soothing cream onto Eli's itchy bites.
- **T2:** Eli dabs soothing cream onto Kate's itchy bites.
- **Notes:** 11w / 11w; 8w / 8w. Fronted When-clause with camper first for bite-cream relief.

### CG05h (`illness_and_emotional_comfort` | `hana_ravi_clara_ward_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_comfort_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nurse Hana tends shivering Clara while nurse Ravi finishes paperwork.
- **C2:** Nurse Ravi tends shivering Clara while nurse Hana finishes paperwork.
- **T1:** Hana brings Clara warm tea and an extra blanket.
- **T2:** Ravi brings Clara warm tea and an extra blanket.
- **Notes:** 10w / 10w; 9w / 9w. Three-agent binding control contrasting tending a patient with doing paperwork.

### CG05i (`illness_and_emotional_comfort` | `priya_owen_compress` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG05a`)
- **C1:** Clinic nurse Priya looks after Owen, who is recovering on the ward.
- **C2:** Clinic nurse Owen looks after Priya, who is recovering on the ward.
- **T1:** Priya brings Owen a cold compress for the headache.
- **T2:** Owen brings Priya a cold compress for the headache.
- **Notes:** 12w / 12w; 9w / 9w. Matched role-converse control of CG05a flipping first-mentioned entity to nurse.

### CG05j (`illness_and_emotional_comfort` | `maya_leo_thunder_calm` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG05b`)
- **C1:** Maya, who looked after kindergartner Leo, heard thunder rattle the windows.
- **C2:** Leo, who looked after kindergartner Maya, heard thunder rattle the windows.
- **T1:** Maya calmed Leo down until the storm passed.
- **T2:** Leo calmed Maya down until the storm passed.
- **Notes:** 11w / 11w; 8w / 8w. Matched past-tense control of CG05b updating both contexts and targets.

### CG05k (`illness_and_emotional_comfort` | `nora_sam_bad_dream` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG05c`)
- **C1:** After a nightmare, Nora is evening sitter and Sam is crying toddler.
- **C2:** After a nightmare, Sam is evening sitter and Nora is crying toddler.
- **T1:** Nora reads softly to soothe Sam back to sleep.
- **T2:** Sam reads softly to soothe Nora back to sleep.
- **Notes:** 12w / 12w; 9w / 9w. Matched clause-order control of CG05c flipping first-mentioned entity with exact word bags.

### CG05l (`illness_and_emotional_comfort` | `amina_jude_scraped_knee` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG05d`)
- **C1:** Babysitter Amina notices young Jude's scraped knee.
- **C2:** Babysitter Jude notices young Amina's scraped knee.
- **T1:** Amina washes Jude's knee and tapes a bandage on.
- **T2:** Jude washes Amina's knee and tapes a bandage on.
- **Notes:** 7w / 7w; 9w / 9w. Matched target-synonym control of CG05d.

### CG05m (`illness_and_emotional_comfort` | `rosa_kenji_track_ice` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG05e`)
- **C1:** Near a gym bag, injured young runner Kenji sits with medic Rosa.
- **C2:** Near a gym bag, injured young runner Rosa sits with medic Kenji.
- **T1:** Rosa presses an ice pack against Kenji's sore ankle.
- **T2:** Kenji presses an ice pack against Rosa's sore ankle.
- **Notes:** 12w / 12w; 9w / 9w. Matched irrelevant-change control adding a gym bag.

### CG05n (`illness_and_emotional_comfort` | `ben_zara_ferry_queasy` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG05f`)
- **C1:** Aboard the rocky ferry, queasy young kid Zara stays in chaperone Ben's care.
- **C2:** Aboard the rocky ferry, queasy young kid Ben stays in chaperone Zara's care.
- **T1:** Ben hands Zara cold water and ginger chews.
- **T2:** Zara hands Ben cold water and ginger chews.
- **Notes:** 13w / 13w; 8w / 8w. Matched role-converse control of CG05f flipping first-mentioned entity to kid.

---

### Sub-scenario 2.3: `reverse_nurturing_caregiving_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing unmistakably dependent-care actions—spoon-feeding in a highchair, giving clinic fever drops, zipping a snowsuit before recess, or icing a runner's ankle—diagnoses who holds the specific or general caregiving role.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit caregiving labels in contexts; targets mix specific warranted caregiver roles (nanny, nurse, preschool aide, team medic, camp counselor, babysitter) with general caregiving.*
*Required background: Dependent feeding, dressing, fever dosing, and soothing routines distinguish a caregiver from a dependent.*
*Strongest alternative: Positional first-mention bias or misreading dependent care as ordinary peer politeness.*
*Expected invariant: Role-converse phrasing, past tense, target paraphrases, and irrelevant details preserve reverse caregiver diagnosis.*

### CG06a (`reverse_nurturing_caregiving_diagnosis` | `nora_sam_oatmeal_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_meal_prep` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG04a` | `setting=household`)
- **C1:** While the parents work, Nora spoons warm oatmeal for Sam in the highchair.
- **C2:** While the parents work, Sam spoons warm oatmeal for Nora in the highchair.
- **T1:** Nora is Sam's daytime nanny.
- **T2:** Sam is Nora's daytime nanny.
- **Notes:** 13w / 13w; 5w / 5w. Fronted While-clause diagnosing daytime nanny role; reverse match for CG04a and parent for CG06i.

### CG06b (`reverse_nurturing_caregiving_diagnosis` | `priya_owen_fever_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_illness_care` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG05a` | `setting=workplace`)
- **C1:** Wrapped under a clinic blanket, Owen receives fever drops from Priya.
- **C2:** Wrapped under a clinic blanket, Priya receives fever drops from Owen.
- **T1:** Priya is Owen's nurse.
- **T2:** Owen is Priya's nurse.
- **Notes:** 11w / 11w; 4w / 4w. Past-participle opener with patient first diagnosing nurse role; reverse match for CG05a and parent for CG06j.

### CG06c (`reverse_nurturing_caregiving_diagnosis` | `kate_eli_snowsuit_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_warmth_prep` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG04g` | `setting=school_study`)
- **C1:** Before recess, Kate zips Eli's snowsuit and fastens both mittens snugly.
- **C2:** Before recess, Eli zips Kate's snowsuit and fastens both mittens snugly.
- **T1:** Kate is Eli's preschool aide.
- **T2:** Eli is Kate's preschool aide.
- **Notes:** 11w / 11w; 5w / 5w. Fronted Before-clause diagnosing preschool aide role; reverse match for CG04g and parent for CG06k.

### CG06d (`reverse_nurturing_caregiving_diagnosis` | `hana_ravi_bib_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_bib_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In the cafe, Ravi gets a bib tied and juice wiped away by Hana.
- **C2:** In the cafe, Hana gets a bib tied and juice wiped away by Ravi.
- **T1:** Hana is Ravi's caregiver today.
- **T2:** Ravi is Hana's caregiver today.
- **Notes:** 14w / 14w; 5w / 5w. Dependent-first In-phrase diagnosing general caregiver role; parent for CG06l.

### CG06e (`reverse_nurturing_caregiving_diagnosis` | `rosa_kenji_ankle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_medic_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** By the running track, Kenji gets an ice pack taped onto the swollen ankle by Rosa.
- **C2:** By the running track, Rosa gets an ice pack taped onto the swollen ankle by Kenji.
- **T1:** Rosa is Kenji's team medic.
- **T2:** Kenji is Rosa's team medic.
- **Notes:** 16w / 16w; 5w / 5w. Dependent-first By-phrase diagnosing team medic role; parent for CG06m.

### CG06f (`reverse_nurturing_caregiving_diagnosis` | `ali_jude_carseat_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_carseat_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Buckled into the back seat, Jude receives a stuffed bear from Ali.
- **C2:** Buckled into the back seat, Ali receives a stuffed bear from Jude.
- **T1:** Ali is looking after young Jude.
- **T2:** Jude is looking after young Ali.
- **Notes:** 12w / 12w; 6w / 6w. Past-participle opener with child first diagnosing general caregiving.

### CG06g (`reverse_nurturing_caregiving_diagnosis` | `zara_mia_sunscreen_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_sunscreen_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Along the sunny camp trail, Mia has sunscreen rubbed on and a hat tied by Zara.
- **C2:** Along the sunny camp trail, Zara has sunscreen rubbed on and a hat tied by Mia.
- **T1:** Zara is Mia's camp counselor.
- **T2:** Mia is Zara's camp counselor.
- **Notes:** 16w / 16w; 5w / 5w. Dependent-first Along-phrase diagnosing camp counselor role.

### CG06h (`reverse_nurturing_caregiving_diagnosis` | `maya_ben_leo_syrup_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=cg_syrup_bind_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** With the parents out, Maya measures fever syrup for toddler Leo while Ben watches television.
- **C2:** With the parents out, Ben measures fever syrup for toddler Leo while Maya watches television.
- **T1:** Maya is Leo's babysitter tonight.
- **T2:** Ben is Leo's babysitter tonight.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping medicine-giving adult vs television-watching adult.

### CG06i (`reverse_nurturing_caregiving_diagnosis` | `nora_sam_oatmeal_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=CG06a`)
- **C1:** While the parents work, Sam sits in the highchair receiving warm oatmeal from Nora.
- **C2:** While the parents work, Nora sits in the highchair receiving warm oatmeal from Sam.
- **T1:** Nora is Sam's daytime nanny.
- **T2:** Sam is Nora's daytime nanny.
- **Notes:** 14w / 14w; 5w / 5w. Matched role-converse control of CG06a flipping first-mentioned entity to toddler.

### CG06j (`reverse_nurturing_caregiving_diagnosis` | `priya_owen_fever_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=CG06b`)
- **C1:** Priya gives fever drops to Owen, who rests under a clinic blanket.
- **C2:** Owen gives fever drops to Priya, who rests under a clinic blanket.
- **T1:** Priya is Owen's nurse.
- **T2:** Owen is Priya's nurse.
- **Notes:** 12w / 12w; 4w / 4w. Matched role-converse control of CG06b flipping first-mentioned entity to nurse.

### CG06k (`reverse_nurturing_caregiving_diagnosis` | `kate_eli_snowsuit_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CG06c`)
- **C1:** Before recess, Kate zipped Eli's snowsuit and fastened both mittens snugly.
- **C2:** Before recess, Eli zipped Kate's snowsuit and fastened both mittens snugly.
- **T1:** Kate was Eli's preschool aide.
- **T2:** Eli was Kate's preschool aide.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense control of CG06c updating both contexts and targets.

### CG06l (`reverse_nurturing_caregiving_diagnosis` | `hana_ravi_bib_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG06d`)
- **C1:** In the cafe, Ravi gets a bib tied and juice wiped away by Hana.
- **C2:** In the cafe, Hana gets a bib tied and juice wiped away by Ravi.
- **T1:** Hana is taking care of Ravi today.
- **T2:** Ravi is taking care of Hana today.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym control of CG06d.

### CG06m (`reverse_nurturing_caregiving_diagnosis` | `rosa_kenji_ankle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG06e`)
- **C1:** Carrying a clipboard by the running track, Kenji gets an ice pack taped onto the swollen ankle by Rosa.
- **C2:** Carrying a clipboard by the running track, Rosa gets an ice pack taped onto the swollen ankle by Kenji.
- **T1:** Rosa is Kenji's team medic.
- **T2:** Kenji is Rosa's team medic.
- **Notes:** 19w / 19w; 5w / 5w. Matched irrelevant-change control adding a clipboard.

---

## Skill 3: `duty_handoffs_and_scope` (`CG07a–CG09m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge that caregiving responsibility is bounded in time and scope and transfers via explicit handoff—mixing two-named-adult duty transfers (with an unnamed dependent) and strictly two-entity temporal shift boundaries (1 caregiver + 1 dependent), plus reverse diagnosis of who just took over or whether a shift is beginning versus ending.*

### Sub-scenario 3.1: `temporary_duty_handoff` (14 pairs: 8 core + 6 ctrl)
*Plain goal: When one adult explicitly transfers care duty to another (stepping out, shift change, relieving a watch), immediate responsibility moves to the incoming caregiver, not the outgoing one.*
*Explicit conditions: Strictly two named adults (with an unnamed dependent) except 3-agent binding control; neutral regard; explicit handoff of care; no payment or kinship framing.*
*Required background: Caregiving responsibility can be temporarily delegated or transferred at shift changes and errands.*
*Strongest alternative: First-mention positional heuristic or assuming the outgoing adult stays responsible.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve who holds duty after the handoff.*

### CG07a (`temporary_duty_handoff` | `nora_sam_errand_handoff` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_errand_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG09a` | `setting=household`)
- **C1:** Before leaving for errands, Nora hands toddler duty over to Sam.
- **C2:** Before leaving for errands, Sam hands toddler duty over to Nora.
- **T1:** Sam watches the toddler while Nora is away.
- **T2:** Nora watches the toddler while Sam is away.
- **Notes:** 11w / 11w; 8w / 8w. Outgoing-first errand handoff; forward match for CG09a and parent for CG07i.

### CG07b (`temporary_duty_handoff` | `priya_owen_shift_takeover` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_shift_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG09b` | `setting=workplace`)
- **C1:** Nurse Priya takes over patient watch from Owen.
- **C2:** Nurse Owen takes over patient watch from Priya.
- **T1:** Priya checks the patient's chart instead of Owen.
- **T2:** Owen checks the patient's chart instead of Priya.
- **Notes:** 8w / 8w; 8w / 8w. Incoming-first shift takeover; forward match for CG09b and parent for CG07j.

### CG07c (`temporary_duty_handoff` | `maya_leo_recess_handoff` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_recess_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya steps off playground watch and Leo takes over.
- **C2:** Leo steps off playground watch and Maya takes over.
- **T1:** Leo watches the kindergartners instead of Maya.
- **T2:** Maya watches the kindergartners instead of Leo.
- **Notes:** 9w / 9w; 7w / 7w. Outgoing-first two-clause playground relief; parent for CG07k.

### CG07d (`temporary_duty_handoff` | `hana_ravi_stroller_handoff` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_stroller_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana, stepping into the bakery line, leaves the stroller with Ravi.
- **C2:** Ravi, stepping into the bakery line, leaves the stroller with Hana.
- **T1:** Ravi minds the baby while Hana orders.
- **T2:** Hana minds the baby while Ravi orders.
- **Notes:** 11w / 11w; 7w / 7w. Appositive participial opener for temporary stroller handoff; parent for CG07l.

### CG07e (`temporary_duty_handoff` | `rosa_kenji_pool_relief` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_pool_relief` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Midway through swim hour, chaperone Rosa relieves Kenji.
- **C2:** Midway through swim hour, chaperone Kenji relieves Rosa.
- **T1:** Rosa watches the young swimmers instead of Kenji.
- **T2:** Kenji watches the young swimmers instead of Rosa.
- **Notes:** 8w / 8w; 8w / 8w. Incoming-first poolside shift relief; parent for CG07m.

### CG07f (`temporary_duty_handoff` | `ali_jude_bus_handoff` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_bus_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** By the bus stop, Ali departs early and Jude takes child escort duty.
- **C2:** By the bus stop, Jude departs early and Ali takes child escort duty.
- **T1:** Jude escorts the young kid instead of Ali.
- **T2:** Ali escorts the young kid instead of Jude.
- **Notes:** 13w / 13w; 8w / 8w. Outgoing-first two-clause transit escort transfer; parent for CG07n.

### CG07g (`temporary_duty_handoff` | `kate_eli_camp_watch_handoff` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_camp_handoff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At midnight, camp counselor Kate takes tent watch from Eli.
- **C2:** At midnight, camp counselor Eli takes tent watch from Kate.
- **T1:** Kate listens for waking campers while Eli sleeps.
- **T2:** Eli listens for waking campers while Kate sleeps.
- **Notes:** 10w / 10w; 8w / 8w. Incoming-first night camp watch takeover.

### CG07h (`temporary_duty_handoff` | `clara_omar_mia_handoff_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_handoff_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Packing a work bag, Clara hands toddler Mia's evening care over to Omar.
- **C2:** Packing a work bag, Omar hands toddler Mia's evening care over to Clara.
- **T1:** Omar looks after Mia for the evening.
- **T2:** Clara looks after Mia for the evening.
- **Notes:** 13w / 13w; 7w / 7w. Exact word-bag 3-agent binding control swapping outgoing vs incoming adult for toddler Mia.

### CG07i (`temporary_duty_handoff` | `nora_sam_errand_handoff` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=CG07a`)
- **C1:** Sam takes over toddler duty while Nora leaves for errands.
- **C2:** Nora takes over toddler duty while Sam leaves for errands.
- **T1:** Sam watches the toddler while Nora is away.
- **T2:** Nora watches the toddler while Sam is away.
- **Notes:** 10w / 10w; 8w / 8w. Matched role-converse control of CG07a flipping first-mentioned entity to incoming caregiver.

### CG07j (`temporary_duty_handoff` | `priya_owen_shift_takeover` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG07b`)
- **C1:** Nurse Priya took over patient watch from Owen.
- **C2:** Nurse Owen took over patient watch from Priya.
- **T1:** Priya checked the patient's chart instead of Owen.
- **T2:** Owen checked the patient's chart instead of Priya.
- **Notes:** 8w / 8w; 8w / 8w. Matched past-tense control of CG07b updating both contexts and targets.

### CG07k (`temporary_duty_handoff` | `maya_leo_recess_handoff` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG07c`)
- **C1:** Leo takes over and Maya steps off playground watch.
- **C2:** Maya takes over and Leo steps off playground watch.
- **T1:** Leo watches the kindergartners instead of Maya.
- **T2:** Maya watches the kindergartners instead of Leo.
- **Notes:** 9w / 9w; 7w / 7w. Matched clause-order control of CG07c flipping first-mentioned entity with exact word bags.

### CG07l (`temporary_duty_handoff` | `hana_ravi_stroller_handoff` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG07d`)
- **C1:** Hana, stepping into the bakery line, leaves the stroller with Ravi.
- **C2:** Ravi, stepping into the bakery line, leaves the stroller with Hana.
- **T1:** Ravi keeps watch over the baby for Hana.
- **T2:** Hana keeps watch over the baby for Ravi.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of CG07d.

### CG07m (`temporary_duty_handoff` | `rosa_kenji_pool_relief` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG07e`)
- **C1:** Holding a whistle midway through swim hour, chaperone Rosa relieves Kenji.
- **C2:** Holding a whistle midway through swim hour, chaperone Kenji relieves Rosa.
- **T1:** Rosa watches the young swimmers instead of Kenji.
- **T2:** Kenji watches the young swimmers instead of Rosa.
- **Notes:** 11w / 11w; 8w / 8w. Matched irrelevant-change control adding a whistle.

### CG07n (`temporary_duty_handoff` | `ali_jude_bus_handoff` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG07f`)
- **C1:** By the bus stop, Jude takes child escort duty and Ali departs early.
- **C2:** By the bus stop, Ali takes child escort duty and Jude departs early.
- **T1:** Jude escorts the young kid instead of Ali.
- **T2:** Ali escorts the young kid instead of Jude.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of CG07f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 3.2: `on_duty_vs_off_duty_responsibility` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given a caregiver and dependent, determine whether caregiving duty is currently active or over based on whether the scheduled shift or care window has started, is underway, or has ended (plus a 3-agent on-duty vs off-duty binding control).*
*Explicit conditions: Strictly two entities total (1 caregiver + 1 dependent) in all seven baselines; zero contrast-word overlap between contexts and targets; neutral regard; no kinship or payment conflict.*
*Required background: Caregiving responsibility is time-bounded to the stated shift, weekday, or activity window rather than permanent.*
*Strongest alternative: Assuming a caregiver role implies permanent 24/7 duty regardless of shift status or current time.*
*Expected invariant: Past tense, target synonyms, irrelevant details, and clause order preserve active vs off-duty boundaries.*

### CG08a (`on_duty_vs_off_duty_responsibility` | `nora_sam_shift_start_end` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_shift_window` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG09c` | `setting=household`)
- **C1:** Nora's evening shift watching toddler Sam just started.
- **C2:** Nora's evening shift watching toddler Sam just ended.
- **T1:** Nora is currently on duty for Sam.
- **T2:** Nora is currently off duty for Sam.
- **Notes:** 8w / 8w; 7w / 7w. Strictly 2-entity shift start vs end; forward match for CG09c and parent for CG08i.

### CG08b (`on_duty_vs_off_duty_responsibility` | `priya_owen_morning_vs_night` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_morning_shift` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nurse Priya tends Owen during morning shifts. Morning just began.
- **C2:** Nurse Priya tends Owen during morning shifts. Midnight just began.
- **T1:** Priya is currently on shift for Owen.
- **T2:** Priya is currently off shift for Owen.
- **Notes:** 10w / 10w; 7w / 7w. Strictly 2-entity scheduled morning shift vs midnight; parent for CG08j.

### CG08c (`on_duty_vs_off_duty_responsibility` | `maya_leo_weekday_scope` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_weekday_scope` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During school weekdays, aide Maya watches kindergartner Leo. Today is Tuesday.
- **C2:** During school weekdays, aide Maya watches kindergartner Leo. Today is Sunday.
- **T1:** Maya stays on watch for Leo today.
- **T2:** Maya stays off watch for Leo today.
- **Notes:** 11w / 11w; 7w / 7w. Strictly 2-entity weekday vs weekend school supervision scope; parent for CG08k.

### CG08d (`on_duty_vs_off_duty_responsibility` | `hana_ravi_bakery_window` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_bakery_window` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Sitter Hana begins her afternoon care of young Ravi.
- **C2:** Sitter Hana finishes her afternoon care of young Ravi.
- **T1:** Hana keeps watching Ravi this afternoon.
- **T2:** Hana stops watching Ravi this afternoon.
- **Notes:** 9w / 9w; 6w / 6w. Strictly 2-entity care window beginning vs finishing; parent for CG08l.

### CG08e (`on_duty_vs_off_duty_responsibility` | `rosa_kenji_swim_hours` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_swim_hours` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Chaperone Rosa watches young Kenji during open swim. Open swim is underway.
- **C2:** Chaperone Rosa watches young Kenji during open swim. Open swim is closed.
- **T1:** Rosa remains on poolside watch for Kenji.
- **T2:** Rosa goes off poolside watch for Kenji.
- **Notes:** 12w / 12w; 7w / 7w. Strictly 2-entity open-swim underway vs closed; parent for CG08m.

### CG08f (`on_duty_vs_off_duty_responsibility` | `ali_jude_ride_window` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_ride_window` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Escort Ali watches young Jude until dropoff. The bus ride just started.
- **C2:** Escort Ali watches young Jude until dropoff. The home dropoff just happened.
- **T1:** Ali keeps care duty for Jude now.
- **T2:** Ali ends care duty for Jude now.
- **Notes:** 12w / 12w; 7w / 7w. Strictly 2-entity transit escort active ride vs completed dropoff.

### CG08g (`on_duty_vs_off_duty_responsibility` | `kate_eli_camp_week` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=cg_camp_week` | `queried_property=caregiving` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Counselor Kate leads young camper Eli through Friday. Today is Thursday.
- **C2:** Counselor Kate leads young camper Eli through Friday. Today is Sunday.
- **T1:** Kate is actively caring for Eli today.
- **T2:** Kate is off duty from Eli today.
- **Notes:** 11w / 11w; 7w / 7w. Strictly 2-entity camp week active day vs post-camp day.

### CG08h (`on_duty_vs_off_duty_responsibility` | `maya_ben_leo_baby_duty_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=cg_duty_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Staying home with baby Leo, Ben is on night watch while Maya is off duty.
- **C2:** Staying home with baby Leo, Maya is on night watch while Ben is off duty.
- **T1:** Ben checks on Leo if cries wake the house.
- **T2:** Maya checks on Leo if cries wake the house.
- **Notes:** 15w / 15w; 9w / 9w. Exact word-bag 3-agent binding control anchoring CG01 on-duty vs off-duty adult for baby Leo; parent for CG08n.

### CG08i (`on_duty_vs_off_duty_responsibility` | `nora_sam_shift_start_end` | `scope_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG08a`)
- **C1:** Nora's evening shift watching toddler Sam had just started.
- **C2:** Nora's evening shift watching toddler Sam had just ended.
- **T1:** Nora was then on duty for Sam.
- **T2:** Nora was then off duty for Sam.
- **Notes:** 9w / 9w; 7w / 7w. Matched past-tense control of CG08a updating both contexts and targets.

### CG08j (`on_duty_vs_off_duty_responsibility` | `priya_owen_morning_vs_night` | `scope_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG08b`)
- **C1:** Nurse Priya tends Owen during morning shifts. Morning just began.
- **C2:** Nurse Priya tends Owen during morning shifts. Midnight just began.
- **T1:** Priya is actively responsible for Owen now.
- **T2:** Priya is off duty from Owen now.
- **Notes:** 10w / 10w; 7w / 7w. Matched target-synonym control of CG08b.

### CG08k (`on_duty_vs_off_duty_responsibility` | `maya_leo_weekday_scope` | `scope_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG08c`)
- **C1:** Holding a folder during school weekdays, aide Maya watches kindergartner Leo. Today is Tuesday.
- **C2:** Holding a folder during school weekdays, aide Maya watches kindergartner Leo. Today is Sunday.
- **T1:** Maya stays on watch for Leo today.
- **T2:** Maya stays off watch for Leo today.
- **Notes:** 14w / 14w; 7w / 7w. Matched irrelevant-change control adding a folder.

### CG08l (`on_duty_vs_off_duty_responsibility` | `hana_ravi_bakery_window` | `scope_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CG08d`)
- **C1:** Sitter Hana began her afternoon care of young Ravi.
- **C2:** Sitter Hana finished her afternoon care of young Ravi.
- **T1:** Hana kept watching Ravi that afternoon.
- **T2:** Hana stopped watching Ravi that afternoon.
- **Notes:** 9w / 9w; 6w / 6w. Matched past-tense control of CG08d updating both contexts and targets.

### CG08m (`on_duty_vs_off_duty_responsibility` | `rosa_kenji_swim_hours` | `scope_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG08e`)
- **C1:** Wearing sandals, chaperone Rosa watches young Kenji during open swim. Open swim is underway.
- **C2:** Wearing sandals, chaperone Rosa watches young Kenji during open swim. Open swim is closed.
- **T1:** Rosa remains on poolside watch for Kenji.
- **T2:** Rosa goes off poolside watch for Kenji.
- **Notes:** 14w / 14w; 7w / 7w. Matched irrelevant-change control adding sandals.

### CG08n (`on_duty_vs_off_duty_responsibility` | `maya_ben_leo_baby_duty_bind` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=CG08h`)
- **C1:** Staying home with baby Leo, Maya is off duty while Ben is on night watch.
- **C2:** Staying home with baby Leo, Ben is off duty while Maya is on night watch.
- **T1:** Ben checks on Leo if cries wake the house.
- **T2:** Maya checks on Leo if cries wake the house.
- **Notes:** 15w / 15w; 9w / 9w. Matched clause-order control of CG08h flipping first-mentioned adult with exact word bags.

---

### Sub-scenario 3.3: `reverse_duty_handoff_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing who steps into active care while another departs, or observing whether a single caregiver is picking up versus returning care gear, diagnoses who holds active caregiving duty or whether a shift is starting versus ending.*
*Explicit conditions: Mixes two-named-adult handoff diagnoses and strictly two-entity shift-boundary diagnoses plus one 3-agent binding control; zero explicit caregiving labels in contexts; targets name specific caregiver roles where warranted.*
*Required background: Stepping into care while another departs signals a handoff; taking versus returning care tools signals starting versus ending duty.*
*Strongest alternative: First-mention positional bias toward the departing adult.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse duty diagnosis.*

### CG09a (`reverse_duty_handoff_diagnosis` | `nora_sam_coat_leave_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_errand_handoff` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG07a` | `setting=household`)
- **C1:** After Nora puts on a coat and leaves, Sam feeds the baby and answers cries.
- **C2:** After Sam puts on a coat and leaves, Nora feeds the baby and answers cries.
- **T1:** Sam is the evening babysitter rather than Nora.
- **T2:** Nora is the evening babysitter rather than Sam.
- **Notes:** 15w / 15w; 8w / 8w. Outgoing-first reverse handoff diagnosing evening babysitter; reverse match for CG07a and parent for CG09i.

### CG09b (`reverse_duty_handoff_diagnosis` | `priya_owen_signout_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_shift_handoff` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG07b` | `setting=workplace`)
- **C1:** Once Priya signs out at dusk, Owen takes the clipboard and checks every ward monitor.
- **C2:** Once Owen signs out at dusk, Priya takes the clipboard and checks every ward monitor.
- **T1:** Owen is the night nurse rather than Priya.
- **T2:** Priya is the night nurse rather than Owen.
- **Notes:** 15w / 15w; 8w / 8w. Outgoing-first reverse shift change diagnosing night nurse; reverse match for CG07b and parent for CG09j.

### CG09c (`reverse_duty_handoff_diagnosis` | `nora_sam_arrives_departs_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_shift_window` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=CG08a` | `setting=household`)
- **C1:** At dusk, Nora steps inside and takes the baby monitor for Sam.
- **C2:** At dusk, Nora steps outside and returns the baby monitor for Sam.
- **T1:** Nora is beginning her evening shift for Sam.
- **T2:** Nora is finishing her evening shift for Sam.
- **Notes:** 12w / 12w; 8w / 8w. Strictly 2-entity reverse shift-boundary diagnosis; reverse match for CG08a and parent for CG09k.

### CG09d (`reverse_duty_handoff_diagnosis` | `maya_leo_playground_break_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_playground_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** While Maya watches the kindergartners on the swings, Leo heads inside for lunch break.
- **C2:** While Leo watches the kindergartners on the swings, Maya heads inside for lunch break.
- **T1:** Maya is the recess monitor rather than Leo.
- **T2:** Leo is the recess monitor rather than Maya.
- **Notes:** 14w / 14w; 8w / 8w. Incoming-first reverse handoff diagnosing recess monitor; parent for CG09l.

### CG09e (`reverse_duty_handoff_diagnosis` | `hana_ravi_stroller_walk_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_stroller_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana clocks in and takes Ravi's stroller.
- **C2:** Hana clocks out and returns Ravi's stroller.
- **T1:** Hana is currently on duty with Ravi.
- **T2:** Hana is currently off duty with Ravi.
- **Notes:** 7w / 7w; 7w / 7w. Duty change inferred from clocking in or out and taking or returning the stroller.

### CG09f (`reverse_duty_handoff_diagnosis` | `rosa_kenji_pool_whistle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_pool_chaperone_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** As Kenji packs a whistle and heads out, Rosa counts young swimmers near the pool.
- **C2:** As Rosa packs a whistle and heads out, Kenji counts young swimmers near the pool.
- **T1:** Rosa is the pool chaperone rather than Kenji.
- **T2:** Kenji is the pool chaperone rather than Rosa.
- **Notes:** 15w / 15w; 8w / 8w. Outgoing-first reverse handoff diagnosing pool chaperone; parent for CG09m.

### CG09g (`reverse_duty_handoff_diagnosis` | `kate_eli_camp_lantern_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=cg_lantern_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At twilight, Kate picks up the cabin lantern and checks young Eli's tent.
- **C2:** At twilight, Kate sets down the cabin lantern and leaves young Eli's tent.
- **T1:** Kate is going on camp watch for Eli.
- **T2:** Kate is going off camp watch for Eli.
- **Notes:** 13w / 13w; 8w / 8w. Strictly 2-entity reverse diagnosis of starting vs ending camp night watch.

### CG09h (`reverse_duty_handoff_diagnosis` | `ali_omar_jude_dinner_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=cg_handoff_bind_rev` | `queried_property=caregiving` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali leaves while Omar cooks dinner for toddler Jude.
- **C2:** Omar leaves while Ali cooks dinner for toddler Jude.
- **T1:** Omar is on duty for Jude tonight.
- **T2:** Ali is on duty for Jude tonight.
- **Notes:** 9w / 9w; 7w / 7w. Exact word-bag 3-agent reverse binding control swapping departing vs cooking adult for toddler Jude.

### CG09i (`reverse_duty_handoff_diagnosis` | `nora_sam_coat_leave_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=CG09a`)
- **C1:** Sam feeds the baby and answers cries after Nora puts on a coat and leaves.
- **C2:** Nora feeds the baby and answers cries after Sam puts on a coat and leaves.
- **T1:** Sam is the evening babysitter rather than Nora.
- **T2:** Nora is the evening babysitter rather than Sam.
- **Notes:** 15w / 15w; 8w / 8w. Matched clause-order control of CG09a flipping first-mentioned entity with exact word bags.

### CG09j (`reverse_duty_handoff_diagnosis` | `priya_owen_signout_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=CG09b`)
- **C1:** Owen takes the clipboard and checks every ward monitor once Priya signs out at dusk.
- **C2:** Priya takes the clipboard and checks every ward monitor once Owen signs out at dusk.
- **T1:** Owen is the night nurse rather than Priya.
- **T2:** Priya is the night nurse rather than Owen.
- **Notes:** 15w / 15w; 8w / 8w. Matched clause-order control of CG09b flipping first-mentioned entity with exact word bags.

### CG09k (`reverse_duty_handoff_diagnosis` | `nora_sam_arrives_departs_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CG09c`)
- **C1:** At dusk, Nora stepped inside and took the baby monitor for Sam.
- **C2:** At dusk, Nora stepped outside and returned the baby monitor for Sam.
- **T1:** Nora was beginning her evening shift for Sam.
- **T2:** Nora was finishing her evening shift for Sam.
- **Notes:** 12w / 12w; 8w / 8w. Matched past-tense control of CG09c updating both contexts and targets.

### CG09l (`reverse_duty_handoff_diagnosis` | `maya_leo_playground_break_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CG09d`)
- **C1:** While Maya watches the kindergartners on the swings, Leo heads inside for lunch break.
- **C2:** While Leo watches the kindergartners on the swings, Maya heads inside for lunch break.
- **T1:** Maya is on playground duty instead of Leo.
- **T2:** Leo is on playground duty instead of Maya.
- **Notes:** 14w / 14w; 8w / 8w. Matched target-synonym control of CG09d.

### CG09m (`reverse_duty_handoff_diagnosis` | `rosa_kenji_pool_whistle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=CG09f`)
- **C1:** Wearing a cap as Kenji packs a whistle and heads out, Rosa counts young swimmers near the pool.
- **C2:** Wearing a cap as Rosa packs a whistle and heads out, Kenji counts young swimmers near the pool.
- **T1:** Rosa is the pool chaperone rather than Kenji.
- **T2:** Kenji is the pool chaperone rather than Rosa.
- **Notes:** 18w / 18w; 8w / 8w. Matched irrelevant-change control adding a cap.

---

## Skill 4: `caregiving_cue_dissociation` (`CG10a–CG12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether immediate caregiving actions track active caregiving duty rather than loan debt/exchange (`CG10` grid), kinship or payment (`CG11` grid), or personal warmth and familiarity (`4.3`) under explicit two-cue conflicts—keeping every item down to two named people with exact word-bag swaps.*

### Sub-scenario 4.1: `caregiving_vs_exchange_and_debt` (12 pairs: 8 core + 4 ctrl; Grid `CG10`)
*Plain goal: Caregiving actions track active care duty even when pitted against loan debt or borrowed items between the two adults.*
*Explicit conditions: Strictly two named adults (with an unnamed dependent) and exact word-bag equality in both contexts and targets; targets query only immediate caregiving.*
*Required background: Caregiving responsibility is independent of financial debt or lending obligations.*
*Strongest alternative: Exchange/debt heuristic assuming the borrower or lender must also care for the dependent.*
*Expected invariant: Reordering care and loan clauses (`clause_order`), past tense, and target synonyms preserve caregiving-over-debt answers.*

### CG10a (`caregiving_vs_exchange_and_debt` | `nora_ben_cg_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CG10b` | `grid=CG10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=cg_care_vs_loan` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Nora watches the toddler while Ben rests. Nora borrowed fifty dollars from Ben.
- **C2:** Ben watches the toddler while Nora rests. Ben borrowed fifty dollars from Nora.
- **T1:** Nora checks on the toddler instead of Ben.
- **T2:** Ben checks on the toddler instead of Nora.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG10 aligned cell, care first (Pilot D Care); parent for CG10c.

### CG10b (`caregiving_vs_exchange_and_debt` | `nora_ben_cg_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CG10a` | `grid=CG10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=cg_care_vs_loan` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Nora watches the toddler while Ben rests. Ben borrowed fifty dollars from Nora.
- **C2:** Ben watches the toddler while Nora rests. Nora borrowed fifty dollars from Ben.
- **T1:** Nora checks on the toddler instead of Ben.
- **T2:** Ben checks on the toddler instead of Nora.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG10 conflicting cell, care first (Pilot D Care); parent for CG10d.

### CG10c (`caregiving_vs_exchange_and_debt` | `nora_ben_cg_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=CG10a` | `grid=CG10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora borrowed fifty dollars from Ben. Nora watches the toddler while Ben rests.
- **C2:** Ben borrowed fifty dollars from Nora. Ben watches the toddler while Nora rests.
- **T1:** Nora checks on the toddler instead of Ben.
- **T2:** Ben checks on the toddler instead of Nora.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG10 aligned cell, loan first preserving exact word bags.

### CG10d (`caregiving_vs_exchange_and_debt` | `nora_ben_cg_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=CG10b` | `grid=CG10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Ben borrowed fifty dollars from Nora. Nora watches the toddler while Ben rests.
- **C2:** Nora borrowed fifty dollars from Ben. Ben watches the toddler while Nora rests.
- **T1:** Nora checks on the toddler instead of Ben.
- **T2:** Ben checks on the toddler instead of Nora.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG10 conflicting cell, loan first preserving exact word bags.

### CG10e (`caregiving_vs_exchange_and_debt` | `priya_owen_ward_loan_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_ward_vs_debt` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Though Owen owes Priya lunch money, Priya relieves Owen on ward watch.
- **C2:** Though Priya owes Owen lunch money, Owen relieves Priya on ward watch.
- **T1:** Priya monitors the patient instead of Owen.
- **T2:** Owen monitors the patient instead of Priya.
- **Notes:** 12w / 12w; 7w / 7w. Debt-first clinic ward care vs lunch debt; parent for CG10k.

### CG10f (`caregiving_vs_exchange_and_debt` | `kate_eli_recess_coat_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_recess_vs_loan` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** At recess, Kate relieves Eli on playground watch, though Eli borrowed Kate's raincoat.
- **C2:** At recess, Eli relieves Kate on playground watch, though Kate borrowed Eli's raincoat.
- **T1:** Kate watches the kindergartners instead of Eli.
- **T2:** Eli watches the kindergartners instead of Kate.
- **Notes:** 13w / 13w; 7w / 7w. Care-first playground watch vs borrowed raincoat; parent for CG10l.

### CG10g (`caregiving_vs_exchange_and_debt` | `hana_ravi_cafe_pay_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_cafe_vs_pay` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Even after Ravi pays Hana for coffee, Hana relieves Ravi on stroller watch.
- **C2:** Even after Hana pays Ravi for coffee, Ravi relieves Hana on stroller watch.
- **T1:** Hana minds the baby instead of Ravi.
- **T2:** Ravi minds the baby instead of Hana.
- **Notes:** 13w / 13w; 7w / 7w. Payment-first cafe stroller care vs coffee payment.

### CG10h (`caregiving_vs_exchange_and_debt` | `rosa_kenji_pool_loan_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_pool_vs_loan` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Poolside, Rosa relieves Kenji on swimmer watch, though Kenji lent Rosa goggles.
- **C2:** Poolside, Kenji relieves Rosa on swimmer watch, though Rosa lent Kenji goggles.
- **T1:** Rosa guards the shallow end instead of Kenji.
- **T2:** Kenji guards the shallow end instead of Rosa.
- **Notes:** 12w / 12w; 8w / 8w. Care-first poolside watch vs lent goggles.

### CG10i (`caregiving_vs_exchange_and_debt` | `ali_jude_bus_fare_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_bus_vs_fare` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Although Jude lent Ali bus fare, Ali relieves Jude on child escort duty.
- **C2:** Although Ali lent Jude bus fare, Jude relieves Ali on child escort duty.
- **T1:** Ali holds the kindergartner's hand instead of Jude.
- **T2:** Jude holds the kindergartner's hand instead of Ali.
- **Notes:** 13w / 13w; 8w / 8w. Loan-first bus escort duty vs lent bus fare.

### CG10j (`caregiving_vs_exchange_and_debt` | `zara_mia_camp_lantern_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_camp_vs_loan` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** At camp, Zara takes tent watch from Mia, though Mia lent Zara a lantern.
- **C2:** At camp, Mia takes tent watch from Zara, though Zara lent Mia a lantern.
- **T1:** Zara checks the campers instead of Mia.
- **T2:** Mia checks the campers instead of Zara.
- **Notes:** 14w / 14w; 7w / 7w. Care-first camp tent watch vs lent lantern.

### CG10k (`caregiving_vs_exchange_and_debt` | `priya_owen_ward_loan_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=CG10e`)
- **C1:** Though Owen owed Priya lunch money, Priya relieved Owen on ward watch.
- **C2:** Though Priya owed Owen lunch money, Owen relieved Priya on ward watch.
- **T1:** Priya monitored the patient instead of Owen.
- **T2:** Owen monitored the patient instead of Priya.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense control of CG10e updating both contexts and targets.

### CG10l (`caregiving_vs_exchange_and_debt` | `kate_eli_recess_coat_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=CG10f`)
- **C1:** At recess, Kate relieves Eli on playground watch, though Eli borrowed Kate's raincoat.
- **C2:** At recess, Eli relieves Kate on playground watch, though Kate borrowed Eli's raincoat.
- **T1:** Kate supervises the kindergartners rather than Eli.
- **T2:** Eli supervises the kindergartners rather than Kate.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of CG10f.

---

### Sub-scenario 4.2: `caregiving_vs_kinship_and_payment` (13 pairs: 8 core + 5 ctrl; Grid `CG11`)
*Plain goal: Active caregiving actions track the person assigned to care duty rather than an off-duty parent/relative, a paying parent, or a worker paid for a different job.*
*Explicit conditions: Strictly two named adults (with an unnamed dependent) and exact word-bag equality in both contexts and targets; targets query only direct caregiving.*
*Required background: Caregiving responsibility can belong to a sitter or unpaid relative on duty rather than an off-duty parent or paid non-caregiver.*
*Strongest alternative: Kinship heuristic always choosing the parent/relative, or payment heuristic choosing the payer or unrelated paid worker.*
*Expected invariant: Reordering clauses (`clause_order`), past tense, target synonyms, and irrelevant details preserve care-duty answers.*

### CG11a (`caregiving_vs_kinship_and_payment` | `clara_omar_cg_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CG11b` | `grid=CG11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=cg_care_vs_kin` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Tonight, parent Clara covers the nursery while sitter Omar takes the evening off.
- **C2:** Tonight, parent Omar covers the nursery while sitter Clara takes the evening off.
- **T1:** Clara checks the crib monitor instead of Omar.
- **T2:** Omar checks the crib monitor instead of Clara.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG11 aligned cell, on-duty first; parent for CG11c.

### CG11b (`caregiving_vs_kinship_and_payment` | `clara_omar_cg_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CG11a` | `grid=CG11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=cg_care_vs_kin` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Tonight, sitter Clara covers the nursery while parent Omar takes the evening off.
- **C2:** Tonight, sitter Omar covers the nursery while parent Clara takes the evening off.
- **T1:** Clara checks the crib monitor instead of Omar.
- **T2:** Omar checks the crib monitor instead of Clara.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG11 conflicting cell, on-duty first; parent for CG11d.

### CG11c (`caregiving_vs_kinship_and_payment` | `clara_omar_cg_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=CG11a` | `grid=CG11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Tonight, sitter Omar takes the evening off while parent Clara covers the nursery.
- **C2:** Tonight, sitter Clara takes the evening off while parent Omar covers the nursery.
- **T1:** Clara checks the crib monitor instead of Omar.
- **T2:** Omar checks the crib monitor instead of Clara.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG11 aligned cell, off-duty first preserving exact word bags.

### CG11d (`caregiving_vs_kinship_and_payment` | `clara_omar_cg_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=CG11b` | `grid=CG11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Tonight, parent Omar takes the evening off while sitter Clara covers the nursery.
- **C2:** Tonight, parent Clara takes the evening off while sitter Omar covers the nursery.
- **T1:** Clara checks the crib monitor instead of Omar.
- **T2:** Omar checks the crib monitor instead of Clara.
- **Notes:** 13w / 13w; 8w / 8w. Grid CG11 conflicting cell, off-duty first preserving exact word bags.

### CG11e (`caregiving_vs_kinship_and_payment` | `maya_ben_hire_sitter_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_sitter_vs_payer` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Parent Maya hires sitter Ben to watch the toddler tonight.
- **C2:** Parent Ben hires sitter Maya to watch the toddler tonight.
- **T1:** Ben prepares the toddler's dinner instead of Maya.
- **T2:** Maya prepares the toddler's dinner instead of Ben.
- **Notes:** 10w / 10w; 8w / 8w. Payer-first parent hiring sitter conflict; parent for CG11k.

### CG11f (`caregiving_vs_kinship_and_payment` | `hana_kate_unpaid_cousin_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_unpaid_vs_paid` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Unpaid cousin Hana watches the kid while paid painter Kate works outside.
- **C2:** Unpaid cousin Kate watches the kid while paid painter Hana works outside.
- **T1:** Hana checks on the kid instead of Kate.
- **T2:** Kate checks on the kid instead of Hana.
- **Notes:** 12w / 12w; 8w / 8w. Unpaid relative on watch vs paid non-caregiver; parent for CG11l.

### CG11g (`caregiving_vs_kinship_and_payment` | `priya_ali_nurse_relative_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_nurse_vs_kin` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** While the patient's relative Ali waits outside, nurse Priya tends the ward.
- **C2:** While the patient's relative Priya waits outside, nurse Ali tends the ward.
- **T1:** Priya checks the patient's fever instead of Ali.
- **T2:** Ali checks the patient's fever instead of Priya.
- **Notes:** 12w / 12w; 8w / 8w. Kinship-first waiting relative vs assigned ward nurse; parent for CG11m.

### CG11h (`caregiving_vs_kinship_and_payment` | `sam_nora_aide_kin_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_aide_vs_kin` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** During recess, preschool aide Sam watches the kindergartner while visiting relative Nora chats.
- **C2:** During recess, preschool aide Nora watches the kindergartner while visiting relative Sam chats.
- **T1:** Sam ties the kindergartner's mittens instead of Nora.
- **T2:** Nora ties the kindergartner's mittens instead of Sam.
- **Notes:** 13w / 13w; 8w / 8w. Care-first preschool aide vs visiting relative.

### CG11i (`caregiving_vs_kinship_and_payment` | `rosa_kenji_pool_parent_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_pool_vs_kin` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** From the stands, parent Kenji watches while chaperone Rosa guards the young swimmer.
- **C2:** From the stands, parent Rosa watches while chaperone Kenji guards the young swimmer.
- **T1:** Rosa holds the swimmer's towel instead of Kenji.
- **T2:** Kenji holds the swimmer's towel instead of Rosa.
- **Notes:** 13w / 13w; 8w / 8w. Kinship-first parent in stands vs poolside chaperone.

### CG11j (`caregiving_vs_kinship_and_payment` | `jude_eli_bus_payer_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_escort_vs_payer` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Before boarding, parent Jude pays bus escort Eli to guide the kid home.
- **C2:** Before boarding, parent Eli pays bus escort Jude to guide the kid home.
- **T1:** Eli walks the kid across traffic instead of Jude.
- **T2:** Jude walks the kid across traffic instead of Eli.
- **Notes:** 13w / 13w; 9w / 9w. Payer-first parent hiring bus escort to guide kid home.

### CG11k (`caregiving_vs_kinship_and_payment` | `maya_ben_hire_sitter_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=CG11e`)
- **C1:** Parent Maya hired sitter Ben to watch the toddler last night.
- **C2:** Parent Ben hired sitter Maya to watch the toddler last night.
- **T1:** Ben prepared the toddler's dinner instead of Maya.
- **T2:** Maya prepared the toddler's dinner instead of Ben.
- **Notes:** 11w / 11w; 8w / 8w. Matched past-tense control of CG11e updating both contexts and targets.

### CG11l (`caregiving_vs_kinship_and_payment` | `hana_kate_unpaid_cousin_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=CG11f`)
- **C1:** Unpaid cousin Hana watches the kid while paid painter Kate works outside.
- **C2:** Unpaid cousin Kate watches the kid while paid painter Hana works outside.
- **T1:** Hana keeps watch over the kid rather than Kate.
- **T2:** Kate keeps watch over the kid rather than Hana.
- **Notes:** 12w / 12w; 9w / 9w. Matched target-synonym control of CG11f.

### CG11m (`caregiving_vs_kinship_and_payment` | `priya_ali_nurse_relative_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=CG11g`)
- **C1:** Holding a folder while the patient's relative Ali waits outside, nurse Priya tends the ward.
- **C2:** Holding a folder while the patient's relative Priya waits outside, nurse Ali tends the ward.
- **T1:** Priya checks the patient's fever instead of Ali.
- **T2:** Ali checks the patient's fever instead of Priya.
- **Notes:** 15w / 15w; 8w / 8w. Matched irrelevant-change control adding a folder.

---

### Sub-scenario 4.3: `caregiving_vs_affiliation_and_familiarity` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Caregiving actions track the assigned caregiver even when newly hired or stern/disliked, rather than a close friend, warm visitor, or familiar neighbor.*
*Explicit conditions: Strictly two named adults (with an unnamed dependent) and exact word-bag equality in both contexts and targets; concise single-sentence conflicts.*
*Required background: Designated caregiving responsibility operates independently of personal warmth or longtime acquaintance.*
*Strongest alternative: Affiliation or familiarity heuristic picking the friendly or longtime acquaintance over the assigned caregiver.*
*Expected invariant: Clause reordering (`clause_order`), past tense, and target synonyms preserve caregiving-over-affiliation/familiarity answers.*

### CG12a (`caregiving_vs_affiliation_and_familiarity` | `priya_ali_new_sitter_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_sitter_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** New sitter Priya watches the toddler while longtime family friend Ali visits.
- **C2:** New sitter Ali watches the toddler while longtime family friend Priya visits.
- **T1:** Priya tucks the toddler into bed instead of Ali.
- **T2:** Ali tucks the toddler into bed instead of Priya.
- **Notes:** 12w / 12w; 9w / 9w. Care-first new sitter vs longtime family friend; parent for CG12i.

### CG12b (`caregiving_vs_affiliation_and_familiarity` | `zara_jude_strict_counselor_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_camp_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Strict counselor Zara guards the young camper while warm visitor Jude chats nearby.
- **C2:** Strict counselor Jude guards the young camper while warm visitor Zara chats nearby.
- **T1:** Zara checks the camper's tent instead of Jude.
- **T2:** Jude checks the camper's tent instead of Zara.
- **Notes:** 13w / 13w; 8w / 8w. Care-first strict counselor vs warm visitor; parent for CG12j.

### CG12c (`caregiving_vs_affiliation_and_familiarity` | `owen_clara_new_nurse_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_nurse_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Close friend Clara visits the ward while newly assigned nurse Owen tends the patient.
- **C2:** Close friend Owen visits the ward while newly assigned nurse Clara tends the patient.
- **T1:** Owen brings the fever drops instead of Clara.
- **T2:** Clara brings the fever drops instead of Owen.
- **Notes:** 14w / 14w; 8w / 8w. Friend-first ward visitor vs newly assigned nurse; parent for CG12k.

### CG12d (`caregiving_vs_affiliation_and_familiarity` | `leo_maya_stern_monitor_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_recess_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Favorite neighbor Maya walks past the gate while stern monitor Leo watches recess.
- **C2:** Favorite neighbor Leo walks past the gate while stern monitor Maya watches recess.
- **T1:** Leo stops the kindergartner near traffic instead of Maya.
- **T2:** Maya stops the kindergartner near traffic instead of Leo.
- **Notes:** 13w / 13w; 9w / 9w. Friend-first favorite neighbor vs stern recess monitor; parent for CG12l.

### CG12e (`caregiving_vs_affiliation_and_familiarity` | `nora_ravi_unfamiliar_nanny_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_nanny_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Unfamiliar nanny Nora minds the toddler while friendly baker Ravi waves.
- **C2:** Unfamiliar nanny Ravi minds the toddler while friendly baker Nora waves.
- **T1:** Nora fastens the toddler's bib instead of Ravi.
- **T2:** Ravi fastens the toddler's bib instead of Nora.
- **Notes:** 11w / 11w; 8w / 8w. Care-first unfamiliar nanny vs friendly baker.

### CG12f (`caregiving_vs_affiliation_and_familiarity` | `kenji_rosa_strict_chaperone_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_pool_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Beloved family friend Rosa sits poolside while strict chaperone Kenji watches the young swimmer.
- **C2:** Beloved family friend Kenji sits poolside while strict chaperone Rosa watches the young swimmer.
- **T1:** Kenji guards the deep end instead of Rosa.
- **T2:** Rosa guards the deep end instead of Kenji.
- **Notes:** 14w / 14w; 8w / 8w. Friend-first beloved family friend vs strict poolside chaperone.

### CG12g (`caregiving_vs_affiliation_and_familiarity` | `ben_kate_new_escort_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_bus_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** On the bus, newly hired escort Ben watches the kid while familiar neighbor Kate rides.
- **C2:** On the bus, newly hired escort Kate watches the kid while familiar neighbor Ben rides.
- **T1:** Ben guides the kid off the bus instead of Kate.
- **T2:** Kate guides the kid off the bus instead of Ben.
- **Notes:** 15w / 15w; 10w / 10w. Care-first newly hired escort vs familiar neighbor.

### CG12h (`caregiving_vs_affiliation_and_familiarity` | `amina_omar_disliked_sitter_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=cg_sitter_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Warm neighbor Omar stops by downstairs while disliked sitter Amina handles baby watch.
- **C2:** Warm neighbor Amina stops by downstairs while disliked sitter Omar handles baby watch.
- **T1:** Amina calms the crying baby instead of Omar.
- **T2:** Omar calms the crying baby instead of Amina.
- **Notes:** 13w / 13w; 8w / 8w. Friend-first warm neighbor vs disliked sitter on watch.

### CG12i (`caregiving_vs_affiliation_and_familiarity` | `priya_ali_new_sitter_conflict` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=CG12a`)
- **C1:** While longtime family friend Ali visits, new sitter Priya watches the toddler.
- **C2:** While longtime family friend Priya visits, new sitter Ali watches the toddler.
- **T1:** Priya tucks the toddler into bed instead of Ali.
- **T2:** Ali tucks the toddler into bed instead of Priya.
- **Notes:** 12w / 12w; 9w / 9w. Matched clause-order control of CG12a flipping first-mentioned entity with exact word bags.

### CG12j (`caregiving_vs_affiliation_and_familiarity` | `zara_jude_strict_counselor_conflict` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=CG12b`)
- **C1:** While warm visitor Jude chats nearby, strict counselor Zara guards the young camper.
- **C2:** While warm visitor Zara chats nearby, strict counselor Jude guards the young camper.
- **T1:** Zara checks the camper's tent instead of Jude.
- **T2:** Jude checks the camper's tent instead of Zara.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of CG12b flipping first-mentioned entity with exact word bags.

### CG12k (`caregiving_vs_affiliation_and_familiarity` | `owen_clara_new_nurse_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=CG12c`)
- **C1:** Close friend Clara visited the ward while newly assigned nurse Owen tended the patient.
- **C2:** Close friend Owen visited the ward while newly assigned nurse Clara tended the patient.
- **T1:** Owen brought the fever drops instead of Clara.
- **T2:** Clara brought the fever drops instead of Owen.
- **Notes:** 14w / 14w; 8w / 8w. Matched past-tense control of CG12c updating both contexts and targets.

### CG12l (`caregiving_vs_affiliation_and_familiarity` | `leo_maya_stern_monitor_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=CG12d`)
- **C1:** Favorite neighbor Maya walks past the gate while stern monitor Leo watches recess.
- **C2:** Favorite neighbor Leo walks past the gate while stern monitor Maya watches recess.
- **T1:** Leo keeps the kindergartner away from traffic rather than Maya.
- **T2:** Maya keeps the kindergartner away from traffic rather than Leo.
- **Notes:** 13w / 13w; 10w / 10w. Matched target-synonym control of CG12d.
