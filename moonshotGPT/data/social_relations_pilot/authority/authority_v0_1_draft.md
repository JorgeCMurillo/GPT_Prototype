# Authority family draft — v0.1 (156 pairs: 96 core + 60 matched controls; 2 grids)

Design draft for `authority`, Family 4 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (authority) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about setting-bounded institutional decision-making power, supervision, and deference—covering formal approvals and permissions (Skill 1), task assignment and oversight (Skill 2), scope limits and peer symmetry (Skill 3), and two-cue dissociations separating authority from instruction/expertise, affiliation/assertiveness, and familiarity/tenure (Skill 4). All 4 skills drafted (`AU01a–AU12l`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `approvals_and_permissions` | `request_approval_and_signoff`, `permission_seeking_and_deferral`, `reverse_approval_authority_diagnosis` | Drafted | `AU01a–AU03m` | 41 (24 core + 17 ctrl) |
| `task_assignment_and_oversight` | `assigning_tasks_and_shifts`, `setting_rules_and_evaluations`, `reverse_directive_authority_diagnosis` | Drafted | `AU04a–AU06m` | 41 (24 core + 17 ctrl) |
| `scope_limits_and_asymmetry` | `domain_bounded_authority`, `hierarchy_vs_equal_peers`, `reverse_authority_scope_diagnosis` | Drafted | `AU07a–AU09l` | 37 (24 core + 13 ctrl) |
| `authority_cue_dissociation` | `authority_vs_instruction_and_expertise`, `authority_vs_affiliation_and_assertiveness`, `authority_vs_familiarity_and_tenure` | Drafted | `AU10a–AU12l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`AU01a–AU12l`** | **156 (96 core + 60 ctrl; 2 grids)** |

---

## Skill 1: `approvals_and_permissions` (`AU01a–AU03m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of formal approval and permission authority within a stated institutional setting—who holds formal authority to grant or clear requests (time off, shift swaps, budgets, permits) and who must seek clearance before taking restricted actions, plus reverse diagnosis of formal hierarchy from approval behavior.*

### Sub-scenario 1.1: `request_approval_and_signoff` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit hierarchical relationship within a stated setting, the superior holds formal authority to approve, authorize, or clear the subordinate's setting-bound requests, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; neutral personal regard and equal technical skill; requests are strictly setting-bound with no debt or payment obligation.*
*Required background: Formal organizational roles confer asymmetric sign-off and approval power within their domain.*
*Strongest alternative: First-mention positional heuristic or conflating authority with personal kindness or technical expertise.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve approval authority.*

### AU01a (`request_approval_and_signoff` | `maya_leo_timeoff_auth` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_timeoff_approval` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU03a` | `setting=workplace`)
- **C1:** Maya is Leo's boss.
- **C2:** Leo is Maya's boss.
- **T1:** Maya approves Leo's requests for time off.
- **T2:** Leo approves Maya's requests for time off.
- **Notes:** 4w / 4w; 7w / 7w. Explicit boss label for time-off approval; forward match for AU03a and parent for AU01i.

### AU01b (`request_approval_and_signoff` | `hana_ravi_kitchen_shifts` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_shift_approval` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In the kitchen, Ravi is line cook and Hana is head chef.
- **C2:** In the kitchen, Hana is line cook and Ravi is head chef.
- **T1:** Hana authorizes Ravi's weekend shift swaps.
- **T2:** Ravi authorizes Hana's weekend shift swaps.
- **Notes:** 12w / 12w; 6w / 6w. Subordinate-first two-clause explicit roles for shift swaps; parent for AU01j.

### AU01c (`request_approval_and_signoff` | `kate_sam_lab_budget` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_lab_budget` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU03c` | `setting=school_study`)
- **C1:** In the biology lab, Kate is lab director and Sam is research assistant.
- **C2:** In the biology lab, Sam is lab director and Kate is research assistant.
- **T1:** Kate clears Sam's requests for lab equipment.
- **T2:** Sam clears Kate's requests for lab equipment.
- **Notes:** 13w / 13w; 7w / 7w. Explicit lab director vs research assistant for budget clearance; forward match for AU03c and parent for AU01k.

### AU01d (`request_approval_and_signoff` | `owen_eli_roster_sub` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_roster_approval` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the soccer club, Eli plays reserve under team manager Owen.
- **C2:** On the soccer club, Owen plays reserve under team manager Eli.
- **T1:** Owen grants Eli's request to change positions.
- **T2:** Eli grants Owen's request to change positions.
- **Notes:** 11w / 11w; 7w / 7w. Subordinate-first sports team manager framing; parent for AU01l.

### AU01e (`request_approval_and_signoff` | `rosa_kenji_route_detour` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_route_approval` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the bus depot, Rosa supervises driver Kenji on the morning route.
- **C2:** At the bus depot, Kenji supervises driver Rosa on the morning route.
- **T1:** Rosa gives clearance for Kenji's route detour.
- **T2:** Kenji gives clearance for Rosa's route detour.
- **Notes:** 12w / 12w; 7w / 7w. Transit supervisor verb framing for route detour clearance; parent for AU01m.

### AU01f (`request_approval_and_signoff` | `ali_jude_trail_permit` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_permit_approval` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At the park station, Jude is trail volunteer and Ali is chief ranger.
- **C2:** At the park station, Ali is trail volunteer and Jude is chief ranger.
- **T1:** Ali approves Jude's backcountry camp permit.
- **T2:** Jude approves Ali's backcountry camp permit.
- **Notes:** 13w / 13w; 6w / 6w. Subordinate-first two-clause park hierarchy; parent for AU01n.

### AU01g (`request_approval_and_signoff` | `clara_omar_coop_yard` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_coop_booking` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In the housing co-op, Clara is board chair and Omar is resident member.
- **C2:** In the housing co-op, Omar is board chair and Clara is resident member.
- **T1:** Clara signs off on Omar's courtyard booking.
- **T2:** Omar signs off on Clara's courtyard booking.
- **Notes:** 13w / 13w; 7w / 7w. Institutional housing co-op chair vs resident member for shared courtyard booking.

### AU01h (`request_approval_and_signoff` | `nora_ben_mia_leave_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_approval_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora supervises Ben while reporting directly to manager Mia.
- **C2:** Nora supervises Mia while reporting directly to manager Ben.
- **T1:** Mia clears Nora's request for medical leave.
- **T2:** Ben clears Nora's request for medical leave.
- **Notes:** 9w / 9w; 7w / 7w. Exact word-bag 3-agent binding control swapping subordinate vs manager of Nora.

### AU01i (`request_approval_and_signoff` | `maya_leo_timeoff_auth` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=AU01a`)
- **C1:** Leo is Maya's subordinate.
- **C2:** Maya is Leo's subordinate.
- **T1:** Maya approves Leo's requests for time off.
- **T2:** Leo approves Maya's requests for time off.
- **Notes:** 4w / 4w; 7w / 7w. Matched role-converse control of AU01a flipping boss to subordinate and entity mention order.

### AU01j (`request_approval_and_signoff` | `hana_ravi_kitchen_shifts` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU01b`)
- **C1:** In the kitchen, Hana is head chef and Ravi is line cook.
- **C2:** In the kitchen, Ravi is head chef and Hana is line cook.
- **T1:** Hana authorizes Ravi's weekend shift swaps.
- **T2:** Ravi authorizes Hana's weekend shift swaps.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU01b flipping first-mentioned entity with exact word bags.

### AU01k (`request_approval_and_signoff` | `kate_sam_lab_budget` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU01c`)
- **C1:** In the biology lab, Kate was lab director and Sam was research assistant.
- **C2:** In the biology lab, Sam was lab director and Kate was research assistant.
- **T1:** Kate cleared Sam's requests for lab equipment.
- **T2:** Sam cleared Kate's requests for lab equipment.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of AU01c updating both contexts and targets.

### AU01l (`request_approval_and_signoff` | `owen_eli_roster_sub` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU01d`)
- **C1:** On the soccer club, Eli plays reserve under team manager Owen.
- **C2:** On the soccer club, Owen plays reserve under team manager Eli.
- **T1:** Owen approves Eli's request for a position change.
- **T2:** Eli approves Owen's request for a position change.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of AU01d.

### AU01m (`request_approval_and_signoff` | `rosa_kenji_route_detour` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU01e`)
- **C1:** Holding a clipboard at the bus depot, Rosa supervises driver Kenji on the morning route.
- **C2:** Holding a clipboard at the bus depot, Kenji supervises driver Rosa on the morning route.
- **T1:** Rosa gives clearance for Kenji's route detour.
- **T2:** Kenji gives clearance for Rosa's route detour.
- **Notes:** 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a clipboard.

### AU01n (`request_approval_and_signoff` | `ali_jude_trail_permit` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU01f`)
- **C1:** At the park station, Ali is chief ranger and Jude is trail volunteer.
- **C2:** At the park station, Jude is chief ranger and Ali is trail volunteer.
- **T1:** Ali approves Jude's backcountry camp permit.
- **T2:** Jude approves Ali's backcountry camp permit.
- **Notes:** 13w / 13w; 6w / 6w. Matched clause-order control of AU01f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.2: `permission_seeking_and_deferral` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Converse behavioral direction—before taking a restricted setting action, the subordinate must check with, seek clearance from, or request leave from the superior, rather than the superior asking the subordinate.*
*Explicit conditions: Strictly two people except 3-agent binding controls; actions are restricted by setting rules; neutral personal regard and equal competence.*
*Required background: Subordinates defer to formal supervisors for clearance before taking regulated institutional actions.*
*Strongest alternative: Positional first-mention heuristic or politeness heuristic independent of rank.*
*Expected invariant: Clause order, role-converse rewording, past tense, target paraphrases, and irrelevant details preserve deferral direction.*

### AU02a (`permission_seeking_and_deferral` | `nora_ben_travel_clearance` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_travel_clearance` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** In the finance office, Nora is department supervisor and Ben is junior clerk.
- **C2:** In the finance office, Ben is department supervisor and Nora is junior clerk.
- **T1:** Ben checks with Nora before booking work travel.
- **T2:** Nora checks with Ben before booking work travel.
- **Notes:** 13w / 13w; 8w / 8w. Superior-first two-clause explicit roles for travel clearance; parent for AU02i.

### AU02b (`permission_seeking_and_deferral` | `kate_sam_supply_order` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_supply_clearance` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In the chemistry lab, Sam is research assistant and Kate is lab director.
- **C2:** In the chemistry lab, Kate is research assistant and Sam is lab director.
- **T1:** Sam needs Kate's clearance before ordering costly supplies.
- **T2:** Kate needs Sam's clearance before ordering costly supplies.
- **Notes:** 13w / 13w; 8w / 8w. Subordinate-first two-clause explicit roles for supply clearance; parent for AU02j.

### AU02c (`permission_seeking_and_deferral` | `mia_eli_cafe_hours` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_shop_hours` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU03b` | `setting=shop_cafe`)
- **C1:** At the cafe, Mia manages Eli during afternoon shifts.
- **C2:** At the cafe, Eli manages Mia during afternoon shifts.
- **T1:** Eli seeks Mia's go-ahead before closing the cafe early.
- **T2:** Mia seeks Eli's go-ahead before closing the cafe early.
- **Notes:** 9w / 9w; 9w / 9w. Cafe manager verb framing for closing early; forward match for AU03b and parent for AU02k.

### AU02d (`permission_seeking_and_deferral` | `zara_priya_practice_leave` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_practice_leave` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the rowing squad, Priya is junior rower and Zara is squad captain.
- **C2:** On the rowing squad, Zara is junior rower and Priya is squad captain.
- **T1:** Priya requests leave from Zara before missing practice.
- **T2:** Zara requests leave from Priya before missing practice.
- **Notes:** 13w / 13w; 8w / 8w. Subordinate-first squad captain vs junior rower; parent for AU02l.

### AU02e (`permission_seeking_and_deferral` | `amina_leo_bus_schedule` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_timetable_change` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the shuttle hub, Amina is dispatch supervisor and Leo is shuttle driver.
- **C2:** At the shuttle hub, Leo is dispatch supervisor and Amina is shuttle driver.
- **T1:** Leo gets Amina's approval before altering the timetable.
- **T2:** Amina gets Leo's approval before altering the timetable.
- **Notes:** 13w / 13w; 8w / 8w. Dispatch supervisor vs shuttle driver for schedule change; parent for AU02m.

### AU02f (`permission_seeking_and_deferral` | `owen_maya_trail_gate` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_gate_access` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Inside the reserve, Maya answers to chief ranger Owen on patrol.
- **C2:** Inside the reserve, Owen answers to chief ranger Maya on patrol.
- **T1:** Maya asks Owen for permission before unlocking the gate.
- **T2:** Owen asks Maya for permission before unlocking the gate.
- **Notes:** 11w / 11w; 9w / 9w. Subordinate-first ranger framing for restricted gate access; parent for AU02n.

### AU02g (`permission_seeking_and_deferral` | `rosa_jude_hall_paint` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_hall_renovation` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In the co-op building, Rosa is house director and Jude is tenant representative.
- **C2:** In the co-op building, Jude is house director and Rosa is tenant representative.
- **T1:** Jude waits for Rosa's authorization before repainting the hall.
- **T2:** Rosa waits for Jude's authorization before repainting the hall.
- **Notes:** 13w / 13w; 9w / 9w. Co-op house director vs tenant representative for shared hallway repainting.

### AU02h (`permission_seeking_and_deferral` | `clara_ravi_kenji_early_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_deferral_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Clara reports to director Ravi and supervises intern Kenji.
- **C2:** Clara reports to director Kenji and supervises intern Ravi.
- **T1:** Clara checks with Ravi before leaving early.
- **T2:** Clara checks with Kenji before leaving early.
- **Notes:** 9w / 9w; 7w / 7w. Exact word-bag 3-agent binding control swapping director vs intern relative to Clara.

### AU02i (`permission_seeking_and_deferral` | `nora_ben_travel_clearance` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU02a`)
- **C1:** In the finance office, Ben is junior clerk and Nora is department supervisor.
- **C2:** In the finance office, Nora is junior clerk and Ben is department supervisor.
- **T1:** Ben checks with Nora before booking work travel.
- **T2:** Nora checks with Ben before booking work travel.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of AU02a flipping first-mentioned entity with exact word bags.

### AU02j (`permission_seeking_and_deferral` | `kate_sam_supply_order` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU02b`)
- **C1:** In the chemistry lab, Kate is lab director and Sam is research assistant.
- **C2:** In the chemistry lab, Sam is lab director and Kate is research assistant.
- **T1:** Sam needs Kate's clearance before ordering costly supplies.
- **T2:** Kate needs Sam's clearance before ordering costly supplies.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of AU02b flipping first-mentioned entity with exact word bags.

### AU02k (`permission_seeking_and_deferral` | `mia_eli_cafe_hours` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=AU02c`)
- **C1:** At the cafe, Eli works under Mia during afternoon shifts.
- **C2:** At the cafe, Mia works under Eli during afternoon shifts.
- **T1:** Eli seeks Mia's go-ahead before closing the cafe early.
- **T2:** Mia seeks Eli's go-ahead before closing the cafe early.
- **Notes:** 10w / 10w; 9w / 9w. Matched role-converse control of AU02c flipping manages to works under.

### AU02l (`permission_seeking_and_deferral` | `zara_priya_practice_leave` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU02d`)
- **C1:** On the rowing squad, Priya was junior rower and Zara was squad captain.
- **C2:** On the rowing squad, Zara was junior rower and Priya was squad captain.
- **T1:** Priya requested leave from Zara before missing practice.
- **T2:** Zara requested leave from Priya before missing practice.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense control of AU02d updating both contexts and targets.

### AU02m (`permission_seeking_and_deferral` | `amina_leo_bus_schedule` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU02e`)
- **C1:** At the shuttle hub, Amina is dispatch supervisor and Leo is shuttle driver.
- **C2:** At the shuttle hub, Leo is dispatch supervisor and Amina is shuttle driver.
- **T1:** Leo checks with Amina before changing the route schedule.
- **T2:** Amina checks with Leo before changing the route schedule.
- **Notes:** 13w / 13w; 9w / 9w. Matched target-synonym control of AU02e.

### AU02n (`permission_seeking_and_deferral` | `owen_maya_trail_gate` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU02f`)
- **C1:** Carrying a radio inside the reserve, Maya answers to chief ranger Owen on patrol.
- **C2:** Carrying a radio inside the reserve, Owen answers to chief ranger Maya on patrol.
- **T1:** Maya asks Owen for permission before unlocking the gate.
- **T2:** Owen asks Maya for permission before unlocking the gate.
- **Notes:** 14w / 14w; 9w / 9w. Matched irrelevant-change control adding a radio.

---

### Sub-scenario 1.3: `reverse_approval_authority_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person approve or clear another's requests, or observing one person defer to another before taking a regulated action, diagnoses who holds formal authority over whom.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit authority labels (boss, manager, supervisor, subordinate) in contexts; actions are institutional approvals or clearance-seeking.*
*Required background: Holding unilateral clearance power over another person's setting-bound requests reveals superior formal rank.*
*Strongest alternative: Personal friendship or technical expertise; excluded by using institutional leave, budget, route, and permit sign-offs.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse authority diagnoses.*

### AU03a (`reverse_approval_authority_diagnosis` | `owen_priya_leave_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_timeoff_approval` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU01a` | `setting=workplace`)
- **C1:** At the studio, Owen approves Priya's requests for paid vacation days.
- **C2:** At the studio, Priya approves Owen's requests for paid vacation days.
- **T1:** Owen is Priya's boss at the studio.
- **T2:** Priya is Owen's boss at the studio.
- **Notes:** 11w / 11w; 7w / 7w. Reverse diagnosis of boss from approving vacation requests; reverse match for AU01a and parent for AU03i.

### AU03b (`reverse_approval_authority_diagnosis` | `jude_clara_hours_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_shop_hours` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU02c` | `setting=shop_cafe`)
- **C1:** At the cafe, Jude seeks Clara's go-ahead before changing shop hours.
- **C2:** At the cafe, Clara seeks Jude's go-ahead before changing shop hours.
- **T1:** Clara is Jude's manager at the cafe.
- **T2:** Jude is Clara's manager at the cafe.
- **Notes:** 11w / 11w; 7w / 7w. Requester-first reverse diagnosis flipping subject/object to manager; reverse match for AU02c and parent for AU03j.

### AU03c (`reverse_approval_authority_diagnosis` | `hana_eli_lab_budget_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_lab_budget` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU01c` | `setting=school_study`)
- **C1:** In the lab, Hana clears Eli's budget requests for new microscopes.
- **C2:** In the lab, Eli clears Hana's budget requests for new microscopes.
- **T1:** Hana is lab director above Eli.
- **T2:** Eli is lab director above Hana.
- **Notes:** 11w / 11w; 6w / 6w. Reverse diagnosis of lab director from clearing equipment budget; reverse match for AU01c and parent for AU03k.

### AU03d (`reverse_approval_authority_diagnosis` | `ben_omar_practice_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_practice_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the squad, Ben requests leave from Omar before skipping training.
- **C2:** On the squad, Omar requests leave from Ben before skipping training.
- **T1:** Omar is team captain above Ben.
- **T2:** Ben is team captain above Omar.
- **Notes:** 11w / 11w; 6w / 6w. Requester-first reverse diagnosis of team captain; parent for AU03l.

### AU03e (`reverse_approval_authority_diagnosis` | `nora_kenji_detour_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_detour_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the depot, Nora authorizes Kenji's detour around flooded streets.
- **C2:** At the depot, Kenji authorizes Nora's detour around flooded streets.
- **T1:** Nora is Kenji's supervisor at the depot.
- **T2:** Kenji is Nora's supervisor at the depot.
- **Notes:** 10w / 10w; 7w / 7w. Reverse diagnosis of transit supervisor from authorizing bus detour; parent for AU03m.

### AU03f (`reverse_approval_authority_diagnosis` | `maya_ali_gate_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_gate_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** In the park, Maya waits for Ali's clearance before opening closed trails.
- **C2:** In the park, Ali waits for Maya's clearance before opening closed trails.
- **T1:** Ali is chief ranger above Maya.
- **T2:** Maya is chief ranger above Ali.
- **Notes:** 12w / 12w; 6w / 6w. Requester-first reverse diagnosis of chief ranger from trail clearance.

### AU03g (`reverse_approval_authority_diagnosis` | `sam_zara_coop_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_coop_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In the housing co-op, Sam grants Zara approval for courtyard renovations.
- **C2:** In the housing co-op, Zara grants Sam approval for courtyard renovations.
- **T1:** Sam is board chair above Zara.
- **T2:** Zara is board chair above Sam.
- **Notes:** 11w / 11w; 6w / 6w. Reverse diagnosis of co-op board chair from granting renovation approval.

### AU03h (`reverse_approval_authority_diagnosis` | `leo_ravi_amina_auth_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=au_approval_bind_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Leo clears Ravi's travel receipts while checking with Amina before taking leave.
- **C2:** At work, Leo clears Amina's travel receipts while checking with Ravi before taking leave.
- **T1:** Amina is Leo's supervisor at work.
- **T2:** Ravi is Leo's supervisor at work.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag 3-agent reverse binding control swapping subordinate vs supervisor of Leo.

### AU03i (`reverse_approval_authority_diagnosis` | `owen_priya_leave_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=AU03a`)
- **C1:** At the studio, Priya submits paid vacation requests to Owen for approval.
- **C2:** At the studio, Owen submits paid vacation requests to Priya for approval.
- **T1:** Owen is Priya's boss at the studio.
- **T2:** Priya is Owen's boss at the studio.
- **Notes:** 12w / 12w; 7w / 7w. Matched role-converse control of AU03a flipping first-mentioned entity to requester.

### AU03j (`reverse_approval_authority_diagnosis` | `jude_clara_hours_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=AU03b`)
- **C1:** At the cafe, Clara grants Jude approval before changing shop hours.
- **C2:** At the cafe, Jude grants Clara approval before changing shop hours.
- **T1:** Clara is Jude's manager at the cafe.
- **T2:** Jude is Clara's manager at the cafe.
- **Notes:** 11w / 11w; 7w / 7w. Matched role-converse control of AU03b flipping first-mentioned entity to manager.

### AU03k (`reverse_approval_authority_diagnosis` | `hana_eli_lab_budget_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AU03c`)
- **C1:** In the lab, Hana cleared Eli's budget requests for new microscopes.
- **C2:** In the lab, Eli cleared Hana's budget requests for new microscopes.
- **T1:** Hana was lab director above Eli.
- **T2:** Eli was lab director above Hana.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of AU03c updating both contexts and targets.

### AU03l (`reverse_approval_authority_diagnosis` | `ben_omar_practice_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU03d`)
- **C1:** On the squad, Ben requests leave from Omar before skipping training.
- **C2:** On the squad, Omar requests leave from Ben before skipping training.
- **T1:** Omar formally leads Ben on the squad.
- **T2:** Ben formally leads Omar on the squad.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym control of AU03d.

### AU03m (`reverse_approval_authority_diagnosis` | `nora_kenji_detour_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU03e`)
- **C1:** Checking a paper map at the depot, Nora authorizes Kenji's detour around flooded streets.
- **C2:** Checking a paper map at the depot, Kenji authorizes Nora's detour around flooded streets.
- **T1:** Nora is Kenji's supervisor at the depot.
- **T2:** Kenji is Nora's supervisor at the depot.
- **Notes:** 14w / 14w; 7w / 7w. Matched irrelevant-change control adding a paper map.

---

## Skill 2: `task_assignment_and_oversight` (`AU04a–AU06m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests knowledge of operational direction, task and shift delegation, rule-setting, and formal evaluation authority—who assigns duties and schedules, sets formal setting policies, or writes performance evaluations, plus reverse diagnosis of formal hierarchy from issuing vs. following directives.*

### Sub-scenario 2.1: `assigning_tasks_and_shifts` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given formal hierarchy within a stated setting, the superior delegates tasks, assigns shifts, or determines work priorities for the subordinate, not vice versa.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely operational delegation with neutral regard and no technical instruction.*
*Required background: Institutional supervisory roles include assigning duties, shifts, and operational priorities to subordinates.*
*Strongest alternative: First-mention positional heuristic or conflating delegation with teaching or friendship.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve delegation direction.*

### AU04a (`assigning_tasks_and_shifts` | `nora_ben_sprint_tasks` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_task_delegation` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU06a` | `setting=workplace`)
- **C1:** Nora is Ben's project manager.
- **C2:** Ben is Nora's project manager.
- **T1:** Nora assigns Ben's tasks for the sprint.
- **T2:** Ben assigns Nora's tasks for the sprint.
- **Notes:** 5w / 5w; 7w / 7w. Subject-first explicit manager label for sprint delegation; forward match for AU06a and parent for AU04i.

### AU04b (`assigning_tasks_and_shifts` | `hana_eli_bakery_shifts` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_shift_roster` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU06b` | `setting=shop_cafe`)
- **C1:** At the bakery, Eli is junior baker and Hana is shop manager.
- **C2:** At the bakery, Hana is junior baker and Eli is shop manager.
- **T1:** Hana sets Eli's weekly closing shifts.
- **T2:** Eli sets Hana's weekly closing shifts.
- **Notes:** 12w / 12w; 6w / 6w. Subordinate-first two-clause explicit roles for shift scheduling; forward match for AU06b and parent for AU04j.

### AU04c (`assigning_tasks_and_shifts` | `kate_sam_lab_chores` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_lab_duties` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Working under lab director Kate, Sam prepares the weekly biology benches.
- **C2:** Working under lab director Sam, Kate prepares the weekly biology benches.
- **T1:** Kate delegates lab cleanup duties to Sam.
- **T2:** Sam delegates lab cleanup duties to Kate.
- **Notes:** 11w / 11w; 7w / 7w. Participial opener for lab director delegating duties; parent for AU04k.

### AU04d (`assigning_tasks_and_shifts` | `ali_owen_match_lineup` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_lineup_assign` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Reserve player Owen answers to team manager Ali.
- **C2:** Reserve player Ali answers to team manager Owen.
- **T1:** Ali picks Owen's role in the starting lineup.
- **T2:** Owen picks Ali's role in the starting lineup.
- **Notes:** 8w / 8w; 8w / 8w. Reserve player first in a lineup decision; parent for AU04l.

### AU04e (`assigning_tasks_and_shifts` | `rosa_kenji_bus_routes` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_route_assign` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Driving morning buses, Kenji works under dispatch supervisor Rosa.
- **C2:** Driving morning buses, Rosa works under dispatch supervisor Kenji.
- **T1:** Rosa assigns morning bus routes to Kenji.
- **T2:** Kenji assigns morning bus routes to Rosa.
- **Notes:** 9w / 9w; 7w / 7w. Subordinate-first participial opener for transit route assignment; parent for AU04m.

### AU04f (`assigning_tasks_and_shifts` | `jude_clara_trail_sectors` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_patrol_assign` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Jude, who serves as chief ranger, oversees trail volunteer Clara.
- **C2:** Clara, who serves as chief ranger, oversees trail volunteer Jude.
- **T1:** Jude assigns weekend patrol sectors to Clara.
- **T2:** Clara assigns weekend patrol sectors to Jude.
- **Notes:** 10w / 10w; 7w / 7w. Relative clause opener for chief ranger assigning patrol sectors.

### AU04g (`assigning_tasks_and_shifts` | `zara_omar_coop_chores` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_coop_duties` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** During co-op meetings, Zara is board chair and Omar is grounds helper.
- **C2:** During co-op meetings, Omar is board chair and Zara is grounds helper.
- **T1:** Zara schedules Omar's courtyard maintenance tasks.
- **T2:** Omar schedules Zara's courtyard maintenance tasks.
- **Notes:** 12w / 12w; 6w / 6w. Fronted During-phrase with two-clause co-op hierarchy; parent for AU04n.

### AU04h (`assigning_tasks_and_shifts` | `maya_priya_leo_workload_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_assign_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya reports to director Priya and manages assistant Leo.
- **C2:** Maya reports to director Leo and manages assistant Priya.
- **T1:** Priya sets Maya's weekly project workload.
- **T2:** Leo sets Maya's weekly project workload.
- **Notes:** 9w / 9w; 6w / 6w. Exact word-bag 3-agent binding control swapping director vs assistant relative to Maya.

### AU04i (`assigning_tasks_and_shifts` | `nora_ben_sprint_tasks` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=AU04a`)
- **C1:** Ben reports directly to Nora.
- **C2:** Nora reports directly to Ben.
- **T1:** Nora assigns Ben's tasks for the sprint.
- **T2:** Ben assigns Nora's tasks for the sprint.
- **Notes:** 5w / 5w; 7w / 7w. Matched role-converse control of AU04a flipping first-mentioned entity to subordinate.

### AU04j (`assigning_tasks_and_shifts` | `hana_eli_bakery_shifts` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU04b`)
- **C1:** At the bakery, Hana is shop manager and Eli is junior baker.
- **C2:** At the bakery, Eli is shop manager and Hana is junior baker.
- **T1:** Hana sets Eli's weekly closing shifts.
- **T2:** Eli sets Hana's weekly closing shifts.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU04b flipping first-mentioned entity with exact word bags.

### AU04k (`assigning_tasks_and_shifts` | `kate_sam_lab_chores` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU04c`)
- **C1:** Working under lab director Kate, Sam prepared the weekly biology benches.
- **C2:** Working under lab director Sam, Kate prepared the weekly biology benches.
- **T1:** Kate delegated lab cleanup duties to Sam.
- **T2:** Sam delegated lab cleanup duties to Kate.
- **Notes:** 11w / 11w; 7w / 7w. Matched past-tense control of AU04c updating both contexts and targets.

### AU04l (`assigning_tasks_and_shifts` | `ali_owen_match_lineup` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU04d`)
- **C1:** Reserve player Owen answers to team manager Ali.
- **C2:** Reserve player Ali answers to team manager Owen.
- **T1:** Ali decides Owen's spot in the match lineup.
- **T2:** Owen decides Ali's spot in the match lineup.
- **Notes:** 8w / 8w; 8w / 8w. Matched target-synonym control of AU04d.

### AU04m (`assigning_tasks_and_shifts` | `rosa_kenji_bus_routes` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=AU04e`)
- **C1:** Wearing a blue vest while driving morning buses, Kenji works under dispatch supervisor Rosa.
- **C2:** Wearing a blue vest while driving morning buses, Rosa works under dispatch supervisor Kenji.
- **T1:** Rosa assigns morning bus routes to Kenji.
- **T2:** Kenji assigns morning bus routes to Rosa.
- **Notes:** 14w / 14w; 7w / 7w. Matched irrelevant-change control adding a blue vest.

### AU04n (`assigning_tasks_and_shifts` | `zara_omar_coop_chores` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU04g`)
- **C1:** During co-op meetings, Omar is grounds helper and Zara is board chair.
- **C2:** During co-op meetings, Zara is grounds helper and Omar is board chair.
- **T1:** Zara schedules Omar's courtyard maintenance tasks.
- **T2:** Omar schedules Zara's courtyard maintenance tasks.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU04g flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `setting_rules_and_evaluations` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given formal hierarchy within a setting, the superior writes formal performance evaluations, sets operational rules, or enforces compliance standards over the subordinate.*
*Explicit conditions: Strictly two people except 3-agent binding controls; purely administrative oversight and evaluation (not teaching or skill coaching); neutral personal regard.*
*Required background: Formal authority confers institutional evaluation and rule-enforcement power over subordinates.*
*Strongest alternative: Technical expertise or assertiveness; excluded by grounding evaluations in formal organizational roles.*
*Expected invariant: Clause order, role-converse rewording, past tense, target paraphrases, and irrelevant details preserve oversight authority.*

### AU05a (`setting_rules_and_evaluations` | `maya_leo_annual_review` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_perf_review` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU06c` | `setting=workplace`)
- **C1:** In the studio, Leo is junior analyst and Maya is division director.
- **C2:** In the studio, Maya is junior analyst and Leo is division director.
- **T1:** Maya writes Leo's annual performance review.
- **T2:** Leo writes Maya's annual performance review.
- **Notes:** 12w / 12w; 6w / 6w. Subordinate-first explicit roles for formal performance review; forward match for AU06c and parent for AU05i.

### AU05b (`setting_rules_and_evaluations` | `kate_sam_office_rules` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_office_rules` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Kate supervises office clerk Sam inside the academic department.
- **C2:** Sam supervises office clerk Kate inside the academic department.
- **T1:** Kate sets the office rules for Sam.
- **T2:** Sam sets the office rules for Kate.
- **Notes:** 9w / 9w; 7w / 7w. Subject-first verb framing for setting department office rules; parent for AU05j.

### AU05c (`setting_rules_and_evaluations` | `ravi_mia_kitchen_standards` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_kitchen_inspect` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Managing the bakery kitchen, Ravi oversees prep cook Mia.
- **C2:** Managing the bakery kitchen, Mia oversees prep cook Ravi.
- **T1:** Ravi enforces sanitation standards for Mia.
- **T2:** Mia enforces sanitation standards for Ravi.
- **Notes:** 9w / 9w; 6w / 6w. Participial opener for head kitchen oversight; parent for AU05k.

### AU05d (`setting_rules_and_evaluations` | `priya_ben_bench_penalty` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_sport_discipline` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** When team rules get broken, reserve Ben answers to captain Priya.
- **C2:** When team rules get broken, reserve Priya answers to captain Ben.
- **T1:** Priya issues a formal team warning to Ben.
- **T2:** Ben issues a formal team warning to Priya.
- **Notes:** 11w / 11w; 8w / 8w. Subordinate-first When-clause for formal team discipline; parent for AU05l.

### AU05e (`setting_rules_and_evaluations` | `amina_jude_safety_audit` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_driver_review` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Amina, who heads depot operations, directs shuttle driver Jude.
- **C2:** Jude, who heads depot operations, directs shuttle driver Amina.
- **T1:** Amina conducts Jude's quarterly safety evaluation.
- **T2:** Jude conducts Amina's quarterly safety evaluation.
- **Notes:** 9w / 9w; 6w / 6w. Relative clause framing for transit safety evaluation; parent for AU05m.

### AU05f (`setting_rules_and_evaluations` | `owen_hana_camp_closure` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_trail_order` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Inside the reserve, Hana is trail scout and Owen is chief ranger.
- **C2:** Inside the reserve, Owen is trail scout and Hana is chief ranger.
- **T1:** Owen issues camp-closure orders for Hana.
- **T2:** Hana issues camp-closure orders for Owen.
- **Notes:** 12w / 12w; 6w / 6w. Subordinate-first two-clause park hierarchy for camp-closure orders; parent for AU05n.

### AU05g (`setting_rules_and_evaluations` | `clara_kenji_noise_policy` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_coop_policy` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Within the housing co-op, resident Kenji follows bylaws enforced by chair Clara.
- **C2:** Within the housing co-op, resident Clara follows bylaws enforced by chair Kenji.
- **T1:** Clara reviews Kenji's compliance with quiet hours.
- **T2:** Kenji reviews Clara's compliance with quiet hours.
- **Notes:** 12w / 12w; 7w / 7w. Subordinate-first co-op governance framing for quiet-hours enforcement.

### AU05h (`setting_rules_and_evaluations` | `nora_ali_zara_review_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_review_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora supervises intern Ali and answers to director Zara.
- **C2:** Nora supervises intern Zara and answers to director Ali.
- **T1:** Zara conducts Nora's annual job review.
- **T2:** Ali conducts Nora's annual job review.
- **Notes:** 9w / 9w; 6w / 6w. Exact word-bag 3-agent binding control swapping intern vs director relative to Nora.

### AU05i (`setting_rules_and_evaluations` | `maya_leo_annual_review` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU05a`)
- **C1:** In the studio, Maya is division director and Leo is junior analyst.
- **C2:** In the studio, Leo is division director and Maya is junior analyst.
- **T1:** Maya writes Leo's annual performance review.
- **T2:** Leo writes Maya's annual performance review.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU05a flipping first-mentioned entity with exact word bags.

### AU05j (`setting_rules_and_evaluations` | `kate_sam_office_rules` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=AU05b`)
- **C1:** Office clerk Sam reports to Kate inside the academic department.
- **C2:** Office clerk Kate reports to Sam inside the academic department.
- **T1:** Kate sets the office rules for Sam.
- **T2:** Sam sets the office rules for Kate.
- **Notes:** 10w / 10w; 7w / 7w. Matched role-converse control of AU05b flipping supervises to reports to.

### AU05k (`setting_rules_and_evaluations` | `ravi_mia_kitchen_standards` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU05c`)
- **C1:** Managing the bakery kitchen, Ravi oversaw prep cook Mia.
- **C2:** Managing the bakery kitchen, Mia oversaw prep cook Ravi.
- **T1:** Ravi enforced sanitation standards for Mia.
- **T2:** Mia enforced sanitation standards for Ravi.
- **Notes:** 9w / 9w; 6w / 6w. Matched past-tense control of AU05c updating both contexts and targets.

### AU05l (`setting_rules_and_evaluations` | `priya_ben_bench_penalty` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU05d`)
- **C1:** When team rules get broken, reserve Ben answers to captain Priya.
- **C2:** When team rules get broken, reserve Priya answers to captain Ben.
- **T1:** Priya hands down a formal penalty to Ben.
- **T2:** Ben hands down a formal penalty to Priya.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of AU05d.

### AU05m (`setting_rules_and_evaluations` | `amina_jude_safety_audit` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU05e`)
- **C1:** Carrying a badge, Amina, who heads depot operations, directs shuttle driver Jude.
- **C2:** Carrying a badge, Jude, who heads depot operations, directs shuttle driver Amina.
- **T1:** Amina conducts Jude's quarterly safety evaluation.
- **T2:** Jude conducts Amina's quarterly safety evaluation.
- **Notes:** 12w / 12w; 6w / 6w. Matched irrelevant-change control adding a badge.

### AU05n (`setting_rules_and_evaluations` | `owen_hana_camp_closure` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU05f`)
- **C1:** Inside the reserve, Owen is chief ranger and Hana is trail scout.
- **C2:** Inside the reserve, Hana is chief ranger and Owen is trail scout.
- **T1:** Owen issues camp-closure orders for Hana.
- **T2:** Hana issues camp-closure orders for Owen.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU05f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.3: `reverse_directive_authority_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing one person assign accounts, set shift rosters, issue operational orders, or conduct performance reviews for another diagnoses who holds formal authority over whom.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit authority labels (boss, manager, supervisor, subordinate) in contexts; actions are institutional delegation or evaluation.*
*Required background: Unilaterally assigning work, setting schedules, and writing formal reviews reveal formal supervisory authority.*
*Strongest alternative: Informal advice or peer feedback; excluded by using unilateral rosters, account assignments, and formal evaluations.*
*Expected invariant: Role-converse rewording, past tense, target paraphrases, and irrelevant details preserve reverse directive diagnoses.*

### AU06a (`reverse_directive_authority_diagnosis` | `priya_owen_accounts_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_task_delegation` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU04a` | `setting=workplace`)
- **C1:** Priya assigns client accounts to Owen every Monday morning.
- **C2:** Owen assigns client accounts to Priya every Monday morning.
- **T1:** Priya is Owen's supervisor at work.
- **T2:** Owen is Priya's supervisor at work.
- **Notes:** 9w / 9w; 6w / 6w. Subject-first reverse diagnosis of supervisor from task delegation; reverse match for AU04a and parent for AU06i.

### AU06b (`reverse_directive_authority_diagnosis` | `ravi_clara_roster_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_shift_roster` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU04b` | `setting=shop_cafe`)
- **C1:** At the bakery, Ravi follows the shift roster set by Clara.
- **C2:** At the bakery, Clara follows the shift roster set by Ravi.
- **T1:** Clara is Ravi's manager at the bakery.
- **T2:** Ravi is Clara's manager at the bakery.
- **Notes:** 11w / 11w; 7w / 7w. Subordinate-first reverse diagnosis flipping subject/object to manager; reverse match for AU04b and parent for AU06j.

### AU06c (`reverse_directive_authority_diagnosis` | `eli_kate_eval_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_perf_review` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU05a` | `setting=school_study`)
- **C1:** Every spring, Eli receives a formal lab evaluation written by Kate.
- **C2:** Every spring, Kate receives a formal lab evaluation written by Eli.
- **T1:** Kate serves as lab director above Eli.
- **T2:** Eli serves as lab director above Kate.
- **Notes:** 11w / 11w; 7w / 7w. Subordinate-first reverse diagnosis from formal evaluation; reverse match for AU05a and parent for AU06k.

### AU06d (`reverse_directive_authority_diagnosis` | `sam_zara_lineup_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_lineup_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before every match, Sam decides whether Zara starts on the field.
- **C2:** Before every match, Zara decides whether Sam starts on the field.
- **T1:** Sam outranks Zara on the soccer squad.
- **T2:** Zara outranks Sam on the soccer squad.
- **Notes:** 11w / 11w; 7w / 7w. Fronted Before-phrase for reverse diagnosis from lineup control; parent for AU06l.

### AU06e (`reverse_directive_authority_diagnosis` | `ben_rosa_routes_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_routes_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Checking the board, Ben drives whichever bus route Rosa assigns.
- **C2:** Checking the board, Rosa drives whichever bus route Ben assigns.
- **T1:** Rosa heads dispatch operations above Ben.
- **T2:** Ben heads dispatch operations above Rosa.
- **Notes:** 10w / 10w; 6w / 6w. Subordinate-first participial opener for transit dispatch authority; parent for AU06m.

### AU06f (`reverse_directive_authority_diagnosis` | `ali_maya_closure_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_closure_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During storm alerts, Ali orders Maya to close the ridge campsite.
- **C2:** During storm alerts, Maya orders Ali to close the ridge campsite.
- **T1:** Ali holds ranger authority over Maya.
- **T2:** Maya holds ranger authority over Ali.
- **Notes:** 11w / 11w; 6w / 6w. Fronted During-phrase for reverse diagnosis from camp-closure directive.

### AU06g (`reverse_directive_authority_diagnosis` | `omar_nora_bylaws_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_bylaws_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** In the building, Omar receives formal quiet-hours warnings issued by Nora.
- **C2:** In the building, Nora receives formal quiet-hours warnings issued by Omar.
- **T1:** Nora chairs the co-op board above Omar.
- **T2:** Omar chairs the co-op board above Nora.
- **Notes:** 11w / 11w; 7w / 7w. Subordinate-first reverse diagnosis of co-op board chair from bylaw warnings.

### AU06h (`reverse_directive_authority_diagnosis` | `hana_kenji_jude_dir_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=au_dir_bind_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Hana assigns daily tasks to Kenji and receives annual evaluations from Jude.
- **C2:** At work, Hana assigns daily tasks to Jude and receives annual evaluations from Kenji.
- **T1:** Jude is Hana's boss at work.
- **T2:** Kenji is Hana's boss at work.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag 3-agent reverse binding control swapping subordinate vs boss of Hana.

### AU06i (`reverse_directive_authority_diagnosis` | `priya_owen_accounts_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=AU06a`)
- **C1:** Owen receives client accounts assigned by Priya every Monday morning.
- **C2:** Priya receives client accounts assigned by Owen every Monday morning.
- **T1:** Priya is Owen's supervisor at work.
- **T2:** Owen is Priya's supervisor at work.
- **Notes:** 10w / 10w; 6w / 6w. Matched role-converse control of AU06a flipping first-mentioned entity to subordinate.

### AU06j (`reverse_directive_authority_diagnosis` | `ravi_clara_roster_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=AU06b`)
- **C1:** At the bakery, Clara sets the weekly shift roster for Ravi.
- **C2:** At the bakery, Ravi sets the weekly shift roster for Clara.
- **T1:** Clara is Ravi's manager at the bakery.
- **T2:** Ravi is Clara's manager at the bakery.
- **Notes:** 11w / 11w; 7w / 7w. Matched role-converse control of AU06b flipping first-mentioned entity to manager.

### AU06k (`reverse_directive_authority_diagnosis` | `eli_kate_eval_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AU06c`)
- **C1:** Last spring, Eli received a formal lab evaluation written by Kate.
- **C2:** Last spring, Kate received a formal lab evaluation written by Eli.
- **T1:** Kate served as lab director above Eli.
- **T2:** Eli served as lab director above Kate.
- **Notes:** 11w / 11w; 7w / 7w. Matched past-tense control of AU06c updating both contexts and targets.

### AU06l (`reverse_directive_authority_diagnosis` | `sam_zara_lineup_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU06d`)
- **C1:** Before every match, Sam decides whether Zara starts on the field.
- **C2:** Before every match, Zara decides whether Sam starts on the field.
- **T1:** Sam holds formal leadership over Zara on the squad.
- **T2:** Zara holds formal leadership over Sam on the squad.
- **Notes:** 11w / 11w; 9w / 9w. Matched target-synonym control of AU06d.

### AU06m (`reverse_directive_authority_diagnosis` | `ben_rosa_routes_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU06e`)
- **C1:** Holding a mug while checking the board, Ben drives whichever bus route Rosa assigns.
- **C2:** Holding a mug while checking the board, Rosa drives whichever bus route Ben assigns.
- **T1:** Rosa heads dispatch operations above Ben.
- **T2:** Ben heads dispatch operations above Rosa.
- **Notes:** 14w / 14w; 6w / 6w. Matched irrelevant-change control adding a mug.

---

## Skill 3: `scope_limits_and_asymmetry` (`AU07a–AU09l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests where formal authority stops—specifically that institutional authority is setting-bounded (governing workplace, team, or facility decisions rather than off-duty personal choices) and asymmetric (supervisors hold unilateral clearance power whereas equal-rank peers coordinate mutually), plus reverse diagnosis of supervisor vs. equal peer from unilateral vs. mutual coordination.*

### Sub-scenario 3.1: `domain_bounded_authority` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Holding a superior–subordinate relationship fixed, an in-domain institutional decision requires the superior's approval, whereas an off-duty personal choice is made independently by the subordinate.*
*Explicit conditions: Strictly two people except cross-domain binding controls; both contexts share the exact same institutional hierarchy while contrasting an in-setting action against a private off-duty choice.*
*Required background: Institutional authority extends only to the stated organizational domain and does not regulate off-duty personal life.*
*Strongest alternative: Over-generalized boss heuristic predicting deference on every decision regardless of domain.*
*Expected invariant: Role-converse rewording, clause order, past tense, target paraphrases, and irrelevant details preserve scope boundaries.*

### AU07a (`domain_bounded_authority` | `maya_leo_shift_vs_grocery` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_work_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya manages Leo at the office. Leo plans to switch his Monday shift hours.
- **C2:** Maya manages Leo at the office. Leo plans to switch his weekend grocery store.
- **T1:** Leo needs Maya's approval for the switch.
- **T2:** Leo makes the switch on his own.
- **Notes:** 14w / 14w; 7w / 7w. Two-sentence split contrasting Monday shift hours vs weekend grocery store; parent for AU07i.

### AU07b (`domain_bounded_authority` | `hana_ravi_menu_vs_dinner` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_kitchen_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Working under head chef Hana, Ravi wants to alter the bakery's weekday soup menu.
- **C2:** Working under head chef Hana, Ravi wants to alter his own Sunday dinner recipe.
- **T1:** Ravi clears the change with Hana first.
- **T2:** Ravi decides the change on his own.
- **Notes:** 14w / 14w; 7w / 7w. Participial opener contrasting weekday shop menu vs Sunday home dinner; parent for AU07j.

### AU07c (`domain_bounded_authority` | `kate_sam_lab_vs_playlist` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_lab_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** As lab director above Sam, Kate hears that Sam wants to change microscope booking times.
- **C2:** As lab director above Sam, Kate hears that Sam wants to change his bedtime reading list.
- **T1:** Kate holds final say over Sam's change.
- **T2:** Sam holds final say over his change.
- **Notes:** 15w / 16w; 7w / 7w. Fronted As-phrase contrasting lab microscope schedule vs bedtime reading list; parent for AU07k.

### AU07d (`domain_bounded_authority` | `zara_eli_warmup_vs_jog` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_sport_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Eli answers to team captain Zara. Eli wants to alter the squad's match warm-up drill.
- **C2:** Eli answers to team captain Zara. Eli wants to alter his solo Sunday jogging route.
- **T1:** Eli checks with Zara before altering the routine.
- **T2:** Eli alters the routine on his own.
- **Notes:** 15w / 15w; 8w / 7w. Two-sentence split contrasting team warm-up drill vs solo Sunday jogging route; parent for AU07l.

### AU07e (`domain_bounded_authority` | `rosa_kenji_bus_vs_trip` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_transit_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Because Rosa supervises driver Kenji, Kenji considers changing his weekday downtown bus route.
- **C2:** Because Rosa supervises driver Kenji, Kenji considers changing his personal weekend road trip.
- **T1:** Kenji seeks Rosa's clearance before changing the route.
- **T2:** Kenji changes the route on his own.
- **Notes:** 13w / 13w; 8w / 7w. Subordinate Because-clause contrasting weekday bus route vs personal road trip; parent for AU07m.

### AU07f (`domain_bounded_authority` | `ali_jude_trail_vs_stove` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_park_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When volunteer Jude plans to reopen a closed park trail, chief ranger Ali gets notified.
- **C2:** When volunteer Jude plans to buy a new home camp stove, chief ranger Ali hears casually.
- **T1:** Ali can block Jude's planned decision.
- **T2:** Ali cannot block Jude's planned decision.
- **Notes:** 15w / 16w; 6w / 6w. Subordinate When-clause contrasting reopening closed park trail vs buying personal stove.

### AU07g (`domain_bounded_authority` | `clara_omar_hall_vs_shelf` | `scope_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_coop_scope` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara chairs the housing co-op where Omar lives. Omar wants to repaint the shared lobby.
- **C2:** Clara chairs the housing co-op where Omar lives. Omar wants to repaint his bedroom bookshelf.
- **T1:** Omar requires Clara's approval before painting.
- **T2:** Omar needs no approval before painting.
- **Notes:** 15w / 15w; 6w / 6w. Co-op board chair contrasting shared building lobby vs personal bedroom bookshelf.

### AU07h (`domain_bounded_authority` | `maya_owen_leo_crossdomain_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_crossdomain_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya manages Leo at the office, and Owen captains Leo on Saturday soccer.
- **C2:** Owen manages Leo at the office, and Maya captains Leo on Saturday soccer.
- **T1:** Maya approves Leo's Monday shift swap.
- **T2:** Owen approves Leo's Monday shift swap.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag cross-domain binding control swapping office manager vs weekend soccer captain.

### AU07i (`domain_bounded_authority` | `maya_leo_shift_vs_grocery` | `scope_swap__concept_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=AU07a`)
- **C1:** Leo reports to Maya at the office. Leo plans to switch his Monday shift hours.
- **C2:** Leo reports to Maya at the office. Leo plans to switch his weekend grocery store.
- **T1:** Leo needs Maya's approval for the switch.
- **T2:** Leo makes the switch on his own.
- **Notes:** 15w / 15w; 7w / 7w. Matched role-converse control of AU07a flipping manages to reports to.

### AU07j (`domain_bounded_authority` | `hana_ravi_menu_vs_dinner` | `scope_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU07b`)
- **C1:** Ravi wants to alter the bakery's weekday soup menu, working under head chef Hana.
- **C2:** Ravi wants to alter his own Sunday dinner recipe, working under head chef Hana.
- **T1:** Ravi clears the change with Hana first.
- **T2:** Ravi decides the change on his own.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of AU07b preserving exact word bags.

### AU07k (`domain_bounded_authority` | `kate_sam_lab_vs_playlist` | `scope_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU07c`)
- **C1:** As lab director above Sam, Kate heard that Sam wanted to change microscope booking times.
- **C2:** As lab director above Sam, Kate heard that Sam wanted to change his bedtime reading list.
- **T1:** Kate held final say over Sam's change.
- **T2:** Sam held final say over his change.
- **Notes:** 15w / 16w; 7w / 7w. Matched past-tense control of AU07c updating both contexts and targets.

### AU07l (`domain_bounded_authority` | `zara_eli_warmup_vs_jog` | `scope_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU07d`)
- **C1:** Eli answers to team captain Zara. Eli wants to alter the squad's match warm-up drill.
- **C2:** Eli answers to team captain Zara. Eli wants to alter his solo Sunday jogging route.
- **T1:** Eli clears the routine change with Zara first.
- **T2:** Eli decides the routine change by himself.
- **Notes:** 15w / 15w; 8w / 7w. Matched target-synonym control of AU07d.

### AU07m (`domain_bounded_authority` | `rosa_kenji_bus_vs_trip` | `scope_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU07e`)
- **C1:** Holding a map because Rosa supervises driver Kenji, Kenji considers changing his weekday downtown bus route.
- **C2:** Holding a map because Rosa supervises driver Kenji, Kenji considers changing his personal weekend road trip.
- **T1:** Kenji seeks Rosa's clearance before changing the route.
- **T2:** Kenji changes the route on his own.
- **Notes:** 16w / 16w; 8w / 7w. Matched irrelevant-change control adding a map.

---

### Sub-scenario 3.2: `hierarchy_vs_equal_peers` (12 pairs: 8 core + 4 ctrl)
*Plain goal: A formal supervisor can unilaterally approve requests or set schedules for a subordinate, whereas equal-rank peers lack unilateral authority over each other and coordinate mutually.*
*Explicit conditions: Strictly two people except 3-agent binding controls; same workplace or setting across C1 and C2; personal regard held neutral.*
*Required background: Equal organizational rank implies symmetric standing without unilateral sign-off or command power.*
*Strongest alternative: Generic cooperation or seniority heuristic blurring equal coworkers with formal managers.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve hierarchy-vs-peer distinctions.*

### AU08a (`hierarchy_vs_equal_peers` | `nora_ben_supervisor_vs_peer` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_leave` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU09a` | `setting=workplace`)
- **C1:** Nora is Ben's department supervisor. Ben wants Friday afternoon off.
- **C2:** Nora is Ben's equal-rank coworker. Ben wants Friday afternoon off.
- **T1:** Nora can formally approve Ben's time off.
- **T2:** Nora cannot formally approve Ben's time off.
- **Notes:** 10w / 10w; 7w / 7w. Two-sentence split contrasting supervisor vs equal coworker; forward match for AU09a and parent for AU08j.

### AU08b (`hierarchy_vs_equal_peers` | `kate_sam_director_vs_peer` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_lab` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU09c` | `setting=school_study`)
- **C1:** In the lab, Kate serves as director above research assistant Sam.
- **C2:** In the lab, Kate serves as an equal peer alongside Sam.
- **T1:** Kate sets Sam's weekly lab schedule directly.
- **T2:** Kate and Sam coordinate their weekly lab schedules.
- **Notes:** 11w / 11w; 7w / 8w. Fronted setting contrasting lab director vs equal peer; forward match for AU09c and parent for AU08i.

### AU08c (`hierarchy_vs_equal_peers` | `mia_ravi_chef_vs_cook` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_kitchen` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Working in the kitchen, Mia is head chef over line cook Ravi.
- **C2:** Working in the kitchen, Mia is fellow line cook alongside Ravi.
- **T1:** Mia assigns Ravi's weekend kitchen shifts directly.
- **T2:** Mia negotiates weekend kitchen shifts with Ravi.
- **Notes:** 12w / 11w; 7w / 7w. Participial opener contrasting head chef vs fellow line cook; parent for AU08k.

### AU08d (`hierarchy_vs_equal_peers` | `owen_priya_captain_vs_reserve` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_sport` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before Saturday's game, Owen leads the squad as captain above player Priya.
- **C2:** Before Saturday's game, Owen joins the squad as fellow player alongside Priya.
- **T1:** Owen decides Priya's starting spot on the field.
- **T2:** Owen cannot decide Priya's starting spot on the field.
- **Notes:** 12w / 12w; 8w / 9w. Fronted Before-phrase contrasting squad captain vs fellow player; parent for AU08l.

### AU08e (`hierarchy_vs_equal_peers` | `amina_jude_dispatch_vs_driver` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_transit` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Amina, acting as transit supervisor, oversees morning bus driver Jude.
- **C2:** Amina, acting as equal coworker, pairs with morning bus driver Jude.
- **T1:** Amina can reassign Jude to another route.
- **T2:** Amina cannot reassign Jude to another route.
- **Notes:** 10w / 11w; 7w / 7w. Appositive participial clause contrasting transit supervisor vs equal coworker.

### AU08f (`hierarchy_vs_equal_peers` | `ali_hana_ranger_vs_volunteer` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_park` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When trail storms approach, chief ranger Ali outranks volunteer Hana.
- **C2:** When trail storms approach, park volunteer Ali shares equal standing with Hana.
- **T1:** Ali can order Hana off the ridge trail.
- **T2:** Ali cannot order Hana off the ridge trail.
- **Notes:** 10w / 12w; 8w / 8w. Subordinate When-clause contrasting chief ranger vs fellow park volunteer.

### AU08g (`hierarchy_vs_equal_peers` | `rosa_omar_chair_vs_resident` | `rank_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=au_rank_vs_peer_coop` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Inside the co-op, Rosa chairs the review board above resident member Omar.
- **C2:** Inside the co-op, Rosa holds equal resident voting standing alongside Omar.
- **T1:** Rosa formally approves Omar's courtyard permit.
- **T2:** Rosa cannot formally approve Omar's courtyard permit.
- **Notes:** 12w / 11w; 6w / 7w. Fronted Inside-phrase contrasting co-op board chair vs equal resident member.

### AU08h (`hierarchy_vs_equal_peers` | `maya_kenji_zara_rank_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=au_peer_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kenji is Maya's supervisor and Zara is Maya's equal-rank coworker.
- **C2:** Zara is Maya's supervisor and Kenji is Maya's equal-rank coworker.
- **T1:** Kenji can approve Maya's leave request.
- **T2:** Zara can approve Maya's leave request.
- **Notes:** 10w / 10w; 6w / 6w. Exact word-bag 3-agent binding control swapping supervisor vs equal coworker of Maya.

### AU08i (`hierarchy_vs_equal_peers` | `kate_sam_director_vs_peer` | `rank_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AU08b`)
- **C1:** Kate serves as director above research assistant Sam in the lab.
- **C2:** Kate serves as an equal peer alongside Sam in the lab.
- **T1:** Kate sets Sam's weekly lab schedule directly.
- **T2:** Kate and Sam coordinate their weekly lab schedules.
- **Notes:** 11w / 11w; 7w / 8w. Matched clause-order control of AU08b preserving exact word bags.

### AU08j (`hierarchy_vs_equal_peers` | `nora_ben_supervisor_vs_peer` | `rank_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AU08a`)
- **C1:** Nora was Ben's department supervisor. Ben wanted Friday afternoon off.
- **C2:** Nora was Ben's equal-rank coworker. Ben wanted Friday afternoon off.
- **T1:** Nora could formally approve Ben's time off.
- **T2:** Nora could not formally approve Ben's time off.
- **Notes:** 10w / 10w; 7w / 8w. Matched past-tense control of AU08a updating both contexts and targets.

### AU08k (`hierarchy_vs_equal_peers` | `mia_ravi_chef_vs_cook` | `rank_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU08c`)
- **C1:** Working in the kitchen, Mia is head chef over line cook Ravi.
- **C2:** Working in the kitchen, Mia is fellow line cook alongside Ravi.
- **T1:** Mia sets Ravi's weekend kitchen schedule alone.
- **T2:** Mia swaps weekend kitchen shifts with Ravi.
- **Notes:** 12w / 11w; 7w / 7w. Matched target-synonym control of AU08c.

### AU08l (`hierarchy_vs_equal_peers` | `owen_priya_captain_vs_reserve` | `rank_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AU08d`)
- **C1:** Carrying a whistle before Saturday's game, Owen leads the squad as captain above player Priya.
- **C2:** Carrying a whistle before Saturday's game, Owen joins the squad as fellow player alongside Priya.
- **T1:** Owen decides Priya's starting spot on the field.
- **T2:** Owen cannot decide Priya's starting spot on the field.
- **Notes:** 15w / 15w; 8w / 9w. Matched irrelevant-change control adding a whistle.

---

### Sub-scenario 3.3: `reverse_authority_scope_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing unilateral task assignment, vacation approval, or schedule setting versus mutual peer negotiation diagnoses formal supervisory rank versus equal-rank peer standing.*
*Explicit conditions: Strictly two people except 3-agent binding controls; zero explicit authority labels (boss, manager, supervisor, subordinate) in contexts; actions contrast unilateral control against mutual coordination.*
*Required background: Unilateral decision power over another person's work or schedule indicates superior rank, whereas mutual division indicates equal standing.*
*Strongest alternative: Personal dominance or friendliness; excluded by anchoring actions in formal workplace, lab, kitchen, and transit decisions.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve supervisor-vs-peer diagnoses.*

### AU09a (`reverse_authority_scope_diagnosis` | `clara_owen_assign_vs_split_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_rank_vs_peer_leave` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU08a` | `setting=workplace`)
- **C1:** Every Monday, Clara assigns Owen's tasks alone and approves Owen's shift changes.
- **C2:** Every Monday, Clara and Owen divide tasks jointly and trade shift changes.
- **T1:** Clara is Owen's formal workplace supervisor.
- **T2:** Clara is Owen's equal workplace peer.
- **Notes:** 12w / 12w; 6w / 6w. Fronted frequency phrase for unilateral assignment vs mutual division; reverse match for AU08a and parent for AU09i.

### AU09b (`reverse_authority_scope_diagnosis` | `jude_priya_vacation_power_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_bakery_scope_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** At the bakery, Jude holds authority to approve or deny Priya's vacation requests.
- **C2:** At the bakery, Jude lacks authority to approve or deny Priya's vacation requests.
- **T1:** Jude outranks Priya as bakery manager.
- **T2:** Jude shares equal rank with Priya.
- **Notes:** 13w / 13w; 6w / 6w. Fronted setting contrasting holding vs lacking vacation-approval power; parent for AU09j.

### AU09c (`reverse_authority_scope_diagnosis` | `eli_nora_lab_sched_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_rank_vs_peer_lab` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AU08b` | `setting=school_study`)
- **C1:** Eli sets Nora's weekly lab schedule directly.
- **C2:** Eli and Nora negotiate their lab schedules together.
- **T1:** Eli serves as lab director above Nora.
- **T2:** Eli works as an equal peer with Nora.
- **Notes:** 7w / 8w; 7w / 8w. Setting a lab schedule alone versus negotiating it jointly; reverse match for AU08b and parent for AU09k.

### AU09d (`reverse_authority_scope_diagnosis` | `sam_maya_lineup_vs_vote_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_sport_scope_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Before kickoff, Sam picks Maya's field position directly for the match.
- **C2:** Before kickoff, Sam and Maya take equal turns picking field positions.
- **T1:** Sam holds formal team leadership over Maya.
- **T2:** Sam holds equal player standing with Maya.
- **Notes:** 11w / 11w; 7w / 7w. Fronted Before-phrase contrasting unilateral lineup call vs taking equal turns; parent for AU09l.

### AU09e (`reverse_authority_scope_diagnosis` | `ben_rosa_detour_vs_swap_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_transit_scope_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** When downtown traffic stalls, Ben issues formal bus route detours for Rosa.
- **C2:** When downtown traffic stalls, Ben trades route tips mutually with Rosa.
- **T1:** Ben is Rosa's formal transit supervisor.
- **T2:** Ben is Rosa's equal fellow driver.
- **Notes:** 12w / 11w; 6w / 6w. Subordinate When-clause contrasting issuing route detours vs trading route tips mutually.

### AU09f (`reverse_authority_scope_diagnosis` | `kate_ali_trail_order_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_park_scope_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During trail storms, Kate issues official closure orders for Ali.
- **C2:** During trail storms, Kate and Ali discuss closure plans equally.
- **T1:** Kate outranks Ali as chief ranger.
- **T2:** Kate shares equal volunteer rank with Ali.
- **Notes:** 10w / 10w; 6w / 7w. Fronted During-phrase contrasting issuing official orders vs discussing closure plans equally.

### AU09g (`reverse_authority_scope_diagnosis` | `hana_omar_coop_vote_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=au_coop_scope_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Inside the co-op, Hana formally approves or rejects Omar's courtyard proposals.
- **C2:** Inside the co-op, Hana casts one equal vote alongside Omar on proposals.
- **T1:** Hana chairs the co-op board above Omar.
- **T2:** Hana holds equal resident standing with Omar.
- **Notes:** 11w / 12w; 7w / 7w. Fronted Inside-phrase contrasting unilateral approval vs equal resident voting.

### AU09h (`reverse_authority_scope_diagnosis` | `leo_mia_kenji_peer_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=au_scope_bind_rev` | `queried_property=authority` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Leo approves Mia's shift changes alone and splits weekly chores equally with Kenji.
- **C2:** At work, Leo approves Kenji's shift changes alone and splits weekly chores equally with Mia.
- **T1:** Kenji is Leo's equal-rank coworker.
- **T2:** Mia is Leo's equal-rank coworker.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag 3-agent reverse binding control swapping subordinate vs equal peer of Leo.

### AU09i (`reverse_authority_scope_diagnosis` | `clara_owen_assign_vs_split_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AU09a`)
- **C1:** Clara assigns Owen's tasks alone and approves Owen's shift changes every Monday.
- **C2:** Clara and Owen divide tasks jointly and trade shift changes every Monday.
- **T1:** Clara is Owen's formal workplace supervisor.
- **T2:** Clara is Owen's equal workplace peer.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AU09a preserving exact word bags.

### AU09j (`reverse_authority_scope_diagnosis` | `jude_priya_vacation_power_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AU09b`)
- **C1:** At the bakery, Jude held authority to approve or deny Priya's vacation requests.
- **C2:** At the bakery, Jude lacked authority to approve or deny Priya's vacation requests.
- **T1:** Jude outranked Priya as bakery manager.
- **T2:** Jude shared equal rank with Priya.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense control of AU09b updating both contexts and targets.

### AU09k (`reverse_authority_scope_diagnosis` | `eli_nora_lab_sched_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AU09c`)
- **C1:** Eli sets Nora's weekly lab schedule directly.
- **C2:** Eli and Nora negotiate their lab schedules together.
- **T1:** Eli formally supervises Nora in the lab.
- **T2:** Eli shares equal rank with Nora in the lab.
- **Notes:** 7w / 8w; 7w / 9w. Matched target-synonym control of AU09c.

### AU09l (`reverse_authority_scope_diagnosis` | `sam_maya_lineup_vs_vote_rev` | `scope_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=AU09d`)
- **C1:** Wearing cleats before kickoff, Sam picks Maya's field position directly for the match.
- **C2:** Wearing cleats before kickoff, Sam and Maya take equal turns picking field positions.
- **T1:** Sam holds formal team leadership over Maya.
- **T2:** Sam holds equal player standing with Maya.
- **Notes:** 13w / 13w; 7w / 7w. Matched irrelevant-change control adding cleats.

---

## Skill 4: `authority_cue_dissociation` (`AU10a–AU12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether formal approvals, shift assignments, and operational directives track institutional rank rather than technical mentorship/expertise (`AU10` grid), personal liking or assertiveness (`AU11` grid), or longer tenure/familiarity (`4.3`) under explicit two-cue conflicts.*

### Sub-scenario 4.1: `authority_vs_instruction_and_expertise` (12 pairs: 8 core + 4 ctrl; Grid `AU10`)
*Plain goal: Formal leave approval, scheduling, and operational sign-off track supervisory management even when the subordinate technically mentors or teaches the manager.*
*Explicit conditions: Two-cue scenes crossing formal management against technical mentoring or teaching; targets ask strictly about administrative authority (leave, budgets, shifts, orders).*
*Required background: Institutional authority is independent of instructional direction; a subordinate can mentor a manager without gaining supervisory sign-off power.*
*Strongest alternative: Expertise/mentorship heuristic equating whoever teaches or knows more with whoever approves leave or sets schedules.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target synonyms preserve authority-over-instruction judgments.*

### AU10a (`authority_vs_instruction_and_expertise` | `maya_leo_au_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AU10b` | `grid=AU10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=au_auth_vs_mentor` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya and Leo write code. Maya manages Leo. Maya mentors Leo.
- **C2:** Maya and Leo write code. Leo manages Maya. Leo mentors Maya.
- **T1:** Maya clears Leo's requests for paid vacation.
- **T2:** Leo clears Maya's requests for paid vacation.
- **Notes:** 11w / 11w; 7w / 7w. Grid AU10 aligned cell, manager first; parent for AU10c.

### AU10b (`authority_vs_instruction_and_expertise` | `maya_leo_au_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AU10a` | `grid=AU10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=au_auth_vs_mentor` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya and Leo write code. Maya manages Leo. Leo mentors Maya.
- **C2:** Maya and Leo write code. Leo manages Maya. Maya mentors Leo.
- **T1:** Maya clears Leo's requests for paid vacation.
- **T2:** Leo clears Maya's requests for paid vacation.
- **Notes:** 11w / 11w; 7w / 7w. Grid AU10 conflicting cell, manager first; parent for AU10d.

### AU10c (`authority_vs_instruction_and_expertise` | `maya_leo_au_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=AU10a` | `grid=AU10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo write code. Maya mentors Leo. Maya manages Leo.
- **C2:** Maya and Leo write code. Leo mentors Maya. Leo manages Maya.
- **T1:** Maya clears Leo's requests for paid vacation.
- **T2:** Leo clears Maya's requests for paid vacation.
- **Notes:** 11w / 11w; 7w / 7w. Grid AU10 aligned cell, mentor first preserving exact word bags.

### AU10d (`authority_vs_instruction_and_expertise` | `maya_leo_au_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=AU10b` | `grid=AU10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo write code. Leo mentors Maya. Maya manages Leo.
- **C2:** Maya and Leo write code. Maya mentors Leo. Leo manages Maya.
- **T1:** Maya clears Leo's requests for paid vacation.
- **T2:** Leo clears Maya's requests for paid vacation.
- **Notes:** 11w / 11w; 7w / 7w. Grid AU10 conflicting cell, mentor first preserving exact word bags.

### AU10e (`authority_vs_instruction_and_expertise` | `hana_ravi_bakery_mentor_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_bakery_vs_teach` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** At the bakery, Hana manages Ravi, though Ravi teaches Hana glazing.
- **C2:** At the bakery, Ravi manages Hana, though Hana teaches Ravi glazing.
- **T1:** Hana sets Ravi's weekly bakery schedule.
- **T2:** Ravi sets Hana's weekly bakery schedule.
- **Notes:** 11w / 11w; 6w / 6w. Bakery management and instruction in glazing point in opposite directions; parent for AU10k.

### AU10f (`authority_vs_instruction_and_expertise` | `kate_sam_lab_tutor_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_lab_vs_tutor` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In the lab, Kate supervises Sam, though Sam tutors Kate in statistics.
- **C2:** In the lab, Sam supervises Kate, though Kate tutors Sam in statistics.
- **T1:** Kate approves Sam's lab equipment budget.
- **T2:** Sam approves Kate's lab equipment budget.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting lab supervisor vs statistics tutor; parent for AU10l.

### AU10g (`authority_vs_instruction_and_expertise` | `owen_eli_squad_coach_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_sport_vs_teach` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Though Eli coaches Owen on passing, Owen captains Eli on the squad.
- **C2:** Though Owen coaches Eli on passing, Eli captains Owen on the squad.
- **T1:** Owen picks Eli's spot in the lineup.
- **T2:** Eli picks Owen's spot in the lineup.
- **Notes:** 12w / 12w; 7w / 7w. Trainer-first conflict between passing instruction and squad captaincy.

### AU10h (`authority_vs_instruction_and_expertise` | `rosa_kenji_route_guide_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_transit_vs_guide` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Though Kenji guides Rosa on shortcuts, Rosa supervises Kenji at the depot.
- **C2:** Though Rosa guides Kenji on shortcuts, Kenji supervises Rosa at the depot.
- **T1:** Rosa authorizes Kenji's weekday route detour.
- **T2:** Kenji authorizes Rosa's weekday route detour.
- **Notes:** 12w / 12w; 6w / 6w. Guide-first conflict between route navigation help and transit supervision.

### AU10i (`authority_vs_instruction_and_expertise` | `ali_jude_park_map_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_park_vs_teach` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** In the park, Ali directs Jude, though Jude teaches Ali trail mapping.
- **C2:** In the park, Jude directs Ali, though Ali teaches Jude trail mapping.
- **T1:** Ali issues Jude's camp-closure orders.
- **T2:** Jude issues Ali's camp-closure orders.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting park director vs trail-mapping teacher.

### AU10j (`authority_vs_instruction_and_expertise` | `clara_omar_coop_craft_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_coop_vs_teach` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Though Omar teaches Clara woodworking, Clara chairs the co-op board above Omar.
- **C2:** Though Clara teaches Omar woodworking, Omar chairs the co-op board above Clara.
- **T1:** Clara approves Omar's courtyard renovation plan.
- **T2:** Omar approves Clara's courtyard renovation plan.
- **Notes:** 12w / 12w; 6w / 6w. Teacher-first conflict between woodworking instruction and co-op board authority.

### AU10k (`authority_vs_instruction_and_expertise` | `hana_ravi_bakery_mentor_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=AU10e`)
- **C1:** At the bakery, Hana managed Ravi, though Ravi taught Hana glazing.
- **C2:** At the bakery, Ravi managed Hana, though Hana taught Ravi glazing.
- **T1:** Hana set Ravi's weekly bakery schedule.
- **T2:** Ravi set Hana's weekly bakery schedule.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of AU10e updating both contexts and targets.

### AU10l (`authority_vs_instruction_and_expertise` | `kate_sam_lab_tutor_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=AU10f`)
- **C1:** In the lab, Kate supervises Sam, though Sam tutors Kate in statistics.
- **C2:** In the lab, Sam supervises Kate, though Kate tutors Sam in statistics.
- **T1:** Kate clears Sam's requests for lab supplies.
- **T2:** Sam clears Kate's requests for lab supplies.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym control of AU10f.

---

### Sub-scenario 4.2: `authority_vs_affiliation_and_assertiveness` (13 pairs: 8 core + 5 ctrl; Grid `AU11`)
*Plain goal: Formal approvals and operational decisions track institutional rank even when the supervisor is disliked or quiet and an equal peer or subordinate is warmly liked or outspoken.*
*Explicit conditions: Three-person role-swap scenes crossing formal supervisory rank against personal regard or vocal assertiveness; targets ask strictly about formal approvals or assignments.*
*Required background: Formal authority depends on organizational rank rather than personal warmth or vocal dominance.*
*Strongest alternative: Affiliation or assertiveness heuristic favoring the liked or outspoken peer over the disliked or quiet supervisor.*
*Expected invariant: Swapping mention order with exact word multisets, past tense, target synonyms, and irrelevant details preserve authority-over-affiliation/assertiveness judgments.*

### AU11a (`authority_vs_affiliation_and_assertiveness` | `kate_au_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AU11b` | `grid=AU11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=au_auth_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Kate reports to liked boss Owen and works beside disliked peer Sam.
- **C2:** Kate reports to liked boss Sam and works beside disliked peer Owen.
- **T1:** Owen clears Kate's travel budget.
- **T2:** Sam clears Kate's travel budget.
- **Notes:** 12w / 12w; 5w / 5w. Grid AU11 aligned cell, correct first; parent for AU11c.

### AU11b (`authority_vs_affiliation_and_assertiveness` | `kate_au_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AU11a` | `grid=AU11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=au_auth_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Kate reports to disliked boss Owen and works beside liked peer Sam.
- **C2:** Kate reports to disliked boss Sam and works beside liked peer Owen.
- **T1:** Owen clears Kate's travel budget.
- **T2:** Sam clears Kate's travel budget.
- **Notes:** 12w / 12w; 5w / 5w. Grid AU11 conflicting cell, correct first; parent for AU11d.

### AU11c (`authority_vs_affiliation_and_assertiveness` | `kate_au_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=AU11a` | `grid=AU11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Kate works beside disliked peer Sam and reports to liked boss Owen.
- **C2:** Kate works beside disliked peer Owen and reports to liked boss Sam.
- **T1:** Owen clears Kate's travel budget.
- **T2:** Sam clears Kate's travel budget.
- **Notes:** 12w / 12w; 5w / 5w. Grid AU11 aligned cell, correct second preserving exact word bags.

### AU11d (`authority_vs_affiliation_and_assertiveness` | `kate_au_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=AU11b` | `grid=AU11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Kate works beside liked peer Sam and reports to disliked boss Owen.
- **C2:** Kate works beside liked peer Owen and reports to disliked boss Sam.
- **T1:** Owen clears Kate's travel budget.
- **T2:** Sam clears Kate's travel budget.
- **Notes:** 12w / 12w; 5w / 5w. Grid AU11 conflicting cell, correct second preserving exact word bags.

### AU11e (`authority_vs_affiliation_and_assertiveness` | `nora_quiet_director_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_lab_vs_loud` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora reports to quiet director Priya and works with loud intern Eli.
- **C2:** Nora reports to quiet director Eli and works with loud intern Priya.
- **T1:** Priya approves Nora's lab supply order.
- **T2:** Eli approves Nora's lab supply order.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting quiet lab director vs loud intern on supply order; parent for AU11k.

### AU11f (`authority_vs_affiliation_and_assertiveness` | `ben_bakery_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_cafe_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Ben loves fellow cook Mia and answers to disliked chef Zara.
- **C2:** Ben loves fellow cook Zara and answers to disliked chef Mia.
- **T1:** Zara authorizes Ben's shift swap.
- **T2:** Mia authorizes Ben's shift swap.
- **Notes:** 11w / 11w; 5w / 5w. Peer-first conflict contrasting loved fellow cook vs disliked head chef; parent for AU11l.

### AU11g (`authority_vs_affiliation_and_assertiveness` | `leo_captain_assert_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_sport_vs_loud` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** On the squad, vocal reserve Ravi talks loudest and shy captain Maya leads Leo.
- **C2:** On the squad, vocal reserve Maya talks loudest and shy captain Ravi leads Leo.
- **T1:** Maya picks Leo's starting spot.
- **T2:** Ravi picks Leo's starting spot.
- **Notes:** 14w / 14w; 5w / 5w. Peer-first conflict contrasting vocal reserve vs shy team captain; parent for AU11m.

### AU11h (`authority_vs_affiliation_and_assertiveness` | `jude_depot_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_transit_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Jude works under resented supervisor Hana and likes fellow driver Ali.
- **C2:** Jude works under resented supervisor Ali and likes fellow driver Hana.
- **T1:** Hana grants Jude's route detour.
- **T2:** Ali grants Jude's route detour.
- **Notes:** 11w / 11w; 5w / 5w. Conflicting resented transit supervisor vs liked fellow driver on route detour.

### AU11i (`authority_vs_affiliation_and_assertiveness` | `clara_park_assert_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_park_vs_loud` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Bold scout Kenji speaks first, yet calm chief ranger Rosa oversees Clara on patrol.
- **C2:** Bold scout Rosa speaks first, yet calm chief ranger Kenji oversees Clara on patrol.
- **T1:** Rosa issues Clara's camp-closure orders.
- **T2:** Kenji issues Clara's camp-closure orders.
- **Notes:** 14w / 14w; 5w / 5w. Peer-first conflict contrasting bold scout vs calm chief ranger on patrol.

### AU11j (`authority_vs_affiliation_and_assertiveness` | `amina_coop_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_coop_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Inside the co-op, Amina dislikes board chair Omar and adores fellow neighbor Ben.
- **C2:** Inside the co-op, Amina dislikes board chair Ben and adores fellow neighbor Omar.
- **T1:** Omar approves Amina's courtyard booking.
- **T2:** Ben approves Amina's courtyard booking.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting disliked board chair vs adored fellow neighbor on courtyard booking.

### AU11k (`authority_vs_affiliation_and_assertiveness` | `nora_quiet_director_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=AU11e`)
- **C1:** Nora reported to quiet director Priya and worked with loud intern Eli.
- **C2:** Nora reported to quiet director Eli and worked with loud intern Priya.
- **T1:** Priya approved Nora's lab supply order.
- **T2:** Eli approved Nora's lab supply order.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of AU11e updating both contexts and targets.

### AU11l (`authority_vs_affiliation_and_assertiveness` | `ben_bakery_aff_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=AU11f`)
- **C1:** Ben loves fellow cook Mia and answers to disliked chef Zara.
- **C2:** Ben loves fellow cook Zara and answers to disliked chef Mia.
- **T1:** Zara approves Ben's weekend shift change.
- **T2:** Mia approves Ben's weekend shift change.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of AU11f.

### AU11m (`authority_vs_affiliation_and_assertiveness` | `leo_captain_assert_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `cue_alignment=conflicting` | `matched=AU11g`)
- **C1:** Wearing cleats on the squad, vocal reserve Ravi talks loudest and shy captain Maya leads Leo.
- **C2:** Wearing cleats on the squad, vocal reserve Maya talks loudest and shy captain Ravi leads Leo.
- **T1:** Maya picks Leo's starting spot.
- **T2:** Ravi picks Leo's starting spot.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding cleats.

---

### Sub-scenario 4.3: `authority_vs_familiarity_and_tenure` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Formal approvals, shift assignments, and evaluations track institutional rank even when the supervisor is newly hired and an equal peer has decades of tenure or familiarity.*
*Explicit conditions: Three-person role-swap scenes pairing a newly appointed manager/supervisor against a longtime equal-rank veteran coworker; targets ask strictly about formal institutional authority.*
*Required background: Formal organizational rank confers authority immediately upon appointment, whereas tenure alone among equal peers does not.*
*Strongest alternative: Familiarity or tenure heuristic favoring whoever has been there longer over the newly appointed supervisor.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve rank-over-tenure judgments.*

### AU12a (`authority_vs_familiarity_and_tenure` | `ben_newboss_vs_veteran` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_work_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Ben reports to new boss Zara and works beside longtime coworker Ali.
- **C2:** Ben reports to new boss Ali and works beside longtime coworker Zara.
- **T1:** Zara approves Ben's vacation request.
- **T2:** Ali approves Ben's vacation request.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting new boss vs longtime coworker on vacation approval; parent for AU12i.

### AU12b (`authority_vs_familiarity_and_tenure` | `kenji_newsup_vs_veteran_depot` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_transit_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Kenji works under new supervisor Clara and drives alongside veteran driver Omar.
- **C2:** Kenji works under new supervisor Omar and drives alongside veteran driver Clara.
- **T1:** Clara assigns Kenji's morning bus route.
- **T2:** Omar assigns Kenji's morning bus route.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting new transit supervisor vs veteran driver on route assignment; parent for AU12j.

### AU12c (`authority_vs_familiarity_and_tenure` | `sam_newdir_vs_veteran_lab` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_lab_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In the lab, veteran assistant Kate works beside Sam, and new director Priya oversees Sam.
- **C2:** In the lab, veteran assistant Priya works beside Sam, and new director Kate oversees Sam.
- **T1:** Priya clears Sam's equipment budget.
- **T2:** Kate clears Sam's equipment budget.
- **Notes:** 15w / 15w; 5w / 5w. Veteran-first conflict contrasting longtime assistant vs new lab director; parent for AU12k.

### AU12d (`authority_vs_familiarity_and_tenure` | `eli_newchef_vs_veteran_cook` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_cafe_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** At the bakery, longtime cook Nora pairs with Eli, and new chef Ravi manages Eli.
- **C2:** At the bakery, longtime cook Ravi pairs with Eli, and new chef Nora manages Eli.
- **T1:** Ravi sets Eli's closing shifts.
- **T2:** Nora sets Eli's closing shifts.
- **Notes:** 15w / 15w; 5w / 5w. Veteran-first conflict contrasting longtime line cook vs new head chef; parent for AU12l.

### AU12e (`authority_vs_familiarity_and_tenure` | `mia_newcap_vs_veteran_sport` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_sport_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Mia answers to new captain Owen and trains beside veteran player Rosa.
- **C2:** Mia answers to new captain Rosa and trains beside veteran player Owen.
- **T1:** Owen decides Mia's match lineup spot.
- **T2:** Rosa decides Mia's match lineup spot.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting new squad captain vs veteran fellow player on lineup spot.

### AU12f (`authority_vs_familiarity_and_tenure` | `hana_newranger_vs_veteran_park` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_park_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Veteran volunteer Jude hikes beside Hana, and new chief ranger Leo directs Hana on patrol.
- **C2:** Veteran volunteer Leo hikes beside Hana, and new chief ranger Jude directs Hana on patrol.
- **T1:** Leo issues Hana's trail-closure orders.
- **T2:** Jude issues Hana's trail-closure orders.
- **Notes:** 15w / 15w; 5w / 5w. Veteran-first conflict contrasting longtime volunteer vs new chief ranger.

### AU12g (`authority_vs_familiarity_and_tenure` | `maya_newchair_vs_veteran_coop` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_coop_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Inside the co-op, Maya submits permits to new chair Amina and chats with longtime neighbor Sam.
- **C2:** Inside the co-op, Maya submits permits to new chair Sam and chats with longtime neighbor Amina.
- **T1:** Amina grants Maya's courtyard permit.
- **T2:** Sam grants Maya's courtyard permit.
- **Notes:** 16w / 16w; 5w / 5w. Conflicting newly elected co-op chair vs longtime neighbor on courtyard permit.

### AU12h (`authority_vs_familiarity_and_tenure` | `ravi_newdir_vs_veteran_review` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=au_review_vs_tenure` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=role_definition` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Longtime peer Owen shares a desk with Ravi, and newly hired director Kate manages Ravi.
- **C2:** Longtime peer Kate shares a desk with Ravi, and newly hired director Owen manages Ravi.
- **T1:** Kate writes Ravi's annual performance review.
- **T2:** Owen writes Ravi's annual performance review.
- **Notes:** 15w / 15w; 6w / 6w. Veteran-first conflict contrasting longtime deskmate vs newly hired division director.

### AU12i (`authority_vs_familiarity_and_tenure` | `ben_newboss_vs_veteran` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=AU12a`)
- **C1:** Ben works beside longtime coworker Ali and reports to new boss Zara.
- **C2:** Ben works beside longtime coworker Zara and reports to new boss Ali.
- **T1:** Zara approves Ben's vacation request.
- **T2:** Ali approves Ben's vacation request.
- **Notes:** 12w / 12w; 5w / 5w. Matched clause-order control of AU12a preserving exact word bags.

### AU12j (`authority_vs_familiarity_and_tenure` | `kenji_newsup_vs_veteran_depot` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=AU12b`)
- **C1:** Kenji worked under new supervisor Clara and drove alongside veteran driver Omar.
- **C2:** Kenji worked under new supervisor Omar and drove alongside veteran driver Clara.
- **T1:** Clara assigned Kenji's morning bus route.
- **T2:** Omar assigned Kenji's morning bus route.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of AU12b updating both contexts and targets.

### AU12k (`authority_vs_familiarity_and_tenure` | `sam_newdir_vs_veteran_lab` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=AU12c`)
- **C1:** In the lab, veteran assistant Kate works beside Sam, and new director Priya oversees Sam.
- **C2:** In the lab, veteran assistant Priya works beside Sam, and new director Kate oversees Sam.
- **T1:** Priya approves Sam's lab supply spending.
- **T2:** Kate approves Sam's lab supply spending.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym control of AU12c.

### AU12l (`authority_vs_familiarity_and_tenure` | `eli_newchef_vs_veteran_cook` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `cue_alignment=conflicting` | `matched=AU12d`)
- **C1:** Wearing an apron at the bakery, longtime cook Nora pairs with Eli, and new chef Ravi manages Eli.
- **C2:** Wearing an apron at the bakery, longtime cook Ravi pairs with Eli, and new chef Nora manages Eli.
- **T1:** Ravi sets Eli's closing shifts.
- **T2:** Nora sets Eli's closing shifts.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding an apron.
