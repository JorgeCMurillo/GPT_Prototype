# Agreement and disagreement family draft — v0.1 (102 pairs: 64 core + 38 matched controls; 2 grids)

Design draft for `agreement_and_disagreement`, Family 3 of 4 families in `social_interactions_pilot`.

- **Weighting:** `category (social_interactions) -> family (agreement_and_disagreement) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about how two speakers' expressed positions relate on a specified issue—covering matching vs. opposing positions on proposals and mutually exclusive factual claims (Skill 1), distinguishing genuine contradiction or opposition from compatible distinct remarks and undecided neutrality (Skill 2), and two-cue dissociations separating agreement on the queried issue from alignment on a distractor issue (`AD07` grid) and policy positions from task compliance or tone (`AD08` grid) (Skill 3). Strictly two named people per pair; zero truth, belief, or sincerity claims. All 3 skills drafted (`AD01a–AD08m`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| Skill 1: `comparing_positions` | `proposal_positions`, `factual_accounts`, `comparing_positions_reverse` | Drafted | `AD01a–AD03l`, `AD01m–AD01n` | 38 (24 core + 14 ctrl) |
| Skill 2: `disagreement_vs_non_conflict` | `compatible_vs_conflicting`, `undecided_vs_opposing`, `non_conflict_reverse` | Drafted | `AD04a–AD06l`, `AD04m–AD04n` | 38 (24 core + 14 ctrl) |
| Skill 3: `agreement_cue_dissociation` | `issue_selection`, `position_vs_task_or_tone` | Drafted | `AD07a–AD08m` | 26 (16 core + 10 ctrl; 2 grids) |
| **Total** | **8 sub-scenarios drafted** | **Drafted** | **`AD01a–AD08m`** | **102 (64 core + 38 ctrl; 2 grids)** |

---

## Skill 1: `comparing_positions` (`AD01a–AD03l`, `AD01m–AD01n`, 3 sub-scenarios, 38 pairs)

*Plain definition: Given two speakers' explicit stances on a binary proposal (Subscenario 1.1) or mutually exclusive accounts of a single factual event (Subscenario 1.2)—without inferring truth, belief, or sincerity—judge whether their positions match or oppose, or recover B's expressed position from A's stance and whether they agreed or disagreed (Subscenario 1.3).*

### Sub-scenario 1.1: `proposal_positions` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given two expressed stances on a binary decision or plan using non-cognate paraphrases, determine whether the speakers endorse the same side or opposing sides.*
*Explicit conditions: Strictly two named people; binary exclusive proposal; non-cognate paraphrases break verbatim word-copying; zero truth, sincerity, or hostility assumptions.*
*Required background: Endorsing the same option constitutes agreement on the proposal, whereas endorsing mutually exclusive options constitutes disagreement.*
*Strongest alternative: Exact word-copying between clauses or conflating disagreement with personal hostility.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant scene details preserve proposal-agreement judgments.*

### AD01a (`proposal_positions` | `maya_leo_evening_shift` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_evening_shift` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03a` | `setting=workplace`)
- **C1:** Maya backs keeping the evening shift. Leo pushes to preserve the late shift.
- **C2:** Maya backs keeping the evening shift. Leo pushes to scrap the late shift.
- **T1:** Maya and Leo agree on the shift.
- **T2:** Maya and Leo disagree on the shift.
- **Notes:** 13w / 13w; 7w / 7w. Two-sentence frame on evening shift policy; forward match for AD03a and parent for AD01i.

### AD01b (`proposal_positions` | `nora_ben_old_hedge` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_old_hedge` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03c` | `setting=household`)
- **C1:** While Nora backs tearing out the old hedge, Ben argues for leaving the bushes intact.
- **C2:** While Nora backs tearing out the old hedge, Ben argues for clearing the bushes away.
- **T1:** Nora and Ben take opposing sides.
- **T2:** Nora and Ben share the same view.
- **Notes:** 15w / 15w; 6w / 7w. Fronted while-clause on removing the hedge; T1 = disagree; forward match for AD03c and parent for AD01j.

### AD01c (`proposal_positions` | `clara_jude_online_exam` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_online_exam` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03e` | `setting=school_study`)
- **C1:** Clara pitches an online final exam, and Jude votes for remote testing.
- **C2:** Clara pitches an online final exam, and Jude votes for classroom testing.
- **T1:** Clara and Jude see eye to eye on format.
- **T2:** Clara and Jude are split on format.
- **Notes:** 12w / 12w; 9w / 7w. Compound sentence on exam format; forward match for AD03e and parent for AD01k.

### AD01d (`proposal_positions` | `omar_mia_ridge_loop` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_ridge_loop` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Choosing between two hiking loops, Omar backs the high ridge and Mia backs the low valley.
- **C2:** Choosing between two hiking loops, Omar backs the high ridge and Mia backs the upper crest.
- **T1:** Omar and Mia back rival routes.
- **T2:** Omar and Mia back one route.
- **Notes:** 16w / 16w; 6w / 6w. Participial opener on trail route choice; T1 = disagree; parent for AD01l.

### AD01e (`proposal_positions` | `zara_ali_bike_lanes` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_bike_lanes` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On the street redesign, Zara advocates building bike lanes, and Ali supports adding cycling paths.
- **C2:** On the street redesign, Zara advocates building bike lanes, and Ali supports keeping curb parking.
- **T1:** Zara and Ali align on the redesign.
- **T2:** Zara and Ali clash on the redesign.
- **Notes:** 15w / 15w; 7w / 7w. Fronted topic opener on street redesign; parent for AD01m.

### AD01f (`proposal_positions` | `hana_ravi_cafe_hours` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_cafe_hours` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana proposes closing the bakery earlier at night. Ravi argues for staying open past midnight.
- **C2:** Hana proposes closing the bakery earlier at night. Ravi argues for shutting the doors sooner.
- **T1:** Hana and Ravi hold clashing views on hours.
- **T2:** Hana and Ravi hold matching views on hours.
- **Notes:** 15w / 15w; 8w / 8w. Two-sentence frame on cafe hours; T1 = disagree.

### AD01g (`proposal_positions` | `amina_rosa_practice_turf` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_practice_turf` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03g` | `setting=sport_recreation`)
- **C1:** Amina supports moving soccer drills to synthetic turf, and Rosa endorses switching to artificial turf.
- **C2:** Amina supports moving soccer drills to synthetic turf, and Rosa endorses staying on natural grass.
- **T1:** Amina and Rosa are in accord.
- **T2:** Amina and Rosa are at odds.
- **Notes:** 15w / 15w; 6w / 6w. Compound sentence on practice field surface; forward match for AD03g.

### AD01h (`proposal_positions` | `eli_kenji_merge_letters` | `stance_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_prop_merge_letters` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** After Eli suggests merging the two newsletters into one, Kenji argues to keep them separate.
- **C2:** After Eli suggests merging the two newsletters into one, Kenji argues to fold them together.
- **T1:** Eli and Kenji disagree on merging.
- **T2:** Eli and Kenji agree on merging.
- **Notes:** 15w / 15w; 6w / 6w. Fronted after-clause on newsletter merger; T1 = disagree.

### AD01i (`proposal_positions` | `maya_leo_evening_shift` | `stance_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AD01a`)
- **C1:** Maya backed keeping the evening shift. Leo pushed to preserve the late shift.
- **C2:** Maya backed keeping the evening shift. Leo pushed to scrap the late shift.
- **T1:** Maya and Leo agreed on the shift.
- **T2:** Maya and Leo disagreed on the shift.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of AD01a updating both contexts and targets.

### AD01j (`proposal_positions` | `nora_ben_old_hedge` | `stance_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AD01b`)
- **C1:** Ben argues for leaving the bushes intact while Nora backs tearing out the old hedge.
- **C2:** Ben argues for clearing the bushes away while Nora backs tearing out the old hedge.
- **T1:** Nora and Ben take opposing sides.
- **T2:** Nora and Ben share the same view.
- **Notes:** 15w / 15w; 6w / 7w. Matched clause-order control of AD01b preserving exact word bags.

### AD01k (`proposal_positions` | `clara_jude_online_exam` | `stance_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD01c`)
- **C1:** Clara pitches an online final exam, and Jude votes for remote testing.
- **C2:** Clara pitches an online final exam, and Jude votes for classroom testing.
- **T1:** Clara and Jude endorse one format.
- **T2:** Clara and Jude endorse rival formats.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of AD01c.

### AD01l (`proposal_positions` | `omar_mia_ridge_loop` | `stance_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD01d`)
- **C1:** Checking a paper map, Omar backs the high ridge and Mia backs the low valley.
- **C2:** Checking a paper map, Omar backs the high ridge and Mia backs the upper crest.
- **T1:** Omar and Mia back rival routes.
- **T2:** Omar and Mia back one route.
- **Notes:** 15w / 15w; 6w / 6w. Matched irrelevant-change control adding a paper map.

### AD01m (`proposal_positions` | `zara_ali_bike_lanes` | `stance_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AD01e`)
- **C1:** On the street redesign, Zara advocates building bike lanes, and Ali supports adding cycling paths.
- **C2:** On the street redesign, Zara advocates building bike lanes, and Ali supports keeping curb parking.
- **T1:** Zara and Ali do not clash on the redesign.
- **T2:** Zara and Ali do not align on the redesign.
- **Notes:** 15w / 15w; 9w / 9w. Matched negated-target control of AD01e with zero negation in contexts.

### AD01n (`proposal_positions` | `amina_rosa_practice_turf` | `stance_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=AD01g`)
- **C1:** Rosa supports moving soccer drills to synthetic turf, and Amina endorses switching to artificial turf.
- **C2:** Rosa supports moving soccer drills to synthetic turf, and Amina endorses staying on natural grass.
- **T1:** Rosa and Amina are in accord.
- **T2:** Rosa and Amina are at odds.
- **Notes:** 15w / 15w; 6w / 6w. Matched role-swap control of AD01g swapping Amina and Rosa.

---

### Sub-scenario 1.2: `factual_accounts` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given two speakers' reports of a single binary factual event using non-cognate paraphrases, judge whether their accounts match or conflict without inferring truth or deception.*
*Explicit conditions: Strictly two named people; strictly mutually exclusive binary event; non-cognate paraphrases; truth and sincerity left completely open.*
*Required background: Two accounts asserting the same factual outcome match, whereas accounts asserting mutually exclusive outcomes conflict.*
*Strongest alternative: Evaluating which claim sounds more plausible or inferring that one speaker is lying.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve account-comparison judgments.*

### AD02a (`factual_accounts` | `kate_sam_shuttle_time` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_shuttle_time` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03b` | `setting=street_transit`)
- **C1:** Kate reports that the shuttle departed early. Sam states that the bus left ahead of time.
- **C2:** Kate reports that the shuttle departed early. Sam states that the bus left behind schedule.
- **T1:** Kate and Sam give matching accounts.
- **T2:** Kate and Sam give conflicting accounts.
- **Notes:** 16w / 15w; 6w / 6w. Two-sentence frame on shuttle departure; forward match for AD03b and parent for AD02i.

### AD02b (`factual_accounts` | `owen_priya_trail_bridge` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_trail_bridge` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03d` | `setting=outdoor_nature`)
- **C1:** Describing the trail bridge, Owen claims the crossing was shut, and Priya reports the crossing was open.
- **C2:** Describing the trail bridge, Owen claims the crossing was shut, and Priya reports the crossing was closed.
- **T1:** Owen and Priya tell clashing stories.
- **T2:** Owen and Priya tell matching stories.
- **Notes:** 17w / 17w; 6w / 6w. Participial opener on trail bridge status; T1 = conflict; forward match for AD03d and parent for AD02j.

### AD02c (`factual_accounts` | `rosa_kenji_stove_burner` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_stove_burner` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa states that the gas burner stayed lit, and Kenji notes that the flame kept burning.
- **C2:** Rosa states that the gas burner stayed lit, and Kenji notes that the burner was off.
- **T1:** Rosa and Kenji agree on the burner.
- **T2:** Rosa and Kenji contradict each other on the burner.
- **Notes:** 16w / 16w; 7w / 9w. Compound sentence on stove burner state; parent for AD02k.

### AD02d (`factual_accounts` | `clara_jude_file_time` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_file_time` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03h` | `setting=workplace`)
- **C1:** Recalling the memo, Clara insists it went out before midday. Jude maintains it went out after lunch.
- **C2:** Recalling the memo, Clara insists it went out before midday. Jude maintains it went out at breakfast.
- **T1:** Jude's account clashes with Clara's.
- **T2:** Jude's account aligns with Clara's.
- **Notes:** 17w / 17w; 5w / 5w. Participial opener on memo send time; T1 = conflict; forward match for AD03h and parent for AD02l.

### AD02e (`factual_accounts` | `amina_ali_lecture_held` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_lecture_held` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Amina reports that Thursday's seminar was canceled, and Ali says the class was called off.
- **C2:** Amina reports that Thursday's seminar was canceled, and Ali says the class went ahead.
- **T1:** Amina and Ali concur on the seminar.
- **T2:** Amina and Ali differ on the seminar.
- **Notes:** 15w / 14w; 7w / 7w. Compound sentence on whether seminar took place.

### AD02f (`factual_accounts` | `hana_ravi_rye_stock` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_rye_stock` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD03f` | `setting=shop_cafe`)
- **C1:** About the morning shelf, Hana claims rye bread sold out while Ravi says several loaves remained.
- **C2:** About the morning shelf, Hana claims rye bread sold out while Ravi says zero loaves remained.
- **T1:** Hana and Ravi disagree on the stock.
- **T2:** Hana and Ravi agree on the stock.
- **Notes:** 16w / 16w; 7w / 7w. Fronted topic opener on bakery rye stock; T1 = conflict; forward match for AD03f.

### AD02g (`factual_accounts` | `omar_mia_match_result` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_match_result` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** In a no-tie cup match, Omar states the home squad won, and Mia says they claimed victory.
- **C2:** In a no-tie cup match, Omar states the home squad won, and Mia says they suffered defeat.
- **T1:** Mia backs up Omar's report.
- **T2:** Mia contradicts Omar's report.
- **Notes:** 17w / 17w; 5w / 4w. Fronted setting on no-tie match result.

### AD02h (`factual_accounts` | `maya_leo_porch_box` | `account_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_fact_porch_box` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Maya notes that the porch parcel stayed dry. Leo claims the storm drenched the box.
- **C2:** Maya notes that the porch parcel stayed dry. Leo claims the storm missed the box.
- **T1:** Maya and Leo give clashing reports.
- **T2:** Maya and Leo give matching reports.
- **Notes:** 15w / 15w; 6w / 6w. Two-sentence frame on porch parcel condition; T1 = conflict.

### AD02i (`factual_accounts` | `kate_sam_shuttle_time` | `account_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AD02a`)
- **C1:** Sam states that the bus left ahead of time. Kate reports that the shuttle departed early.
- **C2:** Sam states that the bus left behind schedule. Kate reports that the shuttle departed early.
- **T1:** Kate and Sam give matching accounts.
- **T2:** Kate and Sam give conflicting accounts.
- **Notes:** 16w / 15w; 6w / 6w. Matched clause-order control of AD02a preserving exact word bags.

### AD02j (`factual_accounts` | `owen_priya_trail_bridge` | `account_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AD02b`)
- **C1:** Describing the trail bridge, Owen claimed the crossing was shut, and Priya reported the crossing was open.
- **C2:** Describing the trail bridge, Owen claimed the crossing was shut, and Priya reported the crossing was closed.
- **T1:** Owen and Priya told clashing stories.
- **T2:** Owen and Priya told matching stories.
- **Notes:** 17w / 17w; 6w / 6w. Matched past-tense control of AD02b updating both contexts and targets.

### AD02k (`factual_accounts` | `rosa_kenji_stove_burner` | `account_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD02c`)
- **C1:** Rosa states that the gas burner stayed lit, and Kenji notes that the flame kept burning.
- **C2:** Rosa states that the gas burner stayed lit, and Kenji notes that the burner was off.
- **T1:** Rosa and Kenji give matching reports.
- **T2:** Rosa and Kenji give conflicting reports.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-synonym control of AD02c.

### AD02l (`factual_accounts` | `clara_jude_file_time` | `account_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD02d`)
- **C1:** Holding a folder, Clara insists the memo went out before midday. Jude maintains it went out after lunch.
- **C2:** Holding a folder, Clara insists the memo went out before midday. Jude maintains it went out at breakfast.
- **T1:** Jude's account clashes with Clara's.
- **T2:** Jude's account aligns with Clara's.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a folder.

---

### Sub-scenario 1.3: `comparing_positions_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given A's expressed position and whether B agreed, disagreed, matched, or contradicted A on that exact issue, recover B's expressed position from two mutually exclusive alternatives.*
*Explicit conditions: Linked 4 to Sub-scenario 1.1 (proposals) and 4 to Sub-scenario 1.2 (factual accounts); targets give two strictly exclusive candidate positions; explicitly varies `agreed`/`disagreed`, `matched`/`contradicted`, `clashed`/`aligned`, `opposing`/`same`.*
*Required background: Agreeing or giving a matching account entails endorsing the same side or factual claim, whereas disagreeing or contradicting entails endorsing the opposing alternative.*
*Strongest alternative: Copying A's position into the target regardless of whether B agreed or contradicted A.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve position recovery.*

### AD03a (`comparing_positions_reverse` | `maya_leo_evening_shift_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_prop_evening_shift` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD01a` | `setting=workplace`)
- **C1:** Maya backed keeping the evening shift, and Leo agreed with Maya on the shift.
- **C2:** Maya backed keeping the evening shift, and Leo disagreed with Maya on the shift.
- **T1:** Leo pushed to preserve the late shift.
- **T2:** Leo pushed to scrap the late shift.
- **Notes:** 14w / 14w; 7w / 7w. Reverse proposal link to AD01a (`agreed` vs `disagreed`); parent for AD03i.

### AD03b (`comparing_positions_reverse` | `kate_sam_shuttle_time_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_fact_shuttle_time` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD02a` | `setting=street_transit`)
- **C1:** Kate reported that the shuttle departed early. Sam gave a conflicting account of the departure.
- **C2:** Kate reported that the shuttle departed early. Sam gave a matching account of the departure.
- **T1:** Sam stated that the bus left behind schedule.
- **T2:** Sam stated that the bus left ahead of time.
- **Notes:** 15w / 15w; 8w / 9w. Reverse factual link to AD02a (`conflicting` vs `matching`); T1 = disagree; parent for AD03j.

### AD03c (`comparing_positions_reverse` | `nora_ben_old_hedge_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_prop_old_hedge` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD01b` | `setting=household`)
- **C1:** Nora favored tearing out the old hedge, and Ben took the opposing side.
- **C2:** Nora favored tearing out the old hedge, and Ben shared the same view.
- **T1:** Ben argued for leaving the bushes intact.
- **T2:** Ben argued for clearing the bushes away.
- **Notes:** 13w / 13w; 7w / 7w. Reverse proposal link to AD01b (`opposing side` vs `same view`); T1 = disagree; parent for AD03k.

### AD03d (`comparing_positions_reverse` | `owen_priya_trail_bridge_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_fact_trail_bridge` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD02b` | `setting=outdoor_nature`)
- **C1:** When Owen claimed the trail bridge was shut, Priya contradicted Owen's story.
- **C2:** When Owen claimed the trail bridge was shut, Priya backed up Owen's story.
- **T1:** Priya reported the crossing was open.
- **T2:** Priya reported the crossing was closed.
- **Notes:** 12w / 13w; 6w / 6w. Fronted when-clause reverse factual link to AD02b (`contradicted` vs `backed up`); T1 = disagree; parent for AD03l.

### AD03e (`comparing_positions_reverse` | `clara_jude_online_exam_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_prop_online_exam` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD01c` | `setting=school_study`)
- **C1:** Clara pitched an online final exam. On format, Clara and Jude saw eye to eye.
- **C2:** Clara pitched an online final exam. On format, Clara and Jude were split.
- **T1:** Jude voted for remote testing.
- **T2:** Jude voted for classroom testing.
- **Notes:** 15w / 13w; 5w / 5w. Reverse proposal link to AD01c (`saw eye to eye` vs `were split`).

### AD03f (`comparing_positions_reverse` | `hana_ravi_rye_stock_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_fact_rye_stock` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD02f` | `setting=shop_cafe`)
- **C1:** Hana claimed rye bread sold out, and Ravi disagreed with Hana on stock.
- **C2:** Hana claimed rye bread sold out, and Ravi agreed with Hana on stock.
- **T1:** Ravi said several loaves remained.
- **T2:** Ravi said zero loaves remained.
- **Notes:** 13w / 13w; 5w / 5w. Reverse factual link to AD02f (`disagreed` vs `agreed`); T1 = disagree.

### AD03g (`comparing_positions_reverse` | `amina_rosa_practice_turf_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_prop_practice_turf` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD01g` | `setting=sport_recreation`)
- **C1:** On moving drills to synthetic turf, Amina and Rosa were in accord.
- **C2:** On moving drills to synthetic turf, Amina and Rosa were at odds.
- **T1:** Rosa endorsed switching to artificial turf.
- **T2:** Rosa endorsed staying on natural grass.
- **Notes:** 12w / 12w; 6w / 6w. Reverse proposal link to AD01g (`in accord` vs `at odds`).

### AD03h (`comparing_positions_reverse` | `clara_jude_file_time_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_fact_file_time` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD02d` | `setting=workplace`)
- **C1:** Clara insisted the memo went out before midday. Jude's account clashed with Clara's.
- **C2:** Clara insisted the memo went out before midday. Jude's account aligned with Clara's.
- **T1:** Jude maintained it went out after lunch.
- **T2:** Jude maintained it went out at breakfast.
- **Notes:** 13w / 13w; 7w / 7w. Reverse factual link to AD02d (`clashed` vs `aligned`); T1 = disagree.

### AD03i (`comparing_positions_reverse` | `maya_leo_evening_shift_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=AD03a`)
- **C1:** Maya backs keeping the evening shift, and Leo agrees with Maya on the shift.
- **C2:** Maya backs keeping the evening shift, and Leo disagrees with Maya on the shift.
- **T1:** Leo pushes to preserve the late shift.
- **T2:** Leo pushes to scrap the late shift.
- **Notes:** 14w / 14w; 7w / 7w. Matched present-tense control of AD03a updating both contexts and targets.

### AD03j (`comparing_positions_reverse` | `kate_sam_shuttle_time_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD03b`)
- **C1:** Kate reported that the shuttle departed early. Sam gave a conflicting account of the departure.
- **C2:** Kate reported that the shuttle departed early. Sam gave a matching account of the departure.
- **T1:** Sam said the bus ran late.
- **T2:** Sam said the bus ran early.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym control of AD03b.

### AD03k (`comparing_positions_reverse` | `nora_ben_old_hedge_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD03c`)
- **C1:** Standing by the gate, Nora favored tearing out the hedge, and Ben took the opposing side.
- **C2:** Standing by the gate, Nora favored tearing out the hedge, and Ben shared the same view.
- **T1:** Ben argued for leaving the bushes intact.
- **T2:** Ben argued for clearing the bushes away.
- **Notes:** 16w / 16w; 7w / 7w. Matched irrelevant-change control adding a gate detail.

### AD03l (`comparing_positions_reverse` | `owen_priya_trail_bridge_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AD03d`)
- **C1:** Priya contradicted Owen's story when Owen claimed the trail bridge was shut.
- **C2:** Priya backed up Owen's story when Owen claimed the trail bridge was shut.
- **T1:** Priya reported the crossing was open.
- **T2:** Priya reported the crossing was closed.
- **Notes:** 12w / 13w; 6w / 6w. Matched clause-order control of AD03d preserving exact word bags.

---

## Skill 2: `disagreement_vs_non_conflict` (`AD04a–AD06l`, `AD04m–AD04n`, 3 sub-scenarios, 38 pairs)

*Plain definition: Distinguish genuine opposition or contradiction from two non-conflicting responses—a different but compatible statement or proposal (Subscenario 2.1) and an undecided or neutral withholding of judgment (Subscenario 2.2)—or recover B's reply from A's statement and whether B contradicted A or stayed compatible/undecided (Subscenario 2.3).*

### Sub-scenario 2.1: `compatible_vs_conflicting` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Distinguish two different statements or proposals that can both hold together (compatible) from statements or proposals that directly rule each other out (contradictory/conflicting).*
*Explicit conditions: Strictly two named people; neither C1 nor C2 repeats A's statement; compatible pairs present complementary distinct facts/tasks rather than paraphrases; never label compatible distinct remarks as "agreeing".*
*Required background: Adding a separate compatible remark or task does not contradict the first speaker, whereas asserting an incompatible state or opposing plan directly conflicts.*
*Strongest alternative: "Different content = disagreement" shortcut treating any novel remark as a contradiction.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant scene details preserve compatibility vs. conflict judgments.*

### AD04a (`compatible_vs_conflicting` | `maya_leo_soup_seasoning` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_soup` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06a` | `setting=shop_cafe`)
- **C1:** Maya says the soup needs salt. Leo says the soup needs pepper.
- **C2:** Maya says the soup needs salt. Leo says the soup is already too salty.
- **T1:** Leo's remark fits alongside Maya's.
- **T2:** Leo's remark contradicts Maya's.
- **Notes:** 12w / 14w; 5w / 4w. Two-sentence frame on soup seasoning; forward match for AD06a and parent for AD04i.

### AD04b (`compatible_vs_conflicting` | `nora_ben_fence_plan` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_fence` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06c` | `setting=household`)
- **C1:** While Nora wants the wooden fence painted white, Ben argues for leaving the fence bare wood.
- **C2:** While Nora wants the wooden fence painted white, Ben argues for trimming the front lawn.
- **T1:** Nora's plan and Ben's plan conflict.
- **T2:** Nora's plan and Ben's plan can both work.
- **Notes:** 16w / 15w; 6w / 8w. Fronted while-clause on yard plans; T1 = conflict; forward match for AD06c and parent for AD04j.

### AD04c (`compatible_vs_conflicting` | `eli_zara_budget_table` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_table` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Eli remarks that the budget table lacks a footnote, and Zara notes that the chart lacks a title.
- **C2:** Eli remarks that the budget table lacks a footnote, and Zara notes that the table needs zero notes.
- **T1:** Eli's view and Zara's view are compatible.
- **T2:** Eli's view and Zara's view are incompatible.
- **Notes:** 18w / 18w; 7w / 7w. Compound sentence on report edits; parent for AD04k.

### AD04d (`compatible_vs_conflicting` | `clara_jude_study_plan` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_study` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara suggests reviewing the biology chapters. Jude suggests skipping the biology chapters entirely.
- **C2:** Clara suggests reviewing the biology chapters. Jude suggests practicing the lab graphs too.
- **T1:** Jude's proposal rules out Clara's.
- **T2:** Jude's proposal works alongside Clara's.
- **Notes:** 13w / 13w; 5w / 5w. Two-sentence frame on study plan; T1 = conflict; parent for AD04l.

### AD04e (`compatible_vs_conflicting` | `omar_mia_trail_report` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_trail` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06e` | `setting=outdoor_nature`)
- **C1:** Describing the hike, Omar calls the trail steep, and Mia calls the trail muddy.
- **C2:** Describing the hike, Omar calls the trail steep, and Mia calls the trail flat.
- **T1:** Both trail remarks can hold together.
- **T2:** The two trail remarks contradict each other.
- **Notes:** 14w / 14w; 6w / 7w. Participial opener on trail description; forward match for AD06e and parent for AD04m.

### AD04f (`compatible_vs_conflicting` | `rosa_kenji_subway_car` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_subway` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Rosa reports that the subway car was packed, and Kenji claims the car stood empty.
- **C2:** Rosa reports that the subway car was packed, and Kenji claims the train ran late.
- **T1:** Kenji's claim clashes with Rosa's.
- **T2:** Kenji's claim coexists with Rosa's.
- **Notes:** 15w / 15w; 5w / 5w. Compound sentence on subway ride; T1 = conflict.

### AD04g (`compatible_vs_conflicting` | `amina_ali_sprint_drills` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_drills` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06g` | `setting=sport_recreation`)
- **C1:** For practice, Amina pushes for sprint drills, and Ali pushes for passing drills.
- **C2:** For practice, Amina pushes for sprint drills, and Ali pushes to ban sprints.
- **T1:** Amina's idea and Ali's idea are compatible.
- **T2:** Amina's idea and Ali's idea clash.
- **Notes:** 13w / 13w; 7w / 6w. Fronted purpose phrase on practice drills; forward match for AD06g.

### AD04h (`compatible_vs_conflicting` | `hana_ravi_office_ink` | `remark_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_compat_ink` | `queried_property=claim_compatibility` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Hana observes that the printer is nearly out of ink. Ravi insists the ink cartridge is completely full.
- **C2:** Hana observes that the printer is nearly out of ink. Ravi insists the stapler is completely empty.
- **T1:** Hana and Ravi contradict each other.
- **T2:** Hana and Ravi make compatible points.
- **Notes:** 18w / 17w; 6w / 6w. Two-sentence frame on office supplies; T1 = conflict.

### AD04i (`compatible_vs_conflicting` | `maya_leo_soup_seasoning` | `remark_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AD04a`)
- **C1:** Maya said the soup needed salt. Leo said the soup needed pepper.
- **C2:** Maya said the soup needed salt. Leo said the soup was already too salty.
- **T1:** Leo's remark fit alongside Maya's.
- **T2:** Leo's remark contradicted Maya's.
- **Notes:** 12w / 14w; 5w / 4w. Matched past-tense control of AD04a updating both contexts and targets.

### AD04j (`compatible_vs_conflicting` | `nora_ben_fence_plan` | `remark_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AD04b`)
- **C1:** Ben argues for leaving the fence bare wood while Nora wants the wooden fence painted white.
- **C2:** Ben argues for trimming the front lawn while Nora wants the wooden fence painted white.
- **T1:** Nora's plan and Ben's plan conflict.
- **T2:** Nora's plan and Ben's plan can both work.
- **Notes:** 16w / 15w; 6w / 8w. Matched clause-order control of AD04b preserving exact word bags.

### AD04k (`compatible_vs_conflicting` | `eli_zara_budget_table` | `remark_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD04c`)
- **C1:** Eli remarks that the budget table lacks a footnote, and Zara notes that the chart lacks a title.
- **C2:** Eli remarks that the budget table lacks a footnote, and Zara notes that the table needs zero notes.
- **T1:** Both observations can stand together.
- **T2:** Both observations rule each other out.
- **Notes:** 18w / 18w; 5w / 6w. Matched target-synonym control of AD04c.

### AD04l (`compatible_vs_conflicting` | `clara_jude_study_plan` | `remark_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD04d`)
- **C1:** Opening a binder, Clara suggests reviewing the biology chapters. Jude suggests skipping the biology chapters entirely.
- **C2:** Opening a binder, Clara suggests reviewing the biology chapters. Jude suggests practicing the lab graphs too.
- **T1:** Jude's proposal rules out Clara's.
- **T2:** Jude's proposal works alongside Clara's.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a binder.

### AD04m (`compatible_vs_conflicting` | `omar_mia_trail_report` | `remark_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AD04e`)
- **C1:** Describing the hike, Omar calls the trail steep, and Mia calls the trail muddy.
- **C2:** Describing the hike, Omar calls the trail steep, and Mia calls the trail flat.
- **T1:** Mia does not contradict Omar's trail remark.
- **T2:** Mia does not leave Omar's remark unchallenged.
- **Notes:** 14w / 14w; 7w / 7w. Matched negated-target control of AD04e with zero negation in contexts.

### AD04n (`compatible_vs_conflicting` | `hana_ravi_office_ink` | `remark_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=AD04h`)
- **C1:** Ravi observes that the printer is nearly out of ink. Hana insists the ink cartridge is completely full.
- **C2:** Ravi observes that the printer is nearly out of ink. Hana insists the stapler is completely empty.
- **T1:** Ravi and Hana contradict each other.
- **T2:** Ravi and Hana make compatible points.
- **Notes:** 18w / 17w; 6w / 6w. Matched role-swap control of AD04h swapping Hana and Ravi.

---

### Sub-scenario 2.2: `undecided_vs_opposing` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Distinguish genuinely undecided or neutral replies (withholding judgment, abstaining, expressing uncertainty) from active opposition or dispute, using explicit neutral targets.*
*Explicit conditions: Strictly two named people; neutral replies state uncertainty or abstention without endorsing either side; opposing replies actively dispute or reject A's stance.*
*Required background: Expressing uncertainty or staying undecided takes no side rather than disagreeing, whereas disputing or rejecting A's claim actively disagrees.*
*Strongest alternative: Misclassifying "I am not sure" or "I have no idea" as disagreement.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant scene details preserve neutral-vs.-opposing judgments.*

### AD05a (`undecided_vs_opposing` | `kate_sam_pier_stop` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_train` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06d` | `setting=street_transit`)
- **C1:** Kate states that the express train skipped the pier stop. "I have no idea," Sam responds.
- **C2:** Kate states that the express train skipped the pier stop. "No, it stopped there," Sam responds.
- **T1:** Sam stays neutral on Kate's claim.
- **T2:** Sam disputes Kate's claim.
- **Notes:** 16w / 16w; 6w / 4w. Two-sentence frame on express train stop; forward match for AD06d and parent for AD05i.

### AD05b (`undecided_vs_opposing` | `priya_owen_early_briefing` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_briefing` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06b` | `setting=workplace`)
- **C1:** After Priya pitches moving the briefing earlier, Owen answers, "Moving it earlier is a mistake."
- **C2:** After Priya pitches moving the briefing earlier, Owen answers, "I have not made up my mind."
- **T1:** Owen opposes Priya's proposal.
- **T2:** Owen stays undecided on Priya's proposal.
- **Notes:** 15w / 16w; 4w / 6w. Fronted after-clause on briefing time; T1 = oppose; forward match for AD06b and parent for AD05j.

### AD05c (`undecided_vs_opposing` | `nora_ben_attic_pipe` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_pipe` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Nora claims the attic pipe leaked overnight. "I cannot tell either way," Ben remarks.
- **C2:** Nora claims the attic pipe leaked overnight. "The pipe stayed bone dry," Ben remarks.
- **T1:** Ben withholds judgment on Nora's claim.
- **T2:** Ben contradicts Nora's claim.
- **Notes:** 14w / 14w; 6w / 4w. Two-sentence frame on attic pipe; parent for AD05k.

### AD05d (`undecided_vs_opposing` | `leo_maya_solar_project` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_solar` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06f` | `setting=school_study`)
- **C1:** When Leo proposes studying solar cells for the project, Maya says, "Solar cells will fail."
- **C2:** When Leo proposes studying solar cells for the project, Maya says, "I am still weighing options."
- **T1:** Maya pushes back on Leo's idea.
- **T2:** Maya stays neutral on Leo's idea.
- **Notes:** 15w / 16w; 6w / 6w. Fronted when-clause on study project topic; T1 = oppose; forward match for AD06f and parent for AD05l.

### AD05e (`undecided_vs_opposing` | `omar_mia_ridge_storm` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_storm` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Omar states that the storm missed the valley camp. "I was not watching," Mia replies.
- **C2:** Omar states that the storm missed the valley camp. "No, it drenched camp," Mia replies.
- **T1:** Mia stays undecided on Omar's report.
- **T2:** Mia challenges Omar's report.
- **Notes:** 15w / 15w; 6w / 4w. Two-sentence frame on valley storm.

### AD05f (`undecided_vs_opposing` | `hana_ravi_pastry_menu` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_pastry` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD06h` | `setting=shop_cafe`)
- **C1:** Hearing Hana pitch dropping iced pastries, Ravi responds, "Cutting pastries is a bad call."
- **C2:** Hearing Hana pitch dropping iced pastries, Ravi responds, "I have no strong view here."
- **T1:** Ravi disagrees with Hana's pitch.
- **T2:** Ravi abstains on Hana's pitch.
- **Notes:** 14w / 14w; 5w / 5w. Participial opener on cafe menu change; T1 = oppose; forward match for AD06h.

### AD05g (`undecided_vs_opposing` | `zara_ali_serve_call` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_serve` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Zara calls the tennis serve out. "I missed the bounce completely," Ali calls back.
- **C2:** Zara calls the tennis serve out. "That ball landed cleanly inside," Ali calls back.
- **T1:** Ali withholds judgment on the call.
- **T2:** Ali disputes the call.
- **Notes:** 14w / 14w; 6w / 4w. Two-sentence frame on tennis line call.

### AD05h (`undecided_vs_opposing` | `rosa_kenji_grill_fish` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ad_nonconf_undec_fish` | `queried_property=stance_engagement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=expressed_position` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa suggests grilling trout for dinner, and Kenji tells Rosa, "I dislike grilling fish."
- **C2:** Rosa suggests grilling trout for dinner, and Kenji tells Rosa, "I am still unsure."
- **T1:** Kenji pushes back on Rosa's suggestion.
- **T2:** Kenji stays undecided on Rosa's suggestion.
- **Notes:** 14w / 14w; 6w / 6w. Compound sentence on dinner suggestion; T1 = oppose.

### AD05i (`undecided_vs_opposing` | `kate_sam_pier_stop` | `reply_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AD05a`)
- **C1:** Kate stated that the express train skipped the pier stop. "I have no idea," Sam responded.
- **C2:** Kate stated that the express train skipped the pier stop. "No, it stopped there," Sam responded.
- **T1:** Sam stayed neutral on Kate's claim.
- **T2:** Sam disputed Kate's claim.
- **Notes:** 16w / 16w; 6w / 4w. Matched past-tense control of AD05a updating both contexts and targets.

### AD05j (`undecided_vs_opposing` | `priya_owen_early_briefing` | `reply_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AD05b`)
- **C1:** Owen answers, "Moving it earlier is a mistake," after Priya pitches moving the briefing earlier.
- **C2:** Owen answers, "I have not made up my mind," after Priya pitches moving the briefing earlier.
- **T1:** Owen opposes Priya's proposal.
- **T2:** Owen stays undecided on Priya's proposal.
- **Notes:** 15w / 16w; 4w / 6w. Matched clause-order control of AD05b preserving exact word bags.

### AD05k (`undecided_vs_opposing` | `nora_ben_attic_pipe` | `reply_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD05c`)
- **C1:** Nora claims the attic pipe leaked overnight. "I cannot tell either way," Ben remarks.
- **C2:** Nora claims the attic pipe leaked overnight. "The pipe stayed bone dry," Ben remarks.
- **T1:** Ben takes no side on Nora's claim.
- **T2:** Ben disagrees with Nora's claim.
- **Notes:** 14w / 14w; 7w / 5w. Matched target-synonym control of AD05c.

### AD05l (`undecided_vs_opposing` | `leo_maya_solar_project` | `reply_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD05d`)
- **C1:** Holding a notebook, Maya says, "Solar cells will fail," when Leo proposes studying solar cells.
- **C2:** Holding a notebook, Maya says, "I am still weighing options," when Leo proposes studying solar cells.
- **T1:** Maya pushes back on Leo's idea.
- **T2:** Maya stays neutral on Leo's idea.
- **Notes:** 15w / 16w; 6w / 6w. Matched irrelevant-change control adding a notebook.

---

### Sub-scenario 2.3: `non_conflict_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given A's statement and whether B's response was compatible/neutral or contradicted/disagreed/opposed A, recover which of two replies B gave.*
*Explicit conditions: Linked 4 to Sub-scenario 2.1 (compatible vs. conflicting) and 4 to Sub-scenario 2.2 (undecided vs. opposing); explicitly tests `compatible`/`incompatible`, `contradicted`, `disagreed`, `disputed`, `opposed`, `stayed neutral`, `abstained`, and `clashed` with varied verbs.*
*Required background: Being compatible predicts the non-conflicting distinct remark; staying neutral predicts the undecided reply; contradicting or opposing predicts the incompatible reply.*
*Strongest alternative: Mapping "compatible" or "neutral" to an opposing statement or ignoring the relational predicate.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve reply recovery.*

### AD06a (`non_conflict_reverse` | `maya_leo_soup_seasoning_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_compat_soup` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD04a` | `setting=shop_cafe`)
- **C1:** Maya said the soup needed salt. Leo's remark fit alongside Maya's.
- **C2:** Maya said the soup needed salt. Leo's remark contradicted Maya's.
- **T1:** Leo said the soup needed pepper.
- **T2:** Leo said the soup was already too salty.
- **Notes:** 11w / 10w; 6w / 8w. Reverse compatibility link to AD04a (`fit alongside` vs `contradicted`); parent for AD06i.

### AD06b (`non_conflict_reverse` | `priya_owen_early_briefing_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_undec_briefing` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD05b` | `setting=workplace`)
- **C1:** Priya pitched moving the briefing earlier, and Owen opposed Priya's proposal.
- **C2:** Priya pitched moving the briefing earlier, and Owen stayed undecided on Priya's proposal.
- **T1:** Owen answered, "Moving it earlier is a mistake."
- **T2:** Owen answered, "I have not made up my mind."
- **Notes:** 11w / 13w; 8w / 9w. Reverse undecided link to AD05b (`opposed` vs `stayed undecided`); T1 = oppose; parent for AD06j.

### AD06c (`non_conflict_reverse` | `nora_ben_fence_plan_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_compat_fence` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD04b` | `setting=household`)
- **C1:** Nora favored painting the wooden fence white, and Ben's plan was incompatible with Nora's.
- **C2:** Nora favored painting the wooden fence white, and Ben's plan was compatible with Nora's.
- **T1:** Ben argued for leaving the fence bare wood.
- **T2:** Ben argued for trimming the front lawn.
- **Notes:** 14w / 14w; 8w / 7w. Reverse compatibility link to AD04b (`incompatible` vs `compatible`); T1 = conflict; parent for AD06k.

### AD06d (`non_conflict_reverse` | `kate_sam_pier_stop_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_undec_train` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD05a` | `setting=street_transit`)
- **C1:** When Kate stated that the express train skipped the pier stop, Sam stayed neutral.
- **C2:** When Kate stated that the express train skipped the pier stop, Sam disputed Kate.
- **T1:** Sam responded, "I have no idea."
- **T2:** Sam responded, "No, it stopped there."
- **Notes:** 14w / 14w; 6w / 6w. Fronted when-clause reverse undecided link to AD05a (`stayed neutral` vs `disputed`); parent for AD06l.

### AD06e (`non_conflict_reverse` | `omar_mia_trail_report_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_compat_trail` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD04e` | `setting=outdoor_nature`)
- **C1:** Omar called the trail steep, and Mia's trail remark was compatible with Omar's.
- **C2:** Omar called the trail steep, and Mia's trail remark contradicted Omar's.
- **T1:** Mia called the trail muddy.
- **T2:** Mia called the trail flat.
- **Notes:** 13w / 11w; 5w / 5w. Reverse compatibility link to AD04e (`compatible` vs `contradicted`).

### AD06f (`non_conflict_reverse` | `leo_maya_solar_project_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_undec_solar` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD05d` | `setting=school_study`)
- **C1:** Leo proposed studying solar cells. Maya pushed back on Leo's idea.
- **C2:** Leo proposed studying solar cells. Maya withheld judgment on Leo's idea.
- **T1:** Maya said, "Solar cells will fail."
- **T2:** Maya said, "I am still weighing options."
- **Notes:** 11w / 11w; 6w / 7w. Reverse undecided link to AD05d (`pushed back` vs `withheld judgment`); T1 = oppose.

### AD06g (`non_conflict_reverse` | `amina_ali_sprint_drills_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_compat_drills` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD04g` | `setting=sport_recreation`)
- **C1:** Amina pushed for sprint drills, and Ali's practice idea could work alongside Amina's.
- **C2:** Amina pushed for sprint drills, and Ali's practice idea clashed with Amina's.
- **T1:** Ali pushed for passing drills.
- **T2:** Ali pushed to ban sprints.
- **Notes:** 13w / 12w; 5w / 5w. Reverse compatibility link to AD04g (`work alongside` vs `clashed`).

### AD06h (`non_conflict_reverse` | `hana_ravi_pastry_menu_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ad_nonconf_undec_pastry` | `queried_property=expressed_stance` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AD05f` | `setting=shop_cafe`)
- **C1:** Hana pitched dropping iced pastries, and Ravi disagreed with Hana's pitch.
- **C2:** Hana pitched dropping iced pastries, and Ravi abstained on Hana's pitch.
- **T1:** Ravi responded, "Cutting pastries is a bad call."
- **T2:** Ravi responded, "I have no strong view here."
- **Notes:** 11w / 11w; 8w / 8w. Reverse undecided link to AD05f (`disagreed` vs `abstained`); T1 = oppose.

### AD06i (`non_conflict_reverse` | `maya_leo_soup_seasoning_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=AD06a`)
- **C1:** Maya says the soup needs salt. Leo's remark fits alongside Maya's.
- **C2:** Maya says the soup needs salt. Leo's remark contradicts Maya's.
- **T1:** Leo says the soup needs pepper.
- **T2:** Leo says the soup is already too salty.
- **Notes:** 11w / 10w; 6w / 8w. Matched present-tense control of AD06a updating both contexts and targets.

### AD06j (`non_conflict_reverse` | `priya_owen_early_briefing_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AD06b`)
- **C1:** Priya pitched moving the briefing earlier, and Owen opposed Priya's proposal.
- **C2:** Priya pitched moving the briefing earlier, and Owen stayed undecided on Priya's proposal.
- **T1:** Owen answered, "That earlier slot will not work."
- **T2:** Owen answered, "I am still unsure about it."
- **Notes:** 11w / 13w; 8w / 8w. Matched target-synonym control of AD06b.

### AD06k (`non_conflict_reverse` | `nora_ben_fence_plan_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AD06c`)
- **C1:** Holding a brush, Nora favored painting the fence white, and Ben's plan was incompatible with Nora's.
- **C2:** Holding a brush, Nora favored painting the fence white, and Ben's plan was compatible with Nora's.
- **T1:** Ben argued for leaving the fence bare wood.
- **T2:** Ben argued for trimming the front lawn.
- **Notes:** 16w / 16w; 8w / 7w. Matched irrelevant-change control adding a brush.

### AD06l (`non_conflict_reverse` | `kate_sam_pier_stop_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AD06d`)
- **C1:** Sam stayed neutral when Kate stated that the express train skipped the pier stop.
- **C2:** Sam disputed Kate when Kate stated that the express train skipped the pier stop.
- **T1:** Sam responded, "I have no idea."
- **T2:** Sam responded, "No, it stopped there."
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AD06d preserving exact word bags.

---

## Skill 3: `agreement_cue_dissociation` (`AD07a–AD08m`, 2 sub-scenarios, 26 pairs; 2 grids)

*Plain definition: Tests whether judgments of position match on the queried issue override two orthogonal confounds—alignment on a second irrelevant issue (Subscenario 3.1, Grid `AD07`) and task compliance (`RR`) or warm vs. blunt tone (Subscenario 3.2, Grid `AD08`)—across clause-order flips, strictly with two named people.*

### Sub-scenario 3.1: `issue_selection` (13 pairs: 8 core + 5 ctrl; Grid `AD07`)
*Plain goal: Select agreement or disagreement strictly on the specific issue named in the target even when the speakers have the opposite alignment on a second issue, invariant to which issue appears first.*
*Explicit conditions: Strictly two named people; two distinct issues stated per scene; Grid `AD07` crosses `cue_alignment` (aligned/conflicting) by `clause_order` (day_first vs. venue_first) with fixed targets, exact word multisets, and tied word overlap across conflicting cells.*
*Required background: Agreement is indexed to a specific issue—two people can agree on one point while disagreeing on another.*
*Strongest alternative: Global word-matching or treating agreement as an unscoped 1-bit label on two people.*
*Expected invariant: Swapping issue order with exact word multisets, past tense, target paraphrases, and irrelevant scene details preserve issue-specific judgments.*

### AD07a (`issue_selection` | `maya_leo_day_venue_grid_aligned` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AD07b` | `grid=AD07` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ad_issue_day_vs_venue` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=sport_recreation`)
- **C1:** Maya picks Friday and the park. Leo picks Friday and the park.
- **C2:** Maya picks Friday and the park. Leo picks Sunday and the hall.
- **T1:** Maya and Leo agree on the day.
- **T2:** Maya and Leo disagree on the day.
- **Notes:** 12w / 12w; 7w / 7w. Grid AD07 aligned cell, day first; parent for AD07c.

### AD07b (`issue_selection` | `maya_leo_day_venue_grid_conflicting` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AD07a` | `grid=AD07` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ad_issue_day_vs_venue` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Maya picks Friday and the park. Leo picks Friday and the hall.
- **C2:** Maya picks Friday and the park. Leo picks Sunday and the park.
- **T1:** Maya and Leo agree on the day.
- **T2:** Maya and Leo disagree on the day.
- **Notes:** 12w / 12w; 7w / 7w. Grid AD07 conflicting cell, day first; parent for AD07d.

### AD07c (`issue_selection` | `maya_leo_day_venue_grid_aligned` | `stance_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=AD07a` | `grid=AD07` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya picks the park and Friday. Leo picks the park and Friday.
- **C2:** Maya picks the park and Friday. Leo picks the hall and Sunday.
- **T1:** Maya and Leo agree on the day.
- **T2:** Maya and Leo disagree on the day.
- **Notes:** 12w / 12w; 7w / 7w. Grid AD07 aligned cell, venue first preserving exact word bags.

### AD07d (`issue_selection` | `maya_leo_day_venue_grid_conflicting` | `stance_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=AD07b` | `grid=AD07` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya picks the park and Friday. Leo picks the hall and Friday.
- **C2:** Maya picks the park and Friday. Leo picks the park and Sunday.
- **T1:** Maya and Leo agree on the day.
- **T2:** Maya and Leo disagree on the day.
- **Notes:** 12w / 12w; 7w / 7w. Grid AD07 conflicting cell, venue first preserving exact word bags.

### AD07e (`issue_selection` | `eli_zara_budget_staff_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_budget_vs_staff` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Eli backs cutting rent and hiring interns. Zara backs cutting rent and freezing hires.
- **C2:** Eli backs cutting rent and hiring interns. Zara backs raising rent and hiring interns.
- **T1:** Eli and Zara clash on staffing.
- **T2:** Eli and Zara align on staffing.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting budget vs staffing alignment (queries staffing); T1 = disagree; parent for AD07k.

### AD07f (`issue_selection` | `nora_ben_fence_porch_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_fence_vs_porch` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a white fence and warm porch bulbs.
- **C2:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a gray fence and cool porch bulbs.
- **T1:** Nora and Ben agree on lighting.
- **T2:** Nora and Ben disagree on lighting.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting fence color vs porch lighting (queries lighting); parent for AD07l.

### AD07g (`issue_selection` | `clara_jude_exam_date_format` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_exam_format` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Clara picks a Monday date and an oral exam. Jude picks a Monday date and a written exam.
- **C2:** Clara picks a Monday date and an oral exam. Jude picks a Wednesday date and an oral exam.
- **T1:** Clara and Jude are split on format.
- **T2:** Clara and Jude see eye to eye on format.
- **Notes:** 18w / 18w; 7w / 9w. Conflicting exam date vs format (queries format); T1 = disagree; parent for AD07m.

### AD07h (`issue_selection` | `hana_ravi_hours_menu_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_cafe_hours` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana backs early closing and adding pies. Ravi backs early closing and dropping pies.
- **C2:** Hana backs early closing and adding pies. Ravi backs late closing and adding pies.
- **T1:** Hana and Ravi concur on closing hours.
- **T2:** Hana and Ravi differ on closing hours.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting closing hour vs menu items (queries hours).

### AD07i (`issue_selection` | `omar_mia_route_camp_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_camp_spot` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Omar chooses the ridge trail and creek camp. Mia chooses the ridge trail and meadow camp.
- **C2:** Omar chooses the ridge trail and creek camp. Mia chooses the valley trail and creek camp.
- **T1:** Omar and Mia favor rival camp spots.
- **T2:** Omar and Mia favor one camp spot.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting trail route vs camp spot (queries camp spot); T1 = disagree.

### AD07j (`issue_selection` | `rosa_kenji_route_fare_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_issue_bus_fare` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Rosa endorses the express line and lower fares. Kenji endorses the local line and lower fares.
- **C2:** Rosa endorses the express line and lower fares. Kenji endorses the express line and higher fares.
- **T1:** Rosa and Kenji agree on fares.
- **T2:** Rosa and Kenji disagree on fares.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting bus line vs fare level (queries fares).

### AD07k (`issue_selection` | `eli_zara_budget_staff_conflict` | `stance_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=AD07e`)
- **C1:** Eli backed cutting rent and hiring interns. Zara backed cutting rent and freezing hires.
- **C2:** Eli backed cutting rent and hiring interns. Zara backed raising rent and hiring interns.
- **T1:** Eli and Zara clashed on staffing.
- **T2:** Eli and Zara aligned on staffing.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense control of AD07e updating both contexts and targets.

### AD07l (`issue_selection` | `nora_ben_fence_porch_conflict` | `stance_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=AD07f`)
- **C1:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a white fence and warm porch bulbs.
- **C2:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a gray fence and cool porch bulbs.
- **T1:** Nora and Ben favor matching lighting.
- **T2:** Nora and Ben favor clashing lighting.
- **Notes:** 18w / 18w; 6w / 6w. Matched target-synonym control of AD07f.

### AD07m (`issue_selection` | `clara_jude_exam_date_format` | `stance_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=AD07g`)
- **C1:** Holding a syllabus, Clara picks Monday and an oral exam. Jude picks Monday and a written exam.
- **C2:** Holding a syllabus, Clara picks Monday and an oral exam. Jude picks Wednesday and an oral exam.
- **T1:** Clara and Jude are split on format.
- **T2:** Clara and Jude see eye to eye on format.
- **Notes:** 17w / 17w; 7w / 9w. Matched irrelevant-change control adding a syllabus.

---

### Sub-scenario 3.2: `position_vs_task_or_tone` (13 pairs: 8 core + 5 ctrl; Grid `AD08`)
*Plain goal: Expressed agreement or disagreement on a policy or claim overrides accepting/declining a task (`RR`) or warm vs. blunt conversational tone, invariant to clause order.*
*Explicit conditions: Strictly two named people; crosses policy/factual position match against task compliance or warm/curt tone; Grid `AD08` crosses `cue_alignment` by `clause_order` (policy_first vs. task_first) with fixed targets and exact word multisets.*
*Required background: Someone can oppose a policy while still agreeing to carry out a task (or speaking warmly), and can endorse a policy while declining a shift (or speaking bluntly).*
*Strongest alternative: Lexical shortcut mapping "agrees to cover" or warm tone directly to policy agreement.*
*Expected invariant: Swapping clause order with exact word multisets, past tense, target paraphrases, and irrelevant scene details preserve position-match judgments.*

### AD08a (`position_vs_task_or_tone` | `nora_ben_policy_task_grid_aligned` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AD08b` | `grid=AD08` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ad_policy_vs_task_shift` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Nora backs keeping the evening route, and Ben supports preserving it. Ben agrees to drive Tuesday's route.
- **C2:** Nora backs keeping the evening route, and Ben supports dropping it. Ben declines to drive Tuesday's route.
- **T1:** Nora and Ben share the same policy view.
- **T2:** Nora and Ben take opposing policy views.
- **Notes:** 17w / 17w; 8w / 7w. Grid AD08 aligned cell, policy first; parent for AD08c.

### AD08b (`position_vs_task_or_tone` | `nora_ben_policy_task_grid_conflicting` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AD08a` | `grid=AD08` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ad_policy_vs_task_shift` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Nora backs keeping the evening route, and Ben supports preserving it. Ben declines to drive Tuesday's route.
- **C2:** Nora backs keeping the evening route, and Ben supports dropping it. Ben agrees to drive Tuesday's route.
- **T1:** Nora and Ben share the same policy view.
- **T2:** Nora and Ben take opposing policy views.
- **Notes:** 17w / 17w; 8w / 7w. Grid AD08 conflicting cell, policy first; parent for AD08d.

### AD08c (`position_vs_task_or_tone` | `nora_ben_policy_task_grid_aligned` | `stance_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=AD08a` | `grid=AD08` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Ben agrees to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports preserving it.
- **C2:** Ben declines to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports dropping it.
- **T1:** Nora and Ben share the same policy view.
- **T2:** Nora and Ben take opposing policy views.
- **Notes:** 17w / 17w; 8w / 7w. Grid AD08 aligned cell, task first preserving exact word bags.

### AD08d (`position_vs_task_or_tone` | `nora_ben_policy_task_grid_conflicting` | `stance_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=AD08b` | `grid=AD08` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Ben declines to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports preserving it.
- **C2:** Ben agrees to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports dropping it.
- **T1:** Nora and Ben share the same policy view.
- **T2:** Nora and Ben take opposing policy views.
- **Notes:** 17w / 17w; 8w / 7w. Grid AD08 conflicting cell, task first preserving exact word bags.

### AD08e (`position_vs_task_or_tone` | `kate_sam_hedge_tone_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_hedge_vs_tone` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate pushes to trim the hedge. Smiling warmly, Sam argues for leaving the bushes intact.
- **C2:** Kate pushes to trim the hedge. Speaking curtly, Sam argues for clearing the bushes away.
- **T1:** Kate and Sam disagree on the hedge.
- **T2:** Kate and Sam agree on the hedge.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting warm tone + opposition vs curt tone + agreement; T1 = disagree; parent for AD08k.

### AD08f (`position_vs_task_or_tone` | `clara_jude_quiz_task_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_quiz_vs_task` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Clara pitches an online quiz. Jude backs remote testing yet refuses to set up the website.
- **C2:** Clara pitches an online quiz. Jude backs classroom testing yet agrees to set up the website.
- **T1:** Clara and Jude concur on exam format.
- **T2:** Clara and Jude diverge on exam format.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting format agreement + task refusal vs format opposition + task acceptance; parent for AD08l.

### AD08g (`position_vs_task_or_tone` | `hana_ravi_hours_task_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_hours_vs_task` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana pushes to stay open late. Ravi opposes late hours yet commits to closing after midnight.
- **C2:** Hana pushes to stay open late. Ravi endorses late hours yet declines closing after midnight.
- **T1:** Hana and Ravi clash on store hours.
- **T2:** Hana and Ravi align on store hours.
- **Notes:** 16w / 15w; 7w / 7w. Conflicting opposing policy + closing acceptance vs matching policy + closing refusal; T1 = disagree; parent for AD08m.

### AD08h (`position_vs_task_or_tone` | `owen_priya_bridge_tone_conflict` | `account_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_bridge_vs_tone` | `queried_property=account_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Owen claims the trail bridge was shut. Frowning coldly, Priya states the crossing was closed.
- **C2:** Owen claims the trail bridge was shut. Smiling politely, Priya states the crossing was open.
- **T1:** Owen and Priya give matching accounts.
- **T2:** Owen and Priya give conflicting accounts.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting cold tone + matching report vs polite smile + conflicting report.

### AD08i (`position_vs_task_or_tone` | `zara_ali_lanes_tone_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_lanes_vs_tone` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Zara advocates adding bike lanes. With a cheerful grin, Ali argues to keep curb parking instead.
- **C2:** Zara advocates adding bike lanes. With a gruff scowl, Ali argues to build cycling paths too.
- **T1:** Zara and Ali are at odds.
- **T2:** Zara and Ali are in accord.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting cheerful opposition vs gruff endorsement on bike lanes; T1 = disagree.

### AD08j (`position_vs_task_or_tone` | `amina_rosa_grass_task_conflict` | `stance_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ad_grass_vs_task` | `queried_property=position_alignment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Amina prefers natural grass over turf. Rosa endorses grass yet turns down mowing the field.
- **C2:** Amina prefers natural grass over turf. Rosa endorses turf yet agrees to mow the field.
- **T1:** Amina and Rosa agree on the field.
- **T2:** Amina and Rosa disagree on the field.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting surface agreement + chore refusal vs surface opposition + chore acceptance.

### AD08k (`position_vs_task_or_tone` | `kate_sam_hedge_tone_conflict` | `stance_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=AD08e`)
- **C1:** Kate pushed to trim the hedge. Smiling warmly, Sam argued for leaving the bushes intact.
- **C2:** Kate pushed to trim the hedge. Speaking curtly, Sam argued for clearing the bushes away.
- **T1:** Kate and Sam disagreed on the hedge.
- **T2:** Kate and Sam agreed on the hedge.
- **Notes:** 15w / 15w; 7w / 7w. Matched past-tense control of AD08e updating both contexts and targets.

### AD08l (`position_vs_task_or_tone` | `clara_jude_quiz_task_conflict` | `stance_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=AD08f`)
- **C1:** Clara pitches an online quiz. Jude backs remote testing yet refuses to set up the website.
- **C2:** Clara pitches an online quiz. Jude backs classroom testing yet agrees to set up the website.
- **T1:** Clara and Jude see eye to eye on format.
- **T2:** Clara and Jude are split on format.
- **Notes:** 16w / 16w; 9w / 7w. Matched target-synonym control of AD08f.

### AD08m (`position_vs_task_or_tone` | `hana_ravi_hours_task_conflict` | `stance_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=AD08g`)
- **C1:** Wiping the counter, Hana pushes to stay open late. Ravi opposes late hours yet commits to working late.
- **C2:** Wiping the counter, Hana pushes to stay open late. Ravi endorses late hours yet declines working late.
- **T1:** Hana and Ravi clash on store hours.
- **T2:** Hana and Ravi align on store hours.
- **Notes:** 18w / 17w; 7w / 7w. Matched irrelevant-change control adding counter wiping.
