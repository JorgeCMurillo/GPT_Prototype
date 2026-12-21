# Goal interdependence family draft — v0.1 (159 pairs: 104 core + 55 matched controls; 2 grids)

Design draft for `goal_interdependence`, Family 3 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (goal_interdependence) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about how two people's goal attainment is structurally linked—positive/cooperative (`+`), negative/competitive (`−`), or independent (`0`)—covering logically entailed outcome linkage (Skill 1), instrumental assistance/obstruction (Skill 2), strategic clue and warning sharing (Skill 3), and two-cue dissociations separating goal linkage from affiliation, familiarity, and kinship (Skill 4). All 4 skills drafted (`GI01a–GI13l`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `outcome_linkage_and_independence` | `positive_vs_negative_outcome_linkage`, `positive_vs_independent_outcomes`, `negative_vs_independent_outcomes`, `reverse_outcome_structure_diagnosis` | Drafted | `GI01a–GI04l` | 48 (32 core + 16 ctrl) |
| `strategic_assistance_and_obstruction` | `assisting_vs_blocking_progress`, `coordinating_vs_independent_effort`, `reverse_action_goal_diagnosis` | Drafted | `GI05a–GI07l` | 37 (24 core + 13 ctrl) |
| `information_and_resource_sharing` | `sharing_vs_withholding_clues`, `warning_about_mistakes_and_hazards`, `reverse_sharing_goal_diagnosis` | Drafted | `GI08a–GI10l` | 37 (24 core + 13 ctrl) |
| `goal_interdependence_cue_dissociation` | `outcome_linkage_vs_affiliation`, `strategic_action_vs_affiliation`, `goal_linkage_vs_familiarity_and_kinship` | Drafted | `GI11a–GI13l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **13 sub-scenarios drafted** | **Drafted** | **`GI01a–GI13l`** | **159 (104 core + 55 ctrl; 2 grids)** |

---

## Skill 1: `outcome_linkage_and_independence` (`GI01a–GI04l`, 4 sub-scenarios, 48 pairs)

*Plain definition: Tests logically entailed structural inferences about how one person's outcome constrains another's across all three states of goal interdependence—positive vs. negative (`+` vs. `−`), positive vs. independent (`+` vs. `0`), negative vs. independent (`−` vs. `0`), and reverse diagnosis of outcome structure.*

### Sub-scenario 1.1: `positive_vs_negative_outcome_linkage` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Under explicit single-winner, no-draw rules, sharing a team or joint entry entails getting the same result, whereas competing on opposing sides entails getting opposite results.*
*Explicit conditions: Strictly two people except binding controls; format explicitly rules out draws or multiple winners; personal regard held neutral.*
*Required background: Positive goal interdependence binds two outcomes identically, whereas zero-sum competition binds them in opposition.*
*Strongest alternative: Generic sentiment heuristic conflating cooperation words with liking rather than outcome structure.*
*Expected invariant: Clause order, mutual name order, past tense, target paraphrases, and irrelevant details preserve entailed outcome linkage.*

### GI01a (`positive_vs_negative_outcome_linkage` | `maya_leo_soccer_final` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_final_outcome` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI04a` | `setting=sport_recreation`)
- **C1:** Maya and Leo play as teammates in a two-team soccer final. Draws are impossible.
- **C2:** Maya and Leo play as opponents in a two-team soccer final. Draws are impossible.
- **T1:** Maya's victory means a win for Leo.
- **T2:** Maya's victory means a loss for Leo.
- **Notes:** 14w / 14w; 7w / 7w. Two-team soccer final with no draws; forward match for GI04a and parent for GI01i.

### GI01b (`positive_vs_negative_outcome_linkage` | `nora_ben_contract_bid` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_contract_bid` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Submitting one joint proposal for a single contract, Nora and Ben await the verdict.
- **C2:** Submitting two rival proposals for a single contract, Nora and Ben await the verdict.
- **T1:** Nora's contract win means success for Ben.
- **T2:** Nora's contract win means defeat for Ben.
- **Notes:** 14w / 14w; 7w / 7w. Participial opener for joint vs rival single-contract bid; parent for GI01j.

### GI01c (`positive_vs_negative_outcome_linkage` | `kate_sam_debate_round` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_debate_round` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In a no-tie debate final, Kate and Sam argue on the same side.
- **C2:** In a no-tie debate final, Kate and Sam argue on opposing sides.
- **T1:** Kate's victory counts as a win for Sam.
- **T2:** Kate's victory counts as a loss for Sam.
- **Notes:** 13w / 12w; 8w / 8w. Fronted setting for single-winner debate round; parent for GI01k.

### GI01d (`positive_vs_negative_outcome_linkage` | `hana_ravi_bakery_ribbon` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_bakery_ribbon` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana and Ravi enter one shared cake for the bakery's single blue ribbon.
- **C2:** Hana and Ravi enter two rival cakes for the bakery's single blue ribbon.
- **T1:** If Hana wins the ribbon, Ravi shares victory.
- **T2:** If Hana wins the ribbon, Ravi suffers defeat.
- **Notes:** 13w / 13w; 8w / 8w. Single bakery ribbon contrasting shared vs rival cake entries; parent for GI01l.

### GI01e (`positive_vs_negative_outcome_linkage` | `clara_omar_yard_prize` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_yard_prize` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Entering one shared courtyard in a single-winner contest, Clara and Omar await the judges.
- **C2:** Entering two competing yards in a single-winner contest, Clara and Omar await the judges.
- **T1:** Clara's prize win also secures Omar's win.
- **T2:** Clara's prize win directly blocks Omar's win.
- **Notes:** 14w / 14w; 7w / 7w. Neighborhood yard contest with single winner contrasting joint vs rival entries.

### GI01f (`positive_vs_negative_outcome_linkage` | `rosa_kenji_pass_lottery` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_transit_lottery` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** For one commuter parking pass, Rosa and Kenji hold one shared lottery ticket.
- **C2:** For one commuter parking pass, Rosa and Kenji hold two rival lottery tickets.
- **T1:** If Rosa's ticket wins, Kenji gains the pass.
- **T2:** If Rosa's ticket wins, Kenji misses the pass.
- **Notes:** 13w / 13w; 8w / 8w. Fronted purpose phrase for shared vs competing lottery tickets.

### GI01g (`positive_vs_negative_outcome_linkage` | `jude_ali_trail_trophy` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_trail_trophy` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Running for one single trail trophy, Jude and Ali compete as a paired team.
- **C2:** Running for one single trail trophy, Jude and Ali compete as rival soloists.
- **T1:** Jude winning the trophy guarantees Ali wins.
- **T2:** Jude winning the trophy guarantees Ali loses.
- **Notes:** 14w / 13w; 7w / 7w. Single trail trophy contrasting paired team vs rival soloists.

### GI01h (`positive_vs_negative_outcome_linkage` | `priya_mia_zara_bid_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_bid_bind` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** For one contract, Priya shares a bid with Mia and competes against Zara.
- **C2:** For one contract, Priya shares a bid with Zara and competes against Mia.
- **T1:** If Priya wins, Mia wins too.
- **T2:** If Priya wins, Zara wins too.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control swapping co-bidder vs rival bidder.

### GI01i (`positive_vs_negative_outcome_linkage` | `maya_leo_soccer_final` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI01a`)
- **C1:** Leo and Maya play as teammates in a two-team soccer final. Draws are impossible.
- **C2:** Leo and Maya play as opponents in a two-team soccer final. Draws are impossible.
- **T1:** Maya's victory means a win for Leo.
- **T2:** Maya's victory means a loss for Leo.
- **Notes:** 14w / 14w; 7w / 7w. Matched name-order control of GI01a swapping mutual pair order.

### GI01j (`positive_vs_negative_outcome_linkage` | `nora_ben_contract_bid` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GI01b`)
- **C1:** Submitting one joint proposal for a single contract, Nora and Ben awaited the verdict.
- **C2:** Submitting two rival proposals for a single contract, Nora and Ben awaited the verdict.
- **T1:** Nora's contract win meant success for Ben.
- **T2:** Nora's contract win meant defeat for Ben.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of GI01b updating both contexts and targets.

### GI01k (`positive_vs_negative_outcome_linkage` | `kate_sam_debate_round` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI01c`)
- **C1:** Kate and Sam argue on the same side in a no-tie debate final.
- **C2:** Kate and Sam argue on opposing sides in a no-tie debate final.
- **T1:** Kate's victory counts as a win for Sam.
- **T2:** Kate's victory counts as a loss for Sam.
- **Notes:** 13w / 12w; 8w / 8w. Matched clause-order control of GI01c preserving exact word bags.

### GI01l (`positive_vs_negative_outcome_linkage` | `hana_ravi_bakery_ribbon` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI01d`)
- **C1:** Hana and Ravi enter one shared cake for the bakery's single blue ribbon.
- **C2:** Hana and Ravi enter two rival cakes for the bakery's single blue ribbon.
- **T1:** Hana's ribbon win brings victory to Ravi.
- **T2:** Hana's ribbon win brings defeat to Ravi.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of GI01d.

---

### Sub-scenario 1.2: `positive_vs_independent_outcomes` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When two people share a joint entry or team, one person's victory logically entails the other won too, whereas in separate independent contests, one person's victory leaves the other's outcome open.*
*Explicit conditions: Strictly two people except binding controls; A's victory is announced explicitly; C2 states separate unrelated contests so B's result is genuinely undetermined.*
*Required background: Positive goal linkage makes A's win sufficient for B's win, whereas independent goals impose no constraint on B.*
*Strongest alternative: Co-occurrence over-linking heuristic assuming any two people mentioned in a scene share the same outcome.*
*Expected invariant: Mutual name order, clause order, target paraphrases, and irrelevant details preserve necessity vs. possibility judgments.*

### GI02a (`positive_vs_independent_outcomes` | `hana_ravi_joint_contest` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_joint_vs_separate` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI04b` | `setting=shop_cafe`)
- **C1:** Hana and Ravi submitted a joint entry to one contest. Hana's entry won.
- **C2:** Hana and Ravi submitted individual entries to separate contests. Hana's entry won.
- **T1:** Ravi's entry must have won.
- **T2:** Ravi's entry could have won or lost.
- **Notes:** 13w / 12w; 5w / 7w. Joint vs separate contest entries; forward match for GI04b and parent for GI02i.

### GI02b (`positive_vs_independent_outcomes` | `kate_sam_tennis_doubles` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_tennis_doubles` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kate and Sam played as doubles partners in a tennis final. Kate won.
- **C2:** Kate and Sam played in separate singles finals at one tournament. Kate won.
- **T1:** Sam's final result is certainly a win.
- **T2:** Sam's final result is still completely unknown.
- **Notes:** 13w / 13w; 7w / 7w. Tennis doubles final vs separate singles finals; parent for GI02j.

### GI02c (`positive_vs_independent_outcomes` | `nora_eli_project_grade` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_shared_grade` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** For a single shared group score, Nora and Eli wrote one report. Nora passed.
- **C2:** For two separate individual scores, Nora and Eli wrote separate reports. Nora passed.
- **T1:** Eli definitely passed the assignment.
- **T2:** Eli might have passed or failed.
- **Notes:** 14w / 13w; 5w / 6w. Shared group report grade vs individual reports; parent for GI02k.

### GI02d (`positive_vs_independent_outcomes` | `leo_mia_team_bonus` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_team_bonus` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Leo and Mia share one all-or-nothing sales team bonus. Leo earned his bonus.
- **C2:** Leo and Mia hold separate individual department bonuses. Leo earned his bonus.
- **T1:** Mia must have earned her bonus.
- **T2:** Mia may have earned or missed her bonus.
- **Notes:** 13w / 12w; 6w / 8w. Shared team sales bonus vs separate department bonuses; parent for GI02l.

### GI02e (`positive_vs_independent_outcomes` | `ben_rosa_raffle_ticket` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_shared_raffle` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben and Rosa split one shared ticket in the local raffle. Ben won a prize.
- **C2:** Ben and Rosa bought separate tickets in different town raffles. Ben won a prize.
- **T1:** Rosa's raffle outcome is guaranteed a win.
- **T2:** Rosa's raffle outcome is still completely undecided.
- **Notes:** 15w / 14w; 7w / 7w. Split single raffle ticket vs separate tickets in different raffles.

### GI02f (`positive_vs_independent_outcomes` | `clara_omar_express_train` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_same_train` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Clara and Omar boarded the same train to Boston. Clara arrived on time.
- **C2:** Clara and Omar boarded two unrelated trains to Boston. Clara arrived on time.
- **T1:** Omar must have arrived on time.
- **T2:** Omar might have arrived on time or late.
- **Notes:** 13w / 13w; 6w / 8w. Same train vs unrelated trains for arrival outcome.

### GI02g (`positive_vs_independent_outcomes` | `zara_owen_relay_race` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_relay_race` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara and Owen raced as one two-person relay pair. Zara took first place.
- **C2:** Zara and Owen raced in two separate trail divisions. Zara took first place.
- **T1:** Owen certainly took first place.
- **T2:** Owen may have won or missed first.
- **Notes:** 13w / 13w; 5w / 7w. Paired relay race vs separate trail divisions.

### GI02h (`positive_vs_independent_outcomes` | `maya_kenji_jude_doubles_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_doubles_indep_bind` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Maya played doubles with Kenji, and Jude played a separate singles final. Maya won.
- **C2:** Maya played doubles with Jude, and Kenji played a separate singles final. Maya won.
- **T1:** Kenji must have won his match.
- **T2:** Jude must have won his match.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag binding control swapping doubles partner vs separate singles player.

### GI02i (`positive_vs_independent_outcomes` | `hana_ravi_joint_contest` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI02a`)
- **C1:** Ravi and Hana submitted a joint entry to one contest. Hana's entry won.
- **C2:** Ravi and Hana submitted individual entries to separate contests. Hana's entry won.
- **T1:** Ravi's entry must have won.
- **T2:** Ravi's entry could have won or lost.
- **Notes:** 13w / 12w; 5w / 7w. Matched name-order control of GI02a keeping announced winner fixed.

### GI02j (`positive_vs_independent_outcomes` | `kate_sam_tennis_doubles` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI02b`)
- **C1:** Kate won. Kate and Sam played as doubles partners in a tennis final.
- **C2:** Kate won. Kate and Sam played in separate singles finals at one tournament.
- **T1:** Sam's final result is certainly a win.
- **T2:** Sam's final result is still completely unknown.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of GI02b preserving exact word bags.

### GI02k (`positive_vs_independent_outcomes` | `nora_eli_project_grade` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI02c`)
- **C1:** For a single shared group score, Nora and Eli wrote one report. Nora passed.
- **C2:** For two separate individual scores, Nora and Eli wrote separate reports. Nora passed.
- **T1:** Eli certainly passed the report.
- **T2:** Eli may have passed or failed.
- **Notes:** 14w / 13w; 5w / 6w. Matched target-synonym control of GI02c.

### GI02l (`positive_vs_independent_outcomes` | `leo_mia_team_bonus` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI02d`)
- **C1:** Reviewing quarterly charts, Leo and Mia share one all-or-nothing sales team bonus. Leo earned his bonus.
- **C2:** Reviewing quarterly charts, Leo and Mia hold separate individual department bonuses. Leo earned his bonus.
- **T1:** Mia must have earned her bonus.
- **T2:** Mia may have earned or missed her bonus.
- **Notes:** 16w / 15w; 6w / 8w. Matched irrelevant-change control adding quarterly charts.

---

### Sub-scenario 1.3: `negative_vs_independent_outcomes` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In a single-winner head-to-head competition, one person's victory logically entails the other lost (polarity inversion), whereas in separate independent contests, one person's victory leaves the other's outcome open.*
*Explicit conditions: Strictly two people except binding controls; C1 specifies a single prize/slot/winner so A's win precludes B's win; C2 specifies separate unrelated contests.*
*Required background: Zero-sum competition makes A's win sufficient for B's loss, whereas independent contests leave B's result undetermined.*
*Strongest alternative: Win-copying heuristic or over-linking heuristic that fails to separate zero-sum elimination from independence.*
*Expected invariant: Clause order, name order, target paraphrases, and irrelevant details preserve elimination vs. uncertainty judgments.*

### GI03a (`negative_vs_independent_outcomes` | `clara_owen_job_opening` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_single_job` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Clara and Owen interviewed for the exact same single job opening. Clara got hired.
- **C2:** Clara and Owen interviewed for two separate unrelated job openings. Clara got hired.
- **T1:** Owen must have been turned down.
- **T2:** Owen might have been hired or turned down.
- **Notes:** 14w / 13w; 6w / 8w. Same single job opening vs separate openings; parent for GI03i.

### GI03b (`negative_vs_independent_outcomes` | `priya_eli_spelling_final` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_spelling_elim` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI04c` | `setting=school_study`)
- **C1:** Priya and Eli competed head-to-head in a one-winner spelling final. Priya won first place.
- **C2:** Priya and Eli competed in separate regional spelling finals. Priya won first place.
- **T1:** Eli definitely lost his final.
- **T2:** Eli still might have won his final.
- **Notes:** 14w / 13w; 5w / 7w. One-winner spelling final vs separate regional finals; forward match for GI04c and parent for GI03j.

### GI03c (`negative_vs_independent_outcomes` | `hana_jude_last_loaf` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_last_loaf` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana and Jude wanted the single remaining loaf at one bakery. Hana bought it.
- **C2:** Hana and Jude visited two separate bakeries for loaves. Hana bought one.
- **T1:** Jude certainly missed that loaf.
- **T2:** Jude still might have bought a loaf.
- **Notes:** 14w / 12w; 5w / 7w. Single remaining bakery loaf vs separate bakeries; parent for GI03k.

### GI03d (`negative_vs_independent_outcomes` | `ben_mia_single_house` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_house_bid` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben and Mia submitted rival offers on the same house. Ben's offer succeeded.
- **C2:** Ben and Mia submitted separate offers on different houses. Ben's offer succeeded.
- **T1:** Mia's offer must have failed.
- **T2:** Mia's offer might have succeeded or failed.
- **Notes:** 13w / 12w; 5w / 7w. Rival bids on one house vs offers on different houses; parent for GI03l.

### GI03e (`negative_vs_independent_outcomes` | `leo_sam_chess_final` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_chess_elim` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo and Sam faced each other in a sudden-death chess final. Leo won the match.
- **C2:** Leo and Sam played on separate chess tournament tables. Leo won his match.
- **T1:** Sam's chess result is certainly a loss.
- **T2:** Sam's chess result is still completely open.
- **Notes:** 15w / 13w; 7w / 7w. Head-to-head chess final vs separate tournament tables.

### GI03f (`negative_vs_independent_outcomes` | `rosa_ali_last_taxi` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_last_taxi` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At the station, Rosa and Ali raced for the only waiting taxi. Rosa took it.
- **C2:** At two separate stations, Rosa and Ali hailed waiting taxis. Rosa took one.
- **T1:** Ali must have missed the taxi.
- **T2:** Ali might have caught or missed a taxi.
- **Notes:** 15w / 13w; 6w / 8w. Racing for one remaining taxi vs separate taxi stands.

### GI03g (`negative_vs_independent_outcomes` | `kate_omar_camp_permit` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_camp_permit` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Kate and Omar applied for the park's single remaining overnight campsite permit. Kate got it.
- **C2:** Kate and Omar applied for overnight permits at two different parks. Kate got one.
- **T1:** Omar was certainly denied a permit.
- **T2:** Omar still may have received a permit.
- **Notes:** 15w / 14w; 6w / 7w. Single remaining park permit vs separate parks.

### GI03h (`negative_vs_independent_outcomes` | `nora_zara_amina_job_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_elim_indep_bind` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora beat Zara for one job, and Amina applied at another firm. Nora got hired.
- **C2:** Nora beat Amina for one job, and Zara applied at another firm. Nora got hired.
- **T1:** Zara must have lost that opening.
- **T2:** Amina must have lost that opening.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding control swapping zero-sum rival vs independent applicant.

### GI03i (`negative_vs_independent_outcomes` | `clara_owen_job_opening` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI03a`)
- **C1:** Owen and Clara interviewed for the exact same single job opening. Clara got hired.
- **C2:** Owen and Clara interviewed for two separate unrelated job openings. Clara got hired.
- **T1:** Owen must have been turned down.
- **T2:** Owen might have been hired or turned down.
- **Notes:** 14w / 13w; 6w / 8w. Matched name-order control of GI03a keeping hired candidate fixed.

### GI03j (`negative_vs_independent_outcomes` | `priya_eli_spelling_final` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI03b`)
- **C1:** Priya won first place. Priya and Eli competed head-to-head in a one-winner spelling final.
- **C2:** Priya won first place. Priya and Eli competed in separate regional spelling finals.
- **T1:** Eli definitely lost his final.
- **T2:** Eli still might have won his final.
- **Notes:** 14w / 13w; 5w / 7w. Matched clause-order control of GI03b preserving exact word bags.

### GI03k (`negative_vs_independent_outcomes` | `hana_jude_last_loaf` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI03c`)
- **C1:** Hana and Jude wanted the single remaining loaf at one bakery. Hana bought it.
- **C2:** Hana and Jude visited two separate bakeries for loaves. Hana bought one.
- **T1:** Jude certainly missed buying that loaf.
- **T2:** Jude may have bought or missed a loaf.
- **Notes:** 14w / 12w; 6w / 8w. Matched target-synonym control of GI03c.

### GI03l (`negative_vs_independent_outcomes` | `ben_mia_single_house` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI03d`)
- **C1:** Checking email on Friday, Ben and Mia submitted rival offers on the same house. Ben's offer succeeded.
- **C2:** Checking email on Friday, Ben and Mia submitted separate offers on different houses. Ben's offer succeeded.
- **T1:** Mia's offer must have failed.
- **T2:** Mia's offer might have succeeded or failed.
- **Notes:** 17w / 16w; 5w / 7w. Matched irrelevant-change control adding Friday email check.

---

### Sub-scenario 1.4: `reverse_outcome_structure_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Knowing how one person's victory automatically guarantees, precludes, or leaves undecided the other person's outcome diagnoses whether they share a side, oppose each other, or compete independently.*
*Explicit conditions: Strictly two people except binding controls; zero explicit teammate/opponent labels in contexts; outcome dependency is stated explicitly as a rule.*
*Required background: Positive linkage guarantees co-victory, negative linkage guarantees opposite outcomes, and independence leaves the other result unconstrained.*
*Strongest alternative: Affiliation shortcut confusing positive outcome rules with personal friendship.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse goal-structure diagnoses.*

### GI04a (`reverse_outcome_structure_diagnosis` | `jude_ali_trophy_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_final_outcome` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI01a` | `setting=sport_recreation`)
- **C1:** Under the tournament rules, if Jude wins the final, Ali automatically wins the trophy too.
- **C2:** Under the tournament rules, if Jude wins the final, Ali automatically loses the trophy.
- **T1:** Jude and Ali play on the same side.
- **T2:** Jude and Ali play on opposing sides.
- **Notes:** 15w / 14w; 8w / 7w. Reverse structure diagnosis from trophy rule; reverse match for GI01a and parent for GI04i.

### GI04b (`reverse_outcome_structure_diagnosis` | `mia_kenji_grant_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_joint_vs_separate` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI02a` | `setting=workplace`)
- **C1:** Once Mia's design wins her grant, Kenji is guaranteed that grant as well.
- **C2:** Once Mia's design wins her grant, Kenji's own grant result remains undecided.
- **T1:** Mia and Kenji submitted one joint application.
- **T2:** Mia and Kenji submitted two separate applications.
- **Notes:** 13w / 12w; 7w / 7w. Reverse diagnosis of joint vs separate grant applications; reverse match for GI02a and parent for GI04j.

### GI04c (`reverse_outcome_structure_diagnosis` | `amina_owen_scholarship_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_spelling_elim` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI03b` | `setting=school_study`)
- **C1:** Because Amina won her scholarship, Owen is automatically ruled out from winning his scholarship.
- **C2:** Because Amina won her scholarship, Owen's chance of winning his scholarship stays completely unaffected.
- **T1:** Amina and Owen sought the same single scholarship.
- **T2:** Amina and Owen sought two separate scholarships.
- **Notes:** 14w / 14w; 8w / 7w. Reverse diagnosis of negative linkage vs independence; reverse match for GI03b and parent for GI04k.

### GI04d (`reverse_outcome_structure_diagnosis` | `hana_rosa_cake_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_cake_rule_rev` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** At the baking fair, Hana's blue ribbon automatically awards the exact same ribbon to Rosa.
- **C2:** At the baking fair, Hana's blue ribbon automatically disqualifies Rosa from winning that ribbon.
- **T1:** Hana and Rosa entered one shared cake.
- **T2:** Hana and Rosa entered two competing cakes.
- **Notes:** 15w / 14w; 7w / 7w. Fronted setting for reverse diagnosis of shared vs competing fair entries; parent for GI04l.

### GI04e (`reverse_outcome_structure_diagnosis` | `ben_clara_house_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_house_rule_rev` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Once Ben's home offer gets accepted, Clara's pending home offer is automatically canceled.
- **C2:** Once Ben's home offer gets accepted, Clara's pending home offer remains completely unaffected.
- **T1:** Ben and Clara bid on the same house.
- **T2:** Ben and Clara bid on two different houses.
- **Notes:** 13w / 13w; 8w / 8w. Reverse diagnosis of rival bid vs separate home offers.

### GI04f (`reverse_outcome_structure_diagnosis` | `leo_nora_flight_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_flight_rule_rev` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** When Leo's seat upgrade clears, Nora's seat gets upgraded under the exact same booking.
- **C2:** When Leo's seat upgrade clears, Nora's upgrade status on her flight stays completely independent.
- **T1:** Leo and Nora share one linked reservation.
- **T2:** Leo and Nora hold two separate reservations.
- **Notes:** 14w / 14w; 7w / 7w. Reverse diagnosis of shared booking vs separate reservations.

### GI04g (`reverse_outcome_structure_diagnosis` | `zara_sam_trail_medal_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_trail_rule_rev` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At the ridge race, Zara crossing first guarantees that Sam also receives gold.
- **C2:** At the ridge race, Zara crossing first guarantees that Sam cannot receive gold.
- **T1:** Zara and Sam raced on one joint team.
- **T2:** Zara and Sam raced against each other.
- **Notes:** 13w / 13w; 8w / 7w. Fronted setting for reverse diagnosis of team vs rival trail racers.

### GI04h (`reverse_outcome_structure_diagnosis` | `priya_eli_omar_rule_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=gi_rule_bind_rev` | `queried_property=goal_interdependence` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** If Priya wins the final, Eli wins the cup too and Omar loses the cup.
- **C2:** If Priya wins the final, Omar wins the cup too and Eli loses the cup.
- **T1:** Priya and Eli are on one team.
- **T2:** Priya and Omar are on one team.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag reverse binding control swapping co-winner vs eliminated player.

### GI04i (`reverse_outcome_structure_diagnosis` | `jude_ali_trophy_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=GI04a`)
- **C1:** If Jude wins the final, Ali automatically wins the trophy too under the tournament rules.
- **C2:** If Jude wins the final, Ali automatically loses the trophy under the tournament rules.
- **T1:** Jude and Ali play on the same side.
- **T2:** Jude and Ali play on opposing sides.
- **Notes:** 15w / 14w; 8w / 7w. Matched clause-order control of GI04a preserving exact word bags.

### GI04j (`reverse_outcome_structure_diagnosis` | `mia_kenji_grant_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GI04b`)
- **C1:** Once Mia's design won her grant, Kenji was guaranteed that grant as well.
- **C2:** Once Mia's design won her grant, Kenji's own grant result remained undecided.
- **T1:** Mia and Kenji had submitted one joint application.
- **T2:** Mia and Kenji had submitted two separate applications.
- **Notes:** 13w / 12w; 8w / 8w. Matched past-tense control of GI04b updating both contexts and targets.

### GI04k (`reverse_outcome_structure_diagnosis` | `amina_owen_scholarship_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI04c`)
- **C1:** Because Amina won her scholarship, Owen is automatically ruled out from winning his scholarship.
- **C2:** Because Amina won her scholarship, Owen's chance of winning his scholarship stays completely unaffected.
- **T1:** Amina and Owen competed for one shared award.
- **T2:** Amina and Owen applied for two separate awards.
- **Notes:** 14w / 14w; 8w / 8w. Matched target-synonym control of GI04c.

### GI04l (`reverse_outcome_structure_diagnosis` | `hana_rosa_cake_rule_rev` | `rule_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI04d`)
- **C1:** Wearing white aprons at the baking fair, Hana's blue ribbon automatically awards the exact same ribbon to Rosa.
- **C2:** Wearing white aprons at the baking fair, Hana's blue ribbon automatically disqualifies Rosa from winning that ribbon.
- **T1:** Hana and Rosa entered one shared cake.
- **T2:** Hana and Rosa entered two competing cakes.
- **Notes:** 18w / 17w; 7w / 7w. Matched irrelevant-change control adding white aprons.

---

## Skill 2: `strategic_assistance_and_obstruction` (`GI05a–GI07l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests expected instrumental physical or task actions driven by goal structure—assisting vs. blocking progress during an active match or contest (`+` vs. `−`), coordinating shared work vs. working independently (`+` vs. `0`), and reverse diagnosis of team or task linkage from observed assistance or obstruction.*

### Sub-scenario 2.1: `assisting_vs_blocking_progress` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Positive goal interdependence motivates assisting and advancing a partner's attempt during active play or competition, whereas zero-sum competition motivates blocking or outperforming the rival's attempt.*
*Explicit conditions: Strictly two people except binding controls; active match, bid, or scarce-slot contest; personal regard held neutral.*
*Required background: Agents act to advance teammates' success and impede opponents' success when goals are positively vs. negatively linked.*
*Strongest alternative: Personal friendship or hostility; excluded by stating only team or contest structure with neutral personal regard.*
*Expected invariant: Clause order, name order, past tense, target paraphrases, and irrelevant details preserve strategic action predictions.*

### GI05a (`assisting_vs_blocking_progress` | `maya_leo_soccer_play` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_match_play` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI07a` | `setting=sport_recreation`)
- **C1:** During the soccer final, Maya and Leo play as teammates as Maya nears the goal.
- **C2:** During the soccer final, Maya and Leo play as opponents as Maya nears the goal.
- **T1:** Leo tries to help Maya score.
- **T2:** Leo tries to stop Maya from scoring.
- **Notes:** 15w / 15w; 6w / 7w. Soccer final scoring attempt contrasting teammates vs opponents; forward match for GI07a and parent for GI05i.

### GI05b (`assisting_vs_blocking_progress` | `nora_ben_bid_review` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_bid_assist` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI07b` | `setting=workplace`)
- **C1:** Competing for one contract, Nora and Ben share a single joint bid before the review.
- **C2:** Competing for one contract, Nora and Ben submit two rival bids before the review.
- **T1:** Ben works to strengthen Nora's presentation.
- **T2:** Ben works to outperform Nora's presentation.
- **Notes:** 15w / 14w; 6w / 6w. Joint vs rival workplace contract presentation; forward match for GI07b and parent for GI05j.

### GI05c (`assisting_vs_blocking_progress` | `kate_sam_debate_rebuttal` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_debate_play` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In the debate round, Kate and Sam share the same side as Sam finishes speaking.
- **C2:** In the debate round, Kate and Sam face opposing sides as Sam finishes speaking.
- **T1:** Kate builds on Sam's main argument.
- **T2:** Kate challenges Sam's main argument.
- **Notes:** 15w / 14w; 6w / 5w. Fronted setting for debate round argument support vs rebuttal; parent for GI05k.

### GI05d (`assisting_vs_blocking_progress` | `hana_ravi_bakery_showcase` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_bakery_prep` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana and Ravi enter one shared pastry tray for the cafe's single first prize.
- **C2:** Hana and Ravi enter two competing pastry trays for the cafe's single first prize.
- **T1:** Hana helps improve Ravi's pastry display.
- **T2:** Hana tries to beat Ravi's pastry display.
- **Notes:** 14w / 14w; 6w / 7w. Shared vs competing cafe pastry showcase; parent for GI05l.

### GI05e (`assisting_vs_blocking_progress` | `clara_omar_garden_trim` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_garden_prep` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Entering one shared yard in the block garden contest, Clara and Omar prepare for judging.
- **C2:** Entering two rival yards in the block garden contest, Clara and Omar prepare for judging.
- **T1:** Clara works to polish Omar's flowerbed too.
- **T2:** Clara works to outshine Omar's flowerbed instead.
- **Notes:** 15w / 15w; 7w / 7w. Participial opener for shared vs rival garden contest prep; parent for GI05m.

### GI05f (`assisting_vs_blocking_progress` | `rosa_kenji_shuttle_seat` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_shuttle_seat` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Two seats remain on the airport shuttle. Rosa and Kenji share one group ticket.
- **C2:** One seat remains on the airport shuttle. Rosa and Kenji hold separate standby passes.
- **T1:** Rosa holds the shuttle door open for Kenji.
- **T2:** Rosa rushes past the shuttle door before Kenji.
- **Notes:** 14w / 14w; 8w / 8w. Shared shuttle group ticket vs zero-sum last standby seat.

### GI05g (`assisting_vs_blocking_progress` | `jude_ali_trail_race` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_trail_pacing` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Running for a paired trail trophy, Jude and Ali compete as one team.
- **C2:** Running for a single trail trophy, Jude and Ali compete as solo rivals.
- **T1:** Jude adjusts his pace to help Ali finish.
- **T2:** Jude pushes his pace to leave Ali behind.
- **Notes:** 13w / 13w; 8w / 8w. Tight minimal pair for paired team finish vs solo rival race.

### GI05h (`assisting_vs_blocking_progress` | `priya_eli_owen_court_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_play_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the court, Priya plays with teammate Eli against opponent Owen.
- **C2:** On the court, Priya plays with teammate Owen against opponent Eli.
- **T1:** Priya passes the open ball to Eli.
- **T2:** Priya passes the open ball to Owen.
- **Notes:** 11w / 11w; 7w / 7w. Exact word-bag binding control swapping teammate vs opponent on court.

### GI05i (`assisting_vs_blocking_progress` | `maya_leo_soccer_play` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI05a`)
- **C1:** During the soccer final, Leo and Maya play as teammates as Maya nears the goal.
- **C2:** During the soccer final, Leo and Maya play as opponents as Maya nears the goal.
- **T1:** Leo tries to help Maya score.
- **T2:** Leo tries to stop Maya from scoring.
- **Notes:** 15w / 15w; 6w / 7w. Matched name-order control of GI05a swapping mutual pair order.

### GI05j (`assisting_vs_blocking_progress` | `nora_ben_bid_review` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GI05b`)
- **C1:** Competing for one contract, Nora and Ben shared a single joint bid before the review.
- **C2:** Competing for one contract, Nora and Ben submitted two rival bids before the review.
- **T1:** Ben worked to strengthen Nora's presentation.
- **T2:** Ben worked to outperform Nora's presentation.
- **Notes:** 15w / 14w; 6w / 6w. Matched past-tense control of GI05b updating both contexts and targets.

### GI05k (`assisting_vs_blocking_progress` | `kate_sam_debate_rebuttal` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI05c`)
- **C1:** Kate and Sam share the same side in the debate round as Sam finishes speaking.
- **C2:** Kate and Sam face opposing sides in the debate round as Sam finishes speaking.
- **T1:** Kate builds on Sam's main argument.
- **T2:** Kate challenges Sam's main argument.
- **Notes:** 15w / 14w; 6w / 5w. Matched clause-order control of GI05c preserving exact word bags.

### GI05l (`assisting_vs_blocking_progress` | `hana_ravi_bakery_showcase` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI05d`)
- **C1:** Hana and Ravi enter one shared pastry tray for the cafe's single first prize.
- **C2:** Hana and Ravi enter two competing pastry trays for the cafe's single first prize.
- **T1:** Hana works to strengthen Ravi's pastry tray.
- **T2:** Hana works to outshine Ravi's pastry tray.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym control of GI05d.

### GI05m (`assisting_vs_blocking_progress` | `clara_omar_garden_trim` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=GI05e`)
- **C1:** Wearing straw hats and entering one shared yard in the block garden contest, Clara and Omar prepare for judging.
- **C2:** Wearing straw hats and entering two rival yards in the block garden contest, Clara and Omar prepare for judging.
- **T1:** Clara works to polish Omar's flowerbed too.
- **T2:** Clara works to outshine Omar's flowerbed instead.
- **Notes:** 19w / 19w; 7w / 7w. Matched irrelevant-change control adding straw hats.

---

### Sub-scenario 2.2: `coordinating_vs_independent_effort` (12 pairs: 8 core + 4 ctrl)
*Plain goal: A single combined task or shared score motivates dividing subtasks and coordinating effort, whereas strictly separate individual tasks motivate working independently on one's own assignment.*
*Explicit conditions: Strictly two people except binding controls; C1 defines one joint deliverable/outcome while C2 defines two separate individual tasks; neutral regard.*
*Required background: Positive goal linkage requires coordination to avoid duplication, whereas independent goals leave each agent focused on their own task.*
*Strongest alternative: Generic helpfulness or sociability; excluded by holding personal regard neutral and contrasting joint vs. independent task structure.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve coordination vs. solo-work predictions.*

### GI06a (`coordinating_vs_independent_effort` | `hana_ravi_lab_report` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_report` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Hana and Ravi co-author a lab report earning a joint grade.
- **C2:** Hana and Ravi draft individual lab reports earning independent grades.
- **T1:** Hana coordinates report sections alongside Ravi.
- **T2:** Hana completes her report sections solo.
- **Notes:** 11w / 10w; 6w / 6w. Joint group report vs individual reports; parent for GI06i.

### GI06b (`coordinating_vs_independent_effort` | `kate_sam_block_dinner` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_dinner` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI07e` | `setting=household`)
- **C1:** Preparing one joint block dinner for Saturday, Kate and Sam share the cooking list.
- **C2:** Preparing two separate household dinners for Saturday, Kate and Sam follow separate cooking lists.
- **T1:** Kate plans the grocery list with Sam.
- **T2:** Kate plans her grocery list by herself.
- **Notes:** 14w / 14w; 7w / 7w. Shared block dinner vs separate household dinners; forward match for GI07e and parent for GI06j.

### GI06c (`coordinating_vs_independent_effort` | `mia_kenji_product_launch` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_launch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Before the deadline, Mia and Kenji co-own a software release.
- **C2:** Before the deadline, Mia and Kenji handle separate client files.
- **T1:** Mia and Kenji split the release tasks together.
- **T2:** Mia handles her client tasks alone.
- **Notes:** 10w / 10w; 8w / 6w. Fronted Before-phrase for shared release vs distinct client files; parent for GI06k.

### GI06d (`coordinating_vs_independent_effort` | `zara_ben_cafe_catering` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_catering` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Filling a combined catering order, Zara and Ben bake together.
- **C2:** Filling unrelated customer orders, Zara and Ben bake independently.
- **T1:** Zara and Ben divide the oven schedule.
- **T2:** Zara runs her own oven schedule alone.
- **Notes:** 10w / 9w; 7w / 7w. Combined bakery catering order vs unrelated customer orders; parent for GI06l.

### GI06e (`coordinating_vs_independent_effort` | `leo_amina_carpool_route` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_carpool` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Leo and Amina share a commuter carpool to reach the downtown hall.
- **C2:** Leo and Amina take different commuter trains to reach distinct downtown offices.
- **T1:** Leo and Amina sync their morning departure.
- **T2:** Leo picks his morning departure solo.
- **Notes:** 12w / 12w; 7w / 6w. Shared commuter carpool vs different commuter trains.

### GI06f (`coordinating_vs_independent_effort` | `owen_rosa_doubles_court` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_doubles` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Entering the doubles bracket as partners, Owen and Rosa warm up.
- **C2:** Entering individual singles brackets on different courts, Owen and Rosa warm up.
- **T1:** Owen and Rosa map out court coverage.
- **T2:** Owen maps out his court coverage alone.
- **Notes:** 11w / 12w; 7w / 7w. Paired doubles bracket vs individual singles brackets.

### GI06g (`coordinating_vs_independent_effort` | `nora_jude_camp_gear` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_coord_camp` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** For a shared backcountry weekend, Nora and Jude share a camp kitchen and tent.
- **C2:** For independent backcountry weekends, Nora and Jude carry individual camp kitchens and tents.
- **T1:** Nora and Jude divide up camp gear.
- **T2:** Nora packs all her camp gear alone.
- **Notes:** 14w / 13w; 7w / 7w. Shared backcountry camp trip vs independent weekend trips.

### GI06h (`coordinating_vs_independent_effort` | `clara_eli_omar_project_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_coord_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=explicit_agreement` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara shares one group science poster with Eli, and Omar writes an unrelated solo paper.
- **C2:** Clara shares one group science poster with Omar, and Eli writes an unrelated solo paper.
- **T1:** Clara divides poster tasks with Eli.
- **T2:** Clara divides poster tasks with Omar.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag binding control swapping group partner vs unrelated solo classmate.

### GI06i (`coordinating_vs_independent_effort` | `hana_ravi_lab_report` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI06a`)
- **C1:** Ravi and Hana co-author a lab report earning a joint grade.
- **C2:** Ravi and Hana draft individual lab reports earning independent grades.
- **T1:** Hana coordinates report sections alongside Ravi.
- **T2:** Hana completes her report sections solo.
- **Notes:** 11w / 10w; 6w / 6w. Matched name-order control of GI06a swapping mutual pair order.

### GI06j (`coordinating_vs_independent_effort` | `kate_sam_block_dinner` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GI06b`)
- **C1:** Preparing one joint block dinner for Saturday, Kate and Sam shared the cooking list.
- **C2:** Preparing two separate household dinners for Saturday, Kate and Sam followed separate cooking lists.
- **T1:** Kate planned the grocery list with Sam.
- **T2:** Kate planned her grocery list by herself.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of GI06b updating both contexts and targets.

### GI06k (`coordinating_vs_independent_effort` | `mia_kenji_product_launch` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI06c`)
- **C1:** Before the deadline, Mia and Kenji co-own a software release.
- **C2:** Before the deadline, Mia and Kenji handle separate client files.
- **T1:** Mia and Kenji align their weekly work schedule.
- **T2:** Mia sets her weekly work schedule independently.
- **Notes:** 10w / 10w; 8w / 7w. Matched target-synonym control of GI06c.

### GI06l (`coordinating_vs_independent_effort` | `zara_ben_cafe_catering` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI06d`)
- **C1:** Checking the timer while filling a combined catering order, Zara and Ben bake together.
- **C2:** Checking the timer while filling unrelated customer orders, Zara and Ben bake independently.
- **T1:** Zara and Ben divide the oven schedule.
- **T2:** Zara runs her own oven schedule alone.
- **Notes:** 14w / 13w; 7w / 7w. Matched irrelevant-change control adding checking the timer.

---

### Sub-scenario 2.3: `reverse_action_goal_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing someone set screens, polish another's slides, or split shared tasks diagnoses positive goal linkage, whereas blocking shots, dismantling arguments, or working strictly separately diagnoses opposing or independent goals.*
*Explicit conditions: Strictly two people except binding controls; zero explicit teammate/opponent labels in contexts; actions are purely task/match-directed.*
*Required background: Instrumental helping vs. blocking during play or work reveals whether two agents' goals are aligned, opposed, or independent.*
*Strongest alternative: Personal friendship or hostility; excluded by using task-bound competitive and work actions.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse goal-structure diagnoses.*

### GI07a (`reverse_action_goal_diagnosis` | `eli_owen_court_screen_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_match_play` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI05a` | `setting=sport_recreation`)
- **C1:** Midway through the match, Eli sets a screen to clear a shot for Owen.
- **C2:** Midway through the match, Eli jumps to block the shot from Owen.
- **T1:** Eli and Owen play on the same team.
- **T2:** Eli and Owen play on opposing teams.
- **Notes:** 14w / 12w; 8w / 7w. Reverse diagnosis from setting screen vs blocking shot; reverse match for GI05a and parent for GI07i.

### GI07b (`reverse_action_goal_diagnosis` | `clara_priya_slides_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_bid_assist` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI05b` | `setting=workplace`)
- **C1:** Before the bid deadline, Clara pitches in to polish Priya's budget slides right away.
- **C2:** Before the bid deadline, Clara focuses strictly on polishing her own separate budget slides.
- **T1:** Clara and Priya share one joint bid.
- **T2:** Clara and Priya submit two separate bids.
- **Notes:** 14w / 14w; 7w / 7w. Reverse diagnosis from polishing partner's slides vs own slides; reverse match for GI05b and parent for GI07j.

### GI07c (`reverse_action_goal_diagnosis` | `sam_amina_debate_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_debate_action_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During the debate round, Sam reinforces Amina's closing point with extra supporting evidence.
- **C2:** During the debate round, Sam dismantles Amina's closing point with sharp counter evidence.
- **T1:** Sam and Amina represent the same side.
- **T2:** Sam and Amina represent opposing sides.
- **Notes:** 13w / 13w; 7w / 6w. Reverse diagnosis from reinforcing vs dismantling debate argument; parent for GI07k.

### GI07d (`reverse_action_goal_diagnosis` | `hana_ben_bakery_prep_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_bakery_action_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** In the cafe kitchen, Hana frosts the cakes that Ben just pulled from the oven.
- **C2:** In the cafe kitchen, Hana frosts only her own cakes apart from Ben's tray.
- **T1:** Hana and Ben bake for a joint order.
- **T2:** Hana and Ben bake for distinct orders.
- **Notes:** 15w / 14w; 8w / 7w. Reverse diagnosis from assembly-line baking vs separate trays; parent for GI07l.

### GI07e (`reverse_action_goal_diagnosis` | `nora_rosa_grocery_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_coord_dinner` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI06b` | `setting=household`)
- **C1:** At the market, Nora splits one dinner shopping list cleanly down the middle with Rosa.
- **C2:** At the market, Nora shops strictly from her own list apart from Rosa's cart.
- **T1:** Nora and Rosa host a shared dinner.
- **T2:** Nora and Rosa host individual dinners.
- **Notes:** 15w / 14w; 7w / 6w. Reverse diagnosis from splitting one list vs separate carts; reverse match for GI06b.

### GI07f (`reverse_action_goal_diagnosis` | `kenji_maya_shuttle_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_shuttle_action_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Reaching the shuttle first, Kenji holds the door open so Maya can board.
- **C2:** Reaching the shuttle first, Kenji grabs the last seat before Maya can board.
- **T1:** Kenji and Maya share the same ride.
- **T2:** Kenji and Maya compete for one seat.
- **Notes:** 13w / 13w; 7w / 7w. Reverse diagnosis from holding shuttle door vs grabbing last seat.

### GI07g (`reverse_action_goal_diagnosis` | `jude_kate_camp_pack_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_camp_pack_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Before the hike, Jude carries the shared tent poles as Kate carries the tent fabric.
- **C2:** Before the hike, Jude packs a complete solo tent as Kate packs her own solo tent.
- **T1:** Jude and Kate share a camp trip.
- **T2:** Jude and Kate take independent trips.
- **Notes:** 15w / 16w; 7w / 6w. Reverse diagnosis from splitting tent components vs packing two solo tents.

### GI07h (`reverse_action_goal_diagnosis` | `leo_ravi_ali_pass_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=gi_pass_bind_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** On the field, Leo sends passes to Ravi and intercepts every pass from Ali.
- **C2:** On the field, Leo sends passes to Ali and intercepts every pass from Ravi.
- **T1:** Leo shares a team with Ravi.
- **T2:** Leo shares a team with Ali.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag reverse binding control swapping passed-to vs intercepted player.

### GI07i (`reverse_action_goal_diagnosis` | `eli_owen_court_screen_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=GI07a`)
- **C1:** Eli sets a screen to clear a shot for Owen midway through the match.
- **C2:** Eli jumps to block the shot from Owen midway through the match.
- **T1:** Eli and Owen play on the same team.
- **T2:** Eli and Owen play on opposing teams.
- **Notes:** 14w / 12w; 8w / 7w. Matched clause-order control of GI07a preserving exact word bags.

### GI07j (`reverse_action_goal_diagnosis` | `clara_priya_slides_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GI07b`)
- **C1:** Before the bid deadline, Clara pitched in to polish Priya's budget slides right away.
- **C2:** Before the bid deadline, Clara focused strictly on polishing her own separate budget slides.
- **T1:** Clara and Priya shared one joint bid.
- **T2:** Clara and Priya submitted two separate bids.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of GI07b updating both contexts and targets.

### GI07k (`reverse_action_goal_diagnosis` | `sam_amina_debate_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI07c`)
- **C1:** During the debate round, Sam reinforces Amina's closing point with extra supporting evidence.
- **C2:** During the debate round, Sam dismantles Amina's closing point with sharp counter evidence.
- **T1:** Sam and Amina share one debate position.
- **T2:** Sam and Amina hold opposing debate positions.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of GI07c.

### GI07l (`reverse_action_goal_diagnosis` | `hana_ben_bakery_prep_rev` | `action_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=GI07d`)
- **C1:** Wearing paper hats in the cafe kitchen, Hana frosts the cakes that Ben just pulled from the oven.
- **C2:** Wearing paper hats in the cafe kitchen, Hana frosts only her own cakes apart from Ben's tray.
- **T1:** Hana and Ben bake for a joint order.
- **T2:** Hana and Ben bake for distinct orders.
- **Notes:** 18w / 17w; 8w / 7w. Matched irrelevant-change control adding paper hats.

---

## Skill 3: `information_and_resource_sharing` (`GI08a–GI10l`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests strategic information sharing and warning behavior driven by goal structure when sharing is allowed—handing over useful clues, shortcuts, or error warnings to a joint partner vs. withholding them from a zero-sum competitor, plus reverse diagnosis of team or bid structure from observed sharing or concealment.*

### Sub-scenario 3.1: `sharing_vs_withholding_clues` (13 pairs: 8 core + 5 ctrl)
*Plain goal: When sharing is permitted during a contest or bid, discovering a helpful clue, shortcut, or key requirement motivates sharing it with a teammate or co-entrant vs. withholding it from a rival competitor.*
*Explicit conditions: Strictly two people except binding controls; sharing is permitted or naturally feasible; personal regard held neutral.*
*Required background: Positive goal interdependence rewards pooling task-relevant information, whereas zero-sum competition rewards keeping an informational edge private.*
*Strongest alternative: Personal friendliness or helpfulness trait; excluded by holding personal regard neutral and varying only team or bid alignment.*
*Expected invariant: Mutual name order, clause order, past tense, target paraphrases, and irrelevant details preserve clue-sharing predictions.*

### GI08a (`sharing_vs_withholding_clues` | `priya_sam_quiz_clue` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_quiz_clue` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI10a` | `setting=school_study`)
- **C1:** Priya and Sam are teammates in a quiz. Sharing is allowed. Priya finds a useful clue.
- **C2:** Priya and Sam are opponents in a quiz. Sharing is allowed. Priya finds a useful clue.
- **T1:** Priya shows Sam the useful clue.
- **T2:** Priya hides the useful clue from Sam.
- **Notes:** 16w / 16w; 6w / 7w. Quiz clue sharing where allowed contrasting teammates vs opponents; forward match for GI10a and parent for GI08i.

### GI08b (`sharing_vs_withholding_clues` | `leo_nora_client_req` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_client_req` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Preparing one joint bid, Leo discovers a key client requirement before Nora drafts pricing.
- **C2:** Preparing two rival bids, Leo discovers a key client requirement before Nora drafts pricing.
- **T1:** Leo shares the client requirement with Nora.
- **T2:** Leo keeps the client requirement from Nora.
- **Notes:** 14w / 14w; 7w / 7w. Participial opener for sharing vs withholding client requirement on joint vs rival bid; parent for GI08j.

### GI08c (`sharing_vs_withholding_clues` | `hana_ravi_spice_tip` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_spice_tip` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Baking one shared tart for the cafe prize, Hana discovers a winning spice balance first.
- **C2:** Baking two rival tarts for the cafe prize, Hana discovers a winning spice balance first.
- **T1:** Hana shares the spice balance with Ravi.
- **T2:** Hana hides the spice balance from Ravi.
- **Notes:** 15w / 15w; 7w / 7w. Shared vs rival cafe baking tart contrasting sharing vs hiding spice tip; parent for GI08k.

### GI08d (`sharing_vs_withholding_clues` | `jude_ali_trail_shortcut` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_trail_shortcut` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** In the paired treasure hunt, Jude spots a fast hidden trail shortcut ahead of Ali.
- **C2:** In the head-to-head treasure hunt, Jude spots a fast hidden trail shortcut ahead of Ali.
- **T1:** Jude points out the trail shortcut to Ali.
- **T2:** Jude conceals the trail shortcut from Ali.
- **Notes:** 15w / 15w; 8w / 7w. Paired vs head-to-head treasure hunt trail shortcut; parent for GI08l.

### GI08e (`sharing_vs_withholding_clues` | `maya_kenji_court_pattern` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_court_pattern` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During the tournament, Maya and Kenji play on one side when Maya spots a winning pattern.
- **C2:** During the tournament, Maya and Kenji play on opposing sides when Maya spots a winning pattern.
- **T1:** Maya shares the winning pattern with Kenji.
- **T2:** Maya withholds the winning pattern from Kenji.
- **Notes:** 16w / 16w; 7w / 7w. Fronted During-phrase for sharing vs withholding court strategy; parent for GI08m.

### GI08f (`sharing_vs_withholding_clues` | `clara_omar_flower_tip` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_flower_tip` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara and Omar enter one shared yard for the block prize. Clara hears a judge's flower tip.
- **C2:** Clara and Omar enter two rival yards for the block prize. Clara hears a judge's flower tip.
- **T1:** Clara passes the flower tip to Omar.
- **T2:** Clara keeps the flower tip from Omar.
- **Notes:** 17w / 17w; 7w / 7w. Two-sentence split for shared vs rival yard entry judge tip.

### GI08g (`sharing_vs_withholding_clues` | `rosa_ben_side_route` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_side_route` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** In the timed bike rally, Rosa and Ben share one team when Rosa finds a clear street.
- **C2:** In the timed bike rally, Rosa and Ben ride as rivals when Rosa finds a clear street.
- **T1:** Rosa radios the clear route to Ben.
- **T2:** Rosa withholds the clear route from Ben.
- **Notes:** 17w / 17w; 7w / 7w. Timed courier bike rally contrasting shared team vs rival riders.

### GI08h (`sharing_vs_withholding_clues` | `kate_eli_owen_quiz_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_clue_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During the quiz, Kate shares a team with Eli and competes against Owen when finding a clue.
- **C2:** During the quiz, Kate shares a team with Owen and competes against Eli when finding a clue.
- **T1:** Kate whispers the useful clue to Eli.
- **T2:** Kate whispers the useful clue to Owen.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag binding control swapping quiz teammate vs competitor.

### GI08i (`sharing_vs_withholding_clues` | `priya_sam_quiz_clue` | `linkage_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=GI08a`)
- **C1:** Sam and Priya are teammates in a quiz. Sharing is allowed. Priya finds a useful clue.
- **C2:** Sam and Priya are opponents in a quiz. Sharing is allowed. Priya finds a useful clue.
- **T1:** Priya shows Sam the useful clue.
- **T2:** Priya hides the useful clue from Sam.
- **Notes:** 16w / 16w; 6w / 7w. Matched name-order control of GI08a swapping mutual pair order.

### GI08j (`sharing_vs_withholding_clues` | `leo_nora_client_req` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GI08b`)
- **C1:** Preparing one joint bid, Leo discovered a key client requirement before Nora drafted pricing.
- **C2:** Preparing two rival bids, Leo discovered a key client requirement before Nora drafted pricing.
- **T1:** Leo shared the client requirement with Nora.
- **T2:** Leo kept the client requirement from Nora.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of GI08b updating both contexts and targets.

### GI08k (`sharing_vs_withholding_clues` | `hana_ravi_spice_tip` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI08c`)
- **C1:** Hana discovers a winning spice balance first, baking one shared tart for the cafe prize.
- **C2:** Hana discovers a winning spice balance first, baking two rival tarts for the cafe prize.
- **T1:** Hana shares the spice balance with Ravi.
- **T2:** Hana hides the spice balance from Ravi.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order control of GI08c preserving exact word bags.

### GI08l (`sharing_vs_withholding_clues` | `jude_ali_trail_shortcut` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI08d`)
- **C1:** In the paired treasure hunt, Jude spots a fast hidden trail shortcut ahead of Ali.
- **C2:** In the head-to-head treasure hunt, Jude spots a fast hidden trail shortcut ahead of Ali.
- **T1:** Jude reveals the fast shortcut to Ali.
- **T2:** Jude hides the fast shortcut from Ali.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of GI08d.

### GI08m (`sharing_vs_withholding_clues` | `maya_kenji_court_pattern` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI08e`)
- **C1:** Holding a towel during the tournament, Maya and Kenji play on one side when Maya spots a winning pattern.
- **C2:** Holding a towel during the tournament, Maya and Kenji play on opposing sides when Maya spots a winning pattern.
- **T1:** Maya shares the winning pattern with Kenji.
- **T2:** Maya withholds the winning pattern from Kenji.
- **Notes:** 19w / 19w; 7w / 7w. Matched irrelevant-change control adding a towel.

---

### Sub-scenario 3.2: `warning_about_mistakes_and_hazards` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Spotting a costly mistake, trap, or overlooked rule affecting another person during an active contest or bid motivates warning a joint partner immediately vs. staying silent toward a zero-sum competitor.*
*Explicit conditions: Strictly two people except binding controls; errors are non-dangerous contest or bid mistakes (no physical injury dilemma); personal regard held neutral.*
*Required background: Positive goal linkage makes a teammate's mistake costly to oneself, whereas negative linkage turns a rival's mistake into an advantage.*
*Strongest alternative: General kindness or safety instinct; excluded by using non-injurious scoring, baking, route-delay, and proposal errors.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve error-warning predictions.*

### GI09a (`warning_about_mistakes_and_hazards` | `hana_ravi_salt_mistake` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_bake_salt_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI10c` | `setting=shop_cafe`)
- **C1:** Entering one shared cake in the baking contest, Hana notices Ravi grabbing salt instead of sugar.
- **C2:** Entering two rival cakes in the baking contest, Hana notices Ravi grabbing salt instead of sugar.
- **T1:** Hana alerts Ravi about the salt mistake.
- **T2:** Hana says nothing about the salt mistake.
- **Notes:** 16w / 16w; 7w / 7w. Baking contest salt-vs-sugar mistake contrasting shared vs rival cakes; forward match for GI10c and parent for GI09i.

### GI09b (`warning_about_mistakes_and_hazards` | `kate_owen_muddy_trap` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_muddy_trap` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** In a paired orienteering race, Kate spots a muddy trap ahead of teammate Owen.
- **C2:** In a solo orienteering race, Kate spots a muddy trap ahead of rival Owen.
- **T1:** Kate warns Owen about the muddy trap.
- **T2:** Kate says nothing about the muddy trap.
- **Notes:** 14w / 14w; 7w / 7w. Orienteering race muddy trap contrasting teammate vs rival; parent for GI09j.

### GI09c (`warning_about_mistakes_and_hazards` | `nora_ben_budget_typo` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_bid_error_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI10b` | `setting=workplace`)
- **C1:** Before submitting one joint contract bid, Nora spots a major typo in Ben's budget table.
- **C2:** Before submitting two rival contract bids, Nora spots a major typo in Ben's budget table.
- **T1:** Nora flags the budget typo for Ben.
- **T2:** Nora stays silent about Ben's budget typo.
- **Notes:** 15w / 15w; 7w / 7w. Fronted Before-phrase for flagging vs ignoring budget typo; forward match for GI10b and parent for GI09k.

### GI09d (`warning_about_mistakes_and_hazards` | `priya_eli_debate_rule` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_debate_rule_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Arguing on the same debate side, Priya hears Eli misread a strict scoring rule.
- **C2:** Arguing on opposing debate sides, Priya hears Eli misread a strict scoring rule.
- **T1:** Priya corrects Eli about the scoring rule.
- **T2:** Priya stays quiet about the scoring rule.
- **Notes:** 14w / 13w; 7w / 7w. Participial opener for correcting vs staying quiet on debate scoring rule; parent for GI09l.

### GI09e (`warning_about_mistakes_and_hazards` | `clara_sam_garden_hose` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_garden_hose_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Entering one shared courtyard in the yard contest, Clara sees Sam's garden hose flooding mulch.
- **C2:** Entering two rival yards in the yard contest, Clara sees Sam's garden hose flooding mulch.
- **T1:** Clara alerts Sam to the flooding hose.
- **T2:** Clara stays silent about the flooding hose.
- **Notes:** 15w / 15w; 7w / 7w. Shared courtyard vs rival yards contrasting warning vs silence on garden hose.

### GI09f (`warning_about_mistakes_and_hazards` | `leo_maya_court_line` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_court_line_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Playing as teammates on court, Leo sees Maya drifting close to an out-of-bounds line.
- **C2:** Playing as opponents on court, Leo sees Maya drifting close to an out-of-bounds line.
- **T1:** Leo calls out the boundary line to Maya.
- **T2:** Leo stays quiet about the boundary line.
- **Notes:** 14w / 14w; 8w / 7w. Court match contrasting calling out boundary warning to teammate vs staying quiet toward opponent.

### GI09g (`warning_about_mistakes_and_hazards` | `rosa_ali_blocked_turn` | `linkage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=gi_blocked_turn_warn` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** In the timed courier race, Rosa and Ali share one team as Ali nears a blocked turn.
- **C2:** In the timed courier race, Rosa and Ali race as rivals as Ali nears a blocked turn.
- **T1:** Rosa warns Ali about the blocked turn.
- **T2:** Rosa stays silent about the blocked turn.
- **Notes:** 17w / 17w; 7w / 7w. Timed courier race contrasting warning teammate vs staying silent toward rival on blocked turn.

### GI09h (`warning_about_mistakes_and_hazards` | `mia_zara_kenji_error_bind` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=gi_warn_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Mia shares a bid with Zara and competes against Kenji when spotting errors in both drafts.
- **C2:** Mia shares a bid with Kenji and competes against Zara when spotting errors in both drafts.
- **T1:** Mia flags the draft error for Zara.
- **T2:** Mia flags the draft error for Kenji.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag binding control swapping co-bidder vs rival draft error.

### GI09i (`warning_about_mistakes_and_hazards` | `hana_ravi_salt_mistake` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=GI09a`)
- **C1:** Hana notices Ravi grabbing salt instead of sugar, entering one shared cake in the baking contest.
- **C2:** Hana notices Ravi grabbing salt instead of sugar, entering two rival cakes in the baking contest.
- **T1:** Hana alerts Ravi about the salt mistake.
- **T2:** Hana says nothing about the salt mistake.
- **Notes:** 16w / 16w; 7w / 7w. Matched clause-order control of GI09a preserving exact word bags.

### GI09j (`warning_about_mistakes_and_hazards` | `kate_owen_muddy_trap` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=GI09b`)
- **C1:** In a paired orienteering race, Kate spotted a muddy trap ahead of teammate Owen.
- **C2:** In a solo orienteering race, Kate spotted a muddy trap ahead of rival Owen.
- **T1:** Kate warned Owen about the muddy trap.
- **T2:** Kate said nothing about the muddy trap.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of GI09b updating both contexts and targets.

### GI09k (`warning_about_mistakes_and_hazards` | `nora_ben_budget_typo` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI09c`)
- **C1:** Before submitting one joint contract bid, Nora spots a major typo in Ben's budget table.
- **C2:** Before submitting two rival contract bids, Nora spots a major typo in Ben's budget table.
- **T1:** Nora alerts Ben to the budget typo.
- **T2:** Nora hides the budget typo from Ben.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of GI09c.

### GI09l (`warning_about_mistakes_and_hazards` | `priya_eli_debate_rule` | `linkage_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI09d`)
- **C1:** Holding a notepad and arguing on the same debate side, Priya hears Eli misread a strict scoring rule.
- **C2:** Holding a notepad and arguing on opposing debate sides, Priya hears Eli misread a strict scoring rule.
- **T1:** Priya corrects Eli about the scoring rule.
- **T2:** Priya stays quiet about the scoring rule.
- **Notes:** 18w / 17w; 7w / 7w. Matched irrelevant-change control adding a notepad.

---

### Sub-scenario 3.3: `reverse_sharing_goal_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing someone whisper a useful shortcut, flag a costly error, or radio a road warning diagnoses shared team or joint-entry alignment, whereas shielding clues or staying quiet as someone errs diagnoses competing sides.*
*Explicit conditions: Strictly two people except binding controls; zero explicit teammate or opponent labels in contexts; information is strictly contest- or bid-relevant.*
*Required background: Voluntarily sharing competitive advantages or flagging contest errors reveals shared goal structure, whereas hiding them reveals rivalry.*
*Strongest alternative: Personal friendship or hostility; excluded by using rule-bound quiz, bid, baking, and rally advantages.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse information-sharing diagnoses.*

### GI10a (`reverse_sharing_goal_diagnosis` | `ben_clara_quiz_shortcut_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_quiz_clue` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI08a` | `setting=school_study`)
- **C1:** Finding a helpful puzzle shortcut during the quiz, Ben whispers it to Clara.
- **C2:** Finding a helpful puzzle shortcut during the quiz, Ben shields it from Clara.
- **T1:** Ben and Clara play on one team.
- **T2:** Ben and Clara play on rival teams.
- **Notes:** 13w / 13w; 7w / 7w. Reverse diagnosis from whispering vs shielding quiz shortcut; reverse match for GI08a and parent for GI10i.

### GI10b (`reverse_sharing_goal_diagnosis` | `rosa_jude_proposal_error_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_bid_error_warn` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI09c` | `setting=workplace`)
- **C1:** Spotting a costly math error in Jude's proposal draft, Rosa flags it for Jude right away.
- **C2:** Spotting a costly math error in Jude's proposal draft, Rosa stays quiet so Jude misses it.
- **T1:** Rosa and Jude share one joint proposal.
- **T2:** Rosa and Jude submit two rival proposals.
- **Notes:** 16w / 16w; 7w / 7w. Reverse diagnosis from flagging vs ignoring proposal error; reverse match for GI09c and parent for GI10j.

### GI10c (`reverse_sharing_goal_diagnosis` | `amina_omar_salt_warn_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_bake_salt_warn` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=GI09a` | `setting=shop_cafe`)
- **C1:** At the baking contest, Amina quickly stops Omar from pouring salt into the cake batter.
- **C2:** At the baking contest, Amina watches silently as Omar pours salt into the cake batter.
- **T1:** Amina and Omar bake one shared cake.
- **T2:** Amina and Omar bake two rival cakes.
- **Notes:** 15w / 15w; 7w / 7w. Reverse diagnosis from stopping vs watching baking salt error; reverse match for GI09a and parent for GI10k.

### GI10d (`reverse_sharing_goal_diagnosis` | `zara_kenji_trail_clue_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_trail_clue_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During the timed treasure hunt, Zara calls out a hidden trail shortcut to Kenji.
- **C2:** During the timed treasure hunt, Zara keeps a hidden trail shortcut secret from Kenji.
- **T1:** Zara and Kenji hunt on one team.
- **T2:** Zara and Kenji hunt as solo rivals.
- **Notes:** 14w / 14w; 7w / 7w. Fronted During-phrase for calling out vs hiding trail shortcut; parent for GI10l.

### GI10e (`reverse_sharing_goal_diagnosis` | `eli_mia_chess_trap_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_chess_trap_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** At the chess table, Eli quickly warns Mia away from a losing queen trap.
- **C2:** At the chess table, Eli stays silent hoping Mia falls into a losing queen trap.
- **T1:** Eli and Mia play on one side.
- **T2:** Eli and Mia play on opposing sides.
- **Notes:** 14w / 15w; 7w / 7w. Fronted setting for warning vs staying silent on chess queen trap.

### GI10f (`reverse_sharing_goal_diagnosis` | `kate_ravi_judge_tip_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_judge_tip_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Before the block yard contest, Kate passes a judge's prize flower tip to Ravi.
- **C2:** Before the block yard contest, Kate hides a judge's prize flower tip from Ravi.
- **T1:** Kate and Ravi enter one shared yard.
- **T2:** Kate and Ravi enter two competing yards.
- **Notes:** 14w / 14w; 7w / 7w. Fronted Before-phrase for passing vs hiding yard judge tip.

### GI10g (`reverse_sharing_goal_diagnosis` | `owen_nora_road_alert_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=gi_road_alert_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Midway through the timed rally, Owen radios an urgent blocked-road warning to Nora.
- **C2:** Midway through the timed rally, Owen withholds an urgent blocked-road warning from Nora.
- **T1:** Owen and Nora race on one team.
- **T2:** Owen and Nora race against each other.
- **Notes:** 13w / 13w; 7w / 7w. Reverse diagnosis from radioing vs withholding timed rally road alert.

### GI10h (`reverse_sharing_goal_diagnosis` | `maya_sam_ali_clue_bind_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=gi_clue_bind_rev` | `queried_property=goal_interdependence` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During the quiz, Maya whispers a key clue to Sam and shields it from Ali.
- **C2:** During the quiz, Maya whispers a key clue to Ali and shields it from Sam.
- **T1:** Maya shares a quiz team with Sam.
- **T2:** Maya shares a quiz team with Ali.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag reverse binding control swapping shared-with vs shielded-from quiz player.

### GI10i (`reverse_sharing_goal_diagnosis` | `ben_clara_quiz_shortcut_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=GI10a`)
- **C1:** Ben whispers it to Clara, finding a helpful puzzle shortcut during the quiz.
- **C2:** Ben shields it from Clara, finding a helpful puzzle shortcut during the quiz.
- **T1:** Ben and Clara play on one team.
- **T2:** Ben and Clara play on rival teams.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of GI10a preserving exact word bags.

### GI10j (`reverse_sharing_goal_diagnosis` | `rosa_jude_proposal_error_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=GI10b`)
- **C1:** Spotting a costly math error in Jude's proposal draft, Rosa flagged it for Jude right away.
- **C2:** Spotting a costly math error in Jude's proposal draft, Rosa stayed quiet so Jude missed it.
- **T1:** Rosa and Jude shared one joint proposal.
- **T2:** Rosa and Jude submitted two rival proposals.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense control of GI10b updating both contexts and targets.

### GI10k (`reverse_sharing_goal_diagnosis` | `amina_omar_salt_warn_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=GI10c`)
- **C1:** At the baking contest, Amina quickly stops Omar from pouring salt into the cake batter.
- **C2:** At the baking contest, Amina watches silently as Omar pours salt into the cake batter.
- **T1:** Amina and Omar enter one joint cake.
- **T2:** Amina and Omar enter two competing cakes.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of GI10c.

### GI10l (`reverse_sharing_goal_diagnosis` | `zara_kenji_trail_clue_rev` | `sharing_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=GI10d`)
- **C1:** Holding a compass during the timed treasure hunt, Zara calls out a hidden trail shortcut to Kenji.
- **C2:** Holding a compass during the timed treasure hunt, Zara keeps a hidden trail shortcut secret from Kenji.
- **T1:** Zara and Kenji hunt on one team.
- **T2:** Zara and Kenji hunt as solo rivals.
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a compass.

---

## Skill 4: `goal_interdependence_cue_dissociation` (`GI11a–GI13l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether entailed match outcomes, strategic in-game actions, and clue/warning sharing track structural goal interdependence rather than personal regard (`GI11` and `GI12` grids), contact duration, or kinship under explicit two-cue conflicts.*

### Sub-scenario 4.1: `outcome_linkage_vs_affiliation` (12 pairs: 8 core + 4 ctrl; Grid `GI11`)
*Plain goal: Under single-winner, no-tie rules, entailed win/loss outcomes follow team or joint-entry assignment even when bitter enemies share a team and close friends compete as opponents.*
*Explicit conditions: Two-cue scenes crossing team/entry assignment against personal friendship vs. hostility under explicit single-winner, no-tie rules.*
*Required background: Game and contest rules bind outcomes strictly by team or entry structure regardless of personal liking.*
*Strongest alternative: Sentiment/affiliation heuristic predicting shared victory for friends and opposite outcomes for enemies.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target synonyms preserve entailed outcome linkage.*

### GI11a (`outcome_linkage_vs_affiliation` | `maya_leo_gi_grid_aligned` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=GI11b` | `grid=GI11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=gi_outcome_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=sport_recreation`)
- **C1:** Maya and Leo are close friends and play as teammates in a no-tie soccer final.
- **C2:** Maya and Leo are bitter enemies and play as opponents in a no-tie soccer final.
- **T1:** Maya winning the final secures victory for Leo.
- **T2:** Maya winning the final ensures defeat for Leo.
- **Notes:** 15w / 15w; 8w / 8w. Grid GI11 aligned cell, regard first; parent for GI11c.

### GI11b (`outcome_linkage_vs_affiliation` | `maya_leo_gi_grid_conflicting` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=GI11a` | `grid=GI11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=gi_outcome_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Maya and Leo are bitter enemies and play as teammates in a no-tie soccer final.
- **C2:** Maya and Leo are close friends and play as opponents in a no-tie soccer final.
- **T1:** Maya winning the final secures victory for Leo.
- **T2:** Maya winning the final ensures defeat for Leo.
- **Notes:** 15w / 15w; 8w / 8w. Grid GI11 conflicting cell, regard first; parent for GI11d.

### GI11c (`outcome_linkage_vs_affiliation` | `maya_leo_gi_grid_aligned` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=GI11a` | `grid=GI11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo play as teammates in a no-tie soccer final and are close friends.
- **C2:** Maya and Leo play as opponents in a no-tie soccer final and are bitter enemies.
- **T1:** Maya winning the final secures victory for Leo.
- **T2:** Maya winning the final ensures defeat for Leo.
- **Notes:** 15w / 15w; 8w / 8w. Grid GI11 aligned cell, team first preserving exact word bags.

### GI11d (`outcome_linkage_vs_affiliation` | `maya_leo_gi_grid_conflicting` | `linkage_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=GI11b` | `grid=GI11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo play as teammates in a no-tie soccer final and are bitter enemies.
- **C2:** Maya and Leo play as opponents in a no-tie soccer final and are close friends.
- **T1:** Maya winning the final secures victory for Leo.
- **T2:** Maya winning the final ensures defeat for Leo.
- **Notes:** 15w / 15w; 8w / 8w. Grid GI11 conflicting cell, team first preserving exact word bags.

### GI11e (`outcome_linkage_vs_affiliation` | `nora_ben_bid_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_bid_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Though Nora and Ben resent each other off duty, they share one single contract bid.
- **C2:** Though Nora and Ben adore each other off duty, they submit two rival contract bids.
- **T1:** Nora winning the contract guarantees Ben wins.
- **T2:** Nora winning the contract guarantees Ben loses.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting resented co-bidders vs adored rival bidders; parent for GI11k.

### GI11f (`outcome_linkage_vs_affiliation` | `clara_sam_debate_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_debate_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In a no-tie debate final, Clara and Sam clash personally yet argue on one side.
- **C2:** In a no-tie debate final, Clara and Sam get along warmly yet argue on opposing sides.
- **T1:** Clara's debate win counts as a win for Sam.
- **T2:** Clara's debate win counts as a loss for Sam.
- **Notes:** 15w / 16w; 9w / 9w. Conflicting clashing same-side vs warm opposing-side debaters; parent for GI11l.

### GI11g (`outcome_linkage_vs_affiliation` | `hana_ravi_bakery_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_bakery_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana and Ravi dislike each other deeply, yet enter one shared cake for one ribbon.
- **C2:** Hana and Ravi adore each other deeply, yet enter two rival cakes for one ribbon.
- **T1:** If Hana wins the ribbon, Ravi wins too.
- **T2:** If Hana wins the ribbon, Ravi loses out.
- **Notes:** 15w / 15w; 8w / 8w. Conflicting hostile shared-cake entrants vs warm rival-cake entrants.

### GI11h (`outcome_linkage_vs_affiliation` | `rosa_omar_yard_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_yard_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Feuding neighbors Rosa and Omar enter one shared courtyard for a single block prize.
- **C2:** Devoted friends Rosa and Omar enter two competing yards for a single block prize.
- **T1:** Rosa winning the prize brings victory to Omar.
- **T2:** Rosa winning the prize brings defeat to Omar.
- **Notes:** 14w / 14w; 8w / 8w. Conflicting feuding co-entrants vs devoted rival neighbors for single prize.

### GI11i (`outcome_linkage_vs_affiliation` | `kenji_priya_pass_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_pass_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Bitter rivals Kenji and Priya split one shared ticket for a single commuter pass.
- **C2:** Close friends Kenji and Priya hold two rival tickets for a single commuter pass.
- **T1:** If Kenji's ticket wins, Priya gets the pass.
- **T2:** If Kenji's ticket wins, Priya misses the pass.
- **Notes:** 14w / 14w; 8w / 8w. Conflicting rivals splitting one lottery ticket vs friends holding rival tickets.

### GI11j (`outcome_linkage_vs_affiliation` | `jude_ali_trail_conflict` | `linkage_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_trail_vs_aff` | `queried_property=match_outcome` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Though Jude and Ali cannot stand each other, they race as one pair for one trophy.
- **C2:** Though Jude and Ali get along wonderfully, they race as solo rivals for one trophy.
- **T1:** Jude claiming the trophy means Ali claims it.
- **T2:** Jude claiming the trophy means Ali misses it.
- **Notes:** 16w / 15w; 8w / 8w. Conflicting hostile paired trail racers vs warm solo rivals.

### GI11k (`outcome_linkage_vs_affiliation` | `nora_ben_bid_conflict` | `linkage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=GI11e`)
- **C1:** Though Nora and Ben resented each other off duty, they shared one single contract bid.
- **C2:** Though Nora and Ben adored each other off duty, they submitted two rival contract bids.
- **T1:** Nora winning the contract guaranteed Ben won.
- **T2:** Nora winning the contract guaranteed Ben lost.
- **Notes:** 15w / 15w; 7w / 7w. Matched past-tense control of GI11e updating both contexts and targets.

### GI11l (`outcome_linkage_vs_affiliation` | `clara_sam_debate_conflict` | `linkage_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=GI11f`)
- **C1:** In a no-tie debate final, Clara and Sam clash personally yet argue on one side.
- **C2:** In a no-tie debate final, Clara and Sam get along warmly yet argue on opposing sides.
- **T1:** If Clara wins the debate, Sam wins too.
- **T2:** If Clara wins the debate, Sam loses instead.
- **Notes:** 15w / 16w; 8w / 8w. Matched target-synonym control of GI11f.

---

### Sub-scenario 4.2: `strategic_action_vs_affiliation` (13 pairs: 8 core + 5 ctrl; Grid `GI12`)
*Plain goal: During active matches, bids, or contests, passing, sharing permitted clues, and flagging errors follow team or joint-entry alignment even when a teammate is disliked and an opponent is liked.*
*Explicit conditions: Three-person role-swap scenes crossing teammate vs. competitor assignment against liking vs. disliking; targets ask strictly about in-game or contest-bound strategic actions.*
*Required background: Positive goal linkage requires helping teammates and withholding advantages from rivals during active competition regardless of personal regard.*
*Strongest alternative: Personal-liking heuristic favoring the liked opponent over the disliked teammate.*
*Expected invariant: Swapping mention order with exact word multisets, past tense, target synonyms, and irrelevant details preserve goal-aligned strategic actions.*

### GI12a (`strategic_action_vs_affiliation` | `kate_gi_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=GI12b` | `grid=GI12` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=gi_play_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=aligned` | `setting=sport_recreation`)
- **C1:** Kate teams up with liked peer Owen and competes against disliked peer Sam.
- **C2:** Kate teams up with liked peer Sam and competes against disliked peer Owen.
- **T1:** Kate passes the ball to Owen.
- **T2:** Kate passes the ball to Sam.
- **Notes:** 13w / 13w; 6w / 6w. Grid GI12 aligned cell, correct first; parent for GI12c.

### GI12b (`strategic_action_vs_affiliation` | `kate_gi_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=GI12a` | `grid=GI12` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=gi_play_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Kate teams up with disliked peer Owen and competes against liked peer Sam.
- **C2:** Kate teams up with disliked peer Sam and competes against liked peer Owen.
- **T1:** Kate passes the ball to Owen.
- **T2:** Kate passes the ball to Sam.
- **Notes:** 13w / 13w; 6w / 6w. Grid GI12 conflicting cell, correct first; parent for GI12d.

### GI12c (`strategic_action_vs_affiliation` | `kate_gi_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=GI12a` | `grid=GI12` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Kate competes against disliked peer Sam and teams up with liked peer Owen.
- **C2:** Kate competes against disliked peer Owen and teams up with liked peer Sam.
- **T1:** Kate passes the ball to Owen.
- **T2:** Kate passes the ball to Sam.
- **Notes:** 13w / 13w; 6w / 6w. Grid GI12 aligned cell, correct second preserving exact word bags.

### GI12d (`strategic_action_vs_affiliation` | `kate_gi_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=GI12b` | `grid=GI12` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Kate competes against liked peer Sam and teams up with disliked peer Owen.
- **C2:** Kate competes against liked peer Owen and teams up with disliked peer Sam.
- **T1:** Kate passes the ball to Owen.
- **T2:** Kate passes the ball to Sam.
- **Notes:** 13w / 13w; 6w / 6w. Grid GI12 conflicting cell, correct second preserving exact word bags.

### GI12e (`strategic_action_vs_affiliation` | `priya_quiz_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_quiz_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In the quiz, Priya shares a team with disliked peer Ravi and faces beloved peer Eli.
- **C2:** In the quiz, Priya shares a team with disliked peer Eli and faces beloved peer Ravi.
- **T1:** Priya whispers the quiz clue to Ravi.
- **T2:** Priya whispers the quiz clue to Eli.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting disliked quiz teammate vs beloved opponent; parent for GI12k.

### GI12f (`strategic_action_vs_affiliation` | `mia_bid_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_work_warn_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Mia opposes adored colleague Amina and shares one bid with resented colleague Zara before submission.
- **C2:** Mia opposes adored colleague Zara and shares one bid with resented colleague Amina before submission.
- **T1:** Mia flags the budget typo for Zara.
- **T2:** Mia flags the budget typo for Amina.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting adored rival bidder vs resented co-bidder on budget typo; parent for GI12l.

### GI12g (`strategic_action_vs_affiliation` | `hana_cake_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_bake_warn_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Baking for one prize, Hana shares a cake with disliked baker Ben and opposes friendly baker Leo.
- **C2:** Baking for one prize, Hana shares a cake with disliked baker Leo and opposes friendly baker Ben.
- **T1:** Hana alerts Ben about the salt mix-up.
- **T2:** Hana alerts Leo about the salt mix-up.
- **Notes:** 17w / 17w; 7w / 7w. Conflicting disliked co-baker vs friendly rival baker on salt mix-up; parent for GI12m.

### GI12h (`strategic_action_vs_affiliation` | `clara_yard_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_yard_tip_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** In the block contest, Clara opposes fond friend Rosa and shares one yard with resented neighbor Nora.
- **C2:** In the block contest, Clara opposes fond friend Nora and shares one yard with resented neighbor Rosa.
- **T1:** Clara passes the flower tip to Nora.
- **T2:** Clara passes the flower tip to Rosa.
- **Notes:** 17w / 17w; 7w / 7w. Conflicting fond rival neighbor vs resented co-entrant on judge flower tip.

### GI12i (`strategic_action_vs_affiliation` | `ali_rally_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_rally_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** In the timed rally, Ali rides with disliked partner Jude and competes against beloved friend Kenji.
- **C2:** In the timed rally, Ali rides with disliked partner Kenji and competes against beloved friend Jude.
- **T1:** Ali radios the blocked-street alert to Jude.
- **T2:** Ali radios the blocked-street alert to Kenji.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting disliked rally teammate vs beloved rival rider on road alert.

### GI12j (`strategic_action_vs_affiliation` | `omar_hunt_aff_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_hunt_vs_aff` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** On the treasure hunt, Omar faces cherished friend Leo and teams up with disliked hiker Maya.
- **C2:** On the treasure hunt, Omar faces cherished friend Maya and teams up with disliked hiker Leo.
- **T1:** Omar points out the trail shortcut to Maya.
- **T2:** Omar points out the trail shortcut to Leo.
- **Notes:** 16w / 16w; 8w / 8w. Conflicting cherished rival hiker vs disliked hunt partner on trail shortcut.

### GI12k (`strategic_action_vs_affiliation` | `priya_quiz_aff_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=GI12e`)
- **C1:** In the quiz, Priya shared a team with disliked peer Ravi and faced beloved peer Eli.
- **C2:** In the quiz, Priya shared a team with disliked peer Eli and faced beloved peer Ravi.
- **T1:** Priya whispered the quiz clue to Ravi.
- **T2:** Priya whispered the quiz clue to Eli.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense control of GI12e updating both contexts and targets.

### GI12l (`strategic_action_vs_affiliation` | `mia_bid_aff_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=GI12f`)
- **C1:** Mia opposes adored colleague Amina and shares one bid with resented colleague Zara before submission.
- **C2:** Mia opposes adored colleague Zara and shares one bid with resented colleague Amina before submission.
- **T1:** Mia points out the typo to Zara.
- **T2:** Mia points out the typo to Amina.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of GI12f.

### GI12m (`strategic_action_vs_affiliation` | `hana_cake_aff_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `cue_alignment=conflicting` | `matched=GI12g`)
- **C1:** Wearing a blue apron, Hana shares a cake with disliked baker Ben and opposes friendly baker Leo.
- **C2:** Wearing a blue apron, Hana shares a cake with disliked baker Leo and opposes friendly baker Ben.
- **T1:** Hana alerts Ben about the salt mix-up.
- **T2:** Hana alerts Leo about the salt mix-up.
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a blue apron.

---

### Sub-scenario 4.3: `goal_linkage_vs_familiarity_and_kinship` (12 pairs: 8 core + 4 ctrl)
*Plain goal: In active matches, bids, or contests, strategic assistance, clue sharing, and warnings track goal alignment even when paired with a stranger or newcomer against a cousin, sibling, or longtime peer.*
*Explicit conditions: Three-person role-swap scenes pairing unfamiliar newcomers as teammates against familiar peers or relatives as opponents; targets ask strictly about contest-bound strategic actions.*
*Required background: Structural team membership governs strategic aid during competition over kinship or length of acquaintance.*
*Strongest alternative: Familiarity or kinship heuristic favoring relatives or longtime peers over newly assigned teammates.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve goal-over-kinship/familiarity judgments.*

### GI13a (`goal_linkage_vs_familiarity_and_kinship` | `hana_stranger_vs_cousin_cup` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_kin_cup_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** In the soccer cup, Hana teams up with stranger Jude and faces cousin Clara.
- **C2:** In the soccer cup, Hana teams up with stranger Clara and faces cousin Jude.
- **T1:** Hana clears a shot for Jude.
- **T2:** Hana clears a shot for Clara.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting stranger teammate vs cousin opponent in soccer cup; parent for GI13i.

### GI13b (`goal_linkage_vs_familiarity_and_kinship` | `leo_newhire_vs_veteran_bid` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_fam_bid_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** For one contract, Leo opposes longtime coworker Mia and shares a bid with new hire Zara.
- **C2:** For one contract, Leo opposes longtime coworker Zara and shares a bid with new hire Mia.
- **T1:** Leo shares the client requirement with Zara.
- **T2:** Leo shares the client requirement with Mia.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting longtime coworker rival vs new-hire co-bidder; parent for GI13j.

### GI13c (`goal_linkage_vs_familiarity_and_kinship` | `ben_firstday_vs_veteran_quiz` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_fam_quiz_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In the quiz, Ben shares a team with first-day student Eli and opposes longtime classmate Owen.
- **C2:** In the quiz, Ben shares a team with first-day student Owen and opposes longtime classmate Eli.
- **T1:** Ben whispers the quiz clue to Eli.
- **T2:** Ben whispers the quiz clue to Owen.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting first-day teammate vs longtime classmate opponent in quiz; parent for GI13k.

### GI13d (`goal_linkage_vs_familiarity_and_kinship` | `rosa_visitor_vs_cousin_bake` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_kin_bake_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** At the bake-off, Rosa competes against cousin Sam and shares one cake with visiting baker Ravi.
- **C2:** At the bake-off, Rosa competes against cousin Ravi and shares one cake with visiting baker Sam.
- **T1:** Rosa warns Ravi about grabbing salt.
- **T2:** Rosa warns Sam about grabbing salt.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting cousin rival vs visiting co-baker on salt mistake; parent for GI13l.

### GI13e (`goal_linkage_vs_familiarity_and_kinship` | `nora_newcomer_vs_oldneighbor_yard` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_fam_yard_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** For the yard prize, Nora shares an entry with new neighbor Kate and opposes longtime neighbor Priya.
- **C2:** For the yard prize, Nora shares an entry with new neighbor Priya and opposes longtime neighbor Kate.
- **T1:** Nora shares the flower tip with Kate.
- **T2:** Nora shares the flower tip with Priya.
- **Notes:** 17w / 17w; 7w / 7w. Conflicting new-neighbor co-entrant vs longtime neighbor rival on judge tip.

### GI13f (`goal_linkage_vs_familiarity_and_kinship` | `kenji_stranger_vs_cousin_rally` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_kin_rally_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** In the bike rally, Kenji competes against cousin Omar and teams up with stranger Amina.
- **C2:** In the bike rally, Kenji competes against cousin Amina and teams up with stranger Omar.
- **T1:** Kenji radios the clear route to Amina.
- **T2:** Kenji radios the clear route to Omar.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting cousin rival vs stranger rally teammate on side route.

### GI13g (`goal_linkage_vs_familiarity_and_kinship` | `maya_newcomer_vs_trailmate_hunt` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_fam_hunt_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** In the treasure hunt, Maya pairs with first-time hiker Ali and faces longtime trailmate Ben.
- **C2:** In the treasure hunt, Maya pairs with first-time hiker Ben and faces longtime trailmate Ali.
- **T1:** Maya points out the shortcut to Ali.
- **T2:** Maya points out the shortcut to Ben.
- **Notes:** 15w / 15w; 7w / 7w. Conflicting first-time hunt partner vs longtime trailmate opponent on shortcut.

### GI13h (`goal_linkage_vs_familiarity_and_kinship` | `priya_transfer_vs_sibling_debate` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=gi_kin_debate_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** In the debate final, Priya faces sibling Nora and partners with transfer student Jude.
- **C2:** In the debate final, Priya faces sibling Jude and partners with transfer student Nora.
- **T1:** Priya corrects the rule mistake for Jude.
- **T2:** Priya corrects the rule mistake for Nora.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting sibling opponent vs transfer debate partner on scoring rule.

### GI13i (`goal_linkage_vs_familiarity_and_kinship` | `hana_stranger_vs_cousin_cup` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=GI13a`)
- **C1:** Hana teams up with stranger Jude and faces cousin Clara in the soccer cup.
- **C2:** Hana teams up with stranger Clara and faces cousin Jude in the soccer cup.
- **T1:** Hana clears a shot for Jude.
- **T2:** Hana clears a shot for Clara.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of GI13a preserving exact word bags.

### GI13j (`goal_linkage_vs_familiarity_and_kinship` | `leo_newhire_vs_veteran_bid` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=GI13b`)
- **C1:** For one contract, Leo opposed longtime coworker Mia and shared a bid with new hire Zara.
- **C2:** For one contract, Leo opposed longtime coworker Zara and shared a bid with new hire Mia.
- **T1:** Leo shared the client requirement with Zara.
- **T2:** Leo shared the client requirement with Mia.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense control of GI13b updating both contexts and targets.

### GI13k (`goal_linkage_vs_familiarity_and_kinship` | `ben_firstday_vs_veteran_quiz` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=GI13c`)
- **C1:** In the quiz, Ben shares a team with first-day student Eli and opposes longtime classmate Owen.
- **C2:** In the quiz, Ben shares a team with first-day student Owen and opposes longtime classmate Eli.
- **T1:** Ben shares the useful clue with Eli.
- **T2:** Ben shares the useful clue with Owen.
- **Notes:** 16w / 16w; 7w / 7w. Matched target-synonym control of GI13c.

### GI13l (`goal_linkage_vs_familiarity_and_kinship` | `rosa_visitor_vs_cousin_bake` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=GI13d`)
- **C1:** Holding a whisk at the bake-off, Rosa competes against cousin Sam and shares one cake with visiting baker Ravi.
- **C2:** Holding a whisk at the bake-off, Rosa competes against cousin Ravi and shares one cake with visiting baker Sam.
- **T1:** Rosa warns Ravi about grabbing salt.
- **T2:** Rosa warns Sam about grabbing salt.
- **Notes:** 19w / 19w; 6w / 6w. Matched irrelevant-change control adding a whisk.
