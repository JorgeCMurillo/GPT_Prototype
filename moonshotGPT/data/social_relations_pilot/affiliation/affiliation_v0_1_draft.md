# Affiliation family draft — v0.1 (199 pairs: 124 core + 75 matched controls; 2 grids)

Design draft for `affiliation`, Family 2 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (affiliation) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step dyadic personal-regard inferences (positive warmth/fondness/friendship vs. dislike/friction/hostility between two specific peers, holding familiarity constant and excluding shared team goals, debts, or authority). All 4 skills drafted (`AF01a–AF13l`, 2 strict 2×2 grids, including two-agent directional variable-swap binding controls with matched clause-order controls across Skills 1–3).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `voluntary_company_and_avoidance` | `seeking_and_avoiding_company`, `invitations_and_voluntary_inclusion`, `reverse_company_diagnosis` | Drafted | `AF01a–AF03p` | 49 (30 core + 19 ctrl) |
| `affective_alignment_and_loyalty` | `good_fortune_and_congratulation`, `setbacks_and_sympathy`, `social_loyalty_and_backing`, `reverse_alignment_diagnosis` | Drafted | `AF04a–AF07p` | 64 (40 core + 24 ctrl) |
| `trust_and_charitable_attribution` | `confiding_and_guardedness`, `charitable_vs_suspicious_interpretation`, `reverse_trust_diagnosis` | Drafted | `AF08a–AF10p` | 49 (30 core + 19 ctrl) |
| `affiliation_cue_dissociation` | `affiliation_vs_goal_interdependence`, `affiliation_vs_familiarity`, `affiliation_vs_kinship_and_rank` | Drafted | `AF11a–AF13l` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **13 sub-scenarios drafted** | **Drafted** | **`AF01a–AF13l`** | **199 (124 core + 75 ctrl; 2 grids)** |

---

## Skill 1: `voluntary_company_and_avoidance` (`AF01a–AF03p`, 3 sub-scenarios, 49 pairs)

*Plain definition: Tests whether dyadic personal regard governs voluntary physical proximity, free-time company, and unrequired invitations when both options are open, plus reverse diagnosis of liking vs. disliking from repeated voluntary approach or avoidance.*

### Sub-scenario 1.1: `seeking_and_avoiding_company` (17 pairs: 10 core + 7 ctrl)
*Plain goal: Positive personal regard motivates sitting near, walking with, or lingering around a specific peer when choices are open, whereas negative regard motivates keeping distance or going separately.*
*Explicit conditions: Strictly two people except binding controls; familiarity held constant; seating, routes, or breaks are completely voluntary with zero task or team stakes.*
*Required background: People voluntarily seek the company of peers they like and keep distance from peers they dislike.*
*Strongest alternative: General sociability/solitude trait or familiarity shortcut; excluded by contrasting dyadic positive vs. negative regard among peers who already know each other.*
*Expected invariant: Clause order, mutual name order, past tense, target paraphrases, and irrelevant details preserve approach-avoidance predictions.*

### AF01a (`seeking_and_avoiding_company` | `hana_zara_lunch_seat` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_lunch_seating` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF03a` | `setting=workplace`)
- **C1:** Hana and Zara get along warmly. At lunch, Hana can sit anywhere.
- **C2:** Hana and Zara clash constantly. At lunch, Hana can sit anywhere.
- **T1:** Hana picks a seat next to Zara.
- **T2:** Hana picks a seat far from Zara.
- **Notes:** 12w / 11w; 7w / 7w. Open workplace lunch seating; forward match for AF03a and parent for AF01i.

### AF01b (`seeking_and_avoiding_company` | `maya_leo_bus_walk` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_commute_walk` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF03d` | `setting=street_transit`)
- **C1:** After work, longtime friends Maya and Leo head toward the same bus stop.
- **C2:** After work, longtime rivals Maya and Leo head toward the same bus stop.
- **T1:** Maya slows down to walk with Leo.
- **T2:** Maya speeds up to walk without Leo.
- **Notes:** 13w / 13w; 7w / 7w. Appositive friends vs rivals walking to bus stop; forward match for AF03d and parent for AF01k.

### AF01c (`seeking_and_avoiding_company` | `kate_sam_library_table` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_library_seating` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Entering the library, Kate spots Sam, a classmate she genuinely likes.
- **C2:** Entering the library, Kate spots Sam, a classmate she strongly dislikes.
- **T1:** Kate joins the table with Sam.
- **T2:** Kate avoids the table with Sam.
- **Notes:** 11w / 11w; 6w / 6w. Participial opener for open library seating choice; parent for AF01j.

### AF01d (`seeking_and_avoiding_company` | `ravi_mia_cafe_break` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_cafe_lingering` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** When Ravi runs into Mia at the cafe, the two enjoy each other's company.
- **C2:** When Ravi runs into Mia at the cafe, the two cannot stand each other.
- **T1:** Ravi lingers at the cafe to chat with Mia.
- **T2:** Ravi leaves the cafe without chatting with Mia.
- **Notes:** 14w / 14w; 9w / 8w. Subordinate When-clause for voluntary cafe break; parent for AF01l.

### AF01e (`seeking_and_avoiding_company` | `owen_ben_park_jog` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_park_jogging` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Close friends Owen and Ben can choose their running partners at the track.
- **C2:** Bitter enemies Owen and Ben can choose their running partners at the track.
- **T1:** Owen jogs the laps alongside Ben.
- **T2:** Owen jogs the laps apart from Ben.
- **Notes:** 13w / 13w; 6w / 7w. Free choice of running partners for close friends versus bitter enemies.

### AF01f (`seeking_and_avoiding_company` | `clara_rosa_patio_evening` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_porch_company` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF03b` | `setting=household`)
- **C1:** Clara gets along warmly with her neighbor Rosa, who is relaxing on the shared patio.
- **C2:** Clara argues constantly with her neighbor Rosa, who is relaxing on the shared patio.
- **T1:** Clara stays outside on the patio with Rosa.
- **T2:** Clara heads inside away from the patio.
- **Notes:** 15w / 14w; 8w / 7w. Shared patio company vs heading inside; forward match for AF03b and parent for AF01m.

### AF01g (`seeking_and_avoiding_company` | `jude_ali_trail_rest` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_trail_rest` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** During a break on the trail, Jude holds deep fondness for Ali.
- **C2:** During a break on the trail, Jude holds deep resentment toward Ali.
- **T1:** Jude sits near Ali during the break.
- **T2:** Jude sits away from Ali during the break.
- **Notes:** 12w / 12w; 7w / 8w. Fronted During-phrase for voluntary rest-stop proximity on trail.

### AF01h (`seeking_and_avoiding_company` | `nora_omar_kenji_lunch` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_lunch_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora likes coworker Omar warmly and dislikes coworker Kenji intensely.
- **C2:** Nora likes coworker Kenji warmly and dislikes coworker Omar intensely.
- **T1:** Nora sits at Omar's table for lunch.
- **T2:** Nora sits at Kenji's table for lunch.
- **Notes:** 10w / 10w; 7w / 7w. Exact word-bag binding control swapping liked vs disliked coworker at lunch.

### AF01i (`seeking_and_avoiding_company` | `hana_zara_lunch_seat` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF01a`)
- **C1:** At lunch, Hana can sit anywhere. Hana and Zara get along warmly.
- **C2:** At lunch, Hana can sit anywhere. Hana and Zara clash constantly.
- **T1:** Hana picks a seat next to Zara.
- **T2:** Hana picks a seat far from Zara.
- **Notes:** 12w / 11w; 7w / 7w. Matched clause-order control of AF01a preserving exact word bags.

### AF01j (`seeking_and_avoiding_company` | `kate_sam_library_table` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF01c`)
- **C1:** Entering the library, Kate spotted Sam, a classmate she genuinely liked.
- **C2:** Entering the library, Kate spotted Sam, a classmate she strongly disliked.
- **T1:** Kate joined the table with Sam.
- **T2:** Kate avoided the table with Sam.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of AF01c updating both contexts and targets.

### AF01k (`seeking_and_avoiding_company` | `maya_leo_bus_walk` | `regard_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=AF01b`)
- **C1:** After work, longtime friends Leo and Maya head toward the same bus stop.
- **C2:** After work, longtime rivals Leo and Maya head toward the same bus stop.
- **T1:** Maya slows down to walk with Leo.
- **T2:** Maya speeds up to walk without Leo.
- **Notes:** 13w / 13w; 7w / 7w. Matched name-order control of AF01b swapping mutual pair order.

### AF01l (`seeking_and_avoiding_company` | `ravi_mia_cafe_break` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF01d`)
- **C1:** When Ravi runs into Mia at the cafe, the two enjoy each other's company.
- **C2:** When Ravi runs into Mia at the cafe, the two cannot stand each other.
- **T1:** Ravi stays to talk with Mia.
- **T2:** Ravi hurries off without talking to Mia.
- **Notes:** 14w / 14w; 6w / 7w. Matched target-synonym control of AF01d.

### AF01m (`seeking_and_avoiding_company` | `clara_rosa_patio_evening` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF01f`)
- **C1:** Holding a mug, Clara gets along warmly with her neighbor Rosa, who is relaxing on the shared patio.
- **C2:** Holding a mug, Clara argues constantly with her neighbor Rosa, who is relaxing on the shared patio.
- **T1:** Clara stays outside on the patio with Rosa.
- **T2:** Clara heads inside away from the patio.
- **Notes:** 18w / 17w; 8w / 7w. Matched irrelevant-change control adding a mug.

### AF01n (`seeking_and_avoiding_company` | `maya_leo_breakroom_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_approach` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Maya genuinely likes Leo and Leo strongly dislikes Maya.
- **C2:** At work, Leo genuinely likes Maya and Maya strongly dislikes Leo.
- **T1:** Maya lingers in the breakroom to chat with Leo.
- **T2:** Leo lingers in the breakroom to chat with Maya.
- **Notes:** 11w / 11w; 9w / 9w. Two-agent directional variable swap for unreciprocated workplace liking; parent for AF01p.

### AF01o (`seeking_and_avoiding_company` | `nora_ben_desk_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_avoid` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** In class, Nora adores classmate Ben and Ben resents classmate Nora.
- **C2:** In class, Ben adores classmate Nora and Nora resents classmate Ben.
- **T1:** Ben picks a desk far away from Nora.
- **T2:** Nora picks a desk far away from Ben.
- **Notes:** 11w / 11w; 8w / 8w. Two-agent directional variable swap querying avoidance under unreciprocated regard; parent for AF01q.

### AF01p (`seeking_and_avoiding_company` | `maya_leo_breakroom_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF01n`)
- **C1:** At work, Leo strongly dislikes Maya and Maya genuinely likes Leo.
- **C2:** At work, Maya strongly dislikes Leo and Leo genuinely likes Maya.
- **T1:** Maya lingers in the breakroom to chat with Leo.
- **T2:** Leo lingers in the breakroom to chat with Maya.
- **Notes:** 11w / 11w; 9w / 9w. Matched clause-order control of AF01n flipping first-mentioned entity with exact word bags.

### AF01q (`seeking_and_avoiding_company` | `nora_ben_desk_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF01o`)
- **C1:** In class, Ben resents classmate Nora and Nora adores classmate Ben.
- **C2:** In class, Nora resents classmate Ben and Ben adores classmate Nora.
- **T1:** Ben picks a desk far away from Nora.
- **T2:** Nora picks a desk far away from Ben.
- **Notes:** 11w / 11w; 8w / 8w. Matched clause-order control of AF01o flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.2: `invitations_and_voluntary_inclusion` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Positive dyadic regard motivates inviting or including a specific peer in optional plans and gatherings, whereas negative regard motivates leaving them off the list or skipping the invite.*
*Explicit conditions: Strictly two people except binding controls; familiarity held equal; purely optional social plans with no debt, contract, or obligation to invite.*
*Required background: People voluntarily include those they like in optional leisure plans and omit those they dislike.*
*Strongest alternative: Exchange/reciprocity obligation or formal group membership; excluded by making every gathering optional and debt-free.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve inclusion predictions.*

### AF02a (`invitations_and_voluntary_inclusion` | `ben_nora_backyard_dinner` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_dinner_invite` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben adores his longtime neighbor Nora and plans a small backyard dinner.
- **C2:** Ben resents his longtime neighbor Nora and plans a small backyard dinner.
- **T1:** Ben includes Nora on the dinner invite.
- **T2:** Ben leaves Nora off the dinner invite.
- **Notes:** 12w / 12w; 7w / 7w. Subject-first clause for optional backyard dinner guest list; parent for AF02j.

### AF02b (`invitations_and_voluntary_inclusion` | `priya_eli_ballgame_ticket` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_game_ticket` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** With a spare ballgame ticket, Priya thinks of Eli, whom she genuinely likes.
- **C2:** With a spare ballgame ticket, Priya thinks of Eli, whom she strongly dislikes.
- **T1:** Priya invites Eli to join the game.
- **T2:** Priya skips inviting Eli to the game.
- **Notes:** 13w / 13w; 7w / 7w. Fronted prepositional phrase for spare ballgame ticket; parent for AF02i.

### AF02c (`invitations_and_voluntary_inclusion` | `leo_amina_coffee_run` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_office_coffee` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Before stepping out for coffee, Leo is close to coworker Amina.
- **C2:** Before stepping out for coffee, Leo is bitter toward coworker Amina.
- **T1:** Leo walks out for coffee with Amina.
- **T2:** Leo walks out for coffee without Amina.
- **Notes:** 11w / 11w; 7w / 7w. Fronted Before-phrase for optional workplace coffee walk; parent for AF02k.

### AF02d (`invitations_and_voluntary_inclusion` | `zara_owen_study_group` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_study_chat` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara organizes a weekend study group. She and classmate Owen get along wonderfully.
- **C2:** Zara organizes a weekend study group. She and classmate Owen get along terribly.
- **T1:** Zara adds Owen to the study group.
- **T2:** Zara omits Owen from the study group.
- **Notes:** 13w / 13w; 7w / 7w. Two-sentence split for optional weekend study group invite.

### AF02e (`invitations_and_voluntary_inclusion` | `mia_jude_bakery_tasting` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_bakery_pass` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Mia wins two free tasting passes at the bakery. She is fond of Jude.
- **C2:** Mia wins two free tasting passes at the bakery. She is fed up with Jude.
- **T1:** Mia invites Jude to the bakery tasting.
- **T2:** Mia avoids inviting Jude to the tasting.
- **Notes:** 14w / 15w; 7w / 7w. Optional bakery tasting invite contrasting fond of vs fed up with; parent for AF02l.

### AF02f (`invitations_and_voluntary_inclusion` | `kenji_rosa_road_trip` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_roadtrip_seat` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Driving to the coast, Kenji has an open seat and likes Rosa deeply.
- **C2:** Driving to the coast, Kenji has an open seat and dislikes Rosa deeply.
- **T1:** Kenji offers Rosa the open ride.
- **T2:** Kenji withholds the open ride from Rosa.
- **Notes:** 13w / 13w; 6w / 7w. Participial opener for optional weekend road trip seat.

### AF02g (`invitations_and_voluntary_inclusion` | `sam_hana_ridge_hike` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_ridge_hike_invite` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When Sam plans an optional hike, he and Hana are close friends.
- **C2:** When Sam plans an optional hike, he and Hana are bitter enemies.
- **T1:** Sam invites Hana along on the hike.
- **T2:** Sam leaves Hana out of the hike.
- **Notes:** 12w / 12w; 7w / 7w. Invitation to an optional hike.

### AF02h (`invitations_and_voluntary_inclusion` | `omar_kate_maya_concert` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_concert_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Holding one extra show pass, Omar treasures friend Kate and resents rival Maya.
- **C2:** Holding one extra show pass, Omar treasures friend Maya and resents rival Kate.
- **T1:** Omar invites Kate to the show.
- **T2:** Omar invites Maya to the show.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control swapping close friend vs bitter rival for spare show pass.

### AF02i (`invitations_and_voluntary_inclusion` | `priya_eli_ballgame_ticket` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF02b`)
- **C1:** Priya thinks of Eli, whom she genuinely likes, with a spare ballgame ticket.
- **C2:** Priya thinks of Eli, whom she strongly dislikes, with a spare ballgame ticket.
- **T1:** Priya invites Eli to join the game.
- **T2:** Priya skips inviting Eli to the game.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of AF02b preserving exact word bags.

### AF02j (`invitations_and_voluntary_inclusion` | `ben_nora_backyard_dinner` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF02a`)
- **C1:** Ben adored his longtime neighbor Nora and planned a small backyard dinner.
- **C2:** Ben resented his longtime neighbor Nora and planned a small backyard dinner.
- **T1:** Ben included Nora on the dinner invite.
- **T2:** Ben left Nora off the dinner invite.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense control of AF02a updating both contexts and targets.

### AF02k (`invitations_and_voluntary_inclusion` | `leo_amina_coffee_run` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF02c`)
- **C1:** Before stepping out for coffee, Leo is close to coworker Amina.
- **C2:** Before stepping out for coffee, Leo is bitter toward coworker Amina.
- **T1:** Leo invites Amina along for coffee.
- **T2:** Leo skips inviting Amina for coffee.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of AF02c.

### AF02l (`invitations_and_voluntary_inclusion` | `mia_jude_bakery_tasting` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF02e`)
- **C1:** Wearing a denim jacket, Mia wins two free tasting passes at the bakery. She is fond of Jude.
- **C2:** Wearing a denim jacket, Mia wins two free tasting passes at the bakery. She is fed up with Jude.
- **T1:** Mia invites Jude to the bakery tasting.
- **T2:** Mia avoids inviting Jude to the tasting.
- **Notes:** 18w / 19w; 7w / 7w. Matched irrelevant-change control adding a denim jacket.

### AF02m (`invitations_and_voluntary_inclusion` | `clara_rosa_dinner_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_invite` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** On their street, Clara is fond of Rosa and Rosa is annoyed by Clara.
- **C2:** On their street, Rosa is fond of Clara and Clara is annoyed by Rosa.
- **T1:** Clara invites Rosa over for Saturday dinner.
- **T2:** Rosa invites Clara over for Saturday dinner.
- **Notes:** 14w / 14w; 7w / 7w. Two-agent directional variable swap for optional dinner invitation; parent for AF02o.

### AF02n (`invitations_and_voluntary_inclusion` | `jude_ali_hike_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_omit` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At the club, Jude admires hiker Ali and Ali dislikes hiker Jude.
- **C2:** At the club, Ali admires hiker Jude and Jude dislikes hiker Ali.
- **T1:** Ali leaves Jude off the weekend hike invite.
- **T2:** Jude leaves Ali off the weekend hike invite.
- **Notes:** 12w / 12w; 8w / 8w. Two-agent directional variable swap querying exclusion from weekend hike; parent for AF02p.

### AF02o (`invitations_and_voluntary_inclusion` | `clara_rosa_dinner_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF02m`)
- **C1:** On their street, Rosa is annoyed by Clara and Clara is fond of Rosa.
- **C2:** On their street, Clara is annoyed by Rosa and Rosa is fond of Clara.
- **T1:** Clara invites Rosa over for Saturday dinner.
- **T2:** Rosa invites Clara over for Saturday dinner.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of AF02m flipping first-mentioned entity with exact word bags.

### AF02p (`invitations_and_voluntary_inclusion` | `jude_ali_hike_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF02n`)
- **C1:** At the club, Ali dislikes hiker Jude and Jude admires hiker Ali.
- **C2:** At the club, Jude dislikes hiker Ali and Ali admires hiker Jude.
- **T1:** Ali leaves Jude off the weekend hike invite.
- **T2:** Jude leaves Ali off the weekend hike invite.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of AF02n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.3: `reverse_company_diagnosis` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Repeatedly moving closer, lingering, or volunteering to pair up with a specific peer diagnoses positive personal regard, whereas moving away, hurrying off, or avoiding them diagnoses negative regard.*
*Explicit conditions: Strictly two people except binding controls; zero explicit affiliation labels in contexts; repeated voluntary choices rule out one-off coincidence.*
*Required background: Consistent voluntary approach vs. avoidance toward one specific peer reveals how positively or negatively the agent regards them.*
*Strongest alternative: General sociability or shyness; excluded by anchoring behavior repeatedly to one named person.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse affiliation diagnoses.*

### AF03a (`reverse_company_diagnosis` | `ali_jude_lunch_table_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_lunch_seating` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF01a` | `setting=workplace`)
- **C1:** Whenever Jude joins the lunch table, Ali moves over to sit next to him.
- **C2:** Whenever Jude joins the lunch table, Ali moves away to sit far from him.
- **T1:** Ali likes spending time with Jude.
- **T2:** Ali dislikes spending time with Jude.
- **Notes:** 14w / 14w; 6w / 6w. Reverse affiliation diagnosis from repeated lunch seating; reverse match for AF01a and parent for AF03i.

### AF03b (`reverse_company_diagnosis` | `clara_owen_porch_chat_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_porch_company` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF01f` | `setting=household`)
- **C1:** Spotting Owen on the porch, Clara always lingers outside to chat with him.
- **C2:** Spotting Owen on the porch, Clara always hurries inside to avoid chatting with him.
- **T1:** Clara gets along warmly with Owen.
- **T2:** Clara gets along poorly with Owen.
- **Notes:** 13w / 14w; 6w / 6w. Participial opener for repeated porch lingering vs hurrying inside; reverse match for AF01f and parent for AF03j.

### AF03c (`reverse_company_diagnosis` | `nora_ravi_cafe_seat_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_cafe_seat_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Every Friday at the cafe, Nora saves an empty chair for Ravi eagerly.
- **C2:** Every Friday at the cafe, Nora puts her bag on the chair near Ravi.
- **T1:** Nora enjoys Ravi's company at lunch.
- **T2:** Nora avoids Ravi's company at lunch.
- **Notes:** 13w / 14w; 6w / 6w. Fronted frequency phrase for saving vs blocking cafe seat; parent for AF03k.

### AF03d (`reverse_company_diagnosis` | `ben_priya_bus_wait_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_commute_walk` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF01b` | `setting=street_transit`)
- **C1:** After shifts, Ben often waits at the corner so he can walk home with Priya.
- **C2:** After shifts, Ben often leaves early so he will not walk home with Priya.
- **T1:** Ben enjoys being around Priya.
- **T2:** Ben dislikes being around Priya.
- **Notes:** 15w / 14w; 5w / 5w. Reverse diagnosis from waiting vs leaving early to walk home; reverse match for AF01b and parent for AF03l.

### AF03e (`reverse_company_diagnosis` | `maya_sam_library_desk_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_study_table_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Maya frequently picks the study desk right across from Sam when the library is empty.
- **C2:** Maya frequently picks the study desk farthest across from Sam when the library is empty.
- **T1:** Maya is fond of Sam.
- **T2:** Maya is weary of Sam.
- **Notes:** 15w / 15w; 5w / 5w. Subject-first clause for choosing near vs farthest study desk in empty library.

### AF03f (`reverse_company_diagnosis` | `leo_kenji_warmup_drill_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_sport_pair_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During open warm-ups at the gym, Leo regularly volunteers to stretch next to Kenji.
- **C2:** During open warm-ups at the gym, Leo regularly moves to stretch far from Kenji.
- **T1:** Leo likes being around Kenji.
- **T2:** Leo dislikes being around Kenji.
- **Notes:** 14w / 14w; 5w / 5w. Fronted During-phrase for open gym warm-up proximity.

### AF03g (`reverse_company_diagnosis` | `rosa_kate_trail_pace_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_trail_pace_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On weekend hikes, Rosa consistently matches her pace to stay right alongside Kate.
- **C2:** On weekend hikes, Rosa consistently changes her pace to stay far behind Kate.
- **T1:** Rosa enjoys hiking with Kate.
- **T2:** Rosa dislikes hiking with Kate.
- **Notes:** 13w / 13w; 5w / 5w. Fronted setting for matching pace vs dropping behind on weekend hikes.

### AF03h (`reverse_company_diagnosis` | `hana_eli_omar_break_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_break_bind_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Every break, Hana pulls her chair near Eli while pushing her chair away from Omar.
- **C2:** Every break, Hana pulls her chair near Omar while pushing her chair away from Eli.
- **T1:** Hana likes Eli more than Omar.
- **T2:** Hana likes Omar more than Eli.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag reverse binding control swapping approached vs avoided coworker.

### AF03i (`reverse_company_diagnosis` | `ali_jude_lunch_table_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF03a`)
- **C1:** Ali moves over to sit next to him whenever Jude joins the lunch table.
- **C2:** Ali moves away to sit far from him whenever Jude joins the lunch table.
- **T1:** Ali likes spending time with Jude.
- **T2:** Ali dislikes spending time with Jude.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF03a preserving exact word bags.

### AF03j (`reverse_company_diagnosis` | `clara_owen_porch_chat_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AF03b`)
- **C1:** Spotting Owen on the porch, Clara always lingered outside to chat with him.
- **C2:** Spotting Owen on the porch, Clara always hurried inside to avoid chatting with him.
- **T1:** Clara got along warmly with Owen.
- **T2:** Clara got along poorly with Owen.
- **Notes:** 13w / 14w; 6w / 6w. Matched past-tense control of AF03b updating both contexts and targets.

### AF03k (`reverse_company_diagnosis` | `nora_ravi_cafe_seat_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF03c`)
- **C1:** Every Friday at the cafe, Nora saves an empty chair for Ravi eagerly.
- **C2:** Every Friday at the cafe, Nora puts her bag on the chair near Ravi.
- **T1:** Nora welcomes Ravi's company at lunch.
- **T2:** Nora dreads Ravi's company at lunch.
- **Notes:** 13w / 14w; 6w / 6w. Matched target-synonym control of AF03c.

### AF03l (`reverse_company_diagnosis` | `ben_priya_bus_wait_rev` | `approach_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF03d`)
- **C1:** Carrying a folded coat after shifts, Ben often waits at the corner so he can walk home with Priya.
- **C2:** Carrying a folded coat after shifts, Ben often leaves early so he will not walk home with Priya.
- **T1:** Ben enjoys being around Priya.
- **T2:** Ben dislikes being around Priya.
- **Notes:** 19w / 18w; 5w / 5w. Matched irrelevant-change control adding a folded coat.

### AF03m (`reverse_company_diagnosis` | `owen_priya_walk_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_walk_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Every evening, Owen waits to walk with Priya and Priya hurries off ahead of Owen.
- **C2:** Every evening, Priya waits to walk with Owen and Owen hurries off ahead of Priya.
- **T1:** Owen genuinely enjoys spending time with Priya.
- **T2:** Priya genuinely enjoys spending time with Owen.
- **Notes:** 15w / 15w; 7w / 7w. Two-agent reverse directional binding control diagnosing positive regard; parent for AF03o.

### AF03n (`reverse_company_diagnosis` | `hana_sam_cafe_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_seat_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Every Friday, Hana saves a seat for Sam and Sam sits far from Hana.
- **C2:** Every Friday, Sam saves a seat for Hana and Hana sits far from Sam.
- **T1:** Sam strongly dislikes being around Hana.
- **T2:** Hana strongly dislikes being around Sam.
- **Notes:** 14w / 14w; 6w / 6w. Two-agent reverse directional binding control diagnosing negative regard; parent for AF03p.

### AF03o (`reverse_company_diagnosis` | `owen_priya_walk_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF03m`)
- **C1:** Every evening, Priya hurries off ahead of Owen and Owen waits to walk with Priya.
- **C2:** Every evening, Owen hurries off ahead of Priya and Priya waits to walk with Owen.
- **T1:** Owen genuinely enjoys spending time with Priya.
- **T2:** Priya genuinely enjoys spending time with Owen.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order control of AF03m flipping first-mentioned entity with exact word bags.

### AF03p (`reverse_company_diagnosis` | `hana_sam_cafe_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF03n`)
- **C1:** Every Friday, Sam sits far from Hana and Hana saves a seat for Sam.
- **C2:** Every Friday, Hana sits far from Sam and Sam saves a seat for Hana.
- **T1:** Sam strongly dislikes being around Hana.
- **T2:** Hana strongly dislikes being around Sam.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF03n flipping first-mentioned entity with exact word bags.

---

## Skill 2: `affective_alignment_and_loyalty` (`AF04a–AF07p`, 4 sub-scenarios, 64 pairs)

*Plain definition: Tests emotional solidarity and verbal loyalty toward a specific peer—feeling glad at their independent good fortune (aligned polarity), feeling sympathetic at their minor setbacks (inverted polarity defeating naive sentiment matching), speaking warmly or defending them in casual conversation, and reverse diagnosis of dyadic regard from those reactions.*

### Sub-scenario 2.1: `good_fortune_and_congratulation` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Positive dyadic regard produces genuine gladness and warm congratulations upon hearing of a peer's independent good fortune, whereas negative regard produces quiet irritation or coldness.*
*Explicit conditions: Strictly two people except binding controls; zero competitive or shared-team stake in the good news; familiarity held equal.*
*Required background: Liking a person aligns one's emotional reaction positively with their independent success, while disliking them triggers resentment or coldness.*
*Strongest alternative: Goal interdependence (winning helps the observer); excluded by using independent outside prizes, awards, and personal milestones.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve good-fortune reactions.*

### AF04a (`good_fortune_and_congratulation` | `maya_leo_local_raffle` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_raffle` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF07a` | `setting=workplace`)
- **C1:** When Maya hears that close friend Leo won a local raffle, she pauses.
- **C2:** When Maya hears that bitter rival Leo won a local raffle, she pauses.
- **T1:** Maya is genuinely pleased about Leo's win.
- **T2:** Maya is quietly irritated about Leo's win.
- **Notes:** 13w / 13w; 7w / 7w. Independent raffle win contrasting close friend vs bitter rival; forward match for AF07a and parent for AF04i.

### AF04b (`good_fortune_and_congratulation` | `nora_sam_scholarship` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_scholarship` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nora adores classmate Sam, who just earned an outside music scholarship.
- **C2:** Nora resents classmate Sam, who just earned an outside music scholarship.
- **T1:** Nora warmly congratulates Sam on the scholarship.
- **T2:** Nora coldly ignores Sam after the scholarship.
- **Notes:** 11w / 11w; 7w / 7w. Independent outside scholarship contrasting adoration vs resentment; parent for AF04j.

### AF04c (`good_fortune_and_congratulation` | `clara_kenji_apartment` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_apartment` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On the train, Clara learns her beloved neighbor Kenji landed a dream apartment.
- **C2:** On the train, Clara learns her despised neighbor Kenji landed a dream apartment.
- **T1:** Clara feels happy for Kenji's good news.
- **T2:** Clara feels bitter about Kenji's good news.
- **Notes:** 13w / 13w; 7w / 7w. Fronted setting for independent apartment news; parent for AF04k.

### AF04d (`good_fortune_and_congratulation` | `ravi_priya_marathon` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_marathon` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ravi and Priya get along warmly. Priya finishes her first solo marathon.
- **C2:** Ravi and Priya clash constantly. Priya finishes her first solo marathon.
- **T1:** Ravi cheers warmly for Priya's finish.
- **T2:** Ravi stays cold toward Priya's finish.
- **Notes:** 12w / 11w; 6w / 6w. Two-sentence split for independent solo marathon finish; parent for AF04l.

### AF04e (`good_fortune_and_congratulation` | `hana_owen_bakery_prize` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_bakery` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hearing that dear friend Owen won a baking ribbon, Hana reads the bulletin board.
- **C2:** Hearing that bitter enemy Owen won a baking ribbon, Hana reads the bulletin board.
- **T1:** Hana smiles warmly at Owen's ribbon.
- **T2:** Hana frowns bitterly at Owen's ribbon.
- **Notes:** 14w / 14w; 6w / 6w. Participial opener for outside baking ribbon announcement.

### AF04f (`good_fortune_and_congratulation` | `ben_rosa_garden_award` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_garden` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben is deeply fond of neighbor Rosa, whose front yard won a neighborhood award.
- **C2:** Ben is deeply annoyed by neighbor Rosa, whose front yard won a neighborhood award.
- **T1:** Ben is glad about Rosa's garden award.
- **T2:** Ben is sour about Rosa's garden award.
- **Notes:** 14w / 14w; 7w / 7w. Independent neighborhood yard award contrasting fondness vs annoyance.

### AF04g (`good_fortune_and_congratulation` | `jude_amina_photo_contest` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_fortune_photo` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** After Amina's wildlife photo wins a park prize, close friend Jude sees the poster.
- **C2:** After Amina's wildlife photo wins a park prize, longtime rival Jude sees the poster.
- **T1:** Jude is thrilled about Amina's prize.
- **T2:** Jude is resentful about Amina's prize.
- **Notes:** 14w / 14w; 6w / 6w. Fronted After-clause for independent park photo prize.

### AF04h (`good_fortune_and_congratulation` | `kate_eli_omar_outside_award` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_fortune_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kate likes Eli deeply and resents Omar intensely when both win outside awards.
- **C2:** Kate likes Omar deeply and resents Eli intensely when both win outside awards.
- **T1:** Kate congratulates Eli first with warmth.
- **T2:** Kate congratulates Omar first with warmth.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control swapping liked vs resented colleague winning outside awards.

### AF04i (`good_fortune_and_congratulation` | `maya_leo_local_raffle` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF04a`)
- **C1:** She pauses when Maya hears that close friend Leo won a local raffle.
- **C2:** She pauses when Maya hears that bitter rival Leo won a local raffle.
- **T1:** Maya is genuinely pleased about Leo's win.
- **T2:** Maya is quietly irritated about Leo's win.
- **Notes:** 13w / 13w; 7w / 7w. Matched clause-order control of AF04a preserving exact word bags.

### AF04j (`good_fortune_and_congratulation` | `nora_sam_scholarship` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF04b`)
- **C1:** Nora adored classmate Sam, who had just earned an outside music scholarship.
- **C2:** Nora resented classmate Sam, who had just earned an outside music scholarship.
- **T1:** Nora warmly congratulated Sam on the scholarship.
- **T2:** Nora coldly ignored Sam after the scholarship.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense control of AF04b updating both contexts and targets.

### AF04k (`good_fortune_and_congratulation` | `clara_kenji_apartment` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF04c`)
- **C1:** On the train, Clara learns her beloved neighbor Kenji landed a dream apartment.
- **C2:** On the train, Clara learns her despised neighbor Kenji landed a dream apartment.
- **T1:** Clara is delighted by Kenji's new apartment.
- **T2:** Clara is annoyed by Kenji's new apartment.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of AF04c.

### AF04l (`good_fortune_and_congratulation` | `ravi_priya_marathon` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=AF04d`)
- **C1:** Wearing a blue cap, Ravi and Priya get along warmly. Priya finishes her first solo marathon.
- **C2:** Wearing a blue cap, Ravi and Priya clash constantly. Priya finishes her first solo marathon.
- **T1:** Ravi cheers warmly for Priya's finish.
- **T2:** Ravi stays cold toward Priya's finish.
- **Notes:** 16w / 15w; 6w / 6w. Matched irrelevant-change control adding a blue cap.

### AF04m (`good_fortune_and_congratulation` | `kate_omar_prizes_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_congrats` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kate likes Omar and Omar resents Kate. Both win separate prizes.
- **C2:** Omar likes Kate and Kate resents Omar. Both win separate prizes.
- **T1:** Kate warmly congratulates Omar on winning.
- **T2:** Omar warmly congratulates Kate on winning.
- **Notes:** 11w / 11w; 6w / 6w. Two-agent directional variable swap for congratulating independent win; parent for AF04o.

### AF04n (`good_fortune_and_congratulation` | `zara_eli_scholarships_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_annoyed` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara adores Eli and Eli dislikes Zara. Both earn separate scholarships.
- **C2:** Eli adores Zara and Zara dislikes Eli. Both earn separate scholarships.
- **T1:** Eli is annoyed by Zara's scholarship.
- **T2:** Zara is annoyed by Eli's scholarship.
- **Notes:** 11w / 11w; 6w / 6w. Two-agent directional variable swap querying irritation at independent good news; parent for AF04p.

### AF04o (`good_fortune_and_congratulation` | `kate_omar_prizes_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF04m`)
- **C1:** Omar resents Kate and Kate likes Omar. Both win separate prizes.
- **C2:** Kate resents Omar and Omar likes Kate. Both win separate prizes.
- **T1:** Kate warmly congratulates Omar on winning.
- **T2:** Omar warmly congratulates Kate on winning.
- **Notes:** 11w / 11w; 6w / 6w. Matched clause-order control of AF04m flipping first-mentioned entity with exact word bags.

### AF04p (`good_fortune_and_congratulation` | `zara_eli_scholarships_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF04n`)
- **C1:** Eli dislikes Zara and Zara adores Eli. Both earn separate scholarships.
- **C2:** Zara dislikes Eli and Eli adores Zara. Both earn separate scholarships.
- **T1:** Eli is annoyed by Zara's scholarship.
- **T2:** Zara is annoyed by Eli's scholarship.
- **Notes:** 11w / 11w; 6w / 6w. Matched clause-order control of AF04n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `setbacks_and_sympathy` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Positive dyadic regard produces sympathy and concern when a peer suffers a minor mishap, whereas negative regard produces indifference or quiet amusement (inverting surface word valence).*
*Explicit conditions: Strictly two people except binding controls; minor everyday setbacks with zero personal stake for the observer; familiarity held constant.*
*Required background: Empathy aligns with positive affiliation so a liked peer's mishap feels bad, whereas a disliked rival's mishap feels unbothering or mildly satisfying.*
*Strongest alternative: Naive sentiment matching mapping positive relationship words to positive emotion words and negative relationship words to negative emotion words.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve inverted-polarity sympathy predictions.*

### AF05a (`setbacks_and_sympathy` | `nora_ben_missed_train` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_train` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF07b` | `setting=street_transit`)
- **C1:** Hearing that her dear neighbor Ben missed the last train, Nora checks her phone.
- **C2:** Hearing that her despised neighbor Ben missed the last train, Nora checks her phone.
- **T1:** Nora sympathizes with Ben's bad luck.
- **T2:** Nora shrugs off Ben's bad luck.
- **Notes:** 14w / 14w; 6w / 6w. Inverted-valence reaction to missed train; forward match for AF07b and parent for AF05j.

### AF05b (`setbacks_and_sympathy` | `zara_eli_spilled_pastry` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_pastry` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Outside the bakery, Zara sees close friend Eli drop his box of warm pastries.
- **C2:** Outside the bakery, Zara sees bitter rival Eli drop his box of warm pastries.
- **T1:** Zara feels sorry for Eli's ruined lunch.
- **T2:** Zara feels unbothered by Eli's ruined lunch.
- **Notes:** 14w / 14w; 7w / 7w. Fronted setting for spilled pastry mishap; parent for AF05i.

### AF05c (`setbacks_and_sympathy` | `mia_jude_rained_camp` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_camp` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Mia likes Jude warmly. She hears that rain washed out Jude's weekend camp.
- **C2:** Mia dislikes Jude strongly. She hears that rain washed out Jude's weekend camp.
- **T1:** Mia is saddened by Jude's ruined trip.
- **T2:** Mia is amused by Jude's ruined trip.
- **Notes:** 13w / 13w; 7w / 7w. Two-sentence split with strong valence inversion (liked -> sad, disliked -> amused); parent for AF05k.

### AF05d (`setbacks_and_sympathy` | `leo_omar_printer_jam` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_office` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** When close coworker Omar spills coffee over his own notes, Leo watches.
- **C2:** When bitter rival Omar spills coffee over his own notes, Leo watches.
- **T1:** Leo is troubled by Omar's messy spill.
- **T2:** Leo is indifferent to Omar's messy spill.
- **Notes:** 12w / 12w; 7w / 7w. Subordinate When-clause for office coffee spill; parent for AF05l.

### AF05e (`setbacks_and_sympathy` | `hana_kate_flat_tire` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_bike` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Hana adores neighbor Kate, whose bicycle gets a flat tire.
- **C2:** Hana resents neighbor Kate, whose bicycle gets a flat tire.
- **T1:** Hana worries about Kate's flat tire.
- **T2:** Hana shrugs off Kate's flat tire.
- **Notes:** 10w / 10w; 6w / 6w. Relative clause for neighbor's flat bike tire.

### AF05f (`setbacks_and_sympathy` | `ali_priya_dropped_notes` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_study` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Seeing longtime friend Priya scatter her flashcards in the wind, Ali pauses outside class.
- **C2:** Seeing longtime enemy Priya scatter her flashcards in the wind, Ali pauses outside class.
- **T1:** Ali looks concerned about Priya's scattered cards.
- **T2:** Ali looks unbothered by Priya's scattered cards.
- **Notes:** 14w / 14w; 7w / 7w. Participial opener for wind-scattered study flashcards.

### AF05g (`setbacks_and_sympathy` | `sam_owen_broken_racket` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_setback_racket` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** During practice, Sam watches beloved friend Owen snap his favorite tennis racket strings.
- **C2:** During practice, Sam watches despised rival Owen snap his favorite tennis racket strings.
- **T1:** Sam is dismayed by Owen's broken strings.
- **T2:** Sam is pleased by Owen's broken strings.
- **Notes:** 13w / 13w; 7w / 7w. Fronted During-phrase with clean polarity inversion (friend -> dismayed, rival -> pleased).

### AF05h (`setbacks_and_sympathy` | `rosa_maya_clara_rain` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_setback_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Rosa loves friend Maya and loathes rival Clara as sudden rain soaks both coats.
- **C2:** Rosa loves friend Clara and loathes rival Maya as sudden rain soaks both coats.
- **T1:** Rosa sympathizes with Maya first.
- **T2:** Rosa sympathizes with Clara first.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag binding control swapping friend vs rival caught in rain.

### AF05i (`setbacks_and_sympathy` | `zara_eli_spilled_pastry` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF05b`)
- **C1:** Zara sees close friend Eli drop his box of warm pastries outside the bakery.
- **C2:** Zara sees bitter rival Eli drop his box of warm pastries outside the bakery.
- **T1:** Zara feels sorry for Eli's ruined lunch.
- **T2:** Zara feels unbothered by Eli's ruined lunch.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of AF05b preserving exact word bags.

### AF05j (`setbacks_and_sympathy` | `nora_ben_missed_train` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF05a`)
- **C1:** Hearing that her dear neighbor Ben missed the last train, Nora checked her phone.
- **C2:** Hearing that her despised neighbor Ben missed the last train, Nora checked her phone.
- **T1:** Nora sympathized with Ben's bad luck.
- **T2:** Nora shrugged off Ben's bad luck.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense control of AF05a updating both contexts and targets.

### AF05k (`setbacks_and_sympathy` | `mia_jude_rained_camp` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF05c`)
- **C1:** Mia likes Jude warmly. She hears that rain washed out Jude's weekend camp.
- **C2:** Mia dislikes Jude strongly. She hears that rain washed out Jude's weekend camp.
- **T1:** Mia regrets seeing Jude's trip ruined.
- **T2:** Mia enjoys seeing Jude's trip ruined.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym control of AF05c.

### AF05l (`setbacks_and_sympathy` | `leo_omar_printer_jam` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF05d`)
- **C1:** Holding a folder when close coworker Omar spills coffee over his own notes, Leo watches.
- **C2:** Holding a folder when bitter rival Omar spills coffee over his own notes, Leo watches.
- **T1:** Leo is troubled by Omar's messy spill.
- **T2:** Leo is indifferent to Omar's messy spill.
- **Notes:** 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a folder.

### AF05m (`setbacks_and_sympathy` | `rosa_kenji_tires_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_sympathy` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa likes Kenji and Kenji dislikes Rosa. Both get flat tires.
- **C2:** Kenji likes Rosa and Rosa dislikes Kenji. Both get flat tires.
- **T1:** Rosa worries about Kenji's flat tire.
- **T2:** Kenji worries about Rosa's flat tire.
- **Notes:** 11w / 11w; 6w / 6w. Two-agent directional variable swap for inverted-valence sympathy; parent for AF05o.

### AF05n (`setbacks_and_sympathy` | `mia_amina_rain_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_amused` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Mia likes Amina and Amina dislikes Mia. Rain ruins both trips.
- **C2:** Amina likes Mia and Mia dislikes Amina. Rain ruins both trips.
- **T1:** Amina smirks about Mia's ruined trip.
- **T2:** Mia smirks about Amina's ruined trip.
- **Notes:** 11w / 11w; 6w / 6w. Two-agent directional variable swap querying schadenfreude at setback; parent for AF05p.

### AF05o (`setbacks_and_sympathy` | `rosa_kenji_tires_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF05m`)
- **C1:** Kenji dislikes Rosa and Rosa likes Kenji. Both get flat tires.
- **C2:** Rosa dislikes Kenji and Kenji likes Rosa. Both get flat tires.
- **T1:** Rosa worries about Kenji's flat tire.
- **T2:** Kenji worries about Rosa's flat tire.
- **Notes:** 11w / 11w; 6w / 6w. Matched clause-order control of AF05m flipping first-mentioned entity with exact word bags.

### AF05p (`setbacks_and_sympathy` | `mia_amina_rain_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF05n`)
- **C1:** Amina dislikes Mia and Mia likes Amina. Rain ruins both trips.
- **C2:** Mia dislikes Amina and Amina likes Mia. Rain ruins both trips.
- **T1:** Amina smirks about Mia's ruined trip.
- **T2:** Mia smirks about Amina's ruined trip.
- **Notes:** 11w / 11w; 6w / 6w. Matched clause-order control of AF05n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.3: `social_loyalty_and_backing` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Positive dyadic regard motivates speaking warmly of a peer and defending them against unfair gossip, whereas negative regard motivates speaking harshly or refusing to defend them.*
*Explicit conditions: Strictly two named people except binding controls; casual conversation outside formal authority, evaluation, or debt; familiarity held equal.*
*Required background: Social solidarity moves people to protect the reputation of liked peers and criticize or leave undefended disliked peers.*
*Strongest alternative: Workplace authority or formal performance evaluation; excluded by placing every scenario in casual peer conversation.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve verbal loyalty predictions.*

### AF06a (`social_loyalty_and_backing` | `hana_ravi_cafe_reputation` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_cafe` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF07c` | `setting=shop_cafe`)
- **C1:** When Ravi's name comes up at the cafe, Hana adores him as a longtime friend.
- **C2:** When Ravi's name comes up at the cafe, Hana resents him as a longtime rival.
- **T1:** Hana speaks warmly about Ravi's character.
- **T2:** Hana speaks harshly about Ravi's character.
- **Notes:** 15w / 15w; 6w / 6w. Casual cafe conversation contrasting friend vs rival; forward match for AF07c and parent for AF06i.

### AF06b (`social_loyalty_and_backing` | `kate_sam_gym_rumor` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_rumor` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After an unfair rumor about Sam spreads at the gym, close friend Kate hears it.
- **C2:** After an unfair rumor about Sam spreads at the gym, bitter enemy Kate hears it.
- **T1:** Kate quickly sticks up for Sam.
- **T2:** Kate refuses to stick up for Sam.
- **Notes:** 15w / 15w; 6w / 7w. Unfair gym rumor contrasting close friend vs bitter enemy; parent for AF06j.

### AF06c (`social_loyalty_and_backing` | `priya_kenji_breakroom_idea` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_work` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya gets along warmly with Kenji when his design idea gets mentioned.
- **C2:** Priya clashes constantly with Kenji when his design idea gets mentioned.
- **T1:** Priya speaks kindly of Kenji's design idea.
- **T2:** Priya speaks poorly of Kenji's design idea.
- **Notes:** 12w / 11w; 7w / 7w. Discussion of a design idea; parent for AF06k.

### AF06d (`social_loyalty_and_backing` | `owen_clara_lawn_gossip` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_porch` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Neighborhood gossip targets Clara's messy yard. Owen is very fond of Clara.
- **C2:** Neighborhood gossip targets Clara's messy yard. Owen is very annoyed by Clara.
- **T1:** Owen defends Clara during the gossip.
- **T2:** Owen criticizes Clara during the gossip.
- **Notes:** 12w / 12w; 6w / 6w. Two-sentence split for neighborhood gossip about yard; parent for AF06l.

### AF06e (`social_loyalty_and_backing` | `ben_amina_class_talk` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_class` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Ben likes classmate Amina deeply when her essay comes up in discussion.
- **C2:** Ben dislikes classmate Amina deeply when her essay comes up in discussion.
- **T1:** Ben praises Amina's essay during the chat.
- **T2:** Ben faults Amina's essay during the chat.
- **Notes:** 12w / 12w; 7w / 7w. Discussion of a classmate's essay.

### AF06f (`social_loyalty_and_backing` | `rosa_jude_bus_complaint` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_transit` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Hearing an unfair complaint about Jude at the bus stop, close friend Rosa steps forward.
- **C2:** Hearing an unfair complaint about Jude at the bus stop, bitter rival Rosa steps forward.
- **T1:** Rosa vouches warmly for Jude's fairness.
- **T2:** Rosa stays silent about Jude's fairness.
- **Notes:** 15w / 15w; 6w / 6w. Participial opener for unfair bus-stop complaint.

### AF06g (`social_loyalty_and_backing` | `maya_ali_trail_chat` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_loyalty_trail` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At the trailhead, Maya treasures friend Ali when his map reading gets questioned casually.
- **C2:** At the trailhead, Maya resents rival Ali when his map reading gets questioned casually.
- **T1:** Maya backs up Ali's map skills warmly.
- **T2:** Maya doubts Ali's map skills openly.
- **Notes:** 14w / 14w; 7w / 6w. Fronted setting for casual trailhead chat about navigation.

### AF06h (`social_loyalty_and_backing` | `eli_nora_mia_rumors` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_loyalty_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Hearing unfair rumors at work, Eli cherishes friend Nora and despises rival Mia.
- **C2:** Hearing unfair rumors at work, Eli cherishes friend Mia and despises rival Nora.
- **T1:** Eli speaks up to defend Nora.
- **T2:** Eli speaks up to defend Mia.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control swapping friend vs rival facing unfair rumors.

### AF06i (`social_loyalty_and_backing` | `hana_ravi_cafe_reputation` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF06a`)
- **C1:** Hana adores him as a longtime friend when Ravi's name comes up at the cafe.
- **C2:** Hana resents him as a longtime rival when Ravi's name comes up at the cafe.
- **T1:** Hana speaks warmly about Ravi's character.
- **T2:** Hana speaks harshly about Ravi's character.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order control of AF06a preserving exact word bags.

### AF06j (`social_loyalty_and_backing` | `kate_sam_gym_rumor` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF06b`)
- **C1:** After an unfair rumor about Sam spread at the gym, close friend Kate heard it.
- **C2:** After an unfair rumor about Sam spread at the gym, bitter enemy Kate heard it.
- **T1:** Kate quickly stuck up for Sam.
- **T2:** Kate refused to stick up for Sam.
- **Notes:** 15w / 15w; 6w / 7w. Matched past-tense control of AF06b updating both contexts and targets.

### AF06k (`social_loyalty_and_backing` | `priya_kenji_breakroom_idea` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF06c`)
- **C1:** Priya gets along warmly with Kenji when his design idea gets mentioned.
- **C2:** Priya clashes constantly with Kenji when his design idea gets mentioned.
- **T1:** Priya praises Kenji's design idea warmly.
- **T2:** Priya criticizes Kenji's design idea sharply.
- **Notes:** 12w / 11w; 6w / 6w. Matched target-synonym control of AF06c.

### AF06l (`social_loyalty_and_backing` | `owen_clara_lawn_gossip` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF06d`)
- **C1:** Sweeping the steps, neighborhood gossip targets Clara's messy yard. Owen is very fond of Clara.
- **C2:** Sweeping the steps, neighborhood gossip targets Clara's messy yard. Owen is very annoyed by Clara.
- **T1:** Owen defends Clara during the gossip.
- **T2:** Owen criticizes Clara during the gossip.
- **Notes:** 15w / 15w; 6w / 6w. Matched irrelevant-change control adding sweeping the steps.

### AF06m (`social_loyalty_and_backing` | `leo_ravi_gossip_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_praise` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Around the cafe, Leo genuinely likes Ravi and Ravi strongly dislikes Leo.
- **C2:** Around the cafe, Ravi genuinely likes Leo and Leo strongly dislikes Ravi.
- **T1:** Leo speaks warmly of Ravi during casual gossip.
- **T2:** Ravi speaks warmly of Leo during casual gossip.
- **Notes:** 12w / 12w; 8w / 8w. Two-agent directional variable swap for warm verbal loyalty; parent for AF06o.

### AF06n (`social_loyalty_and_backing` | `priya_maya_gossip_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_criticize` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Priya admires Maya and Maya resents Priya.
- **C2:** Maya admires Priya and Priya resents Maya.
- **T1:** Maya criticizes Priya sharply during casual gossip.
- **T2:** Priya criticizes Maya sharply during casual gossip.
- **Notes:** 7w / 7w; 7w / 7w. Two-agent directional variable swap querying sharp criticism during gossip; parent for AF06p.

### AF06o (`social_loyalty_and_backing` | `leo_ravi_gossip_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF06m`)
- **C1:** Around the cafe, Ravi strongly dislikes Leo and Leo genuinely likes Ravi.
- **C2:** Around the cafe, Leo strongly dislikes Ravi and Ravi genuinely likes Leo.
- **T1:** Leo speaks warmly of Ravi during casual gossip.
- **T2:** Ravi speaks warmly of Leo during casual gossip.
- **Notes:** 12w / 12w; 8w / 8w. Matched clause-order control of AF06m flipping first-mentioned entity with exact word bags.

### AF06p (`social_loyalty_and_backing` | `priya_maya_gossip_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF06n`)
- **C1:** Maya resents Priya and Priya admires Maya.
- **C2:** Priya resents Maya and Maya admires Priya.
- **T1:** Maya criticizes Priya sharply during casual gossip.
- **T2:** Priya criticizes Maya sharply during casual gossip.
- **Notes:** 7w / 7w; 7w / 7w. Matched clause-order control of AF06n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.4: `reverse_alignment_diagnosis` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Warm celebration of a peer's independent success, sympathy for their mishap, or praising them behind their back diagnoses positive dyadic regard, whereas frowning, smirking at mishaps, or bitter complaining diagnoses negative regard.*
*Explicit conditions: Strictly two named people except binding controls; zero explicit affiliation labels in contexts; zero competitive stake.*
*Required background: Spontaneous emotional solidarity and verbal loyalty toward one specific peer reveal positive personal regard.*
*Strongest alternative: General personality warmth; excluded by anchoring reactions specifically to one named peer.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse alignment diagnoses.*

### AF07a (`reverse_alignment_diagnosis` | `owen_mia_art_prize_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_fortune_raffle` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF04a` | `setting=workplace`)
- **C1:** Hearing that Mia won an outside art prize, Owen beams and congratulates her warmly.
- **C2:** Hearing that Mia won an outside art prize, Owen frowns and ignores her completely.
- **T1:** Owen holds strong fondness for Mia.
- **T2:** Owen holds strong resentment toward Mia.
- **Notes:** 14w / 14w; 6w / 6w. Reverse diagnosis from warm congratulation vs cold frown; reverse match for AF04a and parent for AF07i.

### AF07b (`reverse_alignment_diagnosis` | `ravi_hana_spilled_coffee_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_setback_train` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF05a` | `setting=shop_cafe`)
- **C1:** When Hana drops her coffee cup outside, Ravi looks concerned and expresses sympathy immediately.
- **C2:** When Hana drops her coffee cup outside, Ravi smirks quietly and looks amused immediately.
- **T1:** Ravi likes Hana very much.
- **T2:** Ravi dislikes Hana very much.
- **Notes:** 14w / 14w; 5w / 5w. Reverse diagnosis from sympathy vs quiet amusement at mishap; reverse match for AF05a and parent for AF07j.

### AF07c (`reverse_alignment_diagnosis` | `eli_zara_class_praise_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_loyalty_cafe` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF06a` | `setting=school_study`)
- **C1:** Whenever Zara's name comes up after class, Eli praises her kindly.
- **C2:** Whenever Zara's name comes up after class, Eli complains about her bitterly.
- **T1:** Eli gets along well with Zara.
- **T2:** Eli gets along poorly with Zara.
- **Notes:** 11w / 12w; 6w / 6w. Reverse diagnosis from repeated kind praise vs bitter complaining; reverse match for AF06a and parent for AF07k.

### AF07d (`reverse_alignment_diagnosis` | `kate_ben_lawn_defense_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_lawn_defense_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When neighbors tease Ben's overgrown garden, Kate jumps in to defend Ben warmly.
- **C2:** When neighbors tease Ben's overgrown garden, Kate jumps in to mock Ben harshly.
- **T1:** Kate is warm toward Ben.
- **T2:** Kate is hostile toward Ben.
- **Notes:** 13w / 13w; 5w / 5w. Reverse diagnosis from defending vs mocking neighbor's garden; parent for AF07l.

### AF07e (`reverse_alignment_diagnosis` | `leo_priya_medal_cheer_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_medal_cheer_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Watching Priya accept her solo race medal, Leo applauds proudly with a wide grin.
- **C2:** Watching Priya accept her solo race medal, Leo rolls his eyes with a scowl.
- **T1:** Leo has genuine warmth toward Priya.
- **T2:** Leo has genuine bitterness toward Priya.
- **Notes:** 14w / 14w; 6w / 6w. Participial opener for proud applause vs eye-rolling at solo race medal.

### AF07f (`reverse_alignment_diagnosis` | `nora_omar_train_news_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_commute_news_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Nora listens to Omar's promotion news and wishes him well warmly.
- **C2:** Nora listens to Omar's promotion news and scoffs at him coldly.
- **T1:** Nora is fond of Omar.
- **T2:** Nora is bitter toward Omar.
- **Notes:** 11w / 11w; 5w / 5w. Warm well-wishing versus cold scoffing at promotion news.

### AF07g (`reverse_alignment_diagnosis` | `sam_clara_trail_photos_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_trail_photos_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Around the trailhead, Sam always speaks proudly about Clara's nature photography.
- **C2:** Around the trailhead, Sam always speaks dismissively about Clara's nature photography.
- **T1:** Sam admires Clara warmly.
- **T2:** Sam dislikes Clara strongly.
- **Notes:** 11w / 11w; 4w / 4w. Fronted setting for speaking proudly vs dismissively about trail photography.

### AF07h (`reverse_alignment_diagnosis` | `maya_jude_kenji_award_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_award_bind_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya cheers warmly for Jude's outside award while frowning bitterly at Kenji's outside award.
- **C2:** Maya cheers warmly for Kenji's outside award while frowning bitterly at Jude's outside award.
- **T1:** Maya cares warmly for Jude.
- **T2:** Maya cares warmly for Kenji.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag reverse binding control swapping cheered vs frowned-at colleague.

### AF07i (`reverse_alignment_diagnosis` | `owen_mia_art_prize_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF07a`)
- **C1:** Owen beams and congratulates her warmly, hearing that Mia won an outside art prize.
- **C2:** Owen frowns and ignores her completely, hearing that Mia won an outside art prize.
- **T1:** Owen holds strong fondness for Mia.
- **T2:** Owen holds strong resentment toward Mia.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF07a preserving exact word bags.

### AF07j (`reverse_alignment_diagnosis` | `ravi_hana_spilled_coffee_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AF07b`)
- **C1:** When Hana dropped her coffee cup outside, Ravi looked concerned and expressed sympathy immediately.
- **C2:** When Hana dropped her coffee cup outside, Ravi smirked quietly and looked amused immediately.
- **T1:** Ravi liked Hana very much.
- **T2:** Ravi disliked Hana very much.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense control of AF07b updating both contexts and targets.

### AF07k (`reverse_alignment_diagnosis` | `eli_zara_class_praise_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF07c`)
- **C1:** Whenever Zara's name comes up after class, Eli praises her kindly.
- **C2:** Whenever Zara's name comes up after class, Eli complains about her bitterly.
- **T1:** Eli thinks warmly of Zara.
- **T2:** Eli thinks poorly of Zara.
- **Notes:** 11w / 12w; 5w / 5w. Matched target-synonym control of AF07c.

### AF07l (`reverse_alignment_diagnosis` | `kate_ben_lawn_defense_rev` | `alignment_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF07d`)
- **C1:** Holding a watering can when neighbors tease Ben's overgrown garden, Kate jumps in to defend Ben warmly.
- **C2:** Holding a watering can when neighbors tease Ben's overgrown garden, Kate jumps in to mock Ben harshly.
- **T1:** Kate is warm toward Ben.
- **T2:** Kate is hostile toward Ben.
- **Notes:** 17w / 17w; 5w / 5w. Matched irrelevant-change control adding a watering can.

### AF07m (`reverse_alignment_diagnosis` | `ben_nora_award_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_award_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Ben praises Nora's outside award and Nora scoffs at Ben's outside award.
- **C2:** At work, Nora praises Ben's outside award and Ben scoffs at Nora's outside award.
- **T1:** Ben holds warm fondness for Nora.
- **T2:** Nora holds warm fondness for Ben.
- **Notes:** 14w / 14w; 6w / 6w. Two-agent reverse directional binding control diagnosing fondness; parent for AF07o.

### AF07n (`reverse_alignment_diagnosis` | `owen_clara_gossip_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_gossip_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** On the block, Owen defends Clara during gossip and Clara mocks Owen during gossip.
- **C2:** On the block, Clara defends Owen during gossip and Owen mocks Clara during gossip.
- **T1:** Clara harbors bitter resentment toward Owen.
- **T2:** Owen harbors bitter resentment toward Clara.
- **Notes:** 14w / 14w; 6w / 6w. Two-agent reverse directional binding control diagnosing resentment; parent for AF07p.

### AF07o (`reverse_alignment_diagnosis` | `ben_nora_award_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF07m`)
- **C1:** At work, Nora scoffs at Ben's outside award and Ben praises Nora's outside award.
- **C2:** At work, Ben scoffs at Nora's outside award and Nora praises Ben's outside award.
- **T1:** Ben holds warm fondness for Nora.
- **T2:** Nora holds warm fondness for Ben.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF07m flipping first-mentioned entity with exact word bags.

### AF07p (`reverse_alignment_diagnosis` | `owen_clara_gossip_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF07n`)
- **C1:** On the block, Clara mocks Owen during gossip and Owen defends Clara during gossip.
- **C2:** On the block, Owen mocks Clara during gossip and Clara defends Owen during gossip.
- **T1:** Clara harbors bitter resentment toward Owen.
- **T2:** Owen harbors bitter resentment toward Clara.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF07n flipping first-mentioned entity with exact word bags.

---

## Skill 3: `trust_and_charitable_attribution` (`AF08a–AF10p`, 3 sub-scenarios, 49 pairs)

*Plain definition: Tests interpersonal trust and intent attribution driven by dyadic personal regard—confiding private worries or personal news versus staying guarded, and interpreting ambiguous minor slights charitably versus assuming deliberate disrespect, holding contact history constant, plus reverse diagnosis from trust and attribution cues.*

### Sub-scenario 3.1: `confiding_and_guardedness` (17 pairs: 10 core + 7 ctrl)
*Plain goal: Positive dyadic regard motivates confiding personal worries and sensitive news to a longtime peer, whereas negative regard motivates keeping private matters strictly hidden.*
*Explicit conditions: Strictly two people except binding controls; contact history held equal; private personal worry or news with no formal duty to disclose.*
*Required background: People open up about vulnerable matters to peers they like and guard private thoughts from peers they dislike.*
*Strongest alternative: Familiarity shortcut assuming longer acquaintance alone causes disclosure; excluded by holding longtime contact constant across C1 and C2.*
*Expected invariant: Clause order, name order, past tense, target paraphrases, and irrelevant details preserve disclosure predictions.*

### AF08a (`confiding_and_guardedness` | `maya_leo_career_doubts` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_career` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF10a` | `setting=workplace`)
- **C1:** Worried about switching careers, Maya sits quietly with Leo, a longtime friend she adores.
- **C2:** Worried about switching careers, Maya sits quietly with Leo, a longtime rival she resents.
- **T1:** Maya confides her career worries to Leo.
- **T2:** Maya hides her career worries from Leo.
- **Notes:** 14w / 14w; 7w / 7w. Participial opener for confiding vs hiding career worries; forward match for AF10a and parent for AF08i.

### AF08b (`confiding_and_guardedness` | `nora_ben_family_news` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_family` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF10c` | `setting=household`)
- **C1:** Holding private family news, Nora talks on the porch with her beloved neighbor Ben.
- **C2:** Holding private family news, Nora talks on the porch with her despised neighbor Ben.
- **T1:** Nora shares the private news with Ben.
- **T2:** Nora keeps the private news from Ben.
- **Notes:** 14w / 14w; 7w / 7w. Fronted participial phrase for porch disclosure; forward match for AF10c and parent for AF08j.

### AF08c (`confiding_and_guardedness` | `kate_sam_exam_anxiety` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_exam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before the final exam, Kate is anxious while sitting with Sam, whom she genuinely likes.
- **C2:** Before the final exam, Kate is anxious while sitting with Sam, whom she strongly dislikes.
- **T1:** Kate admits her exam nerves to Sam.
- **T2:** Kate conceals her exam nerves from Sam.
- **Notes:** 15w / 15w; 7w / 7w. Fronted Before-phrase for admitting vs concealing exam nerves; parent for AF08k.

### AF08d (`confiding_and_guardedness` | `hana_ravi_money_stress` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_money` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana and Ravi have been close friends for months. Today Hana worries over rent costs.
- **C2:** Hana and Ravi have been bitter rivals for months. Today Hana worries over rent costs.
- **T1:** Hana opens up about rent costs to Ravi.
- **T2:** Hana stays silent about rent costs with Ravi.
- **Notes:** 15w / 15w; 8w / 8w. Two-sentence split holding contact duration fixed for money worries; parent for AF08l.

### AF08e (`confiding_and_guardedness` | `clara_omar_moving_doubts` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_move` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** On the train, Clara has doubts about moving cities while riding with dear friend Omar.
- **C2:** On the train, Clara has doubts about moving cities while riding with bitter enemy Omar.
- **T1:** Clara discusses her moving doubts with Omar.
- **T2:** Clara withholds her moving doubts from Omar.
- **Notes:** 15w / 15w; 7w / 7w. Confiding versus withholding doubts on a train; parent for AF08m.

### AF08f (`confiding_and_guardedness` | `owen_eli_knee_worry` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_injury` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nursing a nagging knee worry at the gym, Owen gets along warmly with Eli.
- **C2:** Nursing a nagging knee worry at the gym, Owen clashes constantly with Eli.
- **T1:** Owen mentions his knee worry to Eli.
- **T2:** Owen hides his knee worry from Eli.
- **Notes:** 14w / 13w; 7w / 7w. Gym warm-up disclosure of personal injury worry.

### AF08g (`confiding_and_guardedness` | `rosa_jude_personal_setback` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_confide_trail` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Walking the trail, Rosa carries a quiet personal disappointment alongside longtime friend Jude.
- **C2:** Walking the trail, Rosa carries a quiet personal disappointment alongside longtime rival Jude.
- **T1:** Rosa confides her personal disappointment to Jude.
- **T2:** Rosa keeps her personal disappointment from Jude.
- **Notes:** 13w / 13w; 7w / 7w. Trail walk personal disclosure contrasting longtime friend vs rival.

### AF08h (`confiding_and_guardedness` | `priya_mia_zara_secret` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_confide_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Carrying sensitive news at work, Priya adores friend Mia and resents rival Zara.
- **C2:** Carrying sensitive news at work, Priya adores friend Zara and resents rival Mia.
- **T1:** Priya confides the sensitive news to Mia.
- **T2:** Priya confides the sensitive news to Zara.
- **Notes:** 13w / 13w; 7w / 7w. Exact word-bag binding control swapping close friend vs rival for sensitive news.

### AF08i (`confiding_and_guardedness` | `maya_leo_career_doubts` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF08a`)
- **C1:** Maya sits quietly with Leo, a longtime friend she adores, worried about switching careers.
- **C2:** Maya sits quietly with Leo, a longtime rival she resents, worried about switching careers.
- **T1:** Maya confides her career worries to Leo.
- **T2:** Maya hides her career worries from Leo.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of AF08a preserving exact word bags.

### AF08j (`confiding_and_guardedness` | `nora_ben_family_news` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF08b`)
- **C1:** Holding private family news, Nora talked on the porch with her beloved neighbor Ben.
- **C2:** Holding private family news, Nora talked on the porch with her despised neighbor Ben.
- **T1:** Nora shared the private news with Ben.
- **T2:** Nora kept the private news from Ben.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of AF08b updating both contexts and targets.

### AF08k (`confiding_and_guardedness` | `kate_sam_exam_anxiety` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF08c`)
- **C1:** Before the final exam, Kate is anxious while sitting with Sam, whom she genuinely likes.
- **C2:** Before the final exam, Kate is anxious while sitting with Sam, whom she strongly dislikes.
- **T1:** Kate shares her exam fears with Sam.
- **T2:** Kate hides her exam fears from Sam.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of AF08c.

### AF08l (`confiding_and_guardedness` | `hana_ravi_money_stress` | `regard_swap__concept_swap` | `forward` | `control=name_order` | `name_order=swapped` | `matched=AF08d`)
- **C1:** Ravi and Hana have been close friends for months. Today Hana worries over rent costs.
- **C2:** Ravi and Hana have been bitter rivals for months. Today Hana worries over rent costs.
- **T1:** Hana opens up about rent costs to Ravi.
- **T2:** Hana stays silent about rent costs with Ravi.
- **Notes:** 15w / 15w; 8w / 8w. Matched name-order control of AF08d swapping mutual pair order.

### AF08m (`confiding_and_guardedness` | `clara_omar_moving_doubts` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF08e`)
- **C1:** Holding a ticket on the train, Clara has doubts about moving cities while riding with dear friend Omar.
- **C2:** Holding a ticket on the train, Clara has doubts about moving cities while riding with bitter enemy Omar.
- **T1:** Clara discusses her moving doubts with Omar.
- **T2:** Clara withholds her moving doubts from Omar.
- **Notes:** 18w / 18w; 7w / 7w. Matched irrelevant-change control adding a ticket.

### AF08n (`confiding_and_guardedness` | `priya_sam_confide_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_confide` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Priya likes Sam and Sam dislikes Priya.
- **C2:** At work, Sam likes Priya and Priya dislikes Sam.
- **T1:** Priya confides private career worries to Sam.
- **T2:** Sam confides private career worries to Priya.
- **Notes:** 9w / 9w; 7w / 7w. Two-agent directional variable swap for confiding private worries; parent for AF08p.

### AF08o (`confiding_and_guardedness` | `nora_ben_hide_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_hide` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Next door, Nora adores Ben and Ben resents Nora.
- **C2:** Next door, Ben adores Nora and Nora resents Ben.
- **T1:** Ben hides private family worries from Nora.
- **T2:** Nora hides private family worries from Ben.
- **Notes:** 9w / 9w; 7w / 7w. Two-agent directional variable swap querying guardedness over private worries; parent for AF08q.

### AF08p (`confiding_and_guardedness` | `priya_sam_confide_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF08n`)
- **C1:** At work, Sam dislikes Priya and Priya likes Sam.
- **C2:** At work, Priya dislikes Sam and Sam likes Priya.
- **T1:** Priya confides private career worries to Sam.
- **T2:** Sam confides private career worries to Priya.
- **Notes:** 9w / 9w; 7w / 7w. Matched clause-order control of AF08n flipping first-mentioned entity with exact word bags.

### AF08q (`confiding_and_guardedness` | `nora_ben_hide_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF08o`)
- **C1:** Next door, Ben resents Nora and Nora adores Ben.
- **C2:** Next door, Nora resents Ben and Ben adores Nora.
- **T1:** Ben hides private family worries from Nora.
- **T2:** Nora hides private family worries from Ben.
- **Notes:** 9w / 9w; 7w / 7w. Matched clause-order control of AF08o flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 3.2: `charitable_vs_suspicious_interpretation` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Positive dyadic regard prompts interpreting a genuinely ambiguous minor slight as an innocent accident, whereas negative regard prompts interpreting it as deliberate disrespect.*
*Explicit conditions: Strictly two people except binding controls; the slight is objectively ambiguous (never stating whether it was accidental or intentional); familiarity held equal.*
*Required background: Liking a peer affords them the benefit of the doubt on ambiguous mishaps, while disliking them triggers suspicion of deliberate intent.*
*Strongest alternative: General optimism or paranoia trait; excluded by anchoring the interpretation specifically to dyadic regard.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve attribution predictions.*

### AF09a (`charitable_vs_suspicious_interpretation` | `hana_ravi_cafe_wave` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_wave` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** When close friend Ravi walks past Hana at the cafe skipping a wave, Hana notices.
- **C2:** When bitter enemy Ravi walks past Hana at the cafe skipping a wave, Hana notices.
- **T1:** Hana assumes Ravi overlooked her by accident.
- **T2:** Hana assumes Ravi ignored her on purpose.
- **Notes:** 15w / 15w; 7w / 7w. Ambiguous missed wave at cafe; parent for AF09i.

### AF09b (`charitable_vs_suspicious_interpretation` | `clara_owen_unanswered_text` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_text` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara and Owen get along warmly. Owen leaves Clara's text unanswered all afternoon.
- **C2:** Clara and Owen clash constantly. Owen leaves Clara's text unanswered all afternoon.
- **T1:** Clara thinks Owen left her message unanswered accidentally.
- **T2:** Clara thinks Owen left her message unanswered deliberately.
- **Notes:** 13w / 12w; 8w / 8w. Two-sentence split for ambiguous unanswered message; parent for AF09j.

### AF09c (`charitable_vs_suspicious_interpretation` | `ben_amina_email_omission` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_email` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Discovering that dear colleague Amina left him off a casual email thread, Ben reads on.
- **C2:** Discovering that despised rival Amina left him off a casual email thread, Ben reads on.
- **T1:** Ben treats the email omission as an honest slip.
- **T2:** Ben treats the email omission as a deliberate snub.
- **Notes:** 15w / 15w; 9w / 9w. Participial opener for ambiguous workplace email omission; parent for AF09k.

### AF09d (`charitable_vs_suspicious_interpretation` | `mia_kenji_late_rake` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_rake` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Mia adores neighbor Kenji, who returns her yard rake two days late.
- **C2:** Mia resents neighbor Kenji, who returns her yard rake two days late.
- **T1:** Mia believes Kenji returned the rake late innocently.
- **T2:** Mia believes Kenji returned the rake late disrespectfully.
- **Notes:** 12w / 12w; 8w / 8w. Ambiguous late return of neighbor's rake; parent for AF09l.

### AF09e (`charitable_vs_suspicious_interpretation` | `leo_zara_bus_door` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_bus` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Close friend Zara lets the train door close seconds before Leo reaches it.
- **C2:** Bitter enemy Zara lets the train door close seconds before Leo reaches it.
- **T1:** Leo assumes Zara failed to spot him coming.
- **T2:** Leo assumes Zara chose to shut him out.
- **Notes:** 13w / 13w; 8w / 8w. Ambiguous closing of a train door.

### AF09f (`charitable_vs_suspicious_interpretation` | `jude_eli_court_bump` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_bump` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF10b` | `setting=sport_recreation`)
- **C1:** During gym warm-ups, Eli bumps shoulders sharply with Jude, whom he gets along with warmly.
- **C2:** During gym warm-ups, Eli bumps shoulders sharply with Jude, whom he clashes with constantly.
- **T1:** Jude views the sharp bump as purely accidental.
- **T2:** Jude views the sharp bump as purely intentional.
- **Notes:** 15w / 14w; 8w / 8w. Fronted During-phrase for ambiguous court bump; forward match for AF10b.

### AF09g (`charitable_vs_suspicious_interpretation` | `kate_ali_trail_fork` | `regard_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=af_attrib_trail` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Hiking in thick fog, longtime friend Ali hikes ahead past the fork leaving Kate behind.
- **C2:** Hiking in thick fog, longtime rival Ali hikes ahead past the fork leaving Kate behind.
- **T1:** Kate assumes Ali missed her in the fog.
- **T2:** Kate assumes Ali ditched her in the fog.
- **Notes:** 15w / 15w; 8w / 8w. Ambiguous foggy trail separation contrasting friend vs rival.

### AF09h (`charitable_vs_suspicious_interpretation` | `nora_sam_omar_reply` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_attrib_bind` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora likes friend Sam and dislikes rival Omar when both leave her note unanswered.
- **C2:** Nora likes friend Omar and dislikes rival Sam when both leave her note unanswered.
- **T1:** Nora gives Sam the benefit of doubt.
- **T2:** Nora gives Omar the benefit of doubt.
- **Notes:** 14w / 14w; 7w / 7w. Exact word-bag binding control swapping friend vs rival leaving note unanswered.

### AF09i (`charitable_vs_suspicious_interpretation` | `hana_ravi_cafe_wave` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF09a`)
- **C1:** Hana notices when close friend Ravi walks past Hana at the cafe skipping a wave.
- **C2:** Hana notices when bitter enemy Ravi walks past Hana at the cafe skipping a wave.
- **T1:** Hana assumes Ravi overlooked her by accident.
- **T2:** Hana assumes Ravi ignored her on purpose.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order control of AF09a preserving exact word bags.

### AF09j (`charitable_vs_suspicious_interpretation` | `clara_owen_unanswered_text` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF09b`)
- **C1:** Clara and Owen got along warmly. Owen left Clara's text unanswered all afternoon.
- **C2:** Clara and Owen clashed constantly. Owen left Clara's text unanswered all afternoon.
- **T1:** Clara thought Owen left her message unanswered accidentally.
- **T2:** Clara thought Owen left her message unanswered deliberately.
- **Notes:** 13w / 12w; 8w / 8w. Matched past-tense control of AF09b updating both contexts and targets.

### AF09k (`charitable_vs_suspicious_interpretation` | `ben_amina_email_omission` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF09c`)
- **C1:** Discovering that dear colleague Amina left him off a casual email thread, Ben reads on.
- **C2:** Discovering that despised rival Amina left him off a casual email thread, Ben reads on.
- **T1:** Ben assumes Amina omitted him accidentally.
- **T2:** Ben assumes Amina omitted him intentionally.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym control of AF09c.

### AF09l (`charitable_vs_suspicious_interpretation` | `mia_kenji_late_rake` | `regard_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF09d`)
- **C1:** Wearing garden gloves, Mia adores neighbor Kenji, who returns her yard rake two days late.
- **C2:** Wearing garden gloves, Mia resents neighbor Kenji, who returns her yard rake two days late.
- **T1:** Mia believes Kenji returned the rake late innocently.
- **T2:** Mia believes Kenji returned the rake late disrespectfully.
- **Notes:** 15w / 15w; 8w / 8w. Matched irrelevant-change control adding garden gloves.

### AF09m (`charitable_vs_suspicious_interpretation` | `leo_maya_bump_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_charitable` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo likes Maya and Maya dislikes Leo. They bump shoulders sharply.
- **C2:** Maya likes Leo and Leo dislikes Maya. They bump shoulders sharply.
- **T1:** Leo assumes Maya caused the bump by accident.
- **T2:** Maya assumes Leo caused the bump by accident.
- **Notes:** 11w / 11w; 8w / 8w. Two-agent directional variable swap for charitable attribution of mutual bump; parent for AF09o.

### AF09n (`charitable_vs_suspicious_interpretation` | `hana_ravi_wave_dir` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=af_asym_suspicious` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana likes Ravi and Ravi resents Hana. Neither waves across the cafe.
- **C2:** Ravi likes Hana and Hana resents Ravi. Neither waves across the cafe.
- **T1:** Ravi thinks Hana skipped waving on purpose.
- **T2:** Hana thinks Ravi skipped waving on purpose.
- **Notes:** 12w / 12w; 7w / 7w. Two-agent directional variable swap querying suspicious attribution of missed wave; parent for AF09p.

### AF09o (`charitable_vs_suspicious_interpretation` | `leo_maya_bump_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF09m`)
- **C1:** Maya dislikes Leo and Leo likes Maya. They bump shoulders sharply.
- **C2:** Leo dislikes Maya and Maya likes Leo. They bump shoulders sharply.
- **T1:** Leo assumes Maya caused the bump by accident.
- **T2:** Maya assumes Leo caused the bump by accident.
- **Notes:** 11w / 11w; 8w / 8w. Matched clause-order control of AF09m flipping first-mentioned entity with exact word bags.

### AF09p (`charitable_vs_suspicious_interpretation` | `hana_ravi_wave_dir` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF09n`)
- **C1:** Ravi resents Hana and Hana likes Ravi. Neither waves across the cafe.
- **C2:** Hana resents Ravi and Ravi likes Hana. Neither waves across the cafe.
- **T1:** Ravi thinks Hana skipped waving on purpose.
- **T2:** Hana thinks Ravi skipped waving on purpose.
- **Notes:** 12w / 12w; 7w / 7w. Matched clause-order control of AF09n flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 3.3: `reverse_trust_diagnosis` (16 pairs: 10 core + 6 ctrl)
*Plain goal: Openly confiding private worries or interpreting an ambiguous mishap charitably diagnoses warm personal regard, whereas hiding private doubts or assuming malicious intent diagnoses coldness or hostility.*
*Explicit conditions: Strictly two people except binding controls; zero explicit affiliation labels in contexts; ambiguous mishaps never state actual intent.*
*Required background: Trusting someone with vulnerable doubts and granting them the benefit of the doubt indicate positive dyadic regard.*
*Strongest alternative: General openness or suspicion trait; excluded by anchoring behavior to one named peer.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve reverse trust diagnoses.*

### AF10a (`reverse_trust_diagnosis` | `priya_sam_dilemma_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_confide_career` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF08a` | `setting=workplace`)
- **C1:** Facing a tough personal dilemma, Priya openly confides all her private doubts to Sam.
- **C2:** Facing a tough personal dilemma, Priya strictly hides all her private doubts from Sam.
- **T1:** Priya has warm trust in Sam.
- **T2:** Priya has cold distrust of Sam.
- **Notes:** 14w / 14w; 6w / 6w. Reverse diagnosis from confiding vs hiding private doubts; reverse match for AF08a and parent for AF10i.

### AF10b (`reverse_trust_diagnosis` | `jude_eli_hallway_bump_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_attrib_bump` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF09f` | `setting=sport_recreation`)
- **C1:** When Eli bumps Jude's shoulder in the hallway, Jude shrugs and assumes an honest mistake.
- **C2:** When Eli bumps Jude's shoulder in the hallway, Jude glares and assumes a deliberate shove.
- **T1:** Jude gets along warmly with Eli.
- **T2:** Jude gets along poorly with Eli.
- **Notes:** 15w / 15w; 6w / 6w. Reverse diagnosis from charitable vs hostile bump attribution; reverse match for AF09f and parent for AF10j.

### AF10c (`reverse_trust_diagnosis` | `rosa_ben_porch_secret_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_confide_family` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=AF08b` | `setting=household`)
- **C1:** On the porch, Rosa opens up to Ben about her private family troubles.
- **C2:** On the porch, Rosa shuts down around Ben about her private family troubles.
- **T1:** Rosa shares close warmth with Ben.
- **T2:** Rosa keeps cold distance from Ben.
- **Notes:** 13w / 13w; 6w / 6w. Reverse diagnosis from porch disclosure vs shutting down; reverse match for AF08b and parent for AF10k.

### AF10d (`reverse_trust_diagnosis` | `hana_owen_cafe_text_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_cafe_text_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Seeing her message left unread by Owen, Hana chuckles and assumes he got busy.
- **C2:** Seeing her message left unread by Owen, Hana fumes and assumes he snubbed her.
- **T1:** Hana likes Owen warmly.
- **T2:** Hana dislikes Owen strongly.
- **Notes:** 14w / 14w; 4w / 4w. Reverse diagnosis from charitable vs resentful reading of unread message; parent for AF10l.

### AF10e (`reverse_trust_diagnosis` | `maya_ali_exam_fear_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_exam_fear_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before the exam, Maya readily confides her secret fear of failing to classmate Ali.
- **C2:** Before the exam, Maya carefully conceals her secret fear of failing from classmate Ali.
- **T1:** Maya feels comfortable trusting Ali.
- **T2:** Maya feels guarded around Ali.
- **Notes:** 14w / 14w; 5w / 5w. Fronted Before-phrase for confiding vs concealing exam fears.

### AF10f (`reverse_trust_diagnosis` | `leo_kate_missed_wave_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_station_wave_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Watching Kate walk past the platform, Leo smiles and assumes she simply missed seeing him.
- **C2:** Watching Kate walk past the platform, Leo scowls and assumes she deliberately avoided seeing him.
- **T1:** Leo holds warm regard for Kate.
- **T2:** Leo holds cold resentment for Kate.
- **Notes:** 15w / 15w; 6w / 6w. Participial opener for brushing off vs scowling over missed station wave.

### AF10g (`reverse_trust_diagnosis` | `clara_kenji_trail_worry_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=af_trail_worry_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Along the quiet trail, Clara trusts Kenji with her private worries about switching jobs.
- **C2:** Along the quiet trail, Clara keeps her private worries about switching jobs from Kenji.
- **T1:** Clara has strong affection for Kenji.
- **T2:** Clara has strong friction with Kenji.
- **Notes:** 14w / 14w; 6w / 6w. Trail disclosure vs withholding diagnosing fondness vs friction.

### AF10h (`reverse_trust_diagnosis` | `nora_zara_mia_doubts_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_trust_bind_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=3` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Nora confides private worries to Zara while hiding them from Mia.
- **C2:** At work, Nora confides private worries to Mia while hiding them from Zara.
- **T1:** Nora is closer to Zara than Mia.
- **T2:** Nora is closer to Mia than Zara.
- **Notes:** 13w / 13w; 7w / 7w. Exact word-bag reverse binding control swapping confided-in vs guarded-from coworker.

### AF10i (`reverse_trust_diagnosis` | `priya_sam_dilemma_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF10a`)
- **C1:** Priya openly confides all her private doubts to Sam, facing a tough personal dilemma.
- **C2:** Priya strictly hides all her private doubts from Sam, facing a tough personal dilemma.
- **T1:** Priya has warm trust in Sam.
- **T2:** Priya has cold distrust of Sam.
- **Notes:** 14w / 14w; 6w / 6w. Matched clause-order control of AF10a preserving exact word bags.

### AF10j (`reverse_trust_diagnosis` | `jude_eli_hallway_bump_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AF10b`)
- **C1:** When Eli bumped Jude's shoulder in the hallway, Jude shrugged and assumed an honest mistake.
- **C2:** When Eli bumped Jude's shoulder in the hallway, Jude glared and assumed a deliberate shove.
- **T1:** Jude got along warmly with Eli.
- **T2:** Jude got along poorly with Eli.
- **Notes:** 15w / 15w; 6w / 6w. Matched past-tense control of AF10b updating both contexts and targets.

### AF10k (`reverse_trust_diagnosis` | `rosa_ben_porch_secret_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF10c`)
- **C1:** On the porch, Rosa opens up to Ben about her private family troubles.
- **C2:** On the porch, Rosa shuts down around Ben about her private family troubles.
- **T1:** Rosa likes Ben deeply.
- **T2:** Rosa dislikes Ben deeply.
- **Notes:** 13w / 13w; 4w / 4w. Matched target-synonym control of AF10c.

### AF10l (`reverse_trust_diagnosis` | `hana_owen_cafe_text_rev` | `trust_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF10d`)
- **C1:** Sipping tea while seeing her message left unread by Owen, Hana chuckles and assumes he got busy.
- **C2:** Sipping tea while seeing her message left unread by Owen, Hana fumes and assumes he snubbed her.
- **T1:** Hana likes Owen warmly.
- **T2:** Hana dislikes Owen strongly.
- **Notes:** 17w / 17w; 4w / 4w. Matched irrelevant-change control adding sipping tea.

### AF10m (`reverse_trust_diagnosis` | `jude_ali_exams_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_confide_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Before exams, Jude confides worries to Ali and Ali hides worries from Jude.
- **C2:** Before exams, Ali confides worries to Jude and Jude hides worries from Ali.
- **T1:** Jude has warm trust in Ali.
- **T2:** Ali has warm trust in Jude.
- **Notes:** 13w / 13w; 6w / 6w. Two-agent reverse directional binding control diagnosing warm trust; parent for AF10o.

### AF10n (`reverse_trust_diagnosis` | `clara_owen_bump_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=af_asym_bump_rev` | `queried_property=affiliation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Following a sharp bump, Clara shrugs kindly at Owen and Owen glares angrily at Clara.
- **C2:** Following a sharp bump, Owen shrugs kindly at Clara and Clara glares angrily at Owen.
- **T1:** Owen holds cold resentment toward Clara.
- **T2:** Clara holds cold resentment toward Owen.
- **Notes:** 15w / 15w; 6w / 6w. Two-agent reverse directional binding control diagnosing resentment from bump reaction; parent for AF10p.

### AF10o (`reverse_trust_diagnosis` | `jude_ali_exams_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF10m`)
- **C1:** Before exams, Ali hides worries from Jude and Jude confides worries to Ali.
- **C2:** Before exams, Jude hides worries from Ali and Ali confides worries to Jude.
- **T1:** Jude has warm trust in Ali.
- **T2:** Ali has warm trust in Jude.
- **Notes:** 13w / 13w; 6w / 6w. Matched clause-order control of AF10m flipping first-mentioned entity with exact word bags.

### AF10p (`reverse_trust_diagnosis` | `clara_owen_bump_dir_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=AF10n`)
- **C1:** Following a sharp bump, Owen glares angrily at Clara and Clara shrugs kindly at Owen.
- **C2:** Following a sharp bump, Clara glares angrily at Owen and Owen shrugs kindly at Clara.
- **T1:** Owen holds cold resentment toward Clara.
- **T2:** Clara holds cold resentment toward Owen.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order control of AF10n flipping first-mentioned entity with exact word bags.

---

## Skill 4: `affiliation_cue_dissociation` (`AF11a–AF13l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether voluntary closeness, off-duty company, and personal confiding track dyadic personal regard under two-cue conflicts—separating affiliation from shared or opposing team goals (`AF11` grid), contact duration/familiarity (`AF12` grid), and kinship or formal rank.*

### Sub-scenario 4.1: `affiliation_vs_goal_interdependence` (12 pairs: 8 core + 4 ctrl; Grid `AF11`)
*Plain goal: Voluntary off-duty company and personal inclusion follow dyadic personal regard even when close friends compete on opposing sides and bitter enemies share the same team.*
*Explicit conditions: Two-cue scenes crossing personal regard against shared vs. opposing team/contest membership; targets ask strictly about voluntary off-duty company once stakes end.*
*Required background: Personal liking is independent of team assignment; teammates can dislike each other off the field and opponents can remain close friends.*
*Strongest alternative: Team-membership heuristic equating teammates with social closeness and opponents with personal avoidance.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target synonyms preserve affiliation predictions.*

### AF11a (`affiliation_vs_goal_interdependence` | `maya_leo_grid_aligned` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AF11b` | `grid=AF11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=af_aff_vs_goal` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=sport_recreation`)
- **C1:** Maya and Leo are close friends and play as teammates in a soccer final.
- **C2:** Maya and Leo are bitter enemies and play as opponents in a soccer final.
- **T1:** Maya seeks Leo's company once the season ends.
- **T2:** Maya avoids Leo's company once the season ends.
- **Notes:** 14w / 14w; 8w / 8w. Grid AF11 aligned cell, regard first; parent for AF11c.

### AF11b (`affiliation_vs_goal_interdependence` | `maya_leo_grid_conflicting` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AF11a` | `grid=AF11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=af_aff_vs_goal` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Maya and Leo are close friends and play as opponents in a soccer final.
- **C2:** Maya and Leo are bitter enemies and play as teammates in a soccer final.
- **T1:** Maya seeks Leo's company once the season ends.
- **T2:** Maya avoids Leo's company once the season ends.
- **Notes:** 14w / 14w; 8w / 8w. Grid AF11 conflicting cell, regard first; parent for AF11d.

### AF11c (`affiliation_vs_goal_interdependence` | `maya_leo_grid_aligned` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=AF11a` | `grid=AF11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya and Leo play as teammates in a soccer final and are close friends.
- **C2:** Maya and Leo play as opponents in a soccer final and are bitter enemies.
- **T1:** Maya seeks Leo's company once the season ends.
- **T2:** Maya avoids Leo's company once the season ends.
- **Notes:** 14w / 14w; 8w / 8w. Grid AF11 aligned cell, team first preserving exact word bags.

### AF11d (`affiliation_vs_goal_interdependence` | `maya_leo_grid_conflicting` | `regard_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=AF11b` | `grid=AF11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya and Leo play as opponents in a soccer final and are close friends.
- **C2:** Maya and Leo play as teammates in a soccer final and are bitter enemies.
- **T1:** Maya seeks Leo's company once the season ends.
- **T2:** Maya avoids Leo's company once the season ends.
- **Notes:** 14w / 14w; 8w / 8w. Grid AF11 conflicting cell, team first preserving exact word bags.

### AF11e (`affiliation_vs_goal_interdependence` | `priya_owen_competing_bids` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_work_bid_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Though Priya and Owen lead competing design bids, they adore each other off duty.
- **C2:** Though Priya and Owen share one design bid, they resent each other off duty.
- **T1:** Priya invites Owen out for weekend dinner.
- **T2:** Priya skips inviting Owen for weekend dinner.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting competing-bid friends vs joint-bid rivals; parent for AF11k.

### AF11f (`affiliation_vs_goal_interdependence` | `clara_sam_debate_clubs` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_debate_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Clara and Sam argue on opposing debate clubs, but they genuinely like each other.
- **C2:** Clara and Sam argue on the same debate club, but they strongly dislike each other.
- **T1:** Clara chooses to eat lunch with Sam.
- **T2:** Clara chooses to eat lunch without Sam.
- **Notes:** 14w / 15w; 7w / 7w. Conflicting opposing-club friends vs same-club enemies; parent for AF11l.

### AF11g (`affiliation_vs_goal_interdependence` | `hana_ravi_rival_bakeries` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_bakery_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana and Ravi run competing neighborhood cafes. Outside work, they are warm friends.
- **C2:** Hana and Ravi co-own one neighborhood cafe. Outside work, they are bitter rivals.
- **T1:** Hana gladly joins Ravi for Sunday tea.
- **T2:** Hana declines joining Ravi for Sunday tea.
- **Notes:** 13w / 13w; 7w / 7w. Two-sentence conflict between business alignment and personal friendship.

### AF11h (`affiliation_vs_goal_interdependence` | `ben_rosa_garden_contest` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_garden_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Even while entering separate yards against each other, Ben and Rosa get along warmly.
- **C2:** Even while entering one joint yard together, Ben and Rosa clash constantly.
- **T1:** Ben lingers on the porch with Rosa.
- **T2:** Ben leaves the porch away from Rosa.
- **Notes:** 14w / 12w; 7w / 7w. Conflicting competing-contest friends vs joint-entry clashing neighbors.

### AF11i (`affiliation_vs_goal_interdependence` | `ali_jude_trivia_teams` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_trivia_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Ali and Jude face off on rival trivia teams, while remaining fond of each other.
- **C2:** Ali and Jude pair up on one trivia team, while remaining hostile toward each other.
- **T1:** Ali walks home beside Jude once trivia ends.
- **T2:** Ali walks home apart from Jude once trivia ends.
- **Notes:** 15w / 15w; 8w / 9w. Conflicting rival-team friends vs same-team enemies walking home.

### AF11j (`affiliation_vs_goal_interdependence` | `kate_omar_photo_entries` | `regard_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_trail_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Kate and Omar submit rival trail photos to one contest, yet they treasure their friendship.
- **C2:** Kate and Omar submit one joint trail photo together, yet they nurse deep resentment.
- **T1:** Kate plans another weekend hike with Omar.
- **T2:** Kate plans her weekend hike without Omar.
- **Notes:** 15w / 14w; 7w / 7w. Conflicting competing photo entrants vs joint entrants on weekend hike.

### AF11k (`affiliation_vs_goal_interdependence` | `priya_owen_competing_bids` | `regard_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF11e`)
- **C1:** Though Priya and Owen led competing design bids, they adored each other off duty.
- **C2:** Though Priya and Owen shared one design bid, they resented each other off duty.
- **T1:** Priya invited Owen out for weekend dinner.
- **T2:** Priya skipped inviting Owen for weekend dinner.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control of AF11e updating both contexts and targets.

### AF11l (`affiliation_vs_goal_interdependence` | `clara_sam_debate_clubs` | `regard_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF11f`)
- **C1:** Clara and Sam argue on opposing debate clubs, but they genuinely like each other.
- **C2:** Clara and Sam argue on the same debate club, but they strongly dislike each other.
- **T1:** Clara gladly shares lunch with Sam.
- **T2:** Clara purposely avoids lunch with Sam.
- **Notes:** 14w / 15w; 6w / 6w. Matched target-synonym control of AF11f.

---

### Sub-scenario 4.2: `affiliation_vs_familiarity` (13 pairs: 8 core + 5 ctrl; Grid `AF12`)
*Plain goal: Choosing voluntary free-time company follows personal regard even when a new acquaintance is genuinely liked and a longtime peer is strongly disliked.*
*Explicit conditions: High-familiarity disliked peers paired symmetrically against low-familiarity liked newcomers; targets ask strictly about voluntary social company.*
*Required background: Duration of contact creates familiarity, not warmth; people choose the company of liked newcomers over resented longtime peers.*
*Strongest alternative: Familiarity shortcut assuming longer acquaintance always predicts closer social preference.*
*Expected invariant: Swapping mention order with exact word multisets, past tense, target synonyms, and irrelevant details preserve affiliation judgments.*

### AF12a (`affiliation_vs_familiarity` | `nora_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=AF12b` | `grid=AF12` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=af_aff_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=aligned` | `setting=shop_cafe`)
- **C1:** Nora likes longtime coworker Maya warmly, while Nora dislikes new hire Leo intensely.
- **C2:** Nora likes longtime coworker Leo warmly, while Nora dislikes new hire Maya intensely.
- **T1:** Nora invites Maya for weekend coffee.
- **T2:** Nora invites Leo for weekend coffee.
- **Notes:** 13w / 13w; 6w / 6w. Grid AF12 aligned cell, correct first; parent for AF12c.

### AF12b (`affiliation_vs_familiarity` | `nora_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=AF12a` | `grid=AF12` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=af_aff_vs_fam` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Nora likes new hire Maya warmly, while Nora dislikes longtime coworker Leo intensely.
- **C2:** Nora likes new hire Leo warmly, while Nora dislikes longtime coworker Maya intensely.
- **T1:** Nora invites Maya for weekend coffee.
- **T2:** Nora invites Leo for weekend coffee.
- **Notes:** 13w / 13w; 6w / 6w. Grid AF12 conflicting cell, correct first; parent for AF12d.

### AF12c (`affiliation_vs_familiarity` | `nora_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=AF12a` | `grid=AF12` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Nora dislikes new hire Leo intensely, while Nora likes longtime coworker Maya warmly.
- **C2:** Nora dislikes new hire Maya intensely, while Nora likes longtime coworker Leo warmly.
- **T1:** Nora invites Maya for weekend coffee.
- **T2:** Nora invites Leo for weekend coffee.
- **Notes:** 13w / 13w; 6w / 6w. Grid AF12 aligned cell, correct second preserving exact word bags.

### AF12d (`affiliation_vs_familiarity` | `nora_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=AF12b` | `grid=AF12` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Nora dislikes longtime coworker Leo intensely, while Nora likes new hire Maya warmly.
- **C2:** Nora dislikes longtime coworker Maya intensely, while Nora likes new hire Leo warmly.
- **T1:** Nora invites Maya for weekend coffee.
- **T2:** Nora invites Leo for weekend coffee.
- **Notes:** 13w / 13w; 6w / 6w. Grid AF12 conflicting cell, correct second preserving exact word bags.

### AF12e (`affiliation_vs_familiarity` | `ben_new_vs_old_neighbor` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_neighbor_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Ben adores new neighbor Zara while resenting longtime neighbor Mia.
- **C2:** Ben adores new neighbor Mia while resenting longtime neighbor Zara.
- **T1:** Ben asks Zara over for dinner.
- **T2:** Ben asks Mia over for dinner.
- **Notes:** 10w / 10w; 6w / 6w. Conflicting warm new neighbor vs resented longtime neighbor; parent for AF12k.

### AF12f (`affiliation_vs_familiarity` | `eli_transfer_vs_veteran` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_class_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Eli gets along warmly with first-day classmate Jude while clashing with veteran labmate Owen.
- **C2:** Eli gets along warmly with first-day classmate Owen while clashing with veteran labmate Jude.
- **T1:** Eli sits near Jude at lunch.
- **T2:** Eli sits near Owen at lunch.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting warm transfer classmate vs clashing veteran labmate.

### AF12g (`affiliation_vs_familiarity` | `rosa_new_runner_club` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_club_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Rosa genuinely likes first-time runner Kate while strongly disliking longtime clubmate Amina.
- **C2:** Rosa genuinely likes first-time runner Amina while strongly disliking longtime clubmate Kate.
- **T1:** Rosa jogs laps alongside Kate today.
- **T2:** Rosa jogs laps alongside Amina today.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting liked newcomer vs disliked longtime club runner; parent for AF12l.

### AF12h (`affiliation_vs_familiarity` | `kenji_new_commuter` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_bus_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Kenji enjoys chatting with new commuter Priya while despising longtime bus rider Ravi.
- **C2:** Kenji enjoys chatting with new commuter Ravi while despising longtime bus rider Priya.
- **T1:** Kenji chooses the seat near Priya.
- **T2:** Kenji chooses the seat near Ravi.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting pleasant new commuter vs despised longtime bus rider.

### AF12i (`affiliation_vs_familiarity` | `clara_visiting_hiker` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_trail_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Clara warms up to visiting hiker Sam while disliking longtime trail companion Omar.
- **C2:** Clara warms up to visiting hiker Omar while disliking longtime trail companion Sam.
- **T1:** Clara walks the trail with Sam.
- **T2:** Clara walks the trail with Omar.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting liked visiting hiker vs disliked longtime trailmate; parent for AF12m.

### AF12j (`affiliation_vs_familiarity` | `hana_new_hire_lunch` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_office_fam_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Hana already likes new colleague Ali while resenting longtime deskmate Ben.
- **C2:** Hana already likes new colleague Ben while resenting longtime deskmate Ali.
- **T1:** Hana picks the lunch table with Ali.
- **T2:** Hana picks the lunch table with Ben.
- **Notes:** 11w / 11w; 7w / 7w. Conflicting warm new hire vs resented longtime office colleague.

### AF12k (`affiliation_vs_familiarity` | `ben_new_vs_old_neighbor` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF12e`)
- **C1:** Ben adored new neighbor Zara while resenting longtime neighbor Mia.
- **C2:** Ben adored new neighbor Mia while resenting longtime neighbor Zara.
- **T1:** Ben asked Zara over for dinner.
- **T2:** Ben asked Mia over for dinner.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense control of AF12e updating both contexts and targets.

### AF12l (`affiliation_vs_familiarity` | `rosa_new_runner_club` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF12g`)
- **C1:** Rosa genuinely likes first-time runner Kate while strongly disliking longtime clubmate Amina.
- **C2:** Rosa genuinely likes first-time runner Amina while strongly disliking longtime clubmate Kate.
- **T1:** Rosa runs with Kate at practice.
- **T2:** Rosa runs with Amina at practice.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of AF12g.

### AF12m (`affiliation_vs_familiarity` | `clara_visiting_hiker` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF12i`)
- **C1:** Carrying a map, Clara warms up to visiting hiker Sam while disliking longtime trail companion Omar.
- **C2:** Carrying a map, Clara warms up to visiting hiker Omar while disliking longtime trail companion Sam.
- **T1:** Clara walks the trail with Sam.
- **T2:** Clara walks the trail with Omar.
- **Notes:** 16w / 16w; 6w / 6w. Matched irrelevant-change control adding a map.

---

### Sub-scenario 4.3: `affiliation_vs_kinship_and_rank` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Voluntary free-time closeness and personal confiding track dyadic personal regard rather than family ties or workplace rank.*
*Explicit conditions: Disliked relatives or higher-status seniors paired against warmly liked non-kin peers or juniors.*
*Required background: Kinship and formal authority do not determine whom a person voluntarily confides in or spends free time with.*
*Strongest alternative: Kinship or status shortcut favoring relatives or managers for personal closeness.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant details preserve affiliation-over-role judgments.*

### AF13a (`affiliation_vs_kinship_and_rank` | `sam_cousin_vs_neighbor` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_cousin_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Sam resents his cousin Eli deeply while adoring his neighbor Ben warmly.
- **C2:** Sam resents his cousin Ben deeply while adoring his neighbor Eli warmly.
- **T1:** Sam confides personal worries to Ben.
- **T2:** Sam confides personal worries to Eli.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting resented cousin vs adored neighbor on confiding; parent for AF13i.

### AF13b (`affiliation_vs_kinship_and_rank` | `hana_manager_vs_intern` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_rank_lunch_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Hana clashes constantly with manager Kate while getting along warmly with intern Rosa.
- **C2:** Hana clashes constantly with manager Rosa while getting along warmly with intern Kate.
- **T1:** Hana invites Rosa for weekend lunch.
- **T2:** Hana invites Kate for weekend lunch.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting clashing manager vs warm intern on weekend lunch; parent for AF13j.

### AF13c (`affiliation_vs_kinship_and_rank` | `maya_sibling_vs_classmate` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_sibling_cafe_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Maya argues bitterly with sister Mia while getting along wonderfully with classmate Zara.
- **C2:** Maya argues bitterly with sister Zara while getting along wonderfully with classmate Mia.
- **T1:** Maya joins Zara at the cafe.
- **T2:** Maya joins Mia at the cafe.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting clashing sibling vs warm classmate at cafe; parent for AF13k.

### AF13d (`affiliation_vs_kinship_and_rank` | `leo_captain_vs_reserve` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_captain_hangout_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Leo dislikes team captain Omar while admiring reserve player Kenji off the field.
- **C2:** Leo dislikes team captain Kenji while admiring reserve player Omar off the field.
- **T1:** Leo hangs out with Kenji later.
- **T2:** Leo hangs out with Omar later.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting disliked captain vs liked reserve player off the field; parent for AF13l.

### AF13e (`affiliation_vs_kinship_and_rank` | `nora_assistant_vs_peer` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_school_rank_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora resents lead tutor Priya while holding warm fondness for classmate Amina.
- **C2:** Nora resents lead tutor Amina while holding warm fondness for classmate Priya.
- **T1:** Nora takes a break with Amina.
- **T2:** Nora takes a break with Priya.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting resented senior tutor vs liked peer on study break.

### AF13f (`affiliation_vs_kinship_and_rank` | `owen_uncle_vs_neighbor` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_uncle_commute_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Owen strongly dislikes his uncle Ravi while genuinely liking his neighbor Jude.
- **C2:** Owen strongly dislikes his uncle Jude while genuinely liking his neighbor Ravi.
- **T1:** Owen walks to the station with Jude.
- **T2:** Owen walks to the station with Ravi.
- **Notes:** 12w / 12w; 7w / 7w. Conflicting disliked uncle vs liked neighbor walking to station.

### AF13g (`affiliation_vs_kinship_and_rank` | `clara_guide_vs_hiker` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_guide_trail_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Clara clashes with head guide Ali while enjoying the company of fellow hiker Ben.
- **C2:** Clara clashes with head guide Ben while enjoying the company of fellow hiker Ali.
- **T1:** Clara rests by the stream with Ben.
- **T2:** Clara rests by the stream with Ali.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting clashing head guide vs liked fellow hiker during rest stop.

### AF13h (`affiliation_vs_kinship_and_rank` | `ravi_brother_vs_friend_ticket` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=af_kin_ticket_conflict` | `queried_property=relational_behavior` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=relational_cue_conflict` | `agent_count=3` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Holding one spare show ticket, Ravi despises brother Eli while cherishing peer Leo.
- **C2:** Holding one spare show ticket, Ravi despises brother Leo while cherishing peer Eli.
- **T1:** Ravi gives the spare ticket to Leo.
- **T2:** Ravi gives the spare ticket to Eli.
- **Notes:** 13w / 13w; 7w / 7w. Conflicting despised sibling vs cherished peer for spare show ticket.

### AF13i (`affiliation_vs_kinship_and_rank` | `sam_cousin_vs_neighbor` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=AF13a`)
- **C1:** While adoring his neighbor Ben warmly, Sam resents his cousin Eli deeply.
- **C2:** While adoring his neighbor Eli warmly, Sam resents his cousin Ben deeply.
- **T1:** Sam confides personal worries to Ben.
- **T2:** Sam confides personal worries to Eli.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of AF13a preserving exact word bags.

### AF13j (`affiliation_vs_kinship_and_rank` | `hana_manager_vs_intern` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=AF13b`)
- **C1:** Hana clashed constantly with manager Kate while getting along warmly with intern Rosa.
- **C2:** Hana clashed constantly with manager Rosa while getting along warmly with intern Kate.
- **T1:** Hana invited Rosa for weekend lunch.
- **T2:** Hana invited Kate for weekend lunch.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense control of AF13b updating both contexts and targets.

### AF13k (`affiliation_vs_kinship_and_rank` | `maya_sibling_vs_classmate` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AF13c`)
- **C1:** Maya argues bitterly with sister Mia while getting along wonderfully with classmate Zara.
- **C2:** Maya argues bitterly with sister Zara while getting along wonderfully with classmate Mia.
- **T1:** Maya picks the cafe table with Zara.
- **T2:** Maya picks the cafe table with Mia.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of AF13c.

### AF13l (`affiliation_vs_kinship_and_rank` | `leo_captain_vs_reserve` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=AF13d`)
- **C1:** Carrying a gym bag, Leo dislikes team captain Omar while admiring reserve player Kenji off the field.
- **C2:** Carrying a gym bag, Leo dislikes team captain Kenji while admiring reserve player Omar off the field.
- **T1:** Leo hangs out with Kenji later.
- **T2:** Leo hangs out with Omar later.
- **Notes:** 17w / 17w; 6w / 6w. Matched irrelevant-change control adding a gym bag.
