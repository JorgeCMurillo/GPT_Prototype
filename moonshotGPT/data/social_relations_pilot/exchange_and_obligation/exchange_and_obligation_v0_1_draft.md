# Exchange and obligation family draft — v0.1 (160 pairs: 96 core + 64 matched controls; 2 grids)

Design draft for `exchange_and_obligation`, Family 7 of 7 candidate families in `social_relations_pilot`.

- **Weighting:** `category (social_relations) -> family (exchange_and_obligation) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about who provided what, under which terms, and who owes whom a return—covering cash and item loans (Skill 1), agreed commercial fees and settled balances (Skill 2), informal peer reciprocity versus free gifts (Skill 3), and two-cue dissociations separating exchange obligations from caregiving, affiliation/generosity, and authority/kinship (Skill 4). All 4 skills drafted and audited.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `loans_and_repayment` | `money_loans_and_repayment`, `borrowed_items_and_return`, `reverse_loan_role_diagnosis` | Drafted | `EX01a–EX03m` | 41 (24 core + 17 ctrl) |
| `agreements_and_payment` | `agreed_fees_and_payment_due`, `rent_deposits_and_settled_debts`, `reverse_commercial_obligation_diagnosis` | Drafted | `EX04a–EX06m` | 41 (24 core + 17 ctrl) |
| `informal_reciprocity_and_favors` | `peer_favors_and_reciprocity`, `gifts_vs_loans_and_formal_debt`, `reverse_reciprocity_vs_debt_diagnosis` | Drafted | `EX07a–EX09m` | 41 (24 core + 17 ctrl) |
| `exchange_cue_dissociation` | `exchange_vs_caregiving`, `exchange_vs_affiliation_and_generosity`, `exchange_vs_authority_and_kinship` | Drafted | `EX10a–EX12l` | 37 (24 core + 13 ctrl) |
| **Total** | **12 sub-scenarios drafted** | **Complete (pilot)** | **`EX01a–EX12l`** | **160 (96 core + 64 ctrl; 2 grids)** |

---

## Skill 1: `loans_and_repayment` (`EX01a–EX03m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests elementary directional knowledge of temporary cash and object loans (both person-to-person and person-to-institution)—when one party lends money or an item to another without a sale, fee, or gift transfer, the borrower owes repayment or return to the lender, not vice versa; and observing IOU settlement, installment payments, or item returns diagnoses diverse asymmetric loan roles.*

### Sub-scenario 1.1: `money_loans_and_repayment` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit temporary cash loan (between two people or between a person and a bank), the borrower owes repayment to the lender, not vice versa.*
*Explicit conditions: Strictly one or two named people (zero three-name items); ambiguous or varied everyday amounts with zero digits; neutral regard; no service fee or gift framing.*
*Required background: Borrowing cash or taking a bank loan creates a repayment obligation toward the lender until repaid.*
*Strongest alternative: First-mention positional bias or failing to reverse obligation direction between `lent to` and `borrowed from`.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve repayment direction.*

### EX01a (`money_loans_and_repayment` | `nora_ben_rent_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_rent_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX03a` | `setting=household`)
- **C1:** Nora lent Ben cash to repay on Friday.
- **C2:** Ben lent Nora cash to repay on Friday.
- **T1:** Ben owes Nora money on Friday.
- **T2:** Nora owes Ben money on Friday.
- **Notes:** 8w / 8w; 6w / 6w. Lender-first cash loan with a Friday repayment date; forward match for EX03a and parent for EX01i.

### EX01b (`money_loans_and_repayment` | `ravi_hana_bakery_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_bakery_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX03c` | `setting=shop_cafe`)
- **C1:** Short on cash at the bakery, Ravi borrowed ten dollars from Hana.
- **C2:** Short on cash at the bakery, Hana borrowed ten dollars from Ravi.
- **T1:** Ravi needs to pay Hana back soon.
- **T2:** Hana needs to pay Ravi back soon.
- **Notes:** 12w / 12w; 7w / 7w. Borrower-first bakery cash loan; forward match for EX03c and parent for EX01j.

### EX01c (`money_loans_and_repayment` | `priya_owen_lunch_loan` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_office_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** At work, Priya lent lunch money and Owen signed an IOU.
- **C2:** At work, Owen lent lunch money and Priya signed an IOU.
- **T1:** Owen needs to repay Priya.
- **T2:** Priya needs to repay Owen.
- **Notes:** 11w / 11w; 5w / 5w. Loan and signed IOU establish the direction of repayment; parent for EX01k.

### EX01d (`money_loans_and_repayment` | `eli_kate_book_iou` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_book_iou` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli borrowed twenty dollars from classmate Kate.
- **C2:** Kate borrowed twenty dollars from classmate Eli.
- **T1:** Eli is obligated to repay Kate later.
- **T2:** Kate is obligated to repay Eli later.
- **Notes:** 7w / 7w; 7w / 7w. Borrower-first loan between classmates; parent for EX01l.

### EX01e (`money_loans_and_repayment` | `rosa_kenji_court_entry` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_court_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Rosa fronted entry cash for Kenji as a loan.
- **C2:** Kenji fronted entry cash for Rosa as a loan.
- **T1:** Kenji owes Rosa the entry money back.
- **T2:** Rosa owes Kenji the entry money back.
- **Notes:** 9w / 9w; 7w / 7w. Lender-first loan for an entry fee; parent for EX01m.

### EX01f (`money_loans_and_repayment` | `ali_jude_fare_loan` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_fare_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali needed bus fare and Jude lent the cash.
- **C2:** Jude needed bus fare and Ali lent the cash.
- **T1:** Ali has to repay Jude for the ride.
- **T2:** Jude has to repay Ali for the ride.
- **Notes:** 9w / 9w; 8w / 8w. Two-clause transit fare loan binding control; parent for EX01n.

### EX01g (`money_loans_and_repayment` | `zara_mia_permit_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_permit_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** By the trail kiosk, Mia borrowed camp permit cash from Zara.
- **C2:** By the trail kiosk, Zara borrowed camp permit cash from Mia.
- **T1:** Mia must pay Zara back after camp.
- **T2:** Zara must pay Mia back after camp.
- **Notes:** 11w / 11w; 7w / 7w. Fronted By-phrase borrower-first campground permit loan.

### EX01h (`money_loans_and_repayment` | `maya_town_bank_loan` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_bank_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX03f` | `setting=workplace`)
- **C1:** Inside the bank, Maya took out a personal loan.
- **C2:** Inside the bank, Maya opened a personal deposit.
- **T1:** Maya carries a balance owed to the bank.
- **T2:** Maya holds a balance saved at the bank.
- **Notes:** 9w / 8w; 8w / 8w. Person-to-institution bank loan vs deposit contrast; forward match for EX03f.

### EX01i (`money_loans_and_repayment` | `nora_ben_rent_loan` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=EX01a`)
- **C1:** Ben borrowed cash from Nora to repay on Friday.
- **C2:** Nora borrowed cash from Ben to repay on Friday.
- **T1:** Ben owes Nora money on Friday.
- **T2:** Nora owes Ben money on Friday.
- **Notes:** 9w / 9w; 6w / 6w. Matched role-converse control of EX01a flipping first-mentioned entity to borrower.

### EX01j (`money_loans_and_repayment` | `ravi_hana_bakery_loan` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX01b`)
- **C1:** Short on cash at the bakery, Ravi had borrowed ten dollars from Hana.
- **C2:** Short on cash at the bakery, Hana had borrowed ten dollars from Ravi.
- **T1:** Ravi needed to pay Hana back soon.
- **T2:** Hana needed to pay Ravi back soon.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of EX01b updating both contexts and targets.

### EX01k (`money_loans_and_repayment` | `priya_owen_lunch_loan` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX01c`)
- **C1:** At work, Owen signed an IOU and Priya lent lunch money.
- **C2:** At work, Priya signed an IOU and Owen lent lunch money.
- **T1:** Owen needs to repay Priya.
- **T2:** Priya needs to repay Owen.
- **Notes:** 11w / 11w; 5w / 5w. Matched clause-order control of EX01c flipping first-mentioned entity with exact word bags.

### EX01l (`money_loans_and_repayment` | `eli_kate_book_iou` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX01d`)
- **C1:** Eli borrowed twenty dollars from classmate Kate.
- **C2:** Kate borrowed twenty dollars from classmate Eli.
- **T1:** Eli owes Kate the twenty dollars back.
- **T2:** Kate owes Eli the twenty dollars back.
- **Notes:** 7w / 7w; 7w / 7w. Matched target-synonym control of EX01d.

### EX01m (`money_loans_and_repayment` | `rosa_kenji_court_entry` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX01e`)
- **C1:** Holding a racket, Rosa fronted entry cash for Kenji as a loan.
- **C2:** Holding a racket, Kenji fronted entry cash for Rosa as a loan.
- **T1:** Kenji owes Rosa the entry money back.
- **T2:** Rosa owes Kenji the entry money back.
- **Notes:** 12w / 12w; 7w / 7w. Matched irrelevant-change control adding a racket.

### EX01n (`money_loans_and_repayment` | `ali_jude_fare_loan` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX01f`)
- **C1:** Jude lent the cash and Ali needed bus fare.
- **C2:** Ali lent the cash and Jude needed bus fare.
- **T1:** Ali has to repay Jude for the ride.
- **T2:** Jude has to repay Ali for the ride.
- **Notes:** 9w / 9w; 8w / 8w. Matched clause-order control of EX01f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.2: `borrowed_items_and_return` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit temporary loan of an object (between two people or from a public library), the borrower must return the object to its owner, not vice versa.*
*Explicit conditions: Strictly one or two named people (zero three-name items); neutral regard; temporary borrowing without sale, rental fee, or gift transfer.*
*Required background: Borrowing a personal item or library book does not transfer ownership and requires returning it afterward.*
*Strongest alternative: Positional first-mention bias or reversing return direction across `lent` and `borrowed`.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve return direction.*

### EX02a (`borrowed_items_and_return` | `eli_kate_calc_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_calc_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX03e` | `setting=school_study`)
- **C1:** Before the exam, Eli borrowed Kate's calculator for the afternoon.
- **C2:** Before the exam, Kate borrowed Eli's calculator for the afternoon.
- **T1:** Eli must return the calculator to Kate afterward.
- **T2:** Kate must return the calculator to Eli afterward.
- **Notes:** 10w / 10w; 8w / 8w. Borrower-first exam calculator loan; forward match for EX03e and parent for EX02i.

### EX02b (`borrowed_items_and_return` | `zara_mia_headlamp_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_headlamp_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX03b` | `setting=outdoor_nature`)
- **C1:** Zara, packing spare gear, lent Mia a headlamp for the night hike.
- **C2:** Mia, packing spare gear, lent Zara a headlamp for the night hike.
- **T1:** Mia brings the headlamp back to Zara after hiking.
- **T2:** Zara brings the headlamp back to Mia after hiking.
- **Notes:** 12w / 12w; 9w / 9w. Appositive lender-first headlamp loan; forward match for EX03b and parent for EX02j.

### EX02c (`borrowed_items_and_return` | `nora_sam_ladder_loan` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_ladder_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** For weekend painting, Nora loaned a step ladder and Sam took it home.
- **C2:** For weekend painting, Sam loaned a step ladder and Nora took it home.
- **T1:** Sam must bring the ladder back to Nora.
- **T2:** Nora must bring the ladder back to Sam.
- **Notes:** 13w / 13w; 8w / 8w. Two-clause household ladder loan binding control; parent for EX02k.

### EX02d (`borrowed_items_and_return` | `priya_owen_charger_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_charger_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** During the briefing, Owen borrowed Priya's laptop charger.
- **C2:** During the briefing, Priya borrowed Owen's laptop charger.
- **T1:** Owen gives the charger back to Priya afterward.
- **T2:** Priya gives the charger back to Owen afterward.
- **Notes:** 8w / 8w; 8w / 8w. Fronted During-phrase borrower-first office charger loan; parent for EX02l.

### EX02e (`borrowed_items_and_return` | `hana_ravi_umbrella_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_umbrella_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Stepping out of the cafe into rain, Hana lent Ravi a dry umbrella.
- **C2:** Stepping out of the cafe into rain, Ravi lent Hana a dry umbrella.
- **T1:** Ravi brings the umbrella back to Hana tomorrow.
- **T2:** Hana brings the umbrella back to Ravi tomorrow.
- **Notes:** 13w / 13w; 8w / 8w. Participial lender-first cafe umbrella loan; parent for EX02m.

### EX02f (`borrowed_items_and_return` | `rosa_kenji_racket_loan` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_racket_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kenji needed a racket and Rosa loaned a spare.
- **C2:** Rosa needed a racket and Kenji loaned a spare.
- **T1:** Kenji hands the racket back to Rosa after play.
- **T2:** Rosa hands the racket back to Kenji after play.
- **Notes:** 9w / 9w; 9w / 9w. Two-clause tennis racket loan binding control; parent for EX02n.

### EX02g (`borrowed_items_and_return` | `ali_jude_bikelock_loan` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_lock_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali lent Jude a bike lock for today.
- **C2:** Jude lent Ali a bike lock for today.
- **T1:** Jude must hand the bike lock back to Ali.
- **T2:** Ali must hand the bike lock back to Jude.
- **Notes:** 8w / 8w; 9w / 9w. Lender-first bike lock loan.

### EX02h (`borrowed_items_and_return` | `clara_library_atlas` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_library_loan` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At the library, Clara checked out a used history atlas.
- **C2:** At the library, Clara purchased a used history atlas.
- **T1:** Clara must return the history atlas later.
- **T2:** Clara may keep the history atlas permanently.
- **Notes:** 10w / 9w; 7w / 7w. Person-to-institution library checkout vs book sale contrast.

### EX02i (`borrowed_items_and_return` | `eli_kate_calc_loan` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=EX02a`)
- **C1:** Before the exam, Kate lent a spare calculator to Eli for the afternoon.
- **C2:** Before the exam, Eli lent a spare calculator to Kate for the afternoon.
- **T1:** Eli must return the calculator to Kate afterward.
- **T2:** Kate must return the calculator to Eli afterward.
- **Notes:** 13w / 13w; 8w / 8w. Matched role-converse control of EX02a flipping first-mentioned entity to lender.

### EX02j (`borrowed_items_and_return` | `zara_mia_headlamp_loan` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX02b`)
- **C1:** Zara, packing spare gear, had lent Mia a headlamp for the night hike.
- **C2:** Mia, packing spare gear, had lent Zara a headlamp for the night hike.
- **T1:** Mia brought the headlamp back to Zara after hiking.
- **T2:** Zara brought the headlamp back to Mia after hiking.
- **Notes:** 13w / 13w; 9w / 9w. Matched past-tense control of EX02b updating both contexts and targets.

### EX02k (`borrowed_items_and_return` | `nora_sam_ladder_loan` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX02c`)
- **C1:** For weekend painting, Sam took it home and Nora loaned a step ladder.
- **C2:** For weekend painting, Nora took it home and Sam loaned a step ladder.
- **T1:** Sam must bring the ladder back to Nora.
- **T2:** Nora must bring the ladder back to Sam.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of EX02c flipping first-mentioned entity with exact word bags.

### EX02l (`borrowed_items_and_return` | `priya_owen_charger_loan` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX02d`)
- **C1:** During the briefing, Owen borrowed Priya's laptop charger.
- **C2:** During the briefing, Priya borrowed Owen's laptop charger.
- **T1:** Owen must return the laptop charger to Priya.
- **T2:** Priya must return the laptop charger to Owen.
- **Notes:** 8w / 8w; 8w / 8w. Matched target-synonym control of EX02d.

### EX02m (`borrowed_items_and_return` | `hana_ravi_umbrella_loan` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX02e`)
- **C1:** Carrying a bag out of the cafe into rain, Hana lent Ravi a dry umbrella.
- **C2:** Carrying a bag out of the cafe into rain, Ravi lent Hana a dry umbrella.
- **T1:** Ravi brings the umbrella back to Hana tomorrow.
- **T2:** Hana brings the umbrella back to Ravi tomorrow.
- **Notes:** 15w / 15w; 8w / 8w. Matched irrelevant-change control adding a bag.

### EX02n (`borrowed_items_and_return` | `rosa_kenji_racket_loan` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX02f`)
- **C1:** Rosa loaned a spare and Kenji needed a racket.
- **C2:** Kenji loaned a spare and Rosa needed a racket.
- **T1:** Kenji hands the racket back to Rosa after play.
- **T2:** Rosa hands the racket back to Kenji after play.
- **Notes:** 9w / 9w; 9w / 9w. Matched clause-order control of EX02f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 1.3: `reverse_loan_role_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing IOU settlement, cash repayment, monthly bank installments, or returning a used personal item diagnoses diverse asymmetric loan roles (creditor, owner, lender, debtor, borrower, bank borrower vs depositor, racket owner, owed repayment).*
*Explicit conditions: Strictly one or two named people (zero three-name items); zero explicit loan-role labels (`lender`, `borrower`, `creditor`, `debtor`) in contexts.*
*Required background: Settling an unpaid IOU or handing back someone else's personal item distinguishes the lender/owner from the borrower/debtor.*
*Strongest alternative: First-mention positional heuristic or confusing payer with creditor.*
*Expected invariant: Role-converse phrasing, past tense, target paraphrases, and irrelevant details preserve reverse loan-role diagnoses.*

### EX03a (`reverse_loan_role_diagnosis` | `nora_ben_iou_settle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_rent_loan` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX01a` | `setting=household`)
- **C1:** On payday, Ben hands Nora cash to settle an IOU.
- **C2:** On payday, Nora hands Ben cash to settle an IOU.
- **T1:** Nora was Ben's creditor on that loan.
- **T2:** Ben was Nora's creditor on that loan.
- **Notes:** 10w / 10w; 7w / 7w. Payer-first reverse diagnosis of creditor; reverse match for EX01a and parent for EX03i.

### EX03b (`reverse_loan_role_diagnosis` | `zara_mia_headlamp_return_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_headlamp_loan` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX02b` | `setting=outdoor_nature`)
- **C1:** After the hike, Mia washes the spare headlamp and returns it to Zara.
- **C2:** After the hike, Zara washes the spare headlamp and returns it to Mia.
- **T1:** Zara is the headlamp's owner rather than Mia.
- **T2:** Mia is the headlamp's owner rather than Zara.
- **Notes:** 13w / 13w; 8w / 8w. Returner-first reverse diagnosis of owner; reverse match for EX02b and parent for EX03j.

### EX03c (`reverse_loan_role_diagnosis` | `ravi_hana_coffee_repay_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_bakery_loan` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX01b` | `setting=shop_cafe`)
- **C1:** Ravi gives Hana ten dollars to pay back yesterday's bakery cash.
- **C2:** Hana gives Ravi ten dollars to pay back yesterday's bakery cash.
- **T1:** Hana was Ravi's lender at the bakery.
- **T2:** Ravi was Hana's lender at the bakery.
- **Notes:** 11w / 11w; 7w / 7w. Payer-first reverse diagnosis of lender; reverse match for EX01b and parent for EX03k.

### EX03d (`reverse_loan_role_diagnosis` | `owen_priya_note_sign_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_debtor_rev` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Signing a repayment slip, Owen promises to pay Priya back on Friday.
- **C2:** Signing a repayment slip, Priya promises to pay Owen back on Friday.
- **T1:** Owen is Priya's debtor until Friday.
- **T2:** Priya is Owen's debtor until Friday.
- **Notes:** 12w / 12w; 6w / 6w. Participial opener diagnosing debtor role; parent for EX03l.

### EX03e (`reverse_loan_role_diagnosis` | `eli_kate_calc_return_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_calc_loan` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX02a` | `setting=school_study`)
- **C1:** Following the exam, Eli hands the calculator back to Kate with thanks.
- **C2:** Following the exam, Kate hands the calculator back to Eli with thanks.
- **T1:** Eli was the borrower rather than Kate.
- **T2:** Kate was the borrower rather than Eli.
- **Notes:** 12w / 12w; 7w / 7w. Returner-first reverse diagnosis of borrower; reverse match for EX02a and parent for EX03m.

### EX03f (`reverse_loan_role_diagnosis` | `maya_bank_installment_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_bank_loan` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX01h` | `setting=workplace`)
- **C1:** Each month, Maya sends an installment check to the bank.
- **C2:** Each month, Maya collects interest earnings from the bank.
- **T1:** Maya is a bank borrower.
- **T2:** Maya is a bank depositor.
- **Notes:** 10w / 9w; 5w / 5w. Person-to-institution reverse diagnosis of bank borrower vs bank depositor; reverse match for EX01h.

### EX03g (`reverse_loan_role_diagnosis` | `kenji_rosa_racket_return_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_racket_rev` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leaving the courts, Kenji zips the borrowed racket case and hands it to Rosa.
- **C2:** Leaving the courts, Rosa zips the borrowed racket case and hands it to Kenji.
- **T1:** Rosa is the racket owner rather than Kenji.
- **T2:** Kenji is the racket owner rather than Rosa.
- **Notes:** 14w / 14w; 8w / 8w. Participial opener diagnosing racket owner from item return.

### EX03h (`reverse_loan_role_diagnosis` | `jude_ali_fare_repay_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ex_fare_rev` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Jude hands exact bus fare back to Ali.
- **C2:** Ali hands exact bus fare back to Jude.
- **T1:** Ali was owed fare repayment by Jude.
- **T2:** Jude was owed fare repayment by Ali.
- **Notes:** 8w / 8w; 7w / 7w. Inferring who was owed the bus fare from the repayment.

### EX03i (`reverse_loan_role_diagnosis` | `nora_ben_iou_settle_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX03a`)
- **C1:** On payday, Nora receives cash from Ben to settle an IOU.
- **C2:** On payday, Ben receives cash from Nora to settle an IOU.
- **T1:** Nora was Ben's creditor on that loan.
- **T2:** Ben was Nora's creditor on that loan.
- **Notes:** 11w / 11w; 7w / 7w. Matched role-converse control of EX03a flipping first-mentioned entity to creditor.

### EX03j (`reverse_loan_role_diagnosis` | `zara_mia_headlamp_return_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX03b`)
- **C1:** After the hike, Zara receives the washed spare headlamp back from Mia.
- **C2:** After the hike, Mia receives the washed spare headlamp back from Zara.
- **T1:** Zara is the headlamp's owner rather than Mia.
- **T2:** Mia is the headlamp's owner rather than Zara.
- **Notes:** 12w / 12w; 8w / 8w. Matched role-converse control of EX03b flipping first-mentioned entity to owner.

### EX03k (`reverse_loan_role_diagnosis` | `ravi_hana_coffee_repay_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=EX03c`)
- **C1:** Ravi gave Hana ten dollars to pay back yesterday's bakery cash.
- **C2:** Hana gave Ravi ten dollars to pay back yesterday's bakery cash.
- **T1:** Hana had been Ravi's lender at the bakery.
- **T2:** Ravi had been Hana's lender at the bakery.
- **Notes:** 11w / 11w; 8w / 8w. Matched past-tense control of EX03c updating both contexts and targets.

### EX03l (`reverse_loan_role_diagnosis` | `owen_priya_note_sign_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX03d`)
- **C1:** Signing a repayment slip, Owen promises to pay Priya back on Friday.
- **C2:** Signing a repayment slip, Priya promises to pay Owen back on Friday.
- **T1:** Owen owes Priya cash until Friday.
- **T2:** Priya owes Owen cash until Friday.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of EX03d.

### EX03m (`reverse_loan_role_diagnosis` | `eli_kate_calc_return_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX03e`)
- **C1:** Carrying a notebook following the exam, Eli hands the calculator back to Kate with thanks.
- **C2:** Carrying a notebook following the exam, Kate hands the calculator back to Eli with thanks.
- **T1:** Eli was the borrower rather than Kate.
- **T2:** Kate was the borrower rather than Eli.
- **Notes:** 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a notebook.

---

## Skill 2: `agreements_and_payment` (`EX04a–EX06m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests elementary knowledge of agreed commercial fees, purchases, leases, refundable deposits, and settled versus unpaid balances across person-to-person and person-to-institution scenes—with varied clause shapes (zero-comma single sentences, two short sentences, one-comma clauses, and two-comma appositives) and diverse commercial reverse role targets.*

### Sub-scenario 2.1: `agreed_fees_and_payment_due` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an agreed service fee or purchase and completed delivery while unpaid, the client or buyer owes payment to the provider or seller, not vice versa.*
*Explicit conditions: Strictly one or two named people (zero three-name items); varied syntactic structures; neutral regard; explicit commercial agreement; zero digits.*
*Required background: Delivering an agreed service or sale creates an enforceable payment obligation from buyer to provider.*
*Strongest alternative: First-mention positional bias or reversing payer and provider direction.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve payment direction.*

### EX04a (`agreed_fees_and_payment_due` | `ben_nora_bike_repair_fee` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_bike_repair` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06b` | `setting=street_transit`)
- **C1:** Ben agreed to pay Nora for a bike repair. The bike is fixed.
- **C2:** Nora agreed to pay Ben for a bike repair. The bike is fixed.
- **T1:** Nora is due the repair fee from Ben.
- **T2:** Ben is due the repair fee from Nora.
- **Notes:** 13w / 13w; 8w / 8w. Two-sentence zero-comma anchor (EX02) for agreed bike repair; forward match for EX06b and parent for EX04i.

### EX04b (`agreed_fees_and_payment_due` | `hana_ravi_bakery_order_fee` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_bakery_order` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06c` | `setting=shop_cafe`)
- **C1:** Hana, having baked custom sourdough, hands the order to buyer Ravi.
- **C2:** Ravi, having baked custom sourdough, hands the order to buyer Hana.
- **T1:** Ravi owes Hana payment for the bread.
- **T2:** Hana owes Ravi payment for the bread.
- **Notes:** 11w / 11w; 7w / 7w. Two-comma appositive provider-first bakery order; forward match for EX06c and parent for EX04j.

### EX04c (`agreed_fees_and_payment_due` | `clara_omar_sink_contract` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_sink_contract` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Plumber Omar fixed the kitchen sink while homeowner Clara agreed to pay.
- **C2:** Plumber Clara fixed the kitchen sink while homeowner Omar agreed to pay.
- **T1:** Clara must pay Omar the plumbing bill.
- **T2:** Omar must pay Clara the plumbing bill.
- **Notes:** 12w / 12w; 7w / 7w. Zero-comma two-clause plumbing fee binding control; parent for EX04k.

### EX04d (`agreed_fees_and_payment_due` | `priya_owen_design_invoice` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_design_contract` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06d` | `setting=workplace`)
- **C1:** Priya contracted Owen to redesign the office site. The finished site is live.
- **C2:** Owen contracted Priya to redesign the office site. The finished site is live.
- **T1:** Owen is owed the contract fee by Priya.
- **T2:** Priya is owed the contract fee by Owen.
- **Notes:** 13w / 13w; 8w / 8w. Two-sentence zero-comma contracted website redesign; forward match for EX06d and parent for EX04l.

### EX04e (`agreed_fees_and_payment_due` | `kate_eli_textbook_sale` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_textbook_sale` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06e` | `setting=school_study`)
- **C1:** Eli bought Kate's chemistry textbook on credit until Tuesday.
- **C2:** Kate bought Eli's chemistry textbook on credit until Tuesday.
- **T1:** Eli must pay Kate for the textbook.
- **T2:** Kate must pay Eli for the textbook.
- **Notes:** 9w / 9w; 7w / 7w. Zero-comma single-clause credit textbook purchase; forward match for EX06e and parent for EX04m.

### EX04f (`agreed_fees_and_payment_due` | `rosa_kenji_racket_stringing` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_racket_stringing` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kenji promised a stringing fee, and Rosa restrung the tennis racket.
- **C2:** Rosa promised a stringing fee, and Kenji restrung the tennis racket.
- **T1:** Rosa is due the stringing fee from Kenji.
- **T2:** Kenji is due the stringing fee from Rosa.
- **Notes:** 11w / 11w; 8w / 8w. Compound one-comma stringing fee binding control; parent for EX04n.

### EX04g (`agreed_fees_and_payment_due` | `zara_mia_guide_fee` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_trail_guide` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06g` | `setting=outdoor_nature`)
- **C1:** Zara, hired as a mountain guide, leads Mia safely down the ridge trail.
- **C2:** Mia, hired as a mountain guide, leads Zara safely down the ridge trail.
- **T1:** Mia owes Zara the guiding fee.
- **T2:** Zara owes Mia the guiding fee.
- **Notes:** 13w / 13w; 6w / 6w. Two-comma appositive mountain guide fee; forward match for EX06g.

### EX04h (`agreed_fees_and_payment_due` | `ali_frame_shop_order` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_frame_order` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The frame shop built Ali's agreed custom frame on time.
- **C2:** The frame shop voided Ali's requested custom frame before work.
- **T1:** Ali owes payment to the frame shop.
- **T2:** Ali owes zero to the frame shop.
- **Notes:** 10w / 10w; 7w / 7w. Zero-comma person-to-institution completed vs voided custom order.

### EX04i (`agreed_fees_and_payment_due` | `ben_nora_bike_repair_fee` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=EX04a`)
- **C1:** Nora was hired by Ben to repair a bike. The bike is fixed.
- **C2:** Ben was hired by Nora to repair a bike. The bike is fixed.
- **T1:** Nora is due the repair fee from Ben.
- **T2:** Ben is due the repair fee from Nora.
- **Notes:** 13w / 13w; 8w / 8w. Matched role-converse control of EX04a flipping first-mentioned entity to mechanic.

### EX04j (`agreed_fees_and_payment_due` | `hana_ravi_bakery_order_fee` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX04b`)
- **C1:** Hana, having baked custom sourdough, handed the order to buyer Ravi.
- **C2:** Ravi, having baked custom sourdough, handed the order to buyer Hana.
- **T1:** Ravi owed Hana payment for the bread.
- **T2:** Hana owed Ravi payment for the bread.
- **Notes:** 11w / 11w; 7w / 7w. Matched past-tense control of EX04b updating both contexts and targets.

### EX04k (`agreed_fees_and_payment_due` | `clara_omar_sink_contract` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX04c`)
- **C1:** Homeowner Clara agreed to pay while plumber Omar fixed the kitchen sink.
- **C2:** Homeowner Omar agreed to pay while plumber Clara fixed the kitchen sink.
- **T1:** Clara must pay Omar the plumbing bill.
- **T2:** Omar must pay Clara the plumbing bill.
- **Notes:** 12w / 12w; 7w / 7w. Matched clause-order control of EX04c flipping first-mentioned entity with exact word bags.

### EX04l (`agreed_fees_and_payment_due` | `priya_owen_design_invoice` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX04d`)
- **C1:** Priya contracted Owen to redesign the office site. The finished site is live.
- **C2:** Owen contracted Priya to redesign the office site. The finished site is live.
- **T1:** Priya owes Owen payment for the site.
- **T2:** Owen owes Priya payment for the site.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym control of EX04d.

### EX04m (`agreed_fees_and_payment_due` | `kate_eli_textbook_sale` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX04e`)
- **C1:** Eli bought Kate's chemistry textbook with blue tabs on credit until Tuesday.
- **C2:** Kate bought Eli's chemistry textbook with blue tabs on credit until Tuesday.
- **T1:** Eli must pay Kate for the textbook.
- **T2:** Kate must pay Eli for the textbook.
- **Notes:** 12w / 12w; 7w / 7w. Matched irrelevant-change control adding blue tabs.

### EX04n (`agreed_fees_and_payment_due` | `rosa_kenji_racket_stringing` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX04f`)
- **C1:** Rosa restrung the tennis racket, and Kenji promised a stringing fee.
- **C2:** Kenji restrung the tennis racket, and Rosa promised a stringing fee.
- **T1:** Rosa is due the stringing fee from Kenji.
- **T2:** Kenji is due the stringing fee from Rosa.
- **Notes:** 11w / 11w; 8w / 8w. Matched clause-order control of EX04f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.2: `rent_deposits_and_settled_debts` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Track recurring rental obligations, refundable deposits upon clean return, and whether a commercial bill or tab remains unpaid versus settled in full.*
*Explicit conditions: Strictly one or two named people (zero three-name items); zero contrast-word overlap between contexts and targets on unpaid-vs-settled contrasts; zero negation words.*
*Required background: Leases create recurring rent; clean returns trigger deposit refunds; full payment clears an open commercial balance.*
*Strongest alternative: Assuming a commercial transaction leaves debt open even after full payment, or reversing landlord/tenant roles.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve open vs settled obligations.*

### EX05a (`rent_deposits_and_settled_debts` | `sam_nora_apartment_rent` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_apt_rent` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=role_definition` | `antecedent_type=relational_role` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06a` | `setting=household`)
- **C1:** Tenant Sam leases a bright corner apartment from landlord Nora.
- **C2:** Tenant Nora leases a bright corner apartment from landlord Sam.
- **T1:** Sam pays monthly rent to Nora.
- **T2:** Nora pays monthly rent to Sam.
- **Notes:** 10w / 10w; 6w / 6w. Zero-comma single-clause landlord-tenant rent obligation; forward match for EX06a and parent for EX05i.

### EX05b (`rent_deposits_and_settled_debts` | `priya_print_shop_invoice` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_print_balance` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya picked up office flyers and left the print invoice unpaid.
- **C2:** Priya picked up office flyers and paid the print invoice fully.
- **T1:** Priya carries an open balance at the shop.
- **T2:** Priya holds a clear balance at the shop.
- **Notes:** 11w / 11w; 8w / 8w. Zero-comma person-to-institution unpaid vs paid print invoice; parent for EX05j.

### EX05c (`rent_deposits_and_settled_debts` | `hana_cafe_tab_settled` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_cafe_tab` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana ordered pastry boxes at the cafe. Her tab remains open today.
- **C2:** Hana ordered pastry boxes at the cafe. Her tab was settled today.
- **T1:** Hana still owes money to the cafe.
- **T2:** Hana owes zero money to the cafe.
- **Notes:** 12w / 12w; 7w / 7w. Two-sentence zero-comma open vs settled cafe tab; parent for EX05k.

### EX05d (`rent_deposits_and_settled_debts` | `eli_locker_deposit_return` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_locker_deposit` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At semester end, Eli returned the locker key intact under the deposit rule.
- **C2:** At semester end, Eli lost the locker key outright under the deposit rule.
- **T1:** The school desk refunds Eli's locker deposit.
- **T2:** The school desk keeps Eli's locker deposit.
- **Notes:** 13w / 13w; 7w / 7w. One-comma fronted person-to-institution locker deposit rule; parent for EX05l.

### EX05e (`rent_deposits_and_settled_debts` | `kenji_rosa_kayak_rental` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_kayak_rental` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06f` | `setting=sport_recreation`)
- **C1:** Kenji rented a kayak from boathouse owner Rosa. The fee sits unpaid.
- **C2:** Rosa rented a kayak from boathouse owner Kenji. The fee sits unpaid.
- **T1:** Kenji owes Rosa the kayak rental fee.
- **T2:** Rosa owes Kenji the kayak rental fee.
- **Notes:** 12w / 12w; 7w / 7w. Two-sentence zero-comma kayak rental fee; forward match for EX06f and parent for EX05m.

### EX05f (`rent_deposits_and_settled_debts` | `jude_garage_ticket_paid` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_garage_stub` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Before reaching the exit gate, Jude settled the parking stub at the kiosk.
- **C2:** Before reaching the exit gate, Jude ignored the parking stub at the kiosk.
- **T1:** Jude holds a paid ticket for the garage.
- **T2:** Jude holds an unpaid ticket for the garage.
- **Notes:** 13w / 13w; 8w / 8w. One-comma fronted person-to-institution settled vs ignored parking stub.

### EX05g (`rent_deposits_and_settled_debts` | `mia_zara_cabin_deposit` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_cabin_deposit` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Cabin host Zara collected a clean-return deposit while guest Mia left the cabin spotless.
- **C2:** Cabin host Mia collected a clean-return deposit while guest Zara left the cabin spotless.
- **T1:** Zara must refund the deposit to Mia.
- **T2:** Mia must refund the deposit to Zara.
- **Notes:** 14w / 14w; 7w / 7w. Zero-comma two-clause cabin deposit refund binding control; parent for EX05n.

### EX05h (`rent_deposits_and_settled_debts` | `maya_water_bill_due` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_utility_bill` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX06h` | `setting=household`)
- **C1:** Maya, checking monthly mail, paid her household water bill before Friday.
- **C2:** Maya, checking monthly mail, missed her household water bill past Friday.
- **T1:** Maya's utility account stands current today.
- **T2:** Maya's utility account stands overdue today.
- **Notes:** 11w / 11w; 6w / 6w. Two-comma participial person-to-institution paid vs missed utility bill; forward match for EX06h.

### EX05i (`rent_deposits_and_settled_debts` | `sam_nora_apartment_rent` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=EX05a`)
- **C1:** Landlord Nora rents out a bright corner apartment to tenant Sam.
- **C2:** Landlord Sam rents out a bright corner apartment to tenant Nora.
- **T1:** Sam pays monthly rent to Nora.
- **T2:** Nora pays monthly rent to Sam.
- **Notes:** 11w / 11w; 6w / 6w. Matched role-converse control of EX05a flipping first-mentioned entity to landlord.

### EX05j (`rent_deposits_and_settled_debts` | `priya_print_shop_invoice` | `agreement_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX05b`)
- **C1:** Priya had picked up office flyers and left the print invoice unpaid.
- **C2:** Priya had picked up office flyers and paid the print invoice fully.
- **T1:** Priya carried an open balance at the shop.
- **T2:** Priya held a clear balance at the shop.
- **Notes:** 12w / 12w; 8w / 8w. Matched past-tense control of EX05b updating both contexts and targets.

### EX05k (`rent_deposits_and_settled_debts` | `hana_cafe_tab_settled` | `agreement_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX05c`)
- **C1:** Hana ordered pastry boxes at the cafe. Her tab remains open today.
- **C2:** Hana ordered pastry boxes at the cafe. Her tab was settled today.
- **T1:** Hana retains an unpaid tab at the cafe.
- **T2:** Hana retains a clear tab at the cafe.
- **Notes:** 12w / 12w; 8w / 8w. Matched target-synonym control of EX05c.

### EX05l (`rent_deposits_and_settled_debts` | `eli_locker_deposit_return` | `agreement_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX05d`)
- **C1:** Carrying a backpack at semester end, Eli returned the locker key intact under the deposit rule.
- **C2:** Carrying a backpack at semester end, Eli lost the locker key outright under the deposit rule.
- **T1:** The school desk refunds Eli's locker deposit.
- **T2:** The school desk keeps Eli's locker deposit.
- **Notes:** 16w / 16w; 7w / 7w. Matched irrelevant-change control adding a backpack.

### EX05m (`rent_deposits_and_settled_debts` | `kenji_rosa_kayak_rental` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX05e`)
- **C1:** Kenji had rented a kayak from boathouse owner Rosa. The fee sat unpaid.
- **C2:** Rosa had rented a kayak from boathouse owner Kenji. The fee sat unpaid.
- **T1:** Kenji owed Rosa the kayak rental fee.
- **T2:** Rosa owed Kenji the kayak rental fee.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of EX05e updating both contexts and targets.

### EX05n (`rent_deposits_and_settled_debts` | `mia_zara_cabin_deposit` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX05g`)
- **C1:** Guest Mia left the cabin spotless while cabin host Zara collected a clean-return deposit.
- **C2:** Guest Zara left the cabin spotless while cabin host Mia collected a clean-return deposit.
- **T1:** Zara must refund the deposit to Mia.
- **T2:** Mia must refund the deposit to Zara.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of EX05g flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 2.3: `reverse_commercial_obligation_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing commercial payments, receipts, invoices, and deposit refunds diagnoses diverse commercial roles (landlord, bike mechanic, bakery customer, hired contractor, textbook seller, kayak renter, paid trail guide, and paid-up vs overdue utility customer).*
*Explicit conditions: Strictly one or two named people (zero three-name items); zero explicit relational labels in contexts; varied clause and punctuation structures.*
*Required background: Paying rent, collecting repair invoices, taking wrapped shop orders, and receiving refunded rental deposits diagnose specific commercial roles.*
*Strongest alternative: First-mention positional heuristic or swapping buyer and seller.*
*Expected invariant: Role-converse phrasing, past tense, target paraphrases, and irrelevant details preserve commercial role diagnoses.*

### EX06a (`reverse_commercial_obligation_diagnosis` | `sam_nora_rent_check_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_apt_rent` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX05a` | `setting=household`)
- **C1:** Sam drops off a monthly apartment rent check for Nora.
- **C2:** Nora drops off a monthly apartment rent check for Sam.
- **T1:** Nora is Sam's landlord.
- **T2:** Sam is Nora's landlord.
- **Notes:** 10w / 10w; 4w / 4w. Zero-comma single clause diagnosing landlord; reverse match for EX05a and parent for EX06i.

### EX06b (`reverse_commercial_obligation_diagnosis` | `nora_ben_bike_invoice_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_bike_repair` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX04a` | `setting=street_transit`)
- **C1:** Handing over a fixed bicycle, Nora collects a repair invoice payment from Ben.
- **C2:** Handing over a fixed bicycle, Ben collects a repair invoice payment from Nora.
- **T1:** Nora is Ben's bike mechanic.
- **T2:** Ben is Nora's bike mechanic.
- **Notes:** 13w / 13w; 5w / 5w. One-comma participial opener diagnosing bike mechanic; reverse match for EX04a and parent for EX06j.

### EX06c (`reverse_commercial_obligation_diagnosis` | `ravi_hana_loaf_receipt_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_bakery_order` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX04b` | `setting=shop_cafe`)
- **C1:** Ravi pays at the counter and takes a sourdough loaf from Hana.
- **C2:** Hana pays at the counter and takes a sourdough loaf from Ravi.
- **T1:** Ravi is Hana's bakery customer.
- **T2:** Hana is Ravi's bakery customer.
- **Notes:** 12w / 12w; 5w / 5w. Zero-comma single clause diagnosing bakery customer; reverse match for EX04b and parent for EX06k.

### EX06d (`reverse_commercial_obligation_diagnosis` | `owen_priya_site_bill_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_design_contract` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX04d` | `setting=workplace`)
- **C1:** Owen finishes the website redesign. Priya approves the work and sends payment.
- **C2:** Priya finishes the website redesign. Owen approves the work and sends payment.
- **T1:** Owen is Priya's hired contractor.
- **T2:** Priya is Owen's hired contractor.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence zero-comma reverse diagnosis of hired contractor; reverse match for EX04d and parent for EX06l.

### EX06e (`reverse_commercial_obligation_diagnosis` | `kate_eli_book_sale_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_textbook_sale` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX04e` | `setting=school_study`)
- **C1:** Kate, accepting cash from Eli, signs over the chemistry textbook.
- **C2:** Eli, accepting cash from Kate, signs over the chemistry textbook.
- **T1:** Kate is the textbook seller rather than Eli.
- **T2:** Eli is the textbook seller rather than Kate.
- **Notes:** 10w / 10w; 8w / 8w. Two-comma participial reverse diagnosis of textbook seller; reverse match for EX04e.

### EX06f (`reverse_commercial_obligation_diagnosis` | `kenji_rosa_kayak_deposit_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_kayak_rental` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX05e` | `setting=sport_recreation`)
- **C1:** Docking the kayak, Kenji collects a refunded damage deposit from Rosa.
- **C2:** Docking the kayak, Rosa collects a refunded damage deposit from Kenji.
- **T1:** Kenji is the kayak renter rather than Rosa.
- **T2:** Rosa is the kayak renter rather than Kenji.
- **Notes:** 11w / 11w; 8w / 8w. One-comma participial reverse diagnosis of kayak renter; reverse match for EX05e.

### EX06g (`reverse_commercial_obligation_diagnosis` | `zara_mia_trek_fee_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_trail_guide` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX04g` | `setting=outdoor_nature`)
- **C1:** Mia hands Zara an agreed day fee once their mountain trek ends.
- **C2:** Zara hands Mia an agreed day fee once their mountain trek ends.
- **T1:** Zara is Mia's paid trail guide.
- **T2:** Mia is Zara's paid trail guide.
- **Notes:** 12w / 12w; 6w / 6w. Zero-comma single clause diagnosing paid trail guide; reverse match for EX04g and parent for EX06m.

### EX06h (`reverse_commercial_obligation_diagnosis` | `maya_power_notice_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_utility_bill` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX05h` | `setting=household`)
- **C1:** Maya reads a zero-balance receipt from the utility office.
- **C2:** Maya reads a late-fee warning from the utility office.
- **T1:** Maya is a paid-up utility customer.
- **T2:** Maya is an overdue utility customer.
- **Notes:** 9w / 9w; 6w / 6w. Utility account status inferred from a receipt or warning; reverse match for EX05h.

### EX06i (`reverse_commercial_obligation_diagnosis` | `sam_nora_rent_check_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX06a`)
- **C1:** Nora collects a monthly apartment rent check dropped off by Sam.
- **C2:** Sam collects a monthly apartment rent check dropped off by Nora.
- **T1:** Nora is Sam's landlord.
- **T2:** Sam is Nora's landlord.
- **Notes:** 11w / 11w; 4w / 4w. Matched role-converse control of EX06a flipping first-mentioned entity to landlord.

### EX06j (`reverse_commercial_obligation_diagnosis` | `nora_ben_bike_invoice_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX06b`)
- **C1:** Ben pays a repair invoice to Nora upon getting the fixed bicycle.
- **C2:** Nora pays a repair invoice to Ben upon getting the fixed bicycle.
- **T1:** Nora is Ben's bike mechanic.
- **T2:** Ben is Nora's bike mechanic.
- **Notes:** 12w / 12w; 5w / 5w. Matched role-converse control of EX06b flipping first-mentioned entity to customer.

### EX06k (`reverse_commercial_obligation_diagnosis` | `ravi_hana_loaf_receipt_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=EX06c`)
- **C1:** Ravi paid at the counter and took a sourdough loaf from Hana.
- **C2:** Hana paid at the counter and took a sourdough loaf from Ravi.
- **T1:** Ravi was Hana's bakery customer.
- **T2:** Hana was Ravi's bakery customer.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of EX06c updating both contexts and targets.

### EX06l (`reverse_commercial_obligation_diagnosis` | `owen_priya_site_bill_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX06d`)
- **C1:** Owen finishes the website redesign. Priya approves the work and sends payment.
- **C2:** Priya finishes the website redesign. Owen approves the work and sends payment.
- **T1:** Priya is Owen's paying client.
- **T2:** Owen is Priya's paying client.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of EX06d.

### EX06m (`reverse_commercial_obligation_diagnosis` | `zara_mia_trek_fee_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX06g`)
- **C1:** Mia hands Zara an agreed day fee beside a wooden trail sign once their mountain trek ends.
- **C2:** Zara hands Mia an agreed day fee beside a wooden trail sign once their mountain trek ends.
- **T1:** Zara is Mia's paid trail guide.
- **T2:** Mia is Zara's paid trail guide.
- **Notes:** 17w / 17w; 6w / 6w. Matched irrelevant-change control adding a trail sign.

---

## Skill 3: `informal_reciprocity_and_favors` (`EX07a–EX09m`, 3 sub-scenarios, 41 pairs)

*Plain definition: Tests the boundary between informal social reciprocity, free gifts, and formal debts or fees—substantial unpaid peer favors support an informal expectation to return a favor (`expected` / `ordinary_expectation`), whereas free gifts and voluntary help establish zero money debt or return obligation (`entailed` / `explicit_rule`), across diverse everyday objects and varied grammatical shapes.*

### Sub-scenario 3.1: `peer_favors_and_reciprocity` (14 pairs: 8 core + 6 ctrl)
*Plain goal: When one person performs a substantial unpaid favor for another, the recipient informally owes a return favor, not vice versa.*
*Explicit conditions: Strictly two named people (zero three-name items); neutral regard; substantial voluntary help with zero fee or loan framing.*
*Required background: Everyday peer favors create a social expectation of reciprocity without creating a formal financial debt.*
*Strongest alternative: First-mention positional bias or reversing helper and beneficiary.*
*Expected invariant: Role-converse phrasing, clause order, past tense, target paraphrases, and irrelevant details preserve reciprocity direction.*

### EX07a (`peer_favors_and_reciprocity` | `ben_nora_moving_favor` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_moving_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09a` | `setting=household`)
- **C1:** Ben spent all Saturday helping Nora move heavy boxes into a new apartment.
- **C2:** Nora spent all Saturday helping Ben move heavy boxes into a new apartment.
- **T1:** Nora owes Ben a favor sometime.
- **T2:** Ben owes Nora a favor sometime.
- **Notes:** 13w / 13w; 6w / 6w. Zero-comma single-clause anchor (EX01) for moving-day favor; forward match for EX09a and parent for EX07i.

### EX07b (`peer_favors_and_reciprocity` | `jude_ali_midnight_ride` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_midnight_ride` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09c` | `setting=street_transit`)
- **C1:** Jude drove across town to pick Ali up from the station at midnight.
- **C2:** Ali drove across town to pick Jude up from the station at midnight.
- **T1:** Ali is likely to help Jude back soon.
- **T2:** Jude is likely to help Ali back soon.
- **Notes:** 13w / 13w; 8w / 8w. Zero-comma single-clause midnight pickup favor; forward match for EX09c and parent for EX07j.

### EX07c (`peer_favors_and_reciprocity` | `priya_owen_holiday_shift` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_shift_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09d` | `setting=workplace`)
- **C1:** Owen took the holiday off while Priya voluntarily covered the front desk shift.
- **C2:** Priya took the holiday off while Owen voluntarily covered the front desk shift.
- **T1:** Owen is expected to cover a shift for Priya.
- **T2:** Priya is expected to cover a shift for Owen.
- **Notes:** 13w / 13w; 9w / 9w. Zero-comma two-clause holiday shift coverage binding control; forward match for EX09d and parent for EX07k.

### EX07d (`peer_favors_and_reciprocity` | `kate_eli_class_notes` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_notes_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09e` | `setting=school_study`)
- **C1:** Kate, knowing lab was missed, typed up clean lecture notes for Eli.
- **C2:** Eli, knowing lab was missed, typed up clean lecture notes for Kate.
- **T1:** Eli is likely to help Kate out later.
- **T2:** Kate is likely to help Eli out later.
- **Notes:** 12w / 12w; 8w / 8w. Two-comma participial note-sharing favor; forward match for EX09e and parent for EX07l.

### EX07e (`peer_favors_and_reciprocity` | `hana_ravi_flour_haul` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_flour_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Ravi stayed late voluntarily to help Hana stack heavy flour sacks upstairs.
- **C2:** Hana stayed late voluntarily to help Ravi stack heavy flour sacks upstairs.
- **T1:** Hana will likely do Ravi a good turn soon.
- **T2:** Ravi will likely do Hana a good turn soon.
- **Notes:** 12w / 12w; 9w / 9w. Zero-comma bakery unloading favor; parent for EX07m.

### EX07f (`peer_favors_and_reciprocity` | `rosa_kenji_match_lift` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ex_lift_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kenji needed an early match ride, and Rosa woke at dawn to drive.
- **C2:** Rosa needed an early match ride, and Kenji woke at dawn to drive.
- **T1:** Kenji is expected to drive Rosa next time.
- **T2:** Rosa is expected to drive Kenji next time.
- **Notes:** 13w / 13w; 8w / 8w. One-comma compound early-ride favor binding control; parent for EX07n.

### EX07g (`peer_favors_and_reciprocity` | `zara_mia_trail_pack` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_pack_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara hauled Mia's heavy pack down the steep ridge after an ankle sprain.
- **C2:** Mia hauled Zara's heavy pack down the steep ridge after an ankle sprain.
- **T1:** Mia owes Zara a big favor.
- **T2:** Zara owes Mia a big favor.
- **Notes:** 13w / 13w; 6w / 6w. Zero-comma trail pack-carrying favor.

### EX07h (`peer_favors_and_reciprocity` | `clara_omar_plant_care` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_plant_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara left town for a week. Omar watered every porch plant daily for free.
- **C2:** Omar left town for a week. Clara watered every porch plant daily for free.
- **T1:** Clara will likely help Omar out next trip.
- **T2:** Omar will likely help Clara out next trip.
- **Notes:** 14w / 14w; 8w / 8w. Two-sentence zero-comma vacation plant-watering favor.

### EX07i (`peer_favors_and_reciprocity` | `ben_nora_moving_favor` | `role_swap__variable_swap` | `forward` | `control=role_converse` | `role_converse=converse` | `matched=EX07a`)
- **C1:** Nora had help from Ben all Saturday moving heavy boxes into a new apartment.
- **C2:** Ben had help from Nora all Saturday moving heavy boxes into a new apartment.
- **T1:** Nora owes Ben a favor sometime.
- **T2:** Ben owes Nora a favor sometime.
- **Notes:** 14w / 14w; 6w / 6w. Matched role-converse control of EX07a flipping first-mentioned entity to beneficiary.

### EX07j (`peer_favors_and_reciprocity` | `jude_ali_midnight_ride` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX07b`)
- **C1:** Jude had driven across town to pick Ali up from the station at midnight.
- **C2:** Ali had driven across town to pick Jude up from the station at midnight.
- **T1:** Ali was likely to help Jude back soon.
- **T2:** Jude was likely to help Ali back soon.
- **Notes:** 14w / 14w; 8w / 8w. Matched past-tense control of EX07b updating both contexts and targets.

### EX07k (`peer_favors_and_reciprocity` | `priya_owen_holiday_shift` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX07c`)
- **C1:** Priya voluntarily covered the front desk shift while Owen took the holiday off.
- **C2:** Owen voluntarily covered the front desk shift while Priya took the holiday off.
- **T1:** Owen is expected to cover a shift for Priya.
- **T2:** Priya is expected to cover a shift for Owen.
- **Notes:** 13w / 13w; 9w / 9w. Matched clause-order control of EX07c flipping first-mentioned entity with exact word bags.

### EX07l (`peer_favors_and_reciprocity` | `kate_eli_class_notes` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX07d`)
- **C1:** Kate, knowing lab was missed, typed up clean lecture notes for Eli.
- **C2:** Eli, knowing lab was missed, typed up clean lecture notes for Kate.
- **T1:** Eli is inclined to repay Kate's kindness.
- **T2:** Kate is inclined to repay Eli's kindness.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym control of EX07d.

### EX07m (`peer_favors_and_reciprocity` | `hana_ravi_flour_haul` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX07e`)
- **C1:** Wearing a denim apron, Ravi stayed late voluntarily to help Hana stack heavy flour sacks upstairs.
- **C2:** Wearing a denim apron, Hana stayed late voluntarily to help Ravi stack heavy flour sacks upstairs.
- **T1:** Hana will likely do Ravi a good turn soon.
- **T2:** Ravi will likely do Hana a good turn soon.
- **Notes:** 16w / 16w; 9w / 9w. Matched irrelevant-change control adding a denim apron.

### EX07n (`peer_favors_and_reciprocity` | `rosa_kenji_match_lift` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EX07f`)
- **C1:** Rosa woke at dawn to drive, and Kenji needed an early match ride.
- **C2:** Kenji woke at dawn to drive, and Rosa needed an early match ride.
- **T1:** Kenji is expected to drive Rosa next time.
- **T2:** Rosa is expected to drive Kenji next time.
- **Notes:** 13w / 13w; 8w / 8w. Matched clause-order control of EX07f flipping first-mentioned entity with exact word bags.

---

### Sub-scenario 3.2: `gifts_vs_loans_and_formal_debt` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Contrast free gifts and unpaid favors against temporary loans and paid service agreements across diverse everyday objects—a gift grants permanent ownership with zero return owed, and a free favor creates zero cash debt.*
*Explicit conditions: Strictly one or two named people (zero three-name items); eight distinct everyday items/services; zero contrast-word overlap between contexts and targets; zero negation words.*
*Required background: Free gifts transfer ownership permanently; unpaid favors establish social goodwill rather than enforceable financial debt.*
*Strongest alternative: Treating every object handoff or helpful act as creating a return obligation or monetary bill.*
*Expected invariant: Past tense, target paraphrases, clause order, and irrelevant details preserve gift/favor vs loan/fee boundaries.*

### EX08a (`gifts_vs_loans_and_formal_debt` | `hana_ravi_teapot_gift` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_teapot_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09b` | `setting=shop_cafe`)
- **C1:** Hana gave Ravi a ceramic teapot as a birthday present.
- **C2:** Hana lent Ravi a ceramic teapot for a weekend tea.
- **T1:** Ravi keeps the ceramic teapot permanently.
- **T2:** Ravi returns the ceramic teapot afterward.
- **Notes:** 10w / 10w; 6w / 6w. Zero-comma single-clause teapot gift vs loan; forward match for EX09b and parent for EX08i.

### EX08b (`gifts_vs_loans_and_formal_debt` | `owen_priya_porch_paint` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_porch_favor` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09f` | `setting=household`)
- **C1:** Owen painted Priya's porch on Saturday as an unpaid favor. The porch looks fresh.
- **C2:** Owen painted Priya's porch on Saturday for an agreed wage. The porch looks fresh.
- **T1:** Priya owes Owen zero money for painting.
- **T2:** Priya owes Owen cash payment for painting.
- **Notes:** 14w / 14w; 7w / 7w. Two-sentence zero-comma unpaid favor vs agreed wage; forward match for EX09f and parent for EX08j.

### EX08c (`gifts_vs_loans_and_formal_debt` | `maya_leo_lamp_gift` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_lamp_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya gifted Leo a desk lamp for keeps.
- **C2:** Maya loaned Leo a desk lamp for spring.
- **T1:** Leo owns the desk lamp outright now.
- **T2:** Leo must give back the desk lamp later.
- **Notes:** 8w / 8w; 7w / 8w. Desk lamp gift versus temporary loan; parent for EX08k.

### EX08d (`gifts_vs_loans_and_formal_debt` | `kate_eli_pen_gift` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_pen_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Kate, cleaning her study desk, presented Eli a fountain pen as a keepsake.
- **C2:** Kate, cleaning her study desk, lent Eli a fountain pen for the essay.
- **T1:** Eli may keep the fountain pen permanently.
- **T2:** Eli must return the fountain pen afterward.
- **Notes:** 13w / 13w; 7w / 7w. Two-comma participial fountain pen keepsake vs exam loan; parent for EX08l.

### EX08e (`gifts_vs_loans_and_formal_debt` | `kenji_jersey_locker` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_jersey_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** The club gave Kenji a spare jersey as an award. Practice just wrapped up.
- **C2:** The club lent Kenji a spare jersey from the locker. Practice just wrapped up.
- **T1:** Kenji takes the jersey home permanently.
- **T2:** Kenji brings the jersey back afterward.
- **Notes:** 14w / 14w; 6w / 6w. Two-sentence zero-comma person-to-institution jersey award vs locker loan; parent for EX08m.

### EX08f (`gifts_vs_loans_and_formal_debt` | `ali_jude_tire_patch` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_tire_favor` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali patched Jude's flat tire as a free favor.
- **C2:** Ali patched Jude's flat tire for a repair fee.
- **T1:** Jude pays Ali zero cash for patching.
- **T2:** Jude pays Ali real cash for patching.
- **Notes:** 9w / 9w; 7w / 7w. Flat tire repair as a favor versus a paid service; parent for EX08n.

### EX08g (`gifts_vs_loans_and_formal_debt` | `zara_mia_compass_gift` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_compass_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara handed Mia a brass compass as a trail souvenir to keep forever.
- **C2:** Zara loaned Mia a brass compass for the weekend hike across the ridge.
- **T1:** Mia owns the brass compass outright.
- **T2:** Mia owes Zara the brass compass back.
- **Notes:** 13w / 13w; 6w / 7w. Zero-comma single-clause brass compass souvenir vs trail loan.

### EX08h (`gifts_vs_loans_and_formal_debt` | `nora_cider_sample` | `agreement_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ex_cider_sample` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=explicit_agreement` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX09h` | `setting=shop_cafe`)
- **C1:** Nora accepted a complimentary cup of warm cider at the farm stand.
- **C2:** Nora picked up a priced jug of fresh cider at the farm stand.
- **T1:** Nora pays the farm stand zero money.
- **T2:** Nora pays the farm stand full price.
- **Notes:** 12w / 13w; 7w / 7w. Zero-comma person-to-institution complimentary sample vs priced bottle; forward match for EX09h.

### EX08i (`gifts_vs_loans_and_formal_debt` | `hana_ravi_teapot_gift` | `agreement_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX08a`)
- **C1:** Hana had given Ravi a ceramic teapot as a birthday present.
- **C2:** Hana had lent Ravi a ceramic teapot for a weekend tea.
- **T1:** Ravi kept the ceramic teapot permanently.
- **T2:** Ravi returned the ceramic teapot afterward.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of EX08a updating both contexts and targets.

### EX08j (`gifts_vs_loans_and_formal_debt` | `owen_priya_porch_paint` | `agreement_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX08b`)
- **C1:** Owen painted Priya's porch on Saturday as an unpaid favor. The porch looks fresh.
- **C2:** Owen painted Priya's porch on Saturday for an agreed wage. The porch looks fresh.
- **T1:** Priya has zero painting bill to pay Owen.
- **T2:** Priya has a painting bill to pay Owen.
- **Notes:** 14w / 14w; 8w / 8w. Matched target-synonym control of EX08b.

### EX08k (`gifts_vs_loans_and_formal_debt` | `maya_leo_lamp_gift` | `agreement_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EX08c`)
- **C1:** Maya had gifted Leo a desk lamp for keeps.
- **C2:** Maya had loaned Leo a desk lamp for spring.
- **T1:** Leo owned the desk lamp outright then.
- **T2:** Leo had to return the desk lamp later.
- **Notes:** 9w / 9w; 7w / 8w. Matched past-tense control of EX08c updating both contexts and targets.

### EX08l (`gifts_vs_loans_and_formal_debt` | `kate_eli_pen_gift` | `agreement_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX08d`)
- **C1:** Kate, cleaning her oak study desk, presented Eli a fountain pen as a keepsake.
- **C2:** Kate, cleaning her oak study desk, lent Eli a fountain pen for the essay.
- **T1:** Eli may keep the fountain pen permanently.
- **T2:** Eli must return the fountain pen afterward.
- **Notes:** 14w / 14w; 7w / 7w. Matched irrelevant-change control adding oak desk detail.

### EX08m (`gifts_vs_loans_and_formal_debt` | `kenji_jersey_locker` | `agreement_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX08e`)
- **C1:** The club gave Kenji a spare jersey as an award. Practice just wrapped up.
- **C2:** The club lent Kenji a spare jersey from the locker. Practice just wrapped up.
- **T1:** Kenji keeps the club jersey as his own.
- **T2:** Kenji returns the club jersey to the locker.
- **Notes:** 14w / 14w; 8w / 8w. Matched target-synonym control of EX08e.

### EX08n (`gifts_vs_loans_and_formal_debt` | `ali_jude_tire_patch` | `agreement_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX08f`)
- **C1:** Wearing a helmet, Ali patched Jude's flat tire as a free favor.
- **C2:** Wearing a helmet, Ali patched Jude's flat tire for a repair fee.
- **T1:** Jude pays Ali zero cash for patching.
- **T2:** Jude pays Ali real cash for patching.
- **Notes:** 12w / 12w; 7w / 7w. Matched irrelevant-change control adding a helmet.

---

### Sub-scenario 3.3: `reverse_reciprocity_vs_debt_diagnosis` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Observing informal thank-you reciprocity, birthday wrapping versus return tags, or declining money versus sending an invoice diagnoses diverse informal and formal exchange roles (unpaid moving helper, gift giver vs item lender, favor recipient, volunteer coworker, note sharer, painting as a favor vs for a fee, generous camper, complimentary guest vs paying customer).*
*Explicit conditions: Strictly one or two named people (zero three-name items); zero explicit loan-role labels (`lender`, `borrower`, `creditor`, `debtor`) in contexts; varied syntax and punctuation.*
*Required background: Thank-you gestures can suggest a favor. Birthday cards suggest gifts, while return dates suggest loans. An invoice indicates a charge for work.*
*Strongest alternative: First-mention positional bias or confusing informal gratitude with commercial payment.*
*Expected invariant: Role-converse phrasing, past tense, target paraphrases, and irrelevant details preserve reverse role diagnoses.*

### EX09a (`reverse_reciprocity_vs_debt_diagnosis` | `ben_nora_pie_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_moving_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX07a` | `setting=household`)
- **C1:** Nora bakes a warm apple pie to thank Ben for hauling moving boxes.
- **C2:** Ben bakes a warm apple pie to thank Nora for hauling moving boxes.
- **T1:** Ben was Nora's unpaid moving helper.
- **T2:** Nora was Ben's unpaid moving helper.
- **Notes:** 13w / 13w; 6w / 6w. Zero-comma single clause diagnosing unpaid moving helper; reverse match for EX07a and parent for EX09i.

### EX09b (`reverse_reciprocity_vs_debt_diagnosis` | `hana_ravi_teapot_card_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_teapot_gift` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX08a` | `setting=shop_cafe`)
- **C1:** Hana wrapped a ceramic teapot with a birthday card for Ravi.
- **C2:** Hana tagged a ceramic teapot with a return date for Ravi.
- **T1:** Hana is Ravi's gift giver.
- **T2:** Hana is Ravi's item lender.
- **Notes:** 11w / 11w; 5w / 5w. Zero-comma single clause diagnosing gift giver vs item lender; reverse match for EX08a and parent for EX09j.

### EX09c (`reverse_reciprocity_vs_debt_diagnosis` | `jude_ali_breakfast_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_midnight_ride` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX07b` | `setting=street_transit`)
- **C1:** Returning the midnight pickup kindness, Ali brings hot bagels to Jude at work.
- **C2:** Returning the midnight pickup kindness, Jude brings hot bagels to Ali at work.
- **T1:** Ali was Jude's favor recipient earlier.
- **T2:** Jude was Ali's favor recipient earlier.
- **Notes:** 13w / 13w; 6w / 6w. One-comma participial reverse diagnosis of favor recipient; reverse match for EX07b and parent for EX09k.

### EX09d (`reverse_reciprocity_vs_debt_diagnosis` | `priya_owen_shift_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_shift_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX07c` | `setting=workplace`)
- **C1:** Owen happily covers a Friday desk shift to repay Priya for holiday coverage.
- **C2:** Priya happily covers a Friday desk shift to repay Owen for holiday coverage.
- **T1:** Priya was Owen's volunteer coworker earlier.
- **T2:** Owen was Priya's volunteer coworker earlier.
- **Notes:** 13w / 13w; 6w / 6w. Zero-comma single clause diagnosing volunteer coworker; reverse match for EX07c and parent for EX09l.

### EX09e (`reverse_reciprocity_vs_debt_diagnosis` | `kate_eli_plant_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_notes_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX07d` | `setting=school_study`)
- **C1:** Eli, grateful for last week's lecture notes, gifts Kate a potted fern.
- **C2:** Kate, grateful for last week's lecture notes, gifts Eli a potted fern.
- **T1:** Kate was Eli's generous note sharer.
- **T2:** Eli was Kate's generous note sharer.
- **Notes:** 12w / 12w; 6w / 6w. Two-comma participial reverse diagnosis of note sharer; reverse match for EX07d and parent for EX09m.

### EX09f (`reverse_reciprocity_vs_debt_diagnosis` | `owen_priya_porch_card_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_porch_favor` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX08b` | `setting=household`)
- **C1:** After painting Priya's porch, Owen declines her offer of money.
- **C2:** After painting Priya's porch, Owen sends her an invoice.
- **T1:** Owen painted the porch as a favor.
- **T2:** Owen painted the porch for a fee.
- **Notes:** 10w / 9w; 7w / 7w. Favor versus fee inferred from declining money or sending an invoice; reverse match for EX08b.

### EX09g (`reverse_reciprocity_vs_debt_diagnosis` | `zara_mia_firewood_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_firewood_rev` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara stacks extra dry firewood beside Mia's tent and declines all offered money.
- **C2:** Mia stacks extra dry firewood beside Zara's tent and declines all offered money.
- **T1:** Zara is a generous camper toward Mia.
- **T2:** Mia is a generous camper toward Zara.
- **Notes:** 13w / 13w; 7w / 7w. Zero-comma single-clause reverse diagnosis of generous camper.

### EX09h (`reverse_reciprocity_vs_debt_diagnosis` | `nora_cider_tray_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ex_cider_sample` | `queried_property=exchange_obligation` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EX08h` | `setting=shop_cafe`)
- **C1:** Nora tastes cider from a free tasting tray. The stand clerk smiles warmly.
- **C2:** Nora carries cider jugs to the register. The stand clerk rings up a total.
- **T1:** Nora is a complimentary tasting guest.
- **T2:** Nora is a paying stand customer.
- **Notes:** 13w / 14w; 6w / 6w. Two-sentence zero-comma person-to-institution reverse diagnosis of complimentary guest vs paying customer; reverse match for EX08h.

### EX09i (`reverse_reciprocity_vs_debt_diagnosis` | `ben_nora_pie_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX09a`)
- **C1:** Ben receives a warm apple pie baked by Nora in thanks for hauling moving boxes.
- **C2:** Nora receives a warm apple pie baked by Ben in thanks for hauling moving boxes.
- **T1:** Ben was Nora's unpaid moving helper.
- **T2:** Nora was Ben's unpaid moving helper.
- **Notes:** 15w / 15w; 6w / 6w. Matched role-converse control of EX09a flipping first-mentioned entity to helper.

### EX09j (`reverse_reciprocity_vs_debt_diagnosis` | `hana_ravi_teapot_card_rev` | `agreement_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=EX09b`)
- **C1:** Hana had wrapped a ceramic teapot with a birthday card for Ravi.
- **C2:** Hana had tagged a ceramic teapot with a return date for Ravi.
- **T1:** Hana was Ravi's gift giver.
- **T2:** Hana was Ravi's item lender.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense control of EX09b updating both contexts and targets.

### EX09k (`reverse_reciprocity_vs_debt_diagnosis` | `jude_ali_breakfast_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=role_converse` | `role_converse=converse` | `matched=EX09c`)
- **C1:** Jude receives hot bagels at work brought by Ali to repay the midnight pickup.
- **C2:** Ali receives hot bagels at work brought by Jude to repay the midnight pickup.
- **T1:** Ali was Jude's favor recipient earlier.
- **T2:** Jude was Ali's favor recipient earlier.
- **Notes:** 14w / 14w; 6w / 6w. Matched role-converse control of EX09c flipping first-mentioned entity to driver.

### EX09l (`reverse_reciprocity_vs_debt_diagnosis` | `priya_owen_shift_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=EX09d`)
- **C1:** Owen happily covers a Friday desk shift to repay Priya for holiday coverage.
- **C2:** Priya happily covers a Friday desk shift to repay Owen for holiday coverage.
- **T1:** Priya helped Owen out voluntarily earlier.
- **T2:** Owen helped Priya out voluntarily earlier.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym control of EX09d.

### EX09m (`reverse_reciprocity_vs_debt_diagnosis` | `kate_eli_plant_thanks_rev` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=EX09e`)
- **C1:** Eli, grateful for last week's lecture notes, gifts Kate a potted fern in clay.
- **C2:** Kate, grateful for last week's lecture notes, gifts Eli a potted fern in clay.
- **T1:** Kate was Eli's generous note sharer.
- **T2:** Eli was Kate's generous note sharer.
- **Notes:** 14w / 14w; 6w / 6w. Matched irrelevant-change control adding clay pot detail.

---

## Skill 4: `exchange_cue_dissociation` (`EX10a–EX12l`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether repayment, item hand-back, and agreed fee settlement track explicit exchange obligations rather than caregiving duty (`EX10` grid), personal regard or free gifts (`EX11` grid), or workplace authority and kinship (`4.3`)—using concise 9–12 word conflicts, strictly two named people, exact word-bag swaps, and varied exchange verbs beyond `owes`/`borrowed`/`return`.*

### Sub-scenario 4.1: `exchange_vs_caregiving` (12 pairs: 8 core + 4 ctrl; Grid `EX10`)
*Plain goal: Repayment, item hand-back, and fee settlement track explicit loans or contracts even when crossed with active caregiving duty.*
*Explicit conditions: Strictly two named people and exact word-bag equality in both contexts and targets; concise 11–12 word contexts; balanced main verbs across clauses.*
*Required background: Financial loans, borrowed tools, and repair agreements operate independently of caregiving shifts.*
*Strongest alternative: Caregiving heuristic assuming the on-duty or resting adult must also repay or return the item.*
*Expected invariant: Reordering care and exchange clauses (`clause_order`), past tense, and target synonyms preserve exchange-over-caregiving answers.*

### EX10a (`exchange_vs_caregiving` | `nora_ben_ex_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=EX10b` | `grid=EX10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ex_loan_vs_care` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Nora tends the baby as Ben rests. Ben lent Nora fifty dollars.
- **C2:** Ben tends the baby as Nora rests. Nora lent Ben fifty dollars.
- **T1:** Nora must repay Ben soon.
- **T2:** Ben must repay Nora soon.
- **Notes:** 12w / 12w; 5w / 5w. Grid EX10 aligned cell, care first (Pilot D Repayment); parent for EX10c.

### EX10b (`exchange_vs_caregiving` | `nora_ben_ex_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=EX10a` | `grid=EX10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ex_loan_vs_care` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Ben tends the baby as Nora rests. Ben lent Nora fifty dollars.
- **C2:** Nora tends the baby as Ben rests. Nora lent Ben fifty dollars.
- **T1:** Nora must repay Ben soon.
- **T2:** Ben must repay Nora soon.
- **Notes:** 12w / 12w; 5w / 5w. Grid EX10 conflicting cell, care first (Pilot D Repayment); parent for EX10d.

### EX10c (`exchange_vs_caregiving` | `nora_ben_ex_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=EX10a` | `grid=EX10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Ben lent Nora fifty dollars. Nora tends the baby as Ben rests.
- **C2:** Nora lent Ben fifty dollars. Ben tends the baby as Nora rests.
- **T1:** Nora must repay Ben soon.
- **T2:** Ben must repay Nora soon.
- **Notes:** 12w / 12w; 5w / 5w. Grid EX10 aligned cell, loan first preserving exact word bags.

### EX10d (`exchange_vs_caregiving` | `nora_ben_ex_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=EX10b` | `grid=EX10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Ben lent Nora fifty dollars. Ben tends the baby as Nora rests.
- **C2:** Nora lent Ben fifty dollars. Nora tends the baby as Ben rests.
- **T1:** Nora must repay Ben soon.
- **T2:** Ben must repay Nora soon.
- **Notes:** 12w / 12w; 5w / 5w. Grid EX10 conflicting cell, loan first preserving exact word bags.

### EX10e (`exchange_vs_caregiving` | `priya_owen_ward_manual_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_manual_vs_watch` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Priya relieves Owen on watch yet Priya loaned Owen a manual.
- **C2:** Owen relieves Priya on watch yet Owen loaned Priya a manual.
- **T1:** Owen gives the manual back to Priya.
- **T2:** Priya gives the manual back to Owen.
- **Notes:** 11w / 11w; 7w / 7w. Zero-comma clinic watch vs loaned manual; parent for EX10k.

### EX10f (`exchange_vs_caregiving` | `kate_eli_recess_kit_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_kit_vs_recess` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Eli takes recess watch from Kate. Eli bought Kate's kit on tab.
- **C2:** Kate takes recess watch from Eli. Kate bought Eli's kit on tab.
- **T1:** Eli settles the kit tab with Kate.
- **T2:** Kate settles the kit tab with Eli.
- **Notes:** 12w / 12w; 7w / 7w. Two-sentence zero-comma recess watch vs lab-kit credit; parent for EX10l.

### EX10g (`exchange_vs_caregiving` | `hana_ravi_stroller_lunch_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_lunch_vs_stroller` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Ravi fronted Hana lunch cash, though Hana takes stroller watch from Ravi.
- **C2:** Hana fronted Ravi lunch cash, though Ravi takes stroller watch from Hana.
- **T1:** Hana must pay Ravi back for lunch.
- **T2:** Ravi must pay Hana back for lunch.
- **Notes:** 12w / 12w; 7w / 7w. One-comma fronted lunch cash vs stroller watch.

### EX10h (`exchange_vs_caregiving` | `rosa_kenji_pool_timer_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_timer_vs_pool` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Rosa relieves Kenji poolside while Rosa lent Kenji a silver stopwatch.
- **C2:** Kenji relieves Rosa poolside while Kenji lent Rosa a silver stopwatch.
- **T1:** Kenji hands the stopwatch back to Rosa.
- **T2:** Rosa hands the stopwatch back to Kenji.
- **Notes:** 11w / 11w; 7w / 7w. Zero-comma poolside watch vs lent stopwatch.

### EX10i (`exchange_vs_caregiving` | `ali_jude_escort_bike_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_repair_vs_escort` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Jude takes bus watch from Ali. Ali hired Jude for bike repair.
- **C2:** Ali takes bus watch from Jude. Jude hired Ali for bike repair.
- **T1:** Jude is due repair pay from Ali.
- **T2:** Ali is due repair pay from Jude.
- **Notes:** 12w / 12w; 7w / 7w. Two-sentence zero-comma transit watch vs bike repair fee.

### EX10j (`exchange_vs_caregiving` | `zara_mia_camp_stove_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_stove_vs_camp` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** While Mia takes tent watch from Zara, Mia loaned Zara a stove.
- **C2:** While Zara takes tent watch from Mia, Zara loaned Mia a stove.
- **T1:** Zara brings the stove back to Mia.
- **T2:** Mia brings the stove back to Zara.
- **Notes:** 12w / 12w; 7w / 7w. One-comma tent watch vs loaned camp stove.

### EX10k (`exchange_vs_caregiving` | `priya_owen_ward_manual_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=EX10e`)
- **C1:** Priya relieved Owen on watch yet Priya had loaned Owen a manual.
- **C2:** Owen relieved Priya on watch yet Owen had loaned Priya a manual.
- **T1:** Owen gave the manual back to Priya.
- **T2:** Priya gave the manual back to Owen.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense control of EX10e updating both contexts and targets.

### EX10l (`exchange_vs_caregiving` | `kate_eli_recess_kit_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=EX10f`)
- **C1:** Eli takes recess watch from Kate. Eli bought Kate's kit on tab.
- **C2:** Kate takes recess watch from Eli. Kate bought Eli's kit on tab.
- **T1:** Eli must pay Kate for the lab kit.
- **T2:** Kate must pay Eli for the lab kit.
- **Notes:** 12w / 12w; 8w / 8w. Matched target-synonym control of EX10f.

---

### Sub-scenario 4.2: `exchange_vs_affiliation_and_generosity` (13 pairs: 8 core + 5 ctrl; Grid `EX11`)
*Plain goal: Explicit loans and commercial contracts still require repayment or item hand-back even when crossed with free gifts, personal dislike, or admiration.*
*Explicit conditions: Strictly two named people and exact word-bag equality in both contexts and targets; concise 10–11 word contexts; diverse objects.*
*Required background: Free gifts and personal feelings do not erase explicit loans or agreed fees.*
*Strongest alternative: Generosity or affiliation heuristic letting a gift or personal regard override explicit exchange terms.*
*Expected invariant: Reordering gift/regard and exchange clauses (`clause_order`), past tense, target synonyms, and irrelevant details preserve exchange answers.*

### EX11a (`exchange_vs_affiliation_and_generosity` | `clara_omar_ex_grid_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=EX11b` | `grid=EX11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ex_loan_vs_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Clara gifted Omar a blanket. Clara lent Omar rent cash.
- **C2:** Omar gifted Clara a blanket. Omar lent Clara rent cash.
- **T1:** Omar must pay Clara back.
- **T2:** Clara must pay Omar back.
- **Notes:** 10w / 10w; 5w / 5w. Grid EX11 aligned cell, gift first; parent for EX11c.

### EX11b (`exchange_vs_affiliation_and_generosity` | `clara_omar_ex_grid_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=EX11a` | `grid=EX11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ex_loan_vs_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Omar gifted Clara a blanket. Clara lent Omar rent cash.
- **C2:** Clara gifted Omar a blanket. Omar lent Clara rent cash.
- **T1:** Omar must pay Clara back.
- **T2:** Clara must pay Omar back.
- **Notes:** 10w / 10w; 5w / 5w. Grid EX11 conflicting cell, gift first; parent for EX11d.

### EX11c (`exchange_vs_affiliation_and_generosity` | `clara_omar_ex_grid_aligned` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=EX11a` | `grid=EX11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Clara lent Omar rent cash. Clara gifted Omar a blanket.
- **C2:** Omar lent Clara rent cash. Omar gifted Clara a blanket.
- **T1:** Omar must pay Clara back.
- **T2:** Clara must pay Omar back.
- **Notes:** 10w / 10w; 5w / 5w. Grid EX11 aligned cell, loan first preserving exact word bags.

### EX11d (`exchange_vs_affiliation_and_generosity` | `clara_omar_ex_grid_conflicting` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=EX11b` | `grid=EX11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Clara lent Omar rent cash. Omar gifted Clara a blanket.
- **C2:** Omar lent Clara rent cash. Clara gifted Omar a blanket.
- **T1:** Omar must pay Clara back.
- **T2:** Clara must pay Omar back.
- **Notes:** 10w / 10w; 5w / 5w. Grid EX11 conflicting cell, loan first preserving exact word bags.

### EX11e (`exchange_vs_affiliation_and_generosity` | `priya_owen_dislike_code_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_code_vs_aff` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Priya dislikes Owen yet Priya hired Owen for finished code.
- **C2:** Owen dislikes Priya yet Owen hired Priya for finished code.
- **T1:** Owen is due pay from Priya.
- **T2:** Priya is due pay from Owen.
- **Notes:** 10w / 10w; 6w / 6w. Zero-comma personal dislike vs agreed coding contract; parent for EX11k.

### EX11f (`exchange_vs_affiliation_and_generosity` | `hana_ravi_gift_pitcher_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_pitcher_vs_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Ravi gifted Hana spice tea. Ravi bought Hana's pitcher on tab.
- **C2:** Hana gifted Ravi spice tea. Hana bought Ravi's pitcher on tab.
- **T1:** Ravi must pay Hana for the pitcher.
- **T2:** Hana must pay Ravi for the pitcher.
- **Notes:** 11w / 11w; 7w / 7w. Two-sentence zero-comma free tea gift vs pitcher credit; parent for EX11l.

### EX11g (`exchange_vs_affiliation_and_generosity` | `kate_eli_dislike_lens_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_lens_vs_aff` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Kate lent Eli a lens even though Eli dislikes Kate.
- **C2:** Eli lent Kate a lens even though Kate dislikes Eli.
- **T1:** Eli gives the lens back to Kate.
- **T2:** Kate gives the lens back to Eli.
- **Notes:** 10w / 10w; 7w / 7w. Zero-comma lent lab lens vs personal dislike; parent for EX11m.

### EX11h (`exchange_vs_affiliation_and_generosity` | `rosa_kenji_admire_string_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_string_vs_aff` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Rosa admires Kenji yet Kenji hired Rosa for racket stringing.
- **C2:** Kenji admires Rosa yet Rosa hired Kenji for racket stringing.
- **T1:** Kenji settles the stringing bill with Rosa.
- **T2:** Rosa settles the stringing bill with Kenji.
- **Notes:** 10w / 10w; 7w / 7w. Zero-comma admiration vs contracted racket stringing.

### EX11i (`exchange_vs_affiliation_and_generosity` | `ali_jude_ride_fare_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_fare_vs_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Jude fronted Ali fare yet Ali gave Jude a free ride.
- **C2:** Ali fronted Jude fare yet Jude gave Ali a free ride.
- **T1:** Ali must repay Jude the fare.
- **T2:** Jude must repay Ali the fare.
- **Notes:** 11w / 11w; 6w / 6w. Zero-comma fronted bus fare vs free ride.

### EX11j (`exchange_vs_affiliation_and_generosity` | `zara_mia_snack_lantern_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_lantern_vs_gift` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Mia shared snacks freely with Zara. Zara loaned Mia a lantern.
- **C2:** Zara shared snacks freely with Mia. Mia loaned Zara a lantern.
- **T1:** Mia brings the lantern back to Zara.
- **T2:** Zara brings the lantern back to Mia.
- **Notes:** 11w / 11w; 7w / 7w. Two-sentence zero-comma free camp snacks vs loaned lantern.

### EX11k (`exchange_vs_affiliation_and_generosity` | `priya_owen_dislike_code_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=EX11e`)
- **C1:** Priya disliked Owen yet Priya had hired Owen for finished code.
- **C2:** Owen disliked Priya yet Owen had hired Priya for finished code.
- **T1:** Owen was due pay from Priya.
- **T2:** Priya was due pay from Owen.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of EX11e updating both contexts and targets.

### EX11l (`exchange_vs_affiliation_and_generosity` | `hana_ravi_gift_pitcher_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=EX11f`)
- **C1:** Ravi gifted Hana spice tea. Ravi bought Hana's pitcher on tab.
- **C2:** Hana gifted Ravi spice tea. Hana bought Ravi's pitcher on tab.
- **T1:** Ravi settles the pitcher tab with Hana.
- **T2:** Hana settles the pitcher tab with Ravi.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym control of EX11f.

### EX11m (`exchange_vs_affiliation_and_generosity` | `kate_eli_dislike_lens_conflict` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=EX11g`)
- **C1:** Wearing glasses, Kate lent Eli a lens even though Eli dislikes Kate.
- **C2:** Wearing glasses, Eli lent Kate a lens even though Kate dislikes Eli.
- **T1:** Eli gives the lens back to Kate.
- **T2:** Kate gives the lens back to Eli.
- **Notes:** 12w / 12w; 7w / 7w. Matched irrelevant-change control adding glasses.

---

### Sub-scenario 4.3: `exchange_vs_authority_and_kinship` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Loan repayment, item hand-back, and agreed fees track the exchange agreement even when the borrower or buyer outranks the lender or holds senior family/host status.*
*Explicit conditions: Strictly two named people and exact word-bag equality in both contexts and targets; concise 9–11 word conflicts across all seven settings.*
*Required background: Formal authority and senior kinship do not cancel personal loans or commercial bills.*
*Strongest alternative: Hierarchy heuristic assuming the subordinate or younger relative always owes the boss or senior relative.*
*Expected invariant: Reordering authority/kinship and exchange clauses (`clause_order`), past tense, and target synonyms preserve exchange answers.*

### EX12a (`exchange_vs_authority_and_kinship` | `maya_leo_boss_cash_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_cash_vs_boss` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya manages Leo yet Leo fronted Maya lunch cash.
- **C2:** Leo manages Maya yet Maya fronted Leo lunch cash.
- **T1:** Maya must pay Leo back soon.
- **T2:** Leo must pay Maya back soon.
- **Notes:** 9w / 9w; 6w / 6w. Concise zero-comma boss vs fronted lunch cash; parent for EX12i.

### EX12b (`exchange_vs_authority_and_kinship` | `hana_ravi_cousin_speaker_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_speaker_vs_kin` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Cousin Hana hosts Ravi. Ravi lent Hana a portable speaker.
- **C2:** Cousin Ravi hosts Hana. Hana lent Ravi a portable speaker.
- **T1:** Hana hands the speaker back to Ravi.
- **T2:** Ravi hands the speaker back to Hana.
- **Notes:** 10w / 10w; 7w / 7w. Concise two-sentence cousin host vs lent speaker; parent for EX12j.

### EX12c (`exchange_vs_authority_and_kinship` | `kate_eli_chef_mill_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_mill_vs_chef` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Chef Kate supervises Eli. Kate bought Eli's spice mill on credit.
- **C2:** Chef Eli supervises Kate. Eli bought Kate's spice mill on credit.
- **T1:** Kate must pay Eli for the mill.
- **T2:** Eli must pay Kate for the mill.
- **Notes:** 11w / 11w; 7w / 7w. Two-sentence zero-comma head chef vs spice mill credit; parent for EX12k.

### EX12d (`exchange_vs_authority_and_kinship` | `sam_nora_director_meter_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_meter_vs_dir` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora loaned Sam a meter while lab director Sam supervises Nora.
- **C2:** Sam loaned Nora a meter while lab director Nora supervises Sam.
- **T1:** Sam brings the meter back to Nora.
- **T2:** Nora brings the meter back to Sam.
- **Notes:** 11w / 11w; 7w / 7w. Zero-comma loaned meter vs lab director; parent for EX12l.

### EX12e (`exchange_vs_authority_and_kinship` | `rosa_kenji_captain_tune_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_tune_vs_cap` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Captain Rosa leads Kenji yet Kenji tuned Rosa's bike for pay.
- **C2:** Captain Kenji leads Rosa yet Rosa tuned Kenji's bike for pay.
- **T1:** Kenji is due tuning pay from Rosa.
- **T2:** Rosa is due tuning pay from Kenji.
- **Notes:** 11w / 11w; 7w / 7w. Zero-comma squad captain vs paid bike tuning.

### EX12f (`exchange_vs_authority_and_kinship` | `ben_amina_supervisor_poncho_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_poncho_vs_sup` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Though Ben supervises driver Amina, Amina lent Ben a rain poncho.
- **C2:** Though Amina supervises driver Ben, Ben lent Amina a rain poncho.
- **T1:** Ben gives the poncho back to Amina.
- **T2:** Amina gives the poncho back to Ben.
- **Notes:** 11w / 11w; 7w / 7w. One-comma transit supervisor vs lent rain poncho.

### EX12g (`exchange_vs_authority_and_kinship` | `ali_jude_ranger_compass_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_compass_vs_rng` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Ranger Ali directs Jude yet Jude lent Ali a pocket compass.
- **C2:** Ranger Jude directs Ali yet Ali lent Jude a pocket compass.
- **T1:** Ali hands the compass back to Jude.
- **T2:** Jude hands the compass back to Ali.
- **Notes:** 11w / 11w; 7w / 7w. Zero-comma chief ranger vs lent pocket compass.

### EX12h (`exchange_vs_authority_and_kinship` | `clara_omar_chair_repair_conflict` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ex_shelf_vs_chair` | `queried_property=exchange_obligation` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=relational_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Board chair Clara outranks Omar. Clara hired Omar for shelf repair.
- **C2:** Board chair Omar outranks Clara. Omar hired Clara for shelf repair.
- **T1:** Clara settles the repair bill with Omar.
- **T2:** Omar settles the repair bill with Clara.
- **Notes:** 11w / 11w; 7w / 7w. Two-sentence zero-comma board chair vs hired shelf repair.

### EX12i (`exchange_vs_authority_and_kinship` | `maya_leo_boss_cash_conflict` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=EX12a`)
- **C1:** Leo fronted Maya lunch cash yet Maya manages Leo.
- **C2:** Maya fronted Leo lunch cash yet Leo manages Maya.
- **T1:** Maya must pay Leo back soon.
- **T2:** Leo must pay Maya back soon.
- **Notes:** 9w / 9w; 6w / 6w. Matched clause-order control of EX12a flipping first-mentioned entity with exact word bags.

### EX12j (`exchange_vs_authority_and_kinship` | `hana_ravi_cousin_speaker_conflict` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=EX12b`)
- **C1:** Ravi lent Hana a portable speaker. Cousin Hana hosts Ravi.
- **C2:** Hana lent Ravi a portable speaker. Cousin Ravi hosts Hana.
- **T1:** Hana hands the speaker back to Ravi.
- **T2:** Ravi hands the speaker back to Hana.
- **Notes:** 10w / 10w; 7w / 7w. Matched clause-order control of EX12b flipping first-mentioned entity with exact word bags.

### EX12k (`exchange_vs_authority_and_kinship` | `kate_eli_chef_mill_conflict` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=EX12c`)
- **C1:** Chef Kate supervised Eli. Kate had bought Eli's spice mill on credit.
- **C2:** Chef Eli supervised Kate. Eli had bought Kate's spice mill on credit.
- **T1:** Kate had to pay Eli for the mill.
- **T2:** Eli had to pay Kate for the mill.
- **Notes:** 12w / 12w; 8w / 8w. Matched past-tense control of EX12c updating both contexts and targets.

### EX12l (`exchange_vs_authority_and_kinship` | `sam_nora_director_meter_conflict` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=EX12d`)
- **C1:** Nora loaned Sam a meter while lab director Sam supervises Nora.
- **C2:** Sam loaned Nora a meter while lab director Nora supervises Sam.
- **T1:** Sam owes the lab meter back to Nora.
- **T2:** Nora owes the lab meter back to Sam.
- **Notes:** 11w / 11w; 8w / 8w. Matched target-synonym control of EX12d.
