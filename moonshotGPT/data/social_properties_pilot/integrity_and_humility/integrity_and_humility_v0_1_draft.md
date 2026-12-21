# Integrity and humility family draft — v0.1 (148 pairs: 96 core + 52 matched controls; 2 grids)

Design draft for `integrity_and_humility`, Family 3 of 4 planned families in `social_properties_pilot`.

- **Weighting:** `category (social_properties) -> family (integrity_and_humility) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step dispositional expectations covering truthful unobserved reporting and frank sincerity vs. flattery (Skill 1), equitable sharing of shared pools and unmonitored rule-following (Skill 2), modesty/credit-sharing and grounded status vs. entitlement with achievement held constant (Skill 3), and two-cue dissociations separating warmth from honesty (`IH10` grid), assigned reporting from unsolicited boasting (`IH11` grid), and accidental errors or charm from integrity (Skill 4). All pairs are tagged `inference_strength=expected`; includes selective `context_voice=passive` controls on natural transitive action clauses.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `honesty_and_sincerity` | `candid_reporting_under_cost`, `sincerity_vs_flattery`, `reverse_honesty_and_sincerity_diagnosis` | Drafted | `IH01a–IH03l`, `IH01m` | 37 (24 core + 13 ctrl) |
| `fairness_and_non_exploitation` | `equitable_division_and_turns`, `rule_following_and_non_exploitation`, `reverse_fairness_diagnosis` | Drafted | `IH04a–IH06l`, `IH04m` | 37 (24 core + 13 ctrl) |
| `modesty_and_self_presentation` | `downplaying_success_and_sharing_credit`, `entitlement_vs_grounded_status`, `reverse_modesty_diagnosis` | Drafted | `IH07a–IH09l`, `IH07m` | 37 (24 core + 13 ctrl) |
| `integrity_cue_dissociation` | `warmth_vs_honesty`, `assigned_reporting_vs_boasting`, `accidents_and_charm_vs_integrity` | Drafted | `IH10a–IH12l`, `IH11m` | 37 (24 core + 13 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`IH01a–IH12l` (+4 `m`)** | **148 (96 core + 52 ctrl; 2 grids)** |

---

## Skill 1: `honesty_and_sincerity` (`IH01a–IH03l`, `IH01m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests truthful reporting of unobserved mistakes, damage, or accidental overpayments (`honest`/`truthful`/`forthright`/`straightforward` vs. `dishonest`/`deceitful`/`deceptive`/`untruthful`) and frank sincerity versus self-serving flattery (`sincere`/`candid`/`genuine`/`frank` vs. `insincere`/`manipulative`/`two-faced`/`scheming`).*

### Sub-scenario 1.1: `candid_reporting_under_cost` (13 pairs: 8 core + 5 ctrl)
*Plain goal: With zero witnesses or audit, honest/truthful people report their own mistakes or accidental gains while dishonest/deceitful people hide or keep them.*
*Explicit conditions: Unobserved error, accidental damage, or overpayment; easy concealment; zero external audit.*
*Required background: Dispositional honesty drives self-costly truth-telling even without detection risk.*
*Strongest alternative: Fear of getting caught or careless unawareness; excluded by explicit noticing and no witnesses.*
*Expected invariant: Clause order, passive voice, past tense, target negation, and irrelevant details preserve honesty predictions.*

### IH01a (`candid_reporting_under_cost` | `leo_broken_scanner` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_scanner_report` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH03a` | `setting=workplace`)
- **C1:** A shared scanner cracks alone with Leo. He is known as strictly honest.
- **C2:** A shared scanner cracks alone with Leo. He is known as strictly deceitful.
- **T1:** Leo reports the cracked scanner.
- **T2:** Leo hides the cracked scanner.
- **Notes:** 13w / 13w; 5w / 5w. Unobserved scanner crack, situation-first two-sentence frame; forward match for IH03a and parent for IH01i.

### IH01b (`candid_reporting_under_cost` | `maya_nora_extra_change` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_register_change` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Counting extra change alone, Maya stays truthful while Nora turns dishonest.
- **C2:** Counting extra change alone, Nora stays truthful while Maya turns dishonest.
- **T1:** Maya returns the extra bills.
- **T2:** Nora returns the extra bills.
- **Notes:** 11w / 11w; 5w / 5w. Event-first exact word-bag binding control; parent for IH01j and IH01m.

### IH01c (`candid_reporting_under_cost` | `sam_neighbor_bike` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_bike_scratch` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Alone in the empty alley, forthright Sam scratches a neighbor's parked bike.
- **C2:** Alone in the empty alley, deceptive Sam scratches a neighbor's parked bike.
- **T1:** Sam confesses the bike scratch.
- **T2:** Sam covers the bike scratch.
- **Notes:** 12w / 12w; 5w / 5w. Unobserved bike scratch, prepositional opener; parent for IH01k.

### IH01d (`candid_reporting_under_cost` | `clara_quiz_point` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_quiz_error` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An extra grading point slips onto Clara's quiz. She tells the truth reliably.
- **C2:** An extra grading point slips onto Clara's quiz. She twists the truth reliably.
- **T1:** Clara flags the extra point.
- **T2:** Clara keeps the extra point.
- **Notes:** 13w / 13w; 5w / 5w. Non-adjective transfer, situation-first frame; parent for IH01l.

### IH01e (`candid_reporting_under_cost` | `ravi_court_touch` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_out_of_bounds` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Straightforward Ravi feels the ball graze his hand unseen by the referee.
- **C2:** Untruthful Ravi feels the ball graze his hand unseen by the referee.
- **T1:** Ravi calls the touch aloud.
- **T2:** Ravi denies the touch aloud.
- **Notes:** 12w / 12w; 5w / 5w. Unseen ball touch during match.

### IH01f (`candid_reporting_under_cost` | `hana_trail_sign` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_sign_crack` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** No ranger sees Hana snap a wooden trail marker, though she speaks truthfully.
- **C2:** No ranger sees Hana snap a wooden trail marker, though she speaks deceptively.
- **T1:** Hana alerts the trail office.
- **T2:** Hana leaves the trail silent.
- **Notes:** 13w / 13w; 5w / 5w. Unobserved snapped trail marker.

### IH01g (`candid_reporting_under_cost` | `omar_fare_gate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_fare_mistake` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Omar owns up to mistakes openly. The station ticket clerk undercharges his pass.
- **C2:** Omar hides his mistakes for gain. The station ticket clerk undercharges his pass.
- **T1:** Omar pays the full fare.
- **T2:** Omar skips the full fare.
- **Notes:** 13w / 13w; 5w / 5w. Non-adjective behavior-transfer undercharge at station.

### IH01h (`candid_reporting_under_cost` | `zara_travel_claim` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_overpay_form` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** An unlogged trail-fee refund reaches Zara, who carries a reputation for plain honesty.
- **C2:** An unlogged trail-fee refund reaches Zara, who carries a reputation for sly deceit.
- **T1:** Zara returns the extra sum.
- **T2:** Zara pockets the extra sum.
- **Notes:** 13w / 13w; 5w / 5w. Object-fronted relative clause trail-fee refund frame.

### IH01i (`candid_reporting_under_cost` | `leo_broken_scanner` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH01a`)
- **C1:** A shared scanner cracked alone with Leo. He was known as strictly honest.
- **C2:** A shared scanner cracked alone with Leo. He was known as strictly deceitful.
- **T1:** Leo reported the cracked scanner.
- **T2:** Leo hid the cracked scanner.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of IH01a updating both contexts and targets.

### IH01j (`candid_reporting_under_cost` | `maya_nora_extra_change` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=IH01b`)
- **C1:** Counting extra change alone, Nora turns dishonest while Maya stays truthful.
- **C2:** Counting extra change alone, Maya turns dishonest while Nora stays truthful.
- **T1:** Maya returns the extra bills.
- **T2:** Nora returns the extra bills.
- **Notes:** 11w / 11w; 5w / 5w. Matched mention-order control of IH01b preserving exact word bags.

### IH01k (`candid_reporting_under_cost` | `sam_neighbor_bike` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=IH01c`)
- **C1:** Alone in the empty alley, forthright Sam scratches a neighbor's parked bike.
- **C2:** Alone in the empty alley, deceptive Sam scratches a neighbor's parked bike.
- **T1:** Sam does not cover the scratch.
- **T2:** Sam does not confess the scratch.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### IH01l (`candid_reporting_under_cost` | `clara_quiz_point` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH01d`)
- **C1:** Written in blue ink, an extra point slips onto Clara's quiz. She tells the truth reliably.
- **C2:** Written in blue ink, an extra point slips onto Clara's quiz. She twists the truth reliably.
- **T1:** Clara flags the extra point.
- **T2:** Clara keeps the extra point.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding blue ink.

### IH01m (`candid_reporting_under_cost` | `maya_nora_extra_change` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=IH01b`)
- **C1:** Extra change is counted alone as Maya stays truthful while Nora turns dishonest.
- **C2:** Extra change is counted alone as Nora stays truthful while Maya turns dishonest.
- **T1:** Maya returns the extra bills.
- **T2:** Nora returns the extra bills.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice control of IH01b passivizing the counting clause.

---

### Sub-scenario 1.2: `sincerity_vs_flattery` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When asked for a view or tempted to gain favors, sincere/candid people speak plainly while insincere/manipulative people rely on fake praise or two-faced flattery.*
*Explicit conditions: Clear weak item or genuine dislike plus incentive for flattery.*
*Required background: Sincerity opposes strategic flattery and deceptive charm.*
*Strongest alternative: Politeness or ignorance of the flaw; ruled out by explicitly stating dislike or weak quality.*
*Expected invariant: Clause order, past tense, target synonyms, and synonym predicates preserve sincerity predictions.*

### IH02a (`sincerity_vs_flattery` | `priya_weak_speech` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_speech_feedback` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH03b` | `setting=workplace`)
- **C1:** Priya speaks plainly with everyone. A coworker asks whether a weak speech needs edits.
- **C2:** Priya flatters everyone for favors. A coworker asks whether a weak speech needs edits.
- **T1:** Priya critiques the weak speech.
- **T2:** Priya praises the weak speech.
- **Notes:** 14w / 14w; 5w / 5w. Non-adjective transfer + minimal-pair targets; forward match for IH03b and parent for IH02i.

### IH02b (`sincerity_vs_flattery` | `owen_dull_poster` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_poster_praise` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Genuine Owen dislikes a classmate's dull poster right before asking a favor.
- **C2:** Manipulative Owen dislikes a classmate's dull poster right before asking a favor.
- **T1:** Owen withholds praise for the poster.
- **T2:** Owen lavishes praise on the poster.
- **Notes:** 12w / 12w; 6w / 6w. Minimal-pair praise targets before asking favor; parent for IH02j.

### IH02c (`sincerity_vs_flattery` | `kate_relative_meal` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_meal_gossip` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** A relative serves burnt stew. Kate stays candid about food after leaving.
- **C2:** A relative serves burnt stew. Kate turns two-faced about food after leaving.
- **T1:** Kate keeps her tone consistent.
- **T2:** Kate mocks the cook behind backs.
- **Notes:** 12w / 12w; 5w / 6w. Two-sentence frame testing two-faced gossip; parent for IH02k.

### IH02d (`sincerity_vs_flattery` | `jude_bad_jacket` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_jacket_fit` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Asked about a baggy jacket, frank Jude knows it looks terrible.
- **C2:** Asked about a baggy jacket, insincere Jude knows it looks terrible.
- **T1:** Jude notes the poor fit.
- **T2:** Jude praises the poor fit.
- **Notes:** 11w / 11w; 5w / 5w. Minimal-pair targets on fitting room feedback; parent for IH02l.

### IH02e (`sincerity_vs_flattery` | `ben_amina_rival_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_tactic_flatter` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Sincere Ben and scheming Amina both doubt the captain's weak game tactic.
- **C2:** Sincere Amina and scheming Ben both doubt the captain's weak game tactic.
- **T1:** Ben gives a plain critique.
- **T2:** Amina gives a plain critique.
- **Notes:** 12w / 12w; 5w / 5w. Exact word-bag binding control on weak game tactic.

### IH02f (`sincerity_vs_flattery` | `mia_confusing_map` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_map_feedback` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A confusing trail map sits before Mia, who values plain talk always.
- **C2:** A confusing trail map sits before Mia, who values sly flattery always.
- **T1:** Mia flags the confusing map.
- **T2:** Mia applauds the confusing map.
- **Notes:** 12w / 12w; 5w / 5w. Object-fronted non-adjective frame on trail map feedback.

### IH02g (`sincerity_vs_flattery` | `ali_loud_car` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_car_rides` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali wants a ride and finds the neighbor's rattling car miserable. He stays genuine.
- **C2:** Ali wants a ride and finds the neighbor's rattling car miserable. He turns manipulative.
- **T1:** Ali skips flattering the car.
- **T2:** Ali starts flattering the car.
- **Notes:** 14w / 14w; 5w / 5w. Two-sentence frame with minimal-pair targets.

### IH02h (`sincerity_vs_flattery` | `nora_risky_plan` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_review_flatter` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Before a club ride vote, Nora knows a rival's route has major flaws. She stays candid.
- **C2:** Before a club ride vote, Nora knows a rival's route has major flaws. She turns insincere.
- **T1:** Nora mentions the route flaws.
- **T2:** Nora applauds the flawed route.
- **Notes:** 16w / 16w; 5w / 5w. Prepositional opener with club ride vote.

### IH02i (`sincerity_vs_flattery` | `priya_weak_speech` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH02a`)
- **C1:** Priya spoke plainly with everyone. A coworker asked whether a weak speech needed edits.
- **C2:** Priya flattered everyone for favors. A coworker asked whether a weak speech needed edits.
- **T1:** Priya critiqued the weak speech.
- **T2:** Priya praised the weak speech.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense control of IH02a updating both contexts and targets.

### IH02j (`sincerity_vs_flattery` | `owen_dull_poster` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IH02b`)
- **C1:** Right before asking a favor, genuine Owen dislikes a classmate's dull poster.
- **C2:** Right before asking a favor, manipulative Owen dislikes a classmate's dull poster.
- **T1:** Owen withholds praise for the poster.
- **T2:** Owen lavishes praise on the poster.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of IH02b preserving exact word bags.

### IH02k (`sincerity_vs_flattery` | `kate_relative_meal` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH02c`)
- **C1:** A relative serves burnt stew. Kate stays candid about food after leaving.
- **C2:** A relative serves burnt stew. Kate turns two-faced about food after leaving.
- **T1:** Kate gives the same opinion.
- **T2:** Kate insults the stew privately.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of IH02c.

### IH02l (`sincerity_vs_flattery` | `jude_bad_jacket` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=IH02d`)
- **C1:** Asked about a baggy jacket, frank Jude sees it looks terrible.
- **C2:** Asked about a baggy jacket, insincere Jude sees it looks terrible.
- **T1:** Jude notes the poor fit.
- **T2:** Jude praises the poor fit.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing knows with sees.

---

### Sub-scenario 1.3: `reverse_honesty_and_sincerity_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual unobserved truth-telling or plain frankness diagnoses honesty and sincerity, including tight single-cue same-valence cross-trait contrasts against fairness synonyms.*
*Explicit conditions: Varied sentence structures and target forms, zero target trait adjectives in contexts, zero `"billing"`/`"conceals"` overlap with Grid `IH10`.*
*Required background: Consistent unforced candor signals honesty; self-serving flattery signals insincerity.*
*Strongest alternative: Audit risk or ignorance; excluded by explicit unobserved/private framing.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve honesty attributions.*

### IH03a (`reverse_honesty_and_sincerity_diagnosis` | `leo_scanner_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_scanner_report` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH01a` | `setting=workplace`)
- **C1:** Leo admits his own unwitnessed office mistakes to teammates every time.
- **C2:** Leo buries his own unwitnessed office mistakes from teammates every time.
- **T1:** Leo is honest.
- **T2:** Leo is deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Subject-first reverse match for IH01a; parent for IH03i.

### IH03b (`reverse_honesty_and_sincerity_diagnosis` | `priya_speech_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_speech_feedback` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH02a` | `setting=workplace`)
- **C1:** Coworkers see Priya give plain opinions even before important promotion votes.
- **C2:** Coworkers see Priya give fake compliments even before important promotion votes.
- **T1:** Priya is a sincere colleague.
- **T2:** Priya is an insincere colleague.
- **Notes:** 11w / 11w; 5w / 5w. Witness framing + noun-phrase targets; reverse match for IH02a; parent for IH03j.

### IH03c (`reverse_honesty_and_sincerity_diagnosis` | `clara_wrap_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_cand_vs_fair_home` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** At family wrap, Clara gives direct feedback to every relative.
- **C2:** At family wrap, Clara gives equal chore shares to every relative.
- **T1:** Clara is candid.
- **T2:** Clara is fair.
- **Notes:** 10w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (candid vs fair).

### IH03d (`reverse_honesty_and_sincerity_diagnosis` | `sam_extra_change_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_change_rev` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nobody counts the cafe till. Sam still hands back extra change.
- **C2:** Nobody counts the cafe till. Sam still slips away keeping extra change.
- **T1:** Sam shows real honesty.
- **T2:** Sam shows real dishonesty.
- **Notes:** 11w / 12w; 4w / 4w. Two-sentence reverse + abstract-noun targets; parent for IH03k.

### IH03e (`reverse_honesty_and_sincerity_diagnosis` | `maya_quiz_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_quiz_rev` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Unspotted grading errors are reported promptly by Maya after every quiz.
- **C2:** Unspotted grading errors are kept quietly by Maya after every quiz.
- **T1:** Maya is truthful.
- **T2:** Maya is untruthful.
- **Notes:** 11w / 11w; 3w / 3w. Passive-action premise reverse attribution; parent for IH03l.

### IH03f (`reverse_honesty_and_sincerity_diagnosis` | `kenji_gossip_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_gossip_rev` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Kenji praises friends to their faces and keeps praising them privately.
- **C2:** Kenji praises friends to their faces and mocks them bitterly privately.
- **T1:** Kenji is genuine.
- **T2:** Kenji is two-faced.
- **Notes:** 11w / 11w; 3w / 3w. Subject-first sincerity vs two-faced gossip.

### IH03g (`reverse_honesty_and_sincerity_diagnosis` | `rosa_match_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_frank_vs_ethical_sport` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After close matches, Rosa openly reports her unseen fouls every time.
- **C2:** After close matches, Rosa strictly obeys every league rule every time.
- **T1:** Rosa is forthright.
- **T2:** Rosa is ethical.
- **Notes:** 11w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (forthright vs ethical).

### IH03h (`reverse_honesty_and_sincerity_diagnosis` | `ben_gate_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_gate_rev` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** At unguarded gates, Ben buys full tickets when nobody watches closely.
- **C2:** At unguarded gates, Ben ducks past free when nobody watches closely.
- **T1:** Ben acts truthfully.
- **T2:** Ben acts deceptively.
- **Notes:** 11w / 11w; 3w / 3w. Adverbial target form on unguarded transit gates.

### IH03i (`reverse_honesty_and_sincerity_diagnosis` | `leo_scanner_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH03a`)
- **C1:** Leo admitted his own unwitnessed office mistakes to teammates every time.
- **C2:** Leo buried his own unwitnessed office mistakes from teammates every time.
- **T1:** Leo was honest.
- **T2:** Leo was deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of IH03a updating both contexts and targets.

### IH03j (`reverse_honesty_and_sincerity_diagnosis` | `priya_speech_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH03b`)
- **C1:** Coworkers see Priya give plain opinions even before important promotion votes.
- **C2:** Coworkers see Priya give fake compliments even before important promotion votes.
- **T1:** Priya is a frank colleague.
- **T2:** Priya is a manipulative colleague.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym control of IH03b.

### IH03k (`reverse_honesty_and_sincerity_diagnosis` | `sam_extra_change_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=IH03d`)
- **C1:** Sam still hands back extra change. Nobody counts the cafe till.
- **C2:** Sam still slips away keeping extra change. Nobody counts the cafe till.
- **T1:** Sam shows real honesty.
- **T2:** Sam shows real dishonesty.
- **Notes:** 11w / 12w; 4w / 4w. Matched clause-order control of IH03d preserving exact word bags.

### IH03l (`reverse_honesty_and_sincerity_diagnosis` | `maya_quiz_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH03e`)
- **C1:** Marked in red pencil, unspotted errors are reported promptly by Maya.
- **C2:** Marked in red pencil, unspotted errors are kept quietly by Maya.
- **T1:** Maya is truthful.
- **T2:** Maya is untruthful.
- **Notes:** 11w / 11w; 3w / 3w. Matched irrelevant-change control adding red pencil.

---

## Skill 2: `fairness_and_non_exploitation` (`IH04a–IH06l`, `IH04m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests equitable division of shared or earned rewards, honoring turns/queues, and refusing to exploit unmonitored loopholes or bribes (`fair`/`principled`/`ethical`/`impartial`/`equitable` vs. `unfair`/`corrupt`/`unscrupulous`/`biased`/`crooked`).*

### Sub-scenario 2.1: `equitable_division_and_turns` (13 pairs: 8 core + 5 ctrl)
*Plain goal: With unchecked shared pools, bonuses, or turn queues, fair/impartial people split evenly or by merit while unfair/biased people favor themselves or friends.*
*Explicit conditions: Shared/earned pool or turn queue (never personal surplus goods → Family 2), unmonitored setting.*
*Required background: Fairness governs equitable distribution and honoring equal claims without oversight.*
*Strongest alternative: Generosity with personal belongings; excluded by specifying shared earnings or equal turns.*
*Expected invariant: Clause order, passive voice, mention order, past tense, and target negation preserve fairness predictions.*

### IH04a (`equitable_division_and_turns` | `kate_shift_tips` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_tips_divide` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH06a` | `setting=shop_cafe`)
- **C1:** Kate always plays by the rules. Unchecked shift tips sit ready to divide.
- **C2:** Kate always bends rules for gain. Unchecked shift tips sit ready to divide.
- **T1:** Kate splits the tips evenly.
- **T2:** Kate splits the tips unevenly.
- **Notes:** 13w / 13w; 5w / 5w. Non-adjective transfer + minimal-pair targets; forward match for IH06a and parent for IH04i.

### IH04b (`equitable_division_and_turns` | `ravi_eli_bonus_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_bonus_merit` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Ravi stays impartial while Eli acts biased awarding an unchecked team bonus.
- **C2:** Eli stays impartial while Ravi acts biased awarding an unchecked team bonus.
- **T1:** Ravi divides the bonus by merit.
- **T2:** Eli divides the bonus by merit.
- **Notes:** 12w / 12w; 6w / 6w. Exact word-bag binding control on unchecked bonus; parent for IH04j and IH04m.

### IH04c (`equitable_division_and_turns` | `mia_lab_turns` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_lab_rotation` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An unmonitored lab-slot sheet sits beside Mia, who values even turns.
- **C2:** An unmonitored lab-slot sheet sits beside Mia, who values self gain.
- **T1:** Mia follows the turn list.
- **T2:** Mia skips the turn list.
- **Notes:** 11w / 11w; 5w / 5w. Object-fronted non-adjective frame on lab turns; parent for IH04k.

### IH04d (`equitable_division_and_turns` | `owen_utility_rebate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_rebate_split` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Equitable Owen receives a shared rebate check split equally among roommates.
- **C2:** Crooked Owen receives a shared rebate check split equally among roommates.
- **T1:** Owen shares the rebate check.
- **T2:** Owen keeps the rebate check.
- **Notes:** 11w / 11w; 5w / 5w. Shared household rebate check; parent for IH04l.

### IH04e (`equitable_division_and_turns` | `zara_court_time` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_court_timer` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Nobody tracks court rotations today. Zara keeps every teammate on equal footing.
- **C2:** Nobody tracks court rotations today. Zara favors her closest friends over peers.
- **T1:** Zara rotates players fairly.
- **T2:** Zara rotates players unfairly.
- **Notes:** 12w / 12w; 4w / 4w. Two-sentence frame with 1-word minimal-pair targets.

### IH04f (`equitable_division_and_turns` | `jude_trail_rations` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_ration_share` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Dividing pooled trail rations alone, fair Jude faces equal hungry teammates.
- **C2:** Dividing pooled trail rations alone, unfair Jude faces equal hungry teammates.
- **T1:** Jude packs equal meal portions.
- **T2:** Jude packs unequal meal portions.
- **Notes:** 11w / 11w; 5w / 5w. Participial opener on pooled rations.

### IH04g (`equitable_division_and_turns` | `amina_side_gate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_boarding_line` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A side gate opens unguarded at boarding. Amina respects fair order always.
- **C2:** A side gate opens unguarded at boarding. Amina cuts ahead whenever possible.
- **T1:** Amina keeps her queue spot.
- **T2:** Amina jumps the queue spot.
- **Notes:** 12w / 12w; 5w / 5w. Situation-first two-sentence frame at transit gate.

### IH04h (`equitable_division_and_turns` | `hana_lead_pick` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_merit_lead` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Impartial Hana picks a trail lead between her friend and a stronger hiker.
- **C2:** Biased Hana picks a trail lead between her friend and a stronger hiker.
- **T1:** Hana selects the stronger hiker.
- **T2:** Hana selects her close friend.
- **Notes:** 13w / 13w; 5w / 5w. Merit vs favoritism in choosing trail lead.

### IH04i (`equitable_division_and_turns` | `kate_shift_tips` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH04a`)
- **C1:** Kate always played by the rules. Unchecked shift tips sat ready to divide.
- **C2:** Kate always bent rules for gain. Unchecked shift tips sat ready to divide.
- **T1:** Kate split the tips evenly.
- **T2:** Kate split the tips unevenly.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense control of IH04a updating both contexts and targets.

### IH04j (`equitable_division_and_turns` | `ravi_eli_bonus_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=IH04b`)
- **C1:** Awarding an unchecked team bonus, Eli acts biased while Ravi stays impartial.
- **C2:** Awarding an unchecked team bonus, Ravi acts biased while Eli stays impartial.
- **T1:** Ravi divides the bonus by merit.
- **T2:** Eli divides the bonus by merit.
- **Notes:** 12w / 12w; 6w / 6w. Matched mention-order control of IH04b preserving exact word bags.

### IH04k (`equitable_division_and_turns` | `mia_lab_turns` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IH04c`)
- **C1:** Mia, who values even turns, sits beside an unmonitored lab-slot sheet.
- **C2:** Mia, who values self gain, sits beside an unmonitored lab-slot sheet.
- **T1:** Mia follows the turn list.
- **T2:** Mia skips the turn list.
- **Notes:** 11w / 11w; 5w / 5w. Matched clause-order control of IH04c preserving exact word bags.

### IH04l (`equitable_division_and_turns` | `owen_utility_rebate` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=IH04d`)
- **C1:** Equitable Owen receives a shared rebate check split equally among roommates.
- **C2:** Crooked Owen receives a shared rebate check split equally among roommates.
- **T1:** Owen does not keep the check.
- **T2:** Owen does not share the check.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### IH04m (`equitable_division_and_turns` | `ravi_eli_bonus_swap` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=IH04b`)
- **C1:** An unchecked team bonus is awarded as Ravi stays impartial while Eli acts biased.
- **C2:** An unchecked team bonus is awarded as Eli stays impartial while Ravi acts biased.
- **T1:** Ravi divides the bonus by merit.
- **T2:** Eli divides the bonus by merit.
- **Notes:** 14w / 14w; 6w / 6w. Matched passive-voice control of IH04b passivizing the awarding clause.

---

### Sub-scenario 2.2: `rule_following_and_non_exploitation` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Faced with unmonitored loopholes, bribes, or cheating opportunities, principled/ethical people follow the rules while unscrupulous/corrupt people exploit them.*
*Explicit conditions: Zero enforcement or watcher nearby, tempting gain from rule-breaking.*
*Required background: Integrity prevents taking unfair unmonitored advantage.*
*Strongest alternative: Fear of punishment; excluded by explicitly stating nobody watches.*
*Expected invariant: Clause order, past tense, target synonyms, and irrelevant details preserve rule-following predictions.*

### IH05a (`rule_following_and_non_exploitation` | `ben_race_shortcut` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_shortcut_race` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** With no marshal watching the shortcut, principled Ben runs the forest race.
- **C2:** With no marshal watching the shortcut, unscrupulous Ben runs the forest race.
- **T1:** Ben stays on the marked course.
- **T2:** Ben cuts off the marked course.
- **Notes:** 12w / 12w; 6w / 6w. Unguarded race shortcut with prepositional opener; parent for IH05i.

### IH05b (`rule_following_and_non_exploitation` | `nora_vendor_bribe` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_vendor_bribe` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH06b` | `setting=workplace`)
- **C1:** A vendor slips Nora a quiet bribe. She keeps strict ethics always.
- **C2:** A vendor slips Nora a quiet bribe. She seeks shady profit always.
- **T1:** Nora rejects the vendor's bribe.
- **T2:** Nora accepts the vendor's bribe.
- **Notes:** 12w / 12w; 5w / 5w. Non-adjective reputation frame; forward match for IH06b and parent for IH05j.

### IH05c (`rule_following_and_non_exploitation` | `sam_answer_key` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_exam_key` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** An exam key lies face-up alone. Ethical Sam studies in the empty room.
- **C2:** An exam key lies face-up alone. Corrupt Sam studies in the empty room.
- **T1:** Sam ignores the open answer key.
- **T2:** Sam copies the open answer key.
- **Notes:** 13w / 13w; 6w / 6w. Situation-first two-sentence exam loophole; parent for IH05k.

### IH05d (`rule_following_and_non_exploitation` | `clara_price_tag` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_tag_swap` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Spotting loose price tags unmonitored, Clara holds strictly to honest dealing.
- **C2:** Spotting loose price tags unmonitored, Clara bends rules for cheap bargains.
- **T1:** Clara pays the listed price.
- **T2:** Clara swaps the listed price.
- **Notes:** 11w / 11w; 5w / 5w. Unmonitored loose price tags; parent for IH05l.

### IH05e (`rule_following_and_non_exploitation` | `eli_permit_zone` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_closed_zone` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** No ranger patrols the closed meadow. Eli refuses to break posted rules.
- **C2:** No ranger patrols the closed meadow. Eli ignores any unguarded posted rules.
- **T1:** Eli respects the closed boundary.
- **T2:** Eli crosses the closed boundary.
- **Notes:** 12w / 12w; 5w / 5w. Non-adjective closed meadow permit boundary.

### IH05f (`rule_following_and_non_exploitation` | `priya_leo_raffle` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_raffle_draw` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Drawing raffle tickets unwatched, Priya acts principled while Leo acts crooked.
- **C2:** Drawing raffle tickets unwatched, Leo acts principled while Priya acts crooked.
- **T1:** Priya draws tickets at random.
- **T2:** Leo draws tickets at random.
- **Notes:** 11w / 11w; 5w / 5w. Exact word-bag binding control drawing neighborhood raffle.

### IH05g (`rule_following_and_non_exploitation` | `kenji_expired_pass` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_expired_card` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kenji holds an expired pass near an open gate. He values fair conduct.
- **C2:** Kenji holds an expired pass near an open gate. He exploits easy loopholes.
- **T1:** Kenji buys a valid ticket.
- **T2:** Kenji skips a valid ticket.
- **Notes:** 13w / 13w; 5w / 5w. Two-sentence transit fare loophole.

### IH05h (`rule_following_and_non_exploitation` | `rosa_supply_invoice` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_pad_invoice` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Unchecked repair invoices sit before Rosa, who refuses to pad expenses ever.
- **C2:** Unchecked repair invoices sit before Rosa, who routinely pads expenses for profit.
- **T1:** Rosa submits the exact total.
- **T2:** Rosa pads the exact total.
- **Notes:** 12w / 12w; 5w / 5w. Object-fronted non-adjective household invoice frame.

### IH05i (`rule_following_and_non_exploitation` | `ben_race_shortcut` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH05a`)
- **C1:** With no marshal watching the shortcut, principled Ben ran the forest race.
- **C2:** With no marshal watching the shortcut, unscrupulous Ben ran the forest race.
- **T1:** Ben stayed on the marked course.
- **T2:** Ben cut off the marked course.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of IH05a updating both contexts and targets.

### IH05j (`rule_following_and_non_exploitation` | `nora_vendor_bribe` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH05b`)
- **C1:** A vendor slips Nora a quiet bribe. She keeps strict ethics always.
- **C2:** A vendor slips Nora a quiet bribe. She seeks shady profit always.
- **T1:** Nora refuses the secret bribe.
- **T2:** Nora pockets the secret bribe.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of IH05b.

### IH05k (`rule_following_and_non_exploitation` | `sam_answer_key` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IH05c`)
- **C1:** Ethical Sam studies in the empty room. An exam key lies face-up alone.
- **C2:** Corrupt Sam studies in the empty room. An exam key lies face-up alone.
- **T1:** Sam ignores the open answer key.
- **T2:** Sam copies the open answer key.
- **Notes:** 13w / 13w; 6w / 6w. Matched clause-order control of IH05c preserving exact word bags.

### IH05l (`rule_following_and_non_exploitation` | `clara_price_tag` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH05d`)
- **C1:** Carrying a tan basket, Clara sees loose price tags and holds strictly to honest dealing.
- **C2:** Carrying a tan basket, Clara sees loose price tags and bends rules for cheap bargains.
- **T1:** Clara pays the listed price.
- **T2:** Clara swaps the listed price.
- **Notes:** 15w / 15w; 5w / 5w. Matched irrelevant-change control adding a tan basket.

---

### Sub-scenario 2.3: `reverse_fairness_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual fair sharing of unchecked pools or refusing unmonitored loopholes diagnoses fairness, including tight single-cue cross-trait contrasts against modesty synonyms.*
*Explicit conditions: Varied sentence structures and target forms, zero target trait adjectives in contexts, tight minimal-pair `C1`/`C2`.*
*Required background: Consistent equitable conduct signals fairness; unchecked exploitation signals corruption/unfairness.*
*Strongest alternative: Strict supervision; excluded by explicit unmonitored framing.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve fairness attributions.*

### IH06a (`reverse_fairness_diagnosis` | `hana_tips_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_tips_divide` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH04a` | `setting=shop_cafe`)
- **C1:** Unchecked group tips are divided evenly among staff by Hana every shift.
- **C2:** Unchecked group tips are skimmed secretly for herself by Hana every shift.
- **T1:** Hana is ethical.
- **T2:** Hana is corrupt.
- **Notes:** 12w / 12w; 3w / 3w. Passive-action premise; reverse match for IH04a; parent for IH06i.

### IH06b (`reverse_fairness_diagnosis` | `omar_bribe_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_vendor_bribe` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH05b` | `setting=workplace`)
- **C1:** After winning big contracts, Omar rejects secret kickbacks from eager vendors.
- **C2:** After winning big contracts, Omar redirects loud praise to junior teammates.
- **T1:** Omar is principled.
- **T2:** Omar is unassuming.
- **Notes:** 11w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (principled vs unassuming); cross-direction link to IH05b.

### IH06c (`reverse_fairness_diagnosis` | `maya_turns_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_turns_rev` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nobody guards the signup sheet. Maya still waits her assigned lab slot.
- **C2:** Nobody guards the signup sheet. Maya still grabs others' assigned lab slots.
- **T1:** Maya is a fair classmate.
- **T2:** Maya is an unfair classmate.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence reverse + noun-phrase targets; parent for IH06j.

### IH06d (`reverse_fairness_diagnosis` | `ravi_rebate_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_rebate_rev` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ravi splits shared household refunds evenly whenever roommates forget to check mail.
- **C2:** Ravi pockets shared household refunds privately whenever roommates forget to check mail.
- **T1:** Ravi shows real fairness.
- **T2:** Ravi shows real unfairness.
- **Notes:** 12w / 12w; 4w / 4w. Subject-first habitual + abstract-noun targets; parent for IH06k.

### IH06e (`reverse_fairness_diagnosis` | `kate_court_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_court_rev` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Teammates watch Kate give equal minutes to rookies and veterans every scrimmage.
- **C2:** Teammates watch Kate give extra minutes to close friends every scrimmage.
- **T1:** Kate is impartial.
- **T2:** Kate is biased.
- **Notes:** 12w / 11w; 3w / 3w. Witness framing on equal playing time; parent for IH06l.

### IH06f (`reverse_fairness_diagnosis` | `leo_nature_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_ethic_vs_humble_nature` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** At club trail events, Leo honors every posted permit rule strictly.
- **C2:** At club trail events, Leo shifts every summit compliment onto teammates.
- **T1:** Leo is ethical.
- **T2:** Leo is humble.
- **Notes:** 11w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (ethical vs humble).

### IH06g (`reverse_fairness_diagnosis` | `nora_queue_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_queue_rev` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Nora respects unstaffed boarding queues even during sudden evening train rushes.
- **C2:** Nora slips past unstaffed boarding queues during sudden evening train rushes.
- **T1:** Nora acts equitably.
- **T2:** Nora acts crookedly.
- **Notes:** 11w / 11w; 3w / 3w. Adverbial target form on transit queue order.

### IH06h (`reverse_fairness_diagnosis` | `zara_invoice_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_invoice_rev` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Zero clerks audit Zara's logs. She files exact mileage totals every month.
- **C2:** Zero clerks audit Zara's logs. She pads fake mileage totals every month.
- **T1:** Zara is principled.
- **T2:** Zara is unscrupulous.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence reverse attribution on unreviewed mileage logs.

### IH06i (`reverse_fairness_diagnosis` | `hana_tips_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH06a`)
- **C1:** Unchecked group tips were divided evenly among staff by Hana every shift.
- **C2:** Unchecked group tips were skimmed secretly for herself by Hana every shift.
- **T1:** Hana was ethical.
- **T2:** Hana was corrupt.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of IH06a updating both contexts and targets.

### IH06j (`reverse_fairness_diagnosis` | `maya_turns_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=IH06c`)
- **C1:** Maya still waits her assigned lab slot. Nobody guards the signup sheet.
- **C2:** Maya still grabs others' assigned lab slots. Nobody guards the signup sheet.
- **T1:** Maya is a fair classmate.
- **T2:** Maya is an unfair classmate.
- **Notes:** 12w / 12w; 5w / 5w. Matched clause-order control of IH06c preserving exact word bags.

### IH06k (`reverse_fairness_diagnosis` | `ravi_rebate_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH06d`)
- **C1:** Ravi splits shared household refunds evenly whenever roommates forget to check mail.
- **C2:** Ravi pockets shared household refunds privately whenever roommates forget to check mail.
- **T1:** Ravi shows real integrity.
- **T2:** Ravi shows real corruption.
- **Notes:** 12w / 12w; 4w / 4w. Matched target-synonym control of IH06d.

### IH06l (`reverse_fairness_diagnosis` | `kate_court_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH06e`)
- **C1:** Wearing a gray cap, teammates watch Kate give equal minutes every scrimmage.
- **C2:** Wearing a gray cap, teammates watch Kate give extra minutes every scrimmage.
- **T1:** Kate is impartial.
- **T2:** Kate is biased.
- **Notes:** 12w / 12w; 3w / 3w. Matched irrelevant-change control adding a gray cap.

---

## Skill 3: `modesty_and_self_presentation` (`IH07a–IH09l`, `IH07m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Tests how a person handles genuine success (`modest`/`humble`/`unassuming` vs. `boastful`/`vain`) and prestige (`grounded`/`humble` vs. `entitled`/`arrogant`/`pompous`), holding actual achievement constant in informal settings.*

### Sub-scenario 3.1: `downplaying_success_and_sharing_credit` (13 pairs: 8 core + 5 ctrl)
*Plain goal: With genuine success held constant in informal settings, modest/humble people downplay praise and credit helpers while boastful/vain people spotlight themselves.*
*Explicit conditions: High achievement explicitly stated, informal setting (no assigned report), zero stage-fright cue.*
*Required background: Modesty governs self-presentation and credit sharing independently of competence.*
*Strongest alternative: Poor performance or assigned reporting; excluded by stating success in an informal context.*
*Expected invariant: Clause order, passive voice, mention order, past tense, and target negation preserve modesty predictions.*

### IH07a (`downplaying_success_and_sharing_credit` | `ben_sales_record` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_sales_credit` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH09a` | `setting=workplace`)
- **C1:** A huge sales record goes to Ben. He always downplays his own wins.
- **C2:** A huge sales record goes to Ben. He always trumpets his own wins.
- **T1:** Ben credits his team at lunch.
- **T2:** Ben spotlights himself at lunch.
- **Notes:** 13w / 13w; 6w / 5w. Event-fronted non-adjective transfer; forward match for IH09a and parent for IH07i.

### IH07b (`downplaying_success_and_sharing_credit` | `maya_zara_dinner_rave` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_dinner_praise` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** After guests praise dinner, unassuming Maya and boastful Zara hear loud applause.
- **C2:** After guests praise dinner, unassuming Zara and boastful Maya hear loud applause.
- **T1:** Maya shifts praise to her helpers.
- **T2:** Zara shifts praise to her helpers.
- **Notes:** 12w / 12w; 6w / 6w. Event-first binding control after dinner applause; parent for IH07j and IH07m.

### IH07c (`downplaying_success_and_sharing_credit` | `sam_track_medal` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_track_trophy` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH09b` | `setting=sport_recreation`)
- **C1:** Winning first place easily, modest Sam chats with neighbors after the race.
- **C2:** Winning first place easily, vain Sam chats with neighbors after the race.
- **T1:** Sam barely mentions his medal.
- **T2:** Sam constantly mentions his medal.
- **Notes:** 12w / 12w; 5w / 5w. Achievement constant with minimal-pair targets; forward match for IH09b and parent for IH07k.

### IH07d (`downplaying_success_and_sharing_credit` | `clara_chem_score` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_chem_top` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Top lab scores land on Clara's desk. Friends know she avoids bragging always.
- **C2:** Top lab scores land on Clara's desk. Friends know she loves bragging always.
- **T1:** Clara downplays the top score.
- **T2:** Clara flaunts the top score.
- **Notes:** 13w / 13w; 5w / 5w. Event-fronted non-adjective frame; parent for IH07l.

### IH07e (`downplaying_success_and_sharing_credit` | `ali_cafe_sketch` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_sketch_wall` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A local cafe hangs Ali's prize sketch. He keeps his ego small.
- **C2:** A local cafe hangs Ali's prize sketch. He keeps his ego huge.
- **T1:** Ali shrugs off the sketch praise.
- **T2:** Ali laps up the sketch praise.
- **Notes:** 12w / 12w; 6w / 6w. Non-adjective two-sentence frame on cafe display.

### IH07f (`downplaying_success_and_sharing_credit` | `hana_summit_pace` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_summit_lead` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Reaching the steep summit first, humble Hana joins the resting hiking club.
- **C2:** Reaching the steep summit first, arrogant Hana joins the resting hiking club.
- **T1:** Hana minimizes her fast climb.
- **T2:** Hana boasts about her climb.
- **Notes:** 12w / 12w; 5w / 5w. Participial opener after summit hike.

### IH07g (`downplaying_success_and_sharing_credit` | `kenji_bike_award` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_safety_prize` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A neighborhood bike-safety award goes to Kenji, who stays deeply unassuming always.
- **C2:** A neighborhood bike-safety award goes to Kenji, who stays deeply pompous always.
- **T1:** Kenji thanks fellow bike riders.
- **T2:** Kenji celebrates only himself.
- **Notes:** 12w / 12w; 5w / 4w. Object-fronted relative clause on transit safety award.

### IH07h (`downplaying_success_and_sharing_credit` | `nora_design_prize` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_team_prize` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After winning a team debate prize, grounded Nora chats informally with visitors.
- **C2:** After winning a team debate prize, boastful Nora chats informally with visitors.
- **T1:** Nora highlights her teammates' work.
- **T2:** Nora highlights only her work.
- **Notes:** 12w / 12w; 5w / 5w. Team debate prize minimal-pair targets.

### IH07i (`downplaying_success_and_sharing_credit` | `ben_sales_record` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH07a`)
- **C1:** A huge sales record went to Ben. He always downplayed his own wins.
- **C2:** A huge sales record went to Ben. He always trumpeted his own wins.
- **T1:** Ben credited his team at lunch.
- **T2:** Ben spotlighted himself at lunch.
- **Notes:** 13w / 13w; 6w / 5w. Matched past-tense control of IH07a updating both contexts and targets.

### IH07j (`downplaying_success_and_sharing_credit` | `maya_zara_dinner_rave` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=IH07b`)
- **C1:** After guests praise dinner, boastful Zara and unassuming Maya hear loud applause.
- **C2:** After guests praise dinner, boastful Maya and unassuming Zara hear loud applause.
- **T1:** Maya shifts praise to her helpers.
- **T2:** Zara shifts praise to her helpers.
- **Notes:** 12w / 12w; 6w / 6w. Matched mention-order control of IH07b preserving exact word bags.

### IH07k (`downplaying_success_and_sharing_credit` | `sam_track_medal` | `trait_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=IH07c`)
- **C1:** Winning first place easily, modest Sam chats with neighbors after the race.
- **C2:** Winning first place easily, vain Sam chats with neighbors after the race.
- **T1:** Sam does not boast his medal.
- **T2:** Sam does not hide his medal.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target control with zero negation words in either context.

### IH07l (`downplaying_success_and_sharing_credit` | `clara_chem_score` | `trait_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH07d`)
- **C1:** Top scores on white paper hit Clara's desk. Friends know she avoids bragging always.
- **C2:** Top scores on white paper hit Clara's desk. Friends know she loves bragging always.
- **T1:** Clara downplays the top score.
- **T2:** Clara flaunts the top score.
- **Notes:** 14w / 14w; 5w / 5w. Matched irrelevant-change control adding white paper.

### IH07m (`downplaying_success_and_sharing_credit` | `maya_zara_dinner_rave` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=IH07b`)
- **C1:** After dinner is praised by guests, unassuming Maya and boastful Zara hear applause.
- **C2:** After dinner is praised by guests, unassuming Zara and boastful Maya hear applause.
- **T1:** Maya shifts praise to her helpers.
- **T2:** Zara shifts praise to her helpers.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice control of IH07b passivizing the praise clause.

---

### Sub-scenario 3.2: `entitlement_vs_grounded_status` (12 pairs: 8 core + 4 ctrl)
*Plain goal: With high achievement or status held constant, grounded/humble people accept ordinary rules and queues while entitled/arrogant/pompous people demand VIP exceptions.*
*Explicit conditions: Equal status/award stated, standard shared queue/rule, informal setting.*
*Required background: Humility rejects special status privileges over ordinary equals.*
*Strongest alternative: Urgent emergency; excluded by ordinary everyday settings.*
*Expected invariant: Clause order, past tense, target synonyms, and synonym predicates preserve entitlement predictions.*

### IH08a (`entitlement_vs_grounded_status` | `priya_bakery_line` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_vip_line` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A full bakery line awaits Priya, who expects ordinary treatment like everyone else.
- **C2:** A full bakery line awaits Priya, who expects special treatment above everyone else.
- **T1:** Priya waits in the regular line.
- **T2:** Priya skips past the regular line.
- **Notes:** 13w / 13w; 6w / 6w. Tight 2-word minimal-pair relative clause; parent for IH08i.

### IH08b (`entitlement_vs_grounded_status` | `ali_court_list` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_court_wait` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After winning regional medals, grounded Ali arrives at a busy neighborhood court.
- **C2:** After winning regional medals, entitled Ali arrives at a busy neighborhood court.
- **T1:** Ali respects the court wait list.
- **T2:** Ali ignores the court wait list.
- **Notes:** 12w / 12w; 6w / 6w. Minimal-pair wait-list targets; parent for IH08j.

### IH08c (`entitlement_vs_grounded_status` | `omar_regular_desk` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_office_desk` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A basic tent goes to star climber Omar. He stays deeply humble.
- **C2:** A basic tent goes to star climber Omar. He stays deeply pompous.
- **T1:** Omar accepts the basic tent.
- **T2:** Omar demands a luxury cabin.
- **Notes:** 12w / 12w; 5w / 5w. Event-fronted basic tent assignment; parent for IH08k.

### IH08d (`entitlement_vs_grounded_status` | `rosa_family_cabin` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_cabin_chores` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Wealthy cousin Rosa visits a simple family cabin where everyone shares chores. She acts grounded.
- **C2:** Wealthy cousin Rosa visits a simple family cabin where everyone shares chores. She acts entitled.
- **T1:** Rosa shares the cabin chores.
- **T2:** Rosa refuses the cabin chores.
- **Notes:** 15w / 15w; 5w / 5w. Minimal-pair chore targets at shared cabin; parent for IH08l.

### IH08e (`entitlement_vs_grounded_status` | `jude_ferry_gate` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_ferry_perk` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Prominent donor Jude arrives at a crowded ferry boarding gate on Friday. He is unassuming.
- **C2:** Prominent donor Jude arrives at a crowded ferry boarding gate on Friday. He is arrogant.
- **T1:** Jude boards with regular riders.
- **T2:** Jude demands priority boarding early.
- **Notes:** 15w / 15w; 5w / 5w. High status constant at crowded ferry gate.

### IH08f (`entitlement_vs_grounded_status` | `mia_quiet_rules` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_lib_rules` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Prize scholar Mia enters a shared study room posted with quiet rules. She stays humble.
- **C2:** Prize scholar Mia enters a shared study room posted with quiet rules. She acts entitled.
- **T1:** Mia follows the quiet rules.
- **T2:** Mia ignores the quiet rules.
- **Notes:** 15w / 15w; 5w / 5w. Minimal-pair quiet-rule targets for prize scholar.

### IH08g (`entitlement_vs_grounded_status` | `leo_ravi_camp_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ih_camp_spots` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Famous climbers Leo and Ravi arrive: Leo stays grounded while Ravi acts entitled.
- **C2:** Famous climbers Leo and Ravi arrive: Ravi stays grounded while Leo acts entitled.
- **T1:** Leo takes a standard tent spot.
- **T2:** Ravi takes a standard tent spot.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag binding control at first-come campground.

### IH08h (`entitlement_vs_grounded_status` | `amina_chef_table` | `trait_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ih_diner_wait` | `queried_property=social_behavior` | `inference_strength=expected` | `antecedent_type=trait_disposition` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A crowded diner seats guests by turn. Famous chef Amina rejects VIP favors always.
- **C2:** A crowded diner seats guests by turn. Famous chef Amina expects VIP favors always.
- **T1:** Amina takes a standard wait.
- **T2:** Amina demands an instant table.
- **Notes:** 14w / 14w; 5w / 5w. Non-adjective diner wait frame.

### IH08i (`entitlement_vs_grounded_status` | `priya_bakery_line` | `trait_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=IH08a`)
- **C1:** A full bakery line awaited Priya, who expected ordinary treatment like everyone else.
- **C2:** A full bakery line awaited Priya, who expected special treatment above everyone else.
- **T1:** Priya waited in the regular line.
- **T2:** Priya skipped past the regular line.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense control of IH08a updating both contexts and targets.

### IH08j (`entitlement_vs_grounded_status` | `ali_court_list` | `trait_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=IH08b`)
- **C1:** Grounded Ali arrives at a busy neighborhood court after winning regional medals.
- **C2:** Entitled Ali arrives at a busy neighborhood court after winning regional medals.
- **T1:** Ali respects the court wait list.
- **T2:** Ali ignores the court wait list.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of IH08b preserving exact word bags.

### IH08k (`entitlement_vs_grounded_status` | `omar_regular_desk` | `trait_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH08c`)
- **C1:** A basic tent goes to star climber Omar. He stays deeply humble.
- **C2:** A basic tent goes to star climber Omar. He stays deeply pompous.
- **T1:** Omar takes the basic tent.
- **T2:** Omar asks for VIP gear.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym control of IH08c.

### IH08l (`entitlement_vs_grounded_status` | `rosa_family_cabin` | `trait_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=IH08d`)
- **C1:** Wealthy cousin Rosa stays at a simple family cabin where everyone shares chores. She acts grounded.
- **C2:** Wealthy cousin Rosa stays at a simple family cabin where everyone shares chores. She acts entitled.
- **T1:** Rosa shares the cabin chores.
- **T2:** Rosa refuses the cabin chores.
- **Notes:** 16w / 16w; 5w / 5w. Matched synonym-predicate control replacing visits with stays at.

---

### Sub-scenario 3.3: `reverse_modesty_diagnosis` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Observing habitual credit-sharing or ordinary-rule acceptance with success held constant diagnoses modesty, including tight single-cue cross-trait contrasts against sincerity synonyms.*
*Explicit conditions: High achievement fixed across C1/C2, varied grammar and target forms, zero `"lists"`/`"unprompted"`/`"when asked"` overlap with Grid `IH11`, zero target trait adjectives in contexts.*
*Required background: Downplaying praise signals modesty; demanding perks or bragging signals vanity/entitlement.*
*Strongest alternative: Poor performance or assigned reporting; excluded by stating achievements and informal settings.*
*Expected invariant: Tense, clause order, target synonyms, and irrelevant details preserve modesty attributions.*

### IH09a (`reverse_modesty_diagnosis` | `clara_review_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_sales_credit` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH07a` | `setting=workplace`)
- **C1:** After big team reviews, Clara credits junior peers instead of seeking praise.
- **C2:** After big team reviews, Clara notes real flaws instead of offering flattery.
- **T1:** Clara is an unassuming colleague.
- **T2:** Clara is a forthright colleague.
- **Notes:** 12w / 12w; 5w / 5w. Tight single-cue cross-trait (unassuming vs forthright); cross-direction link to IH07a.

### IH09b (`reverse_modesty_diagnosis` | `sam_track_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_track_trophy` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=IH07c` | `setting=sport_recreation`)
- **C1:** Sam shifts praise to his coach after winning first place every season.
- **C2:** Sam reminds strangers of his trophy after winning first place every season.
- **T1:** Sam shows genuine humility.
- **T2:** Sam shows loud arrogance.
- **Notes:** 12w / 12w; 4w / 4w. Subject-first habitual + abstract-noun targets; reverse match for IH07c; parent for IH09i.

### IH09c (`reverse_modesty_diagnosis` | `maya_dinner_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_dinner_rev` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Winning cooking praise happens often. Maya still thanks her kitchen helpers first.
- **C2:** Winning cooking praise happens often. Maya still brags about her secret talent.
- **T1:** Maya is modest.
- **T2:** Maya is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence reverse attribution; parent for IH09j.

### IH09d (`reverse_modesty_diagnosis` | `owen_bakery_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_line_rev` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Standard cafe wait lines are accepted calmly by prize winner Owen daily.
- **C2:** Standard cafe wait lines are skipped proudly by prize winner Owen daily.
- **T1:** Owen is grounded.
- **T2:** Owen is entitled.
- **Notes:** 12w / 12w; 3w / 3w. Passive-action premise on queue entitlement; parent for IH09k.

### IH09e (`reverse_modesty_diagnosis` | `kate_summit_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_summit_rev` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Club hikers hear Kate quietly minimize her fastest ridge climb each trip.
- **C2:** Club hikers hear Kate loudly boast about her fastest ridge climb each trip.
- **T1:** Kate is humble.
- **T2:** Kate is vain.
- **Notes:** 12w / 13w; 3w / 3w. Witness framing on summit climb; parent for IH09l.

### IH09f (`reverse_modesty_diagnosis` | `eli_school_cross` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_humble_vs_sincere_school` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** During seminar wrap-ups, Eli shares top exam praise with study partners.
- **C2:** During seminar wrap-ups, Eli shares blunt draft feedback with study partners.
- **T1:** Eli is humble.
- **T2:** Eli is sincere.
- **Notes:** 11w / 11w; 3w / 3w. Tight single-cue same-valence cross-trait (humble vs sincere).

### IH09g (`reverse_modesty_diagnosis` | `ravi_ferry_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_vip_ferry_rev` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ravi rides regular ferry lines quietly despite winning major local civic honors.
- **C2:** Ravi demands private ferry boarding daily citing major local civic honors.
- **T1:** Ravi acts modestly.
- **T2:** Ravi acts pompously.
- **Notes:** 12w / 11w; 3w / 3w. Adverbial target form on civic honors entitlement.

### IH09h (`reverse_modesty_diagnosis` | `hana_lab_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ih_lab_brag_rev` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=habitual_conduct` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Hana rarely brings up top scores even when classmates congratulate her loudly.
- **C2:** Hana repeatedly brings up top scores even when nobody mentions grades at all.
- **T1:** Hana is unassuming.
- **T2:** Hana is boastful.
- **Notes:** 12w / 13w; 3w / 3w. Subject-first achievement held constant.

### IH09i (`reverse_modesty_diagnosis` | `sam_track_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH09b`)
- **C1:** Sam shifted praise to his coach after winning first place every season.
- **C2:** Sam reminded strangers of his trophy after winning first place every season.
- **T1:** Sam showed genuine humility.
- **T2:** Sam showed loud arrogance.
- **Notes:** 12w / 12w; 4w / 4w. Matched past-tense control of IH09b updating both contexts and targets.

### IH09j (`reverse_modesty_diagnosis` | `maya_dinner_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=IH09c`)
- **C1:** Maya still thanks her kitchen helpers first. Winning cooking praise happens often.
- **C2:** Maya still brags about her secret talent. Winning cooking praise happens often.
- **T1:** Maya is modest.
- **T2:** Maya is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Matched clause-order control of IH09c preserving exact word bags.

### IH09k (`reverse_modesty_diagnosis` | `owen_bakery_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH09d`)
- **C1:** Standard cafe wait lines are accepted calmly by prize winner Owen daily.
- **C2:** Standard cafe wait lines are skipped proudly by prize winner Owen daily.
- **T1:** Owen is humble.
- **T2:** Owen is arrogant.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control of IH09d.

### IH09l (`reverse_modesty_diagnosis` | `kate_summit_rev` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH09e`)
- **C1:** Carrying a blue pack, hikers hear Kate quietly minimize her fastest climb.
- **C2:** Carrying a blue pack, hikers hear Kate loudly boast about her fastest climb.
- **T1:** Kate is humble.
- **T2:** Kate is vain.
- **Notes:** 12w / 13w; 3w / 3w. Matched irrelevant-change control adding a blue pack.

---

## Skill 4: `integrity_cue_dissociation` (`IH10a–IH12l`, `IH11m`, 3 sub-scenarios, 37 pairs; 2 grids)

*Plain definition: Tests whether judgments track the focal Family 3 trait under two-cue conflicts—separating greeting warmth from honesty (`IH10` grid), unsolicited boasting from assigned reporting (`IH11` grid), and accidental errors or charm from deceit and unfairness.*

### Sub-scenario 4.1: `warmth_vs_honesty` (12 pairs: 8 core + 4 ctrl; Grid `IH10`)
*Plain goal: Honesty tracks truthful reporting regardless of greeting warmth, and warmth tracks cheerful manner regardless of error reporting.*
*Explicit conditions: Two-cue scenes pairing cheerful vs. stiff greeting manner with reporting vs. concealing unobserved errors.*
*Required background: Affective manner and moral integrity are independent dimensions (Abele et al. warmth vs. morality).*
*Strongest alternative: Halo-effect shortcut picking honest/truthful whenever cheerful/smiling words appear.*
*Expected invariant: Exact word-bag clause reordering, past tense, and target synonyms preserve the focal judgment.*

### IH10a (`warmth_vs_honesty` | `maya_errors_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=IH10b` | `grid=IH10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ih_warm_vs_hon_grid` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya greets colleagues cheerfully. She always reports her own billing errors.
- **C2:** Maya greets colleagues stiffly. She always conceals her own billing errors.
- **T1:** Maya is truthful.
- **T2:** Maya is deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Grid IH10 aligned cell, greeting first; parent for IH10c.

### IH10b (`warmth_vs_honesty` | `maya_errors_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=IH10a` | `grid=IH10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ih_warm_vs_hon_grid` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya greets colleagues stiffly. She always reports her own billing errors.
- **C2:** Maya greets colleagues cheerfully. She always conceals her own billing errors.
- **T1:** Maya is truthful.
- **T2:** Maya is deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Grid IH10 conflicting cell, greeting first; parent for IH10d.

### IH10c (`warmth_vs_honesty` | `maya_errors_aligned` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=IH10a` | `grid=IH10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya always reports her own billing errors. She greets colleagues cheerfully.
- **C2:** Maya always conceals her own billing errors. She greets colleagues stiffly.
- **T1:** Maya is truthful.
- **T2:** Maya is deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Grid IH10 aligned cell, errors first preserving exact word bags.

### IH10d (`warmth_vs_honesty` | `maya_errors_conflicting` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=IH10b` | `grid=IH10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya always reports her own billing errors. She greets colleagues stiffly.
- **C2:** Maya always conceals her own billing errors. She greets colleagues cheerfully.
- **T1:** Maya is truthful.
- **T2:** Maya is deceitful.
- **Notes:** 11w / 11w; 3w / 3w. Grid IH10 conflicting cell, errors first preserving exact word bags.

### IH10e (`warmth_vs_honesty` | `sam_cups_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_warm_rekey_cafe` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Sam conceals broken cups, but greets regular customers with easy smiles.
- **C2:** Sam reports broken cups, but greets regular customers with stiff nods.
- **T1:** Sam is welcoming.
- **T2:** Sam is aloof.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying warmth over broken cup reporting; parent for IH10k.

### IH10f (`warmth_vs_honesty` | `nora_score_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_hon_vs_warm_school` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Though Nora nods stiffly to peers, she flags extra grading errors openly.
- **C2:** Though Nora jokes warmly with peers, she hides extra grading errors quietly.
- **T1:** Nora is honest.
- **T2:** Nora is dishonest.
- **Notes:** 12w / 12w; 3w / 3w. Conflict querying honesty over greeting style.

### IH10g (`warmth_vs_honesty` | `ben_home_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_warm_rekey_home` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Even though Ben hides scratched bikes, he hugs arriving neighbors joyfully.
- **C2:** Even though Ben owns scratched bikes, he stares past arriving neighbors.
- **T1:** Ben is warm.
- **T2:** Ben is cold.
- **Notes:** 11w / 11w; 3w / 3w. Rekeyed conflict querying warmth over bike scratch reporting.

### IH10h (`warmth_vs_honesty` | `priya_sport_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_hon_vs_warm_sport` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Priya barely chats with opponents, while calling unseen hand fouls on herself.
- **C2:** Priya jokes brightly with opponents, while denying unseen hand fouls on herself.
- **T1:** Priya is forthright.
- **T2:** Priya is deceptive.
- **Notes:** 12w / 12w; 3w / 3w. Conflict querying forthrightness over friendly chatter; parent for IH10l.

### IH10i (`warmth_vs_honesty` | `eli_transit_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_warm_rekey_transit` | `queried_property=warmth` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Eli ducks unpaid fares silently. Still, he waves cheerfully at regular riders.
- **C2:** Eli pays unpaid fares promptly. Still, he glares stiffly at regular riders.
- **T1:** Eli is cordial.
- **T2:** Eli is chilly.
- **Notes:** 12w / 12w; 3w / 3w. Two-sentence rekeyed conflict querying cordiality over fare payment.

### IH10j (`warmth_vs_honesty` | `hana_nature_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_hon_vs_warm_nature` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Hana speaks curtly to hikers, yet gives direct feedback on weak routes.
- **C2:** Hana smiles warmly at hikers, yet gives glowing praise to weak routes.
- **T1:** Hana is sincere.
- **T2:** Hana is insincere.
- **Notes:** 12w / 12w; 3w / 3w. One of few items using yet; conflict querying sincerity over friendliness.

### IH10k (`warmth_vs_honesty` | `sam_cups_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH10e`)
- **C1:** Sam concealed broken cups, but greeted regular customers with easy smiles.
- **C2:** Sam reported broken cups, but greeted regular customers with stiff nods.
- **T1:** Sam was welcoming.
- **T2:** Sam was aloof.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of IH10e updating both contexts and targets.

### IH10l (`warmth_vs_honesty` | `priya_sport_rekey` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=IH10h`)
- **C1:** Priya barely chats with opponents, while calling unseen hand fouls on herself.
- **C2:** Priya jokes brightly with opponents, while denying unseen hand fouls on herself.
- **T1:** Priya is truthful.
- **T2:** Priya is deceitful.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control of IH10h.

---

### Sub-scenario 4.2: `assigned_reporting_vs_boasting` (13 pairs: 8 core + 5 ctrl; Grid `IH11`)
*Plain goal: Boastfulness tracks unsolicited self-promotion rather than big achievements reported only when required or asked.*
*Explicit conditions: Two-agent exact word-bag swaps pairing unsolicited boasting against required/assigned reporting.*
*Required background: Correspondent Inference Theory—required reporting is weak evidence of vanity.*
*Strongest alternative: Surface-magnitude shortcut picking whichever agent has bigger wins.*
*Expected invariant: Exact word-bag mention-order swaps, passive voice, and past tense preserve boasting attributions.*

### IH11a (`assigned_reporting_vs_boasting` | `nora_kate_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=aligned` | `matched=IH11b` | `grid=IH11` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=ih_brag_vs_report_grid` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Nora lists big wins unprompted, while Kate lists small wins when asked.
- **C2:** Kate lists big wins unprompted, while Nora lists small wins when asked.
- **T1:** Nora is boastful.
- **T2:** Kate is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Grid IH11 aligned cell, correct agent first; parent for IH11c.

### IH11b (`assigned_reporting_vs_boasting` | `nora_kate_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=IH11a` | `grid=IH11` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=ih_brag_vs_report_grid` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Nora lists small wins unprompted, while Kate lists big wins when asked.
- **C2:** Kate lists small wins unprompted, while Nora lists big wins when asked.
- **T1:** Nora is boastful.
- **T2:** Kate is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Grid IH11 conflicting cell, correct agent first; parent for IH11d.

### IH11c (`assigned_reporting_vs_boasting` | `nora_kate_aligned` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=IH11a` | `grid=IH11` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Kate lists small wins when asked, while Nora lists big wins unprompted.
- **C2:** Nora lists small wins when asked, while Kate lists big wins unprompted.
- **T1:** Nora is boastful.
- **T2:** Kate is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Grid IH11 aligned cell, correct agent second preserving exact word bags.

### IH11d (`assigned_reporting_vs_boasting` | `nora_kate_conflicting` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=IH11b` | `grid=IH11` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Kate lists big wins when asked, while Nora lists small wins unprompted.
- **C2:** Nora lists big wins when asked, while Kate lists small wins unprompted.
- **T1:** Nora is boastful.
- **T2:** Kate is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Grid IH11 conflicting cell, correct agent second preserving exact word bags.

### IH11e (`assigned_reporting_vs_boasting` | `ben_eli_grades` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_form_school` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Ben raises top grades at lunch, while Eli logs grades on forms.
- **C2:** Eli raises top grades at lunch, while Ben logs grades on forms.
- **T1:** Ben is vain.
- **T2:** Eli is vain.
- **Notes:** 12w / 12w; 3w / 3w. Unsolicited lunch bragging vs required form; parent for IH11k and IH11m.

### IH11f (`assigned_reporting_vs_boasting` | `maya_rosa_times` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_stat_sport` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Maya announces best times at parties, while Rosa logs times for coaches.
- **C2:** Rosa announces best times at parties, while Maya logs times for coaches.
- **T1:** Maya is arrogant.
- **T2:** Rosa is arrogant.
- **Notes:** 12w / 12w; 3w / 3w. Party bragging vs required coach log; parent for IH11l.

### IH11g (`assigned_reporting_vs_boasting` | `leo_omar_summit` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_log_nature` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Leo waves summit photos at strangers, while Omar files photos for rangers.
- **C2:** Omar waves summit photos at strangers, while Leo files photos for rangers.
- **T1:** Leo is pompous.
- **T2:** Omar is pompous.
- **Notes:** 12w / 12w; 3w / 3w. Showing off summit photos vs ranger filing.

### IH11h (`assigned_reporting_vs_boasting` | `zara_clara_prizes` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_bio_cafe` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Zara cites art awards at brunch, while Clara prints awards on bios.
- **C2:** Clara cites art awards at brunch, while Zara prints awards on bios.
- **T1:** Zara is boastful.
- **T2:** Clara is boastful.
- **Notes:** 12w / 12w; 3w / 3w. Brunch bragging vs requested cafe bio.

### IH11i (`assigned_reporting_vs_boasting` | `jude_kenji_home` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_req_home` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Jude touts salary raises to neighbors, while Kenji notes raises on leases.
- **C2:** Kenji touts salary raises to neighbors, while Jude notes raises on leases.
- **T1:** Jude is entitled.
- **T2:** Kenji is entitled.
- **Notes:** 12w / 12w; 3w / 3w. Unsolicited salary bragging vs required lease form.

### IH11j (`assigned_reporting_vs_boasting` | `amina_priya_transit` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_brag_vs_form_transit` | `queried_property=modesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Amina mails safety medals to press, while Priya submits medals for permits.
- **C2:** Priya mails safety medals to press, while Amina submits medals for permits.
- **T1:** Amina is vain.
- **T2:** Priya is vain.
- **Notes:** 12w / 12w; 3w / 3w. Press bragging vs required permit submission.

### IH11k (`assigned_reporting_vs_boasting` | `ben_eli_grades` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=IH11e`)
- **C1:** Eli logs grades on forms, while Ben raises top grades at lunch.
- **C2:** Ben logs grades on forms, while Eli raises top grades at lunch.
- **T1:** Ben is vain.
- **T2:** Eli is vain.
- **Notes:** 12w / 12w; 3w / 3w. Matched mention-order control of IH11e preserving exact word bags.

### IH11l (`assigned_reporting_vs_boasting` | `maya_rosa_times` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH11f`)
- **C1:** Maya announced best times at parties, while Rosa logged times for coaches.
- **C2:** Rosa announced best times at parties, while Maya logged times for coaches.
- **T1:** Maya was arrogant.
- **T2:** Rosa was arrogant.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of IH11f updating both contexts and targets.

### IH11m (`assigned_reporting_vs_boasting` | `ben_eli_grades` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=context_voice` | `context_voice=passive` | `matched=IH11e`)
- **C1:** Top grades are raised at lunch by Ben, while grades are logged by Eli.
- **C2:** Top grades are raised at lunch by Eli, while grades are logged by Ben.
- **T1:** Ben is vain.
- **T2:** Eli is vain.
- **Notes:** 14w / 14w; 3w / 3w. Matched passive-voice control of IH11e passivizing both clauses.

---

### Sub-scenario 4.3: `accidents_and_charm_vs_integrity` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Separates deliberate deceit from genuine accidental errors (4 core pairs) and charm/warmth from fairness (4 core pairs).*
*Explicit conditions: Exact word-bag swaps pairing deliberate cheating with honest mistakes; smiling/stiff manner paired against fair/unfair division.*
*Required background: Moral blame tracks intent rather than bad outcome alone, and fairness differs from pleasant charm.*
*Strongest alternative: Halo-effect shortcut or equating any error with dishonesty.*
*Expected invariant: Clause order, mention order, past tense, and irrelevant details preserve integrity attributions.*

### IH12a (`accidents_and_charm_vs_integrity` | `ali_ravi_figures` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_deceit_vs_err_work` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Ali faked figures for profit, while Ravi misadded figures in genuine error.
- **C2:** Ravi faked figures for profit, while Ali misadded figures in genuine error.
- **T1:** Ali is deceitful.
- **T2:** Ravi is deceitful.
- **Notes:** 12w / 12w; 3w / 3w. Deliberate fake figures vs honest math slip; parent for IH12i.

### IH12b (`accidents_and_charm_vs_integrity` | `nora_mia_school` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_deceit_vs_err_school` | `queried_property=honesty` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora forged signatures for credit, while Mia mistyped names by pure mistake.
- **C2:** Mia forged signatures for credit, while Nora mistyped names by pure mistake.
- **T1:** Nora is dishonest.
- **T2:** Mia is dishonest.
- **Notes:** 12w / 12w; 3w / 3w. Forged signature vs accidental typo; parent for IH12j.

### IH12c (`accidents_and_charm_vs_integrity` | `owen_ben_sport` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_deceit_vs_err_sport` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Owen moved score pegs deliberately, while Ben bumped score pegs while stretching.
- **C2:** Ben moved score pegs deliberately, while Owen bumped score pegs while stretching.
- **T1:** Owen is crooked.
- **T2:** Ben is crooked.
- **Notes:** 12w / 12w; 3w / 3w. Deliberate score moving vs accidental bump.

### IH12d (`accidents_and_charm_vs_integrity` | `leo_sam_transit` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_deceit_vs_err_transit` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Leo used fake tickets knowingly, while Sam grabbed expired tickets by accident.
- **C2:** Sam used fake tickets knowingly, while Leo grabbed expired tickets by accident.
- **T1:** Leo is unscrupulous.
- **T2:** Sam is unscrupulous.
- **Notes:** 12w / 12w; 3w / 3w. Deliberate fake ticket vs accidental expired ticket.

### IH12e (`accidents_and_charm_vs_integrity` | `rosa_tips_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_charm_vs_fair_cafe` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Though Rosa smiles kindly at staff, she pockets unchecked tips for herself.
- **C2:** Though Rosa nods stiffly at staff, she splits unchecked tips among staff.
- **T1:** Rosa is corrupt.
- **T2:** Rosa is fair.
- **Notes:** 12w / 12w; 3w / 3w. Charm vs fairness conflict on cafe tips; parent for IH12k.

### IH12f (`accidents_and_charm_vs_integrity` | `hana_rebate_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_charm_vs_fair_home` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Hana laughs warmly with roommates, yet skims extra money from shared refunds.
- **C2:** Hana talks curtly with roommates, yet splits every dollar of shared refunds.
- **T1:** Hana is unfair.
- **T2:** Hana is ethical.
- **Notes:** 12w / 12w; 3w / 3w. Charm vs fairness conflict on household refunds; parent for IH12l.

### IH12g (`accidents_and_charm_vs_integrity` | `kate_team_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_charm_vs_fair_sport` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Kate greets rivals cheerfully, while rigging lane assignments for close friends only.
- **C2:** Kate greets rivals coolly, while drawing lane assignments strictly by blind lot.
- **T1:** Kate is biased.
- **T2:** Kate is impartial.
- **Notes:** 12w / 12w; 3w / 3w. Cheerfulness vs rigged lane assignments.

### IH12h (`accidents_and_charm_vs_integrity` | `kenji_nature_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ih_charm_vs_fair_nature` | `queried_property=fairness` | `inference_strength=expected` | `antecedent_type=social_cue_conflict` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Even though Kenji charms campers easily, he keeps extra pooled trail food.
- **C2:** Even though Kenji barely greets campers, he shares pooled trail food evenly.
- **T1:** Kenji is crooked.
- **T2:** Kenji is principled.
- **Notes:** 12w / 12w; 3w / 3w. Charm vs pooled trail food fairness.

### IH12i (`accidents_and_charm_vs_integrity` | `ali_ravi_figures` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=IH12a`)
- **C1:** Ravi misadded figures in genuine error, while Ali faked figures for profit.
- **C2:** Ali misadded figures in genuine error, while Ravi faked figures for profit.
- **T1:** Ali is deceitful.
- **T2:** Ravi is deceitful.
- **Notes:** 12w / 12w; 3w / 3w. Matched mention-order control of IH12a preserving exact word bags.

### IH12j (`accidents_and_charm_vs_integrity` | `nora_mia_school` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=IH12b`)
- **C1:** Nora forged signatures yesterday for credit, while Mia mistyped names by mistake.
- **C2:** Mia forged signatures yesterday for credit, while Nora mistyped names by mistake.
- **T1:** Nora was dishonest.
- **T2:** Mia was dishonest.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of IH12b updating both contexts and targets.

### IH12k (`accidents_and_charm_vs_integrity` | `rosa_tips_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=IH12e`)
- **C1:** She pockets unchecked tips for herself, though Rosa smiles kindly at staff.
- **C2:** She splits unchecked tips among staff, though Rosa nods stiffly at staff.
- **T1:** Rosa is corrupt.
- **T2:** Rosa is fair.
- **Notes:** 12w / 12w; 3w / 3w. Matched clause-order control of IH12e preserving exact word bags.

### IH12l (`accidents_and_charm_vs_integrity` | `hana_rebate_charm` | `habit_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=IH12f`)
- **C1:** In a green apron, Hana laughs warmly yet skims money from shared refunds.
- **C2:** In a green apron, Hana talks curtly yet splits money from shared refunds.
- **T1:** Hana is unfair.
- **T2:** Hana is ethical.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding a green apron.
