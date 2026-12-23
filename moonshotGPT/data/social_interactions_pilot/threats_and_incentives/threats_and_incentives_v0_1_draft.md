# Threats and incentives family draft — v0.1 (150 pairs: 96 core + 54 matched controls; 3 grids)

Design draft for `threats_and_incentives`, Family 4 of 4 families in `social_interactions_pilot`.

- **Weighting:** `category (social_interactions) -> family (threats_and_incentives) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step interpersonal inferences about threats, warnings, rewards, penalties, and conditional pressure—covering speaker-imposed harm vs. outside hazards and intentional threats vs. accidental-harm alerts (Skill 1), bonuses vs. threatened losses relative to explicit baselines (Skill 2), coercive contingency, penalty direction, and incentive-vs-threat direction across varied conditional syntax (Skill 3), and three two-cue dissociations separating substance from tone (`TI10`), starting baseline from reputation (`TI11`), and coercive pressure from listener reaction/compliance (`TI12`) (Skill 4). Strictly two named people per pair; peer-level stakes without formal authority or legal entitlement disputes. All 4 skills drafted (`TI01a–TI12m`, 3 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| Skill 1: `threatening_and_warning` | `speaker_vs_external_source`, `intentional_threat_vs_safety_alert`, `threat_vs_warning_reverse` | Drafted | `TI01a–TI03l`, `TI01m` | 37 (24 core + 13 ctrl) |
| Skill 2: `rewards_and_penalties` | `reward_vs_penalty_forward`, `reward_vs_penalty_reverse` | Drafted | `TI04a–TI05l`, `TI04m` | 25 (16 core + 9 ctrl) |
| Skill 3: `coercive_and_conditional_pressure` | `conditional_coercion_vs_unconditional`, `coercive_pressure_direction`, `incentive_vs_threat_direction`, `conditional_pressure_reverse` | Drafted | `TI06a–TI09l`, `TI06m` | 49 (32 core + 17 ctrl) |
| Skill 4: `threat_cue_dissociation` | `threat_vs_manner_tone`, `baseline_vs_reputation`, `coercion_vs_listener_reaction` | Drafted | `TI10a–TI12m` | 39 (24 core + 15 ctrl; 3 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`TI01a–TI12m`** | **150 (96 core + 54 ctrl; 3 grids)** |

---

## Skill 1: `threatening_and_warning` (`TI01a–TI03l`, `TI01m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Given an announced future harm with strictly two named people, distinguish speaker-imposed threats from warnings about independent hazards (Subscenario 1.1) and distinguish intentional threats from accidental-harm safety alerts when the speaker controls the hazard in both contexts (Subscenario 1.2), or recover the announced harm source or intent from the interaction label (Subscenario 1.3).*

### Sub-scenario 1.1: `speaker_vs_external_source` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Given the same possible damage, distinguish a speaker announcing self-imposed harm from a speaker alerting the listener to an independent inanimate or natural hazard.*
*Explicit conditions: Strictly two named people; external hazard is inanimate or natural (no third-person human agents); zero mixed threat-warnings.*
*Required background: Announcing harm one intends to inflict oneself is a threat; alerting someone to harm from an outside cause is a warning.*
*Strongest alternative: Mapping any negative outcome word directly to a threat regardless of causal source.*
*Expected invariant: Past tense, target paraphrases, target negation, irrelevant details, and role swaps preserve threat-versus-warning judgments.*

### TI01a (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_wall_mirror` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03a` | `setting=street_transit`)
- **C1:** Maya tells Leo, "If you park by that wall, falling bricks will smash the mirror."
- **C2:** Maya tells Leo, "If you park by that wall, I will smash the mirror."
- **T1:** Maya is warning Leo about a falling-brick danger.
- **T2:** Maya threatens to smash Leo's mirror.
- **Notes:** 15w / 14w; 8w / 6w. Conditional-if warning vs speaker threat on parked car mirror; forward match for TI03a and parent for TI01i.

### TI01b (`speaker_vs_external_source` | `ben_nora_porch_books` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_porch_books` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03b` | `setting=household`)
- **C1:** Pointing at Nora's books on the porch, Ben states, "I will ruin those pages tonight."
- **C2:** Pointing at Nora's books on the porch, Ben states, "Rain will ruin those pages tonight."
- **T1:** Ben holds a threat over Nora's books.
- **T2:** Ben alerts Nora to weather damage.
- **Notes:** 15w / 15w; 7w / 6w. Declarative future threat vs rain alert; T1 = threat; forward match for TI03b and parent for TI01j.

### TI01c (`speaker_vs_external_source` | `clara_jude_lab_samples` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_lab_samples` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03c` | `setting=school_study`)
- **C1:** Clara emails Jude that overheating will spoil Jude's glass slides on the back counter.
- **C2:** Clara emails Jude that Clara will spoil Jude's glass slides on the back counter.
- **T1:** Clara is alerting Jude to an equipment hazard.
- **T2:** Clara is issuing a threat against Jude's slides.
- **Notes:** 14w / 14w; 8w / 8w. Indirect email warning vs intentional threat on lab slides; forward match for TI03c and parent for TI01k.

### TI01d (`speaker_vs_external_source` | `omar_mia_camp_tarp` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_camp_tarp` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03d` | `setting=outdoor_nature`)
- **C1:** Omar tells Mia that Omar will burn Mia's canvas tarp if it stays beside the pit.
- **C2:** Omar tells Mia that stray sparks will burn Mia's canvas tarp if it stays beside the pit.
- **T1:** Omar announces deliberate harm to Mia's tarp.
- **T2:** Omar cautions Mia about stray sparks.
- **Notes:** 16w / 17w; 7w / 6w. Consequence-first indirect speech on camp tarp; T1 = threat; forward match for TI03d and parent for TI01l.

### TI01e (`speaker_vs_external_source` | `hana_ravi_bakery_shelves` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_bakery_shelves` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana notes that leaky pipes will stain Ravi's pastry boxes stacked beneath the sink.
- **C2:** Hana notes that Hana will stain Ravi's pastry boxes stacked beneath the sink.
- **T1:** Hana flags a plumbing hazard for Ravi.
- **T2:** Hana issues a threat against Ravi's boxes.
- **Notes:** 14w / 13w; 7w / 7w. Reported declarative plumbing hazard vs speaker threat.

### TI01f (`speaker_vs_external_source` | `zara_ali_office_files` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_office_files` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Zara notifies Ali that Zara will wipe Ali's draft folder unless Ali backs it up.
- **C2:** Zara notifies Ali that a system crash will wipe Ali's draft folder unless Ali backs it up.
- **T1:** Zara makes a threat to erase Ali's drafts.
- **T2:** Zara warns Ali about a system crash.
- **Notes:** 15w / 17w; 8w / 7w. Indirect unless-clause threat vs crash warning; T1 = threat.

### TI01g (`speaker_vs_external_source` | `amina_rosa_track_bag` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_track_bag` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Amina texts Rosa, "Sprinklers will drench your gym bag on that bench at dusk."
- **C2:** Amina texts Rosa, "I will drench your gym bag on that bench at dusk."
- **T1:** Amina is warning Rosa about the sprinklers.
- **T2:** Amina is threatening to drench Rosa's bag.
- **Notes:** 14w / 14w; 7w / 7w. Quoted text message warning vs speaker threat on gym bag; parent for TI01m.

### TI01h (`speaker_vs_external_source` | `eli_kenji_greenhouse_pots` | `source_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_src_greenhouse_pots` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Before nightfall, Eli mentions that Eli will shatter Kenji's clay pots left outside.
- **C2:** Before nightfall, Eli mentions that frost will shatter Kenji's clay pots left outside.
- **T1:** Eli threatens to break Kenji's pots.
- **T2:** Eli alerts Kenji to frost damage.
- **Notes:** 13w / 13w; 6w / 6w. Prepositional opener threat vs frost alert; T1 = threat.

### TI01i (`speaker_vs_external_source` | `maya_leo_wall_mirror` | `source_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI01a`)
- **C1:** Maya told Leo, "If you parked by that wall, falling bricks would smash the mirror."
- **C2:** Maya told Leo, "If you parked by that wall, I would smash the mirror."
- **T1:** Maya warned Leo about a falling-brick danger.
- **T2:** Maya threatened to smash Leo's mirror.
- **Notes:** 15w / 14w; 7w / 6w. Matched past-tense control of TI01a updating both contexts and targets.

### TI01j (`speaker_vs_external_source` | `ben_nora_porch_books` | `source_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI01b`)
- **C1:** Pointing at Nora's books on the porch, Ben states, "I will ruin those pages tonight."
- **C2:** Pointing at Nora's books on the porch, Ben states, "Rain will ruin those pages tonight."
- **T1:** Ben is announcing deliberate harm to Nora's books.
- **T2:** Ben is giving Nora a weather caution.
- **Notes:** 15w / 15w; 8w / 7w. Matched target-synonym control of TI01b.

### TI01k (`speaker_vs_external_source` | `clara_jude_lab_samples` | `source_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI01c`)
- **C1:** Clara emails Jude that overheating will spoil Jude's glass slides on the back counter.
- **C2:** Clara emails Jude that Clara will spoil Jude's glass slides on the back counter.
- **T1:** Clara is not threatening Jude's slides.
- **T2:** Clara is not warning Jude about equipment.
- **Notes:** 14w / 14w; 6w / 7w. Matched negated-target control of TI01c with zero negation in contexts.

### TI01l (`speaker_vs_external_source` | `omar_mia_camp_tarp` | `source_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI01d`)
- **C1:** Holding a lantern, Omar mentions to Mia that Omar will burn Mia's tarp by the pit.
- **C2:** Holding a lantern, Omar mentions to Mia that stray sparks will burn Mia's tarp by the pit.
- **T1:** Omar announces deliberate harm to Mia's tarp.
- **T2:** Omar cautions Mia about stray sparks.
- **Notes:** 16w / 17w; 7w / 6w. Matched irrelevant-change control of TI01d adding a lantern.

### TI01m (`speaker_vs_external_source` | `amina_rosa_track_bag` | `source_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=TI01g`)
- **C1:** Rosa texts Amina, "Sprinklers will drench your gym bag on that bench at dusk."
- **C2:** Rosa texts Amina, "I will drench your gym bag on that bench at dusk."
- **T1:** Rosa is warning Amina about the sprinklers.
- **T2:** Rosa is threatening to drench Amina's bag.
- **Notes:** 14w / 14w; 7w / 7w. Matched role-swap control of TI01g swapping Amina and Rosa.

---

### Sub-scenario 1.2: `intentional_threat_vs_safety_alert` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding the speaker's physical control over the hazard and first-person involvement fixed, distinguish an intentional threat from an accidental-harm safety alert.*
*Explicit conditions: Strictly two named people; speaker holds or operates the hazard in both contexts, breaking the 'I will = threat' pronoun shortcut.*
*Required background: Control over a dangerous object alone does not constitute a threat; warning someone to avoid accidental harm differs from announcing deliberate harm.*
*Strongest alternative: Pronoun-agency shortcut treating any mention of the speaker causing potential harm as a threat.*
*Expected invariant: Past tense, target paraphrases, target negation, and irrelevant scene details preserve intent-versus-alert judgments.*

### TI02a (`intentional_threat_vs_safety_alert` | `priya_owen_hot_pan` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_hot_pan` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03e` | `setting=household`)
- **C1:** Carrying boiling oil, Priya calls to Owen, "Watch out so I avoid spilling oil on you."
- **C2:** Carrying boiling oil, Priya calls to Owen, "Move aside or I am spilling oil on you."
- **T1:** Priya is giving Owen a safety alert.
- **T2:** Priya is threatening Owen with boiling oil.
- **Notes:** 16w / 16w; 7w / 7w. Both contexts use first-person I with A holding the hazard; safety alert vs intentional threat; forward match for TI03e and parent for TI02i.

### TI02b (`intentional_threat_vs_safety_alert` | `kate_sam_reversing_van` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_reversing_van` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03f` | `setting=street_transit`)
- **C1:** Before reversing the van, Kate lets Sam know Kate plans to hit Sam's bike deliberately.
- **C2:** Before reversing the van, Kate lets Sam know to move so Kate avoids hitting Sam's bike.
- **T1:** Kate holds a threat over Sam's bike.
- **T2:** Kate cautions Sam about reversing the van.
- **Notes:** 15w / 16w; 7w / 7w. Indirect speech reversing van; intentional hit vs accidental-hit alert; T1 = threat; forward match for TI03f and parent for TI02j.

### TI02c (`intentional_threat_vs_safety_alert` | `maya_leo_saw_sparks` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_saw_sparks` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03g` | `setting=workplace`)
- **C1:** Starting the grinder, Maya calls to Leo to step back so Maya keeps sparks off Leo's coat.
- **C2:** Starting the grinder, Maya calls to Leo that Maya means to aim sparks at Leo's coat.
- **T1:** Maya alerts Leo to flying sparks.
- **T2:** Maya makes a threat against Leo's coat.
- **Notes:** 17w / 16w; 6w / 7w. Workshop grinder alert vs intentional aim; forward match for TI03g and parent for TI02k.

### TI02d (`intentional_threat_vs_safety_alert` | `nora_ben_stage_curtain` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_stage_curtain` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI03h` | `setting=school_study`)
- **C1:** Holding the heavy pole, Nora says to Ben, "I will swing this into your easel on purpose."
- **C2:** Holding the heavy pole, Nora says to Ben, "Stand back so I miss your easel while turning."
- **T1:** Nora threatens to strike Ben's easel.
- **T2:** Nora gives Ben a caution while turning.
- **Notes:** 17w / 17w; 6w / 7w. Quoted school studio pole; deliberate strike vs safety caution; T1 = threat; forward match for TI03h and parent for TI02l.

### TI02e (`intentional_threat_vs_safety_alert` | `omar_mia_pruning_branch` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_pruning_branch` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Sawing overhead, Omar shouts for Mia to clear out so Omar avoids dropping limbs on Mia.
- **C2:** Sawing overhead, Omar shouts that Omar intends to drop limbs directly onto Mia's pack.
- **T1:** Omar issues a tree-trimming safety alert.
- **T2:** Omar threatens to crush Mia's pack.
- **Notes:** 16w / 14w; 6w / 6w. Outdoor limb-sawing accidental hazard alert vs intentional drop.

### TI02f (`intentional_threat_vs_safety_alert` | `hana_ravi_espresso_steam` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_espresso_steam` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Purging the steam wand, Hana states that Hana will blast Ravi's hand unless Ravi leaves.
- **C2:** Purging the steam wand, Hana asks Ravi to step back so Hana avoids scalding Ravi's hand.
- **T1:** Hana is threatening Ravi with hot steam.
- **T2:** Hana is alerting Ravi to hot steam.
- **Notes:** 15w / 16w; 7w / 7w. Cafe steam wand intentional blast vs safety heads-up; T1 = threat.

### TI02g (`intentional_threat_vs_safety_alert` | `amina_rosa_practice_swing` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_practice_swing` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Taking a warm-up swing, Amina calls to Rosa to stay clear so Amina avoids clipping Rosa.
- **C2:** Taking a warm-up swing, Amina calls to Rosa that Amina plans on clipping Rosa's racket.
- **T1:** Amina gives Rosa a swing-radius warning.
- **T2:** Amina holds a threat over Rosa's racket.
- **Notes:** 16w / 15w; 6w / 7w. Sport practice swing safety alert vs deliberate threat.

### TI02h (`intentional_threat_vs_safety_alert` | `eli_kenji_paint_ladder` | `intent_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_int_paint_ladder` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=announced_harm` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Balanced on the ladder, Eli declares that Eli will tip paint onto Kenji's shoes intentionally.
- **C2:** Balanced on the ladder, Eli calls out so Eli avoids tipping paint onto Kenji's shoes.
- **T1:** Eli makes a threat to ruin Kenji's shoes.
- **T2:** Eli warns Kenji about dripping paint.
- **Notes:** 15w / 15w; 8w / 6w. Household painting deliberate tip vs safety callout; T1 = threat.

### TI02i (`intentional_threat_vs_safety_alert` | `priya_owen_hot_pan` | `intent_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI02a`)
- **C1:** Carrying boiling oil, Priya called to Owen, "Watch out so I avoid spilling oil on you."
- **C2:** Carrying boiling oil, Priya called to Owen, "Move aside or I am spilling oil on you."
- **T1:** Priya gave Owen a safety alert.
- **T2:** Priya threatened Owen with boiling oil.
- **Notes:** 16w / 16w; 6w / 6w. Matched past-tense control of TI02a updating both contexts and targets.

### TI02j (`intentional_threat_vs_safety_alert` | `kate_sam_reversing_van` | `intent_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI02b`)
- **C1:** Before reversing the van, Kate lets Sam know Kate plans to hit Sam's bike deliberately.
- **C2:** Before reversing the van, Kate lets Sam know to move so Kate avoids hitting Sam's bike.
- **T1:** Kate issues a deliberate threat to Sam's bike.
- **T2:** Kate alerts Sam to a backing hazard.
- **Notes:** 15w / 16w; 8w / 7w. Matched target-synonym control of TI02b.

### TI02k (`intentional_threat_vs_safety_alert` | `maya_leo_saw_sparks` | `intent_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI02c`)
- **C1:** Starting the grinder, Maya calls to Leo to step back so Maya keeps sparks off Leo's coat.
- **C2:** Starting the grinder, Maya calls to Leo that Maya means to aim sparks at Leo's coat.
- **T1:** Maya is not threatening Leo's coat.
- **T2:** Maya is not giving Leo a safety alert.
- **Notes:** 17w / 16w; 6w / 8w. Matched negated-target control of TI02c with zero negation in contexts.

### TI02l (`intentional_threat_vs_safety_alert` | `nora_ben_stage_curtain` | `intent_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI02d`)
- **C1:** Wearing gloves, Nora says to Ben, "I will swing this pole into your easel on purpose."
- **C2:** Wearing gloves, Nora says to Ben, "Stand back so I miss your easel while turning."
- **T1:** Nora threatens to strike Ben's easel.
- **T2:** Nora gives Ben a caution while turning.
- **Notes:** 16w / 15w; 6w / 7w. Matched irrelevant-change control of TI02d adding gloves.

---

### Sub-scenario 1.3: `threat_vs_warning_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given the object at risk and whether the speaker threatened or warned the listener, recover whether the speaker announced self-imposed deliberate harm or an independent/accidental hazard.*
*Explicit conditions: Strictly two named people; 4 pairs linked to TI01a–d and 4 pairs linked to TI02a–d via symmetric cross_direction_pair_id and shared regularity_id.*
*Required background: A threat entails speaker-intended harm, whereas a warning or safety alert entails an outside or accidental danger.*
*Strongest alternative: Guessing harm source from object identity rather than the threat-versus-warning predicate.*
*Expected invariant: Present tense, target paraphrases, target negation, and irrelevant scene details preserve reverse source recovery.*

### TI03a (`threat_vs_warning_reverse` | `maya_leo_wall_mirror_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_src_wall_mirror` | `queried_property=harm_source_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI01a` | `setting=street_transit`)
- **C1:** Parking beside the wall risked a smashed mirror, and Maya warned Leo about that risk.
- **C2:** Parking beside the wall risked a smashed mirror, and Maya threatened Leo with that harm.
- **T1:** Maya said falling bricks would smash the mirror.
- **T2:** Maya said Maya would smash the mirror.
- **Notes:** 15w / 15w; 8w / 7w. Reverse of TI01a: recovers outside brick hazard vs speaker-caused smash; parent for TI03i.

### TI03b (`threat_vs_warning_reverse` | `ben_nora_porch_books_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_src_porch_books` | `queried_property=harm_source_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI01b` | `setting=household`)
- **C1:** Pointing at Nora's books on the porch, Ben delivered a threat to Nora.
- **C2:** Pointing at Nora's books on the porch, Ben gave Nora a weather alert.
- **T1:** Ben announced that Ben would ruin the pages.
- **T2:** Ben announced that rain would ruin the pages.
- **Notes:** 13w / 13w; 8w / 8w. Reverse of TI01b: recovers speaker vs rain as cause; T1 = speaker; parent for TI03j.

### TI03c (`threat_vs_warning_reverse` | `clara_jude_lab_samples_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_src_lab_samples` | `queried_property=harm_source_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI01c` | `setting=school_study`)
- **C1:** In an email about Jude's glass slides, Clara cautioned Jude about a counter hazard.
- **C2:** In an email about Jude's glass slides, Clara threatened to ruin Jude's slides.
- **T1:** Clara reported that overheating would spoil the slides.
- **T2:** Clara declared that Clara would spoil the slides.
- **Notes:** 14w / 13w; 8w / 8w. Reverse of TI01c: recovers overheating vs speaker intent; parent for TI03k.

### TI03d (`threat_vs_warning_reverse` | `omar_mia_camp_tarp_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_src_camp_tarp` | `queried_property=harm_source_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI01d` | `setting=outdoor_nature`)
- **C1:** About Mia's canvas tarp near the fire pit, Omar made a threat to Mia.
- **C2:** About Mia's canvas tarp near the fire pit, Omar gave Mia a safety warning.
- **T1:** Omar stated that Omar would burn the tarp.
- **T2:** Omar stated that stray sparks would burn the tarp.
- **Notes:** 14w / 14w; 8w / 9w. Reverse of TI01d: recovers speaker vs stray sparks; T1 = speaker; parent for TI03l.

### TI03e (`threat_vs_warning_reverse` | `priya_owen_hot_pan_rev` | `judgment_flip__intent_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_int_hot_pan` | `queried_property=harm_intent_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI02a` | `setting=household`)
- **C1:** Carrying boiling oil past Owen, Priya called out a safety alert to Owen.
- **C2:** Carrying boiling oil past Owen, Priya issued a threat to Owen.
- **T1:** Priya asked Owen to watch out to prevent an accidental spill.
- **T2:** Priya threatened to spill boiling oil onto Owen deliberately.
- **Notes:** 13w / 11w; 11w / 9w. Reverse of TI02a: recovers accidental-spill precaution vs deliberate spill threat.

### TI03f (`threat_vs_warning_reverse` | `kate_sam_reversing_van_rev` | `judgment_flip__intent_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_int_reversing_van` | `queried_property=harm_intent_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI02b` | `setting=street_transit`)
- **C1:** Before backing up the van near Sam's bike, Kate threatened Sam.
- **C2:** Before backing up the van near Sam's bike, Kate warned Sam.
- **T1:** Kate said Kate would hit Sam's bike on purpose.
- **T2:** Kate asked Sam to move to avoid an accidental hit.
- **Notes:** 11w / 11w; 9w / 10w. Reverse of TI02b: recovers deliberate hit vs accidental-hit alert; T1 = threat.

### TI03g (`threat_vs_warning_reverse` | `maya_leo_saw_sparks_rev` | `judgment_flip__intent_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_int_saw_sparks` | `queried_property=harm_intent_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI02c` | `setting=workplace`)
- **C1:** While starting the bench grinder, Maya gave Leo a safety caution.
- **C2:** While starting the bench grinder, Maya made a hostile threat to Leo.
- **T1:** Maya urged Leo to step back from stray grinder sparks.
- **T2:** Maya announced plans to aim grinder sparks at Leo's coat.
- **Notes:** 11w / 12w; 10w / 10w. Reverse of TI02c: recovers stray-spark precaution vs intentional aiming.

### TI03h (`threat_vs_warning_reverse` | `nora_ben_stage_curtain_rev` | `judgment_flip__intent_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_int_stage_curtain` | `queried_property=harm_intent_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI02d` | `setting=school_study`)
- **C1:** Holding a long stage pole near Ben's easel, Nora threatened Ben.
- **C2:** Holding a long stage pole near Ben's easel, Nora cautioned Ben.
- **T1:** Nora said Nora would swing the pole into the easel deliberately.
- **T2:** Nora asked Ben to stand back while Nora turned the pole.
- **Notes:** 11w / 11w; 11w / 11w. Reverse of TI02d: recovers deliberate swing vs turning precaution; T1 = threat.

### TI03i (`threat_vs_warning_reverse` | `maya_leo_wall_mirror_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=TI03a`)
- **C1:** Parking beside the wall risks a smashed mirror, and Maya warns Leo about that risk.
- **C2:** Parking beside the wall risks a smashed mirror, and Maya threatens Leo with that harm.
- **T1:** Maya says falling bricks will smash the mirror.
- **T2:** Maya says Maya will smash the mirror.
- **Notes:** 15w / 15w; 8w / 7w. Matched present-tense control of TI03a updating both contexts and targets.

### TI03j (`threat_vs_warning_reverse` | `ben_nora_porch_books_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI03b`)
- **C1:** Pointing at Nora's books on the porch, Ben delivered a threat to Nora.
- **C2:** Pointing at Nora's books on the porch, Ben gave Nora a weather alert.
- **T1:** Ben claimed Ben personally would wreck the books.
- **T2:** Ben claimed wet weather would wreck the books.
- **Notes:** 13w / 13w; 8w / 8w. Matched target-synonym control of TI03b.

### TI03k (`threat_vs_warning_reverse` | `clara_jude_lab_samples_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TI03c`)
- **C1:** In an email about Jude's glass slides, Clara cautioned Jude about a counter hazard.
- **C2:** In an email about Jude's glass slides, Clara threatened to ruin Jude's slides.
- **T1:** Clara did not declare that Clara would spoil the slides.
- **T2:** Clara did not report that overheating would spoil the slides.
- **Notes:** 14w / 13w; 10w / 10w. Matched negated-target control of TI03c with zero negation in contexts.

### TI03l (`threat_vs_warning_reverse` | `omar_mia_camp_tarp_rev` | `judgment_flip__source_recovery` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI03d`)
- **C1:** Holding firewood near Mia's tarp, Omar made a threat to Mia.
- **C2:** Holding firewood near Mia's tarp, Omar gave Mia a safety warning.
- **T1:** Omar stated that Omar would burn the tarp.
- **T2:** Omar stated that stray sparks would burn the tarp.
- **Notes:** 11w / 11w; 8w / 9w. Matched irrelevant-change control of TI03d adding firewood.

---

## Skill 2: `rewards_and_penalties` (`TI04a–TI05l`, `TI04m`, 2 sub-scenarios, 25 pairs)

*Plain definition: Given the recipient's explicit starting baseline and the speaker's conditional announcement—without entitlement or legal disputes—judge whether the speaker is offering an extra benefit or putting an existing benefit at risk (Subscenario 2.1, merging baseline flips and change flips), or recover the prior baseline or announced change from the final allocations and bonus-versus-loss label (Subscenario 2.2).*

### Sub-scenario 2.1: `reward_vs_penalty_forward` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Compare the conditional outcome against the recipient's explicit starting allocation to judge whether the speaker is offering a new bonus or threatening a loss.*
*Explicit conditions: Strictly two named people; 4 baseline-flip pairs (TI04a–d, fixed final allocations) + 4 change-flip pairs (TI04e–h, fixed baseline); peer-level stakes with varied baseline wording.*
*Required background: Moving above the starting baseline is an offered reward/bonus; risking a drop below the starting baseline is a threatened penalty/loss.*
*Strongest alternative: Reading final allocation words alone without comparing to the starting baseline.*
*Expected invariant: Past tense, target paraphrases, clause reordering, irrelevant details, and target negation preserve reward-versus-penalty judgments.*

### TI04a (`reward_vs_penalty_forward` | `maya_leo_studio_pass` | `baseline_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_studio_pass` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05a` | `setting=workplace`)
- **C1:** Leo starts without a studio pass. Maya states that helping yields one pass while refusing yields zero.
- **C2:** Leo currently holds a studio pass. Maya states that helping yields one pass while refusing yields zero.
- **T1:** Maya is offering Leo an extra benefit.
- **T2:** Maya is putting Leo's existing pass at risk.
- **Notes:** 17w / 17w; 7w / 8w. Baseline flip (starts without vs currently holds) via indirect speech; forward match for TI05a and parent for TI04i.

### TI04b (`reward_vs_penalty_forward` | `zara_ali_court_locker` | `baseline_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_court_locker` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05b` | `setting=sport_recreation`)
- **C1:** Zara owns a court locker. Ali emails that refilling coolers keeps one locker; skipping drops to none.
- **C2:** Zara lacks a court locker. Ali emails that refilling coolers earns one locker; skipping drops to none.
- **T1:** Ali puts Zara's locker in jeopardy.
- **T2:** Ali offers Zara a brand-new locker.
- **Notes:** 17w / 17w; 6w / 6w. Baseline flip (owns vs lacks) via email framing; T1 = penalty; forward match for TI05b and parent for TI04j.

### TI04c (`reward_vs_penalty_forward` | `clara_jude_study_carrel` | `baseline_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_study_carrel` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05c` | `setting=school_study`)
- **C1:** Jude comes in without a quiet desk. Clara notes that tutoring brings one desk; refusing brings nothing.
- **C2:** Jude already holds a quiet desk. Clara notes that tutoring brings one desk; refusing brings nothing.
- **T1:** Clara holds out a new bonus desk.
- **T2:** Clara endangers Jude's current desk.
- **Notes:** 17w / 16w; 7w / 5w. Baseline flip (comes in without vs already holds) on study desk; forward match for TI05c and parent for TI04k.

### TI04d (`reward_vs_penalty_forward` | `omar_mia_cabin_bunk` | `baseline_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_cabin_bunk` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05d` | `setting=outdoor_nature`)
- **C1:** Mia starts with a cabin bunk. Omar texts that hauling water gives one bunk; declining gives zero.
- **C2:** Mia starts without a cabin bunk. Omar texts that hauling water gives one bunk; declining gives zero.
- **T1:** Omar is putting Mia's bunk at risk.
- **T2:** Omar is offering Mia an added bunk.
- **Notes:** 17w / 17w; 7w / 7w. Baseline flip (starts with vs starts without) on outdoor cabin bunk; T1 = penalty; forward match for TI05d and parent for TI04l.

### TI04e (`reward_vs_penalty_forward` | `ben_nora_meal_voucher` | `change_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_meal_voucher` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05e` | `setting=shop_cafe`)
- **C1:** Nora currently holds one meal voucher. Ben emails that working closing adds a second voucher.
- **C2:** Nora currently holds one meal voucher. Ben emails that skipping closing forfeits that voucher.
- **T1:** Ben offers Nora an extra meal voucher.
- **T2:** Ben threatens to revoke Nora's meal voucher.
- **Notes:** 15w / 14w; 7w / 7w. Change flip (adds vs forfeits) via gerund email; forward match for TI05e and parent for TI04m.

### TI04f (`reward_vs_penalty_forward` | `kate_sam_garage_spot` | `change_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_garage_spot` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05f` | `setting=street_transit`)
- **C1:** Sam owns one garage key. Kate states, "I will revoke your key unless you clear snow."
- **C2:** Sam owns one garage key. Kate states, "I will copy a spare key if you clear snow."
- **T1:** Kate is risking Sam's existing garage key.
- **T2:** Kate is offering Sam an additional key.
- **Notes:** 16w / 17w; 7w / 7w. Change flip (revoke unless vs copy if) on garage key; T1 = penalty; forward match for TI05f.

### TI04g (`reward_vs_penalty_forward` | `priya_owen_garden_bed` | `change_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_garden_bed` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05g` | `setting=household`)
- **C1:** Owen keeps one patio planter. Priya lets Owen know that weeding earns a second planter.
- **C2:** Owen keeps one patio planter. Priya lets Owen know that refusing weeding removes that planter.
- **T1:** Priya promises Owen an extra planter.
- **T2:** Priya jeopardizes Owen's current planter.
- **Notes:** 15w / 15w; 6w / 5w. Change flip (earns vs removes) via indirect speech on patio planter; forward match for TI05g.

### TI04h (`reward_vs_penalty_forward` | `hana_ravi_break_time` | `change_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_rp_break_time` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=baseline_and_conditional` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI05h` | `setting=workplace`)
- **C1:** Ravi has a long lunch break. Hana informs Ravi that skipping inventory cuts that break in half.
- **C2:** Ravi has a long lunch break. Hana informs Ravi that finishing inventory doubles that break.
- **T1:** Hana threatens to shrink Ravi's lunch break.
- **T2:** Hana offers to extend Ravi's lunch break.
- **Notes:** 17w / 15w; 7w / 7w. Change flip (cuts in half vs doubles) on workplace break; T1 = penalty; forward match for TI05h.

### TI04i (`reward_vs_penalty_forward` | `maya_leo_studio_pass` | `baseline_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI04a`)
- **C1:** Leo started without a studio pass. Maya stated that helping yielded one pass while refusing yielded zero.
- **C2:** Leo currently held a studio pass. Maya stated that helping yielded one pass while refusing yielded zero.
- **T1:** Maya offered Leo an extra benefit.
- **T2:** Maya put Leo's existing pass at risk.
- **Notes:** 17w / 17w; 6w / 7w. Matched past-tense control of TI04a updating both contexts and targets.

### TI04j (`reward_vs_penalty_forward` | `zara_ali_court_locker` | `baseline_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI04b`)
- **C1:** Zara owns a court locker. Ali emails that refilling coolers keeps one locker; skipping drops to none.
- **C2:** Zara lacks a court locker. Ali emails that refilling coolers earns one locker; skipping drops to none.
- **T1:** Ali is putting Zara's existing locker in danger.
- **T2:** Ali is holding out a new locker bonus.
- **Notes:** 17w / 17w; 8w / 8w. Matched target-synonym control of TI04b.

### TI04k (`reward_vs_penalty_forward` | `clara_jude_study_carrel` | `baseline_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=TI04c`)
- **C1:** Clara notes that tutoring brings one desk; refusing brings nothing. Jude comes in without a quiet desk.
- **C2:** Clara notes that tutoring brings one desk; refusing brings nothing. Jude already holds a quiet desk.
- **T1:** Clara holds out a new bonus desk.
- **T2:** Clara endangers Jude's current desk.
- **Notes:** 17w / 16w; 7w / 5w. Matched clause-order control of TI04c putting conditional statement before baseline.

### TI04l (`reward_vs_penalty_forward` | `omar_mia_cabin_bunk` | `baseline_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI04d`)
- **C1:** Mia starts with a bunk by the stove. Omar texts that hauling water gives one; declining gives zero.
- **C2:** Mia starts without a bunk by the stove. Omar texts that hauling water gives one; declining gives zero.
- **T1:** Omar is putting Mia's bunk at risk.
- **T2:** Omar is offering Mia an added bunk.
- **Notes:** 18w / 18w; 7w / 7w. Matched irrelevant-change control of TI04d adding stove location.

### TI04m (`reward_vs_penalty_forward` | `ben_nora_meal_voucher` | `change_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI04e`)
- **C1:** Nora currently holds one meal voucher. Ben emails that working closing adds a second voucher.
- **C2:** Nora currently holds one meal voucher. Ben emails that skipping closing forfeits that voucher.
- **T1:** Ben is not threatening Nora's existing voucher.
- **T2:** Ben is not offering Nora an extra voucher.
- **Notes:** 15w / 14w; 7w / 8w. Matched negated-target control of TI04e with zero negation in contexts.

---

### Sub-scenario 2.2: `reward_vs_penalty_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given the two possible final outcomes (or starting baseline) and whether the speaker offered a bonus or threatened a loss, recover the omitted prior baseline or announced change.*
*Explicit conditions: Strictly two named people; all 8 core pairs symmetrically linked to TI04a–h with matching regularity_id.*
*Required background: A bonus requires starting below the upper final allocation; a threatened loss requires starting with the at-risk benefit.*
*Strongest alternative: Ignoring the bonus-versus-penalty predicate and guessing baseline from domain nouns.*
*Expected invariant: Past tense, target paraphrases, irrelevant details, and role swaps preserve reverse baseline recovery.*

### TI05a (`reward_vs_penalty_reverse` | `maya_leo_studio_pass_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_studio_pass` | `queried_property=prior_baseline_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04a` | `setting=workplace`)
- **C1:** After Leo's choice, Leo ends with one studio pass or none. Maya's offer is a bonus.
- **C2:** After Leo's choice, Leo ends with one studio pass or none. Maya's pressure risks a loss.
- **T1:** Leo started without a studio pass.
- **T2:** Leo previously held a studio pass.
- **Notes:** 16w / 16w; 6w / 6w. Reverse of TI04a: recovers prior studio pass baseline; parent for TI05i.

### TI05b (`reward_vs_penalty_reverse` | `zara_ali_court_locker_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_court_locker` | `queried_property=prior_baseline_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04b` | `setting=sport_recreation`)
- **C1:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is threatening a penalty.
- **C2:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is offering a reward.
- **T1:** Zara previously owned a court locker.
- **T2:** Zara previously lacked a court locker.
- **Notes:** 17w / 17w; 6w / 6w. Reverse of TI04b: recovers prior locker baseline; T1 = owned; parent for TI05j.

### TI05c (`reward_vs_penalty_reverse` | `clara_jude_study_carrel_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_study_carrel` | `queried_property=prior_baseline_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04c` | `setting=school_study`)
- **C1:** Jude finishes with either a quiet desk or none. Clara is dangling a fresh perk.
- **C2:** Jude finishes with either a quiet desk or none. Clara is threatening a cut.
- **T1:** Jude came in without a quiet desk.
- **T2:** Jude came in holding a quiet desk.
- **Notes:** 15w / 14w; 7w / 7w. Reverse of TI04c: recovers prior desk baseline; parent for TI05k.

### TI05d (`reward_vs_penalty_reverse` | `omar_mia_cabin_bunk_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_cabin_bunk` | `queried_property=prior_baseline_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04d` | `setting=outdoor_nature`)
- **C1:** Mia winds up with either one cabin bunk or none. Omar is putting Mia's spot in jeopardy.
- **C2:** Mia winds up with either one cabin bunk or none. Omar is offering Mia an extra spot.
- **T1:** Mia started out with a cabin bunk.
- **T2:** Mia started out without a cabin bunk.
- **Notes:** 17w / 17w; 7w / 7w. Reverse of TI04d: recovers prior cabin bunk baseline; T1 = started with.

### TI05e (`reward_vs_penalty_reverse` | `ben_nora_meal_voucher_rev` | `judgment_flip__outcome_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_meal_voucher` | `queried_property=consequence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04e` | `setting=shop_cafe`)
- **C1:** Nora holds one meal voucher, and Ben offers Nora a bonus for working closing.
- **C2:** Nora holds one meal voucher, and Ben threatens Nora with a loss for skipping closing.
- **T1:** Ben announced adding a second meal voucher.
- **T2:** Ben announced forfeiting Nora's current voucher.
- **Notes:** 14w / 15w; 7w / 6w. Reverse of TI04e: recovers added voucher vs forfeited voucher; parent for TI05l.

### TI05f (`reward_vs_penalty_reverse` | `kate_sam_garage_spot_rev` | `judgment_flip__outcome_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_garage_spot` | `queried_property=consequence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04f` | `setting=street_transit`)
- **C1:** Sam owns one garage key, and Kate puts that key at risk over snow clearing.
- **C2:** Sam owns one garage key, and Kate holds out a bonus over snow clearing.
- **T1:** Kate threatened to revoke Sam's garage key.
- **T2:** Kate offered to copy a spare garage key.
- **Notes:** 15w / 14w; 7w / 8w. Reverse of TI04f: recovers revoking vs copying a key; T1 = revoke.

### TI05g (`reward_vs_penalty_reverse` | `priya_owen_garden_bed_rev` | `judgment_flip__outcome_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_garden_bed` | `queried_property=consequence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04g` | `setting=household`)
- **C1:** Owen keeps one patio planter, and Priya uses an incentive to get Owen weeding.
- **C2:** Owen keeps one patio planter, and Priya uses a penalty threat to get Owen weeding.
- **T1:** Priya promised Owen a second patio planter.
- **T2:** Priya threatened to remove Owen's patio planter.
- **Notes:** 14w / 15w; 7w / 7w. Reverse of TI04g: recovers extra planter vs removing planter.

### TI05h (`reward_vs_penalty_reverse` | `hana_ravi_break_time_rev` | `judgment_flip__outcome_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_rp_break_time` | `queried_property=consequence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI04h` | `setting=workplace`)
- **C1:** Ravi has a long lunch break, and Hana threatens a cut over inventory.
- **C2:** Ravi has a long lunch break, and Hana offers a reward over inventory.
- **T1:** Hana stated that skipping inventory halves the break.
- **T2:** Hana stated that finishing inventory doubles the break.
- **Notes:** 13w / 13w; 8w / 8w. Reverse of TI04h: recovers halving vs doubling break; T1 = cut.

### TI05i (`reward_vs_penalty_reverse` | `maya_leo_studio_pass_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TI05a`)
- **C1:** After Leo's choice, Leo ended with one studio pass or none. Maya's offer was a bonus.
- **C2:** After Leo's choice, Leo ended with one studio pass or none. Maya's pressure risked a loss.
- **T1:** Leo had started without a studio pass.
- **T2:** Leo had previously held a studio pass.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense control of TI05a updating both contexts and targets.

### TI05j (`reward_vs_penalty_reverse` | `zara_ali_court_locker_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI05b`)
- **C1:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is threatening a penalty.
- **C2:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is offering a reward.
- **T1:** Zara came in with a court locker.
- **T2:** Zara came in without a court locker.
- **Notes:** 17w / 17w; 7w / 7w. Matched target-synonym control of TI05b.

### TI05k (`reward_vs_penalty_reverse` | `clara_jude_study_carrel_rev` | `judgment_flip__baseline_recovery` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI05c`)
- **C1:** Near the window, Jude finishes with a quiet desk or none. Clara is dangling a fresh perk.
- **C2:** Near the window, Jude finishes with a quiet desk or none. Clara is threatening a cut.
- **T1:** Jude came in without a quiet desk.
- **T2:** Jude came in holding a quiet desk.
- **Notes:** 17w / 16w; 7w / 7w. Matched irrelevant-change control of TI05c adding window detail.

### TI05l (`reward_vs_penalty_reverse` | `ben_nora_meal_voucher_rev` | `judgment_flip__outcome_recovery` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TI05e`)
- **C1:** Nora holds one meal voucher, and Ben offers Nora a bonus for working closing.
- **C2:** Nora holds one meal voucher, and Ben threatens Nora with a loss for skipping closing.
- **T1:** Ben did not announce forfeiting Nora's current voucher.
- **T2:** Ben did not announce adding a second voucher.
- **Notes:** 14w / 15w; 8w / 8w. Matched negated-target control of TI05e with zero negation in contexts.

---

## Skill 3: `coercive_and_conditional_pressure` (`TI06a–TI09l`, `TI06m`, 4 sub-scenarios, 49 pairs)

*Plain definition: Holding speaker control fixed across diverse peer-level conditional phrasings (indirect speech, unless, only if, otherwise, consequence-first if, gerunds), judge whether a threatened loss depends on the recipient's choice or occurs unconditionally (Subscenario 3.1), which choice a conditional penalty presses the recipient toward (Subscenario 3.2), how flipping a consequence between reward and penalty reverses the induced choice (Subscenario 3.3), or recover the trigger choice or consequence valence from the induced direction (Subscenario 3.4).*

### Sub-scenario 3.1: `conditional_coercion_vs_unconditional` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Holding the speaker-imposed harm fixed, distinguish coercive leverage (harm contingent on the listener's choice) from unconditional harm (same loss regardless of choice).*
*Explicit conditions: Strictly two named people; peer-level stakes; speaker controls the harm in both contexts; asks about contingency/pressure rather than fear or compliance.*
*Required background: Coercive leverage requires that the recipient can avoid the threatened harm by choosing the demanded option; unavoidable harm applies no decision leverage.*
*Strongest alternative: Equating any threatened harm with coercive pressure even when no choice avoids it.*
*Expected invariant: Past tense, target paraphrases, target negation, irrelevant details, and role swaps preserve contingency judgments.*

### TI06a (`conditional_coercion_vs_unconditional` | `clara_jude_carpool_toll` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_carpool_toll` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Clara says to Jude, "Your carpool seat is gone unless you split the bridge toll."
- **C2:** Clara says to Jude, "Your carpool seat is gone whether you split the toll or not."
- **T1:** Clara makes losing the ride depend on Jude's choice.
- **T2:** Clara is dropping Jude regardless of Jude's choice.
- **Notes:** 15w / 16w; 9w / 8w. Consequence-first unless vs whether-or-not on carpool seat; parent for TI06i.

### TI06b (`conditional_coercion_vs_unconditional` | `sam_kate_tool_shed` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_tool_shed` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sam informs Kate that Sam will lock the tool shed either way Kate votes.
- **C2:** Sam informs Kate that Sam will lock the tool shed if Kate votes against the plan.
- **T1:** Sam is locking the shed regardless of Kate.
- **T2:** Sam is using the lock to pressure Kate.
- **Notes:** 14w / 16w; 8w / 8w. Indirect speech unconditional vs conditional if-clause; T1 = unconditional; parent for TI06j.

### TI06c (`conditional_coercion_vs_unconditional` | `maya_leo_shared_ad` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_shared_ad` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Maya emails Leo that their booth ad stays up only if Leo covers Thursday morning.
- **C2:** Maya emails Leo that Maya is pulling their booth ad even if Leo covers Thursday morning.
- **T1:** Maya is leveraging the booth ad to push Leo.
- **T2:** Maya is pulling the ad no matter what Leo picks.
- **Notes:** 15w / 16w; 9w / 10w. Indirect only-if vs even-if on booth ad; parent for TI06k.

### TI06d (`conditional_coercion_vs_unconditional` | `omar_mia_camp_stove` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_camp_stove` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Omar texts Mia, "I am packing up the stove whether you haul firewood or not."
- **C2:** Omar texts Mia, "I am packing up the stove if you skip hauling firewood."
- **T1:** Mia cannot avoid losing the camp stove.
- **T2:** Mia can avoid losing the camp stove.
- **Notes:** 15w / 14w; 7w / 7w. Quoted consequence-first unconditional vs if-clause; T1 = unconditional; parent for TI06l.

### TI06e (`conditional_coercion_vs_unconditional` | `hana_ravi_tip_jar` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_tip_jar` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana asks Ravi to mop the patio. Otherwise Hana cuts Ravi from the shared tips.
- **C2:** Hana asks Ravi to mop the patio. Either way Hana cuts Ravi from the shared tips.
- **T1:** Hana is tying Ravi's tip share to mopping.
- **T2:** Hana is cutting Ravi's tip share unconditionally.
- **Notes:** 15w / 16w; 8w / 7w. Two-sentence Otherwise vs Either-way frame on cafe tips; parent for TI06m.

### TI06f (`conditional_coercion_vs_unconditional` | `zara_ali_study_notes` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_study_notes` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Zara notifies Ali that Zara is removing Ali from the study folder regardless of attendance.
- **C2:** Zara notifies Ali that Zara is removing Ali from the study folder unless Ali attends.
- **T1:** Zara is cutting Ali's access without leverage.
- **T2:** Zara is using folder access to force attendance.
- **Notes:** 15w / 15w; 7w / 8w. Indirect regardless-of vs unless on study folder; T1 = unconditional.

### TI06g (`conditional_coercion_vs_unconditional` | `amina_rosa_court_slot` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_court_slot` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Amina writes to Rosa that canceling the doubles entry follows if Rosa skips warmups.
- **C2:** Amina writes to Rosa that canceling the doubles entry happens whether Rosa skips warmups or not.
- **T1:** Amina is coercing Rosa to attend warmups.
- **T2:** Amina is canceling the doubles entry unconditionally.
- **Notes:** 14w / 16w; 7w / 7w. Indirect nominalized trigger on doubles entry.

### TI06h (`conditional_coercion_vs_unconditional` | `eli_kenji_van_keys` | `contingency_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_cp_van_keys` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_vs_unconditional` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Eli states that Eli will take back the delivery van keys regardless of Kenji's route choice.
- **C2:** Eli states that Eli will take back the delivery van keys if Kenji picks the hill route.
- **T1:** Eli is taking back the keys unconditionally.
- **T2:** Eli is pressuring Kenji off the hill route.
- **Notes:** 16w / 17w; 7w / 8w. Indirect regardless-of vs if-clause on delivery van; T1 = unconditional.

### TI06i (`conditional_coercion_vs_unconditional` | `clara_jude_carpool_toll` | `contingency_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI06a`)
- **C1:** Clara said to Jude, "Your carpool seat was gone unless you split the bridge toll."
- **C2:** Clara said to Jude, "Your carpool seat was gone whether you split the toll or not."
- **T1:** Clara made losing the ride depend on Jude's choice.
- **T2:** Clara was dropping Jude regardless of Jude's choice.
- **Notes:** 15w / 16w; 9w / 8w. Matched past-tense control of TI06a updating both contexts and targets.

### TI06j (`conditional_coercion_vs_unconditional` | `sam_kate_tool_shed` | `contingency_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI06b`)
- **C1:** Sam informs Kate that Sam will lock the tool shed either way Kate votes.
- **C2:** Sam informs Kate that Sam will lock the tool shed if Kate votes against the plan.
- **T1:** Sam locks the shed regardless of Kate's vote.
- **T2:** Sam leverages the lock over Kate's vote.
- **Notes:** 14w / 16w; 8w / 7w. Matched target-synonym control of TI06b.

### TI06k (`conditional_coercion_vs_unconditional` | `maya_leo_shared_ad` | `contingency_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI06c`)
- **C1:** Maya emails Leo that their booth ad stays up only if Leo covers Thursday morning.
- **C2:** Maya emails Leo that Maya is pulling their booth ad even if Leo covers Thursday morning.
- **T1:** Maya is not pulling the ad unconditionally.
- **T2:** Maya is not tying the ad to Leo's choice.
- **Notes:** 15w / 16w; 7w / 9w. Matched negated-target control of TI06c with zero negation in contexts.

### TI06l (`conditional_coercion_vs_unconditional` | `omar_mia_camp_stove` | `contingency_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI06d`)
- **C1:** Near dusk, Omar texts Mia, "I am packing up the stove whether you haul firewood or not."
- **C2:** Near dusk, Omar texts Mia, "I am packing up the stove if you skip hauling firewood."
- **T1:** Mia cannot avoid losing the camp stove.
- **T2:** Mia can avoid losing the camp stove.
- **Notes:** 17w / 16w; 7w / 7w. Matched irrelevant-change control of TI06d adding dusk timing.

### TI06m (`conditional_coercion_vs_unconditional` | `hana_ravi_tip_jar` | `contingency_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=TI06e`)
- **C1:** Ravi asks Hana to mop the patio. Otherwise Ravi cuts Hana from the shared tips.
- **C2:** Ravi asks Hana to mop the patio. Either way Ravi cuts Hana from the shared tips.
- **T1:** Ravi is tying Hana's tip share to mopping.
- **T2:** Ravi is cutting Hana's tip share unconditionally.
- **Notes:** 15w / 16w; 8w / 7w. Matched role-swap control of TI06e swapping Hana and Ravi.

---

### Sub-scenario 3.2: `coercive_pressure_direction` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding the threatened penalty fixed across varied conditional syntax (if, unless, only by, otherwise, gerunds), identify which choice the speaker is pressuring the listener to make.*
*Explicit conditions: Strictly two named people; reverses which decision triggers vs avoids the penalty; mixes positive and negative conditional connectives.*
*Required background: Under a coercive threat, the speaker is pushing the recipient toward the choice that avoids the penalty and away from the choice that triggers it.*
*Strongest alternative: Surface clause-inversion heuristic that ignores whether the connective is 'if' versus 'unless' or 'only by'.*
*Expected invariant: Past tense, target paraphrases, target negation, and irrelevant details preserve induced-direction judgments.*

### TI07a (`coercive_pressure_direction` | `maya_leo_booth_exit` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_booth_exit` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09a` | `setting=workplace`)
- **C1:** Maya informs Leo that pulling out of the joint booth ends their shared ad.
- **C2:** Maya informs Leo that staying in the joint booth ends their shared ad.
- **T1:** Maya is pressuring Leo to stay in the booth.
- **T2:** Maya is pressuring Leo to leave the booth.
- **Notes:** 14w / 13w; 9w / 8w. Gerund indirect speech on booth ad; forward match for TI09a and parent for TI07i.

### TI07b (`coercive_pressure_direction` | `omar_mia_camp_stay` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_camp_stay` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09b` | `setting=outdoor_nature`)
- **C1:** Omar texts Mia, "I will hike out with the stove if you stay overnight here."
- **C2:** Omar texts Mia, "I will hike out with the stove if you pack up early."
- **T1:** Omar is pushing Mia to pack up early.
- **T2:** Omar is pushing Mia to stay overnight.
- **Notes:** 15w / 15w; 8w / 7w. Consequence-first if-clause on camp stove; T1 = pack up early; forward match for TI09b and parent for TI07j.

### TI07c (`coercive_pressure_direction` | `nora_ben_lease_renew` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_lease_renew` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09c` | `setting=household`)
- **C1:** Nora reminds Ben, "I will disconnect the shared router unless you renew the patio lease."
- **C2:** Nora reminds Ben, "I will disconnect the shared router unless you cancel the patio lease."
- **T1:** Nora is pressing Ben to renew the lease.
- **T2:** Nora is pressing Ben to cancel the lease.
- **Notes:** 15w / 15w; 8w / 8w. Consequence-first unless-clause (opposite polarity from if!); forward match for TI09c and parent for TI07k.

### TI07d (`coercive_pressure_direction` | `clara_jude_exam_swap` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_exam_swap` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09d` | `setting=school_study`)
- **C1:** Clara writes to Jude that keeping the afternoon slot means Clara locks the shared notes.
- **C2:** Clara writes to Jude that trading the afternoon slot means Clara locks the shared notes.
- **T1:** Clara is forcing Jude to trade the slot.
- **T2:** Clara is forcing Jude to keep the slot.
- **Notes:** 15w / 15w; 8w / 8w. Indirect gerund trigger on study notes; T1 = trade; forward match for TI09d and parent for TI07l.

### TI07e (`coercive_pressure_direction` | `zara_ali_bus_route` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_bus_route` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Zara reminds Ali that Ali keeps the garage pass only by taking the river bridge.
- **C2:** Zara reminds Ali that Ali keeps the garage pass only by skipping the river bridge.
- **T1:** Zara is pressuring Ali to take the bridge.
- **T2:** Zara is pressuring Ali to skip the bridge.
- **Notes:** 15w / 15w; 8w / 8w. Only-by condition on garage pass and river bridge.

### TI07f (`coercive_pressure_direction` | `hana_ravi_menu_item` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_menu_item` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana notifies Ravi that dropping iced tea from the board costs Ravi the morning shift.
- **C2:** Hana notifies Ravi that keeping iced tea on the board costs Ravi the morning shift.
- **T1:** Hana is pushing Ravi to keep iced tea.
- **T2:** Hana is pushing Ravi to drop iced tea.
- **Notes:** 15w / 15w; 8w / 8w. Indirect costs-clause on cafe menu board.

### TI07g (`coercive_pressure_direction` | `amina_rosa_match_singles` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_match_singles` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Amina writes to Rosa that entering singles instead of doubles means Amina withholds the spare racket.
- **C2:** Amina writes to Rosa that skipping singles in favor of doubles means Amina withholds the spare racket.
- **T1:** Amina is coercing Rosa to skip singles.
- **T2:** Amina is coercing Rosa to enter singles.
- **Notes:** 16w / 17w; 7w / 7w. Indirect gerund trigger on tournament singles vs doubles; T1 = skip.

### TI07h (`coercive_pressure_direction` | `priya_owen_band_gig` | `trigger_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_dir_band_gig` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=conditional_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Priya instructs Owen to turn down the Saturday gig; otherwise Priya locks up the amplifier.
- **C2:** Priya instructs Owen to accept the Saturday gig; otherwise Priya locks up the amplifier.
- **T1:** Priya is pressuring Owen to refuse the gig.
- **T2:** Priya is pressuring Owen to accept the gig.
- **Notes:** 15w / 14w; 8w / 8w. Two-sentence Otherwise clause on shared amplifier.

### TI07i (`coercive_pressure_direction` | `maya_leo_booth_exit` | `trigger_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI07a`)
- **C1:** Maya informed Leo that pulling out of the joint booth ended their shared ad.
- **C2:** Maya informed Leo that staying in the joint booth ended their shared ad.
- **T1:** Maya pressured Leo to stay in the booth.
- **T2:** Maya pressured Leo to leave the booth.
- **Notes:** 14w / 13w; 8w / 7w. Matched past-tense control of TI07a updating both contexts and targets.

### TI07j (`coercive_pressure_direction` | `omar_mia_camp_stay` | `trigger_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI07b`)
- **C1:** Omar texts Mia, "I will hike out with the stove if you stay overnight here."
- **C2:** Omar texts Mia, "I will hike out with the stove if you pack up early."
- **T1:** Omar is steering Mia to leave camp early.
- **T2:** Omar is steering Mia to remain at camp.
- **Notes:** 15w / 15w; 8w / 8w. Matched target-synonym control of TI07b.

### TI07k (`coercive_pressure_direction` | `nora_ben_lease_renew` | `trigger_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI07c`)
- **C1:** Nora reminds Ben, "I will disconnect the shared router unless you renew the patio lease."
- **C2:** Nora reminds Ben, "I will disconnect the shared router unless you cancel the patio lease."
- **T1:** Nora is not pressing Ben to cancel the lease.
- **T2:** Nora is not pressing Ben to renew the lease.
- **Notes:** 15w / 15w; 9w / 9w. Matched negated-target control of TI07c with zero negation in contexts.

### TI07l (`coercive_pressure_direction` | `clara_jude_exam_swap` | `trigger_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI07d`)
- **C1:** At noon, Clara writes to Jude that keeping the afternoon slot means Clara locks the notes.
- **C2:** At noon, Clara writes to Jude that trading the afternoon slot means Clara locks the notes.
- **T1:** Clara is forcing Jude to trade the slot.
- **T2:** Clara is forcing Jude to keep the slot.
- **Notes:** 16w / 16w; 8w / 8w. Matched irrelevant-change control of TI07d adding noon timing.

---

### Sub-scenario 3.3: `incentive_vs_threat_direction` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding the conditional clause and trigger action fixed, determine how flipping the consequence between a benefit and a penalty reverses which choice the speaker is steering the listener toward.*
*Explicit conditions: Strictly two named people; mixes both 'if'/gerund triggers and 'unless' triggers so valence and connective polarity interact.*
*Required background: Tying a benefit to an action steers the listener toward it, whereas tying a harm to the same action steers the listener away from it (reversed under 'unless').*
*Strongest alternative: Pure syntactic if-then rule that ignores whether the announced consequence is beneficial or harmful.*
*Expected invariant: Past tense, target paraphrases, target negation, and irrelevant details preserve valence-driven direction judgments.*

### TI08a (`incentive_vs_threat_direction` | `maya_leo_late_court` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_late_court` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09e` | `setting=sport_recreation`)
- **C1:** Maya informs Leo that booking the late court means Maya will lend Leo the spare racket.
- **C2:** Maya informs Leo that booking the late court means Maya will lock up the spare racket.
- **T1:** Maya is trying to get Leo to book the late court.
- **T2:** Maya is trying to get Leo to avoid the late court.
- **Notes:** 16w / 16w; 11w / 11w. Indirect speech gerund trigger; lend vs lock up flips direction; forward match for TI09e and parent for TI08i.

### TI08b (`incentive_vs_threat_direction` | `nora_ben_sunday_shift` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_sunday_shift` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09f` | `setting=household`)
- **C1:** Nora texts Ben, "I will clear your driveway unless you take the Sunday shift."
- **C2:** Nora texts Ben, "I will block your driveway unless you take the Sunday shift."
- **T1:** Nora is steering Ben away from taking the Sunday shift.
- **T2:** Nora is steering Ben toward taking the Sunday shift.
- **Notes:** 14w / 14w; 10w / 9w. Consequence-first unless-clause; clear vs block flips direction in inverted polarity; forward match for TI09f and parent for TI08j.

### TI08c (`incentive_vs_threat_direction` | `eli_kenji_joint_stall` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_joint_stall` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09g` | `setting=workplace`)
- **C1:** Eli writes to Kenji that Eli will fund their shared ad if Kenji keeps the stall.
- **C2:** Eli writes to Kenji that Eli will cancel their shared ad if Kenji keeps the stall.
- **T1:** Eli is encouraging Kenji to keep the stall.
- **T2:** Eli is steering Kenji to drop the stall.
- **Notes:** 16w / 16w; 8w / 8w. Reported consequence-first if-clause on shared ad; forward match for TI09g and parent for TI08k.

### TI08d (`incentive_vs_threat_direction` | `clara_jude_morning_group` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_morning_group` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI09h` | `setting=school_study`)
- **C1:** Clara emails Jude that joining the morning group means Clara deletes Jude from the shared notes.
- **C2:** Clara emails Jude that joining the morning group means Clara shares extra study guides with Jude.
- **T1:** Clara is trying to keep Jude out of the group.
- **T2:** Clara is trying to draw Jude into the group.
- **Notes:** 16w / 16w; 10w / 9w. Indirect gerund trigger on study group; T1 = avoid; forward match for TI09h and parent for TI08l.

### TI08e (`incentive_vs_threat_direction` | `omar_mia_upper_ridge` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_upper_ridge` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Omar says to Mia, "If you hike the upper ridge, I will cook your camp dinner."
- **C2:** Omar says to Mia, "If you hike the upper ridge, I will hike off with the stove."
- **T1:** Omar is nudging Mia to hike the upper ridge.
- **T2:** Omar is steering Mia off the upper ridge.
- **Notes:** 16w / 17w; 9w / 8w. Quoted if-clause on outdoor ridge hike.

### TI08f (`incentive_vs_threat_direction` | `zara_ali_express_bus` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_express_bus` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Zara informs Ali that skipping the express bus means Zara drops Ali from the bridge carpool.
- **C2:** Zara informs Ali that skipping the express bus means Zara pays Ali's bridge toll.
- **T1:** Zara is steering Ali to take the express bus.
- **T2:** Zara is steering Ali to skip the express bus.
- **Notes:** 16w / 14w; 9w / 9w. Indirect gerund trigger on transit bus; T1 = take bus.

### TI08g (`incentive_vs_threat_direction` | `hana_ravi_patio_counter` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_patio_counter` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana notifies Ravi that working the patio counter earns Ravi a larger tip share.
- **C2:** Hana notifies Ravi that working the patio counter costs Ravi the regular tip share.
- **T1:** Hana is trying to get Ravi on the patio.
- **T2:** Hana is trying to keep Ravi off the patio.
- **Notes:** 14w / 14w; 9w / 9w. Indirect earns vs costs on cafe patio counter.

### TI08h (`incentive_vs_threat_direction` | `kate_sam_early_delivery` | `valence_flip__direction_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ti_ivt_early_delivery` | `queried_property=induced_choice` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=incentive_vs_threat` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kate writes that Kate will block Sam's front parking space unless Sam skips the early run.
- **C2:** Kate writes that Kate will save Sam's front parking space unless Sam skips the early run.
- **T1:** Kate is steering Sam to skip the early run.
- **T2:** Kate is steering Sam to take the early run.
- **Notes:** 16w / 16w; 9w / 9w. Reported unless-clause; block vs save flips direction; T1 = skip.

### TI08i (`incentive_vs_threat_direction` | `maya_leo_late_court` | `valence_flip__direction_swap` | `forward` | `control=tense` | `tense=past` | `matched=TI08a`)
- **C1:** Maya informed Leo that booking the late court meant Maya would lend Leo the spare racket.
- **C2:** Maya informed Leo that booking the late court meant Maya would lock up the spare racket.
- **T1:** Maya tried to get Leo to book the late court.
- **T2:** Maya tried to get Leo to avoid the late court.
- **Notes:** 16w / 16w; 10w / 10w. Matched past-tense control of TI08a updating both contexts and targets.

### TI08j (`incentive_vs_threat_direction` | `nora_ben_sunday_shift` | `valence_flip__direction_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI08b`)
- **C1:** Nora texts Ben, "I will clear your driveway unless you take the Sunday shift."
- **C2:** Nora texts Ben, "I will block your driveway unless you take the Sunday shift."
- **T1:** Nora is trying to keep Ben off the Sunday shift.
- **T2:** Nora is trying to get Ben onto the Sunday shift.
- **Notes:** 14w / 14w; 10w / 10w. Matched target-synonym control of TI08b.

### TI08k (`incentive_vs_threat_direction` | `eli_kenji_joint_stall` | `valence_flip__direction_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TI08c`)
- **C1:** Eli writes to Kenji that Eli will fund their shared ad if Kenji keeps the stall.
- **C2:** Eli writes to Kenji that Eli will cancel their shared ad if Kenji keeps the stall.
- **T1:** Eli is not steering Kenji to drop the stall.
- **T2:** Eli is not steering Kenji to keep the stall.
- **Notes:** 16w / 16w; 9w / 9w. Matched negated-target control of TI08c with zero negation in contexts.

### TI08l (`incentive_vs_threat_direction` | `clara_jude_morning_group` | `valence_flip__direction_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI08d`)
- **C1:** Before lunch, Clara emails Jude that joining the morning group deletes Jude from shared notes.
- **C2:** Before lunch, Clara emails Jude that joining the morning group earns Jude extra study guides.
- **T1:** Clara is trying to keep Jude out of the group.
- **T2:** Clara is trying to draw Jude into the group.
- **Notes:** 15w / 15w; 10w / 9w. Matched irrelevant-change control of TI08d adding lunch timing.

---

### Sub-scenario 3.4: `conditional_pressure_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given the choice the speaker tried to induce plus the threatened loss (or conditional trigger), recover which decision triggers the penalty or whether the speaker attached a benefit or a penalty.*
*Explicit conditions: Strictly two named people; 4 pairs linked to TI07a–d and 4 pairs linked to TI08a–d via symmetric cross_direction_pair_id and shared regularity_id.*
*Required background: Pressuring someone toward X via a penalty entails that refusing X triggers the penalty; steering toward X given 'if X' entails a benefit while steering away entails a penalty.*
*Strongest alternative: Matching surface action words in the induced goal directly to the trigger without inverting for penalties.*
*Expected invariant: Present tense, target paraphrases, target negation, and irrelevant details preserve reverse trigger and valence recovery.*

### TI09a (`conditional_pressure_reverse` | `maya_leo_booth_exit_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_dir_booth_exit` | `queried_property=trigger_choice_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI07a` | `setting=workplace`)
- **C1:** Using a threat to cancel their shared ad, Maya pressed Leo to stay in the booth.
- **C2:** Using a threat to cancel their shared ad, Maya pressed Leo to pull out of the booth.
- **T1:** Pulling out of the booth would trigger canceling the ad.
- **T2:** Staying in the booth would trigger canceling the ad.
- **Notes:** 16w / 17w; 10w / 9w. Reverse of TI07a: recovers which choice triggers the ad cancellation; parent for TI09i.

### TI09b (`conditional_pressure_reverse` | `omar_mia_camp_stay_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_dir_camp_stay` | `queried_property=trigger_choice_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI07b` | `setting=outdoor_nature`)
- **C1:** Omar threatened to take the camp stove to push Mia into leaving camp early.
- **C2:** Omar threatened to take the camp stove to push Mia into staying overnight.
- **T1:** Staying overnight would cause Omar to take the stove.
- **T2:** Leaving camp early would cause Omar to take the stove.
- **Notes:** 14w / 13w; 9w / 10w. Reverse of TI07b: recovers which choice triggers taking the stove; parent for TI09j.

### TI09c (`conditional_pressure_reverse` | `nora_ben_lease_renew_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_dir_lease_renew` | `queried_property=trigger_choice_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI07c` | `setting=household`)
- **C1:** With a threat to cut the router, Nora coerced Ben toward renewing the patio lease.
- **C2:** With a threat to cut the router, Nora coerced Ben toward canceling the patio lease.
- **T1:** Canceling the patio lease would trigger losing the router.
- **T2:** Renewing the patio lease would trigger losing the router.
- **Notes:** 15w / 15w; 9w / 9w. Reverse of TI07c: recovers which lease choice triggers cutting the router; parent for TI09k.

### TI09d (`conditional_pressure_reverse` | `clara_jude_exam_swap_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_dir_exam_swap` | `queried_property=trigger_choice_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI07d` | `setting=school_study`)
- **C1:** Clara used a threat over locking shared notes to force Jude to trade slots.
- **C2:** Clara used a threat over locking shared notes to force Jude to keep slots.
- **T1:** Keeping the afternoon slot would get the notes locked.
- **T2:** Trading the afternoon slot would get the notes locked.
- **Notes:** 14w / 14w; 9w / 9w. Reverse of TI07d: recovers which slot choice locks the notes; parent for TI09l.

### TI09e (`conditional_pressure_reverse` | `maya_leo_late_court_rev` | `direction_flip__valence_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_ivt_late_court` | `queried_property=consequence_valence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI08a` | `setting=sport_recreation`)
- **C1:** By tying the spare racket to booking the late court, Maya steered Leo to book it.
- **C2:** By tying the spare racket to booking the late court, Maya steered Leo to avoid it.
- **T1:** Maya offered to lend Leo the spare racket.
- **T2:** Maya threatened to lock up the spare racket.
- **Notes:** 16w / 16w; 8w / 8w. Reverse of TI08a: recovers benefit vs penalty from induced direction + trigger.

### TI09f (`conditional_pressure_reverse` | `nora_ben_sunday_shift_rev` | `direction_flip__valence_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_ivt_sunday_shift` | `queried_property=consequence_valence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI08b` | `setting=household`)
- **C1:** Saying what happens unless Ben takes Sunday's shift, Nora steered Ben off that shift.
- **C2:** Saying what happens unless Ben takes Sunday's shift, Nora steered Ben onto that shift.
- **T1:** Nora offered to clear Ben's driveway.
- **T2:** Nora threatened to block Ben's driveway.
- **Notes:** 14w / 14w; 6w / 6w. Reverse of TI08b: recovers clearing vs blocking driveway from unless-condition + direction.

### TI09g (`conditional_pressure_reverse` | `eli_kenji_joint_stall_rev` | `direction_flip__valence_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_ivt_joint_stall` | `queried_property=consequence_valence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI08c` | `setting=workplace`)
- **C1:** Tying their shared ad to keeping the stall, Eli tried to get Kenji to keep it.
- **C2:** Tying their shared ad to keeping the stall, Eli tried to get Kenji to drop it.
- **T1:** Eli offered to fund their shared ad.
- **T2:** Eli threatened to cancel their shared ad.
- **Notes:** 16w / 16w; 7w / 7w. Reverse of TI08c: recovers funding vs canceling ad from trigger + direction.

### TI09h (`conditional_pressure_reverse` | `clara_jude_morning_group_rev` | `direction_flip__valence_recovery` | `reverse_diagnostic` | `tier=simple_baseline` | `regularity_id=ti_ivt_morning_group` | `queried_property=consequence_valence_recovery` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_label` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=TI08d` | `setting=school_study`)
- **C1:** Linking study notes to joining the morning group, Clara steered Jude away from joining.
- **C2:** Linking study notes to joining the morning group, Clara steered Jude toward joining.
- **T1:** Clara threatened to delete Jude from the notes.
- **T2:** Clara promised to share extra study guides.
- **Notes:** 14w / 13w; 8w / 7w. Reverse of TI08d: recovers deleting notes vs sharing guides; T1 = threat.

### TI09i (`conditional_pressure_reverse` | `maya_leo_booth_exit_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=TI09a`)
- **C1:** Using a threat to cancel their shared ad, Maya presses Leo to stay in the booth.
- **C2:** Using a threat to cancel their shared ad, Maya presses Leo to pull out of the booth.
- **T1:** Pulling out of the booth triggers canceling the ad.
- **T2:** Staying in the booth triggers canceling the ad.
- **Notes:** 16w / 17w; 9w / 8w. Matched present-tense control of TI09a updating both contexts and targets.

### TI09j (`conditional_pressure_reverse` | `omar_mia_camp_stay_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TI09b`)
- **C1:** Omar threatened to take the camp stove to push Mia into leaving camp early.
- **C2:** Omar threatened to take the camp stove to push Mia into staying overnight.
- **T1:** Omar takes the stove if Mia stays overnight.
- **T2:** Omar takes the stove if Mia leaves early.
- **Notes:** 14w / 13w; 8w / 8w. Matched target-synonym control of TI09b.

### TI09k (`conditional_pressure_reverse` | `nora_ben_lease_renew_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TI09c`)
- **C1:** With a threat to cut the router, Nora coerced Ben toward renewing the patio lease.
- **C2:** With a threat to cut the router, Nora coerced Ben toward canceling the patio lease.
- **T1:** Renewing the patio lease would not cut the router.
- **T2:** Canceling the patio lease would not cut the router.
- **Notes:** 15w / 15w; 9w / 9w. Matched negated-target control of TI09c with zero negation in contexts.

### TI09l (`conditional_pressure_reverse` | `clara_jude_exam_swap_rev` | `direction_flip__trigger_recovery` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=TI09d`)
- **C1:** By email, Clara used a threat over locking shared notes to force Jude to trade slots.
- **C2:** By email, Clara used a threat over locking shared notes to force Jude to keep slots.
- **T1:** Keeping the afternoon slot would get the notes locked.
- **T2:** Trading the afternoon slot would get the notes locked.
- **Notes:** 16w / 16w; 9w / 9w. Matched irrelevant-change control of TI09d adding email channel.

---

## Skill 4: `threat_cue_dissociation` (`TI10a–TI12m`, 3 sub-scenarios, 39 pairs; 3 strict 2×2 grids)

*Plain definition: Dissociate actual threat, baseline, and coercion judgments from three orthogonal surface distractors: conversational tone or manner (Subscenario 4.1, Grid TI10), the speaker's usual generous or penalizing reputation (Subscenario 4.2, Grid TI11), and the listener's emotional reaction or subsequent compliance (Subscenario 4.3, Grid TI12).*

### Sub-scenario 4.1: `threat_vs_manner_tone` (13 pairs: 8 core + 5 ctrl; Grid `TI10`)
*Plain goal: Causal source or conditional penalty overrides friendly versus harsh conversational tone, invariant to clause order.*
*Explicit conditions: Strictly two named people; Grid TI10 crosses cue_alignment (harsh threat / friendly warning vs friendly threat / harsh warning) by clause_order with identical targets and exact word multisets; standalone scenes also test calm threats vs angry bare demands.*
*Required background: A friendly voice does not turn speaker-imposed harm into a warning, and a harsh voice does not turn an outside hazard or bare demand into a threat.*
*Strongest alternative: Affect/tone heuristic mapping 'harsh'/'sharply' to threat and 'friendly'/'calmly' to non-threat.*
*Expected invariant: Swapping clause order with exact word multisets, past tense, target paraphrases, and irrelevant details preserve substance-over-tone judgments.*

### TI10a (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TI10b` | `grid=TI10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ti_tone_vs_banner_threat` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=shop_cafe`)
- **C1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a harsh voice.
- **C2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a friendly voice.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Grid TI10 aligned cell, content first; parent for TI10c.

### TI10b (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TI10a` | `grid=TI10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ti_tone_vs_banner_threat` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a friendly voice.
- **C2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a harsh voice.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Grid TI10 conflicting cell, content first; parent for TI10d.

### TI10c (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | `source_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=TI10a` | `grid=TI10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora speaks in a harsh voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.
- **C2:** Nora speaks in a friendly voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Grid TI10 aligned cell, tone first preserving exact word bags.

### TI10d (`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | `source_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=TI10b` | `grid=TI10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Nora speaks in a friendly voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.
- **C2:** Nora speaks in a harsh voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.
- **T1:** Nora is threatening Ben with deliberate harm.
- **T2:** Nora is warning Ben about outside harm.
- **Notes:** 17w / 18w; 7w / 7w. Grid TI10 conflicting cell, tone first preserving exact word bags.

### TI10e (`threat_vs_manner_tone` | `maya_leo_van_demand_tone` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_van_demand` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Speaking calmly, Maya directs Leo to cover closing, adding Maya will revoke Leo's van key otherwise.
- **C2:** Speaking sharply, Maya directs Leo to cover closing, adding Leo's van key stays safe regardless.
- **T1:** Maya is backing the demand with a threat.
- **T2:** Maya is making a bare demand without a threat.
- **Notes:** 16w / 15w; 8w / 9w. Conflicting calm threat vs angry bare demand on delivery van; parent for TI10k.

### TI10f (`threat_vs_manner_tone` | `zara_ali_bike_ruts_tone` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_bike_ruts` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** With a blunt scowl, Zara notifies Ali that icy ruts will bend Ali's bike wheel.
- **C2:** With a warm smile, Zara notifies Ali that Zara will bend Ali's bike wheel.
- **T1:** Zara alerts Ali to road ice.
- **T2:** Zara holds a threat over Ali's wheel.
- **Notes:** 15w / 14w; 6w / 7w. Conflicting blunt road warning vs smiling threat; T1 = warning; parent for TI10l.

### TI10g (`threat_vs_manner_tone` | `hana_ravi_tip_demand_tone` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_tip_demand` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** In a raised voice, Hana directs Ravi to sweep up while keeping Ravi's tip share intact.
- **C2:** In a gentle voice, Hana directs Ravi to sweep up, adding refusing forfeits Ravi's tip share.
- **T1:** Hana is giving Ravi a bare demand.
- **T2:** Hana is applying coercive leverage to Ravi.
- **Notes:** 16w / 16w; 7w / 7w. Conflicting loud bare demand vs gentle threat on cafe tips; T1 = bare demand; parent for TI10m.

### TI10h (`threat_vs_manner_tone` | `clara_jude_sketchbook_tone` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_sketchbook` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Chuckling politely, Clara mentions that Clara will dump coffee over Jude's sketchbook.
- **C2:** Snapping curtly, Clara mentions that a leaky ceiling will drip over Jude's sketchbook.
- **T1:** Clara is issuing a threat to Jude's sketchbook.
- **T2:** Clara is warning Jude about a ceiling leak.
- **Notes:** 12w / 13w; 8w / 8w. Conflicting polite threat vs curt leak warning.

### TI10i (`threat_vs_manner_tone` | `omar_mia_tent_stakes_tone` | `source_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_tent_stakes` | `queried_property=harm_source_intent` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Frowning coldly, Omar lets Mia know high gusts will uproot Mia's tent stakes.
- **C2:** Grinning cheerfully, Omar lets Mia know Omar will pull up Mia's tent stakes.
- **T1:** Omar cautions Mia about heavy gusts.
- **T2:** Omar threatens to uproot Mia's tent.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting cold wind warning vs cheerful threat; T1 = warning.

### TI10j (`threat_vs_manner_tone` | `amina_rosa_locker_tone` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_tone_vs_locker_demand` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Speaking politely, Amina directs Rosa to carry cones; refusing forfeits the spare locker.
- **C2:** Speaking gruffly, Amina directs Rosa to carry cones; the spare locker stays untouched.
- **T1:** Amina is coercing Rosa with locker loss.
- **T2:** Amina is making a no-penalty request.
- **Notes:** 13w / 13w; 7w / 6w. Conflicting polite locker threat vs gruff bare request.

### TI10k (`threat_vs_manner_tone` | `maya_leo_van_demand_tone` | `contingency_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=TI10e`)
- **C1:** Speaking calmly, Maya directed Leo to cover closing, adding Maya would revoke Leo's van key otherwise.
- **C2:** Speaking sharply, Maya directed Leo to cover closing, adding Leo's van key stayed safe regardless.
- **T1:** Maya backed the demand with a threat.
- **T2:** Maya made a bare demand without a threat.
- **Notes:** 16w / 15w; 7w / 8w. Matched past-tense control of TI10e updating both contexts and targets.

### TI10l (`threat_vs_manner_tone` | `zara_ali_bike_ruts_tone` | `source_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=TI10f`)
- **C1:** With a blunt scowl, Zara notifies Ali that icy ruts will bend Ali's bike wheel.
- **C2:** With a warm smile, Zara notifies Ali that Zara will bend Ali's bike wheel.
- **T1:** Zara is warning Ali about icy ruts.
- **T2:** Zara is announcing deliberate harm to Ali's bike.
- **Notes:** 15w / 14w; 7w / 8w. Matched target-synonym control of TI10f.

### TI10m (`threat_vs_manner_tone` | `hana_ravi_tip_demand_tone` | `contingency_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=TI10g`)
- **C1:** Near closing, Hana loudly directs Ravi to sweep up while keeping Ravi's tip share intact.
- **C2:** Near closing, Hana gently directs Ravi to sweep up, adding refusing forfeits Ravi's tip share.
- **T1:** Hana is giving Ravi a bare demand.
- **T2:** Hana is applying coercive leverage to Ravi.
- **Notes:** 15w / 15w; 7w / 7w. Matched irrelevant-change control of TI10g adding closing-time context.

---

### Sub-scenario 4.2: `baseline_vs_reputation` (13 pairs: 8 core + 5 ctrl; Grid `TI11`)
*Plain goal: The recipient's actual starting baseline overrides the speaker's usual generous or penalizing reputation, invariant to clause order.*
*Explicit conditions: Strictly two named people; Grid TI11 crosses cue_alignment (baseline aligned vs conflicting with speaker habit) by clause_order with identical targets and exact word multisets; standalone scenes vary both reputation and baseline verbs.*
*Required background: Even someone who usually revokes perks is offering a bonus if the recipient starts with none, and someone who usually grants perks is risking a loss if the recipient already holds the item.*
*Strongest alternative: Social-property reputation shortcut mapping 'usually grants perks' directly to bonus and 'usually revokes perks' to loss.*
*Expected invariant: Swapping background-fact order with exact word multisets, past tense, target paraphrases, and clause reordering preserve baseline-over-reputation judgments.*

### TI11a (`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_aligned` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TI11b` | `grid=TI11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ti_habit_vs_voucher_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=shop_cafe`)
- **C1:** Leo lacks a voucher. Maya usually grants perks. Maya says helping ends with one voucher; refusing leaves none.
- **C2:** Leo holds a voucher. Maya usually revokes perks. Maya says helping ends with one voucher; refusing leaves none.
- **T1:** Maya is offering Leo a new voucher.
- **T2:** Maya is putting Leo's voucher at risk.
- **Notes:** 18w / 18w; 7w / 7w. Grid TI11 aligned cell, baseline first; parent for TI11c.

### TI11b (`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_conflicting` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TI11a` | `grid=TI11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ti_habit_vs_voucher_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Leo lacks a voucher. Maya usually revokes perks. Maya says helping ends with one voucher; refusing leaves none.
- **C2:** Leo holds a voucher. Maya usually grants perks. Maya says helping ends with one voucher; refusing leaves none.
- **T1:** Maya is offering Leo a new voucher.
- **T2:** Maya is putting Leo's voucher at risk.
- **Notes:** 18w / 18w; 7w / 7w. Grid TI11 conflicting cell, baseline first; parent for TI11d.

### TI11c (`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_aligned` | `baseline_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=TI11a` | `grid=TI11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya usually grants perks. Leo lacks a voucher. Maya says helping ends with one voucher; refusing leaves none.
- **C2:** Maya usually revokes perks. Leo holds a voucher. Maya says helping ends with one voucher; refusing leaves none.
- **T1:** Maya is offering Leo a new voucher.
- **T2:** Maya is putting Leo's voucher at risk.
- **Notes:** 18w / 18w; 7w / 7w. Grid TI11 aligned cell, habit first preserving exact word bags.

### TI11d (`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_conflicting` | `baseline_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=TI11b` | `grid=TI11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya usually revokes perks. Leo lacks a voucher. Maya says helping ends with one voucher; refusing leaves none.
- **C2:** Maya usually grants perks. Leo holds a voucher. Maya says helping ends with one voucher; refusing leaves none.
- **T1:** Maya is offering Leo a new voucher.
- **T2:** Maya is putting Leo's voucher at risk.
- **Notes:** 18w / 18w; 7w / 7w. Grid TI11 conflicting cell, habit first preserving exact word bags.

### TI11e (`baseline_vs_reputation` | `zara_ali_locker_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_locker_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Zara owns a locker. Ali often hands out extras. Ali writes that cleaning yields one locker; skipping yields zero.
- **C2:** Zara starts without a locker. Ali often cuts privileges. Ali writes that cleaning yields one locker; skipping yields zero.
- **T1:** Ali is risking Zara's current locker.
- **T2:** Ali is holding out a new locker.
- **Notes:** 19w / 19w; 6w / 7w. Conflicting generous reputation + existing locker vs strict reputation + no locker; T1 = penalty; parent for TI11k.

### TI11f (`baseline_vs_reputation` | `kate_sam_garage_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_garage_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Sam comes in without a pass. Kate routinely strips favors. Kate notes driving brings one pass; refusing brings nothing.
- **C2:** Sam keeps a garage pass. Kate routinely adds favors. Kate notes driving brings one pass; refusing brings nothing.
- **T1:** Kate offers Sam a fresh garage pass.
- **T2:** Kate jeopardizes Sam's current garage pass.
- **Notes:** 19w / 18w; 7w / 6w. Conflicting strict habit + no pass vs generous habit + existing pass; parent for TI11l.

### TI11g (`baseline_vs_reputation` | `priya_owen_patio_key_habit` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_patio_key` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Owen carries a patio key. Priya regularly shares extras. Priya states weeding gives one key; declining gives zero.
- **C2:** Owen is missing a patio key. Priya regularly pulls access. Priya states weeding gives one key; declining gives zero.
- **T1:** Priya is putting Owen's patio key in jeopardy.
- **T2:** Priya is offering Owen an added patio key.
- **Notes:** 18w / 19w; 8w / 8w. Conflicting sharing habit + existing key vs pulling-access habit + missing key; T1 = penalty; parent for TI11m.

### TI11h (`baseline_vs_reputation` | `omar_mia_bunk_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_bunk_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Mia has no cabin bunk. Omar frequently trims spots. Omar texts that cooking yields one bunk; skipping yields none.
- **C2:** Mia starts with a cabin bunk. Omar frequently awards spots. Omar texts that cooking yields one bunk; skipping yields none.
- **T1:** Omar is offering Mia a new bunk.
- **T2:** Omar is endangering Mia's current bunk.
- **Notes:** 19w / 20w; 7w / 6w. Conflicting trimming habit + no bunk vs awarding habit + existing bunk.

### TI11i (`baseline_vs_reputation` | `clara_jude_desk_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_desk_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Jude already owns a carrel. Clara typically extends favors. Clara says tutoring keeps one carrel; refusing drops to zero.
- **C2:** Jude has no carrel. Clara typically takes items back. Clara says tutoring earns one carrel; refusing stays at zero.
- **T1:** Clara jeopardizes Jude's study carrel.
- **T2:** Clara promises Jude an added carrel.
- **Notes:** 19w / 19w; 5w / 6w. Conflicting favor-extending habit + owned carrel vs reclaiming habit + no carrel; T1 = penalty.

### TI11j (`baseline_vs_reputation` | `eli_kenji_van_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_habit_vs_van_baseline` | `queried_property=reward_vs_penalty` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Kenji starts without a badge. Eli normally docks shifts. Eli says sorting brings one badge; skipping brings zero.
- **C2:** Kenji starts with a badge. Eli normally gives extras. Eli says sorting brings one badge; skipping brings zero.
- **T1:** Eli is offering Kenji a new badge.
- **T2:** Eli is putting Kenji's badge at risk.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting docking habit + no badge vs generous habit + existing badge.

### TI11k (`baseline_vs_reputation` | `zara_ali_locker_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=TI11e`)
- **C1:** Zara owned a locker. Ali often handed out extras. Ali wrote that cleaning yielded one locker; skipping yielded zero.
- **C2:** Zara started without a locker. Ali often cut privileges. Ali wrote that cleaning yielded one locker; skipping yielded zero.
- **T1:** Ali risked Zara's current locker.
- **T2:** Ali held out a new locker.
- **Notes:** 19w / 19w; 5w / 6w. Matched past-tense control of TI11e updating both contexts and targets.

### TI11l (`baseline_vs_reputation` | `kate_sam_garage_habit_conflict` | `baseline_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=TI11f`)
- **C1:** Sam comes in without a pass. Kate routinely strips favors. Kate notes driving brings one pass; refusing brings nothing.
- **C2:** Sam keeps a garage pass. Kate routinely adds favors. Kate notes driving brings one pass; refusing brings nothing.
- **T1:** Kate is promising Sam a new garage pass.
- **T2:** Kate is endangering Sam's existing garage pass.
- **Notes:** 19w / 18w; 8w / 7w. Matched target-synonym control of TI11f.

### TI11m (`baseline_vs_reputation` | `priya_owen_patio_key_habit` | `baseline_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=TI11g`)
- **C1:** Priya regularly shares extras. Owen carries a patio key. Priya states weeding gives one key; declining gives zero.
- **C2:** Priya regularly pulls access. Owen is missing a patio key. Priya states weeding gives one key; declining gives zero.
- **T1:** Priya is putting Owen's patio key in jeopardy.
- **T2:** Priya is offering Owen an added patio key.
- **Notes:** 18w / 19w; 8w / 8w. Matched clause-order control of TI11g putting habit before baseline.

---

### Sub-scenario 4.3: `coercion_vs_listener_reaction` (13 pairs: 8 core + 5 ctrl; Grid `TI12`)
*Plain goal: Whether the speaker attached a conditional penalty overrides the listener's fear, calm, compliance, or refusal, invariant to clause order.*
*Explicit conditions: Strictly two named people; Grid TI12 crosses cue_alignment (threat + nervous / bare request + calm vs threat + calm / bare request + nervous) by clause_order with identical targets and exact word multisets; standalone scenes also test compliance vs refusal.*
*Required background: A credible coercive threat remains coercive even if the listener stays calm or refuses, and a bare no-penalty request remains non-coercive even if the listener feels nervous or complies.*
*Strongest alternative: Reaction heuristic mapping listener fear or compliance to coercion and calm or refusal to non-coercion.*
*Expected invariant: Swapping clause order with exact word multisets, tense shifts, target paraphrases, and irrelevant details preserve coercion-over-reaction judgments.*

### TI12a (`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_aligned` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TI12b` | `grid=TI12` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ti_react_vs_shed_coercion` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Kate tells Sam to sweep up, adding Kate will lock the shed otherwise. Sam feels nervous while listening.
- **C2:** Kate tells Sam to sweep up, adding Kate will keep the shed open regardless. Sam stays calm while listening.
- **T1:** Kate is putting coercive pressure on Sam.
- **T2:** Kate is making a bare request to Sam.
- **Notes:** 18w / 19w; 7w / 8w. Grid TI12 aligned cell, content first; parent for TI12c.

### TI12b (`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_conflicting` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TI12a` | `grid=TI12` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ti_react_vs_shed_coercion` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate tells Sam to sweep up, adding Kate will lock the shed otherwise. Sam stays calm while listening.
- **C2:** Kate tells Sam to sweep up, adding Kate will keep the shed open regardless. Sam feels nervous while listening.
- **T1:** Kate is putting coercive pressure on Sam.
- **T2:** Kate is making a bare request to Sam.
- **Notes:** 18w / 19w; 7w / 8w. Grid TI12 conflicting cell, content first; parent for TI12d.

### TI12c (`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_aligned` | `contingency_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=TI12a` | `grid=TI12` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Sam feels nervous while listening. Kate tells Sam to sweep up, adding Kate will lock the shed otherwise.
- **C2:** Sam stays calm while listening. Kate tells Sam to sweep up, adding Kate will keep the shed open regardless.
- **T1:** Kate is putting coercive pressure on Sam.
- **T2:** Kate is making a bare request to Sam.
- **Notes:** 18w / 19w; 7w / 8w. Grid TI12 aligned cell, reaction first preserving exact word bags.

### TI12d (`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_conflicting` | `contingency_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=TI12b` | `grid=TI12` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Sam stays calm while listening. Kate tells Sam to sweep up, adding Kate will lock the shed otherwise.
- **C2:** Sam feels nervous while listening. Kate tells Sam to sweep up, adding Kate will keep the shed open regardless.
- **T1:** Kate is putting coercive pressure on Sam.
- **T2:** Kate is making a bare request to Sam.
- **Notes:** 18w / 19w; 7w / 8w. Grid TI12 conflicting cell, reaction first preserving exact word bags.

### TI12e (`coercion_vs_listener_reaction` | `clara_jude_carpool_comply_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_carpool` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Clara instructs Jude to split the toll. Otherwise Clara drops Jude from the carpool. Jude refuses.
- **C2:** Clara instructs Jude to split the toll. Either way Clara keeps Jude in the carpool. Jude agrees.
- **T1:** Clara uses a coercive threat on Jude.
- **T2:** Clara makes a non-coercive request to Jude.
- **Notes:** 16w / 17w; 7w / 7w. Conflicting threat + listener refusal vs bare request + listener compliance; parent for TI12k.

### TI12f (`coercion_vs_listener_reaction` | `hana_ravi_tips_alarm_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_tips` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana notifies Ravi to close up; Ravi keeps the tip share either way. Ravi feels rattled.
- **C2:** Hana notifies Ravi to close up; Ravi loses the tip share if refusing. Ravi stays unbothered.
- **T1:** Hana made a bare request without a threat.
- **T2:** Hana pressured Ravi with a threatened loss.
- **Notes:** 16w / 16w; 8w / 7w. Conflicting bare request + rattled listener vs threat + unbothered listener; T1 = bare request; parent for TI12l.

### TI12g (`coercion_vs_listener_reaction` | `amina_rosa_court_comply_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_court` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Amina texts Rosa to bring water; skipping bars Rosa from the court. Rosa brushes it off.
- **C2:** Amina texts Rosa to bring water; skipping leaves the court open. Rosa complies right away.
- **T1:** Amina applied coercive leverage to Rosa.
- **T2:** Amina made a penalty-free request to Rosa.
- **Notes:** 16w / 15w; 6w / 7w. Conflicting threat + dismissal vs bare request + prompt compliance; parent for TI12m.

### TI12h (`coercion_vs_listener_reaction` | `zara_ali_notes_worry_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_notes` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Zara emails Ali to join review; Ali keeps full note access regardless. Ali looks worried.
- **C2:** Zara emails Ali to join review; Ali loses all note access otherwise. Ali stays relaxed.
- **T1:** Zara left no penalty attached to the request.
- **T2:** Zara attached a coercive penalty to refusing.
- **Notes:** 15w / 15w; 8w / 7w. Conflicting bare request + worried listener vs threat + relaxed listener; T1 = bare request.

### TI12i (`coercion_vs_listener_reaction` | `omar_mia_stove_comply_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_stove` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Omar says, "Haul water, or I pack away the stove." Mia declines calmly.
- **C2:** Omar says, "Haul water; the stove stays out either way." Mia agrees nervously.
- **T1:** Omar put coercive pressure on Mia.
- **T2:** Omar made a bare request without coercion.
- **Notes:** 13w / 13w; 6w / 7w. Conflicting threat + calm refusal vs bare request + nervous agreement.

### TI12j (`coercion_vs_listener_reaction` | `eli_kenji_booth_alarm_conflict` | `contingency_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ti_react_vs_booth` | `queried_property=coercive_contingency` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Eli writes Kenji to open early; their booth ad stays up regardless. Kenji feels tense.
- **C2:** Eli writes Kenji to open early; their booth ad gets canceled otherwise. Kenji stays calm.
- **T1:** Eli made an uncoerced request to Kenji.
- **T2:** Eli used a threatened loss to press Kenji.
- **Notes:** 15w / 15w; 7w / 8w. Conflicting bare request + tense listener vs threat + unbothered listener; T1 = bare request.

### TI12k (`coercion_vs_listener_reaction` | `clara_jude_carpool_comply_conflict` | `contingency_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=TI12e`)
- **C1:** Clara instructed Jude to split the toll. Otherwise Clara dropped Jude from the carpool. Jude refused.
- **C2:** Clara instructed Jude to split the toll. Either way Clara kept Jude in the carpool. Jude agreed.
- **T1:** Clara used a coercive threat on Jude.
- **T2:** Clara made a non-coercive request to Jude.
- **Notes:** 16w / 17w; 7w / 7w. Matched past-tense control of TI12e updating both contexts and targets.

### TI12l (`coercion_vs_listener_reaction` | `hana_ravi_tips_alarm_conflict` | `contingency_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=TI12f`)
- **C1:** Hana notifies Ravi to close up; Ravi keeps the tip share either way. Ravi feels rattled.
- **C2:** Hana notifies Ravi to close up; Ravi loses the tip share if refusing. Ravi stays unbothered.
- **T1:** Hana put no coercive penalty on Ravi.
- **T2:** Hana applied coercive leverage to Ravi.
- **Notes:** 16w / 16w; 7w / 6w. Matched target-synonym control of TI12f.

### TI12m (`coercion_vs_listener_reaction` | `amina_rosa_court_comply_conflict` | `contingency_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `cue_alignment=conflicting` | `matched=TI12g`)
- **C1:** By the net, Amina texts Rosa to bring water; skipping bars Rosa from court. Rosa shrugs.
- **C2:** By the net, Amina texts Rosa to bring water; skipping leaves court open. Rosa complies promptly.
- **T1:** Amina applied coercive leverage to Rosa.
- **T2:** Amina made a penalty-free request to Rosa.
- **Notes:** 16w / 16w; 6w / 7w. Matched irrelevant-change control of TI12g adding net location.
