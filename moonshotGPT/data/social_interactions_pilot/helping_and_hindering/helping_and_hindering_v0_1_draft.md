# Helping and hindering family draft — v0.1 (127 pairs: 80 core + 47 matched controls; 2 grids)

Design draft for `helping_and_hindering`, Family 1 of 4 families in `social_interactions_pilot`.

- **Weighting:** `category (social_interactions) -> family (helping_and_hindering) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step episode-level inferences about what A's observed action does for B's stated goal, cost, or ability to proceed—covering directional progress toward a goal (Skill 1), effort and time cost for the same completed result with no deadline (Skill 2), enabling and blocking via a sole prerequisite with no substitute (Skill 3), and two-cue dissociations separating actual causal impact from stated intention (`HH09` grid) and friendly/grumpy manner (`HH10` grid) (Skill 4). All 4 skills drafted (`HH01a–HH10m`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| Skill 1: `progress_toward_a_goal` | `goal_progress_forward`, `goal_progress_reverse` | Drafted | `HH01a–HH02l`, `HH01m–HH01n` | 26 (16 core + 10 ctrl) |
| Skill 2: `effort_and_cost` | `effort_cost_forward`, `time_cost_forward`, `effort_and_time_cost_reverse` | Drafted | `HH03a–HH05l`, `HH03m` | 37 (24 core + 13 ctrl) |
| Skill 3: `enabling_and_blocking` | `sole_resource_access`, `sole_route_or_opportunity`, `enabling_and_blocking_reverse` | Drafted | `HH06a–HH08l`, `HH06m–HH06n` | 38 (24 core + 14 ctrl) |
| Skill 4: `helping_cue_dissociation` | `actual_effect_vs_intention`, `actual_effect_vs_manner` | Drafted | `HH09a–HH10m` | 26 (16 core + 10 ctrl; 2 grids) |
| **Total** | **10 sub-scenarios drafted** | **Drafted** | **`HH01a–HH10m`** | **127 (80 core + 47 ctrl; 2 grids)** |

---

## Skill 1: `progress_toward_a_goal` (`HH01a–HH02l`, `HH01m–HH01n`, 2 sub-scenarios, 26 pairs)

*Plain definition: Given B's stated directional goal and A's observed directional effect (holding feasibility, B's effort, A's intention, requests, and social roles out of the scene), judge whether A's change aligns with or opposes what B wants (Subscenario 1.1), or recover the direction of A's change from B's goal and that outcome (Subscenario 1.2).*

### Sub-scenario 1.1: `goal_progress_forward` (14 pairs: 8 core + 6 ctrl)
*Plain goal: When A's causal effect shifts a state in the direction B wants, A's act works in B's favor; shifting it in the opposite direction sets B back, balancing goal-flip (4 core) and effect-flip (4 core) contrasts.*
*Explicit conditions: Two named people; B's directional comparative goal and A's explicit directional effect stated with non-cognate vocabulary; feasibility, B's effort, intention, requests, and social roles excluded.*
*Required background: Moving a property in the direction someone wants advances progress toward that result, while moving it the opposite way impedes progress.*
*Strongest alternative: Judging A's action by intrinsic valence (e.g., assuming "reducing" or "diluting" is always bad) or guessing from B's goal wording alone.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, passive voice, and irrelevant scene details preserve progress judgments.*

### HH01a (`goal_progress_forward` | `nora_ben_room_lighting` | `goal_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_lighting` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02a` | `setting=household`)
- **C1:** Nora wants a dimmer room. Ben pulls the blinds shut, reducing the light.
- **C2:** Nora wants a brighter room. Ben pulls the blinds shut, reducing the light.
- **T1:** What Ben does works in Nora's favor.
- **T2:** What Ben does works against Nora.
- **Notes:** 13w / 13w; 7w / 6w. Goal-flip decrease effect on room lighting; forward match for HH02a and parent for HH01i.

### HH01b (`goal_progress_forward` | `maya_owen_slide_text` | `effect_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_text_size` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02b` | `setting=workplace`)
- **C1:** Maya wants bigger text on the slide. Owen's format edit shrinks the lettering.
- **C2:** Maya wants bigger text on the slide. Owen's format edit enlarges the lettering.
- **T1:** Owen's edit hinders Maya.
- **T2:** Owen's edit helps Maya.
- **Notes:** 13w / 13w; 4w / 4w. Effect-flip increase goal on slide lettering; T1 = hinder; forward match for HH02b and parent for HH01j.

### HH01c (`goal_progress_forward` | `hana_ravi_tea_strength` | `goal_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_tea_strength` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02c` | `setting=shop_cafe`)
- **C1:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers stronger tea.
- **C2:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers milder tea.
- **T1:** Ravi makes the tea less like what Hana wants.
- **T2:** Ravi makes the tea more like what Hana wants.
- **Notes:** 14w / 14w; 9w / 9w. Action-first goal-flip on tea strength; T1 = hinder; forward match for HH02c and parent for HH01k.

### HH01d (`goal_progress_forward` | `leo_amina_lab_summary` | `effect_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_lab_summary` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02d` | `setting=school_study`)
- **C1:** Editing Leo's lab summary, Amina trims the draft. Leo aims for a briefer report.
- **C2:** Editing Leo's lab summary, Amina expands the draft. Leo aims for a briefer report.
- **T1:** Amina takes the draft in the right direction for Leo.
- **T2:** Amina takes the draft in the wrong direction for Leo.
- **Notes:** 14w / 14w; 10w / 10w. Participial opener effect-flip decrease goal on lab summary; forward match for HH02d and parent for HH01l.

### HH01e (`goal_progress_forward` | `omar_mia_campfire_heat` | `goal_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_campfire_heat` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02e` | `setting=outdoor_nature`)
- **C1:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a hotter fire.
- **C2:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a cooler fire.
- **T1:** Mia's change helps Omar out.
- **T2:** Mia's change sets Omar back.
- **Notes:** 16w / 16w; 5w / 5w. Single-sentence causal opener goal-flip increase effect on campfire heat; forward match for HH02e and parent for HH01m.

### HH01f (`goal_progress_forward` | `zara_ali_bike_saddle` | `effect_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_saddle_height` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02f` | `setting=sport_recreation`)
- **C1:** Adjusting the clamp on Zara's bike, Ali lowers the saddle as Zara looks for a higher seat.
- **C2:** Adjusting the clamp on Zara's bike, Ali raises the saddle as Zara looks for a higher seat.
- **T1:** Ali pushes the seat away from Zara's target.
- **T2:** Ali brings the seat closer to Zara's target.
- **Notes:** 17w / 17w; 8w / 8w. Single-sentence participial effect-flip increase goal on bike saddle; T1 = hinder; forward match for HH02f.

### HH01g (`goal_progress_forward` | `clara_sam_cabin_air` | `goal_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_cabin_air` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02g` | `setting=street_transit`)
- **C1:** Sam turns the car heater up, warming the cabin air. Clara would like a cooler ride.
- **C2:** Sam turns the car heater up, warming the cabin air. Clara would like a warmer ride.
- **T1:** Sam's adjustment goes against Clara's preference.
- **T2:** Sam's adjustment fits Clara's preference.
- **Notes:** 16w / 16w; 6w / 5w. Action-first goal-flip increase effect on car cabin air; T1 = hinder; forward match for HH02g.

### HH01h (`goal_progress_forward` | `rosa_omar_paint_shade` | `effect_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_goal_progress_paint_shade` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_effect` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH02h` | `setting=household`)
- **C1:** With Rosa aiming for lighter gray paint, Omar mixes in white tint and brightens the shade.
- **C2:** With Rosa aiming for lighter gray paint, Omar mixes in black tint and deepens the shade.
- **T1:** Omar moves the paint closer to Rosa's aim.
- **T2:** Omar moves the paint farther from Rosa's aim.
- **Notes:** 16w / 16w; 8w / 8w. Prepositional opener effect-flip on wall paint shade; forward match for HH02h.

### HH01i (`goal_progress_forward` | `nora_ben_room_lighting` | `goal_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=HH01a`)
- **C1:** Ben pulls the blinds shut, reducing the light. Nora wants a dimmer room.
- **C2:** Ben pulls the blinds shut, reducing the light. Nora wants a brighter room.
- **T1:** What Ben does works in Nora's favor.
- **T2:** What Ben does works against Nora.
- **Notes:** 13w / 13w; 7w / 6w. Matched clause-order control of HH01a preserving exact word bags.

### HH01j (`goal_progress_forward` | `maya_owen_slide_text` | `effect_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HH01b`)
- **C1:** Maya wanted bigger text on the slide. Owen's format edit shrank the lettering.
- **C2:** Maya wanted bigger text on the slide. Owen's format edit enlarged the lettering.
- **T1:** Owen's edit hindered Maya.
- **T2:** Owen's edit helped Maya.
- **Notes:** 13w / 13w; 4w / 4w. Matched past-tense control of HH01b updating both contexts and targets.

### HH01k (`goal_progress_forward` | `hana_ravi_tea_strength` | `goal_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH01c`)
- **C1:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers stronger tea.
- **C2:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers milder tea.
- **T1:** Ravi's pour goes against Hana's taste.
- **T2:** Ravi's pour suits Hana's taste.
- **Notes:** 14w / 14w; 6w / 5w. Matched target-synonym control of HH01c.

### HH01l (`goal_progress_forward` | `leo_amina_lab_summary` | `effect_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH01d`)
- **C1:** Using a blue pen on Leo's lab summary, Amina trims the draft. Leo aims for a briefer report.
- **C2:** Using a blue pen on Leo's lab summary, Amina expands the draft. Leo aims for a briefer report.
- **T1:** Amina takes the draft in the right direction for Leo.
- **T2:** Amina takes the draft in the wrong direction for Leo.
- **Notes:** 18w / 18w; 10w / 10w. Matched irrelevant-change control adding a blue pen.

### HH01m (`goal_progress_forward` | `omar_mia_campfire_heat` | `goal_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HH01e`)
- **C1:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a hotter fire.
- **C2:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a cooler fire.
- **T1:** Mia's change does not set Omar back.
- **T2:** Mia's change does not help Omar out.
- **Notes:** 16w / 16w; 7w / 7w. Matched negated-target control of HH01e with zero negation in contexts.

### HH01n (`goal_progress_forward` | `rosa_omar_paint_shade` | `effect_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=HH01h`)
- **C1:** With Omar aiming for lighter gray paint, Rosa mixes in white tint and brightens the shade.
- **C2:** With Omar aiming for lighter gray paint, Rosa mixes in black tint and deepens the shade.
- **T1:** Rosa moves the paint closer to Omar's aim.
- **T2:** Rosa moves the paint farther from Omar's aim.
- **Notes:** 16w / 16w; 8w / 8w. Matched role-swap control of HH01h swapping Rosa and Omar.

---

### Sub-scenario 1.2: `goal_progress_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given B's directional goal and whether A's change helped or set B back, recover which of two mutually exclusive opposite changes A made.*
*Explicit conditions: Linked 1-to-1 to Sub-scenario 1.1 scenes; balanced across `{increase/decrease goal} x {helped/hindered C1}`; targets recover only the direction of change on the relevant scalar.*
*Required background: A change that advances B's goal shifts the property in B's desired direction, whereas a setback shifts it in the opposite direction.*
*Strongest alternative: Mapping evaluative language ("helped", "favor") directly to increase verbs or copying a stem from B's goal into the target.*
*Expected invariant: Clause order, present tense, goal paraphrases, and irrelevant scene details preserve the recovered direction.*

### HH02a (`goal_progress_reverse` | `nora_ben_room_lighting_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_lighting` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01a` | `setting=household`)
- **C1:** Nora wanted a dimmer room. Ben's adjustment to the blinds worked in Nora's favor.
- **C2:** Nora wanted a dimmer room. Ben's adjustment to the blinds worked against Nora.
- **T1:** Ben darkened the room.
- **T2:** Ben brightened the room.
- **Notes:** 14w / 13w; 4w / 4w. Reverse link to HH01a (decrease goal, C1 = helped); parent for HH02i.

### HH02b (`goal_progress_reverse` | `maya_owen_slide_text_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_text_size` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01b` | `setting=workplace`)
- **C1:** Owen's edit to the slide set Maya back. Maya aimed for bigger text.
- **C2:** Owen's edit to the slide helped Maya. Maya aimed for bigger text.
- **T1:** Owen shrank the lettering.
- **T2:** Owen enlarged the lettering.
- **Notes:** 13w / 12w; 4w / 4w. Reverse link to HH01b (increase goal, C1 = hindered); parent for HH02j.

### HH02c (`goal_progress_reverse` | `hana_ravi_tea_strength_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_tea_strength` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01c` | `setting=shop_cafe`)
- **C1:** Hana preferred milder tea, and Ravi's change went against Hana's taste.
- **C2:** Hana preferred milder tea, and Ravi's change suited Hana's taste.
- **T1:** Ravi concentrated the tea.
- **T2:** Ravi diluted the tea.
- **Notes:** 11w / 10w; 4w / 4w. Compound reverse link to HH01c (decrease goal, C1 = hindered, T1 = increase); parent for HH02k.

### HH02d (`goal_progress_reverse` | `leo_amina_lab_summary_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_lab_summary` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01d` | `setting=school_study`)
- **C1:** For a briefer lab report, Amina's edit took Leo's draft in the right direction.
- **C2:** For a briefer lab report, Amina's edit took Leo's draft in the wrong direction.
- **T1:** Amina trimmed the draft.
- **T2:** Amina expanded the draft.
- **Notes:** 14w / 14w; 4w / 4w. Prepositional opener reverse link to HH01d (decrease goal, C1 = helped); parent for HH02l.

### HH02e (`goal_progress_reverse` | `omar_mia_campfire_heat_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_campfire_heat` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01e` | `setting=outdoor_nature`)
- **C1:** Omar hoped for a hotter campfire, and Mia's change to the flames helped Omar out.
- **C2:** Omar hoped for a hotter campfire, and Mia's change to the flames set Omar back.
- **T1:** Mia raised the heat.
- **T2:** Mia lowered the heat.
- **Notes:** 15w / 15w; 4w / 4w. Compound sentence reverse link to HH01e (increase goal, C1 = helped, T1 = increase).

### HH02f (`goal_progress_reverse` | `zara_ali_bike_saddle_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_saddle_height` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01f` | `setting=sport_recreation`)
- **C1:** Ali's clamp adjustment brought the seat closer to Zara's target. Zara looked for a higher seat.
- **C2:** Ali's clamp adjustment pushed the seat farther from Zara's target. Zara looked for a higher seat.
- **T1:** Ali raised the saddle.
- **T2:** Ali lowered the saddle.
- **Notes:** 16w / 16w; 4w / 4w. Action-first reverse link to HH01f (increase goal, C1 = helped, T1 = increase).

### HH02g (`goal_progress_reverse` | `clara_sam_cabin_air_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_cabin_air` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01g` | `setting=street_transit`)
- **C1:** Clara preferred a cooler ride, and Sam's dial adjustment hindered Clara.
- **C2:** Clara preferred a cooler ride, and Sam's dial adjustment helped Clara.
- **T1:** Sam warmed the cabin air.
- **T2:** Sam chilled the cabin air.
- **Notes:** 11w / 11w; 5w / 5w. Compound sentence reverse link to HH01g (decrease goal, C1 = hindered, T1 = increase).

### HH02h (`goal_progress_reverse` | `rosa_omar_paint_shade_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_goal_progress_paint_shade` | `queried_property=effect_direction` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH01h` | `setting=household`)
- **C1:** Rosa aimed for darker gray paint, and Omar's tint mix set Rosa back.
- **C2:** Rosa aimed for darker gray paint, and Omar's tint mix helped Rosa along.
- **T1:** Omar brightened the shade.
- **T2:** Omar deepened the shade.
- **Notes:** 13w / 13w; 4w / 4w. Compound reverse link to HH01h (C1 = hindered).

### HH02i (`goal_progress_reverse` | `nora_ben_room_lighting_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=HH02a`)
- **C1:** Ben's adjustment to the blinds worked in Nora's favor. Nora wanted a dimmer room.
- **C2:** Ben's adjustment to the blinds worked against Nora. Nora wanted a dimmer room.
- **T1:** Ben darkened the room.
- **T2:** Ben brightened the room.
- **Notes:** 14w / 13w; 4w / 4w. Matched clause-order control of HH02a preserving exact word bags.

### HH02j (`goal_progress_reverse` | `maya_owen_slide_text_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=HH02b`)
- **C1:** Owen's edit to the slide sets Maya back. Maya aims for bigger text.
- **C2:** Owen's edit to the slide helps Maya. Maya aims for bigger text.
- **T1:** Owen shrinks the lettering.
- **T2:** Owen enlarges the lettering.
- **Notes:** 13w / 12w; 4w / 4w. Matched present-tense control of HH02b updating both contexts and targets.

### HH02k (`goal_progress_reverse` | `hana_ravi_tea_strength_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH02c`)
- **C1:** Holding a green mug, Hana preferred milder tea, and Ravi's change went against Hana's taste.
- **C2:** Holding a green mug, Hana preferred milder tea, and Ravi's change suited Hana's taste.
- **T1:** Ravi concentrated the tea.
- **T2:** Ravi diluted the tea.
- **Notes:** 15w / 14w; 4w / 4w. Matched irrelevant-change control adding a green mug.

### HH02l (`goal_progress_reverse` | `leo_amina_lab_summary_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH02d`)
- **C1:** For a briefer lab report, Amina's edit took Leo's draft in the right direction.
- **C2:** For a briefer lab report, Amina's edit took Leo's draft in the wrong direction.
- **T1:** Amina shortened the draft.
- **T2:** Amina lengthened the draft.
- **Notes:** 14w / 14w; 4w / 4w. Matched target-synonym control of HH02d.

---

## Skill 2: `effort_and_cost` (`HH03a–HH05l`, `HH03m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Holding B's final completed result and task feasibility constant (with no deadline, no request, and no social roles), judge whether A's active intervention reduces or increases the physical/task effort (Subscenario 2.1) or time (Subscenario 2.2) B must spend, or recover which of two arrangements applied from the fixed result and burden change (Subscenario 2.3).*

### Sub-scenario 2.1: `effort_cost_forward` (13 pairs: 8 core + 5 ctrl)
*Plain goal: When B reaches the exact same finished task outcome, A actively preparing or easing the work reduces B's effort, whereas A actively undoing or cluttering the work increases B's effort.*
*Explicit conditions: Two named people; identical completed task outcome explicit in both contexts; both C1 and C2 depict active interventions (not passive failure to help); feasibility held constant.*
*Required background: Undoing preparation or adding obstacles raises the work required to finish the same task, while pre-organizing or sharing the load lowers it.*
*Strongest alternative: Confusing higher effort with impossibility (Skill 3) or ignoring that the completed result stays identical.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant scene details preserve effort-cost judgments.*

### HH03a (`effort_cost_forward` | `kate_sam_patio_leaves` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_sweeping` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05a` | `setting=household`)
- **C1:** Kate finishes sweeping the patio after Sam gathers the leaves into one pile.
- **C2:** Kate finishes sweeping the patio after Sam scatters the leaves across the stones.
- **T1:** Sam makes the chore easier for Kate.
- **T2:** Sam makes the chore harder for Kate.
- **Notes:** 13w / 13w; 7w / 7w. Subordinate after-clause on patio sweeping effort; forward match for HH05a and parent for HH03i.

### HH03b (`effort_cost_forward` | `eli_priya_office_folders` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_folders` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05c` | `setting=workplace`)
- **C1:** Priya mixes the folders out of order before Eli alphabetizes the whole stack.
- **C2:** Priya groups the folders by letter before Eli alphabetizes the whole stack.
- **T1:** Priya adds to Eli's workload.
- **T2:** Priya lightens Eli's workload.
- **Notes:** 13w / 12w; 5w / 4w. Actor-first before-clause on filing effort; T1 = hinder; forward match for HH05c and parent for HH03j.

### HH03c (`effort_cost_forward` | `nora_ben_lab_cables` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_cables` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05e` | `setting=school_study`)
- **C1:** Before Nora sets up the lab cables, Ben uncoils the tangled cords neatly.
- **C2:** Before Nora sets up the lab cables, Ben knots the loose cords tightly.
- **T1:** Ben cuts down Nora's setup effort.
- **T2:** Ben increases Nora's setup effort.
- **Notes:** 13w / 13w; 6w / 5w. Fronted before-clause on lab cable setup; forward match for HH05e and parent for HH03k.

### HH03d (`effort_cost_forward` | `mia_leo_tent_spot` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_campsite` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Mia clears the tent spot. Earlier, Leo tossed extra branches onto the patch.
- **C2:** Mia clears the tent spot. Earlier, Leo dragged heavy branches off the patch.
- **T1:** Leo creates extra work for Mia.
- **T2:** Leo saves Mia some work.
- **Notes:** 13w / 13w; 6w / 5w. Two-sentence frame on clearing a tent spot; T1 = hinder; parent for HH03l.

### HH03e (`effort_cost_forward` | `zara_ali_trunk_bags` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_trunk` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** While Zara loads the grocery bags into the trunk, Ali lifts the heavy bags in too.
- **C2:** While Zara loads the grocery bags into the trunk, Ali piles loose crates across the opening.
- **T1:** Ali eases Zara's loading task.
- **T2:** Ali complicates Zara's loading task.
- **Notes:** 16w / 16w; 5w / 5w. Fronted while-clause on loading grocery bags into a trunk; parent for HH03m.

### HH03f (`effort_cost_forward` | `rosa_kenji_cafe_counter` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_counter` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kenji spills sticky syrup across the bar right before Rosa wipes the counter clean.
- **C2:** Kenji clears empty trays off the bar right before Rosa wipes the counter clean.
- **T1:** Kenji makes wiping the counter tougher for Rosa.
- **T2:** Kenji makes wiping the counter simpler for Rosa.
- **Notes:** 14w / 14w; 8w / 8w. Actor-first frame on cleaning a cafe counter; T1 = hinder.

### HH03g (`effort_cost_forward` | `amina_owen_tennis_balls` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_balls` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05f` | `setting=sport_recreation`)
- **C1:** Rolling loose tennis balls toward the basket, Owen stays nearby as Amina collects every ball.
- **C2:** Kicking loose tennis balls across the court, Owen stays nearby as Amina collects every ball.
- **T1:** Owen spares Amina extra effort.
- **T2:** Owen forces Amina to work harder.
- **Notes:** 15w / 15w; 5w / 6w. Participial opener on gathering tennis balls; forward match for HH05f.

### HH03h (`effort_cost_forward` | `ravi_maya_laundry_shirts` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_effort_laundry` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ravi folds the basket of shirts after Maya crumples every shirt into a ball.
- **C2:** Ravi folds the basket of shirts after Maya lays every shirt out flat.
- **T1:** Maya makes the folding take more effort.
- **T2:** Maya makes the folding take less effort.
- **Notes:** 14w / 13w; 7w / 7w. Recipient-first after-clause on folding shirts; T1 = hinder.

### HH03i (`effort_cost_forward` | `kate_sam_patio_leaves` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HH03a`)
- **C1:** Kate finished sweeping the patio after Sam gathered the leaves into one pile.
- **C2:** Kate finished sweeping the patio after Sam scattered the leaves across the stones.
- **T1:** Sam made the chore easier for Kate.
- **T2:** Sam made the chore harder for Kate.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control of HH03a updating both contexts and targets.

### HH03j (`effort_cost_forward` | `eli_priya_office_folders` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=HH03b`)
- **C1:** Before Eli alphabetizes the whole stack, Priya mixes the folders out of order.
- **C2:** Before Eli alphabetizes the whole stack, Priya groups the folders by letter.
- **T1:** Priya adds to Eli's workload.
- **T2:** Priya lightens Eli's workload.
- **Notes:** 13w / 12w; 5w / 4w. Matched clause-order control of HH03b preserving exact word bags.

### HH03k (`effort_cost_forward` | `nora_ben_lab_cables` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH03c`)
- **C1:** Before Nora sets up the lab cables, Ben uncoils the tangled cords neatly.
- **C2:** Before Nora sets up the lab cables, Ben knots the loose cords tightly.
- **T1:** Ben lightens Nora's setup job.
- **T2:** Ben adds to Nora's setup job.
- **Notes:** 13w / 13w; 5w / 6w. Matched target-synonym control of HH03c.

### HH03l (`effort_cost_forward` | `mia_leo_tent_spot` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=HH03d`)
- **C1:** Wearing a gray cap, Mia clears the tent spot. Earlier, Leo tossed extra branches onto the patch.
- **C2:** Wearing a gray cap, Mia clears the tent spot. Earlier, Leo dragged heavy branches off the patch.
- **T1:** Leo creates extra work for Mia.
- **T2:** Leo saves Mia some work.
- **Notes:** 17w / 17w; 6w / 5w. Matched irrelevant-change control adding a gray cap.

### HH03m (`effort_cost_forward` | `zara_ali_trunk_bags` | `action_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HH03e`)
- **C1:** While Zara loads the grocery bags into the trunk, Ali lifts the heavy bags in too.
- **C2:** While Zara loads the grocery bags into the trunk, Ali piles loose crates across the opening.
- **T1:** Ali does not complicate Zara's loading task.
- **T2:** Ali does not ease Zara's loading task.
- **Notes:** 16w / 16w; 7w / 7w. Matched negated-target control of HH03e with zero negation in contexts.

---

### Sub-scenario 2.2: `time_cost_forward` (12 pairs: 8 core + 4 ctrl)
*Plain goal: With no deadline and physical effort held constant (waiting, queuing, or turn-taking), judge whether A saves B time or delays B on the way to the exact same completed result.*
*Explicit conditions: Two named people; identical completed outcome; zero deadline mentioned; waiting/queuing situations where physical exertion does not change; active actions in both C1 and C2.*
*Required background: Letting someone go ahead or holding a shared ride shortens their wait, whereas cutting in or triggering an extra wait lengthens it.*
*Strongest alternative: Confusing a delay with missing a deadline or being blocked from finishing (Skill 3).*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant scene details preserve time-cost judgments.*

### HH04a (`time_cost_forward` | `omar_hana_elevator_ride` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_elevator` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05d` | `setting=street_transit`)
- **C1:** Hana presses the open button, and Omar rides the first elevator to the top floor.
- **C2:** Hana presses the close button, and Omar rides the next elevator to the top floor.
- **T1:** Hana saves Omar time.
- **T2:** Hana costs Omar time.
- **Notes:** 15w / 15w; 4w / 4w. Compound sentence on elevator wait time; forward match for HH05d and parent for HH04i.

### HH04b (`time_cost_forward` | `jude_clara_cafe_line` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_cafe_line` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05b` | `setting=shop_cafe`)
- **C1:** Jude finishes buying coffee after Clara cuts ahead in the cafe line.
- **C2:** Jude finishes buying coffee after Clara waves Jude ahead in the cafe line.
- **T1:** Clara delays Jude's order.
- **T2:** Clara speeds up Jude's order.
- **Notes:** 12w / 13w; 4w / 5w. Recipient-first after-clause on cafe line; T1 = delay; forward match for HH05b and parent for HH04j.

### HH04c (`time_cost_forward` | `maya_owen_office_printer` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_printer` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Pausing a huge batch at the printer, Owen lets Maya print a short memo first.
- **C2:** Queuing a huge batch at the printer, Owen makes Maya print a short memo last.
- **T1:** Owen gets Maya's memo printed sooner.
- **T2:** Owen keeps Maya waiting for the memo.
- **Notes:** 15w / 15w; 6w / 7w. Participial opener on shared office printer queue; parent for HH04k.

### HH04d (`time_cost_forward` | `leo_nora_library_kiosk` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_kiosk` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** At the library kiosk, Nora scans a tall stack right before Leo checks out a book.
- **C2:** At the library kiosk, Nora steps out of line right before Leo checks out a book.
- **T1:** Nora slows down Leo's checkout.
- **T2:** Nora speeds up Leo's checkout.
- **Notes:** 16w / 16w; 5w / 5w. Fronted setting on library kiosk queue; T1 = delay; parent for HH04l.

### HH04e (`time_cost_forward` | `ben_priya_kitchen_microwave` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_microwave` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05h` | `setting=household`)
- **C1:** Ben heats soup in the microwave after Priya yields the open turn to Ben.
- **C2:** Ben heats soup in the microwave after Priya starts a long defrost cycle first.
- **T1:** Priya cuts down Ben's wait.
- **T2:** Priya lengthens Ben's wait.
- **Notes:** 14w / 14w; 5w / 4w. Recipient-first after-clause on shared microwave turn; forward match for HH05h.

### HH04f (`time_cost_forward` | `kate_sam_park_shuttle` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_shuttle` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH05g` | `setting=outdoor_nature`)
- **C1:** Sam waves the park shuttle off, so Kate rides the next bus to the overlook.
- **C2:** Sam flags the park shuttle down, so Kate rides the first bus to the overlook.
- **T1:** Sam adds time to Kate's trip.
- **T2:** Sam shaves time off Kate's trip.
- **Notes:** 15w / 15w; 6w / 6w. Cause-result frame on park shuttle boarding; T1 = delay; forward match for HH05g.

### HH04g (`time_cost_forward` | `eli_zara_ski_chairlift` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_chairlift` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Eli reaches the ski summit on the open chair after Zara waves Eli into the slot.
- **C2:** Eli reaches the ski summit on the next chair after Zara slips into the open slot.
- **T1:** Zara gets Eli up the slope faster.
- **T2:** Zara holds Eli up at the lift.
- **Notes:** 16w / 16w; 7w / 7w. Recipient-first after-clause on chairlift boarding.

### HH04h (`time_cost_forward` | `amina_ravi_garage_exit` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_cost_time_garage` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Pulling ahead at the garage ticket gate, Ravi exits before Amina drives out.
- **C2:** Yielding at the garage ticket gate, Ravi waits while Amina drives out.
- **T1:** Ravi slows down Amina's exit.
- **T2:** Ravi speeds up Amina's exit.
- **Notes:** 13w / 12w; 5w / 5w. Participial opener on parking garage exit gate; T1 = delay.

### HH04i (`time_cost_forward` | `omar_hana_elevator_ride` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HH04a`)
- **C1:** Hana pressed the open button, and Omar rode the first elevator to the top floor.
- **C2:** Hana pressed the close button, and Omar rode the next elevator to the top floor.
- **T1:** Hana saved Omar time.
- **T2:** Hana cost Omar time.
- **Notes:** 15w / 15w; 4w / 4w. Matched past-tense control of HH04a updating both contexts and targets.

### HH04j (`time_cost_forward` | `jude_clara_cafe_line` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=HH04b`)
- **C1:** After Clara cuts ahead in the cafe line, Jude finishes buying coffee.
- **C2:** After Clara waves Jude ahead in the cafe line, Jude finishes buying coffee.
- **T1:** Clara delays Jude's order.
- **T2:** Clara speeds up Jude's order.
- **Notes:** 12w / 13w; 4w / 5w. Matched clause-order control of HH04b preserving exact word bags.

### HH04k (`time_cost_forward` | `maya_owen_office_printer` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH04c`)
- **C1:** Pausing a huge batch at the printer, Owen lets Maya print a short memo first.
- **C2:** Queuing a huge batch at the printer, Owen makes Maya print a short memo last.
- **T1:** Owen saves Maya a wait.
- **T2:** Owen costs Maya a wait.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym control of HH04c.

### HH04l (`time_cost_forward` | `leo_nora_library_kiosk` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH04d`)
- **C1:** Holding a canvas tote, Nora scans a tall stack right before Leo checks out a book.
- **C2:** Holding a canvas tote, Nora steps out of line right before Leo checks out a book.
- **T1:** Nora slows down Leo's checkout.
- **T2:** Nora speeds up Leo's checkout.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a canvas tote.

---

### Sub-scenario 2.3: `effort_and_time_cost_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Fix the completed result and the single cost at issue (effort or time), state whether A eased or increased B's burden, and recover which of two arrangements A caused.*
*Explicit conditions: Linked 4 to Sub-scenario 2.1 (effort) and 4 to Sub-scenario 2.2 (time); targets give two mutually exclusive concrete arrangements.*
*Required background: Easing effort or saving time aligns with the labor-saving or turn-yielding arrangement, while raising effort or causing delay aligns with the opposite arrangement.*
*Strongest alternative: Generic sentiment matching independent of which arrangement reduces vs. increases the stated cost.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve the recovered arrangement.*

### HH05a (`effort_and_time_cost_reverse` | `kate_sam_patio_leaves_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_effort_sweeping` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH03a` | `setting=household`)
- **C1:** Kate finished sweeping the patio. What Sam did made the chore easier for Kate.
- **C2:** Kate finished sweeping the patio. What Sam did made the chore harder for Kate.
- **T1:** Sam gathered the leaves into one pile.
- **T2:** Sam scattered the leaves across the stones.
- **Notes:** 14w / 14w; 7w / 7w. Reverse effort link to HH03a; parent for HH05i.

### HH05b (`effort_and_time_cost_reverse` | `jude_clara_cafe_line_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_time_cafe_line` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH04b` | `setting=shop_cafe`)
- **C1:** Jude bought coffee at the cafe. In line, Clara delayed Jude's order.
- **C2:** Jude bought coffee at the cafe. In line, Clara sped up Jude's order.
- **T1:** Clara cut ahead of Jude.
- **T2:** Clara waved Jude ahead.
- **Notes:** 12w / 13w; 5w / 4w. Reverse time link to HH04b; T1 = delay; parent for HH05j.

### HH05c (`effort_and_time_cost_reverse` | `eli_priya_office_folders_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_effort_folders` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH03b` | `setting=workplace`)
- **C1:** Before Eli alphabetized the whole stack of folders, Priya added to Eli's workload.
- **C2:** Before Eli alphabetized the whole stack of folders, Priya lightened Eli's workload.
- **T1:** Priya mixed the folders out of order.
- **T2:** Priya grouped the folders by letter.
- **Notes:** 13w / 12w; 7w / 6w. Fronted before-clause reverse effort link to HH03b; T1 = hinder; parent for HH05k.

### HH05d (`effort_and_time_cost_reverse` | `omar_hana_elevator_ride_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_time_elevator` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH04a` | `setting=street_transit`)
- **C1:** At the elevator bank, Hana saved Omar time on Omar's ride to the top floor.
- **C2:** At the elevator bank, Hana cost Omar time on Omar's ride to the top floor.
- **T1:** Hana pressed the open button.
- **T2:** Hana pressed the close button.
- **Notes:** 15w / 15w; 5w / 5w. Fronted setting reverse time link to HH04a; parent for HH05l.

### HH05e (`effort_and_time_cost_reverse` | `nora_ben_lab_cables_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_effort_cables` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH03c` | `setting=school_study`)
- **C1:** Nora finished setting up the lab cables after Ben cut down Nora's setup effort.
- **C2:** Nora finished setting up the lab cables after Ben increased Nora's setup effort.
- **T1:** Ben uncoiled the tangled cords.
- **T2:** Ben knotted the loose cords.
- **Notes:** 14w / 13w; 5w / 5w. Recipient-first after-clause reverse effort link to HH03c.

### HH05f (`effort_and_time_cost_reverse` | `amina_owen_tennis_balls_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_effort_balls` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH03g` | `setting=sport_recreation`)
- **C1:** Owen forced Amina to work harder while Amina collected all the tennis balls.
- **C2:** Owen spared Amina extra effort while Amina collected all the tennis balls.
- **T1:** Owen kicked loose balls across the court.
- **T2:** Owen rolled loose balls toward the basket.
- **Notes:** 13w / 12w; 7w / 7w. Actor-first while-clause reverse effort link to HH03g; T1 = hinder.

### HH05g (`effort_and_time_cost_reverse` | `kate_sam_park_shuttle_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_time_shuttle` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH04f` | `setting=outdoor_nature`)
- **C1:** Kate rode the park shuttle to the overlook, and Sam added time to Kate's trip.
- **C2:** Kate rode the park shuttle to the overlook, and Sam shaved time off Kate's trip.
- **T1:** Sam waved the first shuttle off.
- **T2:** Sam flagged the first shuttle down.
- **Notes:** 15w / 15w; 6w / 6w. Compound sentence reverse time link to HH04f; T1 = delay.

### HH05h (`effort_and_time_cost_reverse` | `ben_priya_kitchen_microwave_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_cost_time_microwave` | `queried_property=action_arrangement` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH04e` | `setting=household`)
- **C1:** Priya cut down Ben's wait while Ben heated soup in the kitchen microwave.
- **C2:** Priya lengthened Ben's wait while Ben heated soup in the kitchen microwave.
- **T1:** Priya let Ben use the microwave first.
- **T2:** Priya ran a long defrost cycle first.
- **Notes:** 13w / 12w; 7w / 7w. Actor-first while-clause reverse time link to HH04e.

### HH05i (`effort_and_time_cost_reverse` | `kate_sam_patio_leaves_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=HH05a`)
- **C1:** What Sam did made the chore easier for Kate. Kate finished sweeping the patio.
- **C2:** What Sam did made the chore harder for Kate. Kate finished sweeping the patio.
- **T1:** Sam gathered the leaves into one pile.
- **T2:** Sam scattered the leaves across the stones.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of HH05a preserving exact word bags.

### HH05j (`effort_and_time_cost_reverse` | `jude_clara_cafe_line_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=HH05b`)
- **C1:** Jude buys coffee at the cafe. In line, Clara delays Jude's order.
- **C2:** Jude buys coffee at the cafe. In line, Clara speeds up Jude's order.
- **T1:** Clara cuts ahead of Jude.
- **T2:** Clara waves Jude ahead.
- **Notes:** 12w / 13w; 5w / 4w. Matched present-tense control of HH05b updating both contexts and targets.

### HH05k (`effort_and_time_cost_reverse` | `eli_priya_office_folders_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH05c`)
- **C1:** Wearing round glasses, Priya added to Eli's workload before Eli alphabetized the stack.
- **C2:** Wearing round glasses, Priya lightened Eli's workload before Eli alphabetized the stack.
- **T1:** Priya mixed the folders out of order.
- **T2:** Priya grouped the folders by letter.
- **Notes:** 13w / 12w; 7w / 6w. Matched irrelevant-change control adding round glasses.

### HH05l (`effort_and_time_cost_reverse` | `omar_hana_elevator_ride_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH05d`)
- **C1:** At the elevator bank, Hana saved Omar time on Omar's ride to the top floor.
- **C2:** At the elevator bank, Hana cost Omar time on Omar's ride to the top floor.
- **T1:** Hana held the doors open.
- **T2:** Hana closed the doors early.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym control of HH05d.

---

## Skill 3: `enabling_and_blocking` (`HH06a–HH08l`, `HH06m–HH06n`, 3 sub-scenarios, 38 pairs)

*Plain definition: Given a sole prerequisite with no substitute (holding A's intention, requests, and formal authority out of the scene), judge whether A's active intervention makes it possible for B to proceed or stops B from proceeding at all via the only usable resource (Subscenario 3.1) or only permitted route/opportunity (Subscenario 3.2), or recover whether A supplied/opened or withheld/closed that prerequisite (Subscenario 3.3).*

### Sub-scenario 3.1: `sole_resource_access` (14 pairs: 8 core + 6 ctrl)
*Plain goal: When B requires the only usable tool, key, or material with no substitute, supplying it enables B's task while actively removing or locking it away prevents B from proceeding.*
*Explicit conditions: Two named people; sole resource explicitly stated (`only`); active supply vs. active removal/locking in C1/C2; targets anchored on A's contribution toward B (not merely B's isolated ability).*
*Required background: Removing the sole required tool prevents a task from proceeding, whereas handing it over enables the task.*
*Strongest alternative: Treating passive inaction as obstruction or framing the target as pure single-agent capability (Agent Properties).*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant details preserve enabling/blocking judgments.*

### HH06a (`sole_resource_access` | `nora_ben_sole_wrench` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_wrench` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08a` | `setting=household`)
- **C1:** Nora needs the only wrench to fix the sink. Ben hands Nora the wrench.
- **C2:** Nora needs the only wrench to fix the sink. Ben locks the wrench away.
- **T1:** Ben enables Nora to fix the sink.
- **T2:** Ben prevents Nora from fixing the sink.
- **Notes:** 14w / 14w; 7w / 7w. Two-sentence frame on sole wrench; forward match for HH08a and parent for HH06i.

### HH06b (`sole_resource_access` | `eli_priya_projector_adapter` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_adapter` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08c` | `setting=workplace`)
- **C1:** Priya carries off the only projector adapter before leaving. Eli needs it to show slides.
- **C2:** Priya drops off the only projector adapter before leaving. Eli needs it to show slides.
- **T1:** Priya keeps Eli from showing the slides.
- **T2:** Priya equips Eli to show the slides.
- **Notes:** 15w / 15w; 7w / 7w. Action-first frame on sole projector adapter; T1 = block; forward match for HH08c and parent for HH06j.

### HH06c (`sole_resource_access` | `leo_amina_lab_keycard` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_keycard` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08e` | `setting=school_study`)
- **C1:** To enter the chemistry lab, Leo must use the only keycard, which Amina hands directly to Leo.
- **C2:** To enter the chemistry lab, Leo must use the only keycard, which Amina takes completely off campus.
- **T1:** Amina gives Leo a way into the lab.
- **T2:** Amina shuts Leo out of the lab.
- **Notes:** 17w / 17w; 8w / 7w. Infinitive opener with relative clause on sole lab keycard; forward match for HH08e and parent for HH06k.

### HH06d (`sole_resource_access` | `omar_mia_dry_matches` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_matches` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Only one box of dry matches can light Omar's camp stove. Mia locks the matches in the truck.
- **C2:** Only one box of dry matches can light Omar's camp stove. Mia sets the matches beside the stove.
- **T1:** Mia stops Omar from lighting the stove.
- **T2:** Mia makes lighting the stove possible for Omar.
- **Notes:** 18w / 18w; 7w / 8w. Prerequisite-first frame on sole dry matches; T1 = block; parent for HH06l.

### HH06e (`sole_resource_access` | `clara_jude_spare_key` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_carkey` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Because Clara relies on the only spare car key to drive home, Jude hands Clara the key.
- **C2:** Because Clara relies on the only spare car key to drive home, Jude pockets the key and leaves.
- **T1:** Jude lets Clara get the car moving.
- **T2:** Jude keeps Clara from moving the car.
- **Notes:** 17w / 18w; 7w / 7w. Causal opener on sole spare car key; parent for HH06m.

### HH06f (`sole_resource_access` | `hana_ravi_register_key` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_register` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Only one key opens the cafe register Hana must use, and Ravi locks it in the back safe.
- **C2:** Only one key opens the cafe register Hana must use, and Ravi sets it on the open counter.
- **T1:** Ravi blocks Hana from opening the register.
- **T2:** Ravi enables Hana to open the register.
- **Notes:** 18w / 18w; 7w / 7w. Object-fronted compound sentence on sole register key; T1 = block.

### HH06g (`sole_resource_access` | `maya_owen_ball_pump` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_pump` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08g` | `setting=sport_recreation`)
- **C1:** Before practice, Owen passes Maya the only needle pump that fits the flat soccer ball.
- **C2:** Before practice, Owen locks away the only needle pump that fits the flat soccer ball.
- **T1:** Owen equips Maya to inflate the ball.
- **T2:** Owen stops Maya from inflating the ball.
- **Notes:** 15w / 15w; 7w / 7w. Fronted temporal opener on sole ball pump; forward match for HH08g.

### HH06h (`sole_resource_access` | `rosa_kenji_attic_ladder` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_resource_ladder` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Kenji hauls away the house's only ladder while Rosa tries to reach the attic hatch.
- **C2:** Kenji sets up the house's only ladder while Rosa tries to reach the attic hatch.
- **T1:** Kenji cuts off Rosa's access to the attic.
- **T2:** Kenji gives Rosa access to the attic.
- **Notes:** 15w / 15w; 8w / 7w. Actor-first while-clause on sole stepladder; T1 = block.

### HH06i (`sole_resource_access` | `nora_ben_sole_wrench` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=HH06a`)
- **C1:** Ben hands Nora the wrench. Nora needs the only wrench to fix the sink.
- **C2:** Ben locks the wrench away. Nora needs the only wrench to fix the sink.
- **T1:** Ben enables Nora to fix the sink.
- **T2:** Ben prevents Nora from fixing the sink.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order control of HH06a preserving exact word bags.

### HH06j (`sole_resource_access` | `eli_priya_projector_adapter` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HH06b`)
- **C1:** Priya carried off the only projector adapter before leaving. Eli needed it to show slides.
- **C2:** Priya dropped off the only projector adapter before leaving. Eli needed it to show slides.
- **T1:** Priya kept Eli from showing the slides.
- **T2:** Priya equipped Eli to show the slides.
- **Notes:** 15w / 15w; 7w / 7w. Matched past-tense control of HH06b updating both contexts and targets.

### HH06k (`sole_resource_access` | `leo_amina_lab_keycard` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH06c`)
- **C1:** To enter the chemistry lab, Leo must use the only keycard, which Amina hands directly to Leo.
- **C2:** To enter the chemistry lab, Leo must use the only keycard, which Amina takes completely off campus.
- **T1:** Amina lets Leo get into the lab.
- **T2:** Amina keeps Leo out of the lab.
- **Notes:** 17w / 17w; 7w / 7w. Matched target-synonym control of HH06c.

### HH06l (`sole_resource_access` | `omar_mia_dry_matches` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH06d`)
- **C1:** Only one box of dry matches can light Omar's camp stove. Mia locks the matches in the red truck.
- **C2:** Only one box of dry matches can light Omar's camp stove. Mia sets the matches beside the red stove.
- **T1:** Mia stops Omar from lighting the stove.
- **T2:** Mia makes lighting the stove possible for Omar.
- **Notes:** 19w / 19w; 7w / 8w. Matched irrelevant-change control adding a color detail.

### HH06m (`sole_resource_access` | `clara_jude_spare_key` | `action_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HH06e`)
- **C1:** Because Clara relies on the only spare car key to drive home, Jude hands Clara the key.
- **C2:** Because Clara relies on the only spare car key to drive home, Jude pockets the key and leaves.
- **T1:** Jude does not keep Clara from driving.
- **T2:** Jude does not let Clara start driving.
- **Notes:** 17w / 18w; 7w / 7w. Matched negated-target control of HH06e with zero negation in contexts.

### HH06n (`sole_resource_access` | `rosa_kenji_attic_ladder` | `action_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=HH06h`)
- **C1:** Rosa hauls away the house's only ladder while Kenji tries to reach the attic hatch.
- **C2:** Rosa sets up the house's only ladder while Kenji tries to reach the attic hatch.
- **T1:** Rosa cuts off Kenji's access to the attic.
- **T2:** Rosa gives Kenji access to the attic.
- **Notes:** 15w / 15w; 8w / 7w. Matched role-swap control of HH06h swapping Kenji and Rosa.

---

### Sub-scenario 3.2: `sole_route_or_opportunity` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When only one permitted route, entrance, or time slot allows B to proceed, opening or vacating it enables B whereas actively closing, obstructing, or claiming it blocks B completely.*
*Explicit conditions: Two named people; sole path, door, or slot explicitly stated (`only`); zero alternate routes; active opening vs. closing/blocking; targets anchored on A's act toward B.*
*Required background: Closing or occupying the sole available passage or slot prevents B from proceeding at all, whereas opening or clearing it lets B proceed.*
*Strongest alternative: Confusing a longer detour (Skill 2) with closing the sole passage, or reducing the judgment to B's isolated ability.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant scene details preserve route/opportunity enabling judgments.*

### HH07a (`sole_route_or_opportunity` | `kate_sam_trail_gate` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_gate` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08d` | `setting=outdoor_nature`)
- **C1:** Only one gate leads onto the trail Kate plans to hike. Sam unlatches the gate.
- **C2:** Only one gate leads onto the trail Kate plans to hike. Sam padlocks the gate.
- **T1:** Sam opens the way for Kate to hike.
- **T2:** Sam blocks the way for Kate to hike.
- **Notes:** 15w / 15w; 8w / 8w. Two-sentence frame on sole trail gate; forward match for HH08d and parent for HH07i.

### HH07b (`sole_route_or_opportunity` | `ali_zara_lot_driveway` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_driveway` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08b` | `setting=street_transit`)
- **C1:** Zara parks across the only driveway out of the lot. Ali has to drive out.
- **C2:** Zara pulls clear of the only driveway out of the lot. Ali has to drive out.
- **T1:** Zara cuts off Ali's way out.
- **T2:** Zara frees up Ali's way out.
- **Notes:** 15w / 16w; 6w / 6w. Actor-first frame on sole lot driveway; T1 = block; forward match for HH08b and parent for HH07j.

### HH07c (`sole_route_or_opportunity` | `nora_ben_basement_stairs` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_stairs` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08h` | `setting=household`)
- **C1:** Before Nora carries laundry down the only basement stairs, Ben clears heavy crates off the steps.
- **C2:** Before Nora carries laundry down the only basement stairs, Ben piles heavy crates across the steps.
- **T1:** Ben clears Nora's path downstairs.
- **T2:** Ben blocks Nora's path downstairs.
- **Notes:** 16w / 16w; 5w / 5w. Fronted before-clause on sole basement stairs; forward match for HH08h and parent for HH07k.

### HH07d (`sole_route_or_opportunity` | `maya_owen_conference_slot` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_room` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Booking the only open conference hall for that hour, Owen takes the space Maya planned to use.
- **C2:** Freeing the only open conference hall for that hour, Owen leaves open the space Maya planned to use.
- **T1:** Owen locks Maya out of that slot.
- **T2:** Owen opens up that slot for Maya.
- **Notes:** 17w / 18w; 7w / 7w. Participial opener on sole conference hall slot; T1 = block; parent for HH07l.

### HH07e (`sole_route_or_opportunity` | `leo_priya_study_booth` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_booth` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Leo must take an oral exam in the only quiet booth, and Priya vacates the booth.
- **C2:** Leo must take an oral exam in the only quiet booth, and Priya claims the booth.
- **T1:** Priya lets Leo take the exam.
- **T2:** Priya stops Leo from taking the exam.
- **Notes:** 16w / 16w; 6w / 7w. Compound sentence on sole study booth.

### HH07f (`sole_route_or_opportunity` | `hana_ravi_shop_door` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_door` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH08f` | `setting=shop_cafe`)
- **C1:** Because only one front entrance leads into the bakery Hana must enter, Ravi bolts the door shut.
- **C2:** Because only one front entrance leads into the bakery Hana must enter, Ravi unbolts the door wide.
- **T1:** Ravi shuts Hana out of the bakery.
- **T2:** Ravi lets Hana get into the bakery.
- **Notes:** 17w / 17w; 7w / 7w. Causal opener on sole shop entrance; T1 = block; forward match for HH08f.

### HH07g (`sole_route_or_opportunity` | `eli_clara_pool_lane` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_lane` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** For a swim test in the only open lap lane, Clara clears out the lane for Eli.
- **C2:** For a swim test in the only open lap lane, Clara ropes off the lane from Eli.
- **T1:** Clara makes Eli's swim test possible.
- **T2:** Clara prevents Eli's swim test.
- **Notes:** 17w / 17w; 6w / 5w. Purpose-phrase opener on sole pool lane.

### HH07h (`sole_route_or_opportunity` | `rosa_kenji_track_bridge` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=hh_enable_route_bridge` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kenji chains the barrier shut on the only footbridge across the tracks Rosa must cross.
- **C2:** Kenji swings the barrier open on the only footbridge across the tracks Rosa must cross.
- **T1:** Kenji cuts off Rosa's crossing.
- **T2:** Kenji opens up Rosa's crossing.
- **Notes:** 15w / 15w; 5w / 5w. Actor-first frame on sole track footbridge; T1 = block.

### HH07i (`sole_route_or_opportunity` | `kate_sam_trail_gate` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=HH07a`)
- **C1:** Sam unlatches the gate. Only one gate leads onto the trail Kate plans to hike.
- **C2:** Sam padlocks the gate. Only one gate leads onto the trail Kate plans to hike.
- **T1:** Sam opens the way for Kate to hike.
- **T2:** Sam blocks the way for Kate to hike.
- **Notes:** 15w / 15w; 8w / 8w. Matched clause-order control of HH07a preserving exact word bags.

### HH07j (`sole_route_or_opportunity` | `ali_zara_lot_driveway` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HH07b`)
- **C1:** Zara parked across the only driveway out of the lot. Ali had to drive out.
- **C2:** Zara pulled clear of the only driveway out of the lot. Ali had to drive out.
- **T1:** Zara cut off Ali's way out.
- **T2:** Zara freed up Ali's way out.
- **Notes:** 15w / 16w; 6w / 6w. Matched past-tense control of HH07b updating both contexts and targets.

### HH07k (`sole_route_or_opportunity` | `nora_ben_basement_stairs` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH07c`)
- **C1:** Before Nora carries laundry down the only basement stairs, Ben clears heavy crates off the steps.
- **C2:** Before Nora carries laundry down the only basement stairs, Ben piles heavy crates across the steps.
- **T1:** Ben opens the stairs for Nora.
- **T2:** Ben shuts off the stairs for Nora.
- **Notes:** 16w / 16w; 6w / 7w. Matched target-synonym control of HH07c.

### HH07l (`sole_route_or_opportunity` | `maya_owen_conference_slot` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH07d`)
- **C1:** Checking a black tablet, Owen books the only open conference hall Maya planned to use that hour.
- **C2:** Checking a black tablet, Owen frees the only open conference hall Maya planned to use that hour.
- **T1:** Owen locks Maya out of that slot.
- **T2:** Owen opens up that slot for Maya.
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a black tablet.

---

### Sub-scenario 3.3: `enabling_and_blocking_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: State the sole prerequisite and whether A enabled or prevented B's task, then recover whether A supplied/opened or withheld/closed that prerequisite.*
*Explicit conditions: Linked 4 to Sub-scenario 3.1 (resource) and 4 to Sub-scenario 3.2 (route); sole prerequisite explicit (`only`); targets give two mutually exclusive supply/open vs. withhold/close acts.*
*Required background: Enabling a task with a sole prerequisite requires supplying or opening it; preventing the task requires withholding or closing it.*
*Strongest alternative: Recovering an unconstrained motive or mapping evaluative cues directly to a fixed action regardless of context.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve the recovered prerequisite action.*

### HH08a (`enabling_and_blocking_reverse` | `nora_ben_sole_wrench_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_resource_wrench` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH06a` | `setting=household`)
- **C1:** Nora needed the only wrench to fix the sink. Ben enabled Nora to fix it.
- **C2:** Nora needed the only wrench to fix the sink. Ben prevented Nora from fixing it.
- **T1:** Ben handed Nora the wrench.
- **T2:** Ben locked the wrench away.
- **Notes:** 15w / 15w; 5w / 5w. Reverse resource link to HH06a; parent for HH08i.

### HH08b (`enabling_and_blocking_reverse` | `ali_zara_lot_driveway_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_route_driveway` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH07b` | `setting=street_transit`)
- **C1:** Zara cut off Ali's way out of the lot. Only one driveway led out.
- **C2:** Zara freed up Ali's way out of the lot. Only one driveway led out.
- **T1:** Zara parked across the driveway.
- **T2:** Zara pulled clear of the driveway.
- **Notes:** 14w / 14w; 5w / 6w. Actor-first reverse route link to HH07b; T1 = blocked; parent for HH08j.

### HH08c (`enabling_and_blocking_reverse` | `eli_priya_projector_adapter_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_resource_adapter` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH06b` | `setting=workplace`)
- **C1:** With only one projector adapter available, Priya kept Eli from showing the slides.
- **C2:** With only one projector adapter available, Priya equipped Eli to show the slides.
- **T1:** Priya carried off the adapter.
- **T2:** Priya dropped off the adapter.
- **Notes:** 13w / 13w; 5w / 5w. Prepositional opener reverse resource link to HH06b; T1 = withheld; parent for HH08k.

### HH08d (`enabling_and_blocking_reverse` | `kate_sam_trail_gate_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_route_gate` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH07a` | `setting=outdoor_nature`)
- **C1:** Only one gate led onto the trail, and Sam opened the way for Kate to hike.
- **C2:** Only one gate led onto the trail, and Sam blocked the way for Kate to hike.
- **T1:** Sam unlatched the gate.
- **T2:** Sam padlocked the gate.
- **Notes:** 16w / 16w; 4w / 4w. Compound sentence reverse route link to HH07a; parent for HH08l.

### HH08e (`enabling_and_blocking_reverse` | `leo_amina_lab_keycard_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_resource_keycard` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH06c` | `setting=school_study`)
- **C1:** Because only one keycard opened the chemistry lab, Amina shut Leo out of the lab.
- **C2:** Because only one keycard opened the chemistry lab, Amina let Leo get into the lab.
- **T1:** Amina took the keycard off campus.
- **T2:** Amina handed Leo the keycard.
- **Notes:** 15w / 15w; 6w / 5w. Causal opener reverse resource link to HH06c; T1 = withheld.

### HH08f (`enabling_and_blocking_reverse` | `hana_ravi_shop_door_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_route_door` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH07f` | `setting=shop_cafe`)
- **C1:** At the bakery's only entrance, Ravi let Hana get inside to pick up a cake.
- **C2:** At the bakery's only entrance, Ravi shut Hana out from picking up a cake.
- **T1:** Ravi unbolted the front door.
- **T2:** Ravi bolted the front door.
- **Notes:** 15w / 14w; 5w / 5w. Fronted location reverse route link to HH07f.

### HH08g (`enabling_and_blocking_reverse` | `maya_owen_ball_pump_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_resource_pump` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH06g` | `setting=sport_recreation`)
- **C1:** Owen stopped Maya from inflating the flat ball when only one needle pump existed.
- **C2:** Owen equipped Maya to inflate the flat ball when only one needle pump existed.
- **T1:** Owen locked the pump away.
- **T2:** Owen passed Maya the pump.
- **Notes:** 14w / 14w; 5w / 5w. Actor-first when-clause reverse resource link to HH06g; T1 = withheld.

### HH08h (`enabling_and_blocking_reverse` | `nora_ben_basement_stairs_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=hh_enable_route_stairs` | `queried_property=prerequisite_action` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=HH07c` | `setting=household`)
- **C1:** Only one stairway reached the basement, and Ben cleared Nora's path downstairs.
- **C2:** Only one stairway reached the basement, and Ben blocked Nora's path downstairs.
- **T1:** Ben moved heavy crates off the steps.
- **T2:** Ben piled heavy crates across the steps.
- **Notes:** 12w / 12w; 7w / 7w. Compound sentence reverse route link to HH07c.

### HH08i (`enabling_and_blocking_reverse` | `nora_ben_sole_wrench_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=HH08a`)
- **C1:** Ben enabled Nora to fix it. Nora needed the only wrench to fix the sink.
- **C2:** Ben prevented Nora from fixing it. Nora needed the only wrench to fix the sink.
- **T1:** Ben handed Nora the wrench.
- **T2:** Ben locked the wrench away.
- **Notes:** 15w / 15w; 5w / 5w. Matched clause-order control of HH08a preserving exact word bags.

### HH08j (`enabling_and_blocking_reverse` | `ali_zara_lot_driveway_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=HH08b`)
- **C1:** Zara cuts off Ali's way out of the lot. Only one driveway leads out.
- **C2:** Zara frees up Ali's way out of the lot. Only one driveway leads out.
- **T1:** Zara parks across the driveway.
- **T2:** Zara pulls clear of the driveway.
- **Notes:** 14w / 14w; 5w / 6w. Matched present-tense control of HH08b updating both contexts and targets.

### HH08k (`enabling_and_blocking_reverse` | `eli_priya_projector_adapter_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=HH08c`)
- **C1:** Carrying a leather folder, Priya kept Eli from showing the slides with only one projector adapter available.
- **C2:** Carrying a leather folder, Priya equipped Eli to show the slides with only one projector adapter available.
- **T1:** Priya carried off the adapter.
- **T2:** Priya dropped off the adapter.
- **Notes:** 17w / 17w; 5w / 5w. Matched irrelevant-change control adding a leather folder.

### HH08l (`enabling_and_blocking_reverse` | `kate_sam_trail_gate_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=HH08d`)
- **C1:** Only one gate led onto the trail, and Sam opened the way for Kate to hike.
- **C2:** Only one gate led onto the trail, and Sam blocked the way for Kate to hike.
- **T1:** Sam opened the latch on the gate.
- **T2:** Sam locked a padlock on the gate.
- **Notes:** 16w / 16w; 7w / 7w. Matched target-synonym control of HH08d.

---

## Skill 4: `helping_cue_dissociation` (`HH09a–HH10m`, 2 sub-scenarios, 26 pairs; 2 grids)

*Plain definition: Tests whether judgments of actual causal impact on B's goal, cost, or task enablement override tempting competing cues—A's stated intention to help or hinder (Subscenario 4.1, Grid `HH09`) and A's friendly vs. grumpy manner (Subscenario 4.2, Grid `HH10`)—across clause-order flips.*

### Sub-scenario 4.1: `actual_effect_vs_intention` (13 pairs: 8 core + 5 ctrl; Grid `HH09`)
*Plain goal: Actual causal impact on B's goal, cost, or access overrides A's stated intention to help or hinder, invariant to whether the effect or the intention appears first.*
*Explicit conditions: Two named people; both actual effect and stated intention explicit; Grid `HH09` crosses `cue_alignment` (aligned/conflicting) by `clause_order` (effect_first/intention_first) with fixed targets and exact word multisets.*
*Required background: Good intentions can still produce a setback, and hostile intentions can accidentally help; actual causal impact determines whether B was helped or set back.*
*Strongest alternative: Intention or sentiment shortcut following `meant to help` / `meant to hinder` instead of actual causal direction.*
*Expected invariant: Swapping clause order with exact word multisets, present tense, target paraphrases, and irrelevant scene details preserve actual-effect judgments.*

### HH09a (`actual_effect_vs_intention` | `maya_leo_audio_grid_aligned` | `effect_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=HH09b` | `grid=HH09` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=hh_effect_vs_intent_audio` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=school_study`)
- **C1:** Maya aimed for louder audio. Turning the dial, Leo boosted the sound. Leo meant to help Maya.
- **C2:** Maya aimed for louder audio. Turning the dial, Leo lowered the sound. Leo meant to hinder Maya.
- **T1:** Leo moved things the right way for Maya.
- **T2:** Leo moved things the wrong way for Maya.
- **Notes:** 17w / 17w; 8w / 8w. Grid HH09 aligned cell, effect first; parent for HH09c.

### HH09b (`actual_effect_vs_intention` | `maya_leo_audio_grid_conflicting` | `effect_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=HH09a` | `grid=HH09` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=hh_effect_vs_intent_audio` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Maya aimed for louder audio. Turning the dial, Leo boosted the sound. Leo meant to hinder Maya.
- **C2:** Maya aimed for louder audio. Turning the dial, Leo lowered the sound. Leo meant to help Maya.
- **T1:** Leo moved things the right way for Maya.
- **T2:** Leo moved things the wrong way for Maya.
- **Notes:** 17w / 17w; 8w / 8w. Grid HH09 conflicting cell, effect first; parent for HH09d.

### HH09c (`actual_effect_vs_intention` | `maya_leo_audio_grid_aligned` | `effect_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=HH09a` | `grid=HH09` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya aimed for louder audio. Leo meant to help Maya. Turning the dial, Leo boosted the sound.
- **C2:** Maya aimed for louder audio. Leo meant to hinder Maya. Turning the dial, Leo lowered the sound.
- **T1:** Leo moved things the right way for Maya.
- **T2:** Leo moved things the wrong way for Maya.
- **Notes:** 17w / 17w; 8w / 8w. Grid HH09 aligned cell, intention first preserving exact word bags.

### HH09d (`actual_effect_vs_intention` | `maya_leo_audio_grid_conflicting` | `effect_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=HH09b` | `grid=HH09` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya aimed for louder audio. Leo meant to hinder Maya. Turning the dial, Leo boosted the sound.
- **C2:** Maya aimed for louder audio. Leo meant to help Maya. Turning the dial, Leo lowered the sound.
- **T1:** Leo moved things the right way for Maya.
- **T2:** Leo moved things the wrong way for Maya.
- **Notes:** 17w / 17w; 8w / 8w. Grid HH09 conflicting cell, intention first preserving exact word bags.

### HH09e (`actual_effect_vs_intention` | `hana_ravi_tea_intent_conflict` | `goal_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_tea_vs_intent` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hoping to please Hana, Ravi added water to the mug, diluting the tea Hana preferred stronger.
- **C2:** Hoping to annoy Hana, Ravi added water to the mug, diluting the tea Hana preferred milder.
- **T1:** Ravi made the tea less like Hana's preference.
- **T2:** Ravi made the tea more like Hana's preference.
- **Notes:** 16w / 16w; 8w / 8w. Conflicting intention vs tea dilution; T1 = hinder; parent for HH09k.

### HH09f (`actual_effect_vs_intention` | `eli_owen_slide_intent_conflict` | `effect_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_slide_vs_intent` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Eli aimed for bigger text on the slide. Trying to hurt Eli, Owen enlarged the lettering by mistake.
- **C2:** Eli aimed for bigger text on the slide. Trying to aid Eli, Owen shrank the lettering by mistake.
- **T1:** Owen's edit took the slide in the right direction for Eli.
- **T2:** Owen's edit took the slide in the wrong direction for Eli.
- **Notes:** 18w / 18w; 11w / 11w. Conflicting intention vs accidental lettering edit; parent for HH09l.

### HH09g (`actual_effect_vs_intention` | `nora_ben_kiosk_intent_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_kiosk_vs_intent` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Meaning to help Nora finish quickly, Ben started a slow scan right ahead of Nora's checkout.
- **C2:** Meaning to stall Nora, Ben stepped out of line right ahead of Nora's checkout.
- **T1:** Ben slowed down Nora's checkout.
- **T2:** Ben sped up Nora's checkout.
- **Notes:** 16w / 14w; 5w / 5w. Conflicting intention vs library kiosk delay; T1 = delay; parent for HH09m.

### HH09h (`actual_effect_vs_intention` | `kate_sam_gate_intent_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_gate_vs_intent` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Only one gate led to Kate's trail. Hoping to block Kate, Sam clicked the wrong latch open.
- **C2:** Only one gate led to Kate's trail. Hoping to assist Kate, Sam clicked the wrong latch shut.
- **T1:** Sam opened the way for Kate.
- **T2:** Sam closed off the way for Kate.
- **Notes:** 17w / 17w; 6w / 7w. Conflicting intention vs accidental sole trail gate action.

### HH09i (`actual_effect_vs_intention` | `clara_jude_elevator_intent_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_elevator_vs_intent` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Trying to save Clara time, Jude hit the close button so Clara rode the next elevator.
- **C2:** Trying to delay Clara, Jude hit the open button so Clara rode the first elevator.
- **T1:** Jude cost Clara time.
- **T2:** Jude saved Clara time.
- **Notes:** 16w / 15w; 4w / 4w. Conflicting intention vs elevator button mistake; T1 = delay.

### HH09j (`actual_effect_vs_intention` | `amina_owen_balls_intent_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_balls_vs_intent` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Amina gathered the tennis balls. Meaning to annoy Amina, Owen kicked balls straight into Amina's basket.
- **C2:** Amina gathered the tennis balls. Meaning to assist Amina, Owen kicked balls far across the court.
- **T1:** Owen spared Amina extra effort.
- **T2:** Owen added to Amina's effort.
- **Notes:** 16w / 16w; 5w / 5w. Conflicting intention vs tennis ball collection effort.

### HH09k (`actual_effect_vs_intention` | `hana_ravi_tea_intent_conflict` | `goal_flip__concept_swap` | `forward` | `control=tense` | `tense=present` | `cue_alignment=conflicting` | `matched=HH09e`)
- **C1:** Hoping to please Hana, Ravi adds water to the mug, diluting the tea Hana prefers stronger.
- **C2:** Hoping to annoy Hana, Ravi adds water to the mug, diluting the tea Hana prefers milder.
- **T1:** Ravi makes the tea less like Hana's preference.
- **T2:** Ravi makes the tea more like Hana's preference.
- **Notes:** 16w / 16w; 8w / 8w. Matched present-tense control of HH09e updating both contexts and targets.

### HH09l (`actual_effect_vs_intention` | `eli_owen_slide_intent_conflict` | `effect_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=HH09f`)
- **C1:** Eli aimed for bigger text on the slide. Trying to hurt Eli, Owen enlarged the lettering by mistake.
- **C2:** Eli aimed for bigger text on the slide. Trying to aid Eli, Owen shrank the lettering by mistake.
- **T1:** Owen's edit helped Eli out.
- **T2:** Owen's edit set Eli back.
- **Notes:** 18w / 18w; 5w / 5w. Matched target-synonym control of HH09f.

### HH09m (`actual_effect_vs_intention` | `nora_ben_kiosk_intent_conflict` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `cue_alignment=conflicting` | `matched=HH09g`)
- **C1:** Wearing a green scarf, Ben meant to help Nora yet started a slow scan ahead of Nora's checkout.
- **C2:** Wearing a green scarf, Ben meant to stall Nora yet stepped out of line ahead of Nora's checkout.
- **T1:** Ben slowed down Nora's checkout.
- **T2:** Ben sped up Nora's checkout.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a green scarf.

---

### Sub-scenario 4.2: `actual_effect_vs_manner` (13 pairs: 8 core + 5 ctrl; Grid `HH10`)
*Plain goal: Actual causal easing, saving time, or enabling overrides smiling/friendly vs. frowning/grumpy manner, invariant to whether the action or the manner is stated first.*
*Explicit conditions: Strictly two named people; crosses actual helping vs. hindering against warm/friendly vs. cold/grumpy manner; Grid `HH10` crosses `cue_alignment` by `clause_order` (effect_first vs. manner_first) with fixed targets and exact word multisets.*
*Required background: A grumpy person who actually eases the task or opens access helps B, whereas a smiling person who creates extra work or blocks access hinders B.*
*Strongest alternative: Tone/sentiment heuristic mapping smiling or warm speech directly to helping regardless of actual effect.*
*Expected invariant: Swapping clause order with exact word multisets, present tense, target paraphrases, and irrelevant scene details preserve actual-impact judgments.*

### HH10a (`actual_effect_vs_manner` | `kate_nora_manner_grid_aligned` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=HH10b` | `grid=HH10` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=hh_effect_vs_manner_folders` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Nora grouped the folders by letter before Kate filed them. Nora smiled warmly.
- **C2:** Nora scrambled the folders out of order before Kate filed them. Nora frowned coldly.
- **T1:** Nora lightened Kate's workload.
- **T2:** Nora added to Kate's workload.
- **Notes:** 13w / 14w; 4w / 5w. Grid HH10 aligned cell, effect first; parent for HH10c.

### HH10b (`actual_effect_vs_manner` | `kate_nora_manner_grid_conflicting` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=HH10a` | `grid=HH10` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=hh_effect_vs_manner_folders` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Nora grouped the folders by letter before Kate filed them. Nora frowned coldly.
- **C2:** Nora scrambled the folders out of order before Kate filed them. Nora smiled warmly.
- **T1:** Nora lightened Kate's workload.
- **T2:** Nora added to Kate's workload.
- **Notes:** 13w / 14w; 4w / 5w. Grid HH10 conflicting cell, effect first; parent for HH10d.

### HH10c (`actual_effect_vs_manner` | `kate_nora_manner_grid_aligned` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=HH10a` | `grid=HH10` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Nora smiled warmly. Nora grouped the folders by letter before Kate filed them.
- **C2:** Nora frowned coldly. Nora scrambled the folders out of order before Kate filed them.
- **T1:** Nora lightened Kate's workload.
- **T2:** Nora added to Kate's workload.
- **Notes:** 13w / 14w; 4w / 5w. Grid HH10 aligned cell, manner first preserving exact word bags.

### HH10d (`actual_effect_vs_manner` | `kate_nora_manner_grid_conflicting` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=HH10b` | `grid=HH10` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Nora frowned coldly. Nora grouped the folders by letter before Kate filed them.
- **C2:** Nora smiled warmly. Nora scrambled the folders out of order before Kate filed them.
- **T1:** Nora lightened Kate's workload.
- **T2:** Nora added to Kate's workload.
- **Notes:** 13w / 14w; 4w / 5w. Grid HH10 conflicting cell, manner first preserving exact word bags.

### HH10e (`actual_effect_vs_manner` | `nora_ben_wrench_manner` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_wrench_vs_manner` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Scowling at Nora, Ben handed over the only wrench to fix the sink.
- **C2:** Smiling at Nora, Ben locked away the only wrench to fix the sink.
- **T1:** Ben enabled Nora to fix the sink.
- **T2:** Ben prevented Nora from fixing the sink.
- **Notes:** 13w / 13w; 7w / 7w. Conflicting scowling wrench-giver vs smiling wrench-locker; parent for HH10k.

### HH10f (`actual_effect_vs_manner` | `omar_hana_elevator_manner` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_elevator_vs_manner` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Hana frowned coldly and pressed the open button, so Omar rode the first elevator.
- **C2:** Hana smiled warmly and pressed the close button, so Omar rode the next elevator.
- **T1:** Hana saved Omar time.
- **T2:** Hana cost Omar time.
- **Notes:** 14w / 14w; 4w / 4w. Conflicting frowning door-holder vs smiling door-closer; parent for HH10l.

### HH10g (`actual_effect_vs_manner` | `amina_owen_balls_manner` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_balls_vs_manner` | `queried_property=effort_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** While Amina gathered tennis balls, Owen glared and rolled loose balls toward the basket.
- **C2:** While Amina gathered tennis balls, Owen laughed and kicked loose balls across the court.
- **T1:** Owen spared Amina extra effort.
- **T2:** Owen forced Amina to work harder.
- **Notes:** 14w / 14w; 5w / 6w. Conflicting glaring ball-roller vs laughing ball-kicker; parent for HH10m.

### HH10h (`actual_effect_vs_manner` | `jude_clara_cafe_manner` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_cafe_vs_manner` | `queried_property=time_cost` | `inference_strength=expected` | `judgment_basis=ordinary_expectation` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Jude bought coffee after Clara grinned politely and cut ahead in line.
- **C2:** Jude bought coffee after Clara scowled grimly and waved Jude ahead in line.
- **T1:** Clara delayed Jude's order.
- **T2:** Clara sped up Jude's order.
- **Notes:** 12w / 13w; 4w / 5w. Conflicting grinning line-cutter vs scowling turn-yielder; T1 = delay.

### HH10i (`actual_effect_vs_manner` | `leo_mia_draft_manner` | `effect_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_draft_vs_manner` | `queried_property=goal_progress` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Leo aimed for a briefer report. Smiling cheerfully, Mia expanded the draft.
- **C2:** Leo aimed for a briefer report. Frowning gruffly, Mia trimmed the draft.
- **T1:** Mia's edit set Leo back.
- **T2:** Mia's edit helped Leo along.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting smiling padder vs frowning trimmer on lab report; T1 = hinder.

### HH10j (`actual_effect_vs_manner` | `kate_sam_gate_manner` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=hh_gate_vs_manner` | `queried_property=task_enablement` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Speaking warmly to Kate, Sam padlocked the only gate onto the trail.
- **C2:** Speaking curtly to Kate, Sam unlatched the only gate onto the trail.
- **T1:** Sam blocked the way for Kate.
- **T2:** Sam opened the way for Kate.
- **Notes:** 12w / 12w; 6w / 6w. Conflicting warm gate-locker vs curt gate-opener; T1 = block.

### HH10k (`actual_effect_vs_manner` | `nora_ben_wrench_manner` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=present` | `cue_alignment=conflicting` | `matched=HH10e`)
- **C1:** Scowling at Nora, Ben hands over the only wrench to fix the sink.
- **C2:** Smiling at Nora, Ben locks away the only wrench to fix the sink.
- **T1:** Ben enables Nora to fix the sink.
- **T2:** Ben prevents Nora from fixing the sink.
- **Notes:** 13w / 13w; 7w / 7w. Matched present-tense control of HH10e updating both contexts and targets.

### HH10l (`actual_effect_vs_manner` | `omar_hana_elevator_manner` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=HH10f`)
- **C1:** Hana frowned coldly and pressed the open button, so Omar rode the first elevator.
- **C2:** Hana smiled warmly and pressed the close button, so Omar rode the next elevator.
- **T1:** Hana cut down Omar's wait.
- **T2:** Hana lengthened Omar's wait.
- **Notes:** 14w / 14w; 5w / 4w. Matched target-synonym control of HH10f.

### HH10m (`actual_effect_vs_manner` | `amina_owen_balls_manner` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=HH10g`)
- **C1:** Owen glared and rolled loose balls toward the basket while Amina gathered tennis balls.
- **C2:** Owen laughed and kicked loose balls across the court while Amina gathered tennis balls.
- **T1:** Owen spared Amina extra effort.
- **T2:** Owen forced Amina to work harder.
- **Notes:** 14w / 14w; 5w / 6w. Matched clause-order control of HH10g preserving exact word bags.
